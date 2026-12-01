"""FalkorDB implementation of the graph projection port."""

from __future__ import annotations

import json
import re
import uuid
from typing import TYPE_CHECKING, Any

from redis.exceptions import ResponseError

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.graphstore.falkordb.driver import FalkorDriver, sanitize_parameters
from ontogr_mem.inference.ports import ContentHash
from ontogr_mem.projection.ops import (
    Delete,
    UpsertClaim,
    UpsertEntity,
    UpsertEpisode,
    UpsertFact,
)
from ontogr_mem.projection.ports import Projection


if TYPE_CHECKING:
    from falkordb.asyncio.graph import AsyncGraph

    from ontogr_mem.models.common import GraphKey
    from ontogr_mem.projection.ops import ProjectionOp

_META_UUID = "ontogr-projection-meta"
_SAFE_KEY = re.compile(r"[A-Za-z0-9_]{1,64}\Z")

_RANGE_INDEXES = (
    ("Entity", ("uuid", "name", "created_at")),
    ("Episodic", ("uuid", "created_at", "reference_time")),
    ("Claim", ("uuid", "fact")),
    (
        "RELATES_TO",
        (
            "uuid",
            "name",
            "created_at",
            "valid_at",
            "invalid_at",
            "expired_at",
            "retired_at",
        ),
    ),
    ("MENTIONS", ("uuid",)),
)
_FULLTEXT_INDEXES = (
    ("Entity", ("name", "summary")),
    ("Episodic", ("content",)),
    ("Claim", ("fact",)),
    ("RELATES_TO", ("name", "fact")),
)
_VECTOR_INDEXES = (
    ("Entity", ("name_embedding",)),
    ("Episodic", ("content_embedding",)),
    ("Claim", ("fact_embedding",)),
    ("RELATES_TO", ("fact_embedding",)),
)
_EDGE_LABELS = frozenset({"RELATES_TO", "MENTIONS"})

_DELETE_CYPHER = {
    "entity": "MATCH (n:Entity {uuid: $uuid}) DETACH DELETE n",
    "node": "MATCH (n:Entity {uuid: $uuid}) DETACH DELETE n",
    "episode": "MATCH (n:Episodic {uuid: $uuid}) DETACH DELETE n",
    "claim": "MATCH (n:Claim {uuid: $uuid}) DETACH DELETE n",
    "fact": "MATCH ()-[r:RELATES_TO {uuid: $uuid}]->() DELETE r",
    "edge": "MATCH ()-[r:RELATES_TO {uuid: $uuid}]->() DELETE r",
}


class FalkorPropertyEncoder:
    """Builds the FalkorDB properties written by projection operations."""

    @staticmethod
    def attribute_properties(attributes: dict[str, Any]) -> dict[str, Any]:
        """Flatten attributes into stored properties.

        Args:
            attributes: Attribute values of a projected record.

        Returns:
            Properties with a JSON copy and a prefixed property per safe key.
        """
        properties: dict[str, Any] = {
            "attributes": json.dumps(attributes, sort_keys=True)
        }
        for key, value in attributes.items():
            if _SAFE_KEY.fullmatch(key) and isinstance(
                value, (str, int, float, bool, list)
            ):
                properties[f"attr_{key}"] = value
        return properties

    @staticmethod
    def metadata_properties(metadata: dict[str, Any]) -> dict[str, Any]:
        """Flatten metadata into list valued properties.

        Args:
            metadata: Metadata values of an episode.

        Returns:
            Properties with a JSON copy and a prefixed list per safe key.
        """
        properties: dict[str, Any] = {"metadata": json.dumps(metadata, sort_keys=True)}
        for key, value in metadata.items():
            if _SAFE_KEY.fullmatch(key):
                properties[f"meta_{key}"] = (
                    value if isinstance(value, list) else [value]
                )
        return properties

    @staticmethod
    def vector_property(
        vectors: dict[str, list[float]], text: str, name: str
    ) -> dict[str, Any]:
        """Return a vector property, or null to clear a stale embedding.

        Args:
            vectors: Embeddings indexed by text hash.
            text: Text whose embedding is stored.
            name: Property name on the node or edge.

        Returns:
            A one item dictionary with the vector or None.
        """
        return {name: vectors.get(ContentHash.of(text))}

    @staticmethod
    def without_stale_prefixes(
        existing: dict[str, Any], properties: dict[str, Any]
    ) -> dict[str, Any]:
        """Add nulls for prefixed properties no longer present in an operation.

        Setting a FalkorDB property to null removes it, so this keeps repeated
        applications of a batch from leaving old filter properties behind.

        Args:
            existing: Properties currently stored on the node or edge.
            properties: Properties the operation writes.

        Returns:
            The properties to pass to ``SET n += $props``.
        """
        result = dict(properties)
        for key in existing:
            if key.startswith(("attr_", "meta_")) and key not in result:
                result[key] = None
        return result


class FalkorProjection(Projection):
    """Stores projection operations in FalkorDB graphs.

    Each memory graph is a separate FalkorDB graph. Nodes are merged by UUID,
    so applying an outbox batch twice leaves the same graph.
    """

    def __init__(self, driver: FalkorDriver, *, model: str) -> None:
        """Create an adapter for one embedding model.

        Args:
            driver: Driver sharing the FalkorDB connection.
            model: Embedding model configured for the client. A graph created
                with another model is refused.
        """
        self._driver = driver
        self._model = model
        self._encoder = FalkorPropertyEncoder()
        self._ensured: dict[str, int] = {}

    async def ensure_graph(self, key: GraphKey, dimensions: int) -> None:
        """Create the graph, its indexes and its embedding metadata.

        Args:
            key: Tenant and graph identifiers.
            dimensions: Width of vectors stored in the graph.

        Raises:
            ConfigurationError: The graph was created with another model or
                vector width.
        """
        name = self._driver.graph_name(key)
        rows = await self._driver.query(
            key,
            "MERGE (m:ProjectionMeta {uuid: $uuid}) "
            "ON CREATE SET m.model = $model, m.dimensions = $dimensions "
            "RETURN m.model AS model, m.dimensions AS dimensions",
            {"uuid": _META_UUID, "model": self._model, "dimensions": dimensions},
        )
        if rows:
            stored_model = rows[0]["model"]
            stored_dimensions = int(rows[0]["dimensions"])
            if stored_model != self._model or stored_dimensions != dimensions:
                raise ConfigurationError(
                    f"graph {name} uses embedding model {stored_model!r} with "
                    f"{stored_dimensions} dimensions, expected {self._model!r} "
                    f"with {dimensions}",
                )

        if self._ensured.get(name) == dimensions:
            return
        graph = self._driver.graph(key)
        indexed = {
            (row[0], tuple(row[1])) for row in (await graph.list_indices()).result_set
        }
        for label, fields in _RANGE_INDEXES + _FULLTEXT_INDEXES + _VECTOR_INDEXES:
            if (label, fields) in indexed:
                continue
            await self._create_index(graph, label, fields, dimensions)
        self._ensured[name] = dimensions

    async def _create_index(
        self, graph: AsyncGraph, label: str, fields: tuple[str, ...], dimensions: int
    ) -> None:
        """Create one index, tolerating an index already created elsewhere.

        Args:
            graph: FalkorDB graph handle.
            label: Node label or relationship type.
            fields: Properties covered by the index.
            dimensions: Vector width for vector indexes.
        """
        edge = label in _EDGE_LABELS
        try:
            if (label, fields) in _RANGE_INDEXES:
                creator = (
                    graph.create_edge_range_index
                    if edge
                    else graph.create_node_range_index
                )
                await creator(label, *fields)
            elif (label, fields) in _FULLTEXT_INDEXES:
                creator = (
                    graph.create_edge_fulltext_index
                    if edge
                    else graph.create_node_fulltext_index
                )
                await creator(label, *fields)
            else:
                creator = (
                    graph.create_edge_vector_index
                    if edge
                    else graph.create_node_vector_index
                )
                await creator(
                    label, *fields, dim=dimensions, similarity_function="cosine"
                )
        except Exception as exc:
            if "already indexed" not in str(exc).lower():
                raise

    async def apply(
        self,
        key: GraphKey,
        ops: list[ProjectionOp],
        vectors: dict[str, list[float]],
    ) -> None:
        """Apply projection operations to one graph in order.

        Args:
            key: Tenant and graph identifiers.
            ops: Operations in outbox sequence order.
            vectors: Embeddings indexed by text hash.
        """
        graph = self._driver.graph(key)
        for op in ops:
            if isinstance(op, UpsertEntity):
                await self._upsert_entity(graph, op, vectors)
            elif isinstance(op, UpsertEpisode):
                await self._upsert_episode(graph, op, vectors)
            elif isinstance(op, UpsertClaim):
                await self._upsert_claim(graph, op, vectors)
            elif isinstance(op, UpsertFact):
                await self._upsert_fact(graph, op, vectors)
            elif isinstance(op, Delete):
                await self._delete(graph, op)

    async def drop_graph(self, key: GraphKey) -> None:
        """Delete the FalkorDB graph and forget its ensured state.

        Args:
            key: Tenant and graph identifiers.
        """
        try:
            await self._driver.graph(key).delete()
        except ResponseError as error:
            if "empty key" not in str(error).lower():
                raise
        self._ensured.pop(self._driver.graph_name(key), None)

    async def _stored_properties(
        self, graph: AsyncGraph, cypher: str, uuid: str
    ) -> dict[str, Any]:
        """Read the current properties of a node or edge.

        Args:
            graph: FalkorDB graph handle.
            cypher: Match statement returning a ``props`` column.
            uuid: Identifier of the node or edge.

        Returns:
            Current properties, or an empty dict when the record is absent.
        """
        rows = await graph.query(cypher, {"uuid": uuid})
        if not rows.result_set:
            return {}
        header = [column[1] for column in rows.header]
        values = dict(zip(header, rows.result_set[0], strict=False))
        return dict(values.get("props") or {})

    async def _merge_node(
        self, graph: AsyncGraph, label: str, uuid: str, properties: dict[str, Any]
    ) -> None:
        """Merge a labelled node by UUID and replace its properties.

        Args:
            graph: FalkorDB graph handle.
            label: Node label.
            uuid: Node identifier.
            properties: Properties to write.
        """
        existing = await self._stored_properties(
            graph,
            f"MATCH (n:{label} {{uuid: $uuid}}) RETURN properties(n) AS props",
            uuid,
        )
        await graph.query(
            f"MERGE (n:{label} {{uuid: $uuid}}) SET n += $props",
            sanitize_parameters(
                {
                    "uuid": uuid,
                    "props": self._encoder.without_stale_prefixes(existing, properties),
                }
            ),
        )

    async def _upsert_entity(
        self, graph: AsyncGraph, op: UpsertEntity, vectors: dict[str, list[float]]
    ) -> None:
        """Project an entity as an Entity node."""
        properties = {
            "name": op.name,
            "summary": op.summary,
            "labels": list(op.labels),
            "is_user": op.is_user,
            "created_at": op.created_at,
            **self._encoder.attribute_properties(op.attributes),
            **self._encoder.metadata_properties(op.metadata),
            **self._encoder.vector_property(vectors, op.name, "name_embedding"),
        }
        await self._merge_node(graph, "Entity", op.uuid, properties)
        label_query = "SET n:User" if op.is_user else "REMOVE n:User"
        await graph.query(
            f"MATCH (n:Entity {{uuid: $uuid}}) {label_query}", {"uuid": op.uuid}
        )

    async def _upsert_episode(
        self, graph: AsyncGraph, op: UpsertEpisode, vectors: dict[str, list[float]]
    ) -> None:
        """Project an episode as an Episodic node and its MENTIONS edges."""
        properties = {
            "content": op.content,
            "source": op.source,
            "source_description": op.source_description,
            "document_id": op.document_id,
            "reference_time": op.reference_time,
            "source_id": op.source_id,
            "source_class": op.source_class,
            "created_at": op.created_at,
            **self._encoder.metadata_properties(op.metadata),
            **self._encoder.vector_property(vectors, op.content, "content_embedding"),
        }
        await self._merge_node(graph, "Episodic", op.uuid, properties)
        # Every episode op carries the complete mention list, so edges that the
        # list no longer names are removed before the list is written.
        await graph.query(
            "MATCH (:Episodic {uuid: $episode})-[m:MENTIONS]->() DELETE m",
            {"episode": op.uuid},
        )
        for mention in op.mentions:
            mention_uuid = mention.uuid or str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"ontogr-mem:mention:{op.uuid}:{mention.entity_uuid}",
                )
            )
            await graph.query(
                "MATCH (e:Episodic {uuid: $episode}), (n:Entity {uuid: $entity}) "
                "MERGE (e)-[m:MENTIONS {uuid: $mention}]->(n) SET m.name = $name",
                sanitize_parameters(
                    {
                        "episode": op.uuid,
                        "entity": mention.entity_uuid,
                        "mention": mention_uuid,
                        "name": mention.name,
                    }
                ),
            )

    async def _upsert_claim(
        self, graph: AsyncGraph, op: UpsertClaim, vectors: dict[str, list[float]]
    ) -> None:
        """Project a claim as a Claim node."""
        properties = {
            "fact": op.fact,
            "kind": op.kind,
            "modality": op.modality,
            "subject_uuid": op.subject_uuid,
            "predicate": op.predicate,
            "object_uuid": op.object_uuid,
            "episode_uuid": op.episode_uuid,
            "valid_at": op.valid_at,
            "invalid_at": op.invalid_at,
            "observed_at": op.observed_at,
            "recorded_at": op.recorded_at,
            "source_id": op.source_id,
            "source_class": op.source_class,
            "inferred": op.inferred,
            "via": json.dumps(op.via, sort_keys=True),
            **self._encoder.attribute_properties(op.attributes),
            **self._encoder.vector_property(vectors, op.fact, "fact_embedding"),
        }
        await self._merge_node(graph, "Claim", op.uuid, properties)

    async def _upsert_fact(
        self, graph: AsyncGraph, op: UpsertFact, vectors: dict[str, list[float]]
    ) -> None:
        """Project a fact as a RELATES_TO edge between two entities."""
        existing = await self._stored_properties(
            graph,
            "MATCH ()-[r:RELATES_TO {uuid: $uuid}]->() RETURN properties(r) AS props",
            op.uuid,
        )
        properties = {
            "name": op.predicate,
            "fact": op.fact,
            "modality": op.modality,
            "valid_at": op.valid_at,
            "invalid_at": op.invalid_at,
            "expired_at": op.expired_at,
            "retired_at": op.retired_at,
            "invalidated_by_episode_uuid": op.invalidated_by_episode_uuid,
            "disputed": op.disputed,
            "review_reason": op.review_reason,
            "claim_uuids": list(op.claim_uuids),
            "created_at": op.created_at,
            "updated_at": op.updated_at,
            **self._encoder.attribute_properties(op.attributes),
            **self._encoder.metadata_properties(op.metadata),
            **self._encoder.vector_property(vectors, op.fact, "fact_embedding"),
        }
        # A merge or unmerge moves a fact to other end nodes. Relationship ends
        # cannot change, so the edge at the old ends is removed first.
        await graph.query(
            "MATCH (s:Entity)-[r:RELATES_TO {uuid: $uuid}]->(o:Entity) "
            "WHERE s.uuid <> $source OR o.uuid <> $target DELETE r",
            {
                "source": op.subject_uuid,
                "target": op.object_uuid,
                "uuid": op.uuid,
            },
        )
        await graph.query(
            "MATCH (s:Entity {uuid: $source}), (o:Entity {uuid: $target}) "
            "MERGE (s)-[r:RELATES_TO {uuid: $uuid}]->(o) SET r += $props",
            sanitize_parameters(
                {
                    "source": op.subject_uuid,
                    "target": op.object_uuid,
                    "uuid": op.uuid,
                    "props": self._encoder.without_stale_prefixes(existing, properties),
                }
            ),
        )

    async def _delete(self, graph: AsyncGraph, op: Delete) -> None:
        """Remove a projected node or edge by UUID."""
        cypher = _DELETE_CYPHER.get(op.kind)
        if cypher is None:
            raise ValueError(f"unknown projection delete kind: {op.kind!r}")
        await graph.query(cypher, {"uuid": op.uuid})
