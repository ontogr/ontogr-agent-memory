"""Neo4j implementation of the graph projection port."""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import TYPE_CHECKING, Any, Final

from neo4j.exceptions import Neo4jError

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.graphstore.neo4j.driver import MIN_SERVER_MAJOR, GraphDriver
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
    from ontogr_mem.models.common import GraphKey
    from ontogr_mem.projection.ops import ProjectionOp

META_UUID: Final = "ontogr-projection-meta"
INDEX_WAIT_S: Final = 30.0
INDEX_POLL_S: Final = 0.2

_SAFE_KEY = re.compile(r"[A-Za-z0-9_]{1,64}\Z")
_SCALARS = (str, bool, int, float)
_ALREADY_EXISTS_CODES: Final = (
    "Neo.ClientError.Schema.IndexAlreadyExists",
    "Neo.ClientError.Schema.EquivalentSchemaRuleAlreadyExists",
)

_DDL: Final = (
    "CREATE INDEX am_ix_entity_key IF NOT EXISTS "
    "FOR (n:Entity) ON (n.tenant, n.graph_uuid, n.uuid)",
    "CREATE INDEX am_ix_episodic_key IF NOT EXISTS "
    "FOR (n:Episodic) ON (n.tenant, n.graph_uuid, n.uuid)",
    "CREATE INDEX am_ix_claim_key IF NOT EXISTS "
    "FOR (n:Claim) ON (n.tenant, n.graph_uuid, n.uuid)",
    "CREATE INDEX am_ix_meta_key IF NOT EXISTS "
    "FOR (n:ProjectionMeta) ON (n.tenant, n.graph_uuid, n.uuid)",
    "CREATE INDEX am_ix_relates_to_key IF NOT EXISTS "
    "FOR ()-[r:RELATES_TO]-() ON (r.tenant, r.graph_uuid, r.uuid)",
    "CREATE INDEX am_ix_mentions_key IF NOT EXISTS "
    "FOR ()-[r:MENTIONS]-() ON (r.tenant, r.graph_uuid, r.uuid)",
    "CREATE FULLTEXT INDEX am_ft_entity IF NOT EXISTS "
    "FOR (n:Entity) ON EACH [n.name, n.summary]",
    "CREATE FULLTEXT INDEX am_ft_episodic IF NOT EXISTS "
    "FOR (n:Episodic) ON EACH [n.content]",
    "CREATE FULLTEXT INDEX am_ft_claim IF NOT EXISTS FOR (n:Claim) ON EACH [n.fact]",
    "CREATE FULLTEXT INDEX am_ft_relates_to IF NOT EXISTS "
    "FOR ()-[r:RELATES_TO]-() ON EACH [r.name, r.fact]",
)
"""Schema statements. Indexes belong to the database and serve every graph."""

_INDEX_NAMES: Final = (
    "am_ix_entity_key",
    "am_ix_episodic_key",
    "am_ix_claim_key",
    "am_ix_meta_key",
    "am_ix_relates_to_key",
    "am_ix_mentions_key",
    "am_ft_entity",
    "am_ft_episodic",
    "am_ft_claim",
    "am_ft_relates_to",
)

_DELETE_CYPHER: Final = {
    "entity": "MATCH (n:Entity {tenant: $tenant, graph_uuid: $graph_uuid, "
    "uuid: $uuid}) DETACH DELETE n",
    "node": "MATCH (n:Entity {tenant: $tenant, graph_uuid: $graph_uuid, "
    "uuid: $uuid}) DETACH DELETE n",
    "episode": "MATCH (n:Episodic {tenant: $tenant, graph_uuid: $graph_uuid, "
    "uuid: $uuid}) DETACH DELETE n",
    "claim": "MATCH (n:Claim {tenant: $tenant, graph_uuid: $graph_uuid, uuid: $uuid}) "
    "DETACH DELETE n",
    "fact": "MATCH ()-[r:RELATES_TO {tenant: $tenant, graph_uuid: $graph_uuid, "
    "uuid: $uuid}]->() DELETE r",
    "edge": "MATCH ()-[r:RELATES_TO {tenant: $tenant, graph_uuid: $graph_uuid, "
    "uuid: $uuid}]->() DELETE r",
}


def _strip_nul(value: Any) -> Any:
    """Remove NUL characters, which Neo4j rejects in strings."""
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, dict):
        return {key: _strip_nul(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_strip_nul(item) for item in value]
    return value


def _storable(value: Any) -> bool:
    """Return whether Neo4j stores a value as a property.

    Neo4j stores scalars and lists of one scalar type. Maps, nulls inside lists
    and mixed lists are rejected, so such values stay only in the JSON copy.
    """
    if isinstance(value, _SCALARS):
        return True
    if not isinstance(value, list):
        return False
    kinds = {type(item) for item in value}
    return len(kinds) <= 1 and kinds <= {str, bool, int, float}


def _attribute_properties(attributes: dict[str, Any]) -> dict[str, Any]:
    """Flatten attributes into a JSON copy and one property per storable key."""
    properties: dict[str, Any] = {"attributes": json.dumps(attributes, sort_keys=True)}
    for key, value in attributes.items():
        if _SAFE_KEY.fullmatch(key) and _storable(value):
            properties[f"attr_{key}"] = value
    return properties


def _metadata_properties(metadata: dict[str, Any]) -> dict[str, Any]:
    """Flatten metadata into a JSON copy and one list property per storable key."""
    properties: dict[str, Any] = {"metadata": json.dumps(metadata, sort_keys=True)}
    for key, value in metadata.items():
        if not _SAFE_KEY.fullmatch(key):
            continue
        listed = value if isinstance(value, list) else [value]
        if _storable(listed):
            properties[f"meta_{key}"] = listed
    return properties


def _vector(vectors: dict[str, list[float]], text: str) -> list[float] | None:
    """Return the stored embedding of a text, or None to clear it."""
    return vectors.get(ContentHash.of(text))


def _node_properties(
    key: GraphKey, uuid: str, properties: dict[str, Any]
) -> dict[str, Any]:
    """Return the full property map of a node or edge.

    Assigning this map replaces every property, so properties that a later
    write no longer sets are removed. Null values are dropped.
    """
    stored = {
        "tenant": key.tenant,
        "graph_uuid": key.graph_uuid,
        "uuid": uuid,
        **properties,
    }
    return {name: value for name, value in stored.items() if value is not None}


class Neo4jProjection(Projection):
    """Stores projection operations in one shared Neo4j database.

    Nodes and relationships carry ``tenant`` and ``graph_uuid`` next to their
    ``uuid``. MERGE and MATCH use all three, so two graphs can hold the same
    identifiers.
    """

    def __init__(self, driver: GraphDriver, *, model: str) -> None:
        """Create an adapter for one embedding model.

        Args:
            driver: Driver that runs the statements.
            model: Embedding model configured for the client. A graph created
                with another model is refused.
        """
        self._driver = driver
        self._model = model
        self._server_checked = False
        self._indexes_ready = False

    async def ensure_graph(self, key: GraphKey, dimensions: int) -> None:
        """Record the embedding metadata of a graph and create the shared indexes.

        Args:
            key: Tenant and graph identifiers.
            dimensions: Width of vectors stored in the graph.

        Raises:
            ConfigurationError: The graph was created with another model or
                vector width, or the server is older than the supported version.
        """
        await self._check_server()
        rows = await self._driver.query(
            key,
            "MERGE (m:ProjectionMeta {tenant: $tenant, graph_uuid: $graph_uuid, "
            "uuid: $uuid}) "
            "ON CREATE SET m.model = $model, m.dimensions = $dimensions "
            "RETURN m.model AS model, m.dimensions AS dimensions",
            {"uuid": META_UUID, "model": self._model, "dimensions": dimensions},
        )
        if rows:
            stored_model = rows[0]["model"]
            stored_dimensions = int(rows[0]["dimensions"])
            if stored_model != self._model or stored_dimensions != dimensions:
                raise ConfigurationError(
                    f"graph {key.graph_name} uses embedding model {stored_model!r} "
                    f"with {stored_dimensions} dimensions, expected {self._model!r} "
                    f"with {dimensions}",
                )
        if not self._indexes_ready:
            await self._create_indexes(key)
            self._indexes_ready = True

    async def _check_server(self) -> None:
        """Refuse a server older than the supported major version, once."""
        if self._server_checked:
            return
        version = await self._driver.server_version()
        major = int(version.split(".", 1)[0])
        if major < MIN_SERVER_MAJOR:
            raise ConfigurationError(
                f"Neo4j {version} is older than the supported {MIN_SERVER_MAJOR}.x"
            )
        self._server_checked = True

    async def _create_indexes(self, key: GraphKey) -> None:
        """Create the schema statements and wait until every index is online."""
        for statement in _DDL:
            try:
                await self._driver.auto_commit(key, statement)
            except Neo4jError as error:
                if error.code not in _ALREADY_EXISTS_CODES:
                    raise
        deadline = time.monotonic() + INDEX_WAIT_S
        while True:
            rows = await self._driver.auto_commit(
                key, "SHOW INDEXES YIELD name, state RETURN name, state"
            )
            states = {row["name"]: row["state"] for row in rows}
            pending = [name for name in _INDEX_NAMES if states.get(name) != "ONLINE"]
            if not pending:
                return
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "Neo4j indexes not online after wait: " + ", ".join(pending)
                )
            await asyncio.sleep(INDEX_POLL_S)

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
        for op in ops:
            if isinstance(op, UpsertEntity):
                await self._upsert_entity(key, op, vectors)
            elif isinstance(op, UpsertEpisode):
                await self._upsert_episode(key, op, vectors)
            elif isinstance(op, UpsertClaim):
                await self._upsert_claim(key, op, vectors)
            elif isinstance(op, UpsertFact):
                await self._upsert_fact(key, op, vectors)
            elif isinstance(op, Delete):
                await self._delete(key, op)

    async def drop_graph(self, key: GraphKey) -> None:
        """Delete the nodes and relationships of one graph in batches.

        Indexes belong to the database and are kept for the other graphs.

        Args:
            key: Tenant and graph identifiers.
        """
        await self._driver.auto_commit(
            key,
            "MATCH (n) WHERE n.tenant = $tenant AND n.graph_uuid = $graph_uuid "
            "CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 1000 ROWS",
        )

    async def _upsert_entity(
        self, key: GraphKey, op: UpsertEntity, vectors: dict[str, list[float]]
    ) -> None:
        """Project an entity as an Entity node."""
        properties = _node_properties(
            key,
            op.uuid,
            {
                "name": op.name,
                "summary": op.summary,
                "labels": list(op.labels),
                "is_user": op.is_user,
                "created_at": op.created_at,
                **_attribute_properties(op.attributes),
                **_metadata_properties(op.metadata),
                "name_embedding": _vector(vectors, op.name),
            },
        )
        await self._driver.query(
            key,
            "MERGE (n:Entity {tenant: $tenant, graph_uuid: $graph_uuid, uuid: $uuid}) "
            "SET n = $props",
            {"uuid": op.uuid, "props": _strip_nul(properties)},
        )
        label_query = "SET n:User" if op.is_user else "REMOVE n:User"
        await self._driver.query(
            key,
            "MATCH (n:Entity {tenant: $tenant, graph_uuid: $graph_uuid, uuid: $uuid}) "
            + label_query,
            {"uuid": op.uuid},
        )

    async def _upsert_episode(
        self, key: GraphKey, op: UpsertEpisode, vectors: dict[str, list[float]]
    ) -> None:
        """Project an episode as an Episodic node and its MENTIONS edges."""
        properties = _node_properties(
            key,
            op.uuid,
            {
                "content": op.content,
                "source": op.source,
                "source_description": op.source_description,
                "document_id": op.document_id,
                "reference_time": op.reference_time,
                "source_id": op.source_id,
                "source_class": op.source_class,
                "created_at": op.created_at,
                **_metadata_properties(op.metadata),
                "content_embedding": _vector(vectors, op.content),
            },
        )
        await self._driver.query(
            key,
            "MERGE (n:Episodic {tenant: $tenant, graph_uuid: $graph_uuid, "
            "uuid: $uuid}) SET n = $props",
            {"uuid": op.uuid, "props": _strip_nul(properties)},
        )
        # Every episode op carries the complete mention list, so edges that the
        # list no longer names are removed before the list is written.
        await self._driver.query(
            key,
            "MATCH (:Episodic {tenant: $tenant, graph_uuid: $graph_uuid, "
            "uuid: $episode})-[m:MENTIONS]->() DELETE m",
            {"episode": op.uuid},
        )
        if not op.mentions:
            return
        await self._driver.query(
            key,
            "UNWIND $mentions AS mention "
            "MATCH (e:Episodic {tenant: $tenant, graph_uuid: $graph_uuid, "
            "uuid: $episode}) "
            "MATCH (n:Entity {tenant: $tenant, graph_uuid: $graph_uuid, "
            "uuid: mention.entity}) "
            "MERGE (e)-[m:MENTIONS {tenant: $tenant, graph_uuid: $graph_uuid, "
            "uuid: mention.uuid}]->(n) "
            "SET m.name = mention.name",
            {
                "episode": op.uuid,
                "mentions": _strip_nul(
                    [
                        {
                            "uuid": mention.uuid,
                            "entity": mention.entity_uuid,
                            "name": mention.name,
                        }
                        for mention in op.mentions
                    ]
                ),
            },
        )

    async def _upsert_claim(
        self, key: GraphKey, op: UpsertClaim, vectors: dict[str, list[float]]
    ) -> None:
        """Project a claim as a Claim node."""
        properties = _node_properties(
            key,
            op.uuid,
            {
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
                **_attribute_properties(op.attributes),
                "fact_embedding": _vector(vectors, op.fact),
            },
        )
        await self._driver.query(
            key,
            "MERGE (n:Claim {tenant: $tenant, graph_uuid: $graph_uuid, uuid: $uuid}) "
            "SET n = $props",
            {"uuid": op.uuid, "props": _strip_nul(properties)},
        )

    async def _upsert_fact(
        self, key: GraphKey, op: UpsertFact, vectors: dict[str, list[float]]
    ) -> None:
        """Project a fact as a RELATES_TO edge between two entities."""
        properties = _node_properties(
            key,
            op.uuid,
            {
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
                **_attribute_properties(op.attributes),
                **_metadata_properties(op.metadata),
                "fact_embedding": _vector(vectors, op.fact),
            },
        )
        # A merge or unmerge moves a fact to other end nodes. Relationship ends
        # cannot change, so the edge at the old ends is removed first.
        await self._driver.query(
            key,
            "MATCH (s:Entity {tenant: $tenant, graph_uuid: $graph_uuid})"
            "-[r:RELATES_TO {tenant: $tenant, graph_uuid: $graph_uuid, uuid: $uuid}]->"
            "(o:Entity {tenant: $tenant, graph_uuid: $graph_uuid}) "
            "WHERE s.uuid <> $source OR o.uuid <> $target DELETE r",
            {"uuid": op.uuid, "source": op.subject_uuid, "target": op.object_uuid},
        )
        await self._driver.query(
            key,
            "MATCH (s:Entity {tenant: $tenant, graph_uuid: $graph_uuid, "
            "uuid: $source}), "
            "(o:Entity {tenant: $tenant, graph_uuid: $graph_uuid, uuid: $target}) "
            "MERGE (s)-[r:RELATES_TO {tenant: $tenant, graph_uuid: $graph_uuid, "
            "uuid: $uuid}]->(o) SET r = $props",
            _strip_nul(
                {
                    "source": op.subject_uuid,
                    "target": op.object_uuid,
                    "uuid": op.uuid,
                    "props": properties,
                }
            ),
        )

    async def _delete(self, key: GraphKey, op: Delete) -> None:
        """Remove a projected node or edge by UUID."""
        cypher = _DELETE_CYPHER.get(op.kind)
        if cypher is None:
            raise ValueError(f"unknown projection delete kind: {op.kind!r}")
        await self._driver.query(key, cypher, {"uuid": op.uuid})
