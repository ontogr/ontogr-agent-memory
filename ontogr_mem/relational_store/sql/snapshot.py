"""Build ordered projection operations from the authoritative memory store rows."""

import json
from collections.abc import Callable
from typing import Any

from ontogr_mem.inference.ports import ContentHash
from ontogr_mem.models.records import GraphEmbedding
from ontogr_mem.projection.ops import (
    MentionReference,
    ProjectionOp,
    UpsertClaim,
    UpsertEntity,
    UpsertEpisode,
    UpsertFact,
)


def _metadata_union(
    episode_uuids: list[str], episode_metadata: dict[str, dict[str, Any]]
) -> dict[str, list[Any]]:
    """Union episode metadata into list values in the order of the episodes."""
    metadata: dict[str, list[Any]] = {}
    for episode_uuid in episode_uuids:
        if episode_uuid not in episode_metadata:
            continue
        for key, value in episode_metadata[episode_uuid].items():
            values = metadata.setdefault(key, [])
            for item in value if isinstance(value, list) else [value]:
                if item not in values:
                    values.append(item)
    return metadata


class ProjectionSnapshotRepository:
    """Read one graph's current rows and cached vectors for a rebuild."""

    _connection: Any
    get_graph_embedding: Callable[..., GraphEmbedding | None]
    get_embeddings: Callable[..., dict[str, list[float]]]

    def projection_snapshot(
        self, tenant: str, graph_uuid: str
    ) -> tuple[GraphEmbedding | None, list[ProjectionOp], dict[str, list[float]]]:
        """Return embedding settings, current records and cached vectors."""
        embedding = self.get_graph_embedding(tenant, graph_uuid)
        entities = self._snapshot_rows("entities", graph_uuid, "created_at")
        episodes = self._snapshot_rows("episodes", graph_uuid, "created_at")
        claims = self._snapshot_rows("claims", graph_uuid, "recorded_at")
        archived = {
            row["target_uuid"]
            for row in self._connection.execute(
                "SELECT target_uuid FROM archive WHERE graph_uuid=?", (graph_uuid,)
            ).fetchall()
        }
        facts = [
            row
            for row in self._snapshot_rows("facts", graph_uuid, "created_at")
            if row["uuid"] not in archived
        ]
        mentions = self._snapshot_rows("mentions", graph_uuid, "created_at")
        episode_mentions: dict[str, list[MentionReference]] = {}
        for mention in mentions:
            episode_mentions.setdefault(mention["episode_uuid"], []).append(
                MentionReference(
                    mention["uuid"], mention["entity_uuid"], mention["name"]
                )
            )
        episode_metadata = {
            row["uuid"]: json.loads(row["metadata"] or "{}") for row in episodes
        }
        entity_episodes: dict[str, list[str]] = {}
        newest_first = sorted(
            sorted(mentions, key=lambda mention: mention["episode_uuid"]),
            key=lambda mention: mention["created_at"],
            reverse=True,
        )
        for mention in newest_first:
            entity_episodes.setdefault(mention["entity_uuid"], []).append(
                mention["episode_uuid"]
            )
        entity_metadata = {
            row["uuid"]: _metadata_union(
                entity_episodes.get(row["uuid"], []), episode_metadata
            )
            for row in entities
        }
        operations: list[ProjectionOp] = [
            *self._entities(entities, entity_metadata),
            *self._episodes(episodes, episode_mentions),
            *self._claims(claims),
            *self._facts(facts),
        ]
        texts = {
            ContentHash.of(text): text
            for operation in operations
            for text in operation.embedded_texts()
        }
        vectors: dict[str, list[float]] = {}
        if embedding is not None and texts:
            cached = self.get_embeddings(embedding.model, list(texts))
            vectors = {
                text_hash: cached[text_hash]
                for text_hash in texts
                if text_hash in cached
            }
        return embedding, operations, vectors

    def _snapshot_rows(
        self, table: str, graph_uuid: str, order_by: str
    ) -> list[dict[str, Any]]:
        """Return graph rows in a deterministic order."""
        rows = self._connection.execute(
            f"SELECT * FROM {table} WHERE graph_uuid=? ORDER BY {order_by}, uuid",
            (graph_uuid,),
        ).fetchall()
        return [dict(row) for row in rows]

    def _entities(
        self, rows: list[dict[str, Any]], metadata: dict[str, dict[str, list[Any]]]
    ) -> list[ProjectionOp]:
        """Build entity operations with the metadata of their mentioning episodes."""
        return [
            UpsertEntity(
                uuid=row["uuid"],
                name=row["name"],
                labels=json.loads(row["labels"] or "[]"),
                summary=row["summary"],
                attributes=json.loads(row["attributes"] or "{}"),
                metadata=metadata[row["uuid"]],
                is_user=bool(row["is_user"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def _episodes(
        self, rows: list[dict[str, Any]], mentions: dict[str, list[MentionReference]]
    ) -> list[ProjectionOp]:
        """Build episode operations with their mentions."""
        return [
            UpsertEpisode(
                uuid=row["uuid"],
                content=row["content"],
                source=row["source"],
                source_description=row["source_description"],
                document_id=row["document_id"],
                reference_time=row["reference_time"],
                metadata=json.loads(row["metadata"] or "{}"),
                source_id=row["source_id"],
                source_class=row["source_class"],
                created_at=row["created_at"],
                mentions=mentions.get(row["uuid"], []),
            )
            for row in rows
        ]

    def _claims(self, rows: list[dict[str, Any]]) -> list[ProjectionOp]:
        """Build claim operations."""
        return [
            UpsertClaim(
                uuid=row["uuid"],
                fact=row["fact"],
                kind=row["kind"],
                modality=row["modality"],
                subject_uuid=row["subject_uuid"],
                predicate=row["predicate"],
                object_uuid=row["object_uuid"],
                episode_uuid=row["episode_uuid"],
                valid_at=row["valid_at"],
                invalid_at=row["invalid_at"],
                observed_at=row["observed_at"],
                recorded_at=row["recorded_at"],
                source_id=row["source_id"],
                source_class=row["source_class"],
                inferred=bool(row["inferred"]),
                via=json.loads(row["via"] or "[]"),
                attributes=json.loads(row["attributes"] or "{}"),
            )
            for row in rows
        ]

    def _facts(self, rows: list[dict[str, Any]]) -> list[ProjectionOp]:
        """Build fact operations."""
        return [
            UpsertFact(
                uuid=row["uuid"],
                subject_uuid=row["subject_uuid"],
                predicate=row["predicate"],
                object_uuid=row["object_uuid"],
                fact=row["fact"],
                modality=row["modality"],
                valid_at=row["valid_at"],
                invalid_at=row["invalid_at"],
                expired_at=row["expired_at"],
                retired_at=row["retired_at"],
                invalidated_by_episode_uuid=row["invalidated_by_episode_uuid"],
                disputed=bool(row["disputed"]),
                review_reason=row["review_reason"],
                claim_uuids=json.loads(row["claim_uuids"] or "[]"),
                attributes=json.loads(row["attributes"] or "{}"),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]
