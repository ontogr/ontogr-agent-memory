"""Record the graph projection operations of a memory store transaction."""

from datetime import UTC, datetime
from typing import Any, Literal

from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.models.records import (
    ClaimRecord,
    EntityRecord,
    EpisodeRecord,
    FactRecord,
    MentionRecord,
)
from ontogr_mem.projection.ops import (
    Delete,
    MentionReference,
    ProjectionOp,
    ProjectionOpCodec,
    UpsertClaim,
    UpsertEntity,
    UpsertEpisode,
    UpsertFact,
)


class OutboxBatch:
    """Collect the projection operations that one transaction writes to the outbox."""

    def __init__(self, transaction: MemoryStoreTransaction, graph_uuid: str) -> None:
        """Start an empty batch for one graph in the caller's transaction."""
        self._transaction = transaction
        self._graph_uuid = graph_uuid
        self._ops: list[ProjectionOp] = []
        self._archived: frozenset[str] | None = None

    def entity(self, record: EntityRecord) -> None:
        """Add the upsert of an entity."""
        self._ops.append(
            UpsertEntity(
                uuid=record.uuid,
                name=record.name,
                labels=record.labels,
                summary=record.summary,
                attributes=record.attributes,
                metadata=self._entity_metadata(record.uuid),
                is_user=record.is_user,
                created_at=self._timestamp(record.created_at),
            )
        )

    def episode(self, record: EpisodeRecord, mentions: list[MentionRecord]) -> None:
        """Add the upsert of an episode with its complete list of mentions."""
        self._ops.append(
            UpsertEpisode(
                uuid=record.uuid,
                content=record.content,
                source=record.source,
                source_description=record.source_description,
                document_id=record.document_id,
                reference_time=self._timestamp(record.reference_time),
                metadata=record.metadata,
                source_id=record.source_id,
                source_class=record.source_class,
                created_at=self._timestamp(record.created_at),
                mentions=[
                    MentionReference(item.uuid, item.entity_uuid, item.name)
                    for item in mentions
                ],
            )
        )

    def claim(self, record: ClaimRecord) -> None:
        """Add the upsert of a claim with its report links and validity dates."""
        self._ops.append(
            UpsertClaim(
                uuid=record.uuid,
                fact=record.fact,
                kind=record.kind,
                modality=record.modality,
                subject_uuid=record.subject_uuid,
                predicate=record.predicate,
                object_uuid=record.object_uuid,
                episode_uuid=record.episode_uuid,
                valid_at=self._timestamp(record.valid_at),
                invalid_at=self._timestamp(record.invalid_at),
                observed_at=self._timestamp(record.observed_at),
                recorded_at=self._timestamp(record.recorded_at),
                source_id=record.source_id,
                source_class=record.source_class,
                inferred=record.inferred,
                via=[link.model_dump(mode="json") for link in record.via],
                attributes=record.attributes,
            )
        )

    def fact(self, record: FactRecord) -> None:
        """Add the upsert of a fact unless the fact is archived.

        An archived fact stays out of the projection while later writes rederive it.
        """
        if record.uuid in self._archived_facts():
            return
        self._ops.append(
            UpsertFact(
                uuid=record.uuid,
                subject_uuid=record.subject_uuid,
                predicate=record.predicate,
                object_uuid=record.object_uuid,
                fact=record.fact,
                modality=record.modality,
                valid_at=self._timestamp(record.valid_at),
                invalid_at=self._timestamp(record.invalid_at),
                expired_at=self._timestamp(record.expired_at),
                retired_at=self._timestamp(record.retired_at),
                invalidated_by_episode_uuid=record.invalidated_by_episode_uuid,
                disputed=record.disputed,
                review_reason=record.review_reason,
                claim_uuids=list(record.claim_uuids),
                attributes=record.attributes,
                metadata=self._supporting_metadata(record),
                created_at=self._timestamp(record.created_at),
                updated_at=self._timestamp(record.updated_at),
            )
        )

    def delete(
        self, kind: Literal["entity", "episode", "claim", "fact"], uuid: str
    ) -> None:
        """Add the removal of a projected record."""
        self._ops.append(Delete(kind, uuid))

    def _archived_facts(self) -> frozenset[str]:
        """Return the archived facts of the graph, read once per batch."""
        if self._archived is None:
            self._archived = self._transaction.archived_fact_uuids(self._graph_uuid)
        return self._archived

    def append(self, task_uuid: str) -> None:
        """Write the collected operations to the outbox as one row group."""
        if not self._ops:
            return
        self._transaction.append_outbox(
            self._graph_uuid,
            task_uuid,
            [ProjectionOpCodec.encode(op) for op in self._ops],
        )
        self._ops = []

    def _entity_metadata(self, entity_uuid: str) -> dict[str, Any]:
        """Return the union of metadata over the episodes that mention an entity."""
        episode_uuids = self._transaction.episodes_of_entity(
            self._graph_uuid, entity_uuid
        )
        return self._metadata_union(episode_uuids)

    def _supporting_metadata(self, record: FactRecord) -> dict[str, Any]:
        """Return the union of metadata values over the fact's source episodes."""
        claims = self._transaction.get_claims(
            record.graph_uuid, list(record.claim_uuids)
        )
        episode_uuids = list(dict.fromkeys(claim.episode_uuid for claim in claims))
        return self._metadata_union(episode_uuids)

    def _metadata_union(self, episode_uuids: list[str]) -> dict[str, Any]:
        """Union metadata scalar and array values into list valued entries."""
        metadata: dict[str, list[Any]] = {}
        for episode_uuid in episode_uuids:
            episode = self._transaction.get_episode(self._graph_uuid, episode_uuid)
            if episode is None:
                continue
            for key, value in episode.metadata.items():
                values = metadata.setdefault(key, [])
                for item in value if isinstance(value, list) else [value]:
                    if item not in values:
                        values.append(item)
        return metadata

    @staticmethod
    def _timestamp(value: datetime | None) -> str | None:
        """Format a time in the same sort order as the memory store."""
        if value is None:
            return None
        return value.astimezone(UTC).isoformat(timespec="microseconds")
