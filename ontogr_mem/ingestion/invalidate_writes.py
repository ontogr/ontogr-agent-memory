"""Edge invalidation: queued end claims that stop a fact from holding after a time."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel

from ontogr_mem.derivation.apply import SlotFactRefresher
from ontogr_mem.errors import NotFoundError
from ontogr_mem.ingestion.submission import WriteRequest
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey, UUIDFactory
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.models.records import (
    ClaimedTask,
    ClaimRecord,
    EpisodeRecord,
    MentionRecord,
)
from ontogr_mem.models.tasks import Task, TaskResult
from ontogr_mem.projection.records import OutboxBatch


class EdgeInvalidatePayload(BaseModel):
    """Task input of ``graph.edge.invalidate``."""

    edge_uuid: str
    episode_uuid: str
    claim_uuid: str
    invalid_at: datetime
    reason: str | None


class InvalidationWriteService:
    """Queue edge invalidations through the normal task protocol."""

    def __init__(self, memory_store: MemoryStore, tenant: str) -> None:
        """Queue invalidations of one tenant."""
        self._memory_store = memory_store
        self._tenant = tenant

    async def invalidate_edge(
        self,
        graph_uuid: str,
        edge_uuid: str,
        *,
        invalid_at: datetime | None,
        reason: str | None,
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue an end claim for a fact and return the queued task.

        Args:
            graph_uuid: Graph that holds the fact.
            edge_uuid: Fact to end.
            invalid_at: World time at which the fact stops holding, or None for
                the time of the call.
            reason: Explanation stored with the episode and the audit log.
            idempotency_key: Tenant-scoped key that collapses repeated requests.

        Returns:
            The queued task, or the original task for a repeated key.

        Raises:
            NotFoundError: The fact does not exist in the graph.
            IdempotencyConflictError: The key belongs to a different request.
        """
        request = WriteRequest(
            self._tenant,
            EdgeInvalidateWrite.task_type,
            {
                "graph_uuid": graph_uuid,
                "edge_uuid": edge_uuid,
                "invalid_at": None if invalid_at is None else invalid_at.isoformat(),
                "reason": reason,
            },
            idempotency_key=idempotency_key,
        )
        payload = EdgeInvalidatePayload(
            edge_uuid=edge_uuid,
            episode_uuid=UUIDFactory.deterministic(
                self._tenant, graph_uuid, request.unit_id
            ),
            claim_uuid=UUIDFactory.deterministic("claim", request.task_uuid),
            invalid_at=invalid_at or datetime.now(UTC),
            reason=reason,
        )

        def submit(transaction: MemoryStoreTransaction) -> Task:
            existing = request.find_existing(transaction)
            if existing is not None:
                return existing
            if not transaction.get_facts(graph_uuid, [edge_uuid]):
                raise NotFoundError(f"Edge {edge_uuid} does not exist")
            return request.insert_task(
                transaction, graph_uuid, payload.model_dump(mode="json")
            )

        return await self._memory_store.write(submit)


class EdgeInvalidateWrite:
    """Record an end claim in a direct episode and derive the fact again."""

    task_type = "graph.edge.invalidate"

    def embedded_texts(self, claimed: ClaimedTask) -> list[str]:
        """Return no texts: an invalidation creates no new vectors."""
        return []

    def commit(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claimed: ClaimedTask,
        now: datetime,
    ) -> TaskResult:
        """Insert the episode, mentions and end claim, then rederive the slot.

        The end claim carries the fact's value and the invalidation time as its
        valid time. Derivation applies it under the same authority rules as any
        other claim, so a lower-ranked end can open a review item.
        """
        payload = EdgeInvalidatePayload.model_validate(claimed.payload)
        rows = transaction.get_facts(key.graph_uuid, [payload.edge_uuid])
        if not rows:
            raise NotFoundError(f"Edge {payload.edge_uuid} does not exist")
        fact = rows[0]
        content = f"Ended: {fact.fact}"
        if payload.reason is not None:
            content = f"{content}. Reason: {payload.reason}"
        episode = EpisodeRecord(
            uuid=payload.episode_uuid,
            tenant=key.tenant,
            graph_uuid=key.graph_uuid,
            content=content,
            source="fact_triple",
            reference_time=payload.invalid_at,
            source_id=f"episode:{payload.episode_uuid}",
            source_class=SourceClass.UNLABELED,
            processed=True,
            task_uuid=claimed.task.uuid,
            created_at=now,
        )
        transaction.insert_episode(key.tenant, episode)
        entities = transaction.get_entities(
            key.graph_uuid, list(dict.fromkeys([fact.subject_uuid, fact.object_uuid]))
        )
        mentions = [
            MentionRecord(
                uuid=UUIDFactory.deterministic("mention", episode.uuid, entity.uuid),
                graph_uuid=key.graph_uuid,
                episode_uuid=episode.uuid,
                entity_uuid=entity.uuid,
                name=entity.name,
                created_at=now,
            )
            for entity in entities
        ]
        transaction.insert_mentions(mentions)
        claim = ClaimRecord(
            uuid=payload.claim_uuid,
            tenant=key.tenant,
            graph_uuid=key.graph_uuid,
            episode_uuid=episode.uuid,
            subject_uuid=fact.subject_uuid,
            predicate=fact.predicate,
            object_uuid=fact.object_uuid,
            fact=fact.fact,
            kind="end",
            modality="asserted",
            valid_at=payload.invalid_at,
            observed_at=now,
            recorded_at=now,
            source_id=episode.source_id,
            source_class=SourceClass.UNLABELED,
        )
        transaction.insert_claims(key.tenant, [claim])
        changed = SlotFactRefresher().rederive_slot(
            transaction, key, fact.subject_uuid, fact.predicate, now=now
        )
        batch = OutboxBatch(transaction, key.graph_uuid)
        batch.episode(episode, mentions)
        batch.claim(claim)
        for row in changed:
            batch.fact(row)
        batch.append(claimed.task.uuid)
        transaction.append_audit(
            key.tenant,
            key.tenant,
            self.task_type,
            {
                "graph_uuid": key.graph_uuid,
                "edge_uuid": payload.edge_uuid,
                "claim_uuid": claim.uuid,
                "invalid_at": payload.invalid_at.isoformat(),
                "reason": payload.reason,
            },
        )
        return TaskResult(
            episode_uuid=episode.uuid,
            edge_uuid=payload.edge_uuid,
            claim_uuids=[claim.uuid],
        )
