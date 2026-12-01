"""Queued deletions: their submission, commit strategies and task processors."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from pydantic import BaseModel, Field

from ontogr_mem.derivation.apply import SlotFactRefresher
from ontogr_mem.errors import InvalidRequestError, NotFoundError
from ontogr_mem.ingestion.session import GraphTaskSession
from ontogr_mem.ingestion.submission import WriteRequest
from ontogr_mem.ingestion.summaries import SummaryRebuilder
from ontogr_mem.ingestion.writes import GraphWrite
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.records import ClaimedTask, ClaimRecord, FactRecord
from ontogr_mem.models.tasks import ErrorBody, Task, TaskResult
from ontogr_mem.projection.ports import Projection
from ontogr_mem.projection.projector import OutboxProjector
from ontogr_mem.projection.records import OutboxBatch


class NodeDeletePayload(BaseModel):
    """Task input of ``graph.node.delete``."""

    node_uuid: str


class EdgeDeletePayload(BaseModel):
    """Task input of ``graph.edge.delete``."""

    edge_uuid: str
    claim_uuids: list[str] = Field(default_factory=list)


class EpisodeDeletePayload(BaseModel):
    """Task input of ``graph.episode.delete``."""

    episode_uuid: str


class PartitionDeletePayload(BaseModel):
    """Task input of a graph or user deletion."""

    graph_uuid: str
    failed_tasks: int = 0
    user_uuid: str | None = None


class DeletionWriteService:
    """Queue permanent deletions through the normal task protocol."""

    def __init__(self, memory_store: MemoryStore, tenant: str) -> None:
        """Queue deletions of one tenant."""
        self._memory_store = memory_store
        self._tenant = tenant

    async def delete_node(
        self, graph_uuid: str, node_uuid: str, *, idempotency_key: str | None = None
    ) -> Task:
        """Queue the removal of an entity, its claims and its facts."""
        request = WriteRequest(
            self._tenant,
            NodeDeleteWrite.task_type,
            {"graph_uuid": graph_uuid, "node_uuid": node_uuid},
            idempotency_key=idempotency_key,
        )
        payload = NodeDeletePayload(node_uuid=node_uuid)
        return await self._memory_store.write(
            lambda transaction: (
                request.find_existing(transaction)
                or request.insert_task(
                    transaction, graph_uuid, payload.model_dump(mode="json")
                )
            )
        )

    async def delete_edge(
        self, graph_uuid: str, edge_uuid: str, *, idempotency_key: str | None = None
    ) -> Task:
        """Queue the removal of a fact's claims and of the corrections behind it.

        A correction that introduced the fact is removed with it, so the statement
        it replaced is believed again. Earlier corrections stay in force.
        """
        request = WriteRequest(
            self._tenant,
            EdgeDeleteWrite.task_type,
            {"graph_uuid": graph_uuid, "edge_uuid": edge_uuid},
            idempotency_key=idempotency_key,
        )

        def submit(transaction: MemoryStoreTransaction) -> Task:
            existing = request.find_existing(transaction)
            if existing is not None:
                return existing
            facts = transaction.get_facts(graph_uuid, [edge_uuid])
            if not facts:
                raise NotFoundError(f"Edge {edge_uuid} does not exist")
            claims = transaction.get_claims(graph_uuid, list(facts[0].claim_uuids))
            episodes = {claim.episode_uuid for claim in claims}
            voids = [
                claim
                for claim in transaction.claims_of_slot(
                    graph_uuid, [facts[0].subject_uuid], facts[0].predicate
                )
                if claim.kind == "void" and claim.episode_uuid in episodes
            ]
            payload = EdgeDeletePayload(
                edge_uuid=edge_uuid,
                claim_uuids=[claim.uuid for claim in (*claims, *voids)],
            )
            return request.insert_task(
                transaction, graph_uuid, payload.model_dump(mode="json")
            )

        return await self._memory_store.write(submit)

    async def delete_episode(
        self, graph_uuid: str, episode_uuid: str, *, idempotency_key: str | None = None
    ) -> Task:
        """Queue the removal of an episode and the claims it supported."""
        request = WriteRequest(
            self._tenant,
            EpisodeDeleteWrite.task_type,
            {"graph_uuid": graph_uuid, "episode_uuid": episode_uuid},
            idempotency_key=idempotency_key,
        )
        payload = EpisodeDeletePayload(episode_uuid=episode_uuid)
        return await self._memory_store.write(
            lambda transaction: (
                request.find_existing(transaction)
                or request.insert_task(
                    transaction, graph_uuid, payload.model_dump(mode="json")
                )
            )
        )

    async def delete_graph(
        self, graph_uuid: str, *, idempotency_key: str | None = None
    ) -> Task:
        """Mark a standard graph deleting, fail its tasks and queue its removal.

        The UUID is looked up inside the write, after the idempotency key is checked,
        so a repeated request still returns its task once the graph is gone.
        """
        request = WriteRequest(
            self._tenant,
            GraphDeleteWrite.task_type,
            {"graph_uuid": graph_uuid},
            idempotency_key=idempotency_key,
        )

        def submit(transaction: MemoryStoreTransaction) -> Task:
            existing = request.find_existing(transaction)
            if existing is not None:
                return existing
            graph = transaction.get_graph(self._tenant, graph_uuid)
            if graph is None and transaction.get_user(self._tenant, graph_uuid) is None:
                raise NotFoundError(f"Graph {graph_uuid} does not exist")
            if graph is None or graph.type == "user":
                raise InvalidRequestError(
                    "Delete the user to remove a user graph.", "graph_uuid"
                )
            failed = transaction.fail_graph_tasks(
                self._tenant, graph.uuid, "graph_deleted"
            )
            transaction.set_graph_deleting(self._tenant, graph.uuid, True)
            payload = PartitionDeletePayload(graph_uuid=graph.uuid, failed_tasks=failed)
            return request.insert_task(
                transaction, graph.uuid, payload.model_dump(mode="json")
            )

        return await self._memory_store.write(submit)

    async def delete_user(
        self, user_uuid: str, *, idempotency_key: str | None = None
    ) -> Task:
        """Mark a user's graph deleting, fail its tasks and queue both removals."""
        request = WriteRequest(
            self._tenant,
            UserDeleteWrite.task_type,
            {"user_uuid": user_uuid},
            idempotency_key=idempotency_key,
        )

        def submit(transaction: MemoryStoreTransaction) -> Task:
            existing = request.find_existing(transaction)
            if existing is not None:
                return existing
            user = transaction.get_user(self._tenant, user_uuid)
            if user is None:
                raise NotFoundError(f"User {user_uuid} does not exist")
            failed = transaction.fail_graph_tasks(
                self._tenant, user.graph_uuid, "graph_deleted"
            )
            transaction.set_graph_deleting(self._tenant, user.graph_uuid, True)
            payload = PartitionDeletePayload(
                graph_uuid=user.graph_uuid,
                failed_tasks=failed,
                user_uuid=user_uuid,
            )
            return request.insert_task(
                transaction, user.graph_uuid, payload.model_dump(mode="json")
            )

        return await self._memory_store.write(submit)


class DeletionCommitter:
    """Collect a delete's memory store changes and the projection ops they require."""

    def __init__(
        self, transaction: MemoryStoreTransaction, key: GraphKey, now: datetime
    ) -> None:
        """Bind one delete commit to its transaction and graph."""
        self._transaction = transaction
        self._key = key
        self._now = now
        self._batch = OutboxBatch(transaction, key.graph_uuid)
        self._slots: set[tuple[str, str]] = set()

    def claims(self, claims: Iterable[ClaimRecord]) -> None:
        """Delete claims permanently and remember the slots they touched."""
        uuids: list[str] = []
        for claim in claims:
            uuids.append(claim.uuid)
            self._slots.add((claim.subject_uuid, claim.predicate))
            self._batch.delete("claim", claim.uuid)
        self._transaction.delete_claims(self._key.graph_uuid, uuids)

    def episodes(self, uuids: list[str]) -> None:
        """Delete episodes and their mentions from the memory store and projection."""
        for uuid in uuids:
            self._transaction.delete_episode(self._key.graph_uuid, uuid)
            self._batch.delete("episode", uuid)
        self._transaction.delete_lessons_citing(self._key.graph_uuid, uuids)

    def entities(self, uuids: list[str]) -> None:
        """Delete entities and their references from the memory store and projection."""
        for uuid in uuids:
            self._transaction.delete_entity(self._key.graph_uuid, uuid)
            self._batch.delete("entity", uuid)
        self._transaction.delete_consolidation_targets(self._key.graph_uuid, uuids)

    def facts(self, facts: Iterable[FactRecord]) -> None:
        """Delete facts with their history and reviews."""
        uuids = [fact.uuid for fact in facts]
        for uuid in uuids:
            self._batch.delete("fact", uuid)
        self._transaction.delete_facts(self._key.graph_uuid, uuids)
        self._transaction.delete_consolidation_targets(self._key.graph_uuid, uuids)

    def rederive(self, *, skip_subjects: frozenset[str] = frozenset()) -> None:
        """Derive every touched slot again and project the changed facts."""
        for subject, predicate in sorted(self._slots):
            if subject in skip_subjects:
                continue
            if not self._transaction.get_entities(self._key.graph_uuid, [subject]):
                continue
            changed = SlotFactRefresher().rederive_slot(
                self._transaction,
                self._key,
                subject,
                predicate,
                now=self._now,
            )
            for fact in changed:
                self._batch.fact(fact)

    def drop_unsupported_facts(self) -> None:
        """Delete facts whose supporting claims no longer exist."""
        unsupported = [
            fact
            for fact in self._transaction.all_facts(self._key.graph_uuid)
            if not self._transaction.get_claims(
                self._key.graph_uuid, list(fact.claim_uuids)
            )
        ]
        self.facts(unsupported)

    def append(self, task_uuid: str) -> None:
        """Write the collected operations to the outbox."""
        self._batch.append(task_uuid)

    @property
    def now(self) -> datetime:
        """Return the commit time shared by every change in this delete."""
        return self._now


class NodeDeleteWrite:
    """Remove an entity, its claims and the facts that depended on them."""

    task_type = "graph.node.delete"

    def embedded_texts(self, claimed: ClaimedTask) -> list[str]:
        """Return no texts: a delete creates no new vectors."""
        return []

    def commit(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claimed: ClaimedTask,
        now: datetime,
    ) -> TaskResult:
        """Delete the node's claims and facts while keeping its episodes."""
        payload = NodeDeletePayload.model_validate(claimed.payload)
        node_uuid = payload.node_uuid
        entities = transaction.get_entities(key.graph_uuid, [node_uuid])
        if not entities:
            raise NotFoundError(f"Node {node_uuid} does not exist")
        if entities[0].is_user:
            raise InvalidRequestError(
                "The user node is removed when its user is deleted.", "node_uuid"
            )
        claims = transaction.claims_about_entity(key.graph_uuid, node_uuid)
        facts = [
            fact
            for fact in transaction.all_facts(key.graph_uuid)
            if node_uuid in (fact.subject_uuid, fact.object_uuid)
        ]
        committer = DeletionCommitter(transaction, key, now)
        committer.claims(claims)
        committer.rederive(skip_subjects=frozenset({node_uuid}))
        committer.facts(facts)
        committer.entities([node_uuid])
        committer.append(claimed.task.uuid)
        return TaskResult(
            node_uuids=[node_uuid],
            claim_uuids=[claim.uuid for claim in claims],
            counts={"claims": len(claims), "facts": len(facts)},
        )


class EdgeDeleteWrite:
    """Remove one statement's claims and derive its slot again."""

    task_type = "graph.edge.delete"

    def embedded_texts(self, claimed: ClaimedTask) -> list[str]:
        """Return no texts: a delete creates no new vectors."""
        return []

    def commit(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claimed: ClaimedTask,
        now: datetime,
    ) -> TaskResult:
        """Delete the edge's claims, including markers that voided earlier facts."""
        payload = EdgeDeletePayload.model_validate(claimed.payload)
        fact = transaction.get_facts(key.graph_uuid, [payload.edge_uuid])
        if not fact:
            raise NotFoundError(f"Edge {payload.edge_uuid} does not exist")
        claims = transaction.get_claims(key.graph_uuid, payload.claim_uuids)
        committer = DeletionCommitter(transaction, key, now)
        committer.claims(claims)
        committer.rederive()
        committer.drop_unsupported_facts()
        committer.append(claimed.task.uuid)
        return TaskResult(
            edge_uuid=payload.edge_uuid,
            claim_uuids=[claim.uuid for claim in claims],
            counts={"claims": len(claims)},
        )


class EpisodeDeleteWrite:
    """Remove an episode and every claim and entity left without support."""

    task_type = "graph.episode.delete"

    def embedded_texts(self, claimed: ClaimedTask) -> list[str]:
        """Return no texts: a delete creates no new vectors."""
        return []

    def commit(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claimed: ClaimedTask,
        now: datetime,
    ) -> TaskResult:
        """Delete the episode, rederive its slots and drop unsupported entities."""
        payload = EpisodeDeletePayload.model_validate(claimed.payload)
        if transaction.get_episode(key.graph_uuid, payload.episode_uuid) is None:
            raise NotFoundError(f"Episode {payload.episode_uuid} does not exist")
        claims = transaction.claims_of_episode(key.graph_uuid, payload.episode_uuid)
        committer = DeletionCommitter(transaction, key, now)
        committer.claims(claims)
        committer.episodes([payload.episode_uuid])
        committer.rederive()
        committer.drop_unsupported_facts()
        unsupported = transaction.entities_without_support(key.graph_uuid)
        committer.entities(unsupported)
        committer.append(claimed.task.uuid)
        return TaskResult(
            episode_uuid=payload.episode_uuid,
            claim_uuids=[claim.uuid for claim in claims],
            counts={"claims": len(claims), "entities": len(unsupported)},
        )


class GraphDeleteWrite:
    """Remove all memory store rows of a standard graph."""

    task_type = "graph.delete"

    def embedded_texts(self, claimed: ClaimedTask) -> list[str]:
        """Return no texts: a delete creates no new vectors."""
        return []

    def commit(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claimed: ClaimedTask,
        now: datetime,
    ) -> TaskResult:
        """Delete the graph's records after its tasks have been failed."""
        payload = PartitionDeletePayload.model_validate(claimed.payload)
        transaction.delete_graph(key.tenant, key.graph_uuid)
        return TaskResult(counts={"tasks_failed": payload.failed_tasks})


class UserDeleteWrite:
    """Remove a user and the graph that held its memory."""

    task_type = "user.delete"

    def embedded_texts(self, claimed: ClaimedTask) -> list[str]:
        """Return no texts: a delete creates no new vectors."""
        return []

    def commit(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claimed: ClaimedTask,
        now: datetime,
    ) -> TaskResult:
        """Delete the user's graph and profile."""
        payload = PartitionDeletePayload.model_validate(claimed.payload)
        user_uuid = payload.user_uuid or ""
        transaction.delete_user(key.tenant, user_uuid)
        return TaskResult(counts={"tasks_failed": payload.failed_tasks})


class PartitionDeleteProcessor:
    """Commit a partition delete and drop its projection after the commit."""

    def __init__(
        self, memory_store: MemoryStore, projection: Projection, write: GraphWrite
    ) -> None:
        """Bind one deletion strategy to the memory store and projection."""
        self._memory_store = memory_store
        self._projection = projection
        self._write = write

    @property
    def task_type(self) -> str:
        """Return the task type of the deletion."""
        return self._write.task_type

    async def process(self, claimed: ClaimedTask) -> None:
        """Run the claimed deletion from its last completed stage."""
        session = GraphTaskSession(
            self._memory_store,
            OutboxProjector(self._memory_store, self._projection),
            claimed,
        )
        async with session.writer_lease() as held:
            if not held:
                return
            result = session.committed_result
            if result is None:
                result = await session.commit(
                    lambda transaction, now: self._write.commit(
                        transaction, session.key, claimed, now
                    )
                )
            await self._memory_store.write(
                lambda transaction: transaction.delete_graph_state(
                    session.key.graph_uuid
                )
            )
            await self._projection.drop_graph(session.key)
            await session.finish(result)


class EpisodeDeleteProcessor:
    """Commit an episode delete, then rebuild summaries from remaining episodes."""

    def __init__(
        self,
        memory_store: MemoryStore,
        projector: OutboxProjector,
        write: EpisodeDeleteWrite,
        summaries: SummaryRebuilder,
    ) -> None:
        """Bind the deletion to its summary rebuilder."""
        self._memory_store = memory_store
        self._projector = projector
        self._write = write
        self._summaries = summaries

    @property
    def task_type(self) -> str:
        """Return the task type of an episode deletion."""
        return self._write.task_type

    async def process(self, claimed: ClaimedTask) -> None:
        """Run the claimed deletion and keep old summaries if enrichment fails."""
        session = GraphTaskSession(self._memory_store, self._projector, claimed)
        async with session.writer_lease() as held:
            if not held:
                return
            result = session.committed_result
            if result is None:
                result = await session.commit(
                    lambda transaction, now: self._write.commit(
                        transaction, session.key, claimed, now
                    )
                )
            await session.project()
            payload = EpisodeDeletePayload.model_validate(claimed.payload)
            try:
                await self._summaries.rebuild_after_delete(
                    session, payload.episode_uuid
                )
            except Exception as error:
                await session.finish(
                    result,
                    error=ErrorBody(code="enrichment_failed", message=str(error)),
                )
                return
            await session.finish(result)
