"""Queue and run ``graph.consolidate``, and read the stored consolidation report.

A run takes the graph writer lease for a real write. The scores and archive
decisions are computed and stored in one transaction under that lease. Projection
removals of archived edges are then flushed from the outbox. A dry run reads the
same rows, computes the same plan, and writes nothing.
"""

from datetime import UTC, datetime

from pydantic import BaseModel

from ontogr_mem.api.graphs import GraphKeyResolver
from ontogr_mem.governance.consolidation_plan import ConsolidationPlan, plan_run
from ontogr_mem.governance.consolidation_settings import ConsolidationSettings
from ontogr_mem.ingestion.lease import GraphWriterLease, TaskLeaseLostError
from ontogr_mem.ingestion.session import GraphTaskSession
from ontogr_mem.ingestion.submission import WriteRequest
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey, IdentifierValidator
from ontogr_mem.models.consolidation import ConsolidationReport
from ontogr_mem.models.records import ClaimedTask
from ontogr_mem.models.tasks import Task, TaskResult
from ontogr_mem.projection.ports import Projection
from ontogr_mem.projection.projector import OutboxProjector
from ontogr_mem.projection.records import OutboxBatch


CONSOLIDATE_TASK = "graph.consolidate"


class ConsolidationPayload(BaseModel):
    """Task input of ``graph.consolidate``.

    Attributes:
        graph_uuid: Graph to consolidate.
        dry_run: Compute the run without writing scores or archive rows.
    """

    graph_uuid: str
    dry_run: bool


class ConsolidationService:
    """Queue consolidation runs and read the stored report of a graph."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        keys: GraphKeyResolver,
    ) -> None:
        """Bind the service to one tenant's memory store."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = keys

    async def consolidate(self, graph_uuid: str, *, dry_run: bool = True) -> Task:
        """Queue one consolidation run of a graph.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            dry_run: Compute the run and report it without changing any row.

        Returns:
            The queued task. Its result holds the named counts of the run.

        Raises:
            InvalidIdentifierError: The graph identifier is malformed.
            NotFoundError: The graph does not exist in the tenant.
        """
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        payload = ConsolidationPayload(graph_uuid=key.graph_uuid, dry_run=dry_run)
        arguments = payload.model_dump(mode="json")
        request = WriteRequest(self._tenant, CONSOLIDATE_TASK, arguments)
        return await self._memory_store.write(
            lambda transaction: request.insert_task(
                transaction, key.graph_uuid, arguments
            )
        )

    async def report(self, graph_uuid: str) -> ConsolidationReport:
        """Return the stored importance scores and archived facts of a graph.

        Raises:
            InvalidIdentifierError: The graph identifier is malformed.
            NotFoundError: The graph does not exist in the tenant.
        """
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")

        def read(transaction: MemoryStoreTransaction) -> ConsolidationReport:
            key = self._keys.resolve(transaction, identifier)
            return ConsolidationReport(
                graph_uuid=key.graph_uuid,
                scores=transaction.importance_scores(key.graph_uuid),
                archived=transaction.archived_items(key.graph_uuid),
            )

        return await self._memory_store.read(read)


class ConsolidationProcessor:
    """Run a queued consolidation: score, archive, then report the counts."""

    def __init__(
        self,
        memory_store: MemoryStore,
        projection: Projection,
        settings: ConsolidationSettings,
    ) -> None:
        """Bind the processor to the memory store, projection and settings."""
        self._memory_store = memory_store
        self._projector = OutboxProjector(memory_store, projection)
        self._settings = settings

    @property
    def task_type(self) -> str:
        """Return the task type this processor runs."""
        return CONSOLIDATE_TASK

    async def process(self, claimed: ClaimedTask) -> None:
        """Run the consolidation and record its result on the task.

        Raises:
            TaskLeaseLostError: The task lease expired during the write.
            WriterLeaseLostError: The graph writer lease expired during the write.
        """
        payload = ConsolidationPayload.model_validate(claimed.payload)
        key = GraphKey(claimed.tenant, payload.graph_uuid)
        if payload.dry_run:
            now = datetime.now(UTC)
            plan = await self._memory_store.read(
                lambda transaction: self._plan(transaction, key, now)
            )
            await self._finish(claimed, plan.counts(applied=False))
            return
        lease = GraphWriterLease(
            self._memory_store,
            key.graph_uuid,
            owner=claimed.owner,
        )
        async with lease as held:
            if not held:
                await self._memory_store.write(
                    lambda transaction: transaction.release_task(
                        claimed.task.uuid, claimed.owner
                    )
                )
                return
            now = datetime.now(UTC)
            plan = await self._memory_store.write(
                lambda transaction: self._apply(transaction, key, claimed, lease, now)
            )
            await self._projector.project(key, require_writer=lease.require_current)
            await self._finish(claimed, plan.counts(applied=True))

    def _plan(
        self, transaction: MemoryStoreTransaction, key: GraphKey, now: datetime
    ) -> ConsolidationPlan:
        """Compute the run from the rows of one graph."""
        return plan_run(
            activity=transaction.item_activity(key.graph_uuid),
            feedback=transaction.feedback_events(key.graph_uuid),
            archived=transaction.archived_fact_uuids(key.graph_uuid),
            now=now,
            settings=self._settings,
        )

    def _apply(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claimed: ClaimedTask,
        lease: GraphWriterLease,
        now: datetime,
    ) -> ConsolidationPlan:
        """Store the scores and archive decisions of the run under the lease."""
        if not transaction.heartbeat_task(
            claimed.task.uuid, claimed.owner, GraphTaskSession.TASK_TTL_SECONDS
        ):
            raise TaskLeaseLostError(f"Task {claimed.task.uuid} lease is lost.")
        lease.require_current(transaction)
        plan = self._plan(transaction, key, now)
        transaction.replace_importance(key.tenant, key.graph_uuid, plan.scores)
        transaction.archive_facts(key.tenant, key.graph_uuid, plan.archive)
        if plan.archive:
            batch = OutboxBatch(transaction, key.graph_uuid)
            for item in plan.archive:
                batch.delete("fact", item.target_uuid)
            batch.append(claimed.task.uuid)
            transaction.bump_graph_version(key.graph_uuid)
        return plan

    async def _finish(self, claimed: ClaimedTask, counts: dict[str, int]) -> None:
        """Mark the task succeeded with the run's counts."""
        result = TaskResult(counts=counts)
        await self._memory_store.write(
            lambda transaction: transaction.finish_task(
                claimed.task.uuid, claimed.owner, "succeeded", result=result
            )
        )
