"""Share the resumable steps of a claimed task that changes one graph."""

from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from ontogr_mem.ingestion.lease import (
    GraphWriterLease,
    TaskLeaseLostError,
    WriterLeaseLostError,
)
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.records import ClaimedTask
from ontogr_mem.models.tasks import ErrorBody, TaskResult
from ontogr_mem.projection.projector import OutboxProjector
from ontogr_mem.request_context import current_context


class GraphTaskSession:
    """Track one claimed task through its commit, projection and completion.

    The task row stores the last completed stage and its payload, so a task that
    is claimed again continues after that stage.

    Attributes:
        key: Graph the task changes.
        task_uuid: Identifier of the claimed task.
        stage: Last completed stage, or None for a task that has not run.
        payload: Task input and the saved output of completed stages.
    """

    TASK_TTL_SECONDS = 30.0

    def __init__(
        self,
        memory_store: MemoryStore,
        projector: OutboxProjector,
        claimed: ClaimedTask,
    ) -> None:
        """Open the session of a claimed graph task.

        Raises:
            ValueError: The task has no graph.
        """
        if claimed.graph_uuid is None:
            raise ValueError(f"A {claimed.task.type} task needs a graph.")
        self.key = GraphKey(claimed.tenant, claimed.graph_uuid)
        self.task_uuid = claimed.task.uuid
        self.stage = claimed.stage
        self.payload: dict[str, Any] = dict(claimed.payload)
        self._owner = claimed.owner
        self._memory_store = memory_store
        self._projector = projector
        self._writer: GraphWriterLease | None = None

    @property
    def holds_writer(self) -> bool:
        """Report whether this session is inside a held writer lease."""
        return self._writer is not None

    @property
    def committed_result(self) -> TaskResult | None:
        """Return the result saved by the commit stage, if the task committed."""
        result = self.payload.get("result")
        return None if result is None else TaskResult.model_validate(result)

    def require_task_lease(self, transaction: MemoryStoreTransaction) -> None:
        """Fail the caller's transaction unless this worker still owns the task.

        Raises:
            TaskLeaseLostError: The lease expired or another worker claimed it.
        """
        if not transaction.heartbeat_task(
            self.task_uuid, self._owner, self.TASK_TTL_SECONDS
        ):
            raise TaskLeaseLostError(f"Task {self.task_uuid} lease is lost.")

    def require_writer(self, transaction: MemoryStoreTransaction) -> None:
        """Fail the caller's transaction unless the graph writer lease is current.

        Raises:
            WriterLeaseLostError: The session does not hold the graph.
        """
        if self._writer is None:
            raise WriterLeaseLostError("The graph writer lease is not held.")
        self._writer.require_current(transaction)

    def require_current(self, transaction: MemoryStoreTransaction) -> None:
        """Fail unless this task and its graph writer leases are current."""
        self.require_task_lease(transaction)
        self.require_writer(transaction)

    @asynccontextmanager
    async def writer_lease(self, *, wait: bool = False) -> AsyncGenerator[bool, None]:
        """Hold the graph writer lease.

        Without ``wait``, a busy graph yields False and releases the task so that
        it is claimed again.
        """
        lease = GraphWriterLease(
            self._memory_store, self.key.graph_uuid, owner=self._owner, wait=wait
        )
        async with lease as held:
            self._writer = lease if held else None
            if not held:
                await self.release()
            try:
                yield held
            finally:
                self._writer = None

    async def release(self) -> None:
        """Give up the task so the worker can claim it again."""
        await self._memory_store.write(
            lambda transaction: transaction.release_task(self.task_uuid, self._owner)
        )

    async def save_stage(self, stage: str, **outputs: Any) -> None:
        """Record a completed stage and add its outputs to the payload."""
        payload = self.payload | outputs

        def save(transaction: MemoryStoreTransaction) -> None:
            self.require_task_lease(transaction)
            transaction.set_task_stage(self.task_uuid, stage, payload=payload)

        await self._memory_store.write(save)
        self.stage, self.payload = stage, payload

    async def commit(
        self, work: Callable[[MemoryStoreTransaction, datetime], TaskResult]
    ) -> TaskResult:
        """Change the record, bump the graph version and save the result at once.

        Args:
            work: Memory store changes of the task. It receives the commit time.

        Returns:
            The result produced by the changes.
        """
        now = datetime.now(UTC)

        def commit(
            transaction: MemoryStoreTransaction,
        ) -> tuple[TaskResult, dict[str, Any]]:
            self.require_task_lease(transaction)
            self.require_writer(transaction)
            result = work(transaction, now)
            payload = self.payload | {"result": result.model_dump(mode="json")}
            transaction.bump_graph_version(self.key.graph_uuid)
            transaction.set_task_stage(self.task_uuid, "commit", payload=payload)
            return result, payload

        result, self.payload = await self._memory_store.write(commit)
        self.stage = "commit"
        return result

    async def project(self) -> None:
        """Apply the graph's pending outbox rows. The writer lease must be held."""
        await self._projector.project(self.key, require_writer=self.require_writer)

    async def finish(
        self, result: TaskResult, *, error: ErrorBody | None = None
    ) -> None:
        """Mark the source episode processed and complete the task.

        Args:
            result: Result reported to the caller. Token and embedding counts of the
                bound request are added to its counts unless the result sets them.
            error: Failure of a step after the commit, which makes the task partial.
        """
        context = current_context()
        if context is not None:
            counts = dict(result.counts or {})
            usage = context.usage
            counts.setdefault("input_tokens", usage.tokens_in)
            counts.setdefault("output_tokens", usage.tokens_out)
            counts.setdefault("embedding_calls", usage.embedding_calls)
            result = result.model_copy(update={"counts": counts})

        def finish(transaction: MemoryStoreTransaction) -> None:
            self.require_task_lease(transaction)
            episode_uuids = set(result.episode_uuids or [])
            if result.episode_uuid is not None:
                episode_uuids.add(result.episode_uuid)
            for episode_uuid in sorted(episode_uuids):
                transaction.mark_episode_processed(self.key.graph_uuid, episode_uuid)
            transaction.set_task_error(self.task_uuid, error)
            transaction.finish_task(
                self.task_uuid,
                self._owner,
                "succeeded" if error is None else "partial",
                result=result,
                error=error,
            )

        await self._memory_store.write(finish)
