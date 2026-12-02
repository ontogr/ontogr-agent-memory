"""Claim eligible tasks, renew leases, and dispatch resumable work."""

import asyncio
import logging
from collections.abc import Iterable
from typing import Protocol
from uuid import uuid4

from ontogr_mem.errors import MergeBlockedError
from ontogr_mem.ingestion.input_errors import InputDeletedError
from ontogr_mem.ingestion.lease import TaskLeaseLostError, WriterLeaseLostError
from ontogr_mem.ingestion.session import GraphTaskSession
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.records import ClaimedTask
from ontogr_mem.models.tasks import ErrorBody
from ontogr_mem.observability import NoOpTracer, SpanName, Tracer, open_span
from ontogr_mem.request_context import RequestContext, bind_context


_LOGGER = logging.getLogger(__name__)


class TaskProcessor(Protocol):
    """Run the claimed tasks of one task type."""

    @property
    def task_type(self) -> str:
        """Return the task type this processor runs."""
        ...

    async def process(self, claimed: ClaimedTask) -> None:
        """Run a claimed task from its last completed stage."""
        ...


class TaskWorker:
    """Run queued tasks in a fixed number of concurrent slots."""

    TASK_TTL_SECONDS = GraphTaskSession.TASK_TTL_SECONDS
    POLL_SECONDS = 0.25

    def __init__(
        self,
        memory_store: MemoryStore,
        processors: Iterable[TaskProcessor],
        *,
        tenant: str | None,
        concurrency: int,
        tracer: Tracer | None = None,
    ) -> None:
        """Configure a worker.

        Args:
            memory_store: Memory store that holds the task queue.
            processors: One processor for each task type the worker claims.
            tenant: Tenant whose tasks are claimed, or None for every tenant.
            concurrency: Number of tasks that run at the same time.
            tracer: Tracer that opens one span per claimed task, or None.
        """
        self._memory_store = memory_store
        self._processors = {processor.task_type: processor for processor in processors}
        self._tenant = tenant
        self._concurrency = concurrency
        self._tracer = tracer if tracer is not None else NoOpTracer()

    async def run(self) -> None:
        """Claim and run tasks until the caller cancels the worker."""
        async with asyncio.TaskGroup() as slots:
            for _ in range(self._concurrency):
                slots.create_task(self._run_slot())

    async def _run_slot(self) -> None:
        """Keep one task slot busy until the worker is cancelled."""
        owner = str(uuid4())
        task_types = set(self._processors)
        while True:
            try:
                claimed = await self._memory_store.write(
                    lambda transaction: transaction.claim_task(
                        owner,
                        self.TASK_TTL_SECONDS,
                        tenant=self._tenant,
                        types=task_types,
                    )
                )
            except Exception:
                _LOGGER.warning("Memory task claim failed", exc_info=True)
                await asyncio.sleep(self.POLL_SECONDS)
                continue
            if claimed is None:
                await asyncio.sleep(self.POLL_SECONDS)
                continue
            try:
                await self._run_claim(claimed)
            except asyncio.CancelledError:
                await self._memory_store.write(
                    lambda transaction, task_uuid=claimed.task.uuid: (
                        transaction.release_task(task_uuid, owner)
                    )
                )
                raise
            except (TaskLeaseLostError, WriterLeaseLostError):
                continue
            except MergeBlockedError:
                await self._record_failure(claimed, code="merge_blocked")
            except InputDeletedError as error:
                await self._record_failure(claimed, code=error.code)
            except Exception:
                _LOGGER.warning(
                    "Memory task %s failed during processing",
                    claimed.task.uuid,
                    exc_info=True,
                )
                await self._record_failure(claimed)
                await asyncio.sleep(self.POLL_SECONDS)

    async def _run_claim(self, claimed: ClaimedTask) -> None:
        """Run the task and stop it if its lease is lost."""
        processor = self._processors[claimed.task.type]
        context = RequestContext(principal_id=claimed.owner, tenant=claimed.tenant)
        with (
            open_span(self._tracer, SpanName.TASK, type=claimed.task.type),
            bind_context(context),
        ):
            work = asyncio.create_task(processor.process(claimed))
            heartbeat = asyncio.create_task(self._renew_lease(claimed))
            try:
                done, _ = await asyncio.wait(
                    (work, heartbeat), return_when=asyncio.FIRST_COMPLETED
                )
                if work in done:
                    await work
                else:
                    await heartbeat
            finally:
                for pending in (work, heartbeat):
                    if not pending.done():
                        pending.cancel()
                await asyncio.gather(work, heartbeat, return_exceptions=True)

    async def _renew_lease(self, claimed: ClaimedTask) -> None:
        """Keep the task claim current while its processor runs."""
        while True:
            await asyncio.sleep(self.TASK_TTL_SECONDS / 3)
            active = await self._memory_store.write(
                lambda transaction: transaction.heartbeat_task(
                    claimed.task.uuid, claimed.owner, self.TASK_TTL_SECONDS
                )
            )
            if not active:
                raise TaskLeaseLostError(f"Task {claimed.task.uuid} lease is lost.")

    async def _record_failure(
        self, claimed: ClaimedTask, *, code: str = "extraction_failed"
    ) -> None:
        """Fail work that did not commit and leave committed work for repair."""
        task_uuid = claimed.task.uuid

        def record(transaction: MemoryStoreTransaction) -> None:
            task = transaction.get_task(claimed.tenant, task_uuid)
            if task is None or task.status != "processing":
                return
            stage = task.progress.stage if task.progress else None
            if stage in {"commit", "project", "enrich"}:
                transaction.set_task_error(
                    task_uuid,
                    ErrorBody(
                        code="projection_failed", message="Graph update will retry."
                    ),
                )
                transaction.release_task(task_uuid, claimed.owner)
            else:
                transaction.finish_task(
                    task_uuid,
                    claimed.owner,
                    "failed",
                    error=ErrorBody(code=code, message="Task failed before commit."),
                )

        await self._memory_store.write(record)
