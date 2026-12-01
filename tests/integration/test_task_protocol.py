"""Exercise ordered commits, worker retries, and the all-tenant service."""

import asyncio
import contextlib
import signal
from typing import Any, cast

import pytest

from ontogr_mem.ingestion.lease import (
    GraphWriterLease,
    TaskLeaseLostError,
    WriterLeaseLostError,
)
from ontogr_mem.ingestion.merging import MergeCandidateScanner
from ontogr_mem.ingestion.session import GraphTaskSession
from ontogr_mem.ingestion.submission import WriteRequest
from ontogr_mem.ingestion.worker import TaskWorker
from ontogr_mem.memory_store.ports import MemoryStore
from ontogr_mem.models.records import ClaimedTask
from ontogr_mem.models.tasks import ErrorBody, TaskResult
from ontogr_mem.projection.projector import OutboxProjector
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.service.worker import WorkerCommand
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.database import StateDatabase
from tests.integration.helpers.replay import recording_path


class TestTaskRetries:
    """Verify task ordering, reclaim limits, replay, and worker tenancy."""

    async def test_ingestion_waits_for_earlier_task_to_commit(
        self, settings: Any
    ) -> None:
        """Keep later ingestion tasks queued until earlier work is committed."""
        memory_store = ServiceBootstrap(settings).memory_store()
        graph_uuid = "task-order-graph"
        tenant = "task-order-tenant"
        try:
            first, second = await memory_store.write(
                lambda transaction: (
                    transaction.insert_task(tenant, graph_uuid, "graph.add", {}),
                    transaction.insert_task(tenant, graph_uuid, "graph.add", {}),
                )
            )
            first_claim = await memory_store.write(
                lambda transaction: transaction.claim_task(
                    "order-worker", 30, tenant=None, types={"graph.add"}
                )
            )
            assert first_claim is not None
            assert first_claim.task.uuid == first.uuid
            await memory_store.write(
                lambda transaction: transaction.set_task_stage(
                    first.uuid, "analyze", payload={"analysis": {"value": "first"}}
                )
            )
            blocked = await memory_store.read(
                lambda transaction: transaction.earlier_ingestion_open(
                    graph_uuid, second.uuid
                )
            )
            await memory_store.write(
                lambda transaction: transaction.release_task(
                    first.uuid, first_claim.owner
                )
            )
            resumed_first = await memory_store.write(
                lambda transaction: transaction.claim_task(
                    "order-worker", 30, tenant=None, types={"graph.add"}
                )
            )
            assert resumed_first is not None
            assert resumed_first.task.uuid == first.uuid
            assert resumed_first.attempts == 0
            await memory_store.write(
                lambda transaction: transaction.finish_task(
                    first.uuid, resumed_first.owner, "succeeded"
                )
            )
            unblocked = await memory_store.read(
                lambda transaction: transaction.earlier_ingestion_open(
                    graph_uuid, second.uuid
                )
            )
            second_claim = await memory_store.write(
                lambda transaction: transaction.claim_task(
                    "order-worker", 30, tenant=None, types={"graph.add"}
                )
            )
            assert second_claim is not None
            assert second_claim.task.uuid == second.uuid
            await memory_store.write(
                lambda transaction: transaction.finish_task(
                    second.uuid, second_claim.owner, "succeeded"
                )
            )
            assert blocked
            assert not unblocked
            assert_artifact(
                recording_path(
                    "test_task_protocol",
                    "test_ingestion_waits_for_earlier_task_to_commit",
                    kind="artifacts",
                ),
                {
                    "earlier_task_blocked_later_task": blocked,
                    "attempts_after_release": resumed_first.attempts,
                    "later_task_unblocked_after_commit": not unblocked,
                    "next_task_claimed_in_order": second_claim.task.uuid == second.uuid,
                },
            )
        finally:
            await memory_store.close()

    async def test_stale_worker_cannot_overwrite_a_reclaimed_task(
        self, settings: Any
    ) -> None:
        """Refuse stage writes from a worker whose task lease passed to another."""
        memory_store = ServiceBootstrap(settings).memory_store()
        tenant = "stale-worker-tenant"
        try:
            task = await memory_store.write(
                lambda transaction: transaction.insert_task(
                    tenant, "stale-worker-graph", "graph.add", {}
                )
            )

            async def claim(owner: str, ttl: float) -> GraphTaskSession:
                claimed = await memory_store.write(
                    lambda transaction: transaction.claim_task(
                        owner, ttl, tenant=tenant, types={"graph.add"}
                    )
                )
                assert claimed is not None
                return GraphTaskSession(
                    memory_store, cast(OutboxProjector, object()), claimed
                )

            stale = await claim("stale", 0.05)
            await asyncio.sleep(0.1)
            current = await claim("current", 30)
            await current.save_stage("analyze", writer="current")

            with pytest.raises(TaskLeaseLostError):
                await stale.save_stage("analyze", writer="stale")
            with pytest.raises(TaskLeaseLostError):
                await stale.finish(TaskResult())

            payload = await memory_store.read(
                lambda transaction: transaction.get_task_payload(tenant, task.uuid)
            )
            stored = await memory_store.read(
                lambda transaction: transaction.get_task(tenant, task.uuid)
            )
            assert payload == {"writer": "current"}
            assert stored is not None
            assert stored.status == "processing"
        finally:
            await memory_store.close()

    async def test_worker_lost_after_three_expired_lease_takeovers(
        self, settings: Any
    ) -> None:
        """Fail an uncommitted task when its third lease takeover is due."""
        memory_store = ServiceBootstrap(settings).memory_store()
        tenant = "worker-lost-tenant"
        graph_uuid = "worker-lost-graph"
        try:
            task = await memory_store.write(
                lambda transaction: transaction.insert_task(
                    tenant, graph_uuid, "graph.add", {}
                )
            )
            claim = await memory_store.write(
                lambda transaction: transaction.claim_task(
                    "retry-worker", 0.01, tenant=None, types={"graph.add"}
                )
            )
            assert claim is not None and claim.task.uuid == task.uuid
            reclaim_attempts: list[int] = []
            for expected_attempt in (1, 2):
                await asyncio.sleep(0.02)
                claim = await memory_store.write(
                    lambda transaction: transaction.claim_task(
                        "retry-worker", 0.01, tenant=None, types={"graph.add"}
                    )
                )
                assert claim is not None and claim.task.uuid == task.uuid
                reclaim_attempts.append(claim.attempts)
                assert claim.attempts == expected_attempt
            await asyncio.sleep(0.02)
            claim = await memory_store.write(
                lambda transaction: transaction.claim_task(
                    "retry-worker", 0.01, tenant=None, types={"graph.add"}
                )
            )
            failed = await memory_store.read(
                lambda transaction: transaction.get_task(tenant, task.uuid)
            )
            assert claim is None
            assert failed is not None
            assert failed.status == "failed"
            assert failed.error is not None
            assert failed.error.code == "worker_lost"
            assert_artifact(
                recording_path(
                    "test_task_protocol",
                    "test_worker_lost_after_three_expired_lease_takeovers",
                    kind="artifacts",
                ),
                {
                    "reclaim_attempts": reclaim_attempts,
                    "third_takeover_claimed": claim is not None,
                    "final_status": failed.status,
                    "final_error": failed.error.code,
                },
            )
        finally:
            await memory_store.close()

    async def test_committed_task_survives_worker_lease_expiry(
        self, settings: Any
    ) -> None:
        """Resume a committed task after its worker lease expires."""
        memory_store = ServiceBootstrap(settings).memory_store()
        tenant = "committed-retry-tenant"
        graph_uuid = "committed-retry-graph"
        payload = {"analysis": {"claim": "stored"}, "result": {}}
        try:
            task = await memory_store.write(
                lambda transaction: transaction.insert_task(
                    tenant, graph_uuid, "graph.add", {}
                )
            )
            first_claim = await memory_store.write(
                lambda transaction: transaction.claim_task(
                    "commit-worker", 0.01, tenant=None, types={"graph.add"}
                )
            )
            assert first_claim is not None and first_claim.task.uuid == task.uuid
            await memory_store.write(
                lambda transaction: transaction.set_task_stage(
                    task.uuid, "commit", payload=payload
                )
            )
            await asyncio.sleep(0.02)
            resumed = await memory_store.write(
                lambda transaction: transaction.claim_task(
                    "commit-worker-2", 30, tenant=None, types={"graph.add"}
                )
            )
            assert resumed is not None and resumed.task.uuid == task.uuid
            assert resumed.stage == "commit"
            assert resumed.payload == payload
            await memory_store.write(
                lambda transaction: transaction.finish_task(
                    task.uuid, resumed.owner, "succeeded"
                )
            )
            assert_artifact(
                recording_path(
                    "test_task_protocol",
                    "test_committed_task_survives_worker_lease_expiry",
                    kind="artifacts",
                ),
                {
                    "resumed_stage": resumed.stage,
                    "payload_preserved": resumed.payload == payload,
                    "reclaimed_task_resumed": resumed.task.uuid == task.uuid,
                },
            )
        finally:
            await memory_store.close()

    async def test_requeue_by_key_preserves_analysis_payload(
        self, settings: Any
    ) -> None:
        """Retry a failed idempotent request with its saved analysis output."""
        memory_store = ServiceBootstrap(settings).memory_store()
        tenant = "requeue-tenant"
        graph_uuid = "requeue-graph"
        request = WriteRequest(
            tenant,
            "graph.add",
            {"graph_uuid": graph_uuid, "episode_uuid": "stable-episode"},
            idempotency_key="same-episode",
        )

        def queue_request(transaction: Any) -> Any:
            task = request.find_existing(transaction)
            return task or request.insert_task(
                transaction,
                graph_uuid,
                {"analysis": {"claim": "keep"}},
            )

        try:
            task = await memory_store.write(queue_request)
            later = await memory_store.write(
                lambda transaction: transaction.insert_task(
                    tenant, graph_uuid, "graph.add", {"case": "later"}
                )
            )
            claim = await memory_store.write(
                lambda transaction: transaction.claim_task(
                    "requeue-worker", 30, tenant=None, types={"graph.add"}
                )
            )
            assert claim is not None and claim.task.uuid == task.uuid
            saved_payload = {"analysis": {"claim": "keep"}}
            await memory_store.write(
                lambda transaction: transaction.set_task_stage(
                    task.uuid, "analyze", payload=saved_payload
                )
            )
            await memory_store.write(
                lambda transaction: transaction.finish_task(
                    task.uuid,
                    claim.owner,
                    "failed",
                    error=ErrorBody(code="extraction_failed", message="retry"),
                )
            )
            requeued = await memory_store.write(queue_request)
            payload = await memory_store.read(
                lambda transaction: transaction.get_task_payload(tenant, task.uuid)
            )
            next_claim = await memory_store.write(
                lambda transaction: transaction.claim_task(
                    "requeue-worker-2", 30, tenant=None, types={"graph.add"}
                )
            )
            assert requeued.status == "pending"
            assert requeued.progress is not None
            assert requeued.progress.stage == "analyze"
            assert requeued.error is None
            assert payload == saved_payload
            assert next_claim is not None and next_claim.task.uuid == later.uuid
            assert_artifact(
                recording_path(
                    "test_task_protocol",
                    "test_requeue_by_key_preserves_analysis_payload",
                    kind="artifacts",
                ),
                {
                    "status": requeued.status,
                    "stage": requeued.progress.stage,
                    "payload": payload,
                    "error_cleared": requeued.error is None,
                    "other_task_claimed_first": next_claim.task.uuid == later.uuid,
                },
            )
        finally:
            await memory_store.close()

    async def test_worker_keeps_claiming_after_a_claim_error(
        self, settings: Any
    ) -> None:
        """Keep the worker slot running after the store fails one claim."""
        memory_store = ServiceBootstrap(settings).memory_store()
        tenant = "claim-error-tenant"
        processed = asyncio.Event()

        class ClaimFailsOnce:
            """Delegate to the memory store and fail its first write."""

            def __init__(self) -> None:
                """Keep the first write armed to fail."""
                self._failed = False

            async def write(self, operation: Any) -> Any:
                """Raise once, then delegate every write."""
                if not self._failed:
                    self._failed = True
                    raise RuntimeError("store unavailable")
                return await memory_store.write(operation)

        class RecordingProcessor:
            """Record that a claimed task reached the processor."""

            task_type = "graph.claim.test"

            async def process(self, claimed: ClaimedTask) -> None:
                """Signal that the task was claimed and processed."""
                processed.set()

        worker = TaskWorker(
            cast(MemoryStore, ClaimFailsOnce()),
            [RecordingProcessor()],
            tenant=tenant,
            concurrency=1,
        )
        try:
            await memory_store.write(
                lambda transaction: transaction.insert_task(
                    tenant, None, "graph.claim.test", {}
                )
            )
            running = asyncio.create_task(worker.run())
            try:
                await asyncio.wait_for(processed.wait(), timeout=10)
            finally:
                running.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await running
        finally:
            await memory_store.close()

    async def test_worker_command_processes_tasks_for_two_tenants(
        self, settings: Any
    ) -> None:
        """Run the worker command loop across tenants and stop on SIGTERM."""
        memory_store = ServiceBootstrap(settings).memory_store()
        tenants = {"worker-tenant-one", "worker-tenant-two"}
        completed: set[str] = set()
        all_done = asyncio.Event()

        class CompletingProcessor:
            """Finish a claimed task and record the tenant that supplied it."""

            task_type = "graph.worker.test"

            async def process(self, claimed: ClaimedTask) -> None:
                """Complete the task and signal after both tenants are handled."""
                await memory_store.write(
                    lambda transaction: transaction.finish_task(
                        claimed.task.uuid, claimed.owner, "succeeded"
                    )
                )
                completed.add(claimed.tenant)
                if completed == tenants:
                    all_done.set()

        worker = TaskWorker(
            memory_store, [CompletingProcessor()], tenant=None, concurrency=2
        )
        try:
            await memory_store.write(
                lambda transaction: [
                    transaction.insert_task(tenant, None, "graph.worker.test", {})
                    for tenant in sorted(tenants)
                ]
            )

            async def request_shutdown() -> None:
                await all_done.wait()
                signal.raise_signal(signal.SIGTERM)

            shutdown = asyncio.create_task(request_shutdown())
            await asyncio.wait_for(
                WorkerCommand(settings)._run_until_signal(
                    worker, MergeCandidateScanner(memory_store)
                ),
                timeout=10,
            )
            await shutdown
            statuses = await memory_store.read(
                lambda transaction: {
                    tenant: transaction.list_tasks(
                        tenant,
                        status="succeeded",
                        type="graph.worker.test",
                        page_size=10,
                        cursor=None,
                    ).total_size
                    for tenant in tenants
                }
            )
            assert completed == tenants
            assert statuses == dict.fromkeys(tenants, 1)
            assert_artifact(
                recording_path(
                    "test_task_protocol",
                    "test_worker_command_processes_tasks_for_two_tenants",
                    kind="artifacts",
                ),
                {
                    "tenants_completed": sorted(completed),
                    "statuses": statuses,
                    "shutdown_signal": "SIGTERM",
                },
            )
        finally:
            await memory_store.close()

    async def test_writer_lease_renews_and_rejects_a_stale_commit(
        self, settings: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Keep a long lease current and fence a commit after ownership changes."""
        memory_store = ServiceBootstrap(settings).memory_store()
        graph_uuid = "writer-fence-graph"
        tenant = "writer-fence-tenant"
        try:
            monkeypatch.setattr(GraphWriterLease, "TTL_SECONDS", 1.5)
            lease = GraphWriterLease(memory_store, graph_uuid, owner="renewing-writer")
            async with lease as held:
                assert held
                fence = lease.fence
                await asyncio.sleep(2.5)
                renewed = await memory_store.read(
                    lambda transaction: transaction.writer_is_current(
                        graph_uuid, "renewing-writer", fence or -1
                    )
                )

            task = await memory_store.write(
                lambda transaction: transaction.insert_task(
                    tenant, graph_uuid, "graph.add", {}
                )
            )
            claimed = await memory_store.write(
                lambda transaction: transaction.claim_task(
                    "task-writer", 30, tenant=None, types={"graph.add"}
                )
            )
            assert claimed is not None and claimed.task.uuid == task.uuid
            session = GraphTaskSession(
                memory_store,
                cast(OutboxProjector, object()),
                claimed,
            )
            monkeypatch.setattr(GraphWriterLease, "TTL_SECONDS", 60.0)
            async with session.writer_lease() as held:
                assert held
                with StateDatabase(settings) as connection:
                    row = connection.execute(
                        "SELECT writer_fence FROM graph_state WHERE graph_uuid = ?",
                        (graph_uuid,),
                    ).fetchone()
                    assert row is not None
                    connection.execute(
                        "UPDATE graph_state SET writer_owner = ?, "
                        "writer_fence = writer_fence + 1 WHERE graph_uuid = ?",
                        ("replacement-writer", graph_uuid),
                    )
                with pytest.raises(WriterLeaseLostError):
                    await session.commit(lambda _transaction, _now: TaskResult())
                await memory_store.write(
                    lambda transaction: transaction.release_writer(
                        graph_uuid, "replacement-writer", int(row[0]) + 1
                    )
                )

            assert renewed
            assert_artifact(
                recording_path(
                    "test_task_protocol",
                    "test_writer_lease_renews_and_rejects_a_stale_commit",
                    kind="artifacts",
                ),
                {
                    "lease_renewed_after_ttl": renewed,
                    "stale_commit_rejected": True,
                },
            )
        finally:
            await memory_store.close()
