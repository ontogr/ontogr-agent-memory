"""Run ``policy.set``: store a policy version and derive affected slots again."""

from collections.abc import Sequence
from contextlib import AsyncExitStack
from datetime import UTC, datetime

from pydantic import BaseModel

from ontogr_mem.derivation.apply import SlotFactRefresher
from ontogr_mem.errors import StaleVersionError
from ontogr_mem.governance.policy_resolver import PolicyResolver
from ontogr_mem.ingestion.lease import (
    GraphWriterLease,
    TaskLeaseLostError,
    WriterLeaseLostError,
)
from ontogr_mem.ingestion.session import GraphTaskSession
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.policy import AuthorityPolicy, PolicyVersion
from ontogr_mem.models.records import (
    ClaimedTask,
)
from ontogr_mem.models.tasks import TaskResult
from ontogr_mem.projection.projector import OutboxProjector
from ontogr_mem.projection.records import OutboxBatch


class PolicySetPayload(BaseModel):
    """Task payload of ``policy.set``."""

    graph_uuid: str
    policy: AuthorityPolicy
    actor: str
    reason: str
    expected_version: int


class PolicySetWrite:
    """Store a policy version and derive the slots it affects."""

    task_type = "policy.set"

    async def graph_keys(
        self, memory_store: MemoryStore, tenant: str, payload: PolicySetPayload
    ) -> list[GraphKey]:
        """Return the graphs whose slots a stored policy affects."""
        if payload.graph_uuid:
            return [GraphKey(tenant, payload.graph_uuid)]
        keys: list[GraphKey] = []
        cursor: str | None = None
        while True:
            page = await memory_store.read(
                lambda transaction, cursor=cursor: transaction.list_graphs(
                    tenant,
                    search=None,
                    order_by="created_at",
                    order="asc",
                    page_size=200,
                    cursor=cursor,
                )
            )
            keys.extend(GraphKey(tenant, graph.uuid) for graph in page.items)
            if page.next_cursor is None:
                return keys
            cursor = page.next_cursor

    def commit(
        self,
        transaction: MemoryStoreTransaction,
        keys: Sequence[GraphKey],
        claimed: ClaimedTask,
        now: datetime,
    ) -> TaskResult:
        """Store the version, audit the change and rederive affected slots.

        Raises:
            StaleVersionError: The expected version is not the version in force
                when the task commits, so a competing change came first.
        """
        payload = PolicySetPayload.model_validate(claimed.payload)
        tenant = claimed.tenant
        key = GraphKey(tenant, payload.graph_uuid)
        current_version = PolicyResolver().effective_version(transaction, key)
        if current_version != payload.expected_version:
            raise StaleVersionError("The policy version changed.", "expected_version")
        current = PolicyResolver().effective(transaction, key)
        if current == payload.policy:
            return TaskResult(counts={"slots": 0, "facts": 0})

        version = current_version + 1
        transaction.insert_policy(
            tenant,
            payload.graph_uuid,
            PolicyVersion(
                version=version,
                graph_uuid=payload.graph_uuid,
                policy=payload.policy,
                actor=payload.actor,
                reason=payload.reason,
                created_at=now,
            ),
        )
        transaction.append_audit(
            tenant,
            payload.actor,
            self.task_type,
            {
                "graph_uuid": payload.graph_uuid,
                "version": version,
                "reason": payload.reason,
                "policy": payload.policy.model_dump(mode="json"),
            },
        )
        slots = 0
        facts = 0
        for key in keys:
            batch = OutboxBatch(transaction, key.graph_uuid)
            for raw_subject, predicate in transaction.slots_of_graph(key.graph_uuid):
                subject = transaction.resolve_entity(key.graph_uuid, raw_subject)
                slots += 1
                for fact in SlotFactRefresher().rederive_slot(
                    transaction, key, subject, predicate, now=now
                ):
                    batch.fact(fact)
                    facts += 1
            batch.append(claimed.task.uuid)
            transaction.bump_graph_version(key.graph_uuid)
        return TaskResult(counts={"slots": slots, "facts": facts})


class PolicySetProcessor:
    """Commit and project a policy task across every graph it affects."""

    def __init__(
        self,
        memory_store: MemoryStore,
        projector: OutboxProjector,
        write: PolicySetWrite,
    ) -> None:
        """Run one policy write against a memory store and its projection."""
        self._memory_store = memory_store
        self._projector = projector
        self._write = write

    @property
    def task_type(self) -> str:
        """Return the task type this processor runs."""
        return self._write.task_type

    async def process(self, claimed: ClaimedTask) -> None:
        """Commit the policy under writer leases, then project changed facts."""
        payload = PolicySetPayload.model_validate(claimed.payload)
        keys = await self._write.graph_keys(self._memory_store, claimed.tenant, payload)
        ordered_keys = sorted(keys, key=lambda item: item.graph_uuid)
        leases: list[GraphWriterLease] = []
        async with AsyncExitStack() as stack:
            for key in ordered_keys:
                lease = GraphWriterLease(
                    self._memory_store,
                    key.graph_uuid,
                    owner=claimed.owner,
                )
                held = await stack.enter_async_context(lease)
                if not held:
                    await self._memory_store.write(
                        lambda transaction: transaction.release_task(
                            claimed.task.uuid, claimed.owner
                        )
                    )
                    return
                leases.append(lease)
            result = await self._commit_if_needed(claimed, ordered_keys, leases)
            for key, lease in zip(ordered_keys, leases, strict=True):
                fence = lease.fence
                current = await self._memory_store.read(
                    lambda transaction, key=key, fence=fence: (
                        fence is not None
                        and transaction.writer_is_current(
                            key.graph_uuid, claimed.owner, fence
                        )
                    )
                )
                if not current:
                    raise WriterLeaseLostError("A graph writer lease expired.")
                await self._projector.project(key, require_writer=lease.require_current)
            await self._memory_store.write(
                lambda transaction: transaction.finish_task(
                    claimed.task.uuid, claimed.owner, "succeeded", result=result
                )
            )

    async def _commit_if_needed(
        self,
        claimed: ClaimedTask,
        keys: Sequence[GraphKey],
        leases: Sequence[GraphWriterLease],
    ) -> TaskResult:
        """Store the version unless an earlier claim already committed it."""
        if claimed.stage == "commit" and "result" in claimed.payload:
            return TaskResult.model_validate(claimed.payload["result"])
        now = datetime.now(UTC)

        def commit(transaction: MemoryStoreTransaction) -> TaskResult:
            if not transaction.heartbeat_task(
                claimed.task.uuid, claimed.owner, GraphTaskSession.TASK_TTL_SECONDS
            ):
                raise TaskLeaseLostError(f"Task {claimed.task.uuid} lease is lost.")
            if any(
                lease.fence is None
                or not transaction.writer_is_current(
                    key.graph_uuid, claimed.owner, lease.fence
                )
                for key, lease in zip(keys, leases, strict=True)
            ):
                raise WriterLeaseLostError("A graph writer lease expired.")
            result = self._write.commit(transaction, keys, claimed, now)
            payload = {**claimed.payload, "result": result.model_dump(mode="json")}
            transaction.set_task_stage(claimed.task.uuid, "commit", payload=payload)
            return result

        return await self._memory_store.write(commit)
