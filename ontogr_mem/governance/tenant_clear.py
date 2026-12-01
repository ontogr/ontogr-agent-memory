"""Plan and run the removal of every row one tenant owns.

A plan token is the digest of the tenant's row counts, graph write versions and
graph statuses. Clearing with a token recomputes the digest in the same
transaction that queues the clear, so any write committed after planning makes
the token stale. Writes submitted while a clear is queued or running are
refused, so none can land in a tenant that is being emptied.

The audit log is kept, because deleting its rows would break the hash chain.
"""

import hashlib
import json
from typing import Any

from pydantic import BaseModel

from ontogr_mem.errors import InvalidRequestError, StaleVersionError
from ontogr_mem.inference.ports import ContentHash
from ontogr_mem.ingestion.lease import GraphWriterLease
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.data import TENANT_CLEAR_TASK, ClearPlan
from ontogr_mem.models.records import ClaimedTask
from ontogr_mem.models.tasks import Task
from ontogr_mem.projection.ops import ProjectionOpCodec
from ontogr_mem.projection.ports import Projection


CLEAR_FAILURE_CODE = "tenant_cleared"
CLEAR_ACTOR = "system"


class TenantClearPayload(BaseModel):
    """Task input of ``tenant.clear``.

    Attributes:
        graph_uuids: Graphs of the tenant when the clear was queued.
    """

    graph_uuids: list[str]


class TenantClearService:
    """Plan and queue the clear of one tenant."""

    def __init__(self, memory_store: MemoryStore, tenant: str) -> None:
        """Bind the clear to one tenant's memory store."""
        self._memory_store = memory_store
        self._tenant = tenant

    async def plan(self) -> ClearPlan:
        """Return the rows a clear would remove and the token that binds them."""

        def work(transaction: MemoryStoreTransaction) -> ClearPlan:
            fingerprint = self._fingerprint(transaction)
            return ClearPlan(
                plan_token=_digest(fingerprint), counts=fingerprint["counts"]
            )

        return await self._memory_store.read(work)

    async def clear(self, plan_token: str) -> Task:
        """Queue the removal of the tenant, if it still matches the plan.

        Raises:
            InvalidRequestError: The token is empty.
            StaleVersionError: The tenant changed after the plan was made.
        """
        if not plan_token:
            raise InvalidRequestError("Provide a clear plan token.", "plan_token")

        def work(transaction: MemoryStoreTransaction) -> Task:
            if _digest(self._fingerprint(transaction)) != plan_token:
                raise StaleVersionError(
                    "The tenant changed since the clear plan was made.", "plan_token"
                )
            graph_uuids = transaction.tenant_graph_uuids(self._tenant)
            transaction.fail_tenant_tasks(self._tenant, CLEAR_FAILURE_CODE)
            for graph_uuid in graph_uuids:
                transaction.set_graph_deleting(self._tenant, graph_uuid, True)
            payload = TenantClearPayload(graph_uuids=graph_uuids)
            return transaction.insert_task(
                self._tenant,
                None,
                TENANT_CLEAR_TASK,
                payload.model_dump(mode="json"),
            )

        return await self._memory_store.write(work)

    def _fingerprint(self, transaction: MemoryStoreTransaction) -> dict[str, Any]:
        """Describe the tenant's rows, graph versions and pending clears."""
        return {
            "counts": transaction.tenant_table_counts(self._tenant),
            "graphs": transaction.tenant_graph_states(self._tenant),
            "clear_pending": transaction.tenant_clear_pending(self._tenant),
        }


class TenantClearProcessor:
    """Remove a queued tenant clear one graph at a time, then the tenant rows.

    Each step is idempotent, so a worker that stops part way can run the task
    again. The task record is removed in the final transaction, together with the
    audit entry for the clear, so the clear is recorded exactly when it finishes.
    """

    def __init__(self, memory_store: MemoryStore, projection: Projection) -> None:
        """Bind the processor to the memory store and projection."""
        self._memory_store = memory_store
        self._projection = projection

    @property
    def task_type(self) -> str:
        """Return the task type of a tenant clear."""
        return TENANT_CLEAR_TASK

    async def process(self, claimed: ClaimedTask) -> None:
        """Remove each graph, the tenant's other rows, and then the task itself."""
        tenant = claimed.tenant
        payload = TenantClearPayload.model_validate(claimed.payload)
        for graph_uuid in payload.graph_uuids:
            await self._remove_graph(tenant, graph_uuid)
        await self._memory_store.write(
            lambda transaction: transaction.delete_tenant_rows(
                tenant, keep_task_uuid=claimed.task.uuid
            )
        )

        def finish(transaction: MemoryStoreTransaction) -> None:
            transaction.delete_task(tenant, claimed.task.uuid)
            transaction.append_audit(
                tenant,
                CLEAR_ACTOR,
                TENANT_CLEAR_TASK,
                {"graph_count": len(payload.graph_uuids)},
            )

        await self._memory_store.write(finish)

    async def _remove_graph(self, tenant: str, graph_uuid: str) -> None:
        """Delete one graph's rows, cached vectors and projection under its lease."""
        lease = GraphWriterLease(self._memory_store, graph_uuid)

        def remove(transaction: MemoryStoreTransaction) -> None:
            lease.require_current(transaction)
            embedding = transaction.get_graph_embedding(tenant, graph_uuid)
            if embedding is not None:
                texts = [
                    text
                    for payload in transaction.graph_outbox_payloads(graph_uuid)
                    for op in ProjectionOpCodec.decode_row(payload)
                    for text in op.embedded_texts()
                ]
                hashes = sorted({ContentHash.of(text) for text in texts})
                if hashes:
                    transaction.delete_embeddings(embedding.model, hashes)
            transaction.delete_graph(tenant, graph_uuid)
            transaction.delete_graph_state(graph_uuid)

        async with lease:
            await self._memory_store.write(remove)
            await self._projection.drop_graph(GraphKey(tenant, graph_uuid))


def _digest(fingerprint: dict[str, Any]) -> str:
    """Return the SHA-256 digest of a fingerprint in canonical JSON."""
    canonical = json.dumps(fingerprint, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
