"""Edge restore: return an archived fact to the projection and default reads."""

from datetime import datetime

from pydantic import BaseModel

from ontogr_mem.errors import NotFoundError
from ontogr_mem.ingestion.submission import WriteRequest
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.records import ClaimedTask
from ontogr_mem.models.tasks import Task, TaskResult
from ontogr_mem.projection.records import OutboxBatch


class EdgeRestorePayload(BaseModel):
    """Task input of ``graph.edge.restore``."""

    edge_uuid: str


class EdgeRestoreService:
    """Queue edge restores through the normal task protocol."""

    def __init__(self, memory_store: MemoryStore, tenant: str) -> None:
        """Queue restores of one tenant."""
        self._memory_store = memory_store
        self._tenant = tenant

    async def restore_edge(
        self,
        graph_uuid: str,
        edge_uuid: str,
        *,
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue the restore of one edge and return the queued task.

        Args:
            graph_uuid: Graph that holds the fact.
            edge_uuid: Fact to restore. It may be active or archived.
            idempotency_key: Tenant-scoped key that collapses repeated requests.

        Returns:
            The queued task, or the original task for a repeated key.

        Raises:
            NotFoundError: The fact does not exist in the graph.
            IdempotencyConflictError: The key belongs to a different request.
        """
        request = WriteRequest(
            self._tenant,
            EdgeRestoreWrite.task_type,
            {"graph_uuid": graph_uuid, "edge_uuid": edge_uuid},
            idempotency_key=idempotency_key,
        )
        payload = EdgeRestorePayload(edge_uuid=edge_uuid)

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


class EdgeRestoreWrite:
    """Remove an edge's archive record and project the edge again."""

    task_type = "graph.edge.restore"

    def embedded_texts(self, claimed: ClaimedTask) -> list[str]:
        """Return no texts: a restore creates no new vectors."""
        return []

    def commit(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claimed: ClaimedTask,
        now: datetime,
    ) -> TaskResult:
        """Drop the archive record, then queue the fact's upsert.

        The archive record is removed before the outbox batch reads the archived
        set, so the upsert is not skipped. An edge that is not archived is left
        as it is and the result reports zero restored edges.
        """
        payload = EdgeRestorePayload.model_validate(claimed.payload)
        rows = transaction.get_facts(key.graph_uuid, [payload.edge_uuid])
        if not rows:
            raise NotFoundError(f"Edge {payload.edge_uuid} does not exist")
        restored = transaction.restore_fact(key.graph_uuid, payload.edge_uuid)
        if restored:
            batch = OutboxBatch(transaction, key.graph_uuid)
            batch.fact(rows[0])
            batch.append(claimed.task.uuid)
        transaction.append_audit(
            key.tenant,
            key.tenant,
            self.task_type,
            {
                "graph_uuid": key.graph_uuid,
                "edge_uuid": payload.edge_uuid,
                "restored": restored,
            },
        )
        return TaskResult(
            edge_uuid=payload.edge_uuid,
            counts={"restored": int(restored)},
        )
