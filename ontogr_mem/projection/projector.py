"""Apply pending outbox rows to the projection in sequence order."""

from collections.abc import Callable

from ontogr_mem.inference.ports import ContentHash
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.records import OutboxRow
from ontogr_mem.models.tasks import ErrorBody
from ontogr_mem.projection.ops import ProjectionOp, ProjectionOpCodec
from ontogr_mem.projection.ports import Projection


class OutboxProjector:
    """Bring one graph's projection up to date with its outbox."""

    BATCH_SIZE = 64

    def __init__(self, memory_store: MemoryStore, projection: Projection) -> None:
        """Project rows of one memory store into one projection."""
        self._memory_store = memory_store
        self._projection = projection

    async def project(
        self,
        key: GraphKey,
        *,
        require_writer: Callable[[MemoryStoreTransaction], None],
        batch_size: int = BATCH_SIZE,
    ) -> None:
        """Apply the pending rows of one graph and mark them applied.

        Rows are applied in ``seq`` order, in batches. The caller holds the graph
        writer lease so that only one projector runs at a time. A failed batch
        stays pending and later rows of the graph wait for a retry.

        Args:
            key: Tenant and graph identifiers.
            require_writer: Transaction guard that verifies the active graph lease.
            batch_size: Maximum outbox rows applied in one batch.

        Raises:
            Exception: Any failure from the projection, after ``projection_failed``
                is set on the tasks that own rows in the batch.
        """

        def read_batch(
            transaction: MemoryStoreTransaction,
        ) -> tuple[
            list[OutboxRow], list[ProjectionOp], int | None, dict[str, list[float]]
        ]:
            require_writer(transaction)
            rows = sorted(
                transaction.pending_outbox(key.graph_uuid, batch_size),
                key=lambda row: row.seq,
            )
            if not rows:
                return [], [], None, {}
            ops = [op for row in rows for op in ProjectionOpCodec.decode_row(row.op)]
            embedding = transaction.get_graph_embedding(key.tenant, key.graph_uuid)
            if embedding is None:
                return rows, ops, None, {}
            hashes = sorted(
                {ContentHash.of(text) for op in ops for text in op.embedded_texts()}
            )
            return (
                rows,
                ops,
                embedding.dimensions,
                transaction.get_embeddings(embedding.model, hashes),
            )

        while True:
            rows, ops, dimensions, vectors = await self._memory_store.read(read_batch)
            if not rows:
                return

            try:
                if dimensions is not None:
                    await self._projection.ensure_graph(key, dimensions)
                await self._projection.apply(key, ops, vectors)
            except Exception as exc:
                error = ErrorBody(code="projection_failed", message=str(exc))
                task_uuids = sorted({row.task_uuid for row in rows})

                def record_failure(
                    transaction: MemoryStoreTransaction,
                    error: ErrorBody = error,
                    task_uuids: list[str] = task_uuids,
                ) -> None:
                    require_writer(transaction)
                    for task_uuid in task_uuids:
                        transaction.set_task_error(task_uuid, error)

                await self._memory_store.write(record_failure)
                raise

            seqs = [row.seq for row in rows]
            task_uuids = sorted({row.task_uuid for row in rows})

            def acknowledge(
                transaction: MemoryStoreTransaction,
                seqs: list[int] = seqs,
                task_uuids: list[str] = task_uuids,
            ) -> None:
                require_writer(transaction)
                transaction.mark_outbox_applied(seqs)
                for task_uuid in task_uuids:
                    transaction.set_task_error(task_uuid, None)

            await self._memory_store.write(acknowledge)
