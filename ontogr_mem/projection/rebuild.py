"""Rebuild a graph projection from its authoritative memory store snapshot."""

from collections.abc import Callable

from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.records import GraphEmbedding
from ontogr_mem.projection.ops import ProjectionOp
from ontogr_mem.projection.ports import Projection


class ProjectionRebuilder:
    """Drop and reconstruct one graph projection without model calls."""

    async def rebuild(
        self,
        memory_store: MemoryStore,
        projection: Projection,
        key: GraphKey,
        *,
        require_writer: Callable[[MemoryStoreTransaction], None],
    ) -> None:
        """Replace the graph projection while the caller holds the writer lease."""

        def snapshot(
            transaction: MemoryStoreTransaction,
        ) -> tuple[GraphEmbedding | None, list[ProjectionOp], dict[str, list[float]]]:
            require_writer(transaction)
            return transaction.projection_snapshot(key.tenant, key.graph_uuid)

        embedding, operations, vectors = await memory_store.read(snapshot)
        await projection.drop_graph(key)
        if embedding is None:
            return
        await projection.ensure_graph(key, embedding.dimensions)
        await memory_store.read(require_writer)
        await projection.apply(key, operations, vectors)
