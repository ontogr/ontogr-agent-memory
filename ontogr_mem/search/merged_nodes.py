"""Follow entity merges for the node identifiers a read names."""

from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.search import SearchFilters


class MergedNodeResolver:
    """Translate caller node identifiers into the nodes the graph holds now."""

    # Records keep the identifier they were written with, so a node filter names
    # the surviving node together with every node merged into it.
    NODE_FILTERS = (
        "connected_node_uuids",
        "source_node_uuids",
        "target_node_uuids",
        "mentioned_node_uuids",
    )

    def __init__(self, memory_store: MemoryStore) -> None:
        """Read merges from one memory store."""
        self._memory_store = memory_store

    async def expand(
        self, key: GraphKey, filters: SearchFilters | None
    ) -> SearchFilters | None:
        """Return the filters with each node widened to its whole merge group."""
        if filters is None:
            return None

        def read(transaction: MemoryStoreTransaction) -> dict[str, list[str]]:
            return {
                name: list(
                    dict.fromkeys(
                        member
                        for uuid in getattr(filters, name)
                        for member in transaction.merge_group(key.graph_uuid, uuid)
                    )
                )
                for name in self.NODE_FILTERS
                if getattr(filters, name)
            }

        return filters.model_copy(update=await self._memory_store.read(read))

    async def survivors(self, key: GraphKey, node_uuids: list[str]) -> list[str]:
        """Return the surviving node of each identifier, without repeats."""

        def read(transaction: MemoryStoreTransaction) -> list[str]:
            return list(
                dict.fromkeys(
                    transaction.resolve_entity(key.graph_uuid, uuid)
                    for uuid in node_uuids
                )
            )

        return await self._memory_store.read(read)
