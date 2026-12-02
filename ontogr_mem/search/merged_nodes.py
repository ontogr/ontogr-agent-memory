"""Follow entity merges for the node identifiers a read names."""

from collections.abc import Sequence
from dataclasses import replace

from ontogr_mem.errors import NotFoundError
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.search import SearchFilters
from ontogr_mem.search.ports import GraphEdge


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

    async def subgraph_roots(
        self, key: GraphKey, node_uuids: Sequence[str]
    ) -> tuple[list[str], list[str]]:
        """Return the surviving seed nodes and every identifier that names them.

        Raises:
            NotFoundError: A seed does not name an entity in the graph.
        """

        def read(transaction: MemoryStoreTransaction) -> tuple[list[str], list[str]]:
            survivors: list[str] = []
            for uuid in node_uuids:
                survivor = transaction.resolve_entity(key.graph_uuid, uuid)
                if not transaction.get_entities(key.graph_uuid, [survivor]):
                    raise NotFoundError(f"Node {uuid} does not exist")
                survivors.append(survivor)
            survivors = list(dict.fromkeys(survivors))
            identifiers = dict.fromkeys(
                member
                for survivor in survivors
                for member in transaction.merge_group(key.graph_uuid, survivor)
            )
            return survivors, list(identifiers)

        return await self._memory_store.read(read)

    async def canonical_edges(
        self, key: GraphKey, edges: Sequence[GraphEdge]
    ) -> list[GraphEdge]:
        """Return the edges with each endpoint replaced by its surviving node.

        Facts keep the identifier they were written with, so an edge can name a
        node that was merged into another one.
        """
        endpoints = {
            uuid for edge in edges for uuid in (edge.source_uuid, edge.target_uuid)
        }

        def read(transaction: MemoryStoreTransaction) -> dict[str, str]:
            return {
                uuid: transaction.resolve_entity(key.graph_uuid, uuid)
                for uuid in endpoints
            }

        survivors = await self._memory_store.read(read)
        return [
            replace(
                edge,
                source_uuid=survivors[edge.source_uuid],
                target_uuid=survivors[edge.target_uuid],
            )
            for edge in edges
        ]
