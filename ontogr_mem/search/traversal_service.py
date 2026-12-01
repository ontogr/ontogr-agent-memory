"""Bounded subgraphs and paged neighbor entries over the projection."""

from __future__ import annotations

from collections.abc import Sequence

from ontogr_mem.errors import InvalidRequestError, NotFoundError
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey, Page
from ontogr_mem.models.search import (
    NeighborEntry,
    SearchFilters,
    SearchFilterValidator,
    Subgraph,
)
from ontogr_mem.search.merged_nodes import MergedNodeResolver
from ontogr_mem.search.paging import SearchCursor
from ontogr_mem.search.ports import Direction, SearchIndex
from ontogr_mem.search.records import ResultAssembler
from ontogr_mem.search.traversal import TraversalProcessor
from ontogr_mem.search.validation import (
    NEIGHBOR_SCOPE,
    SearchIndexGuard,
    SearchRequestValidator,
)


class TraversalService:
    """Assemble bounded subgraphs and paged neighbor entries."""

    def __init__(
        self,
        index: SearchIndex | None,
        memory_store: MemoryStore,
        assembler: ResultAssembler,
    ) -> None:
        """Bind traversal to its projection, memory store and conversion ports."""
        self._guard = SearchIndexGuard(index, "traversal")
        self._memory_store = memory_store
        self._assembler = assembler
        self._processor = TraversalProcessor()

    def _index(self) -> SearchIndex:
        """Return the projection index, or explain why traversal is unavailable."""
        return self._guard.require()

    async def subgraph(
        self,
        key: GraphKey,
        *,
        seed_node_uuids: Sequence[str],
        depth: int = 1,
        direction: Direction = "both",
        max_nodes: int = 100,
        max_edges: int = 200,
    ) -> Subgraph:
        """Return the admitted nodes and edges around the seed nodes."""
        SearchRequestValidator.check_subgraph(
            list(seed_node_uuids), depth, max_nodes, max_edges
        )
        merges = MergedNodeResolver(self._memory_store)
        seeds, origins = await merges.subgraph_roots(key, seed_node_uuids)
        edges = await self._index().reachable_edges(
            key, origins, depth=depth, direction=direction
        )
        edges = await merges.canonical_edges(key, edges)
        selection = self._processor.breadth_first_subgraph(
            seeds,
            edges,
            depth=depth,
            direction=direction,
            max_nodes=max_nodes,
            max_edges=max_edges,
        )

        def build(transaction: MemoryStoreTransaction) -> Subgraph:
            entities = transaction.get_entities(key.graph_uuid, selection.node_uuids)
            facts = transaction.get_facts(key.graph_uuid, selection.edge_uuids)
            return Subgraph(
                nodes=[
                    self._assembler.node(
                        transaction, key, entity, score=None, relevance=None
                    )
                    for entity in entities
                ],
                edges=[
                    self._assembler.edge(
                        transaction, key, fact, score=None, relevance=None
                    )
                    for fact in facts
                ],
                truncated=selection.truncated,
                truncation_reason=selection.truncation_reason,
            )

        return await self._memory_store.read(build)

    async def neighbors(
        self,
        key: GraphKey,
        *,
        node_uuid: str,
        direction: Direction = "both",
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[NeighborEntry]:
        """Return one page of neighbors with the edges that connect them."""
        filters = SearchFilterValidator.normalize(filters)
        SearchFilterValidator.check_scope(filters, NEIGHBOR_SCOPE)
        if not 1 <= page_size <= 100:
            raise InvalidRequestError(
                "page_size must be between 1 and 100.", "page_size"
            )
        arguments = {
            "scope": "neighbors",
            "graph_uuid": key.graph_uuid,
            "node_uuid": node_uuid,
            "direction": direction,
            "filters": filters,
            "page_size": page_size,
        }
        after_uuid: str | None = None
        if cursor is not None:
            marker = SearchCursor.decode(arguments, cursor)
            if not isinstance(marker, str):
                raise InvalidRequestError(
                    "Cursor does not match these arguments.", "cursor"
                )
            after_uuid = marker

        def resolve(transaction: MemoryStoreTransaction) -> str:
            resolved = transaction.resolve_entity(key.graph_uuid, node_uuid)
            if not transaction.get_entities(key.graph_uuid, [resolved]):
                raise NotFoundError(f"Node {node_uuid} does not exist")
            return resolved

        anchor = await self._memory_store.read(resolve)
        edges = await self._index().connecting_edges(
            key, anchor, direction=direction, filters=filters
        )
        page = self._processor.neighbor_page(
            anchor,
            edges,
            direction=direction,
            after_uuid=after_uuid,
            page_size=page_size + 1,
        )
        selected = page[:page_size]
        next_cursor = (
            SearchCursor.encode(arguments, selected[-1][0])
            if len(page) > page_size
            else None
        )

        def build(transaction: MemoryStoreTransaction) -> Page[NeighborEntry]:
            entries: list[NeighborEntry] = []
            for neighbor_uuid, edge_uuids in selected:
                entities = transaction.get_entities(key.graph_uuid, [neighbor_uuid])
                if not entities:
                    continue
                facts = transaction.get_facts(key.graph_uuid, edge_uuids)
                entries.append(
                    NeighborEntry(
                        node=self._assembler.node(
                            transaction, key, entities[0], score=None, relevance=None
                        ),
                        edges=[
                            self._assembler.edge(
                                transaction, key, fact, score=None, relevance=None
                            )
                            for fact in facts
                        ],
                    )
                )
            return Page[NeighborEntry](items=entries, next_cursor=next_cursor)

        return await self._memory_store.read(build)
