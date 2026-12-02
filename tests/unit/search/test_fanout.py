"""Reciprocal rank fusion of ranked pages from several graphs."""

from __future__ import annotations

from ontogr_mem.models.common import SearchPage
from ontogr_mem.models.edges import Edge
from ontogr_mem.search.fanout import fuse_pages


def _edge(graph_uuid: str, uuid: str) -> Edge:
    """Build an edge with only the fields the fusion reads."""
    return Edge.model_construct(uuid=uuid, graph_uuid=graph_uuid, score=None)


class TestFusePages:
    """Check the order, scores, truncation and degraded names of fused pages."""

    def test_orders_by_reciprocal_rank_across_graphs(self) -> None:
        """Top hits of both graphs tie, and the tie breaks on graph then uuid."""
        first = SearchPage[Edge](
            items=[_edge("graph-a", "a1"), _edge("graph-a", "a2")],
            next_cursor=None,
        )
        second = SearchPage[Edge](items=[_edge("graph-b", "b1")], next_cursor=None)

        page = fuse_pages([first, second], page_size=10)

        assert [(item.graph_uuid, item.uuid) for item in page.items] == [
            ("graph-a", "a1"),
            ("graph-b", "b1"),
            ("graph-a", "a2"),
        ]
        assert [item.score for item in page.items] == [1.0, 1.0, 0.5]

    def test_keeps_a_uuid_that_appears_in_two_graphs_twice(self) -> None:
        """Records are identified by graph and uuid, so copies stay separate."""
        first = SearchPage[Edge](items=[_edge("graph-a", "shared")], next_cursor=None)
        second = SearchPage[Edge](items=[_edge("graph-b", "shared")], next_cursor=None)

        page = fuse_pages([first, second], page_size=10)

        assert [item.graph_uuid for item in page.items] == ["graph-a", "graph-b"]

    def test_truncates_to_page_size_and_has_no_cursor(self) -> None:
        """The fused page holds at most page_size items and no cursor."""
        first = SearchPage[Edge](
            items=[_edge("graph-a", "a1"), _edge("graph-a", "a2")],
            next_cursor="ignored",
        )
        second = SearchPage[Edge](
            items=[_edge("graph-b", "b1"), _edge("graph-b", "b2")],
            next_cursor=None,
        )

        page = fuse_pages([first, second], page_size=2)

        assert len(page.items) == 2
        assert page.next_cursor is None

    def test_unions_degraded_names_in_sorted_order(self) -> None:
        """Each failed part appears once, whichever graph reported it."""
        first = SearchPage[Edge](
            items=[_edge("graph-a", "a1")],
            next_cursor=None,
            degraded=["vector"],
        )
        second = SearchPage[Edge](
            items=[_edge("graph-b", "b1")],
            next_cursor=None,
            degraded=["reranker", "vector"],
        )

        page = fuse_pages([first, second], page_size=10)

        assert page.degraded == ["reranker", "vector"]

    def test_empty_pages_give_an_empty_page(self) -> None:
        """Graphs without matches add nothing to the fused page."""
        empty = SearchPage[Edge](items=[], next_cursor=None)

        page = fuse_pages([empty, empty], page_size=5)

        assert page.items == []
        assert page.degraded == []
