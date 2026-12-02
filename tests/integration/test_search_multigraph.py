"""Searching several graphs at once returns one fused page."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from uuid import uuid4

import pytest

from ontogr_mem.errors import InvalidRequestError, NotFoundError
from ontogr_mem.evaluation.scripted import FixedEmbedder
from tests.integration.search.conftest import GraphSeeder


class TestSearchMultigraph:
    """Check fusion across graphs, cursors and tenant isolation."""

    async def _graph(
        self, memory_factory: Callable[..., Any], graph_id: str, fact: str
    ) -> str:
        """Create a graph holding one fact about Ada."""
        seeder = GraphSeeder(await memory_factory(embedder=FixedEmbedder()))
        graph = await seeder.graph(graph_id)
        await seeder.edge(graph, "Ada", "Grace", "KNOWS", fact)
        return graph.uuid

    async def test_two_graphs_return_fused_results_with_their_graph_uuid(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Each fact comes back once, labelled with the graph that holds it."""
        first = await self._graph(memory_factory, "multi-first", "Ada knows Grace")
        second = await self._graph(memory_factory, "multi-second", "Ada knows Linus")
        memory = await memory_factory(embedder=FixedEmbedder())

        page = await memory.graph.search_edges(
            [first, second], query="Ada knows", page_size=10
        )

        assert {item.graph_uuid for item in page.items} == {first, second}
        assert sorted(item.fact for item in page.items) == [
            "Ada knows Grace",
            "Ada knows Linus",
        ]
        assert page.next_cursor is None
        assert page.degraded == []

    async def test_single_item_list_matches_single_graph_search(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A one-item list takes the single-graph path and keeps its scores."""
        graph = await self._graph(memory_factory, "multi-single", "Ada knows Grace")
        memory = await memory_factory(embedder=FixedEmbedder())

        single = await memory.graph.search_edges(graph, query="Ada knows Grace")
        listed = await memory.graph.search_edges([graph], query="Ada knows Grace")

        assert [item.uuid for item in listed.items] == [
            item.uuid for item in single.items
        ]
        assert [item.score for item in listed.items] == [
            item.score for item in single.items
        ]

    async def test_cursor_with_several_graphs_is_rejected(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Paging across graphs is not supported, so a cursor fails by name."""
        first = await self._graph(memory_factory, "multi-cursor-a", "Ada knows Grace")
        second = await self._graph(memory_factory, "multi-cursor-b", "Ada knows Linus")
        memory = await memory_factory(embedder=FixedEmbedder())

        with pytest.raises(InvalidRequestError) as raised:
            await memory.graph.search_nodes(
                [first, second], query="Ada", cursor="unused"
            )

        assert raised.value.param == "cursor"

    async def test_more_than_ten_graphs_is_rejected(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """The graph list is capped at ten entries."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graphs = [str(uuid4()) for _ in range(11)]

        with pytest.raises(InvalidRequestError) as raised:
            await memory.graph.search_episodes(graphs, query="Ada")

        assert raised.value.param == "graph_uuid"

    async def test_graph_of_another_tenant_is_not_found(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A graph owned by another tenant fails the whole search as not found."""
        local = await self._graph(memory_factory, "multi-local", "Ada knows Grace")
        other_tenant = f"other-{uuid4().hex}"
        other = await self._graph_in_tenant(memory_factory, other_tenant)
        memory = await memory_factory(embedder=FixedEmbedder())

        with pytest.raises(NotFoundError):
            await memory.graph.search_edges([local, other], query="Ada")

    async def _graph_in_tenant(
        self, memory_factory: Callable[..., Any], tenant: str
    ) -> str:
        """Create a graph in another tenant on the same database."""
        seeder = GraphSeeder(
            await memory_factory(tenant=tenant, embedder=FixedEmbedder())
        )
        graph = await seeder.graph("multi-other")
        await seeder.edge(graph, "Ada", "Grace", "KNOWS", "Ada knows Grace")
        return graph.uuid
