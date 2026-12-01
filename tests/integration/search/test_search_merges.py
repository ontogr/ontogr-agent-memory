"""Check that search, traversal and list filters follow merged nodes."""

import hashlib
from collections.abc import Callable
from typing import Any

import pytest

from ontogr_mem import AsyncMemory
from ontogr_mem.errors import NotFoundError
from ontogr_mem.models.search import SearchFilters
from tests.integration.search.conftest import GraphSeeder


class _HashEmbedder:
    """Embed texts into stable vectors without a model."""

    model_name = "test-search-merges"
    dimensions = 16

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, derived from the text bytes."""
        return [
            [byte / 255.0 for byte in hashlib.sha256(text.encode()).digest()[:16]]
            for text in texts
        ]


class TestSearchMerges:
    """Read a graph after one node was merged into another."""

    @pytest.fixture
    async def merged(
        self, memory_factory: Callable[..., Any]
    ) -> tuple[AsyncMemory, str, str, str]:
        """Merge a second spelling of Ada into the first, each with one fact."""
        memory = await memory_factory(embedder=_HashEmbedder())
        seeder = GraphSeeder(memory)
        graph = await seeder.graph("search-merges")
        first = await seeder.edge(graph, "Ada", "Grace", "KNOWS", "Ada knows Grace")
        second = await seeder.edge(
            graph,
            "Countess Lovelace",
            "Engine",
            "STUDIES",
            "Countess Lovelace studies the Engine",
        )
        ends = []
        for result in (first, second):
            edge = await memory.graph.edge.get(graph.uuid, result.edge_uuid)
            ends.append(edge.source_node_uuid)
        winner, loser = ends
        task = await memory.graph.node.merge(
            graph.uuid,
            winner_node_uuid=winner,
            loser_node_uuid=loser,
            actor="operator",
        )
        done = await memory.task.wait(task.uuid, timeout=15)
        assert done.status == "succeeded"
        return memory, graph.uuid, winner, loser

    async def test_neighbors_of_a_merged_node_are_those_of_the_survivor(
        self, merged: tuple[AsyncMemory, str, str, str]
    ) -> None:
        """The anchor resolves to the surviving node and includes both facts."""
        memory, graph_uuid, _, loser = merged

        page = await memory.graph.node.list_neighbors(graph_uuid, node_uuid=loser)

        assert sorted(entry.node.name for entry in page.items) == ["Engine", "Grace"]

    async def test_node_filters_accept_a_merged_node(
        self, merged: tuple[AsyncMemory, str, str, str]
    ) -> None:
        """Edge and episode lists filtered by the merged node find the facts."""
        memory, graph_uuid, _, loser = merged

        edges = await memory.graph.edge.list(
            graph_uuid, filters=SearchFilters(source_node_uuids=[loser])
        )
        episodes = await memory.graph.episode.list(
            graph_uuid, filters=SearchFilters(mentioned_node_uuids=[loser])
        )

        assert sorted(edge.fact for edge in edges.items) == [
            "Ada knows Grace",
            "Countess Lovelace studies the Engine",
        ]
        assert len(episodes.items) == 2

    async def test_subgraph_of_the_survivor_includes_facts_of_the_merged_node(
        self, merged: tuple[AsyncMemory, str, str, str]
    ) -> None:
        """A subgraph rooted at the survivor includes facts written with the loser."""
        memory, graph_uuid, winner, _ = merged

        subgraph = await memory.graph.get_subgraph(
            graph_uuid, seed_node_uuids=[winner], depth=1
        )

        assert "Countess Lovelace studies the Engine" in {
            edge.fact for edge in subgraph.edges
        }

    async def test_delete_by_a_merged_identifier_removes_the_survivor(
        self, merged: tuple[AsyncMemory, str, str, str]
    ) -> None:
        """Deleting through the old identifier removes the node callers see."""
        memory, graph_uuid, winner, loser = merged

        deletion = await memory.graph.node.delete(graph_uuid, loser)

        assert (await memory.task.wait(deletion.uuid, timeout=15)).status == (
            "succeeded"
        )
        with pytest.raises(NotFoundError):
            await memory.graph.node.get(graph_uuid, winner)

    @pytest.mark.parametrize("node", ["survivor", "merged"])
    async def test_edge_search_returns_merged_facts_under_the_survivor(
        self, merged: tuple[AsyncMemory, str, str, str], node: str
    ) -> None:
        """A filter by either node finds both facts, now held by the survivor."""
        memory, graph_uuid, winner, loser = merged

        page = await memory.graph.search_edges(
            graph_uuid,
            query="studies the Engine",
            filters=SearchFilters(
                source_node_uuids=[winner if node == "survivor" else loser]
            ),
        )

        assert sorted((edge.fact, edge.source_node_uuid) for edge in page.items) == [
            ("Ada knows Grace", winner),
            ("Countess Lovelace studies the Engine", winner),
        ]

    async def test_episode_search_filtered_by_a_merged_node_finds_both_sources(
        self, merged: tuple[AsyncMemory, str, str, str]
    ) -> None:
        """Episodes that mentioned either node belong to the survivor."""
        memory, graph_uuid, _, loser = merged

        page = await memory.graph.search_episodes(
            graph_uuid,
            query="Ada Lovelace",
            filters=SearchFilters(mentioned_node_uuids=[loser]),
        )

        assert len(page.items) == 2

    async def test_subgraph_from_a_merged_node_starts_at_the_survivor(
        self, merged: tuple[AsyncMemory, str, str, str]
    ) -> None:
        """A merged seed reaches the facts of the surviving node."""
        memory, graph_uuid, _, loser = merged

        subgraph = await memory.graph.get_subgraph(graph_uuid, seed_node_uuids=[loser])

        assert sorted(edge.fact for edge in subgraph.edges) == [
            "Ada knows Grace",
            "Countess Lovelace studies the Engine",
        ]
