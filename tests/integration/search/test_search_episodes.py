"""Episode search over projected source content."""

from __future__ import annotations

import pytest

from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.nodes import NodeInput
from tests.integration.search.conftest import GraphSeeder


class TestSearchEpisodes:
    """Check episode ranking, filters and reranker scope."""

    async def test_rrf_finds_the_source_episode_and_pages(
        self, seeder: GraphSeeder
    ) -> None:
        """Episode search returns the fact-triple source and a next cursor."""
        graph = await seeder.graph()
        await seeder.edge(graph, "Ada", "Grace", "KNOWS", "Ada knows Grace")
        await seeder.edge(graph, "Grace", "Globex", "WORKS_AT", "Grace works at Globex")

        first = await seeder.memory.graph.search_episodes(
            graph.uuid, query="Ada knows Grace", page_size=1
        )
        assert len(first.items) == 1
        assert first.items[0].content == "Ada knows Grace"
        assert first.items[0].score is not None
        assert first.next_cursor is not None

        second = await seeder.memory.graph.search_episodes(
            graph.uuid,
            query="Ada knows Grace",
            page_size=1,
            cursor=first.next_cursor,
        )
        assert len(second.items) == 1
        assert second.items[0].content != first.items[0].content

    async def test_mentioned_node_filter_narrows_episodes(
        self, seeder: GraphSeeder
    ) -> None:
        """Only episodes mentioning the listed node are candidates."""
        graph = await seeder.graph()
        ada, grace, globex = await seeder.nodes(
            graph,
            NodeInput(name="Ada"),
            NodeInput(name="Grace"),
            NodeInput(name="Globex"),
        )
        await seeder.edge(
            graph,
            EdgeNodeRef(uuid=ada),
            EdgeNodeRef(uuid=grace),
            "KNOWS",
            "Ada knows Grace",
        )
        await seeder.edge(
            graph,
            EdgeNodeRef(uuid=grace),
            EdgeNodeRef(uuid=globex),
            "WORKS_AT",
            "Grace works at Globex",
        )

        page = await seeder.memory.graph.search_episodes(
            graph.uuid,
            query="Grace works",
            filters={"mentioned_node_uuids": [globex]},
            page_size=50,
        )
        assert [item.content for item in page.items] == ["Grace works at Globex"]

    async def test_mmr_is_allowed_and_node_distance_is_not(
        self, seeder: GraphSeeder
    ) -> None:
        """Episodes accept mmr and reject a reranker from another scope."""
        graph = await seeder.graph()
        await seeder.edge(graph, "Ada", "Grace", "KNOWS", "Ada knows Grace")

        ranked = await seeder.memory.graph.search_episodes(
            graph.uuid, query="Ada knows Grace", reranker="mmr", mmr_lambda=0.5
        )
        assert [item.content for item in ranked.items] == ["Ada knows Grace"]
        assert ranked.items[0].score is not None

        with pytest.raises(InvalidRequestError) as raised:
            await seeder.memory.graph.search_episodes(
                graph.uuid, query="Ada", reranker="node_distance"
            )
        assert raised.value.param == "reranker"
