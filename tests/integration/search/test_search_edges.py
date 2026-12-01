"""Edge search over current facts with ranked pages and opaque cursors."""

from __future__ import annotations

import pytest

from ontogr_mem.errors import InvalidRequestError
from tests.integration.search.conftest import GraphSeeder


class TestSearchEdges:
    """Check edge search ranking, paging and reranker validation."""

    async def test_best_current_fact_ranks_first_and_pages_the_rest(
        self, seeder: GraphSeeder
    ) -> None:
        """The best match leads and the cursor returns the remaining facts."""
        graph = await seeder.graph()
        await seeder.edge(graph, "Ada", "Contoso", "WORKS_AT", "Ada works at Contoso")
        await seeder.edge(
            graph, "Grace", "Initech", "WORKS_AT", "Grace works at Initech"
        )
        await seeder.edge(graph, "Linus", "Globex", "WORKS_AT", "Linus works at Globex")

        first = await seeder.memory.graph.search_edges(
            graph.uuid, query="Ada works at Contoso", page_size=1
        )

        assert len(first.items) == 1
        assert first.items[0].fact == "Ada works at Contoso"
        assert first.items[0].score is not None
        assert first.next_cursor is not None

        second = await seeder.memory.graph.search_edges(
            graph.uuid,
            query="Ada works at Contoso",
            page_size=1,
            cursor=first.next_cursor,
        )

        assert len(second.items) == 1
        assert all(item.fact != first.items[0].fact for item in second.items)
        assert all(item.score is not None for item in second.items)

    async def test_cursor_from_other_arguments_is_rejected(
        self, seeder: GraphSeeder
    ) -> None:
        """A cursor bound to another query cannot be reused."""
        graph = await seeder.graph()
        await seeder.edge(graph, "Ada", "Contoso", "WORKS_AT", "Ada works at Contoso")
        await seeder.edge(
            graph, "Grace", "Initech", "WORKS_AT", "Grace works at Initech"
        )

        page = await seeder.memory.graph.search_edges(
            graph.uuid, query="Ada works at Contoso", page_size=1
        )

        with pytest.raises(InvalidRequestError) as raised:
            await seeder.memory.graph.search_edges(
                graph.uuid, query="Grace works at Initech", cursor=page.next_cursor
            )
        assert raised.value.param == "cursor"

    async def test_unknown_reranker_is_rejected(self, seeder: GraphSeeder) -> None:
        """An unsupported reranker name fails before any query runs."""
        graph = await seeder.graph()
        await seeder.edge(graph, "Ada", "Contoso", "WORKS_AT", "Ada works at Contoso")

        with pytest.raises(InvalidRequestError) as raised:
            await seeder.memory.graph.search_edges(
                graph.uuid, query="Ada", reranker="unknown"
            )
        assert raised.value.param == "reranker"
