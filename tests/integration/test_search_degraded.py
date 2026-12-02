"""Search keeps working when the vector leg or the reranker fails."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ontogr_mem.evaluation.scripted import FixedEmbedder
from ontogr_mem.inference.ports import EmbeddingError, RerankerError
from tests.integration.search.conftest import GraphSeeder


class FailingEmbedder:
    """Embedder whose every call fails with the port's embedding error."""

    model_name = "failing"
    dimensions = 2

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Raise the error an unreachable embedding endpoint produces."""
        raise EmbeddingError("embedding endpoint is unreachable")

    async def embed_query(self, text: str) -> list[float]:
        """Raise the error an unreachable embedding endpoint produces."""
        raise EmbeddingError("embedding endpoint is unreachable")


class FailingCrossEncoder:
    """Cross encoder whose every call fails with the port's reranker error."""

    async def rank(self, query: str, passages: list[str]) -> list[float]:
        """Raise the error a failed scoring run produces."""
        raise RerankerError("cross encoder failed")


class TestSearchDegraded:
    """Check fallbacks to full-text results and the degraded field."""

    async def _seed(self, memory_factory: Callable[..., Any]) -> str:
        """Write a graph with one fact that matches the query exactly."""
        seeder = GraphSeeder(await memory_factory(embedder=FixedEmbedder()))
        graph = await seeder.graph("degraded-search")
        await seeder.edge(graph, "Ada", "Grace", "KNOWS", "Ada knows Grace")
        await seeder.edge(graph, "Ada", "Contoso", "WORKS_AT", "Ada works at Contoso")
        return graph.uuid

    async def test_failing_embedder_returns_full_text_results(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A failed embedding drops the vector leg and names it as degraded."""
        graph_uuid = await self._seed(memory_factory)
        memory = await memory_factory(embedder=FailingEmbedder())

        page = await memory.graph.search_edges(graph_uuid, query="Ada knows Grace")

        assert page.degraded == ["vector"]
        assert page.items[0].fact == "Ada knows Grace"

    async def test_failing_reranker_keeps_fused_order(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A failed cross encoder returns the fused order with no relevance."""
        graph_uuid = await self._seed(memory_factory)
        memory = await memory_factory(
            embedder=FixedEmbedder(), cross_encoder=FailingCrossEncoder()
        )

        fused = await memory.graph.search_edges(
            graph_uuid, query="Ada knows Grace", reranker="rrf"
        )
        page = await memory.graph.search_edges(
            graph_uuid, query="Ada knows Grace", reranker="cross_encoder"
        )

        assert page.degraded == ["reranker"]
        assert [item.uuid for item in page.items] == [item.uuid for item in fused.items]
        assert all(item.relevance is None for item in page.items)

    async def test_failing_embedder_and_reranker_name_both_parts(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Each failed part appears once in the sorted degraded list."""
        graph_uuid = await self._seed(memory_factory)
        memory = await memory_factory(
            embedder=FailingEmbedder(), cross_encoder=FailingCrossEncoder()
        )

        page = await memory.graph.search_edges(
            graph_uuid, query="Ada knows Grace", reranker="cross_encoder"
        )

        assert page.degraded == ["reranker", "vector"]
        assert page.items[0].fact == "Ada knows Grace"

    async def test_failing_embedder_with_mmr_falls_back_to_fused_order(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """MMR needs the query vector, so it degrades to the fused order."""
        graph_uuid = await self._seed(memory_factory)
        memory = await memory_factory(embedder=FailingEmbedder())

        page = await memory.graph.search_edges(
            graph_uuid, query="Ada knows Grace", reranker="mmr", mmr_lambda=0.5
        )

        assert page.degraded == ["vector"]
        assert page.items[0].fact == "Ada knows Grace"

    async def test_healthy_search_reports_no_degraded_parts(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A search whose legs all work reports an empty degraded list."""
        graph_uuid = await self._seed(memory_factory)
        memory = await memory_factory(embedder=FixedEmbedder())

        page = await memory.graph.search_edges(graph_uuid, query="Ada knows Grace")

        assert page.degraded == []
