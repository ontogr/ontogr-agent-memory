"""Verify the embedding cache checks vectors before it pins a graph's model."""

from collections.abc import Callable
from typing import Any

import pytest

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.inference.embedders import EmbeddingCache
from ontogr_mem.models.common import GraphKey


class ScriptedEmbedder:
    """Return vectors of a chosen length, which may differ from the setting."""

    def __init__(self, *, dimensions: int, vector_length: int) -> None:
        """Store the advertised dimensions and the length of each vector."""
        self.model_name = "embedding-cache-test"
        self.dimensions = dimensions
        self._vector_length = vector_length

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector of the scripted length for each text."""
        return [[0.5] * self._vector_length for _ in texts]


class TestEmbeddingCache:
    """Keep the graph's embedding model consistent with the vectors it stores."""

    async def test_graph_is_not_pinned_by_vectors_of_the_wrong_length(
        self, memory_factory: Callable[..., Any], tenant: str
    ) -> None:
        """Let a corrected setting use the graph after a failed embedding."""
        memory = await memory_factory()
        graph = await memory.graph.create(graph_id="pin-after-validation")
        key = GraphKey(tenant, graph.uuid)
        store = memory._memory_store
        wrong_length = EmbeddingCache(
            store, ScriptedEmbedder(dimensions=2, vector_length=3)
        )
        corrected = EmbeddingCache(
            store, ScriptedEmbedder(dimensions=3, vector_length=3)
        )

        with pytest.raises(ConfigurationError):
            await wrong_length.ensure(key, ["Lyra knows Orion"])

        vectors = await corrected.ensure(key, ["Lyra knows Orion"])
        assert [len(vector) for vector in vectors.values()] == [3]

    async def test_cached_vectors_of_another_length_are_refused(
        self, memory_factory: Callable[..., Any], tenant: str
    ) -> None:
        """Refuse vectors cached under the same model at another length."""
        memory = await memory_factory()
        first = await memory.graph.create(graph_id="cache-length-first")
        second = await memory.graph.create(graph_id="cache-length-second")
        store = memory._memory_store
        three_wide = EmbeddingCache(
            store, ScriptedEmbedder(dimensions=3, vector_length=3)
        )
        await three_wide.ensure(GraphKey(tenant, first.uuid), ["shared text"])
        two_wide = EmbeddingCache(
            store, ScriptedEmbedder(dimensions=2, vector_length=2)
        )

        with pytest.raises(ConfigurationError):
            await two_wide.ensure(GraphKey(tenant, second.uuid), ["shared text"])
