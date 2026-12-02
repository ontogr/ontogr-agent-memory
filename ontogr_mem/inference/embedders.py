"""Embedder implementations and the shared embedding cache."""

import asyncio
from typing import Any

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.inference.endpoint import EndpointEmbedder
from ontogr_mem.inference.ports import ContentHash, Embedder
from ontogr_mem.memory_store.ports import MemoryStore
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.records import GraphEmbedding
from ontogr_mem.settings import MemorySettings


class FastEmbedEmbedder:
    """Embedder that runs a local model through FastEmbed."""

    def __init__(
        self,
        *,
        dimensions: int,
        model_name: str | None = None,
        batch_size: int = 64,
        kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Store the model and load the local embedder.

        Args:
            dimensions: Length of every vector this embedder returns.
            model_name: Model to load. When omitted, the library default is used.
            batch_size: Number of texts passed to the model in one call.
            kwargs: Extra keyword arguments for the FastEmbed constructor.
        """
        # The extra is optional, so load it only when this embedder is selected.
        from fastembed import TextEmbedding  # noqa: PLC0415

        options = dict(kwargs or {})
        if model_name is not None:
            options["model_name"] = model_name
        self._model = TextEmbedding(**options)
        self.model_name = model_name or self._model.model_name
        self.dimensions = dimensions
        self._batch_size = batch_size

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts and return one vector for each text, in input order."""
        if not texts:
            return []

        def compute() -> list[list[float]]:
            vectors = self._model.embed(texts, batch_size=self._batch_size)
            return [vector.astype(float).tolist() for vector in vectors]

        return await asyncio.to_thread(compute)


class EmbeddingCache:
    """Compute each text's vector once and keep it in the memory store.

    A graph records the embedding model and dimensions of its first write, so
    vectors from two models never mix.
    """

    def __init__(self, memory_store: MemoryStore, embedder: Embedder) -> None:
        """Cache the vectors of one embedder in one memory store."""
        self._memory_store = memory_store
        self._embedder = embedder

    async def ensure(self, key: GraphKey, texts: list[str]) -> dict[str, list[float]]:
        """Return vectors by text hash, embedding only the texts not yet stored.

        Args:
            key: Graph the vectors belong to.
            texts: Texts to embed. Duplicates produce one vector.

        Returns:
            A mapping from each text hash to its vector.

        Raises:
            ConfigurationError: The graph records another embedding model, or the
                embedder returned vectors of the wrong count or length.
        """
        model = self._embedder.model_name
        configured = GraphEmbedding(model, self._embedder.dimensions)
        stored = await self._memory_store.read(
            lambda transaction: transaction.get_graph_embedding(
                key.tenant, key.graph_uuid
            )
        )
        if stored is not None and stored != configured:
            raise ConfigurationError(
                "The graph uses a different embedding model or vector length."
            )

        by_hash = {ContentHash.of(text): text for text in texts}
        cached = await self._memory_store.read(
            lambda transaction: transaction.get_embeddings(model, list(by_hash))
        )
        if any(len(vector) != configured.dimensions for vector in cached.values()):
            raise ConfigurationError(
                "The cached vectors have a different length than the embedder."
            )
        missing = [digest for digest in by_hash if digest not in cached]
        computed: dict[str, list[float]] = {}
        if missing:
            vectors = await self._embedder.embed(
                [by_hash[digest] for digest in missing]
            )
            if len(vectors) != len(missing) or any(
                len(vector) != configured.dimensions for vector in vectors
            ):
                raise ConfigurationError("The embedder returned incompatible vectors.")
            computed = dict(zip(missing, vectors, strict=True))
            await self._memory_store.write(
                lambda transaction: transaction.put_embeddings(model, computed)
            )
        if stored is None:
            stored = await self._memory_store.write(
                lambda transaction: transaction.set_graph_embedding(
                    key.tenant, key.graph_uuid, configured
                )
            )
            if stored != configured:
                raise ConfigurationError(
                    "The graph uses a different embedding model or vector length."
                )
        return cached | computed


class EmbedderFactory:
    """Creates the embedder selected by the client settings."""

    @staticmethod
    def build(settings: MemorySettings) -> Embedder:
        """Build the configured embedder from settings.

        Args:
            settings: Settings that hold the embedding provider and its options.

        Returns:
            The embedder selected by ``embedding_provider``.

        Raises:
            ConfigurationError: If the provider is unknown or a required setting
                is absent.
        """
        provider = settings.embedding_provider
        dimensions = settings.embedding_dimensions
        if dimensions is None:
            raise ConfigurationError("embedding_dimensions is required")
        if provider == "fastembed":
            return FastEmbedEmbedder(
                dimensions=dimensions,
                model_name=settings.embedding_model,
                batch_size=settings.embedding_batch_size,
                kwargs=settings.embedding_fastembed_kwargs,
            )
        if provider == "endpoint":
            if not settings.embedding_model:
                raise ConfigurationError("embedding_model is required")
            if not settings.embedding_base_url:
                raise ConfigurationError("embedding_base_url is required")
            return EndpointEmbedder(
                model_name=settings.embedding_model,
                dimensions=dimensions,
                base_url=settings.embedding_base_url,
                api_key=settings.embedding_api_key,
                batch_size=settings.embedding_batch_size,
            )
        raise ConfigurationError("embedding_provider must be fastembed or endpoint")
