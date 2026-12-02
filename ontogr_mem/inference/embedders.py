"""Embedder implementations and the shared embedding cache."""

import asyncio
from pathlib import Path
from typing import Any, Literal

from openai import OpenAI
from pydantic import SecretStr

from ontogr_mem._extras import import_extra
from ontogr_mem.errors import ConfigurationError
from ontogr_mem.inference.encoding import encoding_profile
from ontogr_mem.inference.endpoint import EndpointEmbedder
from ontogr_mem.inference.fastembed_options import prepare_execution_options
from ontogr_mem.inference.ports import ContentHash, Embedder
from ontogr_mem.memory_store.ports import MemoryStore
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.records import GraphEmbedding
from ontogr_mem.paths import model_cache_directory
from ontogr_mem.resilience import CircuitBreaker, RateLimiter
from ontogr_mem.settings import MemorySettings


DEFAULT_FASTEMBED_MODEL = "ibm-granite/granite-embedding-small-english-r2"
_DIMENSION_PROBE_TEXT = "embedding dimension probe"
_MAX_DIMENSIONS = 4000


class FastEmbedEmbedder:
    """Embedder that runs a local model through FastEmbed."""

    def __init__(
        self,
        *,
        model_name: str | None = None,
        batch_size: int = 64,
        kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Load the local model and read its vector width from it.

        Args:
            model_name: Model to load. Overrides the ``model_name`` entry of
                ``kwargs``. When both are omitted, the default model is used.
            batch_size: Number of texts passed to the model in one call.
            kwargs: Extra keyword arguments for the FastEmbed constructor. Without a
                ``cache_dir`` entry, models are cached in the package cache. The
                execution options ``cuda`` and ``providers`` are validated first.

        Raises:
            ConfigurationError: If the execution options are malformed or conflict.
        """
        # The extra is optional, so load it only when this embedder is selected.
        from fastembed import TextEmbedding  # noqa: PLC0415

        options = dict(kwargs or {})
        if model_name is not None:
            options["model_name"] = model_name
        options.setdefault("model_name", DEFAULT_FASTEMBED_MODEL)
        options.setdefault("cache_dir", str(model_cache_directory()))
        prepare_execution_options(options, model_name=str(options["model_name"]))
        self._model = TextEmbedding(**options)
        self.model_name = str(options["model_name"])
        self.dimensions = self._model.embedding_size
        self._profile = encoding_profile(self.model_name)
        self._batch_size = batch_size

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed stored passages and return one vector for each text, in order."""
        if not texts:
            return []
        formatted = [self._profile.document_prefix + text for text in texts]
        return await asyncio.to_thread(
            self._encode, self._model.passage_embed, formatted
        )

    async def embed_query(self, text: str) -> list[float]:
        """Embed one search query with the model's query-side format."""
        formatted = [self._profile.query_prefix + text]
        vectors = await asyncio.to_thread(
            self._encode, self._model.query_embed, formatted
        )
        return vectors[0]

    def _encode(self, encode: Any, texts: list[str]) -> list[list[float]]:
        """Run one FastEmbed encode call and convert its vectors to lists."""
        return [
            vector.astype(float).tolist()
            for vector in encode(texts, batch_size=self._batch_size)
        ]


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
        if provider == "fastembed":
            return FastEmbedEmbedder(
                model_name=fastembed_model_name(settings),
                batch_size=settings.embedding_batch_size,
                kwargs=settings.embedding_fastembed_kwargs,
            )
        if provider == "endpoint":
            if not settings.embedding_model:
                raise ConfigurationError("embedding_model is required")
            if not settings.embedding_base_url:
                raise ConfigurationError("embedding_base_url is required")
            dimensions = settings.embedding_dimensions
            if dimensions is None:
                dimensions = discover_endpoint_dimensions(
                    model_name=settings.embedding_model,
                    base_url=settings.embedding_base_url,
                    api_key=settings.embedding_api_key,
                )
            breaker = (
                CircuitBreaker(
                    failure_threshold=settings.embedding_breaker_threshold,
                    recovery_timeout=settings.embedding_breaker_recovery_s,
                )
                if settings.embedding_breaker_threshold is not None
                else None
            )
            limiter = (
                RateLimiter(settings.embedding_requests_per_minute)
                if settings.embedding_requests_per_minute is not None
                else None
            )
            return EndpointEmbedder(
                model_name=settings.embedding_model,
                dimensions=dimensions,
                base_url=settings.embedding_base_url,
                api_key=settings.embedding_api_key,
                batch_size=settings.embedding_batch_size,
                breaker=breaker,
                limiter=limiter,
            )
        raise ConfigurationError("embedding_provider must be fastembed or endpoint")


_ENDPOINT_PAIR_HINT = (
    "Set both MEMORY_EMBEDDING_MODEL and MEMORY_EMBEDDING_BASE_URL for an "
    "endpoint, or set MEMORY_EMBEDDING_PROVIDER=fastembed for a local model."
)


def choose_provider(settings: MemorySettings) -> Literal["fastembed", "endpoint"]:
    """Return the provider that select_embedder uses, without loading anything.

    Both MEMORY_EMBEDDING_MODEL and MEMORY_EMBEDDING_BASE_URL select an endpoint.
    With neither set, the local FastEmbed model is used. Setting only one of them
    is an error unless MEMORY_EMBEDDING_PROVIDER=fastembed is given.

    Args:
        settings: Settings that hold the embedding provider and its options.

    Returns:
        "endpoint" or "fastembed".

    Raises:
        ConfigurationError: If the endpoint settings are incomplete.
    """
    provider = settings.embedding_provider
    has_model = bool(settings.embedding_model)
    has_base_url = bool(settings.embedding_base_url)
    if (provider == "endpoint" and not (has_model and has_base_url)) or (
        provider is None and has_model != has_base_url
    ):
        raise ConfigurationError(_ENDPOINT_PAIR_HINT, "embedding_model")
    if provider == "fastembed" or not (has_model and has_base_url):
        return "fastembed"
    return "endpoint"


def fastembed_model_name(settings: MemorySettings) -> str:
    """Return the local model that select_embedder loads for these settings.

    The ``model_name`` FastEmbed option wins. MEMORY_EMBEDDING_MODEL names the
    local model only when no endpoint base URL is set.

    Args:
        settings: Settings that hold the embedding model and FastEmbed options.

    Returns:
        The FastEmbed model name, falling back to the default model.
    """
    kwargs = settings.embedding_fastembed_kwargs or {}
    has_base_url = bool(settings.embedding_base_url)
    return str(
        kwargs.get("model_name")
        or (None if has_base_url else settings.embedding_model)
        or DEFAULT_FASTEMBED_MODEL
    )


def model_cached(settings: MemorySettings) -> bool | None:
    """Return whether the local model's cache directory exists, without loading it.

    Args:
        settings: Settings that name the local model and its cache directory.

    Returns:
        True or False for a FastEmbed model with a known repository, or None when
        FastEmbed does not list the model.

    Raises:
        MissingExtraError: If the fastembed extra is not installed.
    """
    module = import_extra("fastembed", "fastembed")
    name = fastembed_model_name(settings)
    description = next(
        (
            item
            for item in module.TextEmbedding.list_supported_models()
            if item["model"].casefold() == name.casefold()
        ),
        None,
    )
    if description is None or not isinstance(description.get("hf"), str):
        return None
    kwargs = settings.embedding_fastembed_kwargs or {}
    cache_dir = kwargs.get("cache_dir")
    cache = Path(cache_dir) if isinstance(cache_dir, str) else model_cache_directory()
    organization, repository_name = description["hf"].split("/", 1)
    return (cache / f"models--{organization}--{repository_name}").is_dir()


def discover_endpoint_dimensions(
    *, model_name: str, base_url: str, api_key: SecretStr | None
) -> int:
    """Embed a probe text once and return the width of the endpoint's vectors.

    Args:
        model_name: Model identifier sent with the probe request.
        base_url: Root URL of the endpoint.
        api_key: Bearer token for the endpoint, when it needs one.

    Returns:
        The number of components in the returned vector.

    Raises:
        ConfigurationError: If the endpoint returns no vector or an unusable width.
    """
    client = OpenAI(
        base_url=base_url,
        api_key=api_key.get_secret_value() if api_key is not None else "not-required",
        max_retries=0,
    )
    # The SDK fills these from OPENAI_ORG_ID and OPENAI_PROJECT_ID. Ambient values
    # must not reach a custom endpoint.
    client.organization = None
    client.project = None
    try:
        response = client.embeddings.create(
            model=model_name, input=[_DIMENSION_PROBE_TEXT]
        )
    finally:
        client.close()
    width = len(response.data[0].embedding) if response.data else 0
    if not 1 <= width <= _MAX_DIMENSIONS:
        raise ConfigurationError(
            "embedding endpoint returned no vector with a usable width; set "
            "MEMORY_EMBEDDING_DIMENSIONS."
        )
    return width


def select_embedder(settings: MemorySettings) -> Embedder:
    """Load the embedder that chat, the server and the CLI use.

    Args:
        settings: Settings that hold the embedding provider and its options.

    Returns:
        A ready embedder. A local model is loaded before this function returns,
        and an endpoint width is probed when MEMORY_EMBEDDING_DIMENSIONS is unset.

    Raises:
        ConfigurationError: If the endpoint settings are incomplete or a required
            setting is absent.
    """
    if choose_provider(settings) == "fastembed":
        return FastEmbedEmbedder(
            model_name=fastembed_model_name(settings),
            batch_size=settings.embedding_batch_size,
            kwargs=settings.embedding_fastembed_kwargs,
        )
    return EmbedderFactory.build(
        settings.model_copy(update={"embedding_provider": "endpoint"})
    )
