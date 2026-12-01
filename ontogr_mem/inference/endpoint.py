"""Adapters for a generic chat completions endpoint."""

from pydantic import SecretStr
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.settings import MemorySettings


class EndpointEmbedder:
    """Embedder that calls a generic embeddings endpoint over HTTP."""

    def __init__(
        self,
        *,
        model_name: str,
        dimensions: int,
        base_url: str,
        api_key: SecretStr | None = None,
        batch_size: int = 64,
    ) -> None:
        """Store the endpoint and create its client.

        Args:
            model_name: Model identifier sent with each embeddings request.
            dimensions: Length of every vector the endpoint returns.
            base_url: Root URL of the endpoint.
            api_key: Secret sent as the bearer token, when the endpoint needs one.
            batch_size: Maximum number of texts in one request.
        """
        self.model_name = model_name
        self.dimensions = dimensions
        self._batch_size = batch_size
        provider = OpenAIProvider(
            base_url=base_url,
            api_key=api_key.get_secret_value()
            if api_key is not None
            else "not-required",
        )
        # The SDK fills these from OPENAI_ORG_ID and OPENAI_PROJECT_ID. Ambient
        # values must not reach a custom endpoint.
        provider.client.organization = None
        provider.client.project = None
        self._client = provider.client

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts and return one vector for each text, in input order."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            response = await self._client.embeddings.create(
                model=self.model_name, input=batch
            )
            for item in sorted(response.data, key=lambda data: data.index):
                vectors.append([float(component) for component in item.embedding])
        return vectors


class LanguageModelFactory:
    """Creates the language model served by the configured chat endpoint."""

    @staticmethod
    def build(settings: MemorySettings, *, model_name: str | None = None) -> Model:
        """Build a language model from the configured endpoint.

        Args:
            settings: Settings that hold the endpoint URL, key and model identifier.
            model_name: Overrides ``llm_model``, used for the small model.

        Returns:
            A model ready for ``pydantic_ai.Agent``.

        Raises:
            ConfigurationError: If the URL or the model identifier is missing.
        """
        name = model_name or settings.llm_model
        if not name:
            raise ConfigurationError("llm_model is required")
        if not settings.llm_base_url:
            raise ConfigurationError("llm_base_url is required")
        provider = OpenAIProvider(
            base_url=settings.llm_base_url,
            api_key=(
                settings.llm_api_key.get_secret_value()
                if settings.llm_api_key is not None
                else None
            ),
        )
        return OpenAIChatModel(name, provider=provider)
