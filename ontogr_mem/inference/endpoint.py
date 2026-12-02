"""Adapters for a generic chat completions endpoint."""

import asyncio
import random

from openai import APIError
from pydantic import SecretStr
from pydantic_ai.providers.openai import OpenAIProvider

from ontogr_mem.inference.ports import EmbeddingError
from ontogr_mem.resilience import (
    CircuitBreaker,
    Kind,
    RateLimiter,
    backoff_delay,
    call_with_breaker,
    classify,
)


_MAX_ATTEMPTS = 3
_BACKOFF_BASE_S = 0.5
_BACKOFF_MAX_S = 8.0


def _endpoint_error_kind(exc: BaseException) -> Kind | None:
    """Classify endpoint failures; other exceptions do not touch the breaker."""
    if isinstance(exc, EmbeddingError):
        return classify(exc)
    return None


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
        breaker: CircuitBreaker | None = None,
        limiter: RateLimiter | None = None,
    ) -> None:
        """Store the endpoint and create its client.

        Args:
            model_name: Model identifier sent with each embeddings request.
            dimensions: Length of every vector the endpoint returns.
            base_url: Root URL of the endpoint.
            api_key: Secret sent as the bearer token, when the endpoint needs one.
            batch_size: Maximum number of texts in one request.
            breaker: Circuit breaker shared by every request, or None.
            limiter: Request-start limit shared by every request, or None.
        """
        self.model_name = model_name
        self.dimensions = dimensions
        self._batch_size = batch_size
        self._breaker = breaker
        self._limiter = limiter
        self._rng = random.Random()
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
        # embed owns the retry policy, so the SDK does not retry underneath it.
        provider.client.max_retries = 0
        self._client = provider.client

    async def embed_query(self, text: str) -> list[float]:
        """Embed one search query with the same request used for passages."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts and return one vector for each text, in input order.

        Transient endpoint failures are retried with backoff. Terminal failures
        raise at once, and an open circuit raises without sending a request.
        """
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(await self._embed_batch(batch))
        return vectors

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        attempt = 0
        while True:
            if self._limiter is not None:
                await self._limiter.acquire()
            if self._breaker is not None and not self._breaker.allow_request():
                raise EmbeddingError("embedding endpoint circuit is open")
            try:
                return await call_with_breaker(
                    lambda: self._request(batch), self._breaker, _endpoint_error_kind
                )
            except EmbeddingError as error:
                attempt += 1
                if attempt == _MAX_ATTEMPTS or classify(error) is Kind.TERMINAL:
                    raise
            await asyncio.sleep(
                backoff_delay(
                    attempt - 1,
                    base_s=_BACKOFF_BASE_S,
                    max_s=_BACKOFF_MAX_S,
                    rng=self._rng,
                )
            )

    async def _request(self, batch: list[str]) -> list[list[float]]:
        try:
            response = await self._client.embeddings.create(
                model=self.model_name, input=batch
            )
        except APIError as error:
            raise EmbeddingError("embedding endpoint request failed") from error
        return [
            [float(component) for component in item.embedding]
            for item in sorted(response.data, key=lambda data: data.index)
        ]
