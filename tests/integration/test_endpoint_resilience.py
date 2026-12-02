"""Endpoint embedding retries, circuit breaking and request-rate limits."""

import asyncio
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from pydantic_ai.providers import _openai_compatible

from ontogr_mem import MemorySettings


EMBEDDING_REPLY = {
    "object": "list",
    "model": "resilience-test",
    "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}],
    "usage": {"prompt_tokens": 1, "total_tokens": 1},
}


@pytest.fixture
def endpoint_script(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[list[int | dict[str, Any]]], list[httpx2.Request]]:
    """Answer embedding requests from a script of HTTP statuses or replies.

    Each request takes the next script entry. The last entry repeats once the
    script is used up. The returned list collects every request sent.
    """

    def install(script: list[int | dict[str, Any]]) -> list[httpx2.Request]:
        seen: list[httpx2.Request] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            seen.append(request)
            reply = script[min(len(seen), len(script)) - 1]
            if isinstance(reply, int):
                return httpx2.Response(reply, json={"error": {"message": "scripted"}})
            return httpx2.Response(200, json=reply)

        def create_client() -> httpx2.AsyncClient:
            return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))

        monkeypatch.setattr(
            _openai_compatible, "create_async_httpx2_client", create_client
        )
        return seen

    return install


def endpoint_settings(settings: MemorySettings, **overrides: Any) -> MemorySettings:
    """Return settings that select the test endpoint with the given protections."""
    return settings.model_copy(
        update={
            "embedding_provider": "endpoint",
            "embedding_model": "resilience-test",
            "embedding_base_url": "http://endpoint.test/v1",
            "embedding_dimensions": 2,
            **overrides,
        }
    )


class TestEndpointResilience:
    """Protect the query embedding that search sends to the endpoint."""

    async def test_transient_failures_are_retried_until_the_endpoint_answers(
        self,
        settings: MemorySettings,
        memory_factory: Callable[..., Any],
        endpoint_script: Callable[[list[int | dict[str, Any]]], list[httpx2.Request]],
    ) -> None:
        """Retry two server errors and use the third reply for the search."""
        seen = endpoint_script([500, 503, EMBEDDING_REPLY])
        memory = await memory_factory(settings=endpoint_settings(settings))
        graph = await memory.graph.create(graph_id="endpoint-retry")

        page = await memory.graph.search_edges(graph.uuid, query="Ada knows Grace")

        assert len(seen) == 3
        assert page.degraded == []

    async def test_open_circuit_stops_requests_after_repeated_failures(
        self,
        settings: MemorySettings,
        memory_factory: Callable[..., Any],
        endpoint_script: Callable[[list[int | dict[str, Any]]], list[httpx2.Request]],
    ) -> None:
        """Open after two failed attempts and send nothing while the circuit is open."""
        seen = endpoint_script([500])
        memory = await memory_factory(
            settings=endpoint_settings(settings, embedding_breaker_threshold=2)
        )
        graph = await memory.graph.create(graph_id="endpoint-circuit")

        first = await memory.graph.search_edges(graph.uuid, query="Ada knows Grace")
        second = await memory.graph.search_edges(graph.uuid, query="Ada knows Grace")

        assert len(seen) == 2
        assert first.degraded == ["vector"]
        assert second.degraded == ["vector"]

    async def test_request_starts_wait_for_the_rate_window(
        self,
        settings: MemorySettings,
        memory_factory: Callable[..., Any],
        endpoint_script: Callable[[list[int | dict[str, Any]]], list[httpx2.Request]],
    ) -> None:
        """Hold a second request until the one-minute window has room again."""
        seen = endpoint_script([EMBEDDING_REPLY])
        memory = await memory_factory(
            settings=endpoint_settings(settings, embedding_requests_per_minute=1)
        )
        graph = await memory.graph.create(graph_id="endpoint-rate")
        await memory.graph.search_edges(graph.uuid, query="Ada knows Grace")

        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.2):
                await memory.graph.search_edges(graph.uuid, query="Ada knows Grace")

        assert len(seen) == 1
