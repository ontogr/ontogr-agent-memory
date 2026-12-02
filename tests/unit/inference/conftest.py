"""Route provider HTTP calls to a stub transport that records each request."""

from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from pydantic_ai.providers import _openai_compatible
from pydantic_ai.providers import anthropic as anthropic_provider


@pytest.fixture
def stub_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[dict[str, Any]], list[httpx2.Request]]:
    """Install a stub transport that answers each request with one reply.

    The returned function takes a JSON body, or a server-sent event stream as text,
    and returns the list that collects every request as it would go on the wire.
    """

    def install(reply: dict[str, Any] | str) -> list[httpx2.Request]:
        seen: list[httpx2.Request] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            seen.append(request)
            if isinstance(reply, str):
                return httpx2.Response(
                    200, text=reply, headers={"content-type": "text/event-stream"}
                )
            return httpx2.Response(200, json=reply)

        def create_client() -> httpx2.AsyncClient:
            return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))

        monkeypatch.setattr(
            _openai_compatible, "create_async_httpx2_client", create_client
        )
        monkeypatch.setattr(
            anthropic_provider, "create_async_httpx2_client", create_client
        )
        return seen

    return install
