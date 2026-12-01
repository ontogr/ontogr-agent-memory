"""Embedding endpoint requests against a stub transport."""

import json
from collections.abc import Callable

import httpx2
import pytest

from ontogr_mem.inference.endpoint import EndpointEmbedder


AMBIENT_CREDENTIALS = {
    "OPENAI_API_KEY": "ambient-openai-key",
    "OPENAI_ORG_ID": "ambient-openai-org",
    "OPENAI_PROJECT_ID": "ambient-openai-project",
}

EMBEDDING_REPLY = {
    "object": "list",
    "model": "embed-model",
    "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 2.0]}],
    "usage": {"prompt_tokens": 1, "total_tokens": 1},
}


class TestEndpointEmbedder:
    """Send embedding requests without ambient OpenAI credentials."""

    async def test_request_gets_no_ambient_openai_credentials(
        self,
        monkeypatch: pytest.MonkeyPatch,
        stub_transport: Callable[[dict], list[httpx2.Request]],
    ) -> None:
        """Keep OpenAI key, organization and project from a custom endpoint."""
        for name, value in AMBIENT_CREDENTIALS.items():
            monkeypatch.setenv(name, value)
        seen = stub_transport(EMBEDDING_REPLY)
        embedder = EndpointEmbedder(
            model_name="embed-model", dimensions=2, base_url="http://stub.test/v1"
        )

        vectors = await embedder.embed(["text"])

        assert vectors == [[1.0, 2.0]]
        assert len(seen) == 1
        for value in seen[0].headers.values():
            for ambient in AMBIENT_CREDENTIALS.values():
                assert ambient not in value

    async def test_query_is_sent_as_one_passage_text(
        self, stub_transport: Callable[[dict], list[httpx2.Request]]
    ) -> None:
        """A search query uses the same request and receives its vector back."""
        seen = stub_transport(EMBEDDING_REPLY)
        embedder = EndpointEmbedder(
            model_name="embed-model", dimensions=2, base_url="http://stub.test/v1"
        )

        vector = await embedder.embed_query("text")

        assert vector == [1.0, 2.0]
        assert json.loads(seen[0].content)["input"] == ["text"]
