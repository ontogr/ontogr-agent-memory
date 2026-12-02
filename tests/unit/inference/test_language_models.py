"""Select the language model provider and share one concurrency limit."""

import asyncio
import json
from collections.abc import Callable

import httpx2
import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models import ModelRequestParameters, override_allow_model_requests
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.inference.language_models import LanguageModelFactory
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings


AMBIENT_CREDENTIALS = {
    "OPENAI_API_KEY": "ambient-openai-key",
    "OPENAI_ORG_ID": "ambient-openai-org",
    "OPENAI_PROJECT_ID": "ambient-openai-project",
    "ANTHROPIC_API_KEY": "ambient-anthropic-key",
}

OPENAI_REPLY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "local-model",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}

ANTHROPIC_EVENTS: list[tuple[str, dict[str, object]]] = [
    (
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 0},
            },
        },
    ),
    (
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    ),
    (
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "ok"},
        },
    ),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    (
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 1},
        },
    ),
    ("message_stop", {"type": "message_stop"}),
]

ANTHROPIC_STREAM = "".join(
    f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in ANTHROPIC_EVENTS
)


def _set_ambient_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in AMBIENT_CREDENTIALS.items():
        monkeypatch.setenv(name, value)


def _assert_no_ambient_credentials(request: httpx2.Request) -> None:
    for value in request.headers.values():
        for ambient in AMBIENT_CREDENTIALS.values():
            assert ambient not in value


class TestLanguageModelFactory:
    """Choose the provider from the model name."""

    def test_anthropic_prefix_selects_anthropic_provider(self) -> None:
        """Build an Anthropic model without a compatible endpoint URL."""
        settings = MemorySettings(
            _env_file=None,
            llm_model="anthropic:claude-sonnet-4-5",
            llm_api_key="test-key",
        )

        model = LanguageModelFactory.build(settings)

        assert model.system == "anthropic"
        assert model.model_name == "claude-sonnet-4-5"

    def test_other_names_use_the_compatible_endpoint(self) -> None:
        """Build an OpenAI-compatible chat model for a plain model name."""
        settings = MemorySettings(
            _env_file=None,
            llm_model="local-model",
            llm_base_url="http://localhost:9/v1",
        )

        model = LanguageModelFactory.build(settings)

        assert model.system == "openai"
        assert model.model_name == "local-model"

    def test_compatible_endpoint_requires_base_url(self) -> None:
        """Reject a plain model name when no endpoint URL is configured."""
        settings = MemorySettings(_env_file=None, llm_model="local-model")

        with pytest.raises(ConfigurationError, match="llm_base_url"):
            LanguageModelFactory.build(settings)

    async def test_compatible_endpoint_gets_no_ambient_openai_credentials(
        self,
        monkeypatch: pytest.MonkeyPatch,
        stub_transport: Callable[[dict], list[httpx2.Request]],
    ) -> None:
        """Keep OpenAI key, organization and project from a custom endpoint."""
        _set_ambient_credentials(monkeypatch)
        seen = stub_transport(OPENAI_REPLY)
        settings = MemorySettings(
            _env_file=None,
            llm_model="local-model",
            llm_base_url="http://stub.test/v1",
        )
        model = LanguageModelFactory.build(settings)

        with override_allow_model_requests(True):
            await model.request(_prompt(), None, ModelRequestParameters())

        assert len(seen) == 1
        _assert_no_ambient_credentials(seen[0])

    async def test_compatible_endpoint_receives_the_configured_key(
        self,
        monkeypatch: pytest.MonkeyPatch,
        stub_transport: Callable[[dict], list[httpx2.Request]],
    ) -> None:
        """Send the configured LLM key as the bearer token."""
        _set_ambient_credentials(monkeypatch)
        seen = stub_transport(OPENAI_REPLY)
        settings = MemorySettings(
            _env_file=None,
            llm_model="local-model",
            llm_base_url="http://stub.test/v1",
            llm_api_key="configured-key",
        )
        model = LanguageModelFactory.build(settings)

        with override_allow_model_requests(True):
            await model.request(_prompt(), None, ModelRequestParameters())

        assert seen[0].headers["authorization"] == "Bearer configured-key"

    async def test_anthropic_endpoint_gets_no_ambient_anthropic_key(
        self,
        monkeypatch: pytest.MonkeyPatch,
        stub_transport: Callable[[dict], list[httpx2.Request]],
    ) -> None:
        """Keep the Anthropic key from a custom endpoint."""
        _set_ambient_credentials(monkeypatch)
        seen = stub_transport(ANTHROPIC_STREAM)
        settings = MemorySettings(
            _env_file=None,
            llm_model="anthropic:claude-sonnet-4-5",
            llm_base_url="http://stub.test",
        )
        model = LanguageModelFactory.build(settings)

        with override_allow_model_requests(True):
            await model.request(_prompt(), None, ModelRequestParameters())

        assert len(seen) == 1
        _assert_no_ambient_credentials(seen[0])


def _prompt() -> list[ModelMessage]:
    return [ModelRequest.user_text_prompt("Summarize.")]


class _ConcurrencyTracker:
    """Count model requests that are in flight at the same time."""

    def __init__(self) -> None:
        self.active = 0
        self.peak = 0

    def model(self, name: str) -> FunctionModel:
        """Return a model whose requests overlap for a short time."""
        return FunctionModel(self._respond, model_name=name)

    async def _respond(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.01)
        self.active -= 1
        return ModelResponse(parts=[TextPart("ok")])


class TestSharedConcurrencyLimit:
    """Apply LLM_MAX_CONCURRENCY across the main and small models."""

    @pytest.mark.parametrize(("max_concurrency", "expected_peak"), [(None, 2), (1, 1)])
    async def test_main_and_small_models_share_the_limit(
        self, max_concurrency: int | None, expected_peak: int
    ) -> None:
        """Allow one request at a time across both models when the limit is 1."""
        tracker = _ConcurrencyTracker()
        settings = MemorySettings(_env_file=None, llm_max_concurrency=max_concurrency)
        models = ServiceBootstrap(settings).models(
            llm=tracker.model("main"), small_llm=tracker.model("small")
        )
        assert models.llm is not None
        assert models.small_llm is not None

        await asyncio.gather(
            models.llm.request(_prompt(), None, ModelRequestParameters()),
            models.small_llm.request(_prompt(), None, ModelRequestParameters()),
        )

        assert tracker.peak == expected_peak
