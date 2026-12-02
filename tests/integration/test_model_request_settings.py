"""Send language model request settings with the calls an episode makes."""

from collections.abc import Callable
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile


class StubEmbedder:
    """Embed text without calling an external model."""

    model_name = "request-settings-test"
    dimensions = 2

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one fixed vector for each input text."""
        return [[0.0, 1.0] for _ in texts]


class RequestRecorder(FunctionModel):
    """Language model that records the request settings of each call."""

    def __init__(self) -> None:
        """Install a responder that records every request it receives."""
        self.requests: list[dict[str, Any]] = []
        super().__init__(
            self._respond,
            model_name="request-recorder",
            profile=ModelProfile(supports_thinking=True),
        )

    async def _respond(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        """Record the request and answer with an empty output."""
        self.requests.append(
            {
                "model_settings": info.model_settings,
                "thinking": info.model_request_parameters.thinking,
                "output_tools": [tool.name for tool in info.output_tools],
                "allow_text_output": info.allow_text_output,
            }
        )
        if info.output_tools:
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {})])
        return ModelResponse(parts=[TextPart("{}")])


class TestModelRequestSettings:
    """Verify that the configured request settings reach the model calls."""

    async def test_unset_settings_keep_the_default_tool_output_request(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Send tool-call output with no extra settings when none are configured."""
        recorder = RequestRecorder()
        memory = await memory_factory(
            llm=recorder, small_llm=recorder, embedder=StubEmbedder()
        )
        graph = await memory.graph.create(graph_id="request-settings-default")
        result = await memory.graph.episode.add(
            graph.uuid, data="Ada is the founder of Acme Corporation."
        )
        await memory.task.wait(result.task.uuid, timeout=30)

        assert recorder.requests
        for request in recorder.requests:
            assert request["model_settings"] is None or not request["model_settings"]
            assert request["output_tools"] == ["final_result"]
            assert request["allow_text_output"] is False

    async def test_configured_settings_reach_every_model_call(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
    ) -> None:
        """Apply the output mode and provider settings to each model call."""
        recorder = RequestRecorder()
        configured = settings.model_copy(
            update={
                "llm_output_mode": "prompted",
                "llm_max_output_tokens": 512,
                "llm_timeout_s": 30.0,
                "llm_reasoning_effort": "low",
                "llm_extra_body": {"seed": 7},
            }
        )
        memory = await memory_factory(
            llm=recorder,
            small_llm=recorder,
            embedder=StubEmbedder(),
            settings=configured,
        )
        graph = await memory.graph.create(graph_id="request-settings-configured")
        result = await memory.graph.episode.add(
            graph.uuid, data="Ada is the founder of Acme Corporation."
        )
        await memory.task.wait(result.task.uuid, timeout=30)

        assert recorder.requests
        for request in recorder.requests:
            assert request["model_settings"] == {
                "max_tokens": 512,
                "timeout": 30.0,
                "extra_body": {"seed": 7},
            }
            assert request["thinking"] == "low"
            assert request["output_tools"] == []
            assert request["allow_text_output"] is True
