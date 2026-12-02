"""Default assistant agent: its model, instructions, capability and settings."""

from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.agent import MemoryCapability, build_default_agent
from ontogr_mem.agent.instructions import DEFAULT_INSTRUCTIONS
from ontogr_mem.inference.language_models import LanguageModelFactory
from ontogr_mem.settings import MemorySettings
from tests.unit.agent.stub_memory import StubMemory, as_async_memory


GRAPH = "graph"
RequestCall = tuple[AgentInfo, list[ModelMessage]]


@pytest.fixture(autouse=True)
def quiet_pydantic_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the pydantic_ai startup banner out of test output."""
    monkeypatch.setenv("PYDANTIC_AI_NO_BANNER", "1")


def _recording_model() -> tuple[FunctionModel, list[RequestCall]]:
    """Return a model that replies "ok" and records each request it receives."""
    calls: list[RequestCall] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append((info, messages))
        return ModelResponse(parts=[TextPart("ok")])

    return FunctionModel(respond), calls


def _user_prompt_texts(messages: list[ModelMessage]) -> list[str]:
    """Return the text of every user prompt part in the request messages."""
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


class TestDefaultAgent:
    """Build the default assistant agent from a memory client and an answer model."""

    @pytest.mark.parametrize(
        ("instructions", "expected"),
        [
            (None, DEFAULT_INSTRUCTIONS),
            ("Reply in one word.", "Reply in one word."),
        ],
    )
    async def test_model_sees_caller_instructions_or_the_default(
        self, instructions: str | None, expected: str
    ) -> None:
        """The model sees the caller's instructions, or the default text if none."""
        model, calls = _recording_model()
        agent = build_default_agent(
            as_async_memory(StubMemory()),
            GRAPH,
            model=model,
            instructions=instructions,
        )

        await agent.run("hello")

        info, _ = calls[0]
        assert info.instructions == expected

    async def test_retrieved_memory_is_a_request_part_not_instructions(self) -> None:
        """Retrieved memory reaches the model in the request, not the instructions."""
        model, calls = _recording_model()
        stub = StubMemory(facts=[("fact-1", "Ana works at Acme")])
        agent = build_default_agent(as_async_memory(stub), GRAPH, model=model)

        await agent.run("Where does Ana work?")

        info, messages = calls[0]
        assert info.instructions is not None
        assert "Ana works at Acme" not in info.instructions
        assert any(
            "[fact-1] Ana works at Acme" in text
            for text in _user_prompt_texts(messages)
        )

    async def test_supplied_capability_sets_the_tools_and_writes(self) -> None:
        """A supplied capability decides the tools offered and the writes made."""
        model, calls = _recording_model()
        stub = StubMemory()
        capability = MemoryCapability(
            as_async_memory(stub), GRAPH, tools=(), write=False
        )
        agent = build_default_agent(
            as_async_memory(stub), GRAPH, model=model, capability=capability
        )

        result = await agent.run("hello")

        info, _ = calls[0]
        assert result.output == "ok"
        assert info.function_tools == []
        assert stub.episodes == []

    def test_rejects_a_capability_built_on_another_memory(self) -> None:
        """The capability must read from the same client as the agent."""
        model, _ = _recording_model()
        capability = MemoryCapability(as_async_memory(StubMemory()), GRAPH, tools=())

        with pytest.raises(ValueError):
            build_default_agent(
                as_async_memory(StubMemory()),
                GRAPH,
                model=model,
                capability=capability,
            )

    async def test_unconfigured_model_receives_no_request_settings(self) -> None:
        """Without LLM request settings the model gets no settings from the agent."""
        model, calls = _recording_model()
        agent = build_default_agent(as_async_memory(StubMemory()), GRAPH, model=model)

        await agent.run("hello")

        info, _ = calls[0]
        assert not info.model_settings

    async def test_configured_request_settings_reach_the_model(self) -> None:
        """The timeout, output cap and extra body of the answer model reach it."""
        settings = MemorySettings(
            _env_file=None,
            llm_timeout_s=42,
            llm_max_output_tokens=500,
            llm_extra_body={"thinking": {"type": "disabled"}},
        )
        model, calls = _recording_model()
        configured = LanguageModelFactory.configure(model, settings)
        agent = build_default_agent(
            as_async_memory(StubMemory()), GRAPH, model=configured
        )

        await agent.run("hello")

        info, _ = calls[0]
        request_settings: dict[str, Any] = dict(info.model_settings or {})
        assert request_settings["timeout"] == 42
        assert request_settings["max_tokens"] == 500
        assert request_settings["extra_body"] == {"thinking": {"type": "disabled"}}
