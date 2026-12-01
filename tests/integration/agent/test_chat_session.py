"""Integration tests for the chat loop on a real client and graph."""

import io
from collections import deque
from collections.abc import AsyncIterator, Callable

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem import AsyncMemory
from ontogr_mem.agent import MemoryCapability
from ontogr_mem.cli.chat import default_graph_uuid, run_chat


def _input_from(lines: list[str]) -> Callable[[str], str]:
    """Return a reader that yields each line in order, then raises EOFError."""
    pending = deque(lines)

    def read_line(prompt: str) -> str:
        if not pending:
            raise EOFError
        return pending.popleft()

    return read_line


async def _noted(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    """Stream the same reply for every turn."""
    yield "noted"


class TestChatSession:
    """A chat session stores its turns and reports tasks it could not wait for."""

    async def test_default_graph_is_created_once_and_reused(
        self, chat_memory: AsyncMemory
    ) -> None:
        """Opening the default graph twice returns the same graph."""
        first = await default_graph_uuid(chat_memory)
        second = await default_graph_uuid(chat_memory)

        assert first == second

    async def test_turns_are_stored_and_unfinished_tasks_are_reported(
        self, chat_memory: AsyncMemory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both turns are stored, and the exit wait reports the pending extraction."""
        monkeypatch.setattr("ontogr_mem.cli.chat._DRAIN_TIMEOUT_SECONDS", 0.2)
        graph_uuid = await default_graph_uuid(chat_memory)
        agent = Agent(
            FunctionModel(stream_function=_noted),
            output_type=str,
            name="assistant",
            capabilities=[MemoryCapability(chat_memory, graph_uuid, tools=())],
        )
        output = io.StringIO()

        await run_chat(
            chat_memory,
            agent,
            input_fn=_input_from(["my code word is amber", "/exit"]),
            output=output,
        )

        episodes = (await chat_memory.graph.episode.list(graph_uuid)).items
        assert {(episode.speaker, episode.content) for episode in episodes} == {
            ("user", "my code word is amber"),
            ("assistant", "noted"),
        }
        assert "Saving timed out; unfinished jobs resume next start." in (
            output.getvalue()
        )
