"""Fixtures shared by the agent integration tests."""

from collections.abc import AsyncGenerator, Callable
from typing import Any

import pytest
from pydantic_ai.models.test import TestModel

from ontogr_mem import AsyncMemory
from ontogr_mem.defaults import DEFAULT_GRAPH_ID
from ontogr_mem.evaluation.scripted import FixedEmbedder


@pytest.fixture(autouse=True)
def quiet_pydantic_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the pydantic_ai startup banner out of test output."""
    monkeypatch.setenv("PYDANTIC_AI_NO_BANNER", "1")


@pytest.fixture
async def chat_memory(
    memory_factory: Callable[..., Any],
) -> AsyncGenerator[AsyncMemory]:
    """Open a client with a stub extraction model and no background worker.

    Pending extraction tasks stay pending, so each test controls what the
    store holds and reads only the episodes and tasks its own run wrote.
    """
    yield await memory_factory(
        llm=TestModel(), embedder=FixedEmbedder(), run_worker=False
    )


@pytest.fixture
async def graph_uuid(chat_memory: AsyncMemory) -> str:
    """Create the graph that the agent reads from and writes to."""
    graph = await chat_memory.graph.create(graph_id=DEFAULT_GRAPH_ID, name="default")
    return graph.uuid
