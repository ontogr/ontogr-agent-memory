"""Shared setup for search and traversal tests."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

import pytest

from ontogr_mem import AsyncMemory
from ontogr_mem.evaluation.scripted import FixedEmbedder
from ontogr_mem.models.edges import AddEdgeResult, EdgeNodeRef
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.models.tasks import Task
from tests.integration.helpers.replay import RecordedCrossEncoder, RecordedEmbedder


class GraphSeeder:
    """Write graph records through the public client and wait for projection."""

    def __init__(self, memory: AsyncMemory) -> None:
        """Bind the seeder to one client."""
        self.memory = memory

    async def graph(self, graph_id: str = "search-fixture") -> Any:
        """Create a standalone graph for one test."""
        return await self.memory.graph.create(graph_id=graph_id)

    async def edge(
        self,
        graph: Any,
        source: str | EdgeNodeRef,
        target: str | EdgeNodeRef,
        predicate: str,
        fact: str,
        **kwargs: Any,
    ) -> AddEdgeResult:
        """Add one direct edge and require its task to succeed."""
        result = await self.memory.graph.edge.add(
            graph.uuid,
            source_node=(
                EdgeNodeRef(name=source) if isinstance(source, str) else source
            ),
            target_node=(
                EdgeNodeRef(name=target) if isinstance(target, str) else target
            ),
            fact_name=predicate,
            fact=fact,
            **kwargs,
        )
        await self._wait(result.task)
        return result

    async def nodes(self, graph: Any, *inputs: NodeInput) -> list[str]:
        """Add nodes and return their identifiers in write order."""
        task: Task = await self.memory.graph.node.add(graph.uuid, nodes=list(inputs))
        done = await self._wait(task)
        return list(done.result.node_uuids or []) if done.result else []

    async def _wait(self, task: Task) -> Task:
        """Wait for a task and fail the test if it does not succeed."""
        done = await self.memory.task.wait(task.uuid, timeout=15)
        assert done.status == "succeeded", f"task {task.uuid}: {done.error}"
        return done


@pytest.fixture
async def search_client(
    memory_factory: Callable[..., Any],
    search_embedder: RecordedEmbedder,
    recorded_cross_encoder: RecordedCrossEncoder,
) -> AsyncMemory:
    """Create a client with recorded vectors and cross-encoder scores."""
    return await memory_factory(
        embedder=search_embedder, cross_encoder=recorded_cross_encoder
    )


@pytest.fixture
def seeder(search_client: AsyncMemory) -> GraphSeeder:
    """Return a seeder bound to the recorded client."""
    return GraphSeeder(search_client)


@pytest.fixture
async def stub_seeder(memory_factory: Callable[..., Any]) -> GraphSeeder:
    """Return a seeder whose client embeds every text with one fixed vector."""
    return GraphSeeder(await memory_factory(embedder=FixedEmbedder()))


def aware(value: str) -> datetime:
    """Parse a timezone-aware timestamp used as a test fixture."""
    return datetime.fromisoformat(value)
