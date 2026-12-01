"""Verify that node submissions become durable and visible after projection."""

from collections.abc import Callable
from typing import Any

import pytest

from ontogr_mem.errors import IdempotencyConflictError
from ontogr_mem.models.nodes import NodeInput
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import RecordedEmbedder, recording_path


class StubEmbedder:
    """Provide vectors without an external request for submission tests."""

    model_name = "recording-test"
    dimensions = 2

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one fixed vector for each input text."""
        return [[0.0, 1.0] for _ in texts]


class TestGraphNode:
    """Exercise the client and worker together against SQLite and FalkorDB."""

    async def test_add_nodes_succeeds_with_node_uuids(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """Wait for two submitted nodes and read them back by their UUIDs."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="node-writes")
        task = await memory.graph.node.add(
            graph.uuid, nodes=[NodeInput(name="Lyra"), NodeInput(name="Orion")]
        )

        done = await memory.task.wait(task.uuid, timeout=10)

        assert done.status == "succeeded"
        assert done.result is not None
        assert done.result.node_uuids is not None
        nodes = [
            await memory.graph.node.get(graph.uuid, uuid)
            for uuid in done.result.node_uuids
        ]
        assert [node.name for node in nodes] == ["Lyra", "Orion"]
        assert_artifact(
            recording_path(
                "test_node_writes",
                "test_add_nodes_succeeds_with_node_uuids",
                kind="artifacts",
            ),
            {"status": done.status, "node_names": [node.name for node in nodes]},
        )

    async def test_repeat_key_returns_original_task(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A repeated node write returns the original task."""
        memory = await memory_factory(embedder=StubEmbedder(), run_worker=False)
        graph = await memory.graph.create(graph_id="node-idempotency")
        arguments = {
            "nodes": [NodeInput(name="Lyra")],
            "idempotency_key": "node-write-1",
        }

        first = await memory.graph.node.add(graph.uuid, **arguments)
        second = await memory.graph.node.add(graph.uuid, **arguments)

        assert second.uuid == first.uuid
        assert_artifact(
            recording_path(
                "test_node_writes",
                "test_repeat_key_returns_original_task",
                kind="artifacts",
            ),
            {"same_task": second.uuid == first.uuid},
        )

    async def test_reused_key_with_other_arguments_raises_conflict(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Reject a node write that changes arguments for an existing key."""
        memory = await memory_factory(embedder=StubEmbedder(), run_worker=False)
        graph = await memory.graph.create(graph_id="node-conflict")
        await memory.graph.node.add(
            graph.uuid,
            nodes=[NodeInput(name="Lyra")],
            idempotency_key="node-write-2",
        )

        with pytest.raises(IdempotencyConflictError):
            await memory.graph.node.add(
                graph.uuid,
                nodes=[NodeInput(name="Orion")],
                idempotency_key="node-write-2",
            )
        assert_artifact(
            recording_path(
                "test_node_writes",
                "test_reused_key_with_other_arguments_raises_conflict",
                kind="artifacts",
            ),
            {"conflict_rejected": True},
        )
