"""Exercise projection recovery and embedding model checks with FalkorDB."""

import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from falkordb.asyncio.graph import AsyncGraph

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.graphstore.falkordb.driver import FalkorDriver
from ontogr_mem.graphstore.falkordb.projection import FalkorProjection
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.nodes import NodeInput
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.falkordb import falkordb_url
from tests.integration.helpers.replay import RecordedEmbedder, recording_path


class TestGraphProjection:
    """Verify retry behavior and refusal of incompatible graph embeddings."""

    async def test_failed_apply_keeps_task_processing_then_succeeds(
        self,
        memory_factory: Callable[..., Any],
        embedder: RecordedEmbedder,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A transient driver failure leaves one durable task for the next poll."""
        failed = asyncio.Event()
        original_query = AsyncGraph.query
        should_fail = True

        async def fail_first_entity_write(
            graph: AsyncGraph, query: str, params: dict[str, Any] | None = None
        ) -> Any:
            nonlocal should_fail
            if should_fail and query.startswith("MERGE (n:Entity"):
                should_fail = False
                failed.set()
                raise RuntimeError("temporary projection failure")
            return await original_query(graph, query, params)

        monkeypatch.setattr(AsyncGraph, "query", fail_first_entity_write)
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="projection-retry")
        task = await memory.graph.node.add(graph.uuid, nodes=[NodeInput(name="Lyra")])

        await asyncio.wait_for(failed.wait(), timeout=10)
        for _ in range(40):
            current = await memory.task.get(task.uuid)
            if current.error is not None:
                break
            await asyncio.sleep(0.025)
        assert current.status == "processing"
        assert current.error is not None
        assert current.error.code == "projection_failed"

        done = await memory.task.wait(task.uuid, timeout=10)
        assert done.status == "succeeded"
        assert done.error is None
        assert done.result is not None
        assert done.result.node_uuids
        node = await memory.graph.node.get(graph.uuid, done.result.node_uuids[0])
        assert node.name == "Lyra"
        assert_artifact(
            recording_path(
                "test_projection",
                "test_failed_apply_keeps_task_processing_then_succeeds",
                kind="artifacts",
            ),
            {"task_status": done.status, "node_name": node.name},
        )

    async def test_other_embedding_model_is_refused(self) -> None:
        """A graph cannot be reopened with a different embedding model."""
        key = GraphKey("model_refusal", "graph-model-refusal")
        driver = FalkorDriver.from_url(falkordb_url())
        try:
            await FalkorProjection(driver, model="model-one").ensure_graph(key, 3)
            with pytest.raises(ConfigurationError):
                await FalkorProjection(driver, model="model-two").ensure_graph(key, 3)
            assert_artifact(
                recording_path(
                    "test_projection",
                    "test_other_embedding_model_is_refused",
                    kind="artifacts",
                ),
                {"incompatible_model_refused": True},
            )
        finally:
            await driver.graph(key).delete()
            await driver.close()
