"""Verify graph and user deletion across the memory store and the projection."""

from collections.abc import Callable
from typing import Any

import pytest
from falkordb.asyncio import FalkorDB
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.errors import InvalidRequestError, NotFoundError
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.database import StateDatabase
from tests.integration.helpers.replay import recording_path


class StubEmbedder:
    """Supply stable vectors without an external embedding service."""

    model_name = "graph-delete-test"
    dimensions = 2

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector for each supplied text."""
        return [[0.0, 1.0] for _ in texts]


def _graph_rows(settings: MemorySettings, graph_uuid: str) -> dict[str, int]:
    """Count the data rows that still belong to one graph."""
    with StateDatabase(settings) as connection:
        tables = connection.list_tables()
        counts: dict[str, int] = {}
        for table in tables:
            if table == "tasks":
                continue
            columns = set(connection.list_columns(table))
            if "graph_uuid" in columns:
                counts[table] = connection.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE graph_uuid=?", (graph_uuid,)
                ).fetchone()[0]
    return {table: count for table, count in counts.items() if count}


async def _projection_exists(settings: MemorySettings, graph_name: str) -> bool:
    """Report whether FalkorDB still holds a graph with this name."""
    client = FalkorDB.from_url(settings.graph_url)
    try:
        names = await client.list_graphs()
        return graph_name in names
    finally:
        await client.aclose()


def _unused(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Fail if a queued task reaches the model."""
    raise AssertionError("No task of a deleted graph may call the model")


class TestGraphUserDelete:
    """Exercise the veto, task failure and partition removal of deletes."""

    async def test_graph_delete_rejects_user_graph_and_removes_a_standard_graph(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """A user graph is refused and a standard graph is removed with its data."""
        submitter = await memory_factory(
            embedder=StubEmbedder(), llm=FunctionModel(_unused), run_worker=False
        )
        graph = await submitter.graph.create(graph_id="graph-to-delete")
        await submitter.graph.document.add(
            graph.uuid, data="Doomed notes.", document_id="doomed-notes"
        )
        user = await submitter.user.create(user_id="delete-veto-user")
        pending = await submitter.graph.node.add(
            graph.uuid, nodes=[NodeInput(name="Doomed")]
        )
        with pytest.raises(InvalidRequestError):
            await submitter.graph.delete(user.graph_uuid)

        deletion = await submitter.graph.delete(graph.uuid)
        with StateDatabase(settings) as connection:
            status = connection.execute(
                "SELECT status FROM graphs WHERE uuid=?", (graph.uuid,)
            ).fetchone()[0]
        failed = await submitter.task.get(pending.uuid)
        assert status == "deleting"
        assert failed.status == "failed"
        assert failed.error is not None
        assert failed.error.code == "graph_deleted"

        worker = await memory_factory(tenant=tenant, embedder=StubEmbedder())
        done = await worker.task.wait(deletion.uuid, timeout=10)
        assert done.status == "succeeded"
        graph_name = f"{tenant}__{graph.uuid}"
        assert not await _projection_exists(settings, graph_name)
        assert _graph_rows(settings, graph.uuid) == {}
        with StateDatabase(settings) as connection:
            graph_row = connection.execute(
                "SELECT COUNT(*) FROM graphs WHERE uuid=?", (graph.uuid,)
            ).fetchone()[0]
        assert graph_row == 0
        assert_artifact(
            recording_path(
                "test_graph_user_delete",
                "test_graph_delete_rejects_user_graph_and_removes_a_standard_graph",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "marked_deleting": status == "deleting",
                "task_error": failed.error.code,
                "projection_dropped": not await _projection_exists(
                    settings, graph_name
                ),
                "memory_store_rows": sum(_graph_rows(settings, graph.uuid).values()),
            },
        )

    async def test_user_delete_removes_the_user_graph_and_projection(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """Deleting a user removes the profile, its graph and its projection."""
        submitter = await memory_factory(embedder=StubEmbedder())
        user = await submitter.user.create(
            user_id="delete-me", email="delete.me@example.invalid"
        )
        await submitter.user.get_node(user.uuid)
        graph = await submitter.graph.get(user.uuid)
        node = await submitter.graph.node.add(
            graph.uuid, nodes=[NodeInput(name="Private Memory")]
        )
        assert (await submitter.task.wait(node.uuid, timeout=10)).status == "succeeded"

        deletion = await submitter.user.delete(user.uuid)
        done = await submitter.task.wait(deletion.uuid, timeout=10)

        assert done.status == "succeeded"
        with pytest.raises(NotFoundError):
            await submitter.user.get(user.uuid)
        with pytest.raises(NotFoundError):
            await submitter.graph.get(user.uuid)
        assert _graph_rows(settings, graph.uuid) == {}
        with StateDatabase(settings) as connection:
            remaining = connection.execute(
                "SELECT COUNT(*) FROM users WHERE uuid=?", (user.uuid,)
            ).fetchone()[0]
        assert remaining == 0
        graph_name = f"{tenant}__{graph.uuid}"
        assert not await _projection_exists(settings, graph_name)
        assert_artifact(
            recording_path(
                "test_graph_user_delete",
                "test_user_delete_removes_the_user_graph_and_projection",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "user_not_found": True,
                "memory_store_rows": sum(_graph_rows(settings, graph.uuid).values()),
                "projection_dropped": not await _projection_exists(
                    settings, graph_name
                ),
            },
        )
