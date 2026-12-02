"""Verify that node submissions become durable and visible after projection."""

from collections.abc import Callable
from typing import Any

import pytest

from ontogr_mem.errors import IdempotencyConflictError, NotFoundError
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.database import StateDatabase
from tests.integration.helpers.replay import RecordedEmbedder, recording_path


class StubEmbedder:
    """Provide vectors without an external request for submission tests."""

    model_name = "recording-test"
    dimensions = 2

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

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

    async def test_update_renames_node_and_its_edges(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A rename is visible on the node and on edges that mention it."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="node-update")
        added = await memory.graph.node.add(
            graph.uuid, nodes=[NodeInput(name="Lyra", attributes={"role": "pilot"})]
        )
        done = await memory.task.wait(added.uuid, timeout=10)
        assert done.result is not None
        node_uuid = done.result.node_uuids[0]
        edge = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(uuid=node_uuid),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
        )
        assert (
            await memory.task.wait(edge.task.uuid, timeout=10)
        ).status == "succeeded"
        before = await memory.graph.node.get(graph.uuid, node_uuid)

        updated = await memory.graph.node.update(
            graph.uuid, node_uuid, name="Lyra Vega", summary="Renamed navigator"
        )
        after_edge = await memory.graph.edge.get(graph.uuid, edge.edge_uuid)

        assert updated.name == "Lyra Vega"
        assert updated.summary == "Renamed navigator"
        assert updated.labels == before.labels
        assert updated.created_at == before.created_at
        assert after_edge.source_node_name == "Lyra Vega"
        assert_artifact(
            recording_path(
                "test_node_writes",
                "test_update_renames_node_and_its_edges",
                kind="artifacts",
            ),
            {
                "name": updated.name,
                "labels_kept": updated.labels == before.labels,
                "created_at_kept": updated.created_at == before.created_at,
                "edge_shows_new_name": after_edge.source_node_name == updated.name,
            },
        )

    async def test_update_removes_null_attribute_key(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A null attribute removes its key and other keys remain."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="node-attribute-removal")
        added = await memory.graph.node.add(
            graph.uuid,
            nodes=[
                NodeInput(
                    name="Orion",
                    attributes={"role": "navigator", "home": "Pune"},
                )
            ],
        )
        done = await memory.task.wait(added.uuid, timeout=10)
        assert done.result is not None

        updated = await memory.graph.node.update(
            graph.uuid,
            done.result.node_uuids[0],
            attributes={"role": None, "home": "Berlin"},
        )

        assert updated.attributes == {"home": "Berlin"}
        assert_artifact(
            recording_path(
                "test_node_writes",
                "test_update_removes_null_attribute_key",
                kind="artifacts",
            ),
            {"attributes": updated.attributes},
        )

    async def test_delete_removes_claims_and_facts_but_keeps_episodes(
        self,
        memory_factory: Callable[..., Any],
        settings: MemorySettings,
    ) -> None:
        """Deleting a node removes its claims and facts, not its episodes."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="node-delete")
        added = await memory.graph.node.add(graph.uuid, nodes=[NodeInput(name="Lyra")])
        node_done = await memory.task.wait(added.uuid, timeout=10)
        assert node_done.result is not None
        node_uuid = node_done.result.node_uuids[0]
        edge = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(uuid=node_uuid),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
        )
        edge_done = await memory.task.wait(edge.task.uuid, timeout=10)
        assert edge_done.result is not None
        episode_uuid = edge_done.result.episode_uuid
        assert episode_uuid is not None

        deletion = await memory.graph.node.delete(graph.uuid, node_uuid)
        done = await memory.task.wait(deletion.uuid, timeout=10)

        assert done.status == "succeeded"
        with pytest.raises(NotFoundError):
            await memory.graph.node.get(graph.uuid, node_uuid)
        with pytest.raises(NotFoundError):
            await memory.graph.edge.get(graph.uuid, edge.edge_uuid)
        episode = await memory.graph.episode.get(graph.uuid, episode_uuid)
        assert episode.uuid == episode_uuid
        with StateDatabase(settings) as connection:
            claims = connection.execute(
                "SELECT COUNT(*) FROM claims WHERE graph_uuid=? "
                "AND (subject_uuid=? OR object_uuid=?)",
                (graph.uuid, node_uuid, node_uuid),
            ).fetchone()[0]
            facts = connection.execute(
                "SELECT COUNT(*) FROM facts WHERE graph_uuid=? "
                "AND (subject_uuid=? OR object_uuid=?)",
                (graph.uuid, node_uuid, node_uuid),
            ).fetchone()[0]
        assert claims == 0
        assert facts == 0
        assert_artifact(
            recording_path(
                "test_node_writes",
                "test_delete_removes_claims_and_facts_but_keeps_episodes",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "claims_removed": claims == 0,
                "facts_removed": facts == 0,
                "episode_kept": episode.uuid == episode_uuid,
            },
        )
