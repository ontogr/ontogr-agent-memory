"""Read graph records through the public client after writes commit."""

from collections.abc import Callable
from typing import Any

import pytest

from ontogr_mem.errors import NotFoundError
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.nodes import NodeInput
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import RecordedEmbedder, recording_path


class TestGraphRecordReads:
    """Exercise identifier reads and pages over nodes, edges, episodes and claims."""

    async def test_user_node_is_created_once(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """Repeated user-node reads return the same stored entity."""
        memory = await memory_factory(embedder=embedder)
        user = await memory.user.create(user_id="user-node", first_name="Ada")

        first = await memory.user.get_node(user.uuid)
        second = await memory.user.get_node(user.uuid)
        page = await memory.graph.node.list(user.uuid)

        assert second.uuid == first.uuid
        assert [node.uuid for node in page.items] == [first.uuid]
        assert_artifact(
            recording_path(
                "test_record_reads", "test_user_node_is_created_once", kind="artifacts"
            ),
            {"same_node": second.uuid == first.uuid, "node_count": len(page.items)},
        )

    async def test_node_get_and_list_page_through_written_nodes(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """Read each written node by UUID, then walk two pages of the node list."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="record-reads-nodes")
        task = await memory.graph.node.add(
            graph.uuid, nodes=[NodeInput(name="Lyra"), NodeInput(name="Orion")]
        )
        done = await memory.task.wait(task.uuid, timeout=10)

        assert done.status == "succeeded"
        assert done.result is not None
        assert done.result.node_uuids is not None

        first_uuid, second_uuid = done.result.node_uuids
        by_id = await memory.graph.node.get(graph.uuid, first_uuid)
        assert by_id.uuid == first_uuid
        assert by_id.name == "Lyra"
        assert by_id.graph_uuid == graph.uuid

        page = await memory.graph.node.list(graph.uuid, page_size=1)
        assert len(page.items) == 1
        assert page.next_cursor is not None
        second_page = await memory.graph.node.list(
            graph.uuid, page_size=1, cursor=page.next_cursor
        )
        assert len(second_page.items) == 1
        assert {page.items[0].uuid, second_page.items[0].uuid} == {
            first_uuid,
            second_uuid,
        }
        assert_artifact(
            recording_path(
                "test_record_reads",
                "test_node_get_and_list_page_through_written_nodes",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "page_names": sorted([page.items[0].name, second_page.items[0].name]),
            },
        )

    async def test_get_raises_not_found_for_an_unknown_node(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Report a missing node as not found instead of returning an empty model."""
        memory = await memory_factory(run_worker=False)
        graph = await memory.graph.create(graph_id="record-reads-missing")

        with pytest.raises(NotFoundError):
            await memory.graph.node.get(
                graph.uuid, "00000000-0000-4000-8000-000000000000"
            )
        assert_artifact(
            recording_path(
                "test_record_reads",
                "test_get_raises_not_found_for_an_unknown_node",
                kind="artifacts",
            ),
            {"unknown_node_rejected": True},
        )

    async def test_episode_get_and_list_return_the_source_of_an_edge(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """Follow a claim to its fact triple episode and list the graph's episodes."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="record-reads-episodes")
        result = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
        )
        done = await memory.task.wait(result.task.uuid, timeout=10)

        assert done.status == "succeeded"
        assert result.claim_uuids

        claim = await memory.graph.claim.get(graph.uuid, result.claim_uuids[0])
        episode = await memory.graph.episode.get(graph.uuid, claim.episode_uuid)
        assert episode.uuid == claim.episode_uuid
        assert episode.content == "Lyra works with Orion"
        assert episode.source == "fact_triple"
        assert episode.processed is True

        page = await memory.graph.episode.list(graph.uuid, page_size=10)
        assert [item.uuid for item in page.items] == [episode.uuid]
        assert_artifact(
            recording_path(
                "test_record_reads",
                "test_episode_get_and_list_return_the_source_of_an_edge",
                kind="artifacts",
            ),
            {"source": episode.source, "processed": episode.processed},
        )
        assert page.next_cursor is None

    async def test_claim_get_and_list_filter_by_node(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """Read a claim by UUID and find it again through the node filter."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="record-reads-claims")
        result = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
        )
        done = await memory.task.wait(result.task.uuid, timeout=10)

        assert done.status == "succeeded"
        assert result.claim_uuids

        claim_uuid = result.claim_uuids[0]
        claim = await memory.graph.claim.get(graph.uuid, claim_uuid)
        assert claim.uuid == claim_uuid
        assert claim.predicate == "WORKS_WITH"
        assert claim.fact == "Lyra works with Orion"

        page = await memory.graph.claim.list(
            graph.uuid, node_uuid=claim.subject_node_uuid, page_size=10
        )
        assert [item.uuid for item in page.items] == [claim_uuid]

        by_episode = await memory.graph.claim.list(
            graph.uuid, episode_uuid=claim.episode_uuid
        )
        assert [item.uuid for item in by_episode.items] == [claim_uuid]
        assert_artifact(
            recording_path(
                "test_record_reads",
                "test_claim_get_and_list_filter_by_node",
                kind="artifacts",
            ),
            {"predicate": claim.predicate, "node_filter_count": len(page.items)},
        )

    async def test_edge_get_and_list_return_the_derived_fact(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """Read the derived fact by UUID and list it with its endpoint names."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="record-reads-edges")
        result = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
        )
        done = await memory.task.wait(result.task.uuid, timeout=10)

        assert done.status == "succeeded"

        edge = await memory.graph.edge.get(graph.uuid, result.edge_uuid)
        assert edge.uuid == result.edge_uuid
        assert edge.fact == "Lyra works with Orion"
        assert edge.source_node_name == "Lyra"
        assert edge.target_node_name == "Orion"
        assert edge.episode_uuids

        page = await memory.graph.edge.list(graph.uuid, page_size=10)
        assert [item.uuid for item in page.items] == [result.edge_uuid]
        assert_artifact(
            recording_path(
                "test_record_reads",
                "test_edge_get_and_list_return_the_derived_fact",
                kind="artifacts",
            ),
            {
                "fact": edge.fact,
                "source": edge.source_node_name,
                "target": edge.target_node_name,
            },
        )
