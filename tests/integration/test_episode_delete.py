"""Verify episode metadata updates and the cascade of an episode deletion.

Summary responses for the deletion test are replayed from a recording. Set
``MEMORY_TEST_RECORD=1`` to capture them again.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.errors import InvalidRequestError, NotFoundError
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.models.ontology import EdgeType
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import RecordedModel, recording_path


class StubEmbedder:
    """Supply stable vectors without an external embedding service."""

    model_name = "episode-delete-test"
    dimensions = 2

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector for each supplied text."""
        return [[0.0, 1.0] for _ in texts]


_REFERENCE_TIME = datetime(2020, 1, 1, 12, tzinfo=UTC)


class FailingSummaryModel(FunctionModel):
    """Model that fails when the deletion rebuild asks for a summary."""

    def __init__(self) -> None:
        """Install a responder that raises during summary enrichment."""
        super().__init__(self._fail, model_name="test-summary-failure")

    async def _fail(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        """Raise a controlled error for the summary stage."""
        raise RuntimeError("summary unavailable")


@pytest.fixture
def recorded_model(request: pytest.FixtureRequest) -> RecordedModel:
    """Replay model replies recorded for this test case."""
    module = request.node.module.__name__.split(".")[-1]
    return RecordedModel(recording_path(module, request.node.name))


class TestEpisodeDelete:
    """Exercise metadata updates and deletion through the public client."""

    async def test_metadata_update_merges_keys_and_keeps_the_source(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A metadata update removes null keys, keeps others and caps at ten."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="episode-metadata")
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
            metadata={"first": "one", "second": "two"},
        )
        done = await memory.task.wait(added.task.uuid, timeout=10)
        assert done.result is not None
        episode_uuid = done.result.episode_uuid
        assert episode_uuid is not None
        before = await memory.graph.episode.get(graph.uuid, episode_uuid)

        updated = await memory.graph.episode.update(
            graph.uuid, episode_uuid, metadata={"second": None, "third": "three"}
        )

        assert updated.metadata == {"first": "one", "third": "three"}
        assert updated.content == before.content
        assert updated.source == before.source
        assert updated.reference_time == before.reference_time
        for index in range(8):
            updated = await memory.graph.episode.update(
                graph.uuid, episode_uuid, metadata={f"key_{index}": index}
            )
        assert len(updated.metadata) == 10
        with pytest.raises(InvalidRequestError):
            await memory.graph.episode.update(
                graph.uuid, episode_uuid, metadata={"overflow": True}
            )
        assert_artifact(
            recording_path(
                "test_episode_delete",
                "test_metadata_update_merges_keys_and_keeps_the_source",
                kind="artifacts",
            ),
            {
                "merged": {"first": "one", "third": "three"},
                "content_kept": updated.content == before.content,
                "source_kept": updated.source == before.source,
                "key_count": len(updated.metadata),
                "overflow_rejected": True,
            },
        )

    async def test_delete_derives_reopens_rebuilds_and_keeps_user_node(
        self,
        memory_factory: Callable[..., Any],
        recorded_model: RecordedModel,
    ) -> None:
        """Deletion reopens a fact, drops unsupported nodes and rebuilds summaries."""
        memory = await memory_factory(
            embedder=StubEmbedder(), llm=recorded_model, small_llm=recorded_model
        )
        user = await memory.user.create(user_id="delete-user", first_name="Ada")
        user_node = await memory.user.get_node(user.uuid)
        graph = await memory.graph.get(user.uuid)
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[],
            edge_types=[EdgeType(name="LIVES_IN", cardinality="single")],
        )
        earlier = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Ada"),
            target_node=EdgeNodeRef(name="Pune"),
            fact_name="LIVES_IN",
            fact="Ada lives in Pune",
            valid_at=_REFERENCE_TIME,
        )
        earlier_done = await memory.task.wait(earlier.task.uuid, timeout=10)
        assert earlier_done.result is not None
        earlier_episode = earlier_done.result.episode_uuid
        assert earlier_episode is not None
        later = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Ada"),
            target_node=EdgeNodeRef(name="Berlin"),
            fact_name="LIVES_IN",
            fact="Ada lives in Berlin",
            valid_at=datetime(2021, 1, 1, 12, tzinfo=UTC),
        )
        later_done = await memory.task.wait(later.task.uuid, timeout=10)
        assert later_done.result is not None
        later_episode = later_done.result.episode_uuid
        assert later_episode is not None
        unsupported = await memory.graph.node.add(
            graph.uuid, nodes=[NodeInput(name="Fleeting")]
        )
        unsupported_done = await memory.task.wait(unsupported.uuid, timeout=10)
        assert unsupported_done.result is not None
        await memory.graph.node.update(
            graph.uuid,
            unsupported_done.result.node_uuids[0],
            summary="Fleeting summary before the delete",
        )
        old_summary = "Pune summary before the delete"
        await memory.graph.node.update(
            graph.uuid, earlier_done.result.target_node_uuid, summary=old_summary
        )

        deletion = await memory.graph.episode.delete(graph.uuid, later_episode)
        done = await memory.task.wait(deletion.uuid, timeout=10)

        assert done.status == "succeeded"
        reopened = await memory.graph.edge.get(graph.uuid, earlier.edge_uuid)
        assert reopened.fact == "Ada lives in Pune"
        reviews = await memory.graph.review.list(graph.uuid)
        assert any(item.kind == "reopened" for item in reviews.items)
        with pytest.raises(NotFoundError):
            await memory.graph.episode.get(graph.uuid, later_episode)
        with pytest.raises(NotFoundError):
            await memory.graph.node.get(
                graph.uuid, unsupported_done.result.node_uuids[0]
            )
        kept_user_node = await memory.graph.node.get(user.uuid, user_node.uuid)
        assert kept_user_node.uuid == user_node.uuid
        remaining = await memory.graph.node.get(
            graph.uuid, earlier_done.result.target_node_uuid
        )
        assert remaining.summary is not None
        assert remaining.summary != old_summary
        assert_artifact(
            recording_path(
                "test_episode_delete",
                "test_delete_derives_reopens_rebuilds_and_keeps_user_node",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "reopened_fact": reopened.fact,
                "reopened_review": any(
                    item.kind == "reopened" for item in reviews.items
                ),
                "unsupported_dropped": True,
                "user_node_kept": kept_user_node.uuid == user_node.uuid,
                "rebuilt_summary": remaining.summary,
            },
        )

    async def test_failed_summary_keeps_claims_and_marks_task_partial(
        self,
        memory_factory: Callable[..., Any],
    ) -> None:
        """A summary failure leaves the deletion committed but marks it partial."""
        memory = await memory_factory(
            embedder=StubEmbedder(), small_llm=FailingSummaryModel()
        )
        graph = await memory.graph.create(graph_id="episode-delete-partial")
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
        )
        episode_done = await memory.task.wait(added.task.uuid, timeout=10)
        assert episode_done.result is not None
        episode_uuid = episode_done.result.episode_uuid
        assert episode_uuid is not None
        remaining = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Vega"),
            fact_name="KNOWS",
            fact="Lyra knows Vega",
        )
        assert (
            await memory.task.wait(remaining.task.uuid, timeout=10)
        ).status == "succeeded"
        await memory.graph.node.update(
            graph.uuid, episode_done.result.source_node_uuid, summary="Old summary"
        )

        deletion = await memory.graph.episode.delete(graph.uuid, episode_uuid)
        done = await memory.task.wait(deletion.uuid, timeout=10)

        assert done.status == "partial"
        assert done.error is not None
        assert done.error.code == "enrichment_failed"
        with pytest.raises(NotFoundError):
            await memory.graph.episode.get(graph.uuid, episode_uuid)
        kept = await memory.graph.node.get(
            graph.uuid, episode_done.result.source_node_uuid
        )
        assert kept.summary == "Old summary"
        assert_artifact(
            recording_path(
                "test_episode_delete",
                "test_failed_summary_keeps_claims_and_marks_task_partial",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "error_code": done.error.code,
                "summary": kept.summary,
            },
        )
