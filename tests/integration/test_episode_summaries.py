"""Exercise summary enrichment, partial results and projection retry.

Set ``MEMORY_TEST_RECORD=1`` to capture the model replies used by each test.
"""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from falkordb.asyncio.graph import AsyncGraph
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.ingestion.lease import GraphWriterLease
from ontogr_mem.service.bootstrap import ServiceBootstrap
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import RecordedModel, recording_path


_REFERENCE_TIME = datetime(2025, 1, 15, 12, tzinfo=UTC)


@pytest.fixture
def recorded_model(request: pytest.FixtureRequest) -> RecordedModel:
    """Replay model replies recorded for this test case."""
    module = request.node.module.__name__.split(".")[-1]
    return RecordedModel(recording_path(module, request.node.name))


class FailingSummaryModel(FunctionModel):
    """Model that fails when the pipeline requests an entity summary."""

    def __init__(self) -> None:
        """Install a responder that raises during summary enrichment."""
        super().__init__(self._fail, model_name="test-failure")

    async def _fail(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        """Raise a controlled error for the summary stage."""
        raise RuntimeError("summary unavailable")


class TestEpisodeSummaries:
    """Verify summaries, partial completion and resumable projection."""

    async def test_mentioned_entities_get_summary(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
    ) -> None:
        """Mentioned non-user entities receive a stored summary."""
        memory = await memory_factory(
            embedder=embedder, llm=recorded_model, small_llm=recorded_model
        )
        graph = await memory.graph.create(graph_id="episode-summary")
        result = await memory.graph.episode.add(
            graph.uuid,
            data="Ada is the founder of Acme Corporation.",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        assert done.status == "succeeded"
        nodes = [
            await memory.graph.node.get(graph.uuid, uuid)
            for uuid in done.result.node_uuids or []
        ]
        assert nodes
        assert any(node.summary for node in nodes)
        assert_artifact(
            recording_path(
                "test_episode_summaries",
                "test_mentioned_entities_get_summary",
                kind="artifacts",
            ),
            {"summaries": sorted(node.summary for node in nodes if node.summary)},
        )

    async def test_user_node_gets_no_generated_summary(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
    ) -> None:
        """An episode about the user does not generate a generic user summary."""
        memory = await memory_factory(
            embedder=embedder, llm=recorded_model, small_llm=recorded_model
        )
        user = await memory.user.create(user_id="summary-user", first_name="Ada")
        node = await memory.user.get_node(user.uuid)
        result = await memory.graph.episode.add(
            user.uuid,
            data="Ada joined Acme Corporation.",
            type="message",
            speaker="Ada",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        refreshed = await memory.graph.node.get(user.uuid, node.uuid)
        assert done.status == "succeeded"
        assert refreshed.summary is None
        assert_artifact(
            recording_path(
                "test_episode_summaries",
                "test_user_node_gets_no_generated_summary",
                kind="artifacts",
            ),
            {"status": done.status, "user_summary": refreshed.summary},
        )

    async def test_failed_summary_step_keeps_claims_and_marks_task_partial(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
    ) -> None:
        """A summary error leaves committed claims and marks the task partial."""
        memory = await memory_factory(
            embedder=embedder, llm=recorded_model, small_llm=FailingSummaryModel()
        )
        graph = await memory.graph.create(graph_id="episode-summary-failure")
        result = await memory.graph.episode.add(
            graph.uuid,
            data="Ada works at Acme Corporation.",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        claims = await memory.graph.claim.list(
            graph.uuid, episode_uuid=result.episode.uuid
        )
        episode = await memory.graph.episode.get(graph.uuid, result.episode.uuid)
        assert done.status == "partial"
        assert done.error is not None
        assert done.error.code == "enrichment_failed"
        assert claims.items
        assert episode.processed is True
        assert_artifact(
            recording_path(
                "test_episode_summaries",
                "test_failed_summary_step_keeps_claims_and_marks_task_partial",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "error": done.error.code,
                "claim_count": len(claims.items),
                "processed": episode.processed,
            },
        )

    async def test_projection_failure_keeps_task_processing_then_completes_once(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A committed episode projects once after the driver recovers."""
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
        memory = await memory_factory(
            embedder=embedder, llm=recorded_model, small_llm=recorded_model
        )
        graph = await memory.graph.create(graph_id="episode-projection-retry")
        result = await memory.graph.episode.add(
            graph.uuid,
            data="Ada works at Acme Corporation.",
            reference_time=_REFERENCE_TIME,
        )
        await asyncio.wait_for(failed.wait(), timeout=10)
        for _ in range(40):
            current = await memory.task.get(result.task.uuid)
            if current.error is not None:
                break
            await asyncio.sleep(0.025)
        assert current.status == "processing"
        assert current.error is not None
        assert current.error.code == "projection_failed"

        done = await memory.task.wait(result.task.uuid, timeout=30)
        claims = await memory.graph.claim.list(
            graph.uuid, episode_uuid=result.episode.uuid
        )
        assert done.status == "succeeded"
        assert len(claims.items) == 1
        assert done.result is not None
        assert_artifact(
            recording_path(
                "test_episode_summaries",
                "test_projection_failure_keeps_task_processing_then_completes_once",
                kind="artifacts",
            ),
            {"status": done.status, "claims": len(claims.items)},
        )

    async def test_analysis_stage_resumes_without_extraction(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
        settings: Any,
    ) -> None:
        """A task saved at analyze commits on retry without another model call."""
        summary_model = RecordedModel(
            recording_path(
                "test_episode_summaries",
                "test_analysis_stage_resumes_without_extraction",
            )
        )
        memory = await memory_factory(
            embedder=embedder,
            llm=recorded_model,
            small_llm=summary_model,
        )
        graph = await memory.graph.create(graph_id="episode-analysis-resume")
        lease_memory_store = ServiceBootstrap(settings).memory_store()
        try:
            async with GraphWriterLease(
                lease_memory_store, graph.uuid, owner="resume-test-holder", wait=False
            ) as held:
                assert held
                result = await memory.graph.episode.add(
                    graph.uuid,
                    data="Ada works at Acme Corporation.",
                    reference_time=_REFERENCE_TIME,
                )
                for _ in range(100):
                    current = await memory.task.get(result.task.uuid)
                    if (
                        current.progress is not None
                        and current.progress.stage == "analyze"
                    ):
                        break
                    await asyncio.sleep(0.025)
                assert current.progress is not None
                assert current.progress.stage == "analyze"
                assert recorded_model.request_count == 1
        finally:
            await lease_memory_store.close()

        done = await memory.task.wait(result.task.uuid, timeout=30)
        claims = await memory.graph.claim.list(
            graph.uuid, episode_uuid=result.episode.uuid
        )
        assert done.status == "succeeded"
        assert len(claims.items) == 1
        assert recorded_model.request_count == 1
        assert summary_model.request_count == 1
        assert_artifact(
            recording_path(
                "test_episode_summaries",
                "test_analysis_stage_resumes_without_extraction",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "claims": len(claims.items),
                "extraction_calls": recorded_model.request_count,
                "summary_calls": summary_model.request_count,
            },
        )
