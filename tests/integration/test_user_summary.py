"""Exercise user summary generation during enrichment and direct writes.

Set ``MEMORY_TEST_RECORD=1`` to capture the model replies used by each test.
"""

import hashlib
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any, cast
from uuid import uuid4

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem import MemorySettings
from ontogr_mem.context.instructions import InstructionsService
from ontogr_mem.ingestion.lease import WriterLeaseLostError
from ontogr_mem.ingestion.session import GraphTaskSession
from ontogr_mem.ingestion.user_summary import UserSummarizer, UserSummaryService
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.context import Instruction
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.projection.projector import OutboxProjector
from ontogr_mem.service.bootstrap import ServiceBootstrap
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.database import StateDatabase
from tests.integration.helpers.replay import (
    RecordedEmbedder,
    RecordedModel,
    recording_path,
)


_REFERENCE_TIME = datetime(2025, 1, 15, 12, tzinfo=UTC)
_INSTRUCTIONS = [Instruction(name="work_and_study", text="Record the occupation.")]


@pytest.fixture
def embedder(request: pytest.FixtureRequest) -> RecordedEmbedder:
    """Replay vectors recorded for this context test."""
    return RecordedEmbedder(recording_path("context", request.node.name))


@pytest.fixture
def recorded_model(request: pytest.FixtureRequest) -> RecordedModel:
    """Replay model replies recorded for this context test."""
    return RecordedModel(recording_path("context", request.node.name))


class FailingUserSummaryModel(FunctionModel):
    """Model that fails only when the pipeline asks for a user summary."""

    def __init__(self, recorded: RecordedModel) -> None:
        """Delegate other calls to the recorded model."""
        super().__init__(self._respond, model_name="recorded")
        self._recorded = recorded

    async def _respond(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        """Raise for the summary prompt and replay other responses."""
        if any("FOCUS" in str(message) for message in messages):
            raise RuntimeError("summary unavailable")
        return await self._recorded.request(
            messages, info.model_settings, info.model_request_parameters
        )


class _NoProjection:
    """Stand in for the projector where a test checks only the memory store."""

    async def project(
        self, key: GraphKey, *, require_writer: Callable[[MemoryStoreTransaction], None]
    ) -> None:
        """Leave the outbox rows pending."""


class TestUserSummaryAfterMerge:
    """Check that every direct write on a user graph refreshes the summary."""

    async def test_merge_in_a_user_graph_refreshes_the_summary(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Summarize again after two entities of a user graph merge."""
        model = CountingSummaryModel()
        memory = await memory_factory(
            embedder=_HashEmbedder(), llm=model, small_llm=model
        )
        user = await memory.user.create(user_id="summary-merge", first_name="Ada")
        node = await memory.user.get_node(user.uuid)
        seeded = await memory.graph.edge.add(
            user.uuid,
            source_node=EdgeNodeRef(uuid=node.uuid),
            target_node=EdgeNodeRef(name="Acme Corporation"),
            fact_name="WORKS_AT",
            fact="Ada works at Acme Corporation.",
        )
        written = await memory.task.wait(seeded.task.uuid, timeout=30)
        assert written.result is not None and written.result.target_node_uuid
        duplicate = await memory.graph.node.add(
            user.uuid, nodes=[NodeInput(name="Acme")]
        )
        added = await memory.task.wait(duplicate.uuid, timeout=30)
        assert added.result is not None and added.result.node_uuids
        await memory.instructions.set_default(
            kind="user_summary", instructions=_INSTRUCTIONS
        )

        merge = await memory.graph.node.merge(
            user.uuid,
            winner_node_uuid=written.result.target_node_uuid,
            loser_node_uuid=added.result.node_uuids[0],
            actor="operator",
        )
        finished = await memory.task.wait(merge.uuid, timeout=30)

        assert finished.status == "succeeded"
        assert model.calls == 1
        assert (await memory.user.get_node(user.uuid)).summary == "profile 1"


class TestUserSummary:
    """Check that summaries follow instructions and appear after writes."""

    async def test_enrichment_writes_user_summary(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
    ) -> None:
        """An ingested episode about the user produces a user entity summary."""
        memory = await memory_factory(
            embedder=embedder, llm=recorded_model, small_llm=recorded_model
        )
        user = await memory.user.create(user_id="summary-user", first_name="Ada")
        node = await memory.user.get_node(user.uuid)
        seeded = await memory.graph.edge.add(
            user.uuid,
            source_node=EdgeNodeRef(uuid=node.uuid),
            target_node=EdgeNodeRef(name="Acme Corporation"),
            fact_name="WORKS_AT",
            fact="Ada joined Acme Corporation as an engineer in 2024.",
            valid_at=_REFERENCE_TIME,
        )
        assert (
            await memory.task.wait(seeded.task.uuid, timeout=30)
        ).status == "succeeded"
        await memory.instructions.set_default(
            kind="user_summary", instructions=_INSTRUCTIONS
        )
        result = await memory.graph.episode.add(
            user.uuid,
            data="Ada joined Acme Corporation as an engineer in 2024.",
            type="message",
            speaker="Ada",
            reference_time=_REFERENCE_TIME,
        )

        done = await memory.task.wait(result.task.uuid, timeout=30)
        refreshed = await memory.graph.node.get(user.uuid, node.uuid)

        assert done.status == "succeeded"
        assert refreshed.summary
        assert_artifact(
            recording_path(
                "context",
                "test_enrichment_writes_user_summary",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "summary": refreshed.summary,
                "has_node": refreshed.uuid == node.uuid,
            },
        )

    async def test_direct_edge_add_refreshes_summary(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
    ) -> None:
        """A direct edge write to a user graph refreshes the user summary."""
        memory = await memory_factory(embedder=embedder, small_llm=recorded_model)
        user = await memory.user.create(
            user_id="direct-summary-user", first_name="Grace"
        )
        node = await memory.user.get_node(user.uuid)
        await memory.user.set_summary_instructions(
            user.uuid, instructions=_INSTRUCTIONS
        )

        result = await memory.graph.edge.add(
            user.uuid,
            source_node=EdgeNodeRef(uuid=node.uuid),
            target_node=EdgeNodeRef(name="Acme Corporation"),
            fact_name="WORKS_AT",
            fact="Grace works at Acme Corporation.",
            valid_at=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        refreshed = await memory.graph.node.get(user.uuid, node.uuid)

        assert done.status == "succeeded"
        assert refreshed.summary
        assert_artifact(
            recording_path(
                "context",
                "test_direct_edge_add_refreshes_summary",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "summary": refreshed.summary,
                "has_node": refreshed.uuid == node.uuid,
            },
        )

    async def test_no_summary_without_instructions(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
    ) -> None:
        """No user summary is written when no instructions resolve."""
        memory = await memory_factory(
            embedder=embedder, llm=recorded_model, small_llm=recorded_model
        )
        user = await memory.user.create(
            user_id="no-instructions-user", first_name="Linus"
        )
        node = await memory.user.get_node(user.uuid)
        result = await memory.graph.episode.add(
            user.uuid,
            data="Linus joined Acme Corporation.",
            type="message",
            speaker="Linus",
            reference_time=_REFERENCE_TIME,
        )

        done = await memory.task.wait(result.task.uuid, timeout=30)
        refreshed = await memory.graph.node.get(user.uuid, node.uuid)

        assert done.status == "succeeded"
        assert refreshed.summary is None
        assert_artifact(
            recording_path(
                "context",
                "test_no_summary_without_instructions",
                kind="artifacts",
            ),
            {"status": done.status, "user_summary": refreshed.summary},
        )

    async def test_failed_user_summary_marks_task_partial(
        self,
        request: pytest.FixtureRequest,
        memory_factory: Callable[..., Any],
        embedder: Any,
    ) -> None:
        """A failed summary keeps committed claims and marks the task partial."""
        recorded = RecordedModel(recording_path("context", request.node.name))
        memory = await memory_factory(
            embedder=embedder,
            llm=recorded,
            small_llm=FailingUserSummaryModel(recorded),
        )
        user = await memory.user.create(user_id="failed-summary-user", first_name="Ada")
        node = await memory.user.get_node(user.uuid)
        seeded = await memory.graph.edge.add(
            user.uuid,
            source_node=EdgeNodeRef(uuid=node.uuid),
            target_node=EdgeNodeRef(name="Acme Corporation"),
            fact_name="WORKS_AT",
            fact="Ada works at Acme Corporation.",
            valid_at=_REFERENCE_TIME,
        )
        assert (
            await memory.task.wait(seeded.task.uuid, timeout=30)
        ).status == "succeeded"
        await memory.instructions.set_default(
            kind="user_summary", instructions=_INSTRUCTIONS
        )
        result = await memory.graph.episode.add(
            user.uuid,
            data="Ada joined Acme Corporation.",
            type="message",
            speaker="Ada",
            reference_time=_REFERENCE_TIME,
        )

        done = await memory.task.wait(result.task.uuid, timeout=30)
        refreshed = await memory.graph.node.get(user.uuid, node.uuid)
        claims = await memory.graph.claim.list(
            user.uuid, episode_uuid=result.episode.uuid
        )

        assert done.status == "partial"
        assert done.error is not None
        assert done.error.code == "enrichment_failed"
        assert refreshed.summary is None
        assert claims.items
        assert_artifact(
            recording_path("context", request.node.name, kind="artifacts"),
            {
                "status": done.status,
                "error": done.error.code,
                "summary": refreshed.summary,
                "claims": len(claims.items),
            },
        )


class _HashEmbedder:
    """Embed texts into stable vectors without a model."""

    model_name = "test-summary"
    dimensions = 16

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, derived from the text bytes."""
        return [
            [byte / 255.0 for byte in hashlib.sha256(text.encode()).digest()[:16]]
            for text in texts
        ]


class CountingSummaryModel(FunctionModel):
    """Answer every summary call with a numbered text."""

    def __init__(self) -> None:
        """Start with no calls."""
        self.calls = 0
        super().__init__(self._respond, model_name="counting")

    async def _respond(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        """Return the call number as the summary."""
        self.calls += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name, {"summary": f"profile {self.calls}"}
                )
            ]
        )


class TestUserSummaryTasks:
    """Check the summary step of a task that fails or resumes."""

    @pytest.fixture
    async def pending_summary(
        self,
        memory_factory: Callable[..., Any],
        settings: MemorySettings,
        tenant: str,
    ) -> AsyncIterator[
        tuple[MemoryStore, GraphKey, str, UserSummaryService, CountingSummaryModel]
    ]:
        """Seed a user fact and queue a task that still needs its summary."""
        memory = await memory_factory(embedder=_HashEmbedder())
        user = await memory.user.create(user_id="summary-task", first_name="Ada")
        node = await memory.user.get_node(user.uuid)
        seeded = await memory.graph.edge.add(
            user.uuid,
            source_node=EdgeNodeRef(uuid=node.uuid),
            target_node=EdgeNodeRef(name="Acme Corporation"),
            fact_name="WORKS_AT",
            fact="Ada works at Acme Corporation.",
        )
        await memory.task.wait(seeded.task.uuid, timeout=30)
        await memory.instructions.set_default(
            kind="user_summary", instructions=_INSTRUCTIONS
        )
        memory_store = ServiceBootstrap(settings).memory_store()
        projection, close = ServiceBootstrap(settings).projection(_HashEmbedder())
        model = CountingSummaryModel()
        service = UserSummaryService(
            memory_store,
            UserSummarizer(model),
            InstructionsService(memory_store),
        )
        task = await memory_store.write(
            lambda transaction: transaction.insert_task(
                tenant, user.graph_uuid, "summary.test", {}
            )
        )
        try:
            yield (
                memory_store,
                GraphKey(tenant, user.graph_uuid),
                task.uuid,
                service,
                model,
            )
        finally:
            await close()
            await memory_store.close()

    async def _claim(
        self, memory_store: MemoryStore, key: GraphKey, task_uuid: str
    ) -> GraphTaskSession:
        """Claim the queued task and record that it committed."""
        claimed = await memory_store.write(
            lambda transaction: transaction.claim_task(
                str(uuid4()), 30, tenant=key.tenant, types={"summary.test"}
            )
        )
        assert claimed is not None and claimed.task.uuid == task_uuid
        session = GraphTaskSession(
            memory_store, cast(OutboxProjector, _NoProjection()), claimed
        )
        if session.stage is None:
            await session.save_stage("commit")
        return session

    async def _summary(self, memory_store: MemoryStore, key: GraphKey) -> str | None:
        entity = await memory_store.read(
            lambda transaction: transaction.find_user_entity(key.graph_uuid)
        )
        assert entity is not None
        return entity.summary

    async def test_resumed_task_does_not_summarize_twice(
        self,
        pending_summary: tuple[
            MemoryStore, GraphKey, str, UserSummaryService, CountingSummaryModel
        ],
        settings: MemorySettings,
    ) -> None:
        """Keep the stored summary when a task runs its summary step again."""
        memory_store, key, task_uuid, service, model = pending_summary
        first = await self._claim(memory_store, key, task_uuid)
        await service.refresh(first)
        with StateDatabase(settings) as connection:
            connection.execute(
                "UPDATE tasks SET lease_until = 0 WHERE uuid = ?", (task_uuid,)
            )

        await service.refresh(await self._claim(memory_store, key, task_uuid))

        assert model.calls == 1
        assert await self._summary(memory_store, key) == "profile 1"

    async def test_writer_that_lost_its_lease_stores_no_summary(
        self,
        pending_summary: tuple[
            MemoryStore, GraphKey, str, UserSummaryService, CountingSummaryModel
        ],
        settings: MemorySettings,
    ) -> None:
        """Refuse the summary write after another writer takes the graph."""
        memory_store, key, task_uuid, service, _ = pending_summary
        session = await self._claim(memory_store, key, task_uuid)

        async with session.writer_lease() as held:
            assert held
            with StateDatabase(settings) as connection:
                connection.execute(
                    "UPDATE graph_state SET writer_until = 0 WHERE graph_uuid = ?",
                    (key.graph_uuid,),
                )
            await memory_store.write(
                lambda transaction: transaction.acquire_writer(
                    key.graph_uuid, "other-writer", 30
                )
            )
            with pytest.raises(WriterLeaseLostError):
                await service.refresh(session)

        assert await self._summary(memory_store, key) is None
