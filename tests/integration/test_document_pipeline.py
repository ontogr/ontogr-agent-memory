"""Exercise document ingestion through the public client with replayed model calls.

Set ``MEMORY_TEST_RECORD=1`` to capture the model replies used by each test.
"""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.ingestion.lease import GraphWriterLease
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import RecordedModel, recording_path


_REFERENCE_TIME = datetime(2025, 2, 1, 12, tzinfo=UTC)


class StubEmbedder:
    """Supply stable vectors without an external embedding service."""

    model_name = "document-pipeline-test"
    dimensions = 2

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector for each supplied text."""
        return [[0.0, 1.0] for _ in texts]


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


@pytest.fixture
def recorded_model(request: pytest.FixtureRequest) -> RecordedModel:
    """Replay model replies recorded for this test case."""
    module = request.node.module.__name__.split(".")[-1]
    return RecordedModel(recording_path(module, request.node.name))


@pytest.fixture
def recorded_summary_model(request: pytest.FixtureRequest) -> RecordedModel:
    """Replay the summary replies for one test case."""
    module = request.node.module.__name__.split(".")[-1]
    return RecordedModel(recording_path(module, f"{request.node.name}_summary"))


class TestDocumentPipeline:
    """Verify profiles, cross-chunk names, repair, tables and reconciliation."""

    async def test_profile_date_resolves_relative_dates(
        self,
        memory_factory: Callable[..., Any],
        recorded_model: RecordedModel,
    ) -> None:
        """A relative date in the text resolves against the document date."""
        memory = await memory_factory(
            llm=recorded_model, small_llm=recorded_model, embedder=StubEmbedder()
        )
        graph = await memory.graph.create(graph_id="document-date")
        result = await memory.graph.document.add(
            graph.uuid,
            data=(
                "Roster report.\n\nAs of 2025-01-31 the roster was frozen. "
                "Last month Ada joined Acme."
            ),
            document_id="dates-doc",
            title="Roster report",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=60)

        assert done.status == "succeeded"
        claims = (await memory.graph.claim.list(graph.uuid)).items
        relative = [claim for claim in claims if "joined" in claim.fact.lower()]
        assert relative
        assert any(
            claim.valid_at is not None
            and claim.valid_at.year == 2024
            and claim.valid_at.month == 12
            for claim in relative
        )
        assert_artifact(
            recording_path(
                "test_document_pipeline",
                "test_profile_date_resolves_relative_dates",
                kind="artifacts",
            ),
            {"status": done.status, "relative_date_resolved": True},
        )

    async def test_missing_reference_time_uses_submission_time(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Analyze a document submitted without a caller reference time."""
        recorded = RecordedModel(
            recording_path(
                "test_document_pipeline",
                "test_profile_date_resolves_relative_dates",
            )
        )
        memory = await memory_factory(
            llm=recorded, small_llm=recorded, embedder=StubEmbedder()
        )
        graph = await memory.graph.create(graph_id="document-default-reference")
        before = datetime.now(UTC)
        result = await memory.graph.document.add(
            graph.uuid,
            data=(
                "Roster report.\n\nAs of 2025-01-31 the roster was frozen. "
                "Last month Ada joined Acme."
            ),
            document_id="dates-doc",
            title="Roster report",
        )
        after = datetime.now(UTC)
        done = await memory.task.wait(result.task.uuid, timeout=60)

        assert done.status == "succeeded"
        episodes = (
            await memory.graph.episode.list(graph.uuid, document_id="dates-doc")
        ).items
        assert episodes
        assert all(
            episode.reference_time is not None
            and before <= episode.reference_time <= after
            for episode in episodes
        )
        assert_artifact(
            recording_path(
                "test_document_pipeline",
                "test_missing_reference_time_uses_submission_time",
                kind="artifacts",
            ),
            {"status": done.status, "chunks": len(episodes)},
        )

    async def test_year_only_document_date_starts_at_the_first_day(
        self,
        memory_factory: Callable[..., Any],
        tmp_path: Path,
    ) -> None:
        """A fact dated only to a year keeps that year, not the reference time."""
        recorded = recording_path(
            "test_document_pipeline", "test_profile_date_resolves_relative_dates"
        )
        edited = tmp_path / "year_only.json"
        # The recorded replies date the join to a month; give it only a year.
        edited.write_text(recorded.read_text().replace("2024-12", "2019"))
        model = RecordedModel(edited)
        memory = await memory_factory(
            llm=model, small_llm=model, embedder=StubEmbedder()
        )
        graph = await memory.graph.create(graph_id="document-year-date")
        result = await memory.graph.document.add(
            graph.uuid,
            data=(
                "Roster report.\n\nAs of 2025-01-31 the roster was frozen. "
                "Last month Ada joined Acme."
            ),
            document_id="dates-doc",
            title="Roster report",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=60)
        claims = (await memory.graph.claim.list(graph.uuid)).items
        joined = [claim for claim in claims if "joined" in claim.fact.lower()]

        assert done.status == "succeeded"
        assert [claim.valid_at for claim in joined] == [
            datetime(2019, 1, 1, tzinfo=UTC)
        ]
        assert_artifact(
            recording_path(
                "test_document_pipeline",
                "test_year_only_document_date_starts_at_the_first_day",
                kind="artifacts",
            ),
            {"start_dates": [claim.valid_at.date().isoformat() for claim in joined]},
        )

    async def test_names_and_pronouns_carry_across_chunks(
        self,
        memory_factory: Callable[..., Any],
        recorded_model: RecordedModel,
    ) -> None:
        """A name in one chunk resolves for a pronoun in a later chunk."""
        memory = await memory_factory(
            llm=recorded_model, small_llm=recorded_model, embedder=StubEmbedder()
        )
        graph = await memory.graph.create(graph_id="document-coref")
        first = (
            "Ada Lovelace founded Initech. "
            + "The company published routine notices about quarterly planning. " * 25
        )
        second = (
            "She led the data team in 2024. "
            + "Routine updates followed the usual schedule. " * 35
        )
        result = await memory.graph.document.add(
            graph.uuid,
            data=f"{first}\n\n{second}\n",
            document_id="coref-doc",
            title="Company history",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=60)

        assert done.status == "succeeded"
        episodes = (
            await memory.graph.episode.list(graph.uuid, document_id="coref-doc")
        ).items
        assert len(episodes) == 2
        claims = (await memory.graph.claim.list(graph.uuid)).items
        founded = [claim for claim in claims if "founded" in claim.fact.lower()]
        led = [claim for claim in claims if "led" in claim.fact.lower()]
        assert founded and led
        subjects = {
            claim.subject_node_uuid
            for claim in founded + led
            if claim.subject_node_uuid is not None
        }
        assert len(subjects) == 1
        assert_artifact(
            recording_path(
                "test_document_pipeline",
                "test_names_and_pronouns_carry_across_chunks",
                kind="artifacts",
            ),
            {"status": done.status, "chunks": len(episodes), "one_subject": True},
        )

    async def test_forward_reference_is_repaired_with_later_text(
        self,
        memory_factory: Callable[..., Any],
        recorded_model: RecordedModel,
    ) -> None:
        """A fact naming a later-introduced entity is kept after repair."""
        memory = await memory_factory(
            llm=recorded_model, small_llm=recorded_model, embedder=StubEmbedder()
        )
        graph = await memory.graph.create(graph_id="document-forward")
        result = await memory.graph.document.add(
            graph.uuid,
            data="Ada founded Initech in 2020.\n\nInitech is a company in Pune.",
            document_id="forward-doc",
            title="Company history",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=60)

        assert done.status == "succeeded"
        claims = (await memory.graph.claim.list(graph.uuid)).items
        assert any("founded" in claim.fact.lower() for claim in claims)
        assert_artifact(
            recording_path(
                "test_document_pipeline",
                "test_forward_reference_is_repaired_with_later_text",
                kind="artifacts",
            ),
            {"status": done.status, "forward_fact_kept": True},
        )

    async def test_unresolved_reference_drops_claims_and_records_reason(
        self,
        memory_factory: Callable[..., Any],
        recorded_model: RecordedModel,
    ) -> None:
        """An ambiguous reference drops its claims and reports why."""
        memory = await memory_factory(
            llm=recorded_model, small_llm=recorded_model, embedder=StubEmbedder()
        )
        graph = await memory.graph.create(graph_id="document-unresolved")
        first = (
            "Ada and Bob attended the conference. "
            + "The agenda listed routine items. " * 45
        )
        second = (
            "They agreed on a joint plan afterwards. "
            + "The notes were filed later. " * 55
        )
        result = await memory.graph.document.add(
            graph.uuid,
            data=f"{first}\n\n{second}\n",
            document_id="unresolved-doc",
            title="Meeting notes",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=60)

        assert done.status == "succeeded"
        claims = (await memory.graph.claim.list(graph.uuid)).items
        assert not any("joint plan" in claim.fact.lower() for claim in claims)
        assert done.result is not None
        assert done.result.counts is not None
        assert any("unresolved" in key for key in done.result.counts)
        assert_artifact(
            recording_path(
                "test_document_pipeline",
                "test_unresolved_reference_drops_claims_and_records_reason",
                kind="artifacts",
            ),
            {"status": done.status, "unresolved_dropped": True},
        )

    async def test_table_cells_become_subject_attributes(
        self,
        memory_factory: Callable[..., Any],
        recorded_model: RecordedModel,
    ) -> None:
        """Numeric table cells become attributes on the subject entity."""
        memory = await memory_factory(
            llm=recorded_model, small_llm=recorded_model, embedder=StubEmbedder()
        )
        graph = await memory.graph.create(graph_id="document-table")
        result = await memory.graph.document.add(
            graph.uuid,
            data=(
                "Acme publishes the figures below.\n\n"
                "Metric | Q3 2025 | Q4 2025\n"
                "Revenue | 12.5 USD m | 14 USD m\n"
            ),
            document_id="table-doc",
            title="Financial note",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=60)

        assert done.status == "succeeded"
        nodes = [
            await memory.graph.node.get(graph.uuid, uuid)
            for uuid in (done.result.node_uuids or [])
        ]
        assert any(
            any(key.startswith("revenue") for key in node.attributes) for node in nodes
        )
        assert_artifact(
            recording_path(
                "test_document_pipeline",
                "test_table_cells_become_subject_attributes",
                kind="artifacts",
            ),
            {"status": done.status, "table_attribute_written": True},
        )

    async def test_duplicate_supersedes_and_retracted_facts_reconcile_in_document_order(
        self,
        memory_factory: Callable[..., Any],
        recorded_model: RecordedModel,
    ) -> None:
        """Reconciliation ends a superseded fact and voids a retracted one."""
        memory = await memory_factory(
            llm=recorded_model, small_llm=recorded_model, embedder=StubEmbedder()
        )
        graph = await memory.graph.create(graph_id="document-reconcile")
        result = await memory.graph.document.add(
            graph.uuid,
            data=(
                "Ada leads Project Alpha as of 2024-01-01.\n\n"
                "In 2025 Ada leads Project Beta.\n\n"
                "In 2026 Ada no longer leads Project Alpha."
            ),
            document_id="reconcile-doc",
            title="Project history",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=60)

        assert done.status == "succeeded"
        edges = (await memory.graph.edge.list(graph.uuid)).items
        current_names = [edge.name for edge in edges]
        assert "LEADS" in current_names
        claims = (await memory.graph.claim.list(graph.uuid)).items
        assert any(claim.kind == "void" for claim in claims)
        assert done.result is not None
        assert done.result.counts is not None
        assert any(key.startswith("reconciled_") for key in done.result.counts)
        assert_artifact(
            recording_path(
                "test_document_pipeline",
                "test_duplicate_supersedes_and_retracted_facts_reconcile_in_document_order",
                kind="artifacts",
            ),
            {"status": done.status, "reconciliation_marker_written": True},
        )

    async def test_caller_class_default_and_profile_hint_only_lower_rank(
        self,
        memory_factory: Callable[..., Any],
        recorded_model: RecordedModel,
        settings: MemorySettings,
        tenant: str,
    ) -> None:
        """A document without a caller class is unlabeled and hints only lower rank."""
        memory = await memory_factory(
            llm=recorded_model, small_llm=recorded_model, embedder=StubEmbedder()
        )
        graph = await memory.graph.create(graph_id="document-trust")
        result = await memory.graph.document.add(
            graph.uuid,
            data="This informal note records that Ada works at Acme Corporation.",
            document_id="trust-doc",
            title="Informal note",
            metadata={"team": "data"},
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=60)

        assert done.status == "succeeded"
        claims = (await memory.graph.claim.list(graph.uuid)).items
        assert claims
        assert all(claim.source_class == "unlabeled" for claim in claims)
        assert all(claim.source_id == "document:trust-doc" for claim in claims)
        episodes = (
            await memory.graph.episode.list(graph.uuid, document_id="trust-doc")
        ).items
        assert episodes
        assert all(episode.metadata == {"team": "data"} for episode in episodes)
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            records = await memory_store.read(
                lambda transaction: transaction.list_claims(
                    graph.uuid,
                    entity_uuid=None,
                    episode_uuid=None,
                    modality=None,
                    page_size=100,
                    cursor=None,
                )
            )
        finally:
            await memory_store.close()
        assert any(record.hint_down >= 1 for record in records.items)
        assert_artifact(
            recording_path(
                "test_document_pipeline",
                "test_caller_class_default_and_profile_hint_only_lower_rank",
                kind="artifacts",
            ),
            {"status": done.status, "defaults_applied": True},
        )

    async def test_enrichment_writes_summaries_and_keeps_partial_on_failure(
        self,
        memory_factory: Callable[..., Any],
        recorded_model: RecordedModel,
    ) -> None:
        """Summaries are written on success and a failed step leaves a partial task."""
        memory = await memory_factory(
            llm=recorded_model, small_llm=recorded_model, embedder=StubEmbedder()
        )
        graph = await memory.graph.create(graph_id="document-enrichment")
        result = await memory.graph.document.add(
            graph.uuid,
            data="Ada is the founder of Acme Corporation.",
            document_id="enrich-doc",
            title="Founder note",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=60)
        nodes = [
            await memory.graph.node.get(graph.uuid, uuid)
            for uuid in (done.result.node_uuids or [])
        ]
        assert done.status == "succeeded"
        assert any(node.summary for node in nodes)
        await memory.close()

        failing = await memory_factory(
            llm=recorded_model, small_llm=FailingSummaryModel(), embedder=StubEmbedder()
        )
        failed_graph = await failing.graph.create(graph_id="document-enrich-failure")
        failed_result = await failing.graph.document.add(
            failed_graph.uuid,
            data="Ada is the founder of Acme Corporation.",
            document_id="enrich-fail-doc",
            title="Founder note",
            reference_time=_REFERENCE_TIME,
        )
        failed = await failing.task.wait(failed_result.task.uuid, timeout=60)
        assert failed.status == "partial"
        assert failed.error is not None
        assert failed.error.code == "enrichment_failed"
        assert (await failing.graph.claim.list(failed_graph.uuid)).items
        assert_artifact(
            recording_path(
                "test_document_pipeline",
                "test_enrichment_writes_summaries_and_keeps_partial_on_failure",
                kind="artifacts",
            ),
            {"status": done.status, "failed_status": failed.status},
        )

    async def test_analyze_stage_resumes_without_model_call(
        self,
        memory_factory: Callable[..., Any],
        recorded_model: RecordedModel,
        recorded_summary_model: RecordedModel,
        settings: MemorySettings,
    ) -> None:
        """A blocked commit resumes from analyze without repeating model calls."""
        memory = await memory_factory(
            llm=recorded_model,
            small_llm=recorded_summary_model,
            embedder=StubEmbedder(),
        )
        graph = await memory.graph.create(graph_id="document-resume")
        lease_memory_store = ServiceBootstrap(settings).memory_store()
        try:
            async with GraphWriterLease(
                lease_memory_store, graph.uuid, owner="document-holder", wait=False
            ) as held:
                assert held
                result = await memory.graph.document.add(
                    graph.uuid,
                    data="Ada works at Acme Corporation.",
                    document_id="resume-doc",
                    title="Note",
                    reference_time=_REFERENCE_TIME,
                )
                for _ in range(120):
                    current = await memory.task.get(result.task.uuid)
                    if (
                        current.progress is not None
                        and current.progress.stage == "analyze"
                    ):
                        break
                    await asyncio.sleep(0.5)
                assert current.progress is not None
                assert current.progress.stage == "analyze"
                calls_after_analyze = recorded_model.request_count
        finally:
            await lease_memory_store.close()

        done = await memory.task.wait(result.task.uuid, timeout=60)
        assert done.status == "succeeded"
        assert recorded_model.request_count == calls_after_analyze
        assert_artifact(
            recording_path(
                "test_document_pipeline",
                "test_analyze_stage_resumes_without_model_call",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "analysis_calls": calls_after_analyze,
                "resumed_without_calls": True,
            },
        )
