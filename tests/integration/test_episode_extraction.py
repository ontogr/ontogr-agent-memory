"""Exercise recorded extraction through episode tasks and public graph reads.

Set ``MEMORY_TEST_RECORD=1`` to capture each test's language model response.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.models.episodes import AddEpisodeResult
from ontogr_mem.models.ontology import EdgeSourceTarget, EdgeType, EntityType
from ontogr_mem.models.policy import SourceClass
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import RecordedModel, recording_path


_REFERENCE_TIME = datetime(2025, 1, 15, 12, tzinfo=UTC)


def _fixed_output_model(
    output: dict[str, Any] | list[dict[str, Any]],
    *,
    on_call: Callable[[], None] | None = None,
) -> FunctionModel:
    """Return a deterministic model that emits configured extraction outputs."""
    outputs = output if isinstance(output, list) else [output]
    response_count = 0

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal response_count
        if on_call is not None:
            on_call()
        if not info.output_tools:
            raise AssertionError("Extraction did not define an output tool.")
        selected_output = outputs[min(response_count, len(outputs) - 1)]
        response_count += 1
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name=info.output_tools[0].name, args=selected_output)
            ]
        )

    return FunctionModel(respond)


def _reject_ambiguous_small_model() -> FunctionModel:
    """Keep uncertain matches separate and omit optional entity summaries."""

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        properties = info.output_tools[0].parameters_json_schema.get("properties", {})
        args = (
            {"duplicate_candidate_id": -1}
            if "duplicate_candidate_id" in properties
            else {"summaries": []}
        )
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=args)]
        )

    return FunctionModel(respond)


class StubEmbedder:
    """Provide vectors without an external request."""

    model_name = "recording-test"
    dimensions = 2

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one fixed vector for each input text."""
        return [[0.0, 1.0] for _ in texts]


@pytest.fixture
def recorded_model(request: pytest.FixtureRequest) -> RecordedModel:
    """Replay model replies recorded for this test case."""
    module = request.node.module.__name__.split(".")[-1]
    return RecordedModel(recording_path(module, request.node.name))


class TestEpisodeExtraction:
    """Verify extracted claims, source handling and temporal markers."""

    async def test_quote_not_in_text_is_dropped_and_counted(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
    ) -> None:
        """An unsupported entity quote is counted and does not enter the graph."""
        model = _fixed_output_model(
            {
                "entities": [
                    {"name": "Ada", "type": "person", "quote": "invented phrase"}
                ],
                "claims": [],
            }
        )
        memory = await memory_factory(
            embedder=embedder,
            llm=model,
            small_llm=_fixed_output_model({"summaries": []}),
        )
        graph = await memory.graph.create(graph_id="episode-unsupported-quote")
        result = await memory.graph.episode.add(
            graph.uuid,
            data="Ada works at Acme Corporation.",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        nodes = await memory.graph.node.list(graph.uuid)
        claims = await memory.graph.claim.list(
            graph.uuid, episode_uuid=result.episode.uuid
        )
        episode = await memory.graph.episode.get(graph.uuid, result.episode.uuid)
        assert done.status == "succeeded"
        assert done.result is not None
        assert done.result.counts["entity_quote_not_in_text"] == 1
        assert nodes.items == []
        assert claims.items == []
        assert episode.processed is True
        assert_artifact(
            recording_path(
                "test_episode_extraction",
                "test_quote_not_in_text_is_dropped_and_counted",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "dropped_quotes": done.result.counts["entity_quote_not_in_text"],
                "entity_count": len(nodes.items),
                "claim_count": len(claims.items),
            },
        )

    async def test_invalid_output_after_retry_fails_task_and_leaves_graph_unchanged(
        self,
        memory_factory: Callable[..., Any],
    ) -> None:
        """Two malformed extraction outputs fail before writing graph records."""
        calls = 0

        def count_call() -> None:
            nonlocal calls
            calls += 1

        model = _fixed_output_model(
            {"entities": "not-a-list", "claims": []}, on_call=count_call
        )
        memory = await memory_factory(
            embedder=StubEmbedder(), llm=model, small_llm=model
        )
        graph = await memory.graph.create(graph_id="episode-invalid-output")
        result = await memory.graph.episode.add(
            graph.uuid,
            data="Ada works at Acme Corporation.",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        nodes = await memory.graph.node.list(graph.uuid)
        claims = await memory.graph.claim.list(
            graph.uuid, episode_uuid=result.episode.uuid
        )
        episode = await memory.graph.episode.get(graph.uuid, result.episode.uuid)
        assert done.status == "failed"
        assert done.error is not None
        assert done.error.code == "extraction_failed"
        assert calls == 2
        assert nodes.items == []
        assert claims.items == []
        assert episode.processed is False
        assert_artifact(
            recording_path(
                "test_episode_extraction",
                "test_invalid_output_after_retry_fails_task_and_leaves_graph_unchanged",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "error": done.error.code,
                "attempts": calls,
                "entity_count": len(nodes.items),
                "claim_count": len(claims.items),
                "processed": episode.processed,
            },
        )

    async def test_text_hint_lowers_class_and_never_raises_it(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
    ) -> None:
        """Hints lower a caller class and model output cannot promote the source."""
        model = _fixed_output_model(
            [
                {
                    "entities": [
                        {"name": "Ada", "type": "person", "quote": "Ada"},
                        {
                            "name": "Acme",
                            "type": "organization",
                            "quote": "Acme",
                        },
                    ],
                    "claims": [
                        {
                            "subject": "Ada",
                            "predicate": "WORKS_AT",
                            "object_entity": "Acme",
                            "fact": "Ada works at Acme.",
                            "quote": "Ada works at Acme",
                            "valid_at": "2020-01-01T00:00:00Z",
                            "hint_down": 1,
                            "source_class": "record",
                        }
                    ],
                },
                {
                    "entities": [
                        {"name": "Ada", "type": "person", "quote": "Ada"},
                        {
                            "name": "Contoso",
                            "type": "organization",
                            "quote": "Contoso",
                        },
                    ],
                    "claims": [
                        {
                            "subject": "Ada",
                            "predicate": "WORKS_AT",
                            "object_entity": "Contoso",
                            "fact": "Ada works at Contoso.",
                            "quote": "Ada works at Contoso",
                            "valid_at": "2021-01-01T00:00:00Z",
                            "hint_down": 0,
                            "source_class": "record",
                        }
                    ],
                },
            ]
        )
        memory = await memory_factory(
            embedder=embedder,
            llm=model,
            small_llm=_fixed_output_model({"summaries": []}),
        )
        user = await memory.user.create(user_id="hint-user", first_name="Ada")
        await memory.graph.set_ontology(
            user.uuid,
            entity_types=[],
            edge_types=[EdgeType(name="WORKS_AT", cardinality="single")],
        )
        first = await memory.graph.episode.add(
            user.uuid,
            data="Ada works at Acme.",
            source_class=SourceClass.THIRD_PARTY,
            reference_time=datetime(2020, 1, 1, tzinfo=UTC),
        )
        first_done = await memory.task.wait(first.task.uuid, timeout=30)
        second = await memory.graph.episode.add(
            user.uuid,
            data="Ada works at Contoso.",
            source_class=SourceClass.INFORMAL,
            reference_time=datetime(2021, 1, 1, tzinfo=UTC),
        )
        second_done = await memory.task.wait(second.task.uuid, timeout=30)
        first_claims = await memory.graph.claim.list(
            user.uuid, episode_uuid=first.episode.uuid
        )
        second_claims = await memory.graph.claim.list(
            user.uuid, episode_uuid=second.episode.uuid
        )
        claims = first_claims.items + second_claims.items
        edges = await memory.graph.edge.list(
            user.uuid, as_of=datetime(2022, 1, 1, tzinfo=UTC)
        )
        assert first_done.status == "succeeded"
        assert second_done.status == "succeeded"
        assert {claim.source_class for claim in claims} == {
            "third_party",
            "informal",
        }
        assert [edge.target_node_name for edge in edges.items] == ["Contoso"]
        assert_artifact(
            recording_path(
                "test_episode_extraction",
                "test_text_hint_lowers_class_and_never_raises_it",
                kind="artifacts",
            ),
            {
                "source_classes": sorted({claim.source_class for claim in claims}),
                "winning_target": edges.items[0].target_node_name,
            },
        )

    async def test_text_episode_creates_entities_and_asserted_claims(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
    ) -> None:
        """A text episode creates named entities and an asserted claim."""
        memory = await memory_factory(embedder=embedder, llm=recorded_model)
        graph = await memory.graph.create(graph_id="episode-text")
        result = await memory.graph.episode.add(
            graph.uuid,
            data="Ada works at Acme Corporation.",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        assert done.status == "succeeded", done.error
        assert done.result is not None
        nodes = [
            await memory.graph.node.get(graph.uuid, uuid)
            for uuid in done.result.node_uuids or []
        ]
        claims = await memory.graph.claim.list(
            graph.uuid, episode_uuid=result.episode.uuid
        )
        assert {node.name for node in nodes} >= {"Ada", "Acme Corporation"}
        assert claims.items
        assert all(claim.modality == "asserted" for claim in claims.items)
        assert all(claim.source_class == "unlabeled" for claim in claims.items)
        assert result.episode.processed is False
        episode = await memory.graph.episode.get(graph.uuid, result.episode.uuid)
        assert episode.processed is True
        assert_artifact(
            recording_path(
                "test_episode_extraction",
                "test_text_episode_creates_entities_and_asserted_claims",
                kind="artifacts",
            ),
            {
                "entities": sorted(node.name for node in nodes),
                "claims": [
                    {
                        "predicate": claim.predicate,
                        "source_class": claim.source_class,
                        "modality": claim.modality,
                    }
                    for claim in claims.items
                ],
                "processed": episode.processed,
            },
        )

    async def test_message_about_user_is_self_and_other_speaker_is_third_party(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
    ) -> None:
        """The speaker and subject determine the default message source class."""
        memory = await memory_factory(
            embedder=embedder,
            llm=recorded_model,
            small_llm=_reject_ambiguous_small_model(),
        )
        user = await memory.user.create(user_id="episode-user", first_name="Ada")
        own = await memory.graph.episode.add(
            user.uuid,
            data="Ada works at Acme Corporation.",
            type="message",
            speaker="Ada",
            reference_time=_REFERENCE_TIME,
        )
        own_done = await memory.task.wait(own.task.uuid, timeout=30)
        own_claims = await memory.graph.claim.list(
            user.uuid, episode_uuid=own.episode.uuid
        )
        assert own_done.status == "succeeded"
        assert own_claims.items
        assert {claim.source_class for claim in own_claims.items} == {"self"}
        user_node = await memory.user.get_node(user.uuid)
        assert any(
            claim.subject_node_uuid == user_node.uuid for claim in own_claims.items
        )

        other = await memory.graph.episode.add(
            user.uuid,
            data="Ada works at Acme Corporation.",
            type="message",
            speaker="Grace",
            reference_time=_REFERENCE_TIME,
        )
        other_done = await memory.task.wait(other.task.uuid, timeout=30)
        other_claims = await memory.graph.claim.list(
            user.uuid, episode_uuid=other.episode.uuid
        )
        assert other_done.status == "succeeded"
        assert other_claims.items
        assert {claim.source_class for claim in other_claims.items} == {"third_party"}
        assert_artifact(
            recording_path(
                "test_episode_extraction",
                "test_message_about_user_is_self_and_other_speaker_is_third_party",
                kind="artifacts",
            ),
            {
                "user_class": sorted(
                    {claim.source_class for claim in own_claims.items}
                ),
                "other_class": sorted(
                    {claim.source_class for claim in other_claims.items}
                ),
                "user_subject": any(
                    claim.subject_node_uuid == user_node.uuid
                    for claim in own_claims.items
                ),
            },
        )

    async def test_caller_source_class_is_stored_on_each_claim(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
    ) -> None:
        """A caller source class applies to every extracted claim."""
        memory = await memory_factory(embedder=embedder, llm=recorded_model)
        graph = await memory.graph.create(graph_id="episode-source-class")
        result = await memory.graph.episode.add(
            graph.uuid,
            data="This is an official record: Ada works at Acme Corporation.",
            source_class=SourceClass.SECONDARY,
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        claims = await memory.graph.claim.list(
            graph.uuid, episode_uuid=result.episode.uuid
        )
        assert done.status == "succeeded", done.error
        assert claims.items
        assert {claim.source_class for claim in claims.items} == {"secondary"}
        assert_artifact(
            recording_path(
                "test_episode_extraction",
                "test_caller_source_class_is_stored_on_each_claim",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "source_classes": sorted({c.source_class for c in claims.items}),
            },
        )

    async def test_reported_statement_keeps_speaker_chain_and_creates_no_edge(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
    ) -> None:
        """A reported statement keeps its chain without deriving an edge."""
        memory = await memory_factory(
            embedder=embedder,
            llm=recorded_model,
            small_llm=_reject_ambiguous_small_model(),
        )
        graph = await memory.graph.create(graph_id="episode-reported")
        result = await memory.graph.episode.add(
            graph.uuid,
            data="Carol said Bob said Alice works at Acme.",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        claims = await memory.graph.claim.list(
            graph.uuid, episode_uuid=result.episode.uuid
        )
        edges = await memory.graph.edge.list(graph.uuid)
        reported = [claim for claim in claims.items if claim.modality == "reported"]
        assert done.status == "succeeded", done.error
        assert reported
        assert [link.name for link in reported[0].via] == ["Carol", "Bob"]
        resolved_speakers = [
            await memory.graph.node.get(graph.uuid, link.node_uuid)
            for link in reported[0].via
        ]
        assert [node.name for node in resolved_speakers] == ["Carol", "Bob"]
        assert edges.items == []
        assert_artifact(
            recording_path(
                "test_episode_extraction",
                "test_reported_statement_keeps_speaker_chain_and_creates_no_edge",
                kind="artifacts",
            ),
            {
                "modality": reported[0].modality,
                "speaker_chain": [link.name for link in reported[0].via],
                "edge_count": len(edges.items),
            },
        )

    async def test_planned_and_hypothetical_statements_create_no_edge(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
    ) -> None:
        """Plans and conditionals are stored as claims without derived facts."""
        memory = await memory_factory(embedder=embedder, llm=recorded_model)
        graph = await memory.graph.create(graph_id="episode-nonasserted")
        result = await memory.graph.episode.add(
            graph.uuid,
            data="Ada plans to join Acme. If Ada joined Acme, she could work there.",
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        claims = await memory.graph.claim.list(
            graph.uuid, episode_uuid=result.episode.uuid
        )
        edges = await memory.graph.edge.list(graph.uuid)
        assert done.status == "succeeded", done.error
        assert {claim.modality for claim in claims.items} >= {"planned", "hypothetical"}
        assert edges.items == []
        assert_artifact(
            recording_path(
                "test_episode_extraction",
                "test_planned_and_hypothetical_statements_create_no_edge",
                kind="artifacts",
            ),
            {
                "modalities": sorted({claim.modality for claim in claims.items}),
                "edge_count": len(edges.items),
            },
        )

    async def test_message_without_stated_start_uses_reference_time(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
    ) -> None:
        """An asserted message without a date starts at its reference time."""
        memory = await memory_factory(embedder=embedder, llm=recorded_model)
        graph = await memory.graph.create(graph_id="episode-reference-time")
        reference_time = datetime(2025, 4, 3, 12, tzinfo=UTC)
        result: AddEpisodeResult = await memory.graph.episode.add(
            graph.uuid,
            data="Ada works at Acme Corporation.",
            type="message",
            speaker="Ada",
            reference_time=reference_time,
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        claims = await memory.graph.claim.list(
            graph.uuid, episode_uuid=result.episode.uuid
        )
        asserted = [claim for claim in claims.items if claim.modality == "asserted"]
        assert done.status == "succeeded"
        assert asserted
        assert all(claim.valid_at == reference_time for claim in asserted)
        assert_artifact(
            recording_path(
                "test_episode_extraction",
                "test_message_without_stated_start_uses_reference_time",
                kind="artifacts",
            ),
            {
                "uses_reference_time": all(
                    c.valid_at == reference_time for c in asserted
                )
            },
        )

    async def test_end_marker_ends_fact_and_void_marker_removes_earlier_claim(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
    ) -> None:
        """Asserted end and void markers affect facts from the same episode."""
        memory = await memory_factory(embedder=embedder, llm=recorded_model)
        graph = await memory.graph.create(graph_id="episode-markers")
        reference_time = datetime(2025, 1, 1, tzinfo=UTC)
        result = await memory.graph.episode.add(
            graph.uuid,
            data=(
                "Ada works at Acme Corporation. On 2025-02-01, Ada stopped working "
                "at Acme Corporation. Ada lives in Paris. The statement that Ada "
                "lives in Paris was never true."
            ),
            type="message",
            speaker="Ada",
            reference_time=reference_time,
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        claims = await memory.graph.claim.list(
            graph.uuid, episode_uuid=result.episode.uuid
        )
        edges = await memory.graph.edge.list(
            graph.uuid, as_of=datetime(2025, 2, 2, tzinfo=UTC)
        )
        assert done.status == "succeeded", done.error
        end_claims = [claim for claim in claims.items if claim.kind == "end"]
        assert end_claims
        assert all(
            claim.valid_at == datetime(2025, 2, 1, tzinfo=UTC)
            and claim.invalid_at is None
            for claim in end_claims
        )
        assert any(claim.kind == "void" for claim in claims.items)
        assert not any(edge.name == "WORKS_AT" for edge in edges.items)
        assert not any(edge.name == "LIVES_IN" for edge in edges.items)
        assert_artifact(
            recording_path(
                "test_episode_extraction",
                "test_end_marker_ends_fact_and_void_marker_removes_earlier_claim",
                kind="artifacts",
            ),
            {
                "marker_kinds": sorted(
                    {claim.kind for claim in claims.items if claim.kind != "assert"}
                ),
                "edge_predicates": sorted({edge.name for edge in edges.items}),
            },
        )

    async def test_month_and_year_only_dates_start_at_the_first_day(
        self,
        memory_factory: Callable[..., Any],
    ) -> None:
        """A date given only to the month or year is kept, not dropped as invalid."""
        content = "Ada joined Acme in March 2021 and Initech in 2019."
        entities = [
            {"name": name, "type": kind, "quote": name}
            for name, kind in (
                ("Ada", "person"),
                ("Acme", "organization"),
                ("Initech", "organization"),
            )
        ]
        claims = [
            {
                "subject": "Ada",
                "predicate": "JOINED",
                "object_entity": employer,
                "fact": f"Ada joined {employer}.",
                "quote": content,
                "valid_at": stated,
            }
            for employer, stated in (("Acme", "2021-03"), ("Initech", "2019"))
        ]
        memory = await memory_factory(
            embedder=StubEmbedder(),
            llm=_fixed_output_model({"entities": entities, "claims": claims}),
            small_llm=_reject_ambiguous_small_model(),
        )
        graph = await memory.graph.create(graph_id="episode-partial-dates")
        result = await memory.graph.episode.add(
            graph.uuid, data=content, reference_time=_REFERENCE_TIME
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        saved = await memory.graph.claim.list(
            graph.uuid, episode_uuid=result.episode.uuid
        )
        assert done.status == "succeeded"
        assert sorted(claim.valid_at for claim in saved.items) == [
            datetime(2019, 1, 1, tzinfo=UTC),
            datetime(2021, 3, 1, tzinfo=UTC),
        ]
        assert_artifact(
            recording_path(
                "test_episode_extraction",
                "test_month_and_year_only_dates_start_at_the_first_day",
                kind="artifacts",
            ),
            {"start_dates": sorted(c.valid_at.date().isoformat() for c in saved.items)},
        )

    async def test_inverted_time_window_drops_claim(
        self,
        memory_factory: Callable[..., Any],
        embedder: Any,
        recorded_model: RecordedModel,
    ) -> None:
        """An extraction with an end before its start is counted and discarded."""
        memory = await memory_factory(embedder=embedder, llm=recorded_model)
        graph = await memory.graph.create(graph_id="episode-inverted-time")
        result = await memory.graph.episode.add(
            graph.uuid,
            data=("Ada worked at Acme Corporation from 2025-12-31 until 2025-01-01."),
            reference_time=_REFERENCE_TIME,
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        claims = await memory.graph.claim.list(
            graph.uuid, episode_uuid=result.episode.uuid
        )
        assert done.status == "succeeded"
        assert done.result is not None
        assert done.result.counts.get("inverted_time_window", 0) >= 1
        assert claims.items == []
        assert_artifact(
            recording_path(
                "test_episode_extraction",
                "test_inverted_time_window_drops_claim",
                kind="artifacts",
            ),
            {"inverted_claims_dropped": done.result.counts["inverted_time_window"]},
        )

    async def test_aliases_map_to_canonical_types_and_child_mentions_resolve(
        self,
        memory_factory: Callable[..., Any],
    ) -> None:
        """Aliases map to canonical types and a child mention reuses the parent node."""
        model = _fixed_output_model(
            [
                {
                    "entities": [
                        {"name": "Ada", "type": "individual", "quote": "Ada"},
                        {"name": "Acme", "type": "company", "quote": "Acme"},
                    ],
                    "claims": [
                        {
                            "subject": "Ada",
                            "predicate": "EMPLOYED_BY",
                            "object_entity": "Acme",
                            "fact": "Ada is employed by Acme.",
                            "quote": "Ada is employed by Acme",
                            "valid_at": "2024-01-01T00:00:00Z",
                            "hint_down": 0,
                            "source_class": "record",
                        }
                    ],
                },
                {
                    "entities": [
                        {"name": "Ada", "type": "employee", "quote": "Ada"},
                    ],
                    "claims": [],
                },
            ]
        )
        memory = await memory_factory(
            embedder=StubEmbedder(),
            llm=model,
            small_llm=_fixed_output_model({"summaries": []}),
        )
        graph = await memory.graph.create(graph_id="episode-aliases-and-parents")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[
                EntityType(name="Person", aliases=["Individual"]),
                EntityType(name="Employee", parent="Person"),
                EntityType(name="Company"),
            ],
            edge_types=[
                EdgeType(
                    name="WORKS_AT",
                    aliases=["EMPLOYED_BY"],
                    cardinality="single",
                    source_targets=[
                        EdgeSourceTarget(source="Person", target="Company")
                    ],
                )
            ],
        )
        first = await memory.graph.episode.add(
            graph.uuid,
            data="Ada is employed by Acme.",
            reference_time=_REFERENCE_TIME,
        )
        first_done = await memory.task.wait(first.task.uuid, timeout=30)
        second = await memory.graph.episode.add(
            graph.uuid,
            data="Ada joined Acme as an employee.",
            reference_time=_REFERENCE_TIME,
        )
        second_done = await memory.task.wait(second.task.uuid, timeout=30)
        claims = await memory.graph.claim.list(
            graph.uuid, episode_uuid=first.episode.uuid
        )
        assert first_done.status == "succeeded", first_done.error
        assert second_done.status == "succeeded", second_done.error
        assert first_done.result is not None
        assert second_done.result is not None
        nodes = [
            await memory.graph.node.get(graph.uuid, uuid)
            for uuid in first_done.result.node_uuids or []
        ]
        ada = next(node for node in nodes if node.name == "Ada")
        assert [claim.predicate for claim in claims.items] == ["WORKS_AT"]
        assert "Person" in ada.labels
        assert ada.uuid in (second_done.result.node_uuids or [])
