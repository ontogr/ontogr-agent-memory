"""Verify episodes that carry facts extracted by the host application.

The host sends the source text and the facts it found. Memory checks each quote
and name against the text and needs only an embedder, so these tests configure
no language model unless a test is about ordering with a model-backed ingest.
Artifacts under ``fixtures/artifacts/test_sourced_facts`` are hand-written.
"""

from collections.abc import Callable
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.errors import IdempotencyConflictError, InvalidRequestError
from ontogr_mem.evaluation.scripted import FixedEmbedder
from ontogr_mem.models.episodes import ExtractedNode, SourcedFact
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.database import StateDatabase
from tests.integration.helpers.replay import recording_path


_SOURCE = "Ada Lovelace works at Initech. Mara Quill lives in Lisbon."
_WORKS_AT = SourcedFact(
    subject=ExtractedNode(name="Ada Lovelace", type="person"),
    predicate="WORKS_AT",
    object=ExtractedNode(name="Initech", type="organization"),
    fact="Ada Lovelace works at Initech.",
    quote="Ada Lovelace works at Initech.",
)
_LIVES_IN = SourcedFact(
    subject=ExtractedNode(name="Mara Quill", type="person"),
    predicate="LIVES_IN",
    object=ExtractedNode(name="Lisbon", type="place"),
    fact="Mara Quill lives in Lisbon.",
    quote="Mara Quill lives in Lisbon.",
)


def _empty_reply_model() -> FunctionModel:
    """Answer every model call with empty lists for the fields it declares."""

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        properties = info.output_tools[0].parameters_json_schema.get("properties", {})
        args = {
            name: []
            for name in ("entities", "claims", "summaries", "conflicts")
            if name in properties
        }
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=args)]
        )

    return FunctionModel(respond, model_name="empty-replies")


def _no_model_settings(settings: MemorySettings) -> MemorySettings:
    """Return settings that configure no language model."""
    return settings.model_copy(
        update={
            "llm_model": None,
            "llm_small_model": None,
            "embedding_provider": None,
        }
    )


class TestSourcedFacts:
    """Exercise host-supplied facts through the public episode and graph APIs."""

    async def test_adds_facts_without_model_and_derives_edge(
        self, memory_factory: Callable[..., Any], settings: MemorySettings
    ) -> None:
        """Create nodes, claims and an edge from host facts with no model."""
        memory = await memory_factory(
            llm=None,
            embedder=FixedEmbedder(),
            settings=_no_model_settings(settings),
        )
        graph = await memory.graph.create(graph_id="sourced-facts-derive")
        result = await memory.graph.episode.add(
            graph.uuid, data=_SOURCE, facts=[_WORKS_AT, _LIVES_IN]
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        nodes = await memory.graph.node.list(graph.uuid)
        claims = await memory.graph.claim.list(
            graph.uuid, episode_uuid=result.episode.uuid
        )
        edges = await memory.graph.edge.list(graph.uuid)
        episode = await memory.graph.episode.get(graph.uuid, result.episode.uuid)

        assert done.status == "succeeded", done.error
        assert episode.processed is True
        assert {node.name for node in nodes.items} == {
            "Ada Lovelace",
            "Initech",
            "Mara Quill",
            "Lisbon",
        }
        assert {claim.predicate for claim in claims.items} == {"WORKS_AT", "LIVES_IN"}
        assert all(claim.modality == "asserted" for claim in claims.items)
        assert all(claim.source_class == "unlabeled" for claim in claims.items)
        assert "WORKS_AT" in {edge.name for edge in edges.items}
        assert_artifact(
            recording_path(
                "test_sourced_facts",
                "test_adds_facts_without_model_and_derives_edge",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "nodes": sorted(node.name for node in nodes.items),
                "claim_predicates": sorted({claim.predicate for claim in claims.items}),
                "edge_predicates": sorted({edge.name for edge in edges.items}),
            },
        )

    async def test_search_finds_edge_from_host_fact(
        self, memory_factory: Callable[..., Any], settings: MemorySettings
    ) -> None:
        """Find the edge derived from a host fact through edge search."""
        memory = await memory_factory(
            llm=None,
            embedder=FixedEmbedder(),
            settings=_no_model_settings(settings),
        )
        graph = await memory.graph.create(graph_id="sourced-facts-search")
        result = await memory.graph.episode.add(
            graph.uuid, data=_SOURCE, facts=[_WORKS_AT]
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        found = await memory.graph.search.search_edges(graph.uuid, query="Initech")

        assert done.status == "succeeded", done.error
        assert [edge.name for edge in found.items] == ["WORKS_AT"]
        assert_artifact(
            recording_path(
                "test_sourced_facts",
                "test_search_finds_edge_from_host_fact",
                kind="artifacts",
            ),
            {"found_predicates": [edge.name for edge in found.items]},
        )

    async def test_rejects_fact_whose_quote_is_not_in_text(
        self, memory_factory: Callable[..., Any], settings: MemorySettings
    ) -> None:
        """A quote missing from the text rejects the whole write and names its index."""
        memory = await memory_factory(
            llm=None,
            embedder=FixedEmbedder(),
            settings=_no_model_settings(settings),
            run_worker=False,
        )
        graph = await memory.graph.create(graph_id="sourced-facts-missing-quote")
        invented = _WORKS_AT.model_copy(update={"quote": "Ada founded Initech."})

        try:
            await memory.graph.episode.add(
                graph.uuid, data=_SOURCE, facts=[_LIVES_IN, invented]
            )
        except InvalidRequestError as error:
            message = str(error)
        else:
            message = ""

        assert "facts[1]" in message
        assert (await memory.graph.episode.list(graph.uuid)).items == []
        assert (await memory.task.list()).items == []
        assert_artifact(
            recording_path(
                "test_sourced_facts",
                "test_rejects_fact_whose_quote_is_not_in_text",
                kind="artifacts",
            ),
            {"rejected_index": 1, "stored_episodes": 0, "stored_tasks": 0},
        )

    async def test_same_idempotency_key_returns_same_task(
        self, memory_factory: Callable[..., Any], settings: MemorySettings
    ) -> None:
        """A repeated request with the same facts returns the first task."""
        memory = await memory_factory(
            llm=None,
            embedder=FixedEmbedder(),
            settings=_no_model_settings(settings),
            run_worker=False,
        )
        graph = await memory.graph.create(graph_id="sourced-facts-idempotency")
        arguments = {
            "data": _SOURCE,
            "facts": [_WORKS_AT],
            "idempotency_key": "host-facts-1",
        }
        first = await memory.graph.episode.add(graph.uuid, **arguments)
        second = await memory.graph.episode.add(graph.uuid, **arguments)

        assert second.task.uuid == first.task.uuid
        assert second.episode.uuid == first.episode.uuid
        assert_artifact(
            recording_path(
                "test_sourced_facts",
                "test_same_idempotency_key_returns_same_task",
                kind="artifacts",
            ),
            {"same_task": True, "same_episode": True},
        )

    async def test_same_key_with_other_facts_raises_idempotency_conflict(
        self, memory_factory: Callable[..., Any], settings: MemorySettings
    ) -> None:
        """Changing the facts under an existing key is a conflict."""
        memory = await memory_factory(
            llm=None,
            embedder=FixedEmbedder(),
            settings=_no_model_settings(settings),
            run_worker=False,
        )
        graph = await memory.graph.create(graph_id="sourced-facts-conflict")
        await memory.graph.episode.add(
            graph.uuid,
            data=_SOURCE,
            facts=[_WORKS_AT],
            idempotency_key="host-facts-2",
        )

        try:
            await memory.graph.episode.add(
                graph.uuid,
                data=_SOURCE,
                facts=[_LIVES_IN],
                idempotency_key="host-facts-2",
            )
        except IdempotencyConflictError:
            conflict = True
        else:
            conflict = False

        assert conflict is True
        assert_artifact(
            recording_path(
                "test_sourced_facts",
                "test_same_key_with_other_facts_raises_idempotency_conflict",
                kind="artifacts",
            ),
            {"conflict_rejected": True},
        )

    async def test_fact_task_waits_for_earlier_model_ingest(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A host-fact task starts only after an earlier model-backed ingest commits."""
        memory = await memory_factory(
            llm=_empty_reply_model(),
            small_llm=_empty_reply_model(),
            embedder=FixedEmbedder(),
        )
        graph = await memory.graph.create(graph_id="sourced-facts-ordering")
        model_ingest = await memory.graph.episode.add(graph.uuid, data=_SOURCE)
        host_facts = await memory.graph.episode.add(
            graph.uuid, data=_SOURCE, facts=[_WORKS_AT]
        )
        first = await memory.task.wait(model_ingest.task.uuid, timeout=30)
        second = await memory.task.wait(host_facts.task.uuid, timeout=30)

        assert first.status == "succeeded", first.error
        assert second.status == "succeeded", second.error
        assert first.completed_at is not None
        assert second.completed_at is not None
        assert second.completed_at >= first.completed_at
        assert_artifact(
            recording_path(
                "test_sourced_facts",
                "test_fact_task_waits_for_earlier_model_ingest",
                kind="artifacts",
            ),
            {
                "model_ingest_status": first.status,
                "host_facts_status": second.status,
                "host_facts_committed_after_model_ingest": True,
            },
        )

    async def test_erasing_person_named_only_in_host_fact_removes_name(
        self, memory_factory: Callable[..., Any], settings: MemorySettings
    ) -> None:
        """Erasing a person who appears only in a host fact removes the name."""
        memory = await memory_factory(
            llm=None,
            embedder=FixedEmbedder(),
            settings=_no_model_settings(settings),
        )
        graph = await memory.graph.create(graph_id="sourced-facts-erasure")
        result = await memory.graph.episode.add(
            graph.uuid, data=_SOURCE, facts=[_LIVES_IN]
        )
        await memory.task.wait(result.task.uuid, timeout=30)
        nodes = await memory.graph.node.list(graph.uuid)
        person = next(node for node in nodes.items if node.name == "Mara Quill")

        plan = await memory.privacy.plan_erasure(graph.uuid, node_uuid=person.uuid)
        erasure = await memory.privacy.erase(
            plan_token=plan.plan_token, actor="privacy operator"
        )
        completed = await memory.task.wait(erasure.uuid, timeout=30)
        remaining = await memory.graph.node.list(graph.uuid)
        found = await memory.graph.search.search_edges(graph.uuid, query="Mara Quill")
        await memory.close()
        with StateDatabase(settings) as connection:
            stored = connection.execute(
                "SELECT COUNT(*) FROM entities WHERE name = ?", ("Mara Quill",)
            ).fetchone()[0]

        assert completed.status == "succeeded", completed.error
        assert "Mara Quill" not in [node.name for node in remaining.items]
        assert found.items == []
        assert stored == 0
        assert_artifact(
            recording_path(
                "test_sourced_facts",
                "test_erasing_person_named_only_in_host_fact_removes_name",
                kind="artifacts",
            ),
            {"erasure_status": completed.status, "name_remaining": False},
        )
