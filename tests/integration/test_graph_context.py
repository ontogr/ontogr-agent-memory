"""Exercise context blocks, templates and time-filtered reads.

Set ``MEMORY_TEST_RECORD=1`` to capture model replies and cross-encoder scores.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta, tzinfo
from typing import Any
from uuid import uuid4

import pytest

from ontogr_mem import AsyncMemory
from ontogr_mem.errors import InvalidRequestError, NotFoundError
from ontogr_mem.evaluation.scripted import FixedEmbedder
from ontogr_mem.models.context import Instruction
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.models.records import FactRecord
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import (
    RecordedCrossEncoder,
    RecordedEmbedder,
    RecordedModel,
    recording_path,
)
from tests.integration.search.conftest import GraphSeeder


_VALID_AT = datetime(2025, 6, 1, tzinfo=UTC)


@pytest.fixture
def search_embedder(request: pytest.FixtureRequest) -> RecordedEmbedder:
    """Replay vectors recorded for this context test."""
    test = request.node.name.split("[", 1)[0]
    return RecordedEmbedder(recording_path("context", test), dimensions=384)


@pytest.fixture
def recorded_cross_encoder(
    request: pytest.FixtureRequest,
) -> RecordedCrossEncoder:
    """Replay scores recorded for this context test."""
    test = request.node.name.split("[", 1)[0]
    return RecordedCrossEncoder(recording_path("context", f"{test}_cross_encoder"))


@pytest.fixture
async def seeder(
    memory_factory: Callable[..., Any],
    settings: MemorySettings,
    search_embedder: RecordedEmbedder,
) -> GraphSeeder:
    """Create a client without a cross encoder for rank-fusion contexts."""
    offline = settings.model_copy(update={"reranker_model": None})
    memory = await memory_factory(embedder=search_embedder, settings=offline)
    return GraphSeeder(memory)


@pytest.fixture
async def reranked_seeder(
    memory_factory: Callable[..., Any],
    search_embedder: RecordedEmbedder,
    recorded_cross_encoder: RecordedCrossEncoder,
) -> GraphSeeder:
    """Create a client whose default context block uses recorded scores."""
    memory = await memory_factory(
        embedder=search_embedder, cross_encoder=recorded_cross_encoder
    )
    return GraphSeeder(memory)


@pytest.fixture
def summary_model(request: pytest.FixtureRequest) -> RecordedModel:
    """Replay the model reply that generated the user summary."""
    return RecordedModel(recording_path("context", request.node.name))


def _artifact(test: str, data: Any) -> None:
    """Compare rendered context output with the checked-in artifact."""
    assert_artifact(recording_path("context", test, kind="artifacts"), data)


class TestGraphContext:
    """Check ranked blocks, budgets, templates and time filters."""

    async def test_default_block_ranks_edges_and_nodes_within_budget(
        self, reranked_seeder: GraphSeeder
    ) -> None:
        """The cross-encoder orders edges and nodes inside the character budget."""
        memory = reranked_seeder.memory
        graph = await reranked_seeder.graph("context-ranked")
        ada, grace, contoso = await reranked_seeder.nodes(
            graph,
            NodeInput(name="Ada"),
            NodeInput(name="Grace"),
            NodeInput(name="Contoso"),
        )
        await reranked_seeder.edge(
            graph,
            EdgeNodeRef(uuid=ada),
            EdgeNodeRef(uuid=grace),
            "KNOWS",
            "Ada knows Grace",
            valid_at=_VALID_AT,
        )
        await reranked_seeder.edge(
            graph,
            EdgeNodeRef(uuid=ada),
            EdgeNodeRef(uuid=contoso),
            "WORKS_AT",
            "Ada works at Contoso",
            valid_at=_VALID_AT,
        )

        result = await memory.graph.get_context(
            graph.uuid,
            query="Ada knows Grace",
            max_characters=2000,
            include_results=True,
        )

        assert result.truncated is False
        assert result.results is not None
        assert result.results.edges
        assert result.results.nodes
        assert "Ada knows Grace" in result.context
        _artifact(
            "test_default_block_ranks_edges_and_nodes_within_budget",
            {
                "context": result.context,
                "truncated": result.truncated,
                "edges": [item.fact for item in result.results.edges],
                "nodes": [item.name for item in result.results.nodes],
            },
        )

    async def test_truncated_when_budget_cuts_block(self, seeder: GraphSeeder) -> None:
        """A budget that cannot hold the next line stops and reports truncation."""
        graph = await seeder.graph("context-budget")
        await seeder.edge(
            graph,
            "Ada",
            "Contoso",
            "WORKS_AT",
            "Ada works at Contoso Corporation as a senior engineer",
        )

        template = await seeder.memory.context.create_template(
            name="Budget", template="%{edges limit=1}"
        )
        result = await seeder.memory.graph.get_context(
            graph.uuid,
            query="Ada works",
            max_characters=50,
            template_uuid=template.uuid,
            include_results=True,
        )

        assert result.truncated is True
        assert len(result.context) <= 50
        assert result.results is not None
        _artifact(
            "test_truncated_when_budget_cuts_block",
            {"context": result.context, "truncated": result.truncated},
        )

    async def test_default_block_has_no_episodes(self, seeder: GraphSeeder) -> None:
        """Automatic selection returns facts and entities but no episodes."""
        graph = await seeder.graph("context-no-episodes")
        await seeder.edge(graph, "Ada", "Contoso", "WORKS_AT", "Ada works at Contoso")

        result = await seeder.memory.graph.get_context(
            graph.uuid, query="Ada works", max_characters=2000, include_results=True
        )

        assert result.results is not None
        assert result.results.edges
        assert result.results.episodes == []
        _artifact(
            "test_default_block_has_no_episodes",
            {
                "edges": [item.fact for item in result.results.edges],
                "episodes": len(result.results.episodes),
            },
        )

    async def test_template_edges_past_one_page_keep_the_same_page_size(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A limit above one page returns every edge, not a cursor error."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="context-paging")
        tasks = []
        for position in range(55):
            added = await memory.graph.edge.add(
                graph.uuid,
                source_node=EdgeNodeRef(name="Ada"),
                target_node=EdgeNodeRef(name=f"Person {position}"),
                fact_name="KNOWS",
                fact=f"Ada knows person {position}",
                valid_at=_VALID_AT,
            )
            tasks.append(added.task)
        for task in tasks:
            done = await memory.task.wait(task.uuid, timeout=15)
            assert done.status == "succeeded"
        template = await memory.context.create_template(
            name="Edges",
            template="%{edges limit=60}",
        )

        result = await memory.graph.get_context(
            graph.uuid,
            query="Ada knows person",
            max_characters=20000,
            template_uuid=template.uuid,
            include_results=True,
        )

        assert result.results is not None
        assert len(result.results.edges) == 55

    async def test_template_renders_edges_entities_and_episodes(
        self, seeder: GraphSeeder
    ) -> None:
        """A template keeps literal text and renders each variable in rank order."""
        memory = seeder.memory
        graph = await seeder.graph("context-template")
        await seeder.nodes(
            graph,
            NodeInput(name="Ada", label="Person"),
            NodeInput(name="Contoso", label="Organization"),
        )
        await seeder.edge(
            graph,
            "Ada",
            "Contoso",
            "WORKS_AT",
            "Ada works at Contoso",
            valid_at=_VALID_AT,
            attributes={"role": "senior"},
        )
        template = await memory.context.create_template(
            name="Full",
            template="Facts\n%{edges limit=2 types=[WORKS_AT] include_attributes=true}"
            "\nPeople\n%{entities limit=2 types=[Person, Organization]}"
            "\nSources\n%{episodes limit=2}",
        )

        result = await memory.graph.get_context(
            graph.uuid,
            query="Ada",
            max_characters=2000,
            template_uuid=template.uuid,
            include_results=True,
        )

        assert "Facts" in result.context
        assert "role: senior" in result.context
        assert "People" in result.context
        assert "Sources" in result.context
        assert result.results is not None
        assert result.results.edges and result.results.nodes and result.results.episodes
        _artifact(
            "test_template_renders_edges_entities_and_episodes",
            {
                "context": result.context,
                "truncated": result.truncated,
                "episodes": [item.content for item in result.results.episodes],
            },
        )

    async def test_template_renders_user_summary(
        self,
        memory_factory: Callable[..., Any],
        settings: MemorySettings,
        search_embedder: RecordedEmbedder,
        summary_model: RecordedModel,
    ) -> None:
        """The user summary variable renders the text on the user entity."""
        offline = settings.model_copy(update={"reranker_model": None})
        memory = await memory_factory(
            embedder=search_embedder, small_llm=summary_model, settings=offline
        )
        user = await memory.user.create(user_id="context-user", first_name="Ada")
        node = await memory.user.get_node(user.uuid)
        await memory.user.set_summary_instructions(
            user.uuid,
            instructions=[
                Instruction(name="work_and_study", text="Record the occupation.")
            ],
        )
        write = await memory.graph.edge.add(
            user.uuid,
            source_node=EdgeNodeRef(uuid=node.uuid),
            target_node=EdgeNodeRef(name="Acme Corporation"),
            fact_name="WORKS_AT",
            fact="Ada works at Acme Corporation.",
            valid_at=_VALID_AT,
        )
        assert (
            await memory.task.wait(write.task.uuid, timeout=30)
        ).status == "succeeded"
        template = await memory.context.create_template(
            name="Profile", template="Profile\n%{user_summary}"
        )

        result = await memory.graph.get_context(
            user.uuid, query="Ada", max_characters=1000, template_uuid=template.uuid
        )

        assert result.context.startswith("Profile\n")
        assert len(result.context) > len("Profile\n")
        _artifact(
            "test_template_renders_user_summary",
            {"context": result.context},
        )

    async def test_rejects_time_filter_whose_zone_has_no_offset(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Reject a time filter whose tzinfo reports no UTC offset."""

        class _OffsetlessZone(tzinfo):
            def utcoffset(self, moment: datetime | None) -> None:
                return None

            def dst(self, moment: datetime | None) -> None:
                return None

            def tzname(self, moment: datetime | None) -> str:
                return "Offsetless"

        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="context-offsetless")
        with pytest.raises(InvalidRequestError) as raised:
            await memory.graph.get_context(
                graph.uuid,
                query="Ada",
                as_of=datetime(2026, 3, 1, tzinfo=_OffsetlessZone()),
            )
        assert raised.value.param == "as_of"

    async def test_as_of_and_known_at_pass_through(
        self, seeder: GraphSeeder, settings: MemorySettings
    ) -> None:
        """Valid-time and known-time arguments reach the edge search."""
        memory = seeder.memory
        graph = await seeder.graph("context-time")
        start = datetime(2026, 1, 1, tzinfo=UTC)
        end = datetime(2026, 6, 1, tzinfo=UTC)
        await seeder.edge(
            graph,
            "Ada",
            "Initech",
            "WORKS_AT",
            "Ada worked at Initech",
            valid_at=start,
            invalid_at=end,
        )
        await seeder.edge(
            graph,
            "Ada",
            "Globex",
            "WORKS_AT",
            "Ada works at Globex",
            valid_at=end,
        )
        past = await memory.graph.get_context(
            graph.uuid,
            query="Ada works at",
            as_of=datetime(2026, 3, 1, tzinfo=UTC),
            max_characters=2000,
            include_results=True,
        )
        assert "Ada worked at Initech" in past.context
        assert "Ada works at Globex" not in past.context

        known = await seeder.edge(
            graph, "Ada", "Contoso", "WORKS_AT", "Ada works at Contoso"
        )
        now = datetime.now(UTC)
        earlier, middle = now - timedelta(days=10), now - timedelta(days=5)
        await self._append_states(settings, graph.uuid, known.edge_uuid, earlier, now)
        historical = await memory.graph.get_context(
            graph.uuid,
            query="Ada works at Contoso",
            known_at=middle,
            max_characters=2000,
            include_results=True,
        )
        assert "Ada worked at Initech" in historical.context
        assert past.results is not None and historical.results is not None
        _artifact(
            "test_as_of_and_known_at_pass_through",
            {
                "as_of_edges": sorted(item.fact for item in past.results.edges),
                "known_at_edges": sorted(
                    item.fact for item in historical.results.edges
                ),
            },
        )

    @staticmethod
    async def _append_states(
        settings: MemorySettings,
        graph_uuid: str,
        fact_uuid: str,
        past: datetime,
        now: datetime,
    ) -> None:
        """Seed two recorded states of one fact through the memory store."""
        memory_store = ServiceBootstrap(settings).memory_store()

        def work(transaction: Any) -> None:
            rows = transaction.get_facts(graph_uuid, [fact_uuid])
            current: FactRecord = rows[0]
            transaction.append_fact_history(
                replace(current, fact="Ada worked at Initech"), past
            )
            transaction.append_fact_history(current, now)

        try:
            await memory_store.write(work)
        finally:
            await memory_store.close()

    @pytest.mark.parametrize(
        ("query", "max_characters", "param"),
        [
            ("", 2500, "query"),
            ("   ", 2500, "query"),
            ("Ada", 0, "max_characters"),
            ("Ada", 50001, "max_characters"),
        ],
    )
    async def test_rejects_blank_query_and_budget_out_of_range(
        self, memory: AsyncMemory, query: str, max_characters: int, param: str
    ) -> None:
        """Reject a blank query or a budget outside the documented range."""
        with pytest.raises(InvalidRequestError) as result:
            await memory.graph.get_context(
                str(uuid4()), query=query, max_characters=max_characters
            )
        assert result.value.param == param

    async def test_unknown_template_is_not_found(self, memory: AsyncMemory) -> None:
        """Report a template UUID from another tenant or no template as missing."""
        with pytest.raises(NotFoundError):
            await memory.graph.get_context(
                str(uuid4()), query="Ada", template_uuid=str(uuid4())
            )
