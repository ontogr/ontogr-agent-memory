"""Report episodes extracted under an ontology that has since changed.

Extraction runs against stub models: the language model returns an empty
extraction and the embedder returns a fixed vector, so no recorded responses
are involved.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.evaluation.scripted import FixedEmbedder
from ontogr_mem.models.ontology import EntityType
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import recording_path


_REFERENCE_TIME = datetime(2025, 1, 15, 12, tzinfo=UTC)


def _empty_extraction_model() -> FunctionModel:
    """Return a model that extracts nothing from any episode."""

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        args = {"entities": [], "claims": []}
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=args)]
        )

    return FunctionModel(respond)


def _passive_model() -> FunctionModel:
    """Return empty verdicts for judgment, dedupe and summary model calls."""

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        properties = info.output_tools[0].parameters_json_schema.get("properties", {})
        if "duplicate_candidate_id" in properties:
            args: dict[str, Any] = {"duplicate_candidate_id": -1}
        elif "conflicts" in properties:
            args = {"conflicts": []}
        elif "summaries" in properties:
            args = {"summaries": []}
        else:
            args = {}
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=args)]
        )

    return FunctionModel(respond)


async def _extract(memory: Any, graph_uuid: str, content: str) -> str:
    """Add an episode, wait for its extraction to succeed, and return its UUID."""
    result = await memory.graph.episode.add(
        graph_uuid, data=content, reference_time=_REFERENCE_TIME
    )
    done = await memory.task.wait(result.task.uuid, timeout=30)
    assert done.status == "succeeded"
    return result.episode.uuid


async def _stale_contents(memory: Any, graph_uuid: str) -> list[str]:
    """Return the content of every stale episode of a graph."""
    page = await memory.graph.episode.list_stale(graph_uuid)
    return sorted(episode.content for episode in page.items)


class TestStaleEpisodes:
    """Verify that episodes extracted under an older ontology are listed."""

    async def test_refresh_flow_reports_then_clears(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Changing the ontology lists the episode until it is re-added and deleted."""
        memory = await memory_factory(
            embedder=FixedEmbedder(),
            llm=_empty_extraction_model(),
            small_llm=_passive_model(),
        )
        graph = await memory.graph.create(graph_id="stale-refresh")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[EntityType(name="Customer")],
            edge_types=[],
        )
        content = "Northwind renewed its contract."
        old_uuid = await _extract(memory, graph.uuid, content)
        before = await _stale_contents(memory, graph.uuid)

        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[EntityType(name="Supplier")],
            edge_types=[],
        )
        after_change = await _stale_contents(memory, graph.uuid)

        await _extract(memory, graph.uuid, content)
        deleted = await memory.graph.episode.delete(graph.uuid, old_uuid)
        assert (await memory.task.wait(deleted.uuid, timeout=30)).status == "succeeded"
        after_refresh = await _stale_contents(memory, graph.uuid)

        assert before == []
        assert after_change == [content]
        assert after_refresh == []
        assert_artifact(
            recording_path(
                "test_stale_episodes",
                "test_refresh_flow_reports_then_clears",
                kind="artifacts",
            ),
            {
                "before_change": before,
                "after_change": after_change,
                "after_refresh": after_refresh,
            },
        )

    async def test_pages_stale_episodes_with_cursor(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Stale episodes are returned across pages until the cursor is exhausted."""
        memory = await memory_factory(
            embedder=FixedEmbedder(),
            llm=_empty_extraction_model(),
            small_llm=_passive_model(),
        )
        graph = await memory.graph.create(graph_id="stale-pages")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[EntityType(name="Customer")],
            edge_types=[],
        )
        contents = ["Ada joined the team.", "Grace joined the team."]
        for content in contents:
            await _extract(memory, graph.uuid, content)
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[EntityType(name="Supplier")],
            edge_types=[],
        )

        first = await memory.graph.episode.list_stale(graph.uuid, page_size=1)
        second = await memory.graph.episode.list_stale(
            graph.uuid, page_size=1, cursor=first.next_cursor
        )

        assert len(first.items) == 1
        assert len(second.items) == 1
        assert second.next_cursor is None
        assert sorted(item.content for item in [*first.items, *second.items]) == (
            sorted(contents)
        )
        assert_artifact(
            recording_path(
                "test_stale_episodes",
                "test_pages_stale_episodes_with_cursor",
                kind="artifacts",
            ),
            {
                "page_sizes": [len(first.items), len(second.items)],
                "stale": sorted(contents),
            },
        )

    async def test_tenant_default_change_marks_inheriting_graph_episodes(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Replacing the tenant default makes episodes of inheriting graphs stale."""
        memory = await memory_factory(
            embedder=FixedEmbedder(),
            llm=_empty_extraction_model(),
            small_llm=_passive_model(),
        )
        graph = await memory.graph.create(graph_id="stale-default")
        await memory.ontology.set_default(
            entity_types=[EntityType(name="Customer")], edge_types=[]
        )
        under_first = "Northwind renewed under the first default."
        await _extract(memory, graph.uuid, under_first)
        before = await _stale_contents(memory, graph.uuid)

        await memory.ontology.set_default(
            entity_types=[EntityType(name="Supplier")], edge_types=[]
        )
        after_change = await _stale_contents(memory, graph.uuid)

        under_second = "Northwind renewed under the second default."
        await _extract(memory, graph.uuid, under_second)
        after_extraction = await _stale_contents(memory, graph.uuid)

        assert before == []
        assert after_change == [under_first]
        assert after_extraction == [under_first]
        assert_artifact(
            recording_path(
                "test_stale_episodes",
                "test_tenant_default_change_marks_inheriting_graph_episodes",
                kind="artifacts",
            ),
            {
                "before_change": before,
                "after_change": after_change,
                "after_extraction": after_extraction,
            },
        )

    async def test_override_switches_do_not_match_by_number(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Episodes under a default and an override never match each other."""
        memory = await memory_factory(
            embedder=FixedEmbedder(),
            llm=_empty_extraction_model(),
            small_llm=_passive_model(),
        )
        graph = await memory.graph.create(graph_id="stale-switch")
        await memory.ontology.set_default(
            entity_types=[EntityType(name="Customer")], edge_types=[]
        )
        under_default = "Northwind renewed under the default."
        await _extract(memory, graph.uuid, under_default)

        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[EntityType(name="Supplier")],
            edge_types=[],
        )
        under_override = "Northwind renewed under the override."
        await _extract(memory, graph.uuid, under_override)
        after_override = await _stale_contents(memory, graph.uuid)

        await memory.graph.set_ontology(graph.uuid, entity_types=[], edge_types=[])
        after_clear = await _stale_contents(memory, graph.uuid)

        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[EntityType(name="Location")],
            edge_types=[],
        )
        after_reset = await _stale_contents(memory, graph.uuid)

        assert after_override == [under_default]
        assert after_clear == [under_override]
        assert after_reset == sorted([under_default, under_override])
        assert_artifact(
            recording_path(
                "test_stale_episodes",
                "test_override_switches_do_not_match_by_number",
                kind="artifacts",
            ),
            {
                "after_override": after_override,
                "after_clear": after_clear,
                "after_reset": after_reset,
            },
        )

    async def test_episode_without_extraction_is_not_stale(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A pending episode that has no extraction never appears as stale."""
        memory = await memory_factory(
            embedder=FixedEmbedder(),
            llm=_empty_extraction_model(),
            small_llm=_passive_model(),
            run_worker=False,
        )
        graph = await memory.graph.create(graph_id="stale-pending")
        await memory.graph.episode.add(
            graph.uuid, data="Pending content.", reference_time=_REFERENCE_TIME
        )
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[EntityType(name="Supplier")],
            edge_types=[],
        )

        stale = await _stale_contents(memory, graph.uuid)

        assert stale == []
        assert_artifact(
            recording_path(
                "test_stale_episodes",
                "test_episode_without_extraction_is_not_stale",
                kind="artifacts",
            ),
            {"stale": stale},
        )

    @pytest.mark.parametrize("page_size", [0, 101])
    async def test_rejects_page_size_outside_list_limits(
        self, memory_factory: Callable[..., Any], page_size: int
    ) -> None:
        """Stale listing applies the same page size limits as episode listing."""
        memory = await memory_factory(
            embedder=FixedEmbedder(),
            llm=_empty_extraction_model(),
            small_llm=_passive_model(),
            run_worker=False,
        )
        graph = await memory.graph.create(graph_id="stale-page-size")

        with pytest.raises(InvalidRequestError):
            await memory.graph.episode.list_stale(graph.uuid, page_size=page_size)
