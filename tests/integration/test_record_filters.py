"""Zep filters on the node, edge and episode list reads."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from ontogr_mem.errors import UnsupportedFilterError
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.models.records import FactRecord
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.replay import RecordedEmbedder


class FixedEmbedder:
    """Provide stable vectors without a model request."""

    model_name = "list-filter-test"
    dimensions = 8

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one identical vector for each input text."""
        return [[1.0, *([0.0] * 7)] for _ in texts]


class TestListFilters:
    """Check that list reads apply the same filter names as search."""

    @pytest.mark.parametrize(
        ("method", "filters", "key"),
        [
            ("node.list", {"edge_types": ["WORKS_AT"]}, "edge_types"),
            ("edge.list", {"node_labels": ["Person"]}, "node_labels"),
            ("episode.list", {"edge_types": ["WORKS_AT"]}, "edge_types"),
        ],
    )
    async def test_unsupported_list_filters_are_rejected(
        self,
        memory_factory: Callable[..., Any],
        method: str,
        filters: dict[str, Any],
        key: str,
    ) -> None:
        """A rejected list filter fails instead of silently returning all rows."""
        memory = await memory_factory()
        graph = await memory.graph.create(graph_id="list-filter-scope")

        namespace, name = method.split(".")
        with pytest.raises(UnsupportedFilterError) as raised:
            await getattr(getattr(memory.graph, namespace), name)(
                graph.uuid, filters=filters
            )
        assert raised.value.param == key

    async def test_each_accepted_filter_narrows_its_list(
        self,
        memory_factory: Callable[..., Any],
        search_embedder: RecordedEmbedder,
    ) -> None:
        """Node, edge and episode lists each apply their own filter groups."""
        memory = await memory_factory(embedder=search_embedder)
        graph = await memory.graph.create(graph_id="list-filter-groups")
        task = await memory.graph.node.add(
            graph.uuid,
            nodes=[
                NodeInput(name="Ada", label="Person"),
                NodeInput(name="Grace", label="Person"),
                NodeInput(name="Contoso", label="Company"),
            ],
        )
        done = await memory.task.wait(task.uuid, timeout=15)
        assert done.status == "succeeded"
        assert done.result is not None
        ada, grace, contoso = done.result.node_uuids

        works = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(uuid=ada),
            target_node=EdgeNodeRef(uuid=contoso),
            fact_name="WORKS_AT",
            fact="Ada works at Contoso",
            attributes={"room": "101"},
            valid_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
        await memory.task.wait(works.task.uuid, timeout=15)
        knows = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(uuid=ada),
            target_node=EdgeNodeRef(uuid=grace),
            fact_name="KNOWS",
            fact="Ada knows Grace",
        )
        await memory.task.wait(knows.task.uuid, timeout=15)

        nodes = await memory.graph.node.list(
            graph.uuid, filters={"node_labels": ["Person"]}
        )
        assert {node.uuid for node in nodes.items} == {ada, grace}

        edges = await memory.graph.edge.list(
            graph.uuid, filters={"edge_types": ["WORKS_AT"]}
        )
        assert [edge.uuid for edge in edges.items] == [works.edge_uuid]

        by_property = await memory.graph.edge.list(
            graph.uuid,
            filters={
                "property_filters": [
                    {"property_name": "room", "operator": "eq", "value": "101"}
                ]
            },
        )
        assert [edge.uuid for edge in by_property.items] == [works.edge_uuid]

        by_endpoint = await memory.graph.edge.list(
            graph.uuid, filters={"connected_node_uuids": [grace]}
        )
        assert [edge.uuid for edge in by_endpoint.items] == [knows.edge_uuid]

        claim = await memory.graph.claim.get(graph.uuid, works.claim_uuids[0])
        episodes = await memory.graph.episode.list(
            graph.uuid, filters={"mentioned_node_uuids": [ada]}
        )
        assert claim.episode_uuid in {episode.uuid for episode in episodes.items}

    async def test_metadata_filters_narrow_the_three_lists(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Node, edge and episode lists apply metadata predicates in SQL."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="list-metadata-filters")
        first = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Ada"),
            target_node=EdgeNodeRef(name="Contoso"),
            fact_name="WORKS_AT",
            fact="Ada works at Contoso",
            metadata={"team": "alpha"},
        )
        second = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Grace"),
            target_node=EdgeNodeRef(name="Globex"),
            fact_name="WORKS_AT",
            fact="Grace works at Globex",
            metadata={"team": "beta"},
        )
        for result in (first, second):
            assert (await memory.task.wait(result.task.uuid, timeout=15)).status == (
                "succeeded"
            )
        filters = {
            "metadata_filters": {
                "filters": [
                    {"property_name": "team", "operator": "eq", "value": "alpha"}
                ]
            }
        }

        edges = await memory.graph.edge.list(graph.uuid, filters=filters)
        nodes = await memory.graph.node.list(graph.uuid, filters=filters)
        episodes = await memory.graph.episode.list(graph.uuid, filters=filters)

        assert [edge.uuid for edge in edges.items] == [first.edge_uuid]
        assert {node.name for node in nodes.items} == {"Ada", "Contoso"}
        assert len(episodes.items) == 1

    async def test_filtered_list_pages_correctly(
        self,
        memory_factory: Callable[..., Any],
        search_embedder: RecordedEmbedder,
    ) -> None:
        """Paging a filtered list keeps the filter on the next page."""
        memory = await memory_factory(embedder=search_embedder)
        graph = await memory.graph.create(graph_id="list-filter-pages")
        task = await memory.graph.node.add(
            graph.uuid,
            nodes=[
                NodeInput(name="Ada", label="Person"),
                NodeInput(name="Grace", label="Person"),
                NodeInput(name="Contoso", label="Company"),
            ],
        )
        await memory.task.wait(task.uuid, timeout=15)

        first = await memory.graph.node.list(
            graph.uuid, filters={"node_labels": ["Person"]}, page_size=1
        )
        assert len(first.items) == 1
        assert first.next_cursor is not None
        second = await memory.graph.node.list(
            graph.uuid,
            filters={"node_labels": ["Person"]},
            page_size=1,
            cursor=first.next_cursor,
        )
        assert len(second.items) == 1
        assert first.items[0].uuid != second.items[0].uuid

    async def test_list_and_search_agree_on_a_filter(
        self,
        memory_factory: Callable[..., Any],
        search_embedder: RecordedEmbedder,
    ) -> None:
        """The same filter narrows a list and a search to the same nodes."""
        memory = await memory_factory(embedder=search_embedder)
        graph = await memory.graph.create(graph_id="list-search-agreement")
        task = await memory.graph.node.add(
            graph.uuid,
            nodes=[
                NodeInput(name="Ada", label="Person"),
                NodeInput(name="Contoso", label="Company"),
            ],
        )
        await memory.task.wait(task.uuid, timeout=15)

        listed = await memory.graph.node.list(
            graph.uuid, filters={"node_labels": ["Person"]}
        )
        found = await memory.graph.search_nodes(
            graph.uuid, query="Ada", filters={"node_labels": ["Person"]}
        )
        assert {node.uuid for node in listed.items} == {
            node.uuid for node in found.items
        }

    async def test_known_at_list_filter_uses_historical_state(
        self,
        memory_factory: Callable[..., Any],
        search_embedder: RecordedEmbedder,
        settings: MemorySettings,
    ) -> None:
        """Edge filters apply to the historical state selected by known_at."""
        memory = await memory_factory(embedder=search_embedder)
        graph = await memory.graph.create(graph_id="list-filter-known-at")
        result = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Ada"),
            target_node=EdgeNodeRef(name="Contoso"),
            fact_name="WORKS_AT",
            fact="Ada works at Contoso",
        )
        await memory.task.wait(result.task.uuid, timeout=15)
        now = datetime.now(UTC)
        past = now - timedelta(days=10)
        middle = now - timedelta(days=5)
        memory_store = ServiceBootstrap(settings).memory_store()

        def work(transaction: Any) -> None:
            rows = transaction.get_facts(graph.uuid, [result.edge_uuid])
            current: FactRecord = rows[0]
            transaction.append_fact_history(
                replace(current, predicate="OLD_PREDICATE"), past
            )
            transaction.append_fact_history(current, now)

        try:
            await memory_store.write(work)
        finally:
            await memory_store.close()

        current_page = await memory.graph.edge.list(
            graph.uuid, filters={"edge_types": ["OLD_PREDICATE"]}
        )
        assert current_page.items == []

        historical = await memory.graph.edge.list(
            graph.uuid,
            known_at=middle,
            filters={"edge_types": ["OLD_PREDICATE"]},
        )
        assert [edge.uuid for edge in historical.items] == [result.edge_uuid]
        assert historical.items[0].name == "OLD_PREDICATE"
