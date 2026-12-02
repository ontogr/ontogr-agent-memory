"""Exercise the relation and entity-type filters and the entity listing."""

from collections.abc import Callable
from typing import Any

from ontogr_mem.evaluation.scripted import FixedEmbedder
from tests.integration.mcp_server.test_server import (
    mcp_client,
    structured,
    wait_for_task,
)


SOURCE = "Ada Lovelace works at Initech. Ada Lovelace lives in Lisbon."
FACTS = [
    {
        "subject": {"name": "Ada Lovelace", "type": "person"},
        "predicate": "WORKS_AT",
        "object": {"name": "Initech", "type": "organization"},
        "fact": "Ada Lovelace works at Initech.",
        "quote": "Ada Lovelace works at Initech.",
    },
    {
        "subject": {"name": "Ada Lovelace", "type": "person"},
        "predicate": "LIVES_IN",
        "object": {"name": "Lisbon", "type": "place"},
        "fact": "Ada Lovelace lives in Lisbon.",
        "quote": "Ada Lovelace lives in Lisbon.",
    },
]


class TestEntityAndFactFilters:
    """Relation filters on fact search and entity-type filters on entity listing."""

    async def test_search_facts_includes_and_excludes_relation_types(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Only the requested relation types come back, in either direction."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="mcp-fact-filters")

        async with mcp_client(memory, graph.uuid) as client:
            written = structured(
                await client.call_tool(
                    "write_facts", {"source_text": SOURCE, "facts": FACTS}
                )
            )
            await wait_for_task(client, written["task"]["uuid"])
            included = structured(
                await client.call_tool(
                    "search_facts",
                    {"query": "Ada Lovelace", "edge_types": ["LIVES_IN"]},
                )
            )
            excluded = structured(
                await client.call_tool(
                    "search_facts",
                    {"query": "Ada Lovelace", "exclude_edge_types": ["LIVES_IN"]},
                )
            )

        assert [item["name"] for item in included["items"]] == ["LIVES_IN"]
        assert [item["name"] for item in excluded["items"]] == ["WORKS_AT"]

    async def test_search_claims_filters_by_modality(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A modality list returns only claims written with that modality."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="mcp-claim-modality")
        planned_fact = {**FACTS[0], "modality": "planned"}

        async with mcp_client(memory, graph.uuid) as client:
            written = structured(
                await client.call_tool(
                    "write_facts",
                    {"source_text": SOURCE, "facts": [planned_fact]},
                )
            )
            await wait_for_task(client, written["task"]["uuid"])
            planned = structured(
                await client.call_tool(
                    "search_claims",
                    {"query": "Ada Lovelace", "modalities": ["planned"]},
                )
            )
            asserted = structured(
                await client.call_tool(
                    "search_claims",
                    {"query": "Ada Lovelace", "modalities": ["asserted"]},
                )
            )

        assert [item["modality"] for item in planned["items"]] == ["planned"]
        assert asserted["items"] == []

    async def test_list_entities_filters_by_entity_type_and_orders_by_name(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """entity_type keeps one type, and the full list is in name order."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="mcp-list-entities")

        async with mcp_client(memory, graph.uuid) as client:
            written = structured(
                await client.call_tool(
                    "write_facts", {"source_text": SOURCE, "facts": FACTS}
                )
            )
            await wait_for_task(client, written["task"]["uuid"])
            everything = structured(await client.call_tool("list_entities", {}))
            places = structured(
                await client.call_tool("list_entities", {"entity_type": "place"})
            )
            ontology = structured(await client.call_tool("get_ontology", {}))

        assert [item["name"] for item in everything["items"]] == [
            "Ada Lovelace",
            "Initech",
            "Lisbon",
        ]
        assert [item["name"] for item in places["items"]] == ["Lisbon"]
        assert {"entity_types", "edge_types"} <= set(ontology)
