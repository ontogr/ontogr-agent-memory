"""End-to-end check of add_memory on a fresh graph with a language model configured."""

from collections.abc import Callable
from typing import Any

from ontogr_mem.evaluation.scripted import FixedEmbedder
from tests.integration.mcp_server.test_server import (
    SOURCE,
    empty_reply_model,
    mcp_client,
    structured,
    wait_for_task,
)


UNPLACED_SOURCE = "Ana mentors Ben."
UNPLACED_FACT = {
    "subject": {"name": "Ana", "type": "person"},
    "predicate": "MENTORS",
    "object": {"name": "Ben", "type": "person"},
    "fact": "Ana mentors Ben.",
    "quote": "Ana mentors Ben.",
}


class TestDefaultTenantMcpWrites:
    """MCP text writes store an episode and extract it in the background."""

    async def test_write_facts_keeps_a_relation_outside_the_ontology(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A relation the ontology does not list is stored and found by search."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="mcp-unplaced-relation")

        async with mcp_client(memory, graph.uuid) as client:
            written = structured(
                await client.call_tool(
                    "write_facts",
                    {"source_text": UNPLACED_SOURCE, "facts": [UNPLACED_FACT]},
                )
            )
            task = await wait_for_task(client, written["task"]["uuid"])
            found = structured(await client.call_tool("search_facts", {"query": "Ana"}))

        assert task["status"] == "succeeded", task["error"]
        assert [item["name"] for item in found["items"]] == ["MENTORS"]

    async def test_add_memory_stores_an_episode_that_extraction_completes(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """add_memory returns an episode and a task that finishes as succeeded."""
        memory = await memory_factory(
            llm=empty_reply_model(),
            small_llm=empty_reply_model(),
            embedder=FixedEmbedder(),
        )
        graph = await memory.graph.create(graph_id="mcp-add-memory")

        async with mcp_client(memory, graph.uuid, text_writes=True) as client:
            added = structured(
                await client.call_tool("add_memory", {"content": SOURCE})
            )
            task = await wait_for_task(client, added["task"]["uuid"])

        episode = await memory.graph.episode.get(graph.uuid, added["episode"]["uuid"])
        assert task["status"] == "succeeded", task["error"]
        assert episode.processed is True
