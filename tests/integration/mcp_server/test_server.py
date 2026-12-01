"""Integration tests for the MCP tools over AsyncMemory on a real graph store."""

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastmcp import Client
from fastmcp.client.client import CallToolResult
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem import AsyncMemory
from ontogr_mem.evaluation.scripted import FixedEmbedder
from ontogr_mem.mcp_server.server import GraphScope, build_server
from ontogr_mem.mcp_server.settings import McpSettings


SOURCE = "Ada Lovelace works at Initech."
FACT = {
    "subject": {"name": "Ada Lovelace", "type": "person"},
    "predicate": "WORKS_AT",
    "object": {"name": "Initech", "type": "organization"},
    "fact": "Ada Lovelace works at Initech.",
    "quote": "Ada Lovelace works at Initech.",
}
TERMINAL_STATUSES = {"succeeded", "partial", "failed"}


@asynccontextmanager
async def mcp_client(
    memory: AsyncMemory, graph_uuid: str, *, text_writes: bool = False
) -> AsyncGenerator[Client]:
    """Open an in-process MCP client whose tools read and write one graph."""

    async def scope_for_request(tenant: str | None) -> GraphScope:
        return GraphScope(memory=memory, graph_uuid=graph_uuid)

    settings = McpSettings(_env_file=None, api_key=None, skills_extension=False)
    server = build_server(scope_for_request, settings=settings, text_writes=text_writes)
    async with Client(server) as client:
        yield client


def structured(result: CallToolResult) -> dict[str, Any]:
    """Return the structured content of a successful tool call."""
    assert result.structured_content is not None
    return result.structured_content


async def wait_for_task(client: Client, task_id: str) -> dict[str, Any]:
    """Poll get_job until the task is final and return the task."""
    for _ in range(300):
        task = structured(await client.call_tool("get_job", {"task_id": task_id}))
        if task["status"] in TERMINAL_STATUSES:
            return task
        await asyncio.sleep(0.1)
    raise AssertionError("task did not finish within 30 seconds")


def empty_reply_model(
    calls: list[list[ModelMessage]] | None = None,
) -> FunctionModel:
    """Build a model that answers every extraction call with empty lists.

    Args:
        calls: When given, each request's messages are appended to it.
    """

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if calls is not None:
            calls.append(messages)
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


class TestMcpServer:
    """The MCP tools write, read and close facts on a real graph store."""

    async def test_write_facts_then_search_and_read_entity(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A host fact is extracted, found by search and readable as an entity."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="mcp-write-facts")

        async with mcp_client(memory, graph.uuid) as client:
            written = structured(
                await client.call_tool(
                    "write_facts", {"source_text": SOURCE, "facts": [FACT]}
                )
            )
            task = await wait_for_task(client, written["task"]["uuid"])
            found = structured(
                await client.call_tool("search_memory", {"query": "Initech"})
            )
            entity = structured(
                await client.call_tool("get_entity", {"name": "Ada Lovelace"})
            )

        assert task["status"] == "succeeded", task["error"]
        assert "Initech" in found["context"]
        assert entity["entity"]["name"] == "Ada Lovelace"

    async def test_write_facts_never_calls_the_extraction_model(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Host facts are stored without a request to the extraction model.

        Entity summaries still run on the small model, so only the main model must
        stay unused.
        """
        extraction_calls: list[list[ModelMessage]] = []
        memory = await memory_factory(
            llm=empty_reply_model(extraction_calls),
            small_llm=empty_reply_model(),
            embedder=FixedEmbedder(),
        )
        graph = await memory.graph.create(graph_id="mcp-write-facts-no-extraction")

        async with mcp_client(memory, graph.uuid, text_writes=True) as client:
            written = structured(
                await client.call_tool(
                    "write_facts", {"source_text": SOURCE, "facts": [FACT]}
                )
            )
            task = await wait_for_task(client, written["task"]["uuid"])

        assert task["status"] == "succeeded", task["error"]
        assert extraction_calls == []

    async def test_write_facts_with_no_facts_keeps_the_source_episode(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A write without facts still stores its source text as an episode."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="mcp-write-no-facts")

        async with mcp_client(memory, graph.uuid) as client:
            written = structured(
                await client.call_tool(
                    "write_facts", {"source_text": SOURCE, "facts": []}
                )
            )
            task = await wait_for_task(client, written["task"]["uuid"])

        episode = await memory.graph.episode.get(graph.uuid, written["episode"]["uuid"])
        assert task["status"] == "succeeded", task["error"]
        assert episode.content == SOURCE

    async def test_write_facts_with_a_quote_missing_from_the_source_is_refused(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """One fact whose quote is not in the source rejects the whole write."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="mcp-write-bad-quote")
        invented = {**FACT, "quote": "Ada founded Initech."}

        async with mcp_client(memory, graph.uuid) as client:
            result = await client.call_tool(
                "write_facts",
                {"source_text": SOURCE, "facts": [FACT, invented]},
                raise_on_error=False,
            )
            episodes = await memory.graph.episode.list(graph.uuid)

        assert result.is_error
        assert json.loads(result.content[0].text)["code"] == "invalid_request"
        assert episodes.items == []

    async def test_add_memory_is_refused_without_a_language_model(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """add_memory stores nothing when text writes are not enabled."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="mcp-add-memory-refused")

        async with mcp_client(memory, graph.uuid) as client:
            result = await client.call_tool(
                "add_memory", {"content": SOURCE}, raise_on_error=False
            )
            episodes = await memory.graph.episode.list(graph.uuid)

        assert result.is_error
        assert episodes.items == []

    async def test_forget_memory_closes_the_fact(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Forgetting an edge by its id removes it from current search results."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="mcp-forget")

        async with mcp_client(memory, graph.uuid) as client:
            written = structured(
                await client.call_tool(
                    "write_facts", {"source_text": SOURCE, "facts": [FACT]}
                )
            )
            await wait_for_task(client, written["task"]["uuid"])
            edges = await memory.graph.edge.list(graph.uuid)
            edge_uuid = edges.items[0].uuid

            forgotten = structured(
                await client.call_tool(
                    "forget_memory",
                    {"edge_uuid": edge_uuid, "reason": "Left Initech."},
                )
            )
            task = await wait_for_task(client, forgotten["uuid"])
            after = structured(
                await client.call_tool("search_memory", {"query": "Initech"})
            )

        assert task["status"] == "succeeded", task["error"]
        assert edge_uuid not in [edge["uuid"] for edge in after["results"]["edges"]]

    async def test_unknown_entity_is_a_coded_tool_error(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """get_entity reports a missing name as a not_found error."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="mcp-unknown-entity")

        async with mcp_client(memory, graph.uuid) as client:
            result = await client.call_tool(
                "get_entity", {"name": "Nobody"}, raise_on_error=False
            )

        assert result.is_error
        assert json.loads(result.content[0].text)["code"] == "not_found"
