"""The MCP server builder, exercised through an in-process client and a fake memory."""

import json

import pytest
from fastmcp import Client, FastMCP
from pydantic import ValidationError

from ontogr_mem.access.principal import Grant
from ontogr_mem.mcp_server.server import build_server
from ontogr_mem.mcp_server.settings import ALL_TOOLS, McpSettings
from ontogr_mem.models.context import GraphContext
from tests.support.mcp_memory import (
    EPISODE_UUID,
    TASK_UUID,
    FakeMemory,
    scope_for,
    task_record,
)


NO_ADD_TOOLS = [
    "search_memory",
    "search_facts",
    "search_claims",
    "get_entity",
    "list_entities",
    "get_ontology",
    "stale_episodes",
    "get_job",
    "write_facts",
    "forget_memory",
    "get_skill",
]

FORBIDDEN_PROPERTIES = {"self", "principal", "tenant", "graph_uuid", "grants"}


def _server(
    memory: FakeMemory,
    *,
    text_writes: bool = False,
    tools: tuple[str, ...] = ALL_TOOLS,
    skills_extension: bool = False,
) -> FastMCP:
    """Build a server over the fake memory."""
    settings = McpSettings(
        _env_file=None,
        tools=tools,
        api_key=None,
        skills_extension=skills_extension,
    )

    async def scope_for_request(tenant):
        return scope_for(memory)

    return build_server(scope_for_request, settings=settings, text_writes=text_writes)


async def _list_tools(server: FastMCP) -> dict[str, dict]:
    """Return the listed tools by name, with their input schemas."""
    async with Client(server) as client:
        return {tool.name: tool.inputSchema for tool in await client.list_tools()}


TOOL_CALLS = [
    ("search_memory", {"query": "Ana"}, Grant.READ),
    ("search_facts", {"query": "Ana"}, Grant.READ),
    ("search_claims", {"query": "Ana"}, Grant.READ),
    ("get_entity", {"name": "Ana"}, Grant.READ),
    ("list_entities", {}, Grant.READ),
    ("get_ontology", {}, Grant.READ),
    ("stale_episodes", {}, Grant.READ),
    ("get_job", {"task_id": TASK_UUID}, Grant.READ),
    ("add_memory", {"content": "Ana works at Acme."}, Grant.WRITE),
    ("write_facts", {"source_text": "Ana works at Acme.", "facts": []}, Grant.WRITE),
    ("forget_memory", {"edge_uuid": "edge-1"}, Grant.FORGET),
]

GRANTS_LACKING = {
    Grant.READ: "write,forget",
    Grant.WRITE: "read,forget",
    Grant.FORGET: "read,write",
}


def _opened_server(memory: FakeMemory, opened: list[str | None]) -> FastMCP:
    """Build a server that records each tenant scope it opens over the fake memory."""
    settings = McpSettings(_env_file=None, api_key=None, skills_extension=False)

    async def scope_for_request(tenant):
        opened.append(tenant)
        return scope_for(memory)

    return build_server(scope_for_request, settings=settings, text_writes=True)


async def _call_recorded(name: str, arguments: dict) -> tuple[object, list[str | None]]:
    """Call a tool on a server built from the current grants setting."""
    opened: list[str | None] = []
    server = _opened_server(FakeMemory(), opened)
    async with Client(server) as client:
        result = await client.call_tool(name, arguments, raise_on_error=False)
    return result, opened


class TestBuildServer:
    """Tool registration, tool schemas and calls through the built server."""

    @pytest.mark.parametrize(
        ("text_writes", "expected"),
        [
            pytest.param(False, NO_ADD_TOOLS, id="no-language-model"),
            pytest.param(
                True, [*NO_ADD_TOOLS, "add_memory"], id="language-model-configured"
            ),
        ],
    )
    async def test_add_memory_is_listed_only_with_a_language_model(
        self, text_writes, expected
    ):
        """add_memory is listed only when text writes are enabled."""
        server = _server(FakeMemory(), text_writes=text_writes)

        names = sorted(await _list_tools(server))

        assert names == sorted(expected)

    async def test_settings_choose_the_listed_tools(self):
        """Only the tools named in the settings are listed."""
        server = _server(FakeMemory(), tools=("search_memory", "get_job"))

        names = sorted(await _list_tools(server))

        assert names == ["get_job", "search_memory"]

    async def test_empty_tools_setting_registers_no_tools(self):
        """An empty tool list leaves the server without memory tools."""
        server = _server(FakeMemory(), tools=())

        names = sorted(await _list_tools(server))

        assert names == []

    @pytest.mark.parametrize("skills_extension", [False, True])
    async def test_no_tool_schema_exposes_caller_identity_or_graph_fields(
        self, skills_extension
    ):
        """Callers never pass a tenant, a principal or a graph id."""
        server = _server(
            FakeMemory(), text_writes=True, skills_extension=skills_extension
        )

        schemas = await _list_tools(server)

        assert set(schemas) >= {*NO_ADD_TOOLS, "add_memory"}
        for name, schema in schemas.items():
            properties = set(schema.get("properties", {}))
            assert not properties & FORBIDDEN_PROPERTIES, name

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            (
                "search_memory",
                {"query", "max_characters", "as_of", "known_at"},
            ),
            (
                "search_facts",
                {
                    "query",
                    "edge_types",
                    "exclude_edge_types",
                    "as_of",
                    "known_at",
                    "limit",
                    "cursor",
                },
            ),
            ("search_claims", {"query", "modalities", "limit"}),
            ("get_entity", {"name"}),
            ("list_entities", {"cursor", "limit", "entity_type"}),
            ("get_ontology", set()),
            ("stale_episodes", {"cursor", "limit"}),
            ("get_job", {"task_id"}),
            (
                "add_memory",
                {
                    "content",
                    "source_description",
                    "reference_time",
                    "idempotency_key",
                    "wait_seconds",
                },
            ),
            (
                "write_facts",
                {"source_text", "facts", "idempotency_key", "wait_seconds"},
            ),
            (
                "forget_memory",
                {
                    "edge_uuid",
                    "reason",
                    "invalid_at",
                    "idempotency_key",
                    "wait_seconds",
                },
            ),
            ("get_skill", {"name"}),
        ],
    )
    async def test_tool_schema_lists_exactly_the_client_arguments(self, name, expected):
        """Each tool exposes the arguments of its client method and nothing more."""
        server = _server(FakeMemory(), text_writes=True)

        schemas = await _list_tools(server)

        assert set(schemas[name].get("properties", {})) == expected

    async def test_add_memory_requires_only_the_content(self):
        """add_memory needs the content and no other argument."""
        server = _server(FakeMemory(), text_writes=True)

        schemas = await _list_tools(server)

        assert schemas["add_memory"]["required"] == ["content"]

    async def test_add_memory_call_is_refused_without_a_language_model(self):
        """A call to add_memory fails and writes nothing when text writes are off."""
        memory = FakeMemory()
        server = _server(memory)

        async with Client(server) as client:
            result = await client.call_tool(
                "add_memory", {"content": "Ana works at Acme."}, raise_on_error=False
            )

        assert result.is_error
        assert memory.writes == []

    async def test_search_memory_returns_the_graph_context(self):
        """search_memory returns the context block that the graph rendered."""
        memory = FakeMemory()
        memory.context = GraphContext(context="Ana works at Acme.", truncated=False)
        server = _server(memory)

        async with Client(server) as client:
            result = await client.call_tool("search_memory", {"query": "Ana"})

        assert result.structured_content["context"] == "Ana works at Acme."

    async def test_write_facts_stores_the_facts_as_an_episode(self):
        """write_facts passes the source text and the facts to the episode write."""
        memory = FakeMemory()
        server = _server(memory, text_writes=True)
        fact = {
            "subject": {"name": "Ana", "type": "Person"},
            "predicate": "works_at",
            "object": {"name": "Acme", "type": "Organization"},
            "fact": "Ana works at Acme.",
            "quote": "Ana works at Acme.",
        }

        async with Client(server) as client:
            await client.call_tool(
                "write_facts",
                {"source_text": "Ana works at Acme.", "facts": [fact]},
            )

        (write,) = memory.writes
        assert write["data"] == "Ana works at Acme."
        assert [item.predicate for item in write["facts"]] == ["works_at"]

    async def test_write_facts_returns_the_episode_and_its_task(self):
        """write_facts returns the stored episode and the task that extracts it."""
        memory = FakeMemory()
        server = _server(memory, text_writes=True)

        async with Client(server) as client:
            result = await client.call_tool(
                "write_facts", {"source_text": "Ana works at Acme.", "facts": []}
            )

        assert result.structured_content["episode"]["uuid"] == EPISODE_UUID
        assert result.structured_content["task"]["uuid"] == TASK_UUID

    async def test_get_job_returns_the_task_status(self):
        """get_job reads the task with the id the caller passes."""
        memory = FakeMemory()
        memory.task_result = task_record()
        server = _server(memory)

        async with Client(server) as client:
            result = await client.call_tool("get_job", {"task_id": TASK_UUID})

        assert result.structured_content["uuid"] == TASK_UUID
        assert result.structured_content["status"] == "pending"

    @pytest.mark.parametrize(
        ("variable", "tool", "arguments"),
        [
            pytest.param(
                "MEMORY_ACCESS_READS_PER_MINUTE",
                "get_ontology",
                {},
                id="read-tool-uses-read-bucket",
            ),
            pytest.param(
                "MEMORY_ACCESS_WRITES_PER_MINUTE",
                "forget_memory",
                {"edge_uuid": "edge-1"},
                id="forget-tool-uses-write-bucket",
            ),
        ],
    )
    async def test_refuses_a_call_once_the_caller_bucket_is_empty(
        self, monkeypatch, variable, tool, arguments
    ):
        """The second call in a one-token minute is refused with rate_limited."""
        monkeypatch.setenv(variable, "1")
        server = _server(FakeMemory())

        async with Client(server) as client:
            await client.call_tool(tool, arguments)
            refused = await client.call_tool(tool, arguments, raise_on_error=False)

        assert refused.is_error
        assert json.loads(refused.content[0].text)["code"] == "rate_limited"

    async def test_instructions_point_clients_at_both_skills(self):
        """The server instructions name the two skills a client should read."""
        server = _server(FakeMemory())

        instructions = server.instructions or ""

        assert "get_skill('memory-write')" in instructions
        assert "get_skill('memory-recall')" in instructions


class TestToolGrants:
    """The MEMORY_GRANTS setting gates every tool before its tenant scope opens."""

    @pytest.fixture(autouse=True)
    def clean_grants(self, monkeypatch):
        """Start each test from the default grants setting."""
        monkeypatch.delenv("MEMORY_GRANTS", raising=False)

    @pytest.mark.parametrize(
        ("name", "arguments", "grant"),
        TOOL_CALLS,
        ids=[name for name, _, _ in TOOL_CALLS],
    )
    async def test_default_grants_open_the_tenant_for_every_tool(
        self, name, arguments, grant
    ):
        """Without MEMORY_GRANTS, read, write and forget are held and tools run."""
        _, opened = await _call_recorded(name, arguments)

        assert opened == [None]

    @pytest.mark.parametrize(
        ("name", "arguments", "grant"),
        TOOL_CALLS,
        ids=[name for name, _, _ in TOOL_CALLS],
    )
    async def test_refuses_a_tool_without_its_grant(
        self, monkeypatch, name, arguments, grant
    ):
        """A missing grant gives the not_found refusal and opens no tenant."""
        monkeypatch.setenv("MEMORY_GRANTS", GRANTS_LACKING[grant])

        result, opened = await _call_recorded(name, arguments)

        assert result.is_error
        assert json.loads(result.content[0].text) == {
            "code": "not_found",
            "message": "tenant or object not found",
            "param": None,
        }
        assert opened == []

    @pytest.mark.parametrize(
        ("name", "arguments", "grant"),
        TOOL_CALLS,
        ids=[name for name, _, _ in TOOL_CALLS],
    )
    async def test_admin_grant_implies_every_tool(
        self, monkeypatch, name, arguments, grant
    ):
        """The admin grant opens every tool, as it implies every other grant."""
        monkeypatch.setenv("MEMORY_GRANTS", "admin")

        _, opened = await _call_recorded(name, arguments)

        assert opened == [None]

    @pytest.mark.parametrize(
        ("name", "arguments", "grant"),
        [call for call in TOOL_CALLS if call[2] is not Grant.READ],
        ids=[name for name, _, grant in TOOL_CALLS if grant is not Grant.READ],
    )
    async def test_read_only_server_refuses_every_write_tool(
        self, monkeypatch, name, arguments, grant
    ):
        """A server with only the read grant refuses tools that write or forget."""
        monkeypatch.setenv("MEMORY_GRANTS", "read")

        result, opened = await _call_recorded(name, arguments)

        assert result.is_error
        assert opened == []

    @pytest.mark.parametrize(
        ("name", "arguments", "grant"),
        [call for call in TOOL_CALLS if call[2] is Grant.READ],
        ids=[name for name, _, grant in TOOL_CALLS if grant is Grant.READ],
    )
    async def test_read_only_server_serves_every_read_tool(
        self, monkeypatch, name, arguments, grant
    ):
        """A server with only the read grant still serves the read tools."""
        monkeypatch.setenv("MEMORY_GRANTS", "read")

        _, opened = await _call_recorded(name, arguments)

        assert opened == [None]

    async def test_get_skill_needs_no_grant(self, monkeypatch):
        """get_skill returns packaged text without a grant, as before grants applied."""
        monkeypatch.setenv("MEMORY_GRANTS", "forget")

        result, _ = await _call_recorded("get_skill", {"name": "memory-write"})

        assert not result.is_error

    async def test_invalid_grants_value_fails_to_build_the_server(self, monkeypatch):
        """An unknown grant name stops the server before it registers any tool."""
        monkeypatch.setenv("MEMORY_GRANTS", "read,fly")

        with pytest.raises(ValidationError):
            _opened_server(FakeMemory(), [])
