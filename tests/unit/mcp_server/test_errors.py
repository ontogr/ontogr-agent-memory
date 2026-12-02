"""Error handling of the MCP tools: typed request errors and hidden internals."""

import json
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.client.client import CallToolResult

from ontogr_mem.errors import InvalidRequestError, NotFoundError, OntogrMemError
from ontogr_mem.mcp_server.server import build_server
from ontogr_mem.mcp_server.settings import McpSettings
from ontogr_mem.models.tasks import ErrorBody
from tests.support.mcp_memory import (
    TASK_UUID,
    FakeMemory,
    scope_for,
    task_record,
    write_record,
)


SENTINEL = "sentinel-secret-123"
FAILED_MESSAGE = "The memory operation failed."
FORGET = ("forget_memory", {"edge_uuid": "edge-1"})


async def _call_tool(
    memory: FakeMemory, name: str, arguments: dict[str, Any]
) -> CallToolResult:
    """Call a tool on a server over the memory and return the raw result."""
    settings = McpSettings(_env_file=None, api_key=None, skills_extension=False)

    async def scope_for_request(tenant):
        return scope_for(memory)

    server = build_server(scope_for_request, settings=settings, text_writes=True)
    async with Client(server) as client:
        return await client.call_tool(name, arguments, raise_on_error=False)


def _text(result: CallToolResult) -> str:
    """Join the text blocks of a tool result."""
    return "".join(block.text for block in result.content)


class TestToolErrors:
    """Failures reach the client as a coded error with the request parameter."""

    @pytest.mark.parametrize(
        ("failure", "code", "param"),
        [
            (
                InvalidRequestError("Use a shorter reason.", "reason"),
                "invalid_request",
                "reason",
            ),
            (NotFoundError("No such edge."), "not_found", None),
        ],
    )
    async def test_request_error_becomes_a_coded_error_result(
        self, failure, code, param
    ):
        """A request error keeps its code, message and parameter."""
        memory = FakeMemory()
        memory.failure = failure

        result = await _call_tool(memory, *FORGET)

        assert result.is_error
        assert json.loads(_text(result)) == {
            "code": code,
            "message": failure.message,
            "param": param,
        }

    async def test_internal_error_message_is_replaced(self):
        """An internal error keeps its code and loses its message."""
        memory = FakeMemory()
        memory.failure = OntogrMemError(SENTINEL)

        result = await _call_tool(memory, *FORGET)

        assert result.is_error
        assert json.loads(_text(result)) == {
            "code": "internal_error",
            "message": FAILED_MESSAGE,
            "param": None,
        }

    async def test_unexpected_exception_hides_its_message(self):
        """An exception outside the memory error types does not reach the client."""
        memory = FakeMemory()
        memory.failure = RuntimeError(SENTINEL)

        result = await _call_tool(memory, *FORGET)

        assert result.is_error
        assert SENTINEL not in _text(result)

    @pytest.mark.parametrize(
        ("name", "arguments"),
        [
            FORGET,
            ("get_job", {"task_id": TASK_UUID}),
            ("write_facts", {"source_text": "Ana works at Acme.", "facts": []}),
        ],
    )
    async def test_internal_task_error_in_a_returned_task_is_hidden(
        self, name, arguments
    ):
        """A task that failed internally keeps its code and loses its message."""
        memory = FakeMemory()
        failed = task_record(
            status="failed",
            error=ErrorBody(code="internal_error", message=SENTINEL, details=SENTINEL),
        )
        memory.task_result = failed
        memory.write_result = write_record().model_copy(update={"task": failed})

        result = await _call_tool(memory, name, arguments)

        assert not result.is_error
        assert SENTINEL not in repr(result)
        assert FAILED_MESSAGE in repr(result)
        assert "internal_error" in repr(result)

    async def test_curated_task_error_passes_through_unchanged(self):
        """A task error with a caller-actionable code keeps its message."""
        memory = FakeMemory()
        memory.task_result = task_record(
            status="failed",
            error=ErrorBody(code="merge_blocked", message="Merge is blocked."),
        )

        result = await _call_tool(memory, "get_job", {"task_id": TASK_UUID})

        assert not result.is_error
        assert result.structured_content is not None
        assert result.structured_content["error"]["code"] == "merge_blocked"
        assert result.structured_content["error"]["message"] == "Merge is blocked."

    @pytest.mark.parametrize("code", ["projection_failed", "enrichment_failed"])
    async def test_task_error_from_a_failed_stage_hides_the_exception_text(self, code):
        """A task whose stage failed does not return the raw exception text."""
        memory = FakeMemory()
        memory.task_result = task_record(
            status="failed", error=ErrorBody(code=code, message=SENTINEL)
        )

        result = await _call_tool(memory, "get_job", {"task_id": TASK_UUID})

        assert SENTINEL not in repr(result)
