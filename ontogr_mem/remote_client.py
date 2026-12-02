"""Client for the MCP tools of the shared memory server."""

import json
from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import datetime
from typing import Any

from ontogr_mem._extras import import_extra
from ontogr_mem.access.rate_limit import RateLimitedError
from ontogr_mem.errors import (
    AlreadyExistsError,
    ConfigurationError,
    IdempotencyConflictError,
    InvalidIdentifierError,
    InvalidRequestError,
    MergeBlockedError,
    NotFoundError,
    OntogrMemError,
    StaleVersionError,
    TaskTimeoutError,
    UnsupportedFilterError,
)
from ontogr_mem.models.claims import Claim, Modality
from ontogr_mem.models.common import Page
from ontogr_mem.models.context import GraphContext
from ontogr_mem.models.edges import Edge
from ontogr_mem.models.episodes import AddEpisodeResult, Episode, SourcedFact
from ontogr_mem.models.nodes import Node
from ontogr_mem.models.ontology import Ontology
from ontogr_mem.models.search import EntityDetail
from ontogr_mem.models.tasks import Task
from ontogr_mem.server.entry import ensure_server
from ontogr_mem.settings import MemorySettings
from ontogr_mem.tenant import InvalidTenantError, validate_tenant_id


_ERROR_TYPES: dict[str, type[OntogrMemError]] = {
    error_type.code: error_type
    for error_type in (
        AlreadyExistsError,
        ConfigurationError,
        IdempotencyConflictError,
        InvalidIdentifierError,
        InvalidRequestError,
        MergeBlockedError,
        NotFoundError,
        RateLimitedError,
        StaleVersionError,
        TaskTimeoutError,
        UnsupportedFilterError,
    )
}
_FAILED_MESSAGE = "The memory operation failed."


def _tool_error(error: Exception) -> OntogrMemError:
    """Translate a tool failure into the memory error with the same code."""
    try:
        payload = json.loads(str(error))
    except ValueError:
        return OntogrMemError(_FAILED_MESSAGE)
    if not isinstance(payload, dict):
        return OntogrMemError(_FAILED_MESSAGE)
    error_type = _ERROR_TYPES.get(str(payload.get("code")), OntogrMemError)
    message = str(payload.get("message", _FAILED_MESSAGE))
    return error_type(message, payload.get("param"))


def _time(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


@asynccontextmanager
async def _connected(
    cls: type["RemoteMemory"], tenant: str
) -> AsyncGenerator["RemoteMemory"]:
    import_extra("fastmcp", "mcp")
    from fastmcp import Client  # noqa: PLC0415
    from fastmcp.client.transports import StreamableHttpTransport  # noqa: PLC0415

    try:
        validate_tenant_id(tenant)
    except InvalidTenantError as error:
        raise InvalidIdentifierError(
            "Use 1 to 60 ASCII letters, digits, hyphens, or underscores.", "tenant"
        ) from error
    settings = MemorySettings()
    endpoint = await ensure_server(
        graph_url=settings.graph_url, state_url=settings.state_url
    )
    headers = {"X-Memory-Tenant": tenant}
    if endpoint.token is not None:
        headers["Authorization"] = f"Bearer {endpoint.token}"
    transport = StreamableHttpTransport(f"{endpoint.url}/mcp", headers=headers)
    async with Client(transport) as client:
        yield cls(client)


class RemoteMemory:
    """Call the memory tools of the shared server for one tenant.

    The server chooses the graph, so no method takes a graph id. Each method
    takes the arguments of the MCP tool with the same name.
    """

    def __init__(self, client: Any) -> None:
        """Bind an open FastMCP client."""
        self._client = client

    @classmethod
    def connect(
        cls, *, tenant: str = "default"
    ) -> AbstractAsyncContextManager["RemoteMemory"]:
        """Attach to the shared memory server for one tenant.

        Starts the per-user server when none is running, then opens an
        authenticated MCP connection that is closed when the context ends.

        Raises:
            InvalidIdentifierError: The tenant id is malformed.
            ServerUnavailableError: The server cannot be reached or started.
        """
        return _connected(cls, tenant)

    async def _call(self, name: str, arguments: dict[str, Any]) -> Any:
        from fastmcp.exceptions import ToolError  # noqa: PLC0415

        try:
            result = await self._client.call_tool(name, arguments)
        except ToolError as error:
            raise _tool_error(error) from error
        return result.structured_content

    async def search_memory(
        self,
        query: str,
        *,
        max_characters: int = 2500,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
    ) -> GraphContext:
        """Return the context block for a query and the records behind it."""
        return GraphContext.model_validate(
            await self._call(
                "search_memory",
                {
                    "query": query,
                    "max_characters": max_characters,
                    "as_of": _time(as_of),
                    "known_at": _time(known_at),
                },
            )
        )

    async def search_facts(
        self,
        query: str,
        *,
        edge_types: list[str] | None = None,
        exclude_edge_types: list[str] | None = None,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
        limit: int = 10,
        cursor: str | None = None,
    ) -> Page[Edge]:
        """Return one page of facts that match a query and relation filters."""
        return Page[Edge].model_validate(
            await self._call(
                "search_facts",
                {
                    "query": query,
                    "edge_types": edge_types,
                    "exclude_edge_types": exclude_edge_types,
                    "as_of": _time(as_of),
                    "known_at": _time(known_at),
                    "limit": limit,
                    "cursor": cursor,
                },
            )
        )

    async def search_claims(
        self,
        query: str,
        *,
        modalities: list[Modality] | None = None,
        limit: int = 10,
    ) -> Page[Claim]:
        """Return one page of claims that match a query and modality filter."""
        return Page[Claim].model_validate(
            await self._call(
                "search_claims",
                {"query": query, "modalities": modalities, "limit": limit},
            )
        )

    async def get_entity(self, name: str) -> EntityDetail:
        """Return one entity by exact name with its neighbors."""
        return EntityDetail.model_validate(
            await self._call("get_entity", {"name": name})
        )

    async def list_entities(
        self,
        *,
        cursor: str | None = None,
        limit: int = 50,
        entity_type: str | None = None,
    ) -> Page[Node]:
        """Return one page of entities in name order."""
        return Page[Node].model_validate(
            await self._call(
                "list_entities",
                {"cursor": cursor, "limit": limit, "entity_type": entity_type},
            )
        )

    async def get_ontology(self) -> Ontology:
        """Return the entity and relation types that the graph extracts."""
        return Ontology.model_validate(await self._call("get_ontology", {}))

    async def stale_episodes(
        self, *, cursor: str | None = None, limit: int = 50
    ) -> Page[Episode]:
        """Return one page of episodes extracted under an older ontology."""
        return Page[Episode].model_validate(
            await self._call("stale_episodes", {"cursor": cursor, "limit": limit})
        )

    async def get_job(self, task_id: str) -> Task:
        """Return the status of one background task."""
        return Task.model_validate(await self._call("get_job", {"task_id": task_id}))

    async def add_memory(
        self,
        content: str,
        *,
        source_description: str | None = None,
        reference_time: datetime | None = None,
        idempotency_key: str | None = None,
        wait_seconds: float = 0.0,
    ) -> AddEpisodeResult:
        """Store free text as an episode and start its extraction task."""
        return AddEpisodeResult.model_validate(
            await self._call(
                "add_memory",
                {
                    "content": content,
                    "source_description": source_description,
                    "reference_time": _time(reference_time),
                    "idempotency_key": idempotency_key,
                    "wait_seconds": wait_seconds,
                },
            )
        )

    async def write_facts(
        self,
        source_text: str,
        facts: list[SourcedFact],
        *,
        idempotency_key: str | None = None,
        wait_seconds: float = 0.0,
    ) -> AddEpisodeResult:
        """Store facts that the caller extracted from source_text."""
        return AddEpisodeResult.model_validate(
            await self._call(
                "write_facts",
                {
                    "source_text": source_text,
                    "facts": [fact.model_dump(mode="json") for fact in facts],
                    "idempotency_key": idempotency_key,
                    "wait_seconds": wait_seconds,
                },
            )
        )

    async def forget_memory(
        self,
        edge_uuid: str,
        *,
        reason: str | None = None,
        invalid_at: datetime | None = None,
        idempotency_key: str | None = None,
        wait_seconds: float = 0.0,
    ) -> Task:
        """Invalidate one fact by its edge id and return the task that does it."""
        return Task.model_validate(
            await self._call(
                "forget_memory",
                {
                    "edge_uuid": edge_uuid,
                    "reason": reason,
                    "invalid_at": _time(invalid_at),
                    "idempotency_key": idempotency_key,
                    "wait_seconds": wait_seconds,
                },
            )
        )
