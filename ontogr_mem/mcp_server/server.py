"""Build the MCP server that exposes memory tools for request-selected tenants."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated

from fastmcp import FastMCP
from fastmcp.server.providers.skills import SkillsDirectoryProvider
from fastmcp.skills.extension import SkillsExtension
from pydantic import Field

from ontogr_mem.access.principal import Grant
from ontogr_mem.access.rate_limit import CallerRateLimiter, LimitKind
from ontogr_mem.access.settings import AccessSettings
from ontogr_mem.client import AsyncMemory
from ontogr_mem.errors import InvalidRequestError, NotFoundError, TaskTimeoutError
from ontogr_mem.mcp_server.auth import CALLER_ID, ApiKeyVerifier
from ontogr_mem.mcp_server.instructions import INSTRUCTIONS
from ontogr_mem.mcp_server.settings import McpSettings
from ontogr_mem.mcp_server.skills import SKILLS_ROOT, get_skill
from ontogr_mem.mcp_server.tools import guard_errors, mask_task_error
from ontogr_mem.models.claims import Claim, Modality
from ontogr_mem.models.common import Page, SearchPage
from ontogr_mem.models.context import GraphContext
from ontogr_mem.models.edges import Edge
from ontogr_mem.models.episodes import AddEpisodeResult, Episode, SourcedFact
from ontogr_mem.models.nodes import Node
from ontogr_mem.models.ontology import Ontology
from ontogr_mem.models.search import EntityDetail, SearchFilters
from ontogr_mem.models.tasks import Task


WORDING_ROOT = Path(__file__).with_name("wording")

_NEIGHBOR_LIMIT = 50
_ENTITY_CANDIDATES = 10
_MAX_WAIT_SECONDS = 60.0
# Same refusal as ontogr_mem.access.authorizer, so a caller cannot tell a missing
# grant from a missing object.
_GRANT_REFUSAL_MESSAGE = "tenant or object not found"

WaitSeconds = Annotated[float, Field(ge=0, le=_MAX_WAIT_SECONDS)]


@dataclass(frozen=True)
class GraphScope:
    """The client and graph one MCP request reads and writes.

    Attributes:
        memory: Client bound to the request's tenant.
        graph_uuid: UUID of the graph that the server is configured to use.
    """

    memory: AsyncMemory
    graph_uuid: str


def _tool_description(name: str) -> str:
    return (WORDING_ROOT / f"tool_{name}.txt").read_text(encoding="utf-8").strip()


async def _settled_task(memory: AsyncMemory, task: Task, wait_seconds: float) -> Task:
    """Return the task after waiting up to wait_seconds for a final status.

    A task that is still running after the wait is returned as it is, so the
    caller can poll get_job for it.
    """
    if wait_seconds <= 0:
        return mask_task_error(task)
    try:
        settled = await memory.task.wait(task.uuid, timeout=wait_seconds)
    except TaskTimeoutError:
        settled = await memory.task.get(task.uuid)
    return mask_task_error(settled)


def _tool_table(  # noqa: PLR0915
    scope_for_request: Callable[[str | None], Awaitable[GraphScope]],
    limiter: CallerRateLimiter,
    granted: frozenset[Grant],
) -> dict[str, tuple[Callable[..., Awaitable[object]], set[str]]]:
    """Return the memory tool functions by name, each with its tags.

    Each call checks the server's grants, then spends one token of its kind,
    before the tenant is resolved. A refused call never opens a tenant.
    """

    async def _scope(kind: LimitKind, grant: Grant) -> GraphScope:
        from fastmcp.server.dependencies import get_http_headers  # noqa: PLC0415

        if not granted.intersection({grant, Grant.ADMIN}):
            raise NotFoundError(_GRANT_REFUSAL_MESSAGE)
        limiter.check(CALLER_ID, kind)
        headers = get_http_headers()
        return await scope_for_request(headers.get("x-memory-tenant"))

    async def search_memory(
        query: str,
        max_characters: int = 2500,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
    ) -> GraphContext:
        """Search the graph for context relevant to a query."""
        scope = await _scope("read", Grant.READ)
        return await scope.memory.graph.get_context(
            scope.graph_uuid,
            query=query,
            max_characters=max_characters,
            include_results=True,
            as_of=as_of,
            known_at=known_at,
        )

    async def search_facts(
        query: str,
        *,
        edge_types: list[str] | None = None,
        exclude_edge_types: list[str] | None = None,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
        limit: int = 10,
        cursor: str | None = None,
    ) -> SearchPage[Edge]:
        """Search facts, optionally limited to or excluding some relation types."""
        scope = await _scope("read", Grant.READ)
        filters = SearchFilters(
            edge_types=edge_types or None,
            exclude_edge_types=exclude_edge_types or None,
        )
        return await scope.memory.graph.search_edges(
            scope.graph_uuid,
            query=query,
            filters=filters,
            as_of=as_of,
            known_at=known_at,
            page_size=limit,
            cursor=cursor,
        )

    async def search_claims(
        query: str,
        modalities: list[Modality] | None = None,
        limit: int = 10,
    ) -> Page[Claim]:
        """Search claims, optionally limited to some modalities."""
        scope = await _scope("read", Grant.READ)
        return await scope.memory.graph.search_claims(
            scope.graph_uuid,
            query=query,
            modalities=modalities or None,
            limit=limit,
        )

    async def get_entity(name: str) -> EntityDetail:
        """Return one entity with its neighbors, matched by exact name."""
        scope = await _scope("read", Grant.READ)
        page = await scope.memory.graph.search_nodes(
            scope.graph_uuid, query=name, page_size=_ENTITY_CANDIDATES
        )
        wanted = name.casefold()
        matches = [node for node in page.items if node.name.casefold() == wanted]
        if not matches:
            raise NotFoundError(f"No entity is named {name}.")
        if len(matches) > 1:
            raise InvalidRequestError(f"More than one entity is named {name}.", "name")
        node = await scope.memory.graph.node.get(scope.graph_uuid, matches[0].uuid)
        neighbors = await scope.memory.graph.node.list_neighbors(
            scope.graph_uuid, node_uuid=node.uuid, page_size=_NEIGHBOR_LIMIT
        )
        return EntityDetail(entity=node, neighbors=neighbors)

    async def list_entities(
        cursor: str | None = None,
        limit: int = 50,
        entity_type: str | None = None,
    ) -> Page[Node]:
        """List entities in name order, one page at a time."""
        scope = await _scope("read", Grant.READ)
        filters = (
            None if entity_type is None else SearchFilters(node_labels=[entity_type])
        )
        return await scope.memory.graph.node.list(
            scope.graph_uuid,
            order_by="name",
            order="asc",
            filters=filters,
            page_size=limit,
            cursor=cursor,
        )

    async def get_ontology() -> Ontology:
        """Return the entity and relation types that the graph extracts."""
        scope = await _scope("read", Grant.READ)
        return await scope.memory.graph.get_ontology(scope.graph_uuid)

    async def stale_episodes(
        cursor: str | None = None, limit: int = 50
    ) -> Page[Episode]:
        """List episodes extracted under an ontology that has since changed."""
        scope = await _scope("read", Grant.READ)
        return await scope.memory.graph.episode.list_stale(
            scope.graph_uuid, page_size=limit, cursor=cursor
        )

    async def get_job(task_id: str) -> Task:
        """Return the status of one background task."""
        scope = await _scope("read", Grant.READ)
        return mask_task_error(await scope.memory.task.get(task_id))

    async def add_memory(
        content: str,
        source_description: str | None = None,
        reference_time: datetime | None = None,
        idempotency_key: str | None = None,
        wait_seconds: WaitSeconds = 0.0,
    ) -> AddEpisodeResult:
        """Store free text as an episode that the server extracts later."""
        scope = await _scope("write", Grant.WRITE)
        result = await scope.memory.graph.episode.add(
            scope.graph_uuid,
            data=content,
            source_description=source_description,
            reference_time=reference_time,
            idempotency_key=idempotency_key,
        )
        task = await _settled_task(scope.memory, result.task, wait_seconds)
        return result.model_copy(update={"task": task})

    async def write_facts(
        source_text: str,
        facts: list[SourcedFact],
        idempotency_key: str | None = None,
        wait_seconds: WaitSeconds = 0.0,
    ) -> AddEpisodeResult:
        """Store facts that the caller already extracted from source_text."""
        scope = await _scope("write", Grant.WRITE)
        result = await scope.memory.graph.episode.add(
            scope.graph_uuid,
            data=source_text,
            facts=facts,
            idempotency_key=idempotency_key,
        )
        task = await _settled_task(scope.memory, result.task, wait_seconds)
        return result.model_copy(update={"task": task})

    async def forget_memory(
        edge_uuid: str,
        reason: str | None = None,
        invalid_at: datetime | None = None,
        idempotency_key: str | None = None,
        wait_seconds: WaitSeconds = 0.0,
    ) -> Task:
        """Invalidate one fact so that searches no longer return it as current."""
        scope = await _scope("write", Grant.FORGET)
        task = await scope.memory.graph.edge.invalidate(
            scope.graph_uuid,
            edge_uuid,
            invalid_at=invalid_at,
            reason=reason,
            idempotency_key=idempotency_key,
        )
        return await _settled_task(scope.memory, task, wait_seconds)

    tools: dict[str, tuple[Callable[..., Awaitable[object]], set[str]]] = {
        "search_memory": (search_memory, {"read"}),
        "search_facts": (search_facts, {"read"}),
        "search_claims": (search_claims, {"read"}),
        "get_entity": (get_entity, {"read"}),
        "list_entities": (list_entities, {"read"}),
        "get_ontology": (get_ontology, {"read"}),
        "stale_episodes": (stale_episodes, {"read"}),
        "get_job": (get_job, {"read"}),
        "add_memory": (add_memory, {"write"}),
        "write_facts": (write_facts, {"write"}),
        "forget_memory": (forget_memory, {"forget"}),
    }
    return tools


def build_server(
    scope_for_request: Callable[[str | None], Awaitable[GraphScope]],
    *,
    settings: McpSettings | None = None,
    text_writes: bool = False,
) -> FastMCP:
    """Build an MCP server whose tools resolve a graph scope per request.

    Args:
        scope_for_request: Resolves the tenant named by the x-memory-tenant header,
            or None for the default tenant, to a client and graph.
        settings: Server settings. None reads them from the environment.
        text_writes: Whether add_memory is listed. Pass True only when a language
            model is configured for episode extraction.

    Returns:
        The configured FastMCP server.
    """
    server_settings = settings if settings is not None else McpSettings()
    access = AccessSettings()
    limiter = CallerRateLimiter(
        writes_per_minute=access.writes_per_minute,
        reads_per_minute=access.reads_per_minute,
    )
    auth = (
        ApiKeyVerifier(server_settings.api_key.get_secret_value())
        if server_settings.api_key is not None
        else None
    )
    server = FastMCP(
        "ontogr-memory", instructions=INSTRUCTIONS, mask_error_details=True, auth=auth
    )
    enabled = set(server_settings.tools)
    if not text_writes:
        enabled.discard("add_memory")

    granted = access.granted()
    for name, (function, tags) in _tool_table(
        scope_for_request, limiter, granted
    ).items():
        if name in enabled:
            server.tool(
                guard_errors(function),
                name=name,
                tags=tags,
                description=_tool_description(name),
            )
    if "get_skill" in enabled:
        server.tool(
            guard_errors(get_skill),
            name="get_skill",
            tags={"skills"},
            description=_tool_description("get_skill"),
        )
    if server_settings.skills_extension:
        provider = SkillsDirectoryProvider(SKILLS_ROOT, experimental_skills=True)
        server.add_provider(provider)
        server.add_extension(SkillsExtension(providers=[provider]))
    return server
