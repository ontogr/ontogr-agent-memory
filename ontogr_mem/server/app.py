"""Run the shared HTTP memory server."""

import asyncio
import hmac
import ipaddress
import logging
import os
import secrets
import socket
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from pydantic import SecretStr

from ontogr_mem import __version__
from ontogr_mem._extras import import_extra
from ontogr_mem.client.async_memory import AsyncMemory
from ontogr_mem.defaults import DEFAULT_GRAPH_ID
from ontogr_mem.errors import ConfigurationError, InvalidRequestError, NotFoundError
from ontogr_mem.inference.embedders import select_embedder
from ontogr_mem.inference.ports import Embedder
from ontogr_mem.mcp_server.settings import McpSettings
from ontogr_mem.models.ontology import (
    EdgeSourceTarget,
    EdgeType,
    EntityProperty,
    EntityType,
    Ontology,
)
from ontogr_mem.ontology.declaration import (
    EntityDeclaration,
    OntologyDeclaration,
    RelationDeclaration,
)
from ontogr_mem.ontology.loader import load_ontology
from ontogr_mem.ontology.models import RelationKind
from ontogr_mem.ontology.service import OntologyValidator
from ontogr_mem.paths import data_directory, ensure_directory
from ontogr_mem.requirements import check_requirements
from ontogr_mem.server.files import (
    read_server_info,
    write_server_info,
    write_server_token,
)
from ontogr_mem.server.lock import ServerLock
from ontogr_mem.server.settings import ServerSettings
from ontogr_mem.settings import MemorySettings
from ontogr_mem.store_urls import SqliteTarget, parse_graph_url, parse_state_url
from ontogr_mem.vectorstore.builtin.settings import EmbeddingSettings


# Exit statuses returned by serve() and consumed by the CLI.
SERVER_ALREADY_RUNNING = 75
SERVER_DRAIN_INCOMPLETE = 79

_UNFINISHED_STATUSES = ("pending", "processing")
_DRAIN_SECONDS = 30.0
_UNSUPPORTED_TYPE_FIELDS = ("aliases", "renamed_from", "merged_into")

logger = logging.getLogger(__name__)


class _ActivityMiddleware:
    """Record one activity timestamp for every HTTP request."""

    def __init__(self, app: Any, record: Callable[[], None]) -> None:
        self._app = app
        self._record = record

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        """Mark activity, then delegate to the wrapped application."""
        if scope["type"] == "http":
            self._record()
        await self._app(scope, receive, send)


def _health_ready(host: str, port: int, token: str | None = None) -> None:
    """Return when the server's HTTP listener serves its health route."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with urlopen(Request(f"http://{host}:{port}/health", headers=headers), timeout=0.5):
        return


def _loopback(host: str) -> bool:
    """Return whether a bind host resolves exclusively to loopback addresses."""
    if host.lower() == "localhost":
        return True
    try:
        return all(
            ipaddress.ip_address(result[4][0]).is_loopback
            for result in socket.getaddrinfo(host, None)
        )
    except (OSError, ValueError):
        return False


def _uses_unsupported(item: EntityDeclaration | RelationDeclaration) -> bool:
    """Return whether a declared type sets a field that the tenant default lacks."""
    return any(getattr(item, name) for name in _UNSUPPORTED_TYPE_FIELDS)


def declared_types(
    declaration: OntologyDeclaration,
) -> tuple[list[EntityType], list[EdgeType]]:
    """Convert a declared ontology to the entity and edge types of a tenant default.

    Raises:
        ConfigurationError: If the declaration uses a field that the tenant
            default cannot store, such as aliases or a merge target, or if the
            converted types break a tenant default rule.
    """
    entity_types: list[EntityType] = []
    for entity in declaration.entities:
        if entity.deprecated or entity.parent or _uses_unsupported(entity):
            raise ConfigurationError(
                f"entity {entity.label} uses a field the server cannot store",
                "ontology",
            )
        identity = list(entity.identity_attributes)
        # Identity values are compared as normalized text, so each identity
        # attribute is a text property of its entity type.
        properties = [EntityProperty(name=name, type="text") for name in identity]
        if identity:
            entity_types.append(
                EntityType(
                    name=entity.label,
                    description=entity.description or None,
                    properties=properties,
                    identity_properties=identity,
                )
            )
        else:
            entity_types.append(
                EntityType(
                    name=entity.label,
                    description=entity.description or None,
                    properties=properties,
                )
            )
    edge_types: list[EdgeType] = []
    for relation in declaration.relations:
        if (
            relation.deprecated
            or relation.symmetric
            or relation.kind is RelationKind.JUDGED
            or _uses_unsupported(relation)
        ):
            raise ConfigurationError(
                f"relation {relation.label} uses a field the server cannot store",
                "ontology",
            )
        cardinality = "single" if relation.kind is RelationKind.SINGLE else "multi"
        edge_types.append(
            EdgeType(
                name=relation.label,
                description=relation.description or None,
                source_targets=[
                    EdgeSourceTarget(source=pattern.source, target=pattern.target)
                    for pattern in relation.patterns
                ],
                cardinality=cardinality,
            )
        )
    try:
        OntologyValidator().validate(entity_types=entity_types, edge_types=edge_types)
    except InvalidRequestError as error:
        raise ConfigurationError(error.message, error.param) from error
    return entity_types, edge_types


def _canonical(ontology: Ontology) -> dict[str, Any]:
    """Return the declared types in a fixed order, without storage metadata.

    The version and the inherited flag describe where an ontology is stored, so
    they are left out. Declaration order does not change the types, so it is
    left out too.
    """
    entity_types = [
        entity.model_copy(
            update={
                "properties": sorted(entity.properties, key=lambda item: item.name),
                "identity_properties": sorted(entity.identity_properties),
            }
        )
        for entity in sorted(ontology.entity_types, key=lambda item: item.name)
    ]
    edge_types = [
        edge.model_copy(
            update={
                "properties": sorted(edge.properties, key=lambda item: item.name),
                "source_targets": sorted(
                    edge.source_targets,
                    key=lambda pattern: (pattern.source or "", pattern.target or ""),
                ),
            }
        )
        for edge in sorted(ontology.edge_types, key=lambda item: item.name)
    ]
    return Ontology(entity_types=entity_types, edge_types=edge_types).model_dump(
        mode="json"
    )


async def apply_default_ontology(
    memory: AsyncMemory, *, entity_types: list[EntityType], edge_types: list[EdgeType]
) -> bool:
    """Store the tenant default unless the stored default already has these types.

    Storing a default writes a new ontology version, which makes existing episodes
    stale. Starting the server again with the same file must therefore not store it.

    Returns:
        True when a new default version was stored, False when nothing changed.
    """
    current = await memory.ontology.get_default()
    candidate = Ontology(entity_types=entity_types, edge_types=edge_types)
    if _canonical(current) == _canonical(candidate):
        return False
    await memory.ontology.set_default(entity_types=entity_types, edge_types=edge_types)
    return True


async def _has_unfinished_tasks(memories: Sequence[AsyncMemory]) -> bool:
    """Return whether any tenant the server opened has a pending or running task."""
    for memory in memories:
        for status in _UNFINISHED_STATUSES:
            page = await memory.task.list(status=status)
            if page.items:
                return True
    return False


async def _drain(memories: Sequence[AsyncMemory]) -> bool:
    """Wait for unfinished tasks to finish, up to the drain limit.

    Returns:
        True when no task is left unfinished, False when the limit passed first.
    """
    deadline = asyncio.get_running_loop().time() + _DRAIN_SECONDS
    while await _has_unfinished_tasks(memories):
        if asyncio.get_running_loop().time() >= deadline:
            return False
        await asyncio.sleep(0.5)
    return True


async def _graph_uuid(memory: AsyncMemory) -> str:
    """Return the UUID of the shared default graph, creating it on first use."""
    try:
        graph = await memory.graph.lookup(graph_id=DEFAULT_GRAPH_ID)
    except NotFoundError:
        graph = await memory.graph.create(graph_id=DEFAULT_GRAPH_ID)
    return graph.uuid


async def serve(  # noqa: C901, PLR0912, PLR0915
    *, mcp_settings: McpSettings, server_settings: ServerSettings
) -> int:
    """Serve the shared MCP endpoint and own its state-store locks."""
    import_extra("fastmcp", "mcp")
    import_extra("starlette", "mcp")

    from fastmcp.server.dependencies import get_http_headers  # noqa: PLC0415
    from starlette.requests import Request  # noqa: PLC0415
    from starlette.responses import JSONResponse, Response  # noqa: PLC0415

    from ontogr_mem.mcp_server.server import GraphScope, build_server  # noqa: PLC0415

    directory = data_directory()
    ensure_directory(directory)
    server_lock = ServerLock(directory / "server.lock")
    try:
        server_lock.acquire()
    except OSError:
        return SERVER_ALREADY_RUNNING
    store_lock: ServerLock | None = None
    store_lock_acquired = False
    info_path = directory / "server.json"
    process_id = os.getpid()
    try:
        memory_settings = MemorySettings()
        state_target = parse_state_url(memory_settings.state_url)
        check_requirements(
            models=None,
            graph=parse_graph_url(memory_settings.graph_url),
            state=state_target,
            embedding=EmbeddingSettings(),
            mcp=True,
        ).raise_for_missing(subcommand="server run")
        ontology_types = (
            declared_types(load_ontology(mcp_settings.ontology))
            if mcp_settings.ontology
            else None
        )
        if isinstance(state_target, SqliteTarget):
            store_lock = ServerLock(Path(f"{state_target.path}.lock"))
            try:
                store_lock.acquire()
            except OSError:
                return SERVER_ALREADY_RUNNING
            store_lock_acquired = True
        async with AsyncExitStack() as resources:
            scopes: dict[str, GraphScope] = {}
            scope_lock = asyncio.Lock()
            loaded: list[Embedder] = []
            embedder_lock = asyncio.Lock()

            async def shared_embedder() -> Embedder:
                """Load the embedder once, on the first tenant that needs it."""
                async with embedder_lock:
                    if not loaded:
                        loaded.append(
                            await asyncio.to_thread(select_embedder, memory_settings)
                        )
                    return loaded[0]

            fixed_tenant = mcp_settings.tenant or "default"
            loopback = _loopback(mcp_settings.host)

            def opened_memories() -> list[AsyncMemory]:
                return [scope.memory for scope in scopes.values()]

            async def open_scope(tenant: str) -> GraphScope:
                memory = AsyncMemory(
                    tenant,
                    settings=memory_settings,
                    embedder=await shared_embedder(),
                )
                await resources.enter_async_context(memory)
                if tenant == fixed_tenant and ontology_types is not None:
                    entity_types, edge_types = ontology_types
                    await apply_default_ontology(
                        memory, entity_types=entity_types, edge_types=edge_types
                    )
                graph_uuid = await _graph_uuid(memory)
                return GraphScope(memory=memory, graph_uuid=graph_uuid)

            async def scope_for_request(requested: str | None) -> GraphScope:
                tenant = requested or fixed_tenant
                if not loopback and tenant != fixed_tenant:
                    raise InvalidRequestError(
                        f"This server is fixed to tenant {fixed_tenant}."
                    )
                async with scope_lock:
                    if tenant not in scopes:
                        scopes[tenant] = await open_scope(tenant)
                return scopes[tenant]

            token = (
                mcp_settings.api_key.get_secret_value()
                if mcp_settings.api_key
                else None
            )
            if token is None and loopback:
                token = secrets.token_urlsafe(32)
                write_server_token(directory / "server.token", token)
            if not loopback and token is None:
                logger.error(
                    "MCP server requires an API key when bound beyond loopback"
                )
                return 78
            settings = mcp_settings
            # A generated token must also protect the HTTP routes and MCP endpoint.
            if token and settings.api_key is None:
                settings = settings.model_copy(update={"api_key": SecretStr(token)})
            # Text writes need a language model. Without one, add_memory is not listed.
            text_writes = bool(memory_settings.llm_model)
            server = build_server(
                scope_for_request, settings=settings, text_writes=text_writes
            )
            stop_event = asyncio.Event()
            last_request = time.monotonic()
            port = mcp_settings.port
            if port is None:
                with socket.socket() as probe:
                    probe.bind((mcp_settings.host, 0))
                    port = probe.getsockname()[1]

            async def health(request: Request) -> Response:
                if token and not hmac.compare_digest(
                    request.headers.get("authorization", ""), f"Bearer {token}"
                ):
                    return Response(status_code=401)
                return JSONResponse(
                    {
                        "version": __version__,
                        "pid": process_id,
                        "store": state_target.identity(),
                        "embedder": "ready" if loaded else "not_loaded",
                        "embedding_model": (loaded[0].model_name if loaded else None),
                        "dimension": loaded[0].dimensions if loaded else None,
                        "llm_model": memory_settings.llm_model,
                        "ontology": (
                            mcp_settings.ontology.name
                            if mcp_settings.ontology
                            else "default"
                        ),
                    }
                )

            async def shutdown(_: Request) -> Response:
                headers = get_http_headers(include={"authorization"})
                if token and not hmac.compare_digest(
                    headers.get("authorization", ""), f"Bearer {token}"
                ):
                    return Response(status_code=401)
                stop_event.set()
                return Response(status_code=202)

            server.custom_route("/health", methods=["GET"])(health)
            server.custom_route("/shutdown", methods=["POST"])(shutdown)
            from starlette.middleware import Middleware  # noqa: PLC0415

            def record_activity() -> None:
                nonlocal last_request
                last_request = time.monotonic()

            task = asyncio.create_task(
                server.run_async(
                    transport="http",
                    host=mcp_settings.host,
                    port=port,
                    middleware=[
                        Middleware(_ActivityMiddleware, record=record_activity)
                    ],
                )
            )
            try:
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    if task.done():
                        await task
                        return 76
                    try:
                        await asyncio.to_thread(
                            _health_ready, mcp_settings.host, port, token
                        )
                    except (OSError, URLError):
                        await asyncio.sleep(0.1)
                        continue
                    break
                else:
                    raise TimeoutError(
                        "MCP server did not become ready within 30 seconds"
                    )
                write_server_info(
                    info_path,
                    {
                        "pid": process_id,
                        "port": port,
                        "version": __version__,
                        "store": state_target.identity(),
                        "started_at": datetime.now(UTC).isoformat(),
                    },
                )
                while not stop_event.is_set():
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=60)
                    except TimeoutError:
                        if server_settings.idle_minutes == 0:
                            continue
                        if (
                            time.monotonic() - last_request
                            < server_settings.idle_minutes * 60
                        ):
                            continue
                        if not await _has_unfinished_tasks(opened_memories()):
                            break
                if not await _drain(opened_memories()):
                    logger.warning(
                        "server drain timed out after 30 seconds; "
                        "pending jobs remain and will be recovered on next start"
                    )
                    print(
                        "server stopped before all jobs drained; "
                        "pending jobs remain and will be recovered on next start",
                        file=sys.stderr,
                    )
                    return SERVER_DRAIN_INCOMPLETE
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                current = read_server_info(info_path)
                if current and current.get("pid") == process_id:
                    info_path.unlink(missing_ok=True)
        return 0
    finally:
        if store_lock is not None and store_lock_acquired:
            store_lock.release()
        server_lock.release()
