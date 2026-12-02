"""Read-only diagnostics for an ontogr-mem installation."""

import json
import os
import urllib.request
from importlib.util import find_spec
from pathlib import Path

from dotenv import dotenv_values
from pydantic import ValidationError
from pydantic_ai.exceptions import UserError

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.inference.language_models import LanguageModelFactory
from ontogr_mem.mcp_server.settings import McpSettings
from ontogr_mem.paths import cache_directory, data_directory, model_cache_directory
from ontogr_mem.relational_store.engine import pg_pool
from ontogr_mem.requirements import REQUIREMENTS, check_requirements
from ontogr_mem.server.files import read_server_info, read_server_token
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.service.tenants import TenantDirectory
from ontogr_mem.settings import MemorySettings
from ontogr_mem.store_urls import (
    SqliteTarget,
    StateTarget,
    is_loopback_host,
    parse_graph_url,
    parse_state_url,
)
from ontogr_mem.vectorstore.builtin.local import model_cached
from ontogr_mem.vectorstore.builtin.settings import EmbeddingSettings


async def run_doctor() -> int:
    """Print setup checks without opening state or creating directories."""
    results = []
    try:
        settings = MemorySettings()
    except ValidationError as error:
        results.append(
            (
                "fail",
                "settings",
                f"invalid fields: {_invalid_fields(error)}",
                "check the MEMORY_* and LLM_* variables",
            )
        )
        return _print_results(results)
    graph, state = _check_urls(results, settings)
    _check_preflight(results, graph, state)
    await _check_state(results, state)
    await _check_graph(results, graph, settings)
    tenants = await _count_tenants(results, settings, state)
    _check_tenant_rules(results, graph, state)
    _check_embedding(results)
    _check_models(results, settings)
    _check_server_env(results)
    _check_server(results, settings, state)
    _print_locations(graph, state, tenants)
    return _print_results(results)


def _print_results(results) -> int:
    failed = False
    for status, label, detail, fix in results:
        print(f"[{status}] {label}: {detail}")
        if fix:
            print(f"       fix: {fix}")
        failed |= status == "fail"
    return int(failed)


def _invalid_fields(error: ValidationError) -> str:
    fields = sorted(
        {".".join(str(part) for part in item["loc"]) for item in error.errors()}
    )
    return ", ".join(fields)


def _check_urls(results, settings: MemorySettings):
    graph = state = None
    try:
        graph = parse_graph_url(settings.graph_url)
        results.append(("pass", "graph URL", graph.identity(), None))
    except Exception:
        results.append(
            (
                "fail",
                "graph URL",
                "invalid URL",
                "export MEMORY_GRAPH_URL=redis://localhost:6379",
            )
        )
    try:
        state = parse_state_url(settings.state_url)
    except Exception:
        results.append(("fail", "state", "invalid URL", "check MEMORY_STATE_URL"))
    return graph, state


def _embedding_settings(results):
    try:
        return EmbeddingSettings()
    except ValidationError as error:
        results.append(
            (
                "fail",
                "embedding settings",
                f"invalid fields: {_invalid_fields(error)}",
                None,
            )
        )
        return None


def _check_preflight(results, graph, state):
    if graph is None or state is None:
        results.append(("warn", "preflight", "not checked, invalid store URL", None))
        return
    embedding = _embedding_settings(results)
    if embedding is None:
        results.append(
            ("warn", "preflight", "not checked, invalid embedding settings", None)
        )
        return
    check = check_requirements(
        models=None, graph=graph, state=state, embedding=embedding
    )
    if check.missing:
        results.append(
            (
                "fail",
                "preflight",
                f"missing extras: {', '.join(check.missing)}",
                f"uv sync --extra {check.missing[0]}",
            )
        )
    else:
        results.append(
            ("pass", "preflight", f"available: {', '.join(check.required)}", None)
        )


async def _check_state(results, state: StateTarget | None):
    if state is None:
        return
    if isinstance(state, SqliteTarget):
        path = Path(state.path)
        if not path.exists():
            results.append(("pass", "state", f"{path} created on first use", None))
        elif os.access(path, os.R_OK | os.W_OK):
            results.append(("pass", "state", f"{path} readable and writable", None))
        else:
            results.append(
                ("fail", "state", f"{path} inaccessible", "check MEMORY_STATE_URL")
            )
    else:
        try:
            await _postgres_select_one(state.dsn.get_secret_value())
            results.append(("pass", "state", "PostgreSQL reachable", None))
        except Exception as error:
            results.append(
                (
                    "fail",
                    "state",
                    f"PostgreSQL probe failed ({type(error).__name__})",
                    "check MEMORY_STATE_URL",
                )
            )


async def _check_graph(results, graph, settings: MemorySettings) -> None:
    """Report whether the configured graph backend answers a ping."""
    if graph is None:
        results.append(("warn", "graph reachable", "not checked, invalid URL", None))
        return
    error_name = await ServiceBootstrap(settings).check_graph()
    if error_name is None:
        results.append(("pass", "graph reachable", graph.identity(), None))
        return
    fix = (
        "docker run -d -p 127.0.0.1:6379:6379 "
        "-v ontogr-mem-falkordb-data:/var/lib/falkordb/data "
        "falkordb/falkordb:v4.22.2"
        if graph.backend == "falkordb" and is_loopback_host(graph.host)
        else "check MEMORY_GRAPH_URL and the network path"
    )
    results.append(("fail", "graph reachable", error_name, fix))


async def _postgres_select_one(dsn: str) -> None:
    """Run SELECT 1 on the process pool, which does not create the schema."""
    pool = await pg_pool(dsn)
    async with pool.acquire() as connection:
        await connection.fetchval("SELECT 1")


async def _count_tenants(results, settings: MemorySettings, state) -> int | None:
    """Count the tenants of an existing SQLite state file.

    Opening PostgreSQL state creates its schema, and a missing SQLite file is
    created on open, so neither is opened from the doctor.
    """
    if state is None or state.backend != "sqlite" or not Path(state.path).exists():
        return None
    try:
        return len(await TenantDirectory(settings).list())
    except Exception as error:
        results.append(
            ("warn", "tenants", f"not counted ({type(error).__name__})", None)
        )
        return None


def _check_tenant_rules(results, graph, state):
    if graph is not None and not is_loopback_host(graph.host):
        tenant = os.environ.get("MEMORY_MCP_TENANT")
        if not tenant or tenant == "default":
            results.append(
                (
                    "fail",
                    "tenant rule",
                    "remote graph requires an explicit tenant",
                    "export MEMORY_MCP_TENANT=<tenant>",
                )
            )
        else:
            results.append(("pass", "tenant rule", f"tenant {tenant} configured", None))
    else:
        results.append(("pass", "tenant rule", "loopback graph", None))
    if (
        graph is not None
        and not is_loopback_host(graph.host)
        and getattr(graph, "backend", None)
        and state is not None
        and state.backend == "sqlite"
    ):
        results.append(
            (
                "warn",
                "remote graph state",
                "SQLite state is local to this machine",
                "export MEMORY_STATE_URL=postgresql://<user>@<host>/<database>",
            )
        )


def _check_embedding(results):
    settings = _embedding_settings(results)
    if settings is None:
        return
    if settings.provider == "endpoint" or settings.base_url:
        results.append(("pass", "embedder", "endpoint configured", None))
    elif _has_extra("fastembed"):
        try:
            cached = model_cached(settings)
        except Exception as error:
            results.append(
                (
                    "warn",
                    "embedder",
                    f"cache probe failed ({type(error).__name__})",
                    None,
                )
            )
            return
        if cached is True:
            results.append(
                ("pass", "embedder", f"model cached at {model_cache_directory()}", None)
            )
        elif cached is False:
            results.append(("warn", "embedder", "model not cached", "ontogr-mem warm"))
        else:
            results.append(("warn", "embedder", "cache not checked", None))
    else:
        results.append(("warn", "embedder", "not checked, missing extra", None))


def _check_models(results, settings: MemorySettings):
    if not settings.llm_model:
        results.append(
            (
                "pass",
                "models and mode",
                "keyless; llm not configured; add_memory not listed",
                None,
            )
        )
        return
    # The server lists add_memory whenever llm_model is set and builds the model
    # when it opens a memory. UserError is raised for a missing provider credential.
    try:
        LanguageModelFactory.build(settings)
    except (ConfigurationError, UserError) as error:
        results.append(
            (
                "fail",
                "models and mode",
                f"llm cannot be built: {error}; the server still lists add_memory",
                "set LLM_BASE_URL, or use an anthropic: model name",
            )
        )
        return
    results.append(
        ("pass", "models and mode", "model; llm configured; add_memory listed", None)
    )


def _check_server_env(results):
    path = data_directory() / "server.env"
    values = dotenv_values(path) if path.exists() else {}
    keys = sorted(key for key, value in values.items() if value is not None)
    forbidden = {
        "MEMORY_GRAPH_URL",
        "MEMORY_STATE_URL",
        "MEMORY_DATA_DIR",
    }.intersection(keys)
    status = "fail" if forbidden else "pass"
    results.append(
        (
            status,
            "settings file",
            f"{path} {'exists' if path.exists() else 'absent'}; "
            f"keys: {', '.join(keys) or 'none'}",
            f"remove {sorted(forbidden)[0]} from server.env" if forbidden else None,
        )
    )


def _server_differences(
    health: dict, settings: MemorySettings, state, mcp_settings: McpSettings
) -> list[str]:
    """Return the names of the settings that the running server reports differently."""
    differences = []
    if state is not None and health.get("store") != state.identity():
        differences.append("store")
    if health.get("llm_model") != settings.llm_model:
        differences.append("llm_model")
    ontology = mcp_settings.ontology.name if mcp_settings.ontology else "default"
    if health.get("ontology") != ontology:
        differences.append("ontology")
    return differences


def _check_server(results, settings: MemorySettings, state):
    data = data_directory()
    info = read_server_info(data / "server.json")
    if not info:
        results.append(("pass", "running server", "not running", None))
        return
    token = read_server_token(data / "server.token")
    request = urllib.request.Request(
        f"http://127.0.0.1:{info.get('port')}/health",
        headers={"Authorization": f"Bearer {token}"} if token else {},
    )
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            health = json.load(response)
        results.append(
            ("pass", "running server", f"http://127.0.0.1:{info.get('port')}", None)
        )
        differences = _server_differences(health, settings, state, McpSettings())
        if differences:
            results.append(
                (
                    "warn",
                    "server settings",
                    f"differ from these settings: {', '.join(differences)}. The "
                    "server reads server.env in its data directory.",
                    "edit server.env, run ontogr-mem server stop, then run this "
                    "command again",
                )
            )
    except Exception as error:
        results.append(
            (
                "warn",
                "running server",
                f"status unavailable ({type(error).__name__})",
                None,
            )
        )


def _print_locations(graph, state, tenant_count: int | None):
    data = data_directory()
    cache = cache_directory()
    locations = [data, cache, model_cache_directory()]
    locations.extend(
        data / name
        for name in ("server.lock", "server.token", "server.json", "server.env")
    )
    if state is not None and state.backend == "sqlite":
        path = Path(state.path)
        locations.extend((path, Path(f"{path}-wal"), Path(f"{path}-shm")))
    for path in locations:
        print(f"[info] {path}: {'exists' if path.exists() else 'absent'}")
    print(
        "[info] Docker volumes: ontogr-mem-falkordb-data, ontogr-mem-state, "
        "ontogr-mem-models (Compose only)"
    )
    print(
        f"[info] graph names: m_<tenant>; tenants: "
        f"{tenant_count if tenant_count is not None else 'not checked'}"
    )


def _has_extra(name):
    try:
        return all(
            find_spec(module) is not None for module in REQUIREMENTS[name].modules
        )
    except (ImportError, ValueError):
        return False
