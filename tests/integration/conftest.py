"""Fixtures shared by integration tests."""

import os
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from ontogr_mem import AsyncMemory, MemorySettings
from ontogr_mem.graphstore.falkordb import FalkorDBGraphStore
from ontogr_mem.graphstore.neo4j import Neo4jGraphStore
from ontogr_mem.models.tasks import Task, TaskStatus
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.store_urls import parse_graph_url
from tests.integration.helpers.database import StateDatabase
from tests.integration.helpers.falkordb import falkordb_url
from tests.integration.helpers.postgres import postgres_schema
from tests.integration.helpers.replay import (
    RecordedCrossEncoder,
    RecordedEmbedder,
    recording_path,
)
from tests.support.falkordb import falkordb_test_settings, falkordb_test_url
from tests.support.graph_backend import GraphBackend
from tests.support.neo4j import neo4j_test_settings, neo4j_test_url
from tests.support.services import service_unreachable


@pytest.fixture
async def falkordb_store() -> AsyncGenerator[FalkorDBGraphStore]:
    """A store on the compose FalkorDB; the test fails if the server is down."""
    settings = falkordb_test_settings()
    target = parse_graph_url(falkordb_test_url())
    store = FalkorDBGraphStore(target, settings)
    if not (await store.health()).ok:
        await store.close()
        service_unreachable("FalkorDB", target.identity())
    yield store
    await store.close()


@pytest.fixture
async def neo4j_store() -> AsyncGenerator[Neo4jGraphStore]:
    """A store on the compose Neo4j; the test fails if the server is down."""
    settings = neo4j_test_settings()
    target = parse_graph_url(neo4j_test_url())
    store = Neo4jGraphStore(target, settings)
    if not (await store.health()).ok:
        await store.close()
        service_unreachable("Neo4j", target.identity())
    yield store
    await store.close()


@pytest.fixture(params=["falkordb", "neo4j"])
async def graph_backend(
    request, falkordb_store: FalkorDBGraphStore, neo4j_store: Neo4jGraphStore
) -> AsyncGenerator[GraphBackend]:
    """Run the test on FalkorDB and on Neo4j, erasing the tenants it opened."""
    store = falkordb_store if request.param == "falkordb" else neo4j_store
    backend = GraphBackend(store, request.param)
    yield backend
    await backend.erase()


@pytest.fixture
def tenant() -> str:
    """Return an isolated integration-test tenant."""
    return f"test-{uuid4().hex}"


@pytest.fixture
def backend() -> str:
    """Return the configured integration backend."""
    selected = os.getenv("INTEGRATION_BACKEND", "sqlite")
    if selected not in {"sqlite", "postgres"}:
        raise pytest.UsageError(
            "INTEGRATION_BACKEND must be either 'sqlite' or 'postgres'."
        )
    return selected


@pytest.fixture
def graph_store_url() -> str:
    """Return the graph store URL selected by INTEGRATION_GRAPH_BACKEND."""
    selected = os.getenv("INTEGRATION_GRAPH_BACKEND", "falkordb")
    if selected == "falkordb":
        return falkordb_url()
    if selected == "neo4j":
        return neo4j_test_url()
    raise pytest.UsageError(
        "INTEGRATION_GRAPH_BACKEND must be either 'falkordb' or 'neo4j'."
    )


@pytest.fixture
def settings(
    tmp_path: Path, backend: str, graph_store_url: str
) -> Iterator[MemorySettings]:
    """Give the test an isolated database for its selected backend."""
    if backend == "postgres":
        base_url = os.getenv(
            "INTEGRATION_POSTGRES_URL",
            "postgresql://memory:memorytest123@localhost:15433/memory",
        )
        with postgres_schema(base_url, f"test_{uuid4().hex}") as state_url:
            yield MemorySettings(
                data_dir=tmp_path,
                state_url=state_url,
                graph_url=graph_store_url,
                _env_file=None,
            )
        return
    yield MemorySettings(
        data_dir=tmp_path,
        graph_url=graph_store_url,
        _env_file=None,
    )


@pytest.fixture
def embedder(request: pytest.FixtureRequest) -> RecordedEmbedder:
    """Return vectors recorded for the requesting integration test."""
    module = request.node.module.__name__.split(".")[-1]
    path = (
        Path(__file__).parent
        / "fixtures"
        / "recordings"
        / module
        / f"{request.node.name}.json"
    )
    return RecordedEmbedder(path)


def _test_name(request: pytest.FixtureRequest) -> tuple[str, str]:
    """Return the module and test names used to locate a recording file."""
    module = request.module.__name__.rsplit(".", 1)[-1]
    return module, request.node.name.split("[", 1)[0]


@pytest.fixture
def search_embedder(request: pytest.FixtureRequest) -> RecordedEmbedder:
    """Return the recorded vectors for one search test."""
    module, test = _test_name(request)
    return RecordedEmbedder(recording_path(module, test), dimensions=384)


@pytest.fixture
def recorded_cross_encoder(request: pytest.FixtureRequest) -> RecordedCrossEncoder:
    """Return the recorded cross-encoder scores for one search test."""
    module, test = _test_name(request)
    return RecordedCrossEncoder(recording_path(module, f"{test}_cross_encoder"))


@pytest.fixture
async def memory_factory(
    tenant: str, settings: MemorySettings
) -> AsyncIterator[Callable[..., Any]]:
    """Create clients on the test's database and close them after the test."""
    async with AsyncExitStack() as stack:

        async def create(tenant: str = tenant, **kwargs: Any) -> AsyncMemory:
            kwargs.setdefault("settings", settings)
            return await stack.enter_async_context(AsyncMemory(tenant, **kwargs))

        yield create


@pytest.fixture
async def memory(
    memory_factory: Callable[..., Any],
) -> AsyncMemory:
    """Create a client for the test tenant."""
    return await memory_factory()


@pytest.fixture
def seed_task(settings: MemorySettings) -> Callable[..., Any]:
    """Insert tasks via the memory store for API read tests."""

    async def seed(
        tenant: str,
        *,
        status: TaskStatus,
        type: str,  # noqa: A002
    ) -> Task:
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            task = await memory_store.write(
                lambda transaction: transaction.insert_task(tenant, None, type, {})
            )
            if status == "pending":
                return task
            with StateDatabase(settings) as connection:
                connection.execute(
                    "UPDATE tasks SET status = ? WHERE tenant = ? AND uuid = ?",
                    (status, tenant, task.uuid),
                )
            updated = await memory_store.read(
                lambda transaction: transaction.get_task(tenant, task.uuid)
            )
            if updated is None:
                raise RuntimeError("Seeded task disappeared.")
            return updated
        finally:
            await memory_store.close()

    return seed
