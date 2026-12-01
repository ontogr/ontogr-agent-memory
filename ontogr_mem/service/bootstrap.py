"""Settings and construction helpers for the memory service."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote
from uuid import uuid4

from pydantic import Field, SecretStr, field_validator
from pydantic_ai import ConcurrencyLimiter
from pydantic_ai.models import Model
from pydantic_settings import BaseSettings, SettingsConfigDict

from ontogr_mem.combined_extraction.settings import ExtractionSettings
from ontogr_mem.data_models.clock import Clock, SystemClock
from ontogr_mem.errors import ConfigurationError, StoreInUseError
from ontogr_mem.graphstore.errors import DatabaseUnavailableError
from ontogr_mem.graphstore.protocol import GraphStore
from ontogr_mem.inference.embedders import EmbedderFactory
from ontogr_mem.inference.language_models import LanguageModelFactory
from ontogr_mem.inference.ports import CrossEncoder, Embedder
from ontogr_mem.llm import RoleModels, build_models
from ontogr_mem.memory_store.ports import MemoryStore
from ontogr_mem.observability import NoOpTracer, Tracer
from ontogr_mem.ontology.declaration import OntologyDeclaration
from ontogr_mem.paths import ensure_directory
from ontogr_mem.projection.ports import Projection
from ontogr_mem.relational_store import (
    OperationStore,
    SqliteOperationStore,
    StateSettings,
    StateStore,
    open_state_store,
)
from ontogr_mem.relational_store.audit import AuditLog
from ontogr_mem.relational_store.engine import pg_pool, sqlite_shared_connection
from ontogr_mem.relational_store.memory.audit import MemoryAuditLog
from ontogr_mem.relational_store.postgres.audit import PostgresAuditLog
from ontogr_mem.relational_store.postgres.operations import PostgresOperationStore
from ontogr_mem.relational_store.schema.runner import ensure_postgres_schema
from ontogr_mem.relational_store.sqlite.audit import SqliteAuditLog
from ontogr_mem.resolution.config import ResolverSettings
from ontogr_mem.resolution.policy import ResolutionPolicy
from ontogr_mem.retrieval.settings import RetrievalSettings
from ontogr_mem.search.ports import SearchIndex
from ontogr_mem.server.lock import ServerLock
from ontogr_mem.service.access.audit_sink import AuditSink, ChainedAuditSink
from ontogr_mem.service.access.authz import Authorizer
from ontogr_mem.service.dependencies import ServiceDeps
from ontogr_mem.service.forget.confirm import ConfirmTokens
from ontogr_mem.service.forget.workflow import EraseWorkflow
from ontogr_mem.service.limits import CallerRateLimiter
from ontogr_mem.service.memory_service import MemoryService
from ontogr_mem.service.runtime import TenantRuntime, build_tenant_runtime
from ontogr_mem.service.tenants import StoresFactory, TenantRuntimeCache
from ontogr_mem.settings import MemorySettings
from ontogr_mem.store_urls import (
    DEFAULT_GRAPH_URL,
    FalkorTarget,
    Neo4jTarget,
    PostgresTarget,
    SqliteTarget,
    parse_graph_url,
    parse_state_url,
)
from ontogr_mem.temporal.settings import ClosureSettings
from ontogr_mem.tenant_stores import TenantStores
from ontogr_mem.vectorstore.errors import EmbedderUnavailableError
from ontogr_mem.vectorstore.source import EmbedderSource


@dataclass(slots=True)
class ServiceRuntime:
    """The service owned by ``open_service``."""

    service: MemoryService


class ServiceSettings(BaseSettings):
    """Configure the service graph URL."""

    model_config = SettingsConfigDict(
        env_prefix="MEMORY_GRAPH_",
        env_file=".env",
        extra="ignore",
        frozen=True,
        validate_by_name=True,
        validate_by_alias=True,
    )

    graph_url: SecretStr = Field(
        default=SecretStr(DEFAULT_GRAPH_URL),
        validation_alias="MEMORY_GRAPH_URL",
    )

    @field_validator("graph_url")
    @classmethod
    def validate_graph_url(cls, value: SecretStr) -> SecretStr:
        """Reject unsupported graph store URLs."""
        parse_graph_url(value.get_secret_value())
        return value


async def build_service(
    settings: ServiceSettings,
    *,
    state: StateStore,
    stores_factory: StoresFactory,
    authorizer: Authorizer,
    operations: OperationStore,
    clock: Clock,
    models: RoleModels,
    embedder: EmbedderSource,
    policy: ResolutionPolicy,
    resolver_settings: ResolverSettings,
    retrieval_settings: RetrievalSettings,
    extraction_settings: ExtractionSettings | None = None,
    closure_settings: ClosureSettings | None = None,
    limiter: CallerRateLimiter,
    max_attempts: int = 3,
    heartbeat_seconds: float | None = None,
    tracer: Tracer | None = None,
    ontology: OntologyDeclaration | None = None,
    ontology_tenant: str | None = None,
    audit_log: AuditLog | None = None,
    confirm_tokens: ConfirmTokens | None = None,
    drop_graph: Callable[[str], Awaitable[None]] | None = None,
) -> MemoryService:
    """Build the service from settings and caller-owned dependencies.

    The caller must inject ``authorizer`` and ``operations``. The service needs
    access checks and operation records, and transient defaults for them here
    could discard state.

    Args:
        settings: Tenant graph backend.
        state: Shared job and erase state store.
        stores_factory: Opens the configured backend's stores for each Tenant.
        authorizer: Checks grants and records access decisions.
        operations: Persists service operation rows.
        clock: Time source shared by service components.
        embedder: Client used by Tenant vector stores.
        policy: Entity resolution policy.
        resolver_settings: Entity resolver configuration.
        retrieval_settings: Retrieval configuration.
        extraction_settings: Combined or two-pass extraction configuration.
        closure_settings: Configuration for the temporal closure step.
        limiter: Per-principal read and write limiter.
        models: Caller-owned process-wide model pool. The caller closes it.
        ontology: Declaration applied when a tenant opens.
        ontology_tenant: Limit the declaration to this tenant when supplied.
        max_attempts: Maximum attempts for each queued job.
        heartbeat_seconds: Optional interval for renewing shared-state leases.
        tracer: Optional tracer for service and embedding spans. PydanticAI model
            spans use caller-owned instrumentation.
        audit_log: Optional audit chain for service operations.
        confirm_tokens: Optional signer for forget confirmation tokens.
        drop_graph: Graph cleanup callback that erases one Tenant's graph.

    Returns:
        The configured memory service.

    Raises:
        ValueError: If no graph cleanup callback is given.
    """
    if drop_graph is None:
        raise ValueError("a graph cleanup callback is required")

    selected_tracer = tracer or NoOpTracer()

    async def runtime_factory(tenant_id: str) -> TenantRuntime:
        stores = await stores_factory(tenant_id, embedder, tracer=selected_tracer)
        return build_tenant_runtime(
            stores,
            models=models,
            clock=clock,
            policy=policy,
            resolver_settings=resolver_settings,
            retrieval_settings=retrieval_settings,
            extraction_settings=extraction_settings,
            closure_settings=closure_settings,
        )

    tenants = TenantRuntimeCache(
        runtime_factory,
        state,
        authorizer,
        ontology=ontology,
        ontology_tenant=ontology_tenant,
    )
    workflow = EraseWorkflow(
        state,
        tenants.get_or_create,
        clock,
        drop_graph=drop_graph,
        delete_tenant_jobs=state.delete_tenant,
    )
    return MemoryService(
        ServiceDeps(
            tenants=tenants,
            state=state,
            operations=operations,
            clock=clock,
            models=models,
            backend=parse_graph_url(settings.graph_url.get_secret_value()).backend,
            limiter=limiter,
            max_attempts=max_attempts,
            heartbeat_seconds=heartbeat_seconds,
            tracer=selected_tracer,
            audit_log=audit_log or MemoryAuditLog(clock),
            confirm_tokens=confirm_tokens or ConfirmTokens(None, clock),
            workflow=workflow,
        )
    )


@asynccontextmanager
async def open_service(
    settings: ServiceSettings | None = None,
    *,
    state_settings: StateSettings | None = None,
    stores_factory: StoresFactory | None = None,
    drop_graph: Callable[[str], Awaitable[None]] | None = None,
    clock: Clock | None = None,
    models: RoleModels | None = None,
    embedder: EmbedderSource,
    policy: ResolutionPolicy | None = None,
    resolver_settings: ResolverSettings | None = None,
    retrieval_settings: RetrievalSettings | None = None,
    extraction_settings: ExtractionSettings | None = None,
    closure_settings: ClosureSettings | None = None,
    limiter: CallerRateLimiter | None = None,
    max_attempts: int = 3,
    tracer: Tracer | None = None,
    ontology: OntologyDeclaration | None = None,
    ontology_tenant: str | None = None,
    start_jobs: bool = True,
) -> AsyncGenerator[ServiceRuntime, None]:
    """Open, start, and own the service resources for one process lifetime.

    Args:
        settings: Tenant graph backend.
        state_settings: Durable job and erase-journal configuration.
        stores_factory: Optional tenant-store factory override. When set, the
            caller must also pass ``drop_graph``.
        drop_graph: Graph cleanup callback for ``stores_factory``. Ignored
            when the configured backend opens the stores.
        clock: Shared time source; defaults to the system clock.
        models: Process-wide model pool. When omitted, the pool is built from
            the environment and its HTTP clients are closed when the context
            exits. A pool passed in stays owned by the caller.
        embedder: Client used by tenant vector stores.
        policy: Entity resolution policy.
        resolver_settings: Entity resolution settings.
        retrieval_settings: Retrieval settings.
        extraction_settings: Combined or two-pass extraction configuration.
        closure_settings: Configuration for the temporal closure step.
        limiter: Request limiter; defaults to the standard service limits.
        ontology: Declaration applied when a tenant opens.
        ontology_tenant: Limit the declaration to this tenant when supplied.
        max_attempts: Maximum attempts for queued jobs.
        start_jobs: Recover pending work and start the job runner when true.
        tracer: Optional tracer for service and embedding spans. PydanticAI model
            spans use caller-owned instrumentation.

    Yields:
        A service runtime. The runtime and its stores are closed
        when the context exits.

    Raises:
        ValueError: If ``stores_factory`` is given without ``drop_graph``.
    """
    service_settings = settings or ServiceSettings()
    selected_state = state_settings or StateSettings()
    selected_clock = clock or SystemClock()
    owner_id = uuid4().hex

    async with AsyncExitStack() as resources:
        selected_models = models if models is not None else build_models()
        if models is None:
            resources.push_async_callback(selected_models.aclose)

        state = await open_state_store(
            selected_state, owner_id=owner_id, clock=selected_clock
        )
        resources.push_async_callback(state.close)

        selected_stores_factory = stores_factory
        if selected_stores_factory is None:
            graph_store, selected_stores_factory = _graph_stores(
                parse_graph_url(service_settings.graph_url.get_secret_value())
            )
            resources.push_async_callback(graph_store.close)
            drop_graph = graph_store.erase_tenant

        state_target = parse_state_url(selected_state.url.get_secret_value())
        if isinstance(state_target, SqliteTarget):
            operations, audit_log, audit_sink = await _sqlite_audit(
                state_target, selected_clock
            )
        else:
            operations, audit_log, audit_sink = await _postgres_audit(
                state_target,
                selected_clock,
                owner_id=owner_id,
                lease_seconds=selected_state.lease_seconds,
            )

        authorizer = Authorizer(audit_sink, selected_clock, tracer=tracer)
        service = await build_service(
            service_settings,
            state=state,
            stores_factory=selected_stores_factory,
            authorizer=authorizer,
            operations=operations,
            clock=selected_clock,
            models=selected_models,
            embedder=embedder,
            policy=policy or ResolutionPolicy(),
            resolver_settings=resolver_settings or ResolverSettings(),
            retrieval_settings=retrieval_settings or RetrievalSettings(),
            extraction_settings=extraction_settings or ExtractionSettings(),
            closure_settings=closure_settings or ClosureSettings(),
            limiter=limiter or CallerRateLimiter(),
            max_attempts=max_attempts,
            heartbeat_seconds=(
                selected_state.heartbeat_seconds
                if isinstance(state_target, PostgresTarget)
                else None
            ),
            tracer=tracer,
            ontology=ontology,
            ontology_tenant=ontology_tenant,
            audit_log=audit_log,
            confirm_tokens=ConfirmTokens(None, selected_clock),
            drop_graph=drop_graph,
        )
        # Registered after the model clients so jobs stop before they close.
        resources.push_async_callback(service.stop)
        if start_jobs:
            await service.start()
        yield ServiceRuntime(service=service)


@asynccontextmanager
async def clear_session(tenant: str) -> AsyncGenerator[MemoryService, None]:
    """Open state for a tenant clear while excluding the local server."""
    state_settings = StateSettings()
    state_target = parse_state_url(state_settings.url.get_secret_value())
    lock: ServerLock | None = None
    if isinstance(state_target, SqliteTarget):
        lock = ServerLock(Path(f"{state_target.path}.lock"))
        try:
            lock.acquire()
        except OSError as error:
            message = "Stop the server first: ontogr-mem server stop."
            raise StoreInUseError(message) from error

    async def unavailable_embedder():
        raise EmbedderUnavailableError(
            "Embedding is unavailable during tenant clear",
            hint="Tenant clear does not require embeddings.",
        )

    try:
        async with open_service(
            state_settings=state_settings,
            embedder=EmbedderSource(unavailable_embedder),
            start_jobs=False,
        ) as runtime:
            yield runtime.service
    finally:
        if lock is not None:
            lock.release()


@asynccontextmanager
async def open_graph_store(
    settings: ServiceSettings | None = None,
) -> AsyncGenerator[GraphStore, None]:
    """Open only the configured graph store, without touching service state."""
    service_settings = settings or ServiceSettings()
    target = parse_graph_url(service_settings.graph_url.get_secret_value())
    graph_store, _ = _graph_stores(target)
    try:
        yield graph_store
    finally:
        await graph_store.close()


def _graph_stores_factory(
    store: GraphStore,
    *,
    tenant_keyed: bool,
) -> tuple[GraphStore, StoresFactory]:
    """Build tenant stores over a process-owned graph adapter."""
    from ontogr_mem.graphstore.tenant_stacks import graph_stores

    async def create_stores(
        tenant_id: str,
        embedder: EmbedderSource,
        *,
        tracer: Tracer | None = None,
    ) -> TenantStores:
        return await graph_stores(
            store,
            tenant_id,
            embedder,
            tenant_keyed=tenant_keyed,
            tracer=tracer,
        )

    return store, create_stores


def _graph_stores(
    target: FalkorTarget | Neo4jTarget,
) -> tuple[GraphStore, StoresFactory]:
    """Build the graph adapter selected by its parsed connection target."""
    if isinstance(target, FalkorTarget):
        return _falkordb_stores(target)
    return _neo4j_stores(target)


def _falkordb_stores(target: FalkorTarget) -> tuple[GraphStore, StoresFactory]:
    """Open the FalkorDB adapter with one graph per tenant."""
    from ontogr_mem.graphstore.falkordb import FalkorDBGraphStore

    return _graph_stores_factory(FalkorDBGraphStore(target=target), tenant_keyed=False)


def _neo4j_stores(target: Neo4jTarget) -> tuple[GraphStore, StoresFactory]:
    """Open the Neo4j adapter with tenant-keyed graph rows."""
    from ontogr_mem.graphstore.neo4j import Neo4jGraphStore

    return _graph_stores_factory(Neo4jGraphStore(target=target), tenant_keyed=True)


async def _sqlite_audit(
    target: SqliteTarget,
    clock: Clock,
) -> tuple[OperationStore, AuditLog, AuditSink]:
    """Share one process-wide SQLite connection for operation and audit rows."""
    path = Path(target.path).expanduser()
    ensure_directory(path.parent)
    connection = sqlite_shared_connection(str(path))
    audit_log = SqliteAuditLog(connection, clock)
    return (
        SqliteOperationStore(connection, clock),
        audit_log,
        ChainedAuditSink(audit_log),
    )


async def _postgres_audit(
    target: PostgresTarget,
    clock: Clock,
    *,
    owner_id: str,
    lease_seconds: float,
) -> tuple[OperationStore, AuditLog, AuditSink]:
    """Share one process-wide pool for operation and chained audit rows."""
    pool = await pg_pool(target.dsn.get_secret_value())
    await ensure_postgres_schema(pool)
    operations = PostgresOperationStore(
        pool, clock, owner_id=owner_id, lease_seconds=lease_seconds
    )
    await operations.mark_interrupted_runs()
    audit_log = PostgresAuditLog(pool, clock)
    return operations, audit_log, ChainedAuditSink(audit_log)


@dataclass(frozen=True, slots=True)
class ModelSet:
    """Models available to a memory client or a worker."""

    embedder: Embedder | None
    llm: Model | None
    small_llm: Model | None
    cross_encoder: CrossEncoder | None


class ServiceBootstrap:
    """Build storage and inference adapters from one client configuration."""

    def __init__(self, settings: MemorySettings) -> None:
        """Store the settings shared by every adapter this class builds.

        Args:
            settings: Client configuration for the storage and model adapters.
        """
        self._settings = settings

    def memory_store(self, *, worker_concurrency: int = 4) -> MemoryStore:
        """Open the configured SQLite or PostgreSQL memory store."""
        url = self._settings.state_url
        if url.startswith("sqlite:///") and url != "sqlite:///":
            from ontogr_mem.relational_store.sqlite.memory_store import (
                SqliteMemoryStore,
            )

            database_path = Path(unquote(url.split("///", maxsplit=1)[1])).expanduser()
            return SqliteMemoryStore(database_path)
        if url.startswith(("postgres://", "postgresql://")):
            try:
                from ontogr_mem.relational_store.postgres.memory_store import (
                    PostgresMemoryStore,
                )
            except ImportError as error:
                raise ConfigurationError("Install the postgres extra.") from error
            return PostgresMemoryStore(url, worker_concurrency=worker_concurrency)
        raise ConfigurationError(
            "Expected a sqlite:/// or postgresql:// URL.", "state_url"
        )

    def models(
        self,
        *,
        embedder: Embedder | None = None,
        llm: Model | None = None,
        small_llm: Model | None = None,
        cross_encoder: CrossEncoder | None = None,
    ) -> ModelSet:
        """Use caller-supplied models first and build configured defaults."""
        settings = self._settings
        if embedder is None and settings.embedding_provider is not None:
            try:
                embedder = EmbedderFactory.build(settings)
            except ImportError as error:
                raise ConfigurationError("Install the fastembed extra.") from error
        limiter = (
            ConcurrencyLimiter(settings.llm_max_concurrency, name="memory-llm")
            if settings.llm_max_concurrency is not None
            else None
        )
        if llm is None and settings.llm_model:
            llm = LanguageModelFactory.build(settings, limiter=limiter)
        elif llm is not None:
            llm = LanguageModelFactory.configure(llm, settings, limiter=limiter)
        if small_llm is None and settings.llm_small_model:
            small_llm = LanguageModelFactory.build(
                settings, model_name=settings.llm_small_model, limiter=limiter
            )
        elif small_llm is not None:
            small_llm = LanguageModelFactory.configure(
                small_llm, settings, limiter=limiter
            )
        if cross_encoder is None and settings.reranker_model:
            try:
                from ontogr_mem.inference.reranker import FastEmbedCrossEncoder

                cross_encoder = FastEmbedCrossEncoder(settings.reranker_model)
            except ImportError as error:
                raise ConfigurationError("Install the fastembed extra.") from error
        return ModelSet(
            embedder=embedder,
            llm=llm,
            small_llm=small_llm or llm,
            cross_encoder=cross_encoder,
        )

    def projection(
        self, embedder: Embedder
    ) -> tuple[Projection, Callable[[], Awaitable[None]]]:
        """Build the FalkorDB projection and return its connection cleanup."""
        try:
            from ontogr_mem.graphstore.falkordb.driver import FalkorDriver
            from ontogr_mem.graphstore.falkordb.projection import FalkorProjection
        except ImportError as error:
            raise ConfigurationError("Install the falkordb extra.") from error

        driver = FalkorDriver.from_url(self._settings.graph_url)
        return FalkorProjection(driver, model=embedder.model_name), driver.close

    def search_index(self) -> tuple[SearchIndex, Callable[[], Awaitable[None]]]:
        """Build the projection search adapter and return its cleanup."""
        try:
            from ontogr_mem.graphstore.falkordb.driver import FalkorDriver
            from ontogr_mem.graphstore.falkordb.search import FalkorSearchIndex
        except ImportError as error:
            raise ConfigurationError("Install the falkordb extra.") from error

        driver = FalkorDriver.from_url(self._settings.graph_url)
        return FalkorSearchIndex(driver), driver.close

    async def check_graph(self) -> str | None:
        """Ping the configured graph backend once and close it.

        The ping waits at most three seconds.

        Returns:
            None when the backend answers. Otherwise the class name of the error
            that stopped the check. The result never contains the graph URL.
        """
        target = parse_graph_url(self._settings.graph_url)
        try:
            graph_store, _ = _graph_stores(target)
            try:
                health = await asyncio.wait_for(graph_store.health(), timeout=3)
            finally:
                await graph_store.close()
        except Exception as error:
            return type(error).__name__
        if health.ok:
            return None
        return DatabaseUnavailableError.__name__
