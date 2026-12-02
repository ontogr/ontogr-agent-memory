"""Async entry point for tenant-scoped memory operations."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from types import TracebackType

from pydantic_ai.models import Model
from typing_extensions import Self

from ontogr_mem.access.authorizer import Authorizer, GuardedNamespace
from ontogr_mem.access.principal import Principal
from ontogr_mem.api.claims import Claims
from ontogr_mem.api.context import Context, ContextBuilder
from ontogr_mem.api.data import Data
from ontogr_mem.api.documents import Documents
from ontogr_mem.api.edges import Edges
from ontogr_mem.api.episodes import Episodes
from ontogr_mem.api.feedback import Feedback
from ontogr_mem.api.graphs import GraphKeyResolver, Graphs
from ontogr_mem.api.instructions import Instructions
from ontogr_mem.api.lessons import Lessons
from ontogr_mem.api.nodes import Nodes
from ontogr_mem.api.ontology import Ontologies
from ontogr_mem.api.policy import Policies, PolicyService
from ontogr_mem.api.privacy import Privacy
from ontogr_mem.api.review import ExplanationService, Reviews
from ontogr_mem.api.search import Search
from ontogr_mem.api.tasks import Tasks
from ontogr_mem.api.users import Users
from ontogr_mem.api.validation import ListQueryValidator
from ontogr_mem.context.instructions import InstructionsService
from ontogr_mem.errors import ConfigurationError, InvalidIdentifierError
from ontogr_mem.governance.calibration import CalibrationService
from ontogr_mem.governance.consolidation import ConsolidationService
from ontogr_mem.governance.export import TenantExporter
from ontogr_mem.governance.reflection import ReflectionService
from ontogr_mem.governance.tenant_clear import TenantClearService
from ontogr_mem.inference.ports import CrossEncoder, Embedder
from ontogr_mem.ingestion.delete_writes import (
    DeletionWriteService,
)
from ontogr_mem.ingestion.merging import MergeService
from ontogr_mem.ingestion.update_writes import GraphUpdateService
from ontogr_mem.ingestion.worker import TaskWorker
from ontogr_mem.observability import Tracer
from ontogr_mem.ontology import OntologyService
from ontogr_mem.privacy.document_erasure import DocumentErasure
from ontogr_mem.privacy.erasure import ErasureExtension, ErasureService
from ontogr_mem.projection.ports import Projection
from ontogr_mem.projection.projector import OutboxProjector
from ontogr_mem.search.visibility import FactVisibility
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.service.task_processors import TaskProcessorFactory
from ontogr_mem.settings import MemorySettings
from ontogr_mem.tenant import InvalidTenantError, validate_tenant_id


class AsyncMemory:
    """Open memory for one tenant.

    Attributes:
        user: Create, find, and update users.
        graph: Manage standalone and user graphs and their records.
        task: Read and wait for background tasks.
        context: Manage context templates.
        instructions: Read and write default instructions.
        ontology: Read and write the tenant's default ontology.
        policy: Read and change authority policies.
        privacy: Plan and execute erasure operations.
        data: Read statistics and export or clear the tenant's data.

    When a principal is given, every public method of every namespace requires
    one grant on this client's tenant, and a refused call raises NotFoundError.
    Without a principal the client has full rights in its tenant.
    """

    def __init__(
        self,
        tenant: str,
        *,
        llm: Model | None = None,
        small_llm: Model | None = None,
        embedder: Embedder | None = None,
        cross_encoder: CrossEncoder | None = None,
        settings: MemorySettings | None = None,
        run_worker: bool = True,
        worker_concurrency: int = 4,
        principal: Principal | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        """Validate the tenant, then open its memory store and optional projection."""
        try:
            validate_tenant_id(tenant)
        except (InvalidTenantError, TypeError) as error:
            raise InvalidIdentifierError(
                "Use 1 to 60 ASCII letters, digits, hyphens, or underscores.", "tenant"
            ) from error
        if worker_concurrency < 1:
            raise ConfigurationError(
                "Expected at least one worker.", "worker_concurrency"
            )
        self._tenant = tenant
        configuration = settings or MemorySettings()
        bootstrap = ServiceBootstrap(configuration)
        models = bootstrap.models(
            embedder=embedder,
            llm=llm,
            small_llm=small_llm,
            cross_encoder=cross_encoder,
            tracer=tracer,
        )
        self._embedder = models.embedder
        self._llm = models.llm
        self._small_llm = models.small_llm
        self._cross_encoder = cross_encoder or models.cross_encoder
        self._memory_store = bootstrap.memory_store(
            worker_concurrency=worker_concurrency
        )

        self._projection: Projection | None = None
        self._close_projection: Callable[[], Awaitable[None]] | None = None
        if models.embedder is not None:
            self._projection, self._close_projection = bootstrap.projection(
                models.embedder
            )
        if models.embedder is not None:
            self._search_index, self._close_search_index = bootstrap.search_index()
        else:
            self._search_index, self._close_search_index = None, None
        search = Search(
            self._memory_store,
            tenant,
            index=self._search_index,
            embedder=self._embedder,
            cross_encoder=self._cross_encoder,
        )

        keys = GraphKeyResolver(tenant)
        queries = ListQueryValidator()
        instructions = InstructionsService(self._memory_store)
        projector = (
            OutboxProjector(self._memory_store, self._projection)
            if self._projection is not None
            else None
        )
        updates = GraphUpdateService(self._memory_store, projector)
        deletions = DeletionWriteService(self._memory_store, tenant)
        context_builder = ContextBuilder(
            self._memory_store, keys, search, self._cross_encoder
        )
        ontology = OntologyService(self._memory_store, self._projection)
        visibility = FactVisibility()
        policies = PolicyService(self._memory_store, tenant, keys=keys)
        explanations = ExplanationService(
            self._memory_store, tenant, keys=keys, queries=queries
        )
        reviews = Reviews(self._memory_store, tenant, keys=keys, queries=queries)
        self.user = Users(
            self._memory_store,
            tenant,
            instructions=instructions,
            projection=self._projection,
            embedder=self._embedder,
            deletions=deletions,
        )
        self.graph = Graphs(
            self._memory_store,
            tenant,
            keys=keys,
            node=Nodes(
                self._memory_store,
                tenant,
                keys=keys,
                queries=queries,
                search=search,
                projection=self._projection,
                embedder=self._embedder,
                merges=MergeService(self._memory_store, tenant),
                updates=updates,
                deletions=deletions,
            ),
            edge=Edges(
                self._memory_store,
                tenant,
                keys=keys,
                queries=queries,
                visibility=visibility,
                explanations=explanations,
                projection=self._projection,
                embedder=self._embedder,
                updates=updates,
                deletions=deletions,
            ),
            episode=Episodes(
                self._memory_store,
                tenant,
                keys=keys,
                queries=queries,
                llm=self._llm,
                embedder=self._embedder,
                updates=updates,
                deletions=deletions,
            ),
            claim=Claims(self._memory_store, tenant, keys=keys, queries=queries),
            document=Documents(
                self._memory_store,
                tenant,
                keys=keys,
                llm=self._llm,
                embedder=self._embedder,
            ),
            review=reviews,
            feedback=Feedback(self._memory_store, tenant, keys=keys),
            consolidation=ConsolidationService(self._memory_store, tenant, keys=keys),
            reflection=ReflectionService(self._memory_store, tenant, keys=keys),
            lesson=Lessons(self._memory_store, tenant, keys=keys, queries=queries),
            instructions=instructions,
            ontology=ontology,
            search=search,
            context=context_builder,
            projection=self._projection,
            embedder=self._embedder,
            deletions=deletions,
        )
        self.task = Tasks(self._memory_store, tenant)
        self.context = Context(self._memory_store, tenant)
        self.instructions = Instructions(tenant, service=instructions)
        self.ontology = Ontologies(tenant, service=ontology)
        self.policy = Policies(
            service=policies,
            calibration=CalibrationService(
                self._memory_store, policies, tenant, keys=keys
            ),
        )
        self.data = Data(
            tenant,
            self._memory_store,
            clear=TenantClearService(self._memory_store, tenant),
            exporter=TenantExporter(self._memory_store, tenant),
        )
        self.privacy = Privacy(
            tenant,
            ErasureService(
                self._memory_store,
                tenant,
                self._projection,
                extensions=self._erasure_extensions(),
            ),
        )

        self._worker = (
            self._build_worker(worker_concurrency, tracer) if run_worker else None
        )
        self._worker_task: asyncio.Task[None] | None = None
        if principal is not None:
            self._guard_namespaces(principal)

    async def __aenter__(self) -> Self:
        """Start the task worker when models are configured and return the client."""
        if self._worker is not None:
            self._worker_task = asyncio.create_task(self._worker.run())
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the client when the context ends."""
        await self.close()

    async def close(self) -> None:
        """Stop the worker and release the projection and memory store connections.

        A worker that failed before close was called raises its error after the
        connections are released.
        """
        try:
            if self._worker_task is not None:
                self._worker_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._worker_task
                self._worker_task = None
        finally:
            if self._close_search_index is not None:
                await self._close_search_index()
            if self._close_projection is not None:
                await self._close_projection()
                self._close_projection = None
            await self._memory_store.close()

    def _guard_namespaces(self, principal: Principal) -> None:
        """Wrap every public namespace so each call checks the principal's grant."""
        authorizer = Authorizer(self._memory_store)
        for name, value in list(vars(self).items()):
            if name.startswith("_"):
                continue
            if not type(value).__module__.startswith("ontogr_mem.api."):
                continue
            setattr(
                self,
                name,
                GuardedNamespace(
                    value,
                    name,
                    principal=principal,
                    tenant=self._tenant,
                    authorizer=authorizer,
                ),
            )

    def _erasure_extensions(self) -> list[ErasureExtension]:
        """Return stores that erase their own records alongside the memory store."""
        return [DocumentErasure()]

    def _build_worker(
        self, concurrency: int, tracer: Tracer | None
    ) -> TaskWorker | None:
        """Build the worker for the task types the configured models can run."""
        if self._projection is None or self._embedder is None:
            return None
        processors = TaskProcessorFactory(
            self._memory_store,
            self._projection,
            embedder=self._embedder,
            llm=self._llm,
            small_llm=self._small_llm,
        ).build()
        return TaskWorker(
            self._memory_store,
            processors,
            tenant=self._tenant,
            concurrency=concurrency,
            tracer=tracer,
        )
