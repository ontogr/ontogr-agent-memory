"""The async service boundary for tenant-scoped memory verbs."""

import asyncio
from collections.abc import Sequence
from datetime import datetime

from ontogr_mem.export import TenantExport
from ontogr_mem.relational_store import (
    OperationRecord,
)
from ontogr_mem.relational_store.audit import (
    AuditRow,
)
from ontogr_mem.retrieval.neighbourhood import Neighbourhood
from ontogr_mem.service.contracts import (
    AddMemory,
    ConsolidateMemory,
    EntityPage,
    EntityView,
    EpisodePage,
    GetEntity,
    GetOntology,
    InvalidateMemory,
    JobView,
    ListEntities,
    ListEpisodes,
    ListStaleEpisodes,
    MemoryContext,
    MemoryFeedback,
    OntologyView,
    SearchMemory,
    StaleEpisodePage,
    StatusOut,
    UpdateMemory,
    WriteReceipt,
)
from ontogr_mem.service.dependencies import ServiceDeps
from ontogr_mem.service.jobs import ServiceJobs
from ontogr_mem.service.operation_context import OperationRecorder
from ontogr_mem.service.principal import Principal
from ontogr_mem.service.queries import ServiceQueries
from ontogr_mem.summaries import EntityCard
from ontogr_mem.temporal.lineage import FactHistory
from ontogr_mem.temporal.report import Outcome


class MemoryService:
    """Async facade over tenant reads, queued writes, and resumable removal."""

    def __init__(self, deps: ServiceDeps) -> None:
        """Use dependencies assembled by the service bootstrap."""
        self._deps = deps
        self._write_lock = asyncio.Lock()
        recorder = OperationRecorder(deps.operations, deps.tracer)
        self._jobs = ServiceJobs(deps, recorder, self._write_lock)
        self._queries = ServiceQueries(deps, recorder)
        self._jobs.set_recovery_callback(self._recover_tenant)

    async def add_memory(
        self,
        principal: Principal,
        request: AddMemory,
        *,
        trace_id: str | None = None,
    ) -> WriteReceipt:
        """Authorize and queue a structured, text, or message memory write."""
        return await self._jobs.add_memory(principal, request, trace_id=trace_id)

    async def update_memory(
        self,
        principal: Principal,
        request: UpdateMemory,
        *,
        trace_id: str | None = None,
    ) -> WriteReceipt:
        """Authorize and queue a replacement for one current fact."""
        return await self._jobs.update_memory(principal, request, trace_id=trace_id)

    async def invalidate(
        self,
        principal: Principal,
        request: InvalidateMemory,
        *,
        trace_id: str | None = None,
    ) -> WriteReceipt:
        """Close a current fact while preserving its historical version."""
        return await self._jobs.invalidate(principal, request, trace_id=trace_id)

    async def search_memory(
        self,
        principal: Principal,
        request: SearchMemory,
        *,
        trace_id: str | None = None,
    ) -> MemoryContext:
        """Search one or more authorized tenants inline."""
        return await self._queries.search_memory(principal, request, trace_id=trace_id)

    async def get_entity(
        self,
        principal: Principal,
        request: GetEntity,
        *,
        trace_id: str | None = None,
    ) -> EntityView:
        """Read one canonical entity and its current or historical facts."""
        return await self._queries.get_entity(principal, request, trace_id=trace_id)

    async def list_episodes(
        self,
        principal: Principal,
        request: ListEpisodes,
        *,
        trace_id: str | None = None,
    ) -> EpisodePage:
        """Read one newest-first page of episode metadata."""
        return await self._queries.list_episodes(principal, request, trace_id=trace_id)

    async def list_entities(
        self,
        principal: Principal,
        request: ListEntities,
        *,
        trace_id: str | None = None,
    ) -> EntityPage:
        """List active entities in a tenant."""
        return await self._queries.list_entities(principal, request, trace_id=trace_id)

    async def get_ontology(
        self,
        principal: Principal,
        request: GetOntology,
        *,
        trace_id: str | None = None,
    ) -> OntologyView:
        """Read a tenant's ontology vocabulary."""
        return await self._queries.get_ontology(principal, request, trace_id=trace_id)

    async def stale_episodes(
        self,
        principal: Principal,
        request: ListStaleEpisodes,
        *,
        trace_id: str | None = None,
    ) -> StaleEpisodePage:
        """List episodes extracted under an older ontology version."""
        return await self._queries.stale_episodes(principal, request, trace_id=trace_id)

    async def memory_feedback(
        self, principal: Principal, request: MemoryFeedback
    ) -> dict[str, str | float | int]:
        """Record a caller rating for an entity or a fact's endpoints."""
        return await self._queries.memory_feedback(principal, request)

    async def consolidate_memory(
        self, principal: Principal, request: ConsolidateMemory
    ) -> WriteReceipt:
        """Authorize and queue a consolidation run for one tenant."""
        return await self._jobs.consolidate_memory(principal, request)

    async def history(
        self,
        principal: Principal,
        tenant_id: str,
        fact_id: str,
        *,
        valid_at: datetime | None = None,
        known_at: datetime | None = None,
    ) -> FactHistory:
        """Read every visible version of a fact's temporal slot."""
        return await self._queries.history(
            principal, tenant_id, fact_id, valid_at=valid_at, known_at=known_at
        )

    async def entity(
        self,
        principal: Principal,
        tenant_id: str,
        *,
        entity_id: str | None = None,
        name: str | None = None,
        include_history: bool = False,
        max_facts: int = 25,
    ) -> EntityCard:
        """Read an entity card and its latest visible fact versions."""
        return await self._queries.entity(
            principal,
            tenant_id,
            entity_id=entity_id,
            name=name,
            include_history=include_history,
            max_facts=max_facts,
        )

    async def graph(
        self,
        principal: Principal,
        tenant_id: str,
        *,
        seeds: Sequence[str] = (),
        query: str = "",
        depth: int = 2,
        max_nodes: int = 100,
        include_history: bool = False,
    ) -> Neighbourhood:
        """Read a bounded neighbourhood of facts visible to the tenant."""
        return await self._queries.graph(
            principal,
            tenant_id,
            seeds=seeds,
            query=query,
            depth=depth,
            max_nodes=max_nodes,
            include_history=include_history,
        )

    async def stats(self, principal: Principal, tenant_id: str) -> dict[str, object]:
        """Return tenant data counts and operation usage without creating a row."""
        return await self._queries.stats(principal, tenant_id)

    async def operations(
        self, principal: Principal, tenant_id: str, *, limit: int = 50
    ) -> list[OperationRecord]:
        """List recent operation rows without creating another row."""
        return await self._queries.operations(principal, tenant_id, limit=limit)

    async def audit_log(
        self, principal: Principal, tenant_id: str, *, limit: int = 100
    ) -> list[AuditRow]:
        """List recent tenant audit rows without creating another row."""
        return await self._queries.audit_log(principal, tenant_id, limit=limit)

    async def export(self, principal: Principal, tenant_id: str) -> TenantExport:
        """Export one tenant's memory and record its row counts in the audit log."""
        return await self._queries.export(principal, tenant_id)

    async def get_job(
        self, principal: Principal, job_id: str, *, trace_id: str | None = None
    ) -> JobView:
        """Read one job after checking its tenant grant."""
        return await self._jobs.get_job(principal, job_id, trace_id=trace_id)

    async def get_status(
        self, principal: Principal, *, trace_id: str | None = None
    ) -> StatusOut:
        """Report service availability and visible tenant job counts."""
        return await self._queries.get_status(principal, trace_id=trace_id)

    async def recover_all(self) -> int:
        """Finish pending temporal writes for every known tenant.

        Returns:
            The number of episodes recovered across all tenants.
        """
        tenant_ids = tuple(await self._deps.tenants.tenant_ids())
        episodes_recovered = 0
        for tenant_id in tenant_ids:
            recovered = await self._recover_tenant(tenant_id)
            if recovered is not None:
                episodes_recovered += recovered
        return episodes_recovered

    async def drain(self) -> None:
        """Wait until all queued tenant lanes finish."""
        return await self._jobs.drain()

    async def stop(self) -> None:
        """Stop active job lanes without closing injected stores."""
        return await self._jobs.stop()

    async def start(self) -> int:
        """Recover pending work, then start the job runner."""
        async with self._write_lock:
            await self._jobs.start_heartbeat()
            await self.recover_all()
            return await self._jobs.start()

    async def _recover_tenant(self, tenant_id: str) -> int | None:
        """Recover temporal episodes for one tenant when no worker owns a lease.

        Returns:
            The recovered episode count, or None when a live lease skipped recovery.
        """
        async with self._deps.state.tenant_lock(tenant_id):
            now = self._deps.clock.now()
            if await self._deps.state.live_lease_expires_at(tenant_id, now):
                return None
            runtime = await self._deps.tenants.get(tenant_id, create=True)
            ontology = await runtime.ontology.catalog()
            report = await runtime.engine(ontology, runtime.resolver.store).recover()
        return report.counts[Outcome.EPISODE_RECOVERED.value]
