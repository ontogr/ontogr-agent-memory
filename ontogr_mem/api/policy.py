"""Policy namespace: read stored versions and queue policy changes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ontogr_mem.api.validation import ListQueryValidator
from ontogr_mem.errors import StaleVersionError
from ontogr_mem.governance.calibration import CalibrationService
from ontogr_mem.ingestion.submission import WriteRequest
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import Page
from ontogr_mem.models.policy import (
    AuthorityPolicy,
    CalibrationReport,
    PolicyVersion,
)
from ontogr_mem.models.tasks import Task


if TYPE_CHECKING:
    from ontogr_mem.api.graphs import GraphKeyResolver


class PolicyService:
    """Resolve the policy that applies to a graph and queue policy changes."""

    def __init__(
        self, memory_store: MemoryStore, tenant: str, *, keys: GraphKeyResolver
    ) -> None:
        """Bind policy work to one tenant's memory store and graph resolver."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = keys
        self._queries = ListQueryValidator()

    def scope_version(
        self, transaction: MemoryStoreTransaction, graph_uuid: str
    ) -> PolicyVersion:
        """Return the stored version of one scope, or the built-in default."""
        return transaction.current_policy(
            self._tenant, graph_uuid
        ) or PolicyVersion.default(graph_uuid)

    def read_version(
        self, transaction: MemoryStoreTransaction, graph_uuid: str | None
    ) -> PolicyVersion:
        """Return the policy version in force for a tenant or graph."""
        if graph_uuid:
            key = self._keys.resolve(transaction, graph_uuid)
            local = transaction.current_policy(self._tenant, key.graph_uuid)
            if local is not None:
                return local
            inherited = transaction.current_policy(self._tenant, "")
            if inherited is not None:
                return inherited.model_copy(
                    update={"graph_uuid": key.graph_uuid, "inherited": True}
                )
            return PolicyVersion.default(key.graph_uuid)
        stored = transaction.current_policy(self._tenant, "")
        if stored is not None:
            return stored.model_copy(update={"inherited": False})
        return PolicyVersion.default()

    async def get(self, *, graph_uuid: str | None = None) -> PolicyVersion:
        """Read the policy version in force for one scope."""
        return await self._memory_store.read(
            lambda transaction: self.read_version(transaction, graph_uuid)
        )

    async def history(
        self,
        *,
        graph_uuid: str | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[PolicyVersion]:
        """Return one page of stored versions for a scope, oldest first."""
        self._queries.validate_list(page_size=page_size)

        def work(transaction: MemoryStoreTransaction) -> Page[PolicyVersion]:
            scope = (
                self._keys.resolve(transaction, graph_uuid).graph_uuid
                if graph_uuid
                else ""
            )
            return transaction.list_policies(
                self._tenant,
                scope,
                page_size=page_size,
                cursor=cursor,
            )

        return await self._memory_store.read(work)

    async def set(
        self,
        policy: AuthorityPolicy,
        *,
        actor: str,
        reason: str,
        expected_version: int,
        graph_uuid: str | None = None,
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue a policy change guarded by the scope's current version.

        Args:
            policy: Rank rules to store.
            actor: Caller that makes the change.
            reason: Explanation stored with the new version.
            expected_version: Version the caller believes is current.
            graph_uuid: Graph to override, or None for the tenant default.
            idempotency_key: Tenant-scoped key that collapses repeated requests.

        Returns:
            The task that stores the version and derives affected slots.

        Raises:
            StaleVersionError: The expected version is not the current version.
            IdempotencyConflictError: The key belongs to a different request.
        """
        scope = graph_uuid or ""
        if graph_uuid:
            key = await self._memory_store.read(
                lambda transaction: self._keys.resolve(transaction, graph_uuid)
            )
            scope = key.graph_uuid
        arguments = {
            "graph_uuid": scope,
            "policy": policy.model_dump(mode="json"),
            "actor": actor,
            "reason": reason,
            "expected_version": expected_version,
        }
        request = WriteRequest(
            self._tenant,
            "policy.set",
            arguments,
            idempotency_key=idempotency_key,
        )

        def submit(transaction: MemoryStoreTransaction) -> Task:
            existing = request.find_existing(transaction)
            if existing is not None:
                return existing
            current = self.scope_version(transaction, scope)
            if current.version != expected_version:
                raise StaleVersionError(
                    "The policy version changed.", "expected_version"
                )
            return request.insert_task(
                transaction, scope, arguments, task_type="policy.set"
            )

        return await self._memory_store.write(submit)


class Policies:
    """Public policy operations for one tenant."""

    def __init__(
        self, *, service: PolicyService, calibration: CalibrationService
    ) -> None:
        """Bind the namespace to its policy service."""
        self._service = service
        self._calibration = calibration

    async def calibration_report(
        self, *, graph_uuid: str | None = None
    ) -> CalibrationReport:
        """Return correction evidence and policy demotion suggestions."""
        return await self._calibration.report(graph_uuid)

    async def apply_calibration(
        self,
        *,
        report_token: str,
        suggestion_ids: list[str],
        actor: str,
        graph_uuid: str | None = None,
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue selected report suggestions as a versioned policy change."""
        return await self._calibration.apply(
            report_token,
            suggestion_ids,
            actor=actor,
            graph_uuid=graph_uuid,
            idempotency_key=idempotency_key,
        )

    async def get(self, *, graph_uuid: str | None = None) -> PolicyVersion:
        """Return the policy version in force for a graph or the tenant."""
        return await self._service.get(graph_uuid=graph_uuid)

    async def history(
        self,
        *,
        graph_uuid: str | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[PolicyVersion]:
        """Return the stored versions of a graph or tenant policy."""
        return await self._service.history(
            graph_uuid=graph_uuid, page_size=page_size, cursor=cursor
        )

    async def set(
        self,
        policy: AuthorityPolicy,
        *,
        actor: str,
        reason: str,
        expected_version: int,
        graph_uuid: str | None = None,
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue a versioned policy change and its slot rederivation."""
        return await self._service.set(
            policy,
            actor=actor,
            reason=reason,
            expected_version=expected_version,
            graph_uuid=graph_uuid,
            idempotency_key=idempotency_key,
        )
