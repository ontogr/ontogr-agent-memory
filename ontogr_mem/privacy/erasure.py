"""Plan and execute person erasure across the current memory store and projection.

This operation finds recorded identity forms only. It cannot reach backups,
exports, replicas, other processes, or data held by model providers, and it
makes no legal compliance claim. Matching is case insensitive and word
bounded; short common names can also match ordinary text. The audit chain is
resealed where entries change, weakening tamper evidence for that span.

Stores added around the memory store can take part by implementing
``ErasureExtension`` and passing the extension to ``ErasureService``.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Sequence
from typing import Protocol

from ontogr_mem.errors import (
    ConfigurationError,
    IdempotencyConflictError,
    NotFoundError,
    StaleVersionError,
)
from ontogr_mem.inference.ports import ContentHash
from ontogr_mem.ingestion.lease import GraphWriterLease
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey, UUIDFactory
from ontogr_mem.models.privacy import ErasurePlan
from ontogr_mem.models.tasks import Task, TaskResult
from ontogr_mem.privacy.discovery import ErasureDiscovery, IdentityDiscovery
from ontogr_mem.privacy.origin_erasure import OriginEraser
from ontogr_mem.privacy.tokens import ErasureTokenFactory
from ontogr_mem.projection.ports import Projection
from ontogr_mem.projection.rebuild import ProjectionRebuilder


class ErasureExtension(Protocol):
    """Hook for a store that holds personal data outside the core tables."""

    def erase(
        self,
        transaction: MemoryStoreTransaction,
        discovery: ErasureDiscovery,
        replacement: str,
    ) -> dict[str, int]:
        """Remove or rewrite the store's rows and return per-table counts."""


class ErasureService:
    """Dry run and execute erasure operations for one tenant."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        projection: Projection | None,
        *,
        extensions: Sequence[ErasureExtension] = (),
    ) -> None:
        """Bind erasure to one tenant's memory store and optional projection.

        Args:
            memory_store: Memory store that holds the tenant's records.
            tenant: Tenant whose data is erased.
            projection: Graph projection to rebuild after the purge.
            extensions: Extra stores to erase alongside the memory store.
        """
        self._memory_store = memory_store
        self._tenant = tenant
        self._projection = projection
        self._tokens = ErasureTokenFactory()
        self._discovery = IdentityDiscovery()
        self._extensions = extensions

    async def plan(self, graph_uuid: str, *, node_uuid: str) -> ErasurePlan:
        """Return deletion and rewrite counts without changing stored rows."""

        def work(transaction: MemoryStoreTransaction) -> ErasurePlan:
            if transaction.get_graph(self._tenant, graph_uuid) is None:
                raise NotFoundError(f"Graph {graph_uuid} does not exist")
            discovery = self._discover(transaction, graph_uuid, node_uuid)
            counts = discovery.deletion_counts()
            version = transaction.graph_version(graph_uuid)
            return ErasurePlan(
                plan_token=self._tokens.create(graph_uuid, node_uuid, version, counts),
                graph_uuid=graph_uuid,
                node_uuid=node_uuid,
                counts=counts,
                unreachable=[
                    "unrecorded names and aliases",
                    "backups, exports and replicas",
                    "model provider data",
                ],
            )

        return await self._memory_store.read(work)

    async def erase(
        self, *, plan_token: str, actor: str, idempotency_key: str | None = None
    ) -> Task:
        """Erase a person described by a fresh plan and record the operator."""
        graph_uuid, node_uuid, version, _digest = self._tokens.parse(plan_token)
        replacement = f"erased-{secrets.token_hex(8)}"
        arguments = {"plan_token": plan_token, "actor": actor}
        canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
        request_hash = hashlib.sha256(canonical.encode()).hexdigest()
        task_uuid = UUIDFactory.deterministic(
            "task",
            self._tenant,
            "privacy.erase",
            request_hash if idempotency_key is None else idempotency_key,
        )
        graph = await self._memory_store.read(
            lambda transaction: transaction.get_graph(self._tenant, graph_uuid)
        )
        if graph is None:
            raise NotFoundError(f"Graph {graph_uuid} does not exist")
        lease = GraphWriterLease(self._memory_store, graph_uuid)

        def work(
            transaction: MemoryStoreTransaction,
        ) -> tuple[Task, bool, dict[str, int]]:
            lease.require_current(transaction)
            if transaction.get_graph(self._tenant, graph_uuid) is None:
                raise NotFoundError(f"Graph {graph_uuid} does not exist")
            existing = self._existing_task(
                transaction,
                idempotency_key,
                request_hash,
                task_uuid,
            )
            payload = (
                transaction.get_task_payload(self._tenant, existing.uuid)
                if existing is not None
                else None
            ) or {}
            if existing is not None and payload.get("cleanup_pending") is not True:
                return existing, False, {}
            if (
                self._projection is None
                and transaction.get_graph_embedding(self._tenant, graph_uuid)
                is not None
            ):
                raise ConfigurationError(
                    "Erasure requires access to the graph projection."
                )
            if existing is not None:
                return existing, True, payload.get("counts", {})
            if transaction.graph_version(graph_uuid) != version:
                raise StaleVersionError(
                    "The graph changed since the erasure plan was made.", "plan_token"
                )
            discovery = self._discover(transaction, graph_uuid, node_uuid)
            counts = discovery.deletion_counts()
            plan = self._tokens.create(graph_uuid, node_uuid, version, counts)
            if plan != plan_token:
                raise StaleVersionError(
                    "The erasure plan no longer matches the memory store.", "plan_token"
                )
            self._purge(transaction, graph_uuid, discovery, replacement, counts)
            for extension in self._extensions:
                counts.update(extension.erase(transaction, discovery, replacement))
            transaction.rewrite_audit(
                self._tenant,
                {value.casefold(): replacement for value in discovery.strings},
                actor=actor,
                plan_token=plan_token,
                event={
                    "erasure_digest": hashlib.sha256(plan_token.encode()).hexdigest(),
                    "actor": actor,
                    "counts": counts,
                },
            )
            transaction.bump_graph_version(graph_uuid)
            task = transaction.insert_task(
                self._tenant,
                graph_uuid,
                "privacy.erase",
                {"cleanup_pending": True, "counts": counts},
                uuid=task_uuid,
            )
            return task, True, counts

        async with lease:
            task, cleanup_pending, counts = await self._memory_store.write(work)
            if not cleanup_pending:
                return task
            if self._projection is not None:
                await ProjectionRebuilder().rebuild(
                    self._memory_store,
                    self._projection,
                    GraphKey(self._tenant, graph_uuid),
                    require_writer=lease.require_current,
                )
            await self._memory_store.vacuum()

            def complete(transaction: MemoryStoreTransaction) -> Task:
                lease.require_current(transaction)
                return transaction.complete_erasure_task(
                    task.uuid, TaskResult(counts=counts)
                )

            return await self._memory_store.write(complete)

    def _discover(
        self, transaction: MemoryStoreTransaction, graph_uuid: str, node_uuid: str
    ) -> ErasureDiscovery:
        """Read rows and derive the identity forms and deletion sets."""
        rows = transaction.erasure_rows(self._tenant, graph_uuid)
        discovery = self._discovery.discover(rows, node_uuid)
        if not discovery.found:
            raise NotFoundError(f"Node {node_uuid} does not exist")
        return discovery

    def _existing_task(
        self,
        transaction: MemoryStoreTransaction,
        idempotency_key: str | None,
        request_hash: str,
        task_uuid: str,
    ) -> Task | None:
        """Return an earlier task for a repeated erasure request."""
        if idempotency_key is None:
            return transaction.get_task(self._tenant, task_uuid)
        reserved = transaction.reserve_idempotency_key(
            self._tenant,
            idempotency_key,
            "privacy.erase",
            request_hash,
            task_uuid,
        )
        if reserved is None:
            return None
        method, fingerprint, existing_uuid = reserved
        if method != "privacy.erase" or fingerprint != request_hash:
            raise IdempotencyConflictError(
                "This idempotency key belongs to another request.", "idempotency_key"
            )
        existing = transaction.get_task(self._tenant, existing_uuid)
        if existing is None:
            raise IdempotencyConflictError(
                "The reserved task is missing.", "idempotency_key"
            )
        return existing

    def _purge(
        self,
        transaction: MemoryStoreTransaction,
        graph_uuid: str,
        discovery: ErasureDiscovery,
        replacement: str,
        counts: dict[str, int],
    ) -> None:
        """Rewrite text, remove rows and drop work that would restore them."""
        deleted = discovery.deleted
        # Work and outbox rows are found by the identifiers that scrubbing rewrites.
        failed_tasks = transaction.fail_episode_tasks(
            self._tenant, graph_uuid, deleted["episodes"], "episode_deleted"
        )
        stale = [uuid for values in deleted.values() for uuid in values]
        transaction.delete_outbox_ops(graph_uuid, stale)
        counts.update(
            transaction.scrub_records(graph_uuid, discovery.strings, replacement)
        )
        # Origin rows are found through their claims, so they go first. Kept
        # claims of rewritten text lose their origin, whose hashes cover the
        # erased words.
        counts["origins_deleted"] = OriginEraser().erase(
            transaction,
            graph_uuid,
            [*deleted["claims"], *discovery.rewritten_claims],
        )
        transaction.clear_claim_origins(graph_uuid, discovery.rewritten_claims)
        transaction.delete_claims(graph_uuid, deleted["claims"])
        transaction.delete_facts(graph_uuid, deleted["facts"])
        transaction.delete_consolidation_targets(
            graph_uuid, [*deleted["facts"], *deleted["entities"]]
        )
        for table in ("mentions", "merges", "judgments", "reviews", "lessons"):
            transaction.delete_erasure_rows(table, graph_uuid, deleted[table])
        for episode_uuid in deleted["episodes"]:
            transaction.delete_episode_rows(graph_uuid, episode_uuid)
        for entity_uuid in deleted["entities"]:
            transaction.delete_entity(graph_uuid, entity_uuid)
        embedding = transaction.get_graph_embedding(self._tenant, graph_uuid)
        if embedding is not None and discovery.texts:
            hashes = sorted({ContentHash.of(text) for text in discovery.texts})
            transaction.delete_embeddings(embedding.model, hashes)
        counts.update(failed_tasks=failed_tasks)
