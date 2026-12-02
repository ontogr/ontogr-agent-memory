"""Edge namespace: read derived facts with world-time and known-time filters."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, Literal

from ontogr_mem.api.episodes import EpisodeMetadataAssembler
from ontogr_mem.api.graphs import GraphKeyResolver
from ontogr_mem.api.review import ExplanationService
from ontogr_mem.api.validation import ListQueryValidator
from ontogr_mem.errors import ConfigurationError, InvalidRequestError, NotFoundError
from ontogr_mem.inference.ports import Embedder
from ontogr_mem.ingestion.delete_writes import DeletionWriteService
from ontogr_mem.ingestion.invalidate_writes import InvalidationWriteService
from ontogr_mem.ingestion.restore_writes import EdgeRestoreService
from ontogr_mem.ingestion.update_writes import GraphUpdateService
from ontogr_mem.ingestion.writes import DirectWriteService
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import IdentifierValidator, Page
from ontogr_mem.models.edges import AddEdgeResult, Edge, EdgeNodeRef
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.models.records import FactRecord
from ontogr_mem.models.review import Explanation
from ontogr_mem.models.search import SearchFilters, SearchFilterValidator
from ontogr_mem.models.tasks import Task
from ontogr_mem.projection.ports import Projection
from ontogr_mem.search.filters import FactFilterMatcher
from ontogr_mem.search.paging import RecordPageBuilder
from ontogr_mem.search.validation import SearchRequestValidator
from ontogr_mem.search.visibility import FactVisibility


_EDGE_ORDER = frozenset({"created_at", "valid_at", "updated_at"})
_PREDICATE = re.compile(r"^[A-Z][A-Z0-9_]{0,49}$")


class Edges:
    """Read derived facts from one tenant's memory store."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        keys: GraphKeyResolver,
        queries: ListQueryValidator,
        visibility: FactVisibility,
        explanations: ExplanationService,
        projection: Projection | None = None,
        embedder: Embedder | None = None,
        updates: GraphUpdateService | None = None,
        deletions: DeletionWriteService | None = None,
    ) -> None:
        """Bind the namespace to a memory store, one tenant, and its collaborators."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = keys
        self._queries = queries
        self._visibility = visibility
        self._explanations = explanations
        self._projection = projection
        self._embedder = embedder
        self._updates = updates
        self._deletions = deletions

    async def add(
        self,
        graph_uuid: str,
        *,
        source_node: EdgeNodeRef,
        target_node: EdgeNodeRef,
        fact_name: str,
        fact: str,
        valid_at: datetime | None = None,
        invalid_at: datetime | None = None,
        attributes: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        source_id: str | None = None,
        source_class: SourceClass | None = None,
        idempotency_key: str | None = None,
    ) -> AddEdgeResult:
        """Queue a direct edge write and return the fact it will derive.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            source_node: Subject of the statement, by identifier or name.
            target_node: Object of the statement, by identifier or name.
            fact_name: Upper snake case predicate of the statement.
            fact: Text of the statement.
            valid_at: World time the statement starts, when known.
            invalid_at: World time the statement ends, when known.
            attributes: Typed properties of the statement.
            metadata: Metadata carried by the fact triple episode.
            source_id: Identifier of the source within its class.
            source_class: Authority class of the source.
            idempotency_key: Tenant-scoped key that collapses repeated requests.

        Returns:
            The expected fact and claim identifiers with the queued task.

        Raises:
            ConfigurationError: No embedder or projection is configured.
            InvalidIdentifierError: The graph identifier is malformed.
            InvalidRequestError: A statement argument fails validation.
            NotFoundError: The graph does not exist in the tenant.
        """
        if self._embedder is None or self._projection is None:
            raise ConfigurationError("An embedder is required to add edges.")
        if not _PREDICATE.fullmatch(fact_name):
            raise InvalidRequestError(
                "fact_name must be upper snake case.", "fact_name"
            )
        if not fact:
            raise InvalidRequestError("fact must not be empty.", "fact")
        self._visibility.validate_time(valid_at, "valid_at")
        self._visibility.validate_time(invalid_at, "invalid_at")
        if valid_at is not None and invalid_at is not None and invalid_at < valid_at:
            raise InvalidRequestError("invalid_at precedes valid_at.", "invalid_at")
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        return await DirectWriteService(self._memory_store, self._tenant).add_edge(
            key.graph_uuid,
            source_node=source_node,
            target_node=target_node,
            fact_name=fact_name,
            fact=fact,
            valid_at=valid_at,
            invalid_at=invalid_at,
            attributes=attributes,
            metadata=metadata,
            source_id=source_id,
            source_class=source_class,
            idempotency_key=idempotency_key,
        )

    async def update(
        self,
        graph_uuid: str,
        edge_uuid: str,
        *,
        fact: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Edge:
        """Replace a statement, voiding the old one and asserting the new one.

        The earlier fact stays in history with an expiration time. The returned
        edge is the newly derived fact. When the correction loses to a
        higher-ranked claim, the original edge comes back unchanged and an
        outranked_correction review is opened.
        """
        if self._updates is None:
            raise ConfigurationError("Edge updates are not configured.")
        if fact is not None and not fact.strip():
            raise InvalidRequestError("fact must not be empty.", "fact")
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        fact_id = IdentifierValidator.parse_uuid(edge_uuid, "edge_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        record = await self._updates.update_edge(
            key, fact_id, fact=fact, attributes=attributes
        )
        return await self.get(graph_uuid, record.uuid)

    async def invalidate(
        self,
        graph_uuid: str,
        edge_uuid: str,
        *,
        invalid_at: datetime | None = None,
        reason: str | None = None,
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue an end claim that stops a fact from holding after a world time.

        The fact stays in history. Reads at world times before ``invalid_at``
        still return it, and reads recorded before this call are unchanged.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            edge_uuid: UUID of the derived fact to end.
            invalid_at: World time at which the fact stops holding. Defaults to
                the time of the call.
            reason: Explanation stored with the episode and the audit log.
            idempotency_key: Tenant-scoped key that collapses repeated requests.

        Returns:
            The queued task, or the original task for a repeated key.

        Raises:
            IdempotencyConflictError: The key belongs to a different request.
            InvalidIdentifierError: An identifier is malformed.
            InvalidRequestError: A time is naive or the reason is empty.
            NotFoundError: The graph or fact does not exist.
        """
        self._visibility.validate_time(invalid_at, "invalid_at")
        if reason is not None and not reason.strip():
            raise InvalidRequestError("reason must not be empty.", "reason")
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        fact_id = IdentifierValidator.parse_uuid(edge_uuid, "edge_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        return await InvalidationWriteService(
            self._memory_store, self._tenant
        ).invalidate_edge(
            key.graph_uuid,
            fact_id,
            invalid_at=invalid_at,
            reason=reason,
            idempotency_key=idempotency_key,
        )

    async def delete(
        self,
        graph_uuid: str,
        edge_uuid: str,
        *,
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue permanent removal of an edge's supporting claims."""
        if self._deletions is None:
            raise ConfigurationError("Edge deletes are not configured.")
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        fact_id = IdentifierValidator.parse_uuid(edge_uuid, "edge_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        return await self._deletions.delete_edge(
            key.graph_uuid, fact_id, idempotency_key=idempotency_key
        )

    async def restore(
        self,
        graph_uuid: str,
        edge_uuid: str,
        *,
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue the return of an archived edge to the projection and default reads.

        An edge that consolidation did not archive is left unchanged, and the
        task result reports zero restored edges.

        Raises:
            InvalidIdentifierError: An identifier is malformed.
            NotFoundError: The graph or the edge does not exist.
            IdempotencyConflictError: The key belongs to a different request.
        """
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        fact_id = IdentifierValidator.parse_uuid(edge_uuid, "edge_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        return await EdgeRestoreService(self._memory_store, self._tenant).restore_edge(
            key.graph_uuid, fact_id, idempotency_key=idempotency_key
        )

    async def get(
        self,
        graph_uuid: str,
        edge_uuid: str,
        *,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
        include_archived: bool = False,
    ) -> Edge:
        """Return one edge under the requested validity and record-time filters.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            edge_uuid: UUID of the derived fact.
            as_of: World time at which the fact must be valid.
            known_at: Time at which to read the recorded state of the fact.
            include_archived: Return the edge even when consolidation archived it.

        Returns:
            The edge with current endpoint names and supporting episodes.

        Raises:
            InvalidIdentifierError: An identifier is malformed.
            InvalidRequestError: A time filter is naive.
            NotFoundError: The graph or visible edge does not exist.
        """
        self._visibility.validate_time(as_of, "as_of")
        self._visibility.validate_time(known_at, "known_at")
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        fact_uuid = IdentifierValidator.parse_uuid(edge_uuid, "edge_uuid")
        now = datetime.now(UTC)

        def work(
            transaction: MemoryStoreTransaction,
        ) -> (
            tuple[FactRecord, dict[str, str], list[str], dict[str, Any], str | None]
            | None
        ):
            key = self._keys.resolve(transaction, identifier)
            fact = self._visibility.select_fact(
                transaction,
                key.graph_uuid,
                fact_uuid,
                as_of=as_of,
                known_at=known_at,
                now=now,
            )
            if fact is None:
                return None
            if not include_archived and fact.uuid in (
                transaction.archived_fact_uuids(key.graph_uuid)
            ):
                return None
            claims = transaction.get_claims(key.graph_uuid, list(fact.claim_uuids))
            episode_uuids, metadata = EpisodeMetadataAssembler(
                transaction, key.graph_uuid
            ).supporting(claims)
            endpoints = transaction.get_entities(
                key.graph_uuid, [fact.subject_uuid, fact.object_uuid]
            )
            names = {entity.uuid: entity.name for entity in endpoints}
            graph = transaction.get_graph(self._tenant, key.graph_uuid)
            user_uuid = graph.user_uuid if graph is not None else None
            return fact, names, episode_uuids, metadata, user_uuid

        result = await self._memory_store.read(work)
        if result is None:
            raise NotFoundError(f"Edge {fact_uuid} does not exist")
        fact, names, episodes, metadata, user_uuid = result
        return Edge.from_record(
            fact,
            source_node_name=names.get(fact.subject_uuid),
            target_node_name=names.get(fact.object_uuid),
            episode_uuids=episodes,
            metadata=metadata,
            user_uuid=user_uuid,
        )

    async def explain(self, graph_uuid: str, edge_uuid: str) -> Explanation:
        """Explain every claim that took part in deriving one edge.

        The explanation reads the memory store and runs derivation once more. It does
        not call a model or change any record.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            edge_uuid: UUID of the derived fact.

        Returns:
            The edge with each claim's rank and outcome.

        Raises:
            InvalidIdentifierError: An identifier is malformed.
            NotFoundError: The graph or fact does not exist.
        """
        return await self._explanations.explain(graph_uuid, edge_uuid)

    async def list(
        self,
        graph_uuid: str,
        *,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
        order_by: str = "created_at",
        order: Literal["asc", "desc"] = "desc",
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
        include_archived: bool = False,
    ) -> Page[Edge]:
        """Return one page of edges visible under the time filters.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            as_of: World time at which a fact must be valid.
            known_at: Time at which to read each recorded fact state.
            order_by: Sort field, one of created_at, valid_at or updated_at.
            order: Sort direction.
            filters: Zep filters from the edge search scope.
            page_size: Maximum number of edges in the page.
            cursor: Opaque cursor from an earlier page.
            include_archived: Include edges that consolidation archived.

        Returns:
            A page of edges with a cursor when more facts remain.

        Raises:
            InvalidIdentifierError: The graph identifier is malformed.
            InvalidRequestError: A list or time argument is invalid.
            NotFoundError: The graph does not exist in the tenant.
        """
        self._visibility.validate_time(as_of, "as_of")
        self._visibility.validate_time(known_at, "known_at")
        self._queries.validate_list(
            order_by=order_by,
            order=order,
            page_size=page_size,
            allowed_orders=_EDGE_ORDER,
            entity_name="edges",
        )
        validated = SearchFilterValidator.normalize(filters)
        SearchFilterValidator.check_scope(
            validated, SearchRequestValidator.scope("edges")
        )
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        now = datetime.now(UTC)

        def work(transaction: MemoryStoreTransaction) -> Page[Edge]:
            key = self._keys.resolve(transaction, identifier)
            if known_at is not None:
                hidden = (
                    frozenset()
                    if include_archived
                    else transaction.archived_fact_uuids(key.graph_uuid)
                )
                states = [
                    state
                    for state in transaction.facts_known_at(
                        key.graph_uuid, known_at, uuids=None
                    )
                    if state.uuid not in hidden
                    and FactFilterMatcher.matches(transaction, key, state, validated)
                    and self._visibility.visible(state, known_at, as_of)
                ]
                page = RecordPageBuilder().page(
                    states,
                    order_by=order_by,
                    order=order,
                    page_size=page_size,
                    cursor=cursor,
                    query={
                        "graph_uuid": key.graph_uuid,
                        "known_at": known_at,
                        "as_of": as_of,
                        "filters": validated,
                    },
                )
                facts = list(page.items)
            else:
                page = transaction.list_facts(
                    key.graph_uuid,
                    as_of=as_of or now,
                    order_by=order_by,
                    order=order,
                    filters=validated,
                    page_size=page_size,
                    cursor=cursor,
                    include_archived=include_archived,
                )
                facts = self._visibility.select_facts(
                    transaction,
                    key.graph_uuid,
                    page.items,
                    as_of=as_of,
                    known_at=None,
                    now=now,
                )
            graph = transaction.get_graph(self._tenant, key.graph_uuid)
            user_uuid = graph.user_uuid if graph is not None else None
            items = []
            for fact in facts:
                claims = transaction.get_claims(key.graph_uuid, list(fact.claim_uuids))
                episodes, metadata = EpisodeMetadataAssembler(
                    transaction, key.graph_uuid
                ).supporting(claims)
                endpoints = transaction.get_entities(
                    key.graph_uuid, [fact.subject_uuid, fact.object_uuid]
                )
                names = {entity.uuid: entity.name for entity in endpoints}
                items.append(
                    Edge.from_record(
                        fact,
                        source_node_name=names.get(fact.subject_uuid),
                        target_node_name=names.get(fact.object_uuid),
                        episode_uuids=episodes,
                        metadata=metadata,
                        user_uuid=user_uuid,
                    )
                )
            return Page[Edge](
                items=items,
                next_cursor=page.next_cursor,
                total_size=page.total_size,
            )

        return await self._memory_store.read(work)
