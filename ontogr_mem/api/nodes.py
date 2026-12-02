"""Node namespace: read entity records as public nodes."""

from __future__ import annotations

import builtins
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ValidationError

from ontogr_mem.api.episodes import EpisodeMetadataAssembler
from ontogr_mem.api.graphs import GraphKeyResolver
from ontogr_mem.api.validation import ListQueryValidator
from ontogr_mem.errors import ConfigurationError, InvalidRequestError, NotFoundError
from ontogr_mem.inference.ports import Embedder
from ontogr_mem.ingestion.delete_writes import DeletionWriteService
from ontogr_mem.ingestion.merging import MergeService
from ontogr_mem.ingestion.update_writes import GraphUpdateService
from ontogr_mem.ingestion.writes import DirectWriteService
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey, IdentifierValidator, Page
from ontogr_mem.models.nodes import Node, NodeInput
from ontogr_mem.models.records import EntityRecord
from ontogr_mem.models.search import (
    NeighborEntry,
    SearchFilters,
    SearchFilterValidator,
)
from ontogr_mem.models.tasks import Task
from ontogr_mem.projection.ports import Projection
from ontogr_mem.search.validation import SearchRequestValidator


if TYPE_CHECKING:
    from ontogr_mem.api.search import Search


_MAX_EPISODE_UUIDS = 100
_NODE_ORDER = frozenset({"uuid", "created_at", "name"})


class Nodes:
    """Read nodes from one tenant's memory store."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        keys: GraphKeyResolver,
        queries: ListQueryValidator,
        search: Search | None = None,
        projection: Projection | None = None,
        embedder: Embedder | None = None,
        merges: MergeService | None = None,
        updates: GraphUpdateService | None = None,
        deletions: DeletionWriteService | None = None,
    ) -> None:
        """Bind the namespace to a memory store, one tenant, and its collaborators."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = keys
        self._queries = queries
        self._search = search
        self._projection = projection
        self._embedder = embedder
        self._merges = merges
        self._updates = updates
        self._deletions = deletions

    async def add(
        self,
        graph_uuid: str,
        *,
        nodes: builtins.list[NodeInput],
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue a direct node write for the worker.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            nodes: Nodes with their names and optional labels and attributes.
            idempotency_key: Tenant-scoped key that collapses repeated requests.

        Returns:
            The queued task, or the original task for a repeated key.

        Raises:
            ConfigurationError: No embedder or projection is configured.
            InvalidIdentifierError: The graph identifier is malformed.
            InvalidRequestError: A node fails validation.
            NotFoundError: The graph does not exist in the tenant.
        """
        if self._embedder is None or self._projection is None:
            raise ConfigurationError("An embedder is required to add nodes.")
        try:
            parsed = [NodeInput.model_validate(node) for node in nodes]
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        return await DirectWriteService(self._memory_store, self._tenant).add_nodes(
            key.graph_uuid,
            nodes=parsed,
            idempotency_key=idempotency_key,
        )

    async def update(
        self,
        graph_uuid: str,
        node_uuid: str,
        *,
        name: str | None = None,
        summary: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Node:
        """Change a node's name, summary and attributes, then return it.

        Only supplied fields change. A null attribute value removes that key.
        Labels, identifiers and the creation time are never changed.

        Raises:
            ConfigurationError: No projection is configured for direct writes.
            NotFoundError: The graph or node does not exist in the tenant.
        """
        if self._updates is None:
            raise ConfigurationError("Node updates are not configured.")
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        entity_id = IdentifierValidator.parse_uuid(node_uuid, "node_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        record = await self._updates.update_node(
            key,
            entity_id,
            name=name,
            summary=summary,
            attributes=attributes,
        )
        return await self.get(graph_uuid, record.uuid)

    async def delete(
        self,
        graph_uuid: str,
        node_uuid: str,
        *,
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue removal of a node, its claims and its derived facts."""
        if self._deletions is None:
            raise ConfigurationError("Node deletes are not configured.")
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        entity_id = IdentifierValidator.parse_uuid(node_uuid, "node_uuid")

        def resolve(transaction: MemoryStoreTransaction) -> tuple[GraphKey, str]:
            key = self._keys.resolve(transaction, identifier)
            return key, transaction.resolve_entity(key.graph_uuid, entity_id)

        key, survivor_id = await self._memory_store.read(resolve)
        return await self._deletions.delete_node(
            key.graph_uuid, survivor_id, idempotency_key=idempotency_key
        )

    async def merge(
        self,
        graph_uuid: str,
        *,
        winner_node_uuid: str,
        loser_node_uuid: str,
        actor: str,
        force: bool = False,
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue a reversible entity merge."""
        if self._merges is None:
            raise ConfigurationError("Entity merging is not configured.")
        graph_id = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, graph_id)
        )
        return await self._merges.merge(
            key.graph_uuid,
            winner_node_uuid=IdentifierValidator.parse_uuid(
                winner_node_uuid, "winner_node_uuid"
            ),
            loser_node_uuid=IdentifierValidator.parse_uuid(
                loser_node_uuid, "loser_node_uuid"
            ),
            actor=actor,
            force=force,
            idempotency_key=idempotency_key,
        )

    async def unmerge(
        self,
        graph_uuid: str,
        merge_uuid: str,
        *,
        actor: str,
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue an undo for one active entity merge."""
        if self._merges is None:
            raise ConfigurationError("Entity merging is not configured.")
        graph_id = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        merge_id = IdentifierValidator.parse_uuid(merge_uuid, "merge_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, graph_id)
        )
        return await self._merges.unmerge(
            key.graph_uuid,
            merge_id,
            actor=actor,
            idempotency_key=idempotency_key,
        )

    async def get(self, graph_uuid: str, node_uuid: str) -> Node:
        """Return one node by its identifier.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            node_uuid: UUID of the entity to read.

        Returns:
            The node with its newest supporting episodes.

        Raises:
            InvalidIdentifierError: An identifier is malformed.
            NotFoundError: The graph or node does not exist in the tenant.
        """
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        entity_uuid = IdentifierValidator.parse_uuid(node_uuid, "node_uuid")

        def work(
            transaction: MemoryStoreTransaction,
        ) -> tuple[EntityRecord, list[str], dict[str, Any], str | None] | None:
            key = self._keys.resolve(transaction, identifier)
            root_uuid = transaction.resolve_entity(key.graph_uuid, entity_uuid)
            entities = transaction.get_entities(key.graph_uuid, [root_uuid])
            if not entities:
                return None
            entity = entities[0]
            episodes = transaction.episodes_of_entity(key.graph_uuid, root_uuid)
            metadata = EpisodeMetadataAssembler(transaction, key.graph_uuid).union(
                episodes[:_MAX_EPISODE_UUIDS]
            )
            graph = transaction.get_graph(self._tenant, key.graph_uuid)
            user_uuid = graph.user_uuid if graph is not None else None
            return entity, episodes, metadata, user_uuid

        result = await self._memory_store.read(work)
        if result is None:
            raise NotFoundError(f"Node {entity_uuid} does not exist")
        entity, episodes, metadata, user_uuid = result
        return Node.from_record(
            entity,
            episode_uuids=episodes,
            metadata=metadata,
            user_uuid=user_uuid,
        )

    async def list(
        self,
        graph_uuid: str,
        *,
        order_by: str = "uuid",
        order: Literal["asc", "desc"] = "desc",
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[Node]:
        """Return one page of nodes in the requested order.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            order_by: Sort field, one of uuid, created_at or name.
            order: Sort direction.
            filters: Zep filters from the node search scope.
            page_size: Maximum number of nodes in the page.
            cursor: Opaque cursor from an earlier page.

        Returns:
            A page of nodes with a cursor when more nodes remain.

        Raises:
            InvalidIdentifierError: The graph identifier is malformed.
            InvalidRequestError: A list argument is invalid.
            NotFoundError: The graph does not exist in the tenant.
        """
        self._queries.validate_list(
            order_by=order_by,
            order=order,
            page_size=page_size,
            allowed_orders=_NODE_ORDER,
            entity_name="nodes",
        )
        validated = SearchFilterValidator.normalize(filters)
        SearchFilterValidator.check_scope(
            validated, SearchRequestValidator.scope("nodes")
        )
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")

        def work(transaction: MemoryStoreTransaction) -> Page[Node]:
            key = self._keys.resolve(transaction, identifier)
            page = transaction.list_entities(
                key.graph_uuid,
                order_by=order_by,
                order=order,
                filters=validated,
                page_size=page_size,
                cursor=cursor,
            )
            graph = transaction.get_graph(self._tenant, key.graph_uuid)
            user_uuid = graph.user_uuid if graph is not None else None
            merged = {
                merge.loser_uuid for merge in transaction.active_merges(key.graph_uuid)
            }
            items = []
            for entity in page.items:
                if entity.uuid in merged:
                    continue
                episodes = transaction.episodes_of_entity(key.graph_uuid, entity.uuid)
                metadata = EpisodeMetadataAssembler(transaction, key.graph_uuid).union(
                    episodes[:_MAX_EPISODE_UUIDS]
                )
                items.append(
                    Node.from_record(
                        entity,
                        episode_uuids=episodes,
                        metadata=metadata,
                        user_uuid=user_uuid,
                    )
                )
            return Page[Node](
                items=items,
                next_cursor=page.next_cursor,
                total_size=page.total_size,
            )

        return await self._memory_store.read(work)

    async def list_neighbors(
        self,
        graph_uuid: str,
        *,
        node_uuid: str,
        direction: Literal["out", "in", "both"] = "both",
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[NeighborEntry]:
        """Return one page of neighbors with the edges that connect them."""
        if self._search is None:
            raise ConfigurationError("Search is not configured.")
        return await self._search.list_neighbors(
            graph_uuid,
            node_uuid=node_uuid,
            direction=direction,
            filters=filters,
            page_size=page_size,
            cursor=cursor,
        )
