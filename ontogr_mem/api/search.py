"""Search and traversal namespace over the projection."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Literal

from ontogr_mem.api.episodes import EpisodeMetadataAssembler
from ontogr_mem.api.graphs import GraphKeyResolver
from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.inference.ports import CrossEncoder, Embedder
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.claims import Claim, Modality
from ontogr_mem.models.common import GraphKey, IdentifierValidator, Page, SearchPage
from ontogr_mem.models.edges import Edge
from ontogr_mem.models.episodes import Episode
from ontogr_mem.models.nodes import Node
from ontogr_mem.models.records import (
    ClaimRecord,
    EntityRecord,
    EpisodeRecord,
    FactRecord,
)
from ontogr_mem.models.search import NeighborEntry, SearchFilters, Subgraph
from ontogr_mem.search.fanout import search_graphs
from ontogr_mem.search.pipeline import SearchPipeline
from ontogr_mem.search.ports import SearchIndex
from ontogr_mem.search.traversal_service import TraversalService
from ontogr_mem.search.validation import SearchRequestValidator
from ontogr_mem.search.visibility import FactVisibility


MAX_SEARCH_GRAPHS = 10


class SearchResultAssembler:
    """Convert memory store records into public models within a read transaction."""

    def __init__(self, tenant: str) -> None:
        """Bind conversions to the tenant that owns the graph."""
        self._tenant = tenant

    def edge(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        fact: FactRecord,
        *,
        score: float | None,
        relevance: float | None,
    ) -> Edge:
        """Build an edge with endpoint names and supporting episodes."""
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
        return Edge.from_record(
            fact,
            source_node_name=names.get(fact.subject_uuid),
            target_node_name=names.get(fact.object_uuid),
            episode_uuids=episode_uuids,
            metadata=metadata,
            user_uuid=user_uuid,
            score=score,
            relevance=relevance,
        )

    def node(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        entity: EntityRecord,
        *,
        score: float | None,
        relevance: float | None,
    ) -> Node:
        """Build a node with its supporting episodes and metadata."""
        episodes = transaction.episodes_of_entity(key.graph_uuid, entity.uuid)
        metadata = EpisodeMetadataAssembler(transaction, key.graph_uuid).union(
            episodes[:100]
        )
        graph = transaction.get_graph(self._tenant, key.graph_uuid)
        user_uuid = graph.user_uuid if graph is not None else None
        return Node.from_record(
            entity,
            episode_uuids=episodes,
            metadata=metadata,
            user_uuid=user_uuid,
            score=score,
            relevance=relevance,
        )

    @staticmethod
    def episode(
        episode: EpisodeRecord,
        *,
        score: float | None,
        relevance: float | None,
    ) -> Episode:
        """Build an episode from a memory store record."""
        return Episode.from_record(episode, score=score, relevance=relevance)

    @staticmethod
    def claim(
        claim: ClaimRecord,
        *,
        score: float | None,
        relevance: float | None,
    ) -> Claim:
        """Build a claim from a memory store record."""
        return Claim.from_record(claim, score=score, relevance=relevance)


class Search:
    """Expose ranked search and bounded traversal in one tenant."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        index: SearchIndex | None,
        embedder: Embedder | None,
        cross_encoder: CrossEncoder | None,
    ) -> None:
        """Bind the namespace to the memory store, projection and models."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = GraphKeyResolver(tenant)
        assembler = SearchResultAssembler(tenant)
        self._pipeline = SearchPipeline(
            index,
            memory_store,
            assembler,
            embedder=embedder,
            cross_encoder=cross_encoder,
        )
        self._traversal = TraversalService(index, memory_store, assembler)

    @staticmethod
    def _validate_page(page_size: int) -> None:
        """Reject page sizes outside the search limit."""
        if not 1 <= page_size <= 50:
            raise InvalidRequestError(
                "page_size must be between 1 and 50.", "page_size"
            )

    @staticmethod
    def _validate_time(value: datetime | None, param: str) -> None:
        """Require timezone-aware time filters."""
        FactVisibility.validate_time(value, param)

    async def _key(self, graph_uuid: str) -> GraphKey:
        """Resolve a graph or user UUID to the graph that holds its records."""
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        return await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )

    async def _graph_keys(self, graph_uuid: str | Sequence[str]) -> list[GraphKey]:
        """Resolve one graph or a list of up to ten graphs, without repeats."""
        if isinstance(graph_uuid, str):
            return [await self._key(graph_uuid)]
        if not 1 <= len(graph_uuid) <= MAX_SEARCH_GRAPHS:
            raise InvalidRequestError(
                f"graph_uuid must list between 1 and {MAX_SEARCH_GRAPHS} graphs.",
                "graph_uuid",
            )
        keys: dict[str, GraphKey] = {}
        for uuid in graph_uuid:
            key = await self._key(uuid)
            keys.setdefault(key.graph_uuid, key)
        return list(keys.values())

    @staticmethod
    def _check_fan_out(cursor: str | None, center_node_uuid: str | None) -> None:
        """Reject arguments that address a single graph when several are searched."""
        if cursor is not None:
            raise InvalidRequestError(
                "A cursor is only valid for a single graph_uuid.", "cursor"
            )
        if center_node_uuid is not None:
            raise InvalidRequestError(
                "center_node_uuid is only valid for a single graph_uuid.",
                "center_node_uuid",
            )

    async def search_edges(
        self,
        graph_uuid: str | Sequence[str],
        *,
        query: str,
        reranker: str = "rrf",
        mmr_lambda: float | None = None,
        center_node_uuid: str | None = None,
        filters: SearchFilters | None = None,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> SearchPage[Edge]:
        """Search current or time-filtered facts with one reranker.

        A list of graphs returns one page fused across them. Each item keeps
        its ``graph_uuid``, and the list cannot be paged.
        """
        self._validate_page(page_size)
        self._validate_time(as_of, "as_of")
        self._validate_time(known_at, "known_at")
        if center_node_uuid is not None:
            center_node_uuid = IdentifierValidator.parse_uuid(
                center_node_uuid, "center_node_uuid"
            )
        keys = await self._graph_keys(graph_uuid)
        if len(keys) == 1:
            return await self._pipeline.search_edges(
                keys[0],
                query=query,
                reranker=reranker,
                mmr_lambda=mmr_lambda,
                center_node_uuid=center_node_uuid,
                filters=filters,
                as_of=as_of,
                known_at=known_at,
                page_size=page_size,
                cursor=cursor,
            )
        self._check_fan_out(cursor, center_node_uuid)
        return await search_graphs(
            keys,
            page_size=page_size,
            search=lambda key: self._pipeline.search_edges(
                key,
                query=query,
                reranker=reranker,
                mmr_lambda=mmr_lambda,
                filters=filters,
                as_of=as_of,
                known_at=known_at,
                page_size=page_size,
            ),
        )

    async def search_nodes(
        self,
        graph_uuid: str | Sequence[str],
        *,
        query: str,
        reranker: str = "rrf",
        mmr_lambda: float | None = None,
        center_node_uuid: str | None = None,
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> SearchPage[Node]:
        """Search entities with one reranker, across one or several graphs."""
        self._validate_page(page_size)
        if center_node_uuid is not None:
            center_node_uuid = IdentifierValidator.parse_uuid(
                center_node_uuid, "center_node_uuid"
            )
        keys = await self._graph_keys(graph_uuid)
        if len(keys) == 1:
            return await self._pipeline.search_nodes(
                keys[0],
                query=query,
                reranker=reranker,
                mmr_lambda=mmr_lambda,
                center_node_uuid=center_node_uuid,
                filters=filters,
                page_size=page_size,
                cursor=cursor,
            )
        self._check_fan_out(cursor, center_node_uuid)
        return await search_graphs(
            keys,
            page_size=page_size,
            search=lambda key: self._pipeline.search_nodes(
                key,
                query=query,
                reranker=reranker,
                mmr_lambda=mmr_lambda,
                filters=filters,
                page_size=page_size,
            ),
        )

    async def search_episodes(
        self,
        graph_uuid: str | Sequence[str],
        *,
        query: str,
        reranker: str = "rrf",
        mmr_lambda: float | None = None,
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> SearchPage[Episode]:
        """Search source episodes with one reranker, across one or several graphs."""
        self._validate_page(page_size)
        keys = await self._graph_keys(graph_uuid)
        if len(keys) == 1:
            return await self._pipeline.search_episodes(
                keys[0],
                query=query,
                reranker=reranker,
                mmr_lambda=mmr_lambda,
                filters=filters,
                page_size=page_size,
                cursor=cursor,
            )
        self._check_fan_out(cursor, None)
        return await search_graphs(
            keys,
            page_size=page_size,
            search=lambda key: self._pipeline.search_episodes(
                key,
                query=query,
                reranker=reranker,
                mmr_lambda=mmr_lambda,
                filters=filters,
                page_size=page_size,
            ),
        )

    async def search_claims(
        self,
        graph_uuid: str,
        *,
        query: str,
        modalities: Sequence[Modality | str] | None = None,
        limit: int = 50,
    ) -> Page[Claim]:
        """Search claims, optionally limited to a set of modalities."""
        key = await self._key(graph_uuid)
        return await self._pipeline.search_claims(
            key, query=query, modalities=modalities, limit=limit
        )

    async def get_subgraph(
        self,
        graph_uuid: str,
        *,
        seed_node_uuids: Sequence[str],
        depth: int = 1,
        direction: Literal["out", "in", "both"] = "both",
        max_nodes: int = 100,
        max_edges: int = 200,
    ) -> Subgraph:
        """Read a bounded neighborhood around the seed entities."""
        SearchRequestValidator.check_direction(direction)
        seeds = [
            IdentifierValidator.parse_uuid(uuid, "seed_node_uuids")
            for uuid in seed_node_uuids
        ]
        key = await self._key(graph_uuid)
        return await self._traversal.subgraph(
            key,
            seed_node_uuids=seeds,
            depth=depth,
            direction=direction,
            max_nodes=max_nodes,
            max_edges=max_edges,
        )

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
        """Read one page of neighbors and the edges that connect them."""
        SearchRequestValidator.check_direction(direction)
        identifier = IdentifierValidator.parse_uuid(node_uuid, "node_uuid")
        key = await self._key(graph_uuid)
        return await self._traversal.neighbors(
            key,
            node_uuid=identifier,
            direction=direction,
            filters=filters,
            page_size=page_size,
            cursor=cursor,
        )
