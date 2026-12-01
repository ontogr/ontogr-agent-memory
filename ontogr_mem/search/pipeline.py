"""Ranked search pipeline over the projection and the memory store."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from ontogr_mem.inference.ports import CrossEncoder, Embedder
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.claims import Claim, Modality
from ontogr_mem.models.common import GraphKey, Page
from ontogr_mem.models.edges import Edge
from ontogr_mem.models.episodes import Episode
from ontogr_mem.models.nodes import Node
from ontogr_mem.models.search import SearchFilters, SearchFilterValidator
from ontogr_mem.search.claims import ClaimSearchProcessor
from ontogr_mem.search.merged_nodes import MergedNodeResolver
from ontogr_mem.search.paging import SearchPageBuilder
from ontogr_mem.search.ports import SearchIndex
from ontogr_mem.search.ranking import CandidateRanker
from ontogr_mem.search.records import ResultAssembler, SearchRecordLoader
from ontogr_mem.search.validation import (
    EDGE_SCOPE,
    EPISODE_SCOPE,
    NODE_SCOPE,
    SearchIndexGuard,
    SearchRequestValidator,
)
from ontogr_mem.search.visibility import FactVisibility


class SearchPipeline:
    """Run hybrid searches over the projection and assemble public results."""

    def __init__(
        self,
        index: SearchIndex | None,
        memory_store: MemoryStore,
        assembler: ResultAssembler,
        *,
        embedder: Embedder | None,
        cross_encoder: CrossEncoder | None,
    ) -> None:
        """Bind the pipeline to its storage, model and conversion ports."""
        self._guard = SearchIndexGuard(index, "search")
        self._memory_store = memory_store
        self._assembler = assembler
        self._embedder = embedder
        self._cross_encoder = cross_encoder
        loader = SearchRecordLoader(memory_store, FactVisibility())
        self._loader = loader
        self._ranker = CandidateRanker(loader, cross_encoder=cross_encoder)
        self._pages = SearchPageBuilder()
        self._merged = MergedNodeResolver(memory_store)
        self._claims = ClaimSearchProcessor(
            index,
            memory_store,
            assembler,
            embedder=embedder,
            loader=loader,
            ranker=self._ranker,
        )

    async def _embed(self, query: str) -> list[float] | None:
        """Embed the query when an embedder is configured."""
        if self._embedder is None:
            return None
        vectors = await self._embedder.embed([query])
        return list(vectors[0]) if vectors else None

    def _index(self) -> SearchIndex:
        """Return the projection index, or explain why search is unavailable."""
        return self._guard.require()

    async def search_edges(
        self,
        key: GraphKey,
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
    ) -> Page[Edge]:
        """Return one page of current or time-filtered facts ranked by a reranker."""
        filters = SearchFilterValidator.normalize(filters)
        SearchFilterValidator.check_scope(filters, EDGE_SCOPE)
        SearchRequestValidator.check_reranker(
            "edges",
            reranker,
            mmr_lambda=mmr_lambda,
            center_node_uuid=center_node_uuid,
            filters=filters,
            cross_encoder_configured=self._cross_encoder is not None,
        )
        index = self._index()
        arguments = self._pages.arguments(
            "edges",
            key,
            query=query,
            reranker=reranker,
            mmr_lambda=mmr_lambda,
            center_node_uuid=center_node_uuid,
            filters=filters,
            as_of=as_of,
            known_at=known_at,
            page_size=page_size,
        )
        offset = self._pages.offset(arguments, cursor)
        filters = await self._merged.expand(key, filters)
        if center_node_uuid is not None:
            [center_node_uuid] = await self._merged.survivors(key, [center_node_uuid])
        query_vector = await self._embed(query)
        legs = await index.candidates(
            key, "edges", query, query_vector, filters, as_of=as_of, known_at=known_at
        )
        pool = self._ranker.pool(legs)
        facts = await self._loader.facts(key, pool, as_of=as_of, known_at=known_at)
        texts = {uuid: fact.fact for uuid, fact in facts.items()}
        ordered, scores = await self._ranker.rank(
            key,
            index,
            legs,
            pool,
            texts,
            reranker=reranker,
            query=query,
            query_vector=query_vector,
            mmr_lambda=mmr_lambda,
            center_node_uuid=center_node_uuid,
            filters=filters,
            as_of=as_of,
        )
        selected, next_cursor = self._pages.select(
            ordered,
            facts,
            scores,
            offset=offset,
            page_size=page_size,
            arguments=arguments,
        )

        def build(transaction: MemoryStoreTransaction) -> Page[Edge]:
            items = [
                self._assembler.edge(
                    transaction,
                    key,
                    facts[uuid],
                    score=scores[uuid],
                    relevance=scores[uuid] if reranker == "cross_encoder" else None,
                )
                for uuid in selected
            ]
            return Page[Edge](items=items, next_cursor=next_cursor)

        return await self._memory_store.read(build)

    async def search_nodes(
        self,
        key: GraphKey,
        *,
        query: str,
        reranker: str = "rrf",
        mmr_lambda: float | None = None,
        center_node_uuid: str | None = None,
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[Node]:
        """Return one page of entities ranked by a reranker."""
        filters = SearchFilterValidator.normalize(filters)
        SearchFilterValidator.check_scope(filters, NODE_SCOPE)
        SearchRequestValidator.check_reranker(
            "nodes",
            reranker,
            mmr_lambda=mmr_lambda,
            center_node_uuid=center_node_uuid,
            filters=filters,
            cross_encoder_configured=self._cross_encoder is not None,
        )
        index = self._index()
        arguments = self._pages.arguments(
            "nodes",
            key,
            query=query,
            reranker=reranker,
            mmr_lambda=mmr_lambda,
            center_node_uuid=center_node_uuid,
            filters=filters,
            as_of=None,
            known_at=None,
            page_size=page_size,
        )
        offset = self._pages.offset(arguments, cursor)
        filters = await self._merged.expand(key, filters)
        if center_node_uuid is not None:
            [center_node_uuid] = await self._merged.survivors(key, [center_node_uuid])
        query_vector = await self._embed(query)
        legs = await index.candidates(key, "nodes", query, query_vector, filters)
        pool = self._ranker.pool(legs)
        entities = await self._loader.entities(key, pool)
        texts = {uuid: entity.name for uuid, entity in entities.items()}
        ordered, scores = await self._ranker.rank(
            key,
            index,
            legs,
            pool,
            texts,
            reranker=reranker,
            query=query,
            query_vector=query_vector,
            mmr_lambda=mmr_lambda,
            center_node_uuid=center_node_uuid,
            filters=filters,
            as_of=None,
        )
        selected, next_cursor = self._pages.select(
            ordered,
            entities,
            scores,
            offset=offset,
            page_size=page_size,
            arguments=arguments,
        )

        def build(transaction: MemoryStoreTransaction) -> Page[Node]:
            items = [
                self._assembler.node(
                    transaction,
                    key,
                    entities[uuid],
                    score=scores[uuid],
                    relevance=scores[uuid] if reranker == "cross_encoder" else None,
                )
                for uuid in selected
            ]
            return Page[Node](items=items, next_cursor=next_cursor)

        return await self._memory_store.read(build)

    async def search_episodes(
        self,
        key: GraphKey,
        *,
        query: str,
        reranker: str = "rrf",
        mmr_lambda: float | None = None,
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[Episode]:
        """Return one page of source episodes ranked by a reranker."""
        filters = SearchFilterValidator.normalize(filters)
        SearchFilterValidator.check_scope(filters, EPISODE_SCOPE)
        SearchRequestValidator.check_reranker(
            "episodes",
            reranker,
            mmr_lambda=mmr_lambda,
            center_node_uuid=None,
            filters=filters,
            cross_encoder_configured=self._cross_encoder is not None,
        )
        index = self._index()
        arguments = self._pages.arguments(
            "episodes",
            key,
            query=query,
            reranker=reranker,
            mmr_lambda=mmr_lambda,
            center_node_uuid=None,
            filters=filters,
            as_of=None,
            known_at=None,
            page_size=page_size,
        )
        offset = self._pages.offset(arguments, cursor)
        filters = await self._merged.expand(key, filters)
        query_vector = await self._embed(query)
        legs = await index.candidates(key, "episodes", query, query_vector, filters)
        pool = self._ranker.pool(legs)
        episodes = await self._loader.episodes(key, pool)
        texts = {uuid: episode.content for uuid, episode in episodes.items()}
        ordered, scores = await self._ranker.rank(
            key,
            index,
            legs,
            pool,
            texts,
            reranker=reranker,
            query=query,
            query_vector=query_vector,
            mmr_lambda=mmr_lambda,
            center_node_uuid=None,
            filters=filters,
            as_of=None,
        )
        selected, next_cursor = self._pages.select(
            ordered,
            episodes,
            scores,
            offset=offset,
            page_size=page_size,
            arguments=arguments,
        )
        return Page[Episode](
            items=[
                self._assembler.episode(
                    episodes[uuid], score=scores[uuid], relevance=None
                )
                for uuid in selected
            ],
            next_cursor=next_cursor,
        )

    async def search_claims(
        self,
        key: GraphKey,
        *,
        query: str,
        modalities: Sequence[Modality | str] | None = None,
        limit: int = 50,
    ) -> Page[Claim]:
        """Return claims matching a query, optionally limited by modality."""
        return await self._claims.search(
            key, query=query, modalities=modalities, limit=limit
        )
