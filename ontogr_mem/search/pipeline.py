"""Ranked search pipeline over the projection and the memory store."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from ontogr_mem.inference.ports import CrossEncoder, Embedder
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.claims import Claim, Modality
from ontogr_mem.models.common import GraphKey, Page, SearchPage
from ontogr_mem.models.edges import Edge
from ontogr_mem.models.episodes import Episode
from ontogr_mem.models.nodes import Node
from ontogr_mem.models.search import SearchFilters, SearchFilterValidator
from ontogr_mem.search.claims import ClaimSearchProcessor
from ontogr_mem.search.legs import SearchLegs
from ontogr_mem.search.merged_nodes import MergedNodeResolver
from ontogr_mem.search.node_labels import expand_node_labels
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
        self._cross_encoder = cross_encoder
        loader = SearchRecordLoader(memory_store, FactVisibility())
        self._loader = loader
        self._ranker = CandidateRanker(loader, cross_encoder=cross_encoder)
        self._legs = SearchLegs(embedder, self._ranker)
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
    ) -> SearchPage[Edge]:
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
        filters = await expand_node_labels(self._memory_store, key, filters)
        if center_node_uuid is not None:
            [center_node_uuid] = await self._merged.survivors(key, [center_node_uuid])
        fetched = await self._legs.fetch(
            index, key, "edges", query, filters, as_of=as_of, known_at=known_at
        )
        pool = self._ranker.pool(fetched.legs)
        facts = await self._loader.facts(key, pool, as_of=as_of, known_at=known_at)
        texts = {uuid: fact.fact for uuid, fact in facts.items()}
        ordered, scores, degraded = await self._legs.rank(
            index,
            key,
            fetched,
            pool,
            texts,
            reranker=reranker,
            query=query,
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

        scored = reranker == "cross_encoder" and "reranker" not in degraded

        def build(transaction: MemoryStoreTransaction) -> SearchPage[Edge]:
            items = [
                self._assembler.edge(
                    transaction,
                    key,
                    facts[uuid],
                    score=scores[uuid],
                    relevance=scores[uuid] if scored else None,
                )
                for uuid in selected
            ]
            return SearchPage[Edge](
                items=items, next_cursor=next_cursor, degraded=degraded
            )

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
    ) -> SearchPage[Node]:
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
        filters = await expand_node_labels(self._memory_store, key, filters)
        if center_node_uuid is not None:
            [center_node_uuid] = await self._merged.survivors(key, [center_node_uuid])
        fetched = await self._legs.fetch(
            index, key, "nodes", query, filters, as_of=None, known_at=None
        )
        pool = self._ranker.pool(fetched.legs)
        entities = await self._loader.entities(key, pool)
        texts = {uuid: entity.name for uuid, entity in entities.items()}
        ordered, scores, degraded = await self._legs.rank(
            index,
            key,
            fetched,
            pool,
            texts,
            reranker=reranker,
            query=query,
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

        scored = reranker == "cross_encoder" and "reranker" not in degraded

        def build(transaction: MemoryStoreTransaction) -> SearchPage[Node]:
            items = [
                self._assembler.node(
                    transaction,
                    key,
                    entities[uuid],
                    score=scores[uuid],
                    relevance=scores[uuid] if scored else None,
                )
                for uuid in selected
            ]
            return SearchPage[Node](
                items=items, next_cursor=next_cursor, degraded=degraded
            )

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
    ) -> SearchPage[Episode]:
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
        fetched = await self._legs.fetch(
            index, key, "episodes", query, filters, as_of=None, known_at=None
        )
        pool = self._ranker.pool(fetched.legs)
        episodes = await self._loader.episodes(key, pool)
        texts = {uuid: episode.content for uuid, episode in episodes.items()}
        ordered, scores, degraded = await self._legs.rank(
            index,
            key,
            fetched,
            pool,
            texts,
            reranker=reranker,
            query=query,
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
        return SearchPage[Episode](
            items=[
                self._assembler.episode(
                    episodes[uuid], score=scores[uuid], relevance=None
                )
                for uuid in selected
            ],
            next_cursor=next_cursor,
            degraded=degraded,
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
