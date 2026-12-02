"""Full-text and vector legs of a hybrid search, with optional parts that may fail."""

from __future__ import annotations

from datetime import datetime
from typing import NamedTuple

from ontogr_mem.errors import StoreError
from ontogr_mem.inference.ports import Embedder, EmbeddingError, RerankerError
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.search import SearchFilters
from ontogr_mem.search.ports import Candidate, HybridCandidates, Scope, SearchIndex
from ontogr_mem.search.ranking import CandidateRanker


class FetchedLegs(NamedTuple):
    """The candidates of one search and the parts that failed while fetching them.

    Attributes:
        legs: Full-text and vector candidates. The vector leg is empty when it
            failed or when no query vector was made.
        query_vector: Embedding of the query, or None when none was made.
        degraded: Names of the failed parts, such as ``vector``.
    """

    legs: HybridCandidates
    query_vector: list[float] | None
    degraded: list[str]


class SearchLegs:
    """Fetch the two legs of a search and rank them, skipping a failed vector leg.

    The full-text leg is required. A failure there propagates, so a search
    returns results only when its keyword leg works.
    """

    def __init__(self, embedder: Embedder | None, ranker: CandidateRanker) -> None:
        """Bind the optional embedder and the ranker that orders candidates."""
        self._embedder = embedder
        self._ranker = ranker

    async def fetch(
        self,
        index: SearchIndex,
        key: GraphKey,
        scope: Scope,
        query: str,
        filters: SearchFilters | None,
        *,
        as_of: datetime | None,
        known_at: datetime | None,
    ) -> FetchedLegs:
        """Embed the query and fetch both legs for one scope.

        The vector leg runs as a second candidate call with an empty query text.
        The index then skips full-text matching and returns only the vector
        candidates, so each leg can fail on its own.
        """
        degraded: list[str] = []
        query_vector: list[float] | None = None
        if self._embedder is not None:
            try:
                query_vector = list(await self._embedder.embed_query(query))
            except EmbeddingError:
                degraded.append("vector")
        full_text = await index.candidates(
            key, scope, query, None, filters, as_of=as_of, known_at=known_at
        )
        vector: list[Candidate] = []
        if query_vector is not None:
            try:
                vector_legs = await index.candidates(
                    key,
                    scope,
                    "",
                    query_vector,
                    filters,
                    as_of=as_of,
                    known_at=known_at,
                )
            except StoreError:
                degraded.append("vector")
            else:
                vector = vector_legs.vector
        legs = HybridCandidates(full_text.full_text, vector)
        return FetchedLegs(legs, query_vector, degraded)

    async def rank(
        self,
        index: SearchIndex,
        key: GraphKey,
        fetched: FetchedLegs,
        pool: list[str],
        texts: dict[str, str],
        *,
        reranker: str,
        query: str,
        mmr_lambda: float | None,
        center_node_uuid: str | None,
        filters: SearchFilters | None,
        as_of: datetime | None,
    ) -> tuple[list[str], dict[str, float], list[str]]:
        """Rank the pool and return the UUIDs, their scores and the degraded parts.

        MMR needs the query vector. Without one it ranks by fused order, and the
        missing vector is already listed in the degraded parts. A failing
        reranker keeps the fused order and adds ``reranker`` to the degraded parts.
        """
        degraded = list(fetched.degraded)
        effective = "rrf" if reranker == "mmr" and "vector" in degraded else reranker
        try:
            ordered, scores = await self._ranker.rank(
                key,
                index,
                fetched.legs,
                pool,
                texts,
                reranker=effective,
                query=query,
                query_vector=fetched.query_vector,
                mmr_lambda=mmr_lambda,
                center_node_uuid=center_node_uuid,
                filters=filters,
                as_of=as_of,
            )
        except RerankerError:
            # Only the cross encoder raises RerankerError, so this fallback
            # covers that reranker alone.
            fused_order, fused_scores = self._ranker.fuse(fetched.legs)
            ordered = fused_order
            scores = dict(zip(fused_order, fused_scores, strict=True))
            degraded.append("reranker")
        return ordered, scores, sorted(degraded)
