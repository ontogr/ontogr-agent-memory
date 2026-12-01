"""Claim search with modality limits and reciprocal rank fusion."""

from __future__ import annotations

from collections.abc import Sequence

from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.inference.ports import Embedder
from ontogr_mem.memory_store.ports import MemoryStore
from ontogr_mem.models.claims import Claim, Modality
from ontogr_mem.models.common import GraphKey, Page
from ontogr_mem.models.search import MAX_SEARCH_RESULTS
from ontogr_mem.search.ports import SearchIndex
from ontogr_mem.search.ranking import CandidateRanker
from ontogr_mem.search.records import ResultAssembler, SearchRecordLoader
from ontogr_mem.search.validation import SearchIndexGuard, SearchRequestValidator


class ClaimSearchProcessor:
    """Rank claims for a query and limit them by modality."""

    def __init__(
        self,
        index: SearchIndex | None,
        memory_store: MemoryStore,
        assembler: ResultAssembler,
        *,
        embedder: Embedder | None,
        loader: SearchRecordLoader,
        ranker: CandidateRanker,
    ) -> None:
        """Bind claim search to its index, record loading and ranking ports."""
        self._guard = SearchIndexGuard(index, "search")
        self._memory_store = memory_store
        self._assembler = assembler
        self._embedder = embedder
        self._loader = loader
        self._ranker = ranker

    async def search(
        self,
        key: GraphKey,
        *,
        query: str,
        modalities: Sequence[Modality | str] | None = None,
        limit: int = 50,
    ) -> Page[Claim]:
        """Return claims matching a query, optionally limited by modality."""
        SearchRequestValidator.check_modalities(modalities)
        if not 1 <= limit <= MAX_SEARCH_RESULTS:
            raise InvalidRequestError("limit must be between 1 and 50.", "limit")
        index = self._guard.require()
        query_vector: list[float] | None = None
        if self._embedder is not None:
            vectors = await self._embedder.embed([query])
            query_vector = list(vectors[0]) if vectors else None
        legs = await index.candidates(key, "claims", query, query_vector, None)
        pool = self._ranker.pool(legs)
        claims = await self._loader.claims(key, pool)
        if modalities is not None:
            allowed = {
                modality.value if isinstance(modality, Modality) else modality
                for modality in modalities
            }
            claims = {
                uuid: claim
                for uuid, claim in claims.items()
                if claim.modality in allowed
            }
        ordered, scores = self._ranker.fuse(legs)
        by_uuid = dict(zip(ordered, scores, strict=True))
        selected = [uuid for uuid in ordered if uuid in claims][:limit]
        return Page[Claim](
            items=[
                self._assembler.claim(claims[uuid], score=by_uuid[uuid], relevance=None)
                for uuid in selected
            ]
        )
