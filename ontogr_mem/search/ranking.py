"""Candidate pool assembly and reranking for hybrid searches."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from ontogr_mem.errors import ConfigurationError, InvalidRequestError
from ontogr_mem.inference.ports import CrossEncoder
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.search import SearchFilters
from ontogr_mem.search.ports import SearchIndex
from ontogr_mem.search.records import SearchRecordLoader
from ontogr_mem.search.rerank import RerankCalculator
from ontogr_mem.search.traversal import TraversalProcessor
from ontogr_mem.search.validation import MAX_HOPS


class CandidateRanker:
    """Rank one candidate pool with the reranker chosen by the caller."""

    def __init__(
        self,
        loader: SearchRecordLoader,
        *,
        cross_encoder: CrossEncoder | None,
    ) -> None:
        """Bind ranking to candidate loading and the optional cross encoder."""
        self._loader = loader
        self._cross_encoder = cross_encoder
        self._calculator = RerankCalculator()
        self._processor = TraversalProcessor()

    @staticmethod
    def pool(legs: Any) -> list[str]:
        """Return the sorted union of candidate UUIDs from both legs."""
        return sorted({candidate.uuid for candidate in [*legs.full_text, *legs.vector]})

    @staticmethod
    def vectors(legs: Any) -> dict[str, list[float]]:
        """Collect candidate vectors, preferring the vector leg."""
        vectors: dict[str, list[float]] = {}
        for candidate in [*legs.full_text, *legs.vector]:
            if candidate.vector and candidate.uuid not in vectors:
                vectors[candidate.uuid] = list(candidate.vector)
        return vectors

    def fuse(self, legs: Any) -> tuple[list[str], list[float]]:
        """Fuse the two ranked legs with reciprocal rank fusion."""
        return self._calculator.rrf([legs.full_text, legs.vector])

    def _append_unvectored(
        self,
        ordered: list[str],
        scores: list[float],
        legs: Any,
        texts: Mapping[str, str],
    ) -> tuple[list[str], list[float]]:
        """Keep candidates without a stored vector after the MMR order.

        They follow in fused order, and their scores never exceed the last MMR
        score, so the list stays sorted by score.
        """
        ranked = set(ordered)
        fused_order, fused_scores = self.fuse(legs)
        cap = scores[-1] if scores else float("inf")
        extra = [
            (uuid, min(score, cap))
            for uuid, score in zip(fused_order, fused_scores, strict=True)
            if uuid in texts and uuid not in ranked
        ]
        return (
            [*ordered, *(uuid for uuid, _ in extra)],
            [*scores, *(score for _, score in extra)],
        )

    async def rank(
        self,
        key: GraphKey,
        index: SearchIndex,
        legs: Any,
        pool: Sequence[str],
        texts: Mapping[str, str],
        *,
        reranker: str,
        query: str,
        query_vector: list[float] | None,
        mmr_lambda: float | None,
        center_node_uuid: str | None,
        filters: SearchFilters | None,
        as_of: datetime | None,
    ) -> tuple[list[str], dict[str, float]]:
        """Apply one reranker and return UUIDs with their scores."""
        if reranker == "mmr":
            if query_vector is None:
                raise ConfigurationError("An embedder is required for mmr.")
            mmr_order, mmr_scores = self._calculator.mmr(
                query_vector,
                {
                    uuid: vector
                    for uuid, vector in self.vectors(legs).items()
                    if uuid in texts
                },
                mmr_lambda=mmr_lambda or 0.0,
            )
            ordered, scores = self._append_unvectored(
                mmr_order, mmr_scores, legs, texts
            )
        elif reranker == "cross_encoder":
            if self._cross_encoder is None:
                raise ConfigurationError("No cross encoder is configured.")
            pairs = sorted((text, uuid) for uuid, text in texts.items())
            passages = [text for text, _ in pairs]
            values = await self._cross_encoder.rank(query, passages)
            by_uuid = {
                uuid: float(value)
                for (_, uuid), value in zip(pairs, values, strict=True)
            }
            ordered = sorted(by_uuid, key=lambda uuid: (-by_uuid[uuid], uuid))
            scores = [by_uuid[uuid] for uuid in ordered]
        elif reranker == "node_distance":
            if center_node_uuid is None:
                raise InvalidRequestError(
                    "node_distance needs a center node.", "center_node_uuid"
                )
            center = await self._loader.verify_center(key, center_node_uuid)
            edges = await index.reachable_edges(
                key, [center], depth=MAX_HOPS, direction="both", as_of=as_of
            )
            node_distances = self._processor.hop_distances(
                center, edges, max_hops=MAX_HOPS
            )
            distances = {
                **node_distances,
                **{
                    edge.uuid: min(
                        value
                        for value in (
                            node_distances.get(edge.source_uuid),
                            node_distances.get(edge.target_uuid),
                        )
                        if value is not None
                    )
                    for edge in edges
                },
            }
            ordered, scores = self._calculator.node_distance_order(pool, distances)
        elif reranker == "episode_mentions":
            episodes = list(filters.episode_uuids or []) if filters else []
            mentions = await index.edge_episodes(key, pool, episode_uuids=episodes)
            ordered, scores = self._calculator.episode_mentions_count(
                pool, mentions, episodes
            )
        else:
            ordered, scores = self.fuse(legs)
        return ordered, dict(zip(ordered, scores, strict=True))
