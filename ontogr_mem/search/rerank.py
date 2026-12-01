"""Ranking calculations used by the search pipeline."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence

from ontogr_mem.search.ports import Candidate


Ranked = tuple[list[str], list[float]]


class RerankCalculator:
    """Compute ordered candidate UUIDs and scores for each reranker."""

    @staticmethod
    def _uuid(item: str | Candidate) -> str:
        """Return the UUID of a candidate record or a bare UUID."""
        return item.uuid if isinstance(item, Candidate) else item

    @staticmethod
    def _normalize(vector: Sequence[float]) -> tuple[float, ...]:
        """Return a unit vector, or the input when its norm is zero."""
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return tuple(vector)
        return tuple(value / norm for value in vector)

    @staticmethod
    def _dot(left: Sequence[float], right: Sequence[float]) -> float:
        """Return the dot product of two vectors of equal length."""
        return sum(a * b for a, b in zip(left, right, strict=True))

    def rrf(self, rankings: Sequence[Sequence[str | Candidate]]) -> Ranked:
        """Fuse ranked UUID lists with reciprocal rank fusion.

        A UUID in several lists accumulates one over its one-based rank in each
        list. Equal totals sort by UUID ascending.

        Args:
            rankings: Ordered UUID lists or candidate lists, one per search leg.

        Returns:
            The UUIDs in descending score order and their scores.
        """
        scores: dict[str, float] = defaultdict(float)
        for ranking in rankings:
            for rank, item in enumerate(ranking, start=1):
                scores[self._uuid(item)] += 1.0 / rank
        ordered = sorted(scores, key=lambda uuid: (-scores[uuid], uuid))
        return ordered, [scores[uuid] for uuid in ordered]

    def mmr(
        self,
        query_vector: Sequence[float],
        candidates: Mapping[str, Sequence[float]],
        *,
        mmr_lambda: float,
    ) -> Ranked:
        """Rank candidates by relevance balanced against redundancy.

        Each step picks the remaining candidate with the highest value of
        ``lambda * sim(query, candidate) - (1 - lambda) * max sim(candidate, picked)``,
        where similarity is cosine similarity on L2-normalized vectors. With no
        picked candidate yet, the redundancy term is zero.

        Args:
            query_vector: Embedding of the query.
            candidates: UUID to embedding mapping for the candidate pool.
            mmr_lambda: Weight of relevance, between zero and one.

        Returns:
            The UUIDs in selection order and their MMR scores.

        Raises:
            ValueError: If ``mmr_lambda`` is outside the closed unit interval.
        """
        if not 0.0 <= mmr_lambda <= 1.0:
            raise ValueError("mmr_lambda must be between 0 and 1")
        query = self._normalize(query_vector)
        vectors = {uuid: self._normalize(vector) for uuid, vector in candidates.items()}
        remaining = sorted(vectors)
        scores: dict[str, float] = {}
        picked: list[str] = []
        while remaining:
            best_uuid = remaining[0]
            best_score = float("-inf")
            for uuid in remaining:
                relevance = self._dot(query, vectors[uuid])
                redundancy = max(
                    (self._dot(vectors[uuid], vectors[other]) for other in picked),
                    default=0.0,
                )
                score = mmr_lambda * relevance - (1.0 - mmr_lambda) * redundancy
                if score > best_score or (score == best_score and uuid < best_uuid):
                    best_uuid, best_score = uuid, score
            picked.append(best_uuid)
            scores[best_uuid] = best_score
            remaining.remove(best_uuid)
        return picked, [scores[uuid] for uuid in picked]

    def node_distance_order(
        self, uuids: Sequence[str], distances: Mapping[str, int]
    ) -> Ranked:
        """Order candidates by breadth-first hops from a center node.

        Reachable candidates sort by hop count, then UUID. Unreachable
        candidates follow in UUID order with score zero.

        Args:
            uuids: Candidate UUIDs.
            distances: Hop count per reachable UUID, with zero for the center.

        Returns:
            The ordered UUIDs and their scores.
        """
        reachable = [uuid for uuid in uuids if uuid in distances]
        unreachable = [uuid for uuid in uuids if uuid not in distances]
        reachable.sort(key=lambda uuid: (distances[uuid], uuid))
        unreachable.sort()
        ordered = reachable + unreachable
        scores = {uuid: 1.0 / (1.0 + distances[uuid]) for uuid in reachable}
        return ordered, [scores.get(uuid, 0.0) for uuid in ordered]

    def episode_mentions_count(
        self,
        uuids: Sequence[str],
        mentions: Mapping[str, Sequence[str]],
        episode_uuids: Sequence[str],
    ) -> Ranked:
        """Order edges by how many listed episodes mention them.

        Each score is the number of distinct listed episode UUIDs that mention
        the edge. Equal counts sort by UUID ascending.

        Args:
            uuids: Candidate edge UUIDs.
            mentions: Supporting episode UUIDs per edge UUID.
            episode_uuids: Episode UUIDs the caller asks to count.

        Returns:
            The ordered UUIDs and their mention counts.
        """
        listed = set(episode_uuids)
        counts = {
            uuid: len(set(mentions.get(uuid, ())) & listed) for uuid in set(uuids)
        }
        ordered = sorted(counts, key=lambda uuid: (-counts[uuid], uuid))
        return ordered, [counts[uuid] for uuid in ordered]
