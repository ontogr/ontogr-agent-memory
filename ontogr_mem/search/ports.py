"""Ports and records shared by the search pipeline and its storage adapter."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, NamedTuple, Protocol

from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.search import SearchFilters


Scope = Literal["edges", "nodes", "episodes", "claims"]
Direction = Literal["out", "in", "both"]


@dataclass(frozen=True, slots=True)
class Candidate:
    """One candidate returned by a full-text or vector leg.

    Attributes:
        uuid: UUID of the matching edge, node, episode or claim.
        vector: Stored embedding of the candidate, when the leg returns it.
            MMR uses these vectors to reduce redundancy.
    """

    uuid: str
    vector: list[float] | None = None


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """A current fact read from the projection for traversal.

    Attributes:
        uuid: UUID of the fact projection edge.
        source_uuid: UUID of the source entity.
        target_uuid: UUID of the target entity.
    """

    uuid: str
    source_uuid: str
    target_uuid: str


class HybridCandidates(NamedTuple):
    """The two ranked legs of a hybrid search over one scope.

    Attributes:
        full_text: Candidates from the full-text index, best first.
        vector: Candidates from the vector index, best first. Each leg holds at
            most 100 candidates.
    """

    full_text: list[Candidate]
    vector: list[Candidate]


class SearchIndex(Protocol):
    """Reads candidates and adjacency from the projection.

    All methods take a graph key so one adapter can serve every graph. The
    caller applies rerankers and budgets to the returned data.
    """

    async def candidates(
        self,
        key: GraphKey,
        scope: Scope,
        query: str,
        vector: list[float] | None,
        filters: SearchFilters | None,
        *,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
        modalities: Sequence[str] | None = None,
    ) -> HybridCandidates:
        """Return the full-text and vector legs for one scope.

        Filters are applied inside the query. With no time arguments, only
        current facts are candidates. ``known_at`` includes retired facts so
        the pipeline can replace them with their historical state. For the
        claims scope, ``modalities`` limits candidates before the leg is capped.
        """

    async def reachable_edges(
        self,
        key: GraphKey,
        origin_uuids: Sequence[str],
        *,
        depth: int,
        direction: Direction,
        as_of: datetime | None = None,
    ) -> list[GraphEdge]:
        """Return current facts within ``depth`` hops of the origins."""

    async def connecting_edges(
        self,
        key: GraphKey,
        anchor_uuid: str,
        *,
        direction: Direction,
        filters: SearchFilters | None,
        as_of: datetime | None = None,
    ) -> list[GraphEdge]:
        """Return current facts directly incident to an anchor node."""

    async def edge_episodes(
        self,
        key: GraphKey,
        edge_uuids: Sequence[str],
        *,
        episode_uuids: Sequence[str],
    ) -> dict[str, list[str]]:
        """Return the listed episodes that support each edge."""
