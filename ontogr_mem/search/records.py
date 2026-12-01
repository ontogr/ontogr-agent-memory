"""Load candidate records and convert them into public search results."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Protocol

from ontogr_mem.errors import NotFoundError
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.claims import Claim
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.edges import Edge
from ontogr_mem.models.episodes import Episode, EpisodeRecord
from ontogr_mem.models.nodes import Node
from ontogr_mem.models.records import ClaimRecord, EntityRecord, FactRecord
from ontogr_mem.search.visibility import FactVisibility


class ResultAssembler(Protocol):
    """Build public models from memory store records inside a read transaction."""

    def edge(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        fact: FactRecord,
        *,
        score: float | None,
        relevance: float | None,
    ) -> Edge:
        """Build an edge with its endpoint names and supporting episodes."""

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

    def episode(
        self,
        episode: EpisodeRecord,
        *,
        score: float | None,
        relevance: float | None,
    ) -> Episode:
        """Build an episode from a memory store record."""

    def claim(
        self,
        claim: ClaimRecord,
        *,
        score: float | None,
        relevance: float | None,
    ) -> Claim:
        """Build a claim from a memory store record."""


class SearchRecordLoader:
    """Load the visible records of a candidate pool from the memory store."""

    def __init__(self, memory_store: MemoryStore, visibility: FactVisibility) -> None:
        """Bind loading to the memory store and the shared visibility rules."""
        self._memory_store = memory_store
        self._visibility = visibility

    async def facts(
        self,
        key: GraphKey,
        pool: Sequence[str],
        *,
        as_of: datetime | None,
        known_at: datetime | None,
    ) -> dict[str, FactRecord]:
        """Load the visible fact states of the candidate pool."""

        def work(transaction: MemoryStoreTransaction) -> dict[str, FactRecord]:
            if known_at is not None:
                states = transaction.facts_known_at(
                    key.graph_uuid, known_at, uuids=list(pool)
                )
                reference = as_of or known_at
                return {
                    state.uuid: state
                    for state in states
                    if self._visibility.valid_at(state, reference)
                }
            rows = transaction.get_facts(key.graph_uuid, list(pool))
            now = datetime.now(UTC)
            return {
                fact.uuid: fact
                for fact in rows
                if self._visibility.current(fact, now, as_of)
            }

        return await self._memory_store.read(work)

    async def entities(
        self, key: GraphKey, pool: Sequence[str]
    ) -> dict[str, EntityRecord]:
        """Load the entities of the candidate pool."""
        rows = await self._memory_store.read(
            lambda transaction: transaction.get_entities(key.graph_uuid, list(pool))
        )
        return {entity.uuid: entity for entity in rows}

    async def episodes(
        self, key: GraphKey, pool: Sequence[str]
    ) -> dict[str, EpisodeRecord]:
        """Load the episodes of the candidate pool."""

        def work(transaction: MemoryStoreTransaction) -> dict[str, EpisodeRecord]:
            episodes = {}
            for uuid in pool:
                episode = transaction.get_episode(key.graph_uuid, uuid)
                if episode is not None:
                    episodes[uuid] = episode
            return episodes

        return await self._memory_store.read(work)

    async def claims(
        self, key: GraphKey, pool: Sequence[str]
    ) -> dict[str, ClaimRecord]:
        """Load the claims of the candidate pool."""
        rows = await self._memory_store.read(
            lambda transaction: transaction.get_claims(key.graph_uuid, list(pool))
        )
        return {claim.uuid: claim for claim in rows}

    async def verify_center(self, key: GraphKey, center_uuid: str) -> str:
        """Return a center UUID that names an entity in the graph."""
        rows = await self._memory_store.read(
            lambda transaction: transaction.get_entities(key.graph_uuid, [center_uuid])
        )
        if not rows:
            raise NotFoundError(f"Node {center_uuid} does not exist")
        return center_uuid
