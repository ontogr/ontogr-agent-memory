"""Candidate and reachability queries of the FalkorDB search index."""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime

import pytest

from ontogr_mem.graphstore.falkordb.driver import FalkorDriver
from ontogr_mem.graphstore.falkordb.projection import FalkorProjection
from ontogr_mem.graphstore.falkordb.search import FalkorSearchIndex
from ontogr_mem.inference.ports import ContentHash
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.search import SearchFilters
from ontogr_mem.projection.ops import (
    UpsertClaim,
    UpsertEntity,
    UpsertFact,
)


_VECTOR = [0.0, 1.0]
_TIME = "%Y-%m-%dT%H:%M:%S.%f+00:00"


def _stamp(year: int, month: int, day: int) -> str:
    """Return a UTC timestamp in the projection's stored text format."""
    return datetime(year, month, day, tzinfo=UTC).strftime(_TIME)


@pytest.fixture
async def index_store():
    """Yield a projection and index on a fresh graph, then drop the graph."""
    url = os.environ.get("INTEGRATION_FALKORDB_URL", "redis://localhost:16379")
    key = GraphKey(tenant=f"search_{uuid.uuid4().hex}", graph_uuid=uuid.uuid4().hex)
    driver = FalkorDriver.from_url(url)
    projection = FalkorProjection(driver, model="integration-model")
    await projection.ensure_graph(key, len(_VECTOR))
    try:
        yield key, projection, FalkorSearchIndex(driver)
    finally:
        await projection.drop_graph(key)
        await driver.close()


async def _apply(projection: FalkorProjection, key: GraphKey, ops: list) -> None:
    """Write projection ops with a vector for every text they embed."""
    vectors = {
        ContentHash.of(text): _VECTOR for op in ops for text in op.embedded_texts()
    }
    await projection.apply(key, ops, vectors)


def _entities() -> list[UpsertEntity]:
    """Return three entities used by the fact fixtures."""
    return [
        UpsertEntity(uuid="ada", name="Ada"),
        UpsertEntity(uuid="grace", name="Grace"),
        UpsertEntity(uuid="linus", name="Linus"),
    ]


class TestFalkorSearchIndex:
    """Check that candidate and reachability queries apply fact validity."""

    async def test_current_candidates_skip_facts_not_yet_valid(
        self, index_store
    ) -> None:
        """A fact that starts after now is not a current candidate."""
        key, projection, index = index_store
        future = UpsertFact(
            uuid="future",
            subject_uuid="ada",
            predicate="KNOWS",
            object_uuid="grace",
            fact="Ada knows Grace later",
            valid_at=_stamp(2099, 1, 1),
        )
        await _apply(projection, key, [*_entities(), future])

        legs = await index.candidates(key, "edges", "Ada knows", _VECTOR, None)

        assert "future" not in {c.uuid for c in [*legs.full_text, *legs.vector]}

    async def test_as_of_candidates_keep_facts_without_a_valid_start(
        self, index_store
    ) -> None:
        """A fact with no valid start is a candidate at any world time."""
        key, projection, index = index_store
        undated = UpsertFact(
            uuid="undated",
            subject_uuid="ada",
            predicate="KNOWS",
            object_uuid="grace",
            fact="Ada knows Grace always",
        )
        await _apply(projection, key, [*_entities(), undated])

        legs = await index.candidates(
            key,
            "edges",
            "Ada knows",
            _VECTOR,
            None,
            as_of=datetime(2026, 3, 1, tzinfo=UTC),
        )

        assert "undated" in {c.uuid for c in legs.vector}

    async def test_episode_filter_returns_each_fact_once(self, index_store) -> None:
        """A fact supported by two claims in the episode appears once."""
        key, projection, index = index_store
        claims = [
            UpsertClaim(
                uuid=f"claim-{position}",
                fact="Ada knows Grace",
                kind="assert",
                modality="asserted",
                episode_uuid="episode-1",
            )
            for position in (1, 2)
        ]
        fact = UpsertFact(
            uuid="supported",
            subject_uuid="ada",
            predicate="KNOWS",
            object_uuid="grace",
            fact="Ada knows Grace",
            claim_uuids=["claim-1", "claim-2"],
        )
        await _apply(projection, key, [*_entities(), *claims, fact])

        legs = await index.candidates(
            key,
            "edges",
            "Ada knows",
            _VECTOR,
            SearchFilters(episode_uuids=["episode-1"]),
        )

        assert [c.uuid for c in legs.full_text] == ["supported"]
        assert [c.uuid for c in legs.vector] == ["supported"]

    async def test_reachable_edges_follow_only_current_facts(self, index_store) -> None:
        """A fact reached only through an invalid fact is not returned."""
        key, projection, index = index_store
        ended = UpsertFact(
            uuid="ended",
            subject_uuid="ada",
            predicate="KNOWS",
            object_uuid="grace",
            fact="Ada knew Grace",
            valid_at=_stamp(2020, 1, 1),
            invalid_at=_stamp(2021, 1, 1),
        )
        onward = UpsertFact(
            uuid="onward",
            subject_uuid="grace",
            predicate="KNOWS",
            object_uuid="linus",
            fact="Grace knows Linus",
            valid_at=_stamp(2020, 1, 1),
        )
        await _apply(projection, key, [*_entities(), ended, onward])

        edges = await index.reachable_edges(key, ["ada"], depth=2, direction="both")

        assert edges == []

    async def test_modality_limit_applies_before_the_candidate_cap(
        self, index_store
    ) -> None:
        """A requested modality is found even when 100 other claims rank higher."""
        key, projection, index = index_store
        crowd = [
            UpsertClaim(
                uuid=f"asserted-{position}",
                fact=f"Ada knows Grace {position}",
                kind="assert",
                modality="asserted",
                episode_uuid="episode-1",
            )
            for position in range(101)
        ]
        disputed = UpsertClaim(
            uuid="reported",
            fact="Ada knows Grace",
            kind="assert",
            modality="reported",
            episode_uuid="episode-1",
        )
        await _apply(projection, key, [*crowd, disputed])

        legs = await index.candidates(
            key, "claims", "Ada knows Grace", None, None, modalities=["reported"]
        )

        assert [c.uuid for c in legs.full_text] == ["reported"]
