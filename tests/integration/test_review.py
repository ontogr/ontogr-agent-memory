"""Verify review items created by derivation and resolved by an operator."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.ontology import EdgeType
from ontogr_mem.models.policy import SourceClass


class _DeterministicEmbedder:
    """Embed texts into stable vectors without calling a model endpoint."""

    model_name = "test-review"
    dimensions = 16

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, derived from the text bytes."""
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vectors.append([digest[index] / 255.0 for index in range(self.dimensions)])
        return vectors


@pytest.fixture
def embedder() -> _DeterministicEmbedder:
    """Return an embedder that needs no recording file."""
    return _DeterministicEmbedder()


class TestReview:
    """Exercise review creation, listing and resolution."""

    async def _graph_with_dispute(
        self, memory_factory: Callable[..., Any]
    ) -> tuple[Any, Any]:
        """Create a single-valued slot with two equal-ranked values."""
        memory = await memory_factory(embedder=_DeterministicEmbedder())
        graph = await memory.graph.create(graph_id="review-dispute")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[],
            edge_types=[EdgeType(name="LIVES_IN", cardinality="single")],
        )
        moment = datetime(2024, 1, 1, tzinfo=UTC)
        until = moment + timedelta(days=3650)
        for name in ("Pune", "Berlin"):
            added = await memory.graph.edge.add(
                graph.uuid,
                source_node=EdgeNodeRef(name="Alice"),
                target_node=EdgeNodeRef(name=name),
                fact_name="LIVES_IN",
                fact=f"Alice lives in {name}",
                valid_at=moment,
                invalid_at=until,
                source_class=SourceClass.SELF,
            )
            assert (await memory.task.wait(added.task.uuid, timeout=10)).status == (
                "succeeded"
            )
        return memory, graph

    async def test_dispute_creates_one_open_review(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Create one open review for a true tie."""
        memory, graph = await self._graph_with_dispute(memory_factory)

        reviews = await memory.graph.review.list(graph.uuid)

        assert len(reviews.items) == 1
        assert reviews.items[0].kind == "disputed"
        assert reviews.items[0].status == "open"
        assert reviews.items[0].actor is None

    async def test_outranked_correction_creates_open_review(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Flag a lower-ranked correction that lost to a stronger claim."""
        memory = await memory_factory(embedder=_DeterministicEmbedder())
        graph = await memory.graph.create(graph_id="review-outranked")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[],
            edge_types=[EdgeType(name="LIVES_IN", cardinality="single")],
        )
        moment = datetime(2024, 1, 1, tzinfo=UTC)
        until = moment + timedelta(days=3650)
        for name, source_class in (
            ("Pune", SourceClass.RECORD),
            ("Berlin", SourceClass.INFORMAL),
        ):
            added = await memory.graph.edge.add(
                graph.uuid,
                source_node=EdgeNodeRef(name="Alice"),
                target_node=EdgeNodeRef(name=name),
                fact_name="LIVES_IN",
                fact=f"Alice lives in {name}",
                valid_at=moment,
                invalid_at=until,
                source_class=source_class,
            )
            assert (await memory.task.wait(added.task.uuid, timeout=10)).status == (
                "succeeded"
            )

        reviews = await memory.graph.review.list(graph.uuid)

        assert len(reviews.items) == 1
        assert reviews.items[0].kind == "outranked_correction"
        assert reviews.items[0].status == "open"

    async def test_list_filters_by_status(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """List reviews by their resolution status."""
        memory, graph = await self._graph_with_dispute(memory_factory)
        reviews = await memory.graph.review.list(graph.uuid)
        await memory.graph.review.resolve(
            graph.uuid,
            reviews.items[0].uuid,
            resolution="accept",
            actor="operator",
        )

        open_items = await memory.graph.review.list(graph.uuid, status="open")
        accepted = await memory.graph.review.list(graph.uuid, status="accepted")

        assert open_items.items == []
        assert [item.uuid for item in accepted.items] == [reviews.items[0].uuid]

    async def test_resolve_accepts_and_records_actor(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Store the actor and the accepted status on resolution."""
        memory, graph = await self._graph_with_dispute(memory_factory)
        reviews = await memory.graph.review.list(graph.uuid)

        resolved = await memory.graph.review.resolve(
            graph.uuid,
            reviews.items[0].uuid,
            resolution="accept",
            actor="operator",
        )

        assert resolved.status == "accepted"
        assert resolved.actor == "operator"
        assert resolved.resolved_at is not None

    async def test_resolve_dismiss_sets_resolved_at(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Record the resolution time when a review is dismissed."""
        memory, graph = await self._graph_with_dispute(memory_factory)
        reviews = await memory.graph.review.list(graph.uuid)

        resolved = await memory.graph.review.resolve(
            graph.uuid,
            reviews.items[0].uuid,
            resolution="dismiss",
            actor="operator",
        )

        assert resolved.status == "dismissed"
        assert resolved.resolved_at is not None
