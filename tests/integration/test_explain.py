"""Verify that an edge explanation reports each claim's rank and outcome."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

import pytest

from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.ontology import EdgeType
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.models.records import ClaimRecord
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings


class _DeterministicEmbedder:
    """Embed texts into stable vectors without calling a model endpoint."""

    model_name = "test-explain"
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


class TestEdgeExplain:
    """Explain facts using the stored claims, policy and judgments."""

    async def _add_edge(
        self, memory_factory: Callable[..., Any], graph_id: str
    ) -> tuple[Any, Any]:
        """Create one graph and one completed asserted edge."""
        memory = await memory_factory(embedder=_DeterministicEmbedder())
        graph = await memory.graph.create(graph_id=graph_id)
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Alice"),
            target_node=EdgeNodeRef(name="Pune"),
            fact_name="LIVES_IN",
            fact="Alice lives in Pune",
            source_class=SourceClass.RECORD,
        )
        assert (await memory.task.wait(added.task.uuid, timeout=10)).status == (
            "succeeded"
        )
        return memory, await memory.graph.edge.get(graph.uuid, added.edge_uuid)

    async def _seed_claim(
        self,
        *,
        settings: MemorySettings,
        tenant: str,
        fact: Any,
        kind: Literal["assert", "end", "void"],
        modality: str,
    ) -> str:
        """Insert a marker or non-asserted claim into the fact's slot."""
        now = datetime.now(UTC)
        identifier = str(uuid4())
        record = ClaimRecord(
            uuid=identifier,
            tenant=tenant,
            graph_uuid=fact.graph_uuid,
            episode_uuid=fact.episode_uuids[0],
            subject_uuid=fact.source_node_uuid,
            predicate=fact.name,
            object_uuid=fact.target_node_uuid,
            fact=fact.fact,
            kind=kind,
            modality=modality,
            valid_at=now,
            observed_at=now,
            recorded_at=now,
            source_class=SourceClass.RECORD,
        )
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            await memory_store.write(
                lambda transaction: transaction.insert_claims(tenant, [record])
            )
        finally:
            await memory_store.close()
        return identifier

    async def test_explain_reports_rank_and_status_for_every_claim(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Report the believed status and rank of the supporting claim."""
        memory, fact = await self._add_edge(memory_factory, "explain-ranks")

        explanation = await memory.graph.edge.explain(fact.graph_uuid, fact.uuid)

        assert explanation.edge.uuid == fact.uuid
        assert len(explanation.claims) == 1
        item = explanation.claims[0]
        assert item.claim.fact == fact.fact
        assert item.status == "believed"
        assert item.rank == 4

    async def test_ignored_modality_has_ignored_status(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """Mark a planned claim as ignored without inventing a fact for it."""
        memory, fact = await self._add_edge(memory_factory, "explain-modality")
        claim_uuid = await self._seed_claim(
            settings=settings,
            tenant=tenant,
            fact=fact,
            kind="assert",
            modality="planned",
        )

        explanation = await memory.graph.edge.explain(fact.graph_uuid, fact.uuid)
        statuses = {item.claim.uuid: item.status for item in explanation.claims}

        assert statuses[claim_uuid] == "ignored"

    async def test_end_marker_is_reported_as_ended(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """Report an end marker with the ended status."""
        memory, fact = await self._add_edge(memory_factory, "explain-end")
        claim_uuid = await self._seed_claim(
            settings=settings,
            tenant=tenant,
            fact=fact,
            kind="end",
            modality="asserted",
        )

        explanation = await memory.graph.edge.explain(fact.graph_uuid, fact.uuid)
        statuses = {item.claim.uuid: item.status for item in explanation.claims}

        assert statuses[claim_uuid] == "ended"

    async def test_explanation_applies_the_inherited_single_cardinality(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A tenant default with single cardinality overrides a weaker claim."""
        memory = await memory_factory(embedder=_DeterministicEmbedder())
        await memory.ontology.set_default(
            entity_types=[],
            edge_types=[EdgeType(name="LIVES_IN", cardinality="single")],
        )
        graph = await memory.graph.create(graph_id="explain-inherited-single")
        weaker = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Alice"),
            target_node=EdgeNodeRef(name="Berlin"),
            fact_name="LIVES_IN",
            fact="Alice lives in Berlin",
            source_class=SourceClass.INFORMAL,
        )
        assert (await memory.task.wait(weaker.task.uuid, timeout=10)).status == (
            "succeeded"
        )
        stronger = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Alice"),
            target_node=EdgeNodeRef(name="Pune"),
            fact_name="LIVES_IN",
            fact="Alice lives in Pune",
            source_class=SourceClass.RECORD,
        )
        assert (await memory.task.wait(stronger.task.uuid, timeout=10)).status == (
            "succeeded"
        )

        explanation = await memory.graph.edge.explain(graph.uuid, stronger.edge_uuid)
        statuses = {item.claim.fact: item.status for item in explanation.claims}

        assert statuses["Alice lives in Berlin"] == "overridden"
