"""Verify that audit entries form a hash chain across recorded actions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest

from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.ontology import EdgeType
from ontogr_mem.models.policy import AuthorityPolicy, SourceClass
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.database import StateDatabase


class _DeterministicEmbedder:
    """Embed texts into stable vectors without calling a model endpoint."""

    model_name = "test-audit"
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


def digest(row: dict[str, Any]) -> str:
    """Recompute an audit hash from the row's stored fields."""
    content = {
        "seq": row["seq"],
        "tenant": row["tenant"],
        "actor": row["actor"],
        "action": row["action"],
        "payload": row["payload"],
        "created_at": row["created_at"],
        "prev_hash": row["prev_hash"],
    }
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class TestAudit:
    """Recompute the audit chain through an independent memory store connection."""

    async def _record_actions(
        self, memory_factory: Callable[..., Any], settings: MemorySettings
    ) -> str:
        """Queue a policy change and a review resolution for one tenant."""
        memory = await memory_factory(embedder=_DeterministicEmbedder())
        graph = await memory.graph.create(graph_id="audit-chain")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[],
            edge_types=[EdgeType(name="LIVES_IN", cardinality="single")],
        )
        moment = datetime(2024, 1, 1, tzinfo=UTC)
        for name in ("Pune", "Berlin"):
            added = await memory.graph.edge.add(
                graph.uuid,
                source_node=EdgeNodeRef(name="Alice"),
                target_node=EdgeNodeRef(name=name),
                fact_name="LIVES_IN",
                fact=f"Alice lives in {name}",
                valid_at=moment,
                source_class=SourceClass.SELF,
            )
            assert (await memory.task.wait(added.task.uuid, timeout=10)).status == (
                "succeeded"
            )
        policy_task = await memory.policy.set(
            AuthorityPolicy(
                class_rank={
                    **AuthorityPolicy().class_rank,
                    SourceClass.RECORD: 5,
                }
            ),
            actor="operator",
            reason="review policy",
            expected_version=0,
            graph_uuid=graph.uuid,
        )
        assert (await memory.task.wait(policy_task.uuid, timeout=10)).status == (
            "succeeded"
        )
        reviews = await memory.graph.review.list(graph.uuid)
        await memory.graph.review.resolve(
            graph.uuid,
            reviews.items[0].uuid,
            resolution="accept",
            actor="reviewer",
        )
        return graph.uuid

    async def test_chain_links_policy_and_review_actions(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """Link each audit row to the hash of the row before it."""
        await self._record_actions(memory_factory, settings)
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            rows = await memory_store.read(
                lambda transaction: transaction.list_audit(tenant)
            )
        finally:
            await memory_store.close()

        actions = [row["action"] for row in rows]
        assert actions == ["policy.set", "review.resolve"]
        assert [row["seq"] for row in rows] == [1, 2]
        assert rows[1]["prev_hash"] == rows[0]["hash"]
        assert all(digest(row) == row["hash"] for row in rows)

    async def test_edited_row_fails_recomputation(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """Detect an edited payload when the chain is recomputed."""
        await self._record_actions(memory_factory, settings)
        with StateDatabase(settings) as connection:
            connection.execute(
                "UPDATE audit_log SET payload = ? WHERE tenant = ? AND seq = ?",
                (json.dumps({"edited": True}), tenant, 1),
            )
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            rows = await memory_store.read(
                lambda transaction: transaction.list_audit(tenant)
            )
        finally:
            await memory_store.close()

        assert digest(rows[0]) != rows[0]["hash"]
        assert digest(rows[1]) == rows[1]["hash"]
