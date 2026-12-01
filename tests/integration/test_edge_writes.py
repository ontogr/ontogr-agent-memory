"""Verify that direct edge writes commit claims and publish derived facts."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest

from ontogr_mem.errors import IdempotencyConflictError, NotFoundError
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.ontology import EdgeType
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.database import StateDatabase
from tests.integration.helpers.replay import RecordedEmbedder, recording_path


class StubEmbedder:
    """Provide vectors without an external request for conflict checks."""

    model_name = "recording-test"
    dimensions = 2

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one fixed vector for each input text."""
        return [[0.0, 1.0] for _ in texts]


class BlockingEmbedder(StubEmbedder):
    """Hold edge tasks until both submissions are queued."""

    def __init__(self) -> None:
        """Create events that coordinate concurrent task claims."""
        self.release = asyncio.Event()
        self.both_started = asyncio.Event()
        self.calls = 0

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Signal two concurrent task claims before releasing their embeddings."""
        self.calls += 1
        if self.calls >= 2:
            self.both_started.set()
        await self.release.wait()
        return await super().embed(texts)


class TestGraphEdge:
    """Exercise edge submissions against SQLite and FalkorDB."""

    async def test_add_edge_succeeds_with_edge_and_claim_uuids(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """Wait for one edge write and read its derived fact back."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="edge-writes")
        result = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
        )

        done = await memory.task.wait(result.task.uuid, timeout=10)

        assert done.status == "succeeded"
        assert done.result is not None
        assert done.result.edge_uuid == result.edge_uuid
        assert done.result.claim_uuids == result.claim_uuids
        assert len(result.claim_uuids) == 1
        edge = await memory.graph.edge.get(graph.uuid, result.edge_uuid)
        assert edge.name == "WORKS_WITH"
        assert edge.fact == "Lyra works with Orion"
        assert edge.source_node_name == "Lyra"
        assert edge.target_node_name == "Orion"
        assert_artifact(
            recording_path(
                "test_edge_writes",
                "test_add_edge_succeeds_with_edge_and_claim_uuids",
                kind="artifacts",
            ),
            {"status": done.status, "predicate": edge.name, "fact": edge.fact},
        )

    async def test_task_result_uses_fact_that_kept_the_new_claim(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Return the earlier fact UUID when derivation adds support to it."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="edge-retained-fact-id")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[],
            edge_types=[EdgeType(name="LIVES_IN", cardinality="single")],
        )
        first = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Nora"),
            target_node=EdgeNodeRef(name="Pune"),
            fact_name="LIVES_IN",
            fact="Nora lives in Pune.",
            valid_at=datetime(2030, 1, 1, tzinfo=UTC),
            invalid_at=datetime(2031, 1, 1, tzinfo=UTC),
        )
        first_done = await memory.task.wait(first.task.uuid, timeout=10)
        assert first_done.status == "succeeded"

        second = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Nora"),
            target_node=EdgeNodeRef(name="Pune"),
            fact_name="LIVES_IN",
            fact="Nora resides in Pune.",
            valid_at=datetime(2030, 1, 1, tzinfo=UTC),
            invalid_at=datetime(2031, 1, 1, tzinfo=UTC),
        )
        second_done = await memory.task.wait(second.task.uuid, timeout=10)
        assert second_done.status == "succeeded"
        assert second_done.result is not None
        assert second_done.result.edge_uuid == first.edge_uuid
        explanation = await memory.graph.edge.explain(
            graph.uuid, second_done.result.edge_uuid
        )
        assert second.claim_uuids[0] in {item.claim.uuid for item in explanation.claims}
        assert_artifact(
            recording_path(
                "test_edge_writes",
                "test_task_result_uses_fact_that_kept_the_new_claim",
                kind="artifacts",
            ),
            {
                "task_result_uses_retained_fact": (
                    second_done.result.edge_uuid == first.edge_uuid
                ),
                "new_claim_is_explained": second.claim_uuids[0]
                in {item.claim.uuid for item in explanation.claims},
            },
        )

    async def test_repeat_key_returns_original_task(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """Return the original task when a key is reused with the same arguments."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="edge-idempotency")
        arguments = {
            "source_node": EdgeNodeRef(name="Lyra"),
            "target_node": EdgeNodeRef(name="Orion"),
            "fact_name": "WORKS_WITH",
            "fact": "Lyra works with Orion",
            "idempotency_key": "edge-write-1",
        }
        first = await memory.graph.edge.add(graph.uuid, **arguments)
        second = await memory.graph.edge.add(graph.uuid, **arguments)

        assert second.task.uuid == first.task.uuid
        assert second.edge_uuid == first.edge_uuid
        assert second.claim_uuids == first.claim_uuids
        done = await memory.task.wait(second.task.uuid, timeout=10)
        assert done.status == "succeeded"
        assert done.result is not None
        assert done.result.claim_uuids == [first.claim_uuids[0]]
        assert_artifact(
            recording_path(
                "test_edge_writes",
                "test_repeat_key_returns_original_task",
                kind="artifacts",
            ),
            {"same_task": second.task.uuid == first.task.uuid, "status": done.status},
        )

    async def test_queued_edges_resolve_the_same_new_node_at_commit(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Two queued edges converge on one node and report their derived facts."""
        embedder = BlockingEmbedder()
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="edge-commit-resolution")
        first = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
        )
        second = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Vega"),
            fact_name="KNOWS",
            fact="Lyra knows Vega",
        )
        await asyncio.wait_for(embedder.both_started.wait(), timeout=10)
        embedder.release.set()
        completed = [
            await memory.task.wait(first.task.uuid, timeout=10),
            await memory.task.wait(second.task.uuid, timeout=10),
        ]
        nodes = await memory.graph.node.list(graph.uuid)

        assert all(task.status == "succeeded" for task in completed)
        assert completed[0].result is not None
        assert completed[1].result is not None
        assert (
            completed[0].result.source_node_uuid == completed[1].result.source_node_uuid
        )
        assert completed[0].result.edge_uuid == first.edge_uuid
        assert completed[1].result.edge_uuid == second.edge_uuid
        assert sum(node.name == "Lyra" for node in nodes.items) == 1
        assert_artifact(
            recording_path(
                "test_edge_writes",
                "test_queued_edges_resolve_the_same_new_node_at_commit",
                kind="artifacts",
            ),
            {
                "shared_subject": completed[0].result.source_node_uuid
                == completed[1].result.source_node_uuid,
                "edge_results_match": [
                    completed[0].result.edge_uuid == first.edge_uuid,
                    completed[1].result.edge_uuid == second.edge_uuid,
                ],
                "lyra_count": sum(node.name == "Lyra" for node in nodes.items),
            },
        )

    async def test_reused_key_with_other_arguments_raises_conflict(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Reject a reused key whose arguments differ from the first request."""
        memory = await memory_factory(embedder=StubEmbedder(), run_worker=False)
        graph = await memory.graph.create(graph_id="edge-conflict")
        await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
            idempotency_key="edge-write-1",
        )

        with pytest.raises(IdempotencyConflictError):
            await memory.graph.edge.add(
                graph.uuid,
                source_node=EdgeNodeRef(name="Lyra"),
                target_node=EdgeNodeRef(name="Orion"),
                fact_name="WORKS_WITH",
                fact="Lyra advises Orion",
                idempotency_key="edge-write-1",
            )
        assert_artifact(
            recording_path(
                "test_edge_writes",
                "test_reused_key_with_other_arguments_raises_conflict",
                kind="artifacts",
            ),
            {"conflict_rejected": True},
        )

    async def test_as_of_excludes_a_fact_valid_later(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """An edge that starts later is absent at an earlier world time."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="edge-as-of")
        result = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
            valid_at=datetime(2030, 1, 1, tzinfo=UTC),
        )
        done = await memory.task.wait(result.task.uuid, timeout=10)

        assert done.status == "succeeded"
        with pytest.raises(NotFoundError):
            await memory.graph.edge.get(
                graph.uuid,
                result.edge_uuid,
                as_of=datetime(2029, 1, 1, tzinfo=UTC),
            )
        assert_artifact(
            recording_path(
                "test_edge_writes",
                "test_as_of_excludes_a_fact_valid_later",
                kind="artifacts",
            ),
            {"status": done.status, "excluded_before_validity": True},
        )

    async def test_known_at_shows_the_state_before_a_later_claim(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """A prior record-time read sees the original open fact state."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="edge-known-at")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[],
            edge_types=[EdgeType(name="LIVES_IN", cardinality="single")],
        )
        first = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Pune"),
            fact_name="LIVES_IN",
            fact="Lyra lives in Pune",
            valid_at=datetime(2030, 1, 1, tzinfo=UTC),
        )
        assert (
            await memory.task.wait(first.task.uuid, timeout=10)
        ).status == "succeeded"
        known_at = datetime.now(UTC)
        second = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Berlin"),
            fact_name="LIVES_IN",
            fact="Lyra lives in Berlin",
            valid_at=datetime(2031, 1, 1, tzinfo=UTC),
        )
        assert (
            await memory.task.wait(second.task.uuid, timeout=10)
        ).status == "succeeded"

        before = await memory.graph.edge.get(
            graph.uuid, first.edge_uuid, known_at=known_at
        )
        after = await memory.graph.edge.get(graph.uuid, first.edge_uuid)
        assert before.invalid_at is None
        assert after.invalid_at is not None
        assert_artifact(
            recording_path(
                "test_edge_writes",
                "test_known_at_shows_the_state_before_a_later_claim",
                kind="artifacts",
            ),
            {
                "before_open": before.invalid_at is None,
                "after_closed": after.invalid_at is not None,
            },
        )

    async def test_update_voids_old_statement_and_expires_its_fact(
        self,
        memory_factory: Callable[..., Any],
        settings: MemorySettings,
    ) -> None:
        """An update voids the old claim and keeps its expired fact in history."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="edge-update")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[],
            edge_types=[EdgeType(name="LIVES_IN", cardinality="single")],
        )
        first = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Pune"),
            fact_name="LIVES_IN",
            fact="Lyra lives in Pune",
        )
        assert (
            await memory.task.wait(first.task.uuid, timeout=10)
        ).status == "succeeded"
        before = await memory.graph.edge.get(graph.uuid, first.edge_uuid)

        updated = await memory.graph.edge.update(
            graph.uuid,
            first.edge_uuid,
            fact="Lyra lives in Berlin",
            attributes={"source": "directory"},
        )

        assert updated.uuid != first.edge_uuid
        assert updated.fact == "Lyra lives in Berlin"
        assert updated.attributes == {"source": "directory"}
        assert (await memory.graph.edge.get(graph.uuid, updated.uuid)).fact == (
            "Lyra lives in Berlin"
        )
        with StateDatabase(settings) as connection:
            old_fact = connection.execute(
                "SELECT expired_at FROM facts WHERE uuid=?", (first.edge_uuid,)
            ).fetchone()
            voids = connection.execute(
                "SELECT COUNT(*) FROM claims WHERE graph_uuid=? AND kind='void'",
                (graph.uuid,),
            ).fetchone()[0]
            history = connection.execute(
                "SELECT COUNT(*) FROM fact_history WHERE fact_uuid=?",
                (first.edge_uuid,),
            ).fetchone()[0]
        assert old_fact is not None and old_fact[0] is not None
        assert voids == 1
        assert updated.episode_uuids != before.episode_uuids
        claims = (await memory.graph.claim.list(graph.uuid)).items
        assert {claim.source_class for claim in claims} == {SourceClass.UNLABELED}
        assert history >= 1
        assert before.fact == "Lyra lives in Pune"
        assert_artifact(
            recording_path(
                "test_edge_writes",
                "test_update_voids_old_statement_and_expires_its_fact",
                kind="artifacts",
            ),
            {
                "new_fact": updated.fact,
                "new_uuid": updated.uuid != first.edge_uuid,
                "old_fact_expired": old_fact[0] is not None,
                "void_claims": voids,
            },
        )

    async def test_a_repeated_statement_adds_support_to_one_edge(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Writing one statement twice yields one edge with both episodes."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="edge-repeat-statement")
        results = []
        for _ in range(2):
            result = await memory.graph.edge.add(
                graph.uuid,
                source_node=EdgeNodeRef(name="Lyra"),
                target_node=EdgeNodeRef(name="Pune"),
                fact_name="LIVES_IN",
                fact="Lyra lives in Pune",
            )
            await memory.task.wait(result.task.uuid, timeout=10)
            results.append(result)

        edges = (await memory.graph.edge.list(graph.uuid)).items

        assert [edge.fact for edge in edges] == ["Lyra lives in Pune"]
        assert len(edges[0].episode_uuids) == 2

    async def test_update_of_a_higher_ranked_fact_opens_a_review(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A correction cannot replace a statement from a stronger source."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="edge-update-outranked")
        first = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Pune"),
            fact_name="LIVES_IN",
            fact="Lyra lives in Pune",
            source_class=SourceClass.RECORD,
        )
        await memory.task.wait(first.task.uuid, timeout=10)

        kept = await memory.graph.edge.update(
            graph.uuid, first.edge_uuid, fact="Lyra lives in Berlin"
        )

        assert kept.uuid == first.edge_uuid
        assert kept.fact == "Lyra lives in Pune"
        reviews = await memory.graph.review.list(graph.uuid)
        assert [item.kind for item in reviews.items] == ["outranked_correction"]

    async def test_delete_keeps_earlier_corrections(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Deleting the newest correction restores only the statement before it."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="edge-delete-chain")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[],
            edge_types=[EdgeType(name="LIVES_IN", cardinality="single")],
        )
        first = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Pune"),
            fact_name="LIVES_IN",
            fact="Lyra lives in Pune",
        )
        await memory.task.wait(first.task.uuid, timeout=10)
        second = await memory.graph.edge.update(
            graph.uuid, first.edge_uuid, fact="Lyra lives in Berlin"
        )
        third = await memory.graph.edge.update(
            graph.uuid, second.uuid, fact="Lyra lives in Delhi"
        )

        deletion = await memory.graph.edge.delete(
            graph.uuid, third.uuid, idempotency_key="delete-newest"
        )
        done = await memory.task.wait(deletion.uuid, timeout=10)
        repeated = await memory.graph.edge.delete(
            graph.uuid, third.uuid, idempotency_key="delete-newest"
        )

        assert done.status == "succeeded"
        assert repeated.uuid == deletion.uuid
        edges = (await memory.graph.edge.list(graph.uuid)).items
        assert [edge.fact for edge in edges] == ["Lyra lives in Berlin"]

    async def test_delete_reopens_earlier_fact_with_review(
        self,
        memory_factory: Callable[..., Any],
        settings: MemorySettings,
    ) -> None:
        """Deleting the current edge reopens the fact it replaced."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="edge-delete")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[],
            edge_types=[EdgeType(name="LIVES_IN", cardinality="single")],
        )
        first = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Pune"),
            fact_name="LIVES_IN",
            fact="Lyra lives in Pune",
        )
        assert (
            await memory.task.wait(first.task.uuid, timeout=10)
        ).status == "succeeded"
        updated = await memory.graph.edge.update(
            graph.uuid, first.edge_uuid, fact="Lyra lives in Berlin"
        )
        current = await memory.graph.edge.get(graph.uuid, updated.uuid)
        deletion = await memory.graph.edge.delete(graph.uuid, current.uuid)
        done = await memory.task.wait(deletion.uuid, timeout=10)

        assert done.status == "succeeded"
        reopened = await memory.graph.edge.get(graph.uuid, first.edge_uuid)
        assert reopened.fact == "Lyra lives in Pune"
        reviews = await memory.graph.review.list(graph.uuid, status="open")
        assert any(item.kind == "reopened" for item in reviews.items)
        claims = await memory.graph.claim.list(graph.uuid)
        assert not any(claim.fact == "Lyra lives in Berlin" for claim in claims.items)
        with StateDatabase(settings) as connection:
            current_rows = connection.execute(
                "SELECT COUNT(*) FROM facts WHERE uuid=?", (current.uuid,)
            ).fetchone()[0]
        assert current_rows == 0
        assert_artifact(
            recording_path(
                "test_edge_writes",
                "test_delete_reopens_earlier_fact_with_review",
                kind="artifacts",
            ),
            {
                "status": done.status,
                "reopened": reopened.fact,
                "reopened_review": any(
                    item.kind == "reopened" for item in reviews.items
                ),
                "deleted_fact": current_rows == 0,
            },
        )
