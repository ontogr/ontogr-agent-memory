"""Verify consolidation: feedback scores, dry runs, archiving and its removal.

Archiving thresholds are set through the environment, so that fresh facts fall
under them. The consolidation task itself never changes claims or facts: a fact
read before a run equals the same fact read after it.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest

from ontogr_mem.errors import NotFoundError
from ontogr_mem.evaluation.scripted import FixedEmbedder
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.tasks import Task
from ontogr_mem.projection.ops import UpsertEntity, UpsertFact
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.database import StateDatabase
from tests.integration.helpers.tasks import wait_until_removed


_CONSOLIDATION_TABLES = ("feedback", "access_events", "importance", "archive")


@pytest.fixture
def archive_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    """Archive every fact, including ones written a moment ago."""
    monkeypatch.setenv("MEMORY_CONSOLIDATION_PRUNE__ARCHIVE_BELOW", "1.0")
    monkeypatch.setenv("MEMORY_CONSOLIDATION_PRUNE__MIN_AGE_DAYS", "0")


async def _graph_with_two_edges(memory: Any, graph_id: str) -> tuple[str, str, str]:
    """Create a graph with Lyra linked to Orion and to Vega.

    Returns:
        The graph identifier and the identifiers of the two edges.
    """
    graph = await memory.graph.create(graph_id=graph_id)
    first = await memory.graph.edge.add(
        graph.uuid,
        source_node=EdgeNodeRef(name="Lyra"),
        target_node=EdgeNodeRef(name="Orion"),
        fact_name="WORKS_WITH",
        fact="Lyra works with Orion",
    )
    assert (await memory.task.wait(first.task.uuid, timeout=30)).status == "succeeded"
    second = await memory.graph.edge.add(
        graph.uuid,
        source_node=EdgeNodeRef(name="Lyra"),
        target_node=EdgeNodeRef(name="Vega"),
        fact_name="KNOWS",
        fact="Lyra knows Vega",
    )
    assert (await memory.task.wait(second.task.uuid, timeout=30)).status == (
        "succeeded"
    )
    return graph.uuid, first.edge_uuid, second.edge_uuid


async def _consolidate(memory: Any, graph_uuid: str, *, dry_run: bool) -> Task:
    """Queue one consolidation run and return it once it has finished."""
    task = await memory.graph.consolidate(graph_uuid, dry_run=dry_run)
    done = await memory.task.wait(task.uuid, timeout=30)
    assert done.status == "succeeded"
    return done


def _edge_score(scores: list[Any], edge_uuid: str) -> float:
    """Return the stored importance score of one edge."""
    return next(score.score for score in scores if score.target_uuid == edge_uuid)


def _record_access(
    settings: MemorySettings, tenant: str, graph_uuid: str, uuid: str
) -> None:
    """Write one access event for an item, which has no public writer yet."""
    with StateDatabase(settings) as connection:
        connection.execute(
            """
            INSERT INTO access_events
                (uuid, tenant, graph_uuid, target_uuid, kind, accessed_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid4()),
                tenant,
                graph_uuid,
                uuid,
                "entity",
                datetime.now(UTC).isoformat(timespec="microseconds"),
            ),
        )


def _rows_for_targets(settings: MemorySettings, targets: list[str]) -> dict[str, int]:
    """Count the consolidation rows that point at any of the targets."""
    counts: dict[str, int] = {}
    marks = ", ".join("?" for _ in targets)
    with StateDatabase(settings) as connection:
        for table in _CONSOLIDATION_TABLES:
            counts[table] = connection.fetch_one(
                f"SELECT COUNT(*) FROM {table} WHERE target_uuid IN ({marks})",
                targets,
            )[0]
    return counts


class TestConsolidationMemory:
    """Run consolidation through the public client and check what it changes."""

    async def test_feedback_raises_the_score_of_the_rated_edge(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A useful rating on an edge raises the next stored score of that edge."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph_uuid, rated, _other = await _graph_with_two_edges(
            memory, "feedback-scores"
        )
        await _consolidate(memory, graph_uuid, dry_run=False)
        before = _edge_score(
            (await memory.graph.consolidation_report(graph_uuid)).scores, rated
        )

        await memory.graph.feedback.add(
            graph_uuid, edge_uuid=rated, score=1.0, note="useful"
        )
        await _consolidate(memory, graph_uuid, dry_run=False)
        after = _edge_score(
            (await memory.graph.consolidation_report(graph_uuid)).scores, rated
        )

        assert after > before

    async def test_dry_run_reports_the_run_and_changes_nothing(
        self, memory_factory: Callable[..., Any], archive_everything: None
    ) -> None:
        """A dry run counts what it would archive and writes no score or archive row."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph_uuid, _rated, _other = await _graph_with_two_edges(memory, "dry-run")

        done = await _consolidate(memory, graph_uuid, dry_run=True)

        assert done.result is not None
        assert done.result.counts == {
            "nodes": 3,
            "edges": 2,
            "to_archive": 2,
            "archived": 0,
        }
        report = await memory.graph.consolidation_report(graph_uuid)
        assert report.scores == []
        assert report.archived == []
        assert len((await memory.graph.edge.list(graph_uuid)).items) == 2

    async def test_archived_edges_are_hidden_until_include_archived(
        self, memory_factory: Callable[..., Any], archive_everything: None
    ) -> None:
        """Archived edges leave default reads and stay readable with the flag."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph_uuid, rated, other = await _graph_with_two_edges(memory, "archive-reads")

        done = await _consolidate(memory, graph_uuid, dry_run=False)

        assert done.result is not None
        assert done.result.counts == {
            "nodes": 3,
            "edges": 2,
            "to_archive": 2,
            "archived": 2,
        }
        assert (await memory.graph.edge.list(graph_uuid)).items == []
        with pytest.raises(NotFoundError):
            await memory.graph.edge.get(graph_uuid, rated)
        hidden = await memory.graph.edge.list(graph_uuid, include_archived=True)
        assert {edge.uuid for edge in hidden.items} == {rated, other}
        revealed = await memory.graph.edge.get(graph_uuid, rated, include_archived=True)
        assert revealed.uuid == rated
        report = await memory.graph.consolidation_report(graph_uuid)
        assert {item.target_uuid for item in report.archived} == {rated, other}

    async def test_restored_edge_returns_to_default_reads_and_projection(
        self,
        memory_factory: Callable[..., Any],
        archive_everything: None,
        settings: MemorySettings,
        tenant: str,
    ) -> None:
        """A restored edge leaves the archive, reads by default and is projected."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph_uuid, rated, other = await _graph_with_two_edges(memory, "restore-edge")
        await _consolidate(memory, graph_uuid, dry_run=False)

        restored = await memory.graph.edge.restore(graph_uuid, rated)
        assert (await memory.task.wait(restored.uuid, timeout=30)).status == (
            "succeeded"
        )

        assert (await memory.graph.edge.get(graph_uuid, rated)).uuid == rated
        listed = await memory.graph.edge.list(graph_uuid)
        assert [edge.uuid for edge in listed.items] == [rated]
        report = await memory.graph.consolidation_report(graph_uuid)
        assert [item.target_uuid for item in report.archived] == [other]
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            _embedding, operations, _vectors = await memory_store.read(
                lambda transaction: transaction.projection_snapshot(tenant, graph_uuid)
            )
        finally:
            await memory_store.close()
        assert [op.uuid for op in operations if isinstance(op, UpsertFact)] == [rated]

    async def test_projection_snapshot_keeps_archived_facts_out(
        self,
        memory_factory: Callable[..., Any],
        archive_everything: None,
        settings: MemorySettings,
        tenant: str,
    ) -> None:
        """Keep archived facts out of the projection snapshot."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph_uuid, _rated, _other = await _graph_with_two_edges(
            memory, "archive-rebuild"
        )
        await _consolidate(memory, graph_uuid, dry_run=False)

        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            _embedding, operations, _vectors = await memory_store.read(
                lambda transaction: transaction.projection_snapshot(tenant, graph_uuid)
            )
        finally:
            await memory_store.close()

        assert [op for op in operations if isinstance(op, UpsertFact)] == []
        entities = [op for op in operations if isinstance(op, UpsertEntity)]
        assert len(entities) == 3

    async def test_consolidation_leaves_the_derived_facts_unchanged(
        self, memory_factory: Callable[..., Any], archive_everything: None
    ) -> None:
        """Facts read with archived ones included match before and after a run."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph_uuid, rated, _other = await _graph_with_two_edges(memory, "derivation")
        before = await memory.graph.edge.list(graph_uuid, include_archived=True)

        await memory.graph.feedback.add(graph_uuid, edge_uuid=rated, score=0.0)
        await _consolidate(memory, graph_uuid, dry_run=False)
        after = await memory.graph.edge.list(graph_uuid, include_archived=True)

        assert [edge.model_dump(mode="json") for edge in after.items] == [
            edge.model_dump(mode="json") for edge in before.items
        ]

    async def test_erasing_a_person_removes_their_consolidation_rows(
        self,
        memory_factory: Callable[..., Any],
        archive_everything: None,
        settings: MemorySettings,
        tenant: str,
    ) -> None:
        """Erasure removes the person's feedback, score, archive and access rows."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph_uuid, rated, other = await _graph_with_two_edges(memory, "erase-rows")
        nodes = await memory.graph.node.list(graph_uuid)
        lyra = next(node.uuid for node in nodes.items if node.name == "Lyra")
        await memory.graph.feedback.add(graph_uuid, node_uuid=lyra, score=0.2)
        await memory.graph.feedback.add(graph_uuid, edge_uuid=rated, score=0.2)
        await _consolidate(memory, graph_uuid, dry_run=False)
        _record_access(settings, tenant, graph_uuid, lyra)
        targets = [lyra, rated, other]
        assert all(count > 0 for count in _rows_for_targets(settings, targets).values())

        plan = await memory.privacy.plan_erasure(graph_uuid, node_uuid=lyra)
        erased = await memory.privacy.erase(plan_token=plan.plan_token, actor="tester")

        assert (await memory.task.wait(erased.uuid, timeout=30)).status == "succeeded"
        assert _rows_for_targets(settings, targets) == dict.fromkeys(
            _CONSOLIDATION_TABLES, 0
        )

    async def test_clearing_the_tenant_removes_every_consolidation_row(
        self,
        memory_factory: Callable[..., Any],
        archive_everything: None,
        settings: MemorySettings,
        tenant: str,
    ) -> None:
        """A tenant clear leaves none of the four consolidation tables populated."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph_uuid, rated, other = await _graph_with_two_edges(memory, "clear-rows")
        await memory.graph.feedback.add(graph_uuid, edge_uuid=rated, score=0.2)
        await _consolidate(memory, graph_uuid, dry_run=False)
        _record_access(settings, tenant, graph_uuid, other)

        plan = await memory.data.plan_clear()
        cleared = await memory.data.clear(plan.plan_token)

        await wait_until_removed(memory, cleared.uuid)
        with StateDatabase(settings) as connection:
            for table in _CONSOLIDATION_TABLES:
                remaining = connection.fetch_one(
                    f"SELECT COUNT(*) FROM {table} WHERE tenant = ?", (tenant,)
                )[0]
                assert remaining == 0, table
