"""Verify that invalidating an edge ends its validity without erasing its history.

The invalidation records an end claim in its own episode. Current reads stop
returning the fact, reads at an earlier world time still return it, reads at a
record time before the call are unchanged, and a lower-ranked invalidation opens
a review item instead of ending the fact.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ontogr_mem.errors import NotFoundError
from ontogr_mem.evaluation.scripted import FixedEmbedder
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.policy import SourceClass
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import recording_path


def _artifact(test: str) -> Path:
    """Return the checked-in artifact path of one test in this module."""
    return recording_path("test_edge_invalidate", test, kind="artifacts")


class TestGraphEdgeInvalidate:
    """Exercise edge invalidation against SQLite and Postgres."""

    async def test_current_reads_drop_the_invalidated_fact(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Stop returning an invalidated fact from current reads."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="edge-invalidate-current")
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
        )
        assert (await memory.task.wait(added.task.uuid, timeout=10)).status == (
            "succeeded"
        )

        task = await memory.graph.edge.invalidate(graph.uuid, added.edge_uuid)
        done = await memory.task.wait(task.uuid, timeout=10)

        assert done.status == "succeeded"
        with_current_read = True
        try:
            await memory.graph.edge.get(graph.uuid, added.edge_uuid)
        except NotFoundError:
            with_current_read = False
        assert_artifact(
            _artifact("test_current_reads_drop_the_invalidated_fact"),
            {
                "status": done.status,
                "fact_in_current_reads": with_current_read,
            },
        )

    async def test_as_of_before_the_invalid_date_still_returns_the_fact(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Keep the fact visible at world times before its stated end."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="edge-invalidate-as-of")
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
        )
        assert (await memory.task.wait(added.task.uuid, timeout=10)).status == (
            "succeeded"
        )
        task = await memory.graph.edge.invalidate(
            graph.uuid,
            added.edge_uuid,
            invalid_at=datetime(2020, 1, 1, tzinfo=UTC),
        )
        assert (await memory.task.wait(task.uuid, timeout=10)).status == "succeeded"

        before = await memory.graph.edge.get(
            graph.uuid,
            added.edge_uuid,
            as_of=datetime(2019, 6, 1, tzinfo=UTC),
        )
        after = None
        with contextlib.suppress(NotFoundError):
            after = await memory.graph.edge.get(
                graph.uuid,
                added.edge_uuid,
                as_of=datetime(2021, 1, 1, tzinfo=UTC),
            )
        assert_artifact(
            _artifact("test_as_of_before_the_invalid_date_still_returns_the_fact"),
            {
                "fact_before_invalid_date": before.fact,
                "fact_after_invalid_date": None if after is None else after.fact,
            },
        )

    async def test_known_at_before_the_call_shows_the_fact_unchanged(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Read the state recorded before the invalidation as still current."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="edge-invalidate-known-at")
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
        )
        assert (await memory.task.wait(added.task.uuid, timeout=10)).status == (
            "succeeded"
        )
        known_before = datetime.now(UTC)
        task = await memory.graph.edge.invalidate(graph.uuid, added.edge_uuid)
        assert (await memory.task.wait(task.uuid, timeout=10)).status == "succeeded"

        recorded = await memory.graph.edge.get(
            graph.uuid, added.edge_uuid, known_at=known_before
        )
        assert_artifact(
            _artifact("test_known_at_before_the_call_shows_the_fact_unchanged"),
            {
                "fact": recorded.fact,
                "invalid_at": None if recorded.invalid_at is None else "set",
            },
        )

    async def test_explain_shows_the_end_claim_and_its_reason(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """List the end claim with its episode, whose content holds the reason."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="edge-invalidate-explain")
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
        )
        assert (await memory.task.wait(added.task.uuid, timeout=10)).status == (
            "succeeded"
        )
        task = await memory.graph.edge.invalidate(
            graph.uuid,
            added.edge_uuid,
            reason="Project ended",
        )
        assert (await memory.task.wait(task.uuid, timeout=10)).status == "succeeded"

        explanation = await memory.graph.edge.explain(graph.uuid, added.edge_uuid)
        ends = [item for item in explanation.claims if item.claim.kind == "end"]
        assert len(ends) == 1
        episode = await memory.graph.episode.get(graph.uuid, ends[0].claim.episode_uuid)
        assert_artifact(
            _artifact("test_explain_shows_the_end_claim_and_its_reason"),
            {
                "end_claim_status": ends[0].status,
                "end_claim_fact": ends[0].claim.fact,
                "episode_content": episode.content,
            },
        )

    async def test_lower_ranked_invalidation_opens_a_review(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Keep the fact and open a review when a stronger claim outranks the end."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="edge-invalidate-review")
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
            source_class=SourceClass.RECORD,
        )
        assert (await memory.task.wait(added.task.uuid, timeout=10)).status == (
            "succeeded"
        )
        task = await memory.graph.edge.invalidate(
            graph.uuid,
            added.edge_uuid,
            invalid_at=datetime(2020, 1, 1, tzinfo=UTC),
        )
        assert (await memory.task.wait(task.uuid, timeout=10)).status == "succeeded"

        edge = await memory.graph.edge.get(graph.uuid, added.edge_uuid)
        reviews = await memory.graph.review.list(graph.uuid)
        assert_artifact(
            _artifact("test_lower_ranked_invalidation_opens_a_review"),
            {
                "fact_still_current": edge.fact,
                "review_kinds": [item.kind for item in reviews.items],
                "review_statuses": [item.status for item in reviews.items],
            },
        )

    async def test_repeating_a_call_with_the_same_key_returns_the_first_task(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Collapse a retry that leaves the invalidation time to the default."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="edge-invalidate-retry")
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="WORKS_WITH",
            fact="Lyra works with Orion",
        )
        assert (await memory.task.wait(added.task.uuid, timeout=10)).status == (
            "succeeded"
        )

        first = await memory.graph.edge.invalidate(
            graph.uuid, added.edge_uuid, idempotency_key="retry"
        )
        second = await memory.graph.edge.invalidate(
            graph.uuid, added.edge_uuid, idempotency_key="retry"
        )

        assert second.uuid == first.uuid
