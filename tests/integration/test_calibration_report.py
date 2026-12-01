"""Check calibration evidence, suggestions, previews and report tokens."""

from collections.abc import Callable
from typing import Any

from ontogr_mem.models.policy import AuthorityPolicy, SourceClass
from tests.integration.calibration_support import (
    CalibrationEmbedder,
    seed_calibration_claims,
)


class TestCalibrationReport:
    """Exercise read-only calibration reports through the public client."""

    async def _graph(
        self, memory_factory: Callable[..., Any], graph_id: str
    ) -> tuple[Any, Any]:
        memory = await memory_factory(embedder=CalibrationEmbedder())
        graph = await memory.graph.create(graph_id=graph_id)
        return memory, graph

    async def test_needs_twenty_claims_and_three_weighted_errors(
        self, memory_factory: Callable[..., Any], settings: Any, tenant: str
    ) -> None:
        """A group needs twenty assertions and three weighted errors."""
        memory, graph = await self._graph(memory_factory, "calibration-threshold")
        await seed_calibration_claims(
            settings, tenant, graph.uuid, corrected_count=6, control_count=200
        )

        report = await memory.policy.calibration_report(graph_uuid=graph.uuid)

        class_suggestion = next(
            item for item in report.suggestions if item.kind == "demote_class"
        )
        assert class_suggestion.source_class == SourceClass.RECORD
        assert class_suggestion.claims == 20
        assert class_suggestion.errors == 3

    async def test_bad_class_is_suggested_and_clean_class_is_not(
        self, memory_factory: Callable[..., Any], settings: Any, tenant: str
    ) -> None:
        """Flag a class with separated errors and leave the clean class alone."""
        memory, graph = await self._graph(memory_factory, "calibration-classes")
        await seed_calibration_claims(
            settings, tenant, graph.uuid, corrected_count=8, control_count=200
        )

        report = await memory.policy.calibration_report(graph_uuid=graph.uuid)

        classes = {
            item.source_class
            for item in report.suggestions
            if item.kind == "demote_class"
        }
        assert SourceClass.RECORD in classes
        assert SourceClass.PRIMARY not in classes

    async def test_bad_predicate_is_softened_without_moving_the_class(
        self, memory_factory: Callable[..., Any], settings: Any, tenant: str
    ) -> None:
        """Report a narrow predicate demotion when class-wide evidence is clean."""
        memory, graph = await self._graph(memory_factory, "calibration-predicate")
        await seed_calibration_claims(
            settings,
            tenant,
            graph.uuid,
            corrected_count=8,
            control_count=200,
            control_class="record",
        )

        report = await memory.policy.calibration_report(graph_uuid=graph.uuid)

        narrow = [
            item for item in report.suggestions if item.kind == "soften_predicate"
        ]
        assert any(item.predicate == "RANKED_AT" for item in narrow)
        assert not any(item.kind == "demote_class" for item in report.suggestions)

    async def test_source_suggestion_uses_origin_for_copies(
        self, memory_factory: Callable[..., Any], settings: Any, tenant: str
    ) -> None:
        """Sources sharing one origin are calibrated as a single source."""
        memory, graph = await self._graph(memory_factory, "calibration-origins")
        await seed_calibration_claims(
            settings,
            tenant,
            graph.uuid,
            corrected_count=20,
            control_count=200,
            source_id="feed-alpha",
            origin_id="shared-origin",
            control_source_id="feed-beta",
            control_origin_id="shared-origin",
        )
        await seed_calibration_claims(
            settings,
            tenant,
            graph.uuid,
            bad_count=0,
            control_count=200,
            control_source_id="feed-gamma",
            control_origin_id="control-origin",
        )

        report = await memory.policy.calibration_report(graph_uuid=graph.uuid)

        sources = {
            item.source for item in report.suggestions if item.kind == "demote_source"
        }
        assert "shared-origin" in sources
        assert "feed-alpha" not in sources

    async def test_suggestions_never_promote(
        self, memory_factory: Callable[..., Any], settings: Any, tenant: str
    ) -> None:
        """Every suggested policy change has a negative rank delta."""
        memory, graph = await self._graph(memory_factory, "calibration-demotions")
        await seed_calibration_claims(
            settings, tenant, graph.uuid, corrected_count=8, control_count=200
        )

        report = await memory.policy.calibration_report(graph_uuid=graph.uuid)

        assert report.suggestions
        assert all(item.delta < 0 for item in report.suggestions)

    async def test_preview_counts_changed_slots(
        self, memory_factory: Callable[..., Any], settings: Any, tenant: str
    ) -> None:
        """Show the claims and slots whose source rank would fall."""
        memory, graph = await self._graph(memory_factory, "calibration-preview")
        await seed_calibration_claims(
            settings, tenant, graph.uuid, corrected_count=8, control_count=200
        )

        report = await memory.policy.calibration_report(graph_uuid=graph.uuid)
        suggestion = next(
            item for item in report.suggestions if item.kind == "demote_class"
        )

        assert suggestion.preview == {"slots_changed": 20, "claims_lowered": 20}

    async def test_token_is_bound_to_policy_version(
        self, memory_factory: Callable[..., Any], settings: Any, tenant: str
    ) -> None:
        """Change the version and confirm a later report has a different token."""
        memory, graph = await self._graph(memory_factory, "calibration-token")
        first = await memory.policy.calibration_report(graph_uuid=graph.uuid)
        task = await memory.policy.set(
            AuthorityPolicy(
                class_rank={
                    **AuthorityPolicy().class_rank,
                    SourceClass.RECORD: 3,
                }
            ),
            actor="operator",
            reason="version token check",
            expected_version=0,
            graph_uuid=graph.uuid,
        )
        assert (await memory.task.wait(task.uuid, timeout=10)).status == "succeeded"

        second = await memory.policy.calibration_report(graph_uuid=graph.uuid)

        assert first.report_token != second.report_token
