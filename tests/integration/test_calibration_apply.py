"""Check selected calibration changes use the versioned policy task."""

from collections.abc import Callable
from typing import Any

import pytest

from ontogr_mem.errors import InvalidRequestError, StaleVersionError
from ontogr_mem.models.policy import AuthorityPolicy, SourceClass
from ontogr_mem.service.bootstrap import ServiceBootstrap
from tests.integration.calibration_support import (
    CalibrationEmbedder,
    seed_calibration_claims,
)


class TestCalibrationApply:
    """Apply report suggestions through the public policy namespace."""

    async def _report(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
        graph_id: str,
    ) -> tuple[Any, Any, Any]:
        """Create evidence and return its graph-scoped report."""
        memory = await memory_factory(embedder=CalibrationEmbedder())
        graph = await memory.graph.create(graph_id=graph_id)
        await seed_calibration_claims(
            settings, tenant, graph.uuid, corrected_count=8, control_count=200
        )
        report = await memory.policy.calibration_report(graph_uuid=graph.uuid)
        return memory, graph, report

    async def test_apply_creates_version_task_and_audit_entry(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
    ) -> None:
        """Store the selected demotion with an actor, task and audit record."""
        memory, graph, report = await self._report(
            memory_factory, settings, tenant, "calibration-apply"
        )
        suggestion = next(
            item for item in report.suggestions if item.kind == "demote_class"
        )

        task = await memory.policy.apply_calibration(
            report_token=report.report_token,
            suggestion_ids=[suggestion.id],
            actor="operator",
            graph_uuid=graph.uuid,
        )
        completed = await memory.task.wait(task.uuid, timeout=20)
        version = await memory.policy.get(graph_uuid=graph.uuid)
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            audit = await memory_store.read(
                lambda transaction: transaction.list_audit(tenant)
            )
        finally:
            await memory_store.close()

        assert completed.status == "succeeded"
        assert version.version == 1
        assert version.actor == "operator"
        assert version.reason == "Applied calibration suggestions"
        assert version.policy.class_rank[SourceClass.RECORD] == 2
        assert audit[-1]["action"] == "policy.set"

    async def test_only_selected_suggestions_are_applied(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
    ) -> None:
        """Apply a source demotion without applying its class suggestion."""
        memory, graph, report = await self._report(
            memory_factory, settings, tenant, "calibration-selection"
        )
        source = next(
            item for item in report.suggestions if item.kind == "demote_source"
        )

        task = await memory.policy.apply_calibration(
            report_token=report.report_token,
            suggestion_ids=[source.id],
            actor="operator",
            graph_uuid=graph.uuid,
        )
        assert (await memory.task.wait(task.uuid, timeout=20)).status == "succeeded"
        version = await memory.policy.get(graph_uuid=graph.uuid)

        assert (
            version.policy.class_rank[SourceClass.RECORD]
            == AuthorityPolicy().class_rank[SourceClass.RECORD]
        )
        assert version.policy.source_delta["bad-feed"] < 0
        assert version.policy.source_delta["bad-feed"] >= -2

    async def test_stale_report_is_refused(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
    ) -> None:
        """Reject a token after a newer policy version has been stored."""
        memory, graph, report = await self._report(
            memory_factory, settings, tenant, "calibration-stale"
        )
        changed = AuthorityPolicy(
            class_rank={**AuthorityPolicy().class_rank, SourceClass.RECORD: 3}
        )
        task = await memory.policy.set(
            changed,
            actor="operator",
            reason="manual policy change",
            expected_version=0,
            graph_uuid=graph.uuid,
        )
        assert (await memory.task.wait(task.uuid, timeout=20)).status == "succeeded"

        with pytest.raises(StaleVersionError):
            await memory.policy.apply_calibration(
                report_token=report.report_token,
                suggestion_ids=[report.suggestions[0].id],
                actor="operator",
                graph_uuid=graph.uuid,
            )

    async def test_unknown_suggestion_id_is_invalid(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
    ) -> None:
        """Reject a suggestion id that is not present in the current report."""
        memory, graph, report = await self._report(
            memory_factory, settings, tenant, "calibration-unknown"
        )

        with pytest.raises(InvalidRequestError) as caught:
            await memory.policy.apply_calibration(
                report_token=report.report_token,
                suggestion_ids=["not-a-suggestion"],
                actor="operator",
                graph_uuid=graph.uuid,
            )

        assert caught.value.param == "suggestion_ids"

    async def test_apply_rederives_affected_slots(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
    ) -> None:
        """Report the graph slots revisited by the policy task."""
        memory, graph, report = await self._report(
            memory_factory, settings, tenant, "calibration-rederive"
        )
        suggestion = next(
            item for item in report.suggestions if item.kind == "demote_class"
        )
        task = await memory.policy.apply_calibration(
            report_token=report.report_token,
            suggestion_ids=[suggestion.id],
            actor="operator",
            graph_uuid=graph.uuid,
        )

        completed = await memory.task.wait(task.uuid, timeout=20)

        assert completed.status == "succeeded"
        assert completed.result is not None
        assert completed.result.counts is not None
        assert completed.result.counts["slots"] == 220

    async def test_empty_selection_is_invalid(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
    ) -> None:
        """Reject an empty selection without queueing a policy task."""
        memory, graph, report = await self._report(
            memory_factory, settings, tenant, "calibration-empty"
        )

        with pytest.raises(InvalidRequestError) as caught:
            await memory.policy.apply_calibration(
                report_token=report.report_token,
                suggestion_ids=[],
                actor="operator",
                graph_uuid=graph.uuid,
            )

        assert caught.value.param == "suggestion_ids"
