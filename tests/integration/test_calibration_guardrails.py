"""Check calibration report side effects, marker handling and tenant scope."""

from collections.abc import Callable
from typing import Any

import pytest

from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.policy import AuthorityPolicy, SourceClass
from ontogr_mem.service.bootstrap import ServiceBootstrap
from tests.integration.calibration_support import (
    CalibrationEmbedder,
    seed_calibration_claims,
)


class TestCalibrationGuardrails:
    """Exercise calibration evidence boundaries through public report calls."""

    async def test_report_is_read_only(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
    ) -> None:
        """A report does not add policy versions or audit entries."""
        memory = await memory_factory()
        graph = await memory.graph.create(graph_id="calibration-read-only")
        await seed_calibration_claims(settings, tenant, graph.uuid)
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            before = await memory_store.read(
                lambda transaction: (
                    transaction.list_policies(
                        tenant, graph.uuid, page_size=50, cursor=None
                    ),
                    transaction.list_audit(tenant),
                )
            )
        finally:
            await memory_store.close()

        await memory.policy.calibration_report(graph_uuid=graph.uuid)

        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            after = await memory_store.read(
                lambda transaction: (
                    transaction.list_policies(
                        tenant, graph.uuid, page_size=50, cursor=None
                    ),
                    transaction.list_audit(tenant),
                )
            )
        finally:
            await memory_store.close()
        assert after == before

    async def test_edge_update_records_the_void_marker(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Use the public correction path that supplies calibration evidence."""
        memory = await memory_factory(embedder=CalibrationEmbedder())
        graph = await memory.graph.create(graph_id="calibration-edge-update")
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Ada"),
            target_node=EdgeNodeRef(name="Paris"),
            fact_name="LIVES_IN",
            fact="Ada lives in Paris",
            source_class=SourceClass.RECORD,
            source_id="record-feed",
        )
        assert (
            await memory.task.wait(added.task.uuid, timeout=10)
        ).status == "succeeded"

        await memory.graph.edge.update(
            graph.uuid, added.edge_uuid, fact="Ada lives in Berlin"
        )
        claims = await memory.graph.claim.list(graph.uuid, page_size=100)

        assert {claim.kind for claim in claims.items} == {"assert", "void"}

    async def test_world_change_end_is_not_an_error(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
    ) -> None:
        """End markers do not create error suggestions."""
        memory = await memory_factory()
        graph = await memory.graph.create(graph_id="calibration-world-change")
        await seed_calibration_claims(
            settings,
            tenant,
            graph.uuid,
            corrected_count=20,
            marker_kind="end",
        )

        report = await memory.policy.calibration_report(graph_uuid=graph.uuid)

        assert not report.suggestions

    async def test_outranked_void_is_pushback(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
    ) -> None:
        """A lower-ranked void contributes weak evidence against its source."""
        memory = await memory_factory()
        graph = await memory.graph.create(graph_id="calibration-pushback")
        await seed_calibration_claims(
            settings,
            tenant,
            graph.uuid,
            bad_class="primary",
            marker_class="informal",
            corrected_count=20,
            control_count=200,
        )

        report = await memory.policy.calibration_report(graph_uuid=graph.uuid)

        source = next(
            item for item in report.suggestions if item.kind == "demote_source"
        )
        assert source.source == "bad-feed"
        assert source.errors == pytest.approx(4)
        assert not any(item.kind == "demote_class" for item in report.suggestions)

    async def test_overlapping_intervals_give_no_suggestion(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
    ) -> None:
        """Equal correction rates in a group and complement produce no suggestion."""
        memory = await memory_factory()
        graph = await memory.graph.create(graph_id="calibration-overlap")
        await seed_calibration_claims(
            settings,
            tenant,
            graph.uuid,
            corrected_count=20,
            control_count=20,
            control_corrected_count=20,
            control_source_id="control-feed",
        )

        report = await memory.policy.calibration_report(graph_uuid=graph.uuid)

        assert report.suggestions == []

    async def test_demoted_class_defers_its_predicate_suggestion(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
    ) -> None:
        """Skip narrow suggestions when the base class rank is already lower."""
        memory = await memory_factory(embedder=CalibrationEmbedder())
        graph = await memory.graph.create(graph_id="calibration-class-demoted")
        await seed_calibration_claims(
            settings, tenant, graph.uuid, corrected_count=8, control_count=200
        )
        policy = AuthorityPolicy(
            class_rank={**AuthorityPolicy().class_rank, SourceClass.RECORD: 3}
        )
        task = await memory.policy.set(
            policy,
            actor="operator",
            reason="existing class demotion",
            expected_version=0,
            graph_uuid=graph.uuid,
        )
        assert (await memory.task.wait(task.uuid, timeout=10)).status == "succeeded"

        report = await memory.policy.calibration_report(graph_uuid=graph.uuid)

        assert not any(
            item.source_class == SourceClass.RECORD
            and item.kind in ("demote_class", "soften_predicate")
            for item in report.suggestions
        )

    async def test_tenant_report_covers_all_graphs(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
    ) -> None:
        """Tenant scope combines correction observations from every graph."""
        memory = await memory_factory(embedder=CalibrationEmbedder())
        first = await memory.graph.create(graph_id="calibration-tenant-one")
        second = await memory.graph.create(graph_id="calibration-tenant-two")
        await seed_calibration_claims(
            settings, tenant, first.uuid, control_count=0, corrected_count=6
        )
        await seed_calibration_claims(
            settings, tenant, second.uuid, control_count=200, corrected_count=6
        )

        report = await memory.policy.calibration_report()

        record = next(
            item
            for item in report.suggestions
            if item.kind == "demote_class" and item.source_class == SourceClass.RECORD
        )
        assert record.claims == 40
        assert report.policy_version == 0
