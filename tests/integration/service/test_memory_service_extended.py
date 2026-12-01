"""Public feedback, consolidation, and tenant-read service behavior."""

from datetime import UTC, datetime

import pytest

from ontogr_mem.retrieval.errors import KeywordTimeoutError
from ontogr_mem.retrieval.models import MENTION_CAP
from ontogr_mem.service.contracts import (
    AddMemory,
    ConsolidateMemory,
    GetEntity,
    MemoryFeedback,
    MemoryKind,
    SearchMemory,
)
from ontogr_mem.service.errors import InvalidArgumentError
from ontogr_mem.service.principal import Grant
from tests.support.graph_backend import GraphBackend
from tests.support.jobs import wait_for_job
from tests.support.memory_service import memory_service_harness


class TestMemoryServiceExtended:
    """Exercise the additional public service verbs on isolated tenants."""

    async def test_feedback_records_entity_and_fact_scores(
        self, graph_backend: GraphBackend
    ):
        """Feedback scores map from -1..1 to persisted 0..1 ratings."""
        harness = await memory_service_harness(
            graph_backend,
        )
        receipt = await harness.service.add_memory(
            harness.principal,
            AddMemory(
                tenant="t1",
                kind=MemoryKind.FACT,
                subject="Ana",
                relation="works_at",
                object="Acme",
                wait_seconds=5,
            ),
        )
        job = await wait_for_job(harness.service, harness.principal, receipt.job_id)
        assert job.result is not None
        fact_id = job.result["fact_ids"][0]
        entity = await harness.service.get_entity(
            harness.principal, GetEntity(tenant="t1", name="Ana")
        )
        writer = harness.principal.model_copy(
            update={"grants": {"t1": frozenset({Grant.READ, Grant.WRITE})}}
        )

        entity_result = await harness.service.memory_feedback(
            writer,
            MemoryFeedback(tenant="t1", entity_id=entity.entity.entity_id, score=1.0),
        )
        fact_result = await harness.service.memory_feedback(
            writer,
            MemoryFeedback(tenant="t1", fact_id=fact_id, score=-1.0),
        )

        assert entity_result == {"recorded": 1, "rating": 1.0, "tenant_id": "t1"}
        assert fact_result == {"recorded": 2, "rating": 0.0, "tenant_id": "t1"}

    async def test_consolidate_memory_runs_as_a_write_job(
        self, graph_backend: GraphBackend
    ):
        """Consolidation returns its stage report through the job result."""
        harness = await memory_service_harness(
            graph_backend,
        )

        receipt = await harness.service.consolidate_memory(
            harness.principal, ConsolidateMemory(tenant="t1", wait_seconds=5)
        )
        job = await wait_for_job(harness.service, harness.principal, receipt.job_id)

        assert job.status.value == "done"
        assert job.result is not None
        assert isinstance(job.result["stages"], list)
        assert job.result["status"]
        reflection = next(
            stage for stage in job.result["stages"] if stage["stage"] == "reflection"
        )
        assert reflection["status"] == "skipped"

    async def test_history_graph_and_operations_are_readable(
        self, graph_backend: GraphBackend
    ):
        """Tenant reads return domain data, and list reads add no rows."""
        harness = await memory_service_harness(
            graph_backend,
        )
        receipt = await harness.service.add_memory(
            harness.principal,
            AddMemory(
                tenant="t1",
                kind=MemoryKind.FACT,
                subject="Ana",
                relation="lives_in",
                object="Berlin",
                valid_from=datetime(2024, 1, 1, tzinfo=UTC),
                wait_seconds=5,
            ),
        )
        job = await wait_for_job(harness.service, harness.principal, receipt.job_id)
        assert job.result is not None
        fact_id = job.result["fact_ids"][0]
        entity_view = await harness.service.get_entity(
            harness.principal, GetEntity(tenant="t1", name="Ana")
        )
        principal = harness.principal.model_copy(
            update={"grants": {"t1": frozenset({Grant.READ, Grant.WRITE, Grant.ADMIN})}}
        )
        before = await harness.operations.list_operations(tenant="t1", limit=100)

        history = await harness.service.history(principal, "t1", fact_id)
        graph = await harness.service.graph(
            principal, "t1", seeds=(entity_view.entity.entity_id,), depth=1
        )
        operations = await harness.service.operations(principal, "t1", limit=1)
        audit_rows = await harness.service.audit_log(principal, "t1", limit=1)
        after = await harness.operations.list_operations(tenant="t1", limit=100)

        assert history.fact_id == fact_id and len(history.versions) == 1
        assert {node.entity_id for node in graph.nodes} == {
            entity_view.entity.entity_id,
            entity_view.facts[0].object.entity_id,
        }
        assert len(operations) == 1
        assert audit_rows == []
        assert len(after) == len(before) + 2

    @pytest.mark.parametrize(
        "overrides",
        [
            pytest.param({"graph_depth": 5}, id="graph_depth_above_cap"),
            pytest.param(
                {"mentions": [f"Name {i}" for i in range(MENTION_CAP + 1)]},
                id="mentions_above_cap",
            ),
        ],
    )
    async def test_search_rejects_retrieval_caps_as_invalid_argument(
        self, graph_backend: GraphBackend, overrides
    ):
        """Search reports a request above a retrieval cap as a client error."""
        harness = await memory_service_harness(
            graph_backend,
        )
        receipt = await harness.service.add_memory(
            harness.principal,
            AddMemory(
                tenant="t1",
                kind=MemoryKind.FACT,
                subject="Ana",
                relation="works_at",
                object="Acme",
                wait_seconds=5,
            ),
        )
        await wait_for_job(harness.service, harness.principal, receipt.job_id)

        with pytest.raises(InvalidArgumentError):
            await harness.service.search_memory(
                harness.principal,
                SearchMemory(tenant="t1", query="Where does Ana work?", **overrides),
            )

    async def test_graph_keyword_timeout_passes_through_as_a_server_fault(
        self, graph_backend
    ):
        """A keyword timeout during seed search is not reported as bad input."""

        class TimeoutKeywords:
            async def search(self, kind, query, *, limit):
                raise KeywordTimeoutError("keyword index timed out")

        harness = await memory_service_harness(
            graph_backend, keywords=TimeoutKeywords()
        )
        receipt = await harness.service.add_memory(
            harness.principal,
            AddMemory(
                tenant="t1",
                kind=MemoryKind.FACT,
                subject="Ana",
                relation="works_at",
                object="Acme",
                wait_seconds=5,
            ),
        )
        await wait_for_job(harness.service, harness.principal, receipt.job_id)

        with pytest.raises(KeywordTimeoutError):
            await harness.service.graph(
                harness.principal, "t1", query="Where does Ana work?"
            )

    async def test_graph_rejects_depth_above_the_cap_as_invalid_argument(
        self, graph_backend: GraphBackend
    ):
        """A graph depth above the retrieval cap is reported as a client error."""
        harness = await memory_service_harness(
            graph_backend,
        )
        receipt = await harness.service.add_memory(
            harness.principal,
            AddMemory(
                tenant="t1",
                kind=MemoryKind.FACT,
                subject="Ana",
                relation="works_at",
                object="Acme",
                wait_seconds=5,
            ),
        )
        await wait_for_job(harness.service, harness.principal, receipt.job_id)

        with pytest.raises(InvalidArgumentError):
            await harness.service.graph(
                harness.principal, "t1", query="Where does Ana work?", depth=99
            )
