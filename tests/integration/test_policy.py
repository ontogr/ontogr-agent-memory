"""Verify versioned policies through the public client."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from ontogr_mem import MemorySettings
from ontogr_mem.errors import StaleVersionError
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.ontology import EdgeType
from ontogr_mem.models.policy import AuthorityPolicy, SourceClass
from ontogr_mem.service.bootstrap import ServiceBootstrap


class _DeterministicEmbedder:
    """Embed texts into stable vectors without calling a model endpoint."""

    model_name = "test-policy"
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


class TestPolicy:
    """Exercise policy reads, compare and swap, and slot rederivation."""

    def test_rejects_misspelled_policy_key(self) -> None:
        """Reject an unknown key instead of silently keeping the default ranks."""
        with pytest.raises(ValidationError):
            AuthorityPolicy.model_validate({"class_ranks": {"record": 5}})

    async def test_get_returns_inherited_default_before_set(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Return version zero with the default policy before any set."""
        memory = await memory_factory(embedder=_DeterministicEmbedder())
        graph = await memory.graph.create(graph_id="policy-default")

        version = await memory.policy.get(graph_uuid=graph.uuid)
        tenant_version = await memory.policy.get()

        assert version.version == 0
        assert version.policy == AuthorityPolicy()
        assert version.inherited is True
        assert tenant_version.version == 0
        assert tenant_version.inherited is True

    async def test_stale_expected_version_raises_stale_version(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Refuse a policy change whose expected version is not current."""
        memory = await memory_factory(embedder=_DeterministicEmbedder())
        graph = await memory.graph.create(graph_id="policy-stale")

        with pytest.raises(StaleVersionError) as caught:
            await memory.policy.set(
                AuthorityPolicy(),
                actor="operator",
                reason="initial",
                expected_version=3,
                graph_uuid=graph.uuid,
            )

        assert caught.value.param == "expected_version"
        assert caught.value.code == "stale_version"

    async def test_set_and_get_version_with_actor_and_reason(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Store the actor and reason with the new policy version."""
        memory = await memory_factory(embedder=_DeterministicEmbedder())
        graph = await memory.graph.create(graph_id="policy-version")
        policy = AuthorityPolicy(
            class_rank={**AuthorityPolicy().class_rank, SourceClass.RECORD: 5}
        )

        task = await memory.policy.set(
            policy,
            actor="operator",
            reason="promote records",
            expected_version=0,
            graph_uuid=graph.uuid,
        )
        done = await memory.task.wait(task.uuid, timeout=10)
        version = await memory.policy.get(graph_uuid=graph.uuid)

        assert done.status == "succeeded"
        assert version.version == 1
        assert version.policy == policy
        assert version.actor == "operator"
        assert version.reason == "promote records"
        assert version.graph_uuid == graph.uuid
        assert version.inherited is False

    async def test_history_lists_versions_in_order(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """List stored policy versions in ascending version order."""
        memory = await memory_factory(embedder=_DeterministicEmbedder())
        graph = await memory.graph.create(graph_id="policy-history")
        first = AuthorityPolicy(
            class_rank={**AuthorityPolicy().class_rank, SourceClass.RECORD: 5}
        )
        second = AuthorityPolicy(
            class_rank={**AuthorityPolicy().class_rank, SourceClass.SELF: 4}
        )
        for expected, value in enumerate((first, second)):
            task = await memory.policy.set(
                value,
                actor="operator",
                reason=f"change {expected}",
                expected_version=expected,
                graph_uuid=graph.uuid,
            )
            assert (await memory.task.wait(task.uuid, timeout=10)).status == "succeeded"

        history = await memory.policy.history(graph_uuid=graph.uuid)

        assert [item.version for item in history.items] == [1, 2]
        assert [item.reason for item in history.items] == ["change 0", "change 1"]
        assert history.total_size == 2

    async def test_graph_policy_overrides_tenant_policy(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Prefer a graph policy over the tenant policy and report inheritance."""
        memory = await memory_factory(embedder=_DeterministicEmbedder())
        first = await memory.graph.create(graph_id="policy-tenant-first")
        second = await memory.graph.create(graph_id="policy-tenant-second")
        tenant_policy = AuthorityPolicy(
            class_rank={**AuthorityPolicy().class_rank, SourceClass.RECORD: 5}
        )
        graph_policy = AuthorityPolicy(
            class_rank={**AuthorityPolicy().class_rank, SourceClass.RECORD: 0}
        )
        tenant_task = await memory.policy.set(
            tenant_policy, actor="operator", reason="tenant", expected_version=0
        )
        assert (
            await memory.task.wait(tenant_task.uuid, timeout=10)
        ).status == "succeeded"
        graph_task = await memory.policy.set(
            graph_policy,
            actor="operator",
            reason="graph",
            expected_version=(await memory.policy.get(graph_uuid=first.uuid)).version,
            graph_uuid=first.uuid,
        )
        assert (
            await memory.task.wait(graph_task.uuid, timeout=10)
        ).status == "succeeded"

        inherited = await memory.policy.get(graph_uuid=second.uuid)
        overridden = await memory.policy.get(graph_uuid=first.uuid)

        assert inherited.inherited is True
        assert inherited.policy.class_rank[SourceClass.RECORD] == 5
        assert overridden.inherited is False
        assert overridden.policy.class_rank[SourceClass.RECORD] == 0

    async def test_set_policy_rederives_affected_slot(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Derive the slot again when a policy changes the winning claim."""
        memory = await memory_factory(embedder=_DeterministicEmbedder())
        graph = await memory.graph.create(graph_id="policy-rederive")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[],
            edge_types=[EdgeType(name="WORKS_AT", cardinality="single")],
        )
        moment = datetime(2024, 1, 1, tzinfo=UTC)
        until = moment + timedelta(days=3650)
        first = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Alice"),
            target_node=EdgeNodeRef(name="Pune"),
            fact_name="WORKS_AT",
            fact="Alice works in Pune",
            valid_at=moment,
            invalid_at=until,
            source_class=SourceClass.SELF,
        )
        assert (await memory.task.wait(first.task.uuid, timeout=10)).status == (
            "succeeded"
        )
        second = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Alice"),
            target_node=EdgeNodeRef(name="Berlin"),
            fact_name="WORKS_AT",
            fact="Alice works in Berlin",
            valid_at=moment,
            invalid_at=until,
            source_class=SourceClass.RECORD,
        )
        assert (await memory.task.wait(second.task.uuid, timeout=10)).status == (
            "succeeded"
        )
        before = await memory.graph.edge.list(graph.uuid)
        assert [edge.target_node_name for edge in before.items] == ["Berlin"]

        policy = AuthorityPolicy(
            predicate_class_rank={
                "WORKS_AT": {SourceClass.RECORD: 0, SourceClass.SELF: 4}
            }
        )
        task = await memory.policy.set(
            policy,
            actor="operator",
            reason="prefer direct reports",
            expected_version=0,
            graph_uuid=graph.uuid,
        )
        assert (await memory.task.wait(task.uuid, timeout=10)).status == "succeeded"

        after = await memory.graph.edge.list(graph.uuid)
        assert [edge.target_node_name for edge in after.items] == ["Pune"]

    async def test_graph_set_accepts_the_version_it_reports(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A graph without its own policy accepts the inherited version it reports."""
        memory = await memory_factory(embedder=_DeterministicEmbedder())
        graph = await memory.graph.create(graph_id="policy-inherited-version")
        tenant_policy = AuthorityPolicy(
            class_rank={**AuthorityPolicy().class_rank, SourceClass.RECORD: 5}
        )
        tenant_task = await memory.policy.set(
            tenant_policy, actor="operator", reason="tenant", expected_version=0
        )
        assert (
            await memory.task.wait(tenant_task.uuid, timeout=10)
        ).status == "succeeded"
        reported = await memory.policy.get(graph_uuid=graph.uuid)
        graph_policy = AuthorityPolicy(
            class_rank={**AuthorityPolicy().class_rank, SourceClass.RECORD: 0}
        )

        graph_task = await memory.policy.set(
            graph_policy,
            actor="operator",
            reason="graph",
            expected_version=reported.version,
            graph_uuid=graph.uuid,
        )

        assert (
            await memory.task.wait(graph_task.uuid, timeout=10)
        ).status == "succeeded"
        overridden = await memory.policy.get(graph_uuid=graph.uuid)
        assert overridden.inherited is False
        assert overridden.version == reported.version + 1

    async def test_second_set_at_a_replaced_version_is_rejected(
        self,
        memory_factory: Callable[..., Any],
    ) -> None:
        """Two changes queued at one version commit once; the other fails."""
        queued = await memory_factory(
            embedder=_DeterministicEmbedder(), run_worker=False
        )
        graph = await queued.graph.create(graph_id="policy-replaced-version")
        first = await queued.policy.set(
            AuthorityPolicy(
                class_rank={**AuthorityPolicy().class_rank, SourceClass.RECORD: 5}
            ),
            actor="operator",
            reason="first",
            expected_version=0,
            graph_uuid=graph.uuid,
        )
        second = await queued.policy.set(
            AuthorityPolicy(
                class_rank={**AuthorityPolicy().class_rank, SourceClass.RECORD: 0}
            ),
            actor="operator",
            reason="second",
            expected_version=0,
            graph_uuid=graph.uuid,
        )
        worker = await memory_factory(embedder=_DeterministicEmbedder())

        outcomes = sorted(
            [
                (await worker.task.wait(first.uuid, timeout=15)).status,
                (await worker.task.wait(second.uuid, timeout=15)).status,
            ]
        )
        stored = await worker.policy.get(graph_uuid=graph.uuid)

        assert outcomes == ["failed", "succeeded"]
        assert stored.version == 1

    async def test_identical_policy_leaves_the_graph_unchanged(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """Setting the policy already in force writes no version and no change."""
        memory = await memory_factory(embedder=_DeterministicEmbedder())
        graph = await memory.graph.create(graph_id="policy-unchanged")
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            before = await memory_store.read(
                lambda transaction: transaction.graph_version(graph.uuid)
            )

            task = await memory.policy.set(
                AuthorityPolicy(),
                actor="operator",
                reason="same rules",
                expected_version=0,
                graph_uuid=graph.uuid,
            )
            finished = await memory.task.wait(task.uuid, timeout=10)

            after = await memory_store.read(
                lambda transaction: transaction.graph_version(graph.uuid)
            )
        finally:
            await memory_store.close()
        assert finished.status == "succeeded"
        assert (await memory.policy.get(graph_uuid=graph.uuid)).version == 0
        assert after == before

    async def test_repeat_key_returns_original_task(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Return the original policy task for a repeated idempotency key."""
        memory = await memory_factory(embedder=_DeterministicEmbedder())
        graph = await memory.graph.create(graph_id="policy-idempotency")
        arguments = {
            "actor": "operator",
            "reason": "initial",
            "expected_version": 0,
            "graph_uuid": graph.uuid,
            "idempotency_key": "policy-key",
        }
        first = await memory.policy.set(
            AuthorityPolicy(
                class_rank={**AuthorityPolicy().class_rank, SourceClass.RECORD: 5}
            ),
            **arguments,
        )
        second = await memory.policy.set(
            AuthorityPolicy(
                class_rank={**AuthorityPolicy().class_rank, SourceClass.RECORD: 5}
            ),
            **arguments,
        )

        assert second.uuid == first.uuid
        assert (await memory.task.wait(second.uuid, timeout=10)).status == "succeeded"
