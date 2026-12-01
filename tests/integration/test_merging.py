"""Exercise guarded merges, merged reads and reversible derivation."""

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest

from ontogr_mem.errors import MergeBlockedError
from ontogr_mem.ingestion.lease import GraphWriterLease
from ontogr_mem.ingestion.merging import MergeCandidateScanner
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.models.ontology import EdgeType, EntityProperty, EntityType
from ontogr_mem.models.records import EntityRecord
from ontogr_mem.service.bootstrap import ServiceBootstrap
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import recording_path


class StubEmbedder:
    """Provide deterministic vectors for graph writes."""

    model_name = "recording-test"
    dimensions = 2

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector for each text."""
        return [[0.0, 1.0] for _ in texts]


class TestNodeMerge:
    """Verify merge guards, force, unmerge and root reads through the client."""

    async def test_identifiers_timeline_force_unmerge_and_loser_read(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Keep conflicting identifiers apart and rederive forced merges."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="merge-guards")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[
                EntityType(
                    name="Person",
                    properties=[EntityProperty(name="email")],
                    identity_properties=["email"],
                )
            ],
            edge_types=[EdgeType(name="LIVES_IN", cardinality="single")],
        )
        create = await memory.graph.node.add(
            graph.uuid,
            nodes=[
                NodeInput(name="Ada One", label="Person", attributes={"email": "a@x"}),
                NodeInput(name="Ada Two", label="Person", attributes={"email": "b@x"}),
                NodeInput(name="Mira", label="Person", attributes={"email": "m@x"}),
                NodeInput(
                    name="Mira Chen", label="Person", attributes={"email": "m@x"}
                ),
                NodeInput(name="Paris"),
                NodeInput(name="Rome"),
            ],
        )
        assert (await memory.task.wait(create.uuid, timeout=10)).status == "succeeded"
        nodes = (await memory.graph.node.list(graph.uuid)).items
        by_name = {node.name: node for node in nodes}

        with pytest.raises(MergeBlockedError):
            await memory.graph.node.merge(
                graph.uuid,
                winner_node_uuid=by_name["Ada One"].uuid,
                loser_node_uuid=by_name["Ada Two"].uuid,
                actor="test",
            )
        with pytest.raises(MergeBlockedError):
            await memory.graph.node.merge(
                graph.uuid,
                winner_node_uuid=by_name["Ada One"].uuid,
                loser_node_uuid=by_name["Ada Two"].uuid,
                actor="test",
                force=True,
            )

        for person_name, place_name in (("Mira", "Paris"), ("Mira Chen", "Rome")):
            edge = await memory.graph.edge.add(
                graph.uuid,
                source_node=EdgeNodeRef(uuid=by_name[person_name].uuid),
                target_node=EdgeNodeRef(uuid=by_name[place_name].uuid),
                fact_name="LIVES_IN",
                fact=f"{person_name} lives in {place_name}",
                valid_at=datetime(2030, 1, 1, tzinfo=UTC),
                invalid_at=datetime(2030, 6, 1, tzinfo=UTC),
            )
            assert (
                await memory.task.wait(edge.task.uuid, timeout=10)
            ).status == "succeeded"

        with pytest.raises(MergeBlockedError):
            await memory.graph.node.merge(
                graph.uuid,
                winner_node_uuid=by_name["Mira"].uuid,
                loser_node_uuid=by_name["Mira Chen"].uuid,
                actor="test",
            )

        forced = await memory.graph.node.merge(
            graph.uuid,
            winner_node_uuid=by_name["Mira"].uuid,
            loser_node_uuid=by_name["Mira Chen"].uuid,
            actor="test",
            force=True,
        )
        forced_done = await memory.task.wait(forced.uuid, timeout=10)
        assert forced_done.status == "succeeded"
        merged_read = await memory.graph.node.get(graph.uuid, by_name["Mira Chen"].uuid)
        hidden = await memory.graph.node.list(graph.uuid)
        merge_uuid = forced_done.result.merge_uuid if forced_done.result else None
        assert merge_uuid is not None
        undone = await memory.graph.node.unmerge(graph.uuid, merge_uuid, actor="test")
        assert (await memory.task.wait(undone.uuid, timeout=10)).status == "succeeded"
        restored_read = await memory.graph.node.get(
            graph.uuid, by_name["Mira Chen"].uuid
        )

        assert merged_read.uuid == by_name["Mira"].uuid
        assert sum(node.name == "Mira Chen" for node in hidden.items) == 0
        assert restored_read.uuid == by_name["Mira Chen"].uuid
        assert_artifact(
            recording_path(
                "test_merging",
                "test_identifiers_timeline_force_unmerge_and_loser_read",
                kind="artifacts",
            ),
            {
                "identifier_conflict_blocked": True,
                "force_does_not_skip_identifier": True,
                "timeline_conflict_blocked": True,
                "force_succeeded": forced_done.status == "succeeded",
                "loser_reads_winner": merged_read.uuid == by_name["Mira"].uuid,
                "loser_hidden_after_merge": all(
                    node.name != "Mira Chen" for node in hidden.items
                ),
                "unmerge_restores_loser": restored_read.uuid
                == by_name["Mira Chen"].uuid,
            },
        )

    async def test_commit_rechecks_merge_guards_under_writer_lease(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
    ) -> None:
        """Fail a queued merge if its identifiers conflict by commit time."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="merge-commit-guard")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[
                EntityType(
                    name="Person",
                    properties=[EntityProperty(name="email")],
                    identity_properties=["email"],
                )
            ],
            edge_types=[],
        )
        nodes_task = await memory.graph.node.add(
            graph.uuid,
            nodes=[
                NodeInput(name="Ada One", label="Person", attributes={"email": "a@x"}),
                NodeInput(name="Ada Two", label="Person"),
            ],
        )
        assert (
            await memory.task.wait(nodes_task.uuid, timeout=10)
        ).status == "succeeded"
        nodes = {
            node.name: node for node in (await memory.graph.node.list(graph.uuid)).items
        }
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            async with GraphWriterLease(
                memory_store, graph.uuid, owner="merge-guard-holder"
            ) as held:
                assert held
                task = await memory.graph.node.merge(
                    graph.uuid,
                    winner_node_uuid=nodes["Ada One"].uuid,
                    loser_node_uuid=nodes["Ada Two"].uuid,
                    actor="test",
                )

                def add_conflicting_identifier(transaction: Any) -> None:
                    loser = transaction.get_entities(
                        graph.uuid, [nodes["Ada Two"].uuid]
                    )[0]
                    transaction.upsert_entity(
                        tenant,
                        replace(loser, attributes={"email": "b@x"}),
                    )

                await memory_store.write(add_conflicting_identifier)
            done = await memory.task.wait(task.uuid, timeout=10)
            assert done.status == "failed"
            assert done.error is not None
            assert done.error.code == "merge_blocked"
            assert_artifact(
                recording_path(
                    "test_merging",
                    "test_commit_rechecks_merge_guards_under_writer_lease",
                    kind="artifacts",
                ),
                {"status": done.status, "error": done.error.code},
            )
        finally:
            await memory_store.close()

    async def test_timeline_guard_includes_claims_from_active_aliases(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Block a merge when an earlier alias has an overlapping assertion."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="merge-alias-timeline")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[EntityType(name="Person")],
            edge_types=[EdgeType(name="LIVES_IN", cardinality="single")],
        )
        nodes_task = await memory.graph.node.add(
            graph.uuid,
            nodes=[
                NodeInput(name="Ari Root", label="Person"),
                NodeInput(name="Ari Alias", label="Person"),
                NodeInput(name="Ari Other", label="Person"),
                NodeInput(name="Paris"),
                NodeInput(name="Rome"),
            ],
        )
        assert (
            await memory.task.wait(nodes_task.uuid, timeout=10)
        ).status == "succeeded"
        nodes = {
            node.name: node for node in (await memory.graph.node.list(graph.uuid)).items
        }
        interval = {
            "valid_at": datetime(2030, 1, 1, tzinfo=UTC),
            "invalid_at": datetime(2030, 6, 1, tzinfo=UTC),
        }
        for subject, place in (("Ari Alias", "Paris"), ("Ari Other", "Rome")):
            edge = await memory.graph.edge.add(
                graph.uuid,
                source_node=EdgeNodeRef(uuid=nodes[subject].uuid),
                target_node=EdgeNodeRef(uuid=nodes[place].uuid),
                fact_name="LIVES_IN",
                fact=f"{subject} lives in {place}",
                **interval,
            )
            assert (
                await memory.task.wait(edge.task.uuid, timeout=10)
            ).status == "succeeded"

        first_merge = await memory.graph.node.merge(
            graph.uuid,
            winner_node_uuid=nodes["Ari Root"].uuid,
            loser_node_uuid=nodes["Ari Alias"].uuid,
            actor="test",
        )
        assert (
            await memory.task.wait(first_merge.uuid, timeout=10)
        ).status == "succeeded"

        with pytest.raises(MergeBlockedError):
            await memory.graph.node.merge(
                graph.uuid,
                winner_node_uuid=nodes["Ari Root"].uuid,
                loser_node_uuid=nodes["Ari Other"].uuid,
                actor="test",
            )
        assert_artifact(
            recording_path(
                "test_merging",
                "test_timeline_guard_includes_claims_from_active_aliases",
                kind="artifacts",
            ),
            {"alias_timeline_blocked": True},
        )

    async def test_remerging_root_rederives_slots_from_active_aliases(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Move facts from an existing alias when its root is merged again."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="merge-alias-rederive")
        nodes_task = await memory.graph.node.add(
            graph.uuid,
            nodes=[
                NodeInput(name="Ari Root"),
                NodeInput(name="Ari Alias"),
                NodeInput(name="Ari New Root"),
                NodeInput(name="Sam"),
            ],
        )
        assert (
            await memory.task.wait(nodes_task.uuid, timeout=10)
        ).status == "succeeded"
        nodes = {
            node.name: node for node in (await memory.graph.node.list(graph.uuid)).items
        }
        edge = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(uuid=nodes["Ari Alias"].uuid),
            target_node=EdgeNodeRef(uuid=nodes["Sam"].uuid),
            fact_name="WORKS_WITH",
            fact="Ari Alias works with Sam.",
        )
        assert (
            await memory.task.wait(edge.task.uuid, timeout=10)
        ).status == "succeeded"
        first_merge = await memory.graph.node.merge(
            graph.uuid,
            winner_node_uuid=nodes["Ari Root"].uuid,
            loser_node_uuid=nodes["Ari Alias"].uuid,
            actor="test",
        )
        assert (
            await memory.task.wait(first_merge.uuid, timeout=10)
        ).status == "succeeded"
        second_merge = await memory.graph.node.merge(
            graph.uuid,
            winner_node_uuid=nodes["Ari New Root"].uuid,
            loser_node_uuid=nodes["Ari Root"].uuid,
            actor="test",
        )
        assert (
            await memory.task.wait(second_merge.uuid, timeout=10)
        ).status == "succeeded"

        result = await memory.graph.edge.get(graph.uuid, edge.edge_uuid)

        assert result.source_node_uuid == nodes["Ari New Root"].uuid
        assert_artifact(
            recording_path(
                "test_merging",
                "test_remerging_root_rederives_slots_from_active_aliases",
                kind="artifacts",
            ),
            {"fact_subject_follows_new_root": True},
        )

    async def test_sweep_skips_shared_and_undone_pairs_after_first_page(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
        tenant: str,
    ) -> None:
        """Scan all roots, ignore shared ids, and remember an undone pair."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="merge-sweep-coverage")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[
                EntityType(
                    name="Person",
                    properties=[
                        EntityProperty(name="email", shared=True),
                        EntityProperty(name="employee_id"),
                    ],
                    identity_properties=["email", "employee_id"],
                )
            ],
            edge_types=[],
        )
        memory_store = ServiceBootstrap(settings).memory_store()
        base_time = datetime(2026, 1, 1, tzinfo=UTC)
        filler = [
            EntityRecord(
                uuid=str(uuid4()),
                tenant=tenant,
                graph_uuid=graph.uuid,
                name=f"Filler {index}",
                labels=["Entity", "Person"],
                attributes={
                    "email": f"filler-{index}@example.test",
                    "employee_id": f"employee-{index}",
                },
                created_at=base_time + timedelta(microseconds=index),
            )
            for index in range(205)
        ]
        shared_pair = [
            EntityRecord(
                uuid=str(uuid4()),
                tenant=tenant,
                graph_uuid=graph.uuid,
                name=f"Shared {index}",
                labels=["Entity", "Person"],
                attributes={
                    "email": "shared@example.test",
                    "employee_id": f"shared-{index}",
                },
                created_at=base_time + timedelta(seconds=1 + index),
            )
            for index in range(2)
        ]
        older = EntityRecord(
            uuid=str(uuid4()),
            tenant=tenant,
            graph_uuid=graph.uuid,
            name="Worker One",
            labels=["Entity", "Person"],
            attributes={"email": "one@example.test", "employee_id": "worker-7"},
            created_at=base_time + timedelta(days=1),
        )
        newer = EntityRecord(
            uuid=str(uuid4()),
            tenant=tenant,
            graph_uuid=graph.uuid,
            name="Worker Two",
            labels=["Entity", "Person"],
            attributes={"email": "two@example.test", "employee_id": "worker-7"},
            created_at=base_time + timedelta(days=2),
        )
        try:
            await memory_store.write(
                lambda transaction: [
                    transaction.upsert_entity(tenant, entity)
                    for entity in [*filler, *shared_pair, older, newer]
                ]
            )
            sweep = MergeCandidateScanner(memory_store)
            key = GraphKey(tenant, graph.uuid)
            await sweep.sweep_graph(key)

            def merge_tasks(transaction: Any) -> tuple[list[Any], dict[str, Any]]:
                page = transaction.list_tasks(
                    tenant,
                    status=None,
                    type="graph.node.merge",
                    page_size=20,
                    cursor=None,
                )
                payloads = {
                    task.uuid: transaction.get_task_payload(tenant, task.uuid)
                    for task in page.items
                }
                return page.items, payloads

            tasks, payloads = await memory_store.read(merge_tasks)
            assert len(tasks) == 1
            proposal = payloads[tasks[0].uuid]
            assert proposal is not None
            assert proposal["winner_uuid"] == older.uuid
            assert proposal["loser_uuid"] == newer.uuid
            merged = await memory.task.wait(tasks[0].uuid, timeout=10)
            assert merged.status == "succeeded"
            assert merged.result is not None
            assert merged.result.merge_uuid is not None
            undo = await memory.graph.node.unmerge(
                graph.uuid, merged.result.merge_uuid, actor="test"
            )
            assert (await memory.task.wait(undo.uuid, timeout=10)).status == "succeeded"
            await sweep.sweep_graph(key)
            after_undo, _ = await memory_store.read(merge_tasks)
            root_shared = await memory_store.read(
                lambda transaction: [
                    transaction.resolve_entity(graph.uuid, entity.uuid)
                    for entity in shared_pair
                ]
            )
            assert len(after_undo) == 1
            assert root_shared == [entity.uuid for entity in shared_pair]
            assert_artifact(
                recording_path(
                    "test_merging",
                    "test_sweep_skips_shared_and_undone_pairs_after_first_page",
                    kind="artifacts",
                ),
                {
                    "scanned_beyond_first_page": len(tasks) == 1,
                    "oldest_root_wins": proposal["winner_uuid"] == older.uuid,
                    "shared_identifier_not_merged": root_shared
                    == [entity.uuid for entity in shared_pair],
                    "undone_pair_not_reproposed": len(after_undo) == 1,
                },
            )
        finally:
            await memory_store.close()
