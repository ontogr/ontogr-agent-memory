"""Exercise ontology reads, defaults and cardinality through the public client."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.ontology import (
    EdgeSourceTarget,
    EdgeType,
    EntityProperty,
    EntityType,
)
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import RecordedEmbedder, recording_path


class TestGraphOntology:
    """Verify that ontology cardinality controls derived edge reads."""

    async def test_single_cardinality_keeps_the_later_value(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """Changing single to multi rederives the slot from its stored claims."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="ontology-cardinality")
        empty = await memory.graph.get_ontology(graph.uuid)
        assert empty.edge_types == []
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

        future = datetime(2032, 1, 1, tzinfo=UTC)
        single = await memory.graph.edge.list(graph.uuid, as_of=future)
        assert [edge.target_node_name for edge in single.items] == ["Berlin"]

        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[],
            edge_types=[EdgeType(name="LIVES_IN", cardinality="multi")],
        )
        multi = await memory.graph.edge.list(graph.uuid, as_of=future)
        assert {edge.target_node_name for edge in multi.items} == {"Pune", "Berlin"}
        assert_artifact(
            recording_path(
                "test_ontology",
                "test_single_cardinality_keeps_the_later_value",
                kind="artifacts",
            ),
            {
                "single_targets": [edge.target_node_name for edge in single.items],
                "multi_targets": sorted(edge.target_node_name for edge in multi.items),
            },
        )

    def test_rejects_misspelled_ontology_key(self) -> None:
        """Reject an unknown key in a type declaration instead of dropping it."""
        with pytest.raises(ValidationError):
            EntityType.model_validate({"name": "Person", "summary_text": "A human"})

    async def test_get_returns_empty_ontology_before_set(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A graph without an override starts with no declared types."""
        memory = await memory_factory(run_worker=False)
        graph = await memory.graph.create(graph_id="ontology-empty")

        ontology = await memory.graph.get_ontology(graph.uuid)

        assert ontology.entity_types == []
        assert ontology.edge_types == []
        assert_artifact(
            recording_path(
                "test_ontology",
                "test_get_returns_empty_ontology_before_set",
                kind="artifacts",
            ),
            {
                "entity_types": len(ontology.entity_types),
                "edge_types": len(ontology.edge_types),
            },
        )

    async def test_get_ontology_inherits_tenant_default(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A graph without an override reports the tenant types as inherited."""
        memory = await memory_factory(run_worker=False)
        graph = await memory.graph.create(graph_id="ontology-inherits")
        default = await memory.ontology.set_default(
            entity_types=[EntityType(name="Customer")], edge_types=[]
        )

        effective = await memory.graph.get_ontology(graph.uuid)

        assert default.inherited is False
        assert effective.inherited is True
        assert [item.name for item in effective.entity_types] == ["Customer"]
        assert_artifact(
            recording_path(
                "test_ontology",
                "test_get_ontology_inherits_tenant_default",
                kind="artifacts",
            ),
            {
                "inherited": effective.inherited,
                "entity_types": [item.name for item in effective.entity_types],
            },
        )

    async def test_disabled_user_graph_reads_the_tenant_default(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Disabling default types for a user keeps the tenant types in the read."""
        memory = await memory_factory(run_worker=False)
        user = await memory.user.create(
            user_id="ontology-read-disabled",
            first_name="Ada",
            disable_default_ontology=True,
        )
        await memory.ontology.set_default(
            entity_types=[EntityType(name="Customer")], edge_types=[]
        )

        effective = await memory.graph.get_ontology(user.graph_uuid)

        assert [item.name for item in effective.entity_types] == ["Customer"]

    async def test_graph_override_replaces_inherited_default(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A graph's own types replace the tenant types for that graph only."""
        memory = await memory_factory(run_worker=False)
        graph = await memory.graph.create(graph_id="ontology-override")
        other = await memory.graph.create(graph_id="ontology-other")
        await memory.ontology.set_default(
            entity_types=[EntityType(name="Customer")], edge_types=[]
        )
        override = await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[EntityType(name="Supplier")],
            edge_types=[],
        )

        effective = await memory.graph.get_ontology(graph.uuid)
        untouched = await memory.graph.get_ontology(other.uuid)

        assert override.inherited is False
        assert effective.inherited is False
        assert [item.name for item in effective.entity_types] == ["Supplier"]
        assert untouched.inherited is True
        assert [item.name for item in untouched.entity_types] == ["Customer"]
        assert_artifact(
            recording_path(
                "test_ontology",
                "test_graph_override_replaces_inherited_default",
                kind="artifacts",
            ),
            {
                "inherited": effective.inherited,
                "entity_types": [item.name for item in effective.entity_types],
                "other_inherited": untouched.inherited,
            },
        )

    @pytest.mark.parametrize(
        ("entity_types", "edge_types"),
        [
            ([EntityType(name=f"Type{number}") for number in range(11)], []),
            ([], [EdgeType(name=f"EDGE_{number}") for number in range(11)]),
            (
                [
                    EntityType(
                        name="Customer",
                        properties=[
                            EntityProperty(name=f"field{number}")
                            for number in range(11)
                        ],
                    )
                ],
                [],
            ),
            (
                [],
                [
                    EdgeType(
                        name="LINKS",
                        source_targets=[
                            EdgeSourceTarget(source="Entity", target="Entity")
                            for _ in range(101)
                        ],
                    )
                ],
            ),
            (
                [
                    EntityType(
                        name="Customer",
                        properties=[EntityProperty(name="summary")],
                    )
                ],
                [],
            ),
            (
                [EntityType(name="Customer", identity_properties=["missing"])],
                [],
            ),
        ],
    )
    async def test_set_default_rejects_type_and_property_limits(
        self,
        memory_factory: Callable[..., Any],
        entity_types: list[EntityType],
        edge_types: list[EdgeType],
    ) -> None:
        """Type counts, property names and identity declarations are checked."""
        memory = await memory_factory(run_worker=False)
        with pytest.raises(InvalidRequestError):
            await memory.ontology.set_default(
                entity_types=entity_types, edge_types=edge_types
            )

    async def test_tenant_default_cardinality_applies_to_derivation(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """A graph inherits tenant cardinality when rederiving its facts."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="ontology-default-cardinality")
        await memory.ontology.set_default(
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

        current = await memory.graph.edge.list(
            graph.uuid, as_of=datetime(2032, 1, 1, tzinfo=UTC)
        )

        assert [edge.target_node_name for edge in current.items] == ["Berlin"]
        assert_artifact(
            recording_path(
                "test_ontology",
                "test_tenant_default_cardinality_applies_to_derivation",
                kind="artifacts",
            ),
            {"targets": [edge.target_node_name for edge in current.items]},
        )

    async def test_empty_default_deletes_the_setting(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Clearing the default removes it instead of storing an empty set."""
        memory = await memory_factory(run_worker=False)
        graph = await memory.graph.create(graph_id="ontology-cleared")
        await memory.ontology.set_default(
            entity_types=[EntityType(name="Customer")], edge_types=[]
        )

        cleared = await memory.ontology.set_default(entity_types=[], edge_types=[])
        effective = await memory.graph.get_ontology(graph.uuid)

        assert cleared.entity_types == []
        assert cleared.inherited is False
        assert effective.entity_types == []
        assert effective.inherited is False
        assert_artifact(
            recording_path(
                "test_ontology",
                "test_empty_default_deletes_the_setting",
                kind="artifacts",
            ),
            {"inherited": effective.inherited, "entity_types": []},
        )

    async def test_empty_default_keeps_its_version(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """An empty tenant default reports the version it was stored with."""
        memory = await memory_factory(run_worker=False)

        cleared = await memory.ontology.set_default(entity_types=[], edge_types=[])
        stored = await memory.ontology.get_default()

        assert cleared.version > 0
        assert stored.version == cleared.version
