"""Filter scopes, filter groups and filter validation for search."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from ontogr_mem import AsyncMemory
from ontogr_mem.errors import InvalidRequestError, UnsupportedFilterError
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.models.ontology import EntityType
from tests.integration.search.conftest import GraphSeeder


class TestSearchFilters:
    """Check that each scope accepts only its own keys and applies them."""

    @pytest.mark.parametrize(
        ("method", "filters", "key"),
        [
            ("search_edges", {"node_labels": ["Person"]}, "node_labels"),
            ("search_nodes", {"edge_types": ["WORKS_AT"]}, "edge_types"),
            (
                "search_nodes",
                {
                    "date_filters": {
                        "any_of": [
                            {
                                "all_of": [
                                    {
                                        "field": "created_at",
                                        "operator": "gt",
                                        "value": "2026-01-01T00:00:00Z",
                                    }
                                ]
                            }
                        ]
                    }
                },
                "date_filters",
            ),
            ("search_episodes", {"node_labels": ["Person"]}, "node_labels"),
            ("search_nodes", {"mentioned_node_uuids": []}, "mentioned_node_uuids"),
        ],
    )
    async def test_scope_rejects_foreign_filter_keys(
        self,
        seeder: GraphSeeder,
        method: str,
        filters: dict[str, object],
        key: str,
    ) -> None:
        """A key outside the scope fails with the key as the error parameter."""
        graph = await seeder.graph()
        await seeder.edge(graph, "Ada", "Contoso", "WORKS_AT", "Ada works at Contoso")

        with pytest.raises(UnsupportedFilterError) as raised:
            await getattr(seeder.memory.graph, method)(
                graph.uuid, query="Ada", filters=filters
            )
        assert raised.value.param == key

    async def test_metadata_filters_are_rejected_by_neighbors(
        self, seeder: GraphSeeder
    ) -> None:
        """Traversal keeps its narrower filter scope."""
        graph = await seeder.graph()
        await seeder.edge(graph, "Ada", "Contoso", "WORKS_AT", "Ada works at Contoso")

        with pytest.raises(UnsupportedFilterError) as raised:
            await seeder.memory.graph.node.list_neighbors(
                graph.uuid,
                node_uuid=(await seeder.memory.graph.node.list(graph.uuid))
                .items[0]
                .uuid,
                filters={"metadata_filters": {"filters": []}},
            )
        assert raised.value.param == "metadata_filters"

    async def test_filter_groups_narrow_results(self, seeder: GraphSeeder) -> None:
        """Each accepted filter group reduces the candidate set."""
        graph = await seeder.graph()
        ada, grace, contoso, globex = await seeder.nodes(
            graph,
            NodeInput(name="Ada", label="Person"),
            NodeInput(name="Grace", label="Person"),
            NodeInput(name="Contoso", label="Company"),
            NodeInput(name="Globex", label="Company"),
        )
        knows = await seeder.edge(
            graph,
            EdgeNodeRef(uuid=ada),
            EdgeNodeRef(uuid=grace),
            "KNOWS",
            "Ada knows Grace",
        )
        works = await seeder.edge(
            graph,
            EdgeNodeRef(uuid=ada),
            EdgeNodeRef(uuid=contoso),
            "WORKS_AT",
            "Ada works at Contoso",
            valid_at=datetime(2026, 1, 1, tzinfo=UTC),
            attributes={"room": "101"},
        )
        await seeder.edge(
            graph,
            EdgeNodeRef(uuid=grace),
            EdgeNodeRef(uuid=globex),
            "WORKS_AT",
            "Grace works at Globex",
        )

        by_label = await seeder.memory.graph.search_nodes(
            graph.uuid, query="Ada", filters={"node_labels": ["Person"]}
        )
        assert {item.uuid for item in by_label.items} == {ada, grace}

        by_type = await seeder.memory.graph.search_edges(
            graph.uuid, query="works", filters={"edge_types": ["WORKS_AT"]}
        )
        assert by_type.items
        assert all(item.name == "WORKS_AT" for item in by_type.items)

        by_exclusion = await seeder.memory.graph.search_edges(
            graph.uuid,
            query="works",
            filters={"exclude_edge_types": ["WORKS_AT"]},
        )
        assert [item.uuid for item in by_exclusion.items] == [knows.edge_uuid]

        by_uuid = await seeder.memory.graph.search_edges(
            graph.uuid, query="works", filters={"edge_uuids": [knows.edge_uuid]}
        )
        assert [item.uuid for item in by_uuid.items] == [knows.edge_uuid]

        by_source = await seeder.memory.graph.search_edges(
            graph.uuid, query="works", filters={"source_node_uuids": [ada]}
        )
        assert {item.uuid for item in by_source.items} == {
            knows.edge_uuid,
            works.edge_uuid,
        }

        by_target = await seeder.memory.graph.search_edges(
            graph.uuid, query="works", filters={"target_node_uuids": [contoso]}
        )
        assert [item.uuid for item in by_target.items] == [works.edge_uuid]

        by_property = await seeder.memory.graph.search_edges(
            graph.uuid,
            query="works",
            filters={
                "property_filters": [
                    {"property_name": "room", "operator": "eq", "value": "101"}
                ]
            },
        )
        assert [item.fact for item in by_property.items] == ["Ada works at Contoso"]

        by_date = await seeder.memory.graph.search_edges(
            graph.uuid,
            query="works",
            filters={
                "date_filters": {
                    "any_of": [
                        {
                            "all_of": [
                                {
                                    "field": "valid_at",
                                    "operator": "gt",
                                    "value": "2025-01-01T00:00:00.000000+00:00",
                                }
                            ]
                        }
                    ]
                }
            },
        )
        assert [item.fact for item in by_date.items] == ["Ada works at Contoso"]

        claim = await seeder.memory.graph.claim.get(graph.uuid, works.claim_uuids[0])
        by_episode = await seeder.memory.graph.search_edges(
            graph.uuid,
            query="works",
            filters={"episode_uuids": [claim.episode_uuid]},
        )
        assert [item.uuid for item in by_episode.items] == [works.edge_uuid]

    async def test_node_label_filter_includes_child_types(
        self, stub_seeder: GraphSeeder
    ) -> None:
        """A filter on a parent type also matches nodes of its child types."""
        memory = stub_seeder.memory
        await memory.ontology.set_default(
            entity_types=[
                EntityType(name="Person"),
                EntityType(name="Employee", parent="Person"),
                EntityType(name="Company"),
            ],
            edge_types=[],
        )
        graph = await stub_seeder.graph()
        ada, grace, _contoso = await stub_seeder.nodes(
            graph,
            NodeInput(name="Ada", label="Employee"),
            NodeInput(name="Grace", label="Person"),
            NodeInput(name="Contoso", label="Company"),
        )

        found = await memory.graph.search_nodes(
            graph.uuid, query="name", filters={"node_labels": ["Person"]}
        )

        assert {item.uuid for item in found.items} == {ada, grace}

    async def test_more_than_256_uuids_is_rejected(self, memory: AsyncMemory) -> None:
        """A UUID list longer than the shared limit fails validation."""
        graph = await memory.graph.create(graph_id="filter-uuid-limit")

        with pytest.raises(InvalidRequestError) as raised:
            await memory.graph.search_edges(
                graph.uuid,
                query="anything",
                filters={"edge_uuids": [str(uuid4()) for _ in range(257)]},
            )
        assert raised.value.param == "edge_uuids"

    @pytest.mark.parametrize(
        ("filters", "key"),
        [
            (
                {
                    "property_filters": [
                        {"property_name": "bad name", "operator": "eq", "value": "x"}
                    ]
                },
                "property_filters",
            ),
            (
                {
                    "property_filters": [
                        {"property_name": "room", "operator": "in", "value": ["a,b"]}
                    ]
                },
                "property_filters",
            ),
            (
                {
                    "date_filters": {
                        "any_of": [
                            {
                                "all_of": [
                                    {
                                        "field": "created_at",
                                        "operator": "gt",
                                        "value": "yesterday",
                                    }
                                ]
                            }
                        ]
                    }
                },
                "date_filters",
            ),
            (
                {
                    "date_filters": {
                        "any_of": [
                            {
                                "all_of": [
                                    {
                                        "field": "created_at",
                                        "operator": "gt",
                                        "value": 5,
                                    }
                                ]
                            }
                        ]
                    }
                },
                "date_filters",
            ),
            ({"date_filters": {"any_of": []}}, "date_filters"),
        ],
    )
    async def test_invalid_filter_values_are_rejected(
        self, memory: AsyncMemory, filters: dict[str, object], key: str
    ) -> None:
        """Property names, in values and timestamps are checked at the boundary."""
        graph = await memory.graph.create(graph_id="filter-invalid")

        with pytest.raises(InvalidRequestError) as raised:
            await memory.graph.search_edges(graph.uuid, query="x", filters=filters)
        assert raised.value.param == key
