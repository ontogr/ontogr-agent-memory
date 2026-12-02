"""Exercise episode metadata on projected records and in search filters."""

from collections.abc import Callable
from typing import Any

import pytest

from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.models.edges import EdgeNodeRef
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import recording_path


class FixedEmbedder:
    """Provide stable vectors without a model request."""

    model_name = "metadata-filter-test"
    dimensions = 8

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one identical vector for each input text."""
        return [[1.0, *([0.0] * 7)] for _ in texts]


def _metadata(group: dict[str, Any]) -> dict[str, Any]:
    """Wrap one leaf or a complete group as a metadata filter argument."""
    if "property_name" in group:
        return {"metadata_filters": {"filters": [group]}}
    return {"metadata_filters": group}


class TestMetadataFilters:
    """Check metadata projection, operators, limits and rejected keys."""

    async def test_episode_metadata_reaches_entity_and_edge(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Supporting episode metadata is available on nodes and edges."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="metadata-projection")
        result = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Ada"),
            target_node=EdgeNodeRef(name="Contoso"),
            fact_name="WORKS_AT",
            fact="Ada works at Contoso",
            metadata={"team": "alpha", "region": ["eu", "west"]},
        )
        assert (
            await memory.task.wait(result.task.uuid, timeout=15)
        ).status == "succeeded"
        node = (await memory.graph.node.list(graph.uuid)).items[0]
        edge = (await memory.graph.edge.list(graph.uuid)).items[0]

        assert node.metadata["team"] == ["alpha"]
        assert node.metadata["region"] == ["eu", "west"]
        assert edge.metadata["team"] == ["alpha"]
        assert edge.metadata["region"] == ["eu", "west"]
        assert_artifact(
            recording_path(
                "test_metadata_filters",
                "test_episode_metadata_reaches_entity_and_edge",
                kind="artifacts",
            ),
            {"node": node.metadata, "edge": edge.metadata},
        )

    async def test_filters_narrow_edges_nodes_and_episodes(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """One metadata predicate narrows all three search scopes."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="metadata-scopes")
        first = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Ada"),
            target_node=EdgeNodeRef(name="Contoso"),
            fact_name="WORKS_AT",
            fact="Ada works at Contoso",
            metadata={"team": "alpha"},
        )
        second = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Grace"),
            target_node=EdgeNodeRef(name="Globex"),
            fact_name="WORKS_AT",
            fact="Grace works at Globex",
            metadata={"team": "beta"},
        )
        for result in (first, second):
            assert (await memory.task.wait(result.task.uuid, timeout=15)).status == (
                "succeeded"
            )
        filters = _metadata(
            {"property_name": "team", "operator": "eq", "value": "alpha"}
        )

        edges = await memory.graph.search_edges(
            graph.uuid, query="works", filters=filters
        )
        nodes = await memory.graph.search_nodes(
            graph.uuid, query="works", filters=filters
        )
        episodes = await memory.graph.search_episodes(
            graph.uuid, query="works", filters=filters
        )

        claim = await memory.graph.claim.get(graph.uuid, first.claim_uuids[0])
        assert [edge.uuid for edge in edges.items] == [first.edge_uuid]
        assert {node.name for node in nodes.items} == {"Ada", "Contoso"}
        assert len(episodes.items) == 1
        assert episodes.items[0].uuid == claim.episode_uuid
        assert_artifact(
            recording_path(
                "test_metadata_filters",
                "test_filters_narrow_edges_nodes_and_episodes",
                kind="artifacts",
            ),
            {
                "edges": [edge.fact for edge in edges.items],
                "nodes": sorted(node.name for node in nodes.items),
                "episodes": [episode.content for episode in episodes.items],
            },
        )

    async def test_null_operators_match_episodes_without_the_key(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A missing metadata key matches is_null and not is_not_null."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="metadata-null")
        with_team = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Ada"),
            target_node=EdgeNodeRef(name="Contoso"),
            fact_name="WORKS_AT",
            fact="Ada works at Contoso",
            metadata={"team": "alpha"},
        )
        without_team = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Grace"),
            target_node=EdgeNodeRef(name="Globex"),
            fact_name="WORKS_AT",
            fact="Grace works at Globex",
            metadata={"region": "eu"},
        )
        for result in (with_team, without_team):
            assert (await memory.task.wait(result.task.uuid, timeout=15)).status == (
                "succeeded"
            )

        is_null = await memory.graph.search_episodes(
            graph.uuid,
            query="works",
            filters=_metadata({"property_name": "team", "operator": "is_null"}),
        )
        is_not_null = await memory.graph.search_episodes(
            graph.uuid,
            query="works",
            filters=_metadata({"property_name": "team", "operator": "is_not_null"}),
        )

        missing = await memory.graph.claim.get(graph.uuid, without_team.claim_uuids[0])
        present = await memory.graph.claim.get(graph.uuid, with_team.claim_uuids[0])
        assert [episode.uuid for episode in is_null.items] == [missing.episode_uuid]
        assert [episode.uuid for episode in is_not_null.items] == [present.episode_uuid]

    async def test_contains_and_in_operators(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Substring and set membership predicates match stored metadata strings."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="metadata-operators")
        result = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Ada"),
            target_node=EdgeNodeRef(name="Contoso"),
            fact_name="WORKS_AT",
            fact="Ada works at Contoso",
            metadata={"team": "alpha"},
        )
        assert (
            await memory.task.wait(result.task.uuid, timeout=15)
        ).status == "succeeded"

        contains = await memory.graph.search_edges(
            graph.uuid,
            query="works",
            filters=_metadata(
                {"property_name": "team", "operator": "contains", "value": "lph"}
            ),
        )
        included = await memory.graph.search_edges(
            graph.uuid,
            query="works",
            filters=_metadata(
                {
                    "property_name": "team",
                    "operator": "in",
                    "value": ["alpha", "gamma"],
                }
            ),
        )
        excluded = await memory.graph.search_edges(
            graph.uuid,
            query="works",
            filters=_metadata(
                {
                    "property_name": "team",
                    "operator": "in",
                    "value": ["beta", "gamma"],
                }
            ),
        )

        assert [edge.uuid for edge in contains.items] == [result.edge_uuid]
        assert [edge.uuid for edge in included.items] == [result.edge_uuid]
        assert excluded.items == []
        assert_artifact(
            recording_path(
                "test_metadata_filters",
                "test_contains_and_in_operators",
                kind="artifacts",
            ),
            {"contains": len(contains.items), "in": len(included.items)},
        )

    @pytest.mark.parametrize(
        "group",
        [
            {"property_name": "bad name", "operator": "eq", "value": "x"},
            {
                "property_name": "team",
                "operator": "in",
                "value": [f"v{number}" for number in range(101)],
            },
            {
                "property_name": "team",
                "operator": "eq",
                "value": 7,
            },
            {
                "filters": [
                    {"property_name": "team", "operator": "eq", "value": "alpha"}
                ]
                * 11
            },
            {
                "groups": [
                    {
                        "groups": [
                            {
                                "groups": [
                                    {
                                        "filters": [
                                            {
                                                "property_name": "team",
                                                "operator": "eq",
                                                "value": "alpha",
                                            }
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                ]
            },
            {
                "groups": [
                    {
                        "filters": [
                            {"property_name": "team", "operator": "eq", "value": "x"}
                        ]
                    }
                    for _ in range(6)
                ]
            },
        ],
    )
    async def test_rejects_unsupported_key_and_over_limits(
        self, memory_factory: Callable[..., Any], group: dict[str, Any]
    ) -> None:
        """A bad key, too many values or a non-string value fails validation."""
        memory = await memory_factory(run_worker=False)
        graph = await memory.graph.create(graph_id="metadata-invalid")

        with pytest.raises(InvalidRequestError):
            await memory.graph.search_edges(
                graph.uuid, query="x", filters=_metadata(group)
            )

    async def test_string_comparison_needs_zero_padding(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Numeric strings compare lexically, so ranges must be zero padded."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="metadata-string-order")
        first = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Ada"),
            target_node=EdgeNodeRef(name="Contoso"),
            fact_name="WORKS_AT",
            fact="Ada works at Contoso",
            metadata={"score": "09"},
        )
        second = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Grace"),
            target_node=EdgeNodeRef(name="Globex"),
            fact_name="WORKS_AT",
            fact="Grace works at Globex",
            metadata={"score": "10"},
        )
        for result in (first, second):
            assert (await memory.task.wait(result.task.uuid, timeout=15)).status == (
                "succeeded"
            )

        padded = await memory.graph.search_edges(
            graph.uuid,
            query="works",
            filters=_metadata(
                {"property_name": "score", "operator": "gt", "value": "09"}
            ),
        )
        unpadded = await memory.graph.search_edges(
            graph.uuid,
            query="works",
            filters=_metadata(
                {"property_name": "score", "operator": "gt", "value": "9"}
            ),
        )

        assert [edge.uuid for edge in padded.items] == [second.edge_uuid]
        assert unpadded.items == []
        assert_artifact(
            recording_path(
                "test_metadata_filters",
                "test_string_comparison_needs_zero_padding",
                kind="artifacts",
            ),
            {"padded": len(padded.items), "unpadded": len(unpadded.items)},
        )
