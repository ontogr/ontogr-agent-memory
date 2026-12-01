"""Reranker selection, arguments and recorded cross-encoder scores."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest

from ontogr_mem import AsyncMemory
from ontogr_mem.errors import ConfigurationError, InvalidRequestError, NotFoundError
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.settings import MemorySettings
from tests.integration.search.conftest import GraphSeeder


class TestSearchRerankers:
    """Check mmr, cross-encoder, node distance and episode mentions."""

    async def _graph(self, seeder: GraphSeeder) -> tuple[object, dict[str, str], str]:
        """Create a graph with a chain, an isolated fact and a known episode."""
        graph = await seeder.graph()
        ada, grace, linus, contoso, globex, zoe, tea = await seeder.nodes(
            graph,
            NodeInput(name="Ada"),
            NodeInput(name="Grace"),
            NodeInput(name="Linus"),
            NodeInput(name="Contoso"),
            NodeInput(name="Globex"),
            NodeInput(name="Zoe"),
            NodeInput(name="Tea"),
        )
        known = await seeder.edge(
            graph,
            EdgeNodeRef(uuid=ada),
            EdgeNodeRef(uuid=grace),
            "KNOWS",
            "Ada knows Grace",
        )
        await seeder.edge(
            graph,
            EdgeNodeRef(uuid=ada),
            EdgeNodeRef(uuid=contoso),
            "WORKS_AT",
            "Ada works at Contoso",
        )
        await seeder.edge(
            graph,
            EdgeNodeRef(uuid=grace),
            EdgeNodeRef(uuid=linus),
            "KNOWS",
            "Grace knows Linus",
        )
        await seeder.edge(
            graph,
            EdgeNodeRef(uuid=linus),
            EdgeNodeRef(uuid=globex),
            "WORKS_AT",
            "Linus works at Globex",
        )
        await seeder.edge(
            graph,
            EdgeNodeRef(uuid=zoe),
            EdgeNodeRef(uuid=tea),
            "LIKES",
            "Zoe likes Tea",
        )
        claim = await seeder.memory.graph.claim.get(graph.uuid, known.claim_uuids[0])
        return graph, {"ada": ada, "grace": grace}, claim.episode_uuid

    @pytest.mark.parametrize("mmr_lambda", [-0.5, 1.5, None])
    async def test_mmr_requires_lambda_in_unit_interval(
        self, seeder: GraphSeeder, mmr_lambda: float | None
    ) -> None:
        """An absent or out-of-range lambda fails with a named parameter."""
        graph = await seeder.graph()
        await seeder.edge(graph, "Ada", "Contoso", "WORKS_AT", "Ada works at Contoso")

        with pytest.raises(InvalidRequestError) as raised:
            await seeder.memory.graph.search_edges(
                graph.uuid, query="Ada", reranker="mmr", mmr_lambda=mmr_lambda
            )
        assert raised.value.param == "mmr_lambda"

    async def test_mmr_returns_every_candidate_once(self, seeder: GraphSeeder) -> None:
        """Mmr ranks the exact match first and keeps each candidate once."""
        graph, _, _ = await self._graph(seeder)

        page = await seeder.memory.graph.search_edges(
            graph.uuid,
            query="Ada knows Grace",
            reranker="mmr",
            mmr_lambda=1.0,
            page_size=50,
        )

        assert len(page.items) == 5
        assert len({item.uuid for item in page.items}) == 5
        assert page.items[0].fact == "Ada knows Grace"
        assert all(item.score is not None for item in page.items)

    async def test_cross_encoder_uses_recorded_scores(
        self, seeder: GraphSeeder
    ) -> None:
        """The recorded cross-encoder sets the score and relevance of each hit."""
        graph, _, _ = await self._graph(seeder)

        page = await seeder.memory.graph.search_edges(
            graph.uuid, query="Ada knows Grace", reranker="cross_encoder"
        )

        assert page.items[0].fact == "Ada knows Grace"
        assert all(item.score == item.relevance for item in page.items)
        assert all(
            item.score is not None and 0.0 < item.score < 1.0 for item in page.items
        )

    async def test_cross_encoder_without_configuration_is_rejected(
        self,
        memory_factory: Callable[..., Any],
        search_embedder: object,
        settings: MemorySettings,
    ) -> None:
        """Asking for the cross-encoder without one configured fails at call time."""
        unconfigured = settings.model_copy(update={"reranker_model": None})
        memory: AsyncMemory = await memory_factory(
            embedder=search_embedder, settings=unconfigured
        )
        graph = await memory.graph.create(graph_id="no-reranker")

        with pytest.raises(ConfigurationError):
            await memory.graph.search_edges(
                graph.uuid, query="Ada", reranker="cross_encoder"
            )

    async def test_node_distance_orders_by_hops(self, seeder: GraphSeeder) -> None:
        """Reachable edges lead, and an unreachable edge follows with score zero."""
        graph, nodes, _ = await self._graph(seeder)

        page = await seeder.memory.graph.search_edges(
            graph.uuid,
            query="Ada knows Grace",
            reranker="node_distance",
            center_node_uuid=nodes["ada"],
            page_size=50,
        )

        assert page.items[0].score == 1.0
        assert nodes["ada"] in {
            page.items[0].source_node_uuid,
            page.items[0].target_node_uuid,
        }
        assert page.items[-1].fact == "Zoe likes Tea"
        assert page.items[-1].score == 0.0

    async def test_node_distance_accepts_an_uppercase_center(
        self, stub_seeder: GraphSeeder
    ) -> None:
        """A center identifier in another canonical form names the same node."""
        graph = await stub_seeder.graph()
        ada, grace = await stub_seeder.nodes(
            graph, NodeInput(name="Ada"), NodeInput(name="Grace")
        )
        await stub_seeder.edge(
            graph,
            EdgeNodeRef(uuid=ada),
            EdgeNodeRef(uuid=grace),
            "KNOWS",
            "Ada knows Grace",
        )

        page = await stub_seeder.memory.graph.search_edges(
            graph.uuid,
            query="Ada knows Grace",
            reranker="node_distance",
            center_node_uuid=ada.upper(),
        )

        assert page.items[0].score == 1.0

    async def test_node_search_orders_nodes_by_hops(
        self, stub_seeder: GraphSeeder
    ) -> None:
        """Node candidates are ranked by their hop count from the center."""
        graph = await stub_seeder.graph()
        ada, grace, linus = await stub_seeder.nodes(
            graph,
            NodeInput(name="Ada"),
            NodeInput(name="Grace"),
            NodeInput(name="Linus"),
        )
        await stub_seeder.edge(
            graph,
            EdgeNodeRef(uuid=ada),
            EdgeNodeRef(uuid=grace),
            "KNOWS",
            "Ada knows Grace",
        )
        await stub_seeder.edge(
            graph,
            EdgeNodeRef(uuid=grace),
            EdgeNodeRef(uuid=linus),
            "KNOWS",
            "Grace knows Linus",
        )

        page = await stub_seeder.memory.graph.search_nodes(
            graph.uuid,
            query="Ada Grace Linus",
            reranker="node_distance",
            center_node_uuid=ada,
        )

        scores = {item.uuid: item.score for item in page.items}
        assert scores[ada] > scores[grace] > scores[linus]

    async def test_node_distance_ignores_facts_that_are_no_longer_current(
        self, stub_seeder: GraphSeeder
    ) -> None:
        """An edge reached only through an ended fact is ranked without a crash."""
        graph = await stub_seeder.graph()
        ada, grace, linus = await stub_seeder.nodes(
            graph,
            NodeInput(name="Ada"),
            NodeInput(name="Grace"),
            NodeInput(name="Linus"),
        )
        ended = await stub_seeder.edge(
            graph,
            EdgeNodeRef(uuid=ada),
            EdgeNodeRef(uuid=grace),
            "KNEW",
            "Ada knew Grace",
            valid_at=datetime(2020, 1, 1, tzinfo=UTC),
        )
        task = await stub_seeder.memory.graph.edge.invalidate(
            graph.uuid,
            ended.edge_uuid,
            invalid_at=datetime(2021, 1, 1, tzinfo=UTC),
        )
        assert (await stub_seeder.memory.task.wait(task.uuid, timeout=15)).status == (
            "succeeded"
        )
        await stub_seeder.edge(
            graph,
            EdgeNodeRef(uuid=grace),
            EdgeNodeRef(uuid=linus),
            "KNOWS",
            "Grace knows Linus",
            valid_at=datetime(2020, 1, 1, tzinfo=UTC),
        )

        page = await stub_seeder.memory.graph.search_edges(
            graph.uuid,
            query="knows",
            reranker="node_distance",
            center_node_uuid=ada,
        )

        assert "Grace knows Linus" in {item.fact for item in page.items}

    async def test_node_distance_rejects_bad_center(self, seeder: GraphSeeder) -> None:
        """A missing or unknown center node is reported to the caller."""
        graph = await seeder.graph()
        await seeder.edge(graph, "Ada", "Contoso", "WORKS_AT", "Ada works at Contoso")

        with pytest.raises(InvalidRequestError) as raised:
            await seeder.memory.graph.search_edges(
                graph.uuid, query="Ada", reranker="node_distance"
            )
        assert raised.value.param == "center_node_uuid"

        with pytest.raises(NotFoundError):
            await seeder.memory.graph.search_edges(
                graph.uuid,
                query="Ada",
                reranker="node_distance",
                center_node_uuid="00000000-0000-4000-8000-000000000000",
            )

    async def test_episode_mentions_needs_and_uses_episode_filter(
        self, seeder: GraphSeeder
    ) -> None:
        """Episode mentions require a filter and count listed supporting episodes."""
        graph, _, episode_uuid = await self._graph(seeder)

        with pytest.raises(InvalidRequestError) as raised:
            await seeder.memory.graph.search_edges(
                graph.uuid, query="Ada knows Grace", reranker="episode_mentions"
            )
        assert raised.value.param == "filters"

        page = await seeder.memory.graph.search_edges(
            graph.uuid,
            query="Ada knows Grace",
            reranker="episode_mentions",
            filters={"episode_uuids": [episode_uuid]},
            page_size=50,
        )
        assert [item.fact for item in page.items] == ["Ada knows Grace"]
        assert page.items[0].score == 1.0
