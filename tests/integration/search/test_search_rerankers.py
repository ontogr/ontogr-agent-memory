"""Reranker selection, arguments and recorded cross-encoder scores."""

from __future__ import annotations

from collections.abc import Callable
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
