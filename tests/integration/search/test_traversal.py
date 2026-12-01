"""Bounded subgraph reads and paged neighbor reads."""

from __future__ import annotations

from uuid import uuid4

import pytest

from ontogr_mem import AsyncMemory
from ontogr_mem.errors import InvalidRequestError, NotFoundError
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.nodes import NodeInput
from tests.integration.search.conftest import GraphSeeder


class TestTraversal:
    """Check budgets, truncation reasons, neighbor pages and filters."""

    async def _graph(self, seeder: GraphSeeder) -> tuple[object, dict[str, str]]:
        """Create a chain with a label-restricted incoming neighbor."""
        graph = await seeder.graph()
        ada, grace, linus, dana, corp = await seeder.nodes(
            graph,
            NodeInput(name="Ada", label="Person"),
            NodeInput(name="Grace", label="Person"),
            NodeInput(name="Linus", label="Person"),
            NodeInput(name="Dana", label="Person"),
            NodeInput(name="Corp", label="Company"),
        )
        await seeder.edge(
            graph,
            EdgeNodeRef(uuid=ada),
            EdgeNodeRef(uuid=grace),
            "KNOWS",
            "Ada knows Grace",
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
            EdgeNodeRef(uuid=dana),
            "KNOWS",
            "Linus knows Dana",
        )
        await seeder.edge(
            graph,
            EdgeNodeRef(uuid=corp),
            EdgeNodeRef(uuid=ada),
            "EMPLOYS",
            "Corp employs Ada",
        )
        return graph, {
            "ada": ada,
            "grace": grace,
            "linus": linus,
            "dana": dana,
            "corp": corp,
        }

    async def test_breadth_first_subgraph_respects_depth(
        self, seeder: GraphSeeder
    ) -> None:
        """Only nodes within the requested depth are admitted."""
        graph, nodes = await self._graph(seeder)

        shallow = await seeder.memory.graph.get_subgraph(
            graph.uuid, seed_node_uuids=[nodes["ada"]], depth=1, direction="out"
        )
        assert {node.uuid for node in shallow.nodes} == {nodes["ada"], nodes["grace"]}
        assert len(shallow.edges) == 1
        assert shallow.truncated is False

        deep = await seeder.memory.graph.get_subgraph(
            graph.uuid, seed_node_uuids=[nodes["ada"]], depth=2, direction="out"
        )
        assert {node.uuid for node in deep.nodes} == {
            nodes["ada"],
            nodes["grace"],
            nodes["linus"],
        }
        assert len(deep.edges) == 2

    async def test_budgets_set_truncation_reason(self, seeder: GraphSeeder) -> None:
        """A node or edge budget stops the traversal with a named reason."""
        graph, nodes = await self._graph(seeder)

        by_nodes = await seeder.memory.graph.get_subgraph(
            graph.uuid, seed_node_uuids=[nodes["ada"]], depth=2, max_nodes=1
        )
        assert by_nodes.truncated is True
        assert by_nodes.truncation_reason == "max_nodes"
        assert {node.uuid for node in by_nodes.nodes} == {nodes["ada"]}

        by_edges = await seeder.memory.graph.get_subgraph(
            graph.uuid,
            seed_node_uuids=[nodes["ada"]],
            depth=2,
            direction="out",
            max_edges=1,
        )
        assert by_edges.truncated is True
        assert by_edges.truncation_reason == "max_edges"
        assert len(by_edges.edges) == 1

    async def test_edges_only_join_admitted_nodes(self, seeder: GraphSeeder) -> None:
        """An edge whose far endpoint was not admitted is left out."""
        graph, nodes = await self._graph(seeder)

        subgraph = await seeder.memory.graph.get_subgraph(
            graph.uuid,
            seed_node_uuids=[nodes["linus"]],
            depth=1,
            direction="in",
        )
        assert {node.uuid for node in subgraph.nodes} == {
            nodes["linus"],
            nodes["grace"],
        }
        assert {
            (edge.source_node_uuid, edge.target_node_uuid) for edge in subgraph.edges
        } == {(nodes["grace"], nodes["linus"])}

    async def test_invalid_subgraph_arguments_are_rejected(
        self, seeder: GraphSeeder
    ) -> None:
        """Seeds, depth and limits are checked before traversal."""
        graph, nodes = await self._graph(seeder)

        with pytest.raises(InvalidRequestError):
            await seeder.memory.graph.get_subgraph(graph.uuid, seed_node_uuids=[])

        with pytest.raises(InvalidRequestError):
            await seeder.memory.graph.get_subgraph(
                graph.uuid, seed_node_uuids=[nodes["ada"]], depth=4
            )

        with pytest.raises(InvalidRequestError) as raised:
            await seeder.memory.graph.get_subgraph(
                graph.uuid,
                seed_node_uuids=[nodes["ada"], nodes["grace"]],
                max_nodes=1,
            )
        assert raised.value.param == "seed_node_uuids"

    async def test_subgraph_budget_admits_nodes_only_through_fitting_edges(
        self, stub_seeder: GraphSeeder
    ) -> None:
        """A node beyond the edge budget is left out with its connecting edge."""
        graph = await stub_seeder.graph()
        seed, middle, far = await stub_seeder.nodes(
            graph,
            NodeInput(name="Ada", label="Person"),
            NodeInput(name="Grace", label="Person"),
            NodeInput(name="Linus", label="Person"),
        )
        first = await stub_seeder.edge(
            graph,
            EdgeNodeRef(uuid=seed),
            EdgeNodeRef(uuid=middle),
            "KNOWS",
            "Ada knows Grace",
        )
        await stub_seeder.edge(
            graph,
            EdgeNodeRef(uuid=middle),
            EdgeNodeRef(uuid=far),
            "KNOWS",
            "Grace knows Linus",
        )

        subgraph = await stub_seeder.memory.graph.get_subgraph(
            graph.uuid,
            seed_node_uuids=[seed],
            depth=2,
            max_edges=1,
        )

        assert {node.uuid for node in subgraph.nodes} == {seed, middle}
        assert [edge.uuid for edge in subgraph.edges] == [first.edge_uuid]
        assert subgraph.truncated is True
        assert subgraph.truncation_reason == "max_edges"

    async def test_subgraph_with_a_missing_seed_is_not_found(
        self, stub_seeder: GraphSeeder
    ) -> None:
        """A seed that names no node is reported instead of an empty subgraph."""
        graph = await stub_seeder.graph()

        with pytest.raises(NotFoundError):
            await stub_seeder.memory.graph.get_subgraph(
                graph.uuid, seed_node_uuids=[str(uuid4())]
            )

    async def test_neighbors_accept_page_sizes_up_to_one_hundred(
        self, stub_seeder: GraphSeeder
    ) -> None:
        """A neighbor page may hold 100 entries, as the traversal service allows."""
        graph = await stub_seeder.graph()
        ada, grace = await stub_seeder.nodes(
            graph,
            NodeInput(name="Ada", label="Person"),
            NodeInput(name="Grace", label="Person"),
        )
        await stub_seeder.edge(
            graph,
            EdgeNodeRef(uuid=ada),
            EdgeNodeRef(uuid=grace),
            "KNOWS",
            "Ada knows Grace",
        )

        page = await stub_seeder.memory.graph.node.list_neighbors(
            graph.uuid, node_uuid=ada, page_size=75
        )

        assert [entry.node.uuid for entry in page.items] == [grace]

    @pytest.mark.parametrize("method", ["get_subgraph", "list_neighbors"])
    async def test_unknown_direction_is_rejected(
        self, stub_seeder: GraphSeeder, method: str
    ) -> None:
        """A direction other than out, in or both is an invalid request."""
        graph = await stub_seeder.graph()
        ada = (await stub_seeder.nodes(graph, NodeInput(name="Ada")))[0]
        graph_api = stub_seeder.memory.graph
        call = (
            graph_api.get_subgraph(
                graph.uuid, seed_node_uuids=[ada], direction="sideways"
            )
            if method == "get_subgraph"
            else graph_api.node.list_neighbors(
                graph.uuid, node_uuid=ada, direction="sideways"
            )
        )

        with pytest.raises(InvalidRequestError) as raised:
            await call
        assert raised.value.param == "direction"

    async def test_neighbors_page_size_above_one_hundred_is_rejected(
        self, stub_seeder: GraphSeeder
    ) -> None:
        """The neighbor page limit is 100."""
        graph = await stub_seeder.graph()
        ada = (await stub_seeder.nodes(graph, NodeInput(name="Ada")))[0]

        with pytest.raises(InvalidRequestError):
            await stub_seeder.memory.graph.node.list_neighbors(
                graph.uuid, node_uuid=ada, page_size=101
            )

    async def test_neighbors_page_and_filter(self, seeder: GraphSeeder) -> None:
        """Neighbors sort by UUID and the cursor continues after the last one."""
        graph, nodes = await self._graph(seeder)

        first = await seeder.memory.graph.node.list_neighbors(
            graph.uuid, node_uuid=nodes["ada"], direction="both", page_size=1
        )
        assert len(first.items) == 1
        assert first.items[0].edges
        assert first.next_cursor is not None

        second = await seeder.memory.graph.node.list_neighbors(
            graph.uuid,
            node_uuid=nodes["ada"],
            direction="both",
            page_size=1,
            cursor=first.next_cursor,
        )
        assert len(second.items) == 1
        assert second.items[0].node.uuid != first.items[0].node.uuid
        assert {first.items[0].node.uuid, second.items[0].node.uuid} == {
            nodes["grace"],
            nodes["corp"],
        }

        filtered = await seeder.memory.graph.node.list_neighbors(
            graph.uuid,
            node_uuid=nodes["ada"],
            direction="both",
            filters={"node_labels": ["Person"]},
        )
        assert [entry.node.uuid for entry in filtered.items] == [nodes["grace"]]

        by_type = await seeder.memory.graph.node.list_neighbors(
            graph.uuid,
            node_uuid=nodes["ada"],
            direction="both",
            filters={"edge_types": ["EMPLOYS"]},
        )
        assert [entry.node.uuid for entry in by_type.items] == [nodes["corp"]]

    async def test_unknown_anchor_is_not_found(self, memory: AsyncMemory) -> None:
        """A neighbor read on a missing node raises not found."""
        graph = await memory.graph.create(graph_id="unknown-anchor")

        with pytest.raises(NotFoundError):
            await memory.graph.node.list_neighbors(
                graph.uuid, node_uuid="00000000-0000-4000-8000-000000000000"
            )
