"""Bounded breadth-first selection for subgraph and neighbor reads."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from ontogr_mem.search.ports import Direction, GraphEdge


@dataclass(frozen=True, slots=True)
class SubgraphSelection:
    """Nodes and edges admitted by a bounded subgraph traversal.

    Attributes:
        node_uuids: Admitted node UUIDs.
        edge_uuids: Admitted edge UUIDs. Both endpoints are admitted nodes.
        truncated: Whether a budget stopped the traversal.
        truncation_reason: ``max_nodes`` or ``max_edges`` when truncated.
    """

    node_uuids: list[str]
    edge_uuids: list[str]
    truncated: bool
    truncation_reason: Literal["max_nodes", "max_edges"] | None


class TraversalProcessor:
    """Select nodes and edges within hop, node and edge budgets."""

    @staticmethod
    def _adjacency(
        edges: Iterable[GraphEdge], direction: Direction
    ) -> dict[str, set[str]]:
        """Build directed adjacency lists from projection edges."""
        adjacency: dict[str, set[str]] = defaultdict(set)
        for edge in edges:
            if direction in {"out", "both"}:
                adjacency[edge.source_uuid].add(edge.target_uuid)
            if direction in {"in", "both"}:
                adjacency[edge.target_uuid].add(edge.source_uuid)
        return adjacency

    @staticmethod
    def _incident(
        edges: Iterable[GraphEdge], direction: Direction
    ) -> dict[str, list[tuple[str, str]]]:
        """Map each node to its (neighbor, edge UUID) pairs for one direction."""
        incident: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for edge in edges:
            if direction in {"out", "both"}:
                incident[edge.source_uuid].append((edge.target_uuid, edge.uuid))
            if direction in {"in", "both"}:
                incident[edge.target_uuid].append((edge.source_uuid, edge.uuid))
        return incident

    def hop_distances(
        self, origin_uuid: str, edges: Iterable[GraphEdge], *, max_hops: int
    ) -> dict[str, int]:
        """Return the shortest hop count from an origin to each reachable node.

        Facts are undirected for this read. The origin has distance zero, and
        no node farther than ``max_hops`` appears in the result.

        Args:
            origin_uuid: UUID of the center node.
            edges: Current fact edges to traverse.
            max_hops: Largest number of hops to follow.

        Returns:
            Hop count per reachable node UUID.
        """
        adjacency = self._adjacency(edges, "both")
        distances = {origin_uuid: 0}
        frontier = [origin_uuid]
        for hop in range(1, max_hops + 1):
            candidates: set[str] = set()
            for node in frontier:
                candidates.update(adjacency.get(node, ()))
            next_frontier = []
            for neighbor in sorted(candidates):
                if neighbor not in distances:
                    distances[neighbor] = hop
                    next_frontier.append(neighbor)
            if not next_frontier:
                break
            frontier = next_frontier
        return distances

    @staticmethod
    def _admit_hop(
        frontier: Sequence[str],
        incident: Mapping[str, list[tuple[str, str]]],
        admitted: list[str],
        admitted_set: set[str],
        reached_by: list[str],
        *,
        max_nodes: int,
        max_edges: int,
    ) -> tuple[list[str], Literal["max_nodes", "max_edges"] | None]:
        """Admit the new neighbors of a frontier in UUID order within the budgets.

        Each neighbor is reached through its smallest-UUID edge to the frontier.
        Returns the nodes admitted by this hop and the budget that stopped it, if any.
        """
        candidates: dict[str, str] = {}
        for node in frontier:
            for neighbor, edge_uuid in incident.get(node, ()):
                if neighbor in admitted_set:
                    continue
                if neighbor not in candidates or edge_uuid < candidates[neighbor]:
                    candidates[neighbor] = edge_uuid
        next_frontier: list[str] = []
        for neighbor in sorted(candidates):
            if len(admitted) >= max_nodes:
                return next_frontier, "max_nodes"
            if len(reached_by) >= max_edges:
                return next_frontier, "max_edges"
            admitted.append(neighbor)
            admitted_set.add(neighbor)
            reached_by.append(candidates[neighbor])
            next_frontier.append(neighbor)
        return next_frontier, None

    @staticmethod
    def _admit_induced(
        edges: Sequence[GraphEdge],
        admitted_set: set[str],
        selected: set[str],
        *,
        max_edges: int,
    ) -> Literal["max_edges"] | None:
        """Add edges between admitted nodes in UUID order until the budget is full.

        Returns ``max_edges`` when an eligible edge was left out, otherwise None.
        """
        for edge in sorted(edges, key=lambda item: item.uuid):
            if edge.uuid in selected:
                continue
            if (
                edge.source_uuid not in admitted_set
                or edge.target_uuid not in admitted_set
            ):
                continue
            if len(selected) >= max_edges:
                return "max_edges"
            selected.add(edge.uuid)
        return None

    def breadth_first_subgraph(
        self,
        seed_uuids: Sequence[str],
        edges: Iterable[GraphEdge],
        *,
        depth: int,
        direction: Direction,
        max_nodes: int,
        max_edges: int,
    ) -> SubgraphSelection:
        """Admit nodes and edges around seeds within node and edge budgets.

        Seeds are admitted first. Each hop then admits new nodes in UUID order,
        and every admitted node comes with the edge it was reached through. A
        node is admitted only when that edge fits the edge budget. Remaining
        edges between admitted nodes fill the rest of the budget in UUID order.

        Args:
            seed_uuids: UUIDs to start from.
            edges: Current fact edges to traverse.
            depth: Largest number of hops from the seeds.
            direction: Directions to follow from a node.
            max_nodes: Largest number of admitted nodes, seeds included.
            max_edges: Largest number of admitted edges.

        Returns:
            The admitted UUIDs and the truncation state.
        """
        materialized = list(edges)
        incident = self._incident(materialized, direction)
        admitted: list[str] = []
        admitted_set: set[str] = set()
        reached_by: list[str] = []
        truncated = False
        reason: Literal["max_nodes", "max_edges"] | None = None

        for seed in seed_uuids:
            if seed in admitted_set:
                continue
            if len(admitted) >= max_nodes:
                truncated = True
                reason = "max_nodes"
                break
            admitted.append(seed)
            admitted_set.add(seed)

        frontier = list(admitted)
        for _ in range(depth):
            if reason is not None or not frontier:
                break
            frontier, reason = self._admit_hop(
                frontier,
                incident,
                admitted,
                admitted_set,
                reached_by,
                max_nodes=max_nodes,
                max_edges=max_edges,
            )
            truncated = truncated or reason is not None

        selected = set(reached_by)
        induced_reason = self._admit_induced(
            materialized, admitted_set, selected, max_edges=max_edges
        )
        if induced_reason is not None:
            truncated = True
            reason = induced_reason

        return SubgraphSelection(admitted, sorted(selected), truncated, reason)

    @staticmethod
    def neighbor_page(
        anchor_uuid: str,
        edges: Iterable[GraphEdge],
        *,
        direction: Direction,
        after_uuid: str | None,
        page_size: int,
    ) -> list[tuple[str, list[str]]]:
        """Group incident edges by neighbor and return one page of neighbors.

        Neighbors with no connecting edges are left out. They sort by UUID, and
        ``after_uuid`` is the last UUID of the previous page.

        Args:
            anchor_uuid: UUID of the node whose neighbors are read.
            edges: Connecting edges that already pass the filters.
            direction: Directions to include from the anchor.
            after_uuid: Last neighbor UUID of the previous page, or None.
            page_size: Largest number of neighbors to return.

        Returns:
            Neighbor UUIDs and their sorted connecting edge UUIDs.
        """
        grouped: dict[str, list[str]] = defaultdict(list)
        for edge in edges:
            if direction == "out" and edge.source_uuid != anchor_uuid:
                continue
            if direction == "in" and edge.target_uuid != anchor_uuid:
                continue
            if edge.source_uuid == anchor_uuid:
                neighbor = edge.target_uuid
            elif edge.target_uuid == anchor_uuid:
                neighbor = edge.source_uuid
            else:
                continue
            if neighbor == anchor_uuid:
                continue
            grouped[neighbor].append(edge.uuid)

        page: list[tuple[str, list[str]]] = []
        for neighbor in sorted(grouped):
            if after_uuid is not None and neighbor <= after_uuid:
                continue
            page.append((neighbor, sorted(grouped[neighbor])))
            if len(page) == page_size:
                break
        return page
