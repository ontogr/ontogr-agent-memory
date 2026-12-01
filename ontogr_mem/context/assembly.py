"""Build context blocks from already-ranked search results."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TypeVar

from pydantic import BaseModel

from ontogr_mem.context.templates import (
    ContextTemplateParser,
    Segment,
    TextSegment,
    VariableSegment,
)
from ontogr_mem.inference.ports import CrossEncoder
from ontogr_mem.models.context import ContextResults, GraphContext
from ontogr_mem.models.edges import Edge
from ontogr_mem.models.episodes import Episode
from ontogr_mem.models.nodes import Node


_DEFAULT_VARIABLE_LIMIT = 5

_Item = TypeVar("_Item", bound=BaseModel)
_ContextItem = Edge | Node | Episode


class ContextFormatter:
    """Format ranked search results as context lines."""

    def candidate_passage(self, item: Edge | Node) -> str:
        """Return the text used to rank one search result."""
        if isinstance(item, Edge):
            return item.fact
        if item.summary:
            return f"{item.name}: {item.summary}"
        return item.name

    def format_candidate(
        self, item: Edge | Node, *, include_attributes: bool = False
    ) -> str:
        """Format one edge or node as a context line."""
        if isinstance(item, Edge):
            return self.format_edge(item, include_attributes=include_attributes)
        return self.format_node(item, include_attributes=include_attributes)

    def format_edge(self, edge: Edge, *, include_attributes: bool) -> str:
        """Format an edge as a dated context line."""
        valid_at = self.format_date(edge.valid_at, missing="date unknown")
        invalid_at = self.format_date(edge.invalid_at, missing="present")
        line = f"- {edge.fact} (Date range: {valid_at} - {invalid_at})"
        if include_attributes and edge.attributes:
            line += "; " + self.format_attributes(edge.attributes)
        return line

    def format_node(self, node: Node, *, include_attributes: bool) -> str:
        """Format a node as a context line."""
        line = f"- {node.name}: {node.summary}" if node.summary else f"- {node.name}"
        if include_attributes and node.attributes:
            line += "; " + self.format_attributes(node.attributes)
        return line

    def format_attributes(self, attributes: Mapping[str, object]) -> str:
        """Format attributes as a stable semicolon-separated list."""
        return "; ".join(f"{key}: {value}" for key, value in sorted(attributes.items()))

    def format_date(self, value: datetime | None, *, missing: str) -> str:
        """Format a date, or the placeholder when it is missing."""
        if value is None:
            return missing
        return value.isoformat()


class ContextAssembler:
    """Assemble context blocks from already-ranked search results."""

    def __init__(
        self,
        *,
        formatter: ContextFormatter | None = None,
        parser: ContextTemplateParser | None = None,
    ) -> None:
        """Use the supplied collaborators, or build defaults for both."""
        self._formatter = formatter if formatter is not None else ContextFormatter()
        self._parser = parser if parser is not None else ContextTemplateParser()

    async def assemble_context(
        self,
        *,
        query: str,
        max_characters: int,
        edges: Sequence[Edge] = (),
        nodes: Sequence[Node] = (),
        episodes: Sequence[Episode] = (),
        user_summary: str = "",
        template: str | None = None,
        cross_encoder: CrossEncoder | None = None,
        include_results: bool = False,
    ) -> GraphContext:
        """Assemble a context block within a character budget.

        The caller supplies search results in rank order and the resolved user
        summary text. Assembly performs no store reads. It calls the injected
        cross-encoder only for the default block, and only when one is configured.

        Args:
            query: Search query, used as the cross-encoder query.
            max_characters: Maximum number of characters in the returned block.
            edges: Edge search results, best first.
            nodes: Node search results, best first.
            episodes: Episode search results, best first. Used by templates only.
            user_summary: Summary of the graph's user entity, empty when absent.
            template: Template text. When None, the default ranked block is built.
            cross_encoder: Ranker for the default block. None uses rank fusion.
            include_results: When True, return the records behind the block.

        Returns:
            The block, its truncation flag, and results when requested. Returned
            records carry a 1-based `selection_rank` from the assembled order.
        """
        if template is None:
            return await self._assemble_default(
                query=query,
                max_characters=max_characters,
                edges=edges,
                nodes=nodes,
                cross_encoder=cross_encoder,
                include_results=include_results,
            )
        return self._assemble_template(
            segments=self._parser.parse_template(template),
            max_characters=max_characters,
            edges=edges,
            nodes=nodes,
            episodes=episodes,
            user_summary=user_summary,
            include_results=include_results,
        )

    async def _assemble_default(
        self,
        *,
        query: str,
        max_characters: int,
        edges: Sequence[Edge],
        nodes: Sequence[Node],
        cross_encoder: CrossEncoder | None,
        include_results: bool,
    ) -> GraphContext:
        candidates: list[Edge | Node] = [*edges, *nodes]
        if candidates and cross_encoder is not None:
            ranked_passages = sorted(
                (
                    (self._formatter.candidate_passage(item), item.uuid, item)
                    for item in candidates
                ),
                key=lambda entry: (entry[0], entry[1]),
            )
            passages = [entry[0] for entry in ranked_passages]
            scores = await cross_encoder.rank(query, passages)
            ranked = sorted(
                zip((entry[2] for entry in ranked_passages), scores, strict=True),
                key=lambda pair: (-pair[1], pair[0].uuid),
            )
            ordered = [item for item, _ in ranked]
        else:
            positions = self._reciprocal_ranks(edges, nodes)
            ordered = sorted(
                candidates,
                key=lambda item: (-positions.get(item.uuid, 0.0), item.uuid),
            )

        pieces: list[tuple[str, Edge | Node | None]] = []
        for rank, item in enumerate(ordered, start=1):
            selected = self._with_rank(item, rank)
            pieces.append((self._formatter.format_candidate(selected) + "\n", selected))

        context, truncated, kept = self._fit_lines(pieces, max_characters)
        return GraphContext(
            context=context,
            truncated=truncated,
            results=self._collect_results(kept) if include_results else None,
        )

    def _assemble_template(
        self,
        *,
        segments: list[Segment],
        max_characters: int,
        edges: Sequence[Edge],
        nodes: Sequence[Node],
        episodes: Sequence[Episode],
        user_summary: str,
        include_results: bool,
    ) -> GraphContext:
        pieces: list[tuple[str, _ContextItem | None]] = []
        next_rank = 1
        for segment in segments:
            if isinstance(segment, TextSegment):
                lines = segment.text.splitlines(keepends=True)
                pieces.extend((line, None) for line in lines)
                continue
            variable_lines, next_rank = self._variable_lines(
                segment, edges, nodes, episodes, user_summary, start_rank=next_rank
            )
            pieces.extend(variable_lines)

        context, truncated, kept = self._fit_lines(pieces, max_characters)
        return GraphContext(
            context=context,
            truncated=truncated,
            results=self._collect_results(kept) if include_results else None,
        )

    def _variable_lines(
        self,
        segment: VariableSegment,
        edges: Sequence[Edge],
        nodes: Sequence[Node],
        episodes: Sequence[Episode],
        user_summary: str,
        *,
        start_rank: int,
    ) -> tuple[list[tuple[str, _ContextItem | None]], int]:
        if segment.name == "user_summary":
            return [
                (line, None) for line in user_summary.splitlines(keepends=True)
            ], start_rank

        limit = segment.limit if segment.limit is not None else _DEFAULT_VARIABLE_LIMIT
        if segment.name == "edges":
            selected = [
                edge
                for edge in edges
                if segment.types is None or edge.name in segment.types
            ][:limit]
            lines: list[tuple[str, _ContextItem | None]] = [
                (
                    self._formatter.format_edge(
                        edge, include_attributes=segment.include_attributes or False
                    )
                    + "\n",
                    self._with_rank(edge, start_rank + offset),
                )
                for offset, edge in enumerate(selected)
            ]
            return lines, start_rank + len(selected)

        if segment.name == "entities":
            selected_nodes = [
                node
                for node in nodes
                if segment.types is None
                or any(label in segment.types for label in node.labels or [])
            ][:limit]
            lines: list[tuple[str, _ContextItem | None]] = [
                (
                    self._formatter.format_node(
                        node, include_attributes=segment.include_attributes or False
                    )
                    + "\n",
                    self._with_rank(node, start_rank + offset),
                )
                for offset, node in enumerate(selected_nodes)
            ]
            return lines, start_rank + len(selected_nodes)

        selected_episodes = episodes[:limit]
        lines: list[tuple[str, _ContextItem | None]] = [
            (f"- {episode.content}\n", self._with_rank(episode, start_rank + offset))
            for offset, episode in enumerate(selected_episodes)
        ]
        return lines, start_rank + len(selected_episodes)

    def _reciprocal_ranks(
        self, edges: Sequence[Edge], nodes: Sequence[Node]
    ) -> dict[str, float]:
        positions: dict[str, float] = {}
        for position, edge in enumerate(edges, start=1):
            positions[edge.uuid] = 1.0 / position
        for position, node in enumerate(nodes, start=1):
            positions[node.uuid] = positions.get(node.uuid, 0.0) + 1.0 / position
        return positions

    def _with_rank(self, item: _Item, rank: int) -> _Item:
        """Return a copy of a result model with its 1-based selection rank."""
        return item.model_copy(update={"selection_rank": rank})

    def _fit_lines(
        self, pieces: list[tuple[str, _Item | None]], max_characters: int
    ) -> tuple[str, bool, list[_Item]]:
        kept_text: list[str] = []
        kept_items: list[_Item] = []
        used = 0
        for line, item in pieces:
            if used + len(line) > max_characters:
                return "".join(kept_text), True, kept_items
            kept_text.append(line)
            used += len(line)
            if item is not None:
                kept_items.append(item)
        return "".join(kept_text), False, kept_items

    def _collect_results(self, items: Sequence[object]) -> ContextResults:
        return ContextResults(
            edges=[item for item in items if isinstance(item, Edge)],
            nodes=[item for item in items if isinstance(item, Node)],
            episodes=[item for item in items if isinstance(item, Episode)],
        )
