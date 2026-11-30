"""Public models for graph nodes."""

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field
from typing_extensions import Self

from ontogr_mem.models.records import EntityRecord


_MAX_EPISODE_UUIDS = 100


class Node(BaseModel):
    """An entity in a graph.

    Attributes:
        uuid: Identifier of the node.
        graph_uuid: Graph that holds the node.
        user_uuid: User the node belongs to, when the graph is a user graph.
        name: Display name of the entity.
        labels: Entity type labels extracted from episodes.
        summary: Current summary of the entity.
        attributes: Typed properties of the entity.
        metadata: Metadata gathered from supporting episodes.
        created_at: When the node was created.
        episode_uuids: Newest supporting episode identifiers, at most 100.
        episode_uuids_truncated: Whether older supporting episodes were omitted.
        score: Search score, when the node came from a search.
        relevance: Ranking relevance from the caller.
        selection_rank: Order in a context block.
    """

    uuid: str
    graph_uuid: str
    user_uuid: str | None = None
    name: str
    labels: list[str] = Field(default_factory=list)
    summary: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    episode_uuids: list[str] = Field(default_factory=list)
    episode_uuids_truncated: bool = False
    score: float | None = None
    relevance: float | None = None
    selection_rank: int | None = None

    @classmethod
    def from_record(
        cls,
        record: EntityRecord,
        *,
        episode_uuids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        user_uuid: str | None = None,
        score: float | None = None,
        relevance: float | None = None,
        selection_rank: int | None = None,
    ) -> Self:
        """Build the public node from an entity record and its supporting episodes.

        Args:
            record: Entity row read from the memory store or a projection.
            episode_uuids: Newest supporting episode identifiers, newest first.
            metadata: Metadata gathered from the supporting episodes.
            user_uuid: Owner of a user graph, when the node is in one.
            score: Search score, when the node came from a search.
            relevance: Ranking relevance supplied by the caller.
            selection_rank: Position in a context block.

        Returns:
            The node with at most 100 supporting episode identifiers.
        """
        identifiers = list(episode_uuids or [])
        return cls(
            uuid=record.uuid,
            graph_uuid=record.graph_uuid,
            user_uuid=user_uuid,
            name=record.name,
            labels=list(record.labels),
            summary=record.summary,
            attributes=dict(record.attributes),
            metadata=dict(metadata or {}),
            created_at=record.created_at or datetime.now(UTC),
            episode_uuids=identifiers[:_MAX_EPISODE_UUIDS],
            episode_uuids_truncated=len(identifiers) > _MAX_EPISODE_UUIDS,
            score=score,
            relevance=relevance,
            selection_rank=selection_rank,
        )


class NodeInput(BaseModel):
    """A node supplied to a direct write.

    Attributes:
        name: Display name of the entity.
        label: Entity type label.
        summary: Initial summary.
        attributes: Typed properties of the entity.
    """

    name: str
    label: str | None = None
    summary: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
