"""Public models for graph edges and their facts."""

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field
from typing_extensions import Self

from ontogr_mem.models.claims import Modality
from ontogr_mem.models.records import FactRecord
from ontogr_mem.models.tasks import Task


class EdgeNodeRef(BaseModel):
    """An edge end given by identifier or by name.

    Attributes:
        uuid: Identifier of an existing node.
        name: Name used to resolve or create the node.
        labels: Entity type labels supplied with the reference.
        summary: Summary supplied with the reference.
        attributes: Properties supplied with the reference.
    """

    uuid: str | None = None
    name: str | None = None
    labels: list[str] = Field(default_factory=list)
    summary: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


class Edge(BaseModel):
    """A derived fact between two entities.

    Attributes:
        uuid: Identifier of the fact.
        graph_uuid: Graph that holds the fact.
        user_uuid: User the fact belongs to, when the graph is a user graph.
        name: Predicate of the fact.
        fact: Text of the statement.
        source_node_uuid: Entity UUID of the subject.
        target_node_uuid: Entity UUID of the object.
        source_node_name: Display name of the subject.
        target_node_name: Display name of the object.
        attributes: Typed properties of the fact.
        metadata: Metadata from supporting episodes.
        created_at: When the fact was first derived.
        valid_at: Start of the stated validity.
        invalid_at: End of the stated validity.
        expired_at: When a correction invalidated the fact.
        invalidated_by_episode_uuid: Episode that ended the fact.
        modality: Modality of the supporting claims.
        disputed: Whether equal-ranked claims disagree.
        needs_review: Whether a review is open on the fact.
        support_count: Number of independent supporting sources.
        confidence: Derived confidence in the fact.
        episode_uuids: Identifiers of the supporting episodes.
        score: Search score, when the fact came from a search.
        relevance: Ranking relevance from the caller.
        selection_rank: Order in a context block.
    """

    uuid: str
    graph_uuid: str
    user_uuid: str | None = None
    name: str
    fact: str
    source_node_uuid: str
    target_node_uuid: str
    source_node_name: str | None = None
    target_node_name: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    valid_at: datetime | None = None
    invalid_at: datetime | None = None
    expired_at: datetime | None = None
    invalidated_by_episode_uuid: str | None = None
    modality: Modality = Modality.ASSERTED
    disputed: bool = False
    needs_review: bool = False
    support_count: int | None = None
    confidence: float | None = None
    episode_uuids: list[str] = Field(default_factory=list)
    score: float | None = None
    relevance: float | None = None
    selection_rank: int | None = None

    @classmethod
    def from_record(
        cls,
        record: FactRecord,
        *,
        source_node_name: str | None = None,
        target_node_name: str | None = None,
        episode_uuids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        user_uuid: str | None = None,
        score: float | None = None,
        relevance: float | None = None,
        selection_rank: int | None = None,
    ) -> Self:
        """Build the public edge from a fact record and its supporting data.

        Args:
            record: Fact row read from the memory store or a projection.
            source_node_name: Current name of the subject node.
            target_node_name: Current name of the object node.
            episode_uuids: Distinct episodes that support the fact.
            metadata: Metadata gathered from the supporting episodes.
            user_uuid: Owner of a user graph, when the edge is in one.
            score: Search score, when the edge came from a search.
            relevance: Ranking relevance supplied by the caller.
            selection_rank: Position in a context block.

        Returns:
            The edge with the fact's validity and support information.
        """
        return cls(
            uuid=record.uuid,
            graph_uuid=record.graph_uuid,
            user_uuid=user_uuid,
            name=record.predicate,
            fact=record.fact,
            source_node_uuid=record.subject_uuid,
            target_node_uuid=record.object_uuid,
            source_node_name=source_node_name,
            target_node_name=target_node_name,
            attributes=dict(record.attributes),
            metadata=dict(metadata or {}),
            created_at=record.created_at or datetime.now(UTC),
            valid_at=record.valid_at,
            invalid_at=record.invalid_at,
            expired_at=record.expired_at,
            invalidated_by_episode_uuid=record.invalidated_by_episode_uuid,
            modality=Modality(record.modality),
            disputed=record.disputed,
            needs_review=record.review_reason is not None,
            support_count=record.support_count,
            confidence=record.confidence,
            episode_uuids=list(episode_uuids or []),
            score=score,
            relevance=relevance,
            selection_rank=selection_rank,
        )


class AddEdgeResult(BaseModel):
    """The fact created by a direct write and its supporting claims.

    Attributes:
        edge_uuid: Identifier of the derived fact.
        claim_uuids: Identifiers of the supporting claims.
        task: Task that commits and projects the write.
    """

    edge_uuid: str
    claim_uuids: list[str]
    task: Task
