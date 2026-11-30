"""Public models for claims and their modalities."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field
from typing_extensions import Self

from ontogr_mem.models.policy import SourceClass


if TYPE_CHECKING:
    from ontogr_mem.models.records import ClaimRecord


class Modality(StrEnum):
    """How a statement is meant, beyond a plain assertion."""

    ASSERTED = "asserted"
    PLANNED = "planned"
    HYPOTHETICAL = "hypothetical"
    REPORTED = "reported"
    OBLIGATION = "obligation"
    PERMISSION = "permission"


class ReportLink(BaseModel):
    """One speaker in the chain that carried a reported statement.

    Attributes:
        name: Name of the speaker as it appeared in the source text.
        node_uuid: Entity UUID the speaker resolved to.
        source_class: Authority class of this link's source.
    """

    name: str
    node_uuid: str
    source_class: SourceClass


class Claim(BaseModel):
    """One source's statement about a subject and object.

    Attributes:
        uuid: Identifier of the claim.
        graph_uuid: Graph that holds the claim.
        episode_uuid: Episode that carried the statement.
        subject_node_uuid: Entity UUID of the subject.
        predicate: Upper snake case predicate of the statement.
        object_node_uuid: Entity UUID of the object.
        fact: Text of the statement.
        kind: Assertion, end marker or void marker.
        modality: How the statement is meant.
        valid_at: Start of the stated validity.
        invalid_at: End of the stated validity.
        observed_at: Last time a source affirmed the statement.
        recorded_at: When the system recorded the statement.
        source_id: Source that made the statement.
        source_class: Authority class of the source.
        inferred: Whether the statement was inferred rather than stated.
        via: Speakers in the chain for a reported statement.
        score: Search score, when the claim came from a search.
    """

    uuid: str
    graph_uuid: str
    episode_uuid: str
    subject_node_uuid: str
    predicate: str
    object_node_uuid: str
    fact: str
    kind: Literal["assert", "end", "void"] = "assert"
    modality: Modality = Modality.ASSERTED
    valid_at: datetime | None = None
    invalid_at: datetime | None = None
    observed_at: datetime | None = None
    recorded_at: datetime
    source_id: str | None = None
    source_class: SourceClass = SourceClass.UNLABELED
    inferred: bool = False
    via: list[ReportLink] = Field(default_factory=list)
    score: float | None = None

    @classmethod
    def from_record(
        cls,
        record: ClaimRecord,
        *,
        score: float | None = None,
        relevance: float | None = None,
        selection_rank: int | None = None,
    ) -> Self:
        """Build the public claim from a claim record.

        Args:
            record: Claim row read from the memory store or a projection.
            score: Search score, when the claim came from a search.
            relevance: Accepted for consistency with the other record conversions.
            selection_rank: Accepted for consistency with the other conversions.

        Returns:
            The claim with its source, modality and validity interval.
        """
        return cls(
            uuid=record.uuid,
            graph_uuid=record.graph_uuid,
            episode_uuid=record.episode_uuid,
            subject_node_uuid=record.subject_uuid,
            predicate=record.predicate,
            object_node_uuid=record.object_uuid,
            fact=record.fact,
            kind=record.kind,
            modality=Modality(record.modality),
            valid_at=record.valid_at,
            invalid_at=record.invalid_at,
            observed_at=record.observed_at,
            recorded_at=record.recorded_at or datetime.now(UTC),
            source_id=record.source_id,
            source_class=(
                SourceClass(record.source_class)
                if record.source_class is not None
                else SourceClass.UNLABELED
            ),
            inferred=record.inferred,
            via=list(record.via),
            score=score,
        )
