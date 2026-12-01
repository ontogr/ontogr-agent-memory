"""Public models for review items and edge explanations."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from ontogr_mem.models.claims import Claim
from ontogr_mem.models.edges import Edge
from ontogr_mem.models.records import ReviewRecord


ReviewKind = Literal["disputed", "reopened", "outranked_correction"]
ReviewStatus = Literal["open", "accepted", "dismissed"]
ClaimStatus = Literal["believed", "overridden", "voided", "ignored", "ended"]


class ReviewItem(BaseModel):
    """A flagged fact that an operator can accept or dismiss.

    Attributes:
        uuid: Identifier of the review item.
        graph_uuid: Graph that holds the fact.
        edge_uuid: Fact the review refers to.
        kind: Reason the fact was flagged.
        reason: Human-readable explanation of the flag.
        claim_uuids: Claims that led to the review.
        status: Current resolution state.
        created_at: Time the review was opened.
        resolved_at: Time the review was resolved, if it has been resolved.
        actor: Caller that resolved the review, if any.
    """

    uuid: str
    graph_uuid: str
    edge_uuid: str
    kind: ReviewKind
    reason: str
    claim_uuids: list[str]
    status: ReviewStatus
    created_at: datetime
    resolved_at: datetime | None = None
    actor: str | None = None

    @classmethod
    def from_record(cls, record: ReviewRecord) -> "ReviewItem":
        """Build the public review item from its memory store row."""
        return cls(
            uuid=record.uuid,
            graph_uuid=record.graph_uuid,
            edge_uuid=record.fact_uuid,
            kind=record.kind,
            reason=record.reason,
            claim_uuids=list(record.claim_uuids),
            status=record.status,
            created_at=record.created_at,
            resolved_at=record.resolved_at,
            actor=record.actor,
        )


class ClaimExplanation(BaseModel):
    """The part one claim played in deriving a fact.

    Attributes:
        claim: Claim considered by derivation.
        rank: Authority rank of the claim under the current policy.
        status: Outcome of the claim in the derivation.
        notes: Derivation notes attached to the claim.
    """

    claim: Claim
    rank: int
    status: ClaimStatus
    notes: list[str]


class Explanation(BaseModel):
    """The derivation behind one edge.

    Attributes:
        edge: Fact being explained.
        claims: Every claim of the fact's slot with its rank and outcome.
    """

    edge: Edge
    claims: list[ClaimExplanation]
