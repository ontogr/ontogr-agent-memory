"""Public models for source authority."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SourceClass(StrEnum):
    """How a claim's source relates to the statement it makes."""

    RECORD = "record"
    PRIMARY = "primary"
    SELF = "self"
    THIRD_PARTY = "third_party"
    SECONDARY = "secondary"
    INFORMAL = "informal"
    UNLABELED = "unlabeled"


DEFAULT_CLASS_RANK: dict[SourceClass, int] = {
    SourceClass.RECORD: 4,
    SourceClass.PRIMARY: 3,
    SourceClass.SELF: 2,
    SourceClass.THIRD_PARTY: 1,
    SourceClass.SECONDARY: 1,
    SourceClass.UNLABELED: 1,
    SourceClass.INFORMAL: 0,
}


class AuthorityPolicy(BaseModel):
    """Ranks that turn claims into facts at derivation time.

    Unknown keys are rejected so that a misspelled rule does not silently keep
    the default.

    Attributes:
        class_rank: Rank for each source class.
        predicate_class_rank: Class ranks that replace ``class_rank`` for one
            predicate.
        source_delta: Rank adjustment keyed by a source id or an origin id. A
            source id key takes precedence over an origin id key.
        inferred_delta: Rank adjustment for inferred claims.
    """

    model_config = ConfigDict(extra="forbid")

    class_rank: dict[SourceClass, int] = Field(
        default_factory=lambda: dict(DEFAULT_CLASS_RANK)
    )
    predicate_class_rank: dict[str, dict[SourceClass, int]] = Field(
        default_factory=dict
    )
    source_delta: dict[str, int] = Field(default_factory=dict)
    inferred_delta: int = -1


class PolicyVersion(BaseModel):
    """One stored version of a tenant or graph authority policy.

    Attributes:
        version: Sequence number of this version within its scope. Zero describes
            the built-in default before any policy is stored.
        graph_uuid: Graph that owns the version, or an empty string for the tenant.
        policy: Rank rules in force from this version onward.
        actor: Caller that stored the version.
        reason: Explanation supplied by the caller.
        created_at: Time the version was stored.
        inherited: Whether a graph read uses a tenant version or the default.
    """

    version: int
    graph_uuid: str
    policy: AuthorityPolicy
    actor: str | None = None
    reason: str | None = None
    created_at: datetime
    inherited: bool = False

    @classmethod
    def default(cls, graph_uuid: str = "") -> "PolicyVersion":
        """Return the built-in policy as an unsaved version for ``graph_uuid``."""
        return cls(
            version=0,
            graph_uuid=graph_uuid,
            policy=AuthorityPolicy(),
            created_at=datetime.min.replace(tzinfo=UTC),
            inherited=True,
        )


class CalibrationSuggestion(BaseModel):
    """One evidence-backed policy demotion for an operator to review.

    Attributes:
        id: Stable identifier for this group in the report.
        kind: Policy dimension being demoted.
        source_class: Class affected by the suggestion, when applicable.
        predicate: Predicate affected by the suggestion, when applicable.
        source: Named source affected by the suggestion, when applicable.
        delta: Negative change to the affected rank.
        claims: Number of asserted claims in the group.
        errors: Weighted correction count in the group.
        interval_low: Lower Wilson bound for the group's error rate.
        interval_high: Upper Wilson bound for the group's error rate.
        preview: Counts of slots and claims affected by the suggestion.
    """

    id: str
    kind: Literal["demote_class", "soften_predicate", "demote_source"]
    source_class: SourceClass | None = None
    predicate: str | None = None
    source: str | None = None
    delta: int
    claims: int
    errors: float
    interval_low: float
    interval_high: float
    preview: dict[str, int]


class CalibrationReport(BaseModel):
    """Calibration suggestions bound to the policy version used to derive them.

    Attributes:
        report_token: Digest token required to apply suggestions from this report.
        policy_version: Stored policy version used for the calculations.
        suggestions: Evidence-backed demotions an operator may select.
    """

    report_token: str
    policy_version: int
    suggestions: list[CalibrationSuggestion]
