"""Memory store rows as typed records.

Each record mirrors one row of the SQLite memory store. JSON columns are typed
values rather than raw text.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from ontogr_mem.models.claims import ReportLink
from ontogr_mem.models.tasks import Task


@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    """One row of the episodes table.

    Attributes:
        uuid: Episode identifier.
        tenant: Tenant that owns the episode.
        graph_uuid: Graph that holds the episode.
        content: Source text or serialized data.
        source: Kind of source that produced the content.
        speaker: Speaker of a message episode.
        source_description: Description of the source.
        document_id: Caller identifier of the source document.
        document_uuid: Document row that produced the episode.
        reference_time: Time the content refers to.
        metadata: Caller metadata.
        source_id: Identifier of the source within its class.
        source_class: Authority class of the source.
        processed: Whether extraction has finished.
        task_uuid: Task that processes the episode.
        created_at: When the episode was recorded.
        ontology_version: Ontology version in force when the episode's
            extraction was committed, or None when no extraction ran.
    """

    uuid: str
    tenant: str
    graph_uuid: str
    content: str
    source: str
    speaker: str | None = None
    source_description: str | None = None
    document_id: str | None = None
    document_uuid: str | None = None
    reference_time: datetime = field(kw_only=True)
    metadata: dict[str, Any] = field(default_factory=dict)
    source_id: str | None = None
    source_class: str | None = None
    processed: bool = False
    task_uuid: str | None = None
    ontology_version: int | None = None
    created_at: datetime = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class EntityRecord:
    """One row of the entities table.

    Attributes:
        uuid: Entity identifier.
        tenant: Tenant that owns the entity.
        graph_uuid: Graph that holds the entity.
        name: Display name.
        labels: Extracted entity type labels.
        summary: Current summary.
        attributes: Typed properties.
        is_user: Whether this is the graph's user node.
        created_at: When the entity was created.
    """

    uuid: str
    tenant: str
    graph_uuid: str
    name: str
    labels: list[str] = field(default_factory=list)
    summary: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    is_user: bool = False
    created_at: datetime = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class MentionRecord:
    """One row of the mentions table.

    Attributes:
        uuid: Mention identifier.
        graph_uuid: Graph that holds the mention.
        episode_uuid: Episode that mentioned the entity.
        entity_uuid: Entity that was mentioned.
        name: Name used in the episode.
        created_at: When the mention was recorded.
    """

    uuid: str
    graph_uuid: str
    episode_uuid: str
    entity_uuid: str
    name: str
    created_at: datetime = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class ClaimRecord:
    """One row of the claims table.

    Attributes:
        uuid: Claim identifier.
        tenant: Tenant that owns the claim.
        graph_uuid: Graph that holds the claim.
        episode_uuid: Episode that carried the statement.
        subject_uuid: Entity UUID of the subject.
        predicate: Upper snake case predicate.
        object_uuid: Entity UUID of the object.
        fact: Text of the statement.
        kind: Assertion, end marker or void marker.
        modality: How the statement is meant.
        valid_at: Start of the stated validity.
        invalid_at: End of the stated validity.
        observed_at: Last time a source affirmed the statement.
        recorded_at: When the system recorded the statement.
        source_id: Source that made the statement.
        source_class: Authority class of the source.
        inferred: Whether the statement was inferred.
        hint_down: Levels a document asked to lower the rank by.
        origin_id: Origin of copied text, when one was detected.
        via: Speakers in the chain for a reported statement.
        attributes: Additional typed properties.
    """

    uuid: str
    tenant: str
    graph_uuid: str
    episode_uuid: str
    subject_uuid: str
    predicate: str
    object_uuid: str
    fact: str
    kind: Literal["assert", "end", "void"] = "assert"
    modality: str = "asserted"
    valid_at: datetime | None = None
    invalid_at: datetime | None = None
    observed_at: datetime = field(kw_only=True)
    recorded_at: datetime = field(kw_only=True)
    source_id: str | None = None
    source_class: str | None = None
    inferred: bool = False
    hint_down: int = 0
    origin_id: str | None = None
    via: list[ReportLink] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FactRecord:
    """One row of the facts table.

    Attributes:
        uuid: Fact identifier.
        graph_uuid: Graph that holds the fact.
        subject_uuid: Entity UUID of the subject.
        predicate: Upper snake case predicate.
        object_uuid: Entity UUID of the object.
        fact: Text of the statement.
        modality: Modality of the supporting claims.
        valid_at: Start of the believed interval.
        invalid_at: End of the believed interval.
        expired_at: When a correction invalidated the fact.
        retired_at: When the fact no longer had a piece.
        invalidated_by_episode_uuid: Episode that ended the fact.
        disputed: Whether equal-ranked claims disagree.
        review_reason: Reason a review was opened.
        support_count: Number of distinct origins behind the supporting claims.
        confidence: Reported confidence derived from the support count.
        claim_uuids: Identifiers of the supporting claims.
        attributes: Additional typed properties.
        created_at: When the fact was first derived.
        updated_at: When the fact row last changed.
    """

    uuid: str
    graph_uuid: str
    subject_uuid: str
    predicate: str
    object_uuid: str
    fact: str
    modality: str = "asserted"
    valid_at: datetime | None = None
    invalid_at: datetime | None = None
    expired_at: datetime | None = None
    retired_at: datetime | None = None
    invalidated_by_episode_uuid: str | None = None
    disputed: bool = False
    review_reason: str | None = None
    support_count: int | None = None
    confidence: float | None = None
    claim_uuids: tuple[str, ...] = ()
    attributes: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(kw_only=True)
    updated_at: datetime = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class MergeRecord:
    """One recorded merge of an entity into a surviving entity.

    Attributes:
        uuid: Merge identifier.
        graph_uuid: Graph that holds the merged entities.
        winner_uuid: Identifier of the surviving entity.
        loser_uuid: Identifier of the entity merged into the survivor.
        reason: Why the entities were merged.
        actor: Caller that performed the merge.
        created_at: When the merge was recorded.
        undone_at: When the merge was undone, or None while it is active.
    """

    uuid: str
    graph_uuid: str
    winner_uuid: str
    loser_uuid: str
    reason: str | None = None
    actor: str | None = None
    created_at: datetime = field(kw_only=True)
    undone_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class OutboxRow:
    """One row of the outbox table.

    Attributes:
        seq: Monotonic order within the memory store.
        graph_uuid: Graph the operation belongs to.
        task_uuid: Task that produced the operation.
        op: Serialized projection operation.
        applied_at: When the projection applied the operation.
    """

    seq: int
    graph_uuid: str
    task_uuid: str
    op: dict[str, Any]
    applied_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class ClaimedTask:
    """A worker's claim on one task row.

    Attributes:
        task: The claimed task.
        tenant: Tenant that owns the task.
        graph_uuid: Graph the task belongs to.
        payload: Task stage payload.
        owner: Worker that holds the lease.
        attempts: Number of times the task was claimed.
        stage: Last completed stage.
    """

    task: Task
    tenant: str
    graph_uuid: str | None
    payload: dict[str, Any] = field(default_factory=dict)
    owner: str = ""
    attempts: int = 0
    stage: str | None = None


@dataclass(frozen=True, slots=True)
class GraphEmbedding:
    """The embedding model and dimension chosen for a graph.

    Attributes:
        model: Name of the embedding model.
        dimensions: Number of values in each embedding.
    """

    model: str
    dimensions: int


@dataclass(frozen=True, slots=True)
class JudgmentRecord:
    """One row of the judgments table.

    Attributes:
        uuid: Judgment identifier.
        graph_uuid: Graph that holds the judgment.
        subject_uuid: Subject whose slots were judged.
        predicate: Predicate the judgment applies to.
        claims_hash: Hash of the claims the judgment was derived from.
        conflicts: Value pairs that must be derived as one conflict component.
        created_at: Time the judgment was recorded.
    """

    uuid: str
    graph_uuid: str
    subject_uuid: str
    predicate: str
    claims_hash: str
    conflicts: list[tuple[str, str]] = field(default_factory=list)
    created_at: datetime = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    """One row of the documents table.

    Attributes:
        uuid: Document identifier.
        tenant: Tenant that owns the document.
        graph_uuid: Graph that holds the document.
        document_id: Caller identifier shared by all versions.
        version: One more than the greatest earlier version of the document id.
        supersedes_uuid: Document row this version replaces.
        title: Caller or profile supplied title.
        profile: Parsed document profile written after analysis.
        registry: Names carried across chunks, written after analysis.
        content_hash: Hash of the normalized full text.
        created_at: When the document row was created.
    """

    uuid: str
    tenant: str
    graph_uuid: str
    document_id: str
    version: int
    title: str | None = None
    supersedes_uuid: str | None = None
    profile: dict[str, Any] = field(default_factory=dict)
    registry: dict[str, Any] = field(default_factory=dict)
    content_hash: str = ""
    created_at: datetime = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class ReviewRecord:
    """One row of the reviews table.

    Attributes:
        uuid: Review identifier.
        graph_uuid: Graph that holds the fact.
        fact_uuid: Fact that was flagged.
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
    fact_uuid: str
    kind: Literal["disputed", "reopened", "outranked_correction"]
    reason: str
    claim_uuids: tuple[str, ...]
    status: Literal["open", "accepted", "dismissed"] = "open"
    created_at: datetime = field(kw_only=True)
    resolved_at: datetime | None = None
    actor: str | None = None
