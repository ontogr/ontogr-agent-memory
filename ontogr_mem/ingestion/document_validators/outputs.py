"""Schemas for document prompt outputs and their validated forms."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field

from ontogr_mem.ingestion.extraction import ExtractedEntity


class ProfileOutput(BaseModel):
    """Model response describing a document."""

    title: str | None = None
    doc_type: str | None = None
    document_date: str | None = None
    participants: list[str] = Field(default_factory=list)
    summary: str | None = None
    scope: str | None = None
    voice: str | None = None
    defined_terms: dict[str, str] = Field(default_factory=dict)
    skip_sections: list[str] = Field(default_factory=list)
    hint_down: str | None = None


class MentionItem(BaseModel):
    """One mention emitted for a chunk."""

    local_id: str
    text: str
    kind: str
    type: str  # noqa: A003
    quote: str
    antecedent_local_id: str | None = None


class MentionsOutput(BaseModel):
    """Model response listing the mentions of a chunk."""

    mentions: list[MentionItem] = Field(default_factory=list)


class CorefDecision(BaseModel):
    """One decision linking an unresolved mention to the registry."""

    local_id: str
    decision: str
    entity_id: str | None = None
    reason: str | None = None


class CorefOutput(BaseModel):
    """Model response resolving unresolved mentions."""

    decisions: list[CorefDecision] = Field(default_factory=list)


class FactDraft(BaseModel):
    """One fact emitted from a chunk before document-level checks."""

    subject: str
    predicate: str
    object_entity: str | None = None
    fact: str
    quote: str
    valid_at: str | None = None
    invalid_at: str | None = None
    retracted: bool = False
    confidence: float = 1.0


class ExtractionOutput(BaseModel):
    """Model response for one chunk of a document."""

    entities: list[ExtractedEntity] = Field(default_factory=list)
    facts: list[FactDraft] = Field(default_factory=list)


class SummaryOutput(BaseModel):
    """Model response updating the rolling summary."""

    summary: str
    open_threads: list[str] = Field(default_factory=list)


class ObservationItem(BaseModel):
    """One numeric table cell emitted for a table chunk."""

    subject: str
    metric: str
    unit: str | None = None
    period_start: str
    period_end: str | None = None
    value: float
    quote: str


class TableOutput(BaseModel):
    """Model response listing numeric table observations."""

    observations: list[ObservationItem] = Field(default_factory=list)


class PairItem(BaseModel):
    """One reconciliation decision between two facts."""

    earlier: str
    later: str
    relation: str
    reason: str | None = None


class ReconcileOutput(BaseModel):
    """Model response reconciling facts of one slot."""

    pairs: list[PairItem] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ChunkMention:
    """A validated mention with offsets in the full document."""

    local_id: str
    text: str
    kind: str
    type: str  # noqa: A003
    quote: str
    start: int
    end: int
    antecedent: str | None


@dataclass(frozen=True, slots=True)
class DocFact:
    """A validated fact with document coordinates and a local identifier."""

    fact_id: str
    subject: str
    predicate: str
    object_text: str
    text: str
    quote: str
    start: int
    end: int
    chunk_index: int
    valid_at: str | None
    retracted: bool = False
    status: str = "active"


@dataclass(frozen=True, slots=True)
class DocObservation:
    """A numeric observation extracted from a table."""

    subject: str
    metric: str
    unit: str | None
    period_start: str
    period_end: str | None
    value: float
    quote: str
    chunk_index: int
