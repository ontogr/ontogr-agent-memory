"""Types produced by entity extraction and the type catalog they label with."""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


UNKNOWN_TYPE_ID = -1
"""Explicit low-confidence type for entities no catalog label fits."""


Span = tuple[int, int]
"""Start and end character offsets into an episode text."""


class Method(StrEnum):
    """How an extracted item was produced."""

    GLINER = "gliner"
    SPACY = "spacy"
    LLM = "llm"
    RECORD = "record"


@dataclass(frozen=True, slots=True)
class ExtractedEntity:
    """A name found in one episode.

    Attributes:
        local_id: Id that is unique inside the episode.
        name: The name as written in the episode.
        type_id: Dense id of the entity type in the projection the extractor used,
            or -1 for Unknown.
        confidence: Value from 0 to 1.
        method: How the entity was found.
        episode_id: Episode the entity came from.
        type_label: Catalog label, or None before the write path sets it.
        description: Short text from the model.
        attributes: Scalar attributes with evidence in the episode.
        spans: Character offsets of the mentions. Empty for the actor and for
            entities mapped from records, which have no text to point into.
        ontology_type_id: Stable type id, 0 for Unknown, or None before stamping.
        proposed_type: Type name the model gave when no catalog type fit.
    """

    local_id: str
    name: str
    type_id: int
    confidence: float
    method: Method
    episode_id: str
    type_label: str | None = None
    description: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)
    spans: tuple[Span, ...] = ()
    ontology_type_id: int | None = None
    proposed_type: str = ""

    def __post_init__(self) -> None:
        """Reject a confidence outside 0 to 1."""
        if not 0.0 <= self.confidence <= 1.0:
            msg = f"confidence out of range: {self.confidence}"
            raise ValueError(msg)


@dataclass(slots=True)
class TokenCount:
    """Tokens and calls for one stage and model size."""

    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0


@dataclass(slots=True)
class Usage:
    """Language model usage keyed by `"<stage>/<model size>"`."""

    buckets: dict[str, TokenCount] = field(default_factory=dict)

    def add(self, stage: str, size: str, input_tokens: int, output_tokens: int) -> None:
        """Record one call."""
        bucket = self.buckets.setdefault(f"{stage}/{size}", TokenCount())
        bucket.input_tokens += input_tokens
        bucket.output_tokens += output_tokens
        bucket.calls += 1

    def merge(self, other: "Usage") -> None:
        """Add another usage into this one."""
        for key, count in other.buckets.items():
            bucket = self.buckets.setdefault(key, TokenCount())
            bucket.input_tokens += count.input_tokens
            bucket.output_tokens += count.output_tokens
            bucket.calls += count.calls


@dataclass(frozen=True, slots=True)
class EntityType:
    """An entity type."""

    id: int
    label: str
    description: str = ""
    identity_attributes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RelationType:
    """A relation type with optional direction constraints.

    Empty ``source_types`` / ``target_types`` mean any entity type.
    """

    id: int
    label: str
    description: str = ""
    source_types: frozenset[int] = field(default_factory=frozenset)
    target_types: frozenset[int] = field(default_factory=frozenset)
    symmetric: bool = False


class TypeCatalog:
    """Entity and relation types with dense ids ``0..n-1``.

    Dense ids make "out of range" well defined: an id outside the range is an
    error for that item, never a downgrade to a generic ``Entity``.
    """

    def __init__(
        self,
        entity_types: Sequence[EntityType],
        relation_types: Sequence[RelationType],
    ) -> None:
        """Validate ids and build the entity label lookup."""
        for kind, items in (("entity", entity_types), ("relation", relation_types)):
            if [t.id for t in items] != list(range(len(items))):
                msg = f"{kind} type ids must be 0..n-1 in order"
                raise ValueError(msg)
        self.entity_types = tuple(entity_types)
        self.relation_types = tuple(relation_types)
        self._by_label = {normalize_label(t.label): t for t in self.entity_types}

    def entity_by_label(self, label: str) -> EntityType | None:
        """Look up an entity type by normalized label."""
        return self._by_label.get(normalize_label(label))


def normalize_label(label: str) -> str:
    """Return a case-folded label key without whitespace or underscores."""
    return re.sub(r"[\s_]+", "", label.strip().casefold())


def normalize_name(name: str) -> str:
    """Return a canonical name key with NFC, collapsed whitespace and case-folding."""
    normalized = unicodedata.normalize("NFC", name)
    return " ".join(normalized.split()).casefold()
