"""Local entity extractors that give the model hints or record mentions."""

from ontogr_mem.ingestion.extractors.composite import CompositeExtractor
from ontogr_mem.ingestion.extractors.fallback import FallbackExtractor
from ontogr_mem.ingestion.extractors.gliner import GLiNERExtractor
from ontogr_mem.ingestion.extractors.overlaps import resolve_overlaps
from ontogr_mem.ingestion.extractors.ports import (
    EntityExtractor,
    EscalationThresholds,
    Extracted,
    RawSpan,
    SpanEntityExtractor,
    Trigger,
    evaluate_triggers,
)
from ontogr_mem.ingestion.extractors.spacy import SpacyExtractor


__all__ = [
    "CompositeExtractor",
    "EntityExtractor",
    "EscalationThresholds",
    "Extracted",
    "FallbackExtractor",
    "GLiNERExtractor",
    "RawSpan",
    "SpacyExtractor",
    "SpanEntityExtractor",
    "Trigger",
    "evaluate_triggers",
    "resolve_overlaps",
]
