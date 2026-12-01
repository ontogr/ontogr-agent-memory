"""Validate document prompt outputs against their chunk and registry."""

from __future__ import annotations

import re
from datetime import date

from ontogr_mem.ingestion.document_chunks import DocumentChunk, DocumentChunker
from ontogr_mem.ingestion.document_validators.outputs import (
    ChunkMention,
    CorefOutput,
    DocFact,
    DocObservation,
    ExtractionOutput,
    MentionsOutput,
    PairItem,
    ProfileOutput,
    ReconcileOutput,
    SummaryOutput,
    TableOutput,
)
from ontogr_mem.ingestion.extraction import ExtractedEntity
from ontogr_mem.models.common import NameNormalizer
from ontogr_mem.models.documents import DocumentProfile


_PREDICATE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_RELATIONS = frozenset({"DUPLICATE", "COEXISTS", "SUPERSEDES", "RETRACTED", "UNCLEAR"})
_MENTION_KINDS = frozenset({"name", "description", "pronoun"})


class DocumentProfileValidator:
    """Turn a profile response into the public profile model."""

    @staticmethod
    def to_profile(output: ProfileOutput) -> DocumentProfile:
        """Parse the stored date and copy the self-description hint."""
        document_date = None
        if output.document_date:
            try:
                document_date = date.fromisoformat(output.document_date[:10])
            except ValueError:
                document_date = None
        return DocumentProfile(
            title=output.title,
            doc_type=output.doc_type,
            document_date=document_date,
            participants=list(output.participants),
            summary=output.summary,
            scope=output.scope,
            voice=output.voice,
            defined_terms=dict(output.defined_terms),
            skip_sections=list(output.skip_sections),
            hint_down=output.hint_down,
        )


class DocumentMentionValidator:
    """Check mention quotes and keep only links inside one chunk."""

    @staticmethod
    def validate(
        output: MentionsOutput, chunk: DocumentChunk, chunker: DocumentChunker
    ) -> tuple[list[ChunkMention], list[str]]:
        """Return valid mentions and drop reasons for invalid ones."""
        kept: list[ChunkMention] = []
        drops: list[str] = []
        seen: set[str] = set()
        for item in output.mentions:
            located = chunker.locate_quote(chunk.text, item.quote)
            if (
                not item.local_id
                or not item.text
                or item.kind not in _MENTION_KINDS
                or located is None
            ):
                drops.append(
                    f"chunk {chunk.index}: malformed mention {item.local_id!r}"
                )
                continue
            antecedent = item.antecedent_local_id
            if antecedent not in seen:
                antecedent = None
            seen.add(item.local_id)
            kept.append(
                ChunkMention(
                    local_id=item.local_id,
                    text=item.text,
                    kind=item.kind,
                    type=item.type,
                    quote=item.quote,
                    start=chunk.start + located[0],
                    end=chunk.start + located[1],
                    antecedent=antecedent,
                )
            )
        return kept, drops


class DocumentCoreferenceValidator:
    """Keep only links to names that are already in the registry."""

    @staticmethod
    def validate(
        output: CorefOutput, unresolved: set[str], registry_ids: set[str]
    ) -> dict[str, str | None]:
        """Return a link for each unresolved mention or None when ambiguous."""
        links = dict.fromkeys(unresolved)
        for decision in output.decisions:
            if (
                decision.local_id in links
                and decision.decision == "LINK"
                and decision.entity_id in registry_ids
            ):
                links[decision.local_id] = decision.entity_id
        return links


class DocumentExtractionValidator:
    """Check extracted entities and facts against one chunk and the registry."""

    @staticmethod
    def validate(
        output: ExtractionOutput,
        chunk: DocumentChunk,
        known_names: list[str],
        chunker: DocumentChunker,
        *,
        excluded: set[str] | None = None,
    ) -> tuple[list[ExtractedEntity], list[DocFact], list[str], list[DocFact]]:
        """Return entities, kept facts, drop reasons and facts awaiting repair."""
        excluded_keys = {NameNormalizer.key(name) for name in (excluded or set())}
        known = {NameNormalizer.key(name) for name in known_names} - excluded_keys
        entities: list[ExtractedEntity] = []
        for entity in output.entities:
            key = NameNormalizer.key(entity.name)
            if key in excluded_keys:
                continue
            if not key or not chunker.locate_quote(chunk.text, entity.quote):
                continue
            if key in {NameNormalizer.key(item.name) for item in entities}:
                continue
            entities.append(entity)
        known.update(NameNormalizer.key(entity.name) for entity in entities)
        facts: list[DocFact] = []
        deferred: list[DocFact] = []
        drops: list[str] = []
        for index, item in enumerate(output.facts, start=1):
            located = chunker.locate_quote(chunk.text, item.quote)
            subject_key = NameNormalizer.key(item.subject)
            object_key = NameNormalizer.key(item.object_entity or "")
            predicate = re.sub(r"[^A-Z0-9]+", "_", item.predicate.strip().upper())
            predicate = predicate.strip("_")[:50]
            if (
                located is None
                or not item.fact.strip()
                or not _PREDICATE.fullmatch(predicate)
                or not subject_key
                or not object_key
            ):
                drops.append(f"chunk {chunk.index}: malformed fact {index}")
                continue
            if subject_key not in known or object_key not in known:
                deferred.append(
                    DocFact(
                        fact_id=f"f{chunk.index}-{index}",
                        subject=NameNormalizer.collapse(item.subject),
                        predicate=predicate,
                        object_text=NameNormalizer.collapse(item.object_entity or ""),
                        text=item.fact,
                        quote=item.quote,
                        start=chunk.start + located[0],
                        end=chunk.start + located[1],
                        chunk_index=chunk.index,
                        valid_at=item.valid_at,
                        retracted=item.retracted,
                    )
                )
                continue
            facts.append(
                DocFact(
                    fact_id=f"f{chunk.index}-{index}",
                    subject=NameNormalizer.collapse(item.subject),
                    predicate=predicate,
                    object_text=NameNormalizer.collapse(item.object_entity or ""),
                    text=item.fact,
                    quote=item.quote,
                    start=chunk.start + located[0],
                    end=chunk.start + located[1],
                    chunk_index=chunk.index,
                    valid_at=item.valid_at,
                    retracted=item.retracted,
                )
            )
        return entities, facts, drops, deferred


class DocumentSummaryValidator:
    """Bound the rolling summary to its character budget."""

    @staticmethod
    def validate(output: SummaryOutput, limit: int) -> tuple[str, list[str]]:
        """Return a non-empty summary within the limit and its open threads."""
        if not output.summary.strip() or len(output.summary) > limit:
            raise ValueError("summary must be non-empty and within the limit")
        return output.summary, list(output.open_threads)


class DocumentTableDetector:
    """Recognize tables that arrive as aligned text lines."""

    @staticmethod
    def looks_like_table(text: str) -> bool:
        """Report whether at least two lines are pipe or tab separated."""
        rows = [
            line
            for line in text.splitlines()
            if line.count("|") >= 2 or line.count("\t") >= 1
        ]
        return len(rows) >= 2


class DocumentTableValidator:
    """Check numeric table observations against their chunk."""

    @staticmethod
    def validate(
        output: TableOutput, chunk: DocumentChunk, chunker: DocumentChunker
    ) -> tuple[list[DocObservation], list[str]]:
        """Return observations whose quotes appear in the chunk and drop reasons."""
        kept: list[DocObservation] = []
        drops: list[str] = []
        for item in output.observations:
            if (
                not item.subject.strip()
                or not item.metric.strip()
                or isinstance(item.value, bool)
                or chunker.locate_quote(chunk.text, item.quote) is None
            ):
                drops.append(f"chunk {chunk.index}: malformed observation")
                continue
            try:
                date.fromisoformat(item.period_start[:10])
            except ValueError:
                drops.append(f"chunk {chunk.index}: invalid observation period")
                continue
            kept.append(
                DocObservation(
                    subject=NameNormalizer.collapse(item.subject),
                    metric=NameNormalizer.collapse(item.metric).replace(" ", "_"),
                    unit=item.unit,
                    period_start=item.period_start[:10],
                    period_end=(item.period_end[:10] if item.period_end else None),
                    value=float(item.value),
                    quote=item.quote,
                    chunk_index=chunk.index,
                )
            )
        return kept, drops


class DocumentReconcileValidator:
    """Keep reconciliation pairs that name known facts and a known relation."""

    @staticmethod
    def validate(output: ReconcileOutput, fact_ids: set[str]) -> list[PairItem]:
        """Return unique pairs with valid ids and relations."""
        pairs: list[PairItem] = []
        used: set[tuple[str, str]] = set()
        for item in output.pairs:
            if (
                item.earlier not in fact_ids
                or item.later not in fact_ids
                or item.earlier == item.later
                or item.relation not in _RELATIONS
                or (item.earlier, item.later) in used
            ):
                continue
            used.add((item.earlier, item.later))
            pairs.append(item)
        return pairs
