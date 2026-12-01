"""Resolve mentions, extract facts and update the rolling chunk summary."""

from __future__ import annotations

import json
from uuid import uuid4

from ontogr_mem.ingestion.document_chunks import DocumentChunk, DocumentChunker
from ontogr_mem.ingestion.document_validators import (
    ChunkMention,
    CorefOutput,
    DocObservation,
    DocumentCoreferenceValidator,
    DocumentExtractionValidator,
    DocumentMentionValidator,
    DocumentSummaryValidator,
    DocumentTableDetector,
    DocumentTableValidator,
    ExtractionOutput,
    MentionsOutput,
    SummaryOutput,
    TableOutput,
)
from ontogr_mem.ingestion.documents.models import (
    ChunkAnalysis,
    DocumentAnalysis,
    DocumentAnalysisContext,
)
from ontogr_mem.ingestion.documents.prompts import DocumentPromptRunner
from ontogr_mem.ingestion.documents.registry import (
    DocumentNameCanonicalizer,
    DocumentRegistry,
)
from ontogr_mem.ingestion.extraction import (
    AnalysisClaim,
    AnalysisEntity,
    AnalysisPayload,
)
from ontogr_mem.models.common import NameNormalizer, UUIDFactory
from ontogr_mem.models.records import EntityRecord


SUMMARY_CHARACTERS = 600


class DocumentExtractionRunner:
    """Run the extraction prompt with the names known at one point in a document."""

    def __init__(self, runner: DocumentPromptRunner) -> None:
        """Use the document prompt runner for every extraction."""
        self._runner = runner

    async def run(
        self,
        *,
        context: DocumentAnalysisContext,
        chunk: DocumentChunk,
        links: dict[str, str | None],
        summary: str,
    ) -> ExtractionOutput:
        """Extract entities and facts from one chunk with the shared registry."""
        profile = context.profile
        registry = context.registry
        link_lines = [f"{name} -> {target}" for name, target in links.items() if target]
        return await self._runner.run(
            "extract",
            ExtractionOutput,
            title=profile.title or "untitled",
            doc_type=profile.doc_type or "other",
            document_date=(
                profile.document_date.isoformat()
                if profile.document_date
                else "unknown"
            ),
            profile=profile.summary or "(none)",
            defined_terms=json.dumps(profile.defined_terms, ensure_ascii=False)
            or "(none)",
            voice=profile.voice or "(none)",
            hint_down=profile.hint_down or "(none)",
            previous_summary=summary,
            known_entities="\n".join(registry.names()) or "(none)",
            links="\n".join(link_lines) or "(none)",
            chunk_index=str(chunk.index),
            chunk_count=str(len(context.chunks)),
            chunk_text=chunk.text,
            entity_types=", ".join(item.name for item in context.ontology.entity_types)
            or "Person, Organization, Place, Other",
            predicates=", ".join(item.name for item in context.ontology.edge_types)
            or "(none)",
        )


class DocumentChunkProcessor:
    """Analyze each chunk in order, carrying names and a summary forward."""

    def __init__(
        self, runner: DocumentPromptRunner, extractions: DocumentExtractionRunner
    ) -> None:
        """Bind chunk analysis to the prompt and extraction steps."""
        self._runner = runner
        self._extractions = extractions
        self._chunker = DocumentChunker()

    async def process(self, context: DocumentAnalysisContext) -> None:
        """Fill the analysis with one result for every chunk."""
        analysis = context.analysis
        user_keys = self._user_names(context.user_entity)
        for chunk in context.chunks:
            episode_uuid = UUIDFactory.deterministic(
                context.key.tenant,
                context.key.graph_uuid,
                context.document.uuid,
                f"chunk:{chunk.index}",
            )
            mentions_output = await self._runner.run(
                "mentions",
                MentionsOutput,
                document_date=(
                    context.profile.document_date.isoformat()
                    if context.profile.document_date
                    else "unknown"
                ),
                doc_type=context.profile.doc_type or "other",
                chunk_index=str(chunk.index),
                chunk_count=str(len(context.chunks)),
                chunk_text=chunk.text,
            )
            mentions, drops = DocumentMentionValidator.validate(
                mentions_output, chunk, self._chunker
            )
            analysis.record_drops(drops)
            links, known_mentions, unresolved_mentions = await self._resolve_mentions(
                mentions, context.registry, chunk
            )
            extraction = await self._extractions.run(
                context=context,
                chunk=chunk,
                links=links,
                summary=context.summary,
            )
            extracted_entities, facts, drops, forward = (
                DocumentExtractionValidator.validate(
                    extraction,
                    chunk,
                    context.registry.names(),
                    self._chunker,
                    excluded=unresolved_mentions,
                )
            )
            analysis.record_drops(drops)
            entity_list: list[AnalysisEntity] = []
            for entity in extracted_entities:
                entry = context.registry.add(
                    entity.name,
                    entity.type,
                    entity.quote,
                    chunk.index,
                    resolved_uuid=(
                        context.user_entity.uuid
                        if context.user_entity is not None
                        and NameNormalizer.key(entity.name) in user_keys
                        else None
                    ),
                )
                if entry.resolved_uuid is None and entry.planned_uuid is None:
                    entry.planned_uuid = str(uuid4())
                context.canonicalizer.remember(entry.name)
                entity_list.append(
                    AnalysisEntity(
                        name=entry.name,
                        type=entry.entity_type,
                        quote=entity.quote,
                        is_user=entry.is_user,
                        resolved_uuid=entry.resolved_uuid,
                        planned_uuid=entry.planned_uuid,
                    )
                )
            claim_list: list[AnalysisClaim] = []
            for fact in facts:
                for name in (fact.subject, fact.object_text):
                    if context.canonicalizer.knows(name):
                        continue
                    entry = context.registry.add(
                        name, "Entity", fact.quote, chunk.index
                    )
                    entry.planned_uuid = str(uuid4())
                    context.canonicalizer.remember(entry.name)
                    entity_list.append(
                        AnalysisEntity(
                            name=entry.name,
                            type="Entity",
                            quote=fact.quote,
                            resolved_uuid=entry.resolved_uuid,
                            planned_uuid=entry.planned_uuid,
                        )
                    )
                claim = context.claims.build(fact)
                claim_list.append(claim)
                context.all_facts[fact.fact_id] = fact
                context.claim_by_fact[fact.fact_id] = claim
            context.deferred.extend(forward)
            if DocumentTableDetector.looks_like_table(chunk.text):
                table_output = await self._runner.run(
                    "table",
                    TableOutput,
                    table_text=chunk.text,
                    document_date=(
                        context.profile.document_date.isoformat()
                        if context.profile.document_date
                        else "unknown"
                    ),
                )
                observations, drops = DocumentTableValidator.validate(
                    table_output, chunk, self._chunker
                )
                analysis.record_drops(drops)
                for observation in observations:
                    self._store_observation(
                        observation, context.registry, analysis, context.canonicalizer
                    )
            summary_output = await self._runner.run(
                "summary",
                SummaryOutput,
                summary=context.summary,
                open_threads="\n".join(context.open_threads) or "(none)",
                chunk_index=str(chunk.index),
                chunk_count=str(len(context.chunks)),
                chunk_text=chunk.text,
                summary_chars=str(SUMMARY_CHARACTERS),
            )
            context.summary, context.open_threads = DocumentSummaryValidator.validate(
                summary_output, SUMMARY_CHARACTERS
            )
            context.chunk_analyses.append(
                ChunkAnalysis(
                    episode_uuid=episode_uuid,
                    text=chunk.text,
                    analysis=AnalysisPayload(
                        entities=entity_list,
                        claims=claim_list,
                        counts=dict(analysis.counts),
                        analysis_started_at=context.started_at,
                        ontology=context.ontology,
                    ),
                    mention_names=known_mentions,
                )
            )

    @staticmethod
    def _user_names(user_entity: EntityRecord | None) -> list[str]:
        """Return the names that resolve to the graph's user entity."""
        return [user_entity.name] if user_entity is not None else []

    async def _resolve_mentions(
        self,
        mentions: list[ChunkMention],
        registry: DocumentRegistry,
        chunk: DocumentChunk,
    ) -> tuple[dict[str, str | None], list[str], set[str]]:
        """Link mentions inside a chunk and, when needed, to the registry."""
        by_id = {mention.local_id: mention for mention in mentions}
        links: dict[str, str | None] = {}
        names: list[str] = []
        unresolved_names: set[str] = set()
        unresolved = {
            mention.local_id
            for mention in mentions
            if mention.antecedent is None and mention.kind in {"pronoun", "description"}
        }
        coref: dict[str, str | None] = dict.fromkeys(unresolved)
        if unresolved and registry.ids():
            lines = "\n".join(
                f"{local_id}: '{by_id[local_id].text}' ({by_id[local_id].kind}), "
                f"quote: '{by_id[local_id].quote}'"
                for local_id in sorted(unresolved)
            )
            output = await self._runner.run(
                "coref",
                CorefOutput,
                registry=registry.describe(),
                mentions=lines,
                chunk_text=chunk.text,
            )
            coref = DocumentCoreferenceValidator.validate(
                output, unresolved, registry.ids()
            )
        for mention in mentions:
            names.append(mention.text)
            if mention.antecedent is not None and mention.antecedent in by_id:
                links[mention.local_id] = by_id[mention.antecedent].text
                continue
            entry = registry.by_local_id(coref.get(mention.local_id) or "")
            links[mention.local_id] = entry.name if entry is not None else None
            if mention.local_id in unresolved and links[mention.local_id] is None:
                unresolved_names.add(mention.text)
        return links, names, unresolved_names

    @staticmethod
    def _store_observation(
        observation: DocObservation,
        registry: DocumentRegistry,
        analysis: DocumentAnalysis,
        canonicalizer: DocumentNameCanonicalizer,
    ) -> None:
        """Store a table cell as an attribute of its subject entity."""
        entry = registry.lookup(canonicalizer.canonical(observation.subject))
        if entry is None:
            return
        uuid = entry.resolved_uuid or entry.planned_uuid
        if uuid is None:
            return
        key = f"{observation.metric}:{observation.period_start}"
        attributes = analysis.table_attributes.setdefault(uuid, {})
        attributes[key] = {
            "value": observation.value,
            "unit": observation.unit,
            "quote": observation.quote,
        }
