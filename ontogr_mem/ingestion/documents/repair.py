"""Re-extract chunks whose facts referenced names introduced later."""

from __future__ import annotations

from ontogr_mem.ingestion.document_chunks import DocumentChunker
from ontogr_mem.ingestion.document_validators import (
    DocumentExtractionValidator,
    ExtractionOutput,
)
from ontogr_mem.ingestion.documents.chunks import DocumentExtractionRunner
from ontogr_mem.ingestion.documents.models import DocumentAnalysisContext
from ontogr_mem.ingestion.documents.prompts import DocumentPromptRunner


class DocumentForwardReferenceResolver:
    """Keep forward references once every name in the document is known."""

    def __init__(
        self, runner: DocumentPromptRunner, extractions: DocumentExtractionRunner
    ) -> None:
        """Bind repair to the extraction step and document chunker."""
        self._runner = runner
        self._extractions = extractions
        self._chunker = DocumentChunker()

    async def repair(self, context: DocumentAnalysisContext) -> None:
        """Re-extract deferred chunks and drop references still unresolved."""
        analysis = context.analysis
        repair_indices = {fact.chunk_index for fact in context.deferred}
        for index in sorted(repair_indices):
            chunk = context.chunks[index]
            output: ExtractionOutput = await self._extractions.run(
                context=context,
                chunk=chunk,
                links={},
                summary="(none yet)",
            )
            entities, facts, drops, _forward = DocumentExtractionValidator.validate(
                output, chunk, context.registry.names(), self._chunker
            )
            analysis.record_drops(drops)
            have = {
                (fact.subject, fact.predicate, fact.object_text, fact.quote)
                for fact in context.all_facts.values()
            }
            target = context.chunk_analyses[index]
            for fact in facts:
                signature = (fact.subject, fact.predicate, fact.object_text, fact.quote)
                if signature in have:
                    continue
                context.all_facts[fact.fact_id] = fact
                claim = context.claims.build(fact)
                target.analysis.claims.append(claim)
                context.claim_by_fact[fact.fact_id] = claim
                have.add(signature)
        for fact in context.deferred:
            if (
                context.registry.lookup(fact.subject) is None
                or context.registry.lookup(fact.object_text) is None
            ):
                missing = (
                    fact.subject
                    if context.registry.lookup(fact.subject) is None
                    else fact.object_text
                )
                analysis.dropped.append(
                    f"chunk {fact.chunk_index}: unresolved reference {missing!r}"
                )
                analysis.counts["dropped_unresolved_reference"] = (
                    analysis.counts.get("dropped_unresolved_reference", 0) + 1
                )
                continue
            if fact.fact_id in context.all_facts:
                continue
            chunk_analysis = context.chunk_analyses[fact.chunk_index]
            context.all_facts[fact.fact_id] = fact
            claim = context.claims.build(fact)
            chunk_analysis.analysis.claims.append(claim)
            context.claim_by_fact[fact.fact_id] = claim
