"""Profile a document and run its analysis stages without changing the memory store."""

from __future__ import annotations

from typing import Any

from pydantic_ai.models import Model

from ontogr_mem.inference.embedders import EmbeddingCache
from ontogr_mem.ingestion.document_chunks import DocumentChunker
from ontogr_mem.ingestion.documents.chunks import (
    DocumentChunkProcessor,
    DocumentExtractionRunner,
)
from ontogr_mem.ingestion.documents.models import ChunkAnalysis, DocumentAnalysis
from ontogr_mem.ingestion.documents.profiling import DocumentProfiler
from ontogr_mem.ingestion.documents.prompts import DocumentPromptRunner
from ontogr_mem.ingestion.documents.reconcile import DocumentReconciler
from ontogr_mem.ingestion.documents.repair import DocumentForwardReferenceResolver
from ontogr_mem.ingestion.ontology_config import OntologyResolver
from ontogr_mem.memory_store.ports import MemoryStore
from ontogr_mem.models.common import GraphKey, NameNormalizer
from ontogr_mem.models.records import DocumentRecord


class DocumentAnalyzer:
    """Profile a document and analyze every chunk with a shared name registry."""

    def __init__(
        self,
        memory_store: MemoryStore,
        model: Model,
        embeddings: EmbeddingCache,
    ) -> None:
        """Bind analysis to one memory store, model and vector cache."""
        runner = DocumentPromptRunner(model)
        chunker = DocumentChunker()
        extractions = DocumentExtractionRunner(runner)
        self._profiler = DocumentProfiler(
            memory_store, runner, chunker, OntologyResolver()
        )
        self._chunks = DocumentChunkProcessor(runner, extractions)
        self._repairer = DocumentForwardReferenceResolver(runner, extractions)
        self._reconciler = DocumentReconciler(runner)
        self._embeddings = embeddings

    async def analyze(
        self, key: GraphKey, document: DocumentRecord, payload: dict[str, Any]
    ) -> DocumentAnalysis:
        """Profile, chunk and analyze a document without changing the memory store.

        Args:
            key: Graph that will hold the document records.
            document: Stored document row.
            payload: Task input carrying the full text and caller settings.

        Returns:
            The analysis the commit stage writes in one transaction.
        """
        context = await self._profiler.start(key, document, payload)
        if not context.chunks:
            context.analysis.registry = context.registry.dump()
            return context.analysis

        await self._chunks.process(context)
        await self._repairer.repair(context)
        await self._reconciler.reconcile(context)
        self._carry_claim_entities(context.chunk_analyses)
        analysis = context.analysis
        analysis.chunks = context.chunk_analyses
        analysis.registry = context.registry.dump()
        texts = [
            context.data,
            *(chunk.text for chunk in context.chunks),
            *(
                claim.fact
                for chunk in context.chunk_analyses
                for claim in chunk.analysis.claims
            ),
        ]
        await self._embeddings.ensure(key, texts)
        return analysis

    def _carry_claim_entities(self, chunks: list[ChunkAnalysis]) -> None:
        """Give each chunk the entities its claims name from other chunks.

        The commit links a claim only to entities of the claim's own chunk.
        """
        known = {
            NameNormalizer.key(entity.name): entity
            for chunk in chunks
            for entity in chunk.analysis.entities
        }
        for chunk in chunks:
            present = {
                NameNormalizer.key(entity.name) for entity in chunk.analysis.entities
            }
            for claim in chunk.analysis.claims:
                for name in (claim.subject, claim.object_name):
                    key = NameNormalizer.key(name)
                    if key in known and key not in present:
                        chunk.analysis.entities.append(known[key].model_copy())
                        present.add(key)
