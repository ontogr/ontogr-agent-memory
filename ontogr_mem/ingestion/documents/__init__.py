"""Whole-document submission, analysis, commit and task processing."""

from ontogr_mem.ingestion.documents.analyzer import DocumentAnalyzer
from ontogr_mem.ingestion.documents.chunks import (
    SUMMARY_CHARACTERS,
    DocumentChunkProcessor,
    DocumentExtractionRunner,
)
from ontogr_mem.ingestion.documents.claims import DocumentClaimFactory
from ontogr_mem.ingestion.documents.commit import DocumentCommit
from ontogr_mem.ingestion.documents.models import (
    ChunkAnalysis,
    DocumentAnalysis,
    DocumentAnalysisContext,
)
from ontogr_mem.ingestion.documents.processor import DocumentIngestionProcessor
from ontogr_mem.ingestion.documents.profiling import (
    CHUNK_CHARACTERS,
    DocumentProfiler,
)
from ontogr_mem.ingestion.documents.prompts import DocumentPromptRunner
from ontogr_mem.ingestion.documents.reconcile import DocumentReconciler
from ontogr_mem.ingestion.documents.registry import (
    DocumentNameCanonicalizer,
    DocumentRegistry,
    RegistryEntry,
)
from ontogr_mem.ingestion.documents.repair import DocumentForwardReferenceResolver
from ontogr_mem.ingestion.documents.submission import (
    DOCUMENT_TASK_TYPE,
    MAX_DOCUMENT_CHARACTERS,
    DocumentIngestionService,
    DocumentSubmission,
    DocumentText,
)


__all__ = [
    "CHUNK_CHARACTERS",
    "DOCUMENT_TASK_TYPE",
    "MAX_DOCUMENT_CHARACTERS",
    "SUMMARY_CHARACTERS",
    "ChunkAnalysis",
    "DocumentAnalysis",
    "DocumentAnalysisContext",
    "DocumentAnalyzer",
    "DocumentClaimFactory",
    "DocumentChunkProcessor",
    "DocumentCommit",
    "DocumentExtractionRunner",
    "DocumentForwardReferenceResolver",
    "DocumentIngestionProcessor",
    "DocumentIngestionService",
    "DocumentNameCanonicalizer",
    "DocumentProfiler",
    "DocumentPromptRunner",
    "DocumentReconciler",
    "DocumentRegistry",
    "DocumentSubmission",
    "DocumentText",
    "RegistryEntry",
]
