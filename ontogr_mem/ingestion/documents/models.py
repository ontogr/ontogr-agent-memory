"""Analysis records and the state shared by document analysis stages."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ontogr_mem.ingestion.document_chunks import DocumentChunk
from ontogr_mem.ingestion.document_validators import DocFact
from ontogr_mem.ingestion.documents.claims import DocumentClaimFactory
from ontogr_mem.ingestion.documents.registry import (
    DocumentNameCanonicalizer,
    DocumentRegistry,
)
from ontogr_mem.ingestion.extraction import AnalysisClaim, AnalysisPayload
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.documents import DocumentProfile
from ontogr_mem.models.ontology import Ontology
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.models.records import DocumentRecord, EntityRecord


class ChunkAnalysis(BaseModel):
    """Analysis output of one chunk, ready for the commit stage."""

    episode_uuid: str
    text: str
    analysis: AnalysisPayload
    mention_names: list[str] = Field(default_factory=list)


class DocumentAnalysis(BaseModel):
    """Everything the commit stage needs to write one document."""

    profile: DocumentProfile
    chunks: list[ChunkAnalysis] = Field(default_factory=list)
    registry: list[dict[str, Any]] = Field(default_factory=list)
    table_attributes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    dropped: list[str] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_id: str | None = None
    source_class: SourceClass | None = None
    reference_time: datetime | None = None
    analysis_started_at: datetime | None = None
    ontology: Ontology | None = None

    def record_drops(self, drops: list[str]) -> None:
        """Append drop reasons and count them by their reason suffix."""
        for drop in drops:
            self.dropped.append(drop)
            key = f"dropped_{drop.split(':')[-1].strip().split()[0]}"
            self.counts[key] = self.counts.get(key, 0) + 1


class DocumentAnalysisContext(BaseModel):
    """Inputs and mutable results passed between the analysis stages."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    key: GraphKey
    document: DocumentRecord
    data: str
    document_id: str
    reference_time: datetime
    source_id: str
    source_class: SourceClass | None
    started_at: datetime
    profile: DocumentProfile
    chunks: list[DocumentChunk]
    registry: DocumentRegistry
    canonicalizer: DocumentNameCanonicalizer
    claims: DocumentClaimFactory
    analysis: DocumentAnalysis
    user_entity: EntityRecord | None
    ontology: Ontology
    summary: str
    open_threads: list[str]
    all_facts: dict[str, DocFact]
    claim_by_fact: dict[str, AnalysisClaim]
    chunk_analyses: list[ChunkAnalysis]
    deferred: list[DocFact]
