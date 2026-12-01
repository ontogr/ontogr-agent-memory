"""Profile a document and prepare the state its chunk stages share."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from ontogr_mem.ingestion.document_chunks import DocumentChunker
from ontogr_mem.ingestion.document_validators import (
    DocumentProfileValidator,
    ProfileOutput,
)
from ontogr_mem.ingestion.documents.claims import DocumentClaimFactory
from ontogr_mem.ingestion.documents.models import (
    DocumentAnalysis,
    DocumentAnalysisContext,
)
from ontogr_mem.ingestion.documents.prompts import DocumentPromptRunner
from ontogr_mem.ingestion.documents.registry import (
    DocumentNameCanonicalizer,
    DocumentRegistry,
)
from ontogr_mem.ingestion.ontology_config import OntologyResolver
from ontogr_mem.ingestion.user_node import UserNode
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.ontology import Ontology
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.models.records import DocumentRecord, EntityRecord


CHUNK_CHARACTERS = 2_000


class DocumentProfiler:
    """Build the profile, chunks, registry and initial analysis of one document."""

    def __init__(
        self,
        memory_store: MemoryStore,
        runner: DocumentPromptRunner,
        chunker: DocumentChunker,
        ontology: OntologyResolver,
    ) -> None:
        """Bind profiling to one memory store, prompt runner and chunker."""
        self._memory_store = memory_store
        self._runner = runner
        self._chunker = chunker
        self._ontology = ontology

    async def start(
        self,
        key: GraphKey,
        document: DocumentRecord,
        payload: dict[str, Any],
    ) -> DocumentAnalysisContext:
        """Profile the input and collect the graph names known before analysis.

        Args:
            key: Graph that will hold the document records.
            document: Stored document row.
            payload: Task input carrying the full text and caller settings.

        Returns:
            The context passed to each analysis stage. Relative dates in the text
            use the profile date when the document states one, otherwise the
            reference time from the submission.
        """
        started_at = datetime.now(UTC)
        data = payload["data"]
        document_id = payload["document_id"]
        reference_time = datetime.fromisoformat(payload["reference_time"])
        source_class = (
            SourceClass(payload["source_class"])
            if payload.get("source_class")
            else None
        )
        source_id = payload.get("source_id") or f"document:{document_id}"
        profile_output = await self._runner.run(
            "profile", ProfileOutput, opening=data[:1500]
        )
        profile = DocumentProfileValidator.to_profile(profile_output)
        chunks = self._chunker.chunk(
            self._chunker.parse(data), max_characters=CHUNK_CHARACTERS
        )

        def read(
            transaction: MemoryStoreTransaction,
        ) -> tuple[list[EntityRecord], EntityRecord | None, Ontology]:
            user_node = UserNode.load(transaction, key)
            entities: list[EntityRecord] = []
            cursor: str | None = None
            while True:
                page = transaction.list_entities(
                    key.graph_uuid,
                    order_by="created_at",
                    order="asc",
                    page_size=200,
                    cursor=cursor,
                )
                entities.extend(page.items)
                if page.next_cursor is None:
                    break
                cursor = page.next_cursor
            return entities, user_node.entity, self._ontology.resolve(transaction, key)

        entities, user_entity, ontology = await self._memory_store.read(read)
        registry = DocumentRegistry()
        if user_entity is not None:
            registry.add(
                user_entity.name,
                "Entity",
                user_entity.name,
                0,
                resolved_uuid=user_entity.uuid,
                is_user=True,
            )
        for entity in entities:
            if not entity.is_user:
                registry.add(
                    entity.name, "Entity", entity.name, 0, resolved_uuid=entity.uuid
                )
        canonicalizer = DocumentNameCanonicalizer(profile.defined_terms, registry)
        analysis = DocumentAnalysis(
            profile=profile,
            counts={"profile_calls": 1},
            metadata=dict(payload.get("metadata") or {}),
            source_id=payload.get("source_id"),
            source_class=source_class,
            reference_time=reference_time,
            analysis_started_at=started_at,
            ontology=ontology,
        )
        claims = DocumentClaimFactory(
            profile=profile,
            source_id=source_id,
            source_class=source_class,
            reference_time=reference_time,
            canonicalizer=canonicalizer,
        )
        return DocumentAnalysisContext(
            key=key,
            document=document,
            data=data,
            document_id=document_id,
            reference_time=reference_time,
            source_id=source_id,
            source_class=source_class,
            started_at=started_at,
            profile=profile,
            chunks=chunks,
            registry=registry,
            canonicalizer=canonicalizer,
            claims=claims,
            analysis=analysis,
            user_entity=user_entity,
            ontology=ontology,
            summary="(none yet)",
            open_threads=[],
            all_facts={},
            claim_by_fact={},
            chunk_analyses=[],
            deferred=[],
        )
