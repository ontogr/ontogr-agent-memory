"""Document namespace: submit whole documents for chunked ingestion."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic_ai.models import Model

from ontogr_mem.api.graphs import GraphKeyResolver
from ontogr_mem.inference.ports import Embedder
from ontogr_mem.ingestion.documents import DocumentIngestionService
from ontogr_mem.memory_store.ports import MemoryStore
from ontogr_mem.models.common import IdentifierValidator
from ontogr_mem.models.documents import AddDocumentResult
from ontogr_mem.models.policy import SourceClass


class Documents:
    """Submit whole documents to one tenant's memory store."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        keys: GraphKeyResolver,
        llm: Model | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        """Bind the namespace to a memory store, graph resolver and ingest models."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = keys
        self._llm = llm
        self._embedder = embedder

    async def add(
        self,
        graph_uuid: str,
        *,
        data: str,
        document_id: str,
        title: str | None = None,
        reference_time: datetime | None = None,
        metadata: dict[str, Any] | None = None,
        source_id: str | None = None,
        source_class: SourceClass | None = None,
        idempotency_key: str | None = None,
    ) -> AddDocumentResult:
        """Store a document row and its pending ingestion task without a model call.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            data: Full document text, at most one million characters.
            document_id: Caller identifier shared by every version of the document.
            title: Human-readable title stored on the document row.
            reference_time: Time that relative dates in the text refer to.
            metadata: Caller metadata copied to every chunk episode.
            source_id: Caller supplied source identity.
            source_class: Caller supplied authority class.
            idempotency_key: Tenant-scoped key that collapses repeated requests.

        Returns:
            The stored document version and the task that will ingest it.

        Raises:
            ConfigurationError: A language model or embedder is not configured.
            InvalidIdentifierError: The graph identifier is malformed.
            InvalidRequestError: A submission argument fails validation.
            NotFoundError: The graph does not exist in the tenant.
        """
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        service = DocumentIngestionService(
            self._memory_store, llm=self._llm, embedder=self._embedder
        )
        return await service.submit(
            key,
            data=data,
            document_id=document_id,
            title=title,
            reference_time=reference_time,
            metadata=metadata,
            source_id=source_id,
            source_class=source_class,
            idempotency_key=idempotency_key,
        )
