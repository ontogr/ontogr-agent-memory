"""Validate and queue whole-document submissions."""

from __future__ import annotations

import hashlib
import unicodedata
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_ai.models import Model

from ontogr_mem.errors import ConfigurationError, InvalidRequestError
from ontogr_mem.inference.ports import Embedder
from ontogr_mem.ingestion.submission import WriteRequest
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models._validation import FieldValidator, MetadataValue
from ontogr_mem.models.common import GraphKey, UUIDFactory
from ontogr_mem.models.documents import AddDocumentResult
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.models.records import DocumentRecord


DOCUMENT_TASK_TYPE = "graph.document.add"
MAX_DOCUMENT_CHARACTERS = 1_000_000


class DocumentSubmission(BaseModel):
    """Validated arguments of one document submission."""

    model_config = ConfigDict(extra="forbid")

    data: str = Field(max_length=MAX_DOCUMENT_CHARACTERS)
    document_id: str = Field(min_length=1, max_length=100)
    title: str | None = Field(default=None, max_length=500)
    reference_time: datetime | None = None
    metadata: dict[str, MetadataValue] | None = None
    source_id: str | None = Field(default=None, max_length=500)
    source_class: SourceClass | None = None

    @field_validator("document_id")
    @classmethod
    def _document_id(cls, value: str) -> str:
        """Reject blank ids, reserved characters and control characters."""
        if (
            not value.strip()
            or any(char in value for char in "/?#")
            or any(ord(char) < 32 or ord(char) == 127 for char in value)
        ):
            raise ValueError("document_id contains invalid characters")
        return value

    @field_validator("reference_time")
    @classmethod
    def _reference_time(cls, value: datetime | None) -> datetime | None:
        """Require an explicit time zone on a reference time."""
        if value is not None and value.tzinfo is None:
            raise ValueError("reference_time must be timezone-aware")
        return value

    @field_validator("metadata")
    @classmethod
    def _metadata(
        cls, value: dict[str, MetadataValue] | None
    ) -> dict[str, MetadataValue] | None:
        """Reject metadata keys or values outside the accepted shapes."""
        checked = FieldValidator.check_metadata(value)
        if checked is not None and len(checked) > 10:
            raise ValueError("metadata has too many keys")
        return checked


class DocumentText:
    """Normalize document text and hash it for version comparison."""

    @staticmethod
    def normalize(text: str) -> str:
        """Fold compatibility characters, line endings and trailing spaces."""
        normalized = unicodedata.normalize("NFKC", text)
        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        lines = [line.rstrip() for line in normalized.split("\n")]
        return "\n".join(lines).strip()

    @classmethod
    def content_hash(cls, text: str) -> str:
        """Return the SHA-256 of the normalized full text."""
        return hashlib.sha256(cls.normalize(text).encode("utf-8")).hexdigest()


class DocumentIngestionService:
    """Store documents and queue the tasks that ingest them."""

    METHOD = DOCUMENT_TASK_TYPE

    def __init__(
        self, memory_store: MemoryStore, *, llm: Model | None, embedder: Embedder | None
    ) -> None:
        """Queue documents for the configured models."""
        self._memory_store = memory_store
        self._llm = llm
        self._embedder = embedder

    async def submit(
        self,
        key: GraphKey,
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
        """Store a document row and one pending task without calling a model.

        Args:
            key: Tenant and graph that receive the document.
            data: Full document text, at most one million characters.
            document_id: Caller identifier shared by every version.
            title: Human-readable title stored on the document row.
            reference_time: Time that relative dates in the text refer to. Defaults
                to the submission time when the caller omits it.
            metadata: Caller metadata copied to each chunk episode.
            source_id: Caller supplied source identity.
            source_class: Caller supplied authority class.
            idempotency_key: Tenant-scoped key that collapses repeated requests.

        Returns:
            The stored document version and the task that will ingest it.

        Raises:
            ConfigurationError: A language model or embedder is not configured.
            InvalidRequestError: An argument fails validation.
            IdempotencyConflictError: The key belongs to a different request.
        """
        try:
            submission = DocumentSubmission.model_validate(
                {
                    "data": data,
                    "document_id": document_id,
                    "title": title,
                    "reference_time": reference_time,
                    "metadata": metadata,
                    "source_id": source_id,
                    "source_class": source_class,
                }
            )
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error
        if self._llm is None or self._embedder is None:
            raise ConfigurationError(
                "Adding a document requires a language model and an embedder."
            )
        request = WriteRequest(
            key.tenant,
            self.METHOD,
            {"graph_uuid": key.graph_uuid, **submission.model_dump(mode="json")},
            idempotency_key=idempotency_key,
        )
        document_uuid = UUIDFactory.deterministic(
            key.tenant, key.graph_uuid, request.unit_id
        )
        submitted_at = datetime.now(UTC)
        payload = {
            "document_uuid": document_uuid,
            **submission.model_dump(mode="json"),
            "reference_time": (submission.reference_time or submitted_at).isoformat(),
        }

        def work(transaction: MemoryStoreTransaction) -> AddDocumentResult:
            task = request.find_existing(transaction)
            if task is None:
                versions = transaction.find_document_versions(
                    key.tenant, key.graph_uuid, submission.document_id
                )
                version = versions[-1].version + 1 if versions else 1
                supersedes_uuid = versions[-1].uuid if versions else None
                now = datetime.now(UTC)
                task = request.insert_task(
                    transaction,
                    key.graph_uuid,
                    payload,
                    task_type=DOCUMENT_TASK_TYPE,
                )
                transaction.insert_document(
                    DocumentRecord(
                        uuid=document_uuid,
                        tenant=key.tenant,
                        graph_uuid=key.graph_uuid,
                        document_id=submission.document_id,
                        version=version,
                        title=submission.title,
                        supersedes_uuid=supersedes_uuid,
                        content_hash=DocumentText.content_hash(submission.data),
                        created_at=now,
                    )
                )
            document = transaction.get_document(key.tenant, document_uuid)
            if document is None:
                raise InvalidRequestError(
                    "The reserved document is missing.", "idempotency_key"
                )
            return AddDocumentResult(
                document_uuid=document.uuid,
                version=document.version,
                task=task,
            )

        return await self._memory_store.write(work)
