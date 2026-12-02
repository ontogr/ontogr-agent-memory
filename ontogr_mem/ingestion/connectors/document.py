"""Document connector: one document, one document write."""

import hashlib
from dataclasses import dataclass
from datetime import datetime

from ontogr_mem.ingestion.connectors.base import DocumentSubmission


def doc_id(uri: str) -> str:
    """Return the document id: the first 32 hex characters of the uri's SHA-256."""
    return hashlib.sha256(uri.encode()).hexdigest()[:32]


@dataclass(frozen=True, slots=True)
class DocumentInput:
    """An extracted document as one full text.

    Loading happens before this connector; it only maps the text.
    """

    uri: str
    text: str
    mtime: datetime
    title: str | None = None


class DocumentConnector:
    """Maps a document to one document write.

    Every version of a document shares its document id, which hashes the uri.
    The modification time is the reference time and part of the idempotency
    key, so a changed file creates a new version.
    """

    def build(self, item: DocumentInput) -> DocumentSubmission:
        """Return the arguments for one document version."""
        document_id = doc_id(item.uri)
        return {
            "data": item.text,
            "document_id": document_id,
            "title": item.title,
            "reference_time": item.mtime,
            "source_id": f"document:{document_id}",
            "idempotency_key": f"document:{document_id}:{item.mtime.isoformat()}",
        }
