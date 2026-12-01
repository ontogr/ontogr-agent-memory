"""Port for storing document rows and their versions."""

from typing import Any, Protocol

from ontogr_mem.models.records import DocumentRecord


class DocumentStore(Protocol):
    """Read and change document rows in one transaction."""

    def insert_document(self, document: DocumentRecord) -> DocumentRecord:
        """Insert a document row and return the stored record."""

    def get_document(self, tenant: str, uuid: str) -> DocumentRecord | None:
        """Return one document row by UUID within the tenant."""

    def find_document_versions(
        self, tenant: str, graph_uuid: str, document_id: str
    ) -> list[DocumentRecord]:
        """Return all versions of a document id in ascending version order."""

    def update_document(
        self,
        tenant: str,
        uuid: str,
        *,
        profile: dict[str, Any],
        registry: dict[str, Any],
    ) -> DocumentRecord:
        """Write the profile and registry produced by analysis."""

    def update_document_text(
        self,
        tenant: str,
        uuid: str,
        *,
        document_id: str,
        title: str | None,
        profile: dict[str, Any],
        registry: dict[str, Any],
    ) -> DocumentRecord:
        """Rewrite a stored document's identifier, title, profile and registry."""

    def delete_documents(self, graph_uuid: str, uuids: list[str] | None = None) -> None:
        """Remove document rows of a graph, or the listed rows within it."""
