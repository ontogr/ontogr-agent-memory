"""Store document rows and their versions on one transaction."""

from collections.abc import Mapping
from typing import Any, ClassVar

from ontogr_mem.models.records import DocumentRecord
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository


class DocumentRepository(Repository):
    """Read and write document rows in the memory store."""

    _COLUMNS: ClassVar[tuple[str, ...]] = (
        "uuid",
        "tenant",
        "graph_uuid",
        "document_id",
        "version",
        "supersedes_uuid",
        "title",
        "profile",
        "registry",
        "content_hash",
        "created_at",
    )

    def insert_document(self, document: DocumentRecord) -> DocumentRecord:
        """Store a document row and return the supplied record."""
        values = {
            "uuid": document.uuid,
            "tenant": document.tenant,
            "graph_uuid": document.graph_uuid,
            "document_id": document.document_id,
            "version": document.version,
            "supersedes_uuid": document.supersedes_uuid,
            "title": document.title,
            "profile": JsonCodec.dump(document.profile),
            "registry": JsonCodec.dump(document.registry),
            "content_hash": document.content_hash,
            "created_at": TimestampCodec.encode(document.created_at),
        }
        self._insert("documents", self._COLUMNS, values, conflict_columns=("uuid",))
        return document

    def get_document(self, tenant: str, uuid: str) -> DocumentRecord | None:
        """Return a tenant's document row by UUID, or None when absent."""
        return self._one(
            self._document,
            "SELECT * FROM documents WHERE tenant = ? AND uuid = ?",
            tenant,
            uuid,
        )

    def find_document_versions(
        self, tenant: str, graph_uuid: str, document_id: str
    ) -> list[DocumentRecord]:
        """Return the versions of one document id, oldest version first."""
        rows = self._connection.execute(
            """
            SELECT * FROM documents
            WHERE tenant = ? AND graph_uuid = ? AND document_id = ?
            ORDER BY version ASC, uuid
            """,
            (tenant, graph_uuid, document_id),
        ).fetchall()
        return [self._document(row) for row in rows]

    def update_document(
        self,
        tenant: str,
        uuid: str,
        *,
        profile: dict[str, Any],
        registry: dict[str, Any],
    ) -> DocumentRecord:
        """Write the analysis results of a document row."""
        self._connection.execute(
            "UPDATE documents SET profile = ?, registry = ? "
            "WHERE tenant = ? AND uuid = ?",
            (JsonCodec.dump(profile), JsonCodec.dump(registry), tenant, uuid),
        )
        document = self.get_document(tenant, uuid)
        if document is None:
            raise ValueError(f"Document {uuid} is missing after update")
        return document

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
        """Rewrite the text columns of a stored document row."""
        self._connection.execute(
            "UPDATE documents SET document_id = ?, title = ?, profile = ?, "
            "registry = ? WHERE tenant = ? AND uuid = ?",
            (
                document_id,
                title,
                JsonCodec.dump(profile),
                JsonCodec.dump(registry),
                tenant,
                uuid,
            ),
        )
        document = self.get_document(tenant, uuid)
        if document is None:
            raise ValueError(f"Document {uuid} is missing after rewrite")
        return document

    def delete_documents(self, graph_uuid: str, uuids: list[str] | None = None) -> None:
        """Delete document rows of a graph, optionally restricted to given UUIDs."""
        if uuids is None:
            self._connection.execute(
                "DELETE FROM documents WHERE graph_uuid = ?", (graph_uuid,)
            )
            return
        if uuids:
            marks = ",".join(self._dialect.placeholder for _ in uuids)
            self._connection.execute(
                f"DELETE FROM documents WHERE graph_uuid = ? AND uuid IN ({marks})",
                (graph_uuid, *uuids),
            )

    def _document(self, values: Mapping[str, Any]) -> DocumentRecord:
        return self._record(
            DocumentRecord,
            values,
            json_fields=("profile", "registry"),
            time_fields=("created_at",),
        )
