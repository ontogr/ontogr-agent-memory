"""Write all chunk episodes and document records in one transaction."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime

from ontogr_mem.ingestion.documents.models import DocumentAnalysis
from ontogr_mem.ingestion.input_errors import InputDeletedError
from ontogr_mem.ingestion.pipeline import EpisodeCommit
from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.records import DocumentRecord, EpisodeRecord
from ontogr_mem.models.tasks import TaskResult
from ontogr_mem.projection.records import OutboxBatch


class DocumentCommit:
    """Write all chunk episodes, claims and document results in one transaction."""

    def __init__(
        self,
        key: GraphKey,
        document: DocumentRecord,
        analysis: DocumentAnalysis,
        task_uuid: str,
    ) -> None:
        """Bind the commit to one document, its analysis and its task."""
        self._key = key
        self._document = document
        self._analysis = analysis
        self._task_uuid = task_uuid

    def apply(self, transaction: MemoryStoreTransaction, now: datetime) -> TaskResult:
        """Change the memory store in the caller's transaction.

        Raises:
            InputDeletedError: The document or its graph was removed before commit.
        """
        if transaction.graph_is_deleting(self._key.tenant, self._key.graph_uuid):
            raise InputDeletedError("graph_deleted")
        if transaction.get_document(self._key.tenant, self._document.uuid) is None:
            raise InputDeletedError("episode_deleted")
        batch = OutboxBatch(transaction, self._key.graph_uuid)
        episode_uuids: list[str] = []
        node_uuids: list[str] = []
        claim_uuids: list[str] = []
        edge_uuids: list[str] = []
        counts: dict[str, int] = dict(self._analysis.counts)
        for chunk in self._analysis.chunks:
            episode = EpisodeRecord(
                uuid=chunk.episode_uuid,
                tenant=self._key.tenant,
                graph_uuid=self._key.graph_uuid,
                content=chunk.text,
                source="text",
                document_id=self._document.document_id,
                document_uuid=self._document.uuid,
                reference_time=self._analysis.reference_time or now,
                metadata=dict(self._analysis.metadata),
                source_id=self._analysis.source_id,
                source_class=(
                    self._analysis.source_class.value
                    if self._analysis.source_class is not None
                    else None
                ),
                processed=False,
                created_at=now,
            )
            transaction.insert_episode(self._key.tenant, episode)
            result = EpisodeCommit(
                self._key, episode, chunk.analysis, self._task_uuid
            ).apply(transaction, now)
            if result.episode_uuid is not None:
                episode_uuids.append(result.episode_uuid)
            node_uuids.extend(result.node_uuids or [])
            claim_uuids.extend(result.claim_uuids or [])
            edge_uuids.extend(result.edge_uuids or [])
            if result.counts:
                counts.update(result.counts)
        for entity_uuid, attributes in self._analysis.table_attributes.items():
            found = transaction.get_entities(self._key.graph_uuid, [entity_uuid])
            if not found:
                continue
            record = found[0]
            merged = {**record.attributes, **attributes}
            updated = replace(record, attributes=merged)
            transaction.upsert_entity(self._key.tenant, updated)
            batch.entity(updated)
        batch.append(self._task_uuid)
        transaction.update_document(
            self._key.tenant,
            self._document.uuid,
            profile=self._analysis.profile.model_dump(mode="json"),
            registry={"entries": self._analysis.registry},
        )
        return TaskResult(
            episode_uuid=episode_uuids[0] if episode_uuids else None,
            episode_uuids=episode_uuids,
            node_uuids=list(dict.fromkeys(node_uuids)),
            claim_uuids=claim_uuids,
            edge_uuids=list(dict.fromkeys(edge_uuids)),
            document_uuid=self._document.uuid,
            counts=counts,
        )
