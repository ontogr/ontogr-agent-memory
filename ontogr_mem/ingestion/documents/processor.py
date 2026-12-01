"""Run the analyze, commit, project and enrich stages of a document task."""

from __future__ import annotations

from ontogr_mem.ingestion.documents.analyzer import DocumentAnalyzer
from ontogr_mem.ingestion.documents.commit import DocumentCommit
from ontogr_mem.ingestion.documents.models import DocumentAnalysis
from ontogr_mem.ingestion.documents.submission import DOCUMENT_TASK_TYPE
from ontogr_mem.ingestion.pipeline import EpisodeEnricher
from ontogr_mem.ingestion.session import GraphTaskSession
from ontogr_mem.ingestion.stages import IngestionStages
from ontogr_mem.ingestion.user_summary import UserSummaryService
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.records import ClaimedTask, DocumentRecord
from ontogr_mem.models.tasks import ErrorBody, TaskResult
from ontogr_mem.projection.projector import OutboxProjector


class DocumentIngestionProcessor:
    """Run the analyze, commit, project and enrich stages of a document task."""

    task_type = DOCUMENT_TASK_TYPE

    def __init__(
        self,
        memory_store: MemoryStore,
        projector: OutboxProjector,
        analyzer: DocumentAnalyzer,
        enricher: EpisodeEnricher,
        user_summary: UserSummaryService | None = None,
    ) -> None:
        """Assemble the stages of document ingestion."""
        self._memory_store = memory_store
        self._projector = projector
        self._stages = IngestionStages()
        self._analyzer = analyzer
        self._enricher = enricher
        self._user_summary = user_summary

    async def process(self, claimed: ClaimedTask) -> None:
        """Continue a claimed task from its last completed stage."""
        session = GraphTaskSession(self._memory_store, self._projector, claimed)
        document = await self._load_input(session, claimed)
        if document is None:
            return

        async def analyze() -> DocumentAnalysis | None:
            analysis = await self._analyzer.analyze(
                session.key, document, session.payload
            )
            return analysis if await self._load_input(session, claimed) else None

        async def enrich(result: TaskResult) -> None:
            await self._enrich(session, result)
            if self._user_summary is not None:
                await self._user_summary.refresh(session)

        await self._stages.run(
            session,
            analyze=analyze,
            prepare_commit=lambda payload: (
                DocumentCommit(
                    session.key,
                    document,
                    DocumentAnalysis.model_validate(payload),
                    session.task_uuid,
                ).apply
            ),
            enrich=enrich,
        )

    async def _enrich(self, session: GraphTaskSession, result: TaskResult) -> None:
        """Refresh the summaries of entities mentioned in any chunk."""
        for episode_uuid in result.episode_uuids or []:
            episode = await self._memory_store.read(
                lambda transaction, uuid=episode_uuid: transaction.get_episode(
                    session.key.graph_uuid, uuid
                )
            )
            if episode is not None:
                await self._enricher.enrich(
                    session.key,
                    episode,
                    result.node_uuids or [],
                    session.task_uuid,
                    guard=session,
                )

    async def _load_input(
        self, session: GraphTaskSession, claimed: ClaimedTask
    ) -> DocumentRecord | None:
        """Return the task's document, failing the task if its input is gone."""
        document_uuid = session.payload["document_uuid"]
        document = await self._memory_store.read(
            lambda transaction: transaction.get_document(
                session.key.tenant, document_uuid
            )
        )
        if document is None:
            await self._fail_input(claimed, "episode_deleted")
            return None
        deleting = await self._memory_store.read(
            lambda transaction: transaction.graph_is_deleting(
                session.key.tenant, session.key.graph_uuid
            )
        )
        if deleting:
            await self._fail_input(claimed, "graph_deleted")
            return None
        return document

    async def _fail_input(self, claimed: ClaimedTask, code: str) -> None:
        """Fail a task whose document or graph was removed before it committed."""

        def fail(transaction: MemoryStoreTransaction) -> None:
            transaction.finish_task(
                claimed.task.uuid,
                claimed.owner,
                "failed",
                error=ErrorBody(code=code, message="The document input is gone."),
            )

        await self._memory_store.write(fail)
