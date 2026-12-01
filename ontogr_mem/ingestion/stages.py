"""Resume the stages shared by episode and document ingestion."""

from collections.abc import Awaitable, Callable
from datetime import datetime

from pydantic import BaseModel

from ontogr_mem.ingestion.session import GraphTaskSession
from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.models.tasks import ErrorBody, TaskResult


class IngestionStages:
    """Run the shared task lifecycle around input-specific operations."""

    async def run(
        self,
        session: GraphTaskSession,
        *,
        analyze: Callable[[], Awaitable[BaseModel | None]],
        prepare_commit: Callable[
            [object], Callable[[MemoryStoreTransaction, datetime], TaskResult]
        ],
        enrich: Callable[[TaskResult], Awaitable[None]],
    ) -> None:
        """Resume at the saved stage, or return when a task must be reclaimed."""
        if session.stage is None:
            analysis = await analyze()
            if analysis is None:
                return
            await session.save_stage(
                "analyze", analysis=analysis.model_dump(mode="json")
            )

        if session.stage == "analyze" and not await self._commit(
            session, prepare_commit
        ):
            return

        result = session.committed_result
        if result is None:
            raise ValueError(f"Task {session.task_uuid} has no committed result")
        if session.stage == "commit":
            if not await self._project(session):
                return
            await session.save_stage("project")
        if session.stage == "project":
            try:
                await enrich(result)
            except Exception as error:
                await session.finish(
                    result,
                    error=ErrorBody(code="enrichment_failed", message=str(error)),
                )
                return
            await session.save_stage("enrich")
        if await self._project(session):
            await session.finish(result)

    async def _commit(
        self,
        session: GraphTaskSession,
        prepare: Callable[
            [object], Callable[[MemoryStoreTransaction, datetime], TaskResult]
        ],
    ) -> bool:
        """Commit an analyzed task if no earlier input must commit first."""
        async with session.writer_lease() as held:
            if not held:
                return False

            def commit(
                transaction: MemoryStoreTransaction, now: datetime
            ) -> TaskResult:
                if transaction.earlier_ingestion_open(
                    session.key.graph_uuid, session.task_uuid
                ):
                    raise _EarlierIngestionPendingError
                return apply(transaction, now)

            apply = prepare(session.payload["analysis"])
            try:
                await session.commit(commit)
            except _EarlierIngestionPendingError:
                await session.release()
                return False
        return True

    @staticmethod
    async def _project(session: GraphTaskSession) -> bool:
        """Apply queued projection rows while holding the writer lease."""
        async with session.writer_lease() as held:
            if held:
                await session.project()
            return held


class _EarlierIngestionPendingError(Exception):
    """The transaction must wait for an earlier ingestion task."""
