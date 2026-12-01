"""Lesson namespace: list reflection lessons and accept or reject pending ones."""

from ontogr_mem.api.graphs import GraphKeyResolver
from ontogr_mem.api.validation import ListQueryValidator
from ontogr_mem.errors import InvalidRequestError, NotFoundError
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import IdentifierValidator, Page
from ontogr_mem.models.lessons import Lesson, LessonStatus


class Lessons:
    """List lessons of a graph and resolve the pending ones."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        keys: GraphKeyResolver,
        queries: ListQueryValidator,
    ) -> None:
        """Bind the namespace to a memory store, tenant and query validator."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = keys
        self._queries = queries

    async def list(
        self,
        graph_uuid: str,
        *,
        status: LessonStatus | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[Lesson]:
        """Return one page of lessons, oldest first.

        Args:
            graph_uuid: Graph that holds the lessons.
            status: Only lessons with this review state, when given.
            page_size: Maximum number of lessons in the page.
            cursor: Opaque cursor from an earlier page.

        Returns:
            A page of lessons.

        Raises:
            InvalidIdentifierError: The graph identifier is malformed.
            InvalidRequestError: The status or page size is unsupported.
            NotFoundError: The graph does not exist in the tenant.
        """
        if status is not None and status not in tuple(LessonStatus):
            raise InvalidRequestError("Unsupported lesson status.", "status")
        self._queries.validate_list(page_size=page_size)
        graph_id = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")

        def work(transaction: MemoryStoreTransaction) -> Page[Lesson]:
            key = self._keys.resolve(transaction, graph_id)
            return transaction.list_lessons(
                key.graph_uuid,
                status=status,
                page_size=page_size,
                cursor=cursor,
            )

        return await self._memory_store.read(work)

    async def resolve(
        self, graph_uuid: str, lesson_uuid: str, *, accept: bool
    ) -> Lesson:
        """Accept or reject a pending lesson.

        Args:
            graph_uuid: Graph that holds the lesson.
            lesson_uuid: Identifier of the lesson.
            accept: Store the lesson as accepted when true, as rejected when false.

        Returns:
            The resolved lesson.

        Raises:
            InvalidIdentifierError: An identifier is malformed.
            InvalidRequestError: The lesson is not pending.
            NotFoundError: The lesson does not exist in the graph.
        """
        graph_id = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        lesson_id = IdentifierValidator.parse_uuid(lesson_uuid, "lesson_uuid")

        def work(transaction: MemoryStoreTransaction) -> Lesson:
            key = self._keys.resolve(transaction, graph_id)
            lesson = transaction.get_lesson(key.graph_uuid, lesson_id)
            if lesson is None:
                raise NotFoundError(f"Lesson {lesson_id} does not exist")
            if lesson.status is not LessonStatus.PENDING:
                raise InvalidRequestError(
                    "Only a pending lesson can be resolved.", "lesson_uuid"
                )
            status = LessonStatus.ACCEPTED if accept else LessonStatus.REJECTED
            reason = "" if accept else "operator"
            transaction.set_lesson_status(key.graph_uuid, lesson_id, status, reason)
            return lesson.model_copy(update={"status": status, "reason": reason})

        return await self._memory_store.write(work)
