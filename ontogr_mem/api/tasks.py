"""Task namespace: read tasks and wait for them to finish."""

from __future__ import annotations

import asyncio
import time

from pydantic import ValidationError

from ontogr_mem.errors import InvalidRequestError, NotFoundError, TaskTimeoutError
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import IdentifierValidator, Page
from ontogr_mem.models.tasks import Task, TaskList, TaskStatus, TaskWait


_FINAL_STATUSES = frozenset({"succeeded", "partial", "failed"})
_POLL_INTERVAL = 0.25


class Tasks:
    """Operations on tasks in one tenant.

    Tasks are created by ingestion writes in later phases. This namespace only
    reads them and polls for a final status.
    """

    def __init__(self, memory_store: MemoryStore, tenant: str) -> None:
        """Bind the namespace to the memory store and one tenant."""
        self._memory_store = memory_store
        self._tenant = tenant

    async def get(self, uuid: str) -> Task:
        """Return one task by UUID.

        Args:
            uuid: UUID of the task.

        Returns:
            The stored task.

        Raises:
            InvalidIdentifierError: The UUID is malformed.
            NotFoundError: No task with this UUID exists in the tenant.
        """
        identifier = IdentifierValidator.parse_uuid(uuid, "uuid")

        def work(transaction: MemoryStoreTransaction) -> Task | None:
            return transaction.get_task(self._tenant, identifier)

        task = await self._memory_store.read(work)
        if task is None:
            raise NotFoundError(f"Task {identifier} does not exist")
        return task

    async def list(
        self,
        *,
        status: TaskStatus | None = None,
        type: str | None = None,  # noqa: A002
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[Task]:
        """Return one page of tasks, newest first.

        Args:
            status: Return only tasks in this state.
            type: Return only tasks of this kind.
            page_size: Maximum number of tasks to return.
            cursor: Opaque cursor from an earlier page.

        Returns:
            A page of tasks with a total count and a next cursor when applicable.

        Raises:
            InvalidRequestError: A list argument fails validation.
        """
        try:
            request = TaskList(
                status=status,
                type=type,
                page_size=page_size,
                cursor=cursor,
            )
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error

        def work(transaction: MemoryStoreTransaction) -> Page[Task]:
            return transaction.list_tasks(
                self._tenant,
                status=request.status,
                type=request.type,
                page_size=request.page_size,
                cursor=request.cursor,
            )

        return await self._memory_store.read(work)

    async def wait(self, uuid: str, *, timeout: float = 60.0) -> Task:
        """Poll a task until it reaches a final status or the timeout expires.

        Args:
            uuid: UUID of the task.
            timeout: Maximum number of seconds to wait.

        Returns:
            The task in a final status.

        Raises:
            InvalidIdentifierError: The UUID is malformed.
            InvalidRequestError: The timeout is negative.
            NotFoundError: No task with this UUID exists in the tenant.
            TaskTimeoutError: The task is still unfinished at the deadline.
        """
        IdentifierValidator.parse_uuid(uuid, "uuid")
        try:
            options = TaskWait(timeout=timeout)
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error

        deadline = time.monotonic() + options.timeout
        while True:
            task = await self.get(uuid)
            if task.status in _FINAL_STATUSES:
                return task
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TaskTimeoutError(f"Task {uuid} did not finish in time")
            await asyncio.sleep(min(_POLL_INTERVAL, remaining))
