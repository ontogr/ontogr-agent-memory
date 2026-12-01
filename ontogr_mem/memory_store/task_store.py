"""Port for reading and writing tasks and idempotency keys."""

from typing import Any, Protocol

from ontogr_mem.models.common import Page
from ontogr_mem.models.records import ClaimedTask
from ontogr_mem.models.tasks import ErrorBody, Task, TaskResult, TaskStatus


class TaskStore(Protocol):
    """Read and change queued tasks in one transaction."""

    def insert_task(
        self,
        tenant: str,
        graph_uuid: str | None,
        type: str,  # noqa: A002
        payload: dict[str, Any],
        *,
        uuid: str | None = None,
    ) -> Task:
        """Queue a task or return the tenant's existing task for the UUID."""

    def get_task(self, tenant: str, uuid: str) -> Task | None:
        """Read a tenant's task by UUID."""

    def get_task_payload(self, tenant: str, uuid: str) -> dict[str, Any] | None:
        """Read the stored input of a tenant's task."""

    def list_tasks(
        self,
        tenant: str,
        *,
        status: TaskStatus | None,
        type: str | None,  # noqa: A002
        page_size: int,
        cursor: str | None,
    ) -> Page[Task]:
        """List matching tasks, newest first."""

    def claim_task(
        self,
        owner: str,
        ttl: float,
        *,
        tenant: str | None,
        types: set[str],
    ) -> ClaimedTask | None:
        """Claim the next eligible task."""

    def heartbeat_task(self, uuid: str, owner: str, ttl: float) -> bool:
        """Extend the active task claim if its lease still belongs to the worker."""

    def set_task_stage(
        self, uuid: str, stage: str, *, payload: dict[str, Any] | None = None
    ) -> None:
        """Save completed progress and its resumable payload."""

    def set_task_error(self, uuid: str, error: ErrorBody | None) -> None:
        """Store or clear the task's processing error."""

    def release_task(self, uuid: str, owner: str) -> None:
        """Give up a lease without losing saved progress."""

    def finish_task(
        self,
        uuid: str,
        owner: str,
        status: TaskStatus,
        result: TaskResult | None = None,
        error: ErrorBody | None = None,
    ) -> None:
        """Record a terminal task outcome."""

    def requeue_task(self, tenant: str, uuid: str) -> Task:
        """Put a failed task back at the end of its queue."""

    def earlier_ingestion_open(self, graph_uuid: str, task_uuid: str) -> bool:
        """Report whether an earlier uncommitted ingestion task blocks this task."""

    def reserve_idempotency_key(
        self,
        tenant: str,
        key: str,
        method: str,
        request_hash: str,
        task_uuid: str,
    ) -> tuple[str, str, str] | None:
        """Reserve a request key or return its existing binding."""
