"""Integration tests for the task namespace against a real SQLite memory store."""

from __future__ import annotations

import inspect
import re
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from ontogr_mem import AsyncMemory, MemorySettings
from ontogr_mem.errors import InvalidRequestError, NotFoundError, TaskTimeoutError
from ontogr_mem.models.tasks import Task
from tests.integration.helpers.artifacts import assert_artifact


_ARTIFACTS = Path(__file__).parent / "fixtures" / "artifacts" / "tasks"
_UUID_PATTERN = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)
_TIME_PATTERN = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\+00:00|Z)"
)


def _client(tenant: str, settings: MemorySettings) -> AsyncMemory:
    """Build a client that shares the settings file with the other tenants."""
    return AsyncMemory(tenant, settings=settings)


async def _seed(
    factory: Callable[..., Task | Awaitable[Task]],
    tenant: str,
    *,
    status: str,
    type: str,  # noqa: A002
) -> Task:
    """Insert a task through the shared seeding fixture."""
    created = factory(tenant, status=status, type=type)
    if inspect.isawaitable(created):
        return await created
    return created


def _normalize(value: object) -> object:
    """Replace generated UUIDs and timestamps before comparing an artifact."""
    if isinstance(value, dict):
        return {key: _normalize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    if isinstance(value, str):
        value = _UUID_PATTERN.sub("<uuid>", value)
        return _TIME_PATTERN.sub("<timestamp>", value)
    return value


class TestTasks:
    """Exercise the public task namespace on a real SQLite memory store."""

    async def test_get_returns_seeded_pending_task(
        self,
        tenant: str,
        settings: MemorySettings,
        seed_task: Callable[..., Task | Awaitable[Task]],
    ) -> None:
        """Read a pending task that was written to the memory store."""
        seeded = await _seed(seed_task, tenant, status="pending", type="graph.add")
        async with _client(tenant, settings) as client:
            fetched = await client.task.get(seeded.uuid)

        assert fetched == seeded
        assert fetched.status == "pending"

    async def test_list_filters_by_status_and_type(
        self,
        tenant: str,
        settings: MemorySettings,
        seed_task: Callable[..., Task | Awaitable[Task]],
    ) -> None:
        """Filter the task list by status and by type."""
        await _seed(seed_task, tenant, status="pending", type="graph.add")
        succeeded = await _seed(seed_task, tenant, status="succeeded", type="graph.add")
        await _seed(seed_task, tenant, status="pending", type="graph.node.delete")
        async with _client(tenant, settings) as client:
            by_status = await client.task.list(status="pending")
            by_type = await client.task.list(type="graph.add")
            both = await client.task.list(
                status="succeeded", type="graph.add", page_size=1
            )
            with pytest.raises(InvalidRequestError) as error:
                await client.task.list(status="unknown")

        assert by_status.total_size == 2
        assert by_type.total_size == 2
        assert both.total_size == 1
        assert [task.uuid for task in both.items] == [succeeded.uuid]
        assert error.value.param == "status"

    async def test_other_tenant_task_is_not_found(
        self,
        tenant: str,
        settings: MemorySettings,
        seed_task: Callable[..., Task | Awaitable[Task]],
    ) -> None:
        """Hide tasks from a client bound to another tenant."""
        seeded = await _seed(seed_task, tenant, status="pending", type="graph.add")
        async with _client("other-tenant-tasks", settings) as other:
            with pytest.raises(NotFoundError):
                await other.task.get(seeded.uuid)

    async def test_wait_times_out_on_pending_task(
        self,
        tenant: str,
        settings: MemorySettings,
        seed_task: Callable[..., Task | Awaitable[Task]],
    ) -> None:
        """Stop waiting for a task that never finishes."""
        seeded = await _seed(seed_task, tenant, status="pending", type="graph.add")
        async with _client(tenant, settings) as client:
            with pytest.raises(TaskTimeoutError):
                await client.task.wait(seeded.uuid, timeout=0.1)

    async def test_wait_gives_up_within_the_requested_timeout(
        self,
        tenant: str,
        settings: MemorySettings,
        seed_task: Callable[..., Task | Awaitable[Task]],
    ) -> None:
        """Return from a wait close to its timeout instead of a full poll later."""
        seeded = await _seed(seed_task, tenant, status="pending", type="graph.add")
        async with _client(tenant, settings) as client:
            started = time.monotonic()
            with pytest.raises(TaskTimeoutError):
                await client.task.wait(seeded.uuid, timeout=0.02)
            elapsed = time.monotonic() - started

        assert elapsed < 0.2

    async def test_end_to_end_task_read_flow(
        self,
        tenant: str,
        settings: MemorySettings,
        seed_task: Callable[..., Task | Awaitable[Task]],
    ) -> None:
        """Record the full task read flow as an artifact."""
        seeded = await _seed(seed_task, tenant, status="pending", type="graph.add")
        await _seed(seed_task, tenant, status="succeeded", type="graph.node.add")
        async with _client(tenant, settings) as client:
            fetched = await client.task.get(seeded.uuid)
            page = await client.task.list(page_size=10)
            with pytest.raises(TaskTimeoutError):
                await client.task.wait(seeded.uuid, timeout=0.1)

        actual = _normalize(
            {
                "get": fetched.model_dump(mode="json"),
                "list": page.model_dump(mode="json"),
            }
        )
        assert_artifact(_ARTIFACTS / "test_end_to_end_task_read_flow.json", actual)
