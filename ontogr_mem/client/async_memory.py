"""Async entry point for tenant-scoped memory operations."""

from __future__ import annotations

from types import TracebackType

from typing_extensions import Self

from ontogr_mem.api.graphs import GraphKeyResolver, Graphs
from ontogr_mem.api.tasks import Tasks
from ontogr_mem.api.users import Users
from ontogr_mem.errors import InvalidIdentifierError
from ontogr_mem.models.common import TENANT_PATTERN
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings


class AsyncMemory:
    """Open memory for one tenant.

    Attributes:
        user: Create, find, and update users.
        graph: Manage standalone and user graphs and their records.
        task: Read and wait for background tasks.
    """

    def __init__(
        self,
        tenant: str,
        *,
        settings: MemorySettings | None = None,
        worker_concurrency: int = 4,
    ) -> None:
        """Validate the tenant, then open its memory store."""
        if not isinstance(tenant, str) or not TENANT_PATTERN.fullmatch(tenant):
            raise InvalidIdentifierError(
                "Use 1 to 64 ASCII letters, digits, hyphens, or underscores.", "tenant"
            )
        configuration = settings or MemorySettings()
        self._memory_store = ServiceBootstrap(configuration).memory_store(
            worker_concurrency=worker_concurrency
        )
        keys = GraphKeyResolver(tenant)
        self.user = Users(self._memory_store, tenant)
        self.graph = Graphs(self._memory_store, tenant, keys=keys)
        self.task = Tasks(self._memory_store, tenant)

    async def __aenter__(self) -> Self:
        """Return the client when the context begins."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the client when the context ends."""
        await self.close()

    async def close(self) -> None:
        """Release the memory store connection."""
        await self._memory_store.close()
