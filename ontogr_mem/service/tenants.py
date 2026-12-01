"""List the tenants that hold records in the configured memory store."""

from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings


class TenantDirectory:
    """List the tenants that hold records in the configured memory store.

    This crosses tenants, so it is a service-level operation and is not exposed
    on a tenant-scoped client.
    """

    def __init__(self, settings: MemorySettings) -> None:
        """Bind the directory to the settings that locate the memory store."""
        self._settings = settings

    async def list(self) -> list[str]:
        """Return the sorted tenants that own a graph, a user or a task."""
        memory_store = ServiceBootstrap(self._settings).memory_store()
        try:
            return await memory_store.read(lambda transaction: transaction.tenant_ids())
        finally:
            await memory_store.close()
