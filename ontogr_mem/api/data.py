"""Public tenant data operations: statistics, export, audit reads and clearing."""

from collections.abc import AsyncIterator

from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.governance.audit import AuditChain
from ontogr_mem.governance.export import TenantExporter
from ontogr_mem.governance.tenant_clear import TenantClearService
from ontogr_mem.memory_store.ports import MemoryStore
from ontogr_mem.models.common import IdentifierValidator
from ontogr_mem.models.data import AuditEntry, AuditPage, ClearPlan, DataStats
from ontogr_mem.models.tasks import Task


_MAX_PAGE_SIZE = 500


class Data:
    """Inspect, export and clear the data of one tenant."""

    def __init__(
        self,
        tenant: str,
        memory_store: MemoryStore,
        *,
        clear: TenantClearService,
        exporter: TenantExporter,
    ) -> None:
        """Bind the namespace to one tenant and its clear and export services."""
        self._tenant = tenant
        self._memory_store = memory_store
        self._clear = clear
        self._exporter = exporter

    async def stats(self) -> DataStats:
        """Return row counts of the tenant's users, graphs, records and tasks."""

        def read(transaction):
            return (
                transaction.tenant_table_counts(self._tenant),
                transaction.tenant_fact_statuses(self._tenant),
            )

        counts, facts = await self._memory_store.read(read)
        return DataStats(
            users=counts.get("users", 0),
            graphs=counts.get("graphs", 0),
            episodes=counts.get("episodes", 0),
            entities=counts.get("entities", 0),
            claims=counts.get("claims", 0),
            facts=facts,
            tasks=counts.get("tasks", 0),
        )

    async def export(self, graph_uuid: str | None = None) -> AsyncIterator[str]:
        """Yield a header line and then one JSON line for each stored row.

        Each export appends one audit entry that names the graph, or none for a
        whole-tenant export, and the row count of each exported table.

        Args:
            graph_uuid: Graph to export. None exports every graph of the tenant.

        Yields:
            One JSON document per line, without a trailing newline. The header
            carries ``schema_version``.

        Raises:
            InvalidIdentifierError: The graph identifier is malformed.
            NotFoundError: The graph does not belong to the tenant.
        """
        graph_id = (
            None
            if graph_uuid is None
            else IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        )
        for line in await self._exporter.lines(graph_id):
            yield line

    async def audit_log(
        self, *, page_size: int = 100, cursor: str | None = None
    ) -> AuditPage:
        """Return one page of the tenant's audit entries and the chain state.

        Args:
            page_size: Maximum entries in the page, from 1 to 500.
            cursor: Cursor from the previous page, or None for the first page.

        Raises:
            InvalidRequestError: The page size or cursor is out of range.
        """
        if not 1 <= page_size <= _MAX_PAGE_SIZE:
            raise InvalidRequestError(
                f"Use a page size from 1 to {_MAX_PAGE_SIZE}.", "page_size"
            )
        if cursor is not None and not cursor.isdigit():
            raise InvalidRequestError("Use a cursor from a previous page.", "cursor")
        after = 0 if cursor is None else int(cursor)

        def read(transaction):
            rows = transaction.audit_rows_after(self._tenant, after, page_size + 1)
            return rows, AuditChain.verify(transaction.all_audit_rows())

        rows, chain_valid = await self._memory_store.read(read)
        page = rows[:page_size]
        return AuditPage(
            entries=[AuditEntry.model_validate(row) for row in page],
            next_cursor=str(page[-1]["seq"]) if len(rows) > page_size else None,
            chain_valid=chain_valid,
        )

    async def plan_clear(self) -> ClearPlan:
        """Return the rows a clear would remove and the token that clears them."""
        return await self._clear.plan()

    async def clear(self, plan_token: str) -> Task:
        """Queue the removal of every row of the tenant except its audit log.

        Args:
            plan_token: Token from ``plan_clear``. The clear is refused when the
                tenant changed after the plan was made.

        Returns:
            The queued ``tenant.clear`` task. The task record is removed when the
            clear completes.

        Raises:
            StaleVersionError: The tenant changed after the plan was made.
        """
        return await self._clear.clear(plan_token)
