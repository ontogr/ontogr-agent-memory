"""Port for tenant statistics, export, audit reads and tenant row removal."""

from typing import Any, Protocol


class TenantDataStore(Protocol):
    """Read and remove the rows of tenants in one memory store transaction."""

    def tenant_ids(self) -> list[str]:
        """Return every tenant that owns a graph, user or task, sorted."""

    def tenant_graph_uuids(self, tenant: str) -> list[str]:
        """Return the graph identifiers of a tenant in sorted order."""

    def tenant_graph_states(self, tenant: str) -> list[dict[str, Any]]:
        """Return each graph's identifier, lifecycle status and write version."""

    def tenant_table_counts(self, tenant: str) -> dict[str, int]:
        """Return nonzero row counts of every table holding a tenant's rows."""

    def tenant_fact_statuses(self, tenant: str) -> dict[str, int]:
        """Return the tenant's fact counts keyed by lifecycle status."""

    def tenant_clear_pending(self, tenant: str) -> bool:
        """Report whether a tenant clear task is queued or running."""

    def fail_tenant_tasks(self, tenant: str, code: str) -> int:
        """Fail unfinished tasks of a tenant and return how many changed."""

    def graph_outbox_payloads(self, graph_uuid: str) -> list[Any]:
        """Return the decoded projection operation payloads of a graph."""

    def delete_tenant_rows(self, tenant: str, *, keep_task_uuid: str) -> None:
        """Remove a tenant's rows from every table except its audit log."""

    def delete_task(self, tenant: str, uuid: str) -> None:
        """Remove one task record."""

    def export_rows(
        self, tenant: str, graph_uuid: str | None
    ) -> dict[str, list[dict[str, Any]]]:
        """Return the stored rows of a tenant or one of its graphs by table."""

    def audit_rows_after(
        self, tenant: str, after_seq: int, limit: int
    ) -> list[dict[str, Any]]:
        """Return up to ``limit`` audit entries of a tenant after a sequence."""

    def all_audit_rows(self) -> list[dict[str, Any]]:
        """Return every audit entry of the chain in sequence order."""
