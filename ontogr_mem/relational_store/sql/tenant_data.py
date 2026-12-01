"""Count, export, audit-read and remove one tenant's rows on one connection."""

from datetime import UTC, datetime
from typing import Any

from ontogr_mem.governance.export import EXPORTED_TABLES
from ontogr_mem.models.data import TENANT_CLEAR_TASK
from ontogr_mem.models.tasks import ErrorBody
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository
from ontogr_mem.relational_store.sqlite.schema import SqliteSchema


class TenantDataRepository(Repository):
    """Read and remove a tenant's rows by walking the live table catalog.

    Only the tables that the store's schema declares are touched, so another
    component's tables in the same database are left alone. A table added to the
    schema is counted and removed without changing this module. A table with
    neither a ``tenant`` nor a ``graph_uuid`` column is not tenant data and is
    skipped. The audit log is never removed, because its hash chain covers
    every tenant's entries.
    """

    _AUDIT_TABLE = "audit_log"
    _TASK_TABLE = "tasks"
    _EXPORT_ORDER: dict[str, tuple[str, ...]] = {
        "settings": ("tenant", "graph_uuid", "kind"),
        "policies": ("tenant", "graph_uuid", "version"),
        "fact_history": ("fact_uuid", "known_from"),
        "archive": ("graph_uuid", "target_uuid"),
    }

    def tenant_ids(self) -> list[str]:
        """Return tenants that own a graph, a user or a task."""
        rows = self._connection.execute(
            "SELECT tenant FROM graphs UNION SELECT tenant FROM users "
            "UNION SELECT tenant FROM tasks ORDER BY tenant"
        ).fetchall()
        return [row["tenant"] for row in rows]

    def tenant_graph_uuids(self, tenant: str) -> list[str]:
        """Return the tenant's graph identifiers in sorted order."""
        rows = self._connection.execute(
            "SELECT uuid FROM graphs WHERE tenant = ? ORDER BY uuid", (tenant,)
        ).fetchall()
        return [row["uuid"] for row in rows]

    def tenant_graph_states(self, tenant: str) -> list[dict[str, Any]]:
        """Return each graph's identifier, lifecycle status and write version."""
        rows = self._connection.execute(
            """
            SELECT g.uuid AS uuid, g.status AS status,
                COALESCE(s.version, 0) AS version
            FROM graphs AS g
            LEFT JOIN graph_state AS s ON s.graph_uuid = g.uuid
            WHERE g.tenant = ?
            ORDER BY g.uuid
            """,
            (tenant,),
        ).fetchall()
        return [dict(row) for row in rows]

    def tenant_table_counts(self, tenant: str) -> dict[str, int]:
        """Return the nonzero row counts of every table holding tenant rows."""
        graphs = self.tenant_graph_uuids(tenant)
        counts: dict[str, int] = {}
        for table in self._tables():
            columns = self._columns(table)
            if table == self._AUDIT_TABLE:
                continue
            if "tenant" in columns:
                count = self._count(table, "tenant = ?", [tenant])
            elif "graph_uuid" in columns and graphs:
                count = self._count(table, self._graph_filter(graphs), graphs)
            else:
                continue
            if count:
                counts[table] = count
        return counts

    def tenant_fact_statuses(self, tenant: str) -> dict[str, int]:
        """Return the tenant's fact counts keyed by lifecycle status."""
        graphs = self.tenant_graph_uuids(tenant)
        if not graphs:
            return {}
        rows = self._connection.execute(
            f"""
            SELECT CASE
                WHEN retired_at IS NOT NULL THEN 'retired'
                WHEN expired_at IS NOT NULL THEN 'expired'
                WHEN invalid_at IS NOT NULL THEN 'invalidated'
                ELSE 'current'
            END AS status, COUNT(*) AS n
            FROM facts WHERE {self._graph_filter(graphs)}
            GROUP BY status ORDER BY status
            """,
            tuple(graphs),
        ).fetchall()
        return {row["status"]: row["n"] for row in rows}

    def tenant_clear_pending(self, tenant: str) -> bool:
        """Report whether a tenant clear task is queued or running."""
        row = self._connection.execute(
            """
            SELECT 1 AS found FROM tasks
            WHERE tenant = ? AND type = ? AND status IN ('pending', 'processing')
            LIMIT 1
            """,
            (tenant, TENANT_CLEAR_TASK),
        ).fetchone()
        return row is not None

    def fail_tenant_tasks(self, tenant: str, code: str) -> int:
        """Fail unfinished tasks of a tenant, leaving them readable."""
        now = TimestampCodec.encode(datetime.now(UTC))
        changed = self._connection.execute(
            """
            UPDATE tasks SET status = 'failed', error = ?, updated_at = ?,
                completed_at = ?, lease_owner = NULL, lease_until = NULL
            WHERE tenant = ? AND status IN ('pending', 'processing')
            """,
            (
                ErrorBody(
                    code=code, message="The tenant is being cleared."
                ).model_dump_json(),
                now,
                now,
                tenant,
            ),
        )
        return changed.rowcount

    def graph_outbox_payloads(self, graph_uuid: str) -> list[Any]:
        """Return the decoded projection operation payloads of a graph."""
        rows = self._connection.execute(
            "SELECT op FROM outbox WHERE graph_uuid = ? ORDER BY seq", (graph_uuid,)
        ).fetchall()
        return [JsonCodec.load(row["op"]) for row in rows]

    def delete_tenant_rows(self, tenant: str, *, keep_task_uuid: str) -> None:
        """Remove a tenant's rows from every table except the audit log.

        The task with ``keep_task_uuid`` is kept so the caller can remove it last.
        """
        for table in self._tables():
            if table == self._AUDIT_TABLE or "tenant" not in self._columns(table):
                continue
            if table == self._TASK_TABLE:
                self._connection.execute(
                    "DELETE FROM tasks WHERE tenant = ? AND uuid <> ?",
                    (tenant, keep_task_uuid),
                )
            else:
                self._connection.execute(
                    f'DELETE FROM "{table}" WHERE tenant = ?', (tenant,)
                )

    def delete_task(self, tenant: str, uuid: str) -> None:
        """Remove one task record of a tenant."""
        self._connection.execute(
            "DELETE FROM tasks WHERE tenant = ? AND uuid = ?", (tenant, uuid)
        )

    def export_rows(
        self, tenant: str, graph_uuid: str | None
    ) -> dict[str, list[dict[str, Any]]]:
        """Return the stored rows of a tenant or one of its graphs by table.

        A tenant export holds the rows whose ``tenant`` column matches, and the
        rows of the tenant's graphs in tables without that column. With
        ``graph_uuid`` only that graph's rows are returned, and tenant-level rows
        such as templates and tenant default settings are left out. Rows are
        sorted by primary key within each table.
        """
        graphs = self.tenant_graph_uuids(tenant)
        sections: dict[str, list[dict[str, Any]]] = {}
        for table in EXPORTED_TABLES:
            scope = self._export_scope(table, tenant, graph_uuid, graphs)
            if scope is None:
                sections[table] = []
                continue
            clause, values = scope
            sections[table] = self._select(table, clause, values)
        return sections

    def audit_rows_after(
        self, tenant: str, after_seq: int, limit: int
    ) -> list[dict[str, Any]]:
        """Return up to ``limit`` audit entries of a tenant after a sequence."""
        rows = self._connection.execute(
            "SELECT * FROM audit_log WHERE tenant = ? AND seq > ? ORDER BY seq LIMIT ?",
            (tenant, after_seq, limit),
        ).fetchall()
        return [self._audit(row) for row in rows]

    def all_audit_rows(self) -> list[dict[str, Any]]:
        """Return every audit entry of the chain in sequence order."""
        rows = self._connection.execute(
            "SELECT * FROM audit_log ORDER BY seq"
        ).fetchall()
        return [self._audit(row) for row in rows]

    def _tables(self) -> list[str]:
        """Return the store's tables that exist in the connected database."""
        owned = SqliteSchema.declared_tables()
        return [
            row["name"]
            for row in self._connection.execute(self._dialect.table_names())
            if row["name"] in owned
        ]

    def _columns(self, table: str) -> set[str]:
        """Return the column names of one table."""
        return {
            row["name"]
            for row in self._connection.execute(self._dialect.table_columns(table))
        }

    def _graph_filter(self, graphs: list[str]) -> str:
        """Return a ``graph_uuid IN (...)`` clause with one placeholder per graph."""
        marks = ", ".join(self._dialect.placeholder for _ in graphs)
        return f"graph_uuid IN ({marks})"

    def _count(self, table: str, clause: str, values: list[Any]) -> int:
        """Count the rows of one table that match a clause."""
        row = self._connection.execute(
            f'SELECT COUNT(*) AS n FROM "{table}" WHERE {clause}', tuple(values)
        ).fetchone()
        return int(row["n"])

    def _export_scope(
        self,
        table: str,
        tenant: str,
        graph_uuid: str | None,
        graphs: list[str],
    ) -> tuple[str, list[str]] | None:
        """Return the filter that selects a table's exported rows, if any."""
        columns = self._columns(table)
        if graph_uuid is None:
            if "tenant" in columns:
                return "tenant = ?", [tenant]
            if graphs:
                return self._graph_filter(graphs), graphs
            return None
        if table == "graphs":
            return "uuid = ?", [graph_uuid]
        if "graph_uuid" in columns:
            return "graph_uuid = ?", [graph_uuid]
        return None

    def _select(
        self, table: str, clause: str, values: list[str]
    ) -> list[dict[str, Any]]:
        """Return every row of one table that matches a clause, sorted by key."""
        order = ", ".join(self._EXPORT_ORDER.get(table, ("uuid",)))
        rows = self._connection.execute(
            f'SELECT * FROM "{table}" WHERE {clause} ORDER BY {order}', tuple(values)
        ).fetchall()
        return [dict(row) for row in rows]

    def _audit(self, row: Any) -> dict[str, Any]:
        """Decode one audit row into the entry shape used by the audit reads."""
        return {
            "seq": row["seq"],
            "tenant": row["tenant"],
            "actor": row["actor"],
            "action": row["action"],
            "payload": JsonCodec.load(row["payload"]),
            "created_at": row["created_at"],
            "prev_hash": row["prev_hash"],
            "hash": row["hash"],
        }
