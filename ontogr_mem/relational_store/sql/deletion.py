"""Permanent deletes and partition removal on one transaction."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import ClassVar

from ontogr_mem.models.records import ClaimRecord, EpisodeRecord
from ontogr_mem.models.tasks import ErrorBody
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository


class DeletionRepository(Repository):
    """Delete records and graph partitions on the caller's connection."""

    get_claims: Callable[[str, list[str]], list[ClaimRecord]]

    # Tasks stay as failed records; the graph state row holds the writer lease
    # and is removed after the commit that deletes the graph.
    _KEPT_TABLES: ClassVar[frozenset[str]] = frozenset({"tasks", "graph_state"})

    def update_episode(self, graph_uuid: str, episode: EpisodeRecord) -> EpisodeRecord:
        """Replace an episode's metadata without changing its source fields."""
        self._connection.execute(
            "UPDATE episodes SET metadata = ? WHERE graph_uuid = ? AND uuid = ?",
            (JsonCodec.dump(episode.metadata), graph_uuid, episode.uuid),
        )
        return episode

    def claims_about_entity(
        self, graph_uuid: str, entity_uuid: str
    ) -> list[ClaimRecord]:
        """Return claims whose subject or object is the entity."""
        rows = self._connection.execute(
            "SELECT uuid FROM claims WHERE graph_uuid = ? "
            "AND (subject_uuid = ? OR object_uuid = ?)",
            (graph_uuid, entity_uuid, entity_uuid),
        ).fetchall()
        return self.get_claims(graph_uuid, [row["uuid"] for row in rows])

    def entities_without_support(self, graph_uuid: str) -> list[str]:
        """Return non-user entities with no claims and no remaining mentions."""
        rows = self._connection.execute(
            "SELECT e.uuid FROM entities AS e WHERE e.graph_uuid = ? "
            "AND e.is_user = 0 "
            "AND NOT EXISTS (SELECT 1 FROM mentions AS m "
            "WHERE m.graph_uuid = e.graph_uuid AND m.entity_uuid = e.uuid) "
            "AND NOT EXISTS (SELECT 1 FROM claims AS c "
            "WHERE c.graph_uuid = e.graph_uuid "
            "AND (c.subject_uuid = e.uuid OR c.object_uuid = e.uuid))",
            (graph_uuid,),
        ).fetchall()
        return [row["uuid"] for row in rows]

    def set_graph_deleting(self, tenant: str, graph_uuid: str, deleting: bool) -> None:
        """Set a graph's lifecycle status to deleting or back to active."""
        self._connection.execute(
            "UPDATE graphs SET status = ?, updated_at = ? "
            "WHERE tenant = ? AND uuid = ?",
            (
                "deleting" if deleting else "active",
                TimestampCodec.encode(datetime.now(UTC)),
                tenant,
                graph_uuid,
            ),
        )

    def fail_graph_tasks(self, tenant: str, graph_uuid: str, code: str) -> int:
        """Fail unfinished tasks of a graph, leaving them readable as tombstones."""
        now = TimestampCodec.encode(datetime.now(UTC))
        changed = self._connection.execute(
            """
            UPDATE tasks SET status = 'failed', error = ?, updated_at = ?,
                completed_at = ?, lease_owner = NULL, lease_until = NULL
            WHERE tenant = ? AND graph_uuid = ? AND status IN ('pending', 'processing')
            """,
            (
                ErrorBody(
                    code=code, message="The graph is being deleted."
                ).model_dump_json(),
                now,
                now,
                tenant,
                graph_uuid,
            ),
        )
        return changed.rowcount

    def delete_graph_state(self, graph_uuid: str) -> None:
        """Remove a deleted graph's version and writer lease row."""
        self._connection.execute(
            "DELETE FROM graph_state WHERE graph_uuid = ?", (graph_uuid,)
        )

    def delete_graph(self, tenant: str, graph_uuid: str) -> None:
        """Remove a graph's data rows while keeping its tasks for inspection."""
        tables = []
        for row in self._connection.execute(self._dialect.table_names()):
            table = row["name"]
            columns = self._connection.execute(self._dialect.table_columns(table))
            if any(column["name"] == "graph_uuid" for column in columns):
                tables.append(table)
        for table in tables:
            if table not in self._KEPT_TABLES:
                quoted = '"' + table.replace('"', '""') + '"'
                self._connection.execute(
                    f"DELETE FROM {quoted} WHERE graph_uuid = ?", (graph_uuid,)
                )
        self._connection.execute(
            "DELETE FROM graphs WHERE tenant = ? AND uuid = ?", (tenant, graph_uuid)
        )

    def delete_user(self, tenant: str, uuid: str) -> None:
        """Remove a user and the graph that stored its memory."""
        row = self._connection.execute(
            "SELECT graph_uuid FROM users WHERE tenant = ? AND uuid = ?",
            (tenant, uuid),
        ).fetchone()
        if row is None:
            return
        self.delete_graph(tenant, row["graph_uuid"])
        self._connection.execute(
            "DELETE FROM users WHERE tenant = ? AND uuid = ?", (tenant, uuid)
        )
