"""Purge erased rows and stop work that would restore them."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from ontogr_mem.models.tasks import ErrorBody, Task, TaskResult
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.dialect import SqlDialect


class ErasureRowPurger:
    """Remove selected rows on the caller's transaction."""

    _connection: Any
    _dialect: SqlDialect
    _task: Callable[[Any], Task]

    def delete_claims(self, graph_uuid: str, uuids: list[str]) -> None:
        """Remove claims selected for permanent deletion."""
        if uuids:
            marks = ",".join(self._dialect.placeholder for _ in uuids)
            self._connection.execute(
                f"DELETE FROM claims WHERE graph_uuid=? AND uuid IN ({marks})",
                (graph_uuid, *uuids),
            )

    def delete_facts(self, graph_uuid: str, uuids: list[str]) -> None:
        """Remove facts with their history and reviews."""
        if uuids:
            marks = ",".join(self._dialect.placeholder for _ in uuids)
            for table in ("fact_history", "reviews"):
                if self._table_exists(table):
                    self._connection.execute(
                        f"DELETE FROM {table} WHERE graph_uuid=? "
                        f"AND fact_uuid IN ({marks})",
                        (graph_uuid, *uuids),
                    )
            self._connection.execute(
                f"DELETE FROM facts WHERE graph_uuid=? AND uuid IN ({marks})",
                (graph_uuid, *uuids),
            )

    def delete_episode_rows(self, graph_uuid: str, uuid: str) -> None:
        """Remove an episode and its mentions, keeping claims about other people."""
        self._connection.execute(
            "DELETE FROM mentions WHERE graph_uuid=? AND episode_uuid=?",
            (graph_uuid, uuid),
        )
        self._connection.execute(
            "DELETE FROM episodes WHERE graph_uuid=? AND uuid=?", (graph_uuid, uuid)
        )

    def delete_episode(self, graph_uuid: str, uuid: str) -> None:
        """Remove an episode together with all claims it supported."""
        self._connection.execute(
            "DELETE FROM claims WHERE graph_uuid=? AND episode_uuid=?",
            (graph_uuid, uuid),
        )
        self.delete_episode_rows(graph_uuid, uuid)

    def delete_entity(self, graph_uuid: str, uuid: str) -> None:
        """Remove an entity and its direct mentions and claims."""
        self._connection.execute(
            "DELETE FROM mentions WHERE graph_uuid=? AND entity_uuid=?",
            (graph_uuid, uuid),
        )
        self._connection.execute(
            "DELETE FROM claims WHERE graph_uuid=? "
            "AND (subject_uuid=? OR object_uuid=?)",
            (graph_uuid, uuid, uuid),
        )
        self._connection.execute(
            "DELETE FROM entities WHERE graph_uuid=? AND uuid=?", (graph_uuid, uuid)
        )

    def delete_erasure_rows(
        self, table: str, graph_uuid: str, values: list[str]
    ) -> None:
        """Remove selected auxiliary records by identifier."""
        columns = {
            "mentions": "uuid",
            "merges": "uuid",
            "judgments": "uuid",
            "reviews": "uuid",
            "lessons": "uuid",
        }
        column = columns.get(table)
        if column and values and self._table_exists(table):
            marks = ",".join(self._dialect.placeholder for _ in values)
            self._connection.execute(
                f"DELETE FROM {table} WHERE graph_uuid=? AND {column} IN ({marks})",
                (graph_uuid, *values),
            )

    def delete_outbox_ops(self, graph_uuid: str, uuids: list[str]) -> None:
        """Drop queued projection operations for rows that no longer exist."""
        if not uuids:
            return
        gone = set(uuids)
        rows = self._connection.execute(
            "SELECT seq, op FROM outbox WHERE graph_uuid=?", (graph_uuid,)
        ).fetchall()
        stale = [
            row["seq"]
            for row in rows
            if gone.intersection(self._op_values(JsonCodec.load(row["op"])))
        ]
        if stale:
            marks = ",".join(self._dialect.placeholder for _ in stale)
            self._connection.execute(
                f"DELETE FROM outbox WHERE seq IN ({marks})", stale
            )

    def delete_embeddings(self, model: str, text_hashes: list[str]) -> None:
        """Delete cached vectors for erased text hashes."""
        if text_hashes:
            marks = ",".join(self._dialect.placeholder for _ in text_hashes)
            self._connection.execute(
                f"DELETE FROM embeddings WHERE model=? AND text_hash IN ({marks})",
                (model, *text_hashes),
            )

    def fail_episode_tasks(
        self, tenant: str, graph_uuid: str, episode_uuids: list[str], code: str
    ) -> int:
        """Fail tasks that still hold an erased episode in their payload."""
        if not episode_uuids:
            return 0
        gone = set(episode_uuids)
        error = ErrorBody(
            code=code, message="The episode was erased."
        ).model_dump_json()
        now = TimestampCodec.encode(datetime.now(UTC))
        changed = 0
        rows = self._connection.execute(
            "SELECT uuid, payload FROM tasks WHERE tenant=? AND graph_uuid=? "
            "AND status IN ('pending', 'processing')",
            (tenant, graph_uuid),
        ).fetchall()
        for row in rows:
            payload = JsonCodec.load(row["payload"])
            if payload.get("episode_uuid") not in gone:
                continue
            self._connection.execute(
                "UPDATE tasks SET status='failed', error=?, updated_at=?, "
                "completed_at=?, lease_owner=NULL, lease_until=NULL WHERE uuid=?",
                (error, now, now, row["uuid"]),
            )
            changed += 1
        return changed

    def complete_erasure_task(self, uuid: str, result: TaskResult) -> Task:
        """Store a successful result for the synchronous erasure task."""
        timestamp = TimestampCodec.encode(datetime.now(UTC))
        row = self._connection.execute(
            "SELECT payload FROM tasks WHERE uuid=?", (uuid,)
        ).fetchone()
        payload = JsonCodec.load(row["payload"])
        payload["cleanup_pending"] = False
        self._connection.execute(
            "UPDATE tasks SET status='succeeded', payload=?, result=?, updated_at=?, "
            "completed_at=? WHERE uuid=?",
            (
                JsonCodec.dump(payload),
                result.model_dump_json(exclude_none=True),
                timestamp,
                timestamp,
                uuid,
            ),
        )
        row = self._connection.execute(
            "SELECT * FROM tasks WHERE uuid=?", (uuid,)
        ).fetchone()
        return self._task(row)

    def _op_values(self, value: Any) -> set[str]:
        """Return string values of an outbox operation."""
        if isinstance(value, str):
            return {value}
        if isinstance(value, dict):
            return {
                item for nested in value.values() for item in self._op_values(nested)
            }
        if isinstance(value, list):
            return {item for nested in value for item in self._op_values(nested)}
        return set()

    def _table_exists(self, table: str) -> bool:
        """Report whether a table is present in this schema."""
        return any(
            row["name"] == table
            for row in self._connection.execute(self._dialect.table_names())
        )
