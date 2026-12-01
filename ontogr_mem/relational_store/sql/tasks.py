"""Store queued tasks and their idempotency reservations."""

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from ontogr_mem.errors import NotFoundError
from ontogr_mem.models.common import Page
from ontogr_mem.models.records import ClaimedTask
from ontogr_mem.models.tasks import ErrorBody, Task, TaskResult, TaskStatus
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository


class TaskRepository(Repository):
    """Read and write task rows on one database connection."""

    _EARLIER_INGESTION_EXISTS = """
EXISTS (
    SELECT 1 FROM tasks AS earlier
    WHERE earlier.graph_uuid = tasks.graph_uuid
        AND earlier.queue_seq < tasks.queue_seq
        AND earlier.type IN ('graph.add', 'graph.document.add', 'graph.fact.add')
        AND (earlier.status = 'pending' OR
            (earlier.status = 'processing' AND
                (earlier.stage IS NULL OR
                 earlier.stage = 'analyze')))
)
"""

    def insert_task(
        self,
        tenant: str,
        graph_uuid: str | None,
        type: str,  # noqa: A002
        payload: dict[str, Any],
        *,
        uuid: str | None = None,
    ) -> Task:
        """Queue a pending task or return the tenant's task with the supplied UUID."""
        if uuid and (existing := self.get_task(tenant, uuid)) is not None:
            return existing
        now = datetime.now(UTC)
        task = Task(
            uuid=uuid or str(uuid4()),
            type=type,
            status="pending",
            created_at=now,
            updated_at=now,
        )
        self._connection.execute(
            """
            INSERT INTO tasks (
                uuid, tenant, graph_uuid, type, status, payload, queue_seq,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task.uuid,
                tenant,
                graph_uuid,
                type,
                task.status,
                JsonCodec.dump(payload),
                self._next_queue_sequence(),
                TimestampCodec.encode(now),
                TimestampCodec.encode(now),
            ),
        )
        return task

    def get_task(self, tenant: str, uuid: str) -> Task | None:
        """Return the tenant's task with this UUID."""
        return self._one(
            self._task,
            "SELECT * FROM tasks WHERE tenant = ? AND uuid = ?",
            tenant,
            uuid,
        )

    def get_task_payload(self, tenant: str, uuid: str) -> dict[str, Any] | None:
        """Return the stored input of the tenant's task."""
        row = self._connection.execute(
            "SELECT payload FROM tasks WHERE tenant = ? AND uuid = ?", (tenant, uuid)
        ).fetchone()
        return None if row is None else JsonCodec.load(row[0])

    def list_tasks(
        self,
        tenant: str,
        *,
        status: TaskStatus | None,
        type: str | None,  # noqa: A002
        page_size: int,
        cursor: str | None,
    ) -> Page[Task]:
        """List matching tasks from newest to oldest."""
        terms = ["tenant = ?"]
        values = [tenant]
        if status is not None:
            terms.append("status = ?")
            values.append(status)
        if type is not None:
            terms.append("type = ?")
            values.append(type)
        return self._page(
            self._task,
            "tasks",
            terms,
            values,
            column="created_at",
            order="desc",
            page_size=page_size,
            cursor=cursor,
        )

    def claim_task(
        self, owner: str, ttl: float, *, tenant: str | None, types: set[str]
    ) -> ClaimedTask | None:
        """Claim the oldest eligible task and resume from its saved stage."""
        if not types:
            return None
        now = datetime.now(UTC)
        timestamp = TimestampCodec.encode(now)
        epoch = now.timestamp()
        clock, clock_values = self._dialect.lease_clock(epoch)
        type_parameters = ", ".join(self._dialect.placeholder for _ in types)
        filters = f"type IN ({type_parameters})"
        values: list[str] = sorted(types)
        if tenant is not None:
            filters += " AND tenant = ?"
            values.append(tenant)
        lost = ErrorBody(
            code="worker_lost", message="The worker lease expired three times."
        )
        self._connection.execute(
            f"""
            UPDATE tasks
            SET status = 'failed', attempts = attempts + 1,
                error = ?, updated_at = ?, completed_at = ?,
                lease_owner = NULL, lease_until = NULL
            WHERE {filters} AND status = 'processing' AND lease_until <= {clock}
                AND attempts >= 2 AND (stage IS NULL OR stage = 'analyze')
            """,
            (lost.model_dump_json(), timestamp, timestamp, *values, *clock_values),
        )
        row = self._connection.execute(
            f"""
            UPDATE tasks
            SET status = 'processing', lease_owner = ?, lease_until = {clock} + ?,
                attempts = attempts + CASE
                    WHEN status = 'processing' AND lease_until IS NOT NULL THEN 1
                    ELSE 0
                END,
                updated_at = ?,
                started_at = COALESCE(started_at, ?)
            WHERE uuid = (
                SELECT uuid FROM tasks WHERE {filters}
                    AND (status = 'pending' OR
                        (status = 'processing' AND
                         (lease_until IS NULL OR lease_until <= {clock})))
                    AND NOT (
                        type IN ('graph.add', 'graph.document.add', 'graph.fact.add')
                        AND {self._EARLIER_INGESTION_EXISTS}
                    )
                ORDER BY queue_seq LIMIT 1
            )
            RETURNING *
            """,
            (
                owner,
                *clock_values,
                ttl,
                timestamp,
                timestamp,
                *values,
                *clock_values,
            ),
        ).fetchone()
        if row is None:
            return None
        return ClaimedTask(
            task=self._task(row),
            tenant=row["tenant"],
            graph_uuid=row["graph_uuid"],
            payload=JsonCodec.load(row["payload"]),
            owner=owner,
            attempts=row["attempts"],
            stage=row["stage"],
        )

    def heartbeat_task(self, uuid: str, owner: str, ttl: float) -> bool:
        """Extend a current worker's lease if it has not expired."""
        clock, clock_values = self._dialect.lease_clock(datetime.now(UTC).timestamp())
        changed = self._connection.execute(
            f"""
            UPDATE tasks SET lease_until = {clock} + ?
            WHERE uuid = ? AND status = 'processing' AND lease_owner = ?
                AND lease_until > {clock}
            """,
            (*clock_values, ttl, uuid, owner, *clock_values),
        )
        return changed.rowcount == 1

    def set_task_stage(
        self, uuid: str, stage: str, *, payload: dict[str, Any] | None = None
    ) -> None:
        """Store the completed stage and any intermediate output together."""
        self._connection.execute(
            """
            UPDATE tasks SET stage = ?, payload = COALESCE(?, payload), updated_at = ?
            WHERE uuid = ? AND status = 'processing'
            """,
            (
                stage,
                JsonCodec.dump(payload),
                TimestampCodec.encode(datetime.now(UTC)),
                uuid,
            ),
        )

    def set_task_error(self, uuid: str, error: ErrorBody | None) -> None:
        """Record or clear a retryable error on a processing task."""
        self._connection.execute(
            """
            UPDATE tasks SET error = ?, updated_at = ?
            WHERE uuid = ? AND status = 'processing'
            """,
            (
                error.model_dump_json() if error else None,
                TimestampCodec.encode(datetime.now(UTC)),
                uuid,
            ),
        )

    def release_task(self, uuid: str, owner: str) -> None:
        """Make the task claimable without counting a deliberate release as a loss."""
        self._connection.execute(
            """
            UPDATE tasks SET lease_owner = NULL, lease_until = NULL, updated_at = ?
            WHERE uuid = ? AND lease_owner = ? AND status = 'processing'
            """,
            (TimestampCodec.encode(datetime.now(UTC)), uuid, owner),
        )

    def finish_task(
        self,
        uuid: str,
        owner: str,
        status: TaskStatus,
        result: TaskResult | None = None,
        error: ErrorBody | None = None,
    ) -> None:
        """Save the final outcome and release the worker lease."""
        now = TimestampCodec.encode(datetime.now(UTC))
        self._connection.execute(
            """
            UPDATE tasks SET status = ?, result = ?, error = ?,
                updated_at = ?, completed_at = ?, lease_owner = NULL, lease_until = NULL
            WHERE uuid = ? AND lease_owner = ? AND status = 'processing'
            """,
            (
                status,
                result.model_dump_json() if result else None,
                error.model_dump_json() if error else None,
                now,
                now,
                uuid,
                owner,
            ),
        )

    def requeue_task(self, tenant: str, uuid: str) -> Task:
        """Reset a failed task and put it at the back of the queue."""
        row = self._connection.execute(
            """
            UPDATE tasks SET status = 'pending', attempts = 0, error = NULL,
                lease_owner = NULL, lease_until = NULL, result = NULL,
                completed_at = NULL, queue_seq = ?, updated_at = ?
            WHERE tenant = ? AND uuid = ? AND status = 'failed'
            RETURNING *
            """,
            (
                self._next_queue_sequence(),
                TimestampCodec.encode(datetime.now(UTC)),
                tenant,
                uuid,
            ),
        ).fetchone()
        if row is None:
            task = self.get_task(tenant, uuid)
            if task is None:
                raise NotFoundError("Task not found.", "uuid")
            return task
        return self._task(row)

    def earlier_ingestion_open(self, graph_uuid: str, task_uuid: str) -> bool:
        """Check for an earlier ingestion task that has not reached commit."""
        row = self._connection.execute(
            f"""
            SELECT {self._EARLIER_INGESTION_EXISTS}
            FROM tasks WHERE uuid = ? AND graph_uuid = ?
            """,
            (task_uuid, graph_uuid),
        ).fetchone()
        return row is not None and bool(row[0])

    def reserve_idempotency_key(
        self, tenant: str, key: str, method: str, request_hash: str, task_uuid: str
    ) -> tuple[str, str, str] | None:
        """Reserve a tenant's key or return the existing request and task."""
        inserted = self._connection.execute(
            """
            INSERT INTO idempotency_keys (tenant, key, method, request_hash, task_uuid)
            VALUES (?, ?, ?, ?, ?) ON CONFLICT (tenant, key) DO NOTHING
            """,
            (tenant, key, method, request_hash, task_uuid),
        )
        if inserted.rowcount:
            return None
        row = self._connection.execute(
            """
            SELECT method, request_hash, task_uuid FROM idempotency_keys
            WHERE tenant = ? AND key = ?
            """,
            (tenant, key),
        ).fetchone()
        return row["method"], row["request_hash"], row["task_uuid"]

    def _next_queue_sequence(self) -> int:
        row = self._connection.execute(
            "UPDATE task_sequence SET value = value + 1 RETURNING value"
        ).fetchone()
        return int(row["value"])

    def _task(self, values: Mapping[str, Any]) -> Task:
        decoded = dict(values)
        if decoded.get("stage") is not None:
            decoded["progress"] = {"stage": decoded["stage"]}
        return self._record(Task, decoded, json_fields=("result", "error"))
