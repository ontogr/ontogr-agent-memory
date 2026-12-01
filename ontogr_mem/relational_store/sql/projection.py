"""Store cached vectors and pending graph projection operations."""

import struct
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, ClassVar

from ontogr_mem.models.records import OutboxRow
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository


class OutboxRepository(Repository):
    """Read and write cached vectors and outbox rows on one connection."""

    _OUTBOX_COLUMNS: ClassVar[tuple[str, ...]] = ("graph_uuid", "task_uuid", "op")

    def get_embeddings(
        self, model: str, text_hashes: list[str]
    ) -> dict[str, list[float]]:
        """Return cached vectors by text hash for one embedding model."""
        if not text_hashes:
            return {}
        marks = ", ".join(self._dialect.placeholder for _ in text_hashes)
        rows = self._connection.execute(
            f"""
            SELECT text_hash, vector FROM embeddings
            WHERE model = ? AND text_hash IN ({marks})
            """,
            (model, *text_hashes),
        ).fetchall()
        return {
            row["text_hash"]: list(
                struct.unpack(f"<{len(row['vector']) // 4}f", row["vector"])
            )
            for row in rows
        }

    def put_embeddings(self, model: str, vectors: dict[str, list[float]]) -> None:
        """Cache vectors by text hash, replacing any vector stored for the same key."""
        for text_hash, vector in vectors.items():
            self._insert(
                "embeddings",
                ("text_hash", "model", "vector"),
                {
                    "text_hash": text_hash,
                    "model": model,
                    "vector": struct.pack(f"<{len(vector)}f", *vector),
                },
                conflict_columns=("text_hash", "model"),
                update_columns=("vector",),
            )

    def append_outbox(
        self, graph_uuid: str, task_uuid: str, ops: list[dict[str, Any]]
    ) -> None:
        """Append projection operations in the order supplied by the writer."""
        for op in ops:
            self._insert(
                "outbox",
                self._OUTBOX_COLUMNS,
                {
                    "graph_uuid": graph_uuid,
                    "task_uuid": task_uuid,
                    "op": JsonCodec.dump(op),
                },
            )

    def pending_outbox(self, graph_uuid: str, limit: int) -> list[OutboxRow]:
        """Return the oldest unapplied projection operations of a graph."""
        rows = self._connection.execute(
            """
            SELECT * FROM outbox
            WHERE graph_uuid = ? AND applied_at IS NULL
            ORDER BY seq LIMIT ?
            """,
            (graph_uuid, limit),
        ).fetchall()
        return [self._outbox(row) for row in rows]

    def mark_outbox_applied(self, seqs: list[int]) -> None:
        """Mark the supplied outbox rows as applied at the current time."""
        if not seqs:
            return
        marks = ", ".join(self._dialect.placeholder for _ in seqs)
        self._connection.execute(
            f"UPDATE outbox SET applied_at = ? WHERE seq IN ({marks})",
            (TimestampCodec.encode(datetime.now(UTC)), *seqs),
        )

    def _outbox(self, values: Mapping[str, Any]) -> OutboxRow:
        return self._record(
            OutboxRow, values, json_fields=("op",), time_fields=("applied_at",)
        )
