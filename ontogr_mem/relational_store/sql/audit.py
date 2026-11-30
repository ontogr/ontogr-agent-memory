"""Store a hash-chained audit log on one database connection."""

from datetime import UTC, datetime
from typing import Any

from ontogr_mem.governance.audit import AuditChain
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository


class AuditRepository(Repository):
    """Append and read audit entries on one database connection."""

    def append_audit(
        self, tenant: str, actor: str, action: str, payload: dict[str, Any]
    ) -> None:
        """Append one entry chained to the previous entry's hash."""
        previous = self._connection.execute(
            "SELECT seq, hash FROM audit_log ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        seq = previous["seq"] + 1 if previous is not None else 1
        prev_hash = previous["hash"] if previous is not None else ""
        created_at = TimestampCodec.encode(datetime.now(UTC))
        digest = AuditChain.digest(
            seq=seq,
            tenant=tenant,
            actor=actor,
            action=action,
            payload=payload,
            created_at=created_at,
            prev_hash=prev_hash,
        )
        self._connection.execute(
            """
            INSERT INTO audit_log
                (seq, tenant, actor, action, payload, created_at, prev_hash, hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                seq,
                tenant,
                actor,
                action,
                JsonCodec.dump(payload),
                created_at,
                prev_hash,
                digest,
            ),
        )

    def list_audit(self, tenant: str) -> list[dict[str, Any]]:
        """Return every entry of a tenant in sequence order."""
        rows = self._connection.execute(
            "SELECT * FROM audit_log WHERE tenant = ? ORDER BY seq", (tenant,)
        ).fetchall()
        return [
            {
                "seq": row["seq"],
                "tenant": row["tenant"],
                "actor": row["actor"],
                "action": row["action"],
                "payload": JsonCodec.load(row["payload"]),
                "created_at": row["created_at"],
                "prev_hash": row["prev_hash"],
                "hash": row["hash"],
            }
            for row in rows
        ]
