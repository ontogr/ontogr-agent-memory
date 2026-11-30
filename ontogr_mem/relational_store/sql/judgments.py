"""Read stored conflict judgments on one database connection."""

from datetime import datetime

from ontogr_mem.models.records import JudgmentRecord
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository


class JudgmentRepository(Repository):
    """Read conflict judgments on one database connection."""

    def insert_judgment(self, graph_uuid: str, judgment: JudgmentRecord) -> None:
        """Store a conflict verdict for one slot."""
        self._connection.execute(
            "INSERT INTO judgments VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                judgment.uuid,
                graph_uuid,
                judgment.subject_uuid,
                judgment.predicate,
                judgment.claims_hash,
                JsonCodec.dump(judgment.conflicts),
                TimestampCodec.encode(judgment.created_at),
            ),
        )

    def find_judgments(
        self, graph_uuid: str, subject_uuid: str, predicate: str
    ) -> list[JudgmentRecord]:
        """Return judgments stored for one slot."""
        rows = self._connection.execute(
            "SELECT * FROM judgments WHERE graph_uuid = ? AND subject_uuid = ? "
            "AND predicate = ? ORDER BY created_at, uuid",
            (graph_uuid, subject_uuid, predicate),
        ).fetchall()
        return [
            JudgmentRecord(
                uuid=row["uuid"],
                graph_uuid=row["graph_uuid"],
                subject_uuid=row["subject_uuid"],
                predicate=row["predicate"],
                claims_hash=row["claims_hash"],
                conflicts=[tuple(pair) for pair in JsonCodec.load(row["conflicts"])],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        ]
