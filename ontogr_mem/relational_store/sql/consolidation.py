"""Store feedback, access events, importance scores and archived facts."""

from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from ontogr_mem.models.consolidation import (
    ArchivedItem,
    FeedbackRecord,
    ImportanceScore,
    ItemActivity,
)
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository


def _at(value: str) -> datetime:
    """Parse a stored timestamp, which every consolidation row always holds."""
    return datetime.fromisoformat(value)


class ConsolidationRepository(Repository):
    """Read and write consolidation rows on a transaction connection."""

    def insert_feedback(self, tenant: str, record: FeedbackRecord) -> None:
        """Store one feedback row."""
        self._insert(
            "feedback",
            (
                "uuid",
                "tenant",
                "graph_uuid",
                "target_uuid",
                "kind",
                "score",
                "note",
                "created_at",
            ),
            {
                "uuid": record.uuid,
                "tenant": tenant,
                "graph_uuid": record.graph_uuid,
                "target_uuid": record.target_uuid,
                "kind": record.kind,
                "score": record.score,
                "note": record.note,
                "created_at": TimestampCodec.encode(record.created_at),
            },
        )

    def feedback_events(
        self, graph_uuid: str
    ) -> dict[str, list[tuple[datetime, float]]]:
        """Return each target's feedback as (time, score), oldest first."""
        rows = self._connection.execute(
            """
            SELECT target_uuid, score, created_at, uuid FROM feedback
            WHERE graph_uuid = ?
            ORDER BY created_at, uuid
            """,
            (graph_uuid,),
        ).fetchall()
        events: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
        for row in rows:
            events[row["target_uuid"]].append(
                (_at(row["created_at"]), float(row["score"]))
            )
        return events

    def access_events(self, graph_uuid: str) -> dict[str, list[datetime]]:
        """Return the recorded access times of each target."""
        rows = self._connection.execute(
            "SELECT target_uuid, accessed_at FROM access_events WHERE graph_uuid = ?",
            (graph_uuid,),
        ).fetchall()
        accesses: dict[str, list[datetime]] = defaultdict(list)
        for row in rows:
            accesses[row["target_uuid"]].append(_at(row["accessed_at"]))
        return accesses

    def item_activity(self, graph_uuid: str) -> list[ItemActivity]:
        """Return the scoring inputs of every node and every current edge."""
        facts = self._connection.execute(
            """
            SELECT uuid, subject_uuid, object_uuid, claim_uuids, created_at
            FROM facts
            WHERE graph_uuid = ? AND expired_at IS NULL AND retired_at IS NULL
            ORDER BY created_at, uuid
            """,
            (graph_uuid,),
        ).fetchall()
        degree: dict[str, int] = defaultdict(int)
        for row in facts:
            degree[row["subject_uuid"]] += 1
            degree[row["object_uuid"]] += 1
        mentions = {
            row["entity_uuid"]: int(row["mentions"])
            for row in self._connection.execute(
                """
                SELECT entity_uuid, COUNT(*) AS mentions FROM mentions
                WHERE graph_uuid = ?
                GROUP BY entity_uuid
                """,
                (graph_uuid,),
            ).fetchall()
        }
        entities = self._connection.execute(
            "SELECT uuid, created_at FROM entities WHERE graph_uuid = ? ORDER BY uuid",
            (graph_uuid,),
        ).fetchall()
        accesses = self.access_events(graph_uuid)
        activity = [
            ItemActivity(
                target_uuid=row["uuid"],
                kind="entity",
                created_at=_at(row["created_at"]),
                count=mentions.get(row["uuid"], 0),
                degree=degree.get(row["uuid"], 0),
                accesses=accesses.get(row["uuid"], []),
            )
            for row in entities
        ]
        activity.extend(
            ItemActivity(
                target_uuid=row["uuid"],
                kind="fact",
                created_at=_at(row["created_at"]),
                count=len(JsonCodec.load(row["claim_uuids"]) or []),
                degree=0,
                accesses=accesses.get(row["uuid"], []),
            )
            for row in facts
        )
        return activity

    def replace_importance(
        self, tenant: str, graph_uuid: str, scores: list[ImportanceScore]
    ) -> None:
        """Replace every stored importance score of a graph."""
        self._connection.execute(
            "DELETE FROM importance WHERE graph_uuid = ?", (graph_uuid,)
        )
        for score in scores:
            self._insert(
                "importance",
                (
                    "tenant",
                    "graph_uuid",
                    "target_uuid",
                    "kind",
                    "score",
                    "recency",
                    "frequency",
                    "salience",
                    "feedback",
                    "computed_at",
                ),
                {
                    "tenant": tenant,
                    "graph_uuid": graph_uuid,
                    "target_uuid": score.target_uuid,
                    "kind": score.kind,
                    "score": score.score,
                    "recency": score.recency,
                    "frequency": score.frequency,
                    "salience": score.salience,
                    "feedback": score.feedback,
                    "computed_at": TimestampCodec.encode(score.computed_at),
                },
            )

    def importance_scores(self, graph_uuid: str) -> list[ImportanceScore]:
        """Return the stored importance scores of a graph, ordered by target."""
        rows = self._connection.execute(
            "SELECT * FROM importance WHERE graph_uuid = ? ORDER BY target_uuid",
            (graph_uuid,),
        ).fetchall()
        return [self._score(row) for row in rows]

    def archive_facts(
        self, tenant: str, graph_uuid: str, items: list[ArchivedItem]
    ) -> None:
        """Archive facts; a fact that is already archived keeps its first record."""
        for item in items:
            self._insert(
                "archive",
                (
                    "tenant",
                    "graph_uuid",
                    "target_uuid",
                    "kind",
                    "reason",
                    "archived_at",
                ),
                {
                    "tenant": tenant,
                    "graph_uuid": graph_uuid,
                    "target_uuid": item.target_uuid,
                    "kind": item.kind,
                    "reason": item.reason,
                    "archived_at": TimestampCodec.encode(item.archived_at),
                },
                conflict_columns=("graph_uuid", "target_uuid"),
            )

    def archived_items(self, graph_uuid: str) -> list[ArchivedItem]:
        """Return the archived facts of a graph, ordered by target."""
        rows = self._connection.execute(
            "SELECT * FROM archive WHERE graph_uuid = ? ORDER BY target_uuid",
            (graph_uuid,),
        ).fetchall()
        return [
            ArchivedItem(
                target_uuid=row["target_uuid"],
                kind=row["kind"],
                reason=row["reason"],
                archived_at=_at(row["archived_at"]),
            )
            for row in rows
        ]

    def archived_fact_uuids(self, graph_uuid: str) -> frozenset[str]:
        """Return the identifiers of every archived fact of a graph."""
        rows = self._connection.execute(
            "SELECT target_uuid FROM archive WHERE graph_uuid = ?", (graph_uuid,)
        ).fetchall()
        return frozenset(row["target_uuid"] for row in rows)

    def restore_fact(self, graph_uuid: str, target_uuid: str) -> bool:
        """Remove a fact's archive record and return whether one existed."""
        removed = self._connection.execute(
            "DELETE FROM archive WHERE graph_uuid = ? AND target_uuid = ?",
            (graph_uuid, target_uuid),
        )
        return removed.rowcount > 0

    def delete_consolidation_targets(
        self, graph_uuid: str, target_uuids: list[str]
    ) -> None:
        """Remove feedback, access, score and archive rows of erased items."""
        if not target_uuids:
            return
        marks = ",".join(self._dialect.placeholder for _ in target_uuids)
        for table in ("feedback", "access_events", "importance", "archive"):
            self._connection.execute(
                f"DELETE FROM {table} WHERE graph_uuid = ? "
                f"AND target_uuid IN ({marks})",
                (graph_uuid, *target_uuids),
            )

    def _score(self, values: Mapping[str, Any]) -> ImportanceScore:
        """Build an importance score from one stored row."""
        return ImportanceScore(
            target_uuid=values["target_uuid"],
            kind=values["kind"],
            score=float(values["score"]),
            recency=float(values["recency"]),
            frequency=float(values["frequency"]),
            salience=float(values["salience"]),
            feedback=float(values["feedback"]),
            computed_at=_at(values["computed_at"]),
        )
