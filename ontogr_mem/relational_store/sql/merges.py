"""Follow entity merges on one database connection."""

from datetime import datetime

from ontogr_mem.models.records import MergeRecord
from ontogr_mem.relational_store.sql.codecs import TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository


class MergeRepository(Repository):
    """Resolve entity identifiers against recorded merges."""

    def resolve_entity(self, graph_uuid: str, uuid: str) -> str:
        """Return the identifier that currently represents an entity."""
        seen: set[str] = set()
        while uuid not in seen:
            seen.add(uuid)
            row = self._connection.execute(
                "SELECT winner_uuid FROM merges "
                "WHERE graph_uuid = ? AND loser_uuid = ? AND undone_at IS NULL "
                "ORDER BY created_at DESC LIMIT 1",
                (graph_uuid, uuid),
            ).fetchone()
            if row is None:
                return uuid
            uuid = row["winner_uuid"]
        raise ValueError("Merge history contains a cycle.")

    def merge_group(self, graph_uuid: str, uuid: str) -> list[str]:
        """Return an entity's survivor followed by every node merged into it."""
        survivor = self.resolve_entity(graph_uuid, uuid)
        return [
            survivor,
            *(
                merge.loser_uuid
                for merge in self.active_merges(graph_uuid)
                if self.resolve_entity(graph_uuid, merge.loser_uuid) == survivor
            ),
        ]

    def active_merges(self, graph_uuid: str) -> list[MergeRecord]:
        """Return merges that have not been undone in a graph."""
        rows = self._connection.execute(
            "SELECT * FROM merges WHERE graph_uuid = ? AND undone_at IS NULL "
            "ORDER BY created_at, uuid",
            (graph_uuid,),
        ).fetchall()
        return [
            MergeRecord(
                uuid=row["uuid"],
                graph_uuid=row["graph_uuid"],
                winner_uuid=row["winner_uuid"],
                loser_uuid=row["loser_uuid"],
                reason=row["reason"],
                actor=row["actor"],
                created_at=datetime.fromisoformat(row["created_at"]),
                undone_at=(
                    TimestampCodec.decode(row["undone_at"])
                    if row["undone_at"]
                    else None
                ),
            )
            for row in rows
        ]

    def insert_merge(self, graph_uuid: str, merge: MergeRecord) -> MergeRecord:
        """Store an active merge link."""
        self._connection.execute(
            "INSERT INTO merges VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                merge.uuid,
                graph_uuid,
                merge.winner_uuid,
                merge.loser_uuid,
                merge.reason,
                merge.actor,
                TimestampCodec.encode(merge.created_at),
                None,
            ),
        )
        return merge

    def undo_merge(self, graph_uuid: str, merge_uuid: str, undone_at: datetime) -> None:
        """Mark a merge inactive in its graph."""
        self._connection.execute(
            "UPDATE merges SET undone_at = ? WHERE graph_uuid = ? AND uuid = ?",
            (TimestampCodec.encode(undone_at), graph_uuid, merge_uuid),
        )

    def merge_history(self, graph_uuid: str) -> list[MergeRecord]:
        """Return active and undone merge links in creation order."""
        rows = self._connection.execute(
            "SELECT * FROM merges WHERE graph_uuid = ? ORDER BY created_at, uuid",
            (graph_uuid,),
        ).fetchall()
        return [
            MergeRecord(
                uuid=row["uuid"],
                graph_uuid=row["graph_uuid"],
                winner_uuid=row["winner_uuid"],
                loser_uuid=row["loser_uuid"],
                reason=row["reason"],
                actor=row["actor"],
                created_at=datetime.fromisoformat(row["created_at"]),
                undone_at=TimestampCodec.decode(row["undone_at"])
                if row["undone_at"]
                else None,
            )
            for row in rows
        ]
