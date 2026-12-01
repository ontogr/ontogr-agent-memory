"""Store hashed text origins and the claims that carry them."""

from collections.abc import Mapping, Sequence

from ontogr_mem.relational_store.sql.repository import Repository


class OriginRepository(Repository):
    """Maintain the hash-only copy index on one database connection."""

    def origin_candidates(
        self,
        graph_uuid: str,
        text_hash: str,
        shingles: list[int],
        *,
        max_candidates: int,
    ) -> list[tuple[str, str, int]]:
        """Return candidate texts ordered by shared shingles, then first write."""
        if not shingles:
            return []
        marks = ", ".join(self._dialect.placeholder for _ in shingles)
        rows = self._connection.execute(
            f"""
            WITH writers AS (
                SELECT shingle, COUNT(DISTINCT origin_id) AS count
                FROM origins
                WHERE graph_uuid = ? AND shingle != 0 AND shingle IN ({marks})
                GROUP BY shingle
            ),
            shared AS (
                SELECT o.text_hash AS text_hash, o.origin_id AS origin_id,
                       MIN(o.{self._dialect.insertion_order}) AS seq,
                       COUNT(DISTINCT o.shingle) AS common
                FROM origins AS o
                JOIN writers AS w ON w.shingle = o.shingle
                WHERE o.graph_uuid = ? AND w.count < 2 AND o.text_hash != ?
                GROUP BY o.text_hash, o.origin_id
                HAVING COUNT(DISTINCT o.shingle) >= 3
            )
            SELECT text_hash, origin_id, seq FROM shared
            ORDER BY common DESC, seq ASC, text_hash ASC LIMIT ?
            """,
            (graph_uuid, *shingles, graph_uuid, text_hash, max_candidates),
        ).fetchall()
        return [(row["text_hash"], row["origin_id"], row["seq"]) for row in rows]

    def insert_origin(
        self,
        graph_uuid: str,
        origin_id: str,
        text_hash: str,
        shingles: list[int],
    ) -> None:
        """Store the exact key and one row per shingle, ignoring replayed rows."""
        columns = ("graph_uuid", "origin_id", "text_hash", "shingle")
        values = [
            {
                "graph_uuid": graph_uuid,
                "origin_id": origin_id,
                "text_hash": text_hash,
                "shingle": shingle,
            }
            for shingle in (0, *sorted(set(shingles)))
        ]
        for value in values:
            self._insert("origins", columns, value, conflict_columns=columns)

    def claims_by_origin(
        self,
        graph_uuid: str,
        origin_ids: list[str],
    ) -> dict[str, list[str]]:
        """Return claim identifiers keyed by the origin that wrote them."""
        if not origin_ids:
            return {}
        marks = ", ".join(self._dialect.placeholder for _ in origin_ids)
        rows = self._connection.execute(
            f"""
            SELECT origin_id, uuid FROM claims
            WHERE graph_uuid = ? AND origin_id IN ({marks})
            ORDER BY origin_id, uuid
            """,
            (graph_uuid, *origin_ids),
        ).fetchall()
        found: dict[str, list[str]] = {}
        for row in rows:
            found.setdefault(row["origin_id"], []).append(row["uuid"])
        return found

    def delete_origins(self, graph_uuid: str, origin_ids: list[str]) -> None:
        """Remove every origin row of the given origins in one graph."""
        if not origin_ids:
            return
        marks = ", ".join(self._dialect.placeholder for _ in origin_ids)
        self._connection.execute(
            f"DELETE FROM origins WHERE graph_uuid = ? AND origin_id IN ({marks})",
            (graph_uuid, *origin_ids),
        )

    def origin_of_text(self, graph_uuid: str, text_hash: str) -> str | None:
        """Return the origin that first wrote one exact normalized text."""
        row = self._connection.execute(
            f"""
            SELECT origin_id FROM origins
            WHERE graph_uuid = ? AND text_hash = ? AND shingle = 0
            ORDER BY {self._dialect.insertion_order} LIMIT 1
            """,
            (graph_uuid, text_hash),
        ).fetchone()
        return None if row is None else str(row["origin_id"])

    def origin_shingles(self, graph_uuid: str, text_hash: str) -> frozenset[int]:
        """Return the stored shingles of one text, excluding its exact key."""
        rows = self._connection.execute(
            """
            SELECT shingle FROM origins
            WHERE graph_uuid = ? AND text_hash = ? AND shingle != 0
            """,
            (graph_uuid, text_hash),
        ).fetchall()
        return frozenset(int(row["shingle"]) for row in rows)

    def origin_shingle_counts(
        self, graph_uuid: str, shingles: Sequence[int]
    ) -> dict[int, int]:
        """Return how many distinct origins wrote each shingle."""
        if not shingles:
            return {}
        marks = ", ".join(self._dialect.placeholder for _ in shingles)
        rows = self._connection.execute(
            f"""
            SELECT shingle, COUNT(DISTINCT origin_id) AS writers
            FROM origins
            WHERE graph_uuid = ? AND shingle IN ({marks})
            GROUP BY shingle
            """,
            (graph_uuid, *shingles),
        ).fetchall()
        return {int(row["shingle"]): int(row["writers"]) for row in rows}

    def origins_of_claims(
        self, graph_uuid: str, claim_uuids: Sequence[str]
    ) -> list[str]:
        """Return the distinct origin identifiers behind the given claims."""
        if not claim_uuids:
            return []
        marks = ", ".join(self._dialect.placeholder for _ in claim_uuids)
        rows = self._connection.execute(
            f"""
            SELECT DISTINCT origin_id FROM claims
            WHERE graph_uuid = ? AND uuid IN ({marks}) AND origin_id IS NOT NULL
            ORDER BY origin_id
            """,
            (graph_uuid, *claim_uuids),
        ).fetchall()
        return [str(row["origin_id"]) for row in rows]

    def clear_claim_origins(self, graph_uuid: str, claim_uuids: list[str]) -> None:
        """Forget the origin of claims so that it is resolved again."""
        for claim_uuid in claim_uuids:
            self._connection.execute(
                "UPDATE claims SET origin_id = NULL WHERE graph_uuid = ? AND uuid = ?",
                (graph_uuid, claim_uuid),
            )

    def update_claim_origins(self, graph_uuid: str, values: Mapping[str, str]) -> None:
        """Persist the resolved origin of each claim."""
        for claim_uuid, origin_id in values.items():
            self._connection.execute(
                "UPDATE claims SET origin_id = ? WHERE graph_uuid = ? AND uuid = ?",
                (origin_id, graph_uuid, claim_uuid),
            )
