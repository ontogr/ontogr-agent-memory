"""Store and resolve review items on one database connection."""

from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime
from typing import Any

from ontogr_mem.errors import NotFoundError
from ontogr_mem.models.common import Page
from ontogr_mem.models.records import ReviewRecord
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository


class ReviewRepository(Repository):
    """Read and write reviews on one database connection."""

    def upsert_review(self, review: ReviewRecord) -> None:
        """Insert a review once, leaving an existing row unchanged."""
        self._insert(
            "reviews",
            (
                "uuid",
                "graph_uuid",
                "fact_uuid",
                "kind",
                "reason",
                "claim_uuids",
                "status",
                "created_at",
                "resolved_at",
                "actor",
            ),
            {
                "uuid": review.uuid,
                "graph_uuid": review.graph_uuid,
                "fact_uuid": review.fact_uuid,
                "kind": review.kind,
                "reason": review.reason,
                "claim_uuids": JsonCodec.dump(review.claim_uuids),
                "status": review.status,
                "created_at": TimestampCodec.encode(review.created_at),
                "resolved_at": TimestampCodec.encode_optional(review.resolved_at),
                "actor": review.actor,
            },
            conflict_columns=("uuid",),
        )

    def get_review(self, graph_uuid: str, uuid: str) -> ReviewRecord | None:
        """Return one review by identifier within a graph."""
        return self._one(
            self._review,
            "SELECT * FROM reviews WHERE graph_uuid = ? AND uuid = ?",
            graph_uuid,
            uuid,
        )

    def list_reviews(
        self,
        graph_uuid: str,
        *,
        status: str,
        page_size: int,
        cursor: str | None,
    ) -> Page[ReviewRecord]:
        """Return one page of reviews with the requested status."""
        return self._page(
            self._review,
            "reviews",
            ["graph_uuid = ?", "status = ?"],
            [graph_uuid, status],
            column="created_at",
            order="desc",
            page_size=page_size,
            cursor=cursor,
        )

    def resolve_review(
        self,
        graph_uuid: str,
        uuid: str,
        status: str,
        actor: str,
        resolved_at: datetime,
    ) -> ReviewRecord:
        """Record the status, actor and time at which a review was resolved."""
        updated = self._connection.execute(
            """
            UPDATE reviews SET status = ?, actor = ?, resolved_at = ?
            WHERE graph_uuid = ? AND uuid = ?
            """,
            (status, actor, TimestampCodec.encode(resolved_at), graph_uuid, uuid),
        )
        if not updated.rowcount:
            raise NotFoundError(f"Review {uuid} does not exist")
        review = self.get_review(graph_uuid, uuid)
        if review is None:
            raise NotFoundError(f"Review {uuid} does not exist")
        return review

    def _review(self, values: Mapping[str, Any]) -> ReviewRecord:
        """Decode a review row into its typed record."""
        record = self._record(
            ReviewRecord,
            values,
            json_fields=("claim_uuids",),
            time_fields=("created_at", "resolved_at"),
        )
        return replace(record, claim_uuids=tuple(record.claim_uuids))
