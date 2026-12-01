"""Port for reading and resolving review items."""

from datetime import datetime
from typing import Protocol

from ontogr_mem.models.common import Page
from ontogr_mem.models.records import ReviewRecord


class ReviewStore(Protocol):
    """Read and change reviews in one transaction."""

    def upsert_review(self, review: ReviewRecord) -> None:
        """Store a review once, leaving an existing row unchanged."""

    def get_review(self, graph_uuid: str, uuid: str) -> ReviewRecord | None:
        """Return one review by identifier within a graph."""

    def list_reviews(
        self,
        graph_uuid: str,
        *,
        status: str,
        page_size: int,
        cursor: str | None,
    ) -> Page[ReviewRecord]:
        """Return one page of reviews matching the resolution status."""

    def resolve_review(
        self,
        graph_uuid: str,
        uuid: str,
        status: str,
        actor: str,
        resolved_at: datetime,
    ) -> ReviewRecord:
        """Record the resolution of a review item."""
