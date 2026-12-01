"""Port for feedback, access events, importance scores and archived facts."""

from datetime import datetime
from typing import Protocol

from ontogr_mem.models.consolidation import (
    ArchivedItem,
    FeedbackRecord,
    ImportanceScore,
    ItemActivity,
)


class ConsolidationStore(Protocol):
    """Read and write consolidation rows in one transaction."""

    def insert_feedback(self, tenant: str, record: FeedbackRecord) -> None:
        """Store one feedback row."""

    def feedback_events(
        self, graph_uuid: str
    ) -> dict[str, list[tuple[datetime, float]]]:
        """Return each target's feedback as (time, score), oldest first."""

    def access_events(self, graph_uuid: str) -> dict[str, list[datetime]]:
        """Return the recorded access times of each target."""

    def item_activity(self, graph_uuid: str) -> list[ItemActivity]:
        """Return the scoring inputs of every node and every current edge."""

    def replace_importance(
        self, tenant: str, graph_uuid: str, scores: list[ImportanceScore]
    ) -> None:
        """Replace every stored importance score of a graph."""

    def importance_scores(self, graph_uuid: str) -> list[ImportanceScore]:
        """Return the stored importance scores of a graph, ordered by target."""

    def archive_facts(
        self, tenant: str, graph_uuid: str, items: list[ArchivedItem]
    ) -> None:
        """Archive facts; a fact that is already archived keeps its first record."""

    def archived_items(self, graph_uuid: str) -> list[ArchivedItem]:
        """Return the archived facts of a graph, ordered by target."""

    def archived_fact_uuids(self, graph_uuid: str) -> frozenset[str]:
        """Return the identifiers of every archived fact of a graph."""

    def restore_fact(self, graph_uuid: str, target_uuid: str) -> bool:
        """Remove a fact's archive record and return whether one existed."""

    def delete_consolidation_targets(
        self, graph_uuid: str, target_uuids: list[str]
    ) -> None:
        """Remove feedback, access, score and archive rows of erased items."""
