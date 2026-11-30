"""Port for following entity merges while reading graph records."""

from datetime import datetime
from typing import Protocol

from ontogr_mem.models.records import MergeRecord


class MergeStore(Protocol):
    """Follow merges in one transaction."""

    def resolve_entity(self, graph_uuid: str, uuid: str) -> str:
        """Return the identifier of the entity that currently represents ``uuid``."""

    def merge_group(self, graph_uuid: str, uuid: str) -> list[str]:
        """Return an entity's survivor followed by every node merged into it."""

    def active_merges(self, graph_uuid: str) -> list[MergeRecord]:
        """Return merges that have not been undone in a graph."""

    def merge_history(self, graph_uuid: str) -> list[MergeRecord]:
        """Return every merge in creation order."""

    def insert_merge(self, graph_uuid: str, merge: MergeRecord) -> MergeRecord:
        """Insert a merge link."""

    def undo_merge(self, graph_uuid: str, merge_uuid: str, undone_at: datetime) -> None:
        """Mark a merge link as undone."""
