"""Port for reading stored conflict judgments."""

from typing import Protocol

from ontogr_mem.models.records import JudgmentRecord


class JudgmentStore(Protocol):
    """Read conflict judgments in one transaction."""

    def find_judgments(
        self, graph_uuid: str, subject_uuid: str, predicate: str
    ) -> list[JudgmentRecord]:
        """Return judgments stored for one slot."""

    def insert_judgment(self, graph_uuid: str, judgment: JudgmentRecord) -> None:
        """Store a judgment in its graph."""
