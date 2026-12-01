"""Port for reading and writing facts and their history."""

from datetime import datetime
from typing import Literal, Protocol

from ontogr_mem.models.common import Page
from ontogr_mem.models.records import FactRecord
from ontogr_mem.models.search import SearchFilters


class FactStore(Protocol):
    """Read and change derived facts in one transaction."""

    def upsert_fact(self, fact: FactRecord) -> None:
        """Save a derived fact state."""

    def get_facts(self, graph_uuid: str, uuids: list[str]) -> list[FactRecord]:
        """Read current rows for fact identifiers in the graph."""

    def list_facts(
        self,
        graph_uuid: str,
        *,
        as_of: datetime,
        order_by: str,
        order: Literal["asc", "desc"],
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
        include_archived: bool = False,
    ) -> Page[FactRecord]:
        """Return a page of facts believed valid at the specified time."""

    def facts_of_slot(
        self,
        graph_uuid: str,
        subject_uuid: str,
        predicate: str,
    ) -> list[FactRecord]:
        """Read facts for the subject and predicate, including retired rows."""

    def facts_known_at(
        self,
        graph_uuid: str,
        known_at: datetime,
        *,
        uuids: list[str] | None,
    ) -> list[FactRecord]:
        """Read fact states the memory store held at the given time."""

    def append_fact_history(self, fact: FactRecord, known_from: datetime) -> None:
        """Close the previous history state and save its replacement."""

    def all_facts(self, graph_uuid: str) -> list[FactRecord]:
        """Return every fact state, including those retired or expired."""
