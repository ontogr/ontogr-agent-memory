"""Port for reading and writing graph entities."""

from datetime import datetime
from typing import Literal, Protocol

from ontogr_mem.models.common import Page
from ontogr_mem.models.records import EntityRecord
from ontogr_mem.models.search import SearchFilters


class EntityStore(Protocol):
    """Read and change entities in one transaction."""

    def upsert_entity(self, tenant: str, entity: EntityRecord) -> None:
        """Insert or update the entity within its graph."""

    def get_entities(self, graph_uuid: str, uuids: list[str]) -> list[EntityRecord]:
        """Read matching entities by identifiers within the graph."""

    def list_entities(
        self,
        graph_uuid: str,
        *,
        order_by: str,
        order: Literal["asc", "desc"],
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[EntityRecord]:
        """Return a page of entities in the graph."""

    def find_user_entity(self, graph_uuid: str) -> EntityRecord | None:
        """Return the graph's entity that represents its user."""

    def entities_by_name(
        self,
        graph_uuid: str,
        name_key: str,
    ) -> list[EntityRecord]:
        """Find graph entities with the normalized name."""

    def update_entity_summary(
        self, graph_uuid: str, entity_uuid: str, summary: str
    ) -> None:
        """Store a generated entity summary in its graph."""

    def entities_created_after(
        self, graph_uuid: str, after: datetime
    ) -> list[EntityRecord]:
        """Return entities created after a graph timestamp."""

    def entities_by_identity(
        self, graph_uuid: str, key: str, value: str
    ) -> list[EntityRecord]:
        """Return entities with the supplied normalized identity value."""
