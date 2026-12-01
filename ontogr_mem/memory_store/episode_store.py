"""Port for reading and writing episodes and mentions."""

from datetime import datetime
from typing import Literal, Protocol

from ontogr_mem.models.common import Page
from ontogr_mem.models.records import EpisodeRecord, MentionRecord
from ontogr_mem.models.search import SearchFilters


class EpisodeStore(Protocol):
    """Read and change episodes and mentions in one transaction."""

    def insert_episode(self, tenant: str, episode: EpisodeRecord) -> EpisodeRecord:
        """Insert one episode in the tenant's graph."""

    def get_episode(self, graph_uuid: str, uuid: str) -> EpisodeRecord | None:
        """Read an episode by UUID within its graph."""

    def list_episodes(
        self,
        graph_uuid: str,
        *,
        document_id: str | None,
        order_by: str,
        order: Literal["asc", "desc"],
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[EpisodeRecord]:
        """List episodes, optionally limited to one developer document ID."""

    def list_stale_episodes(
        self,
        graph_uuid: str,
        *,
        ontology_version: int,
        page_size: int,
        cursor: str | None,
    ) -> Page[EpisodeRecord]:
        """List episodes extracted under an ontology version other than this one."""

    def set_episode_ontology_version(
        self, graph_uuid: str, uuid: str, ontology_version: int
    ) -> None:
        """Record the ontology version an episode's extraction committed under."""

    def mark_episode_processed(self, graph_uuid: str, uuid: str) -> None:
        """Mark an episode's processing as finished."""

    def insert_mentions(self, mentions: list[MentionRecord]) -> None:
        """Record entity mentions in their episodes."""

    def episodes_of_entity(self, graph_uuid: str, entity_uuid: str) -> list[str]:
        """Return episodes mentioning the entity, newest first."""

    def recent_episodes(
        self, graph_uuid: str, *, document_id: str | None, before: datetime, limit: int
    ) -> list[EpisodeRecord]:
        """Return recent processed episodes, newest first."""

    def mentions_of_episode(
        self, graph_uuid: str, episode_uuid: str
    ) -> list[MentionRecord]:
        """Read all entity mentions recorded for the episode."""
