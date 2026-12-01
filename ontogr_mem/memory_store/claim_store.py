"""Port for reading and writing claims and graph slots."""

from typing import Protocol

from ontogr_mem.models.common import Page
from ontogr_mem.models.records import ClaimRecord


class ClaimStore(Protocol):
    """Read and change claims in one transaction."""

    def insert_claims(self, tenant: str, claims: list[ClaimRecord]) -> None:
        """Record immutable claims in the tenant's graph."""

    def get_claims(self, graph_uuid: str, uuids: list[str]) -> list[ClaimRecord]:
        """Read matching claims by identifiers within the graph."""

    def list_claims(
        self,
        graph_uuid: str,
        *,
        entity_uuid: str | None,
        episode_uuid: str | None,
        modality: str | None,
        page_size: int,
        cursor: str | None,
    ) -> Page[ClaimRecord]:
        """Return a page of claims matching all supplied filters."""

    def claims_of_slot(
        self,
        graph_uuid: str,
        subject_uuids: list[str],
        predicate: str,
    ) -> list[ClaimRecord]:
        """Read claims for one predicate and a set of equivalent subjects."""

    def claims_of_episode(
        self, graph_uuid: str, episode_uuid: str
    ) -> list[ClaimRecord]:
        """Read claims delivered by the episode."""

    def slots_touching(
        self, graph_uuid: str, entity_uuids: list[str]
    ) -> list[tuple[str, str]]:
        """Return distinct subject and predicate slots touching the entities."""

    def slots_of_graph(self, graph_uuid: str) -> list[tuple[str, str]]:
        """Return slots with claims or fact history in the graph."""
