"""Port for permanent deletes and partition removal in one transaction."""

from typing import Protocol

from ontogr_mem.models.records import ClaimRecord, EpisodeRecord


class DeletionStore(Protocol):
    """Remove records and mark graphs during update and delete writes."""

    def delete_claims(self, graph_uuid: str, uuids: list[str]) -> None:
        """Remove claims permanently from a graph."""

    def delete_facts(self, graph_uuid: str, uuids: list[str]) -> None:
        """Remove facts with their history and reviews."""

    def delete_episode(self, graph_uuid: str, uuid: str) -> None:
        """Remove an episode with its mentions and claims."""

    def delete_entity(self, graph_uuid: str, uuid: str) -> None:
        """Remove an entity with its mentions and claims."""

    def update_episode(self, graph_uuid: str, episode: EpisodeRecord) -> EpisodeRecord:
        """Replace the stored episode row with the supplied record."""

    def claims_about_entity(
        self, graph_uuid: str, entity_uuid: str
    ) -> list[ClaimRecord]:
        """Return claims whose subject or object is the entity."""

    def entities_without_support(self, graph_uuid: str) -> list[str]:
        """Return non-user entities with no claims and no mentions."""

    def set_graph_deleting(self, tenant: str, graph_uuid: str, deleting: bool) -> None:
        """Set or clear the lifecycle status of a graph."""

    def fail_graph_tasks(self, tenant: str, graph_uuid: str, code: str) -> int:
        """Fail unfinished tasks of a graph and return the number failed."""

    def delete_graph_state(self, graph_uuid: str) -> None:
        """Remove the version and lease state of a deleted graph."""

    def delete_graph(self, tenant: str, graph_uuid: str) -> None:
        """Remove a graph's data rows while keeping its task tombstones."""

    def delete_user(self, tenant: str, uuid: str) -> None:
        """Remove a user and the graph that held its memory."""
