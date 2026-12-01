"""Port for reading, purging and rewriting records during person erasure."""

from typing import Any, Protocol

from ontogr_mem.models.privacy import ErasureRows
from ontogr_mem.models.tasks import Task, TaskResult


class ErasureStore(Protocol):
    """Memory store operations used by one erasure transaction."""

    def erasure_rows(self, tenant: str, graph_uuid: str) -> ErasureRows:
        """Read every row of a tenant and graph that can hold personal text."""

    def scrub_records(
        self,
        graph_uuid: str,
        strings: list[str],
        replacement: str,
        *,
        dry_run: bool = False,
    ) -> dict[str, int]:
        """Rewrite matching text and return changed row counts."""

    def delete_claims(self, graph_uuid: str, uuids: list[str]) -> None:
        """Remove claims permanently."""

    def delete_facts(self, graph_uuid: str, uuids: list[str]) -> None:
        """Remove facts and their history."""

    def delete_episode_rows(self, graph_uuid: str, uuid: str) -> None:
        """Remove an episode and its mentions without deleting kept claims."""

    def delete_entity(self, graph_uuid: str, uuid: str) -> None:
        """Remove an entity and its direct mentions and claims."""

    def delete_erasure_rows(
        self, table: str, graph_uuid: str, values: list[str]
    ) -> None:
        """Remove auxiliary rows selected for erasure."""

    def delete_outbox_ops(self, graph_uuid: str, uuids: list[str]) -> None:
        """Drop queued operations for rows that no longer exist."""

    def delete_embeddings(self, model: str, text_hashes: list[str]) -> None:
        """Drop cached vectors by content hash."""

    def fail_episode_tasks(
        self, tenant: str, graph_uuid: str, episode_uuids: list[str], code: str
    ) -> int:
        """Fail unfinished tasks whose episode was erased."""

    def rewrite_audit(
        self,
        tenant: str,
        replacements: dict[str, str],
        *,
        actor: str,
        plan_token: str,
        event: dict[str, Any] | None = None,
    ) -> int:
        """Reseal audit rows and append an erasure event."""

    def complete_erasure_task(self, uuid: str, result: TaskResult) -> Task:
        """Store and return the terminal erasure task."""
