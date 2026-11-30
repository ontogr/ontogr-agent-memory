"""Port for cached vectors and pending projection operations."""

from typing import Any, Protocol

from ontogr_mem.models.records import OutboxRow


class ProjectionStore(Protocol):
    """Read and change cached vectors and the outbox in one transaction."""

    def get_embeddings(
        self, model: str, text_hashes: list[str]
    ) -> dict[str, list[float]]:
        """Read cached vectors by model and text hash."""

    def put_embeddings(self, model: str, vectors: dict[str, list[float]]) -> None:
        """Cache vectors under their model and text hashes."""

    def append_outbox(
        self, graph_uuid: str, task_uuid: str, ops: list[dict[str, Any]]
    ) -> None:
        """Append projection operations in the supplied order."""

    def pending_outbox(self, graph_uuid: str, limit: int) -> list[OutboxRow]:
        """Read the next unapplied projection updates in sequence order."""

    def mark_outbox_applied(self, seqs: list[int]) -> None:
        """Acknowledge projection updates after they have been applied."""
