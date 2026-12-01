"""Remove origin rows that belong to claims erased for one person."""

from typing import Protocol


class OriginErasureTransaction(Protocol):
    """Memory store reads and deletes needed to remove hashed origins."""

    def origins_of_claims(self, graph_uuid: str, claim_uuids: list[str]) -> list[str]:
        """Return origin identifiers stored on the given claims."""

    def delete_origins(self, graph_uuid: str, origin_ids: list[str]) -> None:
        """Delete every origin row of the given identifiers in one graph."""


class OriginEraser:
    """Erase the copy index entries of permanently removed claims."""

    def erase(
        self,
        transaction: OriginErasureTransaction,
        graph_uuid: str,
        claim_uuids: list[str],
    ) -> int:
        """Delete origin rows and return how many origins were removed."""
        origin_ids = transaction.origins_of_claims(graph_uuid, claim_uuids)
        transaction.delete_origins(graph_uuid, origin_ids)
        return len(origin_ids)
