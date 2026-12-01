"""Memory store port for hashed text origins and their claim links."""

from collections.abc import Mapping, Sequence
from typing import Protocol


class OriginStore(Protocol):
    """Read and write the origin index of one memory store transaction."""

    def origin_candidates(
        self,
        graph_uuid: str,
        text_hash: str,
        shingles: list[int],
        *,
        max_candidates: int,
    ) -> list[tuple[str, str, int]]:
        """Return candidate texts ordered by shared shingles, then by first write."""

    def insert_origin(
        self,
        graph_uuid: str,
        origin_id: str,
        text_hash: str,
        shingles: list[int],
    ) -> None:
        """Store one hashed text key and its shingles under one origin."""

    def claims_by_origin(
        self,
        graph_uuid: str,
        origin_ids: list[str],
    ) -> dict[str, list[str]]:
        """Return claim identifiers keyed by the origin that wrote them."""

    def delete_origins(self, graph_uuid: str, origin_ids: list[str]) -> None:
        """Remove every stored row of the given origins in one graph."""

    def origin_of_text(self, graph_uuid: str, text_hash: str) -> str | None:
        """Return the origin that first wrote one exact normalized text."""

    def origin_shingles(self, graph_uuid: str, text_hash: str) -> frozenset[int]:
        """Return the stored shingles of one text, excluding its exact key."""

    def origin_shingle_counts(
        self, graph_uuid: str, shingles: Sequence[int]
    ) -> dict[int, int]:
        """Return how many distinct origins wrote each shingle."""

    def origins_of_claims(
        self, graph_uuid: str, claim_uuids: Sequence[str]
    ) -> list[str]:
        """Return the distinct origin identifiers behind the given claims."""

    def update_claim_origins(self, graph_uuid: str, values: Mapping[str, str]) -> None:
        """Persist the resolved origin of each claim."""

    def clear_claim_origins(self, graph_uuid: str, claim_uuids: list[str]) -> None:
        """Forget the origin of claims so that it is resolved again."""
