"""Report the independent evidence behind a derived fact."""

from collections.abc import Sequence

from ontogr_mem.models.records import ClaimRecord


class SupportCalculator:
    """Count distinct origins and map the count to reported confidence."""

    def calculate(
        self, claims: Sequence[ClaimRecord]
    ) -> tuple[int | None, float | None]:
        """Return the support count and confidence, or None without a source."""
        origins = {
            claim.origin_id or claim.source_id
            for claim in claims
            if claim.origin_id is not None or claim.source_id is not None
        }
        if not origins:
            return None, None
        count = len(origins)
        confidence = round(min(1.0, 0.5 + 0.05 * (count - 1)), 4)
        return count, confidence
