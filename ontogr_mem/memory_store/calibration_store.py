"""Port for reading claims used by policy calibration."""

from typing import Protocol

from ontogr_mem.models.records import ClaimRecord


class CalibrationStore(Protocol):
    """Read correction evidence in one transaction."""

    def correction_statistics(
        self, tenant: str, graph_uuid: str | None
    ) -> dict[tuple[str, str], list[ClaimRecord]]:
        """Return claims and markers grouped by slot in one tenant scope."""
