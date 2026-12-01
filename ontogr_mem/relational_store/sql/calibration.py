"""Read correction evidence from the relational store."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from ontogr_mem.models.claims import ReportLink
from ontogr_mem.models.records import ClaimRecord
from ontogr_mem.relational_store.sql.repository import Repository


class CalibrationRepository(Repository):
    """Read correction claims on a transaction connection."""

    def correction_statistics(
        self, tenant: str, graph_uuid: str | None
    ) -> dict[tuple[str, str], list[ClaimRecord]]:
        """Return claims and markers grouped by slot in one tenant scope."""
        if graph_uuid is None:
            rows = self._connection.execute(
                """
                SELECT * FROM claims WHERE tenant = ?
                ORDER BY graph_uuid, subject_uuid, predicate, recorded_at, uuid
                """,
                (tenant,),
            ).fetchall()
        else:
            rows = self._connection.execute(
                """
                SELECT * FROM claims
                WHERE tenant = ? AND graph_uuid = ?
                ORDER BY subject_uuid, predicate, recorded_at, uuid
                """,
                (tenant, graph_uuid),
            ).fetchall()
        grouped: dict[tuple[str, str], list[ClaimRecord]] = {}
        for row in rows:
            grouped.setdefault((row["subject_uuid"], row["predicate"]), []).append(
                self._claim(row)
            )
        return grouped

    def _claim(self, values: Mapping[str, Any]) -> ClaimRecord:
        record = self._record(
            ClaimRecord,
            values,
            json_fields=("via", "attributes"),
            time_fields=("valid_at", "invalid_at", "observed_at", "recorded_at"),
            bool_fields=("inferred",),
        )
        return replace(
            record, via=[ReportLink.model_validate(link) for link in record.via]
        )
