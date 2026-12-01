"""Render a tenant's stored rows as deterministic JSON lines."""

import json
from collections.abc import Mapping
from typing import Any

from ontogr_mem.errors import NotFoundError
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction


SCHEMA_VERSION = 1
EXPORT_ACTION = "data.export"

EXPORTED_TABLES: tuple[str, ...] = (
    "users",
    "graphs",
    "settings",
    "episodes",
    "mentions",
    "entities",
    "claims",
    "facts",
    "fact_history",
    "merges",
    "judgments",
    "documents",
    "reviews",
    "policies",
    "context_templates",
    "feedback",
    "archive",
    "lessons",
)

NOT_EXPORTED_TABLES: tuple[tuple[str, str], ...] = (
    ("access_events", "Access timestamps used only to score importance."),
    ("importance", "Scores recomputed by each consolidation run."),
    (
        "reflection_watermarks",
        "Progress markers of reflection, which the next run recomputes from episodes.",
    ),
    ("embeddings", "Vector cache shared by every tenant and keyed by text hash."),
    ("origins", "Copy-detection index of text shingles, rebuilt from episode text."),
    ("outbox", "Pending projection operations derived from the stored rows."),
    ("tasks", "Work queue records and their operational payloads."),
    ("task_sequence", "Global queue counter with no tenant rows."),
    ("idempotency_keys", "Request deduplication keys that point at task records."),
    ("graph_state", "Graph write version and writer lease, which are operational."),
    ("audit_log", "Hash chain read through the audit API, which spans every tenant."),
    ("jobs", "Job queue state of the job store, keyed by tenant identifier."),
    ("erasures", "Erasure request records of the job store, not memory rows."),
    ("audit_rows", "Hash chain of the job store's own audit, separate from audit_log."),
    ("operation_rows", "Timing and usage records of operations, not memory rows."),
)


class TenantExporter:
    """Read one tenant's rows and encode them as JSON lines."""

    def __init__(self, memory_store: MemoryStore, tenant: str) -> None:
        """Bind the exporter to one tenant's rows."""
        self._memory_store = memory_store
        self._tenant = tenant

    async def lines(self, graph_uuid: str | None) -> list[str]:
        """Return a header line followed by one line per stored row.

        The header carries the schema version. Each row line names its table and
        holds the row's columns. Tables appear in ``EXPORTED_TABLES`` order and rows
        are sorted by primary key, so two exports of unchanged data are identical.
        Each call appends one audit entry with the graph identifier and the row
        count of every exported table. The entry holds no row content.

        Args:
            graph_uuid: Graph to export. None exports every graph of the tenant.

        Raises:
            NotFoundError: The graph does not belong to the tenant.
        """

        def export(transaction: MemoryStoreTransaction) -> dict[str, list[Any]]:
            if graph_uuid is not None and graph_uuid not in (
                transaction.tenant_graph_uuids(self._tenant)
            ):
                raise NotFoundError(f"Graph {graph_uuid} does not exist")
            sections = transaction.export_rows(self._tenant, graph_uuid)
            transaction.append_audit(
                self._tenant,
                self._tenant,
                EXPORT_ACTION,
                {
                    "graph_uuid": graph_uuid,
                    "row_counts": {
                        table: len(sections[table]) for table in EXPORTED_TABLES
                    },
                },
            )
            return sections

        sections = await self._memory_store.write(export)
        header = {
            "schema_version": SCHEMA_VERSION,
            "tenant": self._tenant,
            "graph_uuid": graph_uuid,
        }
        lines = [_encode(header)]
        for table in EXPORTED_TABLES:
            lines.extend(
                _encode({"table": table, "row": row}) for row in sections[table]
            )
        return lines


def _encode(value: Mapping[str, Any]) -> str:
    """Encode one JSON value with sorted keys and no insignificant whitespace."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
