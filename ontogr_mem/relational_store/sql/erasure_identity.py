"""Read the stored rows an erasure discovery needs to inspect."""

import json
from collections.abc import Mapping
from typing import Any

from ontogr_mem.models.privacy import ErasureRow, ErasureRows
from ontogr_mem.relational_store.sql.erasure_columns import (
    ERASURE_TABLES,
    JSON_COLUMNS,
)


class ErasureRowReader:
    """Read declared identity and relationship columns on a transaction."""

    _connection: Any

    def erasure_rows(self, tenant: str, graph_uuid: str) -> ErasureRows:
        """Read the required discovery columns in their declared scopes."""
        rows: ErasureRows = {}
        for table, spec in ERASURE_TABLES.items():
            value = tenant if spec.scope == "tenant" else graph_uuid
            selected = self._connection.execute(
                f"SELECT {spec.columns} FROM {table} WHERE {spec.scope} = ?", (value,)
            )
            records = [self._decode(row) for row in selected]
            if records:
                rows[table] = records
        return rows

    @staticmethod
    def _decode(row: Mapping[str, Any]) -> ErasureRow:
        """Decode structured columns and retain malformed legacy text for discovery."""
        record: ErasureRow = dict(row)
        for column, value in record.items():
            if column not in JSON_COLUMNS and column not in {"profile", "registry"}:
                continue
            if isinstance(value, str):
                try:
                    record[column] = json.loads(value)
                except json.JSONDecodeError:
                    continue
        return record
