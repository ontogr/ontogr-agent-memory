"""PostgreSQL SQL expressions and transaction behavior."""

from collections.abc import Sequence
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from ontogr_mem.relational_store.sql.dialect import SqlDialect


class PostgresDialect(SqlDialect):
    """Provide PostgreSQL expressions and connection behavior."""

    @property
    def placeholder(self) -> str:
        """Return the shared SQL parameter marker."""
        return "?"

    def json_value(self, column: str) -> str:
        """Return the JSON value selected by a bound JSON path."""
        return (
            f"NULLIF(jsonb_path_query_first({column}::jsonb, ?::jsonpath), "
            "'null'::jsonb)"
        )

    def json_elements(self, column: str, path: bool = False) -> str:
        """Return JSON array elements, optionally selected through a JSON path."""
        if path:
            array = (
                "(SELECT CASE WHEN selected.value IS NULL THEN '[]'::jsonb "
                "WHEN jsonb_typeof(selected.value) = 'array' "
                "THEN selected.value ELSE jsonb_build_array(selected.value) END "
                "FROM (SELECT jsonb_path_query_first("
                f"{column}::jsonb, ?::jsonpath) AS value) AS selected)"
            )
            return f"jsonb_array_elements({array})"
        return f"jsonb_array_elements_text({column}::jsonb)"

    def ascii_like(self, column: str) -> str:
        """Return a case-insensitive LIKE expression with ASCII folding."""
        return f'lower({column} COLLATE "C") LIKE lower(? COLLATE "C") ESCAPE \'\\\''

    def text_contains(self, column: str) -> str:
        """Return a substring test for JSON scalar text or a text column."""
        return f"strpos({column} #>> '{{}}', ?) > 0"

    def text_order(self, column: str) -> str:
        """Return a text expression ordered by byte value."""
        return f'{column} COLLATE "C"'

    def json_parameter(self, value: Any) -> Jsonb:
        """Adapt a Python scalar to PostgreSQL JSONB comparison semantics."""
        return Jsonb(value)

    def table_names(self) -> str:
        """Return a query that lists tables in the active schema."""
        return (
            "SELECT table_name AS name FROM information_schema.tables "
            "WHERE table_schema = current_schema() AND table_type = 'BASE TABLE'"
        )

    def table_columns(self, table: str) -> str:
        """Return the active schema's columns for one safely quoted table name."""
        escaped_table = table.replace("'", "''")
        return (
            "SELECT column_name AS name FROM information_schema.columns "
            "WHERE table_schema = current_schema() "
            f"AND table_name = '{escaped_table}'"
        )

    @property
    def insertion_order(self) -> str:
        """Return the origin identity column used to preserve insertion order."""
        return "seq"

    def row_identifier(self, table: str) -> tuple[str, ...]:
        """Return primary-key columns for one table used by erasure scrubbing."""
        keys = {
            "users": ("uuid",),
            "graphs": ("uuid",),
            "tasks": ("uuid",),
            "episodes": ("uuid",),
            "entities": ("uuid",),
            "mentions": ("uuid",),
            "claims": ("uuid",),
            "facts": ("uuid",),
            "fact_history": ("fact_uuid", "known_from"),
            "outbox": ("seq",),
            "settings": ("tenant", "graph_uuid", "kind"),
            "merges": ("uuid",),
            "judgments": ("uuid",),
            "policies": ("tenant", "graph_uuid", "version"),
            "reviews": ("uuid",),
            "context_templates": ("uuid",),
            "idempotency_keys": ("tenant", "key"),
            "feedback": ("uuid",),
            "archive": ("graph_uuid", "target_uuid"),
            "lessons": ("uuid",),
            "reflection_watermarks": ("graph_uuid", "session_id"),
        }
        return keys[table]

    def lease_clock(self, process_time: float) -> tuple[str, Sequence[Any]]:
        """Return PostgreSQL's wall clock for lease comparisons."""
        return "extract(epoch from clock_timestamp())::double precision", ()

    @property
    def begin_write(self) -> str:
        """Return the write isolation statement."""
        return "BEGIN ISOLATION LEVEL READ COMMITTED"

    @property
    def begin_read(self) -> str:
        """Return a read-only repeatable-read transaction statement."""
        return "BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY"

    def is_unique_violation(self, error: Exception) -> bool:
        """Return whether a driver exception reports a unique constraint conflict."""
        return isinstance(error, psycopg.errors.UniqueViolation)
