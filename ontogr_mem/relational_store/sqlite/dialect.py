"""SQLite SQL fragments and driver behavior for shared repositories."""

import sqlite3
from collections.abc import Sequence
from typing import Any

from ontogr_mem.relational_store.sql.dialect import SqlDialect


class SqliteDialect(SqlDialect):
    """Provide SQLite expressions and transaction statements."""

    @property
    def placeholder(self) -> str:
        """Return SQLite's parameter marker."""
        return "?"

    def json_value(self, column: str) -> str:
        """Return SQLite's scalar JSON expression with a bound path."""
        return f"json_extract({column}, {self.placeholder})"

    def json_elements(self, column: str, path: bool = False) -> str:
        """Return SQLite's JSON array element table expression."""
        suffix = f", {self.placeholder}" if path else ""
        return f"json_each({column}{suffix})"

    def ascii_like(self, column: str) -> str:
        """Return SQLite's ASCII case-insensitive LIKE expression."""
        return f"{column} LIKE {self.placeholder} ESCAPE '\\'"

    def text_contains(self, column: str) -> str:
        """Return SQLite's substring test for a bound value."""
        return f"instr({column}, {self.placeholder}) > 0"

    def text_order(self, column: str) -> str:
        """Return SQLite's default text sort expression."""
        return column

    def json_parameter(self, value: Any) -> Any:
        """Return a JSON scalar unchanged for SQLite parameter binding."""
        return value

    def table_names(self) -> str:
        """Return SQLite's table catalog query."""
        return "SELECT name FROM sqlite_master WHERE type = 'table'"

    def table_columns(self, table: str) -> str:
        """Return SQLite's table column catalog query."""
        escaped = table.replace("'", "''")
        return f"SELECT name FROM pragma_table_info('{escaped}')"

    @property
    def insertion_order(self) -> str:
        """Return SQLite's rowid insertion-order expression."""
        return "rowid"

    def row_identifier(self, table: str) -> tuple[str, ...]:
        """Return SQLite's rowid pseudo-column as the row key."""
        return ("rowid",)

    def lease_clock(self, process_time: float) -> tuple[str, Sequence[Any]]:
        """Return a bound process clock value for lease comparisons."""
        return self.placeholder, (process_time,)

    @property
    def begin_write(self) -> str:
        """Return SQLite's immediate write transaction statement."""
        return "BEGIN IMMEDIATE"

    @property
    def begin_read(self) -> str:
        """Return SQLite's read transaction statement."""
        return "BEGIN"

    def is_unique_violation(self, error: Exception) -> bool:
        """Return whether a SQLite exception is an integrity violation."""
        return isinstance(error, sqlite3.IntegrityError)
