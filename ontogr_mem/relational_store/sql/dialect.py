"""Database-specific SQL fragments used by shared repositories."""

from collections.abc import Sequence
from typing import Any, Protocol


class SqlDialect(Protocol):
    """Provide SQL expressions and driver behavior for one database."""

    @property
    def placeholder(self) -> str:
        """Return the parameter marker used by generated SQL."""

    def json_value(self, column: str) -> str:
        """Return a JSON scalar expression whose path is a bound parameter."""

    def json_elements(self, column: str, path: bool = False) -> str:
        """Return a table expression for JSON array elements."""

    def ascii_like(self, column: str) -> str:
        """Return an ASCII case-insensitive LIKE expression."""

    def text_contains(self, column: str) -> str:
        """Return a substring test for a bound value."""

    def json_parameter(self, value: Any) -> Any:
        """Adapt a value for comparison with a JSON scalar expression."""

    def text_order(self, column: str) -> str:
        """Return a text expression ordered by the store's byte order."""

    def table_names(self) -> str:
        """Return a query that lists the database's table names."""

    def table_columns(self, table: str) -> str:
        """Return a query that lists columns for one table name."""

    @property
    def insertion_order(self) -> str:
        """Return the stable insertion-order column expression."""

    def row_identifier(self, table: str) -> tuple[str, ...]:
        """Return the key columns used to target updates in one table."""

    def lease_clock(self, process_time: float) -> tuple[str, Sequence[Any]]:
        """Return a clock expression and its parameters for lease comparisons."""

    @property
    def begin_write(self) -> str:
        """Return the statement that begins a write transaction."""

    @property
    def begin_read(self) -> str:
        """Return the statement that begins a read transaction."""

    def is_unique_violation(self, error: Exception) -> bool:
        """Return whether a driver exception reports a unique constraint conflict."""
