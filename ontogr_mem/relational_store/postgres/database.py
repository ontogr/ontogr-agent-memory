"""Manage the PostgreSQL connection pool for a memory store."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, LiteralString, cast

import psycopg
from psycopg import ClientCursor
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from ontogr_mem.errors import ConfigurationError


SCHEMA_PATTERN = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


class HybridRow(dict[str, Any]):
    """Provide named and positional access to a PostgreSQL result row."""

    def __getitem__(self, key: str | int) -> Any:
        """Return a column by name or its position in the result."""
        if isinstance(key, int):
            return tuple(self.values())[key]
        return super().__getitem__(key)


class PostgresCursor:
    """Translate shared SQL markers and expose rows from one driver cursor."""

    def __init__(self, cursor: Any) -> None:
        """Wrap a psycopg cursor created for one statement."""
        self._cursor = cursor

    @property
    def rowcount(self) -> int:
        """Return the number of rows affected by the statement."""
        return self._cursor.rowcount

    def fetchone(self) -> HybridRow | None:
        """Fetch one row with access by name or position."""
        row = self._cursor.fetchone()
        return None if row is None else HybridRow(row)

    def fetchall(self) -> list[HybridRow]:
        """Fetch all rows with access by name or position."""
        return [HybridRow(row) for row in self._cursor.fetchall()]

    def __iter__(self) -> PostgresCursor:
        """Return an iterator over the result rows."""
        return self

    def __next__(self) -> HybridRow:
        """Return the next row or stop at the end of the result."""
        row = self.fetchone()
        if row is None:
            raise StopIteration
        return row


class PostgresConnection:
    """Expose shared SQL through a psycopg connection."""

    def __init__(self, connection: psycopg.Connection[Any]) -> None:
        """Bind a psycopg connection for one store transaction."""
        self._connection = connection

    def execute(self, statement: str, parameters: Sequence[Any] = ()) -> PostgresCursor:
        """Translate shared placeholders and execute one SQL statement."""
        cursor = self._connection.cursor(row_factory=dict_row)
        adapted = tuple(
            int(value) if isinstance(value, bool) else value for value in parameters
        )
        cursor.execute(cast(LiteralString, _translate_sql(statement)), adapted)
        return PostgresCursor(cursor)


def _translate_sql(statement: str) -> str:
    """Translate qmark placeholders and escape literal percent signs."""
    output: list[str] = []
    index = 0
    quote: str | None = None
    while index < len(statement):
        character = statement[index]
        following = statement[index + 1] if index + 1 < len(statement) else ""
        if quote is not None:
            if character == "%":
                output.append("%%")
            else:
                output.append(character)
            if character == quote:
                if following == quote:
                    output.append(following)
                    index += 1
                else:
                    quote = None
        elif character in ("'", '"'):
            quote = character
            output.append(character)
        elif character == "?":
            output.append("%s")
        elif character == "%":
            output.append("%%")
        else:
            output.append(character)
        index += 1
    return "".join(output)


class PostgresDatabase:
    """Open a bounded PostgreSQL pool and identify its active schema."""

    def __init__(self, url: str, worker_concurrency: int) -> None:
        """Create a pool sized for the configured worker concurrency."""
        if worker_concurrency < 1:
            raise ConfigurationError(
                "Expected at least one worker.", "worker_concurrency"
            )
        self.url = url
        self.schema = self._schema_from_url(url)
        self.pool = ConnectionPool(
            conninfo=url,
            min_size=1,
            max_size=3 * worker_concurrency,
            open=True,
            kwargs={
                "autocommit": True,
                "cursor_factory": ClientCursor,
                "row_factory": dict_row,
            },
        )

    @staticmethod
    def _schema_from_url(url: str) -> str:
        """Read and validate the startup search_path schema."""
        options = str(conninfo_to_dict(url).get("options", ""))
        match = re.search(r"(?:^|\s)-c\s*search_path\s*=\s*([^\s]+)", options)
        schema = match.group(1) if match else "public"
        if not SCHEMA_PATTERN.fullmatch(schema):
            raise ConfigurationError(
                "Expected search_path to name one lowercase schema.", "state_url"
            )
        return schema

    def connect(self) -> Any:
        """Return the pool used to lease PostgreSQL connections."""
        return self.pool

    def close(self) -> None:
        """Close the pool and its connections."""
        self.pool.close()
