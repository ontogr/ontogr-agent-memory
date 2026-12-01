"""Database access shared by integration tests."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from typing import Any, SupportsIndex, overload

import psycopg


class _Row(tuple):
    """A database row addressable by column name and position."""

    def __new__(cls, values: Iterable[Any], columns: tuple[str, ...]) -> _Row:
        row = super().__new__(cls, values)
        row.columns = columns
        return row

    @overload
    def __getitem__(self, key: str) -> Any: ...

    @overload
    def __getitem__(self, key: SupportsIndex | slice) -> Any: ...

    def __getitem__(self, key: SupportsIndex | slice | str) -> Any:
        if isinstance(key, str):
            key = self.columns.index(key)
        return super().__getitem__(key)


def _postgres_row(cursor: Any) -> Any:
    columns = tuple(column.name for column in cursor.description or ())
    return lambda values: _Row(values, columns)


def _sqlite_row(cursor: Any, values: tuple[Any, ...]) -> _Row:
    return _Row(values, tuple(column[0] for column in cursor.description))


class StateDatabase:
    """Open the test state database and commit writes when the context exits."""

    def __init__(self, settings: Any) -> None:
        """Select the database backend from the application's settings."""
        self.state_url = settings.state_url
        self.backend = (
            "sqlite" if self.state_url.startswith("sqlite:///") else "postgresql"
        )
        self.connection: Any = None

    def __enter__(self) -> StateDatabase:
        """Open a connection and begin a transaction."""
        if self.backend == "sqlite":
            self.connection = sqlite3.connect(self.state_url.removeprefix("sqlite:///"))
            self.connection.row_factory = _sqlite_row
        else:
            self.connection = psycopg.connect(self.state_url, row_factory=_postgres_row)
        return self

    def __exit__(self, exception_type: Any, exception: Any, traceback: Any) -> None:
        """Commit on success, roll back on error, and close the connection."""
        if self.connection is None:
            return
        try:
            if exception_type is None:
                self.connection.commit()
            else:
                self.connection.rollback()
        finally:
            self.connection.close()

    def execute(self, statement: str, parameters: Iterable[Any] = ()) -> Any:
        """Execute SQL and return its cursor."""
        if self.connection is None:
            raise RuntimeError("StateDatabase must be used as a context manager.")
        if self.backend == "postgresql":
            statement = statement.replace("?", "%s")
        return self.connection.execute(statement, tuple(parameters))

    def run(self, statement: str, parameters: Iterable[Any] = ()) -> None:
        """Execute a statement when its result rows are not needed."""
        self.execute(statement, parameters)

    def fetch_all(self, statement: str, parameters: Iterable[Any] = ()) -> list[Any]:
        """Execute a query and return all rows."""
        return self.execute(statement, parameters).fetchall()

    def fetch_one(self, statement: str, parameters: Iterable[Any] = ()) -> Any:
        """Execute a query and return its first row, if present."""
        return self.execute(statement, parameters).fetchone()

    def list_tables(self) -> list[str]:
        """Return tables in the active database schema."""
        if self.backend == "sqlite":
            rows = self.fetch_all("SELECT name FROM sqlite_master WHERE type='table'")
        else:
            rows = self.fetch_all(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = current_schema() AND table_type = 'BASE TABLE'"
            )
        return [row[0] for row in rows]

    def list_columns(self, table: str) -> list[str]:
        """Return column names for a table in the active schema."""
        if self.backend == "sqlite":
            return [row[1] for row in self.fetch_all(f'PRAGMA table_info("{table}")')]
        rows = self.fetch_all(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = ? "
            "ORDER BY ordinal_position",
            (table,),
        )
        return [row[0] for row in rows]
