"""Open and initialize the SQLite connections used by the memory store."""

import sqlite3
from pathlib import Path

from ontogr_mem.relational_store.sqlite.schema import SqliteSchema


class SqliteDatabase:
    """Open SQLite connections with memory store pragmas and tables in place."""

    def __init__(self, path: Path) -> None:
        """Store the path used to open each connection."""
        self._path = path

    def connect(self) -> sqlite3.Connection:
        """Open a configured connection and initialize its schema."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            self._path, timeout=5, isolation_level=None, check_same_thread=False
        )
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA secure_delete = ON")
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(SqliteSchema.SCRIPT)
        except BaseException:
            connection.close()
            raise
        return connection
