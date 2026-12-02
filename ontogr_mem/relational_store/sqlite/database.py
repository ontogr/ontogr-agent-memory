"""Open and initialize the SQLite connections used by the memory store."""

import os
import sqlite3
from pathlib import Path

from ontogr_mem.paths import ensure_directory
from ontogr_mem.relational_store.sqlite.schema import SqliteSchema


def _create_private_database_file(path: Path) -> None:
    """Create an empty database file that only its owner can read or write.

    An existing file is left as it is. The file is created before SQLite opens
    it, because SQLite applies the umask to the files it creates, and the
    write-ahead log and shared memory files take the mode of the database.
    When the file cannot be created, for example because the parent directory
    is missing or not writable, nothing is created here and SQLite raises its
    own error when it opens the path.
    """
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except (FileExistsError, FileNotFoundError, NotADirectoryError, PermissionError):
        return
    os.close(descriptor)


class SqliteDatabase:
    """Open SQLite connections with memory store pragmas and tables in place."""

    def __init__(self, path: Path) -> None:
        """Store the path used to open each connection."""
        self._path = path

    def connect(self) -> sqlite3.Connection:
        """Open a configured connection and initialize its schema."""
        ensure_directory(self._path.parent)
        _create_private_database_file(self._path)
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
