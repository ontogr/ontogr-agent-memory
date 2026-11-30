"""Store tenant-scoped memory records in SQLite transactions."""

import asyncio
from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import TypeVar

from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.relational_store.sql.transaction import SqlTransaction
from ontogr_mem.relational_store.sqlite.database import SqliteDatabase
from ontogr_mem.relational_store.sqlite.dialect import SqliteDialect


T = TypeVar("T")


class SqliteMemoryStore:
    """Serialize access to a SQLite connection and offload transactions."""

    def __init__(self, path: Path) -> None:
        """Open the database at the given path."""
        self._connection = SqliteDatabase(path).connect()
        self._dialect = SqliteDialect()
        self._lock = Lock()
        self._closed = False

    async def write(self, work: Callable[[MemoryStoreTransaction], T]) -> T:
        """Run and commit a write transaction off the event loop."""
        return await asyncio.to_thread(
            lambda: self._run(work, self._dialect.begin_write)
        )

    async def read(self, work: Callable[[MemoryStoreTransaction], T]) -> T:
        """Run a read callback against one snapshot off the event loop."""
        return await asyncio.to_thread(
            lambda: self._run(work, self._dialect.begin_read)
        )

    async def close(self) -> None:
        """Close after any transaction holding the connection finishes."""
        await asyncio.to_thread(self._disconnect)

    async def vacuum(self) -> None:
        """Checkpoint the WAL and compact the database after a committed purge."""
        await asyncio.to_thread(self._vacuum)

    def _vacuum(self) -> None:
        with self._lock:
            self._connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._connection.execute("VACUUM")

    def _disconnect(self) -> None:
        with self._lock:
            if not self._closed:
                self._connection.close()
                self._closed = True

    def _run(self, work: Callable[[MemoryStoreTransaction], T], begin: str) -> T:
        """Keep the connection locked until commit or rollback."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Memory store is closed.")
            self._connection.execute(begin)
            try:
                result = work(SqlTransaction(self._connection, self._dialect))
                self._connection.commit()
            except BaseException:
                self._connection.rollback()
                raise
            return result
