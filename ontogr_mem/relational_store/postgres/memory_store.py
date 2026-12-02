"""Store memory records in PostgreSQL transactions."""

import asyncio
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from threading import Condition
from typing import Any, TypeVar

import psycopg

from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.relational_store.postgres.database import (
    PostgresConnection,
    PostgresDatabase,
)
from ontogr_mem.relational_store.postgres.dialect import PostgresDialect
from ontogr_mem.relational_store.postgres.schema import PostgresSchema
from ontogr_mem.relational_store.sql.transaction import SqlTransaction


T = TypeVar("T")


class PostgresMemoryStore:
    """Run memory store transactions on a bounded PostgreSQL connection pool."""

    def __init__(self, url: str, *, worker_concurrency: int = 4) -> None:
        """Open the PostgreSQL pool and create its schema."""
        self._database = PostgresDatabase(url, worker_concurrency)
        self._pool = self._database.connect()
        self._dialect = PostgresDialect()
        self._closed = False
        self._pool_closed = False
        self._active = 0
        self._idle = Condition()
        self._initialize_schema()

    async def write(self, work: Callable[[MemoryStoreTransaction], T]) -> T:
        """Run and commit a write callback after taking the schema lock."""
        return await asyncio.to_thread(
            lambda: self._run(work, self._dialect.begin_write, locked=True)
        )

    async def read(self, work: Callable[[MemoryStoreTransaction], T]) -> T:
        """Run a callback against a read-only repeatable-read snapshot."""
        return await asyncio.to_thread(
            lambda: self._run(work, self._dialect.begin_read, locked=False)
        )

    async def close(self) -> None:
        """Close the connection pool."""
        await asyncio.to_thread(self._close)

    async def vacuum(self) -> None:
        """Run plain VACUUM on an autocommit connection."""
        await asyncio.to_thread(self._vacuum)

    def _initialize_schema(self) -> None:
        """Create all tables under the same transaction lock used by writers."""
        with self._pool.connection() as connection:
            connection.execute("BEGIN ISOLATION LEVEL READ COMMITTED")
            self._lock_schema(connection)
            connection.execute(f'CREATE SCHEMA IF NOT EXISTS "{self._database.schema}"')
            wrapped = PostgresConnection(connection)
            for statement in PostgresSchema.statements():
                wrapped.execute(statement)
            connection.execute("COMMIT")

    def _run(
        self,
        work: Callable[[MemoryStoreTransaction], T],
        begin: str,
        *,
        locked: bool,
    ) -> T:
        """Run a callback in one transaction and commit unless it raises."""
        with self._operation(), self._pool.connection() as connection:
            try:
                connection.execute(begin)
                if locked:
                    self._lock_schema(connection)
                result = work(
                    SqlTransaction(PostgresConnection(connection), self._dialect)
                )
                connection.execute("COMMIT")
                return result
            except BaseException:
                # A lost connection cannot roll back. The server already has, and the
                # original error is the one the caller needs.
                with suppress(psycopg.Error):
                    connection.execute("ROLLBACK")
                raise

    @contextmanager
    def _operation(self) -> Generator[None]:
        """Count a running operation so that close can wait for it."""
        with self._idle:
            if self._closed:
                raise RuntimeError("Memory store is closed.")
            self._active += 1
        try:
            yield
        finally:
            with self._idle:
                self._active -= 1
                self._idle.notify_all()

    def _lock_schema(self, connection: Any) -> None:
        """Take the transaction-scoped lock for this schema."""
        connection.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            (self._database.schema,),
        )

    def _vacuum(self) -> None:
        """Vacuum the current schema outside a transaction."""
        with self._operation(), self._pool.connection() as connection:
            connection.execute("VACUUM")

    def _close(self) -> None:
        """Reject new operations, wait for running ones and close the pool once.

        Every call returns only after the pool has been closed, including calls
        made while another call is still waiting for running operations.
        """
        with self._idle:
            if self._closed:
                self._idle.wait_for(lambda: self._pool_closed)
                return
            self._closed = True
            self._idle.wait_for(lambda: self._active == 0)
        try:
            self._database.close()
        finally:
            with self._idle:
                self._pool_closed = True
                self._idle.notify_all()
