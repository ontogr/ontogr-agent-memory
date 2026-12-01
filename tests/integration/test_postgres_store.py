"""Check PostgreSQL transaction behavior and schema selection against a real server."""

import asyncio
import os
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from threading import Event
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql

import ontogr_mem.relational_store.sql.tasks as tasks_module
from ontogr_mem.relational_store.postgres.memory_store import PostgresMemoryStore


@pytest.fixture
async def postgres_store(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[PostgresMemoryStore, str, str]]:
    """Create a store in a unique schema and remove that schema afterward."""
    base_url = os.getenv(
        "INTEGRATION_POSTGRES_URL",
        "postgresql://memory:memorytest123@localhost:15433/memory",
    )
    schema = f"ontogr_test_{uuid4().hex}"
    parts = urlsplit(base_url)
    query = dict(parse_qsl(parts.query))
    query["options"] = f"-csearch_path={schema}"
    url = urlunsplit(parts._replace(query=urlencode(query)))
    store: PostgresMemoryStore | None = None
    try:
        store = PostgresMemoryStore(url, worker_concurrency=1)
        yield store, schema, url
    finally:
        if store is not None:
            await store.close()
        with psycopg.connect(base_url, autocommit=True) as connection:
            connection.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                    sql.Identifier(schema)
                )
            )


class TestPostgresMemoryStore:
    """Verify the PostgreSQL store's transaction and schema guarantees."""

    async def test_write_takes_advisory_lock_before_reads(
        self, postgres_store: tuple[PostgresMemoryStore, str, str]
    ) -> None:
        """Wait for the first writer before a second write callback can run."""
        first_entered = Event()
        release_first = Event()
        second_entered = Event()

        def hold_first(transaction: object) -> None:
            first_entered.set()
            if not release_first.wait(timeout=5):
                raise TimeoutError("The first writer was not released.")

        store = postgres_store[0]
        first = asyncio.create_task(store.write(hold_first))
        assert await asyncio.to_thread(first_entered.wait, 5)
        second = asyncio.create_task(
            store.write(lambda transaction: second_entered.set())
        )
        second_waited = not await asyncio.to_thread(second_entered.wait, 0.2)
        release_first.set()
        await asyncio.gather(first, second)
        assert second_waited
        assert second_entered.is_set()

    async def test_read_rejects_writes(
        self, postgres_store: tuple[PostgresMemoryStore, str, str]
    ) -> None:
        """Reject a write statement issued by a read callback."""
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            await postgres_store[0].read(
                lambda transaction: transaction.insert_task("tenant", None, "test", {})
            )

    async def test_lease_uses_database_clock(
        self,
        postgres_store: tuple[PostgresMemoryStore, str, str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Keep a lease active when the process clock is years behind the server."""
        store = postgres_store[0]
        await store.write(
            lambda transaction: transaction.insert_task("tenant", None, "test", {})
        )

        class SkewedClock:
            @staticmethod
            def now(tz: object = None) -> datetime:
                return datetime(2000, 1, 1, tzinfo=UTC)

        with monkeypatch.context() as patch:
            patch.setattr(tasks_module, "datetime", SkewedClock)
            claimed = await store.write(
                lambda transaction: transaction.claim_task(
                    "worker-a", 60, tenant="tenant", types={"test"}
                )
            )
        assert claimed is not None
        again = await store.write(
            lambda transaction: transaction.claim_task(
                "worker-b", 60, tenant="tenant", types={"test"}
            )
        )
        assert again is None

    async def test_creates_schema_from_url_option(
        self, postgres_store: tuple[PostgresMemoryStore, str, str]
    ) -> None:
        """Create store tables under the schema selected by the connection URL."""
        _, schema, url = postgres_store
        with psycopg.connect(url) as connection:
            result = connection.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = %s AND table_name = 'graphs'",
                (schema,),
            ).fetchone()
        assert result == ("graphs",)

    async def test_counters_hold_values_beyond_32_bits(
        self, postgres_store: tuple[PostgresMemoryStore, str, str]
    ) -> None:
        """Queue a task after the queue counter passes the 32-bit range."""
        store, _, url = postgres_store
        with psycopg.connect(url, autocommit=True) as connection:
            connection.execute("UPDATE task_sequence SET value = %s", (2**31,))

        task = await store.write(
            lambda transaction: transaction.insert_task("tenant", None, "test", {})
        )

        with psycopg.connect(url) as connection:
            sequence = connection.execute(
                "SELECT queue_seq FROM tasks WHERE uuid = %s", (task.uuid,)
            ).fetchone()
        assert sequence == (2**31 + 1,)

    async def test_close_waits_for_a_running_write(
        self, postgres_store: tuple[PostgresMemoryStore, str, str]
    ) -> None:
        """Return from close only after the open transaction ends."""
        store = postgres_store[0]
        entered = Event()
        release = Event()

        def hold(transaction: object) -> None:
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("The writer was not released.")

        write = asyncio.create_task(store.write(hold))
        assert await asyncio.to_thread(entered.wait, 5)
        close = asyncio.create_task(store.close())
        done, _ = await asyncio.wait({close}, timeout=0.2)
        release.set()
        await asyncio.gather(write, close)

        assert not done

    async def test_second_close_waits_for_a_running_write(
        self, postgres_store: tuple[PostgresMemoryStore, str, str]
    ) -> None:
        """Return from every close call only after the open transaction ends."""
        store = postgres_store[0]
        entered = Event()
        release = Event()

        def hold(transaction: object) -> None:
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("The writer was not released.")

        write = asyncio.create_task(store.write(hold))
        assert await asyncio.to_thread(entered.wait, 5)
        first_close = asyncio.create_task(store.close())
        second_close = asyncio.create_task(store.close())
        done, _ = await asyncio.wait({second_close}, timeout=0.2)
        release.set()
        await asyncio.gather(write, first_close, second_close)

        assert not done

    async def test_lost_connection_keeps_the_callback_error(
        self, postgres_store: tuple[PostgresMemoryStore, str, str]
    ) -> None:
        """Raise the callback error even when the rollback cannot reach the server."""
        store, schema, url = postgres_store

        terminated: list[bool] = []

        def fail(transaction: object) -> None:
            with psycopg.connect(url, autocommit=True) as connection:
                rows = connection.execute(
                    "SELECT pg_terminate_backend(pid, 5000) FROM pg_stat_activity "
                    "WHERE state = 'idle in transaction' AND query LIKE %s",
                    (f"%pg_advisory_xact_lock%{schema}%",),
                ).fetchall()
            terminated.extend(row[0] for row in rows)
            raise ValueError("callback failure")

        with pytest.raises(ValueError, match="callback failure"):
            await store.write(fail)
        assert any(terminated)
