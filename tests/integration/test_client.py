"""Exercise client setup and teardown with a real SQLite memory store."""

import os
import stat
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from ontogr_mem import AsyncMemory, MemorySettings
from ontogr_mem.errors import ConfigurationError, InvalidIdentifierError
from ontogr_mem.inference import reranker
from ontogr_mem.store_urls import sqlite_url


class StubCrossEncoder:
    """Score every passage the same way without loading a model."""

    model_name = "stub-cross-encoder"

    async def rank(self, query: str, passages: list[str]) -> list[float]:
        """Return one neutral score per passage."""
        return [0.5 for _ in passages]


class TestAsyncMemory:
    """Check client lifecycle and configuration."""

    def test_rejects_tenant_with_unsafe_characters(self, tmp_path: Path) -> None:
        """Reject an invalid tenant before accessing the file system."""
        settings = MemorySettings(data_dir=tmp_path / "unused", _env_file=None)
        with pytest.raises(InvalidIdentifierError) as error:
            AsyncMemory("another/tenant", settings=settings)
        assert error.value.param == "tenant"
        assert not settings.data_dir.exists()

    def test_rejects_tenant_longer_than_sixty_characters(self, tmp_path: Path) -> None:
        """Reject a 61 character tenant, the same limit the CLI applies."""
        settings = MemorySettings(data_dir=tmp_path / "unused", _env_file=None)
        with pytest.raises(InvalidIdentifierError):
            AsyncMemory("t" * 61, settings=settings)

    async def test_percent_encoded_sqlite_url_opens_decoded_file(
        self, tmp_path: Path
    ) -> None:
        """Decode the path of a SQLite URL so the file keeps its real name."""
        database = tmp_path / "my db.sqlite3"
        settings = MemorySettings(state_url=sqlite_url(database), _env_file=None)
        async with AsyncMemory("client-test", settings=settings):
            assert database.is_file()
            assert not (tmp_path / "my%20db.sqlite3").exists()

    async def test_state_url_defaults_to_sqlite_file_in_data_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Create the database at the default path."""
        monkeypatch.delenv("MEMORY_STATE_URL", raising=False)
        settings = MemorySettings(data_dir=tmp_path / "state", _env_file=None)
        async with AsyncMemory("client-test", settings=settings):
            assert (settings.data_dir / "ontogr_mem.sqlite3").is_file()

    async def test_opens_postgres_state_url_with_short_scheme(self) -> None:
        """Open the PostgreSQL store for a postgres:// URL."""
        settings = MemorySettings(
            state_url=(
                "postgres://memory:memorytest123@127.0.0.1:15433/memory"
                f"?application_name=client-short-scheme-{uuid4().hex}"
            ),
            _env_file=None,
        )
        async with AsyncMemory("client-test", settings=settings) as memory:
            assert (await memory.graph.list()).items == []

    @pytest.mark.parametrize("worker_concurrency", [0, -1])
    def test_rejects_worker_concurrency_below_one(
        self, tmp_path: Path, worker_concurrency: int
    ) -> None:
        """Reject a worker count that would start no worker slots."""
        settings = MemorySettings(data_dir=tmp_path / "unused", _env_file=None)
        with pytest.raises(ConfigurationError) as error:
            AsyncMemory(
                "client-test", settings=settings, worker_concurrency=worker_concurrency
            )
        assert error.value.param == "worker_concurrency"

    async def test_supplied_cross_encoder_skips_the_configured_reranker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Do not load the configured reranker when the caller supplies one."""

        def fail_to_load(model_name: str) -> Any:
            raise AssertionError(f"reranker {model_name} should not load")

        monkeypatch.setattr(reranker, "FastEmbedCrossEncoder", fail_to_load)
        settings = MemorySettings(
            data_dir=tmp_path / "state",
            reranker_model="configured-reranker",
            _env_file=None,
        )
        async with AsyncMemory(
            "client-test",
            settings=settings,
            cross_encoder=StubCrossEncoder(),
        ) as memory:
            assert (await memory.graph.list()).items == []

    async def test_new_state_database_is_private_to_its_owner(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Create the state directory and database without group or world access."""
        monkeypatch.delenv("MEMORY_STATE_URL", raising=False)
        previous_umask = os.umask(0o022)
        try:
            settings = MemorySettings(data_dir=tmp_path / "state", _env_file=None)
            async with AsyncMemory("client-test", settings=settings):
                database = settings.data_dir / "ontogr_mem.sqlite3"
                directory_mode = stat.S_IMODE(settings.data_dir.stat().st_mode)
                database_mode = stat.S_IMODE(database.stat().st_mode)
        finally:
            os.umask(previous_umask)

        assert directory_mode == 0o700
        assert database_mode == 0o600

    def test_rejects_unknown_state_url_scheme(self) -> None:
        """Reject a state URL with an unsupported scheme."""
        settings = MemorySettings(state_url="unknown://localhost/test", _env_file=None)
        with pytest.raises(ConfigurationError):
            AsyncMemory("client-test", settings=settings)

    async def test_context_exit_closes_memory_store(self, tmp_path: Path) -> None:
        """Reject calls on the client after leaving its context."""
        settings = MemorySettings(data_dir=tmp_path / "state", _env_file=None)
        async with AsyncMemory("client-test", settings=settings) as memory:
            assert (await memory.graph.list()).items == []

        with pytest.raises(RuntimeError, match="closed"):
            await memory.graph.list()
