"""Exercise client setup and teardown with a real SQLite memory store."""

from pathlib import Path

import pytest

from ontogr_mem import AsyncMemory, MemorySettings
from ontogr_mem.errors import ConfigurationError, InvalidIdentifierError


class TestAsyncMemory:
    """Check client lifecycle and configuration."""

    def test_rejects_tenant_with_unsafe_characters(self, tmp_path: Path) -> None:
        """Reject an invalid tenant before accessing the file system."""
        settings = MemorySettings(data_dir=tmp_path / "unused", _env_file=None)
        with pytest.raises(InvalidIdentifierError) as error:
            AsyncMemory("another/tenant", settings=settings)
        assert error.value.param == "tenant"
        assert not settings.data_dir.exists()

    async def test_state_url_defaults_to_sqlite_file_in_data_dir(
        self, tmp_path: Path
    ) -> None:
        """Create the database at the default path."""
        settings = MemorySettings(data_dir=tmp_path / "state", _env_file=None)
        async with AsyncMemory("client-test", settings=settings):
            assert (settings.data_dir / "ontogr_mem.sqlite3").is_file()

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
