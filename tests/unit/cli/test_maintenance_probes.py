"""Behavior tests for local maintenance probes."""

from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from ontogr_mem.cli import warm
from ontogr_mem.inference import embedders
from ontogr_mem.relational_store import probe
from ontogr_mem.settings import MemorySettings


def _settings(cache: Path, model: str = "Example/Small") -> MemorySettings:
    return MemorySettings(
        _env_file=None,
        embedding_fastembed_kwargs={"model_name": model, "cache_dir": str(cache)},
    )


class TestModelCached:
    """Check cache status using FastEmbed's supported model identities."""

    @pytest.mark.parametrize("cached", [True, False])
    def test_reports_whether_supported_model_directory_exists(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached: bool
    ) -> None:
        """Return the status of the canonical model directory."""
        cache = tmp_path / "cache"
        model_dir = cache / "models--example--small"
        if cached:
            model_dir.mkdir(parents=True)
        fake_fastembed = SimpleNamespace(
            TextEmbedding=SimpleNamespace(
                list_supported_models=lambda: [
                    {"model": "Example/Small", "hf": "example/small"}
                ]
            )
        )
        monkeypatch.setattr(embedders, "import_extra", lambda *_args: fake_fastembed)

        assert embedders.model_cached(_settings(cache)) is cached

    def test_returns_unknown_for_unsupported_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Return unknown when FastEmbed does not support the model."""
        monkeypatch.setattr(
            embedders,
            "import_extra",
            lambda *_args: SimpleNamespace(
                TextEmbedding=SimpleNamespace(list_supported_models=lambda: [])
            ),
        )

        assert embedders.model_cached(_settings(tmp_path, "unknown/model")) is None


class TestWarmModel:
    """Check local model warming without downloading a model."""

    async def test_loads_the_local_model_and_reports_its_size(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Select the embedder from the same settings and report its width."""
        selected: list[MemorySettings] = []

        class FakeEmbedder:
            dimensions = 384

        def select(settings: MemorySettings) -> FakeEmbedder:
            selected.append(settings)
            return FakeEmbedder()

        monkeypatch.setattr(warm, "model_cache_directory", lambda: Path("/fake/cache"))
        monkeypatch.setattr(warm, "select_embedder", select)
        settings = MemorySettings(_env_file=None)

        result = await warm.warm_model(settings)

        assert result == 0
        assert selected == [settings]
        assert "Model ready: 384 dimensions." in capsys.readouterr().out

    async def test_reports_the_model_named_by_the_embedding_model_setting(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Warm names the local model that select_embedder loads for these settings."""

        class FakeEmbedder:
            dimensions = 384

        monkeypatch.setattr(warm, "model_cache_directory", lambda: Path("/fake/cache"))
        monkeypatch.setattr(warm, "select_embedder", lambda _settings: FakeEmbedder())

        await warm.warm_model(
            MemorySettings(
                _env_file=None,
                embedding_provider="fastembed",
                embedding_model="BAAI/bge-small-en-v1.5",
            )
        )

        assert "Embedding model: BAAI/bge-small-en-v1.5" in capsys.readouterr().out


class TestProbeState:
    """Check PostgreSQL connectivity through a short-lived pool checkout."""

    async def test_executes_read_only_query_and_releases_connection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Run the read-only query and release its acquired connection."""
        events: list[str] = []

        class FakeConnection:
            async def fetchval(self, query: str) -> int:
                events.append(query)
                return 1

        class FakePool:
            @asynccontextmanager
            async def acquire(self):
                events.append("acquired")
                try:
                    yield FakeConnection()
                finally:
                    events.append("released")

        async def _pool() -> FakePool:
            return FakePool()

        monkeypatch.setattr(probe, "pg_pool", lambda _dsn: _pool())

        settings = SimpleNamespace(
            url=SimpleNamespace(get_secret_value=lambda: "postgresql://user@host/db")
        )

        assert await probe.probe_state(settings) is True
        assert events == ["acquired", "SELECT 1", "released"]
