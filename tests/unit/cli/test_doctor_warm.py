"""Doctor and warm report the local model cache without downloading."""

from types import SimpleNamespace

from ontogr_mem.cli import doctor, warm
from ontogr_mem.settings import MemorySettings
from ontogr_mem.store_urls import parse_graph_url, parse_state_url


class TestDoctor:
    """Doctor reports missing extras and cache probes without leaking secrets."""

    async def test_missing_extra_fails_without_echoing_graph_password(
        self, monkeypatch, tmp_path, capsys
    ):
        """A missing graph extra fails the doctor and hides the URL password."""

        class FakeBootstrap:
            def __init__(self, _settings):
                pass

            async def check_graph(self):
                return "ConnectionError"

        monkeypatch.setattr(doctor, "ServiceBootstrap", FakeBootstrap)
        monkeypatch.setattr(
            doctor,
            "check_requirements",
            lambda **_kwargs: SimpleNamespace(
                missing=("falkordb",), required=("falkordb",)
            ),
        )
        monkeypatch.setattr(
            doctor, "_check_embedding", lambda _results, _settings: None
        )
        monkeypatch.setenv("MEMORY_DATA_DIR", str(tmp_path))
        monkeypatch.setenv(
            "MEMORY_GRAPH_URL", "redis://doctor-user:doctor-secret@127.0.0.1:1"
        )
        monkeypatch.setenv("MEMORY_STATE_URL", f"sqlite:///{tmp_path / 'state.db'}")

        status = await doctor.run_doctor()

        output = capsys.readouterr().out
        assert status == 1
        assert "[fail] preflight: missing extras: falkordb" in output
        assert "[fail] graph reachable: ConnectionError" in output
        assert "doctor-secret" not in output
        assert "doctor-user" not in output

    def test_cache_probe_handles_cache_miss(self, monkeypatch):
        """A missing local model suggests the warm command."""
        monkeypatch.setattr(doctor, "_has_extra", lambda _name: True)
        monkeypatch.setattr(doctor, "model_cached", lambda _settings: False)
        results = []

        doctor._check_embedding(results, MemorySettings(_env_file=None))

        assert results[0][:3] == ("warn", "embedder", "model not cached")
        assert results[0][3] == "ontogr-mem warm"

    def test_cache_probe_reports_unexpected_error_class_only(self, monkeypatch):
        """Probe failures name the exception class and hide its message."""
        monkeypatch.setattr(doctor, "_has_extra", lambda _name: True)

        def failed_probe(_settings):
            raise OSError("private path /home/user/secret")

        monkeypatch.setattr(doctor, "model_cached", failed_probe)
        results = []

        doctor._check_embedding(results, MemorySettings(_env_file=None))

        assert results == [("warn", "embedder", "cache probe failed (OSError)", None)]

    def test_incomplete_endpoint_setting_skips_preflight_without_aborting(self):
        """An endpoint with only a model name is reported, and the other checks run."""
        results = []

        doctor._check_preflight(
            results,
            parse_graph_url("redis://127.0.0.1:6379"),
            parse_state_url("sqlite:///unused.sqlite3"),
            MemorySettings(_env_file=None, embedding_model="endpoint-model"),
        )

        assert results == [
            ("warn", "preflight", "not checked, invalid embedding settings", None)
        ]


class TestWarm:
    """Warm handles endpoint embeddings without local downloads."""

    async def test_endpoint_configuration_skips_local_model_open(
        self, monkeypatch, capsys
    ):
        """Endpoint settings avoid opening a local embedder."""

        def unexpected_open(_settings):
            raise AssertionError("endpoint embeddings do not need a local model")

        monkeypatch.setattr(warm, "select_embedder", unexpected_open)

        result = await warm.warm_model(
            MemorySettings(
                _env_file=None,
                embedding_provider="endpoint",
                embedding_model="endpoint-model",
                embedding_base_url="https://example.test",
                embedding_dimensions=3,
            )
        )

        assert result == 0
        assert "there is no local model to download" in capsys.readouterr().out
