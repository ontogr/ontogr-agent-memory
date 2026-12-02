"""The doctor command reports setup state without changing it."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.cli_process import (
    child_environment,
    run_cli,
    seed_tenant,
    store_environment,
)


def _health_handler(payload: dict[str, Any]) -> type[BaseHTTPRequestHandler]:
    """Return a handler that answers every request with the health payload."""

    class HealthHandler(BaseHTTPRequestHandler):
        """Send the fixed health payload as JSON."""

        def do_GET(self) -> None:
            """Send the health payload as JSON."""
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            """Keep request logs out of the test output."""

    return HealthHandler


def _run_doctor_against_server(tmp_path: Path, payload: dict[str, Any]) -> str:
    """Run doctor while a fake server answers its health request with the payload."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _health_handler(payload))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    data_directory = tmp_path / "data"
    data_directory.mkdir()
    (data_directory / "server.json").write_text(
        json.dumps({"port": server.server_port}), encoding="utf-8"
    )
    environment = child_environment(
        {
            "MEMORY_DATA_DIR": str(data_directory),
            "MEMORY_GRAPH_URL": "redis://127.0.0.1:1",
            "MEMORY_STATE_URL": f"sqlite:///{tmp_path / 'state.sqlite3'}",
        }
    )
    try:
        result = run_cli(["doctor"], environment=environment, cwd=tmp_path)
    finally:
        server.shutdown()
        server.server_close()
    return result.stdout


class TestDoctor:
    """Doctor is read-only, reports each failed setting and hides credentials."""

    def test_leaves_missing_data_directory_absent(self, tmp_path: Path) -> None:
        """Running doctor against a fresh data directory creates no files."""
        data_directory = tmp_path / "data"
        environment = child_environment(
            {
                "MEMORY_DATA_DIR": str(data_directory),
                "MEMORY_GRAPH_URL": "redis://127.0.0.1:1",
            }
        )

        result = run_cli(["doctor"], environment=environment, cwd=tmp_path)

        assert not data_directory.exists()
        assert "created on first use" in result.stdout
        assert result.returncode == 1

    def test_model_name_without_base_url_fails_the_models_check(
        self, tmp_path: Path
    ) -> None:
        """A model name without an endpoint cannot be built, so doctor fails."""
        environment = child_environment(
            {
                "MEMORY_DATA_DIR": str(tmp_path / "data"),
                "MEMORY_GRAPH_URL": "redis://127.0.0.1:1",
                "LLM_MODEL": "gpt-test",
            }
        )

        result = run_cli(["doctor"], environment=environment, cwd=tmp_path)

        assert result.returncode == 1
        assert (
            "[fail] models and mode: llm cannot be built: llm_base_url is required"
            in (result.stdout)
        )
        assert "the server still lists add_memory" in result.stdout

    def test_anthropic_model_lists_add_memory(self, tmp_path: Path) -> None:
        """A configured model is reported as listing add_memory."""
        environment = child_environment(
            {
                "MEMORY_DATA_DIR": str(tmp_path / "data"),
                "MEMORY_GRAPH_URL": "redis://127.0.0.1:1",
                "LLM_MODEL": "anthropic:claude-test",
                "ANTHROPIC_API_KEY": "doctor-test-key",
            }
        )

        result = run_cli(["doctor"], environment=environment, cwd=tmp_path)

        assert "[pass] models and mode: model; llm configured; add_memory listed" in (
            result.stdout
        )

    def test_state_defaults_to_the_memory_settings_location(
        self, tmp_path: Path
    ) -> None:
        """Without MEMORY_STATE_URL, doctor checks the SQLite file AsyncMemory uses."""
        data_directory = tmp_path / "data"
        environment = child_environment(
            {
                "MEMORY_DATA_DIR": str(data_directory),
                "MEMORY_GRAPH_URL": "redis://127.0.0.1:1",
            }
        )

        result = run_cli(["doctor"], environment=environment, cwd=tmp_path)

        expected = f"[pass] state: {data_directory / 'ontogr_mem.sqlite3'} created"
        assert expected in result.stdout

    def test_graph_credentials_are_not_printed(self, tmp_path: Path) -> None:
        """A graph URL with a password is reported without the password."""
        environment = child_environment(
            {
                "MEMORY_DATA_DIR": str(tmp_path / "data"),
                "MEMORY_GRAPH_URL": "redis://doctor-user:doctor-secret@127.0.0.1:1",
            }
        )

        result = run_cli(["doctor"], environment=environment, cwd=tmp_path)

        output = result.stdout + result.stderr
        assert "doctor-secret" not in output
        assert "doctor-user" not in output
        assert "[pass] graph URL: redis://127.0.0.1:1" in result.stdout

    def test_unreachable_graph_fails_with_error_class_name(
        self, tmp_path: Path
    ) -> None:
        """An unreachable graph fails the doctor and reports only the error name."""
        environment = child_environment(
            {
                "MEMORY_DATA_DIR": str(tmp_path / "data"),
                "MEMORY_GRAPH_URL": "redis://doctor-user:doctor-secret@127.0.0.1:1",
            }
        )

        result = run_cli(["doctor"], environment=environment, cwd=tmp_path)

        assert result.returncode == 1
        assert "[fail] graph reachable: TimeoutError" in result.stdout
        assert "doctor-secret" not in result.stdout + result.stderr

    def test_reachable_graph_passes(
        self, settings: MemorySettings, tmp_path: Path
    ) -> None:
        """A graph that answers its ping is reported as reachable."""
        result = run_cli(
            ["doctor"],
            environment=store_environment(settings),
            cwd=tmp_path,
        )

        assert "[pass] graph reachable: " in result.stdout

    def test_invalid_urls_are_reported_without_echoing_input(
        self, tmp_path: Path
    ) -> None:
        """Invalid store URLs fail without repeating the values that were given."""
        environment = child_environment(
            {
                "MEMORY_DATA_DIR": str(tmp_path / "data"),
                "MEMORY_GRAPH_URL": "https://user:graph-secret@bad",
                "MEMORY_STATE_URL": "state-secret",
            }
        )

        result = run_cli(["doctor"], environment=environment, cwd=tmp_path)

        output = result.stdout + result.stderr
        assert result.returncode == 1
        assert "[fail] graph URL: invalid URL" in result.stdout
        assert "[fail] state: invalid URL" in result.stdout
        assert "graph-secret" not in output
        assert "state-secret" not in output

    def test_invalid_setting_names_the_field_without_its_value(
        self, tmp_path: Path
    ) -> None:
        """A setting that cannot be parsed fails the doctor and hides its value."""
        environment = child_environment(
            {
                "MEMORY_DATA_DIR": str(tmp_path / "data"),
                "LLM_EXTRA_BODY": "not-a-json-object-secret",
            }
        )

        result = run_cli(["doctor"], environment=environment, cwd=tmp_path)

        assert result.returncode == 1
        assert "[fail] settings: invalid fields:" in result.stdout
        assert "not-a-json-object-secret" not in result.stdout + result.stderr

    def test_invalid_embedding_setting_names_the_field_without_its_value(
        self, tmp_path: Path
    ) -> None:
        """An embedding setting that cannot be parsed fails and hides its value."""
        environment = child_environment(
            {
                "MEMORY_DATA_DIR": str(tmp_path / "data"),
                "MEMORY_GRAPH_URL": "redis://127.0.0.1:1",
                "MEMORY_EMBEDDING_BATCH_SIZE": "not-a-number-secret",
            }
        )

        result = run_cli(["doctor"], environment=environment, cwd=tmp_path)

        assert result.returncode == 1
        assert "[fail] settings: invalid fields: embedding_batch_size" in result.stdout
        assert "Traceback" not in result.stdout + result.stderr
        assert "not-a-number-secret" not in result.stdout + result.stderr

    def test_remote_graph_requires_tenant_and_flags_local_sqlite_state(
        self, tmp_path: Path
    ) -> None:
        """A remote graph needs an explicit tenant and warns about SQLite state."""
        environment = child_environment(
            {
                "MEMORY_DATA_DIR": str(tmp_path / "data"),
                "MEMORY_GRAPH_URL": "redis://graph.invalid:6379",
                "MEMORY_STATE_URL": f"sqlite:///{tmp_path / 'state.sqlite3'}",
            }
        )

        result = run_cli(["doctor"], environment=environment, cwd=tmp_path)

        assert result.returncode == 1
        assert "[fail] tenant rule: remote graph requires an explicit tenant" in (
            result.stdout
        )
        assert "[warn] remote graph state: SQLite state is local" in result.stdout

    def test_remote_graph_with_invalid_state_reports_without_crashing(
        self, tmp_path: Path
    ) -> None:
        """An invalid state URL is reported alongside the remote tenant rule."""
        environment = child_environment(
            {
                "MEMORY_DATA_DIR": str(tmp_path / "data"),
                "MEMORY_GRAPH_URL": "redis://graph.invalid:6379",
                "MEMORY_STATE_URL": "invalid-state-url",
            }
        )

        result = run_cli(["doctor"], environment=environment, cwd=tmp_path)

        assert result.returncode == 1
        assert "[fail] state: invalid URL" in result.stdout
        assert "remote graph requires an explicit tenant" in result.stdout

    def test_server_env_lists_keys_and_hides_values(self, tmp_path: Path) -> None:
        """Server settings keys are listed, values are hidden, forbidden keys fail."""
        data_directory = tmp_path / "data"
        data_directory.mkdir()
        (data_directory / "server.env").write_text(
            "OPENAI_API_KEY=env-secret\nMEMORY_GRAPH_URL=redis://bad\n",
            encoding="utf-8",
        )
        environment = child_environment(
            {
                "MEMORY_DATA_DIR": str(data_directory),
                "MEMORY_GRAPH_URL": "redis://127.0.0.1:1",
                "MEMORY_STATE_URL": f"sqlite:///{tmp_path / 'state.sqlite3'}",
            }
        )

        result = run_cli(["doctor"], environment=environment, cwd=tmp_path)

        assert result.returncode == 1
        assert "keys: MEMORY_GRAPH_URL, OPENAI_API_KEY" in result.stdout
        assert "[fail] settings file" in result.stdout
        assert "env-secret" not in result.stdout + result.stderr

    def test_postgres_state_failure_hides_credentials(self, tmp_path: Path) -> None:
        """An unreachable PostgreSQL state fails the doctor without its password."""
        environment = child_environment(
            {
                "MEMORY_DATA_DIR": str(tmp_path / "data"),
                "MEMORY_STATE_URL": (
                    "postgresql://state-user:state-secret@127.0.0.1:1/db"
                ),
            }
        )

        result = run_cli(["doctor"], environment=environment, cwd=tmp_path)

        assert result.returncode == 1
        assert "[fail] state: PostgreSQL probe failed (" in result.stdout
        assert "state-secret" not in result.stdout + result.stderr

    async def test_counts_tenants_of_existing_sqlite_state(
        self, tenant: str, settings: MemorySettings, tmp_path: Path
    ) -> None:
        """An existing SQLite state file reports how many tenants it holds."""
        sqlite_settings = settings.model_copy(
            update={"state_url": f"sqlite:///{tmp_path / 'state.sqlite3'}"}
        )
        await seed_tenant(tenant, sqlite_settings)

        result = run_cli(
            ["doctor"], environment=store_environment(sqlite_settings), cwd=tmp_path
        )

        assert "tenants: 1" in result.stdout

    def test_running_server_with_other_store_is_reported(self, tmp_path: Path) -> None:
        """A server on another store draws a warning that names the setting."""
        output = _run_doctor_against_server(
            tmp_path,
            {"store": "sqlite:////elsewhere/state.sqlite3", "ontology": "default"},
        )

        assert "[pass] running server" in output
        assert "[warn] server settings: differ from these settings: store." in output

    def test_running_server_with_matching_settings_is_not_reported(
        self, tmp_path: Path
    ) -> None:
        """A server that reports this store and no ontology draws no warning."""
        output = _run_doctor_against_server(
            tmp_path,
            {
                "store": f"sqlite:///{(tmp_path / 'state.sqlite3').resolve()}",
                "llm_model": None,
                "ontology": "default",
            },
        )

        assert "[pass] running server" in output
        assert "server settings" not in output
