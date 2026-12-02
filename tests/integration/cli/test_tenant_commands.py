"""The tenants and clear commands against a SQLite state store."""

import sys
from pathlib import Path

import pytest

from ontogr_mem.cli.data import clear_tenant_command, list_tenants_text
from ontogr_mem.evaluation.scripted import FixedEmbedder
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.cli_process import (
    child_environment,
    run_cli,
    seed_tenant,
    store_environment,
)


class _Terminal:
    """Stand-in for a standard stream that reports whether it is a terminal."""

    def __init__(self, is_tty: bool) -> None:
        self._is_tty = is_tty

    def isatty(self) -> bool:
        return self._is_tty


class _OutputTerminal(_Terminal):
    """A terminal stand-in that still writes to the captured output stream."""

    def __init__(self, is_tty: bool, output) -> None:
        super().__init__(is_tty)
        self._output = output

    def write(self, value: str) -> int:
        return self._output.write(value)

    def flush(self) -> None:
        self._output.flush()


def _answer_prompt_in_terminal(monkeypatch: pytest.MonkeyPatch, answer: str) -> None:
    """Make the clear command see an interactive terminal that types ``answer``."""
    monkeypatch.setattr(sys, "stdin", _Terminal(True))
    monkeypatch.setattr(sys, "stdout", _OutputTerminal(True, sys.stdout))
    monkeypatch.setattr("builtins.input", lambda _prompt: answer)


class TestTenantsCommand:
    """Tenants lists the tenant ids that hold data in the memory store."""

    async def test_lists_seeded_tenants_in_sorted_order(
        self, tenant: str, settings: MemorySettings, tmp_path: Path
    ) -> None:
        """Each tenant id is printed on its own line, sorted by name."""
        first, second = f"{tenant}-a", f"{tenant}-b"
        await seed_tenant(second, settings)
        await seed_tenant(first, settings)

        result = run_cli(
            ["tenants"], environment=store_environment(settings), cwd=tmp_path
        )

        assert result.returncode == 0
        assert result.stdout.splitlines() == [first, second]

    def test_reports_no_tenants_for_an_empty_store(
        self, settings: MemorySettings, tmp_path: Path
    ) -> None:
        """An empty store prints the no-tenants message and exits with zero."""
        result = run_cli(
            ["tenants"], environment=store_environment(settings), cwd=tmp_path
        )

        assert result.returncode == 0
        assert result.stdout.strip() == "No tenants found."

    def test_unreachable_state_error_hides_credentials(self, tmp_path: Path) -> None:
        """A state URL with a password fails without printing the password."""
        environment = child_environment(
            {
                "MEMORY_DATA_DIR": str(tmp_path / "data"),
                "MEMORY_STATE_URL": "postgresql://cli-user:cli-secret@127.0.0.1:1/db",
            }
        )

        result = run_cli(["tenants"], environment=environment, cwd=tmp_path)

        assert result.returncode == 1
        assert "cli-secret" not in result.stdout + result.stderr
        assert "Command failed" in result.stderr


class TestClearCommand:
    """Clear needs an interactive terminal and the typed tenant name."""

    def test_unknown_tenant_exits_zero(
        self, settings: MemorySettings, tmp_path: Path
    ) -> None:
        """A tenant with no data reports that there is nothing to clear."""
        result = run_cli(
            ["clear", "--tenant", "never-seeded"],
            environment=store_environment(settings),
            cwd=tmp_path,
        )

        assert result.returncode == 0
        assert "No data for tenant never-seeded; nothing to clear." in result.stdout

    async def test_piped_input_deletes_nothing(
        self, tenant: str, settings: MemorySettings, tmp_path: Path
    ) -> None:
        """Piped confirmation is refused and the tenant keeps its data."""
        await seed_tenant(tenant, settings)
        environment = store_environment(settings)

        result = run_cli(
            ["clear", "--tenant", tenant],
            environment=environment,
            cwd=tmp_path,
            stdin=f"{tenant}\n",
        )
        remaining = run_cli(["tenants"], environment=environment, cwd=tmp_path)

        assert result.returncode == 1
        assert f"Tenant: {tenant}" in result.stdout
        assert "Clear needs an interactive terminal. Nothing was removed." in (
            result.stdout
        )
        assert remaining.stdout.splitlines() == [tenant]

    async def test_mismatched_name_removes_nothing(
        self,
        tenant: str,
        settings: MemorySettings,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A typed name that differs from the tenant id keeps the tenant."""
        await seed_tenant(tenant, settings)
        _answer_prompt_in_terminal(monkeypatch, answer=f"{tenant} ")

        result = await clear_tenant_command(tenant, settings)

        assert result == 1
        assert "The name did not match. Nothing was removed." in (
            capsys.readouterr().out
        )
        assert await list_tenants_text(settings) == tenant

    async def test_exact_name_clears_the_tenant(
        self,
        tenant: str,
        settings: MemorySettings,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Typing the tenant name queues the clear, runs it and reports success."""
        await seed_tenant(tenant, settings)
        _answer_prompt_in_terminal(monkeypatch, answer=tenant)
        monkeypatch.setattr(
            "ontogr_mem.cli.data.select_embedder", lambda _settings: FixedEmbedder()
        )

        result = await clear_tenant_command(tenant, settings)

        assert result == 0
        assert (
            f"Removed tenant {tenant} data, including its graphs and vectors."
            in capsys.readouterr().out
        )
        assert await list_tenants_text(settings) == "No tenants found."

    async def test_plan_lists_the_counts_before_confirmation(
        self,
        tenant: str,
        settings: MemorySettings,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The plan shows episode, fact, entity and job counts and what is kept."""
        await seed_tenant(tenant, settings)
        _answer_prompt_in_terminal(monkeypatch, answer="not-the-tenant")

        await clear_tenant_command(tenant, settings)

        output = capsys.readouterr().out
        assert "Episodes: 0" in output
        assert "Facts: 0" in output
        assert "Entities: 0" in output
        assert "Jobs: 0" in output
        assert "Will keep: the audit log of this tenant." in output
