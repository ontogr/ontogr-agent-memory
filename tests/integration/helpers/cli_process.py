"""Run the ontogr-mem command line in a child process with an isolated environment."""

import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from ontogr_mem.client import AsyncMemory
from ontogr_mem.settings import MemorySettings


def child_environment(extra: Mapping[str, str]) -> dict[str, str]:
    """Return the inherited environment without MEMORY_* or LLM_* values, plus extra."""
    inherited = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("MEMORY_", "LLM_"))
    }
    return {**inherited, **extra}


def store_environment(settings: MemorySettings) -> dict[str, str]:
    """Return a child environment that points at the test's stores only."""
    return child_environment(
        {
            "MEMORY_DATA_DIR": str(settings.data_dir),
            "MEMORY_STATE_URL": settings.state_url,
            "MEMORY_GRAPH_URL": settings.graph_url,
        }
    )


async def seed_tenant(tenant: str, settings: MemorySettings) -> None:
    """Create one graph for the tenant so that the tenant listing includes it."""
    async with AsyncMemory(tenant, settings=settings, run_worker=False) as memory:
        await memory.graph.create()


def run_cli(
    arguments: list[str],
    *,
    environment: Mapping[str, str],
    cwd: Path,
    stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``python -m ontogr_mem`` with the given arguments and captured output."""
    return subprocess.run(
        [sys.executable, "-m", "ontogr_mem", *arguments],
        env=dict(environment),
        cwd=cwd,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
