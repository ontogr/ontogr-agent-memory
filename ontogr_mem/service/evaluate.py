"""Run the gold evaluation against the configured language endpoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

from ontogr_mem.client import AsyncMemory
from ontogr_mem.errors import ConfigurationError
from ontogr_mem.evaluation.catalog import GoldCaseCatalog
from ontogr_mem.evaluation.runner import EvaluationRunner
from ontogr_mem.settings import MemorySettings


class EvaluateCommand:
    """Build clients, run selected gold cases and write a JSON report."""

    def __init__(
        self,
        settings: MemorySettings | None = None,
        cases: Sequence[dict[str, object]] | None = None,
    ) -> None:
        """Use supplied settings and cases or load the configured defaults."""
        self._settings = settings or MemorySettings()
        self._cases = list(cases) if cases is not None else None
        self._runner = EvaluationRunner()

    async def run(self, argv: list[str] | None = None) -> int:
        """Run selected cases and return the command status."""
        parser = argparse.ArgumentParser(description="Run gold evaluation cases.")
        parser.add_argument("--output", type=Path)
        parser.add_argument("--category", action="append", dest="categories")
        arguments = parser.parse_args(argv)
        if not self._settings.llm_base_url:
            print("LLM_BASE_URL is required to run evaluation.", file=sys.stderr)
            return 2

        cases = self._cases if self._cases is not None else GoldCaseCatalog().load()
        categories = arguments.categories or sorted(
            {str(case["category"]) for case in cases}
        )
        report = await self._runner.run_evaluation(
            self._memory_factory, cases, categories=categories
        )
        scores = self._runner.score(report)
        for name, outcome in report.categories.items():
            print(
                f"{name}: {outcome.passed}/{outcome.total} "
                f"({scores[name]:.1%}), {outcome.failed} failed, "
                f"{outcome.expected_failures} expected failures, "
                f"{outcome.unexpected_passes} unexpected passes"
            )
        if arguments.output is not None:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_text(
                json.dumps(self._runner.to_dict(report), indent=2, default=str) + "\n",
                encoding="utf-8",
            )
        return 0

    async def _memory_factory(
        self, tenant: str | None = None, **models: Any
    ) -> AsyncMemory:
        """Create a client for a new tenant unless the case names one to reopen."""
        return AsyncMemory(
            tenant or f"eval-{uuid4().hex}", settings=self._settings, **models
        )


def main(argv: list[str] | None = None) -> int:
    """Run the evaluation command using process configuration."""
    try:
        return asyncio.run(EvaluateCommand().run(argv))
    except ConfigurationError as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
