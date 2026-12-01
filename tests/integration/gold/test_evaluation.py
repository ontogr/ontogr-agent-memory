"""Check category scoring and report behavior for evaluation runs."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ontogr_mem.evaluation.cases.derivation import DERIVATION_CASES
from ontogr_mem.evaluation.runner import EvaluationRunner
from ontogr_mem.service.evaluate import EvaluateCommand
from ontogr_mem.settings import MemorySettings


class TestEvaluation:
    """Exercise evaluation reporting with replayed case results."""

    async def test_scores_categories_and_counts_case_errors(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A raised case counts as a failure while other cases still run."""
        cases = [
            {"id": "alpha-1", "category": "alpha", "expect": {}, "steps": []},
            {
                "id": "beta-1",
                "category": "beta",
                "expect": {},
                "steps": [{"call": "missing.method"}],
            },
        ]

        report = await EvaluationRunner().run_evaluation(
            memory_factory, cases, categories=["alpha", "beta"]
        )

        assert report.categories["alpha"].passed == 1
        assert report.categories["alpha"].failed == 0
        assert report.categories["beta"].passed == 0
        assert report.categories["beta"].failed == 1
        assert EvaluationRunner().score(report) == {"alpha": 1.0, "beta": 0.0}

    async def test_expected_failure_keeps_original_expectation(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Known product gaps are reported as expected failures."""
        case = {
            "id": "unsupported-1",
            "category": "unsupported",
            "expect": {"value": "original"},
            "expected_failure": "The public client cannot report this value.",
            "steps": [{"call": "missing.method"}],
        }

        outcome = await EvaluationRunner().run_case(await memory_factory(), case)

        assert outcome.expected_failure is True
        assert outcome.expectation == {"value": "original"}
        assert outcome.failures

    async def test_expected_failure_that_passes_is_flagged_as_unexpected(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A known gap that starts passing counts as passed and is flagged."""
        case = {
            "id": "gap-closed",
            "category": "unsupported",
            "expect": {},
            "expected_failure": "The public client cannot report this value.",
            "steps": [],
        }

        outcome = await EvaluationRunner().run_case(await memory_factory(), case)

        assert outcome.passed is True
        assert outcome.unexpected_pass is True
        assert outcome.expected_failure is False

    async def test_command_writes_json_report(
        self, tmp_path: Path, settings: MemorySettings
    ) -> None:
        """The command stores selected categories in the requested report file."""
        output = tmp_path / "report.json"
        command_settings = settings.model_copy(
            update={"llm_base_url": "http://127.0.0.1:1"}
        )

        command = EvaluateCommand(settings=command_settings, cases=[])
        assert await command.run(["--output", str(output), "--category", "alpha"]) == 0
        assert output.exists()

    async def test_command_answers_scripted_cases_without_the_endpoint(
        self, tmp_path: Path, settings: MemorySettings
    ) -> None:
        """A case that scripts its model replies never asks the endpoint."""
        output = tmp_path / "report.json"
        command_settings = settings.model_copy(
            update={
                "llm_base_url": "http://127.0.0.1:1",
                "llm_model": "unreachable",
            }
        )
        scripted = [case for case in DERIVATION_CASES if case.get("scripted")]

        command = EvaluateCommand(settings=command_settings, cases=scripted[:2])

        assert await command.run(["--output", str(output)]) == 0
        category = json.loads(output.read_text())["categories"]["derivation"]
        assert [item["failures"] for item in category["outcomes"]] == [[], []]

    async def test_command_rejects_missing_endpoint_before_writing_report(
        self, tmp_path: Path, settings: MemorySettings
    ) -> None:
        """A missing language endpoint exits with status two and no report."""
        output = tmp_path / "report.json"

        command = EvaluateCommand(
            settings=settings.model_copy(update={"llm_base_url": None}), cases=[]
        )
        assert await command.run(["--output", str(output)]) == 2
        assert not output.exists()
