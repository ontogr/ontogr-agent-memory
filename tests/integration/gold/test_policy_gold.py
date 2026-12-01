"""Check ported policy cases through the public client."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ontogr_mem.evaluation.cases.policy import NAMESPACE_CASES, POLICY_CASES
from ontogr_mem.evaluation.runner import EvaluationRunner
from ontogr_mem.evaluation.scripted import ScriptedCaseModels
from tests.integration.helpers.replay import RecordedEmbedder


_RECORDINGS = Path(__file__).parents[1] / "fixtures" / "recordings" / "gold"

_PORTED = [case for case in POLICY_CASES if not case.get("excluded_reason")]


class TestPolicyGold:
    """Run each portable policy case against real stores and replayed vectors."""

    @pytest.mark.parametrize("case", _PORTED, ids=lambda case: case["id"])
    async def test_case(
        self, case: dict[str, Any], memory_factory: Callable[..., Any]
    ) -> None:
        """Run one case and accept its recorded verdict."""
        path = _RECORDINGS / "policy" / f"{case['id'].split('-', 1)[1]}.json"
        models = ScriptedCaseModels().client_arguments(case) or {
            "embedder": RecordedEmbedder(path)
        }
        outcome = await EvaluationRunner().run_case(
            await memory_factory(**models), case
        )

        if case.get("expected_failure"):
            assert outcome.error is None, outcome.failures
            assert outcome.expected_failure is True, outcome.failures
        else:
            assert outcome.passed is True, outcome.failures

    @pytest.mark.parametrize(
        "case",
        [case for case in NAMESPACE_CASES if not case.get("excluded_reason")],
        ids=lambda case: case["id"],
    )
    async def test_namespace_case(
        self, case: dict[str, Any], memory_factory: Callable[..., Any]
    ) -> None:
        """Each graph keeps its own policy versions, also after a reopen."""
        models = ScriptedCaseModels().client_arguments(case)

        outcome = await EvaluationRunner().run_case(
            await memory_factory(**models),
            case,
            reopen=lambda: memory_factory(**models),
        )

        assert outcome.passed is True, outcome.failures
