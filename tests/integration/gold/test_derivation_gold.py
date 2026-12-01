"""Check ported derivation cases through the public client."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ontogr_mem.evaluation.cases.derivation import DERIVATION_CASES
from ontogr_mem.evaluation.runner import EvaluationRunner
from ontogr_mem.evaluation.scripted import ScriptedCaseModels
from tests.integration.helpers.replay import RecordedEmbedder


_RECORDINGS = Path(__file__).parents[1] / "fixtures" / "recordings" / "gold"

_PORTED = [case for case in DERIVATION_CASES if not case.get("excluded_reason")]


class TestDerivationGold:
    """Run each portable derivation case against real stores and replayed vectors."""

    @pytest.mark.parametrize("case", _PORTED, ids=lambda case: case["id"])
    async def test_case(
        self, case: dict[str, Any], memory_factory: Callable[..., Any]
    ) -> None:
        """Run one case and accept its recorded verdict."""
        if case.get("scripted"):
            memory = await memory_factory(**ScriptedCaseModels().client_arguments(case))
        else:
            path = _RECORDINGS / "derivation" / f"{case['id'].split('-', 1)[1]}.json"
            memory = await memory_factory(embedder=RecordedEmbedder(path))
        outcome = await EvaluationRunner().run_case(memory, case)

        if case.get("expected_failure"):
            assert outcome.error is None, outcome.failures
            assert outcome.expected_failure is True, outcome.failures
        else:
            assert outcome.passed is True, outcome.failures
