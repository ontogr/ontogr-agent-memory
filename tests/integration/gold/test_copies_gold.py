"""Accept the copy-detection gold cases through the public client."""

from collections.abc import Callable
from typing import Any

import pytest

from ontogr_mem.evaluation.cases.copies import COPY_CASES
from ontogr_mem.evaluation.runner import EvaluationRunner
from ontogr_mem.evaluation.scripted import ScriptedCaseModels


class TestCopiesGold:
    """Count independent sources behind one fact for each copy case."""

    @pytest.mark.parametrize("case", COPY_CASES, ids=lambda case: case["id"])
    async def test_case(
        self, case: dict[str, Any], memory_factory: Callable[..., Any]
    ) -> None:
        """Edited copies of one text add no independent support."""
        memory = await memory_factory(**ScriptedCaseModels().client_arguments(case))

        outcome = await EvaluationRunner().run_case(memory, case)

        if case.get("expected_failure"):
            assert outcome.error is None, outcome.failures
            assert outcome.expected_failure, outcome.failures
        else:
            assert outcome.passed, outcome.failures
