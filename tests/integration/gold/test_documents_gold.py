"""Accept the document gold cases through the public client.

Set ``MEMORY_TEST_RECORD=1`` to capture model replies for a portable case. Each
ported case keeps its source expectation and names the keys the public client
cannot grade in ``changed_expectations``. Cases whose point needs a setting the
public document write does not accept stay excluded.
"""

from collections.abc import Callable
from typing import Any

import pytest

from ontogr_mem.evaluation.cases.documents import DOCUMENT_CASES
from ontogr_mem.evaluation.runner import EvaluationRunner
from tests.integration.helpers.replay import RecordedModel, recording_path


_PORTED_CASES = [case for case in DOCUMENT_CASES if not case.get("excluded_reason")]


class StableEmbedder:
    """Supply stable vectors without an embedding request."""

    model_name = "recorded"
    dimensions = 2

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one fixed vector for each input text."""
        return [[0.0, 1.0] for _ in texts]


class TestDocumentsGold:
    """Run portable document cases against recorded model responses."""

    @pytest.mark.parametrize(
        "case", _PORTED_CASES, ids=[case["id"] for case in _PORTED_CASES]
    )
    async def test_case(
        self, case: dict[str, Any], memory_factory: Callable[..., Any]
    ) -> None:
        """Every expectation of one portable case holds after its steps run."""
        model = RecordedModel(recording_path("gold/documents", case["id"]))
        memory = await memory_factory(
            embedder=StableEmbedder(), llm=model, small_llm=model
        )
        outcome = await EvaluationRunner().run_case(memory, case)

        if case.get("expected_failure"):
            assert outcome.expected_failure and not outcome.unexpected_pass, (
                f"{case['id']}: the recorded failure changed: "
                + "; ".join(outcome.failures)
            )
        else:
            assert not outcome.failures, f"{case['id']}: " + "; ".join(outcome.failures)

    async def test_excluded_cases_keep_their_expectations(self) -> None:
        """An excluded case still carries its full expectation and a reason."""
        for case in DOCUMENT_CASES:
            if not case.get("excluded_reason"):
                assert case["checks"], f"{case['id']} has no checks"
                continue
            assert case["expect"], f"{case['id']} lost its expectation"
            assert "steps" not in case, f"{case['id']} should not be executed"
            assert "checks" not in case, f"{case['id']} should not be graded"
