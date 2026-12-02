"""Accept the erasure cases through the public client.

Reported claims and messages are replayed from recordings. Set
``MEMORY_TEST_RECORD=1`` to capture the language model replies for each case.
"""

from collections.abc import Callable
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.evaluation.cases.erasure import ERASURE_CASES
from ontogr_mem.evaluation.runner import EvaluationRunner
from tests.integration.helpers.replay import RecordedModel, recording_path


_CASES = [case for case in ERASURE_CASES if not case.get("excluded_reason")]


class FixedEmbedder:
    """Provide stable vectors without an embedding request."""

    model_name = "recorded"
    dimensions = 2

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one fixed vector for each input text."""
        return [[0.0, 1.0] for _ in texts]


def _passive_model() -> FunctionModel:
    """Answer the non-extraction model calls without changing any record."""

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        properties = info.output_tools[0].parameters_json_schema.get("properties", {})
        if "duplicate_candidate_id" in properties:
            args: dict[str, Any] = {"duplicate_candidate_id": -1}
        elif "conflicts" in properties:
            args: dict[str, Any] = {"conflicts": []}
        elif "summaries" in properties:
            args = {"summaries": []}
        else:
            args = {}
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=args)]
        )

    return FunctionModel(respond)


class TestErasureGold:
    """Run erasure cases against recorded model responses."""

    @pytest.mark.parametrize("case", _CASES, ids=[case["id"] for case in _CASES])
    async def test_case(
        self, case: dict[str, Any], memory_factory: Callable[..., Any]
    ) -> None:
        """Every check of one case holds after its public-client steps run."""
        model = RecordedModel(recording_path("gold/erasure", case["id"]))
        memory = await memory_factory(
            embedder=FixedEmbedder(), llm=model, small_llm=_passive_model()
        )
        outcome = await EvaluationRunner().run_case(memory, case)

        if case.get("expected_failure"):
            assert outcome.expected_failure and not outcome.unexpected_pass, (
                f"{case['id']}: the recorded failure changed: "
                + "; ".join(outcome.failures)
            )
        else:
            assert not outcome.failures, f"{case['id']}: " + "; ".join(outcome.failures)
