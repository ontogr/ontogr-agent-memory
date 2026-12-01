"""Replay ported entity-resolution and timeline-guard cases through the client.

Each case runs on its own tenant and graph with recorded embeddings and no
language endpoint. Model responses are loaded from the case's recording file;
a missing file fails with its path rather than contacting a service.
"""

from collections.abc import Callable
from typing import Any

import pytest

from ontogr_mem.evaluation.cases.entity_resolution import (
    ENTITY_RESOLUTION_CASES,
    TIMELINE_GUARD_CASES,
)
from ontogr_mem.evaluation.runner import EvaluationRunner
from tests.integration.helpers.replay import RecordedEmbedder, recording_path


CASES = [
    case
    for case in [*ENTITY_RESOLUTION_CASES, *TIMELINE_GUARD_CASES]
    if not case.get("excluded_reason")
]


class TestEntityResolutionGold:
    """Run every ported case through the shared evaluation runner."""

    @pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
    async def test_case(
        self, case: dict[str, Any], memory_factory: Callable[..., Any]
    ) -> None:
        """Fail when any expectation of one case does not hold."""
        path = recording_path(f"gold/{case['category']}", case["id"])
        embedder = RecordedEmbedder(path)
        memory = await memory_factory(embedder=embedder)
        outcome = await EvaluationRunner().run_case(memory, case)
        if case.get("expected_failure"):
            assert outcome.expected_failure, "\n".join(outcome.failures)
        else:
            assert not outcome.failures, "\n".join(outcome.failures)
