"""Collect the derivation gold cases in their original order."""

from typing import Any

from ontogr_mem.evaluation.cases._derivation_authority import AUTHORITY_DATA
from ontogr_mem.evaluation.cases._derivation_time_and_corrections import (
    TIME_AND_CORRECTIONS_DATA,
)


DERIVATION_CASES: list[dict[str, Any]] = [
    *AUTHORITY_DATA,
    *TIME_AND_CORRECTIONS_DATA,
]
