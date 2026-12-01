"""Source trust cases excluded because the product has no trust value."""

from __future__ import annotations

from typing import Any

from ontogr_mem.evaluation.cases._builder import GoldCaseBuilder


_EXCLUSION = (
    "The case grades a smoothed trust value and verdict counts; the public "
    "client has no trust or confidence value."
)


SOURCE_TRUST_CASES: list[dict[str, Any]] = [
    GoldCaseBuilder.case(
        "TR1",
        "A source with no verdicts has trust 0.5",
        {"trust": {"newsource": {"value": 0.5}}, "counts": {"newsource": [0, 0]}},
        category="source_trust",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "TR2",
        "Ten correct verdicts give (10 + 2) / (10 + 4) = 0.857",
        {
            "trust": {"hr-feed": {"value": 0.857, "tol": 0.001}},
            "counts": {"hr-feed": [10, 10]},
        },
        category="source_trust",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "TR3",
        "Each source has its own counts; a mostly wrong source falls below the prior",
        {
            "trust": {
                "hr-feed": {"value": 0.714, "tol": 0.001},
                "scraper": {"value": 0.375, "tol": 0.001},
            },
            "counts": {"hr-feed": [3, 3], "scraper": [1, 4]},
        },
        category="source_trust",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "TR4",
        "Changing a verdict replaces it; repeating the same verdict changes nothing",
        {
            "counts": {"hr-feed": [0, 1]},
            "trust": {"hr-feed": {"value": 0.4, "tol": 0.001}},
        },
        category="source_trust",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "TR5",
        (
            "A higher-ranked HR claim wins with or without trust, even when trust"
            "favours the user"
        ),
        {"h,u": {"without_trust": "h", "with_trust": "h", "same_winner": True}},
        category="source_trust",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "TR6",
        (
            "Equal rank and a confidence gap inside the margin: trust decides, but only"
            "when it is used"
        ),
        {"x,y": {"without_trust": None, "with_trust": "y"}},
        category="source_trust",
        excluded_reason=_EXCLUSION,
    ),
]
