"""Authority cases excluded because resolve-layer output is not public."""

from __future__ import annotations

from typing import Any

from ontogr_mem.evaluation.cases._builder import GoldCaseBuilder


_EXCLUSION = (
    "The case grades resolve-layer components, a winning claim and the deciding "
    "layer; the public client reports facts and claim explanations, not that "
    "layer decision."
)


AUTHORITY_CASES: list[dict[str, Any]] = [
    GoldCaseBuilder.case(
        "G1",
        "HR feed versus the user's self-report, overlapping in time",
        {
            "components": [
                {
                    "members": ["c1", "c2"],
                    "kind": "conflict",
                    "winner": "c1",
                    "decided_by": "authority",
                    "review": False,
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "G2",
        "HR feed for an earlier job and the user's current job are sequential",
        {
            "components": [
                {
                    "members": ["c1"],
                    "kind": "sequential",
                    "winner": None,
                    "decided_by": "none",
                    "review": False,
                },
                {
                    "members": ["c2"],
                    "kind": "sequential",
                    "winner": None,
                    "decided_by": "none",
                    "review": False,
                },
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "G3",
        (
            "An HR record never updated still outranks a newer user statement that"
            "overlaps it"
        ),
        {
            "components": [
                {
                    "members": ["c1", "c2"],
                    "kind": "conflict",
                    "winner": "c1",
                    "decided_by": "authority",
                    "review": False,
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "G4",
        "The user's self-report beats a chat extraction with higher confidence",
        {
            "components": [
                {
                    "members": ["c1", "c2"],
                    "kind": "conflict",
                    "winner": "c2",
                    "decided_by": "authority",
                    "review": False,
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "G5",
        "A window that ends the day another begins does not overlap it",
        {
            "components": [
                {
                    "members": ["c1"],
                    "kind": "sequential",
                    "winner": None,
                    "decided_by": "none",
                    "review": False,
                },
                {
                    "members": ["c2"],
                    "kind": "sequential",
                    "winner": None,
                    "decided_by": "none",
                    "review": False,
                },
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "G6",
        "A claim with no stated start is treated as overlapping a later claim",
        {
            "components": [
                {
                    "members": ["c1", "c2"],
                    "kind": "conflict",
                    "winner": "c1",
                    "decided_by": "authority",
                    "review": False,
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "G7",
        "Overlapping claims with the same value, differing only in case and spacing",
        {
            "components": [
                {
                    "members": ["c1", "c2"],
                    "kind": "agree",
                    "winner": None,
                    "decided_by": "none",
                    "review": False,
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "G8",
        "Authority narrows to two claims, then confidence decides between them",
        {
            "components": [
                {
                    "members": ["c1", "c2", "c3"],
                    "kind": "conflict",
                    "winner": "c2",
                    "decided_by": "confidence",
                    "review": False,
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "G9",
        "Claims with no rank of their own take the registry rank for their source",
        {
            "components": [
                {
                    "members": ["c1", "c2"],
                    "kind": "conflict",
                    "winner": "c2",
                    "decided_by": "authority",
                    "review": False,
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "G10",
        "A rank set on the claim wins over the registry for the same source",
        {
            "components": [
                {
                    "members": ["c1", "c2"],
                    "kind": "conflict",
                    "winner": "c2",
                    "decided_by": "authority",
                    "review": False,
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "G11",
        "A source not in the registry gets rank 0 and loses to any registered source",
        {
            "components": [
                {
                    "members": ["c1", "c2"],
                    "kind": "conflict",
                    "winner": "c2",
                    "decided_by": "authority",
                    "review": False,
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "G12",
        "Equally ranked sources decided by a clear confidence gap",
        {
            "components": [
                {
                    "members": ["c1", "c2"],
                    "kind": "conflict",
                    "winner": "c1",
                    "decided_by": "confidence",
                    "review": False,
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "G13",
        "Equally ranked sources with near-equal confidence are sent to review",
        {
            "components": [
                {
                    "members": ["c1", "c2"],
                    "kind": "conflict",
                    "winner": None,
                    "decided_by": "review",
                    "review": True,
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "G14",
        (
            "The HR feed overlaps the user's new job, and the rank of the HR record"
            "decides"
        ),
        {
            "components": [
                {
                    "members": ["c1", "c2"],
                    "kind": "conflict",
                    "winner": "c1",
                    "decided_by": "authority",
                    "review": False,
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "S1",
        (
            "Two claims from the same source for one value count as one source (the"
            "more confident claim represents it)"
        ),
        {
            "components": [
                {
                    "members": ["c1", "c2", "c3"],
                    "kind": "conflict",
                    "winner": "c2",
                    "decided_by": "authority",
                    "review": False,
                    "support": {"Acme": 1, "Initech": 1},
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "S2",
        "Two different sources stating the same value count as two",
        {
            "components": [
                {
                    "members": ["c1", "c2", "c3"],
                    "kind": "conflict",
                    "winner": "c1",
                    "decided_by": "authority",
                    "review": False,
                    "support": {"Acme": 2, "Initech": 1},
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "S3",
        (
            "Two unregistered scrapers agreeing do not outrank one registered user"
            "statement"
        ),
        {
            "components": [
                {
                    "members": ["c1", "c2", "c3"],
                    "kind": "conflict",
                    "winner": "c1",
                    "decided_by": "authority",
                    "review": False,
                    "support": {"Initech": 1, "Globex": 2},
                }
            ]
        },
        category="authority",
        excluded_reason=_EXCLUSION,
    ),
]
