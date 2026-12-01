"""Ported derivation gold cases executed through the public client."""

from __future__ import annotations

from datetime import date


D1_EXPECT = {
    "ranks": {"hr1": 4, "u1": 3},
    "timeline": [
        {
            "claim": "hr1",
            "value": "Pune",
            "start": date(2020, 1, 1),
            "end": date(2025, 1, 1),
        },
        {
            "claim": "u1",
            "value": "Berlin",
            "start": date(2025, 1, 1),
            "end": None,
        },
    ],
    "overridden": [],
}

D2_EXPECT = {
    "timeline": [
        {
            "claim": "hr2",
            "value": "Pune",
            "start": date(2020, 1, 1),
            "end": date(2025, 1, 1),
        },
    ],
    "overridden": ["u2"],
}

D3_EXPECT = {
    "timeline": [
        {
            "claim": "hr3",
            "value": "Pune",
            "start": date(2020, 1, 1),
            "end": date(2025, 2, 1),
        },
        {
            "claim": "u3",
            "value": "Berlin",
            "start": date(2025, 2, 1),
            "end": None,
        },
    ],
    "overridden": [],
}

D6_EXPECT = {
    "overridden": [],
    "disputes": [],
    "timeline": [
        {
            "claim": "a6",
            "value": "Pune",
            "start": date(2020, 1, 1),
            "end": date(2023, 1, 1),
        },
        {
            "claim": "b6",
            "value": "Berlin",
            "start": date(2023, 1, 1),
            "end": None,
        },
    ],
}

D7_EXPECT = {"disputes": [["a7", "b7"]], "overridden": []}

D10_EXPECT = {
    "overridden": [],
    "timeline": [
        {
            "claim": "a10",
            "value": "tea",
            "start": date(2023, 1, 1),
            "end": None,
        },
        {
            "claim": "b10",
            "value": "coffee",
            "start": date(2023, 1, 1),
            "end": None,
        },
    ],
}
