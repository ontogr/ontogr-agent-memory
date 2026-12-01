"""Gold cases for derivation authority."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from ontogr_mem.evaluation.cases._builder import GoldCaseBuilder
from ontogr_mem.evaluation.cases._derivation_setup import (
    D1_EXPECT,
    D2_EXPECT,
    D3_EXPECT,
)
from ontogr_mem.models.policy import SourceClass


AUTHORITY_DATA: list[dict[str, Any]] = [
    GoldCaseBuilder.case(
        "D1",
        "A higher-ranked record governs its span, and the user claim stands after it",
        D1_EXPECT,
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("LIVES_IN", "single"),
            GoldCaseBuilder.edge_step(
                "hr1",
                "Pune",
                predicate="LIVES_IN",
                valid_at=datetime(2020, 1, 1, tzinfo=UTC),
                invalid_at=datetime(2025, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.RECORD,
            ),
            GoldCaseBuilder.edge_step(
                "u1",
                "Berlin",
                predicate="LIVES_IN",
                valid_at=datetime(2023, 1, 1, tzinfo=UTC),
                source_id="user",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.explain_step("hr1"),
            GoldCaseBuilder.list_step(),
        ],
        checks=[
            {
                "path": "explain.hr1.claims",
                "rows": [
                    {"claim.fact": "hr1 Pune", "rank": 4},
                    {"claim.fact": "u1 Berlin", "rank": 2},
                ],
            },
            {
                "path": "explain.hr1.edge.valid_at",
                "equals": datetime(2020, 1, 1, tzinfo=UTC),
            },
            {
                "path": "explain.hr1.edge.invalid_at",
                "equals": datetime(2025, 1, 1, tzinfo=UTC),
            },
            {
                "path": "current.items",
                "rows": [
                    {
                        "fact": "u1 Berlin",
                        "valid_at": datetime(2025, 1, 1, tzinfo=UTC),
                        "invalid_at": None,
                    },
                ],
            },
            {
                "path": "explain.hr1.claims",
                "rows": [
                    {"claim.fact": "hr1 Pune", "status": "believed"},
                    {"claim.fact": "u1 Berlin", "status": "believed"},
                ],
            },
        ],
        expected_failure=(
            "A direct write sets observed_at to valid_at, so a lower-ranked "
            "open claim is overridden instead of resuming after the record ends. "
            "The self rank is 2: a person speaking about themself gets no bonus."
        ),
    ),
    GoldCaseBuilder.case(
        "D2",
        "A claim wholly covered by a higher rank is overridden, not deleted",
        D2_EXPECT,
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("LIVES_IN", "single"),
            GoldCaseBuilder.edge_step(
                "hr2",
                "Pune",
                predicate="LIVES_IN",
                valid_at=datetime(2020, 1, 1, tzinfo=UTC),
                invalid_at=datetime(2025, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.RECORD,
            ),
            GoldCaseBuilder.edge_step(
                "u2",
                "Berlin",
                predicate="LIVES_IN",
                valid_at=datetime(2022, 1, 1, tzinfo=UTC),
                invalid_at=datetime(2023, 1, 1, tzinfo=UTC),
                source_id="user",
                source_class=SourceClass.INFORMAL,
            ),
            GoldCaseBuilder.explain_step("hr2"),
            GoldCaseBuilder.list_step(),
        ],
        checks=[
            {
                "path": "explain.hr2.edge.valid_at",
                "equals": datetime(2020, 1, 1, tzinfo=UTC),
            },
            {
                "path": "explain.hr2.edge.invalid_at",
                "equals": datetime(2025, 1, 1, tzinfo=UTC),
            },
            {
                "path": "explain.hr2.claims",
                "rows": [{"claim.fact": "u2 Berlin", "status": "overridden"}],
            },
            {"path": "current.items", "length": 0},
        ],
    ),
    GoldCaseBuilder.case(
        "D2b",
        "A voided cover lets the overridden claim resurface",
        {
            "voided": [["hr2", "v1"]],
            "timeline": [
                {
                    "claim": "u2",
                    "value": "Berlin",
                    "start": date(2022, 1, 1),
                    "end": date(2023, 1, 1),
                },
            ],
            "overridden": [],
        },
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("LIVES_IN", "single"),
            GoldCaseBuilder.edge_step(
                "hr2",
                "Pune",
                predicate="LIVES_IN",
                valid_at=datetime(2020, 1, 1, tzinfo=UTC),
                invalid_at=datetime(2025, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.RECORD,
            ),
            GoldCaseBuilder.edge_step(
                "u2",
                "Berlin",
                predicate="LIVES_IN",
                valid_at=datetime(2022, 1, 1, tzinfo=UTC),
                invalid_at=datetime(2023, 1, 1, tzinfo=UTC),
                source_id="user",
                source_class=SourceClass.INFORMAL,
            ),
            GoldCaseBuilder.episode_step(
                "Alice lived in Pune. That statement about Pune was voided.",
                reference_time=datetime(2025, 4, 1, tzinfo=UTC),
                source_class=SourceClass.RECORD,
                source_id="hr-feed",
            ),
            GoldCaseBuilder.explain_step("hr2"),
            GoldCaseBuilder.list_at_step("resurface", datetime(2022, 6, 1, tzinfo=UTC)),
        ],
        checks=[
            {
                "path": "explain.hr2.claims",
                "rows": [
                    {"claim.fact": "hr2 Pune", "status": "voided"},
                    {"claim.fact": "v1 Pune", "status": "voided"},
                ],
            },
            {
                "path": "explain.hr2.claims",
                "absent_match": {"status": "overridden"},
            },
            {
                "path": "at.resurface.items",
                "rows": [
                    {
                        "fact": "u2 Berlin",
                        "valid_at": datetime(2022, 1, 1, tzinfo=UTC),
                        "invalid_at": datetime(2023, 1, 1, tzinfo=UTC),
                    }
                ],
            },
            {"path": "at.resurface.items", "length": 1},
        ],
        scripted=True,
        model_outputs=[
            GoldCaseBuilder.extraction_output(
                "v1 Pune",
                subject="Alice",
                object_name="Pune",
                predicate="LIVES_IN",
                quote="statement about Pune was voided",
                kind="void",
            ),
        ],
    ),
    GoldCaseBuilder.case(
        "D3",
        "A lagging record does not block a later update",
        D3_EXPECT,
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("LIVES_IN", "single"),
            GoldCaseBuilder.edge_step(
                "hr3",
                "Pune",
                predicate="LIVES_IN",
                valid_at=datetime(2020, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.RECORD,
            ),
            GoldCaseBuilder.edge_step(
                "u3",
                "Berlin",
                predicate="LIVES_IN",
                valid_at=datetime(2025, 2, 1, tzinfo=UTC),
                source_id="user",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.explain_step("hr3"),
            GoldCaseBuilder.explain_step("u3"),
            GoldCaseBuilder.list_step(),
        ],
        checks=[
            {
                "path": "explain.hr3.edge.valid_at",
                "equals": datetime(2020, 1, 1, tzinfo=UTC),
            },
            {
                "path": "explain.hr3.edge.invalid_at",
                "equals": datetime(2025, 2, 1, tzinfo=UTC),
            },
            {
                "path": "explain.u3.edge.valid_at",
                "equals": datetime(2025, 2, 1, tzinfo=UTC),
            },
            {"path": "explain.u3.edge.invalid_at", "exists": False},
            {
                "path": "explain.hr3.claims",
                "rows": [
                    {"claim.fact": "hr3 Pune", "status": "believed"},
                    {"claim.fact": "u3 Berlin", "status": "believed"},
                ],
            },
            {
                "path": "current.items",
                "rows": [
                    {
                        "fact": "u3 Berlin",
                        "valid_at": datetime(2025, 2, 1, tzinfo=UTC),
                        "invalid_at": None,
                    },
                ],
            },
        ],
    ),
    GoldCaseBuilder.case(
        "D4",
        "A lower-ranked void cannot remove a higher-ranked claim",
        {
            "voided": [],
            "ignored_markers": ["v4"],
            "timeline": [
                {
                    "claim": "hr4",
                    "value": "Pune",
                    "start": date(2020, 1, 1),
                    "end": date(2025, 1, 1),
                },
            ],
        },
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("LIVES_IN", "single"),
            GoldCaseBuilder.edge_step(
                "hr4",
                "Pune",
                predicate="LIVES_IN",
                valid_at=datetime(2020, 1, 1, tzinfo=UTC),
                invalid_at=datetime(2025, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.RECORD,
            ),
            GoldCaseBuilder.episode_step(
                "Alice lived in Pune. That statement about Pune was retracted.",
                reference_time=datetime(2025, 3, 1, tzinfo=UTC),
                source_class=SourceClass.INFORMAL,
                source_id="chat",
            ),
            GoldCaseBuilder.explain_step("hr4"),
            GoldCaseBuilder.list_at_step("held", datetime(2023, 1, 1, tzinfo=UTC)),
        ],
        checks=[
            {
                "path": "explain.hr4.claims",
                "rows": [
                    {"claim.fact": "hr4 Pune", "status": "believed"},
                    {"claim.fact": "v4 Pune", "status": "ignored"},
                ],
            },
            {"path": "explain.hr4.claims", "absent_match": {"status": "voided"}},
            {
                "path": "at.held.items",
                "rows": [
                    {
                        "fact": "hr4 Pune",
                        "valid_at": datetime(2020, 1, 1, tzinfo=UTC),
                        "invalid_at": datetime(2025, 1, 1, tzinfo=UTC),
                    }
                ],
            },
            {"path": "at.held.items", "length": 1},
        ],
        scripted=True,
        model_outputs=[
            GoldCaseBuilder.extraction_output(
                "v4 Pune",
                subject="Alice",
                object_name="Pune",
                predicate="LIVES_IN",
                quote="statement about Pune was retracted",
                kind="void",
            ),
        ],
    ),
    GoldCaseBuilder.case(
        "D4b",
        "A void of equal rank removes the claim",
        {
            "voided": [["hr4", "v4b"]],
            "ignored_markers": [],
            "timeline": [],
        },
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("LIVES_IN", "single"),
            GoldCaseBuilder.edge_step(
                "hr4",
                "Pune",
                predicate="LIVES_IN",
                valid_at=datetime(2020, 1, 1, tzinfo=UTC),
                invalid_at=datetime(2025, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.RECORD,
            ),
            GoldCaseBuilder.episode_step(
                "Alice lived in Pune. That statement about Pune was retracted.",
                reference_time=datetime(2025, 3, 1, tzinfo=UTC),
                source_class=SourceClass.RECORD,
                source_id="hr-feed",
            ),
            GoldCaseBuilder.explain_step("hr4"),
            GoldCaseBuilder.list_at_step("removed", datetime(2023, 1, 1, tzinfo=UTC)),
        ],
        checks=[
            {
                "path": "explain.hr4.claims",
                "rows": [
                    {"claim.fact": "hr4 Pune", "status": "voided"},
                    {"claim.fact": "v4b Pune", "status": "voided"},
                ],
            },
            {"path": "explain.hr4.claims", "absent_match": {"status": "ignored"}},
            {"path": "at.removed.items", "length": 0},
        ],
        scripted=True,
        model_outputs=[
            GoldCaseBuilder.extraction_output(
                "v4b Pune",
                subject="Alice",
                object_name="Pune",
                predicate="LIVES_IN",
                quote="statement about Pune was retracted",
                kind="void",
            ),
        ],
    ),
]
