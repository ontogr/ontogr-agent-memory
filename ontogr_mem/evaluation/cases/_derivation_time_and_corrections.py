"""Gold cases for derivation time and corrections."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from ontogr_mem.evaluation.cases._builder import GoldCaseBuilder
from ontogr_mem.evaluation.cases._derivation_setup import (
    D6_EXPECT,
    D7_EXPECT,
    D10_EXPECT,
)
from ontogr_mem.models.policy import AuthorityPolicy, SourceClass


TIME_AND_CORRECTIONS_DATA: list[dict[str, Any]] = [
    GoldCaseBuilder.case(
        "D5",
        "A lower-ranked end marker inside a confirmed span is ignored",
        {
            "ignored_markers": ["e5"],
            "timeline": [
                {
                    "claim": "hr5",
                    "value": "Acme",
                    "start": date(2020, 1, 1),
                    "end": None,
                },
            ],
        },
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("WORKS_AT", "single"),
            GoldCaseBuilder.episode_step(
                "Alice worked at Acme since 2020-01-01.",
                reference_time=datetime(2024, 6, 1, tzinfo=UTC),
                source_class=SourceClass.RECORD,
                source_id="hr-feed",
            ),
            GoldCaseBuilder.episode_step(
                "Alice worked at Acme. Alice stopped working at Acme on 2022-01-01.",
                reference_time=datetime(2024, 7, 1, tzinfo=UTC),
                source_class=SourceClass.INFORMAL,
                source_id="chat",
            ),
            GoldCaseBuilder.list_at_step("hr5", datetime(2023, 1, 1, tzinfo=UTC)),
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$at.hr5.items.0.uuid",
                },
                "save": "explain.hr5",
            },
        ],
        checks=[
            {
                "path": "at.hr5.items",
                "rows": [
                    {
                        "fact": "hr5 Acme",
                        "valid_at": datetime(2020, 1, 1, tzinfo=UTC),
                        "invalid_at": None,
                    }
                ],
            },
            {"path": "at.hr5.items", "length": 1},
            {
                "path": "explain.hr5.claims",
                "rows": [{"claim.fact": "e5 Acme", "status": "ended"}],
            },
        ],
        scripted=True,
        model_outputs=[
            GoldCaseBuilder.extraction_output(
                "hr5 Acme",
                subject="Alice",
                object_name="Acme",
                predicate="WORKS_AT",
                quote="Alice worked at Acme",
                valid_at=datetime(2020, 1, 1, tzinfo=UTC),
            ),
            GoldCaseBuilder.extraction_output(
                "e5 Acme",
                subject="Alice",
                object_name="Acme",
                predicate="WORKS_AT",
                quote="Alice stopped working at Acme",
                kind="end",
                invalid_at=datetime(2022, 1, 1, tzinfo=UTC),
            ),
        ],
    ),
    GoldCaseBuilder.case(
        "D5b",
        "A lower-ranked end marker after the last confirmation applies",
        {
            "ignored_markers": [],
            "timeline": [
                {
                    "claim": "hr5",
                    "value": "Acme",
                    "start": date(2020, 1, 1),
                    "end": date(2024, 9, 1),
                },
            ],
        },
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("WORKS_AT", "single"),
            GoldCaseBuilder.episode_step(
                "Alice worked at Acme since 2020-01-01.",
                reference_time=datetime(2024, 6, 1, tzinfo=UTC),
                source_class=SourceClass.RECORD,
                source_id="hr-feed",
            ),
            GoldCaseBuilder.episode_step(
                "Alice worked at Acme. Alice stopped working at Acme on 2024-09-01.",
                reference_time=datetime(2024, 10, 1, tzinfo=UTC),
                source_class=SourceClass.INFORMAL,
                source_id="chat",
            ),
            GoldCaseBuilder.list_at_step("hr5", datetime(2023, 1, 1, tzinfo=UTC)),
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$at.hr5.items.0.uuid",
                },
                "save": "explain.hr5",
            },
        ],
        checks=[
            {
                "path": "at.hr5.items",
                "rows": [
                    {
                        "fact": "hr5 Acme",
                        "valid_at": datetime(2020, 1, 1, tzinfo=UTC),
                        "invalid_at": datetime(2024, 9, 1, tzinfo=UTC),
                    }
                ],
            },
            {"path": "at.hr5.items", "length": 1},
            {
                "path": "explain.hr5.claims",
                "rows": [{"claim.fact": "e5b Acme", "status": "ended"}],
            },
        ],
        scripted=True,
        model_outputs=[
            GoldCaseBuilder.extraction_output(
                "hr5 Acme",
                subject="Alice",
                object_name="Acme",
                predicate="WORKS_AT",
                quote="Alice worked at Acme",
                valid_at=datetime(2020, 1, 1, tzinfo=UTC),
            ),
            GoldCaseBuilder.extraction_output(
                "e5b Acme",
                subject="Alice",
                object_name="Acme",
                predicate="WORKS_AT",
                quote="Alice stopped working at Acme",
                kind="end",
                invalid_at=datetime(2024, 9, 1, tzinfo=UTC),
            ),
        ],
    ),
    GoldCaseBuilder.case(
        "D6",
        "At equal rank the later start ends the earlier claim",
        D6_EXPECT,
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("LIVES_IN", "single"),
            GoldCaseBuilder.edge_step(
                "a6",
                "Pune",
                predicate="LIVES_IN",
                valid_at=datetime(2020, 1, 1, tzinfo=UTC),
                source_id="user",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.edge_step(
                "b6",
                "Berlin",
                predicate="LIVES_IN",
                valid_at=datetime(2023, 1, 1, tzinfo=UTC),
                source_id="user",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.explain_step("a6"),
            GoldCaseBuilder.explain_step("b6"),
            GoldCaseBuilder.list_step(),
        ],
        checks=[
            {
                "path": "explain.a6.edge.valid_at",
                "equals": datetime(2020, 1, 1, tzinfo=UTC),
            },
            {
                "path": "explain.a6.edge.invalid_at",
                "equals": datetime(2023, 1, 1, tzinfo=UTC),
            },
            {
                "path": "explain.b6.edge.valid_at",
                "equals": datetime(2023, 1, 1, tzinfo=UTC),
            },
            {"path": "explain.b6.edge.invalid_at", "exists": False},
            {
                "path": "explain.a6.claims",
                "rows": [
                    {"claim.fact": "a6 Pune", "status": "believed"},
                    {"claim.fact": "b6 Berlin", "status": "believed"},
                ],
            },
            {
                "path": "current.items",
                "rows": [
                    {
                        "fact": "b6 Berlin",
                        "valid_at": datetime(2023, 1, 1, tzinfo=UTC),
                        "invalid_at": None,
                    },
                ],
            },
        ],
    ),
    GoldCaseBuilder.case(
        "D7",
        "Same start, same rank, different values is a dispute",
        D7_EXPECT,
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("LIVES_IN", "single"),
            GoldCaseBuilder.edge_step(
                "a7",
                "Pune",
                predicate="LIVES_IN",
                valid_at=datetime(2023, 1, 1, tzinfo=UTC),
                source_id="user",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.edge_step(
                "b7",
                "Berlin",
                predicate="LIVES_IN",
                valid_at=datetime(2023, 1, 1, tzinfo=UTC),
                source_id="user2",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.explain_step("a7"),
            GoldCaseBuilder.explain_step("b7"),
            GoldCaseBuilder.list_step(),
        ],
        checks=[
            {
                "path": "explain.a7.claims",
                "rows": [
                    {"claim.fact": "a7 Pune", "status": "believed"},
                    {"claim.fact": "b7 Berlin", "status": "believed"},
                ],
            },
            {
                "path": "current.items",
                "rows": [
                    {"fact": "a7 Pune", "disputed": True},
                    {"fact": "b7 Berlin", "disputed": True},
                ],
            },
        ],
    ),
    GoldCaseBuilder.case(
        "D8",
        "Swapping the policy re-ranks every claim with no re-ingest",
        {
            "overridden": ["w8"],
            "timeline": [
                {
                    "claim": "hr8",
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
                "hr8",
                "Pune",
                predicate="LIVES_IN",
                valid_at=datetime(2020, 1, 1, tzinfo=UTC),
                invalid_at=datetime(2025, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.RECORD,
            ),
            GoldCaseBuilder.edge_step(
                "w8",
                "Berlin",
                predicate="LIVES_IN",
                valid_at=datetime(2022, 1, 1, tzinfo=UTC),
                invalid_at=datetime(2024, 1, 1, tzinfo=UTC),
                source_id="web",
                source_class=SourceClass.INFORMAL,
            ),
            GoldCaseBuilder.explain_step("hr8"),
            GoldCaseBuilder.list_at_step("initial", datetime(2023, 1, 1, tzinfo=UTC)),
            {
                "call": "policy.set",
                "args": {
                    "policy": AuthorityPolicy(
                        class_rank={
                            SourceClass.RECORD: 0,
                            SourceClass.PRIMARY: 3,
                            SourceClass.SELF: 2,
                            SourceClass.THIRD_PARTY: 1,
                            SourceClass.SECONDARY: 1,
                            SourceClass.UNLABELED: 1,
                            SourceClass.INFORMAL: 4,
                        }
                    ),
                    "actor": "gold",
                    "reason": "swap record and informal ranks",
                    "expected_version": 0,
                    "graph_uuid": "$graph.uuid",
                },
                "save": "policy_task",
            },
            GoldCaseBuilder.list_at_step("before", datetime(2021, 1, 1, tzinfo=UTC)),
            GoldCaseBuilder.list_at_step("during", datetime(2023, 1, 1, tzinfo=UTC)),
            GoldCaseBuilder.list_at_step("after", datetime(2024, 6, 1, tzinfo=UTC)),
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$edge.hr8",
                },
                "save": "explain.hr8_swapped",
            },
        ],
        checks=[
            {
                "path": "explain.hr8.claims",
                "rows": [{"claim.fact": "w8 Berlin", "status": "overridden"}],
            },
            {
                "path": "at.initial.items",
                "rows": [
                    {
                        "fact": "hr8 Pune",
                        "valid_at": datetime(2020, 1, 1, tzinfo=UTC),
                        "invalid_at": datetime(2025, 1, 1, tzinfo=UTC),
                    }
                ],
            },
            {"path": "at.initial.items", "length": 1},
            {
                "path": "at.before.items",
                "rows": [
                    {
                        "fact": "hr8 Pune",
                        "valid_at": datetime(2020, 1, 1, tzinfo=UTC),
                        "invalid_at": datetime(2022, 1, 1, tzinfo=UTC),
                    }
                ],
            },
            {"path": "at.before.items", "length": 1},
            {
                "path": "at.during.items",
                "rows": [
                    {
                        "fact": "w8 Berlin",
                        "valid_at": datetime(2022, 1, 1, tzinfo=UTC),
                        "invalid_at": datetime(2024, 1, 1, tzinfo=UTC),
                    }
                ],
            },
            {"path": "at.during.items", "length": 1},
            {
                "path": "at.after.items",
                "rows": [
                    {
                        "fact": "hr8 Pune",
                        "valid_at": datetime(2024, 1, 1, tzinfo=UTC),
                        "invalid_at": datetime(2025, 1, 1, tzinfo=UTC),
                    }
                ],
            },
            {"path": "at.after.items", "length": 1},
            {
                "path": "explain.hr8_swapped.claims",
                "absent_match": {"status": "overridden"},
            },
        ],
        scripted=True,
    ),
    GoldCaseBuilder.case(
        "D9",
        "A per-predicate rank lets the person win one predicate",
        {
            "ranks": {"hr9": 4, "u9": 5},
            "overridden": [],
            "timeline": [
                {
                    "claim": "hr9",
                    "value": "Acme",
                    "start": date(2020, 1, 1),
                    "end": date(2022, 1, 1),
                },
                {
                    "claim": "u9",
                    "value": "Initech",
                    "start": date(2022, 1, 1),
                    "end": date(2023, 1, 1),
                },
                {
                    "claim": "hr9",
                    "value": "Acme",
                    "start": date(2023, 1, 1),
                    "end": date(2025, 1, 1),
                },
            ],
        },
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("WORKS_AT", "single"),
            {
                "call": "policy.set",
                "args": {
                    "policy": AuthorityPolicy(
                        predicate_class_rank={"WORKS_AT": {SourceClass.SELF: 5}}
                    ),
                    "actor": "gold",
                    "reason": "self reports outrank records at WORKS_AT",
                    "expected_version": 0,
                    "graph_uuid": "$graph.uuid",
                },
                "save": "policy_task",
            },
            GoldCaseBuilder.edge_step(
                "hr9",
                "Acme",
                predicate="WORKS_AT",
                valid_at=datetime(2020, 1, 1, tzinfo=UTC),
                invalid_at=datetime(2025, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.RECORD,
            ),
            GoldCaseBuilder.edge_step(
                "u9",
                "Initech",
                predicate="WORKS_AT",
                valid_at=datetime(2022, 1, 1, tzinfo=UTC),
                invalid_at=datetime(2023, 1, 1, tzinfo=UTC),
                source_id="user",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.explain_step("hr9"),
            GoldCaseBuilder.list_at_step("before", datetime(2021, 1, 1, tzinfo=UTC)),
            GoldCaseBuilder.list_at_step("during", datetime(2022, 6, 1, tzinfo=UTC)),
            GoldCaseBuilder.list_at_step("after", datetime(2024, 1, 1, tzinfo=UTC)),
        ],
        checks=[
            {
                "path": "explain.hr9.claims",
                "rows": [
                    {"claim.fact": "hr9 Acme", "rank": 4},
                    {"claim.fact": "u9 Initech", "rank": 5},
                ],
            },
            {
                "path": "explain.hr9.claims",
                "absent_match": {"status": "overridden"},
            },
            {
                "path": "at.before.items",
                "rows": [
                    {
                        "fact": "hr9 Acme",
                        "valid_at": datetime(2020, 1, 1, tzinfo=UTC),
                        "invalid_at": datetime(2022, 1, 1, tzinfo=UTC),
                    }
                ],
            },
            {
                "path": "at.during.items",
                "rows": [
                    {
                        "fact": "u9 Initech",
                        "valid_at": datetime(2022, 1, 1, tzinfo=UTC),
                        "invalid_at": datetime(2023, 1, 1, tzinfo=UTC),
                    }
                ],
            },
            {
                "path": "at.after.items",
                "rows": [
                    {
                        "fact": "hr9 Acme",
                        "valid_at": datetime(2023, 1, 1, tzinfo=UTC),
                        "invalid_at": datetime(2025, 1, 1, tzinfo=UTC),
                    }
                ],
            },
        ],
        scripted=True,
    ),
    GoldCaseBuilder.case(
        "D10",
        "A multi-valued predicate ignores rank",
        D10_EXPECT,
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("LIKES", "multi"),
            GoldCaseBuilder.edge_step(
                "a10",
                "tea",
                predicate="LIKES",
                valid_at=datetime(2023, 1, 1, tzinfo=UTC),
                source_id="user",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.edge_step(
                "b10",
                "coffee",
                predicate="LIKES",
                valid_at=datetime(2023, 1, 1, tzinfo=UTC),
                source_id="web",
                source_class=SourceClass.INFORMAL,
            ),
            GoldCaseBuilder.explain_step("a10"),
            GoldCaseBuilder.explain_step("b10"),
            GoldCaseBuilder.list_step(),
        ],
        checks=[
            {
                "path": "explain.a10.claims",
                "rows": [
                    {"claim.fact": "a10 tea", "status": "believed"},
                    {"claim.fact": "b10 coffee", "status": "believed"},
                ],
            },
            {
                "path": "explain.a10.edge.valid_at",
                "equals": datetime(2023, 1, 1, tzinfo=UTC),
            },
            {"path": "explain.a10.edge.invalid_at", "exists": False},
            {
                "path": "explain.b10.edge.valid_at",
                "equals": datetime(2023, 1, 1, tzinfo=UTC),
            },
            {"path": "explain.b10.edge.invalid_at", "exists": False},
            {
                "path": "current.items",
                "rows": [{"fact": "a10 tea"}, {"fact": "b10 coffee"}],
            },
        ],
    ),
    GoldCaseBuilder.case(
        "D11",
        "A document's own hint can lower its class, by at most the cap",
        {"ranks": {"d11": 3, "s11": 4}},
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("LIVES_IN", "single"),
            GoldCaseBuilder.episode_step(
                "Alice lived in Pune since 2020-01-01.",
                reference_time=datetime(2025, 1, 1, tzinfo=UTC),
                source_class=SourceClass.RECORD,
                source_id="doc",
            ),
            GoldCaseBuilder.episode_step(
                "Alice lived in Pune since 2021-01-01.",
                reference_time=datetime(2025, 1, 1, tzinfo=UTC),
                source_class=SourceClass.RECORD,
                source_id="doc",
            ),
            GoldCaseBuilder.list_at_step("first", datetime(2023, 1, 1, tzinfo=UTC)),
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$at.first.items.0.uuid",
                },
                "save": "explain.d11",
            },
        ],
        checks=[
            {
                "path": "explain.d11.claims",
                "rows": [
                    {"claim.fact": "d11 Pune", "rank": 3},
                    {"claim.fact": "s11 Pune", "rank": 4},
                ],
            },
            {"path": "at.first.items", "length": 1},
        ],
        scripted=True,
        model_outputs=[
            GoldCaseBuilder.extraction_output(
                "d11 Pune",
                subject="Alice",
                object_name="Pune",
                predicate="LIVES_IN",
                quote="Alice lived in Pune",
                valid_at=datetime(2020, 1, 1, tzinfo=UTC),
                hint_down=3,
            ),
            GoldCaseBuilder.extraction_output(
                "s11 Pune",
                subject="Alice",
                object_name="Pune",
                predicate="LIVES_IN",
                quote="Alice lived in Pune",
                valid_at=datetime(2021, 1, 1, tzinfo=UTC),
            ),
        ],
    ),
    GoldCaseBuilder.case(
        "D12",
        "A policy swap revives a claim that a marker had removed",
        {
            "ignored_markers": ["m12"],
            "voided": [],
            "timeline": [
                {
                    "claim": "hr12",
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
                "hr12",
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
                source_class=SourceClass.PRIMARY,
                source_id="review",
            ),
            GoldCaseBuilder.explain_step("hr12"),
            GoldCaseBuilder.list_at_step("initial", datetime(2023, 1, 1, tzinfo=UTC)),
            {
                "call": "policy.set",
                "args": {
                    "policy": AuthorityPolicy(
                        class_rank={
                            SourceClass.RECORD: 2,
                            SourceClass.PRIMARY: 3,
                            SourceClass.SELF: 2,
                            SourceClass.THIRD_PARTY: 1,
                            SourceClass.SECONDARY: 1,
                            SourceClass.UNLABELED: 1,
                            SourceClass.INFORMAL: 0,
                        }
                    ),
                    "actor": "gold",
                    "reason": "lower the record rank below the review marker",
                    "expected_version": 0,
                    "graph_uuid": "$graph.uuid",
                },
                "save": "policy_task",
            },
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$edge.hr12",
                },
                "save": "explain.hr12_swapped",
            },
            GoldCaseBuilder.list_at_step("swapped", datetime(2023, 1, 1, tzinfo=UTC)),
        ],
        checks=[
            {
                "path": "explain.hr12.claims",
                "rows": [
                    {"claim.fact": "hr12 Pune", "status": "believed"},
                    {"claim.fact": "m12 Pune", "status": "ignored"},
                ],
            },
            {
                "path": "at.initial.items",
                "rows": [
                    {
                        "fact": "hr12 Pune",
                        "valid_at": datetime(2020, 1, 1, tzinfo=UTC),
                        "invalid_at": datetime(2025, 1, 1, tzinfo=UTC),
                    }
                ],
            },
            {"path": "at.initial.items", "length": 1},
            {
                "path": "explain.hr12_swapped.claims",
                "rows": [
                    {"claim.fact": "hr12 Pune", "status": "voided"},
                    {"claim.fact": "m12 Pune", "status": "voided"},
                ],
            },
            {"path": "at.swapped.items", "length": 0},
        ],
        scripted=True,
        model_outputs=[
            GoldCaseBuilder.extraction_output(
                "m12 Pune",
                subject="Alice",
                object_name="Pune",
                predicate="LIVES_IN",
                quote="statement about Pune was retracted",
                kind="void",
            ),
        ],
    ),
]
