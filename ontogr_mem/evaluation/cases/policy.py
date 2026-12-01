"""Ported policy and namespace gold cases and cases excluded from execution."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from ontogr_mem.evaluation.cases._builder import GoldCaseBuilder
from ontogr_mem.evaluation.cases._policy_namespace import NAMESPACE_DATA
from ontogr_mem.evaluation.cases._policy_setup import (
    _CONFIDENCE_EXCLUSION,
    _REPLAY_EXCLUSION,
    _REPORTED_OUTPUT,
    _REVIEW_POLICY_EXCLUSION,
)
from ontogr_mem.models.ontology import EdgeType
from ontogr_mem.models.policy import AuthorityPolicy, SourceClass


POLICY_CASES: list[dict[str, Any]] = [
    GoldCaseBuilder.case(
        "P1",
        "HR record outranks a later user statement under the default policy",
        GoldCaseBuilder.states_expect(
            {
                "hr1": {"status": "active"},
                "u1": {
                    "status": "overruled",
                    "invalidated_by": "hr1",
                    "invalid_at": date(2024, 3, 1),
                },
            }
        ),
        category="policy",
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("WORKS_AT", "single"),
            GoldCaseBuilder.edge_step(
                "hr1",
                "Acme",
                predicate="WORKS_AT",
                valid_at=datetime(2024, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.PRIMARY,
            ),
            GoldCaseBuilder.edge_step(
                "u1",
                "Initech",
                predicate="WORKS_AT",
                valid_at=datetime(2024, 3, 1, tzinfo=UTC),
                source_id="user-report",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.explain_step("hr1"),
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$edge.u1",
                },
                "save": {
                    "explain.u1": "",
                    "episode.hr1": "claims.0.claim.episode_uuid",
                },
            },
            GoldCaseBuilder.list_step(),
        ],
        checks=[
            {
                "path": "current.items",
                "rows": [{"fact": "hr1 Acme", "invalid_at": None}],
            },
            {
                "path": "explain.hr1.claims",
                "rows": [{"claim.fact": "u1 Initech", "status": "overridden"}],
            },
            {
                "path": "explain.u1.edge.invalid_at",
                "equals": datetime(2024, 3, 1, tzinfo=UTC),
            },
            {
                "path": "explain.u1.edge.invalidated_by_episode_uuid",
                "equals_saved": "episode.hr1",
            },
        ],
        expected_failure=(
            "An open claim persists until the next "
            "piece begins. The later self report is believed and the earlier "
            "record ends, the reverse of the source case's authority decision."
        ),
    ),
    GoldCaseBuilder.case(
        "P2",
        "Per-predicate policies apply to different predicates in the same slot",
        GoldCaseBuilder.states_expect(
            {
                "hr-lives": {
                    "status": "superseded",
                    "invalidated_by": "user-lives",
                    "invalid_at": date(2025, 6, 1),
                },
                "user-lives": {"status": "active"},
                "hr-work": {"status": "active"},
                "user-work": {
                    "status": "overruled",
                    "invalidated_by": "hr-work",
                },
            }
        ),
        category="policy",
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            {
                "call": "graph.set_ontology",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "entity_types": [],
                    "edge_types": [
                        EdgeType(name="LIVES_IN", cardinality="single"),
                        EdgeType(name="WORKS_AT", cardinality="single"),
                    ],
                },
            },
            {
                "call": "policy.set",
                "args": {
                    "policy": AuthorityPolicy(
                        predicate_class_rank={"LIVES_IN": {SourceClass.SELF: 5}}
                    ),
                    "actor": "gold",
                    "reason": "latest wins for LIVES_IN",
                    "expected_version": 0,
                    "graph_uuid": "$graph.uuid",
                },
                "save": "policy_task",
            },
            GoldCaseBuilder.edge_step(
                "hr-lives",
                "Berlin",
                predicate="LIVES_IN",
                valid_at=datetime(2024, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.PRIMARY,
            ),
            GoldCaseBuilder.edge_step(
                "user-lives",
                "Paris",
                predicate="LIVES_IN",
                valid_at=datetime(2025, 6, 1, tzinfo=UTC),
                source_id="user-report",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.edge_step(
                "hr-work",
                "Acme",
                predicate="WORKS_AT",
                valid_at=datetime(2024, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.PRIMARY,
            ),
            GoldCaseBuilder.edge_step(
                "user-work",
                "Initech",
                predicate="WORKS_AT",
                valid_at=datetime(2025, 6, 1, tzinfo=UTC),
                source_id="user-report",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.explain_step("hr-lives"),
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$edge.user-lives",
                },
                "save": {
                    "explain.user-lives": "",
                    "episode.user-lives": "claims.1.claim.episode_uuid",
                },
            },
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$edge.hr-work",
                },
                "save": {
                    "explain.hr-work": "",
                    "episode.hr-work": "claims.0.claim.episode_uuid",
                },
            },
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$edge.user-work",
                },
                "save": "explain.user-work",
            },
            GoldCaseBuilder.list_step(),
        ],
        checks=[
            {
                "path": "explain.hr-lives.edge.invalid_at",
                "equals": datetime(2025, 6, 1, tzinfo=UTC),
            },
            {
                "path": "explain.hr-lives.edge.invalidated_by_episode_uuid",
                "equals_saved": "episode.user-lives",
            },
            {
                "path": "current.items",
                "rows": [{"fact": "user-lives Paris", "invalid_at": None}],
            },
            {
                "path": "current.items",
                "rows": [{"fact": "hr-work Acme", "invalid_at": None}],
            },
            {
                "path": "explain.hr-work.claims",
                "rows": [{"claim.fact": "user-work Initech", "status": "overridden"}],
            },
            {
                "path": "explain.user-work.edge.invalid_at",
                "equals": datetime(2025, 6, 1, tzinfo=UTC),
            },
            {
                "path": "explain.user-work.edge.invalidated_by_episode_uuid",
                "equals_saved": "episode.hr-work",
            },
        ],
        expected_failure=(
            "The predicate without an override keeps the contract's open-claim "
            "persistence, so the later self report wins in WORKS_AT as well."
        ),
    ),
    GoldCaseBuilder.case(
        "P3",
        "A predicate set to review_on_conflict flags the new claim and decides nothing",
        GoldCaseBuilder.states_expect(
            {
                "hr-allergy": {"status": "active"},
                "user-allergy": {"status": "review"},
            }
        ),
        category="policy",
        excluded_reason=_REVIEW_POLICY_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "A1",
        (
            "A higher-ranked claim that starts later supersedes an earlier lower-ranked"
            "one"
        ),
        GoldCaseBuilder.states_expect(
            {
                "u1": {
                    "status": "superseded",
                    "invalidated_by": "hr1",
                    "invalid_at": date(2024, 1, 1),
                },
                "hr1": {"status": "active"},
            }
        ),
        category="policy",
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("WORKS_AT", "single"),
            GoldCaseBuilder.edge_step(
                "u1",
                "Initech",
                predicate="WORKS_AT",
                valid_at=datetime(2019, 1, 1, tzinfo=UTC),
                source_id="user-report",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.edge_step(
                "hr1",
                "Acme",
                predicate="WORKS_AT",
                valid_at=datetime(2024, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.PRIMARY,
            ),
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$edge.u1",
                },
                "save": {
                    "explain.u1": "",
                    "episode.hr1": "claims.1.claim.episode_uuid",
                },
            },
            GoldCaseBuilder.list_step(),
        ],
        checks=[
            {
                "path": "explain.u1.edge.invalid_at",
                "equals": datetime(2024, 1, 1, tzinfo=UTC),
            },
            {
                "path": "explain.u1.edge.invalidated_by_episode_uuid",
                "equals_saved": "episode.hr1",
            },
            {
                "path": "current.items",
                "rows": [{"fact": "hr1 Acme", "invalid_at": None}],
            },
        ],
    ),
    GoldCaseBuilder.case(
        "A2",
        (
            "A lower-ranked earlier claim keeps the end it states, and does not touch"
            "the stronger claim"
        ),
        GoldCaseBuilder.states_expect(
            {
                "hr1": {"status": "active"},
                "u1": {"status": "bounded", "invalid_at": date(2022, 1, 1)},
            }
        ),
        category="policy",
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("WORKS_AT", "single"),
            GoldCaseBuilder.edge_step(
                "hr1",
                "Acme",
                predicate="WORKS_AT",
                valid_at=datetime(2024, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.PRIMARY,
            ),
            GoldCaseBuilder.edge_step(
                "u1",
                "Globex",
                predicate="WORKS_AT",
                valid_at=datetime(2020, 1, 1, tzinfo=UTC),
                invalid_at=datetime(2022, 1, 1, tzinfo=UTC),
                source_id="user-report",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.explain_step("u1"),
            GoldCaseBuilder.list_step(),
        ],
        checks=[
            {
                "path": "current.items",
                "rows": [{"fact": "hr1 Acme", "invalid_at": None}],
            },
            {
                "path": "explain.u1.edge.invalid_at",
                "equals": datetime(2022, 1, 1, tzinfo=UTC),
            },
        ],
    ),
    GoldCaseBuilder.case(
        "A3",
        "Within one source, a later statement updates the earlier one",
        GoldCaseBuilder.states_expect(
            {
                "u1": {
                    "status": "superseded",
                    "invalidated_by": "u2",
                    "invalid_at": date(2025, 6, 1),
                },
                "u2": {"status": "active"},
            }
        ),
        category="policy",
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("LIVES_IN", "single"),
            GoldCaseBuilder.edge_step(
                "u1",
                "Berlin",
                predicate="LIVES_IN",
                valid_at=datetime(2023, 1, 1, tzinfo=UTC),
                source_id="user-report",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.edge_step(
                "u2",
                "Paris",
                predicate="LIVES_IN",
                valid_at=datetime(2025, 6, 1, tzinfo=UTC),
                source_id="user-report",
                source_class=SourceClass.SELF,
            ),
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$edge.u1",
                },
                "save": {
                    "explain.u1": "",
                    "episode.u2": "claims.1.claim.episode_uuid",
                },
            },
            GoldCaseBuilder.list_step(),
        ],
        checks=[
            {
                "path": "explain.u1.edge.invalid_at",
                "equals": datetime(2025, 6, 1, tzinfo=UTC),
            },
            {
                "path": "explain.u1.edge.invalidated_by_episode_uuid",
                "equals_saved": "episode.u2",
            },
            {
                "path": "current.items",
                "rows": [{"fact": "u2 Paris", "invalid_at": None}],
            },
        ],
    ),
    GoldCaseBuilder.case(
        "A4",
        "Equal rank and start: a confidence gap of at least the margin supersedes",
        GoldCaseBuilder.states_expect(
            {
                "u1": {
                    "status": "superseded",
                    "invalidated_by": "u2",
                    "invalid_at": date(2024, 1, 1),
                },
                "u2": {"status": "active"},
            }
        ),
        category="policy",
        excluded_reason=_CONFIDENCE_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "A5",
        (
            "Equal rank and start: a confidence gap inside the margin is flagged, not"
            "decided"
        ),
        GoldCaseBuilder.states_expect(
            {
                "u1": {"status": "active"},
                "u2": {"status": "review"},
            }
        ),
        category="policy",
        excluded_reason=_CONFIDENCE_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "C1",
        "A claimed rank in the payload is ignored; the connector sets the rank",
        GoldCaseBuilder.states_expect(
            {
                "hr1": {"status": "active", "rank": 3},
                "u1": {
                    "status": "overruled",
                    "invalidated_by": "hr1",
                    "rank": 2,
                },
            }
        ),
        category="policy",
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("WORKS_AT", "single"),
            GoldCaseBuilder.edge_step(
                "hr1",
                "Acme",
                predicate="WORKS_AT",
                valid_at=datetime(2024, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.PRIMARY,
            ),
            GoldCaseBuilder.edge_step(
                "u1",
                "Initech",
                predicate="WORKS_AT",
                valid_at=datetime(2024, 3, 1, tzinfo=UTC),
                source_id="user-report",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.explain_step("hr1"),
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$edge.u1",
                },
                "save": {
                    "explain.u1": "",
                    "episode.hr1": "claims.0.claim.episode_uuid",
                },
            },
            GoldCaseBuilder.list_step(),
        ],
        checks=[
            {
                "path": "explain.hr1.claims",
                "rows": [
                    {"claim.fact": "hr1 Acme", "rank": 3},
                    {"claim.fact": "u1 Initech", "rank": 2},
                ],
            },
            {
                "path": "current.items",
                "rows": [{"fact": "hr1 Acme", "invalid_at": None}],
            },
            {
                "path": "explain.hr1.claims",
                "rows": [{"claim.fact": "u1 Initech", "status": "overridden"}],
            },
            {
                "path": "explain.u1.edge.invalidated_by_episode_uuid",
                "equals_saved": "episode.hr1",
            },
        ],
        expected_failure=(
            "The source case's claimed rank has no public counterpart. The "
            "connector ranks are preserved, but the later claim wins under the "
            "persistence of open claims."
        ),
    ),
    GoldCaseBuilder.case(
        "C2",
        "A connector that is not in the registry ranks below every registered one",
        GoldCaseBuilder.states_expect(
            {
                "u1": {"status": "active", "rank": 2},
                "s1": {
                    "status": "overruled",
                    "invalidated_by": "u1",
                    "rank": 0,
                },
            }
        ),
        category="policy",
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("WORKS_AT", "single"),
            GoldCaseBuilder.edge_step(
                "u1",
                "Initech",
                predicate="WORKS_AT",
                valid_at=datetime(2024, 1, 1, tzinfo=UTC),
                source_id="user-report",
                source_class=SourceClass.SELF,
            ),
            GoldCaseBuilder.edge_step(
                "s1",
                "Acme",
                predicate="WORKS_AT",
                valid_at=datetime(2024, 3, 1, tzinfo=UTC),
                source_id="scraper-x",
                source_class=SourceClass.INFORMAL,
            ),
            GoldCaseBuilder.explain_step("u1"),
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$edge.s1",
                },
                "save": {
                    "explain.s1": "",
                    "episode.u1": "claims.0.claim.episode_uuid",
                },
            },
            GoldCaseBuilder.list_step(),
        ],
        checks=[
            {
                "path": "explain.u1.claims",
                "rows": [
                    {"claim.fact": "u1 Initech", "rank": 2},
                    {"claim.fact": "s1 Acme", "rank": 0},
                ],
            },
            {
                "path": "current.items",
                "rows": [{"fact": "u1 Initech", "invalid_at": None}],
            },
            {
                "path": "explain.u1.claims",
                "rows": [{"claim.fact": "s1 Acme", "status": "overridden"}],
            },
            {
                "path": "explain.s1.edge.invalidated_by_episode_uuid",
                "equals_saved": "episode.u1",
            },
        ],
        expected_failure=(
            "An informal source ranks 0, but the later "
            "claim still wins because the earlier one affirms no span after its "
            "start time."
        ),
    ),
    GoldCaseBuilder.case(
        "H1",
        (
            "Bob says Initech; the HR record stays active, and the report is recorded "
            "with its speaker"
        ),
        GoldCaseBuilder.states_expect(
            {
                "hr1": {"status": "active"},
                "rep1": {"status": "recorded"},
            }
        ),
        category="policy",
        scripted=True,
        model_outputs=[_REPORTED_OUTPUT],
        steps=[
            {"call": "graph.create", "args": {}, "save": "graph"},
            GoldCaseBuilder.ontology_step("WORKS_AT", "single"),
            GoldCaseBuilder.edge_step(
                "hr1",
                "Acme",
                predicate="WORKS_AT",
                valid_at=datetime(2024, 1, 1, tzinfo=UTC),
                source_id="hr-feed",
                source_class=SourceClass.PRIMARY,
            ),
            GoldCaseBuilder.episode_step(
                "Bob said Alice works at Initech.",
                reference_time=datetime(2024, 3, 1, tzinfo=UTC),
                source_class=SourceClass.THIRD_PARTY,
                source_id="chat:bob",
            ),
            {
                "call": "graph.claim.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "claims",
            },
            GoldCaseBuilder.list_step(),
        ],
        checks=[
            {
                "path": "current.items",
                "rows": [{"fact": "hr1 Acme", "invalid_at": None}],
            },
            {"path": "current.items", "length": 1},
            {
                "path": "claims.items",
                "contains_match": {
                    "modality": "reported",
                    "fact": "Alice works at Initech.",
                    "via": {"names": ["Bob"]},
                },
            },
        ],
    ),
    GoldCaseBuilder.case(
        "R1",
        "Changing a predicate's policy re-derives its slot from the raw claims",
        GoldCaseBuilder.states_expect(
            {
                "hr1": {
                    "status": "superseded",
                    "invalidated_by": "u1",
                    "invalid_at": date(2024, 3, 1),
                },
                "u1": {"status": "active"},
            }
        ),
        category="policy",
        excluded_reason=_REPLAY_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "R2",
        "Re-deriving under the original policy gives back the original state",
        GoldCaseBuilder.states_expect(
            {
                "hr1": {"status": "active"},
                "u1": {
                    "status": "overruled",
                    "invalidated_by": "hr1",
                    "invalid_at": date(2024, 3, 1),
                },
            }
        ),
        category="policy",
        excluded_reason=_REPLAY_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "R3",
        "A second re-derivation under the same policy is a no-op",
        GoldCaseBuilder.states_expect(
            {
                "hr1": {"status": "active"},
                "u1": {"status": "overruled", "invalidated_by": "hr1"},
            }
        ),
        category="policy",
        excluded_reason=_REPLAY_EXCLUSION,
    ),
    GoldCaseBuilder.case(
        "R4",
        "A rederive on LIVES_IN does not change WORKS_AT",
        GoldCaseBuilder.states_expect(
            {
                "hr-work": {"status": "active"},
                "u-work": {"status": "overruled", "invalidated_by": "hr-work"},
                "hr-lives": {
                    "status": "superseded",
                    "invalidated_by": "u-lives",
                },
                "u-lives": {"status": "active"},
            }
        ),
        category="policy",
        excluded_reason=_REPLAY_EXCLUSION,
    ),
]


NAMESPACE_CASES = NAMESPACE_DATA
