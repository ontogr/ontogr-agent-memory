"""Gold cases for namespace handling."""

from __future__ import annotations

from typing import Any

from ontogr_mem.evaluation.cases._builder import GoldCaseBuilder
from ontogr_mem.evaluation.cases._policy_setup import (
    _DEFAULT_CHANGE,
    _LINEAGE_CHANGE,
    _LIVES_IN,
    _NAMED_CHANGE,
    _REPLAY_CHANGE,
    _STRICT,
    _UNKNOWN_CLASS,
)
from ontogr_mem.models.policy import AuthorityPolicy


class NamespaceSteps:
    """Build the public-client steps of the namespace policy cases."""

    @staticmethod
    def create_graph(name: str) -> dict[str, Any]:
        """Create a graph saved under ``name``."""
        return {"call": "graph.create", "args": {"graph_id": name}, "save": name}

    @staticmethod
    def set_policy(
        graph: str, policy: AuthorityPolicy | dict[str, Any], expected: int
    ) -> dict[str, Any]:
        """Store a graph policy against its expected current version."""
        return {
            "call": "policy.set",
            "args": {
                "graph_uuid": f"${graph}.uuid",
                "policy": policy,
                "actor": "operator",
                "reason": "gold case",
                "expected_version": expected,
            },
        }

    @staticmethod
    def read_policy(method: str, graph: str, save: str) -> dict[str, Any]:
        """Read the current policy or the version history of a graph."""
        return {
            "call": f"policy.{method}",
            "args": {"graph_uuid": f"${graph}.uuid"},
            "save": save,
        }


NAMESPACE_DATA: list[dict[str, Any]] = [
    GoldCaseBuilder.case(
        "NP1",
        "The first save creates version 1 and one policy_set event",
        {
            "current": {
                "g1": {"version": 1, "spec": {"default": "authority_then_time"}}
            },
            "lineage": {"g1": ["policy_set"]},
            "replay_matches": {"g1": True},
        },
        category="namespace_policy",
        scripted=True,
        steps=[
            NamespaceSteps.create_graph("g1"),
            NamespaceSteps.set_policy("g1", _STRICT, 0),
            NamespaceSteps.read_policy("get", "g1", "current"),
            NamespaceSteps.read_policy("history", "g1", "history"),
        ],
        checks=[
            {"path": "current.version", "equals": 1},
            {"path": "current.policy", "equals": _STRICT},
            {"path": "history.items", "length": 1},
        ],
    )
    | {
        "changed_expectations": [
            _NAMED_CHANGE,
            _DEFAULT_CHANGE,
            _LINEAGE_CHANGE,
            _REPLAY_CHANGE,
        ]
    },
    GoldCaseBuilder.case(
        "NP2",
        "Saving the current spec again is a no-op: no new version, no new event",
        {"current": {"g1": {"version": 1}}, "lineage": {"g1": ["policy_set"]}},
        category="namespace_policy",
        scripted=True,
        steps=[
            NamespaceSteps.create_graph("g1"),
            NamespaceSteps.set_policy("g1", _STRICT, 0),
            NamespaceSteps.set_policy("g1", _STRICT, 1),
            NamespaceSteps.read_policy("get", "g1", "current"),
            NamespaceSteps.read_policy("history", "g1", "history"),
        ],
        checks=[
            {"path": "current.version", "equals": 1},
            {"path": "current.policy", "equals": _STRICT},
            {"path": "history.items", "length": 1},
        ],
    )
    | {
        "changed_expectations": [
            _NAMED_CHANGE,
            _DEFAULT_CHANGE,
            _LINEAGE_CHANGE,
        ]
    },
    GoldCaseBuilder.case(
        "NP3",
        "A changed policy is version 2; version 1 keeps its original spec",
        {
            "current": {
                "g1": {
                    "version": 2,
                    "spec": {
                        "default": "latest_wins",
                        "per_predicate": {"LIVES_IN": "review_on_conflict"},
                    },
                },
            },
            "lineage": {"g1": ["policy_set", "policy_set"]},
            "replay_matches": {"g1": True},
            "versions": [
                {
                    "group": "g1",
                    "version": 1,
                    "spec": {"default": "authority_then_time"},
                }
            ],
            "policy_for": [
                ["g1", "LIVES_IN", "ReviewOnConflict"],
                ["g1", "WORKS_AT", "LatestWins"],
            ],
        },
        category="namespace_policy",
        scripted=True,
        steps=[
            NamespaceSteps.create_graph("g1"),
            NamespaceSteps.set_policy("g1", _STRICT, 0),
            NamespaceSteps.set_policy("g1", _LIVES_IN, 1),
            NamespaceSteps.read_policy("get", "g1", "current"),
            NamespaceSteps.read_policy("history", "g1", "history"),
        ],
        checks=[
            {"path": "current.version", "equals": 2},
            {"path": "current.policy", "equals": _LIVES_IN},
            {"path": "history.items", "length": 2},
            {"path": "history.items.0.version", "equals": 1},
            {"path": "history.items.0.policy", "equals": _STRICT},
        ],
    )
    | {
        "changed_expectations": [
            _NAMED_CHANGE,
            _DEFAULT_CHANGE,
            _LINEAGE_CHANGE,
            _REPLAY_CHANGE,
            "policy_for: the public client reports ranks, not a class per predicate.",
        ]
    },
    GoldCaseBuilder.case(
        "NP4",
        "Closing and reopening the file keeps the current policy and the full lineage",
        {
            "current": {
                "g1": {"version": 1, "spec": {"default": "authority_then_time"}}
            },
            "lineage": {"g1": ["policy_set", "rederive"]},
            "replay_matches": {"g1": True},
        },
        category="namespace_policy",
        scripted=True,
        steps=[
            NamespaceSteps.create_graph("g1"),
            NamespaceSteps.set_policy("g1", _STRICT, 0),
            {"call": "client.reopen"},
            NamespaceSteps.read_policy("get", "g1", "current"),
            NamespaceSteps.read_policy("history", "g1", "history"),
        ],
        checks=[
            {"path": "current.version", "equals": 1},
            {"path": "current.policy", "equals": _STRICT},
            {"path": "history.items", "length": 1},
        ],
    )
    | {
        "changed_expectations": [
            _NAMED_CHANGE,
            _DEFAULT_CHANGE,
            _LINEAGE_CHANGE,
            _REPLAY_CHANGE,
        ]
    },
    GoldCaseBuilder.case(
        "NP5",
        "Each namespace has its own versions and its own lineage",
        {
            "current": {
                "g1": {"version": 1, "spec": {"default": "authority_then_time"}},
                "g2": {"version": 1, "spec": {"default": "review_on_conflict"}},
            },
            "lineage": {"g1": ["policy_set"], "g2": ["policy_set", "migration"]},
            "policy_for": [
                ["g1", "WORKS_AT", "AuthorityThenTime"],
                ["g2", "WORKS_AT", "ReviewOnConflict"],
            ],
        },
        category="namespace_policy",
        scripted=True,
        steps=[
            NamespaceSteps.create_graph("g1"),
            NamespaceSteps.create_graph("g2"),
            NamespaceSteps.set_policy("g1", _STRICT, 0),
            NamespaceSteps.set_policy("g2", _LIVES_IN, 0),
            NamespaceSteps.read_policy("get", "g1", "current"),
            NamespaceSteps.read_policy("history", "g1", "history"),
            NamespaceSteps.read_policy("get", "g2", "other"),
            NamespaceSteps.read_policy("history", "g2", "other_history"),
        ],
        checks=[
            {"path": "current.version", "equals": 1},
            {"path": "current.policy", "equals": _STRICT},
            {"path": "history.items", "length": 1},
            {"path": "other.version", "equals": 1},
            {"path": "other.policy", "equals": _LIVES_IN},
            {"path": "other_history.items", "length": 1},
        ],
    )
    | {
        "changed_expectations": [
            _NAMED_CHANGE,
            _DEFAULT_CHANGE,
            _LINEAGE_CHANGE,
            "policy_for: the public client reports ranks, not a class per predicate.",
        ]
    },
    GoldCaseBuilder.case(
        "NP6",
        "UPDATE and DELETE on the lineage and the versions are rejected",
        {
            "current": {
                "g1": {"version": 1, "spec": {"default": "authority_then_time"}}
            },
            "lineage": {"g1": ["policy_set", "rederive"]},
            "replay_matches": {"g1": True},
        },
        category="namespace_policy",
        excluded_reason=(
            "The case grades append-only SQL triggers on tables the schema does "
            "not have."
        ),
    ),
    GoldCaseBuilder.case(
        "NP7",
        "An unknown policy name raises ValueError, and no version or event is written",
        {
            "current": {
                "g1": {"version": 1, "spec": {"default": "authority_then_time"}}
            },
            "lineage": {"g1": ["policy_set"]},
            "replay_matches": {"g1": True},
        },
        category="namespace_policy",
        scripted=True,
        steps=[
            NamespaceSteps.create_graph("g1"),
            NamespaceSteps.set_policy("g1", _STRICT, 0),
            NamespaceSteps.set_policy("g1", _UNKNOWN_CLASS, 1)
            | {"capture_error": "rejected"},
            NamespaceSteps.read_policy("get", "g1", "current"),
            NamespaceSteps.read_policy("history", "g1", "history"),
        ],
        checks=[
            {"path": "rejected", "equals": "ValidationError"},
            {"path": "current.version", "equals": 1},
            {"path": "current.policy", "equals": _STRICT},
            {"path": "history.items", "length": 1},
        ],
    )
    | {
        "changed_expectations": [
            _NAMED_CHANGE,
            _DEFAULT_CHANGE,
            _LINEAGE_CHANGE,
            _REPLAY_CHANGE,
            "An unknown policy name is an unknown source class.",
        ]
    },
]
