"""Gold cases for extraction retractions."""

from datetime import date

from ontogr_mem.evaluation.cases._extraction_setup import (
    _GRAPH,
)
from ontogr_mem.models.ontology import EdgeType


RETRACTIONS_DATA: list[dict[str, object]] = [
    {
        "id": "extraction-R1",
        "category": "extraction",
        "title": "A retraction closes the fact and asserts nothing new",
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "LIVES_IN",
                    "object_entity": "Berlin",
                    "valid_at": date.fromisoformat("2024-02-01"),
                    "invalid_at": date.fromisoformat("2025-03-01"),
                    "active": False,
                    "retracted_by": 2,
                },
            ],
            "forbid_active_facts": [
                {"subject": "Alice Smith", "predicate": "LIVES_IN"},
            ],
            "actions": {1: ["inserted"], 2: ["retraction"]},
            "queries": [
                {
                    "as_of": date.fromisoformat("2025-04-01"),
                    "subject": "Alice Smith",
                    "predicate": "LIVES_IN",
                    "answer": None,
                },
                {
                    "as_of": date.fromisoformat("2024-06-01"),
                    "subject": "Alice Smith",
                    "predicate": "LIVES_IN",
                    "answer": "Berlin",
                },
            ],
        },
        "steps": [
            _GRAPH,
            {
                "call": "graph.set_ontology",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "entity_types": [],
                    "edge_types": [EdgeType(name="LIVES_IN", cardinality="single")],
                },
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith lives in Berlin.",
                    "type": "message",
                    "reference_time": {"datetime": "2024-02-01T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith no longer lives in Berlin.",
                    "type": "message",
                    "reference_time": {"datetime": "2025-03-01T00:00:00+00:00"},
                },
                "save": "episode2",
            },
            {
                "call": "graph.edge.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "edges",
            },
            {
                "call": "graph.claim.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "claims",
            },
            {
                "call": "graph.edge.list",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "as_of": {"datetime": "2024-06-01T00:00:00+00:00"},
                },
                "save": "edges_asof_2024_06",
            },
            {
                "call": "graph.edge.list",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "as_of": {"datetime": "2025-04-01T00:00:00+00:00"},
                },
                "save": "edges_asof_2025_04",
            },
        ],
        "checks": [
            {
                "path": "edges.items",
                "absent_match": {
                    "source_node_name": "Alice Smith",
                    "name": "LIVES_IN",
                    "active": True,
                },
            },
            {
                "path": "claims.items",
                "contains_match": {
                    "kind": "end",
                    "episode_uuid": "$episode2.episode.uuid",
                    "valid_at": date.fromisoformat("2025-03-01"),
                    "fact": {"contains": "Berlin"},
                },
            },
            {
                "path": "edges_asof_2024_06.items",
                "contains_match": {
                    "source_node_name": "Alice Smith",
                    "name": "LIVES_IN",
                    "target_node_name": "Berlin",
                    "valid_at": date.fromisoformat("2024-02-01"),
                },
            },
            {
                "path": "edges_asof_2025_04.items",
                "absent_match": {
                    "source_node_name": "Alice Smith",
                    "name": "LIVES_IN",
                },
            },
        ],
    },
    {
        "id": "extraction-R2",
        "category": "extraction",
        "title": "A correction supersedes the old fact and records the new one",
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Initech",
                    "valid_at": date.fromisoformat("2025-01-15"),
                    "active": True,
                },
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Acme",
                    "invalid_at": date.fromisoformat("2025-01-15"),
                    "active": False,
                    "invalidated_by": "Initech",
                },
            ],
            "actions": {1: ["inserted"], 2: ["closed"]},
        },
        "steps": [
            _GRAPH,
            {
                "call": "graph.set_ontology",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "entity_types": [],
                    "edge_types": [EdgeType(name="WORKS_AT", cardinality="single")],
                },
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith works at Acme.",
                    "type": "message",
                    "reference_time": {"datetime": "2024-02-01T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Correction: Alice Smith works at Initech, not Acme.",
                    "type": "message",
                    "reference_time": {"datetime": "2025-01-15T00:00:00+00:00"},
                },
                "save": "episode2",
            },
            {
                "call": "graph.edge.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "edges",
            },
            {
                "call": "graph.claim.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "claims",
            },
        ],
        "checks": [
            {
                "path": "edges.items",
                "contains_match": {
                    "source_node_name": "Alice Smith",
                    "name": "WORKS_AT",
                    "target_node_name": "Initech",
                    "valid_at": date.fromisoformat("2025-01-15"),
                    "active": True,
                },
            },
            {
                "path": "edges.items",
                "absent_match": {
                    "source_node_name": "Alice Smith",
                    "name": "WORKS_AT",
                    "target_node_name": "Acme",
                    "active": True,
                },
            },
            {
                "path": "claims.items",
                "contains_match": {
                    "kind": "assert",
                    "episode_uuid": "$episode2.episode.uuid",
                    "fact": {"contains": "Initech"},
                },
            },
        ],
    },
    {
        "id": "extraction-R3",
        "expected_failure": (
            "The language model emits Carol Ng as an "
            "entity of a retraction, so an entity is present."
        ),
        "category": "extraction",
        "title": "A retraction with nothing to retract yet is kept, not dropped",
        "expect": {
            "entities": [],
            "facts": [],
            "actions": {1: ["deferred_retraction"]},
            "errors": 0,
        },
        "steps": [
            _GRAPH,
            {
                "call": "graph.set_ontology",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "entity_types": [],
                    "edge_types": [EdgeType(name="WORKS_AT", cardinality="single")],
                },
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Forget what I said about Carol Ng's job.",
                    "type": "message",
                    "reference_time": {"datetime": "2025-01-01T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "task.get",
                "args": {"uuid": "$episode1.task.uuid"},
                "save": "task1",
            },
            {
                "call": "graph.node.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "nodes",
            },
            {
                "call": "graph.edge.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "edges",
            },
        ],
        "checks": [
            {"path": "nodes.items", "length": 0},
            {"path": "edges.items", "length": 0},
            {"path": "task1.status", "equals": "succeeded"},
        ],
    },
    {
        "id": "extraction-R4",
        "category": "extraction",
        "title": "A fact can be asserted again after it was retracted",
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "LIVES_IN",
                    "object_entity": "Berlin",
                    "valid_at": date.fromisoformat("2024-02-01"),
                    "invalid_at": date.fromisoformat("2025-03-01"),
                    "active": False,
                    "retracted_by": 2,
                },
                {
                    "subject": "Alice Smith",
                    "predicate": "LIVES_IN",
                    "object_entity": "Berlin",
                    "valid_at": date.fromisoformat("2026-05-01"),
                    "active": True,
                },
            ],
            "actions": {1: ["inserted"], 2: ["retraction"], 3: ["inserted"]},
            "queries": [
                {
                    "as_of": date.fromisoformat("2025-06-01"),
                    "subject": "Alice Smith",
                    "predicate": "LIVES_IN",
                    "answer": None,
                },
                {
                    "as_of": date.fromisoformat("2026-06-01"),
                    "subject": "Alice Smith",
                    "predicate": "LIVES_IN",
                    "answer": "Berlin",
                },
            ],
        },
        "steps": [
            _GRAPH,
            {
                "call": "graph.set_ontology",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "entity_types": [],
                    "edge_types": [EdgeType(name="LIVES_IN", cardinality="single")],
                },
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith lives in Berlin.",
                    "type": "message",
                    "reference_time": {"datetime": "2024-02-01T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith no longer lives in Berlin.",
                    "type": "message",
                    "reference_time": {"datetime": "2025-03-01T00:00:00+00:00"},
                },
                "save": "episode2",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith lives in Berlin again.",
                    "type": "message",
                    "reference_time": {"datetime": "2026-05-01T00:00:00+00:00"},
                },
                "save": "episode3",
            },
            {
                "call": "graph.edge.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "edges",
            },
            {
                "call": "graph.claim.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "claims",
            },
            {
                "call": "graph.edge.list",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "as_of": {"datetime": "2025-06-01T00:00:00+00:00"},
                },
                "save": "edges_asof_2025_06",
            },
            {
                "call": "graph.edge.list",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "as_of": {"datetime": "2026-06-01T00:00:00+00:00"},
                },
                "save": "edges_asof_2026_06",
            },
        ],
        "checks": [
            {
                "path": "claims.items",
                "contains_match": {
                    "kind": "end",
                    "episode_uuid": "$episode2.episode.uuid",
                    "valid_at": date.fromisoformat("2025-03-01"),
                },
            },
            {
                "path": "edges.items",
                "contains_match": {
                    "source_node_name": "Alice Smith",
                    "name": "LIVES_IN",
                    "target_node_name": "Berlin",
                    "valid_at": date.fromisoformat("2026-05-01"),
                    "active": True,
                },
            },
            {
                "path": "edges_asof_2025_06.items",
                "absent_match": {
                    "source_node_name": "Alice Smith",
                    "name": "LIVES_IN",
                },
            },
            {
                "path": "edges_asof_2026_06.items",
                "contains_match": {
                    "source_node_name": "Alice Smith",
                    "name": "LIVES_IN",
                    "target_node_name": "Berlin",
                },
            },
        ],
    },
    {
        "id": "extraction-R5",
        "category": "extraction",
        "title": "Out-of-order retraction applies retroactively",
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Acme",
                    "valid_at": date.fromisoformat("2023-06-01"),
                    "invalid_at": date.fromisoformat("2025-03-01"),
                    "active": False,
                },
            ],
            "forbid_active_facts": [
                {"subject": "Alice Smith", "predicate": "WORKS_AT"},
            ],
            "actions": {1: ["deferred_retraction"], 2: ["retracted_on_arrival"]},
        },
        "steps": [
            _GRAPH,
            {
                "call": "graph.set_ontology",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "entity_types": [],
                    "edge_types": [EdgeType(name="WORKS_AT", cardinality="single")],
                },
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith no longer works at Acme.",
                    "type": "message",
                    "reference_time": {"datetime": "2025-03-01T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith works at Acme since June 2023.",
                    "type": "message",
                    "reference_time": {"datetime": "2023-06-01T00:00:00+00:00"},
                },
                "save": "episode2",
            },
            {
                "call": "graph.edge.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "edges",
            },
            {
                "call": "graph.claim.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "claims",
            },
            {
                "call": "graph.edge.list",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "as_of": {"datetime": "2024-01-01T00:00:00+00:00"},
                },
                "save": "edges_asof_2024_01",
            },
        ],
        "checks": [
            {
                "path": "edges.items",
                "absent_match": {
                    "source_node_name": "Alice Smith",
                    "name": "WORKS_AT",
                    "target_node_name": "Acme",
                    "active": True,
                },
            },
            {
                "path": "claims.items",
                "contains_match": {
                    "kind": "end",
                    "episode_uuid": "$episode1.episode.uuid",
                    "valid_at": date.fromisoformat("2025-03-01"),
                },
            },
            {
                "path": "claims.items",
                "contains_match": {
                    "kind": "assert",
                    "episode_uuid": "$episode2.episode.uuid",
                    "valid_at": date.fromisoformat("2023-06-01"),
                },
            },
            {
                "path": "edges_asof_2024_01.items",
                "contains_match": {
                    "source_node_name": "Alice Smith",
                    "name": "WORKS_AT",
                    "target_node_name": "Acme",
                },
            },
        ],
    },
    {
        "id": "extraction-R6",
        "category": "extraction",
        "title": "A hypothetical about a fact does not retract it",
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Acme",
                    "active": True,
                },
            ],
            "actions": {1: ["inserted"], 2: ["skipped"]},
        },
        "steps": [
            _GRAPH,
            {
                "call": "graph.set_ontology",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "entity_types": [],
                    "edge_types": [EdgeType(name="WORKS_AT", cardinality="single")],
                },
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith works at Acme.",
                    "type": "message",
                    "reference_time": {"datetime": "2024-02-01T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": (
                        "If Alice Smith left Acme, we would need a new lead "
                        "for the project."
                    ),
                    "type": "message",
                    "reference_time": {"datetime": "2025-02-01T00:00:00+00:00"},
                },
                "save": "episode2",
            },
            {
                "call": "graph.edge.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "edges",
            },
        ],
        "checks": [
            {
                "path": "edges.items",
                "contains_match": {
                    "source_node_name": "Alice Smith",
                    "name": "WORKS_AT",
                    "target_node_name": "Acme",
                    "active": True,
                },
            },
        ],
    },
]
