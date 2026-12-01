"""Gold cases for extraction modality."""

from datetime import date

from ontogr_mem.evaluation.cases._extraction_setup import (
    _GRAPH,
)
from ontogr_mem.models.ontology import EdgeType


MODALITY_DATA: list[dict[str, object]] = [
    {
        "id": "extraction-H1",
        "category": "extraction",
        "title": "A hedged plan is not a current fact",
        "expect": {
            "entities": [{"name": "Alice Smith", "type": "Person"}],
            "forbid_facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "LIVES_IN",
                    "object_entity": "Lisbon",
                    "min_confidence": 0.5,
                },
            ],
            "accept_one_of": [
                {"actions": {1: ["skipped"]}},
                {"actions": {1: ["recorded"]}},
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
                    "data": "Alice Smith might be moving to Lisbon next year.",
                    "type": "message",
                    "reference_time": {"datetime": "2025-06-01T00:00:00+00:00"},
                },
                "save": "episode1",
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
            {
                "path": "nodes.items",
                "contains_match": {"name": "Alice Smith", "type": "person"},
            },
            {
                "path": "edges.items",
                "absent_match": {
                    "source_node_name": "Alice Smith",
                    "name": "LIVES_IN",
                    "target_node_name": "Lisbon",
                },
            },
        ],
    },
    {
        "id": "extraction-H2",
        "category": "extraction",
        "title": "A claim reported by someone else is not asserted as fact",
        "expect": {
            "forbid_facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Initech",
                    "min_confidence": 0.5,
                },
            ],
            "accept_one_of": [
                {"actions": {1: ["skipped"]}},
                {"actions": {1: ["recorded"]}},
                {"actions": {1: ["skipped", "recorded"]}},
            ],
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
                    "data": "Bob Ruiz said Alice Smith works at Initech.",
                    "type": "message",
                    "reference_time": {"datetime": "2025-03-10T00:00:00+00:00"},
                },
                "save": "episode1",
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
                "absent_match": {
                    "source_node_name": "Alice Smith",
                    "name": "WORKS_AT",
                    "target_node_name": "Initech",
                },
            },
        ],
    },
    {
        "id": "extraction-H3",
        "category": "extraction",
        "title": "A hedged claim is superseded by a confirmed one, in order",
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Initech",
                    "valid_at": "2025-05",
                    "active": True,
                },
            ],
            "forbid_facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Initech",
                    "min_confidence": 0.5,
                    "valid_at": date.fromisoformat("2025-04-01"),
                },
            ],
            "accept_one_of": [
                {"actions": {1: ["skipped"], 2: ["inserted"]}},
                {"actions": {1: ["recorded"], 2: ["inserted"]}},
            ],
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
                    "data": "Alice Smith might be at Initech now.",
                    "type": "message",
                    "reference_time": {"datetime": "2025-04-01T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": (
                        "Confirmed: Alice Smith has worked at Initech since May 2025."
                    ),
                    "type": "message",
                    "reference_time": {"datetime": "2025-05-02T00:00:00+00:00"},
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
                    "target_node_name": "Initech",
                    "valid_at": "2025-05",
                    "active": True,
                },
            },
            {
                "path": "edges.items",
                "absent_match": {
                    "source_node_name": "Alice Smith",
                    "name": "WORKS_AT",
                    "target_node_name": "Initech",
                    "valid_at": date.fromisoformat("2025-04-01"),
                },
            },
        ],
    },
    {
        "id": "extraction-H4",
        "expected_failure": (
            "The language model returns no date for an approximate year, and a "
            "message claim without a date starts at the reference time."
        ),
        "category": "extraction",
        "title": "An approximate date is not written as a precise day",
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Acme",
                    "active": True,
                    "date_check": "null_or_year_precision",
                },
            ],
            "forbid_facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Acme",
                    "valid_at": date.fromisoformat("2022-01-01"),
                    "precision": "day",
                },
            ],
            "actions": {1: ["inserted"]},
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
                    "data": "Alice Smith joined Acme around 2022.",
                    "type": "message",
                    "reference_time": {"datetime": "2024-06-01T00:00:00+00:00"},
                },
                "save": "episode1",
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
                    "valid_at": {"null_or_prefix": "2022"},
                    "active": True,
                },
            },
            {
                "path": "edges.items",
                "absent_match": {
                    "source_node_name": "Alice Smith",
                    "name": "WORKS_AT",
                    "target_node_name": "Acme",
                    "valid_at": date.fromisoformat("2022-01-01"),
                },
            },
        ],
    },
    {
        "id": "extraction-H5",
        "expected_failure": (
            "The language model reads a hedged doubt as an "
            "end marker, so the fact is no longer active."
        ),
        "category": "extraction",
        "title": "A hedged doubt does not retract a fact",
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "LIVES_IN",
                    "object_entity": "Berlin",
                    "valid_at": date.fromisoformat("2024-02-01"),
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
                    "data": "I don't think Alice Smith lives in Berlin anymore.",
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
                    "name": "LIVES_IN",
                    "target_node_name": "Berlin",
                    "valid_at": date.fromisoformat("2024-02-01"),
                    "active": True,
                },
            },
        ],
    },
    {
        "id": "extraction-H6",
        "category": "extraction",
        "title": "A hypothetical is stored for history and is not an active fact",
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Acme",
                    "stance": "hypothetical",
                },
            ],
            "forbid_active_facts": [
                {"subject": "Alice Smith", "predicate": "WORKS_AT"},
            ],
            "actions": {1: ["recorded"]},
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
                    "data": "Alice Smith might work at Acme.",
                    "type": "message",
                    "reference_time": {"datetime": "2025-06-01T00:00:00+00:00"},
                },
                "save": "episode1",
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
                "path": "claims.items",
                "contains_match": {
                    "modality": "hypothetical",
                    "fact": {"contains": "Acme"},
                },
            },
            {
                "path": "edges.items",
                "absent_match": {
                    "source_node_name": "Alice Smith",
                    "name": "WORKS_AT",
                },
            },
        ],
    },
    {
        "id": "extraction-H7",
        "category": "extraction",
        "title": "A reported denial does not close an asserted fact",
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Acme",
                    "valid_at": date.fromisoformat("2025-01-01"),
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
                    "reference_time": {"datetime": "2025-01-01T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Bob Ruiz said Alice Smith no longer works at Acme.",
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
                    "valid_at": date.fromisoformat("2025-01-01"),
                    "active": True,
                },
            },
        ],
    },
]
