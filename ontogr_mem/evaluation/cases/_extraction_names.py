"""Gold cases for extraction names."""

from datetime import date

from ontogr_mem.evaluation.cases._extraction_setup import (
    _GRAPH,
)
from ontogr_mem.models.ontology import EdgeType


NAMES_DATA: list[dict[str, object]] = [
    {
        "id": "extraction-P1",
        "expected_failure": (
            "The language model classifies the team as "
            "an organization, so the expected type is absent."
        ),
        "category": "extraction",
        "title": '"She" resolves to the named person in the same episode',
        "expect": {
            "entities": [
                {"name": "Alice Smith", "type": "Person"},
                {"name": "Acme", "type": "Organization"},
                {"name": "Data Team", "type": "Team"},
            ],
            "forbid_entities": ["She", "she"],
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Acme",
                    "valid_at": "2022-03",
                    "active": True,
                },
                {
                    "subject": "Alice Smith",
                    "predicate": "LEADS",
                    "object_entity": "Data Team",
                    "valid_at": date.fromisoformat("2022-03-01"),
                    "active": True,
                },
            ],
            "actions": {1: ["inserted", "inserted"]},
        },
        "steps": [
            _GRAPH,
            {
                "call": "graph.set_ontology",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "entity_types": [],
                    "edge_types": [
                        EdgeType(name="WORKS_AT", cardinality="single"),
                        EdgeType(name="LEADS", cardinality="single"),
                    ],
                },
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": (
                        "Alice Smith joined Acme in March 2022. "
                        "She leads the Data Team."
                    ),
                    "type": "message",
                    "reference_time": {"datetime": "2022-03-01T00:00:00+00:00"},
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
                "path": "nodes.items",
                "contains_match": {"name": "Acme", "type": "organization"},
            },
            {
                "path": "nodes.items",
                "contains_match": {"name": "Data Team", "type": "team"},
            },
            {"path": "nodes.items", "absent_match": {"name": "She"}},
            {"path": "nodes.items", "absent_match": {"name": "she"}},
            {
                "path": "edges.items",
                "contains_match": {
                    "source_node_name": "Alice Smith",
                    "name": "WORKS_AT",
                    "target_node_name": "Acme",
                    "valid_at": "2022-03",
                    "active": True,
                },
            },
            {
                "path": "edges.items",
                "contains_match": {
                    "source_node_name": "Alice Smith",
                    "name": "LEADS",
                    "target_node_name": "Data Team",
                    "valid_at": date.fromisoformat("2022-03-01"),
                    "active": True,
                },
            },
        ],
    },
    {
        "id": "extraction-P2",
        "category": "extraction",
        "title": (
            '"He" and "her" resolve to different people, and the direction is preserved'
        ),
        "expect": {
            "entities": [
                {"name": "Bob Ruiz", "type": "Person"},
                {"name": "Alice Smith", "type": "Person"},
            ],
            "facts": [
                {
                    "subject": "Bob Ruiz",
                    "predicate": "THANKED",
                    "object_entity": "Alice Smith",
                    "active": True,
                },
            ],
            "forbid_facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "THANKED",
                    "object_entity": "Bob Ruiz",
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
                    "edge_types": [EdgeType(name="THANKED", cardinality="multi")],
                },
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": (
                        "Bob Ruiz met Alice Smith on Monday. "
                        "He thanked her for the review."
                    ),
                    "type": "message",
                    "reference_time": {"datetime": "2024-05-06T00:00:00+00:00"},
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
                "contains_match": {"name": "Bob Ruiz", "type": "person"},
            },
            {
                "path": "nodes.items",
                "contains_match": {"name": "Alice Smith", "type": "person"},
            },
            {
                "path": "edges.items",
                "contains_match": {
                    "source_node_name": "Bob Ruiz",
                    "name": "THANKED",
                    "target_node_name": "Alice Smith",
                    "active": True,
                },
            },
            {
                "path": "edges.items",
                "absent_match": {
                    "source_node_name": "Alice Smith",
                    "name": "THANKED",
                    "target_node_name": "Bob Ruiz",
                },
            },
        ],
    },
    {
        "id": "extraction-P3",
        "expected_failure": (
            "The language model extracts Paris from an "
            "unresolvable pronoun, so an entity is present."
        ),
        "category": "extraction",
        "title": "Unresolvable pronoun creates nothing",
        "expect": {
            "entities": [],
            "forbid_entities": ["She", "she"],
            "facts": [],
            "actions": {1: ["skipped"]},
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
                    "data": "She moved to Paris last week.",
                    "type": "message",
                    "reference_time": {"datetime": "2024-05-06T00:00:00+00:00"},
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
            {"path": "nodes.items", "length": 0},
            {"path": "edges.items", "length": 0},
            {"path": "nodes.items", "absent_match": {"name": "She"}},
            {"path": "nodes.items", "absent_match": {"name": "she"}},
        ],
    },
    {
        "id": "extraction-P4",
        "expected_failure": (
            "The language model emits RUNS instead of "
            "HIRED, so the expected fact is absent."
        ),
        "category": "extraction",
        "title": '"She" in a later episode refers to a person from an earlier one',
        "expect": {
            "entities": [
                {"name": "Carol Ng", "type": "Person"},
                {"name": "Dan Park", "type": "Person"},
            ],
            "facts": [
                {
                    "subject": "Carol Ng",
                    "predicate": "HIRED",
                    "object_entity": "Dan Park",
                    "valid_at": date.fromisoformat("2025-01-27"),
                    "tolerance_days": 7,
                    "active": True,
                },
            ],
            "actions": {1: ["inserted"], 2: ["inserted"]},
        },
        "steps": [
            _GRAPH,
            {
                "call": "graph.set_ontology",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "entity_types": [],
                    "edge_types": [EdgeType(name="HIRED", cardinality="multi")],
                },
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Carol Ng runs the Berlin office.",
                    "type": "message",
                    "reference_time": {"datetime": "2025-01-10T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "She hired Dan Park last week.",
                    "type": "message",
                    "reference_time": {"datetime": "2025-02-03T00:00:00+00:00"},
                },
                "save": "episode2",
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
                "contains_match": {"name": "Carol Ng", "type": "person"},
            },
            {
                "path": "nodes.items",
                "contains_match": {"name": "Dan Park", "type": "person"},
            },
            {
                "path": "edges.items",
                "contains_match": {
                    "source_node_name": "Carol Ng",
                    "name": "HIRED",
                    "target_node_name": "Dan Park",
                    "valid_at": {"date": "2025-01-27", "tolerance_days": 7},
                    "active": True,
                },
            },
        ],
    },
]
