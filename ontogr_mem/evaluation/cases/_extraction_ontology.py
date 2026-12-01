"""Gold cases for extraction ontology."""

from datetime import date

from ontogr_mem.evaluation.cases._extraction_setup import (
    _GRAPH,
)
from ontogr_mem.models.ontology import EdgeType
from ontogr_mem.models.policy import SourceClass


ONTOLOGY_DATA: list[dict[str, object]] = [
    {
        "id": "extraction-O1",
        "category": "extraction",
        "title": (
            "A fact about the past, ingested later, does not close the current fact"
        ),
        "known_gap": True,
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "LIVES_IN",
                    "object_entity": "Paris",
                    "valid_at": date.fromisoformat("2025-06-01"),
                    "active": True,
                },
                {
                    "subject": "Alice Smith",
                    "predicate": "LIVES_IN",
                    "object_entity": "Berlin",
                    "valid_at": None,
                    "invalid_at": date.fromisoformat("2024-03-01"),
                    "active": False,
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
                    "edge_types": [EdgeType(name="LIVES_IN", cardinality="single")],
                },
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith moved to Paris in June 2025.",
                    "type": "message",
                    "reference_time": {"datetime": "2025-06-05T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith lived in Berlin until March 2024.",
                    "type": "message",
                    "reference_time": {"datetime": "2026-01-01T00:00:00+00:00"},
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
                    "name": "LIVES_IN",
                    "target_node_name": "Paris",
                    "valid_at": date.fromisoformat("2025-06-01"),
                    "active": True,
                },
            },
            {
                "path": "edges.items",
                "absent_match": {
                    "source_node_name": "Alice Smith",
                    "name": "LIVES_IN",
                    "target_node_name": "Berlin",
                    "active": True,
                },
            },
            {
                "path": "claims.items",
                "contains_match": {
                    "kind": "end",
                    "valid_at": date.fromisoformat("2024-03-01"),
                    "fact": {"contains": "Berlin"},
                },
            },
        ],
    },
    {
        "id": "extraction-O2",
        "category": "extraction",
        "title": "A middle fact arriving last corrects the end date of an earlier fact",
        "known_gap": True,
        "expect": {
            "facts": [
                {
                    "subject": "Bob Ruiz",
                    "predicate": "WORKS_AT",
                    "object_entity": "Initech",
                    "valid_at": date.fromisoformat("2024-01-01"),
                    "invalid_at": date.fromisoformat("2024-06-01"),
                    "active": False,
                },
                {
                    "subject": "Bob Ruiz",
                    "predicate": "WORKS_AT",
                    "object_entity": "Globex",
                    "valid_at": date.fromisoformat("2024-06-01"),
                    "invalid_at": date.fromisoformat("2025-03-01"),
                    "active": False,
                },
                {
                    "subject": "Bob Ruiz",
                    "predicate": "WORKS_AT",
                    "object_entity": "Acme",
                    "valid_at": date.fromisoformat("2025-03-01"),
                    "active": True,
                },
            ],
            "actions": {1: ["inserted"], 2: ["closed"], 3: ["backdated"]},
            "queries": [
                {
                    "as_of": date.fromisoformat("2024-07-01"),
                    "subject": "Bob Ruiz",
                    "predicate": "WORKS_AT",
                    "answer": "Globex",
                },
                {
                    "as_of": date.fromisoformat("2024-03-01"),
                    "subject": "Bob Ruiz",
                    "predicate": "WORKS_AT",
                    "answer": "Initech",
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
                    "edge_types": [EdgeType(name="WORKS_AT", cardinality="single")],
                },
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Bob Ruiz has worked at Initech since January 2024.",
                    "type": "message",
                    "reference_time": {"datetime": "2024-01-02T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Bob Ruiz has worked at Acme since March 2025.",
                    "type": "message",
                    "reference_time": {"datetime": "2025-03-02T00:00:00+00:00"},
                },
                "save": "episode2",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": (
                        "Bob Ruiz worked at Globex from June 2024 until March 2025."
                    ),
                    "type": "message",
                    "reference_time": {"datetime": "2026-01-10T00:00:00+00:00"},
                },
                "save": "episode3",
            },
            {
                "call": "graph.edge.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "edges",
            },
            {
                "call": "graph.edge.list",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "as_of": {"datetime": "2024-03-01T00:00:00+00:00"},
                },
                "save": "edges_asof_2024_03",
            },
            {
                "call": "graph.edge.list",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "as_of": {"datetime": "2024-07-01T00:00:00+00:00"},
                },
                "save": "edges_asof_2024_07",
            },
        ],
        "checks": [
            {
                "path": "edges.items",
                "contains_match": {
                    "source_node_name": "Bob Ruiz",
                    "name": "WORKS_AT",
                    "target_node_name": "Acme",
                    "valid_at": date.fromisoformat("2025-03-01"),
                    "active": True,
                },
            },
            {
                "path": "edges.items",
                "absent_match": {
                    "source_node_name": "Bob Ruiz",
                    "name": "WORKS_AT",
                    "target_node_name": "Initech",
                    "active": True,
                },
            },
            {
                "path": "edges.items",
                "absent_match": {
                    "source_node_name": "Bob Ruiz",
                    "name": "WORKS_AT",
                    "target_node_name": "Globex",
                    "active": True,
                },
            },
            {
                "path": "edges_asof_2024_03.items",
                "contains_match": {
                    "source_node_name": "Bob Ruiz",
                    "name": "WORKS_AT",
                    "target_node_name": "Initech",
                },
            },
            {
                "path": "edges_asof_2024_07.items",
                "contains_match": {
                    "source_node_name": "Bob Ruiz",
                    "name": "WORKS_AT",
                    "target_node_name": "Globex",
                },
            },
        ],
    },
    {
        "id": "extraction-O4a",
        "category": "extraction",
        "title": "On a tie in valid time, the higher-confidence fact wins",
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Initech",
                    "active": True,
                },
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Acme",
                    "active": False,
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
                    "data": "Alice Smith works at Acme since 2023.",
                    "type": "message",
                    "speaker": "Alice Smith",
                    "source_class": SourceClass.SECONDARY,
                    "reference_time": {"datetime": "2023-01-05T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith works at Initech since 2023.",
                    "type": "message",
                    "speaker": "Alice Smith",
                    "source_class": SourceClass.PRIMARY,
                    "reference_time": {"datetime": "2023-01-06T00:00:00+00:00"},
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
        ],
    },
    {
        "id": "extraction-O4b",
        "expected_failure": (
            "The client has no confidence ranking, and "
            "the later observation keeps the lower-priority value."
        ),
        "category": "extraction",
        "title": "On a tie in valid time, a lower-confidence later fact loses",
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Initech",
                    "active": True,
                },
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Acme",
                    "active": False,
                    "invalidated_by": "Initech",
                },
            ],
            "actions": {1: ["inserted"], 2: ["lost_tie"]},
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
                    "data": "Alice Smith works at Initech since 2023.",
                    "type": "message",
                    "speaker": "Alice Smith",
                    "source_class": SourceClass.PRIMARY,
                    "reference_time": {"datetime": "2023-01-05T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith works at Acme since 2023.",
                    "type": "message",
                    "speaker": "Alice Smith",
                    "source_class": SourceClass.SECONDARY,
                    "reference_time": {"datetime": "2023-01-06T00:00:00+00:00"},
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
                    "episode_uuid": "$episode1.episode.uuid",
                    "fact": {"contains": "Initech"},
                },
            },
        ],
    },
    {
        "id": "extraction-O5",
        "category": "extraction",
        "title": "A paraphrase of a current fact is a duplicate, not a new fact",
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object_entity": "Acme",
                    "active": True,
                    "count": 1,
                },
            ],
            "provenance": [{"fact": "Alice Smith WORKS_AT Acme", "episodes": [1, 2]}],
            "actions": {1: ["inserted"], 2: ["duplicate"]},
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
                    "reference_time": {"datetime": "2025-08-01T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith is at Acme these days.",
                    "type": "message",
                    "reference_time": {"datetime": "2025-08-20T00:00:00+00:00"},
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
                "match_count": {
                    "fields": {
                        "source_node_name": "Alice Smith",
                        "name": "WORKS_AT",
                        "target_node_name": "Acme",
                    },
                    "count": 1,
                },
            },
            {
                "path": "edges.items",
                "contains_match": {
                    "source_node_name": "Alice Smith",
                    "name": "WORKS_AT",
                    "target_node_name": "Acme",
                    "episode_uuids": {"contains": "$episode1.episode.uuid"},
                },
            },
            {
                "path": "edges.items",
                "contains_match": {
                    "source_node_name": "Alice Smith",
                    "name": "WORKS_AT",
                    "target_node_name": "Acme",
                    "episode_uuids": {"contains": "$episode2.episode.uuid"},
                },
            },
        ],
    },
    {
        "id": "extraction-O6",
        "category": "extraction",
        "title": "Same start and same confidence for different values is flagged",
        "expect": {
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "LIVES_IN",
                    "object_entity": "Berlin",
                    "active": True,
                    "review": True,
                },
                {
                    "subject": "Alice Smith",
                    "predicate": "LIVES_IN",
                    "object_entity": "Paris",
                    "active": True,
                    "review": True,
                },
            ],
            "actions": {1: ["inserted"], 2: ["flagged"]},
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
                    "reference_time": {"datetime": "2024-01-01T00:00:00+00:00"},
                },
                "save": "episode1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Alice Smith lives in Paris.",
                    "type": "message",
                    "reference_time": {"datetime": "2024-01-01T00:00:00+00:00"},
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
                    "active": True,
                    "disputed": True,
                },
            },
            {
                "path": "edges.items",
                "contains_match": {
                    "source_node_name": "Alice Smith",
                    "name": "LIVES_IN",
                    "target_node_name": "Paris",
                    "active": True,
                    "disputed": True,
                },
            },
        ],
    },
]
