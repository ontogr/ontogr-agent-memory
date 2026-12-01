"""Public-client cases for reported claims and their speaker chains."""

from ontogr_mem.models.edges import EdgeNodeRef  # noqa: F401
from ontogr_mem.models.ontology import EdgeType  # noqa: F401
from ontogr_mem.models.policy import SourceClass  # noqa: F401


_HEARSAY = "hearsay"


HEARSAY_CASES: list[dict[str, object]] = [
    {
        "id": "hearsay-HC1",
        "category": _HEARSAY,
        "title": (
            '"Bob said Alice works at Initech": one hop, and the HR record stays active'
        ),
        "expect": {
            "states": {"hr1": "active", "rep1": "recorded"},
            "reports": {
                "WORKS_AT": [
                    {"value": "Initech", "chain": ["bob-ruiz"], "depth": 1},
                ],
            },
        },
        "steps": [
            {
                "call": "graph.create",
                "args": {"graph_id": "hearsay-hc1"},
                "save": "graph",
            },
            {
                "call": "graph.set_ontology",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "entity_types": [],
                    "edge_types": [EdgeType(name="WORKS_AT", cardinality="single")],
                },
            },
            {
                "call": "graph.edge.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "source_node": EdgeNodeRef(name="Alice Smith"),
                    "target_node": EdgeNodeRef(name="Acme"),
                    "fact_name": "WORKS_AT",
                    "fact": "Alice Smith works at Acme",
                    "source_id": "hr:acme",
                    "source_class": SourceClass.PRIMARY,
                },
                "save": "hr",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Bob Ruiz said Alice Smith works at Initech.",
                    "type": "message",
                    "speaker": "Bob Ruiz",
                    "source_id": "chat:bob-ruiz",
                    "reference_time": {"datetime": "2024-01-01T00:00:00+00:00"},
                },
                "save": "report",
            },
            {
                "call": "graph.claim.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "claims",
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
            {
                "path": "claims.items",
                "contains_match": {
                    "modality": "reported",
                    "predicate": "WORKS_AT",
                    "fact": {"contains": "Initech"},
                    "via": {"names": ["Bob Ruiz"]},
                },
            },
        ],
    },
    {
        "id": "hearsay-HC2",
        "category": _HEARSAY,
        "title": (
            '"Carol said Bob said Alice moved to Austin": two hops, '
            "original speaker first"
        ),
        "expect": {
            "states": {"rep1": "recorded"},
            "reports": {
                "LIVES_IN": [
                    {
                        "value": "Austin",
                        "chain": ["carol-ng", "bob-ruiz"],
                        "depth": 2,
                    },
                ],
            },
        },
        "steps": [
            {
                "call": "graph.create",
                "args": {"graph_id": "hearsay-hc2"},
                "save": "graph",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Carol Ng said Bob Ruiz said Alice Smith lives in Austin.",
                    "type": "message",
                    "speaker": "Carol Ng",
                    "source_id": "chat:carol-ng",
                    "reference_time": {"datetime": "2025-03-01T00:00:00+00:00"},
                },
                "save": "report",
            },
            {
                "call": "graph.claim.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "claims",
            },
            {
                "call": "graph.edge.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "edges",
            },
        ],
        "checks": [
            {
                "path": "claims.items",
                "contains_match": {
                    "modality": "reported",
                    "predicate": "LIVES_IN",
                    "fact": {"contains": "Austin"},
                    "via": {"names": ["Carol Ng", "Bob Ruiz"]},
                },
            },
            {
                "path": "edges.items",
                "absent_match": {"name": "LIVES_IN"},
            },
        ],
    },
    {
        "id": "hearsay-HC3",
        "category": _HEARSAY,
        "title": "Reports for one predicate do not include reports for another",
        "expect": {
            "states": {"rep-work": "recorded", "rep-live": "recorded"},
            "reports": {
                "WORKS_AT": [
                    {"value": "Initech", "chain": ["bob-ruiz"], "depth": 1},
                ],
                "LIVES_IN": [
                    {"value": "Lisbon", "chain": ["bob-ruiz"], "depth": 1},
                ],
            },
        },
        "steps": [
            {
                "call": "graph.create",
                "args": {"graph_id": "hearsay-hc3"},
                "save": "graph",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Bob Ruiz said Alice Smith works at Initech.",
                    "type": "message",
                    "speaker": "Bob Ruiz",
                    "source_id": "chat:bob-ruiz",
                    "reference_time": {"datetime": "2024-01-01T00:00:00+00:00"},
                },
                "save": "work_report",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Bob Ruiz said Alice Smith lives in Lisbon.",
                    "type": "message",
                    "speaker": "Bob Ruiz",
                    "source_id": "chat:bob-ruiz",
                    "reference_time": {"datetime": "2024-01-01T00:00:00+00:00"},
                },
                "save": "live_report",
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
                    "modality": "reported",
                    "predicate": "WORKS_AT",
                    "fact": {"contains": "Initech"},
                    "via": {"names": ["Bob Ruiz"]},
                },
            },
            {
                "path": "claims.items",
                "contains_match": {
                    "modality": "reported",
                    "predicate": "LIVES_IN",
                    "fact": {"contains": "Lisbon"},
                    "via": {"names": ["Bob Ruiz"]},
                },
            },
        ],
    },
    {
        "id": "hearsay-HC4",
        "category": _HEARSAY,
        "excluded_reason": (
            "The case calls a direct write and checks its ValueError. The public "
            "client has no claim-write method, and extraction drops a reported "
            "claim with no speaker chain."
        ),
    },
    {
        "id": "hearsay-HC5",
        "category": _HEARSAY,
        "excluded_reason": (
            "The case calls a direct write and checks its ValueError. The public "
            "client has no claim-write method, and extraction emits no chain for "
            "an asserted claim."
        ),
    },
    {
        "id": "hearsay-HV1",
        "category": _HEARSAY,
        "excluded_reason": (
            "The public client cannot call the extraction validator directly."
        ),
    },
    {
        "id": "hearsay-HV2",
        "category": _HEARSAY,
        "excluded_reason": (
            "The public client cannot call the extraction validator directly."
        ),
    },
    {
        "id": "hearsay-HV3",
        "category": _HEARSAY,
        "excluded_reason": (
            "The public client cannot call the extraction validator directly."
        ),
    },
    {
        "id": "hearsay-HV4",
        "category": _HEARSAY,
        "excluded_reason": (
            "The public client cannot call the extraction validator directly."
        ),
    },
]
