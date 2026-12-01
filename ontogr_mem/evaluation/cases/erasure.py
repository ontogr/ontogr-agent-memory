"""Public-client cases for planned erasure of one person's records."""

from ontogr_mem.models.edges import EdgeNodeRef  # noqa: F401
from ontogr_mem.models.nodes import NodeInput  # noqa: F401


_ERASURE = "erasure"


ERASURE_CASES: list[dict[str, object]] = [
    {
        "id": "erasure-ERA-01",
        "category": _ERASURE,
        "title": (
            "An author who was also relayed: her own messages go, her reported "
            "fact about Tom stays, and a mention by Tom loses her name"
        ),
        "expect": {
            "entities": ["e2", "e3"],
            "episodes": ["p2"],
            "facts": {
                "f1": {"exists": False},
                "f2": {
                    "exists": True,
                    "asserted_by": "TOKEN",
                    "chain_len": 1,
                    "source_id": "chat:TOKEN",
                    "text_has": "TOKEN told us Tom Okafor lives in Berlin",
                    "text_lacks": "Priya",
                },
                "f3": {
                    "exists": True,
                    "text_has": "Tom Okafor works at Acme",
                    "text_lacks": "Priya",
                },
            },
            "absent": ["priya", "sharma", "priya@acme.com"],
            "audit_verifies": True,
        },
        "steps": [
            {
                "call": "graph.create",
                "args": {"graph_id": "erasure-era01"},
                "save": "graph",
            },
            {
                "call": "graph.node.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "nodes": [
                        NodeInput(
                            name="Priya Sharma",
                            attributes={
                                "alias": "Priya",
                                "email": "priya@acme.com",
                            },
                        ),
                        NodeInput(name="Tom Okafor"),
                        NodeInput(name="Acme"),
                    ],
                },
                "save": "created",
            },
            {
                "call": "graph.edge.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "source_node": EdgeNodeRef(name="Priya Sharma"),
                    "target_node": EdgeNodeRef(name="Acme"),
                    "fact_name": "WORKS_AT",
                    "fact": "Priya Sharma works at Acme",
                    "source_id": "chat:priya",
                    "source_class": "primary",
                },
                "save": "f1",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": "Priya Sharma told us Tom Okafor lives in Berlin.",
                    "type": "message",
                    "speaker": "Priya Sharma",
                    "source_id": "chat:priya",
                    "reference_time": {"datetime": "2024-01-01T00:00:00+00:00"},
                },
                "save": "f2",
            },
            {
                "call": "graph.edge.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "source_node": EdgeNodeRef(name="Tom Okafor"),
                    "target_node": EdgeNodeRef(name="Acme"),
                    "fact_name": "WORKS_AT",
                    "fact": "Tom Okafor works at Acme (Priya Sharma mentioned it)",
                    "source_id": "chat:tom",
                    "source_class": "primary",
                },
                "save": "f3",
            },
            {
                "call": "privacy.plan_erasure",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "node_uuid": "$created.result.node_uuids.0",
                },
                "save": "plan",
            },
            {
                "call": "privacy.erase",
                "args": {"plan_token": "$plan.plan_token", "actor": "operator"},
                "save": "erased",
            },
            {
                "call": "graph.node.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "nodes_after",
            },
            {
                "call": "graph.episode.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "episodes_after",
            },
            {
                "call": "graph.edge.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "edges_after",
            },
            {
                "call": "graph.claim.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "claims_after",
            },
        ],
        "checks": [
            {
                "path": "nodes_after.items",
                "contains_match": {"name": "Tom Okafor"},
            },
            {
                "path": "nodes_after.items",
                "contains_match": {"name": "Acme"},
            },
            {
                "path": "nodes_after.items",
                "absent_match": {"name": {"icontains": "priya"}},
            },
            {
                "path": "episodes_after.items",
                "contains_match": {"content": {"contains": "Tom Okafor works at Acme"}},
            },
            {
                "path": "episodes_after.items",
                "absent_match": {"content": {"icontains": "priya"}},
            },
            {
                "path": "edges_after.items",
                "absent_match": {"fact": {"icontains": "priya"}},
            },
            {
                "path": "edges_after.items",
                "contains_match": {"fact": {"contains": "Tom Okafor works at Acme"}},
            },
            {
                "path": "claims_after.items",
                "contains_match": {
                    "modality": "reported",
                    "fact": {"contains": "Tom Okafor lives in Berlin"},
                    "via": {"length": 1},
                },
            },
            {
                "path": "claims_after.items",
                "absent_match": {"fact": {"icontains": "priya"}},
            },
        ],
    },
    {
        "id": "erasure-ERA-03",
        "category": _ERASURE,
        "title": (
            "A hearsay link: Priya is the middle step of the chain a fact about "
            "Alice came by, so her step is removed and the other speakers stay"
        ),
        "expect": {
            "entities": ["e2", "e3", "e4"],
            "episodes": ["p1"],
            "facts": {
                "f1": {
                    "exists": True,
                    "asserted_by": "unchanged",
                    "chain": ["e4", "TOKEN", "e3"],
                    "chain_len": 3,
                    "text_has": "Alice Moreau lives in Lisbon",
                    "text_lacks": "Priya",
                },
            },
            "absent": ["priya", "sharma"],
            "audit_verifies": True,
        },
        "steps": [
            {
                "call": "graph.create",
                "args": {"graph_id": "erasure-era03"},
                "save": "graph",
            },
            {
                "call": "graph.node.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "nodes": [
                        NodeInput(name="Priya Sharma", attributes={"alias": "Priya"}),
                        NodeInput(name="Alice Moreau"),
                        NodeInput(name="Bob Lindqvist"),
                        NodeInput(name="Carol Vance"),
                    ],
                },
                "save": "created",
            },
            {
                "call": "graph.episode.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": (
                        "Carol Vance said Priya Sharma said Bob Lindqvist told her "
                        "that Alice Moreau lives in Lisbon now."
                    ),
                    "type": "message",
                    "speaker": "Bob Lindqvist",
                    "source_id": "chat:bob",
                    "reference_time": {"datetime": "2025-03-01T00:00:00+00:00"},
                },
                "save": "report",
            },
            {
                "call": "privacy.plan_erasure",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "node_uuid": "$created.result.node_uuids.0",
                },
                "save": "plan",
            },
            {
                "call": "privacy.erase",
                "args": {"plan_token": "$plan.plan_token", "actor": "operator"},
                "save": "erased",
            },
            {
                "call": "graph.node.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "nodes_after",
            },
            {
                "call": "graph.episode.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "episodes_after",
            },
            {
                "call": "graph.edge.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "edges_after",
            },
            {
                "call": "graph.claim.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "claims_after",
            },
        ],
        "checks": [
            {
                "path": "nodes_after.items",
                "contains_match": {"name": "Alice Moreau"},
            },
            {
                "path": "nodes_after.items",
                "contains_match": {"name": "Bob Lindqvist"},
            },
            {
                "path": "nodes_after.items",
                "contains_match": {"name": "Carol Vance"},
            },
            {
                "path": "nodes_after.items",
                "absent_match": {"name": {"icontains": "priya"}},
            },
            {
                "path": "episodes_after.items",
                "contains_match": {
                    "content": {"contains": "Alice Moreau lives in Lisbon"}
                },
            },
            {
                "path": "claims_after.items",
                "contains_match": {
                    "modality": "reported",
                    "fact": {"contains": "Alice Moreau lives in Lisbon"},
                    "via": {"length": 3},
                },
            },
            {
                "path": "claims_after.items",
                "contains_match": {
                    "via": {"names_contain": "Bob Lindqvist"},
                },
            },
            {
                "path": "claims_after.items",
                "absent_match": {"fact": {"icontains": "priya"}},
            },
        ],
    },
    {
        "id": "erasure-ERA-09",
        "category": _ERASURE,
        "title": (
            "A stale plan is refused: a fact written after the plan changed the "
            "store, so nothing is erased"
        ),
        "expect": {
            "entities": ["e1", "e2", "e3"],
            "episodes": ["p1", "p2"],
            "facts": {"f1": {"exists": True}},
            "audit_verifies": True,
        },
        "steps": [
            {
                "call": "graph.create",
                "args": {"graph_id": "erasure-era09"},
                "save": "graph",
            },
            {
                "call": "graph.node.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "nodes": [NodeInput(name="Priya Sharma"), NodeInput(name="Acme")],
                },
                "save": "created",
            },
            {
                "call": "graph.edge.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "source_node": EdgeNodeRef(name="Priya Sharma"),
                    "target_node": EdgeNodeRef(name="Acme"),
                    "fact_name": "WORKS_AT",
                    "fact": "Priya Sharma works at Acme",
                    "source_id": "chat:priya",
                    "source_class": "primary",
                },
                "save": "f1",
            },
            {
                "call": "privacy.plan_erasure",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "node_uuid": "$created.result.node_uuids.0",
                },
                "save": "plan",
            },
            {
                "call": "graph.node.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "nodes": [NodeInput(name="Later Node")],
                },
                "save": "later",
            },
            {
                "call": "privacy.erase",
                "args": {"plan_token": "$plan.plan_token", "actor": "operator"},
                "capture_error": "stale_error",
            },
            {
                "call": "graph.node.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "nodes_after",
            },
            {
                "call": "graph.edge.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "edges_after",
            },
        ],
        "checks": [
            {"path": "stale_error", "equals": "StaleVersionError"},
            {
                "path": "nodes_after.items",
                "contains_match": {"name": "Priya Sharma"},
            },
            {
                "path": "edges_after.items",
                "contains_match": {"fact": {"contains": "Priya Sharma works at Acme"}},
            },
        ],
    },
    {
        "id": "erasure-ERA-02",
        "category": _ERASURE,
        "excluded_reason": (
            "The case checks deleted origin and near-duplicate row counts, which "
            "the public client does not report."
        ),
    },
    {
        "id": "erasure-ERA-04",
        "category": _ERASURE,
        "excluded_reason": (
            "The case sets the authored_facts delete option, which the public "
            "erasure API does not accept."
        ),
    },
    {
        "id": "erasure-ERA-05",
        "category": _ERASURE,
        "excluded_reason": (
            "The case plans by a shared name and checks AmbiguousSubject. The "
            "public API plans by node identifier and cannot express that check."
        ),
    },
    {
        "id": "erasure-ERA-06",
        "category": _ERASURE,
        "excluded_reason": (
            "The case checks a second approver and a refusal. The public API "
            "takes one actor and cannot express two approvers."
        ),
    },
    {
        "id": "erasure-ERA-07",
        "category": _ERASURE,
        "excluded_reason": (
            "The case checks an approver's admin grant. The public API has no "
            "principals or grants."
        ),
    },
    {
        "id": "erasure-ERA-08",
        "category": _ERASURE,
        "excluded_reason": (
            "The case sets single_operator and checks an audit detail. The public "
            "API has neither option nor an audit read."
        ),
    },
    {
        "id": "erasure-ERA-10",
        "category": _ERASURE,
        "excluded_reason": (
            "The case checks retained principals in grants, policies and audit "
            "actors, which the public API does not expose."
        ),
    },
    {
        "id": "erasure-ERA-11",
        "category": _ERASURE,
        "excluded_reason": (
            "The case checks pseudonymized principals and a changed audit head, "
            "which the public API does not expose."
        ),
    },
]
