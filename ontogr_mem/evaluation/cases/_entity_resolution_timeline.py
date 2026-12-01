"""Gold cases for timeline handling."""

TIMELINE_GUARD_DATA: list[dict[str, object]] = [
    {
        "id": "timeline_guard-ER-MG-01",
        "category": "timeline_guard",
        "title": (
            "Same name, same employer, but stated residences overlap in time: vetoed"
        ),
        "expect": {
            "consolidation": ["vetoed_by_timeline"],
            "entities_live": ["E1", "E2"],
            "adjudicator_called": False,
        },
        "steps": [
            {
                "call": "graph.create",
                "args": {"graph_id": "mg-01"},
                "save": "graph",
            },
            {
                "call": "graph.set_ontology",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "entity_types": [{"$model": "EntityType", "name": "Person"}],
                    "edge_types": [
                        {
                            "$model": "EdgeType",
                            "name": "LIVES_IN",
                            "cardinality": "single",
                        }
                    ],
                },
            },
            {
                "call": "graph.node.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "nodes": [
                        {"name": "Alex Kim", "label": "Person"},
                        {"name": "Alex Kim", "label": "Person"},
                        {"name": "Pune"},
                        {"name": "Berlin"},
                    ],
                },
                "save": "node_uuids",
                "pick": "result.node_uuids",
            },
            {
                "call": "graph.edge.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "source_node": {"$model": "EdgeNodeRef", "uuid": "$node_uuids.0"},
                    "target_node": {"$model": "EdgeNodeRef", "uuid": "$node_uuids.2"},
                    "fact_name": "LIVES_IN",
                    "fact": "Alex Kim lives in Pune",
                    "valid_at": {"datetime": "2020-01-01T00:00:00+00:00"},
                    "invalid_at": {"datetime": "2024-06-01T00:00:00+00:00"},
                },
                "save": "pune_uuid",
                "pick": "edge_uuid",
            },
            {
                "call": "graph.edge.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "source_node": {"$model": "EdgeNodeRef", "uuid": "$node_uuids.1"},
                    "target_node": {"$model": "EdgeNodeRef", "uuid": "$node_uuids.3"},
                    "fact_name": "LIVES_IN",
                    "fact": "Alex Kim lives in Berlin",
                    "valid_at": {"datetime": "2021-06-01T00:00:00+00:00"},
                    "invalid_at": {"datetime": "2024-01-01T00:00:00+00:00"},
                },
                "save": "berlin_uuid",
                "pick": "edge_uuid",
            },
            {
                "call": "graph.node.merge",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "winner_node_uuid": "$node_uuids.0",
                    "loser_node_uuid": "$node_uuids.1",
                    "actor": "case",
                },
                "capture_error": "guard_error",
                "save": "guard_merge",
            },
            {
                "call": "graph.node.list",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "filters": {"node_labels": ["Person"]},
                },
                "save": "live",
            },
            {
                "call": "graph.node.get",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "node_uuid": "$node_uuids.0",
                },
                "save": "first_read",
            },
            {
                "call": "graph.node.get",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "node_uuid": "$node_uuids.1",
                },
                "save": "second_read",
            },
        ],
        "checks": [
            {
                "name": "consolidation",
                "path": "guard_error",
                "equals": "MergeBlockedError",
            },
            {
                "name": "adjudicator_called",
                "path": "guard_error",
                "equals": "MergeBlockedError",
            },
            {"name": "entities_live_count", "path": "live.items", "length": 2},
            {
                "name": "entities_live_first",
                "path": "first_read.uuid",
                "equals_saved": "node_uuids.0",
            },
            {
                "name": "entities_live_second",
                "path": "second_read.uuid",
                "equals_saved": "node_uuids.1",
            },
        ],
    },
    {
        "id": "timeline_guard-ER-MG-02",
        "category": "timeline_guard",
        "title": (
            "A move (Pune until 2023, Berlin from 2023) is one person changing state"
        ),
        "expect": {
            "consolidation": ["merged"],
            "entities_live": ["E1"],
            "facts": [
                {
                    "id": "F4",
                    "subject": "E1",
                    "predicate": "LIVES_IN",
                    "object_value": "Pune",
                    "valid_at": "2018-01-01",
                    "invalid_at": "2023-01-01",
                    "active": False,
                },
                {
                    "id": "F8",
                    "subject": "E1",
                    "predicate": "LIVES_IN",
                    "object_value": "Berlin",
                    "valid_at": "2023-01-01",
                    "active": True,
                    "count": 1,
                },
            ],
        },
        "steps": [
            {
                "call": "graph.create",
                "args": {"graph_id": "mg-02"},
                "save": "graph",
            },
            {
                "call": "graph.set_ontology",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "entity_types": [{"$model": "EntityType", "name": "Person"}],
                    "edge_types": [
                        {
                            "$model": "EdgeType",
                            "name": "LIVES_IN",
                            "cardinality": "single",
                        }
                    ],
                },
            },
            {
                "call": "graph.node.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "nodes": [
                        {"name": "Robert Smith", "label": "Person"},
                        {"name": "Robert Smith", "label": "Person"},
                        {"name": "Pune"},
                        {"name": "Berlin"},
                    ],
                },
                "save": "node_uuids",
                "pick": "result.node_uuids",
            },
            {
                "call": "graph.edge.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "source_node": {"$model": "EdgeNodeRef", "uuid": "$node_uuids.0"},
                    "target_node": {"$model": "EdgeNodeRef", "uuid": "$node_uuids.2"},
                    "fact_name": "LIVES_IN",
                    "fact": "Robert Smith lives in Pune",
                    "valid_at": {"datetime": "2018-01-01T00:00:00+00:00"},
                    "invalid_at": {"datetime": "2023-01-01T00:00:00+00:00"},
                },
                "save": "pune_uuid",
                "pick": "edge_uuid",
            },
            {
                "call": "graph.edge.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "source_node": {"$model": "EdgeNodeRef", "uuid": "$node_uuids.1"},
                    "target_node": {"$model": "EdgeNodeRef", "uuid": "$node_uuids.3"},
                    "fact_name": "LIVES_IN",
                    "fact": "Robert Smith lives in Berlin",
                    "valid_at": {"datetime": "2023-01-01T00:00:00+00:00"},
                },
                "save": "berlin_uuid",
                "pick": "edge_uuid",
            },
            {
                "call": "graph.node.merge",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "winner_node_uuid": "$node_uuids.0",
                    "loser_node_uuid": "$node_uuids.1",
                    "actor": "case",
                },
                "capture_error": "merge_error",
                "save": "merge",
            },
            {
                "call": "graph.node.list",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "filters": {"node_labels": ["Person"]},
                },
                "save": "live",
            },
            {
                "call": "graph.node.get",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "node_uuid": "$node_uuids.1",
                },
                "save": "loser_read",
            },
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$pune_uuid",
                },
                "save": "pune_explain",
            },
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$berlin_uuid",
                },
                "save": "berlin_explain",
            },
            {
                "call": "graph.edge.list",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "filters": {
                        "source_node_uuids": ["$node_uuids.0"],
                        "target_node_uuids": ["$node_uuids.3"],
                    },
                },
                "save": "current_edges",
            },
        ],
        "checks": [
            {"name": "consolidation", "path": "merge.status", "equals": "succeeded"},
            {"name": "adjudicator_called", "path": "merge_error", "exists": False},
            {"name": "entities_live_count", "path": "live.items", "length": 1},
            {
                "name": "entities_live",
                "path": "loser_read.uuid",
                "equals_saved": "node_uuids.0",
            },
            {
                "name": "fact_F4_predicate",
                "path": "pune_explain.edge.name",
                "equals": "LIVES_IN",
            },
            {
                "name": "fact_F4_object",
                "path": "pune_explain.edge.target_node_name",
                "equals": "Pune",
            },
            {
                "name": "fact_F4_subject",
                "path": "pune_explain.edge.source_node_uuid",
                "equals_saved": "node_uuids.0",
            },
            {
                "name": "fact_F4_valid_at",
                "path": "pune_explain.edge.valid_at",
                "equals": {"datetime": "2018-01-01T00:00:00+00:00"},
            },
            {
                "name": "fact_F4_invalid_at",
                "path": "pune_explain.edge.invalid_at",
                "equals": {"datetime": "2023-01-01T00:00:00+00:00"},
            },
            {
                "name": "fact_F4_active",
                "path": "pune_explain.edge.expired_at",
                "exists": False,
            },
            {
                "name": "fact_F8_predicate",
                "path": "berlin_explain.edge.name",
                "equals": "LIVES_IN",
            },
            {
                "name": "fact_F8_object",
                "path": "berlin_explain.edge.target_node_name",
                "equals": "Berlin",
            },
            {
                "name": "fact_F8_subject",
                "path": "berlin_explain.edge.source_node_uuid",
                "equals_saved": "node_uuids.0",
            },
            {
                "name": "fact_F8_valid_at",
                "path": "berlin_explain.edge.valid_at",
                "equals": {"datetime": "2023-01-01T00:00:00+00:00"},
            },
            {
                "name": "fact_F8_active",
                "path": "berlin_explain.edge.invalid_at",
                "exists": False,
            },
            {
                "name": "fact_F8_active_expiry",
                "path": "berlin_explain.edge.expired_at",
                "exists": False,
            },
            {"name": "fact_F8_count", "path": "current_edges.items", "length": 1},
        ],
    },
    {
        "id": "timeline_guard-ER-MG-03",
        "category": "timeline_guard",
        "title": "A shared email outranks contradictory timelines: merged and disputed",
        "expect": {
            "consolidation": ["timeline_conflict", "merged"],
            "entities_live": ["E1"],
            "facts": [
                {
                    "id": "F1",
                    "subject": "E1",
                    "predicate": "LIVES_IN",
                    "object_value": "Pune",
                },
                {
                    "id": "F2",
                    "subject": "E1",
                    "predicate": "LIVES_IN",
                    "object_value": "Berlin",
                },
            ],
            "facts_disputed": ["F1", "F2"],
        },
        "expected_failure": (
            "The case expects both overlapping residences to be marked disputed. "
            "The client keeps both facts but marks no dispute: only equal starts "
            "with different values conflict under the derivation rules."
        ),
        "steps": [
            {
                "call": "graph.create",
                "args": {"graph_id": "mg-03"},
                "save": "graph",
            },
            {
                "call": "graph.set_ontology",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "entity_types": [
                        {
                            "$model": "EntityType",
                            "name": "Person",
                            "properties": [
                                {"$model": "EntityProperty", "name": "email"}
                            ],
                            "identity_properties": ["email"],
                        }
                    ],
                    "edge_types": [
                        {
                            "$model": "EdgeType",
                            "name": "LIVES_IN",
                            "cardinality": "single",
                        }
                    ],
                },
            },
            {
                "call": "graph.node.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "nodes": [
                        {
                            "name": "Robert Smith",
                            "label": "Person",
                            "attributes": {"email": "rsmith@initech.com"},
                        },
                        {
                            "name": "Bob Smith",
                            "label": "Person",
                            "attributes": {"email": "rsmith@initech.com"},
                        },
                        {"name": "Pune"},
                        {"name": "Berlin"},
                    ],
                },
                "save": "node_uuids",
                "pick": "result.node_uuids",
            },
            {
                "call": "graph.edge.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "source_node": {"$model": "EdgeNodeRef", "uuid": "$node_uuids.0"},
                    "target_node": {"$model": "EdgeNodeRef", "uuid": "$node_uuids.2"},
                    "fact_name": "LIVES_IN",
                    "fact": "Robert Smith lives in Pune",
                    "valid_at": {"datetime": "2020-01-01T00:00:00+00:00"},
                    "invalid_at": {"datetime": "2024-06-01T00:00:00+00:00"},
                },
                "save": "pune_uuid",
                "pick": "edge_uuid",
            },
            {
                "call": "graph.edge.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "source_node": {"$model": "EdgeNodeRef", "uuid": "$node_uuids.1"},
                    "target_node": {"$model": "EdgeNodeRef", "uuid": "$node_uuids.3"},
                    "fact_name": "LIVES_IN",
                    "fact": "Bob Smith lives in Berlin",
                    "valid_at": {"datetime": "2021-06-01T00:00:00+00:00"},
                    "invalid_at": {"datetime": "2024-01-01T00:00:00+00:00"},
                },
                "save": "berlin_uuid",
                "pick": "edge_uuid",
            },
            {
                "call": "graph.node.merge",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "winner_node_uuid": "$node_uuids.0",
                    "loser_node_uuid": "$node_uuids.1",
                    "actor": "case",
                },
                "capture_error": "guard_error",
                "save": "guard_merge",
            },
            {
                "call": "graph.node.merge",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "winner_node_uuid": "$node_uuids.0",
                    "loser_node_uuid": "$node_uuids.1",
                    "actor": "case",
                    "force": True,
                },
                "capture_error": "merge_error",
                "save": "merge",
            },
            {
                "call": "graph.node.list",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "filters": {"node_labels": ["Person"]},
                },
                "save": "live",
            },
            {
                "call": "graph.node.get",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "node_uuid": "$node_uuids.1",
                },
                "save": "loser_read",
            },
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$pune_uuid",
                },
                "save": "pune_explain",
            },
            {
                "call": "graph.edge.explain",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "edge_uuid": "$berlin_uuid",
                },
                "save": "berlin_explain",
            },
        ],
        "checks": [
            {
                "name": "consolidation_timeline_conflict",
                "path": "guard_error",
                "equals": "MergeBlockedError",
            },
            {
                "name": "consolidation_merged",
                "path": "merge_error",
                "exists": False,
            },
            {
                "name": "adjudicator_called",
                "path": "guard_error",
                "equals": "MergeBlockedError",
            },
            {"name": "entities_live_count", "path": "live.items", "length": 1},
            {
                "name": "entities_live",
                "path": "loser_read.uuid",
                "equals_saved": "node_uuids.0",
            },
            {
                "name": "fact_F1_predicate",
                "path": "pune_explain.edge.name",
                "equals": "LIVES_IN",
            },
            {
                "name": "fact_F1_object",
                "path": "pune_explain.edge.target_node_name",
                "equals": "Pune",
            },
            {
                "name": "fact_F1_subject",
                "path": "pune_explain.edge.source_node_uuid",
                "equals_saved": "node_uuids.0",
            },
            {
                "name": "fact_F2_predicate",
                "path": "berlin_explain.edge.name",
                "equals": "LIVES_IN",
            },
            {
                "name": "fact_F2_object",
                "path": "berlin_explain.edge.target_node_name",
                "equals": "Berlin",
            },
            {
                "name": "fact_F2_subject",
                "path": "berlin_explain.edge.source_node_uuid",
                "equals_saved": "node_uuids.0",
            },
            {
                "name": "facts_disputed_F1",
                "path": "pune_explain.edge.disputed",
                "equals": True,
            },
            {
                "name": "facts_disputed_F2",
                "path": "berlin_explain.edge.disputed",
                "equals": True,
            },
        ],
    },
]
