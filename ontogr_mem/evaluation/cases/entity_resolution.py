"""Ported entity resolution and timeline guard cases.

Ported cases keep the source expectation under ``expect`` and express every
expectation as public-client checks. Cases whose expectations need a mention
resolver, the offline consolidation pass, audit rows, aliases, or an adjudicator
call are listed with an exclusion reason so they stay outside the scores.
"""

from ontogr_mem.evaluation.cases._entity_resolution_timeline import TIMELINE_GUARD_DATA


ENTITY_RESOLUTION_CASES: list[dict[str, object]] = [
    {
        "id": "entity_resolution-ER-M4",
        "category": "entity_resolution",
        "title": "A merge involving a merged-away entity resolves to its survivor",
        "expect": {"survivor": "E2", "entities_live": ["E2"], "error": None},
        "steps": [
            {
                "call": "graph.create",
                "args": {"graph_id": "er-m4"},
                "save": "graph",
            },
            {
                "call": "graph.node.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "nodes": [
                        {"name": "Alice Smith", "label": "Person"},
                        {"name": "Alice Smith", "label": "Person"},
                        {"name": "A. Smith", "label": "Person"},
                    ],
                },
                "save": "node_uuids",
                "pick": "result.node_uuids",
            },
            {
                "call": "graph.node.merge",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "winner_node_uuid": "$node_uuids.1",
                    "loser_node_uuid": "$node_uuids.0",
                    "actor": "case",
                },
                "save": "seed_merge",
            },
            {
                "call": "graph.node.merge",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "winner_node_uuid": "$node_uuids.0",
                    "loser_node_uuid": "$node_uuids.2",
                    "actor": "case",
                },
                "capture_error": "merge_error",
                "save": "merge",
            },
            {
                "call": "graph.node.get",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "node_uuid": "$node_uuids.0",
                },
                "save": "loser_read",
            },
            {
                "call": "graph.node.get",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "node_uuid": "$node_uuids.1",
                },
                "save": "survivor_read",
            },
            {
                "call": "graph.node.list",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "filters": {"node_labels": ["Person"]},
                },
                "save": "live",
            },
        ],
        "checks": [
            {
                "name": "survivor",
                "path": "loser_read.uuid",
                "equals_saved": "node_uuids.1",
            },
            {"name": "entities_live", "path": "live.items", "length": 1},
            {
                "name": "entities_live_survivor",
                "path": "survivor_read.uuid",
                "equals_saved": "node_uuids.1",
            },
            {"name": "error", "path": "merge_error", "exists": False},
        ],
    },
    {
        "id": "entity_resolution-N1",
        "category": "entity_resolution",
        "title": "Same name, conflicting attributes, no auto-link",
        "expect": {
            "resolutions": [{"mention": 1, "action": "created"}],
            "entities_total": 2,
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the mention resolver and its adjudicator call.",
    },
    {
        "id": "entity_resolution-N2",
        "category": "entity_resolution",
        "title": "Same name with different context, undecided, flagged",
        "expect": {
            "resolutions": [{"mention": 1, "action": "created_flagged"}],
            "entities_total": 2,
            "review_queue_contains": "Alice Smith",
            "adjudicator_called": True,
        },
        "excluded_reason": "Needs the mention resolver and the review queue.",
    },
    {
        "id": "entity_resolution-N3",
        "category": "entity_resolution",
        "title": "Type mismatch removes a candidate before scoring",
        "expect": {
            "resolutions": [{"mention": 1, "action": "created"}],
            "entities_total": 2,
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the mention resolver and its adjudicator call.",
    },
    {
        "id": "entity_resolution-N4",
        "category": "entity_resolution",
        "title": "A name that belonged to a merged entity resolves to the survivor",
        "expect": {
            "resolutions": [{"mention": 1, "action": "linked", "to": "E1"}],
            "entities_total": 1,
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the mention resolver and its adjudicator call.",
    },
    {
        "id": "entity_resolution-A1",
        "category": "entity_resolution",
        "title": "Honorific and punctuation differences normalize to the same name",
        "expect": {
            "resolutions": [{"mention": 1, "action": "linked", "to": "E1"}],
            "entities_total": 1,
            "aliases_of_E1_include": [],
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the mention resolver and alias reads.",
    },
    {
        "id": "entity_resolution-A2",
        "category": "entity_resolution",
        "title": "A recorded alias resolves a short form",
        "expect": {
            "resolutions": [{"mention": 1, "action": "linked", "to": "E1"}],
            "entities_total": 1,
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the mention resolver and its adjudicator call.",
    },
    {
        "id": "entity_resolution-A3",
        "category": "entity_resolution",
        "title": "An abbreviation declared in the same episode links to the full name",
        "expect": {
            "resolutions": [{"mention": 1, "action": "linked", "to": "E1"}],
            "entities_total": 1,
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the mention resolver and its adjudicator call.",
    },
    {
        "id": "entity_resolution-A4",
        "category": "entity_resolution",
        "title": (
            "A shared alias must not silently merge the two entities that carry it"
        ),
        "expect": {
            "resolutions": [{"mention": 1, "action": "created_flagged"}],
            "entities_total": 3,
            "forbid": "merge of E1 and E2",
            "adjudicator_called": True,
        },
        "excluded_reason": "Needs the mention resolver and its adjudicator call.",
    },
    {
        "id": "entity_resolution-A5",
        "category": "entity_resolution",
        "title": "An alias does not transfer to a name that only looks similar",
        "expect": {
            "resolutions": [{"mention": 1, "action": "created"}],
            "entities_total": 2,
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the mention resolver and its adjudicator call.",
    },
    {
        "id": "entity_resolution-V1",
        "category": "entity_resolution",
        "title": "A different email is a veto, even with the same name and context",
        "expect": {
            "resolutions": [{"mention": 1, "action": "created"}],
            "entities_total": 2,
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the mention resolver and its adjudicator call.",
    },
    {
        "id": "entity_resolution-V2",
        "category": "entity_resolution",
        "title": "A matching identifier links even when the name differs",
        "expect": {
            "resolutions": [{"mention": 1, "action": "linked", "to": "E1"}],
            "entities_total": 1,
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the mention resolver and its adjudicator call.",
    },
    {
        "id": "entity_resolution-V3",
        "category": "entity_resolution",
        "title": "A missing identifier on one side is not treated as a conflict",
        "expect": {
            "resolutions": [{"mention": 1, "action": "linked", "to": "E1"}],
            "entities_total": 1,
            "adjudicator_called": True,
        },
        "excluded_reason": "Needs the mention resolver and its adjudicator call.",
    },
    {
        "id": "entity_resolution-V4",
        "category": "entity_resolution",
        "title": "Identifiers that differ only in case and punctuation are equal",
        "expect": {
            "resolutions": [{"mention": 1, "action": "linked", "to": "E1"}],
            "entities_total": 1,
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the mention resolver and its adjudicator call.",
    },
    {
        "id": "entity_resolution-V5",
        "category": "entity_resolution",
        "title": "Two registered companies with the same name stay separate",
        "expect": {
            "resolutions": [{"mention": 1, "action": "created"}],
            "entities_total": 2,
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the mention resolver and its adjudicator call.",
    },
    {
        "id": "entity_resolution-M1",
        "category": "entity_resolution",
        "title": "After a merge, a single-valued predicate keeps only the latest value",
        "expect": {
            "survivor": "E1",
            "facts": [
                {
                    "id": "F2",
                    "subject": "E1",
                    "predicate": "LIVES_IN",
                    "object_value": "Paris",
                    "valid_at": "2025-06-01",
                    "active": True,
                },
                {
                    "id": "F1",
                    "subject": "E1",
                    "predicate": "LIVES_IN",
                    "object_value": "Berlin",
                    "valid_at": "2024-01-01",
                    "invalid_at": "2025-06-01",
                    "active": False,
                    "invalidated_by": "F2",
                },
            ],
            "audit_rows": [{"action": "merge", "target_id": "E2"}],
        },
        "excluded_reason": "Needs audit rows and fact-to-fact invalidation reads.",
    },
    {
        "id": "entity_resolution-M2",
        "category": "entity_resolution",
        "title": "Two identical facts that meet after a merge become one fact",
        "expect": {
            "survivor": "E1",
            "facts": [
                {
                    "subject": "E1",
                    "predicate": "LOCATED_IN",
                    "object_value": "Austin",
                    "active": True,
                    "count": 1,
                    "episodes": ["ep-1", "ep-2"],
                }
            ],
            "audit_rows": [{"action": "merge", "target_id": "E2"}],
        },
        "excluded_reason": "Needs audit rows and seeded fact provenance.",
    },
    {
        "id": "entity_resolution-M3",
        "category": "entity_resolution",
        "title": "Entities in different groups cannot be merged",
        "expect": {
            "error": "ValueError",
            "entities_total": 2,
            "audit_rows_added": 0,
        },
        "excluded_reason": "Needs group-scoped merges and audit row counts.",
    },
    {
        "id": "entity_resolution-M5",
        "category": "entity_resolution",
        "title": "Unmerge restores the entities and their original facts",
        "expect": {
            "entities_live": ["E1", "E2"],
            "facts": [
                {
                    "id": "F1",
                    "subject": "E1",
                    "predicate": "WORKS_AT",
                    "active": True,
                },
                {
                    "id": "F2",
                    "subject": "E2",
                    "predicate": "STUDIES_AT",
                    "active": True,
                },
            ],
            "audit_rows": [
                {"action": "merge", "target_id": "E2"},
                {"action": "unmerge", "target_id": "E2"},
            ],
        },
        "excluded_reason": "Needs audit rows and seeded fact identifiers.",
    },
    {
        "id": "entity_resolution-M6",
        "category": "entity_resolution",
        "title": "A merge records the before state and the survivor",
        "expect": {
            "audit_rows": [
                {
                    "action": "merge",
                    "target_type": "Entity",
                    "target_id": "E2",
                    "before": {"merged_into": None, "aliases": ["ACME Inc"]},
                    "after": {"merged_into": "E1"},
                }
            ],
            "survivor_aliases_include": ["ACME", "ACME Inc"],
        },
        "excluded_reason": "Needs audit snapshots and alias reads.",
    },
    {
        "id": "entity_resolution-CO1",
        "category": "entity_resolution",
        "title": "Two stated, overlapping, different residences veto the merge",
        "expect": {
            "consolidation": ["vetoed_by_timeline"],
            "entities_total": 2,
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the offline consolidation pass and its event log.",
    },
    {
        "id": "entity_resolution-CO2",
        "category": "entity_resolution",
        "title": "An open claim only affirms the value up to when it was last observed",
        "expect": {
            "consolidation": ["merged"],
            "entities_total": 1,
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the offline consolidation pass and its event log.",
    },
    {
        "id": "entity_resolution-CO3",
        "category": "entity_resolution",
        "title": (
            "Two open-ended, different residences force adjudication even at a "
            "high score"
        ),
        "expect": {
            "consolidation": ["adjudicated"],
            "entities_total": 2,
            "adjudicator_called": True,
        },
        "excluded_reason": "Needs the offline consolidation pass and its adjudicator.",
    },
    {
        "id": "entity_resolution-CO4",
        "category": "entity_resolution",
        "title": (
            "A matching email merges the entities despite a hard timeline conflict"
        ),
        "expect": {
            "consolidation": ["timeline_conflict", "merged"],
            "entities_total": 1,
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the offline consolidation pass and its event log.",
    },
    {
        "id": "entity_resolution-CO5",
        "category": "entity_resolution",
        "title": "Different emails keep two same-named people apart",
        "expect": {
            "consolidation": ["vetoed_by_identifier"],
            "entities_total": 2,
            "adjudicator_called": False,
        },
        "excluded_reason": "Needs the offline consolidation pass and its event log.",
    },
    {
        "id": "entity_resolution-CO6",
        "category": "entity_resolution",
        "title": "Undoing a consolidation merge restores both entities and their facts",
        "expect": {
            "consolidation": ["merged"],
            "entities_live": ["E1", "E2"],
            "facts": [
                {
                    "id": "F1",
                    "subject": "E1",
                    "predicate": "LIVES_IN",
                    "active": True,
                },
                {
                    "id": "F2",
                    "subject": "E2",
                    "predicate": "LIVES_IN",
                    "active": True,
                },
            ],
        },
        "excluded_reason": "Needs the offline consolidation pass and its event log.",
    },
]


TIMELINE_GUARD_CASES = TIMELINE_GUARD_DATA
