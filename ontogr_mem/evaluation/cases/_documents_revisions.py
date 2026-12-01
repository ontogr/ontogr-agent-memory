"""Gold cases for documents revisions."""

from __future__ import annotations

from typing import Any

from ontogr_mem.evaluation.cases._documents_setup import (
    _FACT_CHUNK_CHANGE,
    _FACT_STATUS_CHANGE,
    _PADDING_CHANGE,
    _PAIRS_CHANGE,
    DocumentCaseSteps,
)


REVISIONS_DATA: list[dict[str, Any]] = [
    {
        "id": "documents-D1",
        "category": "documents",
        "title": "Facts are reconciled in document order, so the later statement "
        "supersedes the earlier one",
        "expect": {
            "chunks": 2,
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object": "Acme",
                    "status": "superseded",
                    "chunk": 0,
                },
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object": "Initech",
                    "status": "active",
                    "chunk": 1,
                },
            ],
            "pairs": [
                {
                    "earlier": "Alice Smith WORKS_AT Acme",
                    "later": "Alice Smith WORKS_AT Initech",
                    "relation": "SUPERSEDES",
                }
            ],
        },
        "config": {"max_chars": 40, "overlap_chars": 0, "summary_chars": 600},
        "document": "Alice Smith works at Acme since 2020.\n"
        "\n"
        "Alice Smith works at Initech since 2024.\n",
        "hard": True,
        "known_gap": False,
        "changed_expectations": [
            _PADDING_CHANGE,
            _PAIRS_CHANGE,
            _FACT_CHUNK_CHANGE,
            "facts[0].status: the superseded fact has an end claim and a "
            "reconciled_end counter; its expired edge is not returned by the "
            "default edge list.",
        ],
        "expected_failure": (
            "The recorded extraction reply marks the Initech statement as retracted, "
            "so no Initech fact is derived."
        ),
        "steps": DocumentCaseSteps.build(
            "documents-d1",
            "Alice Smith works at Acme since 2020.\n\n"
            "Alice Smith works at Initech since 2024.\n",
            paragraph_chunks=True,
        ),
        "checks": [
            {"path": "chunks.items", "length": 2},
            {
                "path": "edges.items",
                "contains_match": {
                    "name": "WORKS_AT",
                    "source_node_name": "Alice Smith",
                    "target_node_name": "Initech",
                    "active": True,
                },
            },
            {"path": "claims.items", "contains_match": {"kind": "end"}},
            {
                "name": "an end marker was counted",
                "path": "task.result.counts",
                "contains": "reconciled_end",
            },
        ],
    },
    {
        "id": "documents-D2",
        "category": "documents",
        "title": "A withdrawal later in the document retracts the earlier fact with no "
        "replacement",
        "expect": {
            "chunks": 2,
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object": "Acme",
                    "status": "retracted",
                    "chunk": 0,
                },
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object": "Acme",
                    "status": "retraction",
                    "chunk": 1,
                },
            ],
            "pairs": [
                {
                    "earlier": "Alice Smith WORKS_AT Acme",
                    "later": "Alice Smith WORKS_AT Acme",
                    "relation": "RETRACTED",
                }
            ],
            "forbid_facts": [
                {"subject": "Alice Smith", "predicate": "WORKS_AT", "object": "Initech"}
            ],
        },
        "config": {"max_chars": 40, "overlap_chars": 0, "summary_chars": 600},
        "document": "Alice Smith works at Acme since 2020.\n"
        "\n"
        "Alice Smith has left Acme.\n",
        "hard": True,
        "known_gap": False,
        "changed_expectations": [
            _PADDING_CHANGE,
            _PAIRS_CHANGE,
            _FACT_CHUNK_CHANGE,
            _FACT_STATUS_CHANGE,
        ],
        "steps": DocumentCaseSteps.build(
            "documents-d2",
            "Alice Smith works at Acme since 2020.\n\nAlice Smith has left Acme.\n",
            paragraph_chunks=True,
        ),
        "checks": [
            {"path": "chunks.items", "length": 2},
            {
                "path": "edges.items",
                "absent_match": {
                    "name": "WORKS_AT",
                    "source_node_name": "Alice Smith",
                    "target_node_name": "Acme",
                    "active": True,
                },
            },
            {
                "path": "edges.items",
                "absent_match": {
                    "name": "WORKS_AT",
                    "target_node_name": "Initech",
                },
            },
            {"path": "claims.items", "contains_match": {"kind": "void"}},
            {
                "name": "a void marker was counted",
                "path": "task.result.counts",
                "contains": "reconciled_void",
            },
        ],
    },
    {
        "id": "documents-D3",
        "category": "documents",
        "title": 'A "many" predicate with different objects coexists',
        "expect": {
            "chunks": 2,
            "facts": [
                {
                    "subject": "Bob Ruiz",
                    "predicate": "MANAGES",
                    "object": "Alice Smith",
                    "status": "active",
                    "chunk": 0,
                },
                {
                    "subject": "Bob Ruiz",
                    "predicate": "MANAGES",
                    "object": "Carol Ng",
                    "status": "active",
                    "chunk": 1,
                },
            ],
            "pairs": [
                {
                    "earlier": "Bob Ruiz MANAGES Alice Smith",
                    "later": "Bob Ruiz MANAGES Carol Ng",
                    "relation": "COEXISTS",
                }
            ],
        },
        "config": {"max_chars": 40, "overlap_chars": 0, "summary_chars": 600},
        "document": "Bob Ruiz manages Alice Smith.\n\nBob Ruiz manages Carol Ng.\n",
        "hard": True,
        "known_gap": False,
        "changed_expectations": [
            _PADDING_CHANGE,
            _PAIRS_CHANGE,
            _FACT_CHUNK_CHANGE,
            _FACT_STATUS_CHANGE,
        ],
        "steps": DocumentCaseSteps.build(
            "documents-d3",
            "Bob Ruiz manages Alice Smith.\n\nBob Ruiz manages Carol Ng.\n",
            paragraph_chunks=True,
        ),
        "checks": [
            {"path": "chunks.items", "length": 2},
            {
                "path": "edges.items",
                "contains_match": {
                    "name": "MANAGES",
                    "source_node_name": "Bob Ruiz",
                    "target_node_name": "Alice Smith",
                    "active": True,
                },
            },
            {
                "path": "edges.items",
                "contains_match": {
                    "name": "MANAGES",
                    "source_node_name": "Bob Ruiz",
                    "target_node_name": "Carol Ng",
                    "active": True,
                },
            },
        ],
    },
    {
        "id": "documents-D4",
        "category": "documents",
        "title": "The same fact stated again in a later chunk is marked duplicate",
        "expect": {
            "chunks": 2,
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object": "Acme",
                    "status": "active",
                    "chunk": 0,
                },
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object": "Acme",
                    "status": "duplicate",
                    "chunk": 1,
                },
            ],
            "pairs": [
                {
                    "earlier": "Alice Smith WORKS_AT Acme",
                    "later": "Alice Smith WORKS_AT Acme",
                    "relation": "DUPLICATE",
                }
            ],
        },
        "config": {"max_chars": 40, "overlap_chars": 0, "summary_chars": 600},
        "document": "Alice Smith works at Acme.\n\nAlice Smith works at Acme.\n",
        "hard": True,
        "known_gap": False,
        "changed_expectations": [
            _PADDING_CHANGE,
            _PAIRS_CHANGE,
            _FACT_CHUNK_CHANGE,
            _FACT_STATUS_CHANGE,
        ],
        "steps": DocumentCaseSteps.build(
            "documents-d4",
            "Alice Smith works at Acme.\n\nAlice Smith works at Acme.\n",
            paragraph_chunks=True,
        ),
        "checks": [
            {"path": "chunks.items", "length": 2},
            {
                "path": "edges.items",
                "match_count": {
                    "fields": {
                        "name": "WORKS_AT",
                        "source_node_name": "Alice Smith",
                        "target_node_name": "Acme",
                    },
                    "count": 1,
                },
            },
            {
                "name": "a duplicate was counted",
                "path": "task.result.counts",
                "contains": "reconciled_duplicate",
            },
        ],
    },
]
