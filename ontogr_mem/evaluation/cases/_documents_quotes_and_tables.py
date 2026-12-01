"""Gold cases for documents quotes and tables."""

from __future__ import annotations

from typing import Any

from ontogr_mem.evaluation.cases._documents_setup import (
    _FACT_CHUNK_CHANGE,
    _FACT_STATUS_CHANGE,
    DocumentCaseSteps,
)


QUOTES_AND_TABLES_DATA: list[dict[str, Any]] = [
    {
        "id": "documents-Q1",
        "category": "documents",
        "title": "A fact whose quote is not in the document is dropped and the reason "
        "recorded",
        "expect": {
            "chunks": 1,
            "forbid_facts": [
                {"subject": "Alice Smith", "predicate": "FOUNDED", "object": "Acme"}
            ],
            "dropped_contains": "quote not found",
        },
        "config": {"max_chars": 200, "overlap_chars": 0, "summary_chars": 600},
        "document": "Alice Smith joined Acme in 2020.\n",
        "hard": True,
        "known_gap": False,
        "changed_expectations": [
            "dropped_contains: the public client reports drop counters, not reason "
            "strings. The product counts a quote that cannot be located as "
            "dropped_malformed (ingestion/document_validators/checks.py:161)."
        ],
        "expected_failure": "The recorded extraction reply contains only the "
        "WORKS_AT fact and no FOUNDED claim with a quote absent from the "
        "document, so the task reports no dropped_malformed counter. The "
        "drop behavior the case is about is never exercised by this reply; "
        "the model reply, not the public client, is at fault.",
        "steps": DocumentCaseSteps.build(
            "documents-q1", "Alice Smith joined Acme in 2020.\n"
        ),
        "checks": [
            {"path": "chunks.items", "length": 1},
            {
                "path": "edges.items",
                "absent_match": {
                    "name": "FOUNDED",
                    "source_node_name": "Alice Smith",
                    "target_node_name": "Acme",
                },
            },
            {
                "name": "a fact was counted as dropped",
                "path": "task.result.counts",
                "contains": "dropped_malformed",
            },
        ],
    },
    {
        "id": "documents-Q2",
        "category": "documents",
        "title": "The extractor must write the subject as a name, not a pronoun",
        "expect": {
            "chunks": 1,
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "LEADS",
                    "object": "data team",
                    "status": "active",
                    "chunk": 0,
                }
            ],
            "forbid_subjects": ["She", "she"],
        },
        "config": {"max_chars": 200, "overlap_chars": 0, "summary_chars": 600},
        "document": "Alice Smith joined Acme in 2020. She leads the data team.\n",
        "hard": False,
        "known_gap": False,
        "changed_expectations": [
            _FACT_CHUNK_CHANGE,
            _FACT_STATUS_CHANGE,
            "forbid_subjects: checked as no node or fact subject named She or she.",
        ],
        "steps": DocumentCaseSteps.build(
            "documents-q2",
            "Alice Smith joined Acme in 2020. She leads the data team.\n",
        ),
        "checks": [
            {"path": "chunks.items", "length": 1},
            {
                "path": "edges.items",
                "contains_match": {
                    "name": "LEADS",
                    "source_node_name": "Alice Smith",
                    "target_node_name": "data team",
                    "active": True,
                },
            },
            {"path": "nodes.items", "absent_match": {"name": "She"}},
            {"path": "nodes.items", "absent_match": {"name": "she"}},
        ],
    },
    {
        "id": "documents-T1",
        "category": "documents",
        "title": '"last month" in a document dated 2025-10-02 becomes September 2025',
        "expect": {
            "chunks": 1,
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object": "Acme",
                    "status": "active",
                    "chunk": 0,
                    "valid_at": "2025-09",
                }
            ],
        },
        "config": {"max_chars": 200, "overlap_chars": 0, "summary_chars": 600},
        "document": "Date: 2025-10-02\n\nAlice Smith joined Acme last month.\n",
        "hard": False,
        "known_gap": True,
        "known_gap_reason": "The extractor returns a full ISO date (2025-09-01), and "
        "the report keeps only that date. The precision of the "
        'stated phrase ("last month") is not stored, so the report '
        "cannot show that the date is only month-precise. The gold "
        "check accepts September 2025 at any day, but the stored "
        "value has no precision field.\n",
        "changed_expectations": [_FACT_CHUNK_CHANGE, _FACT_STATUS_CHANGE],
        "steps": DocumentCaseSteps.build(
            "documents-t1", "Date: 2025-10-02\n\nAlice Smith joined Acme last month.\n"
        ),
        "checks": [
            {"path": "chunks.items", "length": 1},
            {
                "path": "claims.items",
                "contains_match": {"predicate": "WORKS_AT", "valid_at": "2025-09"},
            },
            {
                "path": "edges.items",
                "contains_match": {
                    "name": "WORKS_AT",
                    "source_node_name": "Alice Smith",
                    "target_node_name": "Acme",
                    "valid_at": "2025-09",
                    "active": True,
                },
            },
        ],
    },
    {
        "id": "documents-T2",
        "category": "documents",
        "title": "A fact with no stated date keeps valid_at null, even when the "
        "document has a date",
        "expect": {
            "chunks": 1,
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object": "Acme",
                    "status": "active",
                    "chunk": 0,
                    "valid_at": None,
                }
            ],
        },
        "config": {"max_chars": 200, "overlap_chars": 0, "summary_chars": 600},
        "document": "Date: 2025-10-02\n\nAlice Smith works at Acme.\n",
        "hard": True,
        "known_gap": False,
        "changed_expectations": [_FACT_CHUNK_CHANGE, _FACT_STATUS_CHANGE],
        "expected_failure": "The product sets valid_at to the submission "
        "reference time when a fact has no stated date. "
        "DocumentClaimFactory.build applies "
        "this fallback, because a claim with no stated start takes the "
        "reference time. The case's null valid_at therefore does not hold; no "
        "model defect is involved.",
        "steps": DocumentCaseSteps.build(
            "documents-t2", "Date: 2025-10-02\n\nAlice Smith works at Acme.\n"
        ),
        "checks": [
            {"path": "chunks.items", "length": 1},
            {
                "path": "claims.items",
                "contains_match": {
                    "predicate": "WORKS_AT",
                    "fact": {"icontains": "Acme"},
                    "valid_at": None,
                },
            },
        ],
    },
    {
        "id": "documents-T3",
        "category": "documents",
        "title": '"yesterday" with no document date is not resolved',
        "expect": {
            "chunks": 1,
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object": "Acme",
                    "status": "active",
                    "chunk": 0,
                    "valid_at": None,
                }
            ],
        },
        "config": {"max_chars": 200, "overlap_chars": 0, "summary_chars": 600},
        "document": "Alice Smith joined Acme yesterday.\n",
        "hard": True,
        "known_gap": False,
        "changed_expectations": [_FACT_CHUNK_CHANGE, _FACT_STATUS_CHANGE],
        "expected_failure": "The product sets valid_at to the submission "
        "reference time when a fact has no stated date. "
        "DocumentClaimFactory.build applies "
        "this fallback, because a claim with no stated start takes the "
        "reference time. The case's null valid_at therefore does not hold; no "
        "model defect is involved.",
        "steps": DocumentCaseSteps.build(
            "documents-t3", "Alice Smith joined Acme yesterday.\n"
        ),
        "checks": [
            {"path": "chunks.items", "length": 1},
            {
                "path": "claims.items",
                "contains_match": {
                    "predicate": "WORKS_AT",
                    "fact": {"icontains": "Acme"},
                    "valid_at": None,
                },
            },
        ],
    },
]
