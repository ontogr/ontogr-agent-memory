"""Gold cases for documents chunks."""

from __future__ import annotations

from typing import Any

from ontogr_mem.evaluation.cases._documents_setup import (
    _C1_DOCUMENT,
    _C3_DOCUMENT,
    _FACT_CHUNK_CHANGE,
    _FACT_STATUS_CHANGE,
    DocumentCaseSteps,
)


CHUNKS_DATA: list[dict[str, Any]] = [
    {
        "id": "documents-C1",
        "category": "documents",
        "title": "Paragraphs pack into chunks and no chunk starts mid-paragraph",
        "expect": {
            "chunks": 3,
            "chunk_starts_with": [
                "Alice Smith joined Acme in 2020.",
                "The team moved to Berlin in 2023.",
                "Bob Ruiz manages the team.",
            ],
            "max_chunk_chars": 60,
        },
        "config": {"max_chars": 60, "overlap_chars": 0, "summary_chars": 600},
        "document": _C1_DOCUMENT,
        "hard": True,
        "known_gap": False,
        "excluded_reason": "The public document write accepts no max_chars setting and "
        "fixes chunk size at 2000 characters, so a 60-character budget "
        "and its three chunk boundaries cannot be produced. The chunk "
        "count, ordered prefixes and per-chunk character limit are all "
        "artifacts of that budget and are the whole point of this case.",
    },
    {
        "id": "documents-C2",
        "category": "documents",
        "title": "Overlap repeats the trailing paragraph; the repeated fact is marked "
        "duplicate",
        "expect": {
            "chunks": 3,
            "chunk_starts_with": [
                "Alice Smith joined Acme in 2020.",
                "She leads the data team.",
                "The team moved to Berlin in 2023.",
            ],
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "LEADS",
                    "object": "data team",
                    "status": "active",
                    "chunk": 0,
                },
                {
                    "subject": "Alice Smith",
                    "predicate": "LEADS",
                    "object": "data team",
                    "status": "duplicate",
                    "chunk": 1,
                },
            ],
            "pairs": [
                {
                    "earlier": "Alice Smith LEADS data team",
                    "later": "Alice Smith LEADS data team",
                    "relation": "DUPLICATE",
                }
            ],
        },
        "config": {"max_chars": 60, "overlap_chars": 40, "summary_chars": 600},
        "document": "Alice Smith joined Acme in 2020.\n"
        "\n"
        "She leads the data team.\n"
        "\n"
        "The team moved to Berlin in 2023.\n"
        "\n"
        "Bob Ruiz manages the team.\n",
        "hard": True,
        "known_gap": False,
        "excluded_reason": "The public document write accepts no overlap "
        "setting, so no trailing paragraph is repeated and no duplicate fact "
        "is created "
        "to reconcile. Chunk count, prefixes, chunk indices and the "
        "DUPLICATE pair all depend on that absent overlap budget and "
        "are the point of this case.",
    },
    {
        "id": "documents-C3",
        "category": "documents",
        "title": "An oversized paragraph is split at sentence boundaries",
        "expect": {
            "chunks": 3,
            "max_chunk_chars": 120,
            "chunk_starts_with": [
                "Alice Smith joined Acme in 2020",
                "She later moved to the data team",
                "The team moved to Berlin in 2023.",
            ],
        },
        "config": {"max_chars": 120, "overlap_chars": 0, "summary_chars": 600},
        "document": _C3_DOCUMENT,
        "hard": False,
        "known_gap": False,
        "excluded_reason": "The public document write accepts no max_chars setting and "
        "fixes chunk size at 2000 characters, so the 120-character split "
        "at sentence boundaries does not occur. The chunk count, ordered "
        "prefixes and per-chunk character limit are artifacts of that "
        "budget and are the whole point of this case.",
    },
    {
        "id": "documents-C4",
        "category": "documents",
        "title": "A quote that spans a line break maps to the right offsets",
        "expect": {
            "chunks": 1,
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object": "Acme",
                    "status": "active",
                    "chunk": 0,
                    "valid_at": 2020,
                }
            ],
        },
        "config": {"max_chars": 200, "overlap_chars": 0, "summary_chars": 600},
        "document": "Alice Smith joined\nAcme in 2020.\n",
        "hard": True,
        "known_gap": False,
        "changed_expectations": [_FACT_CHUNK_CHANGE, _FACT_STATUS_CHANGE],
        "steps": DocumentCaseSteps.build(
            "documents-c4", "Alice Smith joined\nAcme in 2020.\n"
        ),
        "checks": [
            {"path": "chunks.items", "length": 1},
            {
                "path": "edges.items",
                "contains_match": {
                    "source_node_name": "Alice Smith",
                    "name": "WORKS_AT",
                    "target_node_name": "Acme",
                    "valid_at": "2020",
                    "active": True,
                },
            },
        ],
    },
    {
        "id": "documents-C5",
        "category": "documents",
        "title": "An empty document yields no chunks and no facts, and does not error",
        "expect": {"chunks": 0, "facts": [], "entities": [], "errors": None},
        "config": {"max_chars": 60, "overlap_chars": 0, "summary_chars": 600},
        "document": "",
        "hard": True,
        "known_gap": False,
        "changed_expectations": [
            "errors: checked as the task's error field being null; the public "
            "client reports a task error code, not a source exception class."
        ],
        "steps": DocumentCaseSteps.build("documents-c5", ""),
        "checks": [
            {"path": "chunks.items", "length": 0},
            {"path": "claims.items", "length": 0},
            {"path": "nodes.items", "length": 0},
            {"path": "task.error", "exists": False},
        ],
    },
]
