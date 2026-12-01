"""Gold cases for documents references."""

from __future__ import annotations

from typing import Any

from ontogr_mem.evaluation.cases._documents_setup import (
    _FACT_CHUNK_CHANGE,
    _FACT_STATUS_CHANGE,
    _LINKS_CHANGE,
    _PADDING_CHANGE,
    DocumentCaseSteps,
)


REFERENCES_DATA: list[dict[str, Any]] = [
    {
        "id": "documents-R1",
        "category": "documents",
        "title": '"She" in chunk 3 resolves to Alice Smith from chunk 1 through the '
        "registry",
        "expect": {
            "chunks": 3,
            "entities": [{"name": "Alice Smith", "type": "Person", "first_chunk": 0}],
            "links": [{"mention": "She", "to": "Alice Smith"}],
            "coref_call_made": True,
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "HELD_ROLE",
                    "object": "lead engineer",
                    "status": "active",
                    "chunk": 2,
                }
            ],
        },
        "config": {"max_chars": 40, "overlap_chars": 0, "summary_chars": 600},
        "document": "Alice Smith joined Acme in 2020.\n"
        "\n"
        "The company is based in Austin.\n"
        "\n"
        "She was promoted to lead engineer.\n",
        "hard": True,
        "known_gap": False,
        "changed_expectations": [
            _PADDING_CHANGE,
            "entities[0].first_chunk: the public client does not report an entity's "
            "first chunk.",
            _LINKS_CHANGE,
            "coref_call_made: the public client does not report whether the "
            "coreference model ran. A single chunk resolves the pronoun locally.",
            _FACT_CHUNK_CHANGE,
            _FACT_STATUS_CHANGE,
        ],
        "expected_failure": (
            'The recorded extraction reply keeps "She" as the subject although the '
            "mention step linked it, and forward repair re-extracts without that link, "
            "so the fact is dropped as an unresolved reference."
        ),
        "steps": DocumentCaseSteps.build(
            "documents-r1",
            "Alice Smith joined Acme in 2020.\n\nThe company is based in Austin.\n\n"
            "She was promoted to lead engineer.\n",
            paragraph_chunks=True,
        ),
        "checks": [
            {"path": "chunks.items", "length": 3},
            {
                "path": "nodes.items",
                "contains_match": {"name": "Alice Smith", "type": "Person"},
            },
            {
                "path": "claims.items",
                "contains_match": {
                    "predicate": "HELD_ROLE",
                    "fact": {"icontains": "lead engineer"},
                },
            },
            {
                "path": "edges.items",
                "contains_match": {
                    "name": "HELD_ROLE",
                    "source_node_name": "Alice Smith",
                    "target_node_name": "lead engineer",
                    "active": True,
                },
            },
        ],
    },
    {
        "id": "documents-R2",
        "category": "documents",
        "title": '"They" with two plausible referents is not guessed',
        "expect": {
            "chunks": 3,
            "forbid_subjects": ["They", "they"],
            "links": [],
            "forbid_facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "WORKS_AT",
                    "object": "audit team",
                },
                {
                    "subject": "Bob Ruiz",
                    "predicate": "WORKS_AT",
                    "object": "audit team",
                },
            ],
        },
        "config": {"max_chars": 40, "overlap_chars": 0, "summary_chars": 600},
        "document": "Alice Smith joined Acme in 2020.\n"
        "\n"
        "Bob Ruiz joined Initech in 2021.\n"
        "\n"
        "They were hired for the audit team.\n",
        "hard": True,
        "known_gap": False,
        "changed_expectations": [_PADDING_CHANGE, _LINKS_CHANGE],
        "steps": DocumentCaseSteps.build(
            "documents-r2",
            "Alice Smith joined Acme in 2020.\n\nBob Ruiz joined Initech in 2021.\n\n"
            "They were hired for the audit team.\n",
            paragraph_chunks=True,
        ),
        "checks": [
            {"path": "chunks.items", "length": 3},
            {"path": "nodes.items", "absent_match": {"name": "They"}},
            {"path": "nodes.items", "absent_match": {"name": "they"}},
            {
                "path": "edges.items",
                "absent_match": {
                    "name": "WORKS_AT",
                    "source_node_name": "Alice Smith",
                    "target_node_name": "audit team",
                },
            },
            {
                "path": "edges.items",
                "absent_match": {
                    "name": "WORKS_AT",
                    "source_node_name": "Bob Ruiz",
                    "target_node_name": "audit team",
                },
            },
        ],
    },
    {
        "id": "documents-R3",
        "category": "documents",
        "title": '"The team" links to the data platform team from an earlier chunk',
        "expect": {
            "chunks": 2,
            "entities": [
                {"name": "data platform team", "type": "Team", "first_chunk": 0}
            ],
            "links": [{"mention": "The team", "to": "data platform team"}],
            "facts": [
                {
                    "subject": "data platform team",
                    "predicate": "OFFICE_IN",
                    "object": "Berlin",
                    "status": "active",
                    "chunk": 1,
                }
            ],
        },
        "config": {"max_chars": 50, "overlap_chars": 0, "summary_chars": 600},
        "document": "Alice Smith leads the data platform team.\n"
        "\n"
        "The team moved to Berlin in 2023.\n",
        "hard": False,
        "known_gap": False,
        "changed_expectations": [
            _PADDING_CHANGE,
            "entities[0].first_chunk: the public client does not report an entity's "
            "first chunk.",
            _LINKS_CHANGE,
            _FACT_CHUNK_CHANGE,
            _FACT_STATUS_CHANGE,
        ],
        "steps": DocumentCaseSteps.build(
            "documents-r3",
            "Alice Smith leads the data platform team.\n\n"
            "The team moved to Berlin in 2023.\n",
            paragraph_chunks=True,
        ),
        "checks": [
            {"path": "chunks.items", "length": 2},
            {
                "path": "nodes.items",
                "contains_match": {"name": "data platform team", "type": "Team"},
            },
            {
                "path": "edges.items",
                "contains_match": {
                    "name": "OFFICE_IN",
                    "source_node_name": "data platform team",
                    "target_node_name": "Berlin",
                    "active": True,
                },
            },
        ],
    },
    {
        "id": "documents-R4",
        "category": "documents",
        "title": "The model returns an entity id that is not in the registry",
        "expect": {
            "chunks": 2,
            "forbid_entity_ids": ["ent-99"],
            "links": [],
            "facts": [
                {
                    "subject": "data platform team",
                    "predicate": "OFFICE_IN",
                    "object": "Berlin",
                    "status": "active",
                    "chunk": 1,
                }
            ],
        },
        "config": {"max_chars": 50, "overlap_chars": 0, "summary_chars": 600},
        "document": "Alice Smith leads the data platform team.\n"
        "\n"
        "The team moved to Berlin in 2023.\n",
        "hard": True,
        "known_gap": False,
        "excluded_reason": "The public client never exposes the internal entity "
        "ids used by the coreference and registry stages, so it cannot show "
        "that "
        "an id outside the registry was rejected. The fact and link keys "
        "are secondary to that check, which is the point of the case.",
    },
    {
        "id": "documents-R5",
        "category": "documents",
        "title": '"She" with two women in the registry is UNKNOWN, not a guess',
        "expect": {
            "chunks": 3,
            "links": [],
            "forbid_facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "LEADS",
                    "object": "audit team",
                },
                {"subject": "Dana Lee", "predicate": "LEADS", "object": "audit team"},
            ],
        },
        "config": {"max_chars": 40, "overlap_chars": 0, "summary_chars": 600},
        "document": "Alice Smith joined Acme in 2020.\n"
        "\n"
        "Dana Lee joined Acme in 2021.\n"
        "\n"
        "She now leads the audit team.\n",
        "hard": True,
        "known_gap": False,
        "changed_expectations": [_PADDING_CHANGE, _LINKS_CHANGE],
        "steps": DocumentCaseSteps.build(
            "documents-r5",
            "Alice Smith joined Acme in 2020.\n\nDana Lee joined Acme in 2021.\n\n"
            "She now leads the audit team.\n",
            paragraph_chunks=True,
        ),
        "checks": [
            {"path": "chunks.items", "length": 3},
            {"path": "nodes.items", "absent_match": {"name": "She"}},
            {"path": "nodes.items", "absent_match": {"name": "she"}},
            {
                "path": "edges.items",
                "absent_match": {"name": "LEADS", "target_node_name": "audit team"},
            },
        ],
    },
    {
        "id": "documents-R6",
        "category": "documents",
        "title": '"Alice Smith" in a later chunk does not create a second entity',
        "expect": {
            "chunks": 3,
            "entities": [
                {"name": "Alice Smith", "type": "Person", "first_chunk": 0},
                {"name": "Acme", "type": "Organization", "first_chunk": 0},
            ],
            "entities_total": 3,
        },
        "config": {"max_chars": 40, "overlap_chars": 0, "summary_chars": 600},
        "document": "Alice Smith joined Acme in 2020.\n"
        "\n"
        "Acme hired engineers in 2021.\n"
        "\n"
        "Alice Smith moved to Austin in 2022.\n",
        "hard": True,
        "known_gap": False,
        "changed_expectations": [
            _PADDING_CHANGE,
            "entities[].first_chunk: the public client does not report an entity's "
            "first chunk.",
        ],
        "steps": DocumentCaseSteps.build(
            "documents-r6",
            "Alice Smith joined Acme in 2020.\n\nAcme hired engineers in 2021.\n\n"
            "Alice Smith moved to Austin in 2022.\n",
            paragraph_chunks=True,
        ),
        "checks": [
            {"path": "chunks.items", "length": 3},
            {
                "path": "nodes.items",
                "match_count": {"fields": {"name": "Alice Smith"}, "count": 1},
            },
            {
                "path": "nodes.items",
                "match_count": {"fields": {"name": "Acme"}, "count": 1},
            },
            {
                "path": "nodes.items",
                "contains_match": {"name": "Alice Smith", "type": "Person"},
            },
            {
                "path": "nodes.items",
                "contains_match": {"name": "Acme", "type": "Organization"},
            },
            {"path": "nodes.items", "length": 3},
        ],
    },
    {
        "id": "documents-R7",
        "category": "documents",
        "title": "A pronoun whose antecedent is in the same chunk is resolved locally",
        "expect": {
            "chunks": 1,
            "coref_call_made": False,
            "facts": [
                {
                    "subject": "Alice Smith",
                    "predicate": "LEADS",
                    "object": "data team",
                    "status": "active",
                    "chunk": 0,
                }
            ],
        },
        "config": {"max_chars": 200, "overlap_chars": 0, "summary_chars": 600},
        "document": "Alice Smith joined Acme in 2020. She leads the data team.\n",
        "hard": True,
        "known_gap": False,
        "changed_expectations": [
            "coref_call_made: the public client does not report whether the "
            "coreference model ran.",
            _FACT_CHUNK_CHANGE,
            _FACT_STATUS_CHANGE,
        ],
        "steps": DocumentCaseSteps.build(
            "documents-r7",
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
        ],
    },
]
