"""Document gold cases with public-client steps and cases kept for audit.

Every ``expect`` mapping is unchanged. Cases that the public client can grade
carry ``steps`` and ``checks``; keys the client cannot report or that only exist
for the source's smaller chunk budget are named in ``changed_expectations``.
Each ported case also declares the entity and edge types of its expectations as the
graph ontology, so the model names predicates the checks can match.
Cases whose point is a setting the public write does not accept stay excluded.
"""

from __future__ import annotations

from typing import Any

from ontogr_mem.models.ontology import EdgeType, EntityType


_C1_DOCUMENT = (
    "Alice Smith joined Acme in 2020.\n\nShe leads the data team.\n\n"
    "The team moved to Berlin in 2023.\n\nBob Ruiz manages the team.\n"
)
_C3_DOCUMENT = (
    "Alice Smith joined Acme in 2020 as a backend engineer on the payments "
    "platform. She later moved to the data team, where she now leads the "
    "migration of the reporting pipeline to the new warehouse.\n\n"
    "The team moved to Berlin in 2023.\n"
)
_REFERENCE_TIME = {"datetime": "2025-02-01T12:00:00+00:00"}
_ENTITY_TYPES = [
    EntityType(name="Person"),
    EntityType(name="Organization"),
    EntityType(name="Team"),
    EntityType(name="Place"),
    EntityType(name="Other"),
]
_EDGE_TYPES = [
    EdgeType(name="WORKS_AT", cardinality="single"),
    EdgeType(name="LEADS", cardinality="single"),
    EdgeType(name="HELD_ROLE", cardinality="single"),
    EdgeType(name="OFFICE_IN", cardinality="single"),
    EdgeType(name="MANAGES", cardinality="multi"),
    EdgeType(name="FOUNDED", cardinality="single"),
    EdgeType(name="IS_CEO_OF", cardinality="single"),
]

_PADDING_CHANGE = (
    "document: each paragraph is followed by filler sentences, so that it fills "
    "one chunk of the product's fixed size as it does under the case's budget."
)
_FACT_CHUNK_CHANGE = (
    "facts[].chunk: the public client does not report a fact's chunk index."
)
_FACT_STATUS_CHANGE = (
    "facts[].status: the public client reports active facts as edges without an "
    "end and reconciliation results as claim kinds and counters; checked there."
)
_PAIRS_CHANGE = (
    "pairs: the public client does not report reconciliation pairs; checked "
    "through claim kinds and result counters."
)
_LINKS_CHANGE = (
    "links: the public client does not report mention links; checked through "
    "the derived subject names of facts."
)


class DocumentCaseSteps:
    """Build the public-client steps of one document case."""

    # Long enough that no two filled paragraphs fit in one 2,000 character chunk.
    FILLER = " Routine updates followed the usual schedule." * 26

    @classmethod
    def build(
        cls, case_id: str, document: str, *, paragraph_chunks: bool = False
    ) -> list[dict[str, Any]]:
        """Ingest one document and read its chunks, nodes, edges and claims.

        Args:
            case_id: Graph and document identifier of the case.
            document: Source text of the case.
            paragraph_chunks: Fill each paragraph so that it becomes its own chunk.

        Returns:
            Declarative steps for the evaluation runner.
        """
        if paragraph_chunks:
            paragraphs = document.strip().split("\n\n")
            document = "\n\n".join(text + cls.FILLER for text in paragraphs) + "\n"
        return [
            {"call": "graph.create", "args": {"graph_id": case_id}, "save": "graph"},
            {
                "call": "graph.set_ontology",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "entity_types": _ENTITY_TYPES,
                    "edge_types": _EDGE_TYPES,
                },
            },
            {
                "call": "graph.document.add",
                "args": {
                    "graph_uuid": "$graph.uuid",
                    "data": document,
                    "document_id": case_id,
                    "reference_time": _REFERENCE_TIME,
                },
                "save": "document",
            },
            {
                "call": "task.wait",
                "args": {"uuid": "$document.task.uuid", "timeout": 300.0},
                "save": {
                    "task": "",
                    "node_uuids": "result.node_uuids",
                    "episode_uuids": "result.episode_uuids",
                    "claim_uuids": "result.claim_uuids",
                },
            },
            {
                "call": "graph.episode.list",
                "args": {"graph_uuid": "$graph.uuid", "document_id": case_id},
                "save": "chunks",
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
            {
                "call": "graph.claim.list",
                "args": {"graph_uuid": "$graph.uuid"},
                "save": "claims",
            },
        ]
