"""Define the SQLite columns and scopes used by erasure."""

from dataclasses import dataclass
from typing import Literal


ErasureScope = Literal["tenant", "graph_uuid", "uuid"]


@dataclass(frozen=True, slots=True)
class ErasureTable:
    """Columns required for discovery and any ordinary text rewrite."""

    scope: ErasureScope
    text: tuple[str, ...] = ()
    links: tuple[str, ...] = ()
    scrub_scope: ErasureScope | None = None

    @property
    def columns(self) -> str:
        """Return the SQL column list, with each column selected once."""
        return ", ".join(dict.fromkeys((*self.links, *self.text)))


ERASURE_TABLES = {
    "users": ErasureTable(
        "graph_uuid",
        ("email", "email_normalized", "user_id", "first_name", "last_name", "metadata"),
        ("uuid", "graph_uuid"),
        "tenant",
    ),
    "graphs": ErasureTable(
        "tenant", ("name", "description", "graph_id"), ("uuid",), "uuid"
    ),
    "tasks": ErasureTable(
        "graph_uuid", ("payload", "error", "result"), ("uuid",), "graph_uuid"
    ),
    "episodes": ErasureTable(
        "graph_uuid",
        (
            "content",
            "speaker",
            "source_description",
            "document_id",
            "metadata",
            "source_id",
        ),
        ("uuid", "document_uuid"),
        "graph_uuid",
    ),
    "entities": ErasureTable(
        "graph_uuid",
        ("name", "labels", "summary", "attributes"),
        ("uuid", "is_user"),
        "graph_uuid",
    ),
    "mentions": ErasureTable(
        "graph_uuid", ("name",), ("uuid", "episode_uuid", "entity_uuid"), "graph_uuid"
    ),
    "claims": ErasureTable(
        "graph_uuid",
        ("fact", "source_id", "origin_id", "via", "attributes"),
        ("uuid", "episode_uuid", "subject_uuid", "object_uuid"),
        "graph_uuid",
    ),
    "facts": ErasureTable(
        "graph_uuid",
        ("fact", "attributes", "review_reason", "claim_uuids"),
        ("uuid", "subject_uuid", "object_uuid"),
        "graph_uuid",
    ),
    "fact_history": ErasureTable(
        "graph_uuid", ("state",), ("fact_uuid",), "graph_uuid"
    ),
    "outbox": ErasureTable("graph_uuid", ("op",), ("task_uuid",), "graph_uuid"),
    "settings": ErasureTable("tenant", ("payload",), scrub_scope="tenant"),
    "merges": ErasureTable(
        "graph_uuid",
        ("reason", "actor"),
        ("uuid", "winner_uuid", "loser_uuid"),
        "graph_uuid",
    ),
    "judgments": ErasureTable(
        "graph_uuid", ("conflicts",), ("uuid", "subject_uuid"), "graph_uuid"
    ),
    "policies": ErasureTable(
        "tenant", ("payload", "actor", "reason"), scrub_scope="tenant"
    ),
    "reviews": ErasureTable(
        "graph_uuid",
        ("reason", "claim_uuids", "actor"),
        ("uuid", "fact_uuid"),
        "graph_uuid",
    ),
    "context_templates": ErasureTable(
        "tenant", ("name", "template"), ("uuid",), "tenant"
    ),
    "idempotency_keys": ErasureTable(
        "tenant", ("key", "method"), ("task_uuid",), "tenant"
    ),
    "feedback": ErasureTable(
        "graph_uuid", ("note",), ("uuid", "target_uuid"), "graph_uuid"
    ),
    "archive": ErasureTable("graph_uuid", ("reason",), ("target_uuid",), "graph_uuid"),
    "lessons": ErasureTable(
        "graph_uuid",
        ("session_id", "text"),
        ("uuid", "source_uuids"),
        "graph_uuid",
    ),
    "reflection_watermarks": ErasureTable(
        "graph_uuid", ("session_id",), (), "graph_uuid"
    ),
    # Documents and audit need their own rewrite protocols.
    "documents": ErasureTable(
        "graph_uuid",
        ("document_id", "title", "profile", "registry"),
        ("uuid", "tenant", "graph_uuid"),
    ),
    "audit_log": ErasureTable("tenant", ("actor", "action", "payload")),
}

JSON_COLUMNS = frozenset(
    {
        "metadata",
        "labels",
        "attributes",
        "via",
        "claim_uuids",
        "state",
        "op",
        "payload",
        "result",
        "error",
        "conflicts",
        "source_uuids",
    }
)
