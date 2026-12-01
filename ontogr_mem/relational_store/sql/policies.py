"""Store versioned authority policies on one database connection."""

from base64 import urlsafe_b64decode, urlsafe_b64encode
from datetime import datetime
from typing import Any

from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.models.common import Page
from ontogr_mem.models.policy import AuthorityPolicy, PolicyVersion
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository


class PolicyRepository(Repository):
    """Read and write policy versions on one database connection."""

    def insert_policy(
        self, tenant: str, graph_uuid: str, policy: PolicyVersion
    ) -> PolicyVersion:
        """Insert one immutable version of a policy."""
        self._insert(
            "policies",
            (
                "tenant",
                "graph_uuid",
                "version",
                "payload",
                "actor",
                "reason",
                "created_at",
            ),
            {
                "tenant": tenant,
                "graph_uuid": graph_uuid,
                "version": policy.version,
                "payload": JsonCodec.dump(policy.policy.model_dump(mode="json")),
                "actor": policy.actor,
                "reason": policy.reason,
                "created_at": TimestampCodec.encode(policy.created_at),
            },
            conflict_columns=("tenant", "graph_uuid", "version"),
        )
        return policy

    def current_policy(self, tenant: str, graph_uuid: str) -> PolicyVersion | None:
        """Return the latest stored version of a tenant or graph scope."""
        return self._one(
            self._version,
            """
            SELECT * FROM policies WHERE tenant = ? AND graph_uuid = ?
            ORDER BY version DESC LIMIT 1
            """,
            tenant,
            graph_uuid,
        )

    def list_policies(
        self, tenant: str, graph_uuid: str, *, page_size: int, cursor: str | None
    ) -> Page[PolicyVersion]:
        """Return versions of one scope in ascending order."""
        after = self._decode_cursor(cursor) if cursor is not None else -1
        rows = self._connection.execute(
            """
            SELECT COUNT(*) FROM policies WHERE tenant = ? AND graph_uuid = ?
            """,
            (tenant, graph_uuid),
        ).fetchone()
        total = rows[0]
        found = self._connection.execute(
            """
            SELECT * FROM policies
            WHERE tenant = ? AND graph_uuid = ? AND version > ?
            ORDER BY version ASC LIMIT ?
            """,
            (tenant, graph_uuid, after, page_size + 1),
        ).fetchall()
        next_cursor = (
            self._encode_cursor(found[page_size - 1]["version"])
            if len(found) > page_size
            else None
        )
        return Page[PolicyVersion](
            items=[self._version(row) for row in found[:page_size]],
            next_cursor=next_cursor,
            total_size=total,
        )

    @staticmethod
    def _version(values: Any) -> PolicyVersion:
        """Decode a policy row into its public version."""
        return PolicyVersion(
            version=values["version"],
            graph_uuid=values["graph_uuid"],
            policy=AuthorityPolicy.model_validate(JsonCodec.load(values["payload"])),
            actor=values["actor"],
            reason=values["reason"],
            created_at=datetime.fromisoformat(values["created_at"]),
        )

    @staticmethod
    def _encode_cursor(version: int) -> str:
        """Write a version as an opaque page cursor."""
        return urlsafe_b64encode(str(version).encode("utf-8")).decode("ascii")

    @staticmethod
    def _decode_cursor(cursor: str) -> int:
        """Read a page cursor back into a version number."""
        try:
            return int(urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8"))
        except (ValueError, UnicodeError) as error:
            raise InvalidRequestError("Invalid page cursor.", "cursor") from error
