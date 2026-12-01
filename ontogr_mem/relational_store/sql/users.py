"""Store tenant-scoped user profiles."""

from collections.abc import Mapping
from typing import Any, ClassVar, Literal

from ontogr_mem.errors import AlreadyExistsError
from ontogr_mem.models.common import Page
from ontogr_mem.models.graphs import Graph
from ontogr_mem.models.users import User
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.graphs import GraphRepository
from ontogr_mem.relational_store.sql.repository import Repository


class UserRepository(Repository):
    """Read and write user profiles on one database connection."""

    _USER_ORDER: ClassVar[dict[str, str]] = {
        field: field for field in ("created_at", "user_id", "email")
    }

    def insert_user(self, tenant: str, user: User, graph: Graph) -> User:
        """Insert the user and its graph in this transaction."""
        GraphRepository(self._connection, self._dialect).insert_graph(tenant, graph)
        inserted = self._connection.execute(
            """
            INSERT INTO users (
                tenant, uuid, user_id, email, email_normalized, first_name, last_name,
                metadata, time_zone, disable_default_ontology, graph_uuid, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (tenant, user_id) DO NOTHING
            """,
            (
                tenant,
                user.uuid,
                user.user_id,
                *self._fields(user),
                user.graph_uuid,
                TimestampCodec.encode(user.created_at),
            ),
        )
        if not inserted.rowcount:
            raise AlreadyExistsError("This user ID already exists.", "user_id")
        return user

    def get_user(self, tenant: str, uuid: str) -> User | None:
        """Return the tenant's user with this UUID."""
        return self._one(
            self._user,
            "SELECT * FROM users WHERE tenant = ? AND uuid = ?",
            tenant,
            uuid,
        )

    def find_user_by_user_id(self, tenant: str, user_id: str) -> User | None:
        """Return the tenant's user with this developer identifier."""
        return self._one(
            self._user,
            "SELECT * FROM users WHERE tenant = ? AND user_id = ?",
            tenant,
            user_id,
        )

    def find_users_by_email(self, tenant: str, email: str) -> list[User]:
        """Return up to two matching users to detect ambiguous lookup."""
        rows = self._connection.execute(
            "SELECT * FROM users WHERE tenant = ? AND email_normalized = ? LIMIT 2",
            (tenant, email.strip().lower()),
        )
        return [self._user(row) for row in rows]

    def list_users(
        self,
        tenant: str,
        *,
        search: str | None,
        order_by: str,
        order: Literal["asc", "desc"],
        page_size: int,
        cursor: str | None,
    ) -> Page[User]:
        """List matching users in the requested order."""
        terms = ["tenant = ?"]
        values = [tenant]
        if search:
            terms.append(
                "("
                + " OR ".join(
                    self._dialect.ascii_like(field)
                    for field in ("user_id", "email", "first_name", "last_name")
                )
                + ")"
            )
            values.extend([self._search_pattern(search)] * 4)
        return self._page(
            self._user,
            "users",
            terms,
            values,
            column=self._USER_ORDER[order_by],
            order=order,
            page_size=page_size,
            cursor=cursor,
        )

    def update_user(self, tenant: str, user: User) -> User:
        """Save editable profile fields."""
        self._connection.execute(
            """
            UPDATE users
            SET email = ?, email_normalized = ?, first_name = ?, last_name = ?,
                metadata = ?, time_zone = ?, disable_default_ontology = ?
            WHERE tenant = ? AND uuid = ?
            """,
            (*self._fields(user), tenant, user.uuid),
        )
        return user

    @staticmethod
    def _fields(user: User) -> tuple[Any, ...]:
        normalized = user.email.strip().lower() if user.email else None
        return (
            user.email,
            normalized,
            user.first_name,
            user.last_name,
            JsonCodec.dump(user.metadata) if user.metadata is not None else None,
            user.time_zone,
            user.disable_default_ontology,
        )

    def _user(self, values: Mapping[str, Any]) -> User:
        return self._record(User, values, json_fields=("metadata",))
