"""Port for reading and writing users in a memory store transaction."""

from typing import Literal, Protocol

from ontogr_mem.models.common import Page
from ontogr_mem.models.graphs import Graph
from ontogr_mem.models.users import User


class UserStore(Protocol):
    """Read and change users in one transaction."""

    def insert_user(self, tenant: str, user: User, graph: Graph) -> User:
        """Insert a user and its graph atomically."""

    def get_user(self, tenant: str, uuid: str) -> User | None:
        """Read a user by UUID."""

    def find_user_by_user_id(self, tenant: str, user_id: str) -> User | None:
        """Read a user by developer identifier."""

    def find_users_by_email(self, tenant: str, email: str) -> list[User]:
        """Return up to two users matching the normalized email."""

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

    def update_user(self, tenant: str, user: User) -> User:
        """Save editable user details."""
