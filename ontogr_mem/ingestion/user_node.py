"""Describe the single entity that stands for the user of a user graph."""

from datetime import datetime

from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey, UUIDFactory
from ontogr_mem.models.records import EntityRecord
from ontogr_mem.models.users import User


class UserNode:
    """The user entity of a graph and the names that resolve to it.

    Attributes:
        entity: Stored user entity, or None before the first write that needs it.
        user: Owner of the graph, or None for a standard graph.
    """

    def __init__(
        self, key: GraphKey, entity: EntityRecord | None, user: User | None
    ) -> None:
        """Describe the user node of one graph."""
        self._key = key
        self.entity = entity
        self.user = user

    @classmethod
    def load(cls, transaction: MemoryStoreTransaction, key: GraphKey) -> "UserNode":
        """Read the user node and the owner of a graph."""
        graph = transaction.get_graph(key.tenant, key.graph_uuid)
        user = (
            transaction.get_user(key.tenant, graph.user_uuid)
            if graph is not None and graph.user_uuid
            else None
        )
        return cls(key, transaction.find_user_entity(key.graph_uuid), user)

    @property
    def full_name(self) -> str:
        """Return the user's name parts joined, or an empty string."""
        if self.user is None:
            return ""
        parts = (self.user.first_name, self.user.last_name)
        stripped = (part.strip() for part in parts if part)
        return " ".join(part for part in stripped if part)

    @property
    def names(self) -> list[str]:
        """Return every name that refers to the user."""
        candidates = [self.entity.name if self.entity else None]
        if self.user is not None:
            candidates += [self.user.user_id, self.user.first_name, self.full_name]
        return [name for name in candidates if name]

    def new_entity(self, created_at: datetime) -> EntityRecord:
        """Build the user entity under its stable identifier."""
        user_id = self.user.user_id if self.user else None
        return EntityRecord(
            uuid=UUIDFactory.deterministic("user-node", self._key.graph_uuid),
            tenant=self._key.tenant,
            graph_uuid=self._key.graph_uuid,
            name=self.full_name or user_id or "User",
            labels=["Entity", "User"],
            is_user=True,
            created_at=created_at,
        )
