"""Port for reading and writing stored authority policies."""

from typing import Protocol

from ontogr_mem.models.common import Page
from ontogr_mem.models.policy import PolicyVersion


class PolicyStore(Protocol):
    """Read and change policy versions in one transaction."""

    def insert_policy(
        self, tenant: str, graph_uuid: str, policy: PolicyVersion
    ) -> PolicyVersion:
        """Store one version of a tenant or graph policy."""

    def current_policy(self, tenant: str, graph_uuid: str) -> PolicyVersion | None:
        """Return the newest stored version of one scope, if any."""

    def list_policies(
        self, tenant: str, graph_uuid: str, *, page_size: int, cursor: str | None
    ) -> Page[PolicyVersion]:
        """Return one page of versions for a scope, oldest first."""
