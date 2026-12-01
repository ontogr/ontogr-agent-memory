"""Find the authority policy that applies to a graph."""

from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.policy import AuthorityPolicy


class PolicyResolver:
    """Resolve a graph policy, then the tenant policy, then the built-in default."""

    def effective(
        self, transaction: MemoryStoreTransaction, key: GraphKey
    ) -> AuthorityPolicy:
        """Return the closest policy that applies to a graph.

        Args:
            transaction: Open memory store transaction.
            key: Tenant and graph. An empty graph identifier means the tenant scope.

        Returns:
            The policy in force.
        """
        if key.graph_uuid:
            local = transaction.current_policy(key.tenant, key.graph_uuid)
            if local is not None:
                return local.policy
        inherited = transaction.current_policy(key.tenant, "")
        return inherited.policy if inherited is not None else AuthorityPolicy()

    def effective_version(
        self, transaction: MemoryStoreTransaction, key: GraphKey
    ) -> int:
        """Return the version number of the policy that applies to a graph.

        The number is the graph's own version when it has one, otherwise the
        tenant's version, and 0 when neither has been stored.
        """
        if key.graph_uuid:
            local = transaction.current_policy(key.tenant, key.graph_uuid)
            if local is not None:
                return local.version
        inherited = transaction.current_policy(key.tenant, "")
        return inherited.version if inherited is not None else 0
