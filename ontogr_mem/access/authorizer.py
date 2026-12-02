"""Grant table, the decision recorder, and the guard around client namespaces."""

import inspect
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Final

from ontogr_mem.access.principal import Grant, Principal
from ontogr_mem.errors import NotFoundError
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction


_REFUSAL_MESSAGE: Final = "tenant or object not found"
_NAMESPACE_MODULE_PREFIX: Final = "ontogr_mem.api."

METHOD_GRANTS: Final[dict[str, Grant]] = {
    "context.create_template": Grant.WRITE,
    "context.delete_template": Grant.FORGET,
    "context.get_template": Grant.READ,
    "context.list_templates": Grant.READ,
    "context.update_template": Grant.WRITE,
    "data.audit_log": Grant.ADMIN,
    "data.clear": Grant.ADMIN,
    "data.export": Grant.EXPORT,
    "data.plan_clear": Grant.ADMIN,
    "data.stats": Grant.READ,
    "graph.claim.get": Grant.READ,
    "graph.claim.list": Grant.READ,
    "graph.consolidate": Grant.WRITE,
    "graph.consolidation_report": Grant.READ,
    "graph.create": Grant.WRITE,
    "graph.delete": Grant.FORGET,
    "graph.document.add": Grant.WRITE,
    "graph.edge.add": Grant.WRITE,
    "graph.edge.delete": Grant.FORGET,
    "graph.edge.explain": Grant.READ,
    "graph.edge.get": Grant.READ,
    "graph.edge.invalidate": Grant.FORGET,
    "graph.edge.list": Grant.READ,
    "graph.edge.restore": Grant.WRITE,
    "graph.edge.update": Grant.WRITE,
    "graph.episode.add": Grant.WRITE,
    "graph.episode.delete": Grant.FORGET,
    "graph.episode.get": Grant.READ,
    "graph.episode.list": Grant.READ,
    "graph.episode.list_stale": Grant.READ,
    "graph.episode.update": Grant.WRITE,
    "graph.feedback.add": Grant.WRITE,
    "graph.get": Grant.READ,
    "graph.get_context": Grant.READ,
    "graph.get_instructions": Grant.READ,
    "graph.get_ontology": Grant.READ,
    "graph.get_subgraph": Grant.READ,
    "graph.list": Grant.READ,
    "graph.lesson.list": Grant.READ,
    "graph.lesson.resolve": Grant.WRITE,
    "graph.lookup": Grant.READ,
    "graph.node.add": Grant.WRITE,
    "graph.node.delete": Grant.FORGET,
    "graph.node.get": Grant.READ,
    "graph.node.list": Grant.READ,
    "graph.node.list_neighbors": Grant.READ,
    "graph.node.merge": Grant.WRITE,
    "graph.node.unmerge": Grant.WRITE,
    "graph.node.update": Grant.WRITE,
    "graph.reflect": Grant.WRITE,
    "graph.review.list": Grant.READ,
    "graph.review.resolve": Grant.WRITE,
    "graph.search.get_subgraph": Grant.READ,
    "graph.search.list_neighbors": Grant.READ,
    "graph.search.search_claims": Grant.READ,
    "graph.search.search_edges": Grant.READ,
    "graph.search.search_episodes": Grant.READ,
    "graph.search.search_nodes": Grant.READ,
    "graph.search_claims": Grant.READ,
    "graph.search_edges": Grant.READ,
    "graph.search_episodes": Grant.READ,
    "graph.search_nodes": Grant.READ,
    "graph.set_instructions": Grant.WRITE,
    "graph.set_ontology": Grant.WRITE,
    "graph.update": Grant.WRITE,
    "instructions.get_default": Grant.READ,
    "instructions.set_default": Grant.ADMIN,
    "ontology.get_default": Grant.READ,
    "ontology.set_default": Grant.ADMIN,
    "policy.apply_calibration": Grant.ADMIN,
    "policy.calibration_report": Grant.READ,
    "policy.get": Grant.READ,
    "policy.history": Grant.READ,
    "policy.set": Grant.ADMIN,
    "privacy.erase": Grant.FORGET,
    "privacy.plan_erasure": Grant.FORGET,
    "task.get": Grant.READ,
    "task.list": Grant.READ,
    "task.wait": Grant.READ,
    "user.create": Grant.WRITE,
    "user.delete": Grant.FORGET,
    "user.get": Grant.READ,
    "user.get_by_email": Grant.READ,
    "user.get_node": Grant.READ,
    "user.get_summary_instructions": Grant.READ,
    "user.list": Grant.READ,
    "user.lookup": Grant.READ,
    "user.set_summary_instructions": Grant.WRITE,
    "user.update": Grant.WRITE,
}
"""Grant each public client method needs, keyed by its dotted path."""


class Authorizer:
    """Check a principal's grant for one method and record the decision."""

    def __init__(self, memory_store: MemoryStore) -> None:
        """Write decisions to the tenant audit chain of the memory store."""
        self._memory_store = memory_store

    async def require(self, principal: Principal, tenant: str, method: str) -> None:
        """Record the decision, then refuse when the grant is missing.

        Only the method path, the grant, and the outcome are recorded. Call
        arguments are left out because they can hold personal data.

        Args:
            principal: The caller.
            tenant: Tenant the client is bound to.
            method: Dotted path of the public method, as a key of
                ``METHOD_GRANTS``.

        Raises:
            NotFoundError: If the principal does not hold the grant on the
                tenant. The message does not depend on the target object.
        """
        grant = METHOD_GRANTS[method]
        outcome = "allowed" if principal.holds(tenant, grant) else "denied"

        def record(transaction: MemoryStoreTransaction) -> None:
            transaction.append_audit(
                tenant,
                principal.id,
                "access.check",
                {"method": method, "grant": grant.value, "outcome": outcome},
            )

        await self._memory_store.write(record)
        if outcome == "denied":
            raise NotFoundError(_REFUSAL_MESSAGE)


class GuardedNamespace:
    """Proxy that checks the grant of every public method before it runs.

    The proxy wraps the client's namespace objects. Nested namespaces such as
    ``graph.search`` come back as proxies too, so a call is checked once at the
    public boundary. Calls that a namespace makes to its own collaborators use
    the unwrapped objects and are not checked again.
    """

    def __init__(
        self,
        target: object,
        path: str,
        *,
        principal: Principal,
        tenant: str,
        authorizer: Authorizer,
    ) -> None:
        """Wrap one namespace object at its dotted client path."""
        self._target = target
        self._path = path
        self._principal = principal
        self._tenant = tenant
        self._authorizer = authorizer

    def __getattr__(self, name: str) -> object:
        """Return a guarded method or a guarded nested namespace.

        Raises:
            AttributeError: If the name is private, missing, or a public
                attribute that is neither a namespace nor an async method.
        """
        if name.startswith("_"):
            raise AttributeError(name)
        value = getattr(self._target, name)
        path = f"{self._path}.{name}"
        if inspect.isasyncgenfunction(value):
            return self._guard_stream(path, value)
        if inspect.iscoroutinefunction(value):
            return self._guard_call(path, value)
        if type(value).__module__.startswith(_NAMESPACE_MODULE_PREFIX):
            return GuardedNamespace(
                value,
                path,
                principal=self._principal,
                tenant=self._tenant,
                authorizer=self._authorizer,
            )
        raise AttributeError(f"{path} is not a public namespace or method")

    def _guard_call(
        self, path: str, method: Callable[..., Awaitable[Any]]
    ) -> Callable[..., Awaitable[Any]]:
        """Wrap a coroutine method so the check runs before the call."""

        async def call(*args: object, **kwargs: object) -> Any:
            await self._authorizer.require(self._principal, self._tenant, path)
            return await method(*args, **kwargs)

        return call

    def _guard_stream(
        self, path: str, method: Callable[..., AsyncIterator[Any]]
    ) -> Callable[..., AsyncIterator[Any]]:
        """Wrap an async generator so the check runs before the first item."""

        async def stream(*args: object, **kwargs: object) -> AsyncIterator[Any]:
            await self._authorizer.require(self._principal, self._tenant, path)
            async for item in method(*args, **kwargs):
                yield item

        return stream
