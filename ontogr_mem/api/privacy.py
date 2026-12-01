"""Public privacy operations for planned person erasure."""

from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.models.common import IdentifierValidator
from ontogr_mem.models.privacy import ErasurePlan
from ontogr_mem.models.tasks import Task
from ontogr_mem.privacy.erasure import ErasureService


class Privacy:
    """Plan and execute erasure for one tenant."""

    def __init__(self, tenant: str, service: ErasureService) -> None:
        """Bind the namespace to one tenant's erasure service."""
        self._tenant = tenant
        self._service = service

    async def plan_erasure(self, graph_uuid: str, *, node_uuid: str) -> ErasurePlan:
        """Return a dry-run plan for removing one entity's personal data."""
        graph_id = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        node_id = IdentifierValidator.parse_uuid(node_uuid, "node_uuid")
        return await self._service.plan(graph_id, node_uuid=node_id)

    async def erase(
        self,
        *,
        plan_token: str,
        actor: str,
        idempotency_key: str | None = None,
    ) -> Task:
        """Execute a fresh erasure plan and return its task record."""
        if not actor.strip():
            raise InvalidRequestError("Provide the operator name.", "actor")
        return await self._service.erase(
            plan_token=plan_token,
            actor=actor,
            idempotency_key=idempotency_key,
        )
