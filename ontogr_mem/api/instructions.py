"""Instructions namespace: manage tenant defaults for model instructions."""

from ontogr_mem.context.instructions import InstructionKind, InstructionsService
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.context import Instruction, InstructionSet


class Instructions:
    """Manage a tenant's default extraction and user summary instructions."""

    def __init__(self, tenant: str, *, service: InstructionsService) -> None:
        """Bind the namespace to its tenant and instruction service."""
        self._key = GraphKey(tenant, "")
        self._service = service

    async def get_default(self, *, kind: InstructionKind) -> InstructionSet:
        """Return the tenant's default instructions of the given kind."""
        return await self._service.get(self._key, kind)

    async def set_default(
        self, *, kind: InstructionKind, instructions: list[Instruction]
    ) -> InstructionSet:
        """Replace or clear the tenant's default instruction set."""
        value = self._service.validate(kind, instructions)
        return await self._service.set(self._key, kind, value)
