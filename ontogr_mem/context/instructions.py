"""Validate and resolve instruction sets for tenants, graphs and users."""

from typing import Literal

from pydantic import TypeAdapter, ValidationError

from ontogr_mem.errors import InvalidRequestError, NotFoundError
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey, IdentifierValidator
from ontogr_mem.models.context import Instruction, InstructionSet


InstructionKind = Literal["extraction", "user_summary"]
_SUMMARY_NAMES = frozenset(
    {
        "personal_details",
        "relationships",
        "work_and_study",
        "preferences_and_goals",
        "assistant_instructions",
    }
)
_SETTING_KIND = {
    "extraction": "instructions",
    "user_summary": "user_summary_instructions",
}
_INSTRUCTIONS = TypeAdapter(list[Instruction])


class InstructionsValidator:
    """Validate instruction sets and map their kinds to memory store settings."""

    def setting_kind(self, kind: InstructionKind) -> str:
        """Return the memory store setting key for the requested instruction set.

        Raises:
            InvalidRequestError: The instruction kind is unknown.
        """
        if kind not in _SETTING_KIND:
            raise InvalidRequestError("Unknown instruction kind.", "kind")
        return _SETTING_KIND[kind]

    def validate(
        self, kind: InstructionKind, instructions: list[Instruction]
    ) -> InstructionSet:
        """Validate limits and allowed instruction names at the write boundary.

        Args:
            kind: Instruction set being replaced.
            instructions: Replacement instructions supplied by the caller.

        Returns:
            The validated instruction set without inherited defaults.

        Raises:
            InvalidRequestError: The list or an instruction name is invalid.
        """
        self.setting_kind(kind)
        try:
            items = _INSTRUCTIONS.validate_python(instructions)
        except ValidationError as error:
            raise InvalidRequestError(
                InvalidRequestError.from_validation(error).message, "instructions"
            ) from error
        names = {item.name for item in items}
        if len(items) > 5 or len(names) != len(items):
            raise InvalidRequestError(
                "Provide at most five instructions with distinct names.", "instructions"
            )
        if any(
            not 1 <= len(item.name) <= 100 or len(item.text) > 100 for item in items
        ):
            raise InvalidRequestError(
                "Instruction names and text are limited to 100 characters.",
                "instructions",
            )
        if kind == "user_summary" and not names <= _SUMMARY_NAMES:
            raise InvalidRequestError(
                "Unknown summary instruction name.", "instructions"
            )
        return InstructionSet(instructions=items, inherited=False)


class InstructionsService:
    """Read and replace instruction sets on tenants, graphs and users."""

    def __init__(
        self,
        memory_store: MemoryStore,
        *,
        validator: InstructionsValidator | None = None,
    ) -> None:
        """Bind instruction work to a memory store and a validator."""
        self._memory_store = memory_store
        self._validator = validator or InstructionsValidator()

    def validate(
        self, kind: InstructionKind, instructions: list[Instruction]
    ) -> InstructionSet:
        """Validate a replacement instruction set before it is stored."""
        return self._validator.validate(kind, instructions)

    def read(
        self, transaction: MemoryStoreTransaction, key: GraphKey, kind: InstructionKind
    ) -> InstructionSet:
        """Use the graph's override, then the tenant default, then an empty list."""
        setting = self._validator.setting_kind(kind)
        if key.graph_uuid:
            local = transaction.get_setting(key.tenant, key.graph_uuid, setting)
            if local is not None:
                return InstructionSet.model_validate(local).model_copy(
                    update={"inherited": False}
                )
        default = transaction.get_setting(key.tenant, "", setting)
        if default is not None:
            return InstructionSet.model_validate(default).model_copy(
                update={"inherited": bool(key.graph_uuid)}
            )
        return InstructionSet(instructions=[], inherited=False)

    def write(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        kind: InstructionKind,
        value: InstructionSet,
    ) -> InstructionSet:
        """Replace an instruction set or clear it to restore the effective default."""
        if value.instructions:
            transaction.put_setting(
                key.tenant,
                key.graph_uuid,
                self._validator.setting_kind(kind),
                value.model_dump(mode="json"),
            )
        else:
            transaction.delete_setting(
                key.tenant, key.graph_uuid, self._validator.setting_kind(kind)
            )
        return self.read(transaction, key, kind)

    async def get(self, key: GraphKey, kind: InstructionKind) -> InstructionSet:
        """Read one instruction set in a single transaction."""
        return await self._memory_store.read(
            lambda transaction: self.read(transaction, key, kind)
        )

    async def set(
        self, key: GraphKey, kind: InstructionKind, value: InstructionSet
    ) -> InstructionSet:
        """Store one instruction set in a single transaction."""
        return await self._memory_store.write(
            lambda transaction: self.write(transaction, key, kind, value)
        )

    def _user_key(
        self, transaction: MemoryStoreTransaction, tenant: str, uuid: str
    ) -> GraphKey:
        """Resolve a user to the graph that stores their summary instructions."""
        user = transaction.get_user(tenant, uuid)
        if user is None:
            raise NotFoundError("User not found.", "user_uuid")
        return GraphKey(tenant, user.graph_uuid)

    async def get_summary(self, tenant: str, user_uuid: str) -> InstructionSet:
        """Return the user's effective summary instructions."""
        identifier = IdentifierValidator.parse_uuid(user_uuid, "user_uuid")
        return await self._memory_store.read(
            lambda transaction: self.read(
                transaction,
                self._user_key(transaction, tenant, identifier),
                "user_summary",
            )
        )

    async def set_summary(
        self, tenant: str, user_uuid: str, *, instructions: list[Instruction]
    ) -> InstructionSet:
        """Replace the user's summary instructions or restore the tenant default."""
        identifier = IdentifierValidator.parse_uuid(user_uuid, "user_uuid")
        value = self.validate("user_summary", instructions)
        return await self._memory_store.write(
            lambda transaction: self.write(
                transaction,
                self._user_key(transaction, tenant, identifier),
                "user_summary",
                value,
            )
        )
