"""Errors raised by the package."""

from collections.abc import Sequence
from typing import Any, Self

from pydantic import ValidationError


class AgentMemoryError(Exception):
    """Root of every error the package raises."""


class StoreError(AgentMemoryError):
    """Base class for every error a store raises."""


class StoreInUseError(AgentMemoryError):
    """The local store is already owned by another process."""


class AmbiguousNameError(AgentMemoryError):
    """A name resolves to more than one entity.

    Attributes:
        code: Stable error code for this condition.
        ids: Distinct matching entity ids in sorted order.
    """

    code = "ambiguous_name"

    def __init__(self, ids: Sequence[str]) -> None:
        """Build the error with the distinct matching entity ids."""
        self.ids = tuple(sorted(set(ids)))
        super().__init__(f"name matches multiple entities: {', '.join(self.ids)}")


class MissingExtraError(AgentMemoryError):
    """One or more optional extras are not installed.

    Attributes:
        extras: Names of the extras that are not installed.
    """

    def __init__(
        self,
        extras: Sequence[str],
        *,
        features: Sequence[str] = (),
        needed: Sequence[str] = (),
        subcommand: str = "",
    ) -> None:
        """Build the error with the commands that provide the missing extras.

        Args:
            extras: Extras that are not installed.
            features: Features that need the missing extras.
            needed: Every extra the command needs. Defaults to ``extras``.
            subcommand: Command placed after the uvx invocation, such as mcp.
        """
        self.extras = tuple(extras)
        selected = tuple(needed) if needed else self.extras
        lines = [f"missing extras: {', '.join(self.extras)}"]
        if features:
            lines.append(f"needed for: {', '.join(features)}")
        lines.append(f'install with: uv add "ontogr-mem[{",".join(self.extras)}]"')
        if subcommand:
            lines.append(
                f'or run with: uvx --from "ontogr-mem[{",".join(selected)}]" '
                f"ontogr-mem {subcommand}"
            )
        super().__init__("\n".join(lines))


class OntogrMemError(Exception):
    """An error with a stable code and an optional request parameter."""

    code = "internal_error"

    def __init__(
        self, message: str, param: str | None = None, details: Any = None
    ) -> None:
        """Record the message and details for the caller."""
        super().__init__(message)
        self.message = message
        self.param = param
        self.details = details


class InvalidRequestError(OntogrMemError):
    """A request field has an invalid value."""

    code = "invalid_request"

    @classmethod
    def from_validation(cls, error: ValidationError) -> Self:
        """Translate the first validation failure to a public request error."""
        item = error.errors(include_input=False)[0]
        parameter = str(item["loc"][0]) if item["loc"] else None
        return cls(item["msg"], parameter)


class InvalidIdentifierError(OntogrMemError):
    """A resource identifier is malformed."""

    code = "invalid_identifier"


class NotFoundError(OntogrMemError):
    """The requested resource is absent from the current tenant."""

    code = "not_found"


class AlreadyExistsError(OntogrMemError):
    """The tenant already has a resource with this identifier."""

    code = "resource_already_exists"


class ConfigurationError(OntogrMemError):
    """A required dependency or setting is missing or invalid."""

    code = "configuration_error"


class TaskTimeoutError(OntogrMemError):
    """The task did not reach a terminal status within the wait time."""

    code = "task_timeout"


class IdempotencyConflictError(OntogrMemError):
    """The request key already belongs to a different request."""

    code = "idempotency_key_conflict"


class MergeBlockedError(OntogrMemError):
    """The merge would combine conflicting identities or time intervals."""

    code = "merge_blocked"


class UnsupportedFilterError(OntogrMemError):
    """The requested scope cannot apply the filter."""

    code = "unsupported_filter"


class StaleVersionError(OntogrMemError):
    """The supplied version no longer describes the saved state."""

    code = "stale_version"
