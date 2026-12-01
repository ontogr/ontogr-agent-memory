"""Error handling shared by the MCP tools."""

import json
from collections.abc import Awaitable, Callable
from functools import wraps
from typing import ParamSpec, TypeVar

from fastmcp.exceptions import ToolError

from ontogr_mem.errors import OntogrMemError
from ontogr_mem.models.tasks import Task


P = ParamSpec("P")
T = TypeVar("T")

INTERNAL_ERROR_CODE = "internal_error"
INTERNAL_ERROR_MESSAGE = "The memory operation failed."

# Task error codes whose stored message can hold the text of an arbitrary
# exception from a projection or enrichment stage.
_MASKED_TASK_ERROR_CODES = frozenset(
    {INTERNAL_ERROR_CODE, "projection_failed", "enrichment_failed"}
)


def mask_task_error(task: Task) -> Task:
    """Hide the message and details of a task error that may carry internals.

    Args:
        task: Task about to be returned to a client.

    Returns:
        The task unchanged, or a copy whose error keeps its code but has no
        message or details when the code is in the masked set.
    """
    error = task.error
    if error is None or error.code not in _MASKED_TASK_ERROR_CODES:
        return task
    masked = error.model_copy(
        update={"message": INTERNAL_ERROR_MESSAGE, "details": None}
    )
    return task.model_copy(update={"error": masked})


def guard_errors(fn: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
    """Wrap a tool function so that clients see request errors but not internals.

    An OntogrMemError raised by the function becomes a ToolError whose text is a
    JSON object with code, message and param. An internal error keeps its code
    but loses its message. Other exceptions are left to the server, which masks
    their messages.

    Args:
        fn: Async tool function to wrap.

    Returns:
        An async function with the signature and docstring of fn.
    """

    @wraps(fn)
    async def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        try:
            return await fn(*args, **kwargs)
        except OntogrMemError as error:
            message = (
                INTERNAL_ERROR_MESSAGE
                if error.code == INTERNAL_ERROR_CODE
                else error.message
            )
            payload = {"code": error.code, "message": message, "param": error.param}
            raise ToolError(json.dumps(payload)) from error

    return wrapped
