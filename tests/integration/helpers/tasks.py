"""Wait for background tasks whose records the worker removes when done."""

import asyncio
import time
from typing import Any

from ontogr_mem.errors import NotFoundError


async def wait_until_removed(memory: Any, uuid: str, timeout: float = 30.0) -> None:
    """Wait until the worker has removed a task record, such as a tenant clear.

    A tenant clear deletes its own task record in the final transaction, so
    ``memory.task.wait`` cannot observe its success; a missing record means the
    clear finished.

    Raises:
        AssertionError: The record is still present when the timeout expires.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            await memory.task.get(uuid)
        except NotFoundError:
            return
        if time.monotonic() >= deadline:
            raise AssertionError(f"Task {uuid} was not removed in time")
        await asyncio.sleep(0.05)
