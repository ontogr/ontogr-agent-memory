"""Errors raised when a task's input disappears while it is running."""


class InputDeletedError(Exception):
    """Signal that a queued task cannot commit because its input was removed.

    Attributes:
        code: Task error code reported to the caller.
    """

    def __init__(self, code: str) -> None:
        """Bind the failure to its task error code."""
        super().__init__(code)
        self.code = code
