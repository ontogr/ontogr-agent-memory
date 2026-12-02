# ruff: noqa: N818
"""Errors raised when an ontology change is invalid."""

from ontogr_mem.errors import AgentMemoryError


class OntologyError(AgentMemoryError):
    """Base class for ontology errors."""


class InvalidChange(OntologyError):
    """A change set would produce an invalid catalog.

    ``item`` names the conflicting thing; ``hint`` says what to do instead.
    """

    def __init__(self, message: str, item: str = "", hint: str = "") -> None:
        """Build a message that names the item and the way out."""
        full = message
        if item:
            full += f" [{item}]"
        if hint:
            full += f"; {hint}"
        super().__init__(full)
        self.item = item
        self.hint = hint
