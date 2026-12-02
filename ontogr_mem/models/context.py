"""Public models for context blocks, templates and summary instructions."""

from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from ontogr_mem.models.edges import Edge
from ontogr_mem.models.episodes import Episode
from ontogr_mem.models.nodes import Node


class Instruction(BaseModel):
    """One named focus area for a user summary.

    Attributes:
        name: One of the built-in summary instruction names.
        text: Text that tells the summary what to focus on.
    """

    name: str
    text: str


class InstructionSet(BaseModel):
    """The instructions that shape a user summary.

    Attributes:
        instructions: Focus areas in the order the caller supplied them.
        inherited: True when these came from the tenant default.
    """

    instructions: list[Instruction]
    inherited: bool


class ContextTemplate(BaseModel):
    """A tenant-wide text layout with variables for context blocks.

    Attributes:
        uuid: Template identifier.
        name: Template name, unique within the tenant.
        template: Template text with `%{name}` variables.
        created_at: Time the template was created.
    """

    uuid: str
    name: str
    template: str
    created_at: datetime


class ContextRequest(BaseModel):
    """Validated arguments of one context block read.

    Attributes:
        query: Text used to rank the records behind the block.
        max_characters: Character budget for the returned block.
        template_uuid: Identifier of a saved layout, or None for the default block.
        include_results: Whether to return the records behind the block.
        as_of: World time used to select valid fact states.
        known_at: Time whose stored fact states should be returned.
    """

    query: str = Field(min_length=1)
    max_characters: int = Field(default=2500, ge=1, le=50_000)
    template_uuid: str | None = None
    include_results: bool = False
    as_of: datetime | None = None
    known_at: datetime | None = None

    @field_validator("query")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        """Reject queries that contain only whitespace."""
        if not value.strip():
            raise ValueError("query must not be blank")
        return value

    @field_validator("as_of", "known_at")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        """Require an explicit time zone on time filters."""
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("time filters must be timezone-aware")
        return value


class ContextResults(BaseModel):
    """Records selected while building a context block.

    Attributes:
        edges: Facts selected for the block.
        nodes: Entities selected for the block.
        episodes: Episodes selected for the block.
    """

    edges: list[Edge] = Field(default_factory=list)
    nodes: list[Node] = Field(default_factory=list)
    episodes: list[Episode] = Field(default_factory=list)


class GraphContext(BaseModel):
    """A context block and the records behind it.

    Attributes:
        context: Text to pass to the model as untrusted data.
        truncated: True when `max_characters` cut the block short.
        results: Selected records, set only when the caller asks for them.
        degraded: Search parts that failed while the block was built, such as
            ``vector`` or ``reranker``. The block then uses the parts that worked.
    """

    context: str
    truncated: bool
    results: ContextResults | None = None
    degraded: list[str] = Field(default_factory=list)
