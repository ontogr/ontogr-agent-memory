"""Build prompts for judging mutually exclusive values."""

from collections.abc import Sequence

from pydantic import BaseModel, Field


class ConflictPair(BaseModel):
    """Indexes of two values that conflict."""

    left: int
    right: int


class JudgmentOutput(BaseModel):
    """Pairs of indexes that cannot both hold."""

    conflicts: list[ConflictPair] = Field(default_factory=list)


JUDGMENT_INSTRUCTIONS = """Choose pairs of values that cannot both describe the same
subject at the same time. Return indexes from the supplied list. Leave uncertain or
time-separated pairs out. Do not produce names or identifiers."""


class JudgmentPromptBuilder:
    """Render a list-indexed conflict prompt."""

    @classmethod
    def build(cls, *, subject: str, predicate: str, values: Sequence[str]) -> str:
        """Render stable indexes for the subject's values."""
        lines = [f"SUBJECT: {subject}", f"PREDICATE: {predicate}", "VALUES:"]
        lines.extend(f"{index}. {value}" for index, value in enumerate(values))
        return "\n".join(lines)
