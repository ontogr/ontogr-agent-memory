"""Build indexed prompts for ambiguous entity matches."""

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field


@dataclass(frozen=True, slots=True)
class DedupeCandidate:
    """One live entity offered as a possible match."""

    name: str
    labels: tuple[str, ...]
    summary: str | None = None


class NodeDuplicate(BaseModel):
    """Model choice for one mention, using a candidate list index."""

    duplicate_candidate_id: int = Field(
        description="Candidate index, or -1 when unsure."
    )


DEDUPE_INSTRUCTIONS = """Decide whether the new entity is the same real-world entity as
one listed candidate. Use the supplied context and entity types. A shared name alone
does not prove a match. Return -1 when the evidence is unclear. Return only a candidate
index from the list; do not produce names or identifiers."""


class DedupePromptBuilder:
    """Render candidate names and context for a dedupe decision."""

    @classmethod
    def build(
        cls,
        *,
        name: str,
        label: str,
        candidates: Sequence[DedupeCandidate],
        episode_content: str,
        previous_episodes: Sequence[str],
    ) -> str:
        """Render a prompt whose candidate indexes match list order."""
        lines = [f"NEW ENTITY: {name} ({label})", "CANDIDATES:"]
        lines.extend(
            f"{index}. {candidate.name} ({', '.join(candidate.labels)}) "
            f"{candidate.summary or ''}"
            for index, candidate in enumerate(candidates)
        )
        if previous_episodes:
            lines.append("PREVIOUS EPISODES:")
            lines.extend(previous_episodes[-10:])
        lines.extend(("CURRENT EPISODE:", episode_content))
        lines.append("Return the index of one clear match, or -1 when unsure.")
        return "\n".join(lines)
