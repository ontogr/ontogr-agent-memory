"""Instructions and prompt rendering for batch entity summaries."""

from __future__ import annotations

from collections.abc import Sequence

from ontogr_mem.prompts.blocks import neutralize_blocks


SUMMARY_CHAR_TARGET = 250
"""Requested length of each generated entity summary."""

_BLOCK_NAMES = ("ENTITIES", "PREVIOUS EPISODES", "TEXT")
"""Prompt blocks that the summary prompt renders around caller text."""


def _escape(text: str) -> str:
    """Neutralize every block delimiter in text placed inside a prompt block."""
    return neutralize_blocks(text, *_BLOCK_NAMES)


SUMMARY_INSTRUCTIONS = """You write short, factual summaries of named entities.

Use only facts stated in TEXT and PREVIOUS EPISODES, together with an existing
summary when one is supplied. Do not infer preferences, habits or causes from a
single mention. When newer text conflicts with an existing summary, prefer the
newer fact.

For each entity in ENTITIES, return its list index and a summary. Use an index
only once. Skip an entity when there is no information to summarize. Write at
most 250 characters per summary. State facts directly, name the entity instead
of calling it "the entity", and do not mention episodes, summaries or the
summarization process.
"""


class SummaryPromptBuilder:
    """Render the user prompt for one batch of entity summaries."""

    @staticmethod
    def build(
        *,
        content: str,
        names: Sequence[str],
        previous_episodes: Sequence[str] = (),
        existing_summaries: Sequence[str] | None = None,
    ) -> str:
        """Render the user prompt for one batch of entity summaries.

        Args:
            content: The episode text that mentions the entities.
            names: Entity names in the order used by the output indices.
            previous_episodes: Earlier episode texts, oldest first, for context.
            existing_summaries: Stored summaries aligned with ``names``.

        Returns:
            The user prompt to pass to the summary agent.
        """
        lines = [f"Write at most {SUMMARY_CHAR_TARGET} characters per summary."]
        if previous_episodes:
            lines.append("<PREVIOUS EPISODES>")
            lines.extend(
                f"{index}. {_escape(episode)}"
                for index, episode in enumerate(previous_episodes, start=1)
            )
            lines.append("</PREVIOUS EPISODES>")
        lines.extend(("<TEXT>", _escape(content), "</TEXT>"))
        lines.append("<ENTITIES>")
        for index, name in enumerate(names):
            existing = (
                existing_summaries[index]
                if existing_summaries is not None and index < len(existing_summaries)
                else None
            )
            line = f"{index}. {_escape(name)}"
            if existing:
                line = f"{line} | existing summary: {_escape(existing)}"
            lines.append(line)
        lines.append("</ENTITIES>")
        return "\n".join(lines)
