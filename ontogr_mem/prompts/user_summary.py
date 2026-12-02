"""Prompt rendering for the user's generated summary."""

from __future__ import annotations

from collections.abc import Sequence

from ontogr_mem.models.context import Instruction
from ontogr_mem.prompts.blocks import neutralize_blocks


SUMMARY_CHAR_TARGET = 500
"""Requested length of the generated user summary."""

_BLOCK_NAMES = ("FACTS", "FOCUS", "PREVIOUS SUMMARY")
"""Prompt blocks that the user summary prompt renders around stored text."""


def _escape(text: str) -> str:
    """Neutralize every block delimiter in stored text placed inside a block."""
    return neutralize_blocks(text, *_BLOCK_NAMES)


USER_SUMMARY_INSTRUCTIONS = """You write one short factual profile of a user.

Use only FACTS, PREVIOUS SUMMARY and FOCUS. FACTS are numbered; use their list
indices to decide what to include, but never write indices, identifiers, episode
numbers or timestamps into the profile. Do not infer causes, habits or goals from
a single statement. When a newer fact conflicts with PREVIOUS SUMMARY, keep the
newer fact. Write at most 500 characters as plain sentences about the user.
"""


class UserSummaryPromptBuilder:
    """Render the system and user messages for one user summary call."""

    @staticmethod
    def instructions() -> str:
        """Return the instructions that constrain the generated profile."""
        return USER_SUMMARY_INSTRUCTIONS

    @staticmethod
    def build(
        *,
        facts: Sequence[str],
        instructions: Sequence[Instruction],
        previous_summary: str = "",
    ) -> str:
        """Render the user prompt from numbered facts and stored focus areas.

        Args:
            facts: Fact texts from the current graph, in a stable order.
            instructions: Named focus areas with the text to apply to each.
            previous_summary: Summary already stored on the user entity, if any.

        Returns:
            The user prompt to pass to the summary agent.
        """
        lines = [f"Write at most {SUMMARY_CHAR_TARGET} characters."]
        lines.append("<FOCUS>")
        for index, instruction in enumerate(instructions, start=1):
            name = _escape(instruction.name)
            text = _escape(instruction.text)
            lines.append(f"{index}. {name}: {text}")
        lines.append("</FOCUS>")
        lines.append("<PREVIOUS SUMMARY>")
        lines.append(_escape(previous_summary))
        lines.append("</PREVIOUS SUMMARY>")
        lines.append("<FACTS>")
        for index, fact in enumerate(facts, start=1):
            lines.append(f"{index}. {_escape(fact)}")
        lines.append("</FACTS>")
        return "\n".join(lines)
