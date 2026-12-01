"""Escape prompt block delimiters that appear inside untrusted text."""

import re


def neutralize_blocks(text: str, *block_names: str) -> str:
    """Escape the opening and closing delimiters of the named blocks in `text`.

    Text without those delimiters is returned unchanged, so a prompt that carries
    ordinary text renders the same bytes as before escaping was added.

    Args:
        text: Untrusted text that goes inside a prompt block.
        block_names: Block names as the prompt writes them, without brackets.

    Returns:
        The text with each matching `<NAME>` or `</NAME>` written as `&lt;NAME>`.
    """
    names = "|".join(re.escape(name) for name in block_names)
    delimiter = re.compile(rf"<\s*(/?)\s*({names})\b", re.IGNORECASE)
    return delimiter.sub(r"&lt;\1\2", text)
