"""Deterministic chunking and quote location in document coordinates."""

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """A span of a normalized document.

    Attributes:
        index: Position of the chunk within the document.
        start: Offset of the first character in the document.
        end: Offset just past the last character in the document.
        text: Source text of the chunk.
    """

    index: int
    start: int
    end: int
    text: str


class DocumentChunker:
    """Split documents into chunks on paragraph and sentence boundaries."""

    _PARAGRAPH = re.compile(r"\S.*?(?=\n\s*\n|\Z)", re.S)
    _SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

    def parse(self, text: str) -> str:
        """Normalize line endings and drop a leading byte-order mark."""
        return text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")

    def chunk(self, text: str, *, max_characters: int) -> list[DocumentChunk]:
        """Pack whole paragraphs, splitting oversized ones at sentence boundaries.

        A single sentence longer than the limit stays whole because cutting inside
        a sentence would split a quote. Offsets refer to the supplied text, and
        trailing whitespace is never part of the last chunk.
        """
        if max_characters < 1:
            raise ValueError("max_characters must be positive")
        spans: list[tuple[int, int]] = []
        for match in self._PARAGRAPH.finditer(text):
            start = match.start()
            body = match.group(0).rstrip()
            end = start + len(body)
            if end <= start:
                continue
            if len(body) <= max_characters:
                spans.append((start, end))
                continue
            cursor = start
            for boundary in self._SENTENCE_END.finditer(body):
                if start + boundary.end() >= end:
                    break
                spans.append((cursor, start + boundary.start()))
                cursor = start + boundary.end()
            if cursor < end:
                spans.append((cursor, end))
        packed: list[tuple[int, int]] = []
        current: tuple[int, int] | None = None
        for start, end in spans:
            if current is None:
                current = (start, end)
            elif end - current[0] <= max_characters:
                current = (current[0], end)
            else:
                packed.append(current)
                current = (start, end)
        if current is not None:
            packed.append(current)
        return [
            DocumentChunk(index=index, start=start, end=end, text=text[start:end])
            for index, (start, end) in enumerate(packed)
        ]

    def locate_quote(
        self, text: str, quote: str, *, window: tuple[int, int] | None = None
    ) -> tuple[int, int] | None:
        """Return document offsets for an exact quote, spanning whitespace runs."""
        pieces = quote.split()
        if not pieces:
            return None
        low, high = window if window is not None else (0, len(text))
        pattern = r"\s+".join(re.escape(piece) for piece in pieces)
        match = re.search(pattern, text[low:high])
        if match is None:
            return None
        return low + match.start(), low + match.end()
