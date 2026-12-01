"""Check deterministic document chunking and quote location in isolation."""

import pytest

from ontogr_mem.ingestion.document_chunks import DocumentChunker


class TestDocumentChunker:
    """Exercise paragraph packing, sentence splitting and quote offsets."""

    def test_packs_whole_paragraphs_and_splits_oversized_at_sentences(self) -> None:
        """Whole paragraphs pack together and an oversized one splits at sentences."""
        text = (
            "First short paragraph.\n\n"
            "A long opening sentence that is already quite sizeable. A second sentence "
            "that follows it. A third sentence closes the paragraph.\n\n"
            "Last short paragraph.\n"
        )

        chunks = DocumentChunker().chunk(text, max_characters=90)

        assert chunks[0].text.startswith("First short paragraph.")
        assert len(chunks) >= 3
        assert all(chunk.text.strip() for chunk in chunks)
        assert any(chunk.text.startswith("A second sentence") for chunk in chunks)
        assert chunks[-1].text.rstrip() == "Last short paragraph."

    def test_trailing_whitespace_does_not_create_an_empty_chunk(self) -> None:
        """Trailing spaces and blank lines stay outside the last chunk."""
        text = "Only paragraph.\n\n   \n\t"

        chunks = DocumentChunker().chunk(text, max_characters=60)

        assert len(chunks) == 1
        assert chunks[0].text == "Only paragraph."
        assert chunks[0].start == 0
        assert chunks[0].end == len("Only paragraph.")

    def test_single_long_sentence_stays_whole(self) -> None:
        """A sentence longer than the limit is never cut inside the sentence."""
        sentence = "A very long sentence " * 12

        chunks = DocumentChunker().chunk(sentence.strip(), max_characters=40)

        assert len(chunks) == 1
        assert chunks[0].text.strip() == sentence.strip()

    @pytest.mark.parametrize(
        ("quote", "expected"),
        [
            ("Ada joined\nAcme", (0, len("Ada joined\nAcme"))),
            ("joined Acme", (4, len("Ada joined Acme"))),
        ],
    )
    def test_locate_quote_returns_document_offsets(
        self, quote: str, expected: tuple[int, int]
    ) -> None:
        """Whitespace runs in a quote match the document and use its offsets."""
        document = "Ada joined\nAcme in 2020."

        offsets = DocumentChunker().locate_quote(document, quote)

        assert offsets == expected
