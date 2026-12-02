"""Ports and shared helpers for the models the memory uses."""

import hashlib
from typing import Protocol


class Embedder(Protocol):
    """Turns text into vectors with one fixed model."""

    model_name: str
    dimensions: int

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed stored passages and return one vector for each text, in order."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Embed a search query, applying any query-side input format."""
        ...


class ContentHash:
    """Key cached embeddings by the text they were computed from."""

    @staticmethod
    def of(text: str) -> str:
        """Return the hex SHA-256 digest of the UTF-8 text."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CrossEncoder(Protocol):
    """Score how closely each candidate passage matches a query."""

    async def rank(self, query: str, passages: list[str]) -> list[float]:
        """Return one score per passage in input order."""
        ...
