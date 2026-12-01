"""Cross-encoder adapter for the configured local reranker model."""

from __future__ import annotations

import asyncio
import math

from ontogr_mem._extras import import_extra


class FastEmbedCrossEncoder:
    """Score passages against a query with a local cross-encoder model.

    The adapter implements the ``CrossEncoder`` port. Scores follow input
    order, one sigmoid value per passage. The optional extra is imported only
    when this adapter is constructed.

    Attributes:
        model_name: Name of the configured cross-encoder model.
    """

    def __init__(self, model_name: str) -> None:
        """Load the configured cross-encoder model.

        Args:
            model_name: Identifier of the local model to load.
        """
        cross_encoder = import_extra("fastembed.rerank.cross_encoder", "fastembed")
        self.model_name = model_name
        self._model = cross_encoder.TextCrossEncoder(model_name=model_name)

    @staticmethod
    def _sigmoid(score: float) -> float:
        """Map a raw model score to the open unit interval."""
        if score >= 0.0:
            return 1.0 / (1.0 + math.exp(-score))
        exp_score = math.exp(score)
        return exp_score / (1.0 + exp_score)

    async def rank(self, query: str, passages: list[str]) -> list[float]:
        """Return one relevance score per passage in input order.

        An empty passage list returns an empty score list without calling the
        model.

        Args:
            query: Search query.
            passages: Texts to score against the query.

        Returns:
            Sigmoid scores in the same order as ``passages``.
        """
        if not passages:
            return []

        def compute() -> list[float]:
            return [
                self._sigmoid(score) for score in self._model.rerank(query, passages)
            ]

        return await asyncio.to_thread(compute)
