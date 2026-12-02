"""Cross-encoder construction when the optional fastembed extra is missing."""

import sys

import pytest

from ontogr_mem.errors import MissingExtraError
from ontogr_mem.inference.reranker import FastEmbedCrossEncoder


class TestFastEmbedCrossEncoder:
    """Load the local reranker through the optional extra."""

    def test_missing_fastembed_names_the_extra_to_install(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Report the fastembed extra instead of a bare import error."""
        monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", None)

        with pytest.raises(MissingExtraError) as error:
            FastEmbedCrossEncoder("any-model")

        assert error.value.extras == ("fastembed",)
