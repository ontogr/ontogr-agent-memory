"""Embedder selection and the FastEmbed model loading it performs."""

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.inference.embedders import (
    DEFAULT_FASTEMBED_MODEL,
    FastEmbedEmbedder,
    select_embedder,
)
from ontogr_mem.inference.endpoint import EndpointEmbedder
from ontogr_mem.paths import model_cache_directory
from ontogr_mem.settings import MemorySettings


class FakeTextEmbedding:
    """Stand-in for FastEmbed's model that records the options it was built with."""

    constructed: list[dict[str, Any]] = []

    def __init__(self, **options: Any) -> None:
        """Record the constructor options and report a fixed vector width."""
        FakeTextEmbedding.constructed.append(options)
        self.model_name = options.get("model_name", DEFAULT_FASTEMBED_MODEL)
        self.embedding_size = 384


@pytest.fixture
def constructed_models(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list:
    """Replace the FastEmbed module with a recorder and use an isolated cache."""
    FakeTextEmbedding.constructed = []
    fastembed_module = types.ModuleType("fastembed")
    fastembed_module.TextEmbedding = FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", fastembed_module)
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path / "models"))
    return FakeTextEmbedding.constructed


def _settings(**values: Any) -> MemorySettings:
    """Build settings from explicit values, ignoring any .env file."""
    return MemorySettings(_env_file=None, **values)


class TestSelectEmbedder:
    """The chat embedder follows the earlier provider rules."""

    def test_neither_model_nor_base_url_loads_the_default_fastembed_model(
        self, constructed_models: list[dict]
    ) -> None:
        """With no embedding settings, the default local model is loaded and cached."""
        embedder = select_embedder(_settings())

        assert isinstance(embedder, FastEmbedEmbedder)
        assert constructed_models == [
            {
                "model_name": DEFAULT_FASTEMBED_MODEL,
                "cache_dir": str(model_cache_directory()),
            }
        ]
        assert embedder.dimensions == 384

    def test_fastembed_provider_uses_the_model_named_in_its_kwargs(
        self, constructed_models: list[dict]
    ) -> None:
        """The local model name comes from the FastEmbed kwargs, not the endpoint."""
        embedder = select_embedder(
            _settings(
                embedding_provider="fastembed",
                embedding_model="ignored-endpoint-model",
                embedding_base_url="https://endpoint.invalid/v1",
                embedding_fastembed_kwargs={"model_name": "BAAI/bge-small-en-v1.5"},
            )
        )

        assert isinstance(embedder, FastEmbedEmbedder)
        assert constructed_models[0]["model_name"] == "BAAI/bge-small-en-v1.5"

    def test_fastembed_provider_loads_the_named_embedding_model(
        self, constructed_models: list[dict]
    ) -> None:
        """Without an endpoint, the embedding model setting names the local model."""
        select_embedder(
            _settings(
                embedding_provider="fastembed",
                embedding_model="BAAI/bge-small-en-v1.5",
            )
        )

        assert constructed_models[0]["model_name"] == "BAAI/bge-small-en-v1.5"

    @pytest.mark.parametrize(
        "values",
        [
            pytest.param({"embedding_model": "endpoint-model"}, id="model-only"),
            pytest.param(
                {"embedding_base_url": "https://endpoint.invalid/v1"},
                id="base-url-only",
            ),
            pytest.param(
                {"embedding_provider": "endpoint", "embedding_model": "m"},
                id="endpoint-provider-without-base-url",
            ),
        ],
    )
    def test_refuses_an_incomplete_endpoint_and_names_both_variables(
        self, values: dict[str, Any], constructed_models: list[dict]
    ) -> None:
        """Setting only one endpoint variable is an error, and no model loads."""
        with pytest.raises(ConfigurationError) as excinfo:
            select_embedder(_settings(**values))

        assert "MEMORY_EMBEDDING_MODEL" in excinfo.value.message
        assert "MEMORY_EMBEDDING_BASE_URL" in excinfo.value.message
        assert constructed_models == []

    def test_both_endpoint_variables_select_the_endpoint(
        self, constructed_models: list[dict]
    ) -> None:
        """Model and base URL together select the endpoint, not the local model."""
        embedder = select_embedder(
            _settings(
                embedding_model="endpoint-model",
                embedding_base_url="https://endpoint.invalid/v1",
                embedding_dimensions=768,
            )
        )

        assert isinstance(embedder, EndpointEmbedder)
        assert constructed_models == []

    def test_endpoint_without_dimensions_is_refused(
        self, constructed_models: list[dict]
    ) -> None:
        """An endpoint needs its vector width, because nothing is loaded to read it."""
        with pytest.raises(ConfigurationError, match="embedding_dimensions"):
            select_embedder(
                _settings(
                    embedding_model="endpoint-model",
                    embedding_base_url="https://endpoint.invalid/v1",
                )
            )
