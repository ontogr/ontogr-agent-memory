"""Embedder selection and the FastEmbed model loading it performs."""

import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.inference import embedders
from ontogr_mem.inference.embedders import (
    DEFAULT_FASTEMBED_MODEL,
    FastEmbedEmbedder,
    fastembed_model_name,
    select_embedder,
)
from ontogr_mem.inference.endpoint import EndpointEmbedder
from ontogr_mem.paths import model_cache_directory
from ontogr_mem.settings import MemorySettings


class FakeVector:
    """Vector returned by the fake model, converted the way FastEmbed's arrays are."""

    def __init__(self, values: list[float]) -> None:
        """Keep the components."""
        self._values = values

    def astype(self, _dtype: type) -> "FakeVector":
        """Return the same components."""
        return self

    def tolist(self) -> list[float]:
        """Return the components as a list."""
        return list(self._values)


class FakeTextEmbedding:
    """Stand-in for FastEmbed's model that records its options and every encode call."""

    constructed: list[dict[str, Any]] = []
    encoded: list[tuple[str, list[str]]] = []

    def __init__(self, **options: Any) -> None:
        """Record the constructor options and report a fixed vector width."""
        FakeTextEmbedding.constructed.append(options)
        self.model_name = options.get("model_name", DEFAULT_FASTEMBED_MODEL)
        self.embedding_size = 384

    def passage_embed(self, texts: list[str], **_options: Any) -> list[FakeVector]:
        """Record a passage call and return one vector per text."""
        FakeTextEmbedding.encoded.append(("passage", list(texts)))
        return [FakeVector([1.0, 0.0, 0.0]) for _ in texts]

    def query_embed(self, texts: list[str], **_options: Any) -> list[FakeVector]:
        """Record a query call and return one vector per text."""
        FakeTextEmbedding.encoded.append(("query", list(texts)))
        return [FakeVector([0.0, 1.0, 0.0]) for _ in texts]

    @staticmethod
    def list_supported_models() -> list[dict[str, str]]:
        """Describe the one model that the cache probe tests look up."""
        return [{"model": "Example/Small", "hf": "example/small"}]


class FakeOpenAI:
    """Stand-in for the OpenAI client that answers the dimension probe."""

    reply: list[Any] = []

    def __init__(self, **_options: Any) -> None:
        """Expose the embeddings resource with the configured reply."""
        self.organization: str | None = "ambient"
        self.project: str | None = "ambient"
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, **_request: Any) -> SimpleNamespace:
        """Return the configured reply as an embeddings response."""
        return SimpleNamespace(data=FakeOpenAI.reply)

    def close(self) -> None:
        """Do nothing, because the fake holds no connection."""


@pytest.fixture
def constructed_models(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list:
    """Replace the FastEmbed module with a recorder and use an isolated cache."""
    FakeTextEmbedding.constructed = []
    FakeTextEmbedding.encoded = []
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
                "providers": ["CPUExecutionProvider"],
                "lazy_load": False,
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

    def test_endpoint_width_is_read_from_the_probe_reply(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without MEMORY_EMBEDDING_DIMENSIONS, the probe vector sets the width."""
        monkeypatch.setattr(embedders, "OpenAI", FakeOpenAI)
        FakeOpenAI.reply = [SimpleNamespace(embedding=[0.1, 0.2, 0.3])]

        embedder = select_embedder(
            _settings(
                embedding_model="endpoint-model",
                embedding_base_url="https://endpoint.invalid/v1",
            )
        )

        assert isinstance(embedder, EndpointEmbedder)
        assert embedder.dimensions == 3

    def test_endpoint_reply_without_a_vector_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A probe reply with no vector names the dimensions setting as the fix."""
        monkeypatch.setattr(embedders, "OpenAI", FakeOpenAI)
        FakeOpenAI.reply = []

        with pytest.raises(ConfigurationError, match="MEMORY_EMBEDDING_DIMENSIONS"):
            select_embedder(
                _settings(
                    embedding_model="endpoint-model",
                    embedding_base_url="https://endpoint.invalid/v1",
                )
            )


class TestTaskFormatting:
    """Queries and stored passages reach FastEmbed with their model's prefixes."""

    @pytest.mark.parametrize(
        "model_name",
        ["nomic-ai/nomic-embed-text-v1.5", "NOMIC-AI/NOMIC-EMBED-TEXT-V1.5"],
    )
    async def test_passages_and_queries_get_their_own_prefix(
        self, model_name: str, constructed_models: list[dict]
    ) -> None:
        """Stored passages use the document prefix and searches use the query prefix."""
        embedder = FastEmbedEmbedder(model_name=model_name)

        passage = await embedder.embed(["stored note"])
        query = await embedder.embed_query("find note")

        assert FakeTextEmbedding.encoded == [
            ("passage", ["search_document: stored note"]),
            ("query", ["search_query: find note"]),
        ]
        assert passage == [[1.0, 0.0, 0.0]]
        assert query == [0.0, 1.0, 0.0]

    async def test_model_without_a_profile_receives_the_raw_text(
        self, constructed_models: list[dict]
    ) -> None:
        """Text for a model with no prefixes is passed to FastEmbed unchanged."""
        embedder = FastEmbedEmbedder()

        await embedder.embed(["stored note"])
        await embedder.embed_query("find note")

        assert FakeTextEmbedding.encoded == [
            ("passage", ["stored note"]),
            ("query", ["find note"]),
        ]


class TestFastEmbedExecutionOptions:
    """Execution provider options are checked before the model loads."""

    @pytest.mark.parametrize(
        "options",
        [
            pytest.param(
                {"cuda": True, "providers": ["CPUExecutionProvider"]},
                id="cuda-and-providers",
            ),
            pytest.param(
                {"cuda": False, "providers": ["CUDAExecutionProvider"]},
                id="cuda-off-with-cuda-provider",
            ),
            pytest.param(
                {"providers": ["CPUExecutionProvider", "CUDAExecutionProvider"]},
                id="cuda-not-first",
            ),
            pytest.param(
                {"providers": ["TensorrtExecutionProvider"]},
                id="unsupported-provider",
            ),
            pytest.param({"providers": []}, id="empty-providers"),
            pytest.param({"lazy_load": True}, id="lazy-load"),
            pytest.param({"cuda": "yes"}, id="cuda-not-boolean"),
        ],
    )
    def test_refuses_invalid_options(
        self, options: dict[str, Any], constructed_models: list[dict]
    ) -> None:
        """An invalid option raises before FastEmbed is constructed."""
        with pytest.raises(ConfigurationError):
            FastEmbedEmbedder(kwargs=options)

        assert constructed_models == []

    def test_cuda_request_needs_cuda_in_onnxruntime(
        self, monkeypatch: pytest.MonkeyPatch, constructed_models: list[dict]
    ) -> None:
        """Requesting CUDA fails when ONNX Runtime offers only the CPU provider."""
        onnxruntime = types.ModuleType("onnxruntime")
        onnxruntime.get_available_providers = lambda: ["CPUExecutionProvider"]
        monkeypatch.setitem(sys.modules, "onnxruntime", onnxruntime)

        with pytest.raises(ConfigurationError, match="CUDAExecutionProvider"):
            FastEmbedEmbedder(kwargs={"cuda": True})

        assert constructed_models == []


class TestFastEmbedModelName:
    """The local model name follows the same rules for chat, warm and the probe."""

    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            pytest.param({}, DEFAULT_FASTEMBED_MODEL, id="default"),
            pytest.param(
                {"embedding_model": "local/model"},
                "local/model",
                id="embedding-model-without-endpoint",
            ),
            pytest.param(
                {
                    "embedding_model": "endpoint-model",
                    "embedding_base_url": "https://endpoint.invalid/v1",
                },
                DEFAULT_FASTEMBED_MODEL,
                id="endpoint-model-is-not-local",
            ),
            pytest.param(
                {
                    "embedding_model": "local/model",
                    "embedding_fastembed_kwargs": {"model_name": "kwargs/model"},
                },
                "kwargs/model",
                id="fastembed-option-wins",
            ),
        ],
    )
    def test_names_the_local_model(self, values: dict[str, Any], expected: str) -> None:
        """The FastEmbed option, then the endpoint-free model setting, then default."""
        settings = _settings(embedding_provider="fastembed", **values)

        assert fastembed_model_name(settings) == expected
