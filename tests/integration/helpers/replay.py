"""Recorded embedder and language model responses for integration tests.

Replay is the default. A missing recording fails with an ``AssertionError`` that
names the fixture file, so the flaky rerun marker does not repeat the test. Set
``MEMORY_TEST_RECORD=1`` to call the configured endpoint and write recordings.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter
from pydantic_ai import models as ai_models
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.inference.embedders import EmbedderFactory
from ontogr_mem.inference.language_models import LanguageModelFactory
from ontogr_mem.inference.ports import CrossEncoder, Embedder
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings


_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
_MESSAGE_ADAPTER = TypeAdapter(ModelMessage)
_RESPONSE_ADAPTER = TypeAdapter(ModelResponse)

# Fields that the framework or the transport fills in at request time. They differ
# between a recording and a replay even when the request is the same.
_VOLATILE_KEYS = frozenset(
    {
        "canonical_system",
        "conversation_id",
        "cost",
        "failed_attempts",
        "finish_reason",
        "history_digest",
        "metadata",
        "model_id",
        "model_name",
        "native_tool_calls",
        "otel_message_parts",
        "provider_details",
        "provider_name",
        "provider_response_id",
        "provider_url",
        "run_id",
        "state",
        "timestamp",
        "usage",
    }
)


def recording_path(module: str, test: str, *, kind: str = "recordings") -> Path:
    """Return the fixture path for one test's recordings or artifacts.

    Args:
        module: Name of the test module, without the ``.py`` suffix.
        test: Name of the test.
        kind: Fixture directory, ``recordings`` or ``artifacts``.
    """
    return _FIXTURES / kind / module / f"{test}.json"


def _is_recording() -> bool:
    """Report whether the current run may write new recordings."""
    return os.getenv("MEMORY_TEST_RECORD") == "1"


def _canonical(value: Any) -> Any:
    """Return a copy without fields that change between runs."""
    if isinstance(value, dict):
        return {
            key: _canonical(item)
            for key, item in value.items()
            if key not in _VOLATILE_KEYS
        }
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    return value


def _key(request: Any) -> str:
    """Return the SHA-256 key of a canonical JSON request."""
    text = json.dumps(
        _canonical(request), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    """Read a recording file, or return an empty one in record mode."""
    if not path.exists():
        if not _is_recording():
            raise AssertionError(f"missing recording file: {path}")
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise AssertionError(f"recording file is not an object: {path}")
    return data


def _write(path: Path, data: dict[str, Any]) -> None:
    """Write all recordings for one test back to its fixture file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        current = _load(path)
        current.update(data)
        data = current
    path.write_text(
        json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _tool_dict(tool: ToolDefinition) -> dict[str, Any]:
    """Return the stable fields of a tool definition for a request key."""
    return {
        "name": tool.name,
        "description": tool.description,
        "parameters_json_schema": tool.parameters_json_schema,
        "outer_typed_dict_key": tool.outer_typed_dict_key,
    }


class RecordedEmbedder:
    """Embedder that replays recorded vectors, or records them on request."""

    model_name: str
    dimensions: int

    def __init__(
        self,
        path: Path,
        *,
        dimensions: int | None = None,
        model_name: str = "recorded",
        live: Embedder | None = None,
    ) -> None:
        """Load the recording file for this embedder.

        Args:
            path: Recording file that holds vectors by request key.
            dimensions: Length of the recorded vectors.
            model_name: Name recorded for the graph that uses this embedder.
            live: Embedder called in record mode. Built from settings when omitted.
        """
        self._path = Path(path)
        self._live = live
        self._data: dict[str, Any] = _load(self._path)
        recorded_dimensions = next(
            (
                len(value[0])
                for value in self._data.values()
                if isinstance(value, list)
                and value
                and isinstance(value[0], list)
                and value[0]
                and all(isinstance(item, (int, float)) for item in value[0])
            ),
            None,
        )
        configured_dimensions = MemorySettings().embedding_dimensions
        self.dimensions = (
            dimensions or recorded_dimensions or configured_dimensions or 0
        )
        if self.dimensions < 1:
            raise AssertionError(
                f"missing embedding dimensions for recording file: {self._path}"
            )
        self.model_name = model_name

    async def embed_query(self, text: str) -> list[float]:
        """Return the recorded vector for a query, keyed like a one-text embed."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return recorded vectors for the texts, or record them once."""
        key = _key(texts)
        if key in self._data:
            return [list(vector) for vector in self._data[key]]
        if not _is_recording():
            raise AssertionError(f"missing recording {key} in {self._path}")
        live = (
            self._live
            if self._live is not None
            else EmbedderFactory.build(MemorySettings())
        )
        vectors = [
            [float(value) for value in vector] for vector in await live.embed(texts)
        ]
        self._data[key] = vectors
        _write(self._path, self._data)
        return vectors


class RecordedModel(FunctionModel):
    """Language model that replays recorded responses, or records them on request."""

    def __init__(
        self,
        path: Path,
        *,
        model_name: str = "recorded",
        live: Model | None = None,
    ) -> None:
        """Load the recording file for this model.

        Args:
            path: Recording file that holds responses by request key.
            model_name: Name reported to ``pydantic_ai`` for this model.
            live: Model called in record mode. Built from settings when omitted.
        """
        self._path = Path(path)
        self._live_model = live
        self._data: dict[str, Any] = _load(self._path)
        self.request_count: int = 0
        super().__init__(self._respond, model_name=model_name)

    async def _respond(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        """Return the recorded response for a request, or record a new one."""
        self.request_count += 1
        request = {
            "messages": [
                _MESSAGE_ADAPTER.dump_python(message, mode="json")
                for message in messages
            ],
            "output_tools": [_tool_dict(tool) for tool in info.output_tools],
            "function_tools": [_tool_dict(tool) for tool in info.function_tools],
            "allow_text_output": info.allow_text_output,
        }
        key = _key(request)
        if key in self._data:
            return _RESPONSE_ADAPTER.validate_python(self._data[key])
        if not _is_recording():
            raise AssertionError(f"missing recording {key} in {self._path}")
        model = self._live_model or LanguageModelFactory.build(MemorySettings())
        with ai_models.override_allow_model_requests(True):
            response = await model.request(
                messages, info.model_settings, info.model_request_parameters
            )
        self._data[key] = _canonical(
            _RESPONSE_ADAPTER.dump_python(response, mode="json")
        )
        _write(self._path, self._data)
        return response


class RecordedCrossEncoder:
    """Cross encoder that replays scores, or records them on request."""

    def __init__(self, path: Path, *, live: CrossEncoder | None = None) -> None:
        """Keep the recording path and an optional live encoder for record mode.

        Args:
            path: Recording file that holds scores by request key.
            live: Encoder called in record mode. Built from settings when omitted.
        """
        self._path = Path(path)
        self._live = live
        self._data: dict[str, list[float]] | None = None

    def _scores(self) -> dict[str, list[float]]:
        """Load the recording file when scores are first needed."""
        if self._data is None:
            self._data = _load(self._path)
        return self._data

    async def rank(self, query: str, passages: list[str]) -> list[float]:
        """Return recorded scores, or record them once from the live encoder."""
        request = {"query": query, "passages": list(passages)}
        key = _key(request)
        scores = self._scores()
        if key in scores:
            return list(scores[key])
        if not _is_recording():
            raise AssertionError(f"missing recording {key} in {self._path}")
        live = self._live or ServiceBootstrap(MemorySettings()).models().cross_encoder
        if live is None:
            raise ConfigurationError("A reranker model is required to record scores.")
        values = [float(value) for value in await live.rank(query, passages)]
        scores[key] = values
        _write(self._path, scores)
        return values
