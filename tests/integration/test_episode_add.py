"""Verify that episode submission stores a pending task through the client."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.errors import (
    ConfigurationError,
    IdempotencyConflictError,
    InvalidRequestError,
)
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import recording_path


class StubEmbedder:
    """Embed text without calling an external model."""

    model_name = "recording-test"
    dimensions = 2

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one fixed vector for each input text."""
        return [[0.0, 1.0] for _ in texts]


class UncalledModel(FunctionModel):
    """Language model that fails if submission attempts to call it."""

    def __init__(self) -> None:
        """Install a responder that rejects calls during submission."""
        super().__init__(self._unexpected, model_name="uncalled")

    async def _unexpected(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        """Fail because submission must not call the language model."""
        raise AssertionError("Submitting an episode must not call the model")


class TestEpisodeAdd:
    """Exercise episode submission through the public memory client."""

    async def test_returns_pending_task_without_model_call(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Return a pending task and unprocessed episode without model work."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="episode-add")
        result = await memory.graph.episode.add(
            graph.uuid, data="Ada works at Initech."
        )

        task = await memory.task.get(result.task.uuid)
        episode = await memory.graph.episode.get(graph.uuid, result.episode.uuid)
        assert result.episode.processed is False
        assert result.episode.content == "Ada works at Initech."
        assert task.status == "pending"
        assert task.type == "graph.add"
        assert episode.processed is False
        assert_artifact(
            recording_path(
                "test_episode_add",
                "test_returns_pending_task_without_model_call",
                kind="artifacts",
            ),
            {"task_status": task.status, "processed": episode.processed},
        )

    @pytest.mark.parametrize("missing", ["llm", "embedder"])
    async def test_raises_configuration_error_without_llm_or_embedder(
        self,
        memory_factory: Callable[..., Any],
        settings: MemorySettings,
        missing: str,
    ) -> None:
        """Reject missing model configuration before storing the episode."""
        no_models = settings.model_copy(
            update={
                "llm_model": None,
                "llm_small_model": None,
                "embedding_provider": None,
            }
        )
        memory = await memory_factory(
            llm=None if missing == "llm" else UncalledModel(),
            embedder=None if missing == "embedder" else StubEmbedder(),
            settings=no_models,
            run_worker=False,
        )
        graph = await memory.graph.create(graph_id=f"episode-missing-{missing}")

        with pytest.raises(ConfigurationError):
            await memory.graph.episode.add(graph.uuid, data="Ada works at Initech.")

        assert (await memory.graph.episode.list(graph.uuid)).items == []
        assert (await memory.task.list()).items == []
        assert_artifact(
            recording_path(
                "test_episode_add",
                "test_raises_configuration_error_without_llm_or_embedder",
                kind="artifacts",
            ),
            {"missing_component_rejected": True},
        )

    async def test_same_idempotency_key_returns_same_episode(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A repeated request returns its original episode and task."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="episode-idempotency")
        arguments = {
            "data": "Ada works at Initech.",
            "idempotency_key": "key-1",
        }
        first = await memory.graph.episode.add(graph.uuid, **arguments)
        second = await memory.graph.episode.add(graph.uuid, **arguments)

        assert second.episode.uuid == first.episode.uuid
        assert second.task.uuid == first.task.uuid
        assert second.episode.content == first.episode.content
        assert_artifact(
            recording_path(
                "test_episode_add",
                "test_same_idempotency_key_returns_same_episode",
                kind="artifacts",
            ),
            {"same_episode": second.episode.uuid == first.episode.uuid},
        )

    async def test_same_key_with_other_body_raises_idempotency_conflict(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Reject a request that changes the content for an existing key."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="episode-conflict")
        await memory.graph.episode.add(
            graph.uuid, data="First statement.", idempotency_key="key-2"
        )

        with pytest.raises(IdempotencyConflictError):
            await memory.graph.episode.add(
                graph.uuid, data="Second statement.", idempotency_key="key-2"
            )
        assert_artifact(
            recording_path(
                "test_episode_add",
                "test_same_key_with_other_body_raises_idempotency_conflict",
                kind="artifacts",
            ),
            {"conflict_rejected": True},
        )

    @pytest.mark.parametrize(
        "document_id", ["", " ", "a/b", "a?b", "a#b", "a\nb", "x" * 101]
    )
    async def test_rejects_invalid_document_id(
        self,
        memory_factory: Callable[..., Any],
        document_id: str,
    ) -> None:
        """Reject blank, reserved, control and oversized document ids."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="episode-document-id")

        with pytest.raises(InvalidRequestError):
            await memory.graph.episode.add(
                graph.uuid, data="Ada works at Initech.", document_id=document_id
            )
        assert_artifact(
            recording_path(
                "test_episode_add", "test_rejects_invalid_document_id", kind="artifacts"
            ),
            {"invalid_document_id_rejected": True},
        )

    @pytest.mark.parametrize(
        "arguments",
        [
            {"reference_time": datetime.now(UTC).replace(tzinfo=None)},
            {"data": "x" * 10001},
        ],
    )
    async def test_rejects_naive_reference_time_and_oversized_data(
        self,
        memory_factory: Callable[..., Any],
        arguments: dict[str, Any],
    ) -> None:
        """Reject naive reference times and content over ten thousand chars."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="episode-boundary")

        with pytest.raises(InvalidRequestError):
            await memory.graph.episode.add(
                graph.uuid,
                **({"data": "Ada works at Initech."} | arguments),
            )
        assert_artifact(
            recording_path(
                "test_episode_add",
                "test_rejects_naive_reference_time_and_oversized_data",
                kind="artifacts",
            ),
            {"invalid_boundary_input_rejected": True},
        )
