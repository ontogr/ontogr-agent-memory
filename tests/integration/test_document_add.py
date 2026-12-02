"""Verify document submission stores a pending task through the client."""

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
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import recording_path


_REFERENCE_TIME = datetime(2025, 3, 15, 12, tzinfo=UTC)


class StubEmbedder:
    """Embed text without calling an external model."""

    model_name = "document-test"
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
        raise AssertionError("Submitting a document must not call the model")


class TestDocumentAdd:
    """Exercise document submission through the public memory client."""

    async def test_returns_pending_task_without_model_call(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Return a document row and pending task without model work."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="document-add")
        result = await memory.graph.document.add(
            graph.uuid,
            data="Ada works at Initech.",
            document_id="demo-doc",
            title="Demo report",
            reference_time=_REFERENCE_TIME,
        )

        task = await memory.task.get(result.task.uuid)
        assert result.version == 1
        assert task.status == "pending"
        assert task.type == "graph.document.add"
        assert_artifact(
            recording_path(
                "test_document_add",
                "test_returns_pending_task_without_model_call",
                kind="artifacts",
            ),
            {"task_status": task.status, "version": result.version},
        )

    async def test_same_key_returns_same_document_and_other_body_raises_conflict(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A repeated request returns its first document and rejects a changed body."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="document-idempotency")
        arguments = {
            "data": "Ada works at Initech.",
            "document_id": "demo-doc",
            "title": "Demo report",
            "reference_time": _REFERENCE_TIME,
            "idempotency_key": "doc-key-1",
        }
        first = await memory.graph.document.add(graph.uuid, **arguments)
        second = await memory.graph.document.add(graph.uuid, **arguments)

        assert second.document_uuid == first.document_uuid
        assert second.version == first.version
        assert second.task.uuid == first.task.uuid
        with pytest.raises(IdempotencyConflictError):
            await memory.graph.document.add(
                graph.uuid,
                **{**arguments, "data": "A different document body."},
            )
        assert_artifact(
            recording_path(
                "test_document_add",
                "test_same_key_returns_same_document_and_other_body_raises_conflict",
                kind="artifacts",
            ),
            {"same_document": second.document_uuid == first.document_uuid},
        )

    @pytest.mark.parametrize(
        "arguments",
        [
            {"document_id": ""},
            {"document_id": " "},
            {"document_id": "a/b"},
            {"document_id": "a?b"},
            {"document_id": "a#b"},
            {"document_id": "a\nb"},
            {"document_id": "x" * 101},
            {"data": "x" * 1_000_001},
            {"metadata": {"bad-key": "value"}},
            {"metadata": {"ok": []}},
            {"metadata": {f"key{index}": "value" for index in range(11)}},
        ],
    )
    async def test_rejects_invalid_document_id_oversized_data_and_bad_metadata(
        self, memory_factory: Callable[..., Any], arguments: dict[str, Any]
    ) -> None:
        """Reject invalid document ids, oversized text and malformed metadata."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="document-boundary")

        with pytest.raises(InvalidRequestError):
            await memory.graph.document.add(
                graph.uuid,
                **(
                    {
                        "data": "Ada works at Initech.",
                        "document_id": "demo-doc",
                    }
                    | arguments
                ),
            )
        assert_artifact(
            recording_path(
                "test_document_add",
                "test_rejects_invalid_document_id_oversized_data_and_bad_metadata",
                kind="artifacts",
            ),
            {"invalid_document_input_rejected": True},
        )

    async def test_second_add_same_document_id_increments_version_and_links_supersedes(
        self,
        memory_factory: Callable[..., Any],
        settings: MemorySettings,
        tenant: str,
    ) -> None:
        """A later version links to the greatest earlier version of the document."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="document-version")
        first = await memory.graph.document.add(
            graph.uuid, data="First edition.", document_id="versioned-doc"
        )
        second = await memory.graph.document.add(
            graph.uuid, data="Second edition.", document_id="versioned-doc"
        )
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            versions = await memory_store.read(
                lambda transaction: transaction.find_document_versions(
                    tenant, graph.uuid, "versioned-doc"
                )
            )
        finally:
            await memory_store.close()

        assert first.version == 1
        assert second.version == 2
        assert [row.version for row in versions] == [1, 2]
        assert versions[1].supersedes_uuid == first.document_uuid
        assert_artifact(
            recording_path(
                "test_document_add",
                "test_second_add_same_document_id_increments_version_and_links_supersedes",
                kind="artifacts",
            ),
            {"version": second.version, "supersedes_first": True},
        )

    @pytest.mark.parametrize("missing", ["llm", "embedder"])
    async def test_raises_configuration_error_without_llm_or_embedder(
        self,
        memory_factory: Callable[..., Any],
        settings: MemorySettings,
        missing: str,
    ) -> None:
        """Reject missing model configuration before storing the document."""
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
        graph = await memory.graph.create(graph_id=f"document-missing-{missing}")

        with pytest.raises(ConfigurationError):
            await memory.graph.document.add(
                graph.uuid, data="Ada works at Initech.", document_id="demo-doc"
            )

        assert (await memory.task.list()).items == []
        assert_artifact(
            recording_path(
                "test_document_add",
                "test_raises_configuration_error_without_llm_or_embedder",
                kind="artifacts",
            ),
            {"missing_component_rejected": True},
        )
