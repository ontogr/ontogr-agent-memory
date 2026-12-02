"""Verify that each source connector's output is accepted by the memory client."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.ingestion.connectors import (
    ChatConnector,
    ChatMessage,
    DocumentConnector,
    DocumentInput,
    EventConnector,
    EventInput,
    RecordConnector,
    RecordFactMapping,
    RecordInput,
    ToolOutputConnector,
    ToolOutputInput,
)
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import recording_path


_REFERENCE_TIME = datetime(2025, 3, 15, 12, tzinfo=UTC)


class StubEmbedder:
    """Embed text without calling an external model."""

    model_name = "connector-test"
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
        raise AssertionError("Submitting a connector output must not call the model")


def _no_model_settings(settings: MemorySettings) -> MemorySettings:
    """Return settings that configure no language model."""
    return settings.model_copy(
        update={
            "llm_model": None,
            "llm_small_model": None,
            "embedding_provider": None,
        }
    )


class TestSourceConnectors:
    """Exercise each connector's output through the public memory client."""

    async def test_chat_message_is_stored_as_message_episode(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Store a chat message with its speaker, session and reference time."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="connector-chat")
        submission = ChatConnector().build(
            ChatMessage(
                message_id="msg-1",
                session_id="session-1",
                author_id="user-1",
                author_name="Ada",
                text="Ada joined Initech.",
                sent_at=_REFERENCE_TIME,
            )
        )

        result = await memory.graph.episode.add(graph.uuid, **submission)

        episode = result.episode
        assert episode.source == "message"
        assert episode.speaker == "Ada"
        assert episode.content == "Ada joined Initech."
        assert episode.source_description == "session session-1"
        assert episode.metadata == {"session_id": "session-1"}
        assert episode.reference_time == _REFERENCE_TIME
        assert_artifact(
            recording_path(
                "test_source_connectors",
                "test_chat_message_is_stored_as_message_episode",
                kind="artifacts",
            ),
            {"source": episode.source, "speaker": episode.speaker},
        )

    async def test_document_is_stored_as_document_version(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Store a document version and a pending document task."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="connector-document")
        submission = DocumentConnector().build(
            DocumentInput(
                uri="file:///notes/ada.md",
                text="# Ada\n\nAda works at Initech.",
                mtime=_REFERENCE_TIME,
                title="Ada notes",
            )
        )

        result = await memory.graph.document.add(graph.uuid, **submission)

        task = await memory.task.get(result.task.uuid)
        assert result.version == 1
        assert task.status == "pending"
        assert task.type == "graph.document.add"
        assert_artifact(
            recording_path(
                "test_source_connectors",
                "test_document_is_stored_as_document_version",
                kind="artifacts",
            ),
            {"version": result.version, "task_status": task.status},
        )

    async def test_tool_output_is_stored_as_text_episode(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Store a tool result with the tool named and its arguments as metadata."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="connector-tool")
        submission = ToolOutputConnector().build(
            ToolOutputInput(
                call_id="call-7",
                tool_name="search_web",
                output="Initech was founded in 1990.",
                run_at=_REFERENCE_TIME,
                args={"limit": 3},
            )
        )

        result = await memory.graph.episode.add(graph.uuid, **submission)

        episode = result.episode
        assert episode.source == "text"
        assert episode.content == "Initech was founded in 1990."
        assert episode.source_description == "tool search_web"
        assert episode.metadata == {"limit": 3}
        assert_artifact(
            recording_path(
                "test_source_connectors",
                "test_tool_output_is_stored_as_text_episode",
                kind="artifacts",
            ),
            {"source": episode.source, "metadata": episode.metadata},
        )

    async def test_event_is_stored_as_json_episode_at_event_time(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Store a provider event as json content dated by the event time."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="connector-event")
        submission = EventConnector().build(
            EventInput(
                provider="billing",
                event_id="evt-9",
                event_time=_REFERENCE_TIME,
                payload={"type": "invoice.paid", "amount": 12},
            )
        )

        result = await memory.graph.episode.add(graph.uuid, **submission)

        episode = result.episode
        assert episode.source == "json"
        assert episode.content == '{"amount": 12, "type": "invoice.paid"}'
        assert episode.reference_time == _REFERENCE_TIME
        assert_artifact(
            recording_path(
                "test_source_connectors",
                "test_event_is_stored_as_json_episode_at_event_time",
                kind="artifacts",
            ),
            {"source": episode.source, "content": episode.content},
        )

    async def test_record_is_stored_as_json_episode(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Store a table row as json content tagged with its table."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="connector-record")
        submission = RecordConnector().build(
            RecordInput(
                system="crm",
                table="accounts",
                primary_key="acct-1",
                row={"name": "Initech", "tier": "gold"},
                updated_at=_REFERENCE_TIME,
            )
        )

        result = await memory.graph.episode.add(graph.uuid, **submission)

        episode = result.episode
        assert episode.source == "json"
        assert episode.content == '{"name": "Initech", "tier": "gold"}'
        assert episode.metadata == {"table": "accounts"}
        assert episode.reference_time == _REFERENCE_TIME
        assert_artifact(
            recording_path(
                "test_source_connectors",
                "test_record_is_stored_as_json_episode",
                kind="artifacts",
            ),
            {"source": episode.source, "content": episode.content},
        )

    async def test_repeated_record_returns_first_episode(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Submitting the same row and update time again reuses the first write."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="connector-record-repeat")
        submission = RecordConnector().build(
            RecordInput(
                system="crm",
                table="accounts",
                primary_key="acct-1",
                row={"name": "Initech", "tier": "gold"},
                updated_at=_REFERENCE_TIME,
            )
        )
        first = await memory.graph.episode.add(graph.uuid, **submission)

        repeated = await memory.graph.episode.add(graph.uuid, **submission)

        assert repeated.episode.uuid == first.episode.uuid
        assert repeated.task.uuid == first.task.uuid
        assert_artifact(
            recording_path(
                "test_source_connectors",
                "test_repeated_record_returns_first_episode",
                kind="artifacts",
            ),
            {"same_episode": repeated.episode.uuid == first.episode.uuid},
        )

    async def test_changed_record_supersedes_earlier_host_fact(
        self, memory_factory: Callable[..., Any], settings: MemorySettings
    ) -> None:
        """Ending the earlier fact after a row change leaves only the new value."""
        memory = await memory_factory(
            llm=None,
            embedder=StubEmbedder(),
            settings=_no_model_settings(settings),
        )
        graph = await memory.graph.create(graph_id="connector-record-change")
        mapping = RecordFactMapping(
            subject_column="name",
            subject_type="organization",
            predicate="HAS_TIER",
            object_column="tier",
            object_type="tier",
        )
        first = await memory.graph.episode.add(
            graph.uuid,
            **RecordConnector().build(
                RecordInput(
                    system="crm",
                    table="accounts",
                    primary_key="acct-1",
                    row={"name": "Initech", "tier": "gold"},
                    updated_at=_REFERENCE_TIME,
                    mapping=mapping,
                )
            ),
        )
        first_done = await memory.task.wait(first.task.uuid, timeout=30)
        [gold] = [
            edge
            for edge in (await memory.graph.edge.list(graph.uuid)).items
            if edge.name == "HAS_TIER"
        ]

        changed_at = _REFERENCE_TIME + timedelta(days=1)
        changed = await memory.graph.episode.add(
            graph.uuid,
            **RecordConnector().build(
                RecordInput(
                    system="crm",
                    table="accounts",
                    primary_key="acct-1",
                    row={"name": "Initech", "tier": "platinum"},
                    updated_at=changed_at,
                    mapping=mapping,
                )
            ),
        )
        changed_done = await memory.task.wait(changed.task.uuid, timeout=30)
        ended = await memory.graph.edge.invalidate(
            graph.uuid,
            gold.uuid,
            invalid_at=changed_at,
            reason="Account tier changed",
        )
        ended_done = await memory.task.wait(ended.uuid, timeout=30)

        edges = (await memory.graph.edge.list(graph.uuid)).items
        tiers = sorted(
            edge.target_node_name for edge in edges if edge.name == "HAS_TIER"
        )
        assert first_done.status == "succeeded", first_done.error
        assert changed_done.status == "succeeded", changed_done.error
        assert ended_done.status == "succeeded", ended_done.error
        assert changed.episode.uuid != first.episode.uuid
        assert tiers == ["platinum"]
        assert_artifact(
            recording_path(
                "test_source_connectors",
                "test_changed_record_supersedes_earlier_host_fact",
                kind="artifacts",
            ),
            {"status": changed_done.status, "current_tiers": tiers},
        )

    async def test_new_version_of_same_uri_increments_version(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A changed file keeps its document identity and adds a version."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="connector-document-version")
        first = await memory.graph.document.add(
            graph.uuid,
            **DocumentConnector().build(
                DocumentInput(
                    uri="file:///notes/ada.md",
                    text="Ada works at Initech.",
                    mtime=_REFERENCE_TIME,
                )
            ),
        )

        second = await memory.graph.document.add(
            graph.uuid,
            **DocumentConnector().build(
                DocumentInput(
                    uri="file:///notes/ada.md",
                    text="Ada works at Globex.",
                    mtime=_REFERENCE_TIME + timedelta(days=1),
                )
            ),
        )

        assert first.version == 1
        assert second.version == 2
        assert_artifact(
            recording_path(
                "test_source_connectors",
                "test_new_version_of_same_uri_increments_version",
                kind="artifacts",
            ),
            {"versions": [first.version, second.version]},
        )

    async def test_event_key_order_does_not_change_the_episode(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Payloads that differ only in key order are the same event write."""
        memory = await memory_factory(
            llm=UncalledModel(), embedder=StubEmbedder(), run_worker=False
        )
        graph = await memory.graph.create(graph_id="connector-event-order")
        first = await memory.graph.episode.add(
            graph.uuid,
            **EventConnector().build(
                EventInput(
                    provider="billing",
                    event_id="evt-10",
                    event_time=_REFERENCE_TIME,
                    payload={"type": "invoice.paid", "amount": 12},
                )
            ),
        )

        reordered = await memory.graph.episode.add(
            graph.uuid,
            **EventConnector().build(
                EventInput(
                    provider="billing",
                    event_id="evt-10",
                    event_time=_REFERENCE_TIME,
                    payload={"amount": 12, "type": "invoice.paid"},
                )
            ),
        )

        assert reordered.episode.uuid == first.episode.uuid
        assert_artifact(
            recording_path(
                "test_source_connectors",
                "test_event_key_order_does_not_change_the_episode",
                kind="artifacts",
            ),
            {"same_episode": reordered.episode.uuid == first.episode.uuid},
        )
