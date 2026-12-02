"""Verify reflection lessons: review states, watermarks, erasure and tenant clear.

The curator and writer models are scripted. A model call is routed by the
agent instructions, so extraction for episodes uses a stub that returns no
entities. The curator cites entries by matching a marker in their text.
"""

import asyncio
import json
import time
from collections.abc import Callable
from typing import Any

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.errors import InvalidRequestError, NotFoundError
from ontogr_mem.evaluation.scripted import FixedEmbedder
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.prompts.reflection import CURATOR_INSTRUCTIONS, WRITER_INSTRUCTIONS
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.database import StateDatabase


_NAME = "Tavi Quellmore"
_ENTRIES_OPEN = "<ENTRIES>"
_ENTRIES_CLOSE = "</ENTRIES>"


class Script:
    """Replies of the scripted curator and writer, changed by each test."""

    def __init__(self) -> None:
        """Start with a curator that proposes nothing and a writer that accepts."""
        self.lessons: list[tuple[str, str]] = []
        self.verdict = "accept"
        self.fail = False
        self.curator_calls = 0
        self.writer_calls = 0


def _prompt_lines(messages: list[ModelMessage]) -> list[str]:
    """Return every line of the request text, in order."""
    lines: list[str] = []
    for message in messages:
        for part in message.parts:
            if isinstance(part.content, str):
                lines.extend(part.content.splitlines())
    return lines


def _entries(messages: list[ModelMessage]) -> list[dict[str, str]]:
    """Read the numbered entries that the curator prompt carries."""
    lines = _prompt_lines(messages)
    start = lines.index(_ENTRIES_OPEN) + 1
    end = lines.index(_ENTRIES_CLOSE)
    return [json.loads(line) for line in lines[start:end]]


def _curate(script: Script, entries: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Propose one lesson for each scripted marker found in an entry."""
    lessons: list[dict[str, Any]] = []
    for text, marker in script.lessons:
        ids = [entry["id"] for entry in entries if marker in entry["text"]]
        if ids:
            lessons.append({"text": text, "entry_ids": ids})
    return lessons


def _stub_args(info: AgentInfo) -> dict[str, Any]:
    """Return empty but schema-valid arguments for the requested output tool."""
    schema = info.output_tools[0].parameters_json_schema
    args: dict[str, Any] = {}
    for name, definition in schema.get("properties", {}).items():
        kind = definition.get("type")
        if kind == "array":
            args[name] = []
        elif kind == "object":
            args[name] = {}
        elif kind == "string":
            args[name] = "done"
        elif kind == "integer":
            args[name] = 0
    return args


def _model(script: Script) -> FunctionModel:
    """Return a model whose replies follow the script for reflection calls."""

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.instructions == CURATOR_INSTRUCTIONS.strip():
            script.curator_calls += 1
            if script.fail:
                raise ModelHTTPError(status_code=500, model_name="scripted")
            args: dict[str, Any] = {"lessons": _curate(script, _entries(messages))}
        elif info.instructions == WRITER_INSTRUCTIONS.strip():
            script.writer_calls += 1
            if script.fail:
                raise ModelHTTPError(status_code=500, model_name="scripted")
            args = {"verdict": script.verdict}
        else:
            args = _stub_args(info)
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=args)]
        )

    return FunctionModel(respond, model_name="reflection-scripted")


async def _episode(
    memory: Any, graph_uuid: str, text: str, session_id: str | None
) -> str:
    """Store one episode, wait for its extraction, and return its identifier."""
    metadata = {} if session_id is None else {"session_id": session_id}
    added = await memory.graph.episode.add(graph_uuid, data=text, metadata=metadata)
    done = await memory.task.wait(added.task.uuid, timeout=30)
    assert done.status == "succeeded"
    return added.episode.uuid


async def _reflect(memory: Any, graph_uuid: str) -> Any:
    """Queue one reflection run and return its finished task."""
    task = await memory.graph.reflect(graph_uuid)
    return await memory.task.wait(task.uuid, timeout=60)


async def _lessons(memory: Any, graph_uuid: str) -> list[Any]:
    """Return every lesson of a graph."""
    return list((await memory.graph.lesson.list(graph_uuid)).items)


def _lesson_rows(settings: MemorySettings, tenant: str) -> dict[str, int]:
    """Count the lesson and watermark rows that a tenant still holds."""
    with StateDatabase(settings) as connection:
        return {
            table: connection.fetch_one(
                f"SELECT COUNT(*) FROM {table} WHERE tenant = ?", (tenant,)
            )[0]
            for table in ("lessons", "reflection_watermarks")
        }


async def _wait_until_removed(memory: Any, uuid: str, timeout: float = 30.0) -> None:
    """Wait until the task record of a clear has been removed."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            await memory.task.get(uuid)
        except NotFoundError:
            return
        if time.monotonic() >= deadline:
            raise AssertionError(f"Task {uuid} was not removed in time")
        await asyncio.sleep(0.05)


class TestReflection:
    """Run reflection through the public client and check the stored lessons."""

    async def test_erasure_removes_lessons_that_cite_or_name_the_person(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Erasing a person deletes lessons citing an erased episode or naming them.

        A lesson that cites a kept episode but repeats the person's name is
        removed too, while a lesson with neither link stays.
        """
        script = Script()
        script.lessons = [
            ("Prefers metric units.", "metric"),
            ("Tavi Quellmore runs the roadmap review.", "Monday"),
            ("The roadmap review happens on Mondays.", "Monday"),
        ]
        memory = await memory_factory(
            llm=_model(script), small_llm=_model(script), embedder=FixedEmbedder()
        )
        graph = await memory.graph.create(graph_id="reflect-erasure")
        await _episode(memory, graph.uuid, f"{_NAME} prefers metric units.", "s1")
        await _episode(memory, graph.uuid, "The team meets on Monday.", "s1")
        node = await memory.graph.node.add(
            graph.uuid, nodes=[NodeInput(name=_NAME)], idempotency_key="reflect-node"
        )
        assert (await memory.task.wait(node.uuid, timeout=30)).status == "succeeded"
        assert (await _reflect(memory, graph.uuid)).status == "succeeded"
        assert len(await _lessons(memory, graph.uuid)) == 3

        listed = await memory.graph.node.list(graph.uuid)
        person = next(item for item in listed.items if item.name == _NAME)
        plan = await memory.privacy.plan_erasure(graph.uuid, node_uuid=person.uuid)
        erasure = await memory.privacy.erase(plan_token=plan.plan_token, actor="ops")
        assert (await memory.task.wait(erasure.uuid, timeout=30)).status == "succeeded"

        remaining = [lesson.text for lesson in await _lessons(memory, graph.uuid)]
        assert remaining == ["The roadmap review happens on Mondays."]

    async def test_pending_lesson_waits_for_review(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A lesson the writer accepts is pending until an operator resolves it."""
        script = Script()
        script.lessons = [("Prefers metric units.", "metric")]
        memory = await memory_factory(
            llm=_model(script), small_llm=_model(script), embedder=FixedEmbedder()
        )
        graph = await memory.graph.create(graph_id="reflect-pending")
        episode = await _episode(memory, graph.uuid, "Lyra prefers metric units.", "s1")

        done = await _reflect(memory, graph.uuid)

        assert done.status == "succeeded"
        (lesson,) = await _lessons(memory, graph.uuid)
        assert lesson.status == "pending"
        assert lesson.source_uuids == [episode]
        assert lesson.session_id == "s1"

    async def test_resolve_accepts_a_pending_lesson_once(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Accepting a pending lesson stores it as accepted and ends the review."""
        script = Script()
        script.lessons = [("Prefers metric units.", "metric")]
        memory = await memory_factory(
            llm=_model(script), small_llm=_model(script), embedder=FixedEmbedder()
        )
        graph = await memory.graph.create(graph_id="reflect-accept")
        await _episode(memory, graph.uuid, "Lyra prefers metric units.", "s1")
        await _reflect(memory, graph.uuid)
        (lesson,) = await _lessons(memory, graph.uuid)

        accepted = await memory.graph.lesson.resolve(
            graph.uuid, lesson.uuid, accept=True
        )

        assert accepted.status == "accepted"
        assert (await _lessons(memory, graph.uuid))[0].status == "accepted"
        with pytest.raises(InvalidRequestError):
            await memory.graph.lesson.resolve(graph.uuid, lesson.uuid, accept=False)

    async def test_auto_accept_stores_lessons_as_accepted(
        self, memory_factory: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With auto accept on, a lesson the writer accepts is stored as accepted."""
        monkeypatch.setenv("MEMORY_CONSOLIDATION_REFLECTION__AUTO_ACCEPT", "true")
        script = Script()
        script.lessons = [("Prefers metric units.", "metric")]
        memory = await memory_factory(
            llm=_model(script), small_llm=_model(script), embedder=FixedEmbedder()
        )
        graph = await memory.graph.create(graph_id="reflect-auto")
        await _episode(memory, graph.uuid, "Lyra prefers metric units.", "s1")

        await _reflect(memory, graph.uuid)

        (lesson,) = await _lessons(memory, graph.uuid)
        assert lesson.status == "accepted"

    async def test_rejected_verdict_stores_the_reason(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A verdict other than accept stores the lesson as rejected with its reason."""
        script = Script()
        script.lessons = [("Lyra said hello once.", "hello")]
        script.verdict = "not_durable"
        memory = await memory_factory(
            llm=_model(script), small_llm=_model(script), embedder=FixedEmbedder()
        )
        graph = await memory.graph.create(graph_id="reflect-rejected")
        await _episode(memory, graph.uuid, "Lyra said hello.", "s1")

        await _reflect(memory, graph.uuid)

        (lesson,) = await _lessons(memory, graph.uuid)
        assert lesson.status == "rejected"
        assert lesson.reason == "not_durable"
        with pytest.raises(InvalidRequestError):
            await memory.graph.lesson.resolve(graph.uuid, lesson.uuid, accept=True)

    async def test_entries_without_session_id_are_not_distilled(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """An episode without a session_id never reaches the curator."""
        script = Script()
        script.lessons = [("Prefers metric units.", "metric")]
        memory = await memory_factory(
            llm=_model(script), small_llm=_model(script), embedder=FixedEmbedder()
        )
        graph = await memory.graph.create(graph_id="reflect-no-session")
        await _episode(memory, graph.uuid, "Lyra prefers metric units.", None)

        done = await _reflect(memory, graph.uuid)

        assert done.status == "succeeded"
        assert script.curator_calls == 0
        assert await _lessons(memory, graph.uuid) == []

    async def test_failed_model_call_leaves_the_watermark_for_a_retry(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A failed call gives a partial task, and the next run retries the session."""
        script = Script()
        script.lessons = [("Prefers metric units.", "metric")]
        script.fail = True
        memory = await memory_factory(
            llm=_model(script), small_llm=_model(script), embedder=FixedEmbedder()
        )
        graph = await memory.graph.create(graph_id="reflect-failed")
        await _episode(memory, graph.uuid, "Lyra prefers metric units.", "s1")

        failed = await _reflect(memory, graph.uuid)

        assert failed.status == "partial"
        assert await _lessons(memory, graph.uuid) == []
        script.fail = False
        retried = await _reflect(memory, graph.uuid)
        assert retried.status == "succeeded"
        assert len(await _lessons(memory, graph.uuid)) == 1

    async def test_second_run_adds_nothing(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Once a session is complete, a later run makes no model call."""
        script = Script()
        script.lessons = [("Prefers metric units.", "metric")]
        memory = await memory_factory(
            llm=_model(script), small_llm=_model(script), embedder=FixedEmbedder()
        )
        graph = await memory.graph.create(graph_id="reflect-twice")
        await _episode(memory, graph.uuid, "Lyra prefers metric units.", "s1")
        await _reflect(memory, graph.uuid)
        before = await _lessons(memory, graph.uuid)
        calls = (script.curator_calls, script.writer_calls)

        done = await _reflect(memory, graph.uuid)

        assert done.status == "succeeded"
        assert (script.curator_calls, script.writer_calls) == calls
        assert await _lessons(memory, graph.uuid) == before

    async def test_without_a_model_the_task_reports_no_model(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Without a language model the run ends with a reason and writes nothing."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="reflect-no-model")

        done = await _reflect(memory, graph.uuid)

        assert done.status == "partial"
        assert done.error is not None
        assert done.error.code == "no_model"
        assert await _lessons(memory, graph.uuid) == []

    async def test_deleting_an_episode_removes_the_lessons_that_cite_it(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Deleting an episode removes every lesson citing it, even with other sources.

        A lesson that cites the deleted episode and another one is removed. A lesson
        that cites only the kept episode stays.
        """
        script = Script()
        script.lessons = [
            ("Prefers metric units.", "metric"),
            ("Reviews the roadmap.", "roadmap"),
            ("Works in the Oslo office.", "Lyra"),
        ]
        memory = await memory_factory(
            llm=_model(script), small_llm=_model(script), embedder=FixedEmbedder()
        )
        graph = await memory.graph.create(graph_id="reflect-episode-delete")
        first = await _episode(memory, graph.uuid, "Lyra prefers metric units.", "s1")
        await _episode(memory, graph.uuid, "Lyra reviews the roadmap.", "s1")
        assert (await _reflect(memory, graph.uuid)).status == "succeeded"
        assert len(await _lessons(memory, graph.uuid)) == 3

        deletion = await memory.graph.episode.delete(graph.uuid, first)
        assert (await memory.task.wait(deletion.uuid, timeout=30)).status == (
            "succeeded"
        )

        remaining = [lesson.text for lesson in await _lessons(memory, graph.uuid)]
        assert remaining == ["Reviews the roadmap."]

    async def test_deleting_a_graph_removes_its_lessons_only(
        self,
        memory_factory: Callable[..., Any],
        settings: MemorySettings,
    ) -> None:
        """Deleting a graph removes its lessons and watermarks, not those of others."""
        script = Script()
        script.lessons = [("Prefers metric units.", "metric")]
        memory = await memory_factory(
            llm=_model(script), small_llm=_model(script), embedder=FixedEmbedder()
        )
        doomed = await memory.graph.create(graph_id="reflect-graph-delete")
        kept = await memory.graph.create(graph_id="reflect-graph-kept")
        await _episode(memory, doomed.uuid, "Lyra prefers metric units.", "s1")
        await _episode(memory, kept.uuid, "Lyra prefers metric units.", "s1")
        assert (await _reflect(memory, doomed.uuid)).status == "succeeded"
        assert (await _reflect(memory, kept.uuid)).status == "succeeded"

        deletion = await memory.graph.delete(doomed.uuid)
        assert (await memory.task.wait(deletion.uuid, timeout=30)).status == (
            "succeeded"
        )

        with StateDatabase(settings) as connection:
            for table in ("lessons", "reflection_watermarks"):
                gone = connection.fetch_one(
                    f"SELECT COUNT(*) FROM {table} WHERE graph_uuid = ?",
                    (doomed.uuid,),
                )[0]
                held = connection.fetch_one(
                    f"SELECT COUNT(*) FROM {table} WHERE graph_uuid = ?",
                    (kept.uuid,),
                )[0]
                assert (gone, held) == (0, 1)

    async def test_tenant_clear_removes_lessons_and_watermarks(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """Clearing the tenant removes both the lesson and the watermark tables."""
        script = Script()
        script.lessons = [("Prefers metric units.", "metric")]
        memory = await memory_factory(
            llm=_model(script), small_llm=_model(script), embedder=FixedEmbedder()
        )
        graph = await memory.graph.create(graph_id="reflect-clear")
        await _episode(memory, graph.uuid, "Lyra prefers metric units.", "s1")
        await _reflect(memory, graph.uuid)
        assert _lesson_rows(settings, tenant) == {
            "lessons": 1,
            "reflection_watermarks": 1,
        }

        plan = await memory.data.plan_clear()
        clear = await memory.data.clear(plan.plan_token)
        await _wait_until_removed(memory, clear.uuid)

        assert _lesson_rows(settings, tenant) == {
            "lessons": 0,
            "reflection_watermarks": 0,
        }
