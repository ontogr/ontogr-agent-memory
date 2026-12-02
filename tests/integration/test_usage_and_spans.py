"""Record usage counts and spans for the model and embedding calls of an episode."""

from datetime import UTC, datetime
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.client import AsyncMemory
from ontogr_mem.observability import InMemoryTracer, SpanName
from ontogr_mem.settings import MemorySettings


_REFERENCE_TIME = datetime(2025, 1, 15, 12, tzinfo=UTC)
_EPISODE_TEXT = "Ada works at Acme Corporation."


class StubEmbedder:
    """Embed text without calling an external model."""

    model_name = "usage-spans-test"
    dimensions = 2

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one fixed vector for each input text."""
        return [[0.0, 1.0] for _ in texts]


def _fixed_output_model(output: dict[str, Any]) -> FunctionModel:
    """Return a model that answers every request with the same tool output."""

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not info.output_tools:
            raise AssertionError("The call did not define an output tool.")
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=output)]
        )

    return FunctionModel(respond)


class TestModelUsageAndSpans:
    """Verify that an episode task reports its model usage and traces its calls."""

    async def test_episode_task_reports_usage_and_traces_each_call(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Count usage on the task and nest the call spans under the task span."""
        tracer = InMemoryTracer()
        extraction = _fixed_output_model(
            {
                "entities": [
                    {"name": "Ada", "type": "person", "quote": "Ada works at Acme"}
                ],
                "claims": [],
            }
        )
        async with AsyncMemory(
            tenant,
            settings=settings,
            llm=extraction,
            small_llm=_fixed_output_model({"summaries": []}),
            embedder=StubEmbedder(),
            tracer=tracer,
        ) as memory:
            graph = await memory.graph.create(graph_id="usage-and-spans")
            result = await memory.graph.episode.add(
                graph.uuid, data=_EPISODE_TEXT, reference_time=_REFERENCE_TIME
            )
            done = await memory.task.wait(result.task.uuid, timeout=30)

        assert done.status == "succeeded"
        assert done.result is not None and done.result.counts is not None
        counts = done.result.counts
        assert counts["input_tokens"] > 0
        assert counts["output_tokens"] > 0
        assert counts["embedding_calls"] >= 1

        spans = tracer.finished()
        task_span = next(span for span in spans if span.name == SpanName.TASK)
        model_spans = [span for span in spans if span.name == SpanName.LLM_COMPLETE]
        embed_spans = [span for span in spans if span.name == SpanName.LLM_EMBED]
        assert model_spans
        assert embed_spans
        assert all(span.parent_id == task_span.span_id for span in model_spans)
        assert all(span.parent_id == task_span.span_id for span in embed_spans)
        for span in spans:
            for value in span.attributes.values():
                assert _EPISODE_TEXT not in str(value)
