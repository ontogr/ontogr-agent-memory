"""Record token usage and open spans around model and embedding calls."""

from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

from ontogr_mem.inference.ports import Embedder
from ontogr_mem.observability import SpanName, Tracer, open_span
from ontogr_mem.request_context import record_embedding_call, record_usage


class RecordingModel(WrapperModel):
    """Model wrapper that adds each successful request's tokens to the request."""

    def __init__(self, wrapped: Model, tracer: Tracer) -> None:
        """Wrap a model and the tracer that receives its request spans.

        Args:
            wrapped: Model that receives each request.
            tracer: Tracer that opens one span per request.
        """
        super().__init__(wrapped)
        self._tracer = tracer

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        """Send the request and record the tokens the response reports."""
        with open_span(
            self._tracer, SpanName.LLM_COMPLETE, model=self.model_name
        ) as span:
            response = await self.wrapped.request(
                messages, model_settings, model_request_parameters
            )
            usage = response.usage
            span.set("input_tokens", usage.input_tokens)
            span.set("output_tokens", usage.output_tokens)
            record_usage(usage.input_tokens, usage.output_tokens, None)
            return response


class RecordingEmbedder:
    """Embedder wrapper that counts completed calls and opens their spans.

    The wrapper keeps the wrapped embedder's model name and width, so cache keys
    and graph checks see the same identity.
    """

    def __init__(self, wrapped: Embedder, tracer: Tracer) -> None:
        """Wrap an embedder and the tracer that receives its call spans.

        Args:
            wrapped: Embedder that computes the vectors.
            tracer: Tracer that opens one span per call.
        """
        self._wrapped = wrapped
        self._tracer = tracer
        self.model_name = wrapped.model_name
        self.dimensions = wrapped.dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed passages, recording one call when the embedder succeeds."""
        with open_span(
            self._tracer, SpanName.LLM_EMBED, model=self.model_name, count=len(texts)
        ):
            vectors = await self._wrapped.embed(texts)
            record_embedding_call()
            return vectors

    async def embed_query(self, text: str) -> list[float]:
        """Embed one query, recording one call when the embedder succeeds."""
        with open_span(
            self._tracer, SpanName.LLM_EMBED, model=self.model_name, count=1
        ):
            vector = await self._wrapped.embed_query(text)
            record_embedding_call()
            return vector
