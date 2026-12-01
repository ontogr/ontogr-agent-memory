"""Build the processors of every task type for a worker."""

from pydantic_ai.models import Model

from ontogr_mem.context.instructions import InstructionsService
from ontogr_mem.inference.embedders import EmbeddingCache
from ontogr_mem.inference.ports import Embedder
from ontogr_mem.ingestion.user_summary import UserSummarizer, UserSummaryService
from ontogr_mem.ingestion.worker import TaskProcessor
from ontogr_mem.ingestion.writes import EdgeAddWrite, GraphWriteProcessor, NodeAddWrite
from ontogr_mem.memory_store.ports import MemoryStore
from ontogr_mem.projection.ports import Projection
from ontogr_mem.projection.projector import OutboxProjector


class TaskProcessorFactory:
    """Assemble the processors that the configured models can run."""

    def __init__(
        self,
        memory_store: MemoryStore,
        projection: Projection,
        *,
        embedder: Embedder,
        small_llm: Model | None,
    ) -> None:
        """Bind the processors to one memory store, projection and set of models."""
        self._memory_store = memory_store
        self._projection = projection
        self._embedder = embedder
        self._small_llm = small_llm

    def build(self) -> list[TaskProcessor]:
        """Return one processor for each task type a worker may claim.

        Returns:
            The processors, one per task type.
        """
        memory_store = self._memory_store
        projector = OutboxProjector(memory_store, self._projection)
        embeddings = EmbeddingCache(memory_store, self._embedder)
        instructions = InstructionsService(memory_store)
        small_llm = self._small_llm
        user_summary = UserSummaryService(
            memory_store,
            None if small_llm is None else UserSummarizer(small_llm),
            instructions,
        )
        processors: list[TaskProcessor] = [
            GraphWriteProcessor(
                memory_store, projector, embeddings, write, user_summary=user_summary
            )
            for write in (NodeAddWrite(), EdgeAddWrite())
        ]
        return processors
