"""Build the processors of every task type for a worker."""

from pydantic_ai.models import Model

from ontogr_mem.context.instructions import InstructionsService
from ontogr_mem.governance.consolidation import ConsolidationProcessor
from ontogr_mem.governance.consolidation_settings import ConsolidationSettings
from ontogr_mem.governance.policy_task import PolicySetProcessor, PolicySetWrite
from ontogr_mem.governance.reflection import ReflectionProcessor
from ontogr_mem.governance.tenant_clear import TenantClearProcessor
from ontogr_mem.inference.embedders import EmbeddingCache
from ontogr_mem.inference.ports import Embedder
from ontogr_mem.ingestion.delete_writes import (
    EdgeDeleteWrite,
    EpisodeDeleteProcessor,
    EpisodeDeleteWrite,
    GraphDeleteWrite,
    NodeDeleteWrite,
    PartitionDeleteProcessor,
    UserDeleteWrite,
)
from ontogr_mem.ingestion.documents import (
    DocumentAnalyzer,
    DocumentIngestionProcessor,
)
from ontogr_mem.ingestion.extraction import EpisodeExtractor
from ontogr_mem.ingestion.invalidate_writes import EdgeInvalidateWrite
from ontogr_mem.ingestion.merging import MergeTransaction, MergeWrite
from ontogr_mem.ingestion.pipeline import (
    EpisodeAnalyzer,
    EpisodeEnricher,
    EpisodeIngestionProcessor,
    EpisodeResolver,
    SourcedFactIngestionProcessor,
)
from ontogr_mem.ingestion.restore_writes import EdgeRestoreWrite
from ontogr_mem.ingestion.sourced_facts import SourcedFactAnalyzer
from ontogr_mem.ingestion.summaries import EntitySummarizer, SummaryRebuilder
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
        llm: Model | None,
        small_llm: Model | None,
    ) -> None:
        """Bind the processors to one memory store, projection and set of models."""
        self._memory_store = memory_store
        self._projection = projection
        self._embedder = embedder
        self._llm = llm
        self._small_llm = small_llm

    def build(self) -> list[TaskProcessor]:
        """Return one processor for each task type a worker may claim.

        Episode and document tasks need both language models, so a worker without
        them leaves those tasks queued.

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
        merge = MergeTransaction()
        processors: list[TaskProcessor] = [
            GraphWriteProcessor(
                memory_store, projector, embeddings, write, user_summary=user_summary
            )
            for write in (
                NodeAddWrite(),
                EdgeAddWrite(),
                NodeDeleteWrite(),
                EdgeDeleteWrite(),
                EdgeInvalidateWrite(),
                EdgeRestoreWrite(),
                MergeWrite(merge, operation="merge"),
                MergeWrite(merge, operation="unmerge"),
            )
        ]
        processors.append(PolicySetProcessor(memory_store, projector, PolicySetWrite()))
        summarizer = None if small_llm is None else EntitySummarizer(small_llm)
        processors.append(
            EpisodeDeleteProcessor(
                memory_store,
                projector,
                EpisodeDeleteWrite(),
                SummaryRebuilder(memory_store, summarizer),
            )
        )
        processors.extend(
            PartitionDeleteProcessor(memory_store, self._projection, write)
            for write in (GraphDeleteWrite(), UserDeleteWrite())
        )
        processors.append(TenantClearProcessor(memory_store, self._projection))
        consolidation_settings = ConsolidationSettings()
        processors.append(
            ConsolidationProcessor(
                memory_store, self._projection, consolidation_settings
            )
        )
        processors.append(
            ReflectionProcessor(
                memory_store,
                consolidation_settings.reflection,
                llm=self._llm,
                small_llm=small_llm,
            )
        )
        resolver = EpisodeResolver(memory_store, embeddings, small_llm, instructions)
        processors.append(
            SourcedFactIngestionProcessor(
                memory_store,
                projector,
                SourcedFactAnalyzer(resolver),
                None
                if small_llm is None
                else EpisodeEnricher(
                    memory_store, EntitySummarizer(small_llm), embeddings
                ),
                user_summary=user_summary,
            )
        )
        if self._llm is None or small_llm is None:
            return processors
        enricher = EpisodeEnricher(
            memory_store, EntitySummarizer(small_llm), embeddings
        )
        processors.append(
            EpisodeIngestionProcessor(
                memory_store,
                projector,
                EpisodeAnalyzer(
                    memory_store,
                    EpisodeExtractor(self._llm),
                    embeddings,
                    small_llm,
                    instructions=instructions,
                ),
                enricher,
                user_summary=user_summary,
            )
        )
        processors.append(
            DocumentIngestionProcessor(
                memory_store,
                projector,
                DocumentAnalyzer(memory_store, self._llm, embeddings),
                enricher,
                user_summary=user_summary,
            )
        )
        return processors
