"""Define the transactional memory store operations used by memory APIs."""

from collections.abc import Callable
from typing import Protocol, TypeVar

from ontogr_mem.memory_store.audit_store import AuditStore
from ontogr_mem.memory_store.calibration_store import CalibrationStore
from ontogr_mem.memory_store.claim_store import ClaimStore
from ontogr_mem.memory_store.consolidation_store import ConsolidationStore
from ontogr_mem.memory_store.deletion_store import DeletionStore
from ontogr_mem.memory_store.document_store import DocumentStore
from ontogr_mem.memory_store.entity_store import EntityStore
from ontogr_mem.memory_store.episode_store import EpisodeStore
from ontogr_mem.memory_store.erasure_store import ErasureStore
from ontogr_mem.memory_store.fact_store import FactStore
from ontogr_mem.memory_store.graph_store import GraphStore
from ontogr_mem.memory_store.judgment_store import JudgmentStore
from ontogr_mem.memory_store.lesson_store import LessonStore
from ontogr_mem.memory_store.merge_store import MergeStore
from ontogr_mem.memory_store.origin_store import OriginStore
from ontogr_mem.memory_store.policy_store import PolicyStore
from ontogr_mem.memory_store.projection_store import ProjectionStore
from ontogr_mem.memory_store.review_store import ReviewStore
from ontogr_mem.memory_store.task_store import TaskStore
from ontogr_mem.memory_store.template_store import TemplateStore
from ontogr_mem.memory_store.tenant_data_store import TenantDataStore
from ontogr_mem.memory_store.user_store import UserStore
from ontogr_mem.models.records import GraphEmbedding
from ontogr_mem.projection.ops import ProjectionOp


T = TypeVar("T")


class MemoryStore(Protocol):
    """Run synchronous memory store work in an isolated transaction."""

    async def write(self, work: Callable[["MemoryStoreTransaction"], T]) -> T:
        """Commit the callback atomically or roll back if it raises."""

    async def read(self, work: Callable[["MemoryStoreTransaction"], T]) -> T:
        """Run the callback against one database snapshot."""

    async def close(self) -> None:
        """Release database resources."""

    async def vacuum(self) -> None:
        """Compact the memory store after a committed erasure."""


class MemoryStoreTransaction(
    UserStore,
    GraphStore,
    TaskStore,
    EpisodeStore,
    EntityStore,
    ClaimStore,
    CalibrationStore,
    ConsolidationStore,
    LessonStore,
    DocumentStore,
    FactStore,
    ProjectionStore,
    TemplateStore,
    PolicyStore,
    ReviewStore,
    AuditStore,
    MergeStore,
    JudgmentStore,
    DeletionStore,
    ErasureStore,
    OriginStore,
    TenantDataStore,
    Protocol,
):
    """Read or change records within one memory store transaction."""

    def projection_snapshot(
        self, tenant: str, graph_uuid: str
    ) -> tuple[GraphEmbedding | None, list[ProjectionOp], dict[str, list[float]]]:
        """Return current graph operations and cached vectors for a rebuild."""
