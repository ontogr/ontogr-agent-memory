"""Compose the SQL repositories into one transaction interface."""

from ontogr_mem.relational_store.sql.audit import AuditRepository
from ontogr_mem.relational_store.sql.calibration import CalibrationRepository
from ontogr_mem.relational_store.sql.claims import ClaimRepository
from ontogr_mem.relational_store.sql.consolidation import ConsolidationRepository
from ontogr_mem.relational_store.sql.deletion import DeletionRepository
from ontogr_mem.relational_store.sql.documents import DocumentRepository
from ontogr_mem.relational_store.sql.entities import EntityRepository
from ontogr_mem.relational_store.sql.episodes import EpisodeRepository
from ontogr_mem.relational_store.sql.erasure import ErasureRepository
from ontogr_mem.relational_store.sql.facts import FactRepository
from ontogr_mem.relational_store.sql.graphs import GraphRepository
from ontogr_mem.relational_store.sql.judgments import JudgmentRepository
from ontogr_mem.relational_store.sql.lessons import LessonRepository
from ontogr_mem.relational_store.sql.merges import MergeRepository
from ontogr_mem.relational_store.sql.origins import OriginRepository
from ontogr_mem.relational_store.sql.policies import PolicyRepository
from ontogr_mem.relational_store.sql.projection import OutboxRepository
from ontogr_mem.relational_store.sql.reviews import ReviewRepository
from ontogr_mem.relational_store.sql.tasks import TaskRepository
from ontogr_mem.relational_store.sql.templates import TemplateRepository
from ontogr_mem.relational_store.sql.tenant_data import TenantDataRepository
from ontogr_mem.relational_store.sql.users import UserRepository


class SqlTransaction(
    UserRepository,
    GraphRepository,
    TaskRepository,
    EpisodeRepository,
    EntityRepository,
    ClaimRepository,
    CalibrationRepository,
    ConsolidationRepository,
    LessonRepository,
    FactRepository,
    OutboxRepository,
    TemplateRepository,
    PolicyRepository,
    ReviewRepository,
    AuditRepository,
    MergeRepository,
    JudgmentRepository,
    DocumentRepository,
    ErasureRepository,
    DeletionRepository,
    OriginRepository,
    TenantDataRepository,
):
    """Expose all SQL repositories through one transaction port."""
