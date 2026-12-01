"""Port for reflection lessons and the watermarks of reflected sessions."""

from typing import Protocol

from ontogr_mem.models.common import Page
from ontogr_mem.models.lessons import Lesson, LessonStatus, ReflectionWatermark


class LessonStore(Protocol):
    """Read and write lessons and reflection watermarks in one transaction."""

    def insert_lessons(self, tenant: str, lessons: list[Lesson]) -> None:
        """Store lessons; a lesson whose identifier is already stored is kept."""

    def get_lesson(self, graph_uuid: str, uuid: str) -> Lesson | None:
        """Read one lesson of a graph."""

    def list_lessons(
        self,
        graph_uuid: str,
        *,
        status: LessonStatus | None,
        page_size: int,
        cursor: str | None,
    ) -> Page[Lesson]:
        """Return one page of a graph's lessons, oldest first."""

    def delete_lessons_citing(self, graph_uuid: str, episode_uuids: list[str]) -> None:
        """Remove every lesson that cites at least one of the episodes."""

    def set_lesson_status(
        self, graph_uuid: str, uuid: str, status: LessonStatus, reason: str
    ) -> None:
        """Record the review state and reason of one lesson."""

    def lesson_uuids(self, graph_uuid: str) -> set[str]:
        """Return the identifiers of every lesson of a graph."""

    def known_lesson_texts(self, graph_uuid: str) -> list[str]:
        """Return the texts of a graph's lessons that are not rejected."""

    def get_reflection_watermark(
        self, graph_uuid: str, session_id: str
    ) -> ReflectionWatermark | None:
        """Return the watermark of one session, if reflection has finished one."""

    def set_reflection_watermark(
        self, tenant: str, watermark: ReflectionWatermark
    ) -> None:
        """Store the watermark of one session, replacing an earlier one."""
