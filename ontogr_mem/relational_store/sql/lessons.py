"""Store reflection lessons and the watermarks of reflected sessions."""

from collections.abc import Mapping
from typing import Any

from ontogr_mem.models.common import Page
from ontogr_mem.models.lessons import Lesson, LessonStatus, ReflectionWatermark
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository


_LESSON_COLUMNS = (
    "uuid",
    "tenant",
    "graph_uuid",
    "session_id",
    "text",
    "source_uuids",
    "status",
    "reason",
    "created_at",
)


class LessonRepository(Repository):
    """Read and write lesson rows on a transaction connection."""

    def _lesson(self, values: Mapping[str, Any]) -> Lesson:
        """Build a lesson from one stored row."""
        return self._record(
            Lesson,
            values,
            json_fields=("source_uuids",),
            time_fields=("created_at",),
        )

    def _watermark(self, values: Mapping[str, Any]) -> ReflectionWatermark:
        """Build a watermark from one stored row."""
        return self._record(
            ReflectionWatermark,
            values,
            time_fields=("created_at",),
        )

    def insert_lessons(self, tenant: str, lessons: list[Lesson]) -> None:
        """Store lessons; a lesson whose identifier is already stored is kept."""
        for lesson in lessons:
            self._insert(
                "lessons",
                _LESSON_COLUMNS,
                {
                    "uuid": lesson.uuid,
                    "tenant": tenant,
                    "graph_uuid": lesson.graph_uuid,
                    "session_id": lesson.session_id,
                    "text": lesson.text,
                    "source_uuids": JsonCodec.dump(lesson.source_uuids),
                    "status": lesson.status.value,
                    "reason": lesson.reason,
                    "created_at": TimestampCodec.encode(lesson.created_at),
                },
                conflict_columns=("uuid",),
            )

    def get_lesson(self, graph_uuid: str, uuid: str) -> Lesson | None:
        """Read one lesson of a graph."""
        return self._one(
            self._lesson,
            "SELECT * FROM lessons WHERE graph_uuid = ? AND uuid = ?",
            graph_uuid,
            uuid,
        )

    def list_lessons(
        self,
        graph_uuid: str,
        *,
        status: LessonStatus | None,
        page_size: int,
        cursor: str | None,
    ) -> Page[Lesson]:
        """Return one page of a graph's lessons, oldest first."""
        terms = ["graph_uuid = ?"]
        values: list[Any] = [graph_uuid]
        if status is not None:
            terms.append("status = ?")
            values.append(status.value)
        return self._page(
            self._lesson,
            "lessons",
            terms,
            values,
            column="created_at",
            order="asc",
            page_size=page_size,
            cursor=cursor,
        )

    def delete_lessons_citing(self, graph_uuid: str, episode_uuids: list[str]) -> None:
        """Remove every lesson that cites at least one of the episodes."""
        if not episode_uuids:
            return
        erased = set(episode_uuids)
        rows = self._connection.execute(
            "SELECT uuid, source_uuids FROM lessons WHERE graph_uuid = ?",
            (graph_uuid,),
        ).fetchall()
        doomed = [
            row["uuid"]
            for row in rows
            if erased.intersection(JsonCodec.load(row["source_uuids"]) or [])
        ]
        if not doomed:
            return
        marks = ",".join(self._dialect.placeholder for _ in doomed)
        self._connection.execute(
            f"DELETE FROM lessons WHERE graph_uuid = ? AND uuid IN ({marks})",
            (graph_uuid, *doomed),
        )

    def set_lesson_status(
        self, graph_uuid: str, uuid: str, status: LessonStatus, reason: str
    ) -> None:
        """Record the review state and reason of one lesson."""
        self._connection.execute(
            "UPDATE lessons SET status = ?, reason = ? "
            "WHERE graph_uuid = ? AND uuid = ?",
            (status.value, reason, graph_uuid, uuid),
        )

    def lesson_uuids(self, graph_uuid: str) -> set[str]:
        """Return the identifiers of every lesson of a graph."""
        rows = self._connection.execute(
            "SELECT uuid FROM lessons WHERE graph_uuid = ?", (graph_uuid,)
        ).fetchall()
        return {row["uuid"] for row in rows}

    def known_lesson_texts(self, graph_uuid: str) -> list[str]:
        """Return the texts of a graph's lessons that are not rejected."""
        rows = self._connection.execute(
            """
            SELECT text FROM lessons
            WHERE graph_uuid = ? AND status <> ?
            ORDER BY created_at, uuid
            """,
            (graph_uuid, LessonStatus.REJECTED.value),
        ).fetchall()
        return [row["text"] for row in rows]

    def get_reflection_watermark(
        self, graph_uuid: str, session_id: str
    ) -> ReflectionWatermark | None:
        """Return the watermark of one session, if reflection has finished one."""
        return self._one(
            self._watermark,
            """
            SELECT graph_uuid, session_id, created_at, episode_uuid
            FROM reflection_watermarks WHERE graph_uuid = ? AND session_id = ?
            """,
            graph_uuid,
            session_id,
        )

    def set_reflection_watermark(
        self, tenant: str, watermark: ReflectionWatermark
    ) -> None:
        """Store the watermark of one session, replacing an earlier one."""
        self._insert(
            "reflection_watermarks",
            (
                "tenant",
                "graph_uuid",
                "session_id",
                "created_at",
                "episode_uuid",
            ),
            {
                "tenant": tenant,
                "graph_uuid": watermark.graph_uuid,
                "session_id": watermark.session_id,
                "created_at": TimestampCodec.encode(watermark.created_at),
                "episode_uuid": watermark.episode_uuid,
            },
            conflict_columns=("graph_uuid", "session_id"),
            update_columns=("created_at", "episode_uuid"),
        )
