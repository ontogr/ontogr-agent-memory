"""Store episodes and the entity mentions they record."""

from collections.abc import Mapping
from datetime import datetime
from typing import Any, ClassVar, Literal

from ontogr_mem.models.common import Page
from ontogr_mem.models.records import EpisodeRecord, MentionRecord
from ontogr_mem.models.search import SearchFilters
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.filters import FilterSqlBuilder
from ontogr_mem.relational_store.sql.merges import MergeRepository
from ontogr_mem.relational_store.sql.repository import Repository


class EpisodeRepository(Repository):
    """Read and write episodes and mentions on one database connection."""

    _EPISODE_COLUMNS: ClassVar[tuple[str, ...]] = (
        "uuid",
        "tenant",
        "graph_uuid",
        "content",
        "source",
        "speaker",
        "source_description",
        "document_id",
        "document_uuid",
        "reference_time",
        "metadata",
        "source_id",
        "source_class",
        "processed",
        "task_uuid",
        "ontology_version",
        "created_at",
    )
    _MENTION_COLUMNS: ClassVar[tuple[str, ...]] = (
        "uuid",
        "graph_uuid",
        "episode_uuid",
        "entity_uuid",
        "name",
        "created_at",
    )
    _EPISODE_ORDER: ClassVar[dict[str, str]] = {
        field: field for field in ("created_at", "reference_time", "uuid")
    }

    def insert_episode(self, tenant: str, episode: EpisodeRecord) -> EpisodeRecord:
        """Store an episode with its tenant and return the supplied record."""
        values = {
            "uuid": episode.uuid,
            "tenant": tenant,
            "graph_uuid": episode.graph_uuid,
            "content": episode.content,
            "source": episode.source,
            "speaker": episode.speaker,
            "source_description": episode.source_description,
            "document_id": episode.document_id,
            "document_uuid": episode.document_uuid,
            "reference_time": TimestampCodec.encode(episode.reference_time),
            "metadata": JsonCodec.dump(episode.metadata),
            "source_id": episode.source_id,
            "source_class": episode.source_class,
            "processed": int(episode.processed),
            "task_uuid": episode.task_uuid,
            "ontology_version": episode.ontology_version,
            "created_at": TimestampCodec.encode(episode.created_at),
        }
        self._insert("episodes", self._EPISODE_COLUMNS, values)
        return episode

    def get_episode(self, graph_uuid: str, uuid: str) -> EpisodeRecord | None:
        """Return a graph's episode by UUID, or None when it is absent."""
        return self._one(
            self._episode,
            "SELECT * FROM episodes WHERE graph_uuid = ? AND uuid = ?",
            graph_uuid,
            uuid,
        )

    def list_episodes(
        self,
        graph_uuid: str,
        *,
        document_id: str | None,
        order_by: str,
        order: Literal["asc", "desc"],
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[EpisodeRecord]:
        """List a graph's episodes, optionally limited to one document."""
        terms, values = FilterSqlBuilder(self._dialect).episodes(
            graph_uuid,
            filters,
            MergeRepository(self._connection, self._dialect).merge_group,
        )
        if document_id is not None:
            terms.append("document_id = ?")
            values.append(document_id)
        return self._page(
            self._episode,
            "episodes",
            terms,
            values,
            column=self._EPISODE_ORDER[order_by],
            order=order,
            page_size=page_size,
            cursor=cursor,
        )

    def list_stale_episodes(
        self,
        graph_uuid: str,
        *,
        ontology_version: int,
        page_size: int,
        cursor: str | None,
    ) -> Page[EpisodeRecord]:
        """List a graph's extracted episodes whose version differs from the given one.

        Episodes without an extraction carry no version and are never listed.
        """
        terms, values = FilterSqlBuilder(self._dialect).episodes(
            graph_uuid,
            None,
            MergeRepository(self._connection, self._dialect).merge_group,
        )
        terms.extend(("ontology_version IS NOT NULL", "ontology_version != ?"))
        values.append(ontology_version)
        return self._page(
            self._episode,
            "episodes",
            terms,
            values,
            column="created_at",
            order="desc",
            page_size=page_size,
            cursor=cursor,
        )

    def set_episode_ontology_version(
        self, graph_uuid: str, uuid: str, ontology_version: int
    ) -> None:
        """Record the ontology version an episode's extraction committed under."""
        self._connection.execute(
            """
            UPDATE episodes SET ontology_version = ?
            WHERE graph_uuid = ? AND uuid = ?
            """,
            (ontology_version, graph_uuid, uuid),
        )

    def mark_episode_processed(self, graph_uuid: str, uuid: str) -> None:
        """Mark an episode as processed after its projection has been applied."""
        self._connection.execute(
            "UPDATE episodes SET processed = 1 WHERE graph_uuid = ? AND uuid = ?",
            (graph_uuid, uuid),
        )

    def insert_mentions(self, mentions: list[MentionRecord]) -> None:
        """Store mentions, skipping any UUID that is already present."""
        for mention in mentions:
            values = {
                "uuid": mention.uuid,
                "graph_uuid": mention.graph_uuid,
                "episode_uuid": mention.episode_uuid,
                "entity_uuid": mention.entity_uuid,
                "name": mention.name,
                "created_at": TimestampCodec.encode(mention.created_at),
            }
            self._insert(
                "mentions",
                self._MENTION_COLUMNS,
                values,
                conflict_columns=("uuid",),
            )

    def episodes_of_entity(self, graph_uuid: str, entity_uuid: str) -> list[str]:
        """Return episode UUIDs that mention an entity, newest first."""
        rows = self._connection.execute(
            """
            SELECT episode_uuid FROM mentions
            WHERE graph_uuid = ? AND entity_uuid = ?
            ORDER BY created_at DESC, episode_uuid
            """,
            (graph_uuid, entity_uuid),
        ).fetchall()
        return [row["episode_uuid"] for row in rows]

    def recent_episodes(
        self, graph_uuid: str, *, document_id: str | None, before: datetime, limit: int
    ) -> list[EpisodeRecord]:
        """Return recent processed episodes, newest first."""
        rows = self._connection.execute(
            """
            SELECT * FROM episodes WHERE graph_uuid = ? AND processed = 1
                AND created_at < ? AND (? IS NULL OR document_id = ?)
            ORDER BY created_at DESC, uuid DESC LIMIT ?
            """,
            (
                graph_uuid,
                TimestampCodec.encode(before),
                document_id,
                document_id,
                limit,
            ),
        )
        return [self._episode(row) for row in rows]

    def mentions_of_episode(
        self, graph_uuid: str, episode_uuid: str
    ) -> list[MentionRecord]:
        """Read all entity mentions recorded for the episode."""
        rows = self._connection.execute(
            "SELECT * FROM mentions "
            "WHERE graph_uuid = ? AND episode_uuid = ? ORDER BY uuid",
            (graph_uuid, episode_uuid),
        )
        return [self._mention(row) for row in rows]

    def _episode(self, values: Mapping[str, Any]) -> EpisodeRecord:
        return self._record(
            EpisodeRecord,
            values,
            json_fields=("metadata",),
            time_fields=("reference_time", "created_at"),
            bool_fields=("processed",),
        )

    def _mention(self, values: Mapping[str, Any]) -> MentionRecord:
        return self._record(MentionRecord, values, time_fields=("created_at",))
