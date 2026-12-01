"""Store graph entities and their generated summaries."""

from collections.abc import Mapping
from datetime import datetime
from typing import Any, ClassVar, Literal

from ontogr_mem.models.common import NameNormalizer, Page
from ontogr_mem.models.records import EntityRecord
from ontogr_mem.models.search import SearchFilters
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.filters import FilterSqlBuilder
from ontogr_mem.relational_store.sql.merges import MergeRepository
from ontogr_mem.relational_store.sql.repository import Repository


class EntityRepository(Repository):
    """Read and write entities on one database connection."""

    _ENTITY_COLUMNS: ClassVar[tuple[str, ...]] = (
        "uuid",
        "tenant",
        "graph_uuid",
        "name",
        "labels",
        "summary",
        "attributes",
        "is_user",
        "created_at",
    )
    _ENTITY_ORDER: ClassVar[dict[str, str]] = {
        field: field for field in ("created_at", "name", "uuid")
    }

    def upsert_entity(self, tenant: str, entity: EntityRecord) -> None:
        """Insert an entity or refresh its mutable fields when its UUID exists."""
        values = {
            "uuid": entity.uuid,
            "tenant": tenant,
            "graph_uuid": entity.graph_uuid,
            "name": entity.name,
            "labels": JsonCodec.dump(entity.labels),
            "summary": entity.summary,
            "attributes": JsonCodec.dump(entity.attributes),
            "is_user": int(entity.is_user),
            "created_at": TimestampCodec.encode(entity.created_at),
        }
        self._insert(
            "entities",
            self._ENTITY_COLUMNS,
            values,
            conflict_columns=("uuid",),
            update_columns=("name", "labels", "summary", "attributes", "is_user"),
        )

    def get_entities(self, graph_uuid: str, uuids: list[str]) -> list[EntityRecord]:
        """Return the graph's entities with the supplied UUIDs."""
        if not uuids:
            return []
        marks = ", ".join(self._dialect.placeholder for _ in uuids)
        rows = self._connection.execute(
            f"""
            SELECT * FROM entities
            WHERE graph_uuid = ? AND uuid IN ({marks})
            ORDER BY created_at, uuid
            """,
            (graph_uuid, *uuids),
        ).fetchall()
        return [self._entity(row) for row in rows]

    def list_entities(
        self,
        graph_uuid: str,
        *,
        order_by: str,
        order: Literal["asc", "desc"],
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[EntityRecord]:
        """List a graph's entities in the requested order."""
        terms, values = FilterSqlBuilder(self._dialect).entities(
            graph_uuid,
            filters,
            MergeRepository(self._connection, self._dialect).merge_group,
        )
        return self._page(
            self._entity,
            "entities",
            terms,
            values,
            column=self._ENTITY_ORDER[order_by],
            order=order,
            page_size=page_size,
            cursor=cursor,
        )

    def find_user_entity(self, graph_uuid: str) -> EntityRecord | None:
        """Return the graph's user entity, if one has been created."""
        return self._one(
            self._entity,
            "SELECT * FROM entities WHERE graph_uuid = ? AND is_user = 1",
            graph_uuid,
        )

    def entities_by_name(self, graph_uuid: str, name_key: str) -> list[EntityRecord]:
        """Return entities whose names match after casefolding and collapsing spaces."""
        key = NameNormalizer.key(name_key)
        rows = self._connection.execute(
            "SELECT * FROM entities WHERE graph_uuid = ? ORDER BY created_at, uuid",
            (graph_uuid,),
        ).fetchall()
        return [
            self._entity(row) for row in rows if NameNormalizer.key(row["name"]) == key
        ]

    def update_entity_summary(
        self, graph_uuid: str, entity_uuid: str, summary: str
    ) -> None:
        """Store a generated entity summary in its graph."""
        self._connection.execute(
            "UPDATE entities SET summary = ? WHERE graph_uuid = ? AND uuid = ?",
            (summary, graph_uuid, entity_uuid),
        )

    def entities_created_after(
        self, graph_uuid: str, after: datetime
    ) -> list[EntityRecord]:
        """Return entities created after the supplied timestamp."""
        rows = self._connection.execute(
            "SELECT * FROM entities WHERE graph_uuid = ? AND created_at > ? "
            "ORDER BY created_at, uuid",
            (graph_uuid, TimestampCodec.encode(after)),
        ).fetchall()
        return [self._entity(row) for row in rows]

    def entities_by_identity(
        self, graph_uuid: str, key: str, value: str
    ) -> list[EntityRecord]:
        """Return entities whose identity property matches case-insensitively."""
        rows = self._connection.execute(
            "SELECT * FROM entities WHERE graph_uuid = ? ORDER BY created_at, uuid",
            (graph_uuid,),
        ).fetchall()
        normalized = value.strip().casefold()
        return [
            entity
            for row in rows
            if (entity := self._entity(row)).attributes.get(key) is not None
            and str(entity.attributes[key]).strip().casefold() == normalized
        ]

    def _entity(self, values: Mapping[str, Any]) -> EntityRecord:
        return self._record(
            EntityRecord,
            values,
            json_fields=("labels", "attributes"),
            time_fields=("created_at",),
            bool_fields=("is_user",),
        )
