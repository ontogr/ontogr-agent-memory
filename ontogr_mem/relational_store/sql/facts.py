"""Store derived facts and the history of their states."""

from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime
from typing import Any, ClassVar, Literal

from ontogr_mem.models.common import Page
from ontogr_mem.models.records import FactRecord
from ontogr_mem.models.search import SearchFilters
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.filters import FilterSqlBuilder
from ontogr_mem.relational_store.sql.merges import MergeRepository
from ontogr_mem.relational_store.sql.repository import Repository


class FactRepository(Repository):
    """Read and write facts and their history on one database connection."""

    _FACT_COLUMNS: ClassVar[tuple[str, ...]] = (
        "uuid",
        "graph_uuid",
        "subject_uuid",
        "predicate",
        "object_uuid",
        "fact",
        "modality",
        "valid_at",
        "invalid_at",
        "expired_at",
        "retired_at",
        "invalidated_by_episode_uuid",
        "disputed",
        "review_reason",
        "support_count",
        "confidence",
        "claim_uuids",
        "attributes",
        "created_at",
        "updated_at",
    )
    _FACT_ORDER: ClassVar[dict[str, str]] = {
        field: field for field in ("created_at", "valid_at", "updated_at", "uuid")
    }

    def upsert_fact(self, fact: FactRecord) -> None:
        """Insert a fact or refresh its stored state when its UUID exists."""
        values = self._values(fact)
        update_columns = tuple(
            column
            for column in self._FACT_COLUMNS
            if column not in ("uuid", "created_at")
        )
        self._insert(
            "facts",
            self._FACT_COLUMNS,
            values,
            conflict_columns=("uuid",),
            update_columns=update_columns,
        )

    def get_facts(self, graph_uuid: str, uuids: list[str]) -> list[FactRecord]:
        """Return the graph's facts with the supplied UUIDs."""
        if not uuids:
            return []
        marks = ", ".join(self._dialect.placeholder for _ in uuids)
        rows = self._connection.execute(
            f"""
            SELECT * FROM facts
            WHERE graph_uuid = ? AND uuid IN ({marks})
            ORDER BY created_at, uuid
            """,
            (graph_uuid, *uuids),
        ).fetchall()
        return [self._fact(row) for row in rows]

    def list_facts(
        self,
        graph_uuid: str,
        *,
        as_of: datetime,
        order_by: str,
        order: Literal["asc", "desc"],
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
        include_archived: bool = False,
    ) -> Page[FactRecord]:
        """List facts believed at as_of, excluding retired and expired facts.

        Archived facts are left out unless ``include_archived`` is set. The
        exclusion is part of the filter, so the total size counts visible facts.
        """
        moment = TimestampCodec.encode(as_of)
        terms = [
            "graph_uuid = ?",
            "expired_at IS NULL",
            "retired_at IS NULL",
            "(valid_at IS NULL OR valid_at <= ?)",
            "(invalid_at IS NULL OR invalid_at > ?)",
        ]
        if not include_archived:
            terms.append(
                "NOT EXISTS (SELECT 1 FROM archive WHERE archive.graph_uuid = "
                "facts.graph_uuid AND archive.target_uuid = facts.uuid)"
            )
        values: list[Any] = [graph_uuid, moment, moment]
        extra_terms, extra_values = FilterSqlBuilder(self._dialect).facts(
            graph_uuid,
            filters,
            MergeRepository(self._connection, self._dialect).merge_group,
        )
        terms.extend(extra_terms[1:])
        values.extend(extra_values[1:])
        return self._page(
            self._fact,
            "facts",
            terms,
            values,
            column=self._FACT_ORDER[order_by],
            order=order,
            page_size=page_size,
            cursor=cursor,
        )

    def facts_of_slot(
        self, graph_uuid: str, subject_uuid: str, predicate: str
    ) -> list[FactRecord]:
        """Return every stored fact of a slot, including retired facts."""
        rows = self._connection.execute(
            """
            SELECT * FROM facts
            WHERE graph_uuid = ? AND subject_uuid = ? AND predicate = ?
            ORDER BY (valid_at IS NOT NULL), valid_at, uuid
            """,
            (graph_uuid, subject_uuid, predicate),
        ).fetchall()
        return [self._fact(row) for row in rows]

    def facts_known_at(
        self,
        graph_uuid: str,
        known_at: datetime,
        *,
        uuids: list[str] | None,
    ) -> list[FactRecord]:
        """Return fact states whose history spans known_at, optionally by UUID."""
        moment = TimestampCodec.encode(known_at)
        terms = [
            "graph_uuid = ?",
            "known_from <= ?",
            "(known_to IS NULL OR known_to > ?)",
        ]
        values: list[Any] = [graph_uuid, moment, moment]
        if uuids is not None:
            if not uuids:
                return []
            marks = ", ".join(self._dialect.placeholder for _ in uuids)
            terms.append(f"fact_uuid IN ({marks})")
            values.extend(uuids)
        filters = " AND ".join(terms)
        rows = self._connection.execute(
            f"""
            SELECT state FROM fact_history
            WHERE {filters}
            ORDER BY known_from, fact_uuid
            """,
            values,
        ).fetchall()
        return [self._fact(JsonCodec.load(row["state"])) for row in rows]

    def append_fact_history(self, fact: FactRecord, known_from: datetime) -> None:
        """Record the final fact state at a logical time after closing its prior row."""
        moment = TimestampCodec.encode(known_from)
        self._connection.execute(
            """
            UPDATE fact_history SET known_to = ?
            WHERE fact_uuid = ? AND graph_uuid = ? AND known_to IS NULL
            """,
            (moment, fact.uuid, fact.graph_uuid),
        )
        self._connection.execute(
            """
            INSERT INTO fact_history
                (fact_uuid, graph_uuid, known_from, known_to, state)
            VALUES (?, ?, ?, NULL, ?)
            ON CONFLICT (fact_uuid, known_from) DO UPDATE SET
                graph_uuid = excluded.graph_uuid,
                known_to = NULL,
                state = excluded.state
            """,
            (
                fact.uuid,
                fact.graph_uuid,
                moment,
                JsonCodec.dump(self._values(fact)),
            ),
        )

    def all_facts(self, graph_uuid: str) -> list[FactRecord]:
        """Return every fact state, including those retired or expired."""
        return [
            self._fact(row)
            for row in self._connection.execute(
                "SELECT * FROM facts WHERE graph_uuid = ? ORDER BY created_at, uuid",
                (graph_uuid,),
            )
        ]

    def _values(self, fact: FactRecord) -> dict[str, Any]:
        return {
            "uuid": fact.uuid,
            "graph_uuid": fact.graph_uuid,
            "subject_uuid": fact.subject_uuid,
            "predicate": fact.predicate,
            "object_uuid": fact.object_uuid,
            "fact": fact.fact,
            "modality": fact.modality,
            "valid_at": TimestampCodec.encode_optional(fact.valid_at),
            "invalid_at": TimestampCodec.encode_optional(fact.invalid_at),
            "expired_at": TimestampCodec.encode_optional(fact.expired_at),
            "retired_at": TimestampCodec.encode_optional(fact.retired_at),
            "invalidated_by_episode_uuid": fact.invalidated_by_episode_uuid,
            "disputed": int(fact.disputed),
            "review_reason": fact.review_reason,
            "support_count": fact.support_count,
            "confidence": fact.confidence,
            "claim_uuids": JsonCodec.dump(fact.claim_uuids),
            "attributes": JsonCodec.dump(fact.attributes),
            "created_at": TimestampCodec.encode(fact.created_at),
            "updated_at": TimestampCodec.encode(fact.updated_at),
        }

    def _fact(self, values: Mapping[str, Any]) -> FactRecord:
        record = self._record(
            FactRecord,
            values,
            json_fields=("claim_uuids", "attributes"),
            time_fields=(
                "valid_at",
                "invalid_at",
                "expired_at",
                "retired_at",
                "created_at",
                "updated_at",
            ),
            bool_fields=("disputed",),
        )
        return replace(record, claim_uuids=tuple(record.claim_uuids))
