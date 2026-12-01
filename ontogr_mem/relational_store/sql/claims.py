"""Store the claims that support derived facts."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, ClassVar

from ontogr_mem.models.claims import ReportLink
from ontogr_mem.models.common import Page
from ontogr_mem.models.records import ClaimRecord
from ontogr_mem.relational_store.sql.codecs import JsonCodec, TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository


class ClaimRepository(Repository):
    """Read and write claims on one database connection."""

    _CLAIM_COLUMNS: ClassVar[tuple[str, ...]] = (
        "uuid",
        "tenant",
        "graph_uuid",
        "episode_uuid",
        "subject_uuid",
        "predicate",
        "object_uuid",
        "fact",
        "kind",
        "modality",
        "valid_at",
        "invalid_at",
        "observed_at",
        "recorded_at",
        "source_id",
        "source_class",
        "inferred",
        "hint_down",
        "origin_id",
        "via",
        "attributes",
    )

    def insert_claims(self, tenant: str, claims: list[ClaimRecord]) -> None:
        """Store claims, skipping any UUID that is already present."""
        for claim in claims:
            values = {
                "uuid": claim.uuid,
                "tenant": tenant,
                "graph_uuid": claim.graph_uuid,
                "episode_uuid": claim.episode_uuid,
                "subject_uuid": claim.subject_uuid,
                "predicate": claim.predicate,
                "object_uuid": claim.object_uuid,
                "fact": claim.fact,
                "kind": claim.kind,
                "modality": claim.modality,
                "valid_at": TimestampCodec.encode_optional(claim.valid_at),
                "invalid_at": TimestampCodec.encode_optional(claim.invalid_at),
                "observed_at": TimestampCodec.encode(claim.observed_at),
                "recorded_at": TimestampCodec.encode(claim.recorded_at),
                "source_id": claim.source_id,
                "source_class": claim.source_class,
                "inferred": int(claim.inferred),
                "hint_down": claim.hint_down,
                "origin_id": claim.origin_id,
                "via": JsonCodec.dump(
                    [link.model_dump(mode="json") for link in claim.via]
                ),
                "attributes": JsonCodec.dump(claim.attributes),
            }
            self._insert(
                "claims", self._CLAIM_COLUMNS, values, conflict_columns=("uuid",)
            )

    def get_claims(self, graph_uuid: str, uuids: list[str]) -> list[ClaimRecord]:
        """Return the graph's claims with the supplied UUIDs."""
        if not uuids:
            return []
        marks = ", ".join(self._dialect.placeholder for _ in uuids)
        rows = self._connection.execute(
            f"""
            SELECT * FROM claims
            WHERE graph_uuid = ? AND uuid IN ({marks})
            ORDER BY recorded_at, uuid
            """,
            (graph_uuid, *uuids),
        ).fetchall()
        return [self._claim(row) for row in rows]

    def list_claims(
        self,
        graph_uuid: str,
        *,
        entity_uuid: str | None,
        episode_uuid: str | None,
        modality: str | None,
        page_size: int,
        cursor: str | None,
    ) -> Page[ClaimRecord]:
        """List claims newest first with optional filters."""
        terms = ["graph_uuid = ?"]
        values: list[Any] = [graph_uuid]
        if entity_uuid is not None:
            terms.append("(subject_uuid = ? OR object_uuid = ?)")
            values.extend([entity_uuid, entity_uuid])
        if episode_uuid is not None:
            terms.append("episode_uuid = ?")
            values.append(episode_uuid)
        if modality is not None:
            terms.append("modality = ?")
            values.append(modality)
        return self._page(
            self._claim,
            "claims",
            terms,
            values,
            column="recorded_at",
            order="desc",
            page_size=page_size,
            cursor=cursor,
        )

    def claims_of_slot(
        self, graph_uuid: str, subject_uuids: list[str], predicate: str
    ) -> list[ClaimRecord]:
        """Return claims on a slot, with null valid time first for stable ordering."""
        if not subject_uuids:
            return []
        marks = ", ".join(self._dialect.placeholder for _ in subject_uuids)
        rows = self._connection.execute(
            f"""
            SELECT * FROM claims
            WHERE graph_uuid = ? AND subject_uuid IN ({marks}) AND predicate = ?
            ORDER BY (valid_at IS NOT NULL), valid_at, uuid
            """,
            (graph_uuid, *subject_uuids, predicate),
        ).fetchall()
        return [self._claim(row) for row in rows]

    def claims_of_episode(
        self, graph_uuid: str, episode_uuid: str
    ) -> list[ClaimRecord]:
        """Return all claims supported by an episode, oldest first."""
        rows = self._connection.execute(
            """
            SELECT * FROM claims
            WHERE graph_uuid = ? AND episode_uuid = ?
            ORDER BY recorded_at, uuid
            """,
            (graph_uuid, episode_uuid),
        ).fetchall()
        return [self._claim(row) for row in rows]

    def slots_touching(
        self, graph_uuid: str, entity_uuids: list[str]
    ) -> list[tuple[str, str]]:
        """Return distinct subject and predicate slots touching the entities."""
        if not entity_uuids:
            return []
        marks = ", ".join(self._dialect.placeholder for _ in entity_uuids)
        rows = self._connection.execute(
            f"SELECT DISTINCT subject_uuid, predicate FROM claims "
            f"WHERE graph_uuid = ? AND (subject_uuid IN ({marks}) "
            f"OR object_uuid IN ({marks})) ORDER BY subject_uuid, predicate",
            (graph_uuid, *entity_uuids, *entity_uuids),
        ).fetchall()
        return [(row["subject_uuid"], row["predicate"]) for row in rows]

    def slots_of_graph(self, graph_uuid: str) -> list[tuple[str, str]]:
        """Return the graph's claim and fact slots in stable order."""
        rows = self._connection.execute(
            """
            SELECT subject_uuid, predicate FROM claims WHERE graph_uuid = ?
            UNION
            SELECT subject_uuid, predicate FROM facts WHERE graph_uuid = ?
            ORDER BY subject_uuid, predicate
            """,
            (graph_uuid, graph_uuid),
        )
        return [(row["subject_uuid"], row["predicate"]) for row in rows]

    def _claim(self, values: Mapping[str, Any]) -> ClaimRecord:
        record = self._record(
            ClaimRecord,
            values,
            json_fields=("via", "attributes"),
            time_fields=("valid_at", "invalid_at", "observed_at", "recorded_at"),
            bool_fields=("inferred",),
        )
        return replace(
            record, via=[ReportLink.model_validate(link) for link in record.via]
        )
