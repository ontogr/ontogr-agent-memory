"""Seed memory store claims for calibration API integration tests."""

import hashlib
from datetime import UTC, datetime
from uuid import uuid4

from ontogr_mem.models.records import ClaimRecord, EntityRecord
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings


class CalibrationEmbedder:
    """Create stable vectors without an external model request."""

    model_name = "calibration-fixture"
    dimensions = 16

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one stable vector for each input string."""
        return [
            [
                hashlib.sha256(text.encode()).digest()[index] / 255.0
                for index in range(self.dimensions)
            ]
            for text in texts
        ]


async def seed_calibration_claims(
    settings: MemorySettings,
    tenant: str,
    graph_uuid: str,
    *,
    bad_count: int = 20,
    control_count: int = 200,
    corrected_count: int = 6,
    marker_kind: str = "void",
    marker_class: str | None = None,
    control_corrected_count: int = 0,
    predicate: str = "RANKED_AT",
    bad_class: str = "record",
    control_class: str = "primary",
    source_id: str | None = "bad-feed",
    control_source_id: str | None = None,
    origin_id: str | None = None,
    control_origin_id: str | None = None,
) -> None:
    """Write assertions and their correction markers into real SQLite storage."""
    now = datetime.now(UTC)
    entities: list[EntityRecord] = []
    claims: list[ClaimRecord] = []
    for index in range(bad_count + control_count):
        bad = index < bad_count
        claim_class = bad_class if bad else control_class
        claim_source = source_id if bad else control_source_id
        claim_predicate = predicate if bad else "CONTROL_AT"
        subject_uuid = str(uuid4())
        object_uuid = str(uuid4())
        episode_uuid = str(uuid4())
        assertion_uuid = str(uuid4())
        entities.extend(
            [
                EntityRecord(
                    uuid=subject_uuid,
                    tenant=tenant,
                    graph_uuid=graph_uuid,
                    name=f"subject-{index}",
                    created_at=now,
                ),
                EntityRecord(
                    uuid=object_uuid,
                    tenant=tenant,
                    graph_uuid=graph_uuid,
                    name=f"object-{index}",
                    created_at=now,
                ),
            ]
        )
        claims.append(
            ClaimRecord(
                uuid=assertion_uuid,
                tenant=tenant,
                graph_uuid=graph_uuid,
                episode_uuid=episode_uuid,
                subject_uuid=subject_uuid,
                predicate=claim_predicate,
                object_uuid=object_uuid,
                fact=f"subject {index} relates to object {index}",
                valid_at=now,
                observed_at=now,
                recorded_at=now,
                source_id=claim_source,
                source_class=claim_class,
                origin_id=origin_id if bad else control_origin_id,
            )
        )
        if bad and index < corrected_count:
            claims.append(
                ClaimRecord(
                    uuid=str(uuid4()),
                    tenant=tenant,
                    graph_uuid=graph_uuid,
                    episode_uuid=str(uuid4()),
                    subject_uuid=subject_uuid,
                    predicate=claim_predicate,
                    object_uuid=object_uuid,
                    fact=f"subject {index} correction",
                    kind=marker_kind,
                    valid_at=now,
                    observed_at=now,
                    recorded_at=now,
                    source_id=claim_source,
                    source_class=marker_class or claim_class,
                    origin_id=origin_id,
                )
            )
        if not bad and index - bad_count < control_corrected_count:
            claims.append(
                ClaimRecord(
                    uuid=str(uuid4()),
                    tenant=tenant,
                    graph_uuid=graph_uuid,
                    episode_uuid=str(uuid4()),
                    subject_uuid=subject_uuid,
                    predicate=claim_predicate,
                    object_uuid=object_uuid,
                    fact=f"control correction {index}",
                    kind=marker_kind,
                    valid_at=now,
                    observed_at=now,
                    recorded_at=now,
                    source_id=claim_source,
                    source_class=claim_class,
                )
            )
    memory_store = ServiceBootstrap(settings).memory_store()
    try:
        await memory_store.write(
            lambda transaction: (
                [transaction.upsert_entity(tenant, entity) for entity in entities],
                transaction.insert_claims(tenant, claims),
            )
        )
    finally:
        await memory_store.close()
