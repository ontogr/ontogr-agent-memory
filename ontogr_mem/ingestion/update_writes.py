"""Synchronous graph updates that commit, project and return the changed record."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from ontogr_mem.derivation.apply import SlotFactRefresher
from ontogr_mem.errors import ConfigurationError, NotFoundError
from ontogr_mem.ingestion.lease import GraphWriterLease
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey, UUIDFactory
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.models.records import (
    EntityRecord,
    EpisodeRecord,
    FactRecord,
    MentionRecord,
)
from ontogr_mem.projection.projector import OutboxProjector
from ontogr_mem.projection.records import OutboxBatch


class GraphUpdateService:
    """Apply the three direct updates under the graph writer lease."""

    def __init__(
        self, memory_store: MemoryStore, projector: OutboxProjector | None
    ) -> None:
        """Bind updates to a memory store and its projection writer."""
        self._memory_store = memory_store
        self._projector = projector

    async def update_node(
        self,
        key: GraphKey,
        node_uuid: str,
        *,
        name: str | None,
        summary: str | None,
        attributes: dict[str, Any] | None,
    ) -> EntityRecord:
        """Change only the supplied node fields and project the entity."""
        if self._projector is None:
            raise ConfigurationError("A projection is required to update nodes.")
        lease = GraphWriterLease(self._memory_store, key.graph_uuid)
        async with lease:

            def work(transaction: MemoryStoreTransaction) -> EntityRecord:
                lease.require_current(transaction)
                resolved = transaction.resolve_entity(key.graph_uuid, node_uuid)
                rows = transaction.get_entities(key.graph_uuid, [resolved])
                if not rows:
                    raise NotFoundError(f"Node {node_uuid} does not exist")
                changes: dict[str, Any] = {}
                if name is not None:
                    changes["name"] = name
                if summary is not None:
                    changes["summary"] = summary
                if attributes is not None:
                    merged = dict(rows[0].attributes)
                    for field, value in attributes.items():
                        if value is None:
                            merged.pop(field, None)
                        else:
                            merged[field] = value
                    changes["attributes"] = merged
                updated = replace(rows[0], **changes)
                transaction.upsert_entity(key.tenant, updated)
                batch = OutboxBatch(transaction, key.graph_uuid)
                batch.entity(updated)
                batch.append("")
                return updated

            record = await self._memory_store.write(work)
            await self._projector.project(key, require_writer=lease.require_current)
            return record

    async def update_edge(
        self,
        key: GraphKey,
        edge_uuid: str,
        *,
        fact: str | None,
        attributes: dict[str, Any] | None,
    ) -> FactRecord:
        """Void the old claim, assert the replacement and project the slot."""
        if self._projector is None:
            raise ConfigurationError("A projection is required to update edges.")
        lease = GraphWriterLease(self._memory_store, key.graph_uuid)
        async with lease:

            def work(transaction: MemoryStoreTransaction) -> FactRecord:
                lease.require_current(transaction)
                rows = transaction.get_facts(key.graph_uuid, [edge_uuid])
                if not rows:
                    raise NotFoundError(f"Edge {edge_uuid} does not exist")
                old = rows[0]
                if old.expired_at is not None or old.retired_at is not None:
                    raise NotFoundError(f"Edge {edge_uuid} is no longer current")
                claims = [
                    claim
                    for claim in transaction.get_claims(
                        key.graph_uuid, list(old.claim_uuids)
                    )
                    if claim.kind == "assert"
                ]
                if not claims:
                    raise NotFoundError(f"Edge {edge_uuid} has no supporting claim")
                original = claims[0]
                now = datetime.now(UTC)
                new_fact = fact if fact is not None else old.fact
                episode = self._correction_episode(key, old, new_fact, now)
                transaction.insert_episode(key.tenant, episode)
                mentions = [
                    MentionRecord(
                        uuid=UUIDFactory.deterministic(
                            "mention", episode.uuid, entity.uuid
                        ),
                        graph_uuid=key.graph_uuid,
                        episode_uuid=episode.uuid,
                        entity_uuid=entity.uuid,
                        name=entity.name,
                        created_at=now,
                    )
                    for entity in transaction.get_entities(
                        key.graph_uuid,
                        list({original.subject_uuid, original.object_uuid}),
                    )
                ]
                transaction.insert_mentions(mentions)
                replacement = replace(
                    original,
                    uuid=UUIDFactory.deterministic("claim", "update", episode.uuid),
                    episode_uuid=episode.uuid,
                    fact=new_fact,
                    kind="assert",
                    observed_at=now,
                    recorded_at=now,
                    source_id=episode.source_id,
                    source_class=SourceClass.UNLABELED,
                    inferred=False,
                    hint_down=0,
                    origin_id=None,
                    via=[],
                    attributes=attributes
                    if attributes is not None
                    else dict(original.attributes),
                )
                void = replace(
                    replacement,
                    uuid=UUIDFactory.deterministic("claim", "void", episode.uuid),
                    fact=original.fact,
                    kind="void",
                    valid_at=None,
                    invalid_at=None,
                    attributes={},
                )
                transaction.insert_claims(key.tenant, [void, replacement])
                subject = transaction.resolve_entity(
                    key.graph_uuid, original.subject_uuid
                )
                changed = SlotFactRefresher().rederive_slot(
                    transaction,
                    key,
                    subject,
                    original.predicate,
                    now=now,
                )
                batch = OutboxBatch(transaction, key.graph_uuid)
                batch.episode(episode, mentions)
                batch.claim(void)
                batch.claim(replacement)
                for row in changed:
                    batch.fact(row)
                batch.append("")
                current = [
                    row
                    for row in transaction.facts_of_slot(
                        key.graph_uuid, subject, original.predicate
                    )
                    if replacement.uuid in row.claim_uuids
                    and row.expired_at is None
                    and row.retired_at is None
                ]
                if not current:
                    raise NotFoundError("The replacement fact was not derived")
                return current[0]

            record = await self._memory_store.write(work)
            await self._projector.project(key, require_writer=lease.require_current)
            return record

    async def update_episode(
        self,
        key: GraphKey,
        episode_uuid: str,
        *,
        metadata: dict[str, Any],
        merge: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
    ) -> EpisodeRecord:
        """Merge metadata into an episode's stored metadata and project it.

        The merge runs inside the write, on the metadata read under the writer
        lease, so overlapping updates to one episode do not drop each other's keys.
        """
        if self._projector is None:
            raise ConfigurationError("A projection is required to update episodes.")
        lease = GraphWriterLease(self._memory_store, key.graph_uuid)
        async with lease:

            def work(transaction: MemoryStoreTransaction) -> EpisodeRecord:
                lease.require_current(transaction)
                existing = transaction.get_episode(key.graph_uuid, episode_uuid)
                if existing is None:
                    raise NotFoundError(f"Episode {episode_uuid} does not exist")
                updated = replace(existing, metadata=merge(existing.metadata, metadata))
                transaction.update_episode(key.graph_uuid, updated)
                batch = OutboxBatch(transaction, key.graph_uuid)
                batch.episode(
                    updated,
                    transaction.mentions_of_episode(key.graph_uuid, episode_uuid),
                )
                batch.append("")
                return updated

            record = await self._memory_store.write(work)
            await self._projector.project(key, require_writer=lease.require_current)
            return record

    @staticmethod
    def _correction_episode(
        key: GraphKey, old: FactRecord, fact: str, now: datetime
    ) -> EpisodeRecord:
        """Describe the direct write that records a corrected statement."""
        uuid = UUIDFactory.deterministic("correction", old.uuid, now.isoformat())
        return EpisodeRecord(
            uuid=uuid,
            tenant=key.tenant,
            graph_uuid=key.graph_uuid,
            content=fact,
            source="fact_triple",
            reference_time=now,
            source_id=f"episode:{uuid}",
            source_class=SourceClass.UNLABELED,
            processed=True,
            created_at=now,
        )
