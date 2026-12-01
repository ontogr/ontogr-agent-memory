"""Tests the FalkorDB projection adapter and the outbox projector."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from typing import Any

import pytest

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.graphstore.falkordb.driver import FalkorDriver
from ontogr_mem.graphstore.falkordb.projection import FalkorProjection
from ontogr_mem.inference.ports import ContentHash
from ontogr_mem.ingestion.lease import WriterLeaseLostError
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.records import GraphEmbedding, OutboxRow
from ontogr_mem.projection.ops import (
    Delete,
    MentionReference,
    ProjectionOpCodec,
    UpsertClaim,
    UpsertEntity,
    UpsertEpisode,
    UpsertFact,
)
from ontogr_mem.projection.projector import OutboxProjector


@dataclass
class _InMemoryStore:
    """In-memory store that exposes only the projector's read and write ports."""

    rows: list[OutboxRow]
    embedding: GraphEmbedding | None
    vectors: dict[str, list[float]]
    applied: list[int]
    errors: dict[str, Any]

    async def read(self, work):
        return work(self._transaction())

    async def write(self, work):
        return work(self._transaction())

    async def close(self):
        return None

    def _transaction(self):
        memory_store = self

        class _Transaction:
            def pending_outbox(self, graph_uuid, limit):
                return [
                    row
                    for row in memory_store.rows
                    if row.graph_uuid == graph_uuid
                    and row.seq not in memory_store.applied
                ][:limit]

            def mark_outbox_applied(self, seqs):
                memory_store.applied.extend(seqs)

            def set_task_error(self, task_uuid, error):
                memory_store.errors[task_uuid] = error

            def get_graph_embedding(self, tenant, graph_uuid):
                return memory_store.embedding

            def get_embeddings(self, model, text_hashes):
                return {
                    key: value
                    for key, value in memory_store.vectors.items()
                    if key in text_hashes
                }

        return _Transaction()


class _RecordingProjection:
    """Projection that records applied operations and fails on demand."""

    def __init__(self, fail: bool = False) -> None:
        self.batches: list[list[Any]] = []
        self.fail = fail

    async def ensure_graph(self, key, dimensions):
        return None

    async def drop_graph(self, key):
        return None

    async def apply(self, key, ops, vectors):
        if self.fail:
            raise RuntimeError("apply failed")
        self.batches.append(ops)


@pytest.fixture
def graph_key() -> GraphKey:
    """Return a unique tenant and graph for one test."""
    return GraphKey(tenant=f"proj_{uuid.uuid4().hex}", graph_uuid=uuid.uuid4().hex)


@pytest.fixture
async def falkor(graph_key):
    """Yield an adapter with an ensured FalkorDB graph and clean it up."""
    url = os.environ.get("INTEGRATION_FALKORDB_URL", "redis://localhost:16379")
    driver = FalkorDriver.from_url(url)
    adapter = FalkorProjection(driver, model="integration-model")
    await adapter.ensure_graph(graph_key, 3)
    try:
        yield adapter, driver
    finally:
        await adapter.drop_graph(graph_key)
        await driver.close()


class TestFalkorProjection:
    """Checks projection writes, idempotency, refusal and projector retries."""

    async def test_apply_creates_nodes_edges_properties_and_indexes(
        self, falkor, graph_key
    ):
        """Applying each op writes nodes, edges, vectors and indexes."""
        adapter, driver = falkor
        entity = UpsertEntity(
            uuid="entity-1",
            name="Ada",
            labels=["Person"],
            is_user=True,
            attributes={"age": 36},
            created_at="2026-01-01T00:00:00+00:00",
        )
        other = UpsertEntity(uuid="entity-2", name="Grace", labels=["Person"])
        episode = UpsertEpisode(
            uuid="episode-1",
            content="Ada knows Grace",
            source="text",
            metadata={"source": ["chat"]},
            mentions=[
                MentionReference(uuid="mention-1", entity_uuid="entity-2", name="Grace")
            ],
        )
        claim = UpsertClaim(
            uuid="claim-1",
            fact="Ada knows Grace",
            kind="assert",
            modality="asserted",
            subject_uuid="entity-1",
            predicate="KNOWS",
            object_uuid="entity-2",
            episode_uuid="episode-1",
        )
        fact = UpsertFact(
            uuid="fact-1",
            subject_uuid="entity-1",
            predicate="KNOWS",
            object_uuid="entity-2",
            fact="Ada knows Grace",
            claim_uuids=["claim-1"],
            attributes={"strength": 3},
        )
        vectors = {
            ContentHash.of(text): [1.0, 2.0, 3.0]
            for text in ("Ada", "Grace", "Ada knows Grace")
        }

        await adapter.apply(graph_key, [entity, other, episode, claim, fact], vectors)

        rows = await driver.query(
            graph_key,
            "MATCH (n:Entity {uuid: $uuid}) RETURN n.name AS name, n.labels AS labels, "
            "n.is_user AS is_user, n.attr_age AS age, n.name_embedding AS embedding",
            {"uuid": "entity-1"},
        )
        assert rows == [
            {
                "name": "Ada",
                "labels": ["Person"],
                "is_user": True,
                "age": 36,
                "embedding": [1.0, 2.0, 3.0],
            }
        ]

        labels = await driver.query(
            graph_key,
            "MATCH (n:Entity {uuid: $uuid}) RETURN labels(n) AS labels",
            {"uuid": "entity-1"},
        )
        assert "User" in labels[0]["labels"]

        rows = await driver.query(
            graph_key,
            "MATCH (n:Episodic {uuid: $uuid}) RETURN n.content AS content, "
            "n.meta_source AS source, n.content_embedding AS embedding",
            {"uuid": "episode-1"},
        )
        assert rows == [
            {
                "content": "Ada knows Grace",
                "source": ["chat"],
                "embedding": [1.0, 2.0, 3.0],
            }
        ]

        mentions = await driver.query(
            graph_key,
            "MATCH (:Episodic {uuid: $uuid})-[m:MENTIONS]->(n:Entity) "
            "RETURN m.uuid AS uuid, n.uuid AS entity",
            {"uuid": "episode-1"},
        )
        assert mentions == [{"uuid": "mention-1", "entity": "entity-2"}]

        rows = await driver.query(
            graph_key,
            "MATCH (n:Claim {uuid: $uuid}) RETURN n.fact AS fact, "
            "n.fact_embedding AS embedding",
            {"uuid": "claim-1"},
        )
        assert rows == [{"fact": "Ada knows Grace", "embedding": [1.0, 2.0, 3.0]}]

        rows = await driver.query(
            graph_key,
            "MATCH (:Entity {uuid: $source})-[r:RELATES_TO {uuid: $uuid}]->"
            "(:Entity {uuid: $target}) RETURN r.name AS name, r.claim_uuids AS claims, "
            "r.attr_strength AS strength, r.fact_embedding AS embedding",
            {"uuid": "fact-1", "source": "entity-1", "target": "entity-2"},
        )
        assert rows == [
            {
                "name": "KNOWS",
                "claims": ["claim-1"],
                "strength": 3,
                "embedding": [1.0, 2.0, 3.0],
            }
        ]

        index_rows = await driver.query(graph_key, "CALL db.indexes()")
        fields = {field for row in index_rows for field in row["properties"]}
        kinds = {
            kind
            for row in index_rows
            for kinds in row["types"].values()
            for kind in kinds
        }
        assert {"name", "summary", "content", "fact"} <= fields
        assert {"name_embedding", "content_embedding", "fact_embedding"} <= fields
        assert {"RANGE", "FULLTEXT", "VECTOR"} <= kinds

    async def test_reapplying_batch_is_idempotent(self, falkor, graph_key):
        """Applying the same batch twice leaves two entities and one fact."""
        adapter, driver = falkor
        entity = UpsertEntity(uuid="entity-1", name="Ada")
        other = UpsertEntity(uuid="entity-2", name="Grace")
        fact = UpsertFact(
            uuid="fact-1",
            subject_uuid="entity-1",
            predicate="KNOWS",
            object_uuid="entity-2",
            fact="Ada knows Grace",
        )
        batch = [entity, other, fact]

        await adapter.apply(graph_key, batch, {})
        await adapter.apply(graph_key, batch, {})

        entities = await driver.query(
            graph_key, "MATCH (n:Entity) RETURN count(n) AS total"
        )
        facts = await driver.query(
            graph_key, "MATCH ()-[r:RELATES_TO]->() RETURN count(r) AS total"
        )
        assert entities[0]["total"] == 2
        assert facts[0]["total"] == 1

    async def test_episode_update_drops_mentions_missing_from_its_list(
        self, falkor, graph_key
    ):
        """An episode update keeps only the mentions in its complete list."""
        adapter, driver = falkor
        entities = [
            UpsertEntity(uuid="entity-1", name="Ada"),
            UpsertEntity(uuid="entity-2", name="Grace"),
        ]
        first_mentions = [
            MentionReference(uuid="mention-1", entity_uuid="entity-1", name="Ada"),
            MentionReference(uuid="mention-2", entity_uuid="entity-2", name="Grace"),
        ]
        await adapter.apply(
            graph_key,
            [
                *entities,
                UpsertEpisode(
                    uuid="episode-1",
                    content="Ada and Grace",
                    mentions=first_mentions,
                ),
            ],
            {},
        )

        await adapter.apply(
            graph_key,
            [
                UpsertEpisode(
                    uuid="episode-1",
                    content="Ada and Grace",
                    mentions=[first_mentions[0]],
                )
            ],
            {},
        )

        rows = await driver.query(
            graph_key,
            "MATCH (:Episodic {uuid: $episode})-[:MENTIONS]->(n:Entity) "
            "RETURN n.uuid AS entity ORDER BY entity",
            {"episode": "episode-1"},
        )
        assert [row["entity"] for row in rows] == ["entity-1"]

    async def test_projected_text_with_nul_bytes_is_stored_without_them(
        self, falkor, graph_key
    ):
        """A NUL byte in episode content or a mention name does not fail the write."""
        adapter, driver = falkor
        await adapter.apply(
            graph_key,
            [
                UpsertEntity(uuid="entity-1", name="Ada"),
                UpsertEpisode(
                    uuid="episode-nul",
                    content="Ada\x00 knows Grace",
                    mentions=[
                        MentionReference(
                            uuid="mention-nul", entity_uuid="entity-1", name="A\x00da"
                        )
                    ],
                ),
            ],
            {},
        )

        rows = await driver.query(
            graph_key,
            "MATCH (e:Episodic {uuid: $episode}) RETURN e.content AS content",
            {"episode": "episode-nul"},
        )
        assert rows[0]["content"] == "Ada knows Grace"

    async def test_ensure_graph_refuses_another_dimension(self, falkor, graph_key):
        """A second ensure with a different width is refused."""
        adapter, _ = falkor
        with pytest.raises(ConfigurationError):
            await adapter.ensure_graph(graph_key, 4)

    async def test_delete_removes_projected_records(self, falkor, graph_key):
        """Delete ops remove the named fact and entity nodes."""
        adapter, driver = falkor
        await adapter.apply(
            graph_key,
            [
                UpsertEntity(uuid="entity-1", name="Ada"),
                UpsertEntity(uuid="entity-2", name="Grace"),
                UpsertFact(
                    uuid="fact-1",
                    subject_uuid="entity-1",
                    predicate="KNOWS",
                    object_uuid="entity-2",
                    fact="Ada knows Grace",
                ),
                Delete("fact", "fact-1"),
                Delete("entity", "entity-1"),
            ],
            {},
        )
        rows = await driver.query(
            graph_key, "MATCH (n:Entity) RETURN count(n) AS total"
        )
        assert rows[0]["total"] == 1

    async def test_projector_applies_in_order_and_marks_applied(self, graph_key):
        """The projector drains batches and marks each outbox row applied."""
        entity = ProjectionOpCodec.encode(UpsertEntity(uuid="entity-1", name="Ada"))
        rows = [
            OutboxRow(1, graph_key.graph_uuid, "task-1", entity),
            OutboxRow(2, graph_key.graph_uuid, "task-1", entity),
        ]
        memory_store = _InMemoryStore(rows, None, {}, [], {})
        projection = _RecordingProjection()

        await OutboxProjector(memory_store, projection).project(
            graph_key, require_writer=lambda transaction: None, batch_size=1
        )

        assert memory_store.applied == [1, 2]
        assert len(projection.batches) == 2

    async def test_projector_failure_keeps_rows_pending_and_sets_error(self, graph_key):
        """A failed apply leaves rows pending and records projection_failed."""
        entity = ProjectionOpCodec.encode(UpsertEntity(uuid="entity-1", name="Ada"))
        rows = [OutboxRow(1, graph_key.graph_uuid, "task-1", entity)]
        memory_store = _InMemoryStore(rows, None, {}, [], {})
        projection = _RecordingProjection(fail=True)

        with pytest.raises(RuntimeError):
            await OutboxProjector(memory_store, projection).project(
                graph_key, require_writer=lambda transaction: None
            )

        assert memory_store.applied == []
        assert memory_store.errors["task-1"].code == "projection_failed"
        assert (
            FalkorDriver.graph_name(graph_key)
            == f"{graph_key.tenant}__{graph_key.graph_uuid}"
        )

    async def test_projector_clears_task_error_after_retry_succeeds(self, graph_key):
        """A retry that applies the batch clears projection_failed on its tasks."""
        entity = ProjectionOpCodec.encode(UpsertEntity(uuid="entity-1", name="Ada"))
        rows = [OutboxRow(1, graph_key.graph_uuid, "task-1", entity)]
        memory_store = _InMemoryStore(rows, None, {}, [], {})
        projection = _RecordingProjection(fail=True)
        projector = OutboxProjector(memory_store, projection)
        with pytest.raises(RuntimeError):
            await projector.project(graph_key, require_writer=lambda transaction: None)

        projection.fail = False
        await projector.project(graph_key, require_writer=lambda transaction: None)

        assert memory_store.applied == [1]
        assert memory_store.errors["task-1"] is None

    async def test_projector_does_not_ack_after_writer_lease_is_lost(self, graph_key):
        """A lease lost during backend apply prevents the outbox acknowledgement."""
        entity = ProjectionOpCodec.encode(UpsertEntity(uuid="entity-1", name="Ada"))
        memory_store = _InMemoryStore(
            [OutboxRow(1, graph_key.graph_uuid, "task-1", entity)], None, {}, [], {}
        )
        projection = _RecordingProjection()
        writer_is_current = True

        def require_writer(transaction):
            if not writer_is_current:
                raise WriterLeaseLostError("The graph writer lease expired.")

        async def lose_writer_after_apply(key, ops, vectors):
            nonlocal writer_is_current
            writer_is_current = False
            projection.batches.append(ops)

        projection.apply = lose_writer_after_apply

        with pytest.raises(WriterLeaseLostError, match="writer lease"):
            await OutboxProjector(memory_store, projection).project(
                graph_key, require_writer=require_writer
            )

        assert memory_store.applied == []
