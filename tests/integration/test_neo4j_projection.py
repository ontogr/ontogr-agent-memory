"""Tests the Neo4j projection adapter on the compose Neo4j server."""

from __future__ import annotations

import os
import uuid

import pytest

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.graphstore.neo4j.driver import Neo4jDriver
from ontogr_mem.graphstore.neo4j.projection import Neo4jProjection
from ontogr_mem.inference.ports import ContentHash
from ontogr_mem.models.common import GraphKey
from ontogr_mem.projection.ops import (
    Delete,
    MentionReference,
    UpsertClaim,
    UpsertEntity,
    UpsertEpisode,
    UpsertFact,
)


DEFAULT_URL = "bolt://neo4j:memorytest123@localhost:17687?database=neo4j"


@pytest.fixture
def graph_key() -> GraphKey:
    """Return a unique tenant and graph for one test."""
    return GraphKey(tenant=f"proj_{uuid.uuid4().hex}", graph_uuid=uuid.uuid4().hex)


@pytest.fixture
async def neo4j(graph_key):
    """Yield an adapter with an ensured graph and drop the graph afterwards."""
    url = os.environ.get("INTEGRATION_NEO4J_URL", DEFAULT_URL)
    driver = Neo4jDriver.from_url(url)
    adapter = Neo4jProjection(driver, model="integration-model")
    await adapter.ensure_graph(graph_key, 3)
    try:
        yield adapter, driver
    finally:
        await adapter.drop_graph(graph_key)
        await driver.close()


class TestNeo4jProjection:
    """Checks projection writes, idempotency, refusal and isolation."""

    async def test_apply_creates_nodes_edges_properties_and_indexes(
        self, neo4j, graph_key
    ):
        """Applying each op writes nodes, edges, vectors and indexes."""
        adapter, driver = neo4j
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
            "MATCH (n:Entity {tenant: $tenant, graph_uuid: $graph_uuid, uuid: $uuid}) "
            "RETURN n.name AS name, n.labels AS labels, n.is_user AS is_user, "
            "n.attr_age AS age, n.name_embedding AS embedding",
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
            "MATCH (n:Entity {tenant: $tenant, graph_uuid: $graph_uuid, uuid: $uuid}) "
            "RETURN labels(n) AS labels",
            {"uuid": "entity-1"},
        )
        assert "User" in labels[0]["labels"]

        rows = await driver.query(
            graph_key,
            "MATCH (n:Episodic {tenant: $tenant, graph_uuid: $graph_uuid, "
            "uuid: $uuid}) "
            "RETURN n.content AS content, n.meta_source AS source, "
            "n.content_embedding AS embedding",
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
            "MATCH (:Episodic {tenant: $tenant, graph_uuid: $graph_uuid, uuid: $uuid})"
            "-[m:MENTIONS]->(n:Entity) "
            "RETURN m.uuid AS uuid, n.uuid AS entity",
            {"uuid": "episode-1"},
        )
        assert mentions == [{"uuid": "mention-1", "entity": "entity-2"}]

        rows = await driver.query(
            graph_key,
            "MATCH (n:Claim {tenant: $tenant, graph_uuid: $graph_uuid, uuid: $uuid}) "
            "RETURN n.fact AS fact, n.fact_embedding AS embedding",
            {"uuid": "claim-1"},
        )
        assert rows == [{"fact": "Ada knows Grace", "embedding": [1.0, 2.0, 3.0]}]

        rows = await driver.query(
            graph_key,
            "MATCH (:Entity {tenant: $tenant, graph_uuid: $graph_uuid, uuid: $source})"
            "-[r:RELATES_TO {tenant: $tenant, graph_uuid: $graph_uuid, uuid: $uuid}]->"
            "(:Entity {tenant: $tenant, graph_uuid: $graph_uuid, uuid: $target}) "
            "RETURN r.name AS name, r.claim_uuids AS claims, "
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

        indexes = await driver.auto_commit(
            graph_key, "SHOW INDEXES YIELD name, type RETURN name, type"
        )
        index_types = {row["name"]: row["type"] for row in indexes}
        assert index_types["am_ft_entity"] == "FULLTEXT"
        assert index_types["am_ft_relates_to"] == "FULLTEXT"

    async def test_reapplying_batch_is_idempotent(self, neo4j, graph_key):
        """Applying the same batch twice leaves two entities and one fact."""
        adapter, driver = neo4j
        batch = [
            UpsertEntity(uuid="entity-1", name="Ada"),
            UpsertEntity(uuid="entity-2", name="Grace"),
            UpsertFact(
                uuid="fact-1",
                subject_uuid="entity-1",
                predicate="KNOWS",
                object_uuid="entity-2",
                fact="Ada knows Grace",
            ),
        ]

        await adapter.apply(graph_key, batch, {})
        await adapter.apply(graph_key, batch, {})

        entities = await driver.query(
            graph_key,
            "MATCH (n:Entity {tenant: $tenant, graph_uuid: $graph_uuid}) "
            "RETURN count(n) AS total",
        )
        facts = await driver.query(
            graph_key,
            "MATCH ()-[r:RELATES_TO {tenant: $tenant, graph_uuid: $graph_uuid}]->() "
            "RETURN count(r) AS total",
        )
        assert entities[0]["total"] == 2
        assert facts[0]["total"] == 1

    async def test_episode_update_drops_mentions_missing_from_its_list(
        self, neo4j, graph_key
    ):
        """An episode update keeps only the mentions in its complete list."""
        adapter, driver = neo4j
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
            "MATCH (:Episodic {tenant: $tenant, graph_uuid: $graph_uuid, "
            "uuid: $episode})-[:MENTIONS]->(n:Entity) "
            "RETURN n.uuid AS entity ORDER BY entity",
            {"episode": "episode-1"},
        )
        assert [row["entity"] for row in rows] == ["entity-1"]

    async def test_projected_text_with_nul_bytes_is_stored_without_them(
        self, neo4j, graph_key
    ):
        """A NUL byte in episode content or a mention name does not fail the write."""
        adapter, driver = neo4j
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
            "MATCH (e:Episodic {tenant: $tenant, graph_uuid: $graph_uuid, "
            "uuid: $episode}) RETURN e.content AS content",
            {"episode": "episode-nul"},
        )
        assert rows[0]["content"] == "Ada knows Grace"

    async def test_ensure_graph_refuses_another_dimension(self, neo4j, graph_key):
        """A second ensure with a different width is refused."""
        adapter, _ = neo4j
        with pytest.raises(ConfigurationError):
            await adapter.ensure_graph(graph_key, 4)

    async def test_delete_removes_projected_records(self, neo4j, graph_key):
        """Delete ops remove the named fact and entity nodes."""
        adapter, driver = neo4j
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
            graph_key,
            "MATCH (n:Entity {tenant: $tenant, graph_uuid: $graph_uuid}) "
            "RETURN count(n) AS total",
        )
        assert rows[0]["total"] == 1

    async def test_graphs_with_the_same_identifiers_stay_isolated(self):
        """Two graphs with the same uuids and names do not see each other."""
        url = os.environ.get("INTEGRATION_NEO4J_URL", DEFAULT_URL)
        driver = Neo4jDriver.from_url(url)
        first = GraphKey(tenant=f"iso_{uuid.uuid4().hex}", graph_uuid="shared")
        second = GraphKey(tenant=f"iso_{uuid.uuid4().hex}", graph_uuid="shared")
        adapter = Neo4jProjection(driver, model="integration-model")
        ops = [UpsertEntity(uuid="entity-1", name="Ada")]
        try:
            await adapter.ensure_graph(first, 3)
            await adapter.ensure_graph(second, 3)
            await adapter.apply(first, ops, {})
            await adapter.apply(second, ops, {})

            await adapter.drop_graph(first)
            remaining = await driver.query(
                second,
                "MATCH (n:Entity {tenant: $tenant, graph_uuid: $graph_uuid}) "
                "RETURN count(n) AS total",
            )
            dropped = await driver.query(
                first,
                "MATCH (n:Entity {tenant: $tenant, graph_uuid: $graph_uuid}) "
                "RETURN count(n) AS total",
            )
        finally:
            await adapter.drop_graph(first)
            await adapter.drop_graph(second)
            await driver.close()

        assert remaining[0]["total"] == 1
        assert dropped[0]["total"] == 0
