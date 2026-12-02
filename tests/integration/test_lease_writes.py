"""Verify graph writes roll back when their writer lease is lost."""

import asyncio
import os
from collections.abc import Callable
from sqlite3 import connect
from typing import Any

import pytest

from ontogr_mem.inference.embedders import EmbeddingCache
from ontogr_mem.ingestion.documents.processor import DocumentIngestionProcessor
from ontogr_mem.ingestion.lease import (
    GraphWriterLease,
    TaskLeaseLostError,
    WriterLeaseLostError,
)
from ontogr_mem.ingestion.pipeline import EpisodeEnricher
from ontogr_mem.ingestion.session import GraphTaskSession
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.models.ontology import EntityType
from ontogr_mem.models.tasks import TaskResult
from ontogr_mem.projection.projector import OutboxProjector


pytestmark = pytest.mark.skipif(
    os.getenv("INTEGRATION_BACKEND", "sqlite") == "postgres",
    reason="SQLite trigger syntax is not supported by PostgreSQL.",
)


class FlakyWriteStore:
    """Delegate to a memory store and fail one write with a connection error."""

    def __init__(self, store: Any, failing_write: int) -> None:
        """Wrap the store and choose which write, counted from one, fails."""
        self._store = store
        self._failing_write = failing_write
        self._writes = 0

    async def write(self, work: Callable[[Any], Any]) -> Any:
        """Fail the chosen write and delegate every other one."""
        self._writes += 1
        if self._writes == self._failing_write:
            raise ConnectionError("The store dropped the connection.")
        return await self._store.write(work)


class StubEmbedder:
    """Provide vectors without an external model service."""

    model_name = "lease-test"
    dimensions = 2

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return a stable vector for every input."""
        return [[0.0, 1.0] for _ in texts]


class IntrudingSummarizer:
    """Steal a task lease while returning an entity summary."""

    def __init__(self, database_path: str, task_uuid: str) -> None:
        """Remember the task row changed during summary generation."""
        self._database_path = database_path
        self._task_uuid = task_uuid

    async def summarize(self, **kwargs: Any) -> dict[int, str]:
        """Move task ownership and return a summary for the first entity."""
        with connect(self._database_path) as connection:
            connection.execute(
                "UPDATE tasks SET lease_owner = 'intruder' WHERE uuid = ?",
                (self._task_uuid,),
            )
        return {0: "Summary from stale worker"}


def install_writer_triggers(database_path: str) -> None:
    """Move graph writer ownership to another owner after each acquisition."""
    with connect(database_path) as connection:
        connection.executescript(
            """
            CREATE TRIGGER lose_writer_after_insert
            AFTER INSERT ON graph_state
            WHEN NEW.writer_owner IS NOT NULL AND NEW.writer_owner != 'intruder'
            BEGIN
                UPDATE graph_state SET writer_owner = 'intruder'
                WHERE graph_uuid = NEW.graph_uuid;
            END;
            CREATE TRIGGER lose_writer_after_owner_update
            AFTER UPDATE OF writer_owner ON graph_state
            WHEN NEW.writer_owner IS NOT NULL AND NEW.writer_owner != 'intruder'
            BEGIN
                UPDATE graph_state SET writer_owner = 'intruder'
                WHERE graph_uuid = NEW.graph_uuid;
            END;
            """
        )


def graph_write_snapshot(database_path: str) -> dict[str, list[tuple[Any, ...]]]:
    """Return stored rows that a direct edge update can change."""
    tables = (
        "entities",
        "episodes",
        "mentions",
        "claims",
        "facts",
        "fact_history",
        "outbox",
    )
    with connect(database_path) as connection:
        return {
            table: connection.execute(
                f"SELECT * FROM {table} ORDER BY rowid"
            ).fetchall()
            for table in tables
        }


class TestLeaseWrites:
    """Check direct writes reject a lost writer lease before committing."""

    async def test_node_update_rolls_back_after_writer_lease_is_lost(
        self, memory_factory: Callable[..., Any], settings: Any
    ) -> None:
        """A stale lease cannot commit a node update."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="lease-node")
        node = await memory.graph.node.add(graph.uuid, nodes=[NodeInput(name="Before")])
        task = await memory.task.wait(node.uuid, timeout=10)
        node_uuid = task.result.node_uuids[0]
        before = await memory._memory_store.read(
            lambda transaction: transaction.get_entities(graph.uuid, [node_uuid])[0]
        )
        install_writer_triggers(settings.state_url.removeprefix("sqlite:///"))
        with pytest.raises(WriterLeaseLostError):
            await memory.graph.node.update(graph.uuid, node_uuid, name="After")
        after = await memory._memory_store.read(
            lambda transaction: transaction.get_entities(graph.uuid, [node_uuid])[0]
        )
        assert after.name == before.name

    async def test_ontology_replace_rolls_back_after_writer_lease_is_lost(
        self, memory_factory: Callable[..., Any], settings: Any
    ) -> None:
        """A stale lease cannot commit an ontology replacement."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="lease-ontology")
        before = await memory.graph.get_ontology(graph.uuid)
        install_writer_triggers(settings.state_url.removeprefix("sqlite:///"))
        with pytest.raises(WriterLeaseLostError):
            await memory.graph.set_ontology(
                graph.uuid, entity_types=[EntityType(name="Person")], edge_types=[]
            )
        after = await memory.graph.get_ontology(graph.uuid)
        assert after == before

    async def test_edge_update_rolls_back_after_writer_lease_is_lost(
        self, memory_factory: Callable[..., Any], settings: Any
    ) -> None:
        """A stale lease cannot commit a fact update."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="lease-edge")
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="KNOWS",
            fact="Lyra knows Orion",
        )
        done = await memory.task.wait(added.task.uuid, timeout=10)
        database_path = settings.state_url.removeprefix("sqlite:///")
        before = graph_write_snapshot(database_path)
        install_writer_triggers(database_path)

        with pytest.raises(WriterLeaseLostError):
            await memory.graph.edge.update(
                graph.uuid, added.edge_uuid, fact="Lyra trusts Orion"
            )

        after = graph_write_snapshot(database_path)
        assert done.status == "succeeded"
        assert after == before

    async def test_episode_update_rolls_back_after_writer_lease_is_lost(
        self, memory_factory: Callable[..., Any], settings: Any
    ) -> None:
        """A stale lease cannot commit episode metadata."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="lease-episode")
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="KNOWS",
            fact="Lyra knows Orion",
        )
        done = await memory.task.wait(added.task.uuid, timeout=10)
        episode_uuid = done.result.episode_uuid
        before = await memory.graph.episode.get(graph.uuid, episode_uuid)
        install_writer_triggers(settings.state_url.removeprefix("sqlite:///"))

        with pytest.raises(WriterLeaseLostError):
            await memory.graph.episode.update(
                graph.uuid, episode_uuid, metadata={"source": "changed"}
            )

        after = await memory.graph.episode.get(graph.uuid, episode_uuid)
        assert after.metadata == before.metadata

    async def test_user_node_creation_rolls_back_after_writer_lease_is_lost(
        self, memory_factory: Callable[..., Any], settings: Any
    ) -> None:
        """A stale lease cannot commit the initial user node."""
        memory = await memory_factory(embedder=StubEmbedder())
        user = await memory.user.create(user_id="lease-user", first_name="Ada")
        install_writer_triggers(settings.state_url.removeprefix("sqlite:///"))
        with pytest.raises(WriterLeaseLostError):
            await memory.user.get_node(user.uuid)
        node = await memory._memory_store.read(
            lambda transaction: transaction.find_user_entity(user.graph_uuid)
        )
        assert node is None

    async def test_episode_enrichment_skips_summary_after_task_lease_is_lost(
        self, memory_factory: Callable[..., Any], settings: Any
    ) -> None:
        """Do not save an episode summary after another worker claims the task."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="lease-summary")
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="KNOWS",
            fact="Lyra knows Orion",
        )
        done = await memory.task.wait(added.task.uuid, timeout=10)
        episode_uuid = done.result.episode_uuid
        node_uuid = done.result.node_uuids[0]
        session = await self._claimed_session(memory, graph.uuid)
        summarizer = IntrudingSummarizer(
            settings.state_url.removeprefix("sqlite:///"), session.task_uuid
        )
        enricher = EpisodeEnricher(
            memory._memory_store,
            summarizer,
            EmbeddingCache(memory._memory_store, StubEmbedder()),
        )
        episode = await memory._memory_store.read(
            lambda transaction: transaction.get_episode(graph.uuid, episode_uuid)
        )

        with pytest.raises(TaskLeaseLostError):
            await enricher.enrich(
                session.key, episode, [node_uuid], session.task_uuid, guard=session
            )

        node = await memory._memory_store.read(
            lambda transaction: transaction.get_entities(graph.uuid, [node_uuid])[0]
        )
        assert node.summary is None

    async def test_document_enrichment_skips_summary_after_task_lease_is_lost(
        self, memory_factory: Callable[..., Any], settings: Any
    ) -> None:
        """Document chunk summaries use the same task and writer guard."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="lease-document")
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Lyra"),
            target_node=EdgeNodeRef(name="Orion"),
            fact_name="KNOWS",
            fact="Lyra knows Orion",
        )
        done = await memory.task.wait(added.task.uuid, timeout=10)
        episode_uuid = done.result.episode_uuid
        node_uuid = done.result.node_uuids[0]
        session = await self._claimed_session(memory, graph.uuid)
        summarizer = IntrudingSummarizer(
            settings.state_url.removeprefix("sqlite:///"), session.task_uuid
        )
        enricher = EpisodeEnricher(
            memory._memory_store,
            summarizer,
            EmbeddingCache(memory._memory_store, StubEmbedder()),
        )
        processor = DocumentIngestionProcessor(
            memory._memory_store,
            OutboxProjector(memory._memory_store, memory._projection),
            None,
            enricher,
        )

        with pytest.raises(TaskLeaseLostError):
            await processor._enrich(
                session,
                TaskResult(episode_uuids=[episode_uuid], node_uuids=[node_uuid]),
            )

        node = await memory._memory_store.read(
            lambda transaction: transaction.get_entities(graph.uuid, [node_uuid])[0]
        )
        assert node.summary is None

    async def test_transient_renewal_failure_keeps_the_writer_lease(
        self, memory_factory: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A renewal that fails once does not end the lease within its TTL."""
        monkeypatch.setattr(GraphWriterLease, "TTL_SECONDS", 0.3)
        memory = await memory_factory()
        graph = await memory.graph.create(graph_id="lease-renewal")
        store = FlakyWriteStore(memory._memory_store, failing_write=2)
        lease = GraphWriterLease(store, graph.uuid)

        async with lease as held:
            assert held
            await asyncio.sleep(0.5)
            await store.write(lease.require_current)

    async def _claimed_session(self, memory: Any, graph_uuid: str) -> GraphTaskSession:
        """Create a live task lease for an enrichment guard check."""

        def claim(transaction: Any) -> Any:
            transaction.insert_task(memory._tenant, graph_uuid, "test.enrichment", {})
            claimed = transaction.claim_task(
                "worker", 30, tenant=memory._tenant, types={"test.enrichment"}
            )
            if claimed is None:
                raise RuntimeError("The test task was not claimed.")
            return claimed

        claimed = await memory._memory_store.write(claim)
        projector = OutboxProjector(memory._memory_store, memory._projection)
        return GraphTaskSession(memory._memory_store, projector, claimed)
