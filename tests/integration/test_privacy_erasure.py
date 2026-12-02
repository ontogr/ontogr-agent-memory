"""Exercise erasure across every store that holds a person's data.

The scan helpers read storage independently of the erasure planner, so a new
write path cannot make an assertion pass by leaving itself out of the plan.
Model replies for episode ingestion are replayed from a recording. Set
``MEMORY_TEST_RECORD=1`` to capture them again.
"""

import asyncio
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from falkordb.asyncio import FalkorDB
from falkordb.asyncio.graph import AsyncGraph
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.errors import ConfigurationError, StaleVersionError
from ontogr_mem.governance.audit import AuditChain
from ontogr_mem.inference.ports import ContentHash
from ontogr_mem.models.context import Instruction
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.graphs import Graph
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.models.ontology import EdgeType
from ontogr_mem.models.policy import AuthorityPolicy
from ontogr_mem.models.records import (
    DocumentRecord,
    EntityRecord,
    EpisodeRecord,
    JudgmentRecord,
)
from ontogr_mem.privacy.document_erasure import DocumentErasure
from ontogr_mem.privacy.erasure import ErasureService
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.database import StateDatabase
from tests.integration.helpers.replay import RecordedModel, recording_path


_PERSON = "Eira North"
_ALIAS = "Snowglass"
_PHRASE = "quartz lantern"
_SECRET = f"{_PERSON} said the private phrase: {_PHRASE}."
_REFERENCE_TIME = datetime(2025, 1, 15, 12, tzinfo=UTC)


class StubEmbedder:
    """Supply stable vectors without an external embedding service."""

    model_name = "privacy-test"
    dimensions = 2

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector for each supplied text."""
        return [[0.0, 1.0] for _ in texts]


class BlockingExtractionModel(FunctionModel):
    """Hold an episode in analysis until a test releases it."""

    def __init__(
        self, name: str, started: asyncio.Event, release: asyncio.Event
    ) -> None:
        """Hold the first extraction call and emit one simple entity after it."""
        super().__init__(self._respond, model_name=name)
        self._started = started
        self._release = release
        self._calls = 0

    async def _respond(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        """Signal the held stage, wait, then return a deterministic extraction."""
        self._calls += 1
        if self._calls == 1:
            self._started.set()
            await self._release.wait()
        if not info.output_tools:
            raise AssertionError("Extraction did not define an output tool.")
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "entities": [
                            {"name": _PERSON, "type": "person", "quote": _PERSON}
                        ],
                        "claims": [],
                    },
                )
            ]
        )


class HeldDocumentModel(FunctionModel):
    """Hold a document's first analysis call, then return minimal valid outputs."""

    def __init__(self, started: asyncio.Event, release: asyncio.Event) -> None:
        """Hold the first call and emit empty results for the remaining prompts."""
        super().__init__(self._respond, model_name="held-document")
        self._started = started
        self._release = release
        self._calls = 0

    async def _respond(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        """Signal the held stage, wait, then answer each document prompt."""
        self._calls += 1
        if self._calls == 1:
            self._started.set()
            await self._release.wait()
        if not info.output_tools:
            raise AssertionError("Document analysis did not define an output tool.")
        prompt = json.dumps(messages, default=str)
        if "Task: document_profile" in prompt:
            args: dict[str, Any] = {}
        elif "Task: chunk_mentions" in prompt:
            args = {"mentions": []}
        elif "Task: extract_chunk" in prompt:
            args = {"entities": [], "facts": []}
        elif "Task: rolling_summary" in prompt:
            args = {"summary": "done"}
        else:
            raise AssertionError("Unexpected document analysis prompt.")
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=args)]
        )


@pytest.fixture
def recorded_model(request: pytest.FixtureRequest) -> RecordedModel:
    """Replay model replies recorded for the requesting test."""
    module = request.node.module.__name__.split(".")[-1]
    return RecordedModel(recording_path(module, request.node.name))


def _sqlite_bytes(settings: MemorySettings) -> bytes:
    """Read SQLite database, write-ahead log and shared-memory files."""
    database_path = Path(settings.state_url.removeprefix("sqlite:///"))
    files = [
        database_path,
        Path(f"{database_path}-wal"),
        Path(f"{database_path}-shm"),
    ]
    return b"\n".join(path.read_bytes() for path in files if path.exists())


def _table_dump(settings: MemorySettings) -> str:
    """Render every SQLite table independently of the erasure planner."""
    with StateDatabase(settings) as connection:
        tables = connection.list_tables()
        return repr(
            {
                table: connection.execute(f'SELECT * FROM "{table}"').fetchall()
                for table in tables
            }
        )


async def _graph_dump(settings: MemorySettings, tenant: str, graph_uuid: str) -> str:
    """Render every projected node, relationship and index definition."""
    client = FalkorDB.from_url(settings.graph_url)
    try:
        graph = client.select_graph(f"{tenant}__{graph_uuid}")
        records = await graph.query(
            "MATCH (n) RETURN labels(n) AS labels, properties(n) AS properties "
            "UNION ALL MATCH ()-[r]->() "
            "RETURN [type(r)] AS labels, properties(r) AS properties"
        )
        indexes = await graph.list_indices()
        return repr((records.result_set, indexes.result_set))
    finally:
        await client.aclose()


def _audit_verifies(settings: MemorySettings, tenant: str) -> bool:
    """Recompute every audit hash to prove the rewritten chain is intact."""
    with StateDatabase(settings) as connection:
        rows = connection.execute(
            "SELECT * FROM audit_log WHERE tenant=? ORDER BY seq", (tenant,)
        ).fetchall()
    previous = ""
    for row in rows:
        digest = AuditChain.digest(
            seq=row["seq"],
            tenant=row["tenant"],
            actor=row["actor"],
            action=row["action"],
            payload=json.loads(row["payload"]),
            created_at=row["created_at"],
            prev_hash=previous,
        )
        if row["prev_hash"] != previous or row["hash"] != digest:
            return False
        previous = digest
    return True


async def _assert_no_traces(
    settings: MemorySettings, tenant: str, graph_uuid: str, forbidden: list[str]
) -> None:
    """Fail if any independently built string survives in any store."""
    raw = (
        _sqlite_bytes(settings) if settings.state_url.startswith("sqlite:///") else b""
    )
    tables = _table_dump(settings)
    projection = await _graph_dump(settings, tenant, graph_uuid)
    for value in forbidden:
        assert value.encode() not in raw
        assert value not in tables
        assert value not in projection


async def _wait_for_writer_release(settings: MemorySettings, graph_uuid: str) -> None:
    """Return once no worker holds the writer lease of a graph."""
    async with asyncio.timeout(10):
        while True:
            with StateDatabase(settings) as connection:
                row = connection.fetch_one(
                    "SELECT writer_owner FROM graph_state WHERE graph_uuid = ?",
                    (graph_uuid,),
                )
            if row is None or row[0] is None:
                return
            await asyncio.sleep(0.01)


class TestPrivacyErasure:
    """Check dry-run planning, stale plans, and physical data removal."""

    async def test_erasure_requires_projection_for_a_projected_graph(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Refuse to purge a projected graph through a client without a projection."""
        writer = await memory_factory(embedder=StubEmbedder())
        graph = await writer.graph.create()
        task = await writer.graph.node.add(graph.uuid, nodes=[NodeInput(name=_PERSON)])
        result = (await writer.task.wait(task.uuid, timeout=10)).result
        assert result is not None
        node_uuid = result.node_uuids[0]
        memory_store_only = await memory_factory()
        plan = await memory_store_only.privacy.plan_erasure(
            graph.uuid, node_uuid=node_uuid
        )

        with pytest.raises(ConfigurationError, match="projection"):
            await memory_store_only.privacy.erase(
                plan_token=plan.plan_token, actor="operator"
            )

        assert (await writer.graph.node.get(graph.uuid, node_uuid)).name == _PERSON

    async def test_erasure_scrubs_the_name_from_a_kept_document_id(
        self, settings: MemorySettings, tenant: str
    ) -> None:
        """A kept document loses the erased name from its document id."""
        graph_uuid = "44444444-4444-4444-8444-444444444444"
        entity_uuid = "55555555-5555-4555-8555-555555555555"
        document_uuid = "66666666-6666-4666-8666-666666666666"
        created_at = datetime(2025, 1, 15, 12, tzinfo=UTC)
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            await memory_store.write(
                lambda transaction: transaction.insert_graph(
                    tenant,
                    Graph(
                        uuid=graph_uuid,
                        graph_id="document-ids",
                        type="standard",
                        name="Document ids",
                        created_at=created_at,
                        updated_at=created_at,
                    ),
                )
            )
            await memory_store.write(
                lambda transaction: transaction.upsert_entity(
                    tenant,
                    EntityRecord(
                        uuid=entity_uuid,
                        tenant=tenant,
                        graph_uuid=graph_uuid,
                        name=_PERSON,
                        created_at=created_at,
                    ),
                )
            )
            await memory_store.write(
                lambda transaction: transaction.insert_document(
                    DocumentRecord(
                        uuid=document_uuid,
                        tenant=tenant,
                        graph_uuid=graph_uuid,
                        document_id=f"{_PERSON} intake",
                        version=1,
                        title="Quarterly notes",
                        content_hash="kept-document-hash",
                        created_at=created_at,
                    )
                )
            )
            service = ErasureService(
                memory_store, tenant, None, extensions=[DocumentErasure()]
            )
            plan = await service.plan(graph_uuid, node_uuid=entity_uuid)

            erasure = await service.erase(plan_token=plan.plan_token, actor="tester")
            kept = await memory_store.read(
                lambda transaction: transaction.get_document(tenant, document_uuid)
            )
        finally:
            await memory_store.close()

        assert erasure.status == "succeeded"
        assert kept is not None
        assert _PERSON.casefold() not in kept.document_id.casefold()

    async def test_erasure_scrubs_the_name_from_a_kept_graph_id(
        self, settings: MemorySettings, tenant: str
    ) -> None:
        """A kept graph loses the erased name from its user-chosen graph id."""
        graph_uuid = "77777777-7777-4777-8777-777777777777"
        entity_uuid = "88888888-8888-4888-8888-888888888888"
        created_at = datetime(2025, 1, 15, 12, tzinfo=UTC)
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            await memory_store.write(
                lambda transaction: transaction.insert_graph(
                    tenant,
                    Graph(
                        uuid=graph_uuid,
                        graph_id=f"{_PERSON} notebook",
                        type="standard",
                        name="Notebook",
                        created_at=created_at,
                        updated_at=created_at,
                    ),
                )
            )
            await memory_store.write(
                lambda transaction: transaction.upsert_entity(
                    tenant,
                    EntityRecord(
                        uuid=entity_uuid,
                        tenant=tenant,
                        graph_uuid=graph_uuid,
                        name=_PERSON,
                        created_at=created_at,
                    ),
                )
            )
            service = ErasureService(memory_store, tenant, None)
            plan = await service.plan(graph_uuid, node_uuid=entity_uuid)

            erasure = await service.erase(plan_token=plan.plan_token, actor="tester")
            kept = await memory_store.read(
                lambda transaction: transaction.get_graph(tenant, graph_uuid)
            )
        finally:
            await memory_store.close()

        assert erasure.status == "succeeded"
        assert kept is not None
        assert kept.graph_id is not None
        assert _PERSON.casefold() not in kept.graph_id.casefold()
        assert re.fullmatch(r"erased-[0-9a-f]{16} notebook", kept.graph_id)

    async def test_erasing_later_user_keeps_first_users_profile(
        self,
        memory_factory: Callable[..., Any],
        settings: MemorySettings,
    ) -> None:
        """Plan discovery uses the user who owns the selected graph."""
        memory = await memory_factory(embedder=StubEmbedder())
        unrelated = await memory.user.create(
            user_id="unrelated-first",
            email="unrelated@example.invalid",
            first_name="Unrelated",
            last_name="Person",
        )
        target = await memory.user.create(
            user_id="target-second",
            email="target@example.invalid",
            first_name="Target",
            last_name="Person",
        )
        target_node = await memory.user.get_node(target.uuid)
        assert target_node.uuid is not None
        plan = await memory.privacy.plan_erasure(
            target.graph_uuid, node_uuid=target_node.uuid
        )

        task = await memory.privacy.erase(plan_token=plan.plan_token, actor="operator")
        assert (await memory.task.wait(task.uuid, timeout=20)).status == "succeeded"
        remaining = await memory.user.get(unrelated.uuid)
        await memory.close()

        assert (remaining.user_id, remaining.email, remaining.first_name) == (
            "unrelated-first",
            "unrelated@example.invalid",
            "Unrelated",
        )

    @pytest.mark.parametrize(
        "idempotency_key", ["erase-retry-after-projection-failure", None]
    )
    async def test_retry_finishes_cleanup_after_projection_failure(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
        monkeypatch: pytest.MonkeyPatch,
        idempotency_key: str | None,
    ) -> None:
        """A failed projection cleanup stays retryable under the same key."""
        recorded_model = RecordedModel(
            recording_path(
                "test_privacy_erasure",
                "test_erase_removes_identity_from_sqlite_and_falkordb",
            )
        )
        memory = await memory_factory(
            embedder=StubEmbedder(), llm=recorded_model, small_llm=recorded_model
        )
        graph, _user, person_uuid, _episode, _template = await self._seed_all_paths(
            memory, settings, tenant
        )
        plan = await memory.privacy.plan_erasure(graph.uuid, node_uuid=person_uuid)
        delete_graph = AsyncGraph.delete
        attempts = 0

        async def fail_once(self: Any) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("FalkorDB unavailable")
            await delete_graph(self)

        monkeypatch.setattr(AsyncGraph, "delete", fail_once)
        request = {
            "plan_token": plan.plan_token,
            "actor": "privacy operator",
            "idempotency_key": idempotency_key,
        }
        with pytest.raises(RuntimeError, match="FalkorDB unavailable"):
            await memory.privacy.erase(**request)

        retry = await memory.privacy.erase(**request)
        assert retry.status == "succeeded"
        assert attempts == 2
        await memory.close()
        with StateDatabase(settings) as connection:
            rewrite_count = connection.execute(
                "SELECT COUNT(*) FROM audit_log WHERE tenant=? "
                "AND action='erasure_rewrite'",
                (tenant,),
            ).fetchone()[0]
            task_count = connection.execute(
                "SELECT COUNT(*) FROM tasks WHERE tenant=? AND type='privacy.erase'",
                (tenant,),
            ).fetchone()[0]
        assert rewrite_count == 1
        assert task_count == 1
        await _assert_no_traces(
            settings, tenant, graph.uuid, [_PERSON, _ALIAS, _SECRET]
        )

    async def test_plan_does_not_change_rows_and_rejects_stale_version(
        self,
        memory_factory: Callable[..., Any],
        settings: MemorySettings,
    ) -> None:
        """A graph write invalidates the version-bound dry-run plan."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="privacy-plan")
        task = await memory.graph.node.add(
            graph.uuid, nodes=[NodeInput(name="Plan Person")]
        )
        done = await memory.task.wait(task.uuid, timeout=10)
        assert done.status == "succeeded"
        node_uuid = done.result.node_uuids[0]
        # The worker releases its writer lease after the task reports success.
        await _wait_for_writer_release(settings, graph.uuid)
        with StateDatabase(settings) as connection:
            tables = connection.list_tables()
            before = {
                table: connection.execute(f'SELECT * FROM "{table}"').fetchall()
                for table in tables
            }
        plan = await memory.privacy.plan_erasure(graph.uuid, node_uuid=node_uuid)
        with StateDatabase(settings) as connection:
            after = {
                table: connection.execute(f'SELECT * FROM "{table}"').fetchall()
                for table in tables
            }
        assert after == before
        stale = await memory.graph.node.add(
            graph.uuid, nodes=[NodeInput(name="Version Bump")]
        )
        assert (await memory.task.wait(stale.uuid, timeout=10)).status == "succeeded"

        with pytest.raises(StaleVersionError):
            await memory.privacy.erase(plan_token=plan.plan_token, actor="operator")

        assert_artifact(
            recording_path(
                "test_privacy_erasure",
                "test_plan_does_not_change_rows_and_rejects_stale_version",
                kind="artifacts",
            ),
            {"stale_plan_rejected": True, "planned_counts": plan.counts},
        )

    async def _seed_all_paths(
        self, memory: Any, settings: MemorySettings, tenant: str
    ) -> tuple[Any, Any, str, Any, Any]:
        """Seed the person through every public write path the eraser must reach."""
        user = await memory.user.create(
            user_id="erase-user-identifier",
            email="erase.person@example.invalid",
            first_name="Eira",
            last_name="North",
            metadata={"alias": _ALIAS},
        )
        graph = await memory.graph.get(user.uuid)
        node_task = await memory.graph.node.add(
            graph.uuid,
            nodes=[
                NodeInput(
                    name="Eira Snowglass",
                    summary=f"{_PERSON} lives near {_ALIAS} Bay.",
                    attributes={"alias": _ALIAS},
                )
            ],
            idempotency_key="erase-person-node-request",
        )
        node_done = await memory.task.wait(node_task.uuid, timeout=10)
        assert node_done.status == "succeeded"
        person_uuid = node_done.result.node_uuids[0]
        edge = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(uuid=person_uuid),
            target_node=EdgeNodeRef(name="Harbor City"),
            fact_name="LIVES_NEAR",
            fact=f"{_PERSON} lives near {_ALIAS} Bay",
            metadata={"quoted_name": "Eira Snowglass"},
            source_id="erase-source-identifier",
        )
        edge_done = await memory.task.wait(edge.task.uuid, timeout=10)
        assert edge_done.status == "succeeded"
        await memory.graph.node.update(
            graph.uuid,
            person_uuid,
            name=_PERSON,
            summary=f"{_PERSON} keeps {_PHRASE} nearby.",
        )
        await memory.graph.edge.update(
            graph.uuid,
            edge_done.result.edge_uuid,
            fact=f"{_PERSON} updated the statement near {_ALIAS} Bay",
        )
        user_node = await memory.user.get_node(user.uuid)
        await memory.graph.node.update(
            graph.uuid, user_node.uuid, summary=f"{_PERSON} wrote {_PHRASE}."
        )
        episode = await memory.graph.episode.add(
            graph.uuid,
            data=_SECRET,
            reference_time=_REFERENCE_TIME,
            source_description=f"{_ALIAS} interview",
            metadata={"alias": _ALIAS},
            source_id="erase-episode-source",
        )
        await self._seed_document(settings, tenant, graph.uuid)
        episode_done = await memory.task.wait(episode.task.uuid, timeout=30)
        assert episode_done.status in {"succeeded", "partial"}
        await memory.graph.episode.update(
            graph.uuid,
            episode.episode.uuid,
            metadata={"private_note": _SECRET},
        )
        alias_task = await memory.graph.node.add(
            graph.uuid, nodes=[NodeInput(name="Eira S.")]
        )
        alias_done = await memory.task.wait(alias_task.uuid, timeout=10)
        assert alias_done.status == "succeeded"
        merge = await memory.graph.node.merge(
            graph.uuid,
            winner_node_uuid=person_uuid,
            loser_node_uuid=alias_done.result.node_uuids[0],
            actor=_PERSON,
            force=True,
        )
        merge_done = await memory.task.wait(merge.uuid, timeout=10)
        assert merge_done.status == "succeeded"
        await memory.graph.node.unmerge(
            graph.uuid, merge_done.result.merge_uuid, actor="Eira Snowglass"
        )
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            await memory_store.write(
                lambda transaction: transaction.insert_judgment(
                    graph.uuid,
                    JudgmentRecord(
                        uuid="11111111-1111-4111-8111-111111111111",
                        graph_uuid=graph.uuid,
                        subject_uuid=person_uuid,
                        predicate="LIVES_NEAR",
                        claims_hash="deterministic-hash",
                        conflicts=[(_PERSON, _ALIAS)],
                        created_at=episode.episode.created_at,
                    ),
                )
            )
        finally:
            await memory_store.close()
        template = await memory.context.create_template(
            name="erase-template", template=f"Remember this quote: {_SECRET}"
        )
        await memory.user.set_summary_instructions(
            user.uuid, instructions=[Instruction(name="personal_details", text=_PERSON)]
        )
        await memory.instructions.set_default(
            kind="user_summary",
            instructions=[Instruction(name="personal_details", text=_SECRET)],
        )
        await memory.graph.set_instructions(
            graph.uuid,
            instructions=[Instruction(name="extraction", text=f"Ask about {_ALIAS}")],
        )
        policy = await memory.policy.set(
            AuthorityPolicy(),
            actor=_PERSON,
            reason=_SECRET,
            expected_version=0,
            graph_uuid=graph.uuid,
        )
        assert (await memory.task.wait(policy.uuid, timeout=10)).status == "succeeded"
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[],
            edge_types=[EdgeType(name="LIVES_NEAR", cardinality="single")],
        )
        reviews = await memory.graph.review.list(graph.uuid)
        if reviews.items:
            resolved = await memory.graph.review.resolve(
                graph.uuid,
                reviews.items[0].uuid,
                resolution="dismiss",
                actor=_PERSON,
            )
            assert resolved.status == "dismissed"
        return graph, user, person_uuid, episode, template

    async def _seed_document(
        self, settings: MemorySettings, tenant: str, graph_uuid: str
    ) -> None:
        """Store a document row, its analysis and one of its chunk episodes."""
        document_uuid = "22222222-2222-4222-8222-222222222222"
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            await memory_store.write(
                lambda transaction: transaction.insert_document(
                    DocumentRecord(
                        uuid=document_uuid,
                        tenant=tenant,
                        graph_uuid=graph_uuid,
                        document_id="erasure-dossier-doc",
                        version=1,
                        title="Eira North private dossier",
                        content_hash="erasure-dossier-hash",
                        created_at=datetime.now(UTC),
                    )
                )
            )
            await memory_store.write(
                lambda transaction: transaction.update_document(
                    tenant,
                    document_uuid,
                    profile={
                        "title": "Eira North private dossier",
                        "participants": ["Eira North"],
                    },
                    registry={
                        "entries": [{"name": "Eira North"}, {"name": "Snowglass"}]
                    },
                )
            )
            await memory_store.write(
                lambda transaction: transaction.insert_task(
                    tenant,
                    graph_uuid,
                    "graph.document.add",
                    {
                        "document_uuid": document_uuid,
                        "data": "Eira North kept a private dossier about Snowglass.",
                        "document_id": "erasure-dossier-doc",
                        "title": "Eira North private dossier",
                    },
                )
            )
            await memory_store.write(
                lambda transaction: transaction.insert_episode(
                    tenant,
                    EpisodeRecord(
                        uuid="33333333-3333-4333-8333-333333333333",
                        tenant=tenant,
                        graph_uuid=graph_uuid,
                        content="A routine chunk with no personal name.",
                        source="text",
                        document_id="erasure-dossier-doc",
                        document_uuid=document_uuid,
                        reference_time=_REFERENCE_TIME,
                        created_at=datetime.now(UTC),
                    ),
                )
            )
        finally:
            await memory_store.close()
        with StateDatabase(settings) as connection:
            connection.execute(
                "UPDATE tasks SET status = 'failed' "
                "WHERE graph_uuid = ? AND type = 'graph.document.add'",
                (graph_uuid,),
            )

    async def test_erase_removes_identity_from_sqlite_and_falkordb(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
        recorded_model: RecordedModel,
    ) -> None:
        """Seed every write path, erase, then scan storage for the seeded text."""
        memory = await memory_factory(
            embedder=StubEmbedder(), llm=recorded_model, small_llm=recorded_model
        )
        graph, _user, person_uuid, episode, template = await self._seed_all_paths(
            memory, settings, tenant
        )
        plan = await memory.privacy.plan_erasure(graph.uuid, node_uuid=person_uuid)
        erasure = await memory.privacy.erase(
            plan_token=plan.plan_token,
            actor="privacy operator",
            idempotency_key="erase-person-request",
        )
        completed = await memory.task.wait(erasure.uuid, timeout=20)
        assert completed.status == "succeeded"
        assert completed.result is not None
        assert completed.result.counts

        await memory.close()
        forbidden = [
            _PERSON,
            "Snowglass",
            _SECRET,
            "erase.person@example.invalid",
            "erase-user-identifier",
            "erase-source-identifier",
            "erase-episode-source",
            "Eira S.",
            "erase-person-node-request",
            "erasure-dossier-doc",
            "Eira North kept a private dossier about Snowglass.",
        ]
        await _assert_no_traces(settings, tenant, graph.uuid, forbidden)
        assert _audit_verifies(settings, tenant)
        erased_hashes = [ContentHash.of(value) for value in forbidden]
        marks = ",".join("?" for _ in erased_hashes)
        with StateDatabase(settings) as connection:
            episode_row = connection.execute(
                "SELECT 1 FROM episodes WHERE uuid=?", (episode.episode.uuid,)
            ).fetchone()
            chunk_row = connection.execute(
                "SELECT 1 FROM episodes WHERE uuid=?",
                ("33333333-3333-4333-8333-333333333333",),
            ).fetchone()
            remaining_documents = connection.execute(
                "SELECT 1 FROM documents WHERE document_id=?", ("erasure-dossier-doc",)
            ).fetchall()
            cached = connection.execute(
                f"SELECT COUNT(*) FROM embeddings WHERE text_hash IN ({marks})",
                erased_hashes,
            ).fetchone()[0]
        assert cached == 0
        assert chunk_row is None
        assert remaining_documents == []

        assert_artifact(
            recording_path(
                "test_privacy_erasure",
                "test_erase_removes_identity_from_sqlite_and_falkordb",
                kind="artifacts",
            ),
            {
                "status": completed.status,
                "episode_row_deleted": episode_row is None,
                "template_created": bool(template.uuid),
                "document_added": True,
                "forbidden_strings_absent": True,
                "audit_verifies": True,
            },
        )

    async def test_erase_result_counts_rows_rewritten_by_the_text_scrub(
        self,
        memory_factory: Callable[..., Any],
    ) -> None:
        """The task result counts rows that the text scrub rewrote in place."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="privacy-scrub-counts")
        created = await memory.graph.node.add(
            graph.uuid,
            nodes=[
                NodeInput(name=_PERSON),
                NodeInput(
                    name="Eira Northfield",
                    summary=f"Eira Northfield works with {_PERSON}.",
                ),
            ],
        )
        done = await memory.task.wait(created.uuid, timeout=10)
        assert done.status == "succeeded"
        erased_uuid, kept_uuid = done.result.node_uuids

        plan = await memory.privacy.plan_erasure(graph.uuid, node_uuid=erased_uuid)
        erasure = await memory.privacy.erase(
            plan_token=plan.plan_token, actor="privacy operator"
        )
        finished = await memory.task.wait(erasure.uuid, timeout=20)
        kept = await memory.graph.node.get(graph.uuid, kept_uuid)

        assert finished.status == "succeeded"
        assert finished.result is not None
        assert finished.result.counts.get("entities", 0) >= 1
        assert re.search(rf"\b{re.escape(_PERSON)}\b", kept.summary or "") is None
        assert re.fullmatch(
            r"Eira Northfield works with erased-[0-9a-f]{16}\.", kept.summary or ""
        )

    async def test_erase_keeps_a_person_whose_name_contains_the_erased_name(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """Word bounded matching leaves a longer, different person untouched."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="privacy-overlap")
        created = await memory.graph.node.add(
            graph.uuid,
            nodes=[
                NodeInput(name=_PERSON, summary=f"{_PERSON} keeps a diary."),
                NodeInput(
                    name="Eira Northfield",
                    summary="Eira Northfield studies tides.",
                ),
            ],
        )
        done = await memory.task.wait(created.uuid, timeout=10)
        assert done.status == "succeeded"
        erased_uuid, kept_uuid = done.result.node_uuids
        kept_edge = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(uuid=kept_uuid),
            target_node=EdgeNodeRef(name="Tide Pool"),
            fact_name="STUDIES",
            fact="Eira Northfield studies the tide pool",
        )
        assert (
            await memory.task.wait(kept_edge.task.uuid, timeout=10)
        ).status == "succeeded"

        plan = await memory.privacy.plan_erasure(graph.uuid, node_uuid=erased_uuid)
        erasure = await memory.privacy.erase(
            plan_token=plan.plan_token, actor="privacy operator"
        )
        assert (await memory.task.wait(erasure.uuid, timeout=20)).status == "succeeded"
        await memory.close()

        survivor = await AsyncMemoryReader(memory_factory, tenant, settings).read(
            graph.uuid, kept_uuid
        )
        assert survivor["name"] == "Eira Northfield"
        assert "Eira Northfield studies tides." in survivor["summary"]
        assert "Eira Northfield studies the tide pool" in survivor["facts"]
        assert f"{_PERSON} studies" not in survivor["facts"]
        await _assert_no_traces(
            settings, tenant, graph.uuid, [f"{_PERSON} keeps a diary."]
        )

        assert_artifact(
            recording_path(
                "test_privacy_erasure",
                "test_erase_keeps_a_person_whose_name_contains_the_erased_name",
                kind="artifacts",
            ),
            {
                "surviving_name": survivor["name"],
                "surviving_fact": bool(survivor["facts"]),
            },
        )

    async def test_erase_keeps_the_owner_profile_and_drops_erased_identifiers(
        self,
        memory_factory: Callable[..., Any],
        settings: MemorySettings,
    ) -> None:
        """Erasing a person in a user graph leaves the owner and no erased ids."""
        memory = await memory_factory(embedder=StubEmbedder())
        user = await memory.user.create(
            user_id="owner-bob", email="bob@example.invalid", first_name="Bob"
        )
        added = await memory.graph.edge.add(
            user.uuid,
            source_node=EdgeNodeRef(name=_PERSON),
            target_node=EdgeNodeRef(name="Tide Pool"),
            fact_name="STUDIES",
            fact=f"{_PERSON} studies the tide pool",
        )
        written = (await memory.task.wait(added.task.uuid, timeout=10)).result
        assert written is not None
        erased = [
            written.source_node_uuid,
            written.episode_uuid,
            *(written.claim_uuids or []),
        ]
        plan = await memory.privacy.plan_erasure(
            user.graph_uuid, node_uuid=str(written.source_node_uuid)
        )

        task = await memory.privacy.erase(plan_token=plan.plan_token, actor="operator")

        assert (await memory.task.wait(task.uuid, timeout=20)).status == "succeeded"
        owner = await memory.user.get(user.uuid)
        assert (owner.email, owner.first_name) == ("bob@example.invalid", "Bob")
        with StateDatabase(settings) as connection:
            stored = json.dumps(
                connection.execute("SELECT payload, result FROM tasks").fetchall()
            )
        assert [value for value in erased if str(value) in stored] == []

    async def test_erase_drops_origin_hashes_of_rewritten_text(
        self,
        memory_factory: Callable[..., Any],
        settings: MemorySettings,
    ) -> None:
        """A kept claim whose text named the person loses its text hashes."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="privacy-origins")
        created = await memory.graph.node.add(
            graph.uuid, nodes=[NodeInput(name=_PERSON)]
        )
        person = (await memory.task.wait(created.uuid, timeout=10)).result
        assert person is not None and person.node_uuids
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Tom Okafor"),
            target_node=EdgeNodeRef(name="Acme"),
            fact_name="WORKS_AT",
            fact=f"Tom Okafor works at Acme, as {_PERSON} mentioned to everyone",
        )
        assert (await memory.task.wait(added.task.uuid, timeout=10)).status == (
            "succeeded"
        )
        query = "SELECT origin_id, text_hash FROM origins WHERE graph_uuid = ?"
        with StateDatabase(settings) as connection:
            before = connection.execute(query, (graph.uuid,)).fetchall()
        plan = await memory.privacy.plan_erasure(
            graph.uuid, node_uuid=person.node_uuids[0]
        )

        task = await memory.privacy.erase(plan_token=plan.plan_token, actor="operator")

        assert (await memory.task.wait(task.uuid, timeout=20)).status == "succeeded"
        with StateDatabase(settings) as connection:
            after = connection.execute(query, (graph.uuid,)).fetchall()
        assert before
        assert set(after).isdisjoint(before)
        facts = [edge.fact for edge in (await memory.graph.edge.list(graph.uuid)).items]
        assert len(facts) == 1 and _PERSON not in facts[0]

    async def test_erase_while_an_episode_is_held_in_analysis_fails_its_task(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """An analysis that resumes after erasure cannot write the old text back."""
        started = asyncio.Event()
        release = asyncio.Event()
        memory = await memory_factory(
            embedder=StubEmbedder(),
            llm=BlockingExtractionModel("held-analysis", started, release),
            small_llm=BlockingExtractionModel("held-summary", started, release),
        )
        graph = await memory.graph.create(graph_id="privacy-held-analysis")
        node_task = await memory.graph.node.add(
            graph.uuid, nodes=[NodeInput(name=_PERSON)]
        )
        node_done = await memory.task.wait(node_task.uuid, timeout=10)
        assert node_done.status == "succeeded"
        assert node_done.result is not None
        person_uuid = node_done.result.node_uuids[0]
        submitted = await memory.graph.episode.add(
            graph.uuid, data=_SECRET, source_id="held-episode-source"
        )
        await asyncio.wait_for(started.wait(), timeout=10)
        plan = await memory.privacy.plan_erasure(graph.uuid, node_uuid=person_uuid)
        erasure = await memory.privacy.erase(
            plan_token=plan.plan_token, actor="privacy operator"
        )
        assert (await memory.task.wait(erasure.uuid, timeout=20)).status == "succeeded"
        release.set()
        failed = await memory.task.wait(submitted.task.uuid, timeout=30)
        assert failed.status == "failed"
        assert failed.error is not None
        assert failed.error.code == "episode_deleted"
        await memory.close()
        await _assert_no_traces(
            settings, tenant, graph.uuid, [_SECRET, "held-episode-source"]
        )
        assert_artifact(
            recording_path(
                "test_privacy_erasure",
                "test_erase_while_an_episode_is_held_in_analysis_fails_its_task",
                kind="artifacts",
            ),
            {"status": failed.status, "error_code": failed.error.code},
        )

    async def test_graph_deletion_fails_an_episode_held_in_analysis(
        self,
        memory_factory: Callable[..., Any],
    ) -> None:
        """A task held in analysis reports graph_deleted after its graph goes."""
        started = asyncio.Event()
        release = asyncio.Event()
        memory = await memory_factory(
            embedder=StubEmbedder(),
            llm=BlockingExtractionModel("held-graph-analysis", started, release),
            small_llm=BlockingExtractionModel("held-graph-summary", started, release),
        )
        graph = await memory.graph.create(graph_id="privacy-held-graph")
        submitted = await memory.graph.episode.add(
            graph.uuid, data="An ordinary analysis input."
        )
        await asyncio.wait_for(started.wait(), timeout=10)
        deletion = await memory.graph.delete(graph.uuid)
        assert (await memory.task.wait(deletion.uuid, timeout=20)).status == "succeeded"
        release.set()
        failed = await memory.task.wait(submitted.task.uuid, timeout=30)
        assert failed.status == "failed"
        assert failed.error is not None
        assert failed.error.code == "graph_deleted"
        await memory.close()
        assert_artifact(
            recording_path(
                "test_privacy_erasure",
                "test_graph_deletion_fails_an_episode_held_in_analysis",
                kind="artifacts",
            ),
            {"status": failed.status, "error_code": failed.error.code},
        )

    async def test_era01_keeps_reported_fact_with_the_identity_removed(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """A reported fact about someone else survives without the author's name."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="privacy-era01")
        created = await memory.graph.node.add(
            graph.uuid,
            nodes=[
                NodeInput(name="Priya Sharma", attributes={"alias": "Priya"}),
                NodeInput(name="Tom Okafor"),
                NodeInput(name="Acme"),
            ],
        )
        created_done = await memory.task.wait(created.uuid, timeout=10)
        assert created_done.status == "succeeded"
        assert created_done.result is not None
        priya, tom, acme = created_done.result.node_uuids
        own = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(uuid=priya),
            target_node=EdgeNodeRef(uuid=acme),
            fact_name="WORKS_AT",
            fact="Priya Sharma works at Acme",
            source_id="chat:priya",
        )
        assert (await memory.task.wait(own.task.uuid, timeout=10)).status == "succeeded"
        reported = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(uuid=tom),
            target_node=EdgeNodeRef(name="Berlin"),
            fact_name="LIVES_IN",
            fact="Priya Sharma told us Tom Okafor lives in Berlin",
            source_id="chat:tom",
        )
        assert (
            await memory.task.wait(reported.task.uuid, timeout=10)
        ).status == "succeeded"
        mentioned = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(uuid=tom),
            target_node=EdgeNodeRef(uuid=acme),
            fact_name="WORKS_AT",
            fact="Tom Okafor works at Acme (Priya Sharma mentioned it)",
            source_id="chat:tom",
        )
        assert (
            await memory.task.wait(mentioned.task.uuid, timeout=10)
        ).status == "succeeded"

        plan = await memory.privacy.plan_erasure(graph.uuid, node_uuid=priya)
        erasure = await memory.privacy.erase(
            plan_token=plan.plan_token, actor="privacy operator"
        )
        assert (await memory.task.wait(erasure.uuid, timeout=20)).status == "succeeded"
        await memory.close()

        reader = AsyncMemoryReader(memory_factory, tenant, settings)
        kept = await reader.read(graph.uuid, tom)
        assert "Tom Okafor lives in Berlin" in kept["facts"]
        assert "Tom Okafor works at Acme" in kept["facts"]
        assert "Priya" not in kept["facts"]
        assert "Acme" in kept["names"]
        await _assert_no_traces(
            settings,
            tenant,
            graph.uuid,
            ["Priya Sharma", "chat:priya", "Priya told us"],
        )
        assert_artifact(
            recording_path(
                "test_privacy_erasure",
                "test_era01_keeps_reported_fact_with_the_identity_removed",
                kind="artifacts",
            ),
            {"reported_fact_kept": True, "author_identity_removed": True},
        )

    async def test_era02_keeps_a_forwarded_record_with_scrubbed_text(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """A third party's forwarded words stay but lose the author's identity."""
        memory = await memory_factory(embedder=StubEmbedder())
        graph = await memory.graph.create(graph_id="privacy-era02")
        created = await memory.graph.node.add(
            graph.uuid,
            nodes=[
                NodeInput(
                    name="Priya Sharma", attributes={"email": "priya@example.invalid"}
                ),
                NodeInput(name="Tom Okafor"),
            ],
        )
        created_done = await memory.task.wait(created.uuid, timeout=10)
        assert created_done.status == "succeeded"
        assert created_done.result is not None
        priya, tom = created_done.result.node_uuids
        forwarded = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(uuid=tom),
            target_node=EdgeNodeRef(name="Berlin"),
            fact_name="MOVED_TO",
            fact="Priya Sharma moved to Berlin and now leads the data platform team",
            source_id="chat:tom",
        )
        assert (
            await memory.task.wait(forwarded.task.uuid, timeout=10)
        ).status == "succeeded"
        unrelated = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(uuid=tom),
            target_node=EdgeNodeRef(name="Friday Lunch"),
            fact_name="PLANS",
            fact="Tom Okafor plans lunch on Friday",
            source_id="chat:tom",
        )
        assert (
            await memory.task.wait(unrelated.task.uuid, timeout=10)
        ).status == "succeeded"

        plan = await memory.privacy.plan_erasure(graph.uuid, node_uuid=priya)
        erasure = await memory.privacy.erase(
            plan_token=plan.plan_token, actor="privacy operator"
        )
        assert (await memory.task.wait(erasure.uuid, timeout=20)).status == "succeeded"
        await memory.close()

        reader = AsyncMemoryReader(memory_factory, tenant, settings)
        kept = await reader.read(graph.uuid, tom)
        assert "Tom Okafor plans lunch on Friday" in kept["facts"]
        assert "moved to Berlin" in kept["facts"]
        assert "Priya" not in kept["facts"]
        await _assert_no_traces(
            settings, tenant, graph.uuid, ["Priya Sharma", "priya@example.invalid"]
        )
        assert_artifact(
            recording_path(
                "test_privacy_erasure",
                "test_era02_keeps_a_forwarded_record_with_scrubbed_text",
                kind="artifacts",
            ),
            {"forward_kept": True, "original_identity_removed": True},
        )

    async def test_erase_while_a_document_is_held_in_analysis_fails_its_task(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """A document analysis resumed after erasure cannot write its text back."""
        started = asyncio.Event()
        release = asyncio.Event()
        memory = await memory_factory(
            embedder=StubEmbedder(),
            llm=HeldDocumentModel(started, release),
            small_llm=HeldDocumentModel(started, release),
        )
        graph = await memory.graph.create(graph_id="privacy-held-document")
        node_task = await memory.graph.node.add(
            graph.uuid, nodes=[NodeInput(name=_PERSON)]
        )
        node_done = await memory.task.wait(node_task.uuid, timeout=10)
        assert node_done.status == "succeeded"
        assert node_done.result is not None
        person_uuid = node_done.result.node_uuids[0]
        submitted = await memory.graph.document.add(
            graph.uuid,
            data=_SECRET,
            document_id="held-dossier-id",
            title=f"{_PERSON} private notes",
            reference_time=_REFERENCE_TIME,
        )
        await asyncio.wait_for(started.wait(), timeout=10)
        plan = await memory.privacy.plan_erasure(graph.uuid, node_uuid=person_uuid)
        erasure = await memory.privacy.erase(
            plan_token=plan.plan_token, actor="privacy operator"
        )
        assert (await memory.task.wait(erasure.uuid, timeout=20)).status == "succeeded"
        release.set()
        failed = await memory.task.wait(submitted.task.uuid, timeout=30)
        assert failed.status == "failed"
        assert failed.error is not None
        assert failed.error.code == "episode_deleted"
        await memory.close()
        await _assert_no_traces(
            settings,
            tenant,
            graph.uuid,
            [_SECRET, "held-dossier-id", "Eira North private notes"],
        )


class AsyncMemoryReader:
    """Read a graph through a fresh client after the writer closed."""

    def __init__(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """Bind the reader to the test tenant and database."""
        self._factory = memory_factory
        self._tenant = tenant
        self._settings = settings

    async def read(self, graph_uuid: str, node_uuid: str) -> dict[str, Any]:
        """Return a node's name and summary with all current fact texts."""
        memory = await self._factory(
            tenant=self._tenant, settings=self._settings, embedder=StubEmbedder()
        )
        try:
            node = await memory.graph.node.get(graph_uuid, node_uuid)
            facts = await memory.graph.edge.list(graph_uuid, page_size=100)
            names = (await memory.graph.node.list(graph_uuid, page_size=100)).items
            return {
                "name": node.name,
                "summary": node.summary or "",
                "facts": "\n".join(edge.fact for edge in facts.items),
                "names": "\n".join(item.name for item in names),
            }
        finally:
            await memory.close()
