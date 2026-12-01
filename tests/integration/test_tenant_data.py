"""Verify tenant statistics, export, audit reads and the tenant clear.

The clear is checked against the live schema: every table is read from the
database catalog, and a table that has neither a tenant nor a graph column
must be listed in ``_NON_TENANT_TABLES`` before the test passes. A table added
later therefore fails the test until clearing covers it.
"""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from falkordb.asyncio import FalkorDB
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.errors import InvalidRequestError, StaleVersionError
from ontogr_mem.evaluation.scripted import FixedEmbedder
from ontogr_mem.governance.export import EXPORTED_TABLES, NOT_EXPORTED_TABLES
from ontogr_mem.inference.ports import ContentHash
from ontogr_mem.models.consolidation import ArchivedItem
from ontogr_mem.models.context import Instruction
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.lessons import Lesson, LessonStatus, ReflectionWatermark
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.models.policy import AuthorityPolicy
from ontogr_mem.models.records import JudgmentRecord, ReviewRecord
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.service.tenants import TenantDirectory
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.database import StateDatabase
from tests.integration.helpers.replay import recording_path
from tests.integration.helpers.tasks import wait_until_removed


_NON_TENANT_TABLES = {
    "task_sequence": "Global queue counter with no tenant rows.",
    "embeddings": "Vector cache keyed by text hash; checked through the texts.",
}
_ENGINE_TABLE_PREFIX = "sqlite_"
_MODULE = "test_tenant_data"
_NAME = "Tavi Quellmore"


def _stub_reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Return an empty but schema-valid reply for the requested output tool."""
    if not info.output_tools:
        raise AssertionError("The model call did not define an output tool.")
    tool = info.output_tools[0]
    schema = tool.parameters_json_schema
    args: dict[str, Any] = {}
    for name, definition in schema.get("properties", {}).items():
        kind = definition.get("type")
        if kind == "array":
            args[name] = []
        elif kind == "object":
            args[name] = {}
        elif kind == "string":
            args[name] = "done"
        elif kind == "integer":
            args[name] = 0
    return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args=args)])


async def _stub_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Answer every model call with an empty, schema-valid reply."""
    return _stub_reply(messages, info)


def _model() -> FunctionModel:
    """Return a stub language model that never reaches a real provider."""
    return FunctionModel(_stub_model, model_name="tenant-data-stub")


async def _populate(
    memory: Any, label: str, settings: MemorySettings
) -> tuple[str, str]:
    """Write one tenant's records through every write path it can reach.

    Reviews and judgments are opened by the derivation and extraction models,
    which this test does not drive, so their rows are written directly through
    the memory store port.

    Returns:
        The standard graph and the user graph identifiers of the tenant.
    """
    user = await memory.user.create(
        user_id=f"{label}-user", email=f"{label}@example.invalid"
    )
    graph = await memory.graph.create(graph_id=f"{label}-graph", name=f"{label} graph")
    nodes = await memory.graph.node.add(
        graph.uuid,
        nodes=[NodeInput(name=f"{label} alpha"), NodeInput(name=f"{label} beta")],
        idempotency_key=f"{label}-nodes",
    )
    assert (await memory.task.wait(nodes.uuid, timeout=30)).status == "succeeded"
    await memory.graph.edge.add(
        graph.uuid,
        source_node=EdgeNodeRef(name=f"{label} alpha"),
        target_node=EdgeNodeRef(name=f"{label} beta"),
        fact_name="KNOWS",
        fact=f"{label} alpha knows {label} beta.",
    )
    for target in ("beta", "gamma"):
        await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name=f"{label} alpha"),
            target_node=EdgeNodeRef(name=f"{label} {target}"),
            fact_name="WORKS_AT",
            fact=f"{label} alpha works at {label} {target}.",
        )
    episode = await memory.graph.episode.add(
        graph.uuid, data=f"{label} wrote a note about the project."
    )
    assert (await memory.task.wait(episode.task.uuid, timeout=30)).status == "succeeded"
    document = await memory.graph.document.add(
        graph.uuid, data=f"{label} document body.", document_id=f"{label}-doc"
    )
    assert (
        await memory.task.wait(document.task.uuid, timeout=30)
    ).status == "succeeded"
    await _open_review_and_judgment(memory, settings, graph.uuid)
    await memory.context.create_template(
        name=f"{label}-template", template="{{ facts }}"
    )
    await memory.graph.set_instructions(
        graph.uuid, instructions=[Instruction(name="focus", text=f"{label} notes")]
    )
    policy = await memory.policy.set(
        AuthorityPolicy(inferred_delta=-2),
        actor=f"{label}-operator",
        reason="populate",
        expected_version=0,
    )
    assert (await memory.task.wait(policy.uuid, timeout=30)).status == "succeeded"
    listed = await memory.graph.node.list(graph.uuid)
    winner, loser = listed.items[0].uuid, listed.items[1].uuid
    merge = await memory.graph.node.merge(
        graph.uuid,
        winner_node_uuid=winner,
        loser_node_uuid=loser,
        actor=f"{label}-operator",
    )
    assert (await memory.task.wait(merge.uuid, timeout=30)).status == "succeeded"
    await _open_consolidation_rows(memory, settings, graph.uuid)
    await _open_lesson_rows(settings, graph.uuid)
    return graph.uuid, user.graph_uuid


async def _open_consolidation_rows(
    memory: Any, settings: MemorySettings, graph_uuid: str
) -> None:
    """Write feedback, importance scores, an archived fact and one access event.

    Feedback and the consolidation run go through the public API. The archive
    and access rows have no public writer yet, so they are written directly.
    """
    with StateDatabase(settings) as connection:
        tenant = connection.fetch_one(
            "SELECT tenant FROM graphs WHERE uuid = ?", (graph_uuid,)
        )[0]
    edges = await memory.graph.edge.list(graph_uuid)
    fact_uuid = edges.items[0].uuid
    await memory.graph.feedback.add(
        graph_uuid, edge_uuid=fact_uuid, score=0.8, note="populated"
    )
    run = await memory.graph.consolidate(graph_uuid, dry_run=False)
    assert (await memory.task.wait(run.uuid, timeout=30)).status == "succeeded"
    memory_store = ServiceBootstrap(settings).memory_store()
    try:
        await memory_store.write(
            lambda transaction: transaction.archive_facts(
                tenant,
                graph_uuid,
                [
                    ArchivedItem(
                        target_uuid=fact_uuid,
                        kind="fact",
                        reason="populated",
                        archived_at=datetime.now(UTC),
                    )
                ],
            )
        )
    finally:
        await memory_store.close()
    with StateDatabase(settings) as connection:
        connection.execute(
            """
            INSERT INTO access_events
                (uuid, tenant, graph_uuid, target_uuid, kind, accessed_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid4()),
                tenant,
                graph_uuid,
                fact_uuid,
                "fact",
                datetime.now(UTC).isoformat(timespec="microseconds"),
            ),
        )


async def _open_lesson_rows(settings: MemorySettings, graph_uuid: str) -> None:
    """Write one lesson and one reflection watermark through the memory store.

    Reflection runs need a language model, which this test does not drive, so the
    rows are written directly.
    """
    with StateDatabase(settings) as connection:
        tenant = connection.fetch_one(
            "SELECT tenant FROM graphs WHERE uuid = ?", (graph_uuid,)
        )[0]
    memory_store = ServiceBootstrap(settings).memory_store()
    try:
        lesson = Lesson(
            uuid=str(uuid4()),
            graph_uuid=graph_uuid,
            session_id="populated",
            text="Populated lesson.",
            source_uuids=[],
            status=LessonStatus.PENDING,
            created_at=datetime.now(UTC),
        )
        await memory_store.write(
            lambda transaction: transaction.insert_lessons(tenant, [lesson])
        )
        mark = ReflectionWatermark(
            graph_uuid=graph_uuid,
            session_id="populated",
            created_at=datetime.now(UTC),
            episode_uuid=str(uuid4()),
        )
        await memory_store.write(
            lambda transaction: transaction.set_reflection_watermark(tenant, mark)
        )
    finally:
        await memory_store.close()


async def _open_review_and_judgment(
    memory: Any, settings: MemorySettings, graph_uuid: str
) -> None:
    """Write one open review on a fact and one judgment for the graph."""
    edges = await memory.graph.edge.list(graph_uuid)
    fact_uuid = edges.items[0].uuid
    memory_store = ServiceBootstrap(settings).memory_store()
    try:
        await memory_store.write(
            lambda transaction: transaction.upsert_review(
                ReviewRecord(
                    uuid=str(uuid4()),
                    graph_uuid=graph_uuid,
                    fact_uuid=fact_uuid,
                    kind="disputed",
                    reason="Equal-ranked claims disagree about this fact.",
                    claim_uuids=[],
                    status="open",
                    created_at=datetime.now(UTC),
                )
            )
        )
        await memory_store.write(
            lambda transaction: transaction.insert_judgment(
                graph_uuid,
                JudgmentRecord(
                    uuid=str(uuid4()),
                    graph_uuid=graph_uuid,
                    subject_uuid=fact_uuid,
                    predicate="WORKS_AT",
                    claims_hash="populated",
                    conflicts=[],
                    created_at=datetime.now(UTC),
                ),
            )
        )
    finally:
        await memory_store.close()


def _residue(
    settings: MemorySettings, tenant: str, graph_uuids: list[str]
) -> dict[str, int]:
    """Count rows still held for a tenant in every table of the live schema.

    Raises:
        AssertionError: A table has neither a tenant nor a graph column and is
            not classified in ``_NON_TENANT_TABLES``.
    """
    counts: dict[str, int] = {}
    with StateDatabase(settings) as connection:
        for table in connection.list_tables():
            if table.startswith(_ENGINE_TABLE_PREFIX):
                continue
            columns = set(connection.list_columns(table))
            if "tenant" in columns:
                if table == "audit_log":
                    continue
                count = connection.fetch_one(
                    f'SELECT COUNT(*) FROM "{table}" WHERE tenant = ?', (tenant,)
                )[0]
            elif "graph_uuid" in columns:
                if not graph_uuids:
                    continue
                marks = ", ".join("?" for _ in graph_uuids)
                count = connection.fetch_one(
                    f'SELECT COUNT(*) FROM "{table}" WHERE graph_uuid IN ({marks})',
                    graph_uuids,
                )[0]
            elif table in _NON_TENANT_TABLES:
                continue
            else:
                raise AssertionError(
                    f"Table {table} has no tenant or graph column; "
                    "classify it in _NON_TENANT_TABLES and clear it."
                )
            if count:
                counts[table] = count
    return counts


def _tenant_tables(settings: MemorySettings) -> set[str]:
    """Return the tables of the live schema that hold a tenant's rows."""
    with StateDatabase(settings) as connection:
        return {
            table
            for table in connection.list_tables()
            if not table.startswith(_ENGINE_TABLE_PREFIX)
            and {"tenant", "graph_uuid"} & set(connection.list_columns(table))
        }


def _embedded_texts(label: str) -> list[str]:
    """Return the texts that _populate writes for one tenant and embeds."""
    return [
        f"{label} alpha",
        f"{label} beta",
        f"{label} alpha works at {label} beta.",
        f"{label} alpha works at {label} gamma.",
        f"{label} wrote a note about the project.",
    ]


def _cached_hashes(settings: MemorySettings) -> set[str]:
    """Return the text hashes held by the vector cache."""
    with StateDatabase(settings) as connection:
        return {
            row[0] for row in connection.fetch_all("SELECT text_hash FROM embeddings")
        }


def _audit_rows(settings: MemorySettings, tenant: str) -> int:
    """Count audit entries that still belong to a tenant."""
    with StateDatabase(settings) as connection:
        return connection.fetch_one(
            "SELECT COUNT(*) FROM audit_log WHERE tenant = ?", (tenant,)
        )[0]


async def _projection_exists(settings: MemorySettings, graph_name: str) -> bool:
    """Report whether FalkorDB still holds a graph with this name."""
    client = FalkorDB.from_url(settings.graph_url)
    try:
        return graph_name in await client.list_graphs()
    finally:
        await client.aclose()


class TestTenantData:
    """Exercise statistics, export, audit reads and the tenant clear."""

    async def test_clear_removes_every_tenant_row_and_keeps_audit(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """Clearing leaves only audit rows and leaves other tenants untouched."""
        memory = await memory_factory(
            llm=_model(), small_llm=_model(), embedder=FixedEmbedder()
        )
        other = f"{tenant}-other"
        other_memory = await memory_factory(
            tenant=other, llm=_model(), small_llm=_model(), embedder=FixedEmbedder()
        )
        graph_uuid, user_graph_uuid = await _populate(memory, "subject", settings)
        await _populate(other_memory, "bystander", settings)
        graphs = [graph_uuid, user_graph_uuid]
        populated = _residue(settings, tenant, graphs)
        assert set(populated) == _tenant_tables(settings) - {"audit_log"}
        other_before = _residue(settings, other, [])
        subject_hashes = {ContentHash.of(text) for text in _embedded_texts("subject")}
        other_hashes = {ContentHash.of(text) for text in _embedded_texts("bystander")}
        assert subject_hashes <= _cached_hashes(settings)
        assert other_hashes <= _cached_hashes(settings)
        stats = await memory.data.stats()

        plan = await memory.data.plan_clear()
        clear = await memory.data.clear(plan.plan_token)
        await wait_until_removed(memory, clear.uuid)

        assert _residue(settings, tenant, graphs) == {}
        assert _audit_rows(settings, tenant) > 0
        assert not await _projection_exists(settings, f"{tenant}__{graph_uuid}")
        assert _residue(settings, other, []) == other_before
        assert not subject_hashes & _cached_hashes(settings)
        assert other_hashes <= _cached_hashes(settings)
        assert_artifact(
            recording_path(
                _MODULE,
                "test_clear_removes_every_tenant_row_and_keeps_audit",
                kind="artifacts",
            ),
            {
                "populated_tables": sorted(populated),
                "stats_users": stats.users,
                "stats_graphs": stats.graphs,
                "residue_after_clear": {},
                "audit_rows_kept": True,
                "projection_dropped": True,
                "other_tenant_unchanged": True,
            },
        )

    async def test_clear_leaves_tables_the_store_does_not_own(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """Rows in another component's table survive in a shared database."""
        memory = await memory_factory(embedder=FixedEmbedder())
        await memory.graph.create(graph_id="shared-database")
        with StateDatabase(settings) as connection:
            connection.execute("CREATE TABLE host_notes (tenant TEXT, body TEXT)")
            connection.execute(
                "INSERT INTO host_notes VALUES (?, ?)", (tenant, "kept by the host")
            )

        plan = await memory.data.plan_clear()
        clear = await memory.data.clear(plan.plan_token)
        await wait_until_removed(memory, clear.uuid)

        with StateDatabase(settings) as connection:
            rows = connection.execute("SELECT body FROM host_notes").fetchall()
        assert [row[0] for row in rows] == ["kept by the host"]
        assert "host_notes" not in plan.counts

    async def test_writes_are_refused_while_a_clear_is_queued(
        self, memory_factory: Callable[..., Any], tenant: str, settings: MemorySettings
    ) -> None:
        """A task submitted after the clear is queued is refused, not swept away."""
        memory = await memory_factory(
            llm=_model(),
            small_llm=_model(),
            embedder=FixedEmbedder(),
            run_worker=False,
        )
        graph = await memory.graph.create(graph_id="queued-clear")
        plan = await memory.data.plan_clear()
        await memory.data.clear(plan.plan_token)

        with pytest.raises(InvalidRequestError):
            await memory.graph.node.add(
                graph.uuid, nodes=[NodeInput(name="late arrival")]
            )
        assert _residue(settings, tenant, []) == {"graphs": 1, "tasks": 1}

    async def test_export_is_byte_identical_across_runs(
        self, memory_factory: Callable[..., Any], settings: MemorySettings
    ) -> None:
        """Exporting the same tenant twice yields the same JSON lines."""
        memory = await memory_factory(
            llm=_model(), small_llm=_model(), embedder=FixedEmbedder()
        )
        await _populate(memory, "exported", settings)

        first = [line async for line in memory.data.export()]
        second = [line async for line in memory.data.export()]

        assert first == second
        assert json.loads(first[0])["schema_version"] == 1

    async def test_every_table_with_a_tenant_or_graph_column_is_classified(
        self, memory_factory: Callable[..., Any], settings: MemorySettings
    ) -> None:
        """Each live table holding tenant rows is exported or listed as not exported."""
        await memory_factory(run_worker=False)
        exported = set(EXPORTED_TABLES)
        not_exported = {name for name, _reason in NOT_EXPORTED_TABLES}

        with StateDatabase(settings) as connection:
            live = set(connection.list_tables())

        assert len(exported) == len(EXPORTED_TABLES)
        assert not exported & not_exported
        assert exported <= live
        for table in _tenant_tables(settings):
            assert (table in exported) != (table in not_exported), table

    async def test_export_covers_every_exported_table_and_no_other(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """Every seeded record type is exported, and no other table is."""
        memory = await memory_factory(
            llm=_model(), small_llm=_model(), embedder=FixedEmbedder()
        )
        graph_uuid, user_graph_uuid = await _populate(memory, "covered", settings)
        edges = await memory.graph.edge.list(graph_uuid)
        invalidation = await memory.graph.edge.invalidate(
            graph_uuid, edges.items[0].uuid, reason="superseded in the test"
        )
        assert (await memory.task.wait(invalidation.uuid, timeout=30)).status == (
            "succeeded"
        )

        lines = [line async for line in memory.data.export()]
        rows = [json.loads(line) for line in lines[1:]]
        exported_counts = {
            table: sum(1 for row in rows if row["table"] == table)
            for table in EXPORTED_TABLES
        }
        stored = _residue(settings, tenant, [graph_uuid, user_graph_uuid])

        assert {row["table"] for row in rows} <= set(EXPORTED_TABLES)
        assert exported_counts["merges"] == 1
        assert exported_counts["reviews"] == 1
        assert exported_counts["judgments"] == 1
        assert exported_counts["documents"] == 1
        assert exported_counts["policies"] == 1
        assert exported_counts["context_templates"] == 1
        assert exported_counts["fact_history"] > 0
        for table in EXPORTED_TABLES:
            assert exported_counts[table] == stored.get(table, 0), table

    async def test_single_graph_export_holds_only_that_graph(
        self,
        memory_factory: Callable[..., Any],
        tenant: str,
        settings: MemorySettings,
    ) -> None:
        """A graph export omits other graphs, tenant-level rows and other tenants."""
        memory = await memory_factory(run_worker=False)
        kept = await memory.graph.create(graph_id="scope-kept", name="Kept graph")
        other = await memory.graph.create(graph_id="scope-other", name="Other graph")
        await memory.graph.set_instructions(
            kept.uuid, instructions=[Instruction(name="focus", text="kept notes")]
        )
        await memory.graph.set_instructions(
            other.uuid, instructions=[Instruction(name="focus", text="other notes")]
        )
        await memory.context.create_template(
            name="scope-template", template="{{ facts }}"
        )
        await memory.ontology.set_default(entity_types=[], edge_types=[])
        bystander = await memory_factory(tenant=f"{tenant}-other", run_worker=False)
        bystander_graph = await bystander.graph.create(graph_id="scope-bystander")

        graph_lines = [line async for line in memory.data.export(kept.uuid)]
        graph_rows = [json.loads(line) for line in graph_lines[1:]]
        tenant_lines = [line async for line in memory.data.export()]
        tenant_text = "\n".join(tenant_lines)

        assert [
            row["row"]["uuid"] for row in graph_rows if row["table"] == "graphs"
        ] == [kept.uuid]
        assert [
            row["row"]["graph_uuid"] for row in graph_rows if row["table"] == "settings"
        ] == [kept.uuid]
        tenant_settings = [
            row["row"]["graph_uuid"]
            for row in [json.loads(line) for line in tenant_lines[1:]]
            if row["table"] == "settings"
        ]
        assert "" in tenant_settings
        assert "context_templates" not in {row["table"] for row in graph_rows}
        graph_text = "\n".join(graph_lines)
        assert other.uuid not in graph_text
        assert "other notes" not in graph_text
        assert "scope-template" not in graph_text
        assert bystander_graph.uuid not in tenant_text
        assert other.uuid in tenant_text
        assert "scope-template" in tenant_text

    async def test_erased_name_is_absent_from_the_export(
        self, memory_factory: Callable[..., Any], settings: MemorySettings
    ) -> None:
        """No exported row keeps the erased person's name after erasure."""
        memory = await memory_factory(
            llm=_model(), small_llm=_model(), embedder=FixedEmbedder()
        )
        graph = await memory.graph.create(graph_id="erasure-export", name=_NAME)
        nodes = await memory.graph.node.add(
            graph.uuid,
            nodes=[NodeInput(name=_NAME), NodeInput(name="Bystander Node")],
            idempotency_key="erasure-export-nodes",
        )
        assert (await memory.task.wait(nodes.uuid, timeout=30)).status == "succeeded"
        episode = await memory.graph.episode.add(
            graph.uuid, data=f"{_NAME} asked about the quarterly plan."
        )
        assert (
            await memory.task.wait(episode.task.uuid, timeout=30)
        ).status == "succeeded"
        document = await memory.graph.document.add(
            graph.uuid, data=f"{_NAME} document body.", document_id="erasure-doc"
        )
        assert (
            await memory.task.wait(document.task.uuid, timeout=30)
        ).status == "succeeded"
        await memory.context.create_template(
            name=f"{_NAME} template", template="{{ facts }}"
        )
        await memory.graph.set_instructions(
            graph.uuid, instructions=[Instruction(name="focus", text=f"{_NAME} notes")]
        )
        listed = await memory.graph.node.list(graph.uuid)
        person = next(item for item in listed.items if item.name == _NAME)

        plan = await memory.privacy.plan_erasure(graph.uuid, node_uuid=person.uuid)
        erasure = await memory.privacy.erase(plan_token=plan.plan_token, actor="ops")
        assert (await memory.task.wait(erasure.uuid, timeout=60)).status == "succeeded"

        text = "\n".join([line async for line in memory.data.export()])
        assert _NAME.casefold() not in text.casefold()
        assert "Bystander Node" in text

    async def test_export_appends_one_audit_entry_with_row_counts(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Each export adds one audit entry holding its graph and row counts only."""
        memory = await memory_factory(run_worker=False)
        graph = await memory.graph.create(graph_id="audited-export", name="Audited")
        await memory.graph.set_instructions(
            graph.uuid, instructions=[Instruction(name="focus", text="private focus")]
        )
        before = {
            entry.seq for entry in (await memory.data.audit_log(page_size=500)).entries
        }

        graph_lines = [line async for line in memory.data.export(graph.uuid)]
        tenant_lines = [line async for line in memory.data.export()]

        added = [
            entry
            for entry in (await memory.data.audit_log(page_size=500)).entries
            if entry.seq not in before
        ]
        assert [entry.action for entry in added] == ["data.export", "data.export"]
        graph_entry, tenant_entry = added
        expected_counts = dict.fromkeys(EXPORTED_TABLES, 0)
        expected_counts.update(graphs=1, settings=1)
        assert graph_entry.payload == {
            "graph_uuid": graph.uuid,
            "row_counts": expected_counts,
        }
        assert tenant_entry.payload["graph_uuid"] is None
        assert tenant_entry.payload["row_counts"]["graphs"] == 1
        assert set(tenant_entry.payload) == {"graph_uuid", "row_counts"}
        serialized = json.dumps([graph_entry.payload, tenant_entry.payload])
        assert "private focus" not in serialized
        assert "Audited" not in serialized
        assert len(graph_lines) > 1
        assert len(tenant_lines) > 1

    async def test_stale_plan_token_is_refused(
        self, memory_factory: Callable[..., Any], settings: MemorySettings
    ) -> None:
        """A clear refuses a plan made before the tenant changed."""
        memory = await memory_factory(
            llm=_model(), small_llm=_model(), embedder=FixedEmbedder()
        )
        await _populate(memory, "stale", settings)
        plan = await memory.data.plan_clear()
        await memory.graph.node.add(
            (await memory.graph.create(graph_id="stale-extra")).uuid,
            nodes=[NodeInput(name="stale extra")],
        )

        with pytest.raises(StaleVersionError):
            await memory.data.clear(plan.plan_token)

    async def test_audit_log_reports_the_clear_and_a_valid_chain(
        self, memory_factory: Callable[..., Any], settings: MemorySettings
    ) -> None:
        """Pages reach the clear entry, which is kept, and the chain is valid."""
        memory = await memory_factory(
            llm=_model(), small_llm=_model(), embedder=FixedEmbedder()
        )
        await _populate(memory, "audited", settings)
        plan = await memory.data.plan_clear()
        clear = await memory.data.clear(plan.plan_token)
        await wait_until_removed(memory, clear.uuid)

        page = await memory.data.audit_log(page_size=1)

        assert page.chain_valid is True
        assert [entry.action for entry in page.entries] == ["policy.set"]
        assert page.next_cursor is not None
        last = await memory.data.audit_log(page_size=1, cursor=page.next_cursor)
        assert [entry.action for entry in last.entries] == ["tenant.clear"]
        assert last.next_cursor is None

    async def test_tenant_directory_lists_tenants_from_the_store(
        self, memory_factory: Callable[..., Any], tenant: str, settings: MemorySettings
    ) -> None:
        """The directory lists every tenant that holds stored records."""
        memory = await memory_factory(
            llm=_model(), small_llm=_model(), embedder=FixedEmbedder()
        )
        await memory.graph.create(graph_id="directory")

        tenants = await TenantDirectory(settings).list()

        assert tenant in tenants
