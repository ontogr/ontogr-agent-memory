"""Exercise RemoteMemory.connect against an auto-started server process."""

import contextlib
import json
import os
import signal
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from ontogr_mem.errors import InvalidIdentifierError, NotFoundError
from ontogr_mem.models.episodes import ExtractedNode, SourcedFact
from ontogr_mem.remote_client import RemoteMemory
from tests.support.falkordb import falkordb_test_url
from tests.support.tenants import new_tenant


SOURCE = "Aster likes tea."
FACT = SourcedFact(
    subject=ExtractedNode(name="Aster", type="person"),
    predicate="LIKES",
    object=ExtractedNode(name="tea", type="object"),
    fact="Aster likes tea.",
    quote=SOURCE,
)


@pytest.fixture
def connected_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Configure an isolated server directory and stop its process afterward."""
    monkeypatch.setenv("MEMORY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MEMORY_GRAPH_URL", falkordb_test_url())
    monkeypatch.setenv("MEMORY_STATE_URL", f"sqlite:///{tmp_path / 'state.sqlite3'}")
    monkeypatch.setenv("MEMORY_MCP_API_KEY", "connect-test-key")
    monkeypatch.delenv("MEMORY_MCP_SERVER_URL", raising=False)
    yield
    info_path = tmp_path / "data" / "server.json"
    if info_path.exists():
        server_info = json.loads(info_path.read_text())
        process_id = server_info.get("pid")
        if isinstance(process_id, int):
            with contextlib.suppress(ProcessLookupError):
                os.kill(process_id, signal.SIGTERM)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                try:
                    os.kill(process_id, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                os.kill(process_id, signal.SIGKILL)


class TestMemoryConnect:
    """Verify the connected client writes, reads and isolates tenants."""

    async def test_connect_writes_and_reads_fact(self, connected_server: None) -> None:
        """Write sourced facts through the server and search them back."""
        tenant = new_tenant()
        async with RemoteMemory.connect(tenant=tenant) as memory:
            written = await memory.write_facts(SOURCE, [FACT], wait_seconds=10)
            found = await memory.search_memory("Aster tea")

        assert written.task.status == "succeeded", written.task.error
        assert "tea" in found.context

    async def test_connected_tenants_are_isolated(self, connected_server: None) -> None:
        """Keep facts written for one tenant out of another tenant's search."""
        tenant_a = new_tenant()
        tenant_b = new_tenant()
        async with RemoteMemory.connect(tenant=tenant_a) as memory_a:
            await memory_a.write_facts(SOURCE, [FACT], wait_seconds=10)
        async with RemoteMemory.connect(tenant=tenant_b) as memory_b:
            found = await memory_b.search_memory("Aster tea")

        assert "tea" not in found.context

    async def test_connected_client_reads_entities_and_facts(
        self, connected_server: None
    ) -> None:
        """Read the entity, its neighbors, the entity page and the ontology."""
        tenant = new_tenant()
        async with RemoteMemory.connect(tenant=tenant) as memory:
            written = await memory.write_facts(SOURCE, [FACT], wait_seconds=10)
            facts = await memory.search_facts("Aster tea")
            entity = await memory.get_entity("Aster")
            entities = await memory.list_entities()
            ontology = await memory.get_ontology()
            stale = await memory.stale_episodes()

        assert written.task.status == "succeeded", written.task.error
        assert [edge.name for edge in facts.items] == ["LIKES"]
        assert entity.entity.name == "Aster"
        assert any(item.name == "Aster" for item in entities.items)
        assert {"entity_types", "edge_types"} <= set(ontology.model_dump())
        assert stale.items == []

    async def test_connected_client_maps_remote_errors(
        self, connected_server: None
    ) -> None:
        """Raise the memory error that matches the code of a failed tool call."""
        tenant = new_tenant()
        async with RemoteMemory.connect(tenant=tenant) as memory:
            with pytest.raises(NotFoundError):
                await memory.get_entity("missing-entity")
            with pytest.raises(InvalidIdentifierError):
                await memory.get_job("not-a-task-id")

    async def test_connected_client_forgets_a_fact(
        self, connected_server: None
    ) -> None:
        """Forget a fact by its edge id so that fact search no longer returns it."""
        tenant = new_tenant()
        async with RemoteMemory.connect(tenant=tenant) as memory:
            written = await memory.write_facts(SOURCE, [FACT], wait_seconds=10)
            [edge] = (await memory.search_facts("Aster tea")).items
            forgotten = await memory.forget_memory(
                edge.uuid, reason="No longer true.", wait_seconds=10
            )
            after = await memory.search_facts("Aster tea")

        assert written.task.status == "succeeded", written.task.error
        assert forgotten.status == "succeeded", forgotten.error
        assert edge.uuid not in [item.uuid for item in after.items]

    async def test_connect_rejects_a_malformed_tenant(
        self, connected_server: None
    ) -> None:
        """Refuse a tenant id with characters outside the alphabet before connecting."""
        with pytest.raises(InvalidIdentifierError):
            async with RemoteMemory.connect(tenant="a.b"):
                pass
