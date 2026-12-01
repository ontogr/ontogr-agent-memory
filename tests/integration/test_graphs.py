"""Integration tests for the graph namespace against a real SQLite memory store."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from ontogr_mem import AsyncMemory, MemorySettings
from ontogr_mem.errors import (
    AlreadyExistsError,
    InvalidIdentifierError,
    InvalidRequestError,
    NotFoundError,
)
from tests.integration.helpers.artifacts import assert_artifact


_ARTIFACTS = Path(__file__).parent / "fixtures" / "artifacts" / "graphs"
_UUID_PATTERN = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)
_TIME_PATTERN = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\+00:00|Z)"
)


def _client(tenant: str, settings: MemorySettings) -> AsyncMemory:
    """Build a client that shares the settings file with the other tenants."""
    return AsyncMemory(tenant, settings=settings)


def _normalize(value: object) -> object:
    """Replace generated UUIDs and timestamps before comparing an artifact."""
    if isinstance(value, dict):
        return {key: _normalize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    if isinstance(value, str):
        value = _UUID_PATTERN.sub("<uuid>", value)
        return _TIME_PATTERN.sub("<timestamp>", value)
    return value


class TestGraphs:
    """Exercise the public graph namespace on a real SQLite memory store."""

    async def test_create_standalone_and_lookup(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Create a standalone graph and read it back by UUID and id."""
        async with _client(tenant, settings) as client:
            created = await client.graph.create(
                graph_id="shared-1",
                name="Shared knowledge",
                description="Knowledge shared across users",
                time_zone="UTC",
            )
            fetched = await client.graph.get(created.uuid)
            looked_up = await client.graph.lookup(graph_id="shared-1")

        assert fetched == created
        assert looked_up == created
        assert created.type == "standard"
        assert created.user_uuid is None
        assert created.graph_id == "shared-1"

    async def test_rejects_empty_graph_id_on_create(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Reject an empty external id, which lookup cannot resolve."""
        async with _client(tenant, settings) as client:
            with pytest.raises(InvalidRequestError) as raised:
                await client.graph.create(graph_id="")
        assert raised.value.param == "graph_id"

    async def test_graph_marked_for_deletion_is_not_listed(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Hide a graph from listings as soon as its deletion is queued."""
        memory = await memory_factory(run_worker=False)
        graph = await memory.graph.create(graph_id="queued-for-deletion")
        kept = await memory.graph.create(graph_id="kept-graph")

        await memory.graph.delete(graph.uuid)
        listed = await memory.graph.list()

        assert {item.uuid for item in listed.items} == {kept.uuid}

    async def test_rejects_duplicate_graph_id(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Reject a second graph with the same external id."""
        async with _client(tenant, settings) as client:
            await client.graph.create(graph_id="duplicate")
            with pytest.raises(AlreadyExistsError):
                await client.graph.create(graph_id="duplicate", name="Again")

    async def test_get_resolves_user_uuid_to_user_graph(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Resolve a user UUID to the graph created with the user."""
        async with _client(tenant, settings) as client:
            user = await client.user.create(user_id="graph-owner", first_name="Owner")
            by_user_uuid = await client.graph.get(user.uuid)
            by_graph_uuid = await client.graph.get(user.graph_uuid)

        assert by_user_uuid == by_graph_uuid
        assert by_user_uuid.type == "user"
        assert by_user_uuid.uuid == user.graph_uuid
        assert by_user_uuid.user_uuid == user.uuid

    async def test_update_keeps_fields_passed_as_none(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Keep stored values when an update field is None."""
        async with _client(tenant, settings) as client:
            created = await client.graph.create(
                graph_id="update-graph",
                name="Original",
                description="Kept description",
                time_zone="UTC",
            )
            unchanged = await client.graph.update(
                created.uuid, name=None, description=None, time_zone=None
            )
            changed = await client.graph.update(created.uuid, name="Renamed")

        assert unchanged.name == created.name
        assert unchanged.description == created.description
        assert unchanged.time_zone == created.time_zone
        assert unchanged.graph_id == created.graph_id
        assert changed.name == "Renamed"
        assert changed.description == "Kept description"
        assert changed.time_zone == "UTC"
        assert changed.graph_id == "update-graph"

    async def test_list_includes_user_and_standalone(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """List user graphs and standalone graphs together."""
        async with _client(tenant, settings) as client:
            user = await client.user.create(user_id="list-owner", first_name="Owner")
            shared = await client.graph.create(
                graph_id="list-graph", name="ShAred É KB"
            )
            page = await client.graph.list(
                page_size=10, order_by="graph_id", order="asc"
            )
            matches = await client.graph.list(search="ShAred É KB")
            lowercase_accent = await client.graph.list(search="é")
            lowercase_ascii = await client.graph.list(search="a")

        assert {graph.uuid for graph in page.items} == {
            user.graph_uuid,
            shared.uuid,
        }
        assert page.total_size == 2
        assert [graph.uuid for graph in matches.items] == [shared.uuid]
        assert lowercase_accent.items == []
        assert shared.uuid in {graph.uuid for graph in lowercase_ascii.items}

    async def test_other_tenant_user_uuid_is_not_found(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Hide graphs from a client bound to another tenant."""
        async with _client(tenant, settings) as owner:
            user = await owner.user.create(user_id="foreign", first_name="Foreign")
            shared = await owner.graph.create(graph_id="foreign-graph")
        async with _client(uuid4().hex, settings) as other:
            with pytest.raises(NotFoundError):
                await other.graph.get(user.uuid)
            with pytest.raises(NotFoundError):
                await other.graph.get(user.graph_uuid)
            with pytest.raises(NotFoundError):
                await other.graph.lookup(graph_id="foreign-graph")
            with pytest.raises(NotFoundError):
                await other.graph.get(shared.uuid)

    async def test_rejects_bad_graph_arguments(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Reject invalid graph fields, sort fields and UUIDs."""
        async with _client(tenant, settings) as client:
            with pytest.raises(InvalidRequestError) as zone_error:
                await client.graph.create(time_zone="Not/AZone")
            with pytest.raises(InvalidRequestError) as order_error:
                await client.graph.list(order_by="uuid")
            with pytest.raises(InvalidIdentifierError):
                await client.graph.get("not-a-uuid")

        assert zone_error.value.param == "time_zone"
        assert order_error.value.param == "order_by"

    async def test_end_to_end_graph_flow(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Record the full graph read and update flow as an artifact."""
        async with _client(tenant, settings) as client:
            shared = await client.graph.create(
                graph_id="e2e-graph", name="Shared", description="Shared data"
            )
            user = await client.user.create(user_id="e2e-owner", first_name="Owner")
            fetched = await client.graph.get(shared.uuid)
            user_graph = await client.graph.get(user.uuid)
            updated = await client.graph.update(shared.uuid, name="Renamed")
            page = await client.graph.list(order_by="graph_id", order="asc")

        actual = _normalize(
            {
                "get": fetched.model_dump(mode="json"),
                "user_graph": user_graph.model_dump(mode="json"),
                "updated": updated.model_dump(mode="json"),
                "list": page.model_dump(mode="json"),
            }
        )
        assert_artifact(_ARTIFACTS / "test_end_to_end_graph_flow.json", actual)
