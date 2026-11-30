"""Integration tests for the user namespace against a real SQLite memory store."""

from __future__ import annotations

import re
from pathlib import Path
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


_ARTIFACTS = Path(__file__).parent / "fixtures" / "artifacts" / "users"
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


class TestUsers:
    """Exercise the public user namespace on a real SQLite memory store."""

    async def test_create_then_get_and_lookup(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Create a user and read it back by UUID and external id."""
        async with _client(tenant, settings) as client:
            created = await client.user.create(
                user_id="idp-1",
                email=" Jane.Doe@Example.com ",
                first_name="Jane",
                last_name="Doe",
                metadata={"seat": "aisle"},
                time_zone="America/New_York",
                disable_default_ontology=True,
            )
            fetched = await client.user.get(created.uuid)
            looked_up = await client.user.lookup(user_id="idp-1")

        assert fetched == created
        assert looked_up == created
        assert created.email == "Jane.Doe@Example.com"
        assert created.graph_uuid != created.uuid
        assert created.disable_default_ontology is True

    async def test_rejects_duplicate_user_id(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Reject a second user with the same external id."""
        async with _client(tenant, settings) as client:
            await client.user.create(user_id="duplicate")
            with pytest.raises(AlreadyExistsError):
                await client.user.create(
                    user_id="duplicate", email="second@example.com"
                )

    async def test_get_by_email_normalizes_and_rejects_two_matches(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Resolve normalized emails and reject ambiguous matches."""
        async with _client(tenant, settings) as client:
            created = await client.user.create(
                user_id="first", email="Alice@Example.com"
            )
            found = await client.user.get_by_email(email="alice@example.com")
            assert found == created

            with pytest.raises(NotFoundError):
                await client.user.get_by_email(email="missing@example.com")

            await client.user.create(user_id="second", email="ALICE@example.com")
            with pytest.raises(InvalidRequestError) as error:
                await client.user.get_by_email(email="alice@example.com")
        assert error.value.param == "email"

    async def test_update_keeps_fields_passed_as_none(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Keep stored values when an update field is None."""
        async with _client(tenant, settings) as client:
            created = await client.user.create(
                user_id="update-1",
                email="old@example.com",
                first_name="Old",
                last_name="Name",
                metadata={"tier": "gold"},
                time_zone="UTC",
                disable_default_ontology=True,
            )
            unchanged = await client.user.update(
                created.uuid,
                email=None,
                first_name=None,
                metadata=None,
                time_zone=None,
                disable_default_ontology=None,
            )
            changed = await client.user.update(
                created.uuid, first_name="New", disable_default_ontology=False
            )

        assert unchanged == created
        assert changed.first_name == "New"
        assert changed.disable_default_ontology is False
        assert changed.last_name == "Name"
        assert changed.email == "old@example.com"
        assert changed.metadata == {"tier": "gold"}
        assert changed.user_id == "update-1"

    async def test_list_pages_and_searches(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Walk user pages and filter users by a search term."""
        async with _client(tenant, settings) as client:
            for index in range(3):
                await client.user.create(
                    user_id=f"list-{index}",
                    email=f"user{index}@test.invalid",
                    first_name=("Ada" if index == 0 else "Élodie")
                    if index in {0, 1}
                    else f"User{index}",
                )
            first = await client.user.list(page_size=2, order_by="user_id", order="asc")
            second = await client.user.list(
                page_size=2,
                order_by="user_id",
                order="asc",
                cursor=first.next_cursor,
            )
            matches = await client.user.list(search="user1")
            lowercase_accent = await client.user.list(search="é")
            lowercase_ascii = await client.user.list(search="a")
            with pytest.raises(InvalidRequestError) as error:
                await client.user.list(order_by="uuid")

        assert len(first.items) == 2
        assert first.total_size == 3
        assert first.next_cursor
        assert len(second.items) == 1
        assert second.next_cursor is None
        assert [user.user_id for user in matches.items] == ["list-1"]
        assert lowercase_accent.items == []
        assert "list-0" in {user.user_id for user in lowercase_ascii.items}
        assert error.value.param == "order_by"

    async def test_other_tenant_gets_not_found(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Hide users from a client bound to another tenant."""
        async with _client(tenant, settings) as owner:
            created = await owner.user.create(
                user_id="tenant-owned", email="owned@example.com"
            )
        async with _client(uuid4().hex, settings) as other:
            with pytest.raises(NotFoundError):
                await other.user.get(created.uuid)
            with pytest.raises(NotFoundError):
                await other.user.lookup(user_id="tenant-owned")
            with pytest.raises(NotFoundError):
                await other.user.get_by_email(email="owned@example.com")

    async def test_rejects_bad_metadata_and_time_zone(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Reject invalid metadata, time zones, emails and UUIDs."""
        async with _client(tenant, settings) as client:
            with pytest.raises(InvalidRequestError) as metadata_error:
                await client.user.create(metadata={"bad-key": "value"})
            with pytest.raises(InvalidRequestError) as zone_error:
                await client.user.create(time_zone="Not/AZone")
            with pytest.raises(InvalidRequestError) as email_error:
                await client.user.create(email="not-an-email")
            with pytest.raises(InvalidIdentifierError):
                await client.user.get("not-a-uuid")

        assert metadata_error.value.param == "metadata"
        assert zone_error.value.param == "time_zone"
        assert email_error.value.param == "email"

    async def test_end_to_end_user_flow(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Record the full user read and update flow as an artifact."""
        async with _client(tenant, settings) as client:
            await client.user.create(
                user_id="e2e-1",
                email="First@Example.com",
                first_name="First",
                last_name="Person",
                metadata={"region": "west"},
                time_zone="UTC",
            )
            await client.user.create(
                user_id="e2e-2", email="second@example.com", first_name="Second"
            )
            fetched = await client.user.get_by_email(email="first@example.com")
            by_id = await client.user.lookup(user_id="e2e-1")
            updated = await client.user.update(fetched.uuid, first_name="Renamed")
            page = await client.user.list(order_by="user_id", order="asc")

        actual = _normalize(
            {
                "get": fetched.model_dump(mode="json"),
                "lookup": by_id.model_dump(mode="json"),
                "updated": updated.model_dump(mode="json"),
                "list": page.model_dump(mode="json"),
            }
        )
        assert_artifact(_ARTIFACTS / "test_end_to_end_user_flow.json", actual)
