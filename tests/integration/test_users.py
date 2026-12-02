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


class StubEmbedder:
    """Supply stable vectors without an external embedding service."""

    model_name = "user-test"
    dimensions = 2

    async def embed_query(self, text: str) -> list[float]:
        """Return the embedding of the query text as one passage."""
        return (await self.embed([text]))[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector for each supplied text."""
        return [[0.0, 1.0] for _ in texts]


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

    async def test_rejects_empty_user_id_on_create(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Reject an empty external id, which lookup cannot resolve."""
        async with _client(tenant, settings) as client:
            with pytest.raises(InvalidRequestError) as raised:
                await client.user.create(user_id="")
        assert raised.value.param == "user_id"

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

    async def test_profile_change_renames_the_user_node(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Rename the user node when a name of the user changes."""
        async with AsyncMemory(
            tenant, settings=settings, embedder=StubEmbedder()
        ) as client:
            renamed = await client.user.create(
                user_id="node-rename",
                first_name="Ada",
                last_name="Lovelace",
                disable_default_ontology=True,
            )
            other = await client.user.create(
                user_id="node-other",
                first_name="Bo",
                last_name="Lin",
                disable_default_ontology=True,
            )
            before = await client.user.get_node(renamed.uuid)
            await client.user.get_node(other.uuid)
            await client.user.update(renamed.uuid, first_name="Grace")
            after = await client.user.get_node(renamed.uuid)
            other_after = await client.user.get_node(other.uuid)
        async with AsyncMemory(
            uuid4().hex, settings=settings, embedder=StubEmbedder()
        ) as stranger:
            stranger_user = await stranger.user.create(
                user_id="node-stranger",
                first_name="Ada",
                last_name="Lovelace",
                disable_default_ontology=True,
            )
            stranger_node = await stranger.user.get_node(stranger_user.uuid)

        assert before.name == "Ada Lovelace"
        assert after.uuid == before.uuid
        assert after.name == "Grace Lovelace"
        assert other_after.name == "Bo Lin"
        assert stranger_node.name == "Ada Lovelace"

    async def test_email_change_keeps_a_renamed_user_node(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Keep a user node name that was changed directly when the email changes."""
        async with AsyncMemory(
            tenant, settings=settings, embedder=StubEmbedder()
        ) as client:
            user = await client.user.create(
                user_id="node-manual",
                first_name="Ada",
                last_name="Lovelace",
                disable_default_ontology=True,
            )
            node = await client.user.get_node(user.uuid)
            await client.graph.node.update(
                user.graph_uuid, node.uuid, name="Manual Name"
            )
            await client.user.update(user.uuid, email="ada@example.invalid")
            kept = await client.user.get_node(user.uuid)
        async with AsyncMemory(
            uuid4().hex, settings=settings, embedder=StubEmbedder()
        ) as stranger:
            stranger_user = await stranger.user.create(
                user_id="node-manual",
                first_name="Ada",
                last_name="Lovelace",
                disable_default_ontology=True,
            )
            stranger_node = await stranger.user.get_node(stranger_user.uuid)

        assert kept.name == "Manual Name"
        assert stranger_node.name == "Ada Lovelace"

    async def test_reads_existing_user_node_without_an_embedder(
        self, tenant: str, settings: MemorySettings
    ) -> None:
        """Return an existing user node from a client that has no embedder."""
        async with AsyncMemory(
            tenant, settings=settings, embedder=StubEmbedder()
        ) as writer:
            created = await writer.user.create(
                user_id="node-read", first_name="Ada", disable_default_ontology=True
            )
            other = await writer.user.create(
                user_id="node-read-other",
                first_name="Bo",
                disable_default_ontology=True,
            )
            created_node = await writer.user.get_node(created.uuid)
            other_node = await writer.user.get_node(other.uuid)
        async with _client(tenant, settings) as reader:
            node = await reader.user.get_node(created.uuid)
            other_again = await reader.user.get_node(other.uuid)

        assert node.uuid == created_node.uuid
        assert node.name == "Ada"
        assert other_again.uuid == other_node.uuid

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
