"""Exercise tenant-scoped context template storage and validation."""

from collections.abc import Callable
from typing import Any

import pytest

from ontogr_mem import AsyncMemory
from ontogr_mem.errors import AlreadyExistsError, InvalidRequestError, NotFoundError


class TestContextTemplates:
    """Check templates through the client's public context namespace."""

    async def test_create_get_list_update_delete_round_trip(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Persist template changes and hide them from another tenant."""
        memory = await memory_factory()
        other = await memory_factory("other-template-tenant")
        created = await memory.context.create_template(
            name="Daily", template="Facts\n%{edges limit=2}"
        )
        assert await memory.context.get_template(created.uuid) == created
        assert (await memory.context.list_templates(name="Daily")).items == [created]
        assert (await other.context.list_templates()).items == []

        changed = await memory.context.update_template(
            created.uuid, name="Weekly", template="%{entities}"
        )

        assert changed.uuid == created.uuid
        assert changed.name == "Weekly"
        assert changed.template == "%{entities}"
        assert (await memory.context.list_templates(name="Daily")).total_size == 0
        assert await memory.context.delete_template(changed.uuid) is None
        with pytest.raises(NotFoundError):
            await memory.context.get_template(changed.uuid)

    @pytest.mark.parametrize("variable", ["observations", "thread_summaries"])
    async def test_rejects_unsupported_variable(
        self, memory: AsyncMemory, variable: str
    ) -> None:
        """Report the template field for variables that have no data source."""
        with pytest.raises(InvalidRequestError) as result:
            await memory.context.create_template(
                name="Invalid", template=f"%{{{variable}}}"
            )
        assert result.value.param == "template"

    @pytest.mark.parametrize(
        "template",
        [
            "%{edges unknown=true}",
            "%{user_summary limit=2}",
            "%{episodes types=[Person]}",
            "%{entities include_attributes=yes}",
        ],
    )
    async def test_rejects_unknown_parameter(
        self, memory: AsyncMemory, template: str
    ) -> None:
        """Report the template field for a parameter a variable does not accept."""
        with pytest.raises(InvalidRequestError) as result:
            await memory.context.create_template(name="Invalid", template=template)
        assert result.value.param == "template"

    async def test_rejects_duplicate_name(self, memory: AsyncMemory) -> None:
        """Enforce unique names even when the template text differs."""
        await memory.context.create_template(name="Daily", template="%{edges}")
        with pytest.raises(AlreadyExistsError):
            await memory.context.create_template(name="Daily", template="%{entities}")

    async def test_delete_returns_none_and_get_is_not_found(
        self, memory: AsyncMemory
    ) -> None:
        """Return None on deletion and report a deleted template as missing."""
        created = await memory.context.create_template(
            name="Temporary", template="%{user_summary}"
        )
        assert await memory.context.delete_template(created.uuid) is None
        with pytest.raises(NotFoundError):
            await memory.context.get_template(created.uuid)

    @pytest.mark.parametrize(
        "template",
        [
            "a" * 1201,
            "%{edges limit=0}",
            "%{edges types=[1bad]}",
            "%{edges types=[_Knows]}",
        ],
    )
    async def test_rejects_invalid_template_text(
        self, memory: AsyncMemory, template: str
    ) -> None:
        """Reject oversized templates and malformed variable parameters."""
        with pytest.raises(InvalidRequestError) as result:
            await memory.context.create_template(name="Invalid", template=template)
        assert result.value.param == "template"

    async def test_rejects_oversized_name(self, memory: AsyncMemory) -> None:
        """Limit template names to 100 characters."""
        with pytest.raises(InvalidRequestError) as result:
            await memory.context.create_template(name="n" * 101, template="%{edges}")
        assert result.value.param == "name"
