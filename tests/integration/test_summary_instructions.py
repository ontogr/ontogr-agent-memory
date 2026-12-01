"""Exercise tenant defaults and per-user overrides for summary instructions."""

import pytest

from ontogr_mem import AsyncMemory
from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.models.context import Instruction
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import recording_path


_PERSONAL = Instruction(name="personal_details", text="Record the user's home city.")
_WORK = Instruction(name="work_and_study", text="Record the user's occupation.")
_UNKNOWN = Instruction(name="unknown", text="Look for secrets.")


class TestSummaryInstructions:
    """Check instruction resolution through the public client."""

    async def test_user_inherits_tenant_default(self, memory: AsyncMemory) -> None:
        """A user without an override uses the tenant's default instructions."""
        user = await memory.user.create(user_id="inherited-user")
        await memory.instructions.set_default(
            kind="user_summary", instructions=[_PERSONAL, _WORK]
        )

        effective = await memory.user.get_summary_instructions(user.uuid)

        assert effective.inherited is True
        assert effective.instructions == [_PERSONAL, _WORK]
        assert_artifact(
            recording_path(
                "context",
                "test_user_inherits_tenant_default",
                kind="artifacts",
            ),
            {
                "inherited": effective.inherited,
                "instructions": [item.model_dump() for item in effective.instructions],
            },
        )

    async def test_user_override_replaces_default(self, memory: AsyncMemory) -> None:
        """A user's own list replaces the tenant default for that user only."""
        user = await memory.user.create(user_id="override-user")
        other = await memory.user.create(user_id="other-user")
        await memory.instructions.set_default(
            kind="user_summary", instructions=[_PERSONAL]
        )
        await memory.user.set_summary_instructions(user.uuid, instructions=[_WORK])

        effective = await memory.user.get_summary_instructions(user.uuid)
        untouched = await memory.user.get_summary_instructions(other.uuid)

        assert effective.inherited is False
        assert effective.instructions == [_WORK]
        assert untouched.inherited is True
        assert untouched.instructions == [_PERSONAL]
        assert_artifact(
            recording_path(
                "context",
                "test_user_override_replaces_default",
                kind="artifacts",
            ),
            {
                "inherited": effective.inherited,
                "instructions": [item.model_dump() for item in effective.instructions],
                "other_inherited": untouched.inherited,
            },
        )

    async def test_empty_user_list_restores_default(self, memory: AsyncMemory) -> None:
        """Clearing an override restores the default, and clearing it leaves none."""
        user = await memory.user.create(user_id="restored-user")
        await memory.instructions.set_default(
            kind="user_summary", instructions=[_PERSONAL]
        )
        await memory.user.set_summary_instructions(user.uuid, instructions=[_WORK])

        restored = await memory.user.set_summary_instructions(
            user.uuid, instructions=[]
        )
        assert restored.inherited is True
        assert restored.instructions == [_PERSONAL]

        cleared = await memory.instructions.set_default(
            kind="user_summary", instructions=[]
        )
        assert cleared.inherited is False
        assert cleared.instructions == []
        assert await memory.user.get_summary_instructions(user.uuid) == cleared

    @pytest.mark.parametrize(
        "instructions",
        [
            [_PERSONAL, _WORK, _PERSONAL, _WORK, _PERSONAL, _WORK],
            [_UNKNOWN],
            [Instruction(name="personal_details", text="x" * 101)],
            [Instruction(name="personal_details", text="first"), _PERSONAL],
        ],
    )
    async def test_rejects_invalid_instructions(
        self, memory: AsyncMemory, instructions: list[Instruction]
    ) -> None:
        """Reject too many entries, unknown names, long text and duplicate names."""
        user = await memory.user.create(user_id="invalid-instructions-user")
        with pytest.raises(InvalidRequestError) as result:
            await memory.user.set_summary_instructions(
                user.uuid, instructions=instructions
            )
        assert result.value.param == "instructions"
