"""Exercise tenant defaults and per-graph overrides for extraction instructions."""

from collections.abc import Callable
from typing import Any

import pytest

from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.models.context import Instruction
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import recording_path


_ZONE = Instruction(name="domain", text="Use the vocabulary of the billing domain.")
_PRIORITY = Instruction(name="scope", text="Only record facts about active accounts.")


class TestGraphInstructions:
    """Check instruction inheritance, replacement and validation through the client."""

    async def test_get_instructions_inherits_tenant_default(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A graph without an override reports the tenant list as inherited."""
        memory = await memory_factory(run_worker=False)
        graph = await memory.graph.create(graph_id="instructions-inherits")
        await memory.instructions.set_default(
            kind="extraction", instructions=[_ZONE, _PRIORITY]
        )

        effective = await memory.graph.get_instructions(graph.uuid)

        assert effective.inherited is True
        assert effective.instructions == [_ZONE, _PRIORITY]
        assert_artifact(
            recording_path(
                "test_instructions",
                "test_get_instructions_inherits_tenant_default",
                kind="artifacts",
            ),
            {
                "inherited": effective.inherited,
                "instructions": [item.model_dump() for item in effective.instructions],
            },
        )

    async def test_graph_set_replaces_the_set(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A graph's own list replaces the default for that graph only."""
        memory = await memory_factory(run_worker=False)
        graph = await memory.graph.create(graph_id="instructions-override")
        other = await memory.graph.create(graph_id="instructions-other")
        await memory.instructions.set_default(kind="extraction", instructions=[_ZONE])
        stored = await memory.graph.set_instructions(
            graph.uuid, instructions=[_PRIORITY]
        )

        effective = await memory.graph.get_instructions(graph.uuid)
        untouched = await memory.graph.get_instructions(other.uuid)

        assert stored.inherited is False
        assert effective.inherited is False
        assert effective.instructions == [_PRIORITY]
        assert untouched.inherited is True
        assert untouched.instructions == [_ZONE]
        assert_artifact(
            recording_path(
                "test_instructions",
                "test_graph_set_replaces_the_set",
                kind="artifacts",
            ),
            {
                "inherited": effective.inherited,
                "instructions": [item.model_dump() for item in effective.instructions],
                "other_inherited": untouched.inherited,
            },
        )

    async def test_empty_list_restores_default(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Clearing a graph list restores the tenant list; clearing that leaves none."""
        memory = await memory_factory(run_worker=False)
        graph = await memory.graph.create(graph_id="instructions-restored")
        await memory.instructions.set_default(kind="extraction", instructions=[_ZONE])
        await memory.graph.set_instructions(graph.uuid, instructions=[_PRIORITY])

        restored = await memory.graph.set_instructions(graph.uuid, instructions=[])
        assert restored.inherited is True
        assert restored.instructions == [_ZONE]

        cleared = await memory.instructions.set_default(
            kind="extraction", instructions=[]
        )
        assert cleared.inherited is False
        assert cleared.instructions == []
        assert await memory.graph.get_instructions(graph.uuid) == cleared

    @pytest.mark.parametrize(
        "instructions",
        [
            [Instruction(name=f"name{number}", text="x") for number in range(6)],
            [Instruction(name="domain", text="x" * 101)],
            [Instruction(name="x" * 101, text="x")],
            [_ZONE, _ZONE],
        ],
    )
    async def test_rejects_six_instructions_and_long_text(
        self, memory_factory: Callable[..., Any], instructions: list[Instruction]
    ) -> None:
        """Extraction instruction lists obey the shared name, text and count limits."""
        memory = await memory_factory(run_worker=False)
        with pytest.raises(InvalidRequestError) as raised:
            await memory.instructions.set_default(
                kind="extraction", instructions=instructions
            )
        assert raised.value.param == "instructions"

    async def test_extraction_kind_on_tenant_default(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Extraction defaults are stored apart from user summary defaults."""
        memory = await memory_factory(run_worker=False)
        extracted = await memory.instructions.set_default(
            kind="extraction", instructions=[_ZONE]
        )
        summary = await memory.instructions.set_default(
            kind="user_summary",
            instructions=[Instruction(name="personal_details", text="Record cities.")],
        )

        assert await memory.instructions.get_default(kind="extraction") == extracted
        assert await memory.instructions.get_default(kind="user_summary") == summary
        assert [item.text for item in extracted.instructions] == [_ZONE.text]
        assert [item.text for item in summary.instructions] == ["Record cities."]
        assert_artifact(
            recording_path(
                "test_instructions",
                "test_extraction_kind_on_tenant_default",
                kind="artifacts",
            ),
            {
                "extraction": [item.text for item in extracted.instructions],
                "user_summary": [item.text for item in summary.instructions],
            },
        )
