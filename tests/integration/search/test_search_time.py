"""World-time and known-time reads over derived facts."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.models.records import FactRecord
from ontogr_mem.models.search import (
    DateFilter,
    DateFilterGroup,
    DateFilters,
    SearchFilters,
)
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings
from tests.integration.search.conftest import GraphSeeder


class TestSearchTime:
    """Check current, as-of and known-at edge search over fact history."""

    async def test_as_of_selects_the_fact_valid_at_that_time(
        self, seeder: GraphSeeder
    ) -> None:
        """A past world time returns the ended fact, not the current one."""
        graph = await seeder.graph()
        start = datetime(2026, 1, 1, tzinfo=UTC)
        end = datetime(2026, 6, 1, tzinfo=UTC)
        await seeder.edge(
            graph,
            "Ada",
            "Initech",
            "WORKS_AT",
            "Ada worked at Initech",
            valid_at=start,
            invalid_at=end,
        )
        await seeder.edge(
            graph,
            "Ada",
            "Globex",
            "WORKS_AT",
            "Ada works at Globex",
            valid_at=end,
        )
        current = await seeder.memory.graph.search_edges(
            graph.uuid, query="Ada works at", page_size=50
        )
        assert {item.fact for item in current.items} == {"Ada works at Globex"}

        past = await seeder.memory.graph.search_edges(
            graph.uuid,
            query="Ada works at",
            as_of=datetime(2026, 3, 1, tzinfo=UTC),
            page_size=50,
        )
        assert {item.fact for item in past.items} == {"Ada worked at Initech"}

    async def test_known_at_replaces_candidates_with_historical_state(
        self, seeder: GraphSeeder, settings: MemorySettings
    ) -> None:
        """A known-time search returns the state the fact held then."""
        graph = await seeder.graph()
        result = await seeder.edge(
            graph, "Ada", "Contoso", "WORKS_AT", "Ada works at Contoso"
        )
        now = datetime.now(UTC)
        past = now - timedelta(days=10)
        middle = now - timedelta(days=5)
        await self._append_states(settings, graph.uuid, result.edge_uuid, past, now)

        current = await seeder.memory.graph.search_edges(
            graph.uuid, query="Ada works at Contoso"
        )
        assert current.items[0].fact == "Ada works at Contoso"

        historical = await seeder.memory.graph.search_edges(
            graph.uuid, query="Ada works at Contoso", known_at=middle
        )
        assert historical.items[0].fact == "Ada worked at Initech"
        assert historical.items[0].uuid == result.edge_uuid

    async def test_known_at_after_update_returns_only_the_replacement(
        self, stub_seeder: GraphSeeder
    ) -> None:
        """A search at a later record time skips the statement that was replaced."""
        graph = await stub_seeder.graph()
        original = await stub_seeder.edge(
            graph, "Ada", "Contoso", "WORKS_AT", "Ada works at Contoso"
        )
        before_update = datetime.now(UTC)
        replacement = await stub_seeder.memory.graph.edge.update(
            graph.uuid, original.edge_uuid, fact="Ada works at Initech"
        )
        after_update = datetime.now(UTC)

        earlier = await stub_seeder.memory.graph.search_edges(
            graph.uuid, query="Ada works at", known_at=before_update
        )
        assert {item.uuid for item in earlier.items} == {original.edge_uuid}

        later = await stub_seeder.memory.graph.search_edges(
            graph.uuid, query="Ada works at", known_at=after_update
        )
        assert {item.uuid for item in later.items} == {replacement.uuid}

    async def test_edge_cursor_is_rejected_for_a_different_query(
        self, stub_seeder: GraphSeeder
    ) -> None:
        """A page cursor from one listing cannot page another listing."""
        graph = await stub_seeder.graph()
        await stub_seeder.edge(graph, "Ada", "Contoso", "WORKS_AT", "Ada at Contoso")
        await stub_seeder.edge(graph, "Ada", "Initech", "KNOWS", "Ada knows Initech")
        known_at = datetime.now(UTC)
        first = await stub_seeder.memory.graph.edge.list(
            graph.uuid, known_at=known_at, page_size=1
        )
        assert first.next_cursor is not None

        with pytest.raises(InvalidRequestError):
            await stub_seeder.memory.graph.edge.list(
                graph.uuid,
                known_at=known_at,
                filters=SearchFilters(edge_types=["WORKS_AT"]),
                page_size=1,
                cursor=first.next_cursor,
            )

    async def test_date_range_filter_applies_to_historical_states(
        self, stub_seeder: GraphSeeder
    ) -> None:
        """A timestamp range filter matches a fact read at a known time."""
        graph = await stub_seeder.graph()
        await stub_seeder.edge(
            graph,
            "Ada",
            "Contoso",
            "WORKS_AT",
            "Ada works at Contoso",
            valid_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
        known_at = datetime.now(UTC)
        date_filters = DateFilters(
            any_of=[
                DateFilterGroup(
                    all_of=[
                        DateFilter(
                            field="valid_at",
                            operator="gte",
                            value=datetime(2025, 6, 1, tzinfo=UTC),
                        )
                    ]
                )
            ]
        )
        listed = await stub_seeder.memory.graph.edge.list(
            graph.uuid,
            known_at=known_at,
            filters=SearchFilters(date_filters=date_filters),
        )
        assert [item.fact for item in listed.items] == ["Ada works at Contoso"]

    @staticmethod
    async def _append_states(
        settings: MemorySettings,
        graph_uuid: str,
        fact_uuid: str,
        past: datetime,
        now: datetime,
    ) -> None:
        """Seed two recorded states of one fact through the memory store."""
        memory_store = ServiceBootstrap(settings).memory_store()

        def work(transaction: Any) -> None:
            rows = transaction.get_facts(graph_uuid, [fact_uuid])
            current: FactRecord = rows[0]
            transaction.append_fact_history(
                replace(current, fact="Ada worked at Initech"), past
            )
            transaction.append_fact_history(current, now)

        try:
            await memory_store.write(work)
        finally:
            await memory_store.close()
