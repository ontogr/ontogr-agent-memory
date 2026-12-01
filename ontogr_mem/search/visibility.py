"""Visibility rules for current, as-of and known-at fact states."""

from __future__ import annotations

from datetime import datetime

from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.models.records import FactRecord


class FactVisibility:
    """Select the fact states visible under validity and record-time filters."""

    @staticmethod
    def validate_time(value: datetime | None, param: str) -> None:
        """Require a timezone-aware datetime for a temporal filter.

        Raises:
            InvalidRequestError: The datetime has no timezone.
        """
        if value is not None and value.tzinfo is None:
            raise InvalidRequestError("Use a timezone-aware datetime.", param)

    @staticmethod
    def valid_at(fact: FactRecord, moment: datetime) -> bool:
        """Report whether a fact state is valid at a world time."""
        if fact.valid_at is not None and fact.valid_at > moment:
            return False
        return fact.invalid_at is None or fact.invalid_at > moment

    @classmethod
    def visible(
        cls, fact: FactRecord, reference: datetime, as_of: datetime | None
    ) -> bool:
        """Report whether a fact state is valid at the requested world time."""
        if fact.expired_at is not None or fact.retired_at is not None:
            return False
        if as_of is not None:
            if fact.valid_at is not None and fact.valid_at > as_of:
                return False
            return not (fact.invalid_at is not None and fact.invalid_at <= as_of)
        return not (fact.invalid_at is not None and fact.invalid_at <= reference)

    @classmethod
    def current(cls, fact: FactRecord, now: datetime, as_of: datetime | None) -> bool:
        """Report whether a stored fact passes the search candidate check."""
        if fact.expired_at is not None or fact.retired_at is not None:
            return False
        return cls.valid_at(fact, as_of or now)

    def select_fact(
        self,
        transaction: MemoryStoreTransaction,
        graph_uuid: str,
        uuid: str,
        *,
        as_of: datetime | None,
        known_at: datetime | None,
        now: datetime,
    ) -> FactRecord | None:
        """Return the fact state visible under the requested time filters."""
        if known_at is not None:
            states = transaction.facts_known_at(graph_uuid, known_at, uuids=[uuid])
            if not states or not self.visible(states[0], known_at, as_of):
                return None
            return states[0]
        rows = transaction.get_facts(graph_uuid, [uuid])
        if not rows or not self.visible(rows[0], now, as_of):
            return None
        return rows[0]

    def select_facts(
        self,
        transaction: MemoryStoreTransaction,
        graph_uuid: str,
        candidates: list[FactRecord],
        *,
        as_of: datetime | None,
        known_at: datetime | None,
        now: datetime,
    ) -> list[FactRecord]:
        """Return the visible states of a page of fact candidates."""
        if known_at is not None:
            states = {
                state.uuid: state
                for state in transaction.facts_known_at(
                    graph_uuid,
                    known_at,
                    uuids=[fact.uuid for fact in candidates],
                )
            }
            return [
                state
                for fact in candidates
                if (state := states.get(fact.uuid)) is not None
                and self.visible(state, known_at, as_of)
            ]
        return [fact for fact in candidates if self.visible(fact, now, as_of)]
