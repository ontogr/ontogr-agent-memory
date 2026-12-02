"""Fact-state filters applied to historical states read from the memory store."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.records import FactRecord
from ontogr_mem.models.search import MetadataFilterGroup, SearchFilters


class MetadataGroupMatcher:
    """Evaluate metadata predicates against one union of metadata values."""

    @classmethod
    def matches(cls, group: MetadataFilterGroup, metadata: Any) -> bool:
        """Report whether a metadata union satisfies a filter tree."""
        results = [cls._leaf(item, metadata) for item in group.filters]
        results.extend(cls.matches(nested, metadata) for nested in group.groups)
        if not results:
            return True
        return all(results) if group.type == "and" else any(results)

    @staticmethod
    def _leaf(item: Any, metadata: Any) -> bool:
        """Evaluate one metadata leaf against the values stored for its key."""
        raw = metadata.get(item.property_name)
        values = (
            [str(value) for value in raw if isinstance(raw, list)]
            if isinstance(raw, list)
            else [str(raw)]
            if raw is not None
            else []
        )
        if item.operator == "is_null":
            return not values
        if item.operator == "is_not_null":
            return bool(values)
        expected = item.value
        comparisons = {
            "eq": lambda: str(expected) in values,
            "ne": lambda: any(value != str(expected) for value in values),
            "gt": lambda: any(value > str(expected) for value in values),
            "lt": lambda: any(value < str(expected) for value in values),
            "gte": lambda: any(value >= str(expected) for value in values),
            "lte": lambda: any(value <= str(expected) for value in values),
            "contains": lambda: any(str(expected) in value for value in values),
            "in": lambda: any(
                value in [str(candidate) for candidate in expected or []]
                for value in values
            ),
        }
        return bool(comparisons[item.operator]())


class FactFilterMatcher:
    """Apply edge filters to fact states read from history."""

    @classmethod
    def matches(
        cls,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        fact: FactRecord,
        filters: SearchFilters | None,
    ) -> bool:
        """Report whether one fact state satisfies every supplied filter."""
        if filters is None:
            return True
        return (
            cls._type_matches(fact, filters)
            and cls._node_matches(transaction, key, fact, filters)
            and cls._episode_matches(transaction, key, fact, filters)
            and cls._metadata_matches(transaction, key, fact, filters)
            and cls._value_matches(fact, filters)
        )

    @staticmethod
    def _type_matches(fact: FactRecord, filters: SearchFilters) -> bool:
        """Check the predicate and identifier filters."""
        if filters.edge_types and fact.predicate not in filters.edge_types:
            return False
        if filters.exclude_edge_types and fact.predicate in filters.exclude_edge_types:
            return False
        return not (filters.edge_uuids and fact.uuid not in filters.edge_uuids)

    @staticmethod
    def _node_matches(
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        fact: FactRecord,
        filters: SearchFilters,
    ) -> bool:
        """Check endpoint filters after following merges."""
        if filters.connected_node_uuids:
            endpoints = {
                member
                for uuid in filters.connected_node_uuids
                for member in transaction.merge_group(key.graph_uuid, uuid)
            }
            if not endpoints & {fact.subject_uuid, fact.object_uuid}:
                return False
        if filters.source_node_uuids:
            sources = {
                member
                for uuid in filters.source_node_uuids
                for member in transaction.merge_group(key.graph_uuid, uuid)
            }
            if fact.subject_uuid not in sources:
                return False
        if filters.target_node_uuids:
            targets = {
                member
                for uuid in filters.target_node_uuids
                for member in transaction.merge_group(key.graph_uuid, uuid)
            }
            if fact.object_uuid not in targets:
                return False
        return True

    @staticmethod
    def _episode_matches(
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        fact: FactRecord,
        filters: SearchFilters,
    ) -> bool:
        """Check supporting episodes of the fact state."""
        if not filters.episode_uuids:
            return True
        claims = transaction.get_claims(key.graph_uuid, list(fact.claim_uuids))
        return bool(
            {claim.episode_uuid for claim in claims} & set(filters.episode_uuids)
        )

    @staticmethod
    def _metadata_matches(
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        fact: FactRecord,
        filters: SearchFilters,
    ) -> bool:
        """Check metadata on any episode that supports the fact state."""
        group = filters.metadata_filters
        if group is None:
            return True
        claims = transaction.get_claims(key.graph_uuid, list(fact.claim_uuids))
        metadata: dict[str, list[str]] = {}
        for claim in claims:
            episode = transaction.get_episode(key.graph_uuid, claim.episode_uuid)
            if episode is None:
                continue
            for name, value in episode.metadata.items():
                values = metadata.setdefault(name, [])
                for item in value if isinstance(value, list) else [value]:
                    text = str(item)
                    if text not in values:
                        values.append(text)
        return MetadataGroupMatcher.matches(group, metadata)

    @classmethod
    def _value_matches(cls, fact: FactRecord, filters: SearchFilters) -> bool:
        """Check attribute and timestamp predicates."""
        for item in filters.property_filters or []:
            value = fact.attributes.get(item.property_name)
            if not cls._compare(value, item.operator, item.value):
                return False
        if filters.date_filters is not None:
            for group in filters.date_filters.any_of:
                if all(
                    cls._compare(
                        getattr(fact, item.field),
                        item.operator,
                        None
                        if item.value is None
                        else datetime.fromisoformat(item.value),
                    )
                    for item in group.all_of
                ):
                    return True
            return False
        return True

    @staticmethod
    def _compare(value: Any, operator: str, expected: Any) -> bool:
        """Compare one stored value with a filter value."""
        if operator == "is_null":
            return value is None
        if operator == "is_not_null":
            return value is not None
        if value is None:
            return False
        if operator == "in":
            return value in (expected or [])
        comparisons = {
            "eq": lambda: value == expected,
            "ne": lambda: value != expected,
            "gt": lambda: value > expected,
            "lt": lambda: value < expected,
            "gte": lambda: value >= expected,
            "lte": lambda: value <= expected,
        }
        return bool(comparisons[operator]())
