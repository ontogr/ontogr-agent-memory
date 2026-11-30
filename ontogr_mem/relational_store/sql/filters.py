"""Parameterized SQL predicates for Zep filters on list reads."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, ClassVar

from ontogr_mem.models.search import MetadataFilterGroup, SearchFilters
from ontogr_mem.relational_store.sql.dialect import SqlDialect


class FilterSqlBuilder:
    """Translate validated filters into bound SQL terms and values."""

    def __init__(self, dialect: SqlDialect) -> None:
        """Store the SQL dialect used to build JSON expressions."""
        self._dialect = dialect

    OPERATORS: ClassVar[dict[str, str]] = {
        "eq": "=",
        "ne": "<>",
        "gt": ">",
        "lt": "<",
        "gte": ">=",
        "lte": "<=",
    }

    def _marks(self, values: Sequence[Any]) -> str:
        """Return a comma-separated list of placeholders."""
        return ", ".join(self._dialect.placeholder for _ in values)

    def _properties(
        self,
        terms: list[str],
        values: list[Any],
        filters: SearchFilters,
        column: str,
    ) -> None:
        """Add predicates on a JSON attributes column."""
        for item in filters.property_filters or []:
            expression = self._dialect.json_value(column)
            if item.operator == "is_null":
                terms.append(f"{expression} IS NULL")
                values.append(f"$.{item.property_name}")
            elif item.operator == "is_not_null":
                terms.append(f"{expression} IS NOT NULL")
                values.append(f"$.{item.property_name}")
            elif item.operator == "in":
                items = (
                    [str(value) for value in item.value]
                    if isinstance(item.value, list)
                    else []
                )
                if not items:
                    terms.append("0 = 1")
                    continue
                terms.append(f"{expression} IN ({self._marks(items)})")
                values.append(f"$.{item.property_name}")
                values.extend(self._dialect.json_parameter(item) for item in items)
            else:
                terms.append(f"{expression} {self.OPERATORS[item.operator]} ?")
                values.append(f"$.{item.property_name}")
                values.append(self._dialect.json_parameter(item.value))

    def _dates(
        self,
        terms: list[str],
        values: list[Any],
        filters: SearchFilters,
    ) -> None:
        """Add OR-ed groups of AND-ed timestamp predicates."""
        if filters.date_filters is None:
            return
        groups: list[str] = []
        for group in filters.date_filters.any_of:
            parts: list[str] = []
            for item in group.all_of:
                if item.operator == "is_null":
                    parts.append(f"{item.field} IS NULL")
                elif item.operator == "is_not_null":
                    parts.append(f"{item.field} IS NOT NULL")
                else:
                    parts.append(f"{item.field} {self.OPERATORS[item.operator]} ?")
                    values.append(item.value)
            if parts:
                groups.append("(" + " AND ".join(parts) + ")")
        if groups:
            terms.append("(" + " OR ".join(groups) + ")")

    def _metadata_leaf(self, values: list[Any], column: str, item: Any) -> str:
        """Build one leaf over the values stored for a metadata key."""
        if item.operator == "in" and not item.value:
            return "0 = 1"
        path = f"$.{item.property_name}"
        expression = self._dialect.json_elements(column, path=True)
        values.append(path)
        if item.operator == "is_null":
            return f"NOT EXISTS (SELECT 1 FROM {expression})"
        if item.operator == "is_not_null":
            return f"EXISTS (SELECT 1 FROM {expression})"
        if item.operator == "in":
            items = [str(value) for value in item.value or []]
            if not items:
                return "0 = 1"
            marks = self._marks(items)
            values.extend(self._dialect.json_parameter(item) for item in items)
            condition = f"item.value IN ({marks})"
        elif item.operator == "contains":
            values.append(item.value)
            condition = self._dialect.text_contains("item.value")
        else:
            values.append(self._dialect.json_parameter(item.value))
            condition = f"item.value {self.OPERATORS[item.operator]} ?"
        return f"EXISTS (SELECT 1 FROM {expression} AS item WHERE {condition})"

    def _metadata_clause(
        self, values: list[Any], group: MetadataFilterGroup, column: str
    ) -> str:
        """Translate a metadata filter tree into one SQL predicate."""
        parts = [self._metadata_leaf(values, column, item) for item in group.filters]
        parts.extend(
            self._metadata_clause(values, nested, column) for nested in group.groups
        )
        if not parts:
            return "1 = 1"
        joiner = " AND " if group.type == "and" else " OR "
        return "(" + joiner.join(parts) + ")"

    def _metadata(
        self, terms: list[str], values: list[Any], filters: SearchFilters, column: str
    ) -> None:
        """Add metadata predicates on a JSON column to a list query."""
        if filters.metadata_filters is None:
            return
        clause = self._metadata_clause(values, filters.metadata_filters, column)
        if clause != "1 = 1":
            terms.append(clause)

    def _resolved_uuids(
        self,
        graph_uuid: str,
        uuids: Sequence[str],
        group: Callable[[str, str], list[str]],
    ) -> list[str]:
        """Widen each node to its merge group before the filter is applied."""
        return [member for uuid in uuids for member in group(graph_uuid, uuid)]

    def _resolved_filter(
        self,
        terms: list[str],
        values: list[Any],
        uuids: list[str],
        expression: str,
        *,
        repeat: int = 1,
    ) -> None:
        """Add a resolved-UUID predicate, matching no rows when it is empty."""
        if not uuids:
            terms.append("0 = 1")
            return
        marks = self._marks(uuids)
        terms.append(expression.format(marks=marks))
        values.extend(uuids * repeat)

    def entities(
        self,
        graph_uuid: str,
        filters: SearchFilters | None,
        group: Callable[[str, str], list[str]],
    ) -> tuple[list[str], list[Any]]:
        """Build terms for the node list."""
        terms = ["graph_uuid = ?"]
        values: list[Any] = [graph_uuid]
        if filters is None:
            return terms, values
        if filters.node_labels:
            marks = self._marks(filters.node_labels)
            terms.append(
                "EXISTS (SELECT 1 FROM "
                f"{self._dialect.json_elements('entities.labels')} AS label "
                f"WHERE label.value IN ({marks}))"
            )
            values.extend(filters.node_labels)
        if filters.exclude_node_labels:
            marks = self._marks(filters.exclude_node_labels)
            terms.append(
                "NOT EXISTS (SELECT 1 FROM "
                f"{self._dialect.json_elements('entities.labels')} AS label "
                f"WHERE label.value IN ({marks}))"
            )
            values.extend(filters.exclude_node_labels)
        if filters.episode_uuids:
            marks = self._marks(filters.episode_uuids)
            terms.append(
                f"uuid IN (SELECT entity_uuid FROM mentions WHERE graph_uuid = ? "
                f"AND episode_uuid IN ({marks}))"
            )
            values.append(graph_uuid)
            values.extend(filters.episode_uuids)
        self._properties(terms, values, filters, "entities.attributes")
        if filters.metadata_filters is not None:
            inner_values: list[Any] = []
            clause = self._metadata_clause(
                inner_values, filters.metadata_filters, "meta_episode.metadata"
            )
            if clause != "1 = 1":
                terms.append(
                    "EXISTS (SELECT 1 FROM mentions AS meta_mention "
                    "JOIN episodes AS meta_episode "
                    "ON meta_episode.uuid = meta_mention.episode_uuid "
                    "AND meta_episode.graph_uuid = meta_mention.graph_uuid "
                    "WHERE meta_mention.graph_uuid = ? "
                    "AND meta_mention.entity_uuid = entities.uuid AND " + clause + ")"
                )
                values.append(graph_uuid)
                values.extend(inner_values)
        return terms, values

    def facts(
        self,
        graph_uuid: str,
        filters: SearchFilters | None,
        group: Callable[[str, str], list[str]],
    ) -> tuple[list[str], list[Any]]:
        """Build terms for the edge list."""
        terms = ["graph_uuid = ?"]
        values: list[Any] = [graph_uuid]
        if filters is None:
            return terms, values
        if filters.edge_types:
            terms.append(f"predicate IN ({self._marks(filters.edge_types)})")
            values.extend(filters.edge_types)
        if filters.exclude_edge_types:
            terms.append(
                f"predicate NOT IN ({self._marks(filters.exclude_edge_types)})"
            )
            values.extend(filters.exclude_edge_types)
        if filters.edge_uuids:
            terms.append(f"uuid IN ({self._marks(filters.edge_uuids)})")
            values.extend(filters.edge_uuids)
        if filters.connected_node_uuids:
            uuids = self._resolved_uuids(
                graph_uuid, filters.connected_node_uuids, group
            )
            self._resolved_filter(
                terms,
                values,
                uuids,
                "(subject_uuid IN ({marks}) OR object_uuid IN ({marks}))",
                repeat=2,
            )
        if filters.source_node_uuids:
            uuids = self._resolved_uuids(graph_uuid, filters.source_node_uuids, group)
            self._resolved_filter(terms, values, uuids, "subject_uuid IN ({marks})")
        if filters.target_node_uuids:
            uuids = self._resolved_uuids(graph_uuid, filters.target_node_uuids, group)
            self._resolved_filter(terms, values, uuids, "object_uuid IN ({marks})")
        if filters.episode_uuids:
            marks = self._marks(filters.episode_uuids)
            terms.append(
                "EXISTS (SELECT 1 FROM "
                f"{self._dialect.json_elements('facts.claim_uuids')} AS item "
                "WHERE item.value IN (SELECT uuid FROM claims WHERE graph_uuid = ? "
                f"AND episode_uuid IN ({marks})))"
            )
            values.append(graph_uuid)
            values.extend(filters.episode_uuids)
        self._properties(terms, values, filters, "facts.attributes")
        self._dates(terms, values, filters)
        if filters.metadata_filters is not None:
            inner_values: list[Any] = []
            clause = self._metadata_clause(
                inner_values, filters.metadata_filters, "meta_episode.metadata"
            )
            if clause != "1 = 1":
                terms.append(
                    "EXISTS (SELECT 1 FROM "
                    f"{self._dialect.json_elements('facts.claim_uuids')} "
                    "AS meta_claim_ref JOIN claims AS meta_claim "
                    "ON meta_claim.uuid = meta_claim_ref.value "
                    "JOIN episodes AS meta_episode "
                    "ON meta_episode.uuid = meta_claim.episode_uuid "
                    "AND meta_episode.graph_uuid = meta_claim.graph_uuid "
                    "WHERE meta_claim.graph_uuid = ? AND " + clause + ")"
                )
                values.append(graph_uuid)
                values.extend(inner_values)
        return terms, values

    def episodes(
        self,
        graph_uuid: str,
        filters: SearchFilters | None,
        group: Callable[[str, str], list[str]],
    ) -> tuple[list[str], list[Any]]:
        """Build terms for the episode list."""
        terms = ["graph_uuid = ?"]
        values: list[Any] = [graph_uuid]
        if filters is None:
            return terms, values
        if filters.mentioned_node_uuids:
            uuids = self._resolved_uuids(
                graph_uuid, filters.mentioned_node_uuids, group
            )
            if uuids:
                values.append(graph_uuid)
            self._resolved_filter(
                terms,
                values,
                uuids,
                "uuid IN (SELECT episode_uuid FROM mentions WHERE graph_uuid = ? "
                "AND entity_uuid IN ({marks}))",
            )
        self._metadata(terms, values, filters, "episodes.metadata")
        return terms, values
