"""Filter and result models for search and traversal reads."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, Literal, Mapping

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from ontogr_mem.errors import InvalidRequestError, UnsupportedFilterError
from ontogr_mem.models.common import Page
from ontogr_mem.models.edges import Edge
from ontogr_mem.models.nodes import Node


PROPERTY_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_]{1,64}$")
MAX_UUIDS = 256
MAX_SEARCH_RESULTS = 50
MAX_IN_VALUES = 100

PropertyOperator = Literal[
    "eq", "ne", "gt", "lt", "gte", "lte", "in", "is_null", "is_not_null"
]
DateOperator = Literal["eq", "ne", "gt", "lt", "gte", "lte", "is_null", "is_not_null"]
DateField = Literal["created_at", "valid_at", "invalid_at", "expired_at"]
MetadataOperator = Literal[
    "eq", "ne", "gt", "lt", "gte", "lte", "in", "contains", "is_null", "is_not_null"
]
FilterValue = str | int | float | bool | list[str] | None


class SearchFilterValidator:
    """Parse filter arguments and check them before a query runs."""

    @staticmethod
    def property_name(value: str) -> str:
        """Return a property name that is safe to use as a query identifier."""
        if not PROPERTY_NAME_PATTERN.fullmatch(value):
            raise ValueError(f"invalid property name: {value!r}")
        return value

    @staticmethod
    def in_values(value: list[str], limit: int) -> None:
        """Check the string items of an ``in`` filter value."""
        if not value or len(value) > limit:
            raise ValueError(f"in needs between 1 and {limit} values")
        for item in value:
            if not isinstance(item, str) or not item:
                raise ValueError("in values must be non-empty strings")
            if "," in item or item != item.strip():
                raise ValueError("in values must be comma-free and unpadded")

    @staticmethod
    def utc_text(value: datetime | str) -> str:
        """Convert an aware datetime, or an ISO string, to UTC text."""
        if isinstance(value, str):
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        elif isinstance(value, datetime):
            parsed = value
        else:
            raise ValueError("value must be a datetime or ISO 8601 text")
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("datetime must be timezone aware")
        return parsed.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")

    @staticmethod
    def normalize(
        value: SearchFilters | Mapping[str, Any] | None,
    ) -> SearchFilters | None:
        """Parse a filter argument and translate validation failures."""
        if value is None or isinstance(value, SearchFilters):
            return value
        try:
            return SearchFilters.model_validate(value)
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error

    @staticmethod
    def check_scope(filters: SearchFilters | None, allowed: frozenset[str]) -> None:
        """Reject any filter key the requested scope does not accept."""
        if filters is None:
            return
        for key in filters.model_dump(exclude_unset=True):
            if key not in allowed:
                raise UnsupportedFilterError(
                    f"Filter {key} is not supported in this scope.", key
                )

    @staticmethod
    def subset(
        filters: SearchFilters | None, allowed: frozenset[str]
    ) -> SearchFilters | None:
        """Return a filter with only the keys in ``allowed``."""
        if filters is None:
            return None
        values = {
            key: value
            for key, value in filters.model_dump(exclude_unset=True).items()
            if key in allowed
        }
        return SearchFilters.model_validate(values) if values else None


class PropertyFilter(BaseModel):
    """A predicate on an attribute stored on an edge or node.

    Attributes:
        property_name: Attribute name. It becomes an ``attr_<name>`` property in
            the projection, so it accepts letters, digits and underscores.
        operator: Comparison operator. ``in`` takes a list of strings, and the
            two null operators take no value.
        value: Value to compare against, or None for a null operator.
    """

    property_name: str
    operator: PropertyOperator
    value: FilterValue = None

    @field_validator("property_name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        """Validate the identifier used in a query."""
        return SearchFilterValidator.property_name(value)

    @model_validator(mode="after")
    def _validate_value(self) -> PropertyFilter:
        """Check that the value matches the operator."""
        if self.operator == "in":
            if not isinstance(self.value, list):
                raise ValueError("in needs a list of strings")
            SearchFilterValidator.in_values(self.value, MAX_IN_VALUES)
        elif self.operator in {"is_null", "is_not_null"}:
            if self.value is not None:
                raise ValueError(f"{self.operator} takes no value")
        elif self.value is None or isinstance(self.value, list):
            raise ValueError(f"{self.operator} needs a scalar value")
        return self


class DateFilter(BaseModel):
    """A predicate on one timestamp of an edge.

    Attributes:
        field: Timestamp column to test.
        operator: Comparison operator. No ``in`` operator is accepted.
        value: UTC ISO 8601 text. A datetime input is converted to UTC text.
            Null operators take no value.
    """

    field: DateField
    operator: DateOperator
    value: str | None = None

    @field_validator("value", mode="before")
    @classmethod
    def _normalize_value(cls, value: datetime | str | None) -> str | None:
        """Store every timestamp as comparable UTC text."""
        return None if value is None else SearchFilterValidator.utc_text(value)

    @model_validator(mode="after")
    def _validate_value(self) -> DateFilter:
        """Check that the value matches the operator."""
        if self.operator in {"is_null", "is_not_null"}:
            if self.value is not None:
                raise ValueError(f"{self.operator} takes no value")
        elif self.value is None:
            raise ValueError(f"{self.operator} needs a value")
        return self


class DateFilterGroup(BaseModel):
    """Predicates on timestamps that are combined with AND.

    Attributes:
        all_of: Predicates that must all match.
    """

    all_of: list[DateFilter]


class DateFilters(BaseModel):
    """Groups of timestamp predicates that are combined with OR.

    Attributes:
        any_of: Groups; at least one group must match.
    """

    any_of: list[DateFilterGroup]

    @field_validator("any_of")
    @classmethod
    def _require_group(cls, value: list[DateFilterGroup]) -> list[DateFilterGroup]:
        """Require at least one group, since an empty OR matches nothing."""
        if not value:
            raise ValueError("any_of needs at least one group")
        return value


class MetadataFilter(BaseModel):
    """A predicate on episode metadata.

    Values are strings because metadata is stored as text. Numeric ranges need
    zero padding to sort in the same order as numbers.

    Attributes:
        property_name: Metadata key, using the same characters as a property.
        operator: Comparison operator. ``contains`` is a case-sensitive
            substring test, and the null operators take no value.
        value: String to compare against, or None for a null operator.
    """

    property_name: str
    operator: MetadataOperator
    value: FilterValue = None

    @field_validator("property_name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        """Validate the identifier used in a query."""
        return SearchFilterValidator.property_name(value)

    @model_validator(mode="after")
    def _validate_value(self) -> MetadataFilter:
        """Check that the value matches the operator."""
        if self.operator == "in":
            if not isinstance(self.value, list):
                raise ValueError("in needs a list of strings")
            SearchFilterValidator.in_values(self.value, MAX_IN_VALUES)
        elif self.operator == "contains":
            if not isinstance(self.value, str) or not self.value:
                raise ValueError("contains needs a non-empty string")
        elif self.operator in {"is_null", "is_not_null"}:
            if self.value is not None:
                raise ValueError(f"{self.operator} takes no value")
        elif not isinstance(self.value, str):
            raise ValueError("metadata filter values must be strings")
        return self


class MetadataFilterGroup(BaseModel):
    """A tree of metadata predicates.

    Attributes:
        type: ``and`` requires every leaf and sub-group to match. ``or``
            requires at least one of them.
        filters: Leaf predicates at this level.
        groups: Nested sub-groups at this level.
    """

    type: Literal["and", "or"] = "and"
    filters: list[MetadataFilter] = Field(default_factory=list)
    groups: list[MetadataFilterGroup] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_limits(self) -> MetadataFilterGroup:
        """Bound leaves, nesting depth and sub-groups before a query runs."""
        leaves, depth = self._shape(1)
        if leaves > 10:
            raise ValueError("metadata filters allow at most ten leaves")
        if depth > 3:
            raise ValueError("metadata filters nest at most three levels")
        if any(len(group.groups) > 5 for group in self._groups()):
            raise ValueError("a metadata filter group allows at most five sub-groups")
        return self

    def _groups(self) -> list[MetadataFilterGroup]:
        """Return this group and every nested group."""
        return [self, *(group for item in self.groups for group in item._groups())]

    def _shape(self, depth: int) -> tuple[int, int]:
        """Return the leaf count and deepest level below this group."""
        leaves = len(self.filters)
        deepest = depth
        for group in self.groups:
            child_leaves, child_depth = group._shape(depth + 1)
            leaves += child_leaves
            deepest = max(deepest, child_depth)
        return leaves, deepest


class SearchFilters(BaseModel):
    """Zep filter fields accepted by search and list reads.

    A scope accepts only its own keys. The search layer checks the keys before
    it runs a query and raises ``UnsupportedFilterError`` for any other key.

    Attributes:
        edge_types: Edge names to include.
        exclude_edge_types: Edge names to exclude.
        edge_uuids: Edge UUIDs to include.
        connected_node_uuids: Edges with either endpoint in this list.
        source_node_uuids: Edges whose source is in this list.
        target_node_uuids: Edges whose target is in this list.
        episode_uuids: Artifacts supported by one of these episodes.
        property_filters: Predicates on stored attributes.
        date_filters: Timestamp predicates on edges.
        metadata_filters: Episode metadata predicates. Accepted by edge, node
            and episode search and lists, and rejected by traversal.
        node_labels: Node labels to include.
        exclude_node_labels: Node labels to exclude.
        mentioned_node_uuids: Episodes that mention one of these nodes.
    """

    model_config = ConfigDict(extra="allow")

    edge_types: list[str] | None = Field(default=None, max_length=MAX_UUIDS)
    exclude_edge_types: list[str] | None = Field(default=None, max_length=MAX_UUIDS)
    edge_uuids: list[str] | None = Field(default=None, max_length=MAX_UUIDS)
    connected_node_uuids: list[str] | None = Field(default=None, max_length=MAX_UUIDS)
    source_node_uuids: list[str] | None = Field(default=None, max_length=MAX_UUIDS)
    target_node_uuids: list[str] | None = Field(default=None, max_length=MAX_UUIDS)
    episode_uuids: list[str] | None = Field(default=None, max_length=MAX_UUIDS)
    property_filters: list[PropertyFilter] | None = None
    date_filters: DateFilters | None = None
    metadata_filters: MetadataFilterGroup | None = None
    node_labels: list[str] | None = None
    exclude_node_labels: list[str] | None = None
    mentioned_node_uuids: list[str] | None = Field(default=None, max_length=MAX_UUIDS)

    @field_validator("node_labels", "exclude_node_labels")
    @classmethod
    def _validate_labels(cls, value: list[str] | None) -> list[str] | None:
        """Validate labels that become query values."""
        if value is None:
            return None
        for label in value:
            SearchFilterValidator.property_name(label)
        return value


class Subgraph(BaseModel):
    """A bounded neighborhood read around seed nodes.

    Attributes:
        nodes: Nodes admitted by the traversal.
        edges: Edges with both endpoints admitted.
        truncated: Whether a node or edge budget stopped the traversal.
        truncation_reason: ``max_nodes`` or ``max_edges`` when truncated.
    """

    nodes: list[Node]
    edges: list[Edge]
    truncated: bool = False
    truncation_reason: Literal["max_nodes", "max_edges"] | None = None

    @model_validator(mode="after")
    def _validate_truncation(self) -> Subgraph:
        """Keep the reason and the flag consistent."""
        if self.truncated != (self.truncation_reason is not None):
            raise ValueError("truncated and truncation_reason must agree")
        return self


class NeighborEntry(BaseModel):
    """One neighbor of an anchor node and the edges that connect them.

    Attributes:
        node: The neighbor node.
        edges: Edges between the anchor and the neighbor that pass the filters.
    """

    node: Node
    edges: list[Edge]


class EntityDetail(BaseModel):
    """One entity and the neighbors connected to it.

    Attributes:
        entity: The entity record.
        neighbors: One page of neighbors and the edges that connect them.
    """

    entity: Node
    neighbors: Page[NeighborEntry]
