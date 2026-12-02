"""Public graph records and validated request models for the graph namespace."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ontogr_mem.models._validation import FieldValidator


_MAX_IDENTIFIER_LENGTH = 500

GraphType = Literal["user", "standard"]
GraphOrderBy = Literal["created_at", "graph_id", "name"]


class Graph(BaseModel):
    """Metadata for one graph, either a user graph or a standalone graph.

    Attributes:
        uuid: Server-generated identifier used to address the graph.
        graph_id: Optional external identifier on a standalone graph.
        type: Whether the graph belongs to a user or stands alone.
        name: Display name of a standalone graph.
        description: Routing text describing the graph.
        time_zone: IANA time zone name used when rendering dates.
        user_uuid: Owner of a user graph, otherwise None.
        created_at: Time the graph was created, in UTC.
        updated_at: Time the graph was last changed, in UTC.
    """

    uuid: str
    graph_id: str | None = None
    type: GraphType
    name: str | None = None
    description: str | None = None
    time_zone: str | None = None
    user_uuid: str | None = None
    created_at: datetime
    updated_at: datetime


class GraphCreate(BaseModel):
    """Validated arguments accepted by ``graph.create``.

    Attributes:
        graph_id: Optional external identifier, unique per tenant.
        name: Display name of the graph.
        description: Routing text describing the graph.
        time_zone: IANA time zone name.
    """

    model_config = ConfigDict(extra="forbid")

    graph_id: str | None = Field(
        default=None, min_length=1, max_length=_MAX_IDENTIFIER_LENGTH
    )
    name: str | None = Field(default=None, max_length=_MAX_IDENTIFIER_LENGTH)
    description: str | None = Field(default=None, max_length=_MAX_IDENTIFIER_LENGTH)
    time_zone: str | None = None

    @field_validator("time_zone")
    @classmethod
    def _time_zone(cls, value: str | None) -> str | None:
        return FieldValidator.check_time_zone(value)


class GraphUpdate(BaseModel):
    """Validated arguments accepted by ``graph.update``.

    Attributes:
        name: Replacement display name.
        description: Replacement routing text.
        time_zone: Replacement IANA time zone name.
    """

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, max_length=_MAX_IDENTIFIER_LENGTH)
    description: str | None = Field(default=None, max_length=_MAX_IDENTIFIER_LENGTH)
    time_zone: str | None = None

    @field_validator("time_zone")
    @classmethod
    def _time_zone(cls, value: str | None) -> str | None:
        return FieldValidator.check_time_zone(value)


class GraphLookup(BaseModel):
    """Validated arguments accepted by ``graph.lookup``.

    Attributes:
        graph_id: External identifier to resolve to a graph.
    """

    model_config = ConfigDict(extra="forbid")

    graph_id: str = Field(min_length=1, max_length=_MAX_IDENTIFIER_LENGTH)


class GraphList(BaseModel):
    """Validated arguments accepted by ``graph.list``.

    Attributes:
        search: Case-insensitive substring over graph fields.
        order_by: Sort field.
        order: Sort direction.
        page_size: Maximum number of graphs in one page.
        cursor: Opaque cursor from an earlier page.
    """

    model_config = ConfigDict(extra="forbid")

    search: str | None = None
    order_by: GraphOrderBy = "created_at"
    order: Literal["asc", "desc"] = "desc"
    page_size: int = Field(default=50, ge=1, le=200)
    cursor: str | None = None
