"""Public user records and validated request models for the user namespace."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ontogr_mem.models._validation import FieldValidator, MetadataValue


_MAX_IDENTIFIER_LENGTH = 500

MetadataMap: TypeAlias = dict[str, MetadataValue] | None
SortOrder: TypeAlias = Literal["asc", "desc"]
UserOrderBy: TypeAlias = Literal["created_at", "user_id", "email"]


class User(BaseModel):
    """A person whose memory lives in one dedicated graph.

    Attributes:
        uuid: Server-generated identifier used to address the user.
        user_id: Optional external identifier supplied by the caller.
        email: Email address as supplied by the caller.
        first_name: Given name of the person.
        last_name: Family name of the person.
        metadata: Caller-defined scalar values attached to the user.
        time_zone: IANA time zone name used when rendering dates.
        disable_default_ontology: Whether the user graph skips default types.
        graph_uuid: Identifier of the user graph created with the user.
        created_at: Time the user was created, in UTC.
    """

    uuid: str
    user_id: str | None = None
    email: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    metadata: dict[str, MetadataValue] | None = None
    time_zone: str | None = None
    disable_default_ontology: bool = False
    graph_uuid: str
    created_at: datetime


class UserCreate(BaseModel):
    """Validated arguments accepted by ``user.create``.

    Attributes:
        user_id: External identifier, unique per tenant and immutable.
        email: Plain email address.
        first_name: Given name of the person.
        last_name: Family name of the person.
        metadata: Caller-defined scalar values.
        time_zone: IANA time zone name.
        disable_default_ontology: Whether to skip the default graph types.
    """

    model_config = ConfigDict(extra="forbid")

    user_id: str | None = Field(
        default=None, min_length=1, max_length=_MAX_IDENTIFIER_LENGTH
    )
    email: str | None = Field(default=None, max_length=_MAX_IDENTIFIER_LENGTH)
    first_name: str | None = Field(default=None, max_length=_MAX_IDENTIFIER_LENGTH)
    last_name: str | None = Field(default=None, max_length=_MAX_IDENTIFIER_LENGTH)
    metadata: dict[str, MetadataValue] | None = None
    time_zone: str | None = None
    disable_default_ontology: bool = False

    @field_validator("email")
    @classmethod
    def _email(cls, value: str | None) -> str | None:
        return FieldValidator.clean_email(value)

    @field_validator("metadata")
    @classmethod
    def _metadata(cls, value: MetadataMap) -> MetadataMap:
        return FieldValidator.check_metadata(value)

    @field_validator("time_zone")
    @classmethod
    def _time_zone(cls, value: str | None) -> str | None:
        return FieldValidator.check_time_zone(value)


class UserUpdate(BaseModel):
    """Validated arguments accepted by ``user.update``.

    Attributes:
        email: Replacement email address.
        first_name: Replacement given name.
        last_name: Replacement family name.
        metadata: Replacement metadata map.
        time_zone: Replacement IANA time zone name.
        disable_default_ontology: Replacement default-ontology flag.
    """

    model_config = ConfigDict(extra="forbid")

    email: str | None = Field(default=None, max_length=_MAX_IDENTIFIER_LENGTH)
    first_name: str | None = Field(default=None, max_length=_MAX_IDENTIFIER_LENGTH)
    last_name: str | None = Field(default=None, max_length=_MAX_IDENTIFIER_LENGTH)
    metadata: dict[str, MetadataValue] | None = None
    time_zone: str | None = None
    disable_default_ontology: bool | None = None

    @field_validator("email")
    @classmethod
    def _email(cls, value: str | None) -> str | None:
        return FieldValidator.clean_email(value)

    @field_validator("metadata")
    @classmethod
    def _metadata(cls, value: MetadataMap) -> MetadataMap:
        return FieldValidator.check_metadata(value)

    @field_validator("time_zone")
    @classmethod
    def _time_zone(cls, value: str | None) -> str | None:
        return FieldValidator.check_time_zone(value)


class UserLookup(BaseModel):
    """Validated arguments accepted by ``user.lookup``.

    Attributes:
        user_id: External identifier to resolve to a user.
    """

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, max_length=_MAX_IDENTIFIER_LENGTH)


class EmailLookup(BaseModel):
    """Validated arguments accepted by ``user.get_by_email``.

    Attributes:
        email: Plain email address to resolve to a user.
    """

    model_config = ConfigDict(extra="forbid")

    email: str = Field(max_length=_MAX_IDENTIFIER_LENGTH)

    @field_validator("email")
    @classmethod
    def _email(cls, value: str) -> str:
        cleaned = FieldValidator.clean_email(value)
        if cleaned is None:
            raise ValueError("must be a valid email address")
        return cleaned


class UserList(BaseModel):
    """Validated arguments accepted by ``user.list``.

    Attributes:
        search: Case-insensitive substring over user fields.
        order_by: Sort field.
        order: Sort direction.
        page_size: Maximum number of users in one page.
        cursor: Opaque cursor from an earlier page.
    """

    model_config = ConfigDict(extra="forbid")

    search: str | None = None
    order_by: UserOrderBy = "created_at"
    order: SortOrder = "desc"
    page_size: int = Field(default=50, ge=1, le=200)
    cursor: str | None = None
