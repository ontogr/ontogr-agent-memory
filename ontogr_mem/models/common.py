"""Shared identifiers and request values for memory records."""

import re
from dataclasses import dataclass
from typing import Generic, TypeVar
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, Field

from ontogr_mem.errors import InvalidIdentifierError


T = TypeVar("T")
Scalar = str | int | float | bool
Metadata = dict[str, Scalar | list[Scalar]]
METADATA_KEY_PATTERN = re.compile(r"^[A-Za-z0-9_]{1,64}$")
TENANT_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class Page(BaseModel, Generic[T]):
    """One page of records and the cursor for fetching the next page.

    Attributes:
        items: Records in requested order.
        next_cursor: Cursor for the next page, if more records remain.
        total_size: Total count when the operation supplies one.
    """

    items: list[T]
    next_cursor: str | None = None
    total_size: int | None = None


class SearchPage(Page[T]):
    """One page of ranked search results and the search parts that failed.

    Attributes:
        degraded: Names of the parts that failed and were skipped, such as
            ``vector`` or ``reranker``. Empty when every part succeeded.
    """

    degraded: list[str] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class GraphKey:
    """Identify a graph within its tenant.

    Attributes:
        tenant: Tenant that owns the graph.
        graph_uuid: Canonical graph identifier.
    """

    tenant: str
    graph_uuid: str

    @property
    def graph_name(self) -> str:
        """Return the isolated graph name used by the projection."""
        return f"{self.tenant}__{self.graph_uuid}"


class UUIDFactory:
    """Create the stable identifiers that make retried writes converge."""

    @staticmethod
    def deterministic(*parts: str) -> str:
        """Return the same UUID for the same ordered parts."""
        return str(uuid5(NAMESPACE_URL, ":".join(("ontogr-mem", *parts))))


class NameNormalizer:
    """Normalize entity names for display and exact matching."""

    @staticmethod
    def collapse(text: str) -> str:
        """Trim text and collapse runs of whitespace to single spaces."""
        return " ".join(text.split())

    @staticmethod
    def key(name: str) -> str:
        """Return the case-insensitive key that identifies one entity name."""
        return " ".join(name.casefold().split())


class IdentifierValidator:
    """Validate identifiers supplied to the public API."""

    @staticmethod
    def parse_uuid(value: str, param: str) -> str:
        """Return a canonical UUID or raise InvalidIdentifierError for the parameter."""
        try:
            return str(UUID(value))
        except (ValueError, AttributeError, TypeError) as error:
            raise InvalidIdentifierError("Expected a UUID.", param) from error


class MetadataValidator:
    """Validate the shared metadata shape of memory records."""

    @staticmethod
    def validate(value: Metadata | None) -> Metadata | None:
        """Validate metadata keys and reject empty arrays."""
        if value is not None and any(
            not METADATA_KEY_PATTERN.fullmatch(key)
            or (isinstance(item, list) and not item)
            for key, item in value.items()
        ):
            raise ValueError("Metadata requires valid keys and non-empty arrays.")
        return value
