"""Connector contract: a typed input to the arguments of one memory write."""

from datetime import datetime
from typing import Literal, NotRequired, Protocol, TypedDict, TypeVar

from ontogr_mem.models.episodes import SourcedFact


T_contra = TypeVar("T_contra", contravariant=True)

Scalar = str | int | float | bool


class EpisodeSubmission(TypedDict):
    """Arguments of `graph.episode.add`, apart from the graph identifier."""

    data: str
    type: Literal["text", "json", "message"]
    idempotency_key: str
    speaker: NotRequired[str]
    reference_time: NotRequired[datetime]
    source_id: NotRequired[str]
    source_description: NotRequired[str]
    metadata: NotRequired[dict[str, Scalar]]
    facts: NotRequired[list[SourcedFact]]


class DocumentSubmission(TypedDict):
    """Arguments of `graph.document.add`, apart from the graph identifier."""

    data: str
    document_id: str
    idempotency_key: str
    title: NotRequired[str | None]
    reference_time: NotRequired[datetime]
    source_id: NotRequired[str]


class Connector(Protocol[T_contra]):
    """Maps one typed input to the arguments of one memory write.

    A connector sets the content, source, reference time and metadata. Its
    idempotency key comes from the source system and the item identifier, so a
    repeated item reuses the first write. It does no I/O.
    """

    def build(self, item: T_contra) -> EpisodeSubmission | DocumentSubmission:
        """Return the write arguments for `item`."""
        ...
