"""Public models for episodes and episode writes."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator
from typing_extensions import Self

from ontogr_mem.models.claims import Modality
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.models.records import EpisodeRecord
from ontogr_mem.models.tasks import Task


class ExtractedNode(BaseModel):
    """An entity that a host fact names as its subject or object.

    Attributes:
        name: Name as written in the source text.
        type: Short lowercase entity type.
        attributes: Identity values of the entity, at most ten keys. String
            values must occur in the source text.
    """

    name: str = Field(max_length=4096)
    type: str = Field(max_length=4096)  # noqa: A003
    attributes: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @field_validator("attributes")
    @classmethod
    def _attributes(
        cls, value: dict[str, str | int | float | bool]
    ) -> dict[str, str | int | float | bool]:
        """Reject more than ten identity attributes."""
        if len(value) > 10:
            raise ValueError("attributes holds at most ten keys")
        for key, item in value.items():
            if len(key) > 4096 or (isinstance(item, str) and len(item) > 4096):
                raise ValueError("attribute names and string values hold 4096 chars")
        return value


class SourcedFact(BaseModel):
    """A fact that the host found in the source text of an episode.

    Attributes:
        subject: Entity the fact is about.
        predicate: Upper snake case relation name, such as ``WORKS_AT``.
        object: Entity the fact points to.
        fact: One sentence stating the fact.
        quote: A span of the source text that supports the fact.
        valid_at: Start of the stated interval, with a time zone, or None.
        invalid_at: End of the stated interval, with a time zone, or None.
        modality: How the source text states the fact.
    """

    subject: ExtractedNode
    predicate: str = Field(max_length=4096)
    object: ExtractedNode  # noqa: A003
    fact: str = Field(max_length=4096)
    quote: str = Field(max_length=4096)
    valid_at: datetime | None = None
    invalid_at: datetime | None = None
    modality: Modality = Modality.ASSERTED

    @field_validator("valid_at", "invalid_at")
    @classmethod
    def _timezone(cls, value: datetime | None) -> datetime | None:
        """Require an explicit time zone on a stated time."""
        if value is not None and value.tzinfo is None:
            raise ValueError("fact times must be timezone-aware")
        return value


class Episode(BaseModel):
    """A recorded piece of source content.

    Attributes:
        uuid: Identifier of the episode.
        graph_uuid: Graph that holds the episode.
        content: Source text or serialized data.
        source: Kind of source that produced the content.
        speaker: Speaker of a message episode.
        source_description: Description of the source.
        document_id: Caller identifier of the source document.
        reference_time: Time the content refers to.
        created_at: When the episode was recorded.
        processed: Whether extraction has finished.
        metadata: Caller metadata, at most ten scalar keys.
        source_id: Identifier of the source within its class.
        source_class: Authority class of the source.
        score: Search score, when the episode came from a search.
        relevance: Ranking relevance from the caller.
        selection_rank: Order in a context block.
    """

    uuid: str
    graph_uuid: str
    content: str
    source: Literal["text", "json", "message", "fact_triple"]
    speaker: str | None = None
    source_description: str | None = None
    document_id: str | None = None
    reference_time: datetime | None = None
    created_at: datetime
    processed: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_id: str | None = None
    source_class: SourceClass | None = None
    score: float | None = None
    relevance: float | None = None
    selection_rank: int | None = None

    @classmethod
    def from_record(
        cls,
        record: EpisodeRecord,
        *,
        score: float | None = None,
        relevance: float | None = None,
        selection_rank: int | None = None,
    ) -> Self:
        """Build the public episode of a memory store row.

        Args:
            record: Episode row.
            score: Search score, when the episode came from a search.
            relevance: Ranking relevance supplied by the caller.
            selection_rank: Position in a context block.

        Returns:
            The episode with its stored source and processing state.
        """
        return cls.model_validate(
            {
                "uuid": record.uuid,
                "graph_uuid": record.graph_uuid,
                "content": record.content,
                "source": record.source,
                "speaker": record.speaker,
                "source_description": record.source_description,
                "document_id": record.document_id,
                "reference_time": record.reference_time,
                "created_at": record.created_at,
                "processed": record.processed,
                "metadata": dict(record.metadata),
                "source_id": record.source_id,
                "source_class": record.source_class,
                "score": score,
                "relevance": relevance,
                "selection_rank": selection_rank,
            }
        )


class AddEpisodeResult(BaseModel):
    """The episode created by a write and the task that processes it.

    Attributes:
        episode: The new episode.
        task: Task that runs extraction and projection.
    """

    episode: Episode
    task: Task
