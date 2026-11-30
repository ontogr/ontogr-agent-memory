"""Public models for document ingestion."""

from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from ontogr_mem.models.tasks import Task


class DocumentProfile(BaseModel):
    """Description of a document used to interpret its contents.

    Attributes:
        title: Human-readable document title.
        doc_type: Document kind, such as a report or a meeting transcript.
        document_date: Date that anchors relative dates in the text.
        participants: People or organizations named as participants.
        summary: Short account of the document's contents.
        scope: Whether the document lists all current facts or only changes.
        voice: Meaning of first-person plural references such as "we".
        defined_terms: Short names and the meanings assigned by the document.
        skip_sections: Headings of sections that carry no facts.
        hint_down: Self-description that can lower the document's claim rank.
    """

    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    doc_type: str | None = None
    document_date: date | None = None
    participants: list[str] = Field(default_factory=list)
    summary: str | None = None
    scope: str | None = None
    voice: str | None = None
    defined_terms: dict[str, str] = Field(default_factory=dict)
    skip_sections: list[str] = Field(default_factory=list)
    hint_down: str | None = None


class AddDocumentResult(BaseModel):
    """The document row created by a write and the task that processes it.

    Attributes:
        document_uuid: Identifier of the stored document row.
        version: Version assigned to this document identifier.
        task: Task that profiles, chunks and commits the document.
    """

    document_uuid: str
    version: int
    task: Task
