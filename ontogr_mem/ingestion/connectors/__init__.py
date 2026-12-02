"""Connectors: pure mappings from typed input to memory write arguments."""

from ontogr_mem.ingestion.connectors.base import (
    Connector,
    DocumentSubmission,
    EpisodeSubmission,
)
from ontogr_mem.ingestion.connectors.chat import ChatConnector, ChatMessage
from ontogr_mem.ingestion.connectors.document import (
    DocumentConnector,
    DocumentInput,
    doc_id,
)
from ontogr_mem.ingestion.connectors.event import EventConnector, EventInput
from ontogr_mem.ingestion.connectors.record import (
    RecordConnector,
    RecordFactMapping,
    RecordInput,
)
from ontogr_mem.ingestion.connectors.tool_output import (
    ToolOutputConnector,
    ToolOutputInput,
)


__all__ = [
    "ChatConnector",
    "ChatMessage",
    "Connector",
    "DocumentConnector",
    "DocumentInput",
    "DocumentSubmission",
    "EpisodeSubmission",
    "EventConnector",
    "EventInput",
    "RecordConnector",
    "RecordFactMapping",
    "RecordInput",
    "ToolOutputConnector",
    "ToolOutputInput",
    "doc_id",
]
