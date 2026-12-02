"""Event connector."""

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ontogr_mem.ingestion.connectors.base import EpisodeSubmission


@dataclass(frozen=True, slots=True)
class EventInput:
    """A provider event."""

    provider: str
    event_id: str
    event_time: datetime
    payload: dict[str, Any]


class EventConnector:
    """Maps a provider event to a json episode.

    `reference_time` is the event time, never the ingest time. The raw payload is
    the content, including any `type` field. Keys are sorted so one payload
    always produces the same content.
    """

    def build(self, item: EventInput) -> EpisodeSubmission:
        """Return the arguments for one event episode."""
        return {
            "data": json.dumps(item.payload, sort_keys=True),
            "type": "json",
            "reference_time": item.event_time,
            "source_id": f"{item.provider}:{item.event_id}",
            "idempotency_key": f"event:{item.provider}:{item.event_id}",
        }
