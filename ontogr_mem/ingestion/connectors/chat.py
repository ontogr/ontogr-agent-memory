"""Chat connector: one message, one episode."""

from dataclasses import dataclass
from datetime import datetime

from ontogr_mem.ingestion.connectors.base import EpisodeSubmission


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """One chat message."""

    message_id: str
    session_id: str
    author_id: str
    text: str
    sent_at: datetime
    author_name: str = ""


class ChatConnector:
    """Maps a chat message to a message episode.

    The session goes in `source_description` and metadata, never into the
    content. The speaker is the author's name, or the author id when no name is
    set. The speaker is never written as a "Speaker: text" prefix.
    """

    def build(self, item: ChatMessage) -> EpisodeSubmission:
        """Return the arguments for one message episode."""
        return {
            "data": item.text,
            "type": "message",
            "speaker": item.author_name or item.author_id,
            "reference_time": item.sent_at,
            "source_id": f"chat:{item.message_id}",
            "source_description": f"session {item.session_id}",
            "metadata": {"session_id": item.session_id},
            "idempotency_key": f"chat:{item.message_id}",
        }
