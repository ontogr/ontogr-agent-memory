"""Tool-output connector."""

from dataclasses import dataclass, field
from datetime import datetime

from ontogr_mem.ingestion.connectors.base import EpisodeSubmission, Scalar


@dataclass(frozen=True, slots=True)
class ToolOutputInput:
    """The result of one tool call."""

    call_id: str
    tool_name: str
    output: str
    run_at: datetime
    args: dict[str, Scalar] = field(default_factory=dict)


class ToolOutputConnector:
    """Maps a tool call result to a text episode.

    The tool name goes in `source_description` and the call id in `source_id`.
    Arguments go in metadata, not in the content, so each argument must be a
    scalar.
    """

    def build(self, item: ToolOutputInput) -> EpisodeSubmission:
        """Return the arguments for one tool output episode."""
        return {
            "data": item.output,
            "type": "text",
            "reference_time": item.run_at,
            "source_id": f"tool:{item.call_id}",
            "source_description": f"tool {item.tool_name}",
            "metadata": dict(item.args),
            "idempotency_key": f"tool:{item.call_id}",
        }
