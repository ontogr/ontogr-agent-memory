"""Episode builders for integration tests."""

from datetime import UTC, datetime
from typing import Any

from ontogr_mem.models.episodes import Episode


T0 = datetime(2026, 10, 8, 12, 0, tzinfo=UTC)


def make_episode(
    episode_id: str,
    *,
    content: str = "hello",
    metadata: dict[str, Any] | None = None,
) -> Episode:
    """Build a message episode recorded at `T0`."""
    return Episode(
        uuid=episode_id,
        graph_uuid="g1",
        content=content,
        source="message",
        created_at=T0,
        metadata=metadata if metadata is not None else {"session_id": "s1"},
    )
