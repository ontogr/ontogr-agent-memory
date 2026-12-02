"""Episode builders for integration tests."""

from datetime import UTC, datetime, timedelta
from typing import Any

from ontogr_mem.data_models import (
    Actor,
    Episode,
    Kind,
    Role,
    Source,
)


T0 = datetime(2026, 10, 8, 12, 0, tzinfo=UTC)


def make_episode(
    episode_id: str,
    *,
    minutes: int = 0,
    ref: str | None = None,
    actor: str = "u1",
    content: Any = "hello",
    ingested_minutes: int = 0,
    metadata: dict[str, Any] | None = None,
) -> Episode:
    """Build an episode that occurred `minutes` after `T0`."""
    return Episode(
        id=episode_id,
        kind=Kind.MESSAGE if isinstance(content, str) else Kind.EVENT,
        occurred_at=T0 + timedelta(minutes=minutes, microseconds=7),
        ingested_at=T0 + timedelta(minutes=ingested_minutes, microseconds=3),
        source=Source("chat", ref or f"ref-{episode_id}", "chat", "session s1"),
        actor=Actor(actor, Role.USER, "Ana"),
        content=content,
        content_hash=f"hash-{episode_id}",
        metadata=metadata if metadata is not None else {"session_id": "s1"},
    )
