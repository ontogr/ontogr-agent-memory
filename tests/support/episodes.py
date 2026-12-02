"""Episode builders and a seeder that writes episode nodes for graph fixtures."""

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from ontogr_mem.data_models import (
    Actor,
    Episode,
    Kind,
    Role,
    Source,
)
from ontogr_mem.data_models.timestamps import to_micros
from ontogr_mem.graphstore import QuerySpec, ScopedRunner
from ontogr_mem.graphstore.cypher import TenantScope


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


class EpisodeSeeder:
    """Write episode nodes into a tenant graph for temporal and ontology fixtures.

    The episode node, its content and its source are written. The temporal engine
    retracts episodes through their source. Actor edges are not created, because
    these fixtures do not read actors.
    """

    def __init__(self, runner: ScopedRunner, *, tenant_keyed: bool) -> None:
        """Bind the seeder to a tenant-scoped runner."""
        self._runner = runner
        self._scope = TenantScope.from_mode(tenant_keyed)

    async def write_episodes(self, episodes: Sequence[Episode]) -> None:
        """Write episodes, creating or updating their nodes."""
        statement = "\n".join(
            [
                "UNWIND $batch AS item",
                f"MERGE (e:Episode {self._scope.pattern('id: item.id')})",
                "ON CREATE SET e.ingested_at = item.ingested_at",
                "SET e.kind = item.kind, e.occurred_at = item.occurred_at,",
                "    e.content = item.content, e.metadata = item.metadata",
                f"MERGE (s:Source {self._scope.pattern('id: item.source_id')})",
                "SET s.system = item.source_system, s.ref = item.source_ref,",
                "    s.connector = item.source_connector,",
                "    s.description = item.source_description",
                f"MERGE (e)-[source:FROM_SOURCE {self._scope.edge()}]->(s)",
                self._scope.stamp_assignment("source"),
            ]
        )
        batch = [_episode_params(episode) for episode in episodes]
        await self._runner.run(
            QuerySpec(
                statement,
                {"batch": batch},
                idempotent=True,
                tag="test_episode_write",
            )
        )

    async def record_content_hash(self, episode_id: str, content_hash: str) -> None:
        """Record the content hash of an episode node."""
        await self._runner.run(
            QuerySpec(
                f"MATCH (e:Episode {self._scope.pattern('id: $id')}) "
                "SET e.content_hash = $hash",
                {"id": episode_id, "hash": content_hash},
                idempotent=True,
                tag="test_episode_hash_record",
            )
        )


def _episode_params(episode: Episode) -> dict[str, Any]:
    """Return the statement parameters that store `episode`."""
    return {
        "id": episode.id,
        "kind": episode.kind.value,
        "occurred_at": to_micros(episode.occurred_at),
        "ingested_at": to_micros(episode.ingested_at),
        "content": episode.text,
        "metadata": json.dumps(episode.metadata, sort_keys=True),
        "source_id": episode.source.id,
        "source_system": episode.source.system,
        "source_ref": episode.source.ref,
        "source_connector": episode.source.connector,
        "source_description": episode.source.description,
    }
