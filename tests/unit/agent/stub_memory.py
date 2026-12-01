"""In-memory stand-in for the AsyncMemory calls that the memory capability makes."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

from ontogr_mem.client import AsyncMemory
from ontogr_mem.models.context import ContextResults, GraphContext
from ontogr_mem.models.edges import Edge


ContextSource = str | Callable[[str], str]


@dataclass(frozen=True)
class StoredEpisode:
    """One Episode that the capability asked the client to store."""

    content: str
    source: str
    speaker: str | None
    reference_time: datetime | None
    metadata: dict[str, Any] | None


@dataclass(frozen=True)
class Invalidation:
    """One fact that the capability asked the client to invalidate."""

    fact_id: str
    reason: str | None


class _Episodes:
    """Episode writes that record the stored content or raise the configured error."""

    def __init__(self, stub: "StubMemory") -> None:
        """Bind the writes to the stub that stores them."""
        self._stub = stub

    async def add(
        self,
        graph_uuid: str,
        *,
        data: str,
        type: str = "text",  # noqa: A002
        speaker: str | None = None,
        reference_time: datetime | None = None,
        source_description: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Store the episode, or raise when the stub refuses writes."""
        self._stub.write_attempts += 1
        refused_attempt = self._stub.write_error_on
        if self._stub.write_error is not None and refused_attempt in (
            None,
            self._stub.write_attempts,
        ):
            raise self._stub.write_error
        self._stub.episodes.append(
            StoredEpisode(
                content=data,
                source=type,
                speaker=speaker,
                reference_time=reference_time,
                metadata=metadata,
            )
        )


class _Edges:
    """Fact invalidations that record the fact id or raise the configured error."""

    def __init__(self, stub: "StubMemory") -> None:
        """Bind the invalidations to the stub that stores them."""
        self._stub = stub

    async def invalidate(
        self,
        graph_uuid: str,
        edge_uuid: str,
        *,
        invalid_at: datetime | None = None,
        reason: str | None = None,
        idempotency_key: str | None = None,
    ) -> None:
        """Record the invalidation, or raise when the stub rejects it."""
        if self._stub.invalidate_error is not None:
            raise self._stub.invalidate_error
        self._stub.invalidations.append(Invalidation(edge_uuid, reason))


class _Graph:
    """Graph namespace that answers context requests from the stub."""

    def __init__(self, stub: "StubMemory") -> None:
        """Expose the episode and edge namespaces backed by the stub."""
        self._stub = stub
        self.episode = _Episodes(stub)
        self.edge = _Edges(stub)

    async def get_context(
        self,
        graph_uuid: str,
        *,
        query: str,
        max_characters: int = 2500,
        include_results: bool = False,
    ) -> GraphContext:
        """Return the stub's rendered context and, on request, its facts."""
        self._stub.queries.append(query)
        edges = [
            Edge.model_construct(uuid=fact_id, fact=statement)
            for fact_id, statement in self._stub.facts
        ]
        return GraphContext(
            context=self._stub.rendered(query),
            truncated=False,
            results=ContextResults(edges=edges) if include_results else None,
        )


class StubMemory:
    """Records what the capability reads and writes, without a store or model.

    Attributes:
        facts: Pairs of fact id and statement that search results cite.
        queries: Query text of each context request, in order.
        episodes: Episodes stored by the capability, in order.
        invalidations: Facts invalidated by the capability, in order.
    """

    def __init__(
        self,
        *,
        context: ContextSource | None = None,
        facts: Sequence[tuple[str, str]] = (),
        write_error: Exception | None = None,
        write_error_on: int | None = None,
        invalidate_error: Exception | None = None,
    ) -> None:
        """Configure the rendered context, the cited facts and any refusals.

        Args:
            context: Text returned as the rendered context, or a function of the
                query. Defaults to one "[fact id] statement" line per fact.
            facts: Facts that search results cite.
            write_error: Error raised by Episode writes, if set.
            write_error_on: The 1-based write attempt that raises. Every write
                attempt raises when this is None.
            invalidate_error: Error raised by every invalidation, if set.
        """
        self._context = context
        self.facts = list(facts)
        self.write_error = write_error
        self.write_error_on = write_error_on
        self.write_attempts = 0
        self.invalidate_error = invalidate_error
        self.queries: list[str] = []
        self.episodes: list[StoredEpisode] = []
        self.invalidations: list[Invalidation] = []
        self.graph = _Graph(self)

    def rendered(self, query: str) -> str:
        """Return the context text for one query."""
        if self._context is None:
            return "\n".join(
                f"[{fact_id}] {statement}" for fact_id, statement in self.facts
            )
        if isinstance(self._context, str):
            return self._context
        return self._context(query)


def as_async_memory(stub: StubMemory) -> AsyncMemory:
    """View the stub as the client type that the capability accepts."""
    return cast(AsyncMemory, stub)
