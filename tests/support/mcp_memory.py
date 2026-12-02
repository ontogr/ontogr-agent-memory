"""A canned AsyncMemory for tests of the MCP tools.

``FakeMemory`` exposes the namespaces the tools call (``graph`` and ``task``). Each
operation returns a value that a test sets, raises the configured failure, and
records the keyword arguments of the calls it receives.
"""

from datetime import UTC, datetime
from typing import Any

from ontogr_mem.mcp_server.server import GraphScope
from ontogr_mem.models.common import Page
from ontogr_mem.models.context import GraphContext
from ontogr_mem.models.edges import Edge
from ontogr_mem.models.episodes import AddEpisodeResult, Episode
from ontogr_mem.models.ontology import Ontology
from ontogr_mem.models.tasks import Task


GRAPH_UUID = "11111111-1111-4111-8111-111111111111"
EPISODE_UUID = "33333333-3333-4333-8333-333333333333"
TASK_UUID = "22222222-2222-4222-8222-222222222222"
TASK_TIME = datetime(2026, 1, 1, tzinfo=UTC)


def task_record(status: str = "pending", **fields: Any) -> Task:
    """Build a task record with the given status and extra fields."""
    return Task(
        uuid=TASK_UUID,
        type="episode_extraction",
        status=status,
        created_at=TASK_TIME,
        updated_at=TASK_TIME,
        **fields,
    )


def write_record() -> AddEpisodeResult:
    """Build the episode and task that an episode write returns."""
    episode = Episode(
        uuid=EPISODE_UUID,
        graph_uuid=GRAPH_UUID,
        content="Ana works at Acme.",
        source="text",
        created_at=TASK_TIME,
    )
    return AddEpisodeResult(episode=episode, task=task_record())


class _Graph:
    """Answers the graph reads and writes that the MCP tools use."""

    def __init__(self, owner: "FakeMemory") -> None:
        self._owner = owner
        self.episode = _Episodes(owner)
        self.edge = _Edges(owner)

    async def get_context(self, graph_uuid: str, **kwargs: Any) -> GraphContext:
        """Record the read, then return the canned context or raise."""
        self._owner.raise_failure()
        return self._owner.context

    async def search_edges(self, graph_uuid: str, **kwargs: Any) -> Page[Edge]:
        """Record the search, then return the canned page or raise."""
        self._owner.edge_searches.append(kwargs)
        self._owner.raise_failure()
        return self._owner.edges

    async def get_ontology(self, graph_uuid: str) -> Ontology:
        """Return the canned ontology or raise the configured failure."""
        self._owner.raise_failure()
        return self._owner.ontology


class _Episodes:
    def __init__(self, owner: "FakeMemory") -> None:
        self._owner = owner

    async def add(self, graph_uuid: str, **kwargs: Any) -> AddEpisodeResult:
        """Record the write, then return the canned result or raise."""
        self._owner.writes.append(kwargs)
        self._owner.raise_failure()
        return self._owner.write_result

    async def list_stale(self, graph_uuid: str, **kwargs: Any) -> Page[Any]:
        """Return an empty page or raise the configured failure."""
        self._owner.raise_failure()
        return Page(items=[])


class _Edges:
    def __init__(self, owner: "FakeMemory") -> None:
        self._owner = owner

    async def invalidate(self, graph_uuid: str, edge_uuid: str, **kwargs: Any) -> Task:
        """Record the invalidation, then return the canned task or raise."""
        self._owner.invalidations.append((edge_uuid, kwargs))
        self._owner.raise_failure()
        return self._owner.task_result


class _Tasks:
    def __init__(self, owner: "FakeMemory") -> None:
        self._owner = owner

    async def get(self, uuid: str) -> Task:
        """Return the canned task or raise the configured failure."""
        self._owner.raise_failure()
        return self._owner.task_result


class FakeMemory:
    """An AsyncMemory stand-in whose results and failures the test sets.

    Attributes:
        context: Result of every context read.
        ontology: Result of every ontology read.
        task_result: Result of every task read and invalidation.
        write_result: Result of every episode write.
        failure: Exception raised by every operation, or None.
        writes: Keyword arguments of every episode write, in order.
        invalidations: Edge uuid and keyword arguments of every invalidation.
        graph: Graph namespace.
        task: Task namespace.
    """

    def __init__(self) -> None:
        """Create a memory whose operations succeed with empty results."""
        self.context = GraphContext(context="", truncated=False)
        self.ontology = Ontology(entity_types=[], edge_types=[])
        self.task_result = task_record()
        self.write_result = write_record()
        self.edges: Page[Edge] = Page(items=[])
        self.edge_searches: list[dict[str, Any]] = []
        self.failure: Exception | None = None
        self.writes: list[dict[str, Any]] = []
        self.invalidations: list[tuple[str, dict[str, Any]]] = []
        self.graph = _Graph(self)
        self.task = _Tasks(self)

    def raise_failure(self) -> None:
        """Raise the configured failure, if any."""
        if self.failure is not None:
            raise self.failure


def scope_for(memory: FakeMemory) -> GraphScope:
    """Return a graph scope over the fake memory for the test graph."""
    return GraphScope(memory=memory, graph_uuid=GRAPH_UUID)
