"""Port for the graph projection used by writes and later search."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol


if TYPE_CHECKING:
    from ontogr_mem.models.common import GraphKey
    from ontogr_mem.projection.ops import ProjectionOp


class Projection(Protocol):
    """A rebuildable graph view of the memory store for one memory graph.

    Implementations apply ordered operations from the outbox. Applying the same
    batch more than once leaves the graph in the same state.
    """

    async def ensure_graph(self, key: GraphKey, dimensions: int) -> None:
        """Create the graph and its indexes when they do not exist.

        Args:
            key: Tenant and graph identifiers.
            dimensions: Width of the vectors stored in this graph.

        Raises:
            ConfigurationError: The graph already holds vectors with a different
                model or width.
        """
        ...

    async def apply(
        self,
        key: GraphKey,
        ops: list[ProjectionOp],
        vectors: dict[str, list[float]],
    ) -> None:
        """Apply ordered projection operations to one graph.

        Args:
            key: Tenant and graph identifiers.
            ops: Operations in outbox sequence order.
            vectors: Embeddings indexed by text hash, used for vector properties.
        """
        ...

    async def drop_graph(self, key: GraphKey) -> None:
        """Delete the graph and all of its indexes.

        Args:
            key: Tenant and graph identifiers.
        """
        ...
