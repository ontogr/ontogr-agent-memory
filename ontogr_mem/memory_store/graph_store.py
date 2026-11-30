"""Port for reading and writing graphs, leases and settings."""

from typing import Any, Literal, Protocol

from ontogr_mem.models.common import GraphKey, Page
from ontogr_mem.models.graphs import Graph
from ontogr_mem.models.records import GraphEmbedding


class GraphStore(Protocol):
    """Read and change graphs and their local settings in one transaction."""

    def insert_graph(self, tenant: str, graph: Graph) -> Graph:
        """Insert a graph in the tenant."""

    def all_graph_keys(self) -> list[GraphKey]:
        """List graph identifiers across tenants for the worker service."""

    def get_graph(self, tenant: str, uuid: str) -> Graph | None:
        """Read a graph by UUID."""

    def find_graph_by_graph_id(self, tenant: str, graph_id: str) -> Graph | None:
        """Read a graph by developer identifier."""

    def graph_is_deleting(self, tenant: str, uuid: str) -> bool:
        """Report whether a graph is deleting or no longer present."""

    def list_graphs(
        self,
        tenant: str,
        *,
        search: str | None,
        order_by: str,
        order: Literal["asc", "desc"],
        page_size: int,
        cursor: str | None,
    ) -> Page[Graph]:
        """List matching graphs in the requested order."""

    def update_graph(self, tenant: str, graph: Graph) -> Graph:
        """Save editable graph details."""

    def acquire_writer(self, graph_uuid: str, owner: str, ttl: float) -> int | None:
        """Take a graph's writer lease and return its fencing token."""

    def release_writer(self, graph_uuid: str, owner: str, fence: int) -> None:
        """Release a writer lease if its fencing token still matches."""

    def renew_writer(
        self, graph_uuid: str, owner: str, *, fence: int, ttl: float
    ) -> bool:
        """Extend a live writer lease with its current fencing token."""

    def writer_is_current(self, graph_uuid: str, owner: str, fence: int) -> bool:
        """Report whether the unexpired writer lease still matches its token."""

    def graph_version(self, graph_uuid: str) -> int:
        """Return the graph's memory store version."""

    def bump_graph_version(self, graph_uuid: str) -> int:
        """Advance the graph version and return it."""

    def get_graph_embedding(
        self, tenant: str, graph_uuid: str
    ) -> GraphEmbedding | None:
        """Read the graph's selected embedding configuration."""

    def set_graph_embedding(
        self,
        tenant: str,
        graph_uuid: str,
        embedding: GraphEmbedding,
    ) -> GraphEmbedding:
        """Return the embedding configuration chosen by the first writer."""

    def get_setting(
        self, tenant: str, graph_uuid: str, kind: str
    ) -> dict[str, Any] | None:
        """Read a setting for the tenant or one graph."""

    def put_setting(
        self, tenant: str, graph_uuid: str, kind: str, payload: dict[str, Any]
    ) -> None:
        """Replace a setting for the tenant or one graph."""

    def delete_setting(self, tenant: str, graph_uuid: str, kind: str) -> None:
        """Remove a local setting so the default may take effect."""
