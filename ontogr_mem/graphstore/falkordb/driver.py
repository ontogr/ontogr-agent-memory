"""Connection and graph handle for the FalkorDB projection adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from falkordb.asyncio import FalkorDB


if TYPE_CHECKING:
    from falkordb.asyncio.graph import AsyncGraph

    from ontogr_mem.models.common import GraphKey


def sanitize_parameters(value: Any) -> Any:
    """Remove NUL bytes that FalkorDB rejects in query parameters.

    Args:
        value: A parameter value, possibly nested in lists or dictionaries.

    Returns:
        The value with NUL bytes removed from its strings.
    """
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, dict):
        return {key: sanitize_parameters(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_parameters(item) for item in value]
    return value


class FalkorDriver:
    """Holds one FalkorDB client and resolves graph keys to graph handles."""

    def __init__(self, client: FalkorDB) -> None:
        """Wrap a connected FalkorDB client.

        Args:
            client: Async FalkorDB client shared by all graphs of the client.
        """
        self._client = client

    @classmethod
    def from_url(cls, url: str) -> FalkorDriver:
        """Connect to FalkorDB from a Redis style URL.

        Args:
            url: Connection URL, for example ``redis://localhost:16379``.

        Returns:
            A driver with an open client.
        """
        return cls(FalkorDB.from_url(url))

    @staticmethod
    def graph_name(key: GraphKey) -> str:
        """Return the FalkorDB graph name for a memory graph.

        Args:
            key: Tenant and graph identifiers.

        Returns:
            The name composed of the tenant and graph identifier.
        """
        return f"{key.tenant}__{key.graph_uuid}"

    def graph(self, key: GraphKey) -> AsyncGraph:
        """Select the graph handle for one memory graph.

        Args:
            key: Tenant and graph identifiers.

        Returns:
            The FalkorDB graph handle. Creating the handle does not create the graph.
        """
        return self._client.select_graph(self.graph_name(key))

    async def query(
        self, key: GraphKey, cypher: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Run a query and return its rows as dictionaries.

        Args:
            key: Tenant and graph identifiers.
            cypher: Cypher statement with named parameters.
            params: Values bound to the named parameters.

        Returns:
            Rows keyed by the column names of the result header.
        """
        result = await self.graph(key).query(cypher, sanitize_parameters(params or {}))
        header = [column[1] for column in result.header]
        return [dict(zip(header, row, strict=False)) for row in result.result_set]

    async def verify_connectivity(self) -> None:
        """Send PING to the server.

        Raises:
            Exception: Any connection error the client raises.
        """
        await self._client.connection.ping()

    async def close(self) -> None:
        """Close the underlying FalkorDB client."""
        await self._client.aclose()
