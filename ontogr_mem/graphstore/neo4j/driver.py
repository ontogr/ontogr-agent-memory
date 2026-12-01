"""Connection and query execution for the Neo4j graph adapter.

Tenants and graphs share one database. Every statement receives the tenant and
graph identifiers of its graph as parameters, and the Cypher text must filter on
them.
"""

from __future__ import annotations

from typing import Any, LiteralString, Protocol, cast

from neo4j import AsyncDriver, AsyncGraphDatabase

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.models.common import GraphKey
from ontogr_mem.store_urls import Neo4jTarget, parse_graph_url


MIN_SERVER_MAJOR = 2026
"""Lowest Neo4j server major version. The adapter uses Cypher 25 features."""


class GraphDriver(Protocol):
    """The query seam shared by the projection and the search index."""

    async def query(
        self, key: GraphKey, cypher: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Run a statement in a managed transaction and return its rows."""

    async def auto_commit(
        self, key: GraphKey, cypher: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Run a statement outside a managed transaction and return its rows."""

    async def server_version(self) -> str:
        """Return the server version string, such as ``2026.10.0``."""


def _statement(cypher: str) -> LiteralString:
    """Mark a statement built from fixed text and validated identifiers.

    Caller values never enter the text. They travel in the parameters, so the
    statement is safe to hand to the driver as a literal.
    """
    return cast(LiteralString, cypher)


def bind_graph_key(key: GraphKey, params: dict[str, Any] | None) -> dict[str, Any]:
    """Return the caller's parameters with the graph key added.

    Args:
        key: Tenant and graph identifiers.
        params: Values bound to the statement's named parameters.

    Returns:
        A new dictionary with ``tenant`` and ``graph_uuid`` set from the key.

    Raises:
        ValueError: The caller already supplied ``tenant`` or ``graph_uuid``.
    """
    bound = dict(params or {})
    if "tenant" in bound or "graph_uuid" in bound:
        raise ValueError("tenant and graph_uuid are bound from the graph key")
    return {**bound, "tenant": key.tenant, "graph_uuid": key.graph_uuid}


class Neo4jDriver:
    """Holds one Neo4j driver and runs statements against one database."""

    def __init__(self, driver: AsyncDriver, *, database: str) -> None:
        """Wrap a Neo4j driver that targets one database.

        Args:
            driver: Async driver shared by every graph of the client.
            database: Database name that holds all tenants' graphs.
        """
        self._driver = driver
        self._database = database

    @classmethod
    def from_url(cls, url: str) -> Neo4jDriver:
        """Create a driver from a ``bolt`` or ``neo4j`` URL.

        Credentials in the URL are passed to the driver as authentication. The
        driver connects on first use.

        Args:
            url: Connection URL, for example ``bolt://localhost:7687``. The
                ``database`` query value selects the database and defaults to
                ``neo4j``.

        Returns:
            A driver with an open connection pool.

        Raises:
            ConfigurationError: The URL does not select a Neo4j server.
        """
        target = parse_graph_url(url)
        if not isinstance(target, Neo4jTarget):
            raise ConfigurationError("MEMORY_GRAPH_URL must select a Neo4j server.")
        auth = None
        if target.username is not None and target.password is not None:
            auth = (target.username, target.password.get_secret_value())
        driver = AsyncGraphDatabase.driver(target.uri, auth=auth)
        return cls(driver, database=target.database)

    async def query(
        self, key: GraphKey, cypher: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Run a statement in a managed transaction and return its rows.

        Args:
            key: Tenant and graph identifiers bound to the statement.
            cypher: Cypher statement that filters on ``$tenant`` and
                ``$graph_uuid``.
            params: Values bound to the other named parameters.

        Returns:
            One dictionary per row, keyed by the returned column names.
        """
        result = await self._driver.execute_query(
            _statement(cypher), bind_graph_key(key, params), database_=self._database
        )
        return [record.data() for record in result.records]

    async def auto_commit(
        self, key: GraphKey, cypher: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Run a statement outside a managed transaction and return its rows.

        Use this for schema statements and for ``CALL ... IN TRANSACTIONS``,
        which a managed transaction cannot run.

        Args:
            key: Tenant and graph identifiers bound to the statement.
            cypher: Cypher statement.
            params: Values bound to the other named parameters.

        Returns:
            One dictionary per row, keyed by the returned column names.
        """
        async with self._driver.session(database=self._database) as session:
            result = await session.run(_statement(cypher), bind_graph_key(key, params))
            return [record.data() async for record in result]

    async def server_version(self) -> str:
        """Return the server version string, such as ``2026.10.0``."""
        result = await self._driver.execute_query(
            "CALL dbms.components() YIELD versions RETURN versions[0] AS version",
            database_=self._database,
        )
        return str(result.records[0]["version"])

    async def verify_connectivity(self) -> None:
        """Raise a driver error when the server cannot be reached."""
        await self._driver.verify_connectivity(database=self._database)

    async def close(self) -> None:
        """Close the driver and its connection pool."""
        await self._driver.close()
