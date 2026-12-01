"""Query building of the Neo4j adapter, checked without a server."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.graphstore.neo4j.driver import Neo4jDriver, bind_graph_key
from ontogr_mem.graphstore.neo4j.projection import Neo4jProjection
from ontogr_mem.graphstore.neo4j.search import candidate_statement, fulltext_query
from ontogr_mem.inference.ports import ContentHash
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.search import PropertyFilter, SearchFilters
from ontogr_mem.projection.ops import (
    Delete,
    MentionReference,
    UpsertClaim,
    UpsertEntity,
    UpsertEpisode,
    UpsertFact,
)


KEY = GraphKey(tenant="tenant-a", graph_uuid="graph-a")
HOSTILE = "Ada'}) DETACH DELETE n //"


class _RecordingDriver:
    """Records each statement with the parameters a real driver would send."""

    def __init__(self, version: str = "2026.10.0", rows=None) -> None:
        self.version = version
        self.rows = rows or []
        self.statements: list[tuple[str, dict[str, Any]]] = []

    async def query(self, key, cypher, params=None):
        self.statements.append((cypher, bind_graph_key(key, params)))
        return self.rows

    async def auto_commit(self, key, cypher, params=None):
        self.statements.append((cypher, bind_graph_key(key, params)))
        return []

    async def server_version(self) -> str:
        return self.version


def _all_ops() -> list:
    """Return one operation of every kind that the adapter writes."""
    return [
        UpsertEntity(uuid="e-1", name=HOSTILE, labels=["Person"], is_user=True),
        UpsertEpisode(
            uuid="ep-1",
            content=HOSTILE,
            mentions=[MentionReference(uuid="m-1", entity_uuid="e-1", name=HOSTILE)],
        ),
        UpsertClaim(uuid="c-1", fact=HOSTILE, kind="assert", modality="asserted"),
        UpsertFact(
            uuid="f-1",
            subject_uuid="e-1",
            predicate="KNOWS",
            object_uuid="e-2",
            fact=HOSTILE,
        ),
        Delete("fact", "f-1"),
        Delete("entity", "e-1"),
    ]


class TestNeo4jProjectionStatements:
    """Checks what the projection sends to the server for each operation."""

    async def test_every_statement_is_bound_to_the_graph_key(self) -> None:
        """Each statement carries the tenant and graph of the key it writes."""
        driver = _RecordingDriver()
        projection = Neo4jProjection(driver, model="model")
        vectors = {ContentHash.of(HOSTILE): [1.0, 2.0]}

        await projection.apply(KEY, _all_ops(), vectors)

        assert driver.statements
        for _, params in driver.statements:
            assert params["tenant"] == KEY.tenant
            assert params["graph_uuid"] == KEY.graph_uuid

    async def test_caller_text_is_only_sent_as_parameters(self) -> None:
        """Entity and episode text never appears in the Cypher statements."""
        driver = _RecordingDriver()
        projection = Neo4jProjection(driver, model="model")

        await projection.apply(KEY, _all_ops(), {})

        for cypher, _ in driver.statements:
            assert HOSTILE not in cypher

    async def test_attribute_names_outside_identifiers_are_not_stored(self) -> None:
        """An attribute name with punctuation stays in the JSON copy only."""
        driver = _RecordingDriver()
        projection = Neo4jProjection(driver, model="model")
        entity = UpsertEntity(
            uuid="e-1", name="Ada", attributes={"bad name; x": "v", "age": 36}
        )

        await projection.apply(KEY, [entity], {})

        props = _props_of(driver)
        assert props["attr_age"] == 36
        assert not any("bad name" in key for key in props)
        assert "bad name; x" in props["attributes"]

    async def test_values_neo4j_cannot_store_are_kept_only_in_json(self) -> None:
        """Maps and mixed lists are skipped as properties and kept in JSON."""
        driver = _RecordingDriver()
        projection = Neo4jProjection(driver, model="model")
        entity = UpsertEntity(
            uuid="e-1",
            name="Ada",
            attributes={"nested": {"a": 1}, "mixed": [1, "x"], "ok": [1, 2]},
        )

        await projection.apply(KEY, [entity], {})

        props = _props_of(driver)
        assert "attr_nested" not in props
        assert "attr_mixed" not in props
        assert props["attr_ok"] == [1, 2]
        assert '"nested"' in props["attributes"]

    async def test_nul_characters_are_removed_before_the_write(self) -> None:
        """A NUL character in stored text is dropped from the parameters."""
        driver = _RecordingDriver()
        projection = Neo4jProjection(driver, model="model")

        await projection.apply(KEY, [UpsertEntity(uuid="e-1", name="A\x00da")], {})

        assert _props_of(driver)["name"] == "Ada"

    async def test_unknown_delete_kind_is_refused(self) -> None:
        """A delete of an unknown kind raises before any statement runs."""
        driver = _RecordingDriver()
        projection = Neo4jProjection(driver, model="model")

        with pytest.raises(ValueError, match="unknown projection delete kind"):
            await projection.apply(KEY, [Delete("unknown", "x")], {})

        assert driver.statements == []

    async def test_ensure_graph_refuses_a_server_older_than_the_minimum(self) -> None:
        """A server below the supported major version is refused."""
        projection = Neo4jProjection(_RecordingDriver(version="5.26.2"), model="m")

        with pytest.raises(ConfigurationError, match="5.26.2"):
            await projection.ensure_graph(KEY, 2)

    async def test_ensure_graph_refuses_a_graph_built_with_another_model(self) -> None:
        """A graph whose stored model differs is refused."""
        stored = [{"model": "other", "dimensions": 2}]
        projection = Neo4jProjection(_RecordingDriver(rows=stored), model="model")

        with pytest.raises(ConfigurationError, match="other"):
            await projection.ensure_graph(KEY, 2)


class TestNeo4jDriverBinding:
    """Checks the parameters that the driver adds to every statement."""

    def test_adds_the_graph_key_to_the_caller_parameters(self) -> None:
        """Caller values stay in place and the key fields are added."""
        bound = bind_graph_key(KEY, {"uuid": "e-1"})

        assert bound == {"uuid": "e-1", "tenant": "tenant-a", "graph_uuid": "graph-a"}

    def test_refuses_caller_supplied_graph_fields(self) -> None:
        """A caller cannot override the graph the statement is bound to."""
        with pytest.raises(ValueError, match="bound from the graph key"):
            bind_graph_key(KEY, {"tenant": "other"})

    def test_from_url_refuses_a_falkordb_url(self) -> None:
        """A FalkorDB URL is not a Neo4j driver target."""
        with pytest.raises(ConfigurationError, match="Neo4j"):
            Neo4jDriver.from_url("redis://localhost:6379")


class TestNeo4jSearchStatements:
    """Checks the search statements for caller filters and scopes."""

    @pytest.mark.parametrize("scope", ["edges", "nodes", "episodes", "claims"])
    @pytest.mark.parametrize("leg", ["fulltext", "vector"])
    def test_every_leg_reads_the_bound_graph(self, scope: str, leg: str) -> None:
        """Each leg names the tenant and graph parameters in its statement."""
        cypher, _ = candidate_statement(
            scope,
            leg,
            None,
            as_of=None,
            current=True,
            now=datetime(2026, 1, 1, tzinfo=UTC),
        )

        assert "$tenant" in cypher
        assert "$graph_uuid" in cypher

    def test_caller_values_are_bound_as_parameters(self) -> None:
        """Filter values reach the server only as named parameters."""
        filters = SearchFilters(
            edge_types=["KNOWS' OR true"],
            property_filters=[
                PropertyFilter(property_name="age", operator="gt", value=3)
            ],
        )

        cypher, params = candidate_statement(
            "edges",
            "vector",
            filters,
            as_of=None,
            current=True,
            now=datetime(2026, 1, 1, tzinfo=UTC),
        )

        assert "KNOWS' OR true" not in cypher
        assert ["KNOWS' OR true"] in params.values()

    def test_fulltext_query_escapes_lucene_operators(self) -> None:
        """Lucene operators in the caller's text are escaped before the search."""
        assert fulltext_query(" state-of-the-art (draft) ") == (
            "state\\-of\\-the\\-art \\(draft\\)"
        )


def _props_of(driver: _RecordingDriver) -> dict[str, Any]:
    """Return the property map sent with the entity MERGE statement."""
    for cypher, params in driver.statements:
        if "MERGE (n:Entity" in cypher and "props" in params:
            return params["props"]
    raise AssertionError("no entity write was sent")
