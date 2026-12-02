"""FalkorDB candidate queries, filter Cypher and hop reads for search."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.search import (
    MetadataFilterGroup,
    SearchFilters,
    SearchFilterValidator,
)
from ontogr_mem.search.ports import (
    Candidate,
    Direction,
    GraphEdge,
    HybridCandidates,
    Scope,
)


CANDIDATE_LIMIT = 100
MAX_HOPS = 3
NEIGHBOR_EDGE_SCOPE = frozenset(
    {
        "edge_types",
        "exclude_edge_types",
        "date_filters",
        "property_filters",
        "episode_uuids",
    }
)
NEIGHBOR_NODE_SCOPE = frozenset({"node_labels", "exclude_node_labels"})

_FULLTEXT_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_CYPHER_OPERATORS = {
    "eq": "=",
    "ne": "<>",
    "gt": ">",
    "lt": "<",
    "gte": ">=",
    "lte": "<=",
}
_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S.%f+00:00"


class QueryDriver(Protocol):
    """The driver seam the search adapter needs."""

    async def query(
        self, key: GraphKey, cypher: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Run a parameterized query and return its rows."""


@dataclass(slots=True)
class _Predicates:
    """Cypher fragments assembled for one candidate query.

    Attributes:
        matches: Extra MATCH fragments needed by the filters.
        clauses: Predicates joined with AND in the WHERE clause.
        params: Bound values for the query.
    """

    matches: str = ""
    clauses: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)


class SearchCypherBuilder:
    """Build parameterized Cypher for search candidates and hop reads."""

    @staticmethod
    def _format_time(value: datetime) -> str:
        """Format a datetime as the UTC text stored in the projection."""
        return value.astimezone(UTC).strftime(_TIMESTAMP_FORMAT)

    @staticmethod
    def fulltext_query(text: str) -> str:
        """Escape Lucene metacharacters in a caller's query text."""
        return _FULLTEXT_SPECIAL.sub(r"\\\1", text.strip())

    @staticmethod
    def _as_vector(value: object) -> list[float] | None:
        """Return a stored embedding as floats, or None when absent."""
        if isinstance(value, (list, tuple)):
            return [float(item) for item in value]
        if isinstance(value, str) and value:
            return [float(part) for part in value.split(",")]
        return None

    @staticmethod
    def _where(clauses: Sequence[str]) -> str:
        """Return a Cypher WHERE clause, or an empty string."""
        return " WHERE " + " AND ".join(clauses) if clauses else ""

    def _property_filters(
        self, predicates: _Predicates, filters: SearchFilters, alias: str
    ) -> None:
        """Add attribute predicates for an edge or node alias."""
        for index, item in enumerate(filters.property_filters or []):
            field_name = f"{alias}.attr_{item.property_name}"
            name = f"prop_{alias}_{index}"
            if item.operator == "is_null":
                predicates.clauses.append(f"{field_name} IS NULL")
            elif item.operator == "is_not_null":
                predicates.clauses.append(f"{field_name} IS NOT NULL")
            elif item.operator == "in":
                predicates.clauses.append(f"{field_name} IN ${name}")
                predicates.params[name] = item.value
            else:
                predicates.clauses.append(
                    f"{field_name} {_CYPHER_OPERATORS[item.operator]} ${name}"
                )
                predicates.params[name] = item.value

    def _metadata_filters(
        self, predicates: _Predicates, filters: SearchFilters | None, alias: str
    ) -> None:
        """Add parameterized predicates on list valued metadata properties."""
        if filters is None or filters.metadata_filters is None:
            return
        clause = self._metadata_clause(predicates, filters.metadata_filters, alias)
        if clause:
            predicates.clauses.append(clause)

    def _metadata_clause(
        self, predicates: _Predicates, group: MetadataFilterGroup, alias: str
    ) -> str:
        """Render one metadata group with bound values for its leaves."""
        parts: list[str] = []
        for item in group.filters:
            field = f"{alias}.meta_{item.property_name}"
            name = f"meta_{len(predicates.params)}"
            predicates.params[name] = item.value
            parts.append(self._metadata_leaf(field, item.operator, name))
        for nested in group.groups:
            clause = self._metadata_clause(predicates, nested, alias)
            if clause:
                parts.append(f"({clause})")
        if not parts:
            return ""
        joiner = " AND " if group.type == "and" else " OR "
        return joiner.join(parts)

    @staticmethod
    def _metadata_leaf(field: str, operator: str, name: str) -> str:
        """Render one metadata leaf over the values stored on a record."""
        if operator == "is_null":
            return f"({field} IS NULL OR size({field}) = 0)"
        if operator == "is_not_null":
            return f"({field} IS NOT NULL AND size({field}) > 0)"
        values = f"coalesce({field}, [])"
        if operator == "in":
            condition = f"item IN ${name}"
        elif operator == "contains":
            condition = f"item CONTAINS ${name}"
        else:
            condition = f"item {_CYPHER_OPERATORS[operator]} ${name}"
        return f"ANY(item IN {values} WHERE {condition})"

    @staticmethod
    def _current_clauses(alias: str, *, bounded_by_as_of: bool) -> list[str]:
        """Return the clauses that keep one fact state current at a time.

        A fact with no valid start is treated as valid from the beginning of time,
        matching the memory store visibility rules.
        """
        moment = "$as_of" if bounded_by_as_of else "$now"
        return [
            f"{alias}.expired_at IS NULL",
            f"{alias}.retired_at IS NULL",
            f"({alias}.valid_at IS NULL OR {alias}.valid_at <= {moment})",
            f"({alias}.invalid_at IS NULL OR {alias}.invalid_at > {moment})",
        ]

    def _episode_predicates(self, filters: SearchFilters | None) -> _Predicates:
        """Build metadata-only predicates for an Episodic node alias."""
        predicates = _Predicates()
        self._metadata_filters(predicates, filters, "e")
        return predicates

    def _date_filters(self, predicates: _Predicates, filters: SearchFilters) -> None:
        """Add OR-ed groups of AND-ed timestamp predicates."""
        if filters.date_filters is None:
            return
        groups: list[str] = []
        for index, group in enumerate(filters.date_filters.any_of):
            parts: list[str] = []
            for position, item in enumerate(group.all_of):
                field_name = f"e.{item.field}"
                name = f"date_{index}_{position}"
                if item.operator == "is_null":
                    parts.append(f"{field_name} IS NULL")
                elif item.operator == "is_not_null":
                    parts.append(f"{field_name} IS NOT NULL")
                else:
                    parts.append(
                        f"{field_name} {_CYPHER_OPERATORS[item.operator]} ${name}"
                    )
                    predicates.params[name] = item.value
            groups.append("(" + " AND ".join(parts) + ")")
        if groups:
            predicates.clauses.append("(" + " OR ".join(groups) + ")")

    def edge_predicates(
        self,
        filters: SearchFilters | None,
        now: str,
        as_of: datetime | None,
        current: bool,
    ) -> _Predicates:
        """Build parameterized Cypher predicates for one fact."""
        predicates = _Predicates()
        if current:
            predicates.clauses.extend(
                self._current_clauses("e", bounded_by_as_of=as_of is not None)
            )
            if as_of is not None:
                predicates.params["as_of"] = self._format_time(as_of)
            else:
                predicates.params["now"] = now
        if filters is None:
            return predicates
        if filters.edge_types:
            predicates.clauses.append("e.name IN $edge_types")
            predicates.params["edge_types"] = filters.edge_types
        if filters.exclude_edge_types:
            predicates.clauses.append("NOT e.name IN $exclude_edge_types")
            predicates.params["exclude_edge_types"] = filters.exclude_edge_types
        if filters.edge_uuids:
            predicates.clauses.append("e.uuid IN $edge_uuids")
            predicates.params["edge_uuids"] = filters.edge_uuids
        if filters.connected_node_uuids:
            predicates.clauses.append(
                "(n.uuid IN $connected_nodes OR m.uuid IN $connected_nodes)"
            )
            predicates.params["connected_nodes"] = filters.connected_node_uuids
        if filters.source_node_uuids:
            predicates.clauses.append("n.uuid IN $source_nodes")
            predicates.params["source_nodes"] = filters.source_node_uuids
        if filters.target_node_uuids:
            predicates.clauses.append("m.uuid IN $target_nodes")
            predicates.params["target_nodes"] = filters.target_node_uuids
        if filters.episode_uuids:
            predicates.matches = " MATCH (supporting_claim:Claim)"
            predicates.clauses.extend(
                [
                    "supporting_claim.uuid IN e.claim_uuids",
                    "supporting_claim.episode_uuid IN $episode_uuids",
                ]
            )
            predicates.params["episode_uuids"] = filters.episode_uuids
        self._property_filters(predicates, filters, "e")
        self._date_filters(predicates, filters)
        self._metadata_filters(predicates, filters, "e")
        return predicates

    def node_predicates(
        self,
        filters: SearchFilters | None,
        alias: str = "n",
        *,
        labels_only: bool = False,
    ) -> _Predicates:
        """Build parameterized Cypher predicates for one entity."""
        predicates = _Predicates(clauses=[f"{alias}:Entity"])
        if filters is None:
            return predicates
        if filters.node_labels:
            predicates.clauses.append(
                f"ANY(label IN {alias}.labels WHERE label IN $node_labels)"
            )
            predicates.params["node_labels"] = filters.node_labels
        if filters.exclude_node_labels:
            predicates.clauses.append(
                f"NOT ANY(label IN {alias}.labels WHERE label IN $exclude_node_labels)"
            )
            predicates.params["exclude_node_labels"] = filters.exclude_node_labels
        if labels_only:
            return predicates
        if filters.episode_uuids:
            predicates.matches = (
                f" MATCH (supporting_episode:Episodic)-[:MENTIONS]->({alias})"
            )
            predicates.clauses.append("supporting_episode.uuid IN $episode_uuids")
            predicates.params["episode_uuids"] = filters.episode_uuids
        self._property_filters(predicates, filters, alias)
        self._metadata_filters(predicates, filters, alias)
        return predicates

    @staticmethod
    def _claim_clauses(modalities: Sequence[str] | None) -> list[str]:
        """Return the modality clause for claim candidates, if one was requested."""
        return [] if modalities is None else ["c.modality IN $modalities"]

    def fulltext(
        self,
        scope: Scope,
        filters: SearchFilters | None,
        *,
        as_of: datetime | None,
        current: bool,
        modalities: Sequence[str] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Build the full-text leg for one scope."""
        now = self._format_time(datetime.now(UTC))
        predicates = self.edge_predicates(filters, now, as_of, current)
        params: dict[str, Any] = {**predicates.params, "limit": CANDIDATE_LIMIT}
        if modalities is not None:
            params["modalities"] = list(modalities)

        if scope == "edges":
            clauses = ["n:Entity", "m:Entity", *predicates.clauses]
            cypher = (
                "CALL db.idx.fulltext.queryRelationships('RELATES_TO', $query) "
                "YIELD relationship AS rel, score "
                "WITH rel AS e, score, startNode(rel) AS n, endNode(rel) AS m "
                + predicates.matches
                + self._where(clauses)
                + " WITH DISTINCT e.uuid AS uuid, e.fact_embedding AS vector, score "
                "ORDER BY score DESC LIMIT $limit RETURN uuid, vector"
            )
        elif scope == "nodes":
            node = self.node_predicates(filters)
            params.update(node.params)
            cypher = (
                "CALL db.idx.fulltext.queryNodes('Entity', $query) "
                "YIELD node AS n, score "
                "WITH n, score"
                + node.matches
                + self._where(node.clauses)
                + " RETURN n.uuid AS uuid, n.name_embedding AS vector "
                "ORDER BY score DESC LIMIT $limit"
            )
        elif scope == "episodes":
            mentioned = filters.mentioned_node_uuids if filters is not None else None
            episodes = self._episode_predicates(filters)
            params.update(episodes.params)
            if mentioned:
                params["mentioned_nodes"] = mentioned
                cypher = (
                    "CALL db.idx.fulltext.queryNodes('Episodic', $query) "
                    "YIELD node AS e, score "
                    "WITH e, score "
                    "MATCH (e)-[:MENTIONS]->(mentioned:Entity) "
                    + self._where(
                        ["mentioned.uuid IN $mentioned_nodes", *episodes.clauses]
                    )
                    + " WITH DISTINCT e.uuid AS uuid, e.content_embedding AS vector, "
                    "score ORDER BY score DESC LIMIT $limit RETURN uuid, vector"
                )
            else:
                cypher = (
                    "CALL db.idx.fulltext.queryNodes('Episodic', $query) "
                    "YIELD node AS e, score "
                    + self._where(["e:Episodic", *episodes.clauses])
                    + " RETURN e.uuid AS uuid, e.content_embedding AS vector "
                    "ORDER BY score DESC LIMIT $limit"
                )
        else:
            cypher = (
                "CALL db.idx.fulltext.queryNodes('Claim', $query) "
                "YIELD node AS c, score "
                + self._where(self._claim_clauses(modalities))
                + " WITH c, score "
                "RETURN c.uuid AS uuid, c.fact_embedding AS vector "
                "ORDER BY score DESC LIMIT $limit"
            )
        return cypher, params

    def vector(
        self,
        scope: Scope,
        filters: SearchFilters | None,
        *,
        as_of: datetime | None,
        current: bool,
        modalities: Sequence[str] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Build the vector leg for one scope."""
        now = self._format_time(datetime.now(UTC))
        predicates = self.edge_predicates(filters, now, as_of, current)
        params: dict[str, Any] = {**predicates.params, "limit": CANDIDATE_LIMIT}
        if modalities is not None:
            params["modalities"] = list(modalities)

        if scope == "edges":
            cypher = (
                "MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)"
                + predicates.matches
                + self._where(["e.fact_embedding IS NOT NULL", *predicates.clauses])
                + " WITH DISTINCT e, (2 - vec.cosineDistance(vecf32(e.fact_embedding), "
                "vecf32($vector)))/2 AS score ORDER BY score DESC LIMIT $limit "
                "RETURN e.uuid AS uuid, e.fact_embedding AS vector"
            )
        elif scope == "nodes":
            node = self.node_predicates(filters)
            params.update(node.params)
            cypher = (
                "MATCH (n:Entity)"
                + node.matches
                + self._where(["n.name_embedding IS NOT NULL", *node.clauses])
                + " WITH n, (2 - vec.cosineDistance(vecf32(n.name_embedding), "
                "vecf32($vector)))/2 AS score ORDER BY score DESC LIMIT $limit "
                "RETURN n.uuid AS uuid, n.name_embedding AS vector"
            )
        elif scope == "episodes":
            mentioned = filters.mentioned_node_uuids if filters is not None else None
            matches = ""
            episodes = self._episode_predicates(filters)
            params.update(episodes.params)
            clauses = ["e.content_embedding IS NOT NULL", *episodes.clauses]
            if mentioned:
                params["mentioned_nodes"] = mentioned
                matches = " MATCH (e)-[:MENTIONS]->(mentioned:Entity)"
                clauses.append("mentioned.uuid IN $mentioned_nodes")
            cypher = (
                "MATCH (e:Episodic)"
                + matches
                + self._where(clauses)
                + " WITH e, (2 - vec.cosineDistance(vecf32(e.content_embedding), "
                "vecf32($vector)))/2 AS score ORDER BY score DESC LIMIT $limit "
                "RETURN e.uuid AS uuid, e.content_embedding AS vector"
            )
        else:
            cypher = (
                "MATCH (c:Claim)"
                + self._where(
                    ["c.fact_embedding IS NOT NULL", *self._claim_clauses(modalities)]
                )
                + " WITH c, (2 - vec.cosineDistance(vecf32(c.fact_embedding), "
                "vecf32($vector)))/2 AS score ORDER BY score DESC LIMIT $limit "
                "RETURN c.uuid AS uuid, c.fact_embedding AS vector"
            )
        return cypher, params

    @staticmethod
    def reachable(
        depth: int, direction: Direction, as_of: datetime | None
    ) -> tuple[str, dict[str, Any]]:
        """Build the current-fact query within a number of hops.

        Every relationship on a path must be a current fact, so a node is reached
        only through facts that hold at the requested time.
        """
        hops = f"*1..{depth}"
        patterns = {
            "out": f"-[:RELATES_TO{hops}]->",
            "in": f"<-[:RELATES_TO{hops}]-",
            "both": f"-[:RELATES_TO{hops}]-",
        }
        now = SearchCypherBuilder._format_time(datetime.now(UTC))
        bounded = as_of is not None
        path_clauses = " AND ".join(
            SearchCypherBuilder._current_clauses("rel", bounded_by_as_of=bounded)
        )
        edge_clauses = SearchCypherBuilder._current_clauses(
            "e", bounded_by_as_of=bounded
        )
        params: dict[str, Any] = {"origins": [], "now": now}
        if as_of is not None:
            params["as_of"] = SearchCypherBuilder._format_time(as_of)
        cypher = (
            f"MATCH path = (origin:Entity){patterns[direction]}(reachable:Entity) "
            f"WHERE origin.uuid IN $origins "
            f"AND ALL(rel IN relationships(path) WHERE {path_clauses}) "
            "WITH DISTINCT reachable "
            "MATCH (reachable)-[e:RELATES_TO]-(other:Entity)"
            + SearchCypherBuilder._where(edge_clauses)
            + " RETURN DISTINCT e.uuid AS uuid, startNode(e).uuid AS source, "
            "endNode(e).uuid AS target"
        )
        return cypher, params

    def connecting(
        self,
        direction: Direction,
        filters: SearchFilters | None,
        as_of: datetime | None,
    ) -> tuple[str, dict[str, Any]]:
        """Build the current-fact query incident to one anchor node."""
        patterns = {
            "out": ("-[e:RELATES_TO]->",),
            "in": ("<-[e:RELATES_TO]-",),
            "both": ("<-[e:RELATES_TO]-", "-[e:RELATES_TO]->"),
        }
        now = self._format_time(datetime.now(UTC))
        edge_filters = SearchFilterValidator.subset(filters, NEIGHBOR_EDGE_SCOPE)
        node_filters = SearchFilterValidator.subset(filters, NEIGHBOR_NODE_SCOPE)
        edges = self.edge_predicates(edge_filters, now, as_of, True)
        neighbors = self.node_predicates(node_filters, "neighbor", labels_only=True)
        where = self._where([*neighbors.clauses, *edges.clauses])
        return_columns = (
            " RETURN DISTINCT e.uuid AS uuid, startNode(e).uuid AS source, "
            "endNode(e).uuid AS target"
        )
        branches = [
            "MATCH (anchor:Entity {uuid: $anchor})"
            f"{pattern}(neighbor:Entity)"
            + edges.matches
            + neighbors.matches
            + where
            + return_columns
            for pattern in patterns[direction]
        ]
        params = {**edges.params, **neighbors.params, "anchor": ""}
        return " UNION ".join(branches), params

    @staticmethod
    def edge_episodes() -> str:
        """Build the query that counts listed episodes supporting edges."""
        return (
            "MATCH ()-[e:RELATES_TO]->() "
            "MATCH (supporting_claim:Claim) "
            "WHERE e.uuid IN $uuids "
            "AND supporting_claim.uuid IN e.claim_uuids "
            "AND supporting_claim.episode_uuid IN $episodes "
            "RETURN e.uuid AS uuid, "
            "collect(DISTINCT supporting_claim.episode_uuid) AS episodes"
        )

    @classmethod
    def candidates_from_rows(cls, rows: Sequence[Mapping[str, Any]]) -> list[Candidate]:
        """Convert query rows into candidates in returned order."""
        return [
            Candidate(uuid=str(row["uuid"]), vector=cls._as_vector(row.get("vector")))
            for row in rows
        ]

    @staticmethod
    def edge_from_row(row: Mapping[str, Any]) -> GraphEdge:
        """Convert a fact row into a traversal edge."""
        return GraphEdge(
            uuid=str(row["uuid"]),
            source_uuid=str(row["source"]),
            target_uuid=str(row["target"]),
        )


class FalkorSearchIndex:
    """Implement the search port against one FalkorDB projection."""

    def __init__(self, driver: QueryDriver) -> None:
        """Store the injected graph query driver."""
        self.driver = driver
        self._builder = SearchCypherBuilder()

    async def _query(
        self, key: GraphKey, cypher: str, **params: object
    ) -> list[dict[str, Any]]:
        """Run one query and return its rows."""
        return await self.driver.query(key, cypher, params)

    async def candidates(
        self,
        key: GraphKey,
        scope: Scope,
        query: str,
        vector: list[float] | None,
        filters: SearchFilters | None,
        *,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
        modalities: Sequence[str] | None = None,
    ) -> HybridCandidates:
        """Return the full-text and vector candidate legs for one scope."""
        current = known_at is None
        text_query = self._builder.fulltext_query(query)
        full_text: list[Candidate] = []
        vector_candidates: list[Candidate] = []
        if text_query:
            cypher, params = self._builder.fulltext(
                scope,
                filters,
                as_of=as_of,
                current=current,
                modalities=modalities,
            )
            params["query"] = text_query
            rows = await self._query(key, cypher, **params)
            full_text.extend(self._builder.candidates_from_rows(rows))
        if vector is not None:
            cypher, params = self._builder.vector(
                scope,
                filters,
                as_of=as_of,
                current=current,
                modalities=modalities,
            )
            params["vector"] = vector
            rows = await self._query(key, cypher, **params)
            vector_candidates.extend(self._builder.candidates_from_rows(rows))
        return HybridCandidates(full_text, vector_candidates)

    async def reachable_edges(
        self,
        key: GraphKey,
        origin_uuids: Sequence[str],
        *,
        depth: int,
        direction: Direction,
        as_of: datetime | None = None,
    ) -> list[GraphEdge]:
        """Return current facts within ``depth`` hops of the origins."""
        if not origin_uuids or not 1 <= depth <= MAX_HOPS:
            return []
        cypher, params = self._builder.reachable(depth, direction, as_of)
        params["origins"] = list(origin_uuids)
        rows = await self._query(key, cypher, **params)
        return [self._builder.edge_from_row(row) for row in rows]

    async def connecting_edges(
        self,
        key: GraphKey,
        anchor_uuid: str,
        *,
        direction: Direction,
        filters: SearchFilters | None,
        as_of: datetime | None = None,
    ) -> list[GraphEdge]:
        """Return current facts directly incident to an anchor node."""
        cypher, params = self._builder.connecting(direction, filters, as_of)
        params["anchor"] = anchor_uuid
        rows = await self._query(key, cypher, **params)
        return [self._builder.edge_from_row(row) for row in rows]

    async def edge_episodes(
        self,
        key: GraphKey,
        edge_uuids: Sequence[str],
        *,
        episode_uuids: Sequence[str],
    ) -> dict[str, list[str]]:
        """Return the listed episodes that support each edge."""
        if not edge_uuids or not episode_uuids:
            return {}
        rows = await self._query(
            key,
            self._builder.edge_episodes(),
            uuids=list(edge_uuids),
            episodes=list(episode_uuids),
        )
        result: dict[str, list[str]] = {}
        for row in rows:
            episodes = row["episodes"]
            if isinstance(episodes, (list, tuple)):
                result[str(row["uuid"])] = [str(item) for item in episodes]
        return result
