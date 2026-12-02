"""Neo4j candidate queries, filter Cypher and hop reads for search.

Full-text legs call the database-wide full-text indexes and then keep the rows
of the requested graph. Vector legs score the graph's own embeddings with
``vector.similarity.cosine``, so the vector width is set per graph.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Final

from ontogr_mem.graphstore.neo4j.driver import GraphDriver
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


CANDIDATE_LIMIT: Final = 100
MAX_HOPS: Final = 3
NEIGHBOR_EDGE_SCOPE: Final = frozenset(
    {
        "edge_types",
        "exclude_edge_types",
        "date_filters",
        "property_filters",
        "episode_uuids",
    }
)
NEIGHBOR_NODE_SCOPE: Final = frozenset({"node_labels", "exclude_node_labels"})

_FULLTEXT_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z")
_CYPHER_OPERATORS: Final = {
    "eq": "=",
    "ne": "<>",
    "gt": ">",
    "lt": "<",
    "gte": ">=",
    "lte": "<=",
}
_TIMESTAMP_FORMAT: Final = "%Y-%m-%dT%H:%M:%S.%f+00:00"
_FULLTEXT_INDEX: Final = {
    "edges": "am_ft_relates_to",
    "nodes": "am_ft_entity",
    "episodes": "am_ft_episodic",
    "claims": "am_ft_claim",
}
_SCOPED_ORDER: Final = " ORDER BY score DESC LIMIT $limit"


@dataclass(slots=True)
class _Predicates:
    """Cypher fragments assembled for one candidate query.

    Attributes:
        matches: Extra MATCH fragment needed by the filters.
        clauses: Predicates joined with AND in the WHERE clause.
        params: Bound values for the query.
    """

    matches: str = ""
    clauses: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)


def _identifier(name: str) -> str:
    """Return a validated property name for use inside Cypher text.

    Raises:
        ValueError: The name is not a plain identifier.
    """
    if not _IDENTIFIER.fullmatch(name):
        raise ValueError(f"not a valid Cypher identifier: {name!r}")
    return name


def _scoped(alias: str) -> str:
    """Return the predicate that keeps an alias inside the bound graph."""
    return f"{alias}.tenant = $tenant AND {alias}.graph_uuid = $graph_uuid"


def _where(clauses: Sequence[str]) -> str:
    """Return a WHERE clause, or an empty string when there are no predicates."""
    return " WHERE " + " AND ".join(clauses) if clauses else ""


def _format_time(value: datetime) -> str:
    """Format a datetime as the UTC text stored in the projection."""
    return value.astimezone(UTC).strftime(_TIMESTAMP_FORMAT)


def fulltext_query(text: str) -> str:
    """Escape Lucene metacharacters in a caller's query text."""
    return _FULLTEXT_SPECIAL.sub(r"\\\1", text.strip())


def _property_clauses(
    predicates: _Predicates, filters: SearchFilters, alias: str
) -> None:
    """Add attribute predicates for an edge or node alias."""
    for index, item in enumerate(filters.property_filters or []):
        field_name = f"{alias}.attr_{_identifier(item.property_name)}"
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


def _metadata_leaf(field_name: str, operator: str, name: str) -> str:
    """Render one metadata leaf over the values stored on a record."""
    if operator == "is_null":
        return f"({field_name} IS NULL OR size({field_name}) = 0)"
    if operator == "is_not_null":
        return f"({field_name} IS NOT NULL AND size({field_name}) > 0)"
    values = f"coalesce({field_name}, [])"
    if operator == "in":
        condition = f"item IN ${name}"
    elif operator == "contains":
        condition = f"item CONTAINS ${name}"
    else:
        condition = f"item {_CYPHER_OPERATORS[operator]} ${name}"
    return f"ANY(item IN {values} WHERE {condition})"


def _metadata_clause(
    predicates: _Predicates, group: MetadataFilterGroup, alias: str
) -> str:
    """Render one metadata group with bound values for its leaves."""
    parts: list[str] = []
    for item in group.filters:
        field_name = f"{alias}.meta_{_identifier(item.property_name)}"
        name = f"meta_{len(predicates.params)}"
        predicates.params[name] = item.value
        parts.append(_metadata_leaf(field_name, item.operator, name))
    for nested in group.groups:
        clause = _metadata_clause(predicates, nested, alias)
        if clause:
            parts.append(f"({clause})")
    if not parts:
        return ""
    joiner = " AND " if group.type == "and" else " OR "
    return joiner.join(parts)


def _metadata_filters(
    predicates: _Predicates, filters: SearchFilters | None, alias: str
) -> None:
    """Add predicates on list valued metadata properties."""
    if filters is None or filters.metadata_filters is None:
        return
    clause = _metadata_clause(predicates, filters.metadata_filters, alias)
    if clause:
        predicates.clauses.append(clause)


def _date_filters(predicates: _Predicates, filters: SearchFilters) -> None:
    """Add OR-ed groups of AND-ed timestamp predicates on episodes."""
    if filters.date_filters is None:
        return
    groups: list[str] = []
    for index, group in enumerate(filters.date_filters.any_of):
        parts: list[str] = []
        for position, item in enumerate(group.all_of):
            field_name = f"e.{_identifier(item.field)}"
            name = f"date_{index}_{position}"
            if item.operator == "is_null":
                parts.append(f"{field_name} IS NULL")
            elif item.operator == "is_not_null":
                parts.append(f"{field_name} IS NOT NULL")
            else:
                parts.append(f"{field_name} {_CYPHER_OPERATORS[item.operator]} ${name}")
                predicates.params[name] = item.value
        groups.append("(" + " AND ".join(parts) + ")")
    if groups:
        predicates.clauses.append("(" + " OR ".join(groups) + ")")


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


def _edge_predicates(
    filters: SearchFilters | None,
    now: str,
    as_of: datetime | None,
    current: bool,
) -> _Predicates:
    """Build predicates for one fact (RELATES_TO edge) bound to alias ``e``."""
    predicates = _Predicates()
    predicates.clauses.append(_scoped("e"))
    if current:
        predicates.clauses.extend(
            _current_clauses("e", bounded_by_as_of=as_of is not None)
        )
        if as_of is not None:
            predicates.params["as_of"] = _format_time(as_of)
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
                _scoped("supporting_claim"),
                "supporting_claim.uuid IN e.claim_uuids",
                "supporting_claim.episode_uuid IN $episode_uuids",
            ]
        )
        predicates.params["episode_uuids"] = filters.episode_uuids
    _property_clauses(predicates, filters, "e")
    _date_filters(predicates, filters)
    _metadata_filters(predicates, filters, "e")
    return predicates


def _node_predicates(
    filters: SearchFilters | None,
    alias: str = "n",
    *,
    labels_only: bool = False,
) -> _Predicates:
    """Build predicates for one entity bound to ``alias``."""
    predicates = _Predicates(clauses=[f"{alias}:Entity", _scoped(alias)])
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
        predicates.clauses.extend(
            [_scoped("supporting_episode"), "supporting_episode.uuid IN $episode_uuids"]
        )
        predicates.params["episode_uuids"] = filters.episode_uuids
    _property_clauses(predicates, filters, alias)
    _metadata_filters(predicates, filters, alias)
    return predicates


def _episode_predicates(filters: SearchFilters | None) -> _Predicates:
    """Build metadata-only predicates for an Episodic node bound to ``e``."""
    predicates = _Predicates(clauses=["e:Episodic", _scoped("e")])
    _metadata_filters(predicates, filters, "e")
    return predicates


def _claim_clauses(modalities: Sequence[str] | None) -> list[str]:
    """Return the modality clause for claim candidates, if one was requested."""
    return [] if modalities is None else ["c.modality IN $modalities"]


def _fulltext_leg(
    scope: Scope,
    predicates: _Predicates,
    filters: SearchFilters | None,
    modalities: Sequence[str] | None,
) -> str:
    """Return the full-text candidate query for one scope."""
    index = _FULLTEXT_INDEX[scope]
    if scope == "edges":
        call = (
            f"CALL db.index.fulltext.queryRelationships('{index}', $query) "
            "YIELD relationship AS e, score "
            "WITH e, score, startNode(e) AS n, endNode(e) AS m"
        )
        clauses = ["n:Entity", "m:Entity", *predicates.clauses]
        return (
            call
            + predicates.matches
            + _where(clauses)
            + " WITH DISTINCT e.uuid AS uuid, e.fact_embedding AS vector, score"
            + _SCOPED_ORDER
            + " RETURN uuid, vector"
        )
    if scope == "nodes":
        return (
            f"CALL db.index.fulltext.queryNodes('{index}', $query) "
            "YIELD node AS n, score WITH n, score"
            + predicates.matches
            + _where(predicates.clauses)
            + " RETURN n.uuid AS uuid, n.name_embedding AS vector"
            + _SCOPED_ORDER
        )
    if scope == "episodes":
        mentioned = filters.mentioned_node_uuids if filters is not None else None
        matches = ""
        clauses = list(predicates.clauses)
        if mentioned:
            matches = " MATCH (e)-[:MENTIONS]->(mentioned:Entity)"
            clauses.extend([_scoped("mentioned"), "mentioned.uuid IN $mentioned_nodes"])
        return (
            f"CALL db.index.fulltext.queryNodes('{index}', $query) "
            "YIELD node AS e, score WITH e, score"
            + matches
            + _where(clauses)
            + " WITH DISTINCT e.uuid AS uuid, e.content_embedding AS vector, score"
            + _SCOPED_ORDER
            + " RETURN uuid, vector"
        )
    clauses = ["c:Claim", _scoped("c"), *_claim_clauses(modalities)]
    return (
        f"CALL db.index.fulltext.queryNodes('{index}', $query) "
        "YIELD node AS c, score WITH c, score"
        + _where(clauses)
        + " RETURN c.uuid AS uuid, c.fact_embedding AS vector"
        + _SCOPED_ORDER
    )


def _vector_leg(
    scope: Scope,
    predicates: _Predicates,
    filters: SearchFilters | None,
    modalities: Sequence[str] | None,
) -> str:
    """Return the vector candidate query for one scope.

    Every match is limited to the bound graph, so each query scores only that
    graph's embeddings.
    """
    score = "vector.similarity.cosine({prop}, $vector)"
    if scope == "edges":
        return (
            "MATCH (n:Entity {tenant: $tenant, graph_uuid: $graph_uuid})"
            "-[e:RELATES_TO {tenant: $tenant, graph_uuid: $graph_uuid}]->"
            "(m:Entity {tenant: $tenant, graph_uuid: $graph_uuid})"
            + predicates.matches
            + _where(["e.fact_embedding IS NOT NULL", *predicates.clauses])
            + " WITH DISTINCT e, "
            + score.format(prop="e.fact_embedding")
            + " AS score"
            + _SCOPED_ORDER
            + " RETURN e.uuid AS uuid, e.fact_embedding AS vector"
        )
    if scope == "nodes":
        return (
            "MATCH (n:Entity {tenant: $tenant, graph_uuid: $graph_uuid})"
            + predicates.matches
            + _where(["n.name_embedding IS NOT NULL", *predicates.clauses])
            + " WITH n, "
            + score.format(prop="n.name_embedding")
            + " AS score"
            + _SCOPED_ORDER
            + " RETURN n.uuid AS uuid, n.name_embedding AS vector"
        )
    if scope == "episodes":
        mentioned = filters.mentioned_node_uuids if filters is not None else None
        matches = ""
        clauses = ["e.content_embedding IS NOT NULL", *predicates.clauses]
        if mentioned:
            matches = " MATCH (e)-[:MENTIONS]->(mentioned:Entity)"
            clauses.extend([_scoped("mentioned"), "mentioned.uuid IN $mentioned_nodes"])
        return (
            "MATCH (e:Episodic {tenant: $tenant, graph_uuid: $graph_uuid})"
            + matches
            + _where(clauses)
            + " WITH e, "
            + score.format(prop="e.content_embedding")
            + " AS score"
            + _SCOPED_ORDER
            + " RETURN e.uuid AS uuid, e.content_embedding AS vector"
        )
    clauses = [
        "c.fact_embedding IS NOT NULL",
        _scoped("c"),
        *_claim_clauses(modalities),
    ]
    return (
        "MATCH (c:Claim {tenant: $tenant, graph_uuid: $graph_uuid})"
        + _where(clauses)
        + " WITH c, "
        + score.format(prop="c.fact_embedding")
        + " AS score"
        + _SCOPED_ORDER
        + " RETURN c.uuid AS uuid, c.fact_embedding AS vector"
    )


def candidate_statement(
    scope: Scope,
    leg: str,
    filters: SearchFilters | None,
    *,
    as_of: datetime | None,
    current: bool,
    modalities: Sequence[str] | None = None,
    now: datetime,
) -> tuple[str, dict[str, Any]]:
    """Return the Cypher and parameters of one full-text or vector leg.

    Args:
        scope: Searched kind of record.
        leg: ``"fulltext"`` or ``"vector"``.
        filters: Caller filters applied inside the query.
        as_of: Time the facts must hold at, when set.
        current: Whether only current facts are candidates.
        modalities: Claim modalities to keep, for the claims scope.
        now: Reference time for current facts.

    Returns:
        The statement and its parameters, without the query text or vector.
    """
    if scope == "edges":
        predicates = _edge_predicates(filters, _format_time(now), as_of, current)
    elif scope == "nodes":
        predicates = _node_predicates(filters)
    elif scope == "episodes":
        predicates = _episode_predicates(filters)
    else:
        predicates = _Predicates()
    params: dict[str, Any] = {**predicates.params, "limit": CANDIDATE_LIMIT}
    if modalities is not None:
        params["modalities"] = list(modalities)
    if scope == "episodes" and filters is not None and filters.mentioned_node_uuids:
        params["mentioned_nodes"] = filters.mentioned_node_uuids
    if leg == "fulltext":
        return _fulltext_leg(scope, predicates, filters, modalities), params
    return _vector_leg(scope, predicates, filters, modalities), params


def _reachable_statement(
    depth: int, direction: Direction, as_of: datetime | None, now: datetime
) -> tuple[str, dict[str, Any]]:
    """Return the current-fact query within a number of hops.

    Every relationship on a path must be a current fact, so a node is reached
    only through facts that hold at the requested time.
    """
    hops = f"*1..{depth}"
    patterns = {
        "out": f"-[:RELATES_TO{hops}]->",
        "in": f"<-[:RELATES_TO{hops}]-",
        "both": f"-[:RELATES_TO{hops}]-",
    }
    bounded = as_of is not None
    path_clauses = " AND ".join(
        [
            _scoped("rel"),
            *_current_clauses("rel", bounded_by_as_of=bounded),
        ]
    )
    edge_clauses = [
        _scoped("e"),
        *_current_clauses("e", bounded_by_as_of=bounded),
    ]
    params: dict[str, Any] = {"now": _format_time(now)}
    if as_of is not None:
        params["as_of"] = _format_time(as_of)
    cypher = (
        "MATCH path = (origin:Entity {tenant: $tenant, graph_uuid: $graph_uuid})"
        f"{patterns[direction]}"
        "(reachable:Entity {tenant: $tenant, graph_uuid: $graph_uuid}) "
        "WHERE origin.uuid IN $origins "
        f"AND ALL(rel IN relationships(path) WHERE {path_clauses}) "
        "WITH DISTINCT reachable "
        "MATCH (reachable)-[e:RELATES_TO]-(other:Entity)"
        + _where(edge_clauses)
        + " RETURN DISTINCT e.uuid AS uuid, startNode(e).uuid AS source, "
        "endNode(e).uuid AS target"
    )
    return cypher, params


def _connecting_statement(
    direction: Direction,
    filters: SearchFilters | None,
    as_of: datetime | None,
    now: datetime,
) -> tuple[str, dict[str, Any]]:
    """Return the current-fact query incident to one anchor node."""
    patterns = {
        "out": ("-[e:RELATES_TO]->",),
        "in": ("<-[e:RELATES_TO]-",),
        "both": ("<-[e:RELATES_TO]-", "-[e:RELATES_TO]->"),
    }
    edge_filters = SearchFilterValidator.subset(filters, NEIGHBOR_EDGE_SCOPE)
    node_filters = SearchFilterValidator.subset(filters, NEIGHBOR_NODE_SCOPE)
    edges = _edge_predicates(edge_filters, _format_time(now), as_of, True)
    neighbors = _node_predicates(node_filters, "neighbor", labels_only=True)
    where = _where([*neighbors.clauses, *edges.clauses])
    return_columns = (
        " RETURN DISTINCT e.uuid AS uuid, startNode(e).uuid AS source, "
        "endNode(e).uuid AS target"
    )
    branches = [
        "MATCH (anchor:Entity {tenant: $tenant, graph_uuid: $graph_uuid, "
        "uuid: $anchor})"
        f"{pattern}(neighbor:Entity)"
        + edges.matches
        + neighbors.matches
        + where
        + return_columns
        for pattern in patterns[direction]
    ]
    params = {**edges.params, **neighbors.params}
    return " UNION ".join(branches), params


_EDGE_EPISODES: Final = (
    "MATCH (supporting_claim:Claim {tenant: $tenant, graph_uuid: $graph_uuid}) "
    "WHERE supporting_claim.episode_uuid IN $episodes "
    "MATCH ()-[e:RELATES_TO {tenant: $tenant, graph_uuid: $graph_uuid}]->() "
    "WHERE e.uuid IN $uuids AND supporting_claim.uuid IN e.claim_uuids "
    "RETURN e.uuid AS uuid, "
    "collect(DISTINCT supporting_claim.episode_uuid) AS episodes"
)


def _candidates_from_rows(rows: Sequence[Mapping[str, Any]]) -> list[Candidate]:
    """Convert query rows into candidates in returned order."""
    return [
        Candidate(uuid=str(row["uuid"]), vector=_as_vector(row.get("vector")))
        for row in rows
    ]


def _as_vector(value: object) -> list[float] | None:
    """Return a stored embedding as floats, or None when absent."""
    if isinstance(value, (list, tuple)):
        return [float(item) for item in value]
    return None


def _edge_from_row(row: Mapping[str, Any]) -> GraphEdge:
    """Convert a fact row into a traversal edge."""
    return GraphEdge(
        uuid=str(row["uuid"]),
        source_uuid=str(row["source"]),
        target_uuid=str(row["target"]),
    )


class Neo4jSearchIndex:
    """Implement the search port against one shared Neo4j database."""

    def __init__(self, driver: GraphDriver) -> None:
        """Store the injected graph query driver.

        Args:
            driver: Driver that runs the statements.
        """
        self._driver = driver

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
        now = datetime.now(UTC)
        text_query = fulltext_query(query)
        full_text: list[Candidate] = []
        vector_candidates: list[Candidate] = []
        if text_query:
            cypher, params = candidate_statement(
                scope,
                "fulltext",
                filters,
                as_of=as_of,
                current=current,
                modalities=modalities,
                now=now,
            )
            params["query"] = text_query
            rows = await self._driver.query(key, cypher, params)
            full_text.extend(_candidates_from_rows(rows))
        if vector is not None:
            cypher, params = candidate_statement(
                scope,
                "vector",
                filters,
                as_of=as_of,
                current=current,
                modalities=modalities,
                now=now,
            )
            params["vector"] = vector
            rows = await self._driver.query(key, cypher, params)
            vector_candidates.extend(_candidates_from_rows(rows))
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
        cypher, params = _reachable_statement(
            depth, direction, as_of, datetime.now(UTC)
        )
        params["origins"] = list(origin_uuids)
        rows = await self._driver.query(key, cypher, params)
        return [_edge_from_row(row) for row in rows]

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
        cypher, params = _connecting_statement(
            direction, filters, as_of, datetime.now(UTC)
        )
        params["anchor"] = anchor_uuid
        rows = await self._driver.query(key, cypher, params)
        return [_edge_from_row(row) for row in rows]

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
        rows = await self._driver.query(
            key,
            _EDGE_EPISODES,
            {"uuids": list(edge_uuids), "episodes": list(episode_uuids)},
        )
        result: dict[str, list[str]] = {}
        for row in rows:
            episodes = row["episodes"]
            if isinstance(episodes, (list, tuple)):
                result[str(row["uuid"])] = [str(item) for item in episodes]
        return result
