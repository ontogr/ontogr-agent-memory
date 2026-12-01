"""Validation rules and scope tables shared by search and traversal."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from ontogr_mem.errors import ConfigurationError, InvalidRequestError
from ontogr_mem.models.claims import Modality
from ontogr_mem.models.search import SearchFilters
from ontogr_mem.search.ports import SearchIndex


EDGE_SCOPE = frozenset(
    {
        "edge_types",
        "exclude_edge_types",
        "edge_uuids",
        "connected_node_uuids",
        "source_node_uuids",
        "target_node_uuids",
        "episode_uuids",
        "property_filters",
        "date_filters",
        "metadata_filters",
    }
)
NODE_SCOPE = frozenset(
    {
        "node_labels",
        "exclude_node_labels",
        "episode_uuids",
        "property_filters",
        "metadata_filters",
    }
)
EPISODE_SCOPE = frozenset({"mentioned_node_uuids", "metadata_filters"})
CLAIM_SCOPE = frozenset()
NEIGHBOR_SCOPE = frozenset(
    {
        "edge_types",
        "exclude_edge_types",
        "date_filters",
        "property_filters",
        "episode_uuids",
        "node_labels",
        "exclude_node_labels",
    }
)

MAX_HOPS = 3


class SearchIndexGuard:
    """Require a configured projection index for a read operation."""

    def __init__(self, index: SearchIndex | None, operation: str) -> None:
        """Bind the guard to an index and the name used in its error message."""
        self._index = index
        self._operation = operation

    def require(self) -> SearchIndex:
        """Return the index, or explain why the operation is unavailable."""
        if self._index is None:
            raise ConfigurationError(f"A projection is required for {self._operation}.")
        return self._index


class SearchRequestValidator:
    """Check search arguments that depend on the requested scope."""

    SCOPES: ClassVar[dict[str, frozenset[str]]] = {
        "edges": EDGE_SCOPE,
        "nodes": NODE_SCOPE,
        "episodes": EPISODE_SCOPE,
        "claims": CLAIM_SCOPE,
    }
    RERANKERS: ClassVar[dict[str, frozenset[str]]] = {
        "edges": frozenset(
            {"rrf", "mmr", "cross_encoder", "node_distance", "episode_mentions"}
        ),
        "nodes": frozenset({"rrf", "mmr", "cross_encoder", "node_distance"}),
        "episodes": frozenset({"rrf", "mmr"}),
        "claims": frozenset({"rrf"}),
    }

    @classmethod
    def scope(cls, scope: str) -> frozenset[str]:
        """Return the filter keys accepted by a scope."""
        return cls.SCOPES[scope]

    @classmethod
    def check_reranker(
        cls,
        scope: str,
        reranker: str,
        *,
        mmr_lambda: float | None,
        center_node_uuid: str | None,
        filters: SearchFilters | None,
        cross_encoder_configured: bool,
    ) -> None:
        """Validate a reranker name and the arguments it needs."""
        if reranker not in cls.RERANKERS[scope]:
            raise InvalidRequestError(
                "Unsupported reranker for this scope.", "reranker"
            )
        if reranker == "mmr" and (mmr_lambda is None or not 0.0 <= mmr_lambda <= 1.0):
            raise InvalidRequestError(
                "mmr_lambda must be between 0 and 1.", "mmr_lambda"
            )
        if reranker == "node_distance" and not center_node_uuid:
            raise InvalidRequestError(
                "node_distance needs a center node.", "center_node_uuid"
            )
        if reranker == "episode_mentions" and not (
            filters is not None and filters.episode_uuids
        ):
            raise InvalidRequestError(
                "episode_mentions needs episode filters.", "filters"
            )
        if reranker == "cross_encoder" and not cross_encoder_configured:
            raise ConfigurationError("No cross encoder is configured.")

    @staticmethod
    def check_direction(direction: str) -> None:
        """Reject a traversal direction that is not out, in or both."""
        if direction not in {"out", "in", "both"}:
            raise InvalidRequestError("direction must be out, in or both.", "direction")

    @classmethod
    def check_modalities(cls, modalities: Sequence[Modality | str] | None) -> None:
        """Reject modality names that are not claim modalities."""
        if modalities is None:
            return
        allowed = {modality.value for modality in Modality}
        for modality in modalities:
            value = modality.value if isinstance(modality, Modality) else modality
            if value not in allowed:
                raise InvalidRequestError("Unsupported claim modality.", "modalities")

    @classmethod
    def check_subgraph(
        cls,
        seed_uuids: Sequence[str],
        depth: int,
        max_nodes: int,
        max_edges: int,
    ) -> None:
        """Check subgraph budgets before reading the projection."""
        if not 1 <= len(seed_uuids) <= 20:
            raise InvalidRequestError(
                "Supply between 1 and 20 seed nodes.", "seed_node_uuids"
            )
        if not 1 <= depth <= MAX_HOPS:
            raise InvalidRequestError("Depth must be between 1 and 3.", "depth")
        if not 1 <= max_nodes <= 500:
            raise InvalidRequestError(
                "max_nodes must be between 1 and 500.", "max_nodes"
            )
        if not 1 <= max_edges <= 1000:
            raise InvalidRequestError(
                "max_edges must be between 1 and 1000.", "max_edges"
            )
        if len(seed_uuids) > max_nodes:
            raise InvalidRequestError(
                "More seeds than the node budget.", "seed_node_uuids"
            )
