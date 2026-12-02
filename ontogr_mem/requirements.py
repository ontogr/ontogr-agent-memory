"""Check optional package requirements before opening resources."""

from dataclasses import dataclass
from importlib.util import find_spec
from typing import Mapping

from ontogr_mem.errors import MissingExtraError
from ontogr_mem.inference.embedders import choose_provider
from ontogr_mem.settings import MemorySettings
from ontogr_mem.store_urls import GraphTarget, StateTarget


@dataclass(frozen=True, slots=True)
class Requirement:
    """Modules and features provided by one optional extra."""

    modules: tuple[str, ...]
    features: tuple[str, ...]


REQUIREMENTS: Mapping[str, Requirement] = {
    "falkordb": Requirement(("falkordb", "redis"), ("FalkorDB graph",)),
    "neo4j": Requirement(("neo4j",), ("Neo4j graph",)),
    "postgres": Requirement(("psycopg", "psycopg_pool"), ("PostgreSQL state store",)),
    "fastembed": Requirement(("fastembed",), ("local FastEmbed embedder",)),
    "mcp": Requirement(("fastmcp",), ("MCP server",)),
    "otel": Requirement(("opentelemetry",), ("OpenTelemetry",)),
    "gliner": Requirement(("gliner",), ("GLiNER extraction",)),
    "spacy": Requirement(("spacy",), ("spaCy extraction",)),
    "local": Requirement(
        ("falkordb", "redis", "fastembed", "fastmcp"), ("local development",)
    ),
}


@dataclass(frozen=True, slots=True)
class Preflight:
    """Report optional extras needed for an operation."""

    required: tuple[str, ...]
    missing: tuple[str, ...]

    def raise_for_missing(self, *, subcommand: str = "") -> None:
        """Raise an actionable error when an extra is missing."""
        if self.missing:
            features = tuple(
                feature
                for name in self.missing
                for feature in REQUIREMENTS[name].features
            )
            raise MissingExtraError(
                self.missing,
                features=features,
                needed=self.required,
                subcommand=subcommand,
            )


def check_requirements(
    *,
    graph: GraphTarget,
    state: StateTarget,
    embedding: MemorySettings | None,
    mcp: bool = False,
) -> Preflight:
    """Check required extras without importing optional packages."""
    required = [graph.backend]
    if state.backend == "postgres":
        required.append("postgres")
    if embedding is not None and choose_provider(embedding) == "fastembed":
        required.append("fastembed")
    if mcp:
        required.append("mcp")
    missing = []
    for name in required:
        try:
            present = all(
                find_spec(module) is not None for module in REQUIREMENTS[name].modules
            )
        except (ImportError, ValueError):
            present = False
        if not present:
            missing.append(name)
    return Preflight(tuple(required), tuple(missing))
