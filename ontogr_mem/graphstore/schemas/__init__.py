"""Registry of schema parts declared by graph storage and memory components."""

from ontogr_mem.graphstore.indices import RangeIndex, SchemaPart
from ontogr_mem.graphstore.schemas.kernel import KERNEL
from ontogr_mem.ontology import schema as ontology_schema
from ontogr_mem.vectorstore.schema import VECTOR


def _part(
    name: str,
    labels: tuple[str, ...],
    ranges: tuple[tuple[str, str, bool], ...],
    requires: tuple[str, ...],
) -> SchemaPart:
    """Build a graphstore schema part from a component declaration."""
    return SchemaPart(
        name=name,
        labels=labels,
        ranges=tuple(RangeIndex(label, prop, edge) for label, prop, edge in ranges),
        requires=requires,
    )


ONTOLOGY = _part(
    ontology_schema.SCHEMA_NAME,
    ontology_schema.LABELS,
    ontology_schema.RANGES,
    ontology_schema.REQUIRES,
)

ALL: tuple[SchemaPart, ...] = (
    KERNEL,
    ONTOLOGY,
)


__all__ = [
    "ALL",
    "KERNEL",
    "ONTOLOGY",
    "VECTOR",
]
