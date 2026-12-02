"""Widen node label filters to the entity types that extend the named types."""

from ontogr_mem.memory_store.ports import MemoryStore
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.ontology import Ontology
from ontogr_mem.models.search import SearchFilters
from ontogr_mem.ontology.service import OntologyService


async def expand_node_labels(
    memory_store: MemoryStore, key: GraphKey, filters: SearchFilters | None
) -> SearchFilters | None:
    """Return the filters with every descendant of a named node label added.

    A node of a child type matches a filter on its parent type, so a filter on
    `Person` also matches `Employee` when `Employee` has `parent: Person`.
    """
    if filters is None or not filters.node_labels:
        return filters
    ontology = await OntologyService(memory_store).get(key)
    labels = _with_descendants(ontology, filters.node_labels)
    return filters.model_copy(update={"node_labels": labels})


def _with_descendants(ontology: Ontology, names: list[str]) -> list[str]:
    """Return the names plus the types that have one of them as an ancestor."""
    parents = {item.name: item.parent for item in ontology.entity_types}
    requested = set(names)
    descendants: list[str] = []
    for name, parent in parents.items():
        current = parent
        while current is not None:
            if current in requested:
                descendants.append(name)
                break
            current = parents.get(current)
    return list(dict.fromkeys([*names, *descendants]))
