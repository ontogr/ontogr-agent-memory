"""Ontology namespace: read and replace the tenant's default types."""

from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.ontology import EdgeType, EntityType, Ontology
from ontogr_mem.ontology import OntologyService


class Ontologies:
    """Read and replace the tenant's default ontology."""

    def __init__(self, tenant: str, *, service: OntologyService) -> None:
        """Bind the namespace to its tenant and ontology service."""
        self._key = GraphKey(tenant, "")
        self._service = service

    async def get_default(self) -> Ontology:
        """Return the tenant default or an empty ontology."""
        return await self._service.get(self._key)

    async def set_default(
        self, *, entity_types: list[EntityType], edge_types: list[EdgeType]
    ) -> Ontology:
        """Replace the entire tenant default."""
        value = self._service.validate(entity_types=entity_types, edge_types=edge_types)
        await self._service.replace_default(self._key.tenant, value)
        return value
