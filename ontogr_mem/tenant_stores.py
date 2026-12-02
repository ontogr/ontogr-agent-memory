"""Storage ports bound to one tenant."""

from dataclasses import dataclass

from ontogr_mem.ontology.ontology_store import OntologyStore
from ontogr_mem.vectorstore.vector_store import VectorStore


@dataclass(slots=True)
class TenantStores:
    """The ports that read and write one tenant's memory."""

    tenant_id: str
    ontology_store: OntologyStore
    vectors: VectorStore
