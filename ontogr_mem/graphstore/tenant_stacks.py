"""Build graph-backed storage ports for one Tenant."""

from ontogr_mem.graphstore.ontology_store import GraphOntologyStore
from ontogr_mem.graphstore.protocol import GraphStore
from ontogr_mem.graphstore.schemas import ONTOLOGY
from ontogr_mem.tenant_stores import TenantStores


async def graph_stores(
    store: GraphStore,
    tenant_id: str,
    *,
    tenant_keyed: bool,
) -> TenantStores:
    """Open the tenant schema and bind the graph adapters to it."""
    handle = await store.open(tenant_id, [ONTOLOGY])
    return TenantStores(
        tenant_id=tenant_id,
        ontology_store=GraphOntologyStore(store, handle, tenant_keyed=tenant_keyed),
    )
