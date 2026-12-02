"""Build graph-backed storage ports for one Tenant."""

from ontogr_mem.graphstore.ontology_store import GraphOntologyStore
from ontogr_mem.graphstore.protocol import GraphStore
from ontogr_mem.graphstore.schemas import (
    ONTOLOGY,
    VECTOR,
)
from ontogr_mem.observability import Tracer
from ontogr_mem.tenant_stores import TenantStores
from ontogr_mem.vectorstore import VectorStore
from ontogr_mem.vectorstore.graph.falkordb import FalkorDBVectorBackend
from ontogr_mem.vectorstore.graph.neo4j import Neo4jVectorBackend
from ontogr_mem.vectorstore.source import EmbedderSource


async def graph_stores(
    store: GraphStore,
    tenant_id: str,
    embedder: EmbedderSource,
    *,
    tenant_keyed: bool,
    tracer: Tracer | None = None,
) -> TenantStores:
    """Open the tenant schema and bind the graph adapters to it."""
    handle = await store.open(
        tenant_id,
        [ONTOLOGY, VECTOR],
    )

    vector_backend = (
        Neo4jVectorBackend(store, handle)
        if tenant_keyed
        else FalkorDBVectorBackend(store, handle)
    )
    vectors = VectorStore(vector_backend, embedder, tracer=tracer)
    return TenantStores(
        tenant_id=tenant_id,
        ontology_store=GraphOntologyStore(store, handle, tenant_keyed=tenant_keyed),
        vectors=vectors,
    )
