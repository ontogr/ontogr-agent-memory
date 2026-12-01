"""Built-in entity and edge types and the ontology used during ingestion."""

from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.ontology import EdgeSourceTarget, EdgeType, EntityType, Ontology


_USER_ENTITY_TYPE = EntityType(
    name="User",
    description="The user of this graph, identified by their role in messages.",
)
_DEFAULT_ENTITY_TYPES = (
    _USER_ENTITY_TYPE,
    EntityType(
        name="Assistant",
        description="The assistant in the conversation. There is only one assistant.",
    ),
    EntityType(
        name="Preference",
        description="A choice, opinion or selection expressed by the user.",
    ),
    EntityType(
        name="Location",
        description="A physical or virtual place where activities occur.",
    ),
    EntityType(
        name="Event",
        description="A time-bound activity, occurrence or experience.",
    ),
    EntityType(
        name="Object",
        description="A physical item, tool, device or possession.",
    ),
    EntityType(
        name="Topic",
        description="A subject of conversation, interest or knowledge domain.",
    ),
    EntityType(
        name="Organization",
        description="A company, institution, group or formal entity.",
    ),
    EntityType(
        name="Document",
        description="Information content in various forms.",
    ),
)
_DEFAULT_EDGE_TYPES = (
    EdgeType(
        name="LOCATED_AT",
        description="An entity exists or occurs at a specific location.",
        source_targets=[EdgeSourceTarget(source=None, target="Location")],
    ),
    EdgeType(
        name="OCCURRED_AT",
        description="An event happened at a specific time or place.",
        source_targets=[EdgeSourceTarget(source="Event", target=None)],
    ),
)


class OntologyResolver:
    """Resolve the stored and built-in types that apply to one graph."""

    def resolve(self, transaction: MemoryStoreTransaction, key: GraphKey) -> Ontology:
        """Return the graph types with user graph defaults added where missing.

        A graph override replaces the tenant types. User graphs also get the
        built-in types unless the user disabled them; `User` always remains.
        """
        setting = None
        if key.graph_uuid:
            setting = transaction.get_setting(key.tenant, key.graph_uuid, "ontology")
        if setting is None:
            setting = transaction.get_setting(key.tenant, "", "ontology")
        configured = Ontology.model_validate(setting) if setting else Ontology()
        entity_types = [item.model_copy(deep=True) for item in configured.entity_types]
        edge_types = [item.model_copy(deep=True) for item in configured.edge_types]

        graph = (
            transaction.get_graph(key.tenant, key.graph_uuid)
            if key.graph_uuid
            else None
        )
        if graph is not None and graph.user_uuid is not None:
            user = transaction.get_user(key.tenant, graph.user_uuid)
            disabled = user is not None and user.disable_default_ontology
            defaults = (_USER_ENTITY_TYPE,) if disabled else _DEFAULT_ENTITY_TYPES
            known = {item.name for item in entity_types}
            entity_types.extend(
                item.model_copy(deep=True)
                for item in defaults
                if item.name not in known
            )
            if not disabled:
                known_edges = {item.name for item in edge_types}
                edge_types.extend(
                    item.model_copy(deep=True)
                    for item in _DEFAULT_EDGE_TYPES
                    if item.name not in known_edges
                )
        return Ontology(
            entity_types=entity_types,
            edge_types=edge_types,
            version=configured.version,
        )

    async def effective(self, memory_store: MemoryStore, key: GraphKey) -> Ontology:
        """Resolve the effective ontology in one memory store transaction."""
        return await memory_store.read(
            lambda transaction: self.resolve(transaction, key)
        )
