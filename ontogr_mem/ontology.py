"""Validate and store the ontology that applies to a tenant or graph."""

import re
from datetime import UTC, datetime

from ontogr_mem.derivation.apply import SlotFactRefresher
from ontogr_mem.errors import ConfigurationError, InvalidRequestError
from ontogr_mem.ingestion.lease import GraphWriterLease
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import METADATA_KEY_PATTERN, GraphKey
from ontogr_mem.models.ontology import EdgeType, EntityProperty, EntityType, Ontology
from ontogr_mem.projection.ports import Projection
from ontogr_mem.projection.projector import OutboxProjector
from ontogr_mem.projection.records import OutboxBatch


_EDGE_NAME = re.compile(r"^[A-Z][A-Z0-9_]{0,49}$")
_RESERVED_PROPERTIES = frozenset(
    {"uuid", "name", "graph_id", "name_embedding", "summary", "created_at"}
)
_MAX_TYPES = 50
_MAX_PROPERTIES = 10
_MAX_SOURCE_TARGETS = 100


class OntologyValidator:
    """Check that ontology types and property schemas are internally consistent."""

    def validate(
        self, *, entity_types: list[EntityType], edge_types: list[EdgeType]
    ) -> Ontology:
        """Validate that types and their property schemas are internally consistent.

        Args:
            entity_types: Entity types declared by the caller.
            edge_types: Edge types declared by the caller.

        Returns:
            The accepted ontology with the caller's types.

        Raises:
            InvalidRequestError: A type name or property schema is invalid.
        """
        self._check_type_names(entity_types, edge_types)
        self._check_aliases(entity_types, edge_types)
        self._check_parents(entity_types)
        for item in [*entity_types, *edge_types]:
            names = self._check_properties(item.properties)
            if isinstance(item, EntityType):
                declared = "identity_properties" in item.model_fields_set
                if declared and not item.identity_properties:
                    raise InvalidRequestError(
                        "Identity properties must not be empty when supplied.",
                        "identity_properties",
                    )
                if not set(item.identity_properties) <= names:
                    raise InvalidRequestError(
                        "Declare every identity property on its entity type.",
                        "entity_types",
                    )
            elif len(item.source_targets) > _MAX_SOURCE_TARGETS:
                raise InvalidRequestError(
                    f"Declare at most {_MAX_SOURCE_TARGETS} source target pairs.",
                    "source_targets",
                )
        self._check_source_targets(entity_types, edge_types)
        return Ontology(entity_types=entity_types, edge_types=edge_types)

    def _check_type_names(
        self, entity_types: list[EntityType], edge_types: list[EdgeType]
    ) -> None:
        """Reject too many types, duplicate names and malformed edge names."""
        if len(entity_types) > _MAX_TYPES or len(edge_types) > _MAX_TYPES:
            raise InvalidRequestError(
                f"Declare at most {_MAX_TYPES} types of each kind.", "ontology"
            )
        entity_names = {item.name for item in entity_types}
        edge_names = {item.name for item in edge_types}
        if len(entity_names) != len(entity_types) or len(edge_names) != len(edge_types):
            raise InvalidRequestError("Ontology type names must be unique.", "ontology")
        if any(not _EDGE_NAME.fullmatch(name) for name in edge_names):
            raise InvalidRequestError(
                "Use upper snake case for edge types.", "edge_types"
            )
        if any(not METADATA_KEY_PATTERN.fullmatch(name) for name in entity_names):
            raise InvalidRequestError("Invalid entity type name.", "entity_types")

    def _check_aliases(
        self, entity_types: list[EntityType], edge_types: list[EdgeType]
    ) -> None:
        """Reject aliases that are malformed or that reuse a name of the same kind."""
        for items, pattern in (
            (entity_types, METADATA_KEY_PATTERN),
            (edge_types, _EDGE_NAME),
        ):
            taken = {item.name for item in items}
            for item in items:
                for alias in item.aliases:
                    if not pattern.fullmatch(alias):
                        raise InvalidRequestError("Invalid alias name.", "ontology")
                    if alias in taken:
                        raise InvalidRequestError(
                            "Ontology names and aliases must be unique.", "ontology"
                        )
                    taken.add(alias)

    @staticmethod
    def _check_parents(entity_types: list[EntityType]) -> None:
        """Reject parents that are not declared types and parent cycles."""
        parents = {item.name: item.parent for item in entity_types}
        for item in entity_types:
            if item.parent is not None and item.parent not in parents:
                raise InvalidRequestError(
                    "A parent must name a declared entity type.", "entity_types"
                )
        for item in entity_types:
            visited = {item.name}
            current = item.parent
            while current is not None:
                if current in visited:
                    raise InvalidRequestError(
                        "Entity type parents must not form a cycle.", "entity_types"
                    )
                visited.add(current)
                current = parents[current]

    def _check_properties(self, properties: list[EntityProperty]) -> set[str]:
        """Return valid property names, rejecting reserved and duplicate names."""
        names = {item.name for item in properties}
        if len(names) != len(properties) or any(
            not METADATA_KEY_PATTERN.fullmatch(name) for name in names
        ):
            raise InvalidRequestError("Invalid or duplicate property name.", "ontology")
        if names & _RESERVED_PROPERTIES:
            raise InvalidRequestError(
                "Reserved property names cannot be declared.", "properties"
            )
        if len(properties) > _MAX_PROPERTIES:
            raise InvalidRequestError(
                f"Declare at most {_MAX_PROPERTIES} properties per type.", "properties"
            )
        return names

    def _check_source_targets(
        self, entity_types: list[EntityType], edge_types: list[EdgeType]
    ) -> None:
        """Reject edges whose endpoints name undeclared entity types."""
        allowed = {item.name for item in entity_types} | {"Entity", "User"}
        for edge in edge_types:
            if any(
                item.source not in allowed
                and item.source is not None
                or item.target not in allowed
                and item.target is not None
                for item in edge.source_targets
            ):
                raise InvalidRequestError(
                    "Unknown source or target entity type.", "edge_types"
                )


class OntologyService:
    """Read and replace the ontology that applies to a tenant or graph."""

    def __init__(
        self,
        memory_store: MemoryStore,
        projection: Projection | None = None,
        *,
        validator: OntologyValidator | None = None,
    ) -> None:
        """Bind ontology work to a memory store and its optional graph projection."""
        self._memory_store = memory_store
        self._projection = projection
        self._validator = validator or OntologyValidator()

    def validate(
        self, *, entity_types: list[EntityType], edge_types: list[EdgeType]
    ) -> Ontology:
        """Validate a replacement ontology before it is stored."""
        return self._validator.validate(
            entity_types=entity_types, edge_types=edge_types
        )

    def read(self, transaction: MemoryStoreTransaction, key: GraphKey) -> Ontology:
        """Return the closest ontology that applies to the supplied graph."""
        if key.graph_uuid:
            local = transaction.get_setting(key.tenant, key.graph_uuid, "ontology")
            if local is not None:
                return Ontology.model_validate(local).model_copy(
                    update={"inherited": False}
                )
        default = transaction.get_setting(key.tenant, "", "ontology")
        if default is None:
            return Ontology()
        stored = Ontology.model_validate(default)
        if key.graph_uuid and not (stored.entity_types or stored.edge_types):
            return Ontology()
        return stored.model_copy(update={"inherited": bool(key.graph_uuid)})

    async def get(self, key: GraphKey) -> Ontology:
        """Read the ontology that applies to one key in a single transaction."""
        return await self._memory_store.read(
            lambda transaction: self.read(transaction, key)
        )

    @staticmethod
    def _next_version(transaction: MemoryStoreTransaction, tenant: str) -> int:
        """Advance the tenant's ontology counter and return the new value.

        The counter is shared by the tenant default and every graph override and
        never goes back, even when an override is cleared. Each version number
        therefore names one write in the tenant, so two different ontologies
        never carry the same number.
        """
        row = transaction.get_setting(tenant, "", "ontology_version")
        version = (row["value"] if row else 0) + 1
        transaction.put_setting(tenant, "", "ontology_version", {"value": version})
        return version

    def _store(
        self, transaction: MemoryStoreTransaction, key: GraphKey, ontology: Ontology
    ) -> Ontology:
        """Store a complete ontology, clearing an empty graph override.

        An empty tenant default is kept so that its version stays readable.

        Returns the ontology as stored, carrying its new version.
        """
        stored = ontology.model_copy(
            update={"version": self._next_version(transaction, key.tenant)}
        )
        if stored.entity_types or stored.edge_types or not key.graph_uuid:
            transaction.put_setting(
                key.tenant, key.graph_uuid, "ontology", stored.model_dump(mode="json")
            )
        else:
            transaction.delete_setting(key.tenant, key.graph_uuid, "ontology")
        return stored

    async def replace(self, key: GraphKey, ontology: Ontology) -> Ontology:
        """Store a graph ontology and recompute slots whose cardinality changed.

        Args:
            key: Graph whose ontology is replaced.
            ontology: Validated replacement ontology.

        Returns:
            The stored ontology after the replacement.

        Raises:
            ConfigurationError: Existing facts need rederiving without a projection.
        """

        def commit(transaction: MemoryStoreTransaction) -> Ontology:
            lease.require_current(transaction)
            before = {
                edge.name: edge.cardinality
                for edge in self.read(transaction, key).edge_types
            }
            self._store(transaction, key, ontology)
            result = self.read(transaction, key)
            after = {edge.name: edge.cardinality for edge in result.edge_types}
            changed = {
                name
                for name in before.keys() | after.keys()
                if before.get(name) != after.get(name)
            }
            slots = transaction.slots_of_graph(key.graph_uuid) if changed else []
            if self._projection is None and any(
                predicate in changed for _, predicate in slots
            ):
                raise ConfigurationError(
                    "A projection is required to change existing facts."
                )
            now = datetime.now(UTC)
            batch = OutboxBatch(transaction, key.graph_uuid)
            for subject, predicate in slots:
                if predicate in changed:
                    for fact in SlotFactRefresher().rederive_slot(
                        transaction, key, subject, predicate, now=now
                    ):
                        batch.fact(fact)
            batch.append("")
            transaction.bump_graph_version(key.graph_uuid)
            return result

        lease = GraphWriterLease(self._memory_store, key.graph_uuid)
        async with lease:
            result = await self._memory_store.write(commit)
            if self._projection is not None:
                await OutboxProjector(self._memory_store, self._projection).project(
                    key, require_writer=lease.require_current
                )
            return result

    async def replace_default(self, tenant: str, ontology: Ontology) -> Ontology:
        """Replace the tenant default ontology used by graphs without an override.

        Returns:
            The stored default, carrying its new version.
        """
        key = GraphKey(tenant, "")

        def commit(transaction: MemoryStoreTransaction) -> Ontology:
            return self._store(transaction, key, ontology)

        return await self._memory_store.write(commit)
