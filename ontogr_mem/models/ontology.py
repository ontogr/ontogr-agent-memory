"""Public models for graph ontologies."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EntityProperty(BaseModel):
    """A typed property of an entity or edge type.

    Attributes:
        name: Property name.
        description: Guidance for extraction.
        type: Value type of the property.
        shared: Whether the same value on two nodes is not a merge signal.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    type: Literal["text", "int", "float", "boolean"] = "text"
    shared: bool = False


class EntityType(BaseModel):
    """A custom entity type.

    Attributes:
        name: Name of the type.
        description: Guidance used to choose this type during extraction.
        properties: Properties extracted for nodes of this type.
        identity_properties: Names that decide whether two nodes are one entity.
        aliases: Other names that extraction maps to this type.
        parent: Name of the entity type that this type is a kind of, if any.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    properties: list[EntityProperty] = Field(default_factory=list)
    identity_properties: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    parent: str | None = None


class EdgeSourceTarget(BaseModel):
    """An allowed source and target pair for an edge type.

    Attributes:
        source: Name of the source entity type.
        target: Name of the target entity type.
    """

    model_config = ConfigDict(extra="forbid")

    source: str | None = None
    target: str | None = None


class EdgeType(BaseModel):
    """A custom edge type.

    Attributes:
        name: Upper snake case name of the type.
        description: Guidance used to classify edges of this type.
        properties: Properties extracted for edges of this type.
        source_targets: Entity type pairs the edge may connect.
        cardinality: Whether a slot of this type holds one or many values.
        aliases: Other names that extraction maps to this predicate.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    properties: list[EntityProperty] = Field(default_factory=list)
    source_targets: list[EdgeSourceTarget] = Field(default_factory=list)
    cardinality: Literal["single", "multi"] | None = None
    aliases: list[str] = Field(default_factory=list)


class Ontology(BaseModel):
    """The custom types that apply to a graph.

    Attributes:
        entity_types: Custom entity types in scope.
        edge_types: Custom edge types in scope.
        inherited: Whether the graph uses an inherited ontology.
        version: Version of the stored setting that holds this ontology. It
            changes on every write to the tenant default or a graph override,
            and 0 means that no ontology is stored.
    """

    model_config = ConfigDict(extra="forbid")

    entity_types: list[EntityType] = Field(default_factory=list)
    edge_types: list[EdgeType] = Field(default_factory=list)
    inherited: bool = False
    version: int = 0

    @classmethod
    def default(cls) -> "Ontology":
        """Return a copy of the default ontology that ships with the package.

        The default is not stored by itself. Pass its types to the ontology API to
        apply it.
        """
        # The loader imports this module, so the import waits until the method runs.
        from ontogr_mem.ontology_files.loader import packaged_default  # noqa: PLC0415

        return packaged_default().model_copy(deep=True)
