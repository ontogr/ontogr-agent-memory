"""Read ontology declarations from YAML or JSON text."""

import json
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ontogr_mem.errors import ConfigurationError


class EntityDeclaration(BaseModel):
    """An entity type as it is written in a declaration file.

    Attributes:
        label: Name of the entity type.
        description: Guidance used to choose this type during extraction.
        aliases: Other names that extraction maps to this type.
        parent: Label of the entity type that this type is a kind of.
        identity_attributes: Attributes that decide whether two nodes are one entity.
    """

    model_config = ConfigDict(extra="forbid")

    label: str
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    parent: str | None = None
    identity_attributes: list[str] = Field(default_factory=list)


class PatternDeclaration(BaseModel):
    """The source and target entity labels that a relation may connect.

    Attributes:
        source: Label of the source entity type.
        target: Label of the target entity type.
    """

    model_config = ConfigDict(extra="forbid")

    source: str
    target: str


class RelationDeclaration(BaseModel):
    """A relation type as it is written in a declaration file.

    Attributes:
        label: Upper snake case name of the relation.
        description: Guidance used to classify edges of this relation.
        aliases: Other names that extraction maps to this relation.
        kind: `single` holds one value per slot, `many` holds several, and
            `judged` lets the judgment step decide per slot.
        patterns: Entity label pairs that the relation may connect.
    """

    model_config = ConfigDict(extra="forbid")

    label: str
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    kind: Literal["single", "many", "judged"] = "many"
    patterns: list[PatternDeclaration] = Field(default_factory=list)


class OntologyDeclaration(BaseModel):
    """An ontology as it is written in a declaration file.

    Attributes:
        entities: Entity types, in file order.
        relations: Relation types, in file order.
    """

    model_config = ConfigDict(extra="forbid")

    entities: list[EntityDeclaration] = Field(default_factory=list)
    relations: list[RelationDeclaration] = Field(default_factory=list)


def parse_text(text: str, file_format: Literal["yaml", "json"]) -> object:
    """Parse YAML or JSON text into plain data.

    Raises:
        ConfigurationError: The text is not valid in the given format.
    """
    try:
        return yaml.safe_load(text) if file_format == "yaml" else json.loads(text)
    except (yaml.YAMLError, json.JSONDecodeError) as error:
        raise ConfigurationError(
            f"cannot read the {file_format} ontology", "ontology"
        ) from error


def declaration_from_data(data: object) -> OntologyDeclaration:
    """Build a declaration from parsed YAML or JSON data.

    Raises:
        ConfigurationError: The data does not match the declaration format, such as
            an unknown key or a missing label.
    """
    if not isinstance(data, dict):
        raise ConfigurationError(
            "an ontology file holds a mapping at the top level", "ontology"
        )
    try:
        return OntologyDeclaration.model_validate(data)
    except ValidationError as error:
        raise ConfigurationError(
            "the ontology file does not match the format", "ontology"
        ) from error
