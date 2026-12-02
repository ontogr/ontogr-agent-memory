"""Load an ontology from a declaration file or from Pydantic model classes."""

from collections.abc import Sequence
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ontogr_mem.errors import ConfigurationError, InvalidRequestError
from ontogr_mem.models.ontology import (
    EdgeSourceTarget,
    EdgeType,
    EntityProperty,
    EntityType,
    Ontology,
)
from ontogr_mem.ontology import OntologyValidator
from ontogr_mem.ontology_files.mapping import (
    EntityDeclaration,
    OntologyDeclaration,
    RelationDeclaration,
    declaration_from_data,
    parse_text,
)
from ontogr_mem.ontology_files.pydantic_models import declaration_from_models
from ontogr_mem.ontology_files.turtle import declaration_from_turtle


_SUFFIXES: dict[str, Literal["yaml", "json", "turtle"]] = {
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".ttl": "turtle",
}


def _entity_type(entity: EntityDeclaration) -> EntityType:
    data: dict[str, object] = {
        "name": entity.label,
        "description": entity.description or None,
        "aliases": entity.aliases,
        "parent": entity.parent,
        # Identity values are compared as normalized text, so each identity
        # attribute is a text property of its entity type.
        "properties": [
            EntityProperty(name=name, type="text")
            for name in entity.identity_attributes
        ],
    }
    # An explicit empty identity list is rejected by the validator, so the key is
    # left out when the file declares no identity attributes.
    if entity.identity_attributes:
        data["identity_properties"] = entity.identity_attributes
    return EntityType.model_validate(data)


def _edge_type(relation: RelationDeclaration) -> EdgeType:
    # A judged relation has no fixed cardinality, so the judgment step decides
    # the number of values per slot.
    cardinality: Literal["single", "multi"] | None = None
    if relation.kind == "single":
        cardinality = "single"
    elif relation.kind == "many":
        cardinality = "multi"
    return EdgeType(
        name=relation.label,
        description=relation.description or None,
        aliases=relation.aliases,
        source_targets=[
            EdgeSourceTarget(source=pattern.source, target=pattern.target)
            for pattern in relation.patterns
        ],
        cardinality=cardinality,
    )


def _from_declaration(
    declaration: OntologyDeclaration, validator: OntologyValidator
) -> Ontology:
    """Map a declaration to an ontology and check it with the validator.

    Raises:
        ConfigurationError: The declaration breaks an ontology rule.
    """
    try:
        return validator.validate(
            entity_types=[_entity_type(entity) for entity in declaration.entities],
            edge_types=[_edge_type(relation) for relation in declaration.relations],
        )
    except InvalidRequestError as error:
        raise ConfigurationError(error.message, error.param) from error


def _read_file(path: Path) -> OntologyDeclaration:
    """Read a declaration file, choosing the parser by its suffix.

    Raises:
        ConfigurationError: The suffix is unsupported, or the file cannot be read or
            parsed.
    """
    file_format = _SUFFIXES.get(path.suffix.lower())
    if file_format is None:
        raise ConfigurationError("unsupported ontology file type", path.name)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ConfigurationError("cannot read the ontology file", str(path)) from error
    if file_format == "turtle":
        return declaration_from_turtle(text)
    return declaration_from_data(parse_text(text, file_format))


@cache
def packaged_default() -> Ontology:
    """Return the default ontology that ships with the package, parsed once."""
    text = (
        files("ontogr_mem.ontology_files")
        .joinpath("default.yaml")
        .read_text(encoding="utf-8")
    )
    declaration = declaration_from_data(parse_text(text, "yaml"))
    return _from_declaration(declaration, OntologyValidator())


class OntologyLoader:
    """Load ontologies from declaration files and Pydantic model classes."""

    def __init__(self, validator: OntologyValidator | None = None) -> None:
        """Use the given validator, or the standard ontology validator."""
        self._validator = validator or OntologyValidator()

    def load(self, source: Path | Sequence[type[BaseModel]]) -> Ontology:
        """Load an ontology from a file path or from model classes.

        A file suffix selects the parser: `.yaml` and `.yml` read YAML, `.json`
        reads JSON, and `.ttl` reads OWL classes and object properties in Turtle.

        Args:
            source: A declaration file, or Pydantic model classes whose fields
                refer to one another.

        Returns:
            The ontology with its entity and edge types.

        Raises:
            ConfigurationError: The source cannot be read, does not match its
                format, or breaks an ontology rule such as a type limit.
        """
        if isinstance(source, Path):
            declaration = _read_file(source)
        else:
            declaration = declaration_from_models(source)
        return _from_declaration(declaration, self._validator)
