"""Read ontology declarations from OWL classes and properties in Turtle."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.ontology_files.mapping import (
    EntityDeclaration,
    OntologyDeclaration,
    PatternDeclaration,
    RelationDeclaration,
)


if TYPE_CHECKING:
    from rdflib import Graph, URIRef


def declaration_from_turtle(text: str) -> OntologyDeclaration:
    """Read OWL classes and object properties from Turtle text.

    Each class becomes an entity type with its first named superclass as parent.
    Each object property becomes a relation with its domain and range as patterns.
    A functional property is `single`, and every other property is `many`.

    Raises:
        ConfigurationError: The text is not Turtle, or it uses a deprecated class or
            property, or a symmetric property, which the ontology cannot store.
    """
    # rdflib is loaded here so that importing this module does not need it.
    from rdflib import Graph, Literal, URIRef  # noqa: PLC0415
    from rdflib.namespace import OWL, RDF, RDFS, SKOS  # noqa: PLC0415

    def label(graph: Graph, iri: URIRef, *, property_label: bool = False) -> str:
        labels = sorted(
            str(value)
            for value in graph.objects(iri, RDFS.label)
            if isinstance(value, Literal)
        )
        value = labels[0] if labels else re.split(r"[#/]", str(iri))[-1]
        value = re.sub(r"\s+", "_", value.strip())
        if property_label:
            value = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", value).upper()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value):
            raise ConfigurationError("cannot make a label from the IRI", str(iri))
        return value

    def description_and_aliases(graph: Graph, iri: URIRef) -> tuple[str, list[str]]:
        comments = sorted(
            str(value)
            for value in graph.objects(iri, RDFS.comment)
            if isinstance(value, Literal)
        )
        definitions = sorted(
            str(value)
            for value in graph.objects(iri, SKOS.definition)
            if isinstance(value, Literal)
        )
        aliases = sorted(
            {
                str(value).strip()
                for value in graph.objects(iri, SKOS.altLabel)
                if isinstance(value, Literal)
            }
        )
        return (comments or definitions or [""])[0], aliases

    def is_deprecated(graph: Graph, iri: URIRef) -> bool:
        return any(
            isinstance(value, Literal) and value.toPython() is True
            for value in graph.objects(iri, OWL.deprecated)
        )

    graph = Graph()
    try:
        graph.parse(data=text, format="turtle")
    except (SyntaxError, ValueError) as error:
        raise ConfigurationError(
            "cannot read the Turtle ontology", "ontology"
        ) from error
    classes = {
        subject
        for kind in (OWL.Class, RDFS.Class)
        for subject in graph.subjects(RDF.type, kind)
        if isinstance(subject, URIRef)
    }
    entity_labels = {iri: label(graph, iri) for iri in classes}
    entities = []
    for iri in sorted(entity_labels, key=str):
        name = entity_labels[iri]
        if is_deprecated(graph, iri):
            raise ConfigurationError("deprecated classes are not supported", name)
        description, aliases = description_and_aliases(graph, iri)
        parents = sorted(
            entity_labels[parent]
            for parent in graph.objects(iri, RDFS.subClassOf)
            if isinstance(parent, URIRef) and parent in classes
        )
        entities.append(
            EntityDeclaration(
                label=name,
                description=description,
                aliases=aliases,
                parent=parents[0] if parents else None,
            )
        )
    properties = sorted(
        {
            subject
            for subject in graph.subjects(RDF.type, OWL.ObjectProperty)
            if isinstance(subject, URIRef)
        },
        key=str,
    )
    relations = []
    for iri in properties:
        name = label(graph, iri, property_label=True)
        if is_deprecated(graph, iri):
            raise ConfigurationError("deprecated properties are not supported", name)
        if (iri, RDF.type, OWL.SymmetricProperty) in graph:
            raise ConfigurationError("symmetric properties are not supported", name)
        description, aliases = description_and_aliases(graph, iri)
        patterns = [
            PatternDeclaration(
                source=entity_labels[source], target=entity_labels[target]
            )
            for source in graph.objects(iri, RDFS.domain)
            if isinstance(source, URIRef) and source in classes
            for target in graph.objects(iri, RDFS.range)
            if isinstance(target, URIRef) and target in classes
        ]
        relations.append(
            RelationDeclaration(
                label=name,
                description=description,
                aliases=aliases,
                kind="single"
                if (iri, RDF.type, OWL.FunctionalProperty) in graph
                else "many",
                patterns=patterns,
            )
        )
    return OntologyDeclaration(entities=entities, relations=relations)
