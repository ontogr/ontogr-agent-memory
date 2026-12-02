"""Tests for loading ontologies from files and Pydantic model classes."""

import json
from importlib.resources import files
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.models.ontology import Ontology
from ontogr_mem.ontology_files import OntologyLoader


DECLARATION = {
    "entities": [
        {
            "label": "Person",
            "description": "A human being.",
            "aliases": ["Individual"],
            "identity_attributes": ["email"],
        },
        {"label": "Employer", "parent": "Organization"},
        {"label": "Organization"},
    ],
    "relations": [
        {
            "label": "WORKS_AT",
            "aliases": ["EMPLOYED_BY"],
            "kind": "single",
            "patterns": [{"source": "Person", "target": "Organization"}],
        },
        {
            "label": "KNOWS",
            "patterns": [{"source": "Person", "target": "Person"}],
        },
        {
            "label": "PREFERS",
            "kind": "judged",
            "patterns": [{"source": "Person", "target": "Organization"}],
        },
    ],
}

TURTLE = """
@prefix ex: <http://example.org/onto#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .

ex:Person a owl:Class ;
    rdfs:comment "A human being." ;
    skos:altLabel "Individual" .
ex:Organization a owl:Class .
ex:Employer a owl:Class ;
    rdfs:subClassOf ex:Organization .
ex:WORKS_AT a owl:ObjectProperty, owl:FunctionalProperty ;
    rdfs:domain ex:Person ;
    rdfs:range ex:Organization ;
    skos:altLabel "EMPLOYED_BY" .
ex:KNOWS a owl:ObjectProperty ;
    rdfs:domain ex:Person ;
    rdfs:range ex:Person .
"""


class Organization(BaseModel):
    """A company or other formal group."""


class Person(BaseModel):
    """A human being."""

    employer: Organization | None = None


class Employee(Person):
    """A person with a job."""


def _shape(ontology: Ontology) -> dict[str, object]:
    """Describe the names, links and cardinality of an ontology."""
    return {
        "entities": [
            (item.name, item.aliases, item.parent) for item in ontology.entity_types
        ],
        "edges": [
            (
                item.name,
                item.aliases,
                item.cardinality,
                [(pair.source, pair.target) for pair in item.source_targets],
            )
            for item in ontology.edge_types
        ],
    }


EXPECTED_SHAPE = {
    "entities": [
        ("Person", ["Individual"], None),
        ("Employer", [], "Organization"),
        ("Organization", [], None),
    ],
    "edges": [
        ("WORKS_AT", ["EMPLOYED_BY"], "single", [("Person", "Organization")]),
        ("KNOWS", [], "multi", [("Person", "Person")]),
        ("PREFERS", [], None, [("Person", "Organization")]),
    ],
}


def _write(tmp_path: Path, name: str, text: str) -> Path:
    """Write text to a file in the test directory and return its path."""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _entities_with_labels(count: int) -> dict[str, object]:
    """Return a declaration with the given number of entity types and no edges."""
    return {"entities": [{"label": f"Type{index}"} for index in range(count)]}


def _edges_with_labels(count: int) -> dict[str, object]:
    """Return a declaration with the given number of edge types and no entities."""
    return {
        "relations": [
            {"label": f"EDGE_{index}", "patterns": []} for index in range(count)
        ]
    }


class TestOntologyLoaderFormats:
    """Check that each supported source yields the same ontology."""

    @pytest.mark.parametrize(
        ("name", "text"),
        [
            ("ontology.yaml", yaml.safe_dump(DECLARATION, sort_keys=False)),
            ("ontology.yml", yaml.safe_dump(DECLARATION, sort_keys=False)),
            ("ontology.json", json.dumps(DECLARATION)),
        ],
        ids=["yaml", "yml", "json"],
    )
    def test_structured_file_loads_declared_types(
        self, tmp_path: Path, name: str, text: str
    ) -> None:
        """A YAML or JSON file yields the declared entity and edge types."""
        ontology = OntologyLoader().load(_write(tmp_path, name, text))

        assert _shape(ontology) == EXPECTED_SHAPE

    def test_identity_attributes_become_text_properties(self, tmp_path: Path) -> None:
        """Each identity attribute is a text property and an identity property."""
        ontology = OntologyLoader().load(
            _write(tmp_path, "ontology.yaml", yaml.safe_dump(DECLARATION))
        )

        person = ontology.entity_types[0]
        assert person.identity_properties == ["email"]
        assert [(item.name, item.type) for item in person.properties] == [
            ("email", "text")
        ]

    def test_turtle_file_loads_classes_and_properties(self, tmp_path: Path) -> None:
        """Turtle classes and object properties map to entity and edge types."""
        ontology = OntologyLoader().load(_write(tmp_path, "ontology.ttl", TURTLE))

        assert _shape(ontology) == {
            "entities": [
                ("Employer", [], "Organization"),
                ("Organization", [], None),
                ("Person", ["Individual"], None),
            ],
            "edges": [
                ("KNOWS", [], "multi", [("Person", "Person")]),
                (
                    "WORKS_AT",
                    ["EMPLOYED_BY"],
                    "single",
                    [("Person", "Organization")],
                ),
            ],
        }

    def test_model_classes_load_inheritance_and_fields(self) -> None:
        """Model classes give entity types, parents and relations from fields."""
        ontology = OntologyLoader().load([Organization, Person, Employee])

        entities = {item.name: item for item in ontology.entity_types}
        assert entities["Employee"].parent == "Person"
        assert entities["Person"].description == "A human being."
        edges = {item.name: item for item in ontology.edge_types}
        assert edges["EMPLOYER"].cardinality == "multi"
        assert [
            (pair.source, pair.target) for pair in edges["EMPLOYER"].source_targets
        ] == [("Person", "Organization")]

    def test_unsupported_file_type_is_a_configuration_error(
        self, tmp_path: Path
    ) -> None:
        """A file with another suffix is refused before it is read."""
        path = _write(tmp_path, "ontology.toml", "")

        with pytest.raises(ConfigurationError):
            OntologyLoader().load(path)

    @pytest.mark.parametrize(
        "field",
        ["symmetric", "deprecated", "renamed_from", "merged_into"],
    )
    def test_fields_the_ontology_cannot_store_are_refused(
        self, tmp_path: Path, field: str
    ) -> None:
        """A relation with a field the new model lacks is a configuration error."""
        declaration = {
            "relations": [
                {
                    "label": "KNOWS",
                    field: True if field in {"symmetric", "deprecated"} else "OLD",
                    "patterns": [],
                }
            ]
        }

        with pytest.raises(ConfigurationError):
            OntologyLoader().load(
                _write(tmp_path, "ontology.yaml", yaml.safe_dump(declaration))
            )


class TestOntologyLoaderLimits:
    """Check the per-kind type limit of a loaded ontology."""

    @pytest.mark.parametrize("count", [1, 50], ids=["one", "fifty"])
    def test_accepts_up_to_fifty_entity_types(self, tmp_path: Path, count: int) -> None:
        """Fifty entity types is the largest accepted count."""
        path = _write(
            tmp_path, "ontology.yaml", yaml.safe_dump(_entities_with_labels(count))
        )

        assert len(OntologyLoader().load(path).entity_types) == count

    def test_refuses_fifty_one_entity_types(self, tmp_path: Path) -> None:
        """A 51st entity type is a configuration error."""
        path = _write(
            tmp_path, "ontology.yaml", yaml.safe_dump(_entities_with_labels(51))
        )

        with pytest.raises(ConfigurationError):
            OntologyLoader().load(path)

    def test_accepts_fifty_edge_types(self, tmp_path: Path) -> None:
        """Fifty edge types is the largest accepted count."""
        path = _write(tmp_path, "ontology.yaml", yaml.safe_dump(_edges_with_labels(50)))

        assert len(OntologyLoader().load(path).edge_types) == 50

    def test_refuses_fifty_one_edge_types(self, tmp_path: Path) -> None:
        """A 51st edge type is a configuration error."""
        path = _write(tmp_path, "ontology.yaml", yaml.safe_dump(_edges_with_labels(51)))

        with pytest.raises(ConfigurationError):
            OntologyLoader().load(path)


class TestOntologyLoaderRelations:
    """Check the aliases and parent links that the loader validates."""

    @pytest.mark.parametrize(
        "declaration",
        [
            {"entities": [{"label": "Person", "parent": "Missing"}]},
            {
                "entities": [
                    {"label": "A", "parent": "B"},
                    {"label": "B", "parent": "A"},
                ]
            },
            {
                "entities": [
                    {"label": "Person", "aliases": ["Human"]},
                    {"label": "Human"},
                ]
            },
        ],
        ids=["unknown_parent", "parent_cycle", "alias_collides_with_type"],
    )
    def test_refuses_invalid_parent_and_alias_links(
        self, tmp_path: Path, declaration: dict[str, object]
    ) -> None:
        """Unknown parents, parent cycles and alias collisions are refused."""
        path = _write(tmp_path, "ontology.yaml", yaml.safe_dump(declaration))

        with pytest.raises(ConfigurationError):
            OntologyLoader().load(path)


class TestPackagedDefaultOntology:
    """Check the default ontology shipped with the package."""

    def test_default_loads_with_thirty_one_edge_types(self) -> None:
        """The packaged default file loads without a configuration error."""
        path = Path(str(files("ontogr_mem.ontology_files").joinpath("default.yaml")))

        ontology = OntologyLoader().load(path)

        assert len(ontology.edge_types) == 31

    def test_default_matches_the_method(self) -> None:
        """Ontology.default returns the same types as the packaged file."""
        path = Path(str(files("ontogr_mem.ontology_files").joinpath("default.yaml")))

        assert (
            Ontology.default().model_dump() == OntologyLoader().load(path).model_dump()
        )

    def test_default_returns_an_independent_copy(self) -> None:
        """Changing a returned default does not change the next one."""
        changed = Ontology.default()
        changed.entity_types.clear()

        assert Ontology.default().entity_types
