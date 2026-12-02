"""Verify that the server stores its declared ontology only when the types change."""

from collections.abc import AsyncIterator
from importlib.resources import files
from pathlib import Path

import pytest

from ontogr_mem import MemorySettings
from ontogr_mem.client import AsyncMemory
from ontogr_mem.errors import ConfigurationError
from ontogr_mem.models.ontology import EdgeType, EntityType, Ontology
from ontogr_mem.ontology_files import OntologyLoader
from ontogr_mem.server.app import apply_default_ontology


PERSON_WITH_IDENTITY = """
entities:
- label: Person
  description: A human being.
  identity_attributes:
  - email
  - phone
- label: Organization
relations:
- label: WORKS_AT
  kind: single
  patterns:
  - source: Person
    target: Organization
"""

PERSON_WITH_IDENTITY_REORDERED = PERSON_WITH_IDENTITY.replace(
    "  - email\n  - phone\n", "  - phone\n  - email\n"
)

PERSON_WITH_IDENTITY_RENAMED_DESCRIPTION = PERSON_WITH_IDENTITY.replace(
    "A human being.", "A person who can be reached."
)

PERSON_WITH_ALIASES_AND_PARENT = """
entities:
- label: Person
  aliases:
  - Individual
- label: Employee
  parent: Person
relations:
- label: WORKS_AT
  aliases:
  - EMPLOYED_BY
  kind: single
  patterns:
  - source: Employee
    target: Person
"""

PERSON_WITHOUT_IDENTITY = """
entities:
- label: Person
  description: A human being.
- label: Organization
relations:
- label: WORKS_AT
  kind: single
  patterns:
  - source: Person
    target: Organization
"""


@pytest.fixture
async def memory(tmp_path: Path) -> AsyncIterator[AsyncMemory]:
    """Open a SQLite-backed client without an embedder or graph projection."""
    settings = MemorySettings(
        data_dir=tmp_path,
        state_url=f"sqlite:///{tmp_path / 'state.sqlite3'}",
        _env_file=None,
    )
    async with AsyncMemory(
        "server-ontology", settings=settings, run_worker=False
    ) as client:
        yield client


async def _apply_file(memory: AsyncMemory, path: Path) -> bool:
    """Load an ontology file and apply it the way the server does on start."""
    return await apply_default_ontology(memory, OntologyLoader().load(path))


def _packaged_default_path() -> Path:
    """Return the path of the default ontology file shipped with the package."""
    return Path(str(files("ontogr_mem.ontology_files").joinpath("default.yaml")))


def _write(tmp_path: Path, name: str, text: str) -> Path:
    """Write an ontology file and return its path."""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


class TestServerOntologyApply:
    """Check that starting the server twice with one file keeps the default version."""

    @pytest.mark.parametrize(
        "text",
        [PERSON_WITH_IDENTITY, PERSON_WITHOUT_IDENTITY],
        ids=["with_identity", "without_identity"],
    )
    async def test_applying_the_same_file_twice_keeps_the_version(
        self, memory: AsyncMemory, tmp_path: Path, text: str
    ) -> None:
        """A second start with an unchanged file stores no new default version."""
        path = _write(tmp_path, "ontology.yaml", text)

        assert await _apply_file(memory, path) is True
        first = await memory.ontology.get_default()
        assert await _apply_file(memory, path) is False

        assert (await memory.ontology.get_default()).version == first.version

    async def test_declared_identity_becomes_text_properties(
        self, memory: AsyncMemory, tmp_path: Path
    ) -> None:
        """Each identity attribute is stored as a text property of its type."""
        await _apply_file(
            memory, _write(tmp_path, "ontology.yaml", PERSON_WITH_IDENTITY)
        )

        stored = (await memory.ontology.get_default()).entity_types
        person = next(item for item in stored if item.name == "Person")
        assert person.identity_properties == ["email", "phone"]
        assert [(item.name, item.type) for item in person.properties] == [
            ("email", "text"),
            ("phone", "text"),
        ]

    async def test_reordered_identity_attributes_keep_the_version(
        self, memory: AsyncMemory, tmp_path: Path
    ) -> None:
        """Changing only the order of identity attributes stores nothing new."""
        await _apply_file(memory, _write(tmp_path, "first.yaml", PERSON_WITH_IDENTITY))
        first = (await memory.ontology.get_default()).version

        changed = await _apply_file(
            memory,
            _write(tmp_path, "second.yaml", PERSON_WITH_IDENTITY_REORDERED),
        )

        assert changed is False
        assert (await memory.ontology.get_default()).version == first

    async def test_changed_file_stores_a_new_version(
        self, memory: AsyncMemory, tmp_path: Path
    ) -> None:
        """A changed declaration bumps the default version by one."""
        await _apply_file(memory, _write(tmp_path, "first.yaml", PERSON_WITH_IDENTITY))

        changed = await _apply_file(
            memory,
            _write(
                tmp_path,
                "second.yaml",
                PERSON_WITH_IDENTITY_RENAMED_DESCRIPTION,
            ),
        )

        assert changed is True
        assert (await memory.ontology.get_default()).version == 2

    async def test_file_aliases_and_parent_are_stored(
        self, memory: AsyncMemory, tmp_path: Path
    ) -> None:
        """Aliases and parent links from the file are stored with the default."""
        await _apply_file(
            memory, _write(tmp_path, "ontology.yaml", PERSON_WITH_ALIASES_AND_PARENT)
        )

        stored = await memory.ontology.get_default()
        employee = next(item for item in stored.entity_types if item.name == "Employee")
        person = next(item for item in stored.entity_types if item.name == "Person")
        works_at = stored.edge_types[0]
        assert (employee.parent, person.aliases, works_at.aliases) == (
            "Person",
            ["Individual"],
            ["EMPLOYED_BY"],
        )

    async def test_packaged_default_is_not_stored_until_requested(
        self, memory: AsyncMemory
    ) -> None:
        """A new tenant has no default ontology until the default is applied."""
        assert (await memory.ontology.get_default()).edge_types == []

        await apply_default_ontology(memory, Ontology.default())

        assert len((await memory.ontology.get_default()).edge_types) == 31

    async def test_packaged_default_file_loads_without_configuration_error(
        self, memory: AsyncMemory
    ) -> None:
        """The packaged default file is a valid server ontology with 31 relations."""
        changed = await _apply_file(memory, _packaged_default_path())

        stored = await memory.ontology.get_default()
        assert changed is True
        assert len(stored.edge_types) == 31
        assert len(stored.entity_types) == 10

    async def test_set_default_stores_the_declared_types(
        self, memory: AsyncMemory
    ) -> None:
        """Types passed to set_default are returned as they were declared."""
        entity_types = [
            EntityType(name="Person", aliases=["Individual"]),
            EntityType(name="Employee", parent="Person"),
        ]
        edge_types = [
            EdgeType(name="KNOWS", aliases=["FRIEND_OF"], cardinality="multi")
        ]

        await memory.ontology.set_default(
            entity_types=entity_types, edge_types=edge_types
        )

        stored = await memory.ontology.get_default()
        assert stored.entity_types == entity_types
        assert stored.edge_types == edge_types

    async def test_invalid_file_stops_the_server_with_configuration_error(
        self, memory: AsyncMemory, tmp_path: Path
    ) -> None:
        """A file that breaks an ontology rule is refused before anything is stored."""
        path = _write(
            tmp_path, "ontology.yaml", "entities:\n- label: Person\n  parent: Missing\n"
        )

        with pytest.raises(ConfigurationError):
            await _apply_file(memory, path)

        assert (await memory.ontology.get_default()).entity_types == []

    async def test_parent_chain_to_undeclared_type_is_refused(
        self, memory: AsyncMemory, tmp_path: Path
    ) -> None:
        """A parent chain that ends at an undeclared type is a configuration error."""
        path = _write(
            tmp_path,
            "ontology.yaml",
            "entities:\n- label: Employee\n  parent: Person\n"
            "- label: Person\n  parent: Missing\n",
        )

        with pytest.raises(ConfigurationError):
            await _apply_file(memory, path)

        assert (await memory.ontology.get_default()).entity_types == []
