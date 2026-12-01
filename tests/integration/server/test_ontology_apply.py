"""Verify that the server stores its declared ontology only when the types change."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from ontogr_mem import MemorySettings
from ontogr_mem.client.async_memory import AsyncMemory
from ontogr_mem.ontology.loader import load_ontology
from ontogr_mem.server.app import apply_default_ontology, declared_types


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
    entity_types, edge_types = declared_types(load_ontology(path))
    return await apply_default_ontology(
        memory, entity_types=entity_types, edge_types=edge_types
    )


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
