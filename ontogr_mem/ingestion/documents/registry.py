"""Track names across the chunks of one document."""

from __future__ import annotations

from typing import Any

from ontogr_mem.models.common import NameNormalizer


class RegistryEntry:
    """One name carried across the chunks of a document."""

    def __init__(
        self,
        local_id: str,
        name: str,
        entity_type: str,
        quote: str,
        chunk_index: int,
        *,
        resolved_uuid: str | None = None,
        planned_uuid: str | None = None,
        is_user: bool = False,
    ) -> None:
        """Bind a name to the entity that represents it in the graph."""
        self.local_id = local_id
        self.name = name
        self.entity_type = entity_type
        self.quote = quote
        self.chunk_index = chunk_index
        self.resolved_uuid = resolved_uuid
        self.planned_uuid = planned_uuid
        self.is_user = is_user

    def as_dict(self) -> dict[str, Any]:
        """Return the stored registry form of this entry."""
        return {
            "name": self.name,
            "type": self.entity_type,
            "quote": self.quote,
            "chunk_index": self.chunk_index,
            "entity_uuid": self.resolved_uuid or self.planned_uuid,
        }


class DocumentRegistry:
    """Names known so far in one document, keyed by normalized name."""

    def __init__(self) -> None:
        """Create an empty registry."""
        self._entries: list[RegistryEntry] = []

    def add(
        self,
        name: str,
        entity_type: str,
        quote: str,
        chunk_index: int,
        *,
        resolved_uuid: str | None = None,
        planned_uuid: str | None = None,
        is_user: bool = False,
    ) -> RegistryEntry:
        """Register a name once and return its entry."""
        existing = self.lookup(name)
        if existing is not None:
            return existing
        entry = RegistryEntry(
            local_id=f"ent-{len(self._entries) + 1}",
            name=NameNormalizer.collapse(name),
            entity_type=entity_type,
            quote=quote,
            chunk_index=chunk_index,
            resolved_uuid=resolved_uuid,
            planned_uuid=planned_uuid,
            is_user=is_user,
        )
        self._entries.append(entry)
        return entry

    def lookup(self, name: str) -> RegistryEntry | None:
        """Return the entry for a name, or None when it is not known."""
        key = NameNormalizer.key(name)
        return next(
            (entry for entry in self._entries if NameNormalizer.key(entry.name) == key),
            None,
        )

    def names(self) -> list[str]:
        """Return all canonical names in the registry."""
        return [entry.name for entry in self._entries]

    def ids(self) -> set[str]:
        """Return the local ids used in prompts."""
        return {entry.local_id for entry in self._entries}

    def by_local_id(self, local_id: str) -> RegistryEntry | None:
        """Return the entry named by a prompt-local identifier."""
        return next(
            (entry for entry in self._entries if entry.local_id == local_id), None
        )

    def describe(self) -> str:
        """Render the registry for the coreference prompt."""
        if not self._entries:
            return "(none yet)"
        return "\n".join(
            f"{entry.local_id}: {entry.name} [{entry.entity_type}]"
            for entry in self._entries
        )

    def dump(self) -> list[dict[str, Any]]:
        """Return the stored registry as JSON-ready values."""
        return [entry.as_dict() for entry in self._entries]

    def canonical_names(self) -> dict[str, str]:
        """Map normalized names to the canonical spelling used in the graph."""
        return {NameNormalizer.key(entry.name): entry.name for entry in self._entries}


class DocumentNameCanonicalizer:
    """Map names in a document to the spelling used for their graph entities."""

    def __init__(
        self, defined_terms: dict[str, str], registry: DocumentRegistry
    ) -> None:
        """Resolve defined terms and the names already in the registry."""
        self._aliases = {
            NameNormalizer.key(term): NameNormalizer.key(meaning)
            for term, meaning in defined_terms.items()
        }
        self._canonical_by_key = registry.canonical_names()

    def canonical(self, name: str) -> str:
        """Return the canonical spelling of a name used in the document."""
        key = NameNormalizer.key(name)
        key = self._aliases.get(key, key)
        return self._canonical_by_key.get(key, NameNormalizer.collapse(name))

    def knows(self, name: str) -> bool:
        """Report whether a normalized name already has a canonical spelling."""
        return NameNormalizer.key(name) in self._canonical_by_key

    def remember(self, name: str) -> None:
        """Record the canonical spelling of a name registered after profiling."""
        self._canonical_by_key[NameNormalizer.key(name)] = name
