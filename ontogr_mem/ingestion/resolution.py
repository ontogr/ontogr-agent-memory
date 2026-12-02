"""Resolve extracted mentions against the live roots in a graph."""

import math
import re
from bisect import insort
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
from typing import Literal

from pydantic_ai import Agent
from pydantic_ai.models import Model

from ontogr_mem.inference.language_models import LanguageModelFactory
from ontogr_mem.models.common import METADATA_KEY_PATTERN, NameNormalizer
from ontogr_mem.models.ontology import Ontology
from ontogr_mem.models.records import EntityRecord
from ontogr_mem.prompts.dedupe_nodes import (
    DEDUPE_INSTRUCTIONS,
    DedupeCandidate,
    DedupePromptBuilder,
    NodeDuplicate,
)


@dataclass(frozen=True, slots=True)
class Resolution:
    """An existing root to link to, or a decision to create an entity."""

    entity_uuid: str | None
    reason: Literal["user", "identity", "name", "fuzzy", "model", "new"]


@dataclass(slots=True)
class ResolutionCandidates:
    """Live roots and their MinHash bands for one analysis."""

    roots: list[EntityRecord]
    names: dict[str, list[EntityRecord]]
    bands: dict[tuple[int, tuple[int, ...]], list[EntityRecord]] | None = None


class EntityResolver:
    """Apply identifier, name, fuzzy and model rules to extracted mentions."""

    SIMILARITY_MIN = 0.6
    FUZZY_JACCARD_MIN = 0.9
    MAX_CANDIDATES = 15
    NAME_ENTROPY_MIN = 1.5
    MIN_NAME_LENGTH = 6
    MIN_TOKEN_COUNT = 2
    MINHASH_PERMUTATIONS = 32
    MINHASH_BAND_SIZE = 4

    async def resolve_mention(
        self,
        *,
        name: str,
        label: str,
        attributes: Mapping[str, object],
        entities: Sequence[EntityRecord],
        ontology: Ontology,
        user_entity: EntityRecord | None,
        resolve: Mapping[str, str],
        model: Model | None,
        vector: Sequence[float] | None,
        vectors: Mapping[str, Sequence[float]],
        content: str,
        previous_episodes: Sequence[str],
        snapshot: ResolutionCandidates | None = None,
    ) -> Resolution:
        """Return the first deterministic or model-supported entity match."""
        if user_entity is not None and NameNormalizer.key(name) == NameNormalizer.key(
            user_entity.name
        ):
            return Resolution(resolve.get(user_entity.uuid, user_entity.uuid), "user")

        identity_keys = self._identity_keys(ontology, label)
        identity_values = self._identity_values(attributes, identity_keys)
        related = self._related_labels(ontology, label)
        if snapshot is None:
            snapshot = self.candidate_snapshot(entities, resolve)
        roots = snapshot.roots

        def has_identity_conflict(entity: EntityRecord) -> bool:
            return self._identity_conflict(
                identity_values, self._identity_values(entity.attributes, identity_keys)
            )

        def eligible(entity: EntityRecord) -> bool:
            return self._labels_match(
                label, entity.labels, related
            ) and not has_identity_conflict(entity)

        if identity_values:
            for entity in roots:
                if eligible(entity) and any(
                    self._normalize(entity.attributes.get(key)) == value
                    for key, value in identity_values.items()
                ):
                    return Resolution(entity.uuid, "identity")

        exact = [
            entity
            for entity in snapshot.names.get(NameNormalizer.key(name), ())
            if eligible(entity)
        ]
        if len(exact) == 1:
            return Resolution(exact[0].uuid, "name")

        fuzzy = [] if exact else self._fuzzy_matches(name, snapshot, eligible)
        fuzzy.sort(key=lambda item: (-item[0], item[1].created_at, item[1].uuid))
        if fuzzy:
            return Resolution(fuzzy[0][1].uuid, "fuzzy")
        if model is None or vector is None:
            return Resolution(None, "new")
        matched = await self._model_match(
            model,
            name=name,
            label=label,
            eligible=[entity for entity in roots if eligible(entity)],
            vector=vector,
            vectors=vectors,
            content=content,
            previous_episodes=previous_episodes,
        )
        return matched or Resolution(None, "new")

    async def _model_match(
        self,
        model: Model,
        *,
        name: str,
        label: str,
        eligible: Sequence[EntityRecord],
        vector: Sequence[float],
        vectors: Mapping[str, Sequence[float]],
        content: str,
        previous_episodes: Sequence[str],
    ) -> Resolution | None:
        """Return a clear model match among similar cached-name candidates."""
        candidates = [
            (self._cosine(vector, vectors.get(entity.uuid, ())), entity)
            for entity in eligible
            if entity.uuid in vectors
        ]
        candidates = [item for item in candidates if item[0] >= self.SIMILARITY_MIN]
        candidates.sort(key=lambda item: (-item[0], item[1].created_at, item[1].uuid))
        offered = [entity for _, entity in candidates[: self.MAX_CANDIDATES]]
        if not offered:
            return None
        prompt_candidates = [
            DedupeCandidate(
                name=entity.name,
                labels=tuple(label for label in entity.labels if label != "Entity"),
                summary=entity.summary,
            )
            for entity in offered
        ]
        request = LanguageModelFactory.request_settings(model)
        result = await Agent(
            model,
            output_type=request.output(NodeDuplicate),
            model_settings=request.model_settings,
            instructions=DEDUPE_INSTRUCTIONS,
            retries=1,
        ).run(
            DedupePromptBuilder.build(
                name=name,
                label=label,
                candidates=prompt_candidates,
                episode_content=content,
                previous_episodes=previous_episodes,
            )
        )
        index = result.output.duplicate_candidate_id
        if not 0 <= index < len(offered):
            return None
        return Resolution(offered[index].uuid, "model")

    def recheck_at_commit(
        self,
        *,
        name: str,
        label: str,
        attributes: Mapping[str, object],
        entities: Sequence[EntityRecord],
        ontology: Ontology,
        resolve: Mapping[str, str],
    ) -> str | None:
        """Recheck a new mention against entities made since analysis began."""
        keys = self._identity_keys(ontology, label)
        values = self._identity_values(attributes, keys)
        related = self._related_labels(ontology, label)
        live = [
            entity
            for entity in entities
            if resolve.get(entity.uuid, entity.uuid) == entity.uuid
            and not self._identity_conflict(
                values, self._identity_values(entity.attributes, keys)
            )
        ]
        matches = [
            entity
            for entity in live
            if self._labels_match(label, entity.labels, related)
            and any(
                self._normalize(entity.attributes.get(key)) == value
                for key, value in values.items()
            )
        ]
        if matches:
            return matches[0].uuid
        exact = [
            entity
            for entity in live
            if NameNormalizer.key(entity.name) == NameNormalizer.key(name)
            and self._labels_match(label, entity.labels, related)
        ]
        if len(exact) == 1:
            return exact[0].uuid
        fuzzy = self._fuzzy_matches(
            name,
            self.candidate_snapshot(live, {}),
            lambda entity: self._labels_match(label, entity.labels, related),
        )
        fuzzy.sort(key=lambda item: (-item[0], item[1].created_at, item[1].uuid))
        return fuzzy[0][1].uuid if fuzzy else None

    def _identity_keys(self, ontology: Ontology, label: str) -> tuple[str, ...]:
        types = {item.name: item for item in ontology.entity_types}
        entity_type = types.get(label)
        # A type without its own identity properties uses those of its parent.
        while (
            entity_type is not None
            and not entity_type.identity_properties
            and entity_type.parent is not None
        ):
            entity_type = types.get(entity_type.parent)
        if entity_type is None:
            return ()
        shared = {item.name for item in entity_type.properties if item.shared}
        return tuple(
            key
            for key in entity_type.identity_properties
            if key not in shared and METADATA_KEY_PATTERN.fullmatch(key)
        )

    def _identity_values(
        self, attributes: Mapping[str, object], keys: Sequence[str]
    ) -> dict[str, str]:
        values: dict[str, str] = {}
        for key in keys:
            value = self._normalize(attributes.get(key))
            if value:
                values[key] = value
        return values

    @staticmethod
    def _normalize(value: object) -> str | None:
        return str(value).strip().casefold() or None if value is not None else None

    @staticmethod
    def _identity_conflict(left: Mapping[str, str], right: Mapping[str, str]) -> bool:
        return any(key in right and right[key] != value for key, value in left.items())

    @staticmethod
    def _related_labels(ontology: Ontology, label: str) -> frozenset[str]:
        """Return the casefolded label with its ancestor and descendant types."""
        parents = {item.name: item.parent for item in ontology.entity_types}
        related = {label.casefold()}
        current = parents.get(label)
        while current is not None:
            related.add(current.casefold())
            current = parents.get(current)
        for name, parent in parents.items():
            current = parent
            while current is not None:
                if current == label:
                    related.add(name.casefold())
                current = parents.get(current)
        return frozenset(related)

    @staticmethod
    def _labels_match(
        label: str, labels: Sequence[str], related: frozenset[str]
    ) -> bool:
        if label.casefold() in {"other", "entity"}:
            return True
        return bool(
            related
            & {item.casefold() for item in labels if item.casefold() != "entity"}
        )

    def _fuzzy_matches(
        self,
        name: str,
        snapshot: ResolutionCandidates,
        eligible: Callable[[EntityRecord], bool],
    ) -> list[tuple[float, EntityRecord]]:
        normalized_name = self._normalize_name_for_fuzzy(name)
        if not self._has_high_entropy(normalized_name):
            return []

        bands = snapshot.bands
        if bands is None:
            bands = {}
            for entity in snapshot.roots:
                self._index_bands(bands, entity)
            snapshot.bands = bands

        shingles = self._cached_shingles(normalized_name)
        signature = self._minhash_signature(shingles)
        shortlist: dict[str, EntityRecord] = {}
        for band_index, band in enumerate(self._lsh_bands(signature)):
            for entity in bands.get((band_index, band), ()):
                shortlist[entity.uuid] = entity

        matches = []
        for entity in shortlist.values():
            if not eligible(entity):
                continue
            candidate_shingles = self._cached_shingles(
                self._normalize_name_for_fuzzy(entity.name)
            )
            matches.append(
                (self._jaccard_shingles(shingles, candidate_shingles), entity)
            )
        return [item for item in matches if item[0] >= self.FUZZY_JACCARD_MIN]

    def candidate_snapshot(
        self, entities: Sequence[EntityRecord], resolve: Mapping[str, str]
    ) -> ResolutionCandidates:
        """Index the live roots once in deterministic match order."""
        roots = sorted(
            (
                entity
                for entity in entities
                if resolve.get(entity.uuid, entity.uuid) == entity.uuid
            ),
            key=lambda entity: (entity.created_at, entity.uuid),
        )
        names: dict[str, list[EntityRecord]] = {}
        for entity in roots:
            names.setdefault(NameNormalizer.key(entity.name), []).append(entity)
        return ResolutionCandidates(roots, names)

    def register_candidate(
        self, snapshot: ResolutionCandidates, entity: EntityRecord
    ) -> None:
        """Add a planned root without rebuilding the candidate index."""
        insort(
            snapshot.roots, entity, key=lambda record: (record.created_at, record.uuid)
        )
        snapshot.names.setdefault(NameNormalizer.key(entity.name), []).append(entity)
        if snapshot.bands is not None:
            self._index_bands(snapshot.bands, entity)

    def _index_bands(
        self,
        bands: dict[tuple[int, tuple[int, ...]], list[EntityRecord]],
        entity: EntityRecord,
    ) -> None:
        """Record an entity under each of its MinHash bands."""
        normalized = self._normalize_name_for_fuzzy(entity.name)
        signature = self._minhash_signature(self._cached_shingles(normalized))
        for band_index, band in enumerate(self._lsh_bands(signature)):
            bands.setdefault((band_index, band), []).append(entity)

    @staticmethod
    def _normalize_name_for_fuzzy(name: str) -> str:
        normalized = re.sub(r"[^a-z0-9' ]", " ", name.casefold())
        return " ".join(normalized.split())

    @staticmethod
    def _name_entropy(normalized_name: str) -> float:
        characters = normalized_name.replace(" ", "")
        if not characters:
            return 0.0
        character_counts = Counter(characters)
        total = len(characters)
        return -sum(
            (count / total) * math.log2(count / total)
            for count in character_counts.values()
        )

    def _has_high_entropy(self, normalized_name: str) -> bool:
        token_count = len(normalized_name.split())
        if (
            len(normalized_name) < self.MIN_NAME_LENGTH
            and token_count < self.MIN_TOKEN_COUNT
        ):
            return False
        return self._name_entropy(normalized_name) >= self.NAME_ENTROPY_MIN

    @staticmethod
    @lru_cache(maxsize=512)
    def _cached_shingles(normalized_name: str) -> frozenset[str]:
        cleaned = normalized_name.replace(" ", "")
        if len(cleaned) < 2:
            return frozenset({cleaned} if cleaned else set())
        return frozenset(
            cleaned[index : index + 3] for index in range(len(cleaned) - 2)
        )

    @staticmethod
    def _hash_shingle(shingle: str, seed: int) -> int:
        digest = blake2b(f"{seed}:{shingle}".encode(), digest_size=8)
        return int.from_bytes(digest.digest(), "big")

    def _minhash_signature(self, shingles: frozenset[str]) -> tuple[int, ...]:
        if not shingles:
            return ()
        return tuple(
            min(self._hash_shingle(shingle, seed) for shingle in shingles)
            for seed in range(self.MINHASH_PERMUTATIONS)
        )

    def _lsh_bands(self, signature: Sequence[int]) -> list[tuple[int, ...]]:
        return [
            tuple(signature[start : start + self.MINHASH_BAND_SIZE])
            for start in range(0, len(signature), self.MINHASH_BAND_SIZE)
            if len(signature[start : start + self.MINHASH_BAND_SIZE])
            == self.MINHASH_BAND_SIZE
        ]

    @staticmethod
    def _jaccard_shingles(left: frozenset[str], right: frozenset[str]) -> float:
        if not left and not right:
            return 1.0
        if not left or not right:
            return 0.0
        return len(left & right) / len(left | right)

    @staticmethod
    def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
        if not left or len(left) != len(right):
            return 0.0
        dot = sum(a * b for a, b in zip(left, right, strict=True))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0
