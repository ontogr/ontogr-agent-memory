"""Tests for the extraction types, the type catalog and name normalization."""

import pytest

from ontogr_mem.ingestion.extractors.types import (
    EntityType,
    ExtractedEntity,
    Method,
    RelationType,
    TypeCatalog,
    Usage,
    normalize_label,
    normalize_name,
)


class TestExtractedEntity:
    """Behavior of ExtractedEntity."""

    @pytest.mark.parametrize("confidence", [-0.1, 1.1])
    def test_rejects_confidence_outside_zero_to_one(self, confidence):
        """A confidence outside 0..1 is refused."""
        with pytest.raises(ValueError, match="confidence"):
            ExtractedEntity("e0", "Ana", 0, confidence, Method.LLM, "ep1")


class TestUsage:
    """Behavior of Usage."""

    def test_merge_adds_tokens_and_calls_per_bucket(self):
        """Merging two usages sums matching buckets."""
        first, second = Usage(), Usage()
        first.add("entities", "small", 10, 2)
        second.add("entities", "small", 5, 1)
        second.add("enrich", "small", 7, 3)

        first.merge(second)

        assert {
            k: (b.input_tokens, b.output_tokens, b.calls)
            for k, b in first.buckets.items()
        } == {
            "entities/small": (15, 3, 2),
            "enrich/small": (7, 3, 1),
        }


class TestTypeCatalog:
    """Behavior of TypeCatalog."""

    def test_rejects_ids_that_are_not_dense(self):
        """Rejects ids that are not dense."""
        with pytest.raises(ValueError, match="0..n-1"):
            TypeCatalog([EntityType(1, "Person")], [])

    def test_entity_lookup_ignores_label_separators(self):
        """Entity lookups use canonical label normalization."""
        catalog = TypeCatalog(
            [EntityType(0, "Data Model")],
            [RelationType(0, "USES_TOOL")],
        )

        assert catalog.entity_by_label("data_model") == EntityType(0, "Data Model")


class TestLabelNormalization:
    """Labels ignore case, whitespace and underscores."""

    def test_removes_whitespace_and_underscores_after_casefolding(self) -> None:
        """Label separators do not change the canonical label key."""
        assert normalize_label("  Straße _ Works  ") == "strasseworks"


class TestNameNormalization:
    """Names share case, Unicode and whitespace rules."""

    def test_casefolds_and_collapses_whitespace(self) -> None:
        """Case and repeated whitespace do not change a name key."""
        assert normalize_name("  Straße\tSystems  ") == "strasse systems"

    def test_uses_canonical_unicode_equivalence(self) -> None:
        """Composed and decomposed forms of the same name share a key."""
        assert normalize_name("Café") == normalize_name("Café")

    def test_name_normalization_keeps_word_separators(self) -> None:
        """Name keys retain a separator between words."""
        assert normalize_name("A B") == "a b"
