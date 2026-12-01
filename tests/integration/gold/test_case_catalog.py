"""Check that the evaluation command finds every checked-in gold case."""

from ontogr_mem.evaluation.catalog import GoldCaseCatalog


class TestGoldCaseCatalog:
    """Load the checked-in case modules the way the command does."""

    def test_loads_every_category_with_unique_identifiers(self) -> None:
        """Every case module contributes cases and no two cases share an id."""
        cases = GoldCaseCatalog().load()

        identifiers = [str(case["id"]) for case in cases]
        assert len(identifiers) == len(set(identifiers))
        assert {"derivation", "extraction", "documents"} <= {
            str(case["category"]) for case in cases
        }
