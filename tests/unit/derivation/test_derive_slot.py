"""Checks cardinality and modality routing in ``derive_slot``."""

from dataclasses import replace
from datetime import datetime

from ontogr_mem.derivation.claims import DerivationClaim
from ontogr_mem.derivation.derive import ClaimDeriver, Derivation
from ontogr_mem.models.policy import AuthorityPolicy, SourceClass

from .test_derive import at, make_claim


def timeline(
    results: list[Derivation],
) -> tuple[tuple[str, datetime, datetime | None, bool], ...]:
    """Collect the pieces of every derivation into one sorted timeline."""
    return tuple(
        sorted(
            (
                (piece.value, piece.valid_at, piece.invalid_at, piece.disputed)
                for result in results
                for piece in result.pieces
            ),
            key=lambda piece: (piece[1], piece[0]),
        )
    )


class TestDeriveSlot:
    """Checks that a slot derives facts by cardinality and claim modality."""

    def test_single_keeps_one_value_per_instant(self) -> None:
        """Single keeps one value per instant."""
        claims = [
            make_claim("a", "Pune", start=0, end=365, source_class=SourceClass.SELF),
            make_claim(
                "b", "Berlin", start=120, end=365, source_class=SourceClass.SELF
            ),
        ]

        results = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
        ).derive_slot(claims, set())

        assert len(results) == 1
        assert timeline(results) == (
            ("Pune", at(0), at(120), False),
            ("Berlin", at(120), at(365), False),
        )

    def test_multi_keeps_all_values(self) -> None:
        """Multi keeps all values."""
        claims = [
            make_claim("a", "Pune", start=0, end=365, source_class=SourceClass.SELF),
            make_claim(
                "b", "Berlin", start=120, end=365, source_class=SourceClass.SELF
            ),
        ]

        results = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="multi"
        ).derive_slot(claims, set())

        assert timeline(results) == (
            ("Pune", at(0), at(365), False),
            ("Berlin", at(120), at(365), False),
        )

    def test_judged_groups_only_values_linked_by_a_pair(self) -> None:
        """Judged groups only values linked by a pair."""
        claims = [
            make_claim("a", "A", start=0, end=365, source_class=SourceClass.SELF),
            make_claim("b", "B", start=120, end=365, source_class=SourceClass.SELF),
            make_claim("c", "C", start=200, end=300, source_class=SourceClass.SELF),
        ]

        results = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="WORKS_AT", cardinality="judged"
        ).derive_slot(claims, {frozenset({"A", "B"})})

        assert len(results) == 2
        assert timeline(results) == (
            ("A", at(0), at(120), False),
            ("B", at(120), at(365), False),
            ("C", at(200), at(300), False),
        )

    def test_judged_without_pairs_behaves_like_multi(self) -> None:
        """Judged without pairs behaves like multi."""
        claims = [
            make_claim("a", "A", start=0, end=365, source_class=SourceClass.SELF),
            make_claim("b", "B", start=120, end=365, source_class=SourceClass.SELF),
        ]

        judged = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="WORKS_AT", cardinality="judged"
        ).derive_slot(claims, set())
        multi = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="WORKS_AT", cardinality="multi"
        ).derive_slot(claims, set())

        assert timeline(judged) == timeline(multi)

    def test_planned_hypothetical_and_reported_claims_make_no_fact(self) -> None:
        """Planned hypothetical and reported claims make no fact."""
        claims = [
            make_claim("plan", "Berlin", kind="planned", start=0),
            make_claim("maybe", "Pune", kind="hypothetical", start=0),
            make_claim("heard", "Rome", kind="reported", start=0),
        ]

        results = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
        ).derive_slot(claims, set())

        assert timeline(results) == ()
        assert all("plan" in result.notes for result in results)
        assert all("maybe" in result.notes for result in results)
        assert all("heard" in result.notes for result in results)

    def test_obligations_and_permissions_never_conflict(self) -> None:
        """Obligations and permissions never conflict."""
        claims = [
            make_claim(
                "pay",
                "pay",
                kind="obligation",
                start=0,
                end=365,
                source_class=SourceClass.SELF,
            ),
            make_claim(
                "report",
                "report",
                kind="obligation",
                start=0,
                end=365,
                source_class=SourceClass.SELF,
            ),
            make_claim(
                "enter",
                "enter",
                kind="permission",
                start=0,
                end=365,
                source_class=SourceClass.SELF,
            ),
            make_claim(
                "end", "pay", kind="end", start=100, source_class=SourceClass.SELF
            ),
        ]

        results = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="WORKS_AT", cardinality="single"
        ).derive_slot(claims, set())

        assert timeline(results) == (
            ("enter", at(0), at(365), False),
            ("pay", at(0), at(100), False),
            ("report", at(0), at(365), False),
        )

    def test_modality_field_routes_a_claim_without_changing_its_kind(self) -> None:
        """Modality field routes a claim without changing its kind."""
        claim = DerivationClaim(
            claim_uuid="duty",
            value="pay",
            kind="assert",
            valid_at=at(0),
            invalid_at=at(365),
            observed_at=None,
            recorded_at=at(400),
            source_id="source:duty",
            source_class=SourceClass.SELF,
            inferred=False,
            hint_down=0,
            origin_id=None,
            episode_uuid="episode:duty",
            modality="obligation",
        )

        stated = make_claim(
            "waive", "waive", start=0, end=365, source_class=SourceClass.SELF
        )

        results = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="WORKS_AT", cardinality="single"
        ).derive_slot([claim, stated], set())

        assert timeline(results) == (
            ("pay", at(0), at(365), False),
            ("waive", at(0), at(365), False),
        )

    def test_a_reported_marker_does_not_end_an_obligation(self) -> None:
        """A reported end marker has no effect on an obligation."""
        duty = make_claim(
            "duty",
            "pay",
            kind="obligation",
            start=0,
            end=365,
            source_class=SourceClass.SELF,
        )
        heard = replace(
            make_claim("heard", "pay", kind="end", start=100),
            modality="reported",
        )

        results = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="WORKS_AT", cardinality="single"
        ).derive_slot([duty, heard], set())

        assert timeline(results) == (("pay", at(0), at(365), False),)
