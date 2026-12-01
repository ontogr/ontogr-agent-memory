"""Checks the rank, marker and timeline rules of pure derivation."""

import random
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import permutations

import pytest

from ontogr_mem.derivation.claims import DerivationClaim
from ontogr_mem.derivation.derive import ClaimDeriver, Derivation
from ontogr_mem.models.policy import AuthorityPolicy, SourceClass


BASE = datetime(2024, 1, 1, tzinfo=UTC)


def at(day: int) -> datetime:
    """Return a fixed instant ``day`` days after the base date."""
    return BASE + timedelta(days=day)


def make_claim(
    claim_uuid: str,
    value: str,
    *,
    kind: str = "assert",
    start: int | None = 0,
    end: int | None = None,
    observed: int | None = None,
    recorded: int = 400,
    source_class: SourceClass = SourceClass.UNLABELED,
    inferred: bool = False,
    hint_down: int = 0,
    source_id: str | None = None,
    origin_id: str | None = None,
) -> DerivationClaim:
    """Build a claim with explicit times expressed as day offsets."""
    return DerivationClaim(
        claim_uuid=claim_uuid,
        value=value,
        kind=kind,
        valid_at=at(start) if start is not None else None,
        invalid_at=at(end) if end is not None else None,
        observed_at=at(observed) if observed is not None else None,
        recorded_at=at(recorded),
        source_id=source_id or f"source:{claim_uuid}",
        source_class=source_class,
        inferred=inferred,
        hint_down=hint_down,
        origin_id=origin_id,
        episode_uuid=f"episode:{claim_uuid}",
    )


def canonical(
    derivation: Derivation,
) -> tuple[tuple[str, datetime, datetime | None, bool], ...]:
    """Return the observable timeline, ignoring claim ids and UUIDs."""
    return tuple(
        (piece.value, piece.valid_at, piece.invalid_at, piece.disputed)
        for piece in derivation.pieces
    )


class TestDerive:
    """Checks ``derive`` against the contract's rank and marker rules."""

    def test_any_order_of_the_claims_gives_the_same_timeline(self) -> None:
        """Any order of the claims gives the same timeline."""
        claims = [
            make_claim("hr", "Pune", start=0, end=365, source_class=SourceClass.RECORD),
            make_claim(
                "me", "Berlin", start=120, observed=400, source_class=SourceClass.SELF
            ),
            make_claim(
                "old", "Pune", start=30, end=90, source_class=SourceClass.SECONDARY
            ),
            make_claim(
                "end", "Berlin", kind="end", start=250, source_class=SourceClass.SELF
            ),
        ]
        policy = AuthorityPolicy()
        expected = canonical(
            ClaimDeriver(
                policy=policy, predicate="LIVES_IN", cardinality="single"
            ).derive(claims)
        )

        for order in permutations(claims):
            assert (
                canonical(
                    ClaimDeriver(
                        policy=policy, predicate="LIVES_IN", cardinality="single"
                    ).derive(list(order))
                )
                == expected
            )

        rng = random.Random(11)
        for _ in range(30):
            shuffled = list(claims)
            rng.shuffle(shuffled)
            assert (
                canonical(
                    ClaimDeriver(
                        policy=policy, predicate="LIVES_IN", cardinality="single"
                    ).derive(shuffled)
                )
                == expected
            )

    def test_policy_swap_equals_a_fresh_derivation_under_the_new_policy(self) -> None:
        """Policy swap equals a fresh derivation under the new policy."""
        claims = [
            make_claim("hr", "Pune", start=0, end=365, source_class=SourceClass.RECORD),
            make_claim(
                "web", "Berlin", start=120, end=240, source_class=SourceClass.INFORMAL
            ),
        ]
        default_policy = AuthorityPolicy()
        swapped = AuthorityPolicy(
            class_rank={**default_policy.class_rank, "record": 0, "informal": 4}
        )
        before = canonical(
            ClaimDeriver(
                policy=default_policy, predicate="LIVES_IN", cardinality="single"
            ).derive(claims)
        )
        after = canonical(
            ClaimDeriver(
                policy=swapped, predicate="LIVES_IN", cardinality="single"
            ).derive(claims)
        )
        fresh = canonical(
            ClaimDeriver(
                policy=swapped, predicate="LIVES_IN", cardinality="single"
            ).derive(list(reversed(claims)))
        )

        assert before == (("Pune", at(0), at(365), False),)
        assert after == (
            ("Pune", at(0), at(120), False),
            ("Berlin", at(120), at(240), False),
            ("Pune", at(240), at(365), False),
        )
        assert after == fresh

    def test_a_higher_rank_governs_only_the_span_both_claims_affirm(self) -> None:
        """A higher rank governs only the span both claims affirm."""
        claims = [
            make_claim("hr", "Pune", start=0, end=365, source_class=SourceClass.RECORD),
            make_claim(
                "me", "Berlin", start=120, observed=400, source_class=SourceClass.SELF
            ),
        ]

        assert canonical(
            ClaimDeriver(
                policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
            ).derive(claims)
        ) == (
            ("Pune", at(0), at(365), False),
            ("Berlin", at(365), None, False),
        )

    def test_equal_rank_uses_the_later_start_and_flags_equal_starts(self) -> None:
        """Equal rank uses the later start and flags equal starts."""
        later = [
            make_claim(
                "a", "Pune", start=0, observed=365, source_class=SourceClass.SELF
            ),
            make_claim(
                "b", "Berlin", start=120, observed=400, source_class=SourceClass.SELF
            ),
        ]
        assert canonical(
            ClaimDeriver(
                policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
            ).derive(later)
        ) == (
            ("Pune", at(0), at(120), False),
            ("Berlin", at(120), None, False),
        )

        tied = [
            make_claim(
                "a", "Pune", start=0, observed=365, source_class=SourceClass.SELF
            ),
            make_claim(
                "b", "Berlin", start=0, observed=365, source_class=SourceClass.SELF
            ),
        ]
        result = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
        ).derive(tied)
        assert result.disputes == (("a", "b"),)
        assert canonical(result) == (
            ("Pune", at(0), None, True),
            ("Berlin", at(0), None, True),
        )

    @pytest.mark.parametrize("cardinality", ["single", "multi", "judged"])
    def test_repeated_statements_of_a_value_make_one_piece(
        self, cardinality: str
    ) -> None:
        """Two open assertions of one value support the same stretch of time."""
        claims = [
            make_claim("first", "Pune", start=None),
            make_claim("second", "Pune", start=None),
        ]

        derived = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality=cardinality
        ).derive_slot(claims, set())

        pieces = [piece for result in derived for piece in result.pieces]
        assert [set(piece.claim_uuids) for piece in pieces] == [{"first", "second"}]

    def test_separate_stretches_of_a_value_stay_apart(self) -> None:
        """A value that stopped and started again keeps two pieces."""
        claims = [
            make_claim("early", "Pune", start=0, end=10),
            make_claim("late", "Pune", start=100, end=110),
        ]

        derivation = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="multi"
        ).derive(claims)

        assert [piece.claim_uuids for piece in derivation.pieces] == [
            ("early",),
            ("late",),
        ]

    def test_a_void_spares_the_assertion_recorded_with_it(self) -> None:
        """A correction voids earlier claims and keeps its own restatement."""
        earlier = make_claim("old", "Pune")
        marker = replace(
            make_claim("void", "Pune", kind="void", start=None),
            episode_uuid="correction",
        )
        replacement = replace(make_claim("new", "Pune"), episode_uuid="correction")

        derivation = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
        ).derive([earlier, marker, replacement])

        assert [piece.claim_uuids for piece in derivation.pieces] == [("new",)]
        assert derivation.voided == (("old", "void"),)

    def test_an_earlier_correction_spares_a_later_one(self) -> None:
        """Only the newest of a chain of corrections stays in force."""
        original = make_claim("original", "Pune", recorded=0)
        first = [
            replace(
                make_claim("void-1", "Pune", kind="void", start=None, recorded=1),
                episode_uuid="first",
            ),
            replace(make_claim("second", "Pune", recorded=1), episode_uuid="first"),
        ]
        later = [
            replace(
                make_claim("void-2", "Pune", kind="void", start=None, recorded=2),
                episode_uuid="later",
            ),
            replace(make_claim("third", "Pune", recorded=2), episode_uuid="later"),
        ]

        derivation = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
        ).derive([original, *first, *later])

        assert [piece.claim_uuids for piece in derivation.pieces] == [("third",)]

    def test_a_void_beside_another_value_still_removes_later_statements(
        self,
    ) -> None:
        """An episode that denies one value and states another is not a correction."""
        denial = [
            replace(
                make_claim("void", "Pune", kind="void", start=None, recorded=1),
                episode_uuid="denial",
            ),
            replace(make_claim("berlin", "Berlin", recorded=1), episode_uuid="denial"),
        ]
        later = make_claim("later", "Pune", recorded=2)

        derivation = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="multi"
        ).derive([*denial, later])

        assert [piece.value for piece in derivation.pieces] == ["Berlin"]
        assert derivation.voided == (("later", "void"),)

    def test_a_void_gated_by_rank_only_removes_equal_or_lower_claims(self) -> None:
        """A void gated by rank only removes equal or lower claims."""
        asserted = make_claim(
            "hr", "Pune", start=0, end=365, source_class=SourceClass.RECORD
        )
        low_void = make_claim(
            "low", "Pune", kind="void", start=None, source_class=SourceClass.INFORMAL
        )
        high_void = make_claim(
            "high", "Pune", kind="void", start=None, source_class=SourceClass.RECORD
        )
        policy = AuthorityPolicy()

        low = ClaimDeriver(
            policy=policy, predicate="LIVES_IN", cardinality="single"
        ).derive([asserted, low_void])
        assert canonical(low) == (("Pune", at(0), at(365), False),)
        assert low.voided == ()
        assert low.ignored_markers[0][0] == "low"

        high = ClaimDeriver(
            policy=policy, predicate="LIVES_IN", cardinality="single"
        ).derive([asserted, high_void])
        assert high.pieces == ()
        assert high.voided == (("hr", "high"),)

    def test_an_end_marker_applies_only_after_the_last_confirmation(self) -> None:
        """An end marker applies only after the last confirmation."""
        asserted = make_claim(
            "hr", "Acme", start=0, observed=180, source_class=SourceClass.RECORD
        )
        early = make_claim(
            "early", "Acme", kind="end", start=60, source_class=SourceClass.INFORMAL
        )
        late = make_claim(
            "late", "Acme", kind="end", start=240, source_class=SourceClass.INFORMAL
        )
        policy = AuthorityPolicy()

        ignored = ClaimDeriver(
            policy=policy, predicate="WORKS_AT", cardinality="single"
        ).derive([asserted, early])
        assert canonical(ignored) == (("Acme", at(0), None, False),)
        assert ignored.ignored_markers[0][0] == "early"

        applied = ClaimDeriver(
            policy=policy, predicate="WORKS_AT", cardinality="single"
        ).derive([asserted, late])
        assert canonical(applied) == (("Acme", at(0), at(240), False),)
        assert applied.pieces[0].closed_by_claim_uuid == "late"

    def test_an_open_claim_persists_until_the_next_piece_and_no_further(self) -> None:
        """An open claim persists until the next piece and no further."""
        open_claim = make_claim(
            "old", "Pune", start=0, observed=100, source_class=SourceClass.RECORD
        )
        later = make_claim(
            "new", "Berlin", start=200, observed=260, source_class=SourceClass.SECONDARY
        )
        alone = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
        ).derive([open_claim])
        assert canonical(alone) == (("Pune", at(0), None, False),)

        with_later = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
        ).derive([open_claim, later])
        assert canonical(with_later) == (
            ("Pune", at(0), at(200), False),
            ("Berlin", at(200), None, False),
        )
        assert with_later.pieces[0].closed_by_claim_uuid == "new"

    def test_multivalued_keeps_every_value_but_markers_still_apply(self) -> None:
        """Multivalued keeps every value but markers still apply."""
        tea = make_claim("tea", "tea", start=0, source_class=SourceClass.SELF)
        coffee = make_claim(
            "coffee", "coffee", start=0, source_class=SourceClass.INFORMAL
        )
        void = make_claim("void", "tea", kind="void", source_class=SourceClass.SELF)

        both = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIKES", cardinality="multi"
        ).derive([tea, coffee])
        assert canonical(both) == (
            ("coffee", at(0), None, False),
            ("tea", at(0), None, False),
        )

        after_void = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIKES", cardinality="multi"
        ).derive([tea, coffee, void])
        assert canonical(after_void) == (("coffee", at(0), None, False),)

    def test_inferred_and_hint_down_only_lower_a_rank(self) -> None:
        """Inferred and hint down only lower a rank."""
        plain = make_claim("plain", "Pune", source_class=SourceClass.RECORD)
        inferred = make_claim(
            "inferred", "Pune", source_class=SourceClass.RECORD, inferred=True
        )
        hinted = make_claim(
            "hinted", "Pune", source_class=SourceClass.RECORD, hint_down=3
        )
        negative = make_claim(
            "negative", "Pune", source_class=SourceClass.RECORD, hint_down=-2
        )

        result = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
        ).derive([plain, inferred, hinted, negative])
        assert result.ranks == {
            "plain": 4,
            "inferred": 3,
            "hinted": 3,
            "negative": 4,
        }

        floor = make_claim(
            "floor", "Pune", source_class=SourceClass.INFORMAL, hint_down=1
        )
        assert ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
        ).derive([floor]).ranks == {"floor": 0}

    def test_empty_and_unmatched_inputs_are_harmless(self) -> None:
        """Empty and unmatched inputs are harmless."""
        assert (
            ClaimDeriver(
                policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
            )
            .derive([])
            .pieces
            == ()
        )

        asserted = make_claim("hr", "Pune", start=0, end=365)
        unmatched = make_claim(
            "void", "Berlin", kind="void", source_class=SourceClass.RECORD
        )
        result = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
        ).derive([asserted, unmatched])
        assert canonical(result) == (("Pune", at(0), at(365), False),)
        assert result.voided == ()

    def test_adjacent_equal_pieces_merge_their_support(self) -> None:
        """Adjacent equal pieces merge their support."""
        first = make_claim("first", "Pune", start=0, observed=100)
        second = make_claim("second", "Pune", start=200, observed=300)

        result = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
        ).derive([first, second])
        assert len(result.pieces) == 1
        assert result.pieces[0].claim_uuids == ("first", "second")
        assert canonical(result) == (("Pune", at(0), None, False),)

    @pytest.mark.parametrize("modality", ["planned", "hypothetical", "reported"])
    def test_claims_of_other_modalities_make_no_timeline(self, modality: str) -> None:
        """Only asserted claims shape the timeline, whatever their kind says."""
        stated = replace(make_claim("stated", "Berlin", start=0), modality=modality)

        result = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIVES_IN", cardinality="single"
        ).derive([stated])

        assert result.pieces == ()

    @pytest.mark.parametrize(
        ("record_end_id", "informal_end_id"),
        [
            pytest.param("a-record-end", "z-informal-end", id="record-sorts-first"),
            pytest.param("z-record-end", "a-informal-end", id="informal-sorts-first"),
        ],
    )
    def test_earliest_applicable_end_wins_whatever_the_marker_ids(
        self, record_end_id: str, informal_end_id: str
    ) -> None:
        """Two end markers give the earliest applicable end, whatever their ids."""
        asserted = make_claim(
            "hr", "Acme", start=0, observed=3, source_class=SourceClass.RECORD
        )
        record_end = make_claim(
            record_end_id,
            "Acme",
            kind="end",
            start=15,
            source_class=SourceClass.RECORD,
        )
        informal_end = make_claim(
            informal_end_id,
            "Acme",
            kind="end",
            start=10,
            source_class=SourceClass.INFORMAL,
        )

        result = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="WORKS_AT", cardinality="single"
        ).derive([asserted, record_end, informal_end])

        assert canonical(result) == (("Acme", at(0), at(10), False),)
