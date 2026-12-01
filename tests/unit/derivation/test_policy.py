"""Checks the rank fields applied by the authority ranker."""

from ontogr_mem.derivation.claims import DerivationClaim
from ontogr_mem.derivation.policy import AuthorityRanker
from ontogr_mem.models.policy import AuthorityPolicy, SourceClass


class TestRankOf:
    """Check rank rules against claims built without any external service."""

    def test_default_class_ranks(self) -> None:
        """Every source class has its documented default rank."""
        ranks = {
            SourceClass.RECORD: 4,
            SourceClass.PRIMARY: 3,
            SourceClass.SELF: 2,
            SourceClass.THIRD_PARTY: 1,
            SourceClass.SECONDARY: 1,
            SourceClass.UNLABELED: 1,
            SourceClass.INFORMAL: 0,
        }
        ranker = AuthorityRanker(AuthorityPolicy())

        for source_class, expected in ranks.items():
            claim = DerivationClaim(
                claim_uuid="claim", value="value", source_class=source_class
            )
            assert ranker.rank_of(claim, "WORKS_AT") == expected

    def test_predicate_override_replaces_one_class_for_one_predicate(self) -> None:
        """A predicate override applies only to its own class and predicate."""
        policy = AuthorityPolicy(
            predicate_class_rank={"WORKS_AT": {SourceClass.SELF: 4}}
        )
        ranker = AuthorityRanker(policy)
        claim = DerivationClaim(
            claim_uuid="claim", value="value", source_class=SourceClass.SELF
        )

        assert ranker.rank_of(claim, "WORKS_AT") == 4
        assert ranker.rank_of(claim, "LIVES_IN") == 2
        other = DerivationClaim(
            claim_uuid="other", value="value", source_class=SourceClass.INFORMAL
        )
        assert ranker.rank_of(other, "WORKS_AT") == 0

    def test_source_id_delta_wins_over_origin_delta(self) -> None:
        """A source id match takes precedence over an origin id match."""
        policy = AuthorityPolicy(source_delta={"feed": 2, "copied": -3})
        ranker = AuthorityRanker(policy)
        claim = DerivationClaim(
            claim_uuid="claim",
            value="value",
            source_class=SourceClass.SELF,
            source_id="feed",
            origin_id="copied",
        )

        assert ranker.rank_of(claim, "WORKS_AT") == 4
        origin_only = DerivationClaim(
            claim_uuid="origin",
            value="value",
            source_class=SourceClass.SELF,
            origin_id="copied",
        )
        assert ranker.rank_of(origin_only, "WORKS_AT") == 0

    def test_inferred_claim_adds_the_inferred_delta(self) -> None:
        """An inferred claim receives the policy's inferred adjustment."""
        policy = AuthorityPolicy(inferred_delta=-2)
        ranker = AuthorityRanker(policy)
        claim = DerivationClaim(
            claim_uuid="claim",
            value="value",
            source_class=SourceClass.RECORD,
            inferred=True,
        )

        assert ranker.rank_of(claim, "WORKS_AT") == 2

    def test_hint_only_lowers_the_rank_up_to_the_secondary_rank(self) -> None:
        """A content hint cannot exceed the secondary class rank."""
        ranker = AuthorityRanker(AuthorityPolicy())
        claim = DerivationClaim(
            claim_uuid="claim",
            value="value",
            source_class=SourceClass.RECORD,
            hint_down=5,
        )

        assert ranker.rank_of(claim, "WORKS_AT") == 3
        negative = DerivationClaim(
            claim_uuid="negative",
            value="value",
            source_class=SourceClass.RECORD,
            hint_down=-3,
        )
        assert ranker.rank_of(negative, "WORKS_AT") == 4

    def test_negative_secondary_rank_does_not_raise_an_unhinted_claim(self) -> None:
        """A negative secondary rank never adds to the rank of a claim with no hint."""
        policy = AuthorityPolicy(
            class_rank={**AuthorityPolicy().class_rank, SourceClass.SECONDARY: -1}
        )
        claim = DerivationClaim(
            claim_uuid="claim", value="value", source_class=SourceClass.SELF
        )

        assert AuthorityRanker(policy).rank_of(claim, "WORKS_AT") == 2
