"""Rank computation for pure derivation."""

from ontogr_mem.derivation.claims import DerivationClaim
from ontogr_mem.models.policy import AuthorityPolicy, SourceClass


class AuthorityRanker:
    """Rank claims under one authority policy."""

    def __init__(self, policy: AuthorityPolicy) -> None:
        """Bind the policy used by every rank calculation."""
        self._policy = policy

    def rank_of(self, claim: DerivationClaim, predicate: str) -> int:
        """Return the claim's rank under the bound policy for ``predicate``.

        A predicate override replaces the class rank when it names the claim's
        class. A source id adjustment wins over an origin id adjustment. A hint
        can only lower the rank, and the result never drops below zero.
        """
        source_class = claim.source_class or SourceClass.UNLABELED
        fallback = self._policy.class_rank.get(SourceClass.UNLABELED, 0)
        base = self._policy.class_rank.get(source_class, fallback)
        override = self._policy.predicate_class_rank.get(predicate)
        if override is not None and source_class in override:
            base = override[source_class]

        delta = 0
        if claim.source_id is not None and claim.source_id in self._policy.source_delta:
            delta = self._policy.source_delta[claim.source_id]
        elif (
            claim.origin_id is not None and claim.origin_id in self._policy.source_delta
        ):
            delta = self._policy.source_delta[claim.origin_id]
        if claim.inferred:
            delta += self._policy.inferred_delta

        cap = max(0, self._policy.class_rank.get(SourceClass.SECONDARY, 0))
        hint = min(max(claim.hint_down, 0), cap)
        return max(0, base + delta - hint)
