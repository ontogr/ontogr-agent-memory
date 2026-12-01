"""Ported policy and namespace gold cases and cases excluded from execution."""

from __future__ import annotations

from ontogr_mem.evaluation.cases._builder import GoldCaseBuilder
from ontogr_mem.models.policy import AuthorityPolicy, SourceClass


_REVIEW_POLICY_EXCLUSION = (
    "The review_on_conflict policy name has no public counterpart; disputes "
    "become review items instead of giving a claim a review status."
)
_CONFIDENCE_EXCLUSION = (
    "The case grades a confidence margin and a review decision that the public "
    "client cannot set or report."
)
_REPLAY_EXCLUSION = (
    "The case replays its claims into a fresh store and compares internal "
    "snapshots; the public client has no seam for that comparison."
)

_REPORTED_OUTPUT = GoldCaseBuilder.extraction_output(
    "Alice works at Initech.",
    subject="Alice",
    object_name="Initech",
    predicate="WORKS_AT",
    quote="Alice works at Initech",
)
_REPORTED_OUTPUT["entities"].append({"name": "Bob", "type": "other", "quote": "Bob"})
_REPORTED_OUTPUT["claims"][0] |= {
    "modality": "reported",
    "via": ["Bob"],
}
_STRICT = AuthorityPolicy(inferred_delta=-2)
_LIVES_IN = AuthorityPolicy(predicate_class_rank={"LIVES_IN": {SourceClass.RECORD: 0}})
_UNKNOWN_CLASS = {"$model": "AuthorityPolicy", "class_rank": {"coin_flip": 1}}
_NAMED_CHANGE = (
    "spec: there are no named policy classes, so each named spec is an "
    "AuthorityPolicy with its own ranks."
)
_LINEAGE_CHANGE = "lineage: the public client has no lineage events."
_REPLAY_CHANGE = "replay_matches: the public client has no replay comparison."
_DEFAULT_CHANGE = (
    "The first spec differs from the built-in policy, because saving the policy "
    "in force changes nothing."
)
