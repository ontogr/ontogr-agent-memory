"""Turn derivation signals into review items for an operator."""

import re
from collections.abc import Sequence
from datetime import datetime
from typing import Literal

from ontogr_mem.derivation.derive import Derivation
from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey, UUIDFactory
from ontogr_mem.models.records import FactRecord, ReviewRecord


_OUTRANKED = re.compile(r"outranked by (\S+)")


class ReviewRecorder:
    """Create review rows for facts flagged while a slot is derived again."""

    def record(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        *,
        earlier: Sequence[FactRecord],
        changed: Sequence[FactRecord],
        derived: Sequence[Derivation],
        now: datetime,
    ) -> None:
        """Upsert open reviews for disputes, reopenings and outranked claims.

        A review is never closed here. An operator resolves it through the public
        review namespace; later derivations only reuse the same row.
        """
        current = {fact.uuid: fact for fact in earlier}
        current.update({fact.uuid: fact for fact in changed})
        ordered = sorted(
            current.values(),
            key=lambda fact: (
                fact.retired_at is not None,
                fact.expired_at is not None,
                fact.uuid,
            ),
        )
        for result in derived:
            for group in result.disputes:
                self._store(
                    transaction,
                    key,
                    kind="disputed",
                    reason="Equal-ranked claims disagree about this fact.",
                    claim_uuids=group,
                    facts=ordered,
                    now=now,
                )
            for claim_uuid in result.overridden:
                self._store(
                    transaction,
                    key,
                    kind="outranked_correction",
                    reason="A lower-ranked claim lost to a higher-ranked claim.",
                    claim_uuids=(claim_uuid,),
                    facts=ordered,
                    now=now,
                )
            for marker_uuid, note in result.ignored_markers:
                match = _OUTRANKED.search(note)
                if match is None:
                    continue
                self._store(
                    transaction,
                    key,
                    kind="outranked_correction",
                    reason="A lower-ranked correction lost to a higher-ranked claim.",
                    claim_uuids=(marker_uuid, match.group(1)),
                    facts=ordered,
                    now=now,
                )
        for fact in changed:
            if fact.review_reason != "reopened":
                continue
            self._store(
                transaction,
                key,
                kind="reopened",
                reason="The fact became current again after its support changed.",
                claim_uuids=fact.claim_uuids,
                facts=ordered,
                now=now,
            )

    def _store(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        *,
        kind: Literal["disputed", "reopened", "outranked_correction"],
        reason: str,
        claim_uuids: Sequence[str],
        facts: Sequence[FactRecord],
        now: datetime,
    ) -> None:
        """Upsert one review on the fact that the named claims concern."""
        wanted = set(claim_uuids)
        live = [
            candidate
            for candidate in facts
            if candidate.retired_at is None and candidate.expired_at is None
        ]
        fact = next(
            (
                candidate
                for candidate in live
                if wanted.intersection(candidate.claim_uuids)
            ),
            None,
        )
        if fact is None and kind in ("outranked_correction", "reopened"):
            fact = next(iter(live), None)
        if fact is None:
            return
        uuids = tuple(sorted(wanted | set(fact.claim_uuids)))
        review = ReviewRecord(
            uuid=UUIDFactory.deterministic(
                "review", key.graph_uuid, fact.uuid, kind, *uuids
            ),
            graph_uuid=key.graph_uuid,
            fact_uuid=fact.uuid,
            kind=kind,
            reason=reason,
            claim_uuids=uuids,
            status="open",
            created_at=now,
        )
        transaction.upsert_review(review)
