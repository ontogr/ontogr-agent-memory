"""Recompute a memory store slot and preserve its recorded history."""

from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime
from uuid import NAMESPACE_URL, uuid5

from ontogr_mem.derivation.claims import MIN, DerivationClaim
from ontogr_mem.derivation.derive import ClaimDeriver, TimelineSegment
from ontogr_mem.derivation.origins import ClaimOriginResolver
from ontogr_mem.derivation.support import SupportCalculator
from ontogr_mem.governance.policy_resolver import PolicyResolver
from ontogr_mem.governance.review import ReviewRecorder
from ontogr_mem.ingestion.ontology_config import OntologyResolver
from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.policy import AuthorityPolicy
from ontogr_mem.models.records import ClaimRecord, FactRecord


class SlotFactRefresher:
    """Recompute the facts of one slot inside the caller's transaction."""

    def rederive_slot(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        subject_uuid: str,
        predicate: str,
        *,
        now: datetime,
    ) -> list[FactRecord]:
        """Write changed facts and history in the caller's claim transaction."""
        subject_uuid = transaction.resolve_entity(key.graph_uuid, subject_uuid)
        roots = {subject_uuid}
        roots.update(
            merge.loser_uuid
            for merge in transaction.active_merges(key.graph_uuid)
            if transaction.resolve_entity(key.graph_uuid, merge.loser_uuid)
            == subject_uuid
        )
        subject_uuids = sorted(roots)
        claims = self._load_origins(
            transaction,
            key,
            transaction.claims_of_slot(key.graph_uuid, subject_uuids, predicate),
        )
        by_uuid = {claim.uuid: claim for claim in claims}
        earlier = [
            fact
            for subject in subject_uuids
            for fact in transaction.facts_of_slot(key.graph_uuid, subject, predicate)
        ]
        ontology = OntologyResolver().resolve(transaction, key)
        cardinality = next(
            (
                edge.cardinality
                for edge in ontology.edge_types
                if edge.name == predicate
            ),
            None,
        )
        claim_inputs = [
            self._to_derivation_claim(
                claim, transaction.resolve_entity(key.graph_uuid, claim.object_uuid)
            )
            for claim in claims
        ]
        deriver = ClaimDeriver(
            policy=self._load_policy(transaction, key),
            predicate=predicate,
            cardinality=cardinality or "judged",
        )
        derived = deriver.derive_slot(
            claim_inputs,
            self._load_judgments(transaction, key, subject_uuids, predicate),
        )
        taken: set[str] = set()
        rows: list[FactRecord] = []
        for derivation in derived:
            for piece in derivation.pieces:
                row = self._fact_for_piece(
                    key,
                    subject_uuid,
                    predicate,
                    piece,
                    claims=by_uuid,
                    ranks=derivation.ranks,
                    previous=earlier,
                    taken=taken,
                    now=now,
                )
                taken.add(row.uuid)
                rows.append(row)

        voided = {
            assertion: by_uuid[marker]
            for result in derived
            for assertion, marker in result.voided
        }
        for old in earlier:
            if old.uuid in taken or old.retired_at or old.expired_at:
                continue
            void = next(
                (voided[uuid] for uuid in old.claim_uuids if uuid in voided), None
            )
            if void:
                rows.append(
                    replace(
                        old,
                        expired_at=now,
                        invalidated_by_episode_uuid=void.episode_uuid,
                    )
                )
            else:
                rows.append(replace(old, retired_at=now))

        previous = {row.uuid: row for row in earlier}
        changed = [
            replace(row, updated_at=now)
            for row in rows
            if previous.get(row.uuid) != row
        ]
        for row in changed:
            transaction.upsert_fact(row)
            transaction.append_fact_history(row, now)
        ReviewRecorder().record(
            transaction,
            key,
            earlier=earlier,
            changed=changed,
            derived=derived,
            now=now,
        )
        return changed

    def _load_policy(
        self, transaction: MemoryStoreTransaction, key: GraphKey
    ) -> AuthorityPolicy:
        """Return the stored policy that applies to this graph."""
        return PolicyResolver().effective(transaction, key)

    def _load_judgments(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        subject_uuids: list[str],
        predicate: str,
    ) -> set[frozenset[str]]:
        """Return stored conflict pairs for an undeclared predicate."""
        conflicts: set[frozenset[str]] = set()
        for subject_uuid in subject_uuids:
            for judgment in transaction.find_judgments(
                key.graph_uuid, subject_uuid, predicate
            ):
                for left, right in judgment.conflicts:
                    resolved_left = transaction.resolve_entity(key.graph_uuid, left)
                    resolved_right = transaction.resolve_entity(key.graph_uuid, right)
                    if resolved_left != resolved_right:
                        conflicts.add(frozenset((resolved_left, resolved_right)))
        return conflicts

    def _load_origins(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claims: list[ClaimRecord],
    ) -> list[ClaimRecord]:
        """Return claims with their resolved origins persisted in the memory store."""
        return ClaimOriginResolver().resolve(transaction, key, claims)

    def _to_derivation_claim(self, claim: ClaimRecord, value: str) -> DerivationClaim:
        """Convert an immutable memory store claim to a derivation input."""
        return DerivationClaim(
            claim_uuid=claim.uuid,
            value=value,
            kind=claim.kind,
            modality=claim.modality,
            valid_at=claim.valid_at,
            invalid_at=claim.invalid_at,
            observed_at=claim.observed_at,
            recorded_at=claim.recorded_at,
            source_id=claim.source_id,
            source_class=claim.source_class,
            inferred=claim.inferred,
            hint_down=claim.hint_down,
            origin_id=claim.origin_id,
            episode_uuid=claim.episode_uuid,
        )

    def _fact_for_piece(
        self,
        key: GraphKey,
        subject_uuid: str,
        predicate: str,
        piece: TimelineSegment,
        *,
        claims: dict[str, ClaimRecord],
        ranks: Mapping[str, int],
        previous: list[FactRecord],
        taken: set[str],
        now: datetime,
    ) -> FactRecord:
        """Reuse an earlier fact only when one unused row matches the piece."""
        piece_claims = set(piece.claim_uuids)
        support = sorted(
            (claims[uuid] for uuid in piece.claim_uuids),
            key=lambda claim: (claim.valid_at or MIN, claim.uuid),
        )
        first = support[0]
        support_count, confidence = SupportCalculator().calculate(support)
        # The fact is worded by its strongest source; ties keep the earliest.
        speaker = max(support, key=lambda claim: ranks.get(claim.uuid, 0))
        matches = [
            prior
            for prior in previous
            if prior.uuid not in taken
            and prior.object_uuid == piece.value
            and prior.modality == first.modality
            and piece_claims.intersection(prior.claim_uuids)
        ]
        prior = matches[0] if len(matches) == 1 else None
        identity = (
            f"ontogr-mem:fact:{key.graph_uuid}:{subject_uuid}:{predicate}:"
            f"{piece.value}:{first.uuid}"
        )
        uuid = prior.uuid if prior else str(uuid5(NAMESPACE_URL, identity))
        if uuid in taken:
            uuid = str(uuid5(NAMESPACE_URL, f"{identity}:{piece.valid_at.isoformat()}"))
            prior = None
        closing_claim = claims.get(piece.closed_by_claim_uuid or "")
        reason = "disputed" if piece.disputed else None
        current = piece.invalid_at is None or now < piece.invalid_at
        started = piece.valid_at <= now
        if reason is None and current and started and prior is not None:
            if (
                prior.retired_at is not None
                or prior.expired_at is not None
                or (prior.invalid_at is not None and prior.invalid_at <= now)
            ):
                reason = "reopened"
            elif prior.review_reason == "reopened":
                reason = prior.review_reason
        return FactRecord(
            uuid=uuid,
            graph_uuid=key.graph_uuid,
            subject_uuid=subject_uuid,
            predicate=predicate,
            object_uuid=piece.value,
            fact=speaker.fact,
            modality=first.modality,
            valid_at=piece.valid_at,
            invalid_at=piece.invalid_at,
            invalidated_by_episode_uuid=closing_claim.episode_uuid
            if closing_claim
            else None,
            disputed=piece.disputed,
            review_reason=reason,
            support_count=support_count,
            confidence=confidence,
            claim_uuids=tuple(claim.uuid for claim in support),
            attributes=speaker.attributes,
            created_at=prior.created_at if prior else now,
            updated_at=prior.updated_at if prior else now,
        )
