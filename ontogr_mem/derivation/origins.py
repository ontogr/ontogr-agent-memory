"""Resolve and persist the origin of each claim in a slot."""

from dataclasses import replace

from ontogr_mem.ingestion.copies import CopyDetector
from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.records import ClaimRecord


class ClaimOriginResolver:
    """Assign copied claims the origin of their first writer."""

    def __init__(self, detector: CopyDetector | None = None) -> None:
        """Use the shared copy detector unless another is supplied."""
        self._detector = detector or CopyDetector()

    def resolve(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claims: list[ClaimRecord],
    ) -> list[ClaimRecord]:
        """Register the text behind each claim and store the resolved origins."""
        texts: dict[str, str | None] = {}
        updates: dict[str, str] = {}
        resolved: list[ClaimRecord] = []
        for claim in claims:
            source = self._source(claim)
            text = self._text(transaction, key, claim, texts)
            if source is None or text is None:
                resolved.append(claim)
                continue
            registration = self._detector.register(
                transaction, key.graph_uuid, text, source
            )
            updates[claim.uuid] = registration.origin_id
            resolved.append(replace(claim, origin_id=registration.origin_id))
        if updates:
            transaction.update_claim_origins(key.graph_uuid, updates)
        return resolved

    def _source(self, claim: ClaimRecord) -> str | None:
        """Return the identity that first stated a claim, including for reports.

        Source ids are unique only within one source class, so the identity of an
        asserted claim includes its class.
        """
        if claim.modality == "reported" and claim.via:
            return claim.via[0].node_uuid or None
        if claim.source_id is None:
            return None
        return f"{claim.source_class}:{claim.source_id}"

    def _text(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claim: ClaimRecord,
        cache: dict[str, str | None],
    ) -> str | None:
        """Return the episode text that carried a claim, cached per episode."""
        if claim.episode_uuid not in cache:
            episode = transaction.get_episode(key.graph_uuid, claim.episode_uuid)
            cache[claim.episode_uuid] = episode.content if episode else None
        return cache[claim.episode_uuid]
