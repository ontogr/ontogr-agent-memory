"""Review namespace and derivation-based explanations of edges."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Literal

from ontogr_mem.api.episodes import EpisodeMetadataAssembler
from ontogr_mem.api.graphs import GraphKeyResolver
from ontogr_mem.api.validation import ListQueryValidator
from ontogr_mem.derivation.claims import DerivationClaim, ReportRanker
from ontogr_mem.derivation.derive import ClaimDeriver, Derivation
from ontogr_mem.errors import InvalidRequestError, NotFoundError
from ontogr_mem.governance.policy_resolver import PolicyResolver
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.claims import Claim
from ontogr_mem.models.common import GraphKey, IdentifierValidator, Page
from ontogr_mem.models.edges import Edge
from ontogr_mem.models.ontology import Ontology
from ontogr_mem.models.records import ClaimRecord, FactRecord
from ontogr_mem.models.review import (
    ClaimExplanation,
    ClaimStatus,
    Explanation,
    ReviewItem,
)


_DROPPED = frozenset({"planned", "hypothetical", "reported"})
_REVIEW_STATUSES = frozenset({"open", "accepted", "dismissed"})
_RESOLUTIONS = {"accept": "accepted", "dismiss": "dismissed"}


class ExplanationService:
    """Explain a fact by deriving its slot from the stored claims."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        keys: GraphKeyResolver,
        queries: ListQueryValidator,
    ) -> None:
        """Bind explanation reads to one tenant's memory store."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = keys
        self._queries = queries

    async def explain(self, graph_uuid: str, edge_uuid: str) -> Explanation:
        """Return the rank and outcome of every claim behind one edge.

        Args:
            graph_uuid: Graph that holds the fact.
            edge_uuid: Identifier of the derived fact.

        Returns:
            The edge with one explanation for every claim of its slot.

        Raises:
            InvalidIdentifierError: An identifier is malformed.
            NotFoundError: The fact does not exist in the graph.
        """
        graph_id = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        fact_id = IdentifierValidator.parse_uuid(edge_uuid, "edge_uuid")

        def work(transaction: MemoryStoreTransaction) -> Explanation:
            key = self._keys.resolve(transaction, graph_id)
            facts = transaction.get_facts(key.graph_uuid, [fact_id])
            if not facts:
                raise NotFoundError(f"Edge {fact_id} does not exist")
            fact = facts[0]
            return self._explain_fact(transaction, key, fact)

        return await self._memory_store.read(work)

    def _explain_fact(
        self, transaction: MemoryStoreTransaction, key: GraphKey, fact: FactRecord
    ) -> Explanation:
        """Run derivation on the fact's slot without writing any memory store row."""
        subjects = [fact.subject_uuid]
        root = transaction.resolve_entity(key.graph_uuid, fact.subject_uuid)
        subjects.extend(
            merge.loser_uuid
            for merge in transaction.active_merges(key.graph_uuid)
            if transaction.resolve_entity(key.graph_uuid, merge.loser_uuid) == root
        )
        subjects = list(dict.fromkeys([root, *subjects]))
        claims = transaction.claims_of_slot(key.graph_uuid, subjects, fact.predicate)
        claim_inputs = [
            self._to_derivation_claim(
                claim, transaction.resolve_entity(key.graph_uuid, claim.object_uuid)
            )
            for claim in claims
        ]
        setting = transaction.get_setting(key.tenant, key.graph_uuid, "ontology")
        ontology = (
            Ontology.model_validate(setting) if setting is not None else Ontology()
        )
        cardinality = next(
            (
                edge.cardinality
                for edge in ontology.edge_types
                if edge.name == fact.predicate
            ),
            None,
        )
        conflicts = {
            frozenset((left, right))
            for subject in subjects
            for judgment in transaction.find_judgments(
                key.graph_uuid, subject, fact.predicate
            )
            for pair in judgment.conflicts
            for left, right in [
                (
                    transaction.resolve_entity(key.graph_uuid, pair[0]),
                    transaction.resolve_entity(key.graph_uuid, pair[1]),
                )
            ]
            if left != right
        }
        policy = PolicyResolver().effective(transaction, key)
        results = ClaimDeriver(
            policy=policy,
            predicate=fact.predicate,
            cardinality=cardinality or "judged",
        ).derive_slot(claim_inputs, conflicts)
        statuses = self._statuses(results, claim_inputs)
        ranks = {
            claim_uuid: rank
            for result in results
            for claim_uuid, rank in result.ranks.items()
        }
        notes = {
            claim_uuid: list(value)
            for result in results
            for claim_uuid, value in result.notes.items()
        }
        by_uuid = {claim.uuid: claim for claim in claims}
        ranker = ReportRanker(
            policy.class_rank, policy.predicate_class_rank.get(fact.predicate)
        )
        reports = sorted(
            (
                ranker.rank(claim.uuid, claim.via)
                for claim in claims
                if claim.modality == "reported" and claim.via
            ),
            key=lambda report: (-report.rank, report.claim_uuid),
        )
        for claim_uuid, note in ranker.notes(reports).items():
            notes.setdefault(claim_uuid, []).extend(note)
        order = {report.claim_uuid: index for index, report in enumerate(reports)}
        ordered_inputs = sorted(
            claim_inputs, key=lambda item: order.get(item.claim_uuid, len(order))
        )
        explanations = [
            ClaimExplanation(
                claim=Claim.from_record(by_uuid[item.claim_uuid]),
                rank=ranks.get(item.claim_uuid, 0),
                status=statuses.get(item.claim_uuid, "believed"),
                notes=notes.get(item.claim_uuid, []),
            )
            for item in ordered_inputs
        ]
        endpoints = transaction.get_entities(
            key.graph_uuid, [fact.subject_uuid, fact.object_uuid]
        )
        names = {entity.uuid: entity.name for entity in endpoints}
        episodes = list(
            dict.fromkeys(
                claim.episode_uuid
                for claim in transaction.get_claims(
                    key.graph_uuid, list(fact.claim_uuids)
                )
            )
        )
        metadata = EpisodeMetadataAssembler(transaction, key.graph_uuid).union(episodes)
        edge = Edge.from_record(
            fact,
            source_node_name=names.get(fact.subject_uuid),
            target_node_name=names.get(fact.object_uuid),
            episode_uuids=episodes,
            metadata=metadata,
        )
        return Explanation(edge=edge, claims=explanations)

    def _to_derivation_claim(self, claim: ClaimRecord, value: str) -> DerivationClaim:
        """Convert a memory store claim to the pure derivation input."""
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

    def _statuses(
        self, results: Sequence[Derivation], claims: Sequence[DerivationClaim]
    ) -> dict[str, ClaimStatus]:
        """Map derivation outcomes to the status of each claim."""
        believed = {
            claim_uuid
            for result in results
            for piece in result.pieces
            for claim_uuid in piece.claim_uuids
        }
        overridden = {
            claim_uuid for result in results for claim_uuid in result.overridden
        }
        voided = {claim_uuid for result in results for claim_uuid, _ in result.voided}
        void_markers = {marker for result in results for _, marker in result.voided}
        ignored = {
            claim_uuid for result in results for claim_uuid, _ in result.ignored_markers
        }
        ended = {claim.claim_uuid for claim in claims if claim.kind == "end"}
        dropped = {
            claim.claim_uuid
            for claim in claims
            if claim.modality in _DROPPED or claim.kind in _DROPPED
        }
        statuses: dict[str, ClaimStatus] = {}
        for claim in claims:
            identifier = claim.claim_uuid
            if identifier in ended:
                statuses[identifier] = "ended"
            elif identifier in voided or identifier in void_markers:
                statuses[identifier] = "voided"
            elif identifier in ignored or identifier in dropped:
                statuses[identifier] = "ignored"
            elif identifier in overridden:
                statuses[identifier] = "overridden"
            else:
                statuses[identifier] = (
                    "believed" if identifier in believed else "ignored"
                )
        return statuses


class Reviews:
    """List and resolve review items in one tenant."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        keys: GraphKeyResolver,
        queries: ListQueryValidator,
    ) -> None:
        """Bind the namespace to a memory store, tenant and query validator."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = keys
        self._queries = queries

    async def list(
        self,
        graph_uuid: str,
        *,
        status: str = "open",
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[ReviewItem]:
        """Return one page of review items with the requested status.

        Args:
            graph_uuid: Graph that holds the review items.
            status: One of open, accepted or dismissed.
            page_size: Maximum number of items in the page.
            cursor: Opaque cursor from an earlier page.

        Returns:
            A page of public review items.

        Raises:
            InvalidIdentifierError: The graph identifier is malformed.
            InvalidRequestError: The status or page size is unsupported.
        """
        if status not in _REVIEW_STATUSES:
            raise InvalidRequestError("Unsupported review status.", "status")
        self._queries.validate_list(page_size=page_size)
        graph_id = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")

        def work(transaction: MemoryStoreTransaction) -> Page[ReviewItem]:
            key = self._keys.resolve(transaction, graph_id)
            page = transaction.list_reviews(
                key.graph_uuid,
                status=status,
                page_size=page_size,
                cursor=cursor,
            )
            return Page[ReviewItem](
                items=[ReviewItem.from_record(item) for item in page.items],
                next_cursor=page.next_cursor,
                total_size=page.total_size,
            )

        return await self._memory_store.read(work)

    async def resolve(
        self,
        graph_uuid: str,
        review_uuid: str,
        *,
        resolution: Literal["accept", "dismiss"],
        actor: str,
    ) -> ReviewItem:
        """Resolve a review and record the actor in the audit log.

        Args:
            graph_uuid: Graph that holds the review item.
            review_uuid: Identifier of the review item.
            resolution: Either accept or dismiss.
            actor: Caller recorded as the reviewer.

        Returns:
            The resolved review item.

        Raises:
            InvalidIdentifierError: An identifier is malformed.
            InvalidRequestError: The resolution is unsupported.
            NotFoundError: The review does not exist in the graph.
        """
        if resolution not in _RESOLUTIONS:
            raise InvalidRequestError("Unsupported resolution.", "resolution")
        graph_id = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        review_id = IdentifierValidator.parse_uuid(review_uuid, "review_uuid")
        now = datetime.now(UTC)

        def work(transaction: MemoryStoreTransaction) -> ReviewItem:
            key = self._keys.resolve(transaction, graph_id)
            status = _RESOLUTIONS[resolution]
            record = transaction.resolve_review(
                key.graph_uuid, review_id, status, actor, now
            )
            transaction.append_audit(
                self._tenant,
                actor,
                "review.resolve",
                {
                    "graph_uuid": key.graph_uuid,
                    "review_uuid": review_id,
                    "resolution": status,
                },
            )
            return ReviewItem.from_record(record)

        return await self._memory_store.write(work)
