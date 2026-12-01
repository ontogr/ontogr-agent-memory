"""Build and apply evidence-based authority policy calibration reports."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Literal, Protocol

from ontogr_mem.derivation.claims import DerivationClaim
from ontogr_mem.derivation.derive import ClaimDeriver
from ontogr_mem.derivation.policy import AuthorityRanker
from ontogr_mem.errors import InvalidRequestError, StaleVersionError
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.policy import (
    AuthorityPolicy,
    CalibrationReport,
    CalibrationSuggestion,
    PolicyVersion,
    SourceClass,
)
from ontogr_mem.models.records import ClaimRecord
from ontogr_mem.models.tasks import Task


CalibrationKind = Literal["demote_class", "soften_predicate", "demote_source"]


class PolicySetter(Protocol):
    """Queue a versioned policy update."""

    async def set(
        self,
        policy: AuthorityPolicy,
        *,
        actor: str,
        reason: str,
        expected_version: int,
        graph_uuid: str | None = None,
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue a policy update with an expected version."""


class GraphScopeResolver(Protocol):
    """Resolve a caller graph identifier to its canonical graph key."""

    def resolve(self, transaction: MemoryStoreTransaction, uuid: str) -> GraphKey:
        """Validate and resolve a graph identifier in the tenant."""


@dataclass(slots=True)
class _Group:
    key: str
    kind: CalibrationKind
    claims: int = 0
    errors: float = 0.0
    source_class: SourceClass | None = None
    predicate: str | None = None
    source: str | None = None
    rank: int = 0
    rest_claims: int = 0
    rest_errors: float = 0.0
    already_demoted: bool = False


class WilsonInterval:
    """Calculate Wilson score bounds for weighted correction rates."""

    def calculate(self, errors: float, trials: int) -> tuple[float, float]:
        """Return the 95 percent Wilson interval."""
        proportion = errors / trials
        z_squared = 1.96**2
        denominator = 1 + z_squared / trials
        center = (proportion + z_squared / (2 * trials)) / denominator
        margin = (
            1.96
            * (proportion * (1 - proportion) / trials + z_squared / (4 * trials**2))
            ** 0.5
            / denominator
        )
        return max(0.0, center - margin), min(1.0, center + margin)


class CalibrationCalculator:
    """Turn derivation corrections into bounded policy suggestions."""

    def __init__(self) -> None:
        """Use the fixed confidence level for calibration intervals."""
        self._wilson = WilsonInterval()

    def groups(
        self,
        statistics: dict[tuple[str, str], list[ClaimRecord]],
        policy: AuthorityPolicy,
    ) -> list[_Group]:
        """Count asserted claims and correction signals by group."""
        groups: dict[str, _Group] = {}
        group_keys: dict[str, dict[str, list[str]]] = {}
        error_totals = {"class": 0.0, "predicate": 0.0, "source": 0.0}
        total_claims = 0
        for (_, predicate), records in statistics.items():
            eligible_records = [
                record for record in records if record.modality == "asserted"
            ]
            claims = [self._convert(record) for record in eligible_records]
            records_by_id = {
                claim.claim_uuid: record
                for claim, record in zip(claims, eligible_records, strict=True)
            }
            assertions = {
                claim.claim_uuid: claim
                for claim in claims
                if claim.kind == "assert" and claim.modality == "asserted"
            }
            for claim_uuid in assertions:
                record = records_by_id[claim_uuid]
                total_claims += 1
                associations: tuple[tuple[str, CalibrationKind, str], ...] = (
                    (f"class:{record.source_class}", "demote_class", "class"),
                    (
                        f"class:{record.source_class}|predicate:{predicate}",
                        "soften_predicate",
                        "predicate",
                    ),
                )
                signals = group_keys.setdefault(
                    claim_uuid, {"class": [], "predicate": [], "source": []}
                )
                for key, kind, signal in associations:
                    group = groups.setdefault(key, _Group(key, kind))
                    group.claims += 1
                    group.source_class = SourceClass(record.source_class)
                    group.predicate = predicate if kind == "soften_predicate" else None
                    group.rank = class_rank = policy.class_rank.get(
                        group.source_class, 0
                    )
                    if kind == "demote_class":
                        group.already_demoted = (
                            class_rank
                            < AuthorityPolicy().class_rank[group.source_class]
                        )
                    else:
                        predicate_rank = policy.predicate_class_rank.get(
                            predicate, {}
                        ).get(group.source_class, class_rank)
                        group.rank = predicate_rank
                        group.already_demoted = (
                            class_rank
                            < AuthorityPolicy().class_rank[group.source_class]
                            or predicate_rank < class_rank
                        )
                    signals[signal].append(key)
                source = self._source(record)
                if source:
                    key = f"source:{source}"
                    group = groups.setdefault(key, _Group(key, "demote_source"))
                    group.claims += 1
                    group.source = source
                    group.rank = policy.source_delta.get(source, 0)
                    signals["source"].append(key)

            derivation = ClaimDeriver(
                policy=policy, predicate=predicate, cardinality="single"
            ).derive(claims)
            for target_uuid, marker_uuid in derivation.voided:
                target = assertions.get(target_uuid)
                if target is None or marker_uuid not in records_by_id:
                    continue
                target_record = records_by_id[target_uuid]
                weight = (
                    1.0
                    if derivation.ranks[marker_uuid] > derivation.ranks[target_uuid]
                    else 0.5
                )
                self._add_error(
                    groups,
                    group_keys,
                    error_totals,
                    target_record.uuid,
                    weight=weight,
                    signals=(
                        ("class", "predicate", "source")
                        if target_record.origin_id or target_record.source_id
                        else ("class", "predicate")
                    ),
                )
            for marker_uuid, reason in derivation.ignored_markers:
                marker_record = records_by_id.get(marker_uuid)
                if (
                    marker_record is None
                    or marker_record.kind != "void"
                    or not reason.startswith("outranked by ")
                ):
                    continue
                claim_uuid = reason.removeprefix("outranked by ")
                record = records_by_id.get(claim_uuid)
                if record is not None and (record.origin_id or record.source_id):
                    self._add_error(
                        groups,
                        group_keys,
                        error_totals,
                        record.uuid,
                        weight=0.2,
                        signals=("source",),
                    )

        for group in groups.values():
            signal = {
                "demote_class": "class",
                "soften_predicate": "predicate",
                "demote_source": "source",
            }[group.kind]
            group.rest_claims = total_claims - group.claims
            group.rest_errors = max(0.0, error_totals[signal] - group.errors)
        return list(groups.values())

    def suggestions(self, groups: list[_Group]) -> list[CalibrationSuggestion]:
        """Suggest only groups separated from their raw-observation complement."""
        candidates: list[tuple[_Group, float, float]] = []
        for group in groups:
            if group.claims < 20 or group.errors < 3:
                continue
            low, high = self._wilson.calculate(
                min(group.errors, group.claims), group.claims
            )
            rest_claims = group.rest_claims
            if rest_claims <= 0:
                continue
            _, rest_high = self._wilson.calculate(
                min(group.rest_errors, rest_claims), rest_claims
            )
            if low > rest_high:
                candidates.append((group, low, high))

        class_groups = {
            group.source_class
            for group, _, _ in candidates
            if group.kind == "demote_class"
        }
        suggestions: list[CalibrationSuggestion] = []
        for group, low, high in candidates:
            if group.kind == "soften_predicate" and group.source_class in class_groups:
                continue
            if group.already_demoted:
                continue
            if group.kind == "demote_source" and group.rank <= -2:
                continue
            if group.kind != "demote_source" and group.rank <= 0:
                continue
            suggestions.append(
                CalibrationSuggestion(
                    id=hashlib.sha256(group.key.encode()).hexdigest()[:12],
                    kind=group.kind,
                    source_class=group.source_class,
                    predicate=group.predicate,
                    source=group.source,
                    delta=-min(2, max(1, group.rank)),
                    claims=group.claims,
                    errors=group.errors,
                    interval_low=low,
                    interval_high=high,
                    preview={"slots_changed": 0, "claims_lowered": 0},
                )
            )
        return suggestions

    def suggested_policy(
        self,
        policy: AuthorityPolicy,
        suggestions: list[CalibrationSuggestion],
        selected: set[str],
    ) -> AuthorityPolicy:
        """Apply only selected negative deltas, capped at two rank points."""
        class_rank = dict(policy.class_rank)
        predicate_rank = {
            predicate: dict(ranks)
            for predicate, ranks in policy.predicate_class_rank.items()
        }
        source_delta = dict(policy.source_delta)
        for item in suggestions:
            if item.id not in selected:
                continue
            delta = max(-2, min(-1, item.delta))
            if item.kind == "demote_class" and item.source_class is not None:
                class_rank[item.source_class] = max(
                    0, class_rank.get(item.source_class, 0) + delta
                )
            elif (
                item.kind == "soften_predicate"
                and item.source_class is not None
                and item.predicate
            ):
                ranks = predicate_rank.setdefault(item.predicate, {})
                current = ranks.get(
                    item.source_class, class_rank.get(item.source_class, 0)
                )
                ranks[item.source_class] = max(0, current + delta)
            elif item.kind == "demote_source" and item.source:
                source_delta[item.source] = source_delta.get(item.source, 0) + delta
        return policy.model_copy(
            update={
                "class_rank": class_rank,
                "predicate_class_rank": predicate_rank,
                "source_delta": source_delta,
            }
        )

    def token(self, graph_uuid: str | None, version: PolicyVersion) -> str:
        """Bind the policy scope, version and canonical payload in a token."""
        canonical = json.dumps(
            {
                "policy": version.policy.model_dump(mode="json"),
                "version": version.version,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        return f"{graph_uuid or ''}:{version.version}:{digest}"

    def preview(
        self,
        statistics: dict[tuple[str, str], list[ClaimRecord]],
        policy: AuthorityPolicy,
        suggestions: list[CalibrationSuggestion],
    ) -> None:
        """Count derived slot changes and lowered assertions without writing."""
        current_ranker = AuthorityRanker(policy)
        for suggestion in suggestions:
            updated = self.suggested_policy(policy, [suggestion], {suggestion.id})
            changed_ranker = AuthorityRanker(updated)
            slots_changed = 0
            claims_lowered = 0
            for (_, predicate), records in statistics.items():
                derivation_claims = [
                    self._convert(record)
                    for record in records
                    if record.modality == "asserted"
                    and record.kind in ("assert", "end", "void")
                ]
                before = ClaimDeriver(
                    policy=policy, predicate=predicate, cardinality="single"
                ).derive(derivation_claims)
                after = ClaimDeriver(
                    policy=updated, predicate=predicate, cardinality="single"
                ).derive(derivation_claims)
                for record in records:
                    if record.kind != "assert" or record.modality != "asserted":
                        continue
                    claim = self._convert(record)
                    if changed_ranker.rank_of(
                        claim, predicate
                    ) < current_ranker.rank_of(claim, predicate):
                        claims_lowered += 1
                slots_changed += int(before != after)
            suggestion.preview = {
                "slots_changed": slots_changed,
                "claims_lowered": claims_lowered,
            }

    def _source(self, record: ClaimRecord) -> str | None:
        """Return the origin that stands behind a claim for source calibration."""
        return record.origin_id or record.source_id

    def _convert(self, record: ClaimRecord) -> DerivationClaim:
        return DerivationClaim(
            claim_uuid=record.uuid,
            value=record.object_uuid,
            kind=record.kind,
            valid_at=record.valid_at,
            invalid_at=record.invalid_at,
            observed_at=record.observed_at,
            recorded_at=record.recorded_at,
            source_id=record.source_id,
            source_class=record.source_class,
            inferred=record.inferred,
            hint_down=record.hint_down,
            origin_id=record.origin_id,
            episode_uuid=record.episode_uuid,
            modality=record.modality,
        )

    def _add_error(
        self,
        groups: dict[str, _Group],
        group_keys: dict[str, dict[str, list[str]]],
        totals: dict[str, float],
        claim_uuid: str,
        *,
        weight: float,
        signals: tuple[str, ...],
    ) -> None:
        for signal in signals:
            totals[signal] += weight
            for key in group_keys[claim_uuid][signal]:
                groups[key].errors += weight


class CalibrationService:
    """Read reports and submit selected policy changes through policy.set."""

    def __init__(
        self,
        memory_store: MemoryStore,
        policy_service: PolicySetter,
        tenant: str,
        keys: GraphScopeResolver,
    ) -> None:
        """Bind report and apply operations to one tenant's memory store and policy."""
        self._memory_store = memory_store
        self._policy_service = policy_service
        self._tenant = tenant
        self._keys = keys
        self._calculator = CalibrationCalculator()

    async def report(self, graph_uuid: str | None = None) -> CalibrationReport:
        """Return a read-only calibration report for a graph or tenant."""
        scope = await self._scope(graph_uuid)
        version = await self._memory_store.read(
            lambda transaction: (
                transaction.current_policy(self._tenant, scope or "")
                or PolicyVersion.default(scope or "")
            )
        )
        statistics = await self._memory_store.read(
            lambda transaction: transaction.correction_statistics(self._tenant, scope)
        )
        groups = self._calculator.groups(statistics, version.policy)
        suggestions = self._calculator.suggestions(groups)
        self._calculator.preview(statistics, version.policy, suggestions)
        return CalibrationReport(
            report_token=self._calculator.token(scope, version),
            policy_version=version.version,
            suggestions=suggestions,
        )

    async def apply(
        self,
        report_token: str,
        suggestion_ids: list[str],
        *,
        actor: str,
        graph_uuid: str | None = None,
        idempotency_key: str | None = None,
    ) -> Task:
        """Validate a report and queue selected changes using policy.set."""
        if not suggestion_ids:
            raise InvalidRequestError(
                "Select at least one suggestion.", "suggestion_ids"
            )
        report = await self.report(graph_uuid)
        if report.report_token != report_token:
            raise StaleVersionError("The calibration report is stale.", "report_token")
        available = {item.id for item in report.suggestions}
        if set(suggestion_ids) - available:
            raise InvalidRequestError(
                "Unknown calibration suggestion.", "suggestion_ids"
            )
        scope = await self._scope(graph_uuid)
        version = await self._memory_store.read(
            lambda transaction: (
                transaction.current_policy(self._tenant, scope or "")
                or PolicyVersion.default(scope or "")
            )
        )
        policy = self._calculator.suggested_policy(
            version.policy, report.suggestions, set(suggestion_ids)
        )
        return await self._policy_service.set(
            policy,
            actor=actor,
            reason="Applied calibration suggestions",
            expected_version=version.version,
            graph_uuid=graph_uuid,
            idempotency_key=idempotency_key,
        )

    async def _scope(self, graph_uuid: str | None) -> str | None:
        """Resolve graph identifiers before policy and claim reads."""
        if graph_uuid is None:
            return None
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, graph_uuid)
        )
        return key.graph_uuid
