"""Reconcile duplicate, superseded and retracted facts within one document."""

from __future__ import annotations

from ontogr_mem.ingestion.document_validators import (
    DocFact,
    DocumentDateResolver,
    DocumentReconcileValidator,
    PairItem,
    ReconcileOutput,
)
from ontogr_mem.ingestion.documents.models import DocumentAnalysisContext
from ontogr_mem.ingestion.documents.prompts import DocumentPromptRunner
from ontogr_mem.models.common import NameNormalizer


class DocumentReconciler:
    """Turn cross-chunk reconciliation decisions into markers and drops."""

    def __init__(self, runner: DocumentPromptRunner) -> None:
        """Use one prompt runner for every reconciliation group."""
        self._runner = runner

    async def reconcile(self, context: DocumentAnalysisContext) -> None:
        """Apply each decision to the claims prepared by the earlier stages."""
        groups: dict[tuple[str, str], list[DocFact]] = {}
        for fact in sorted(context.all_facts.values(), key=lambda item: item.start):
            groups.setdefault(
                (NameNormalizer.key(fact.subject), fact.predicate), []
            ).append(fact)
        for facts in groups.values():
            if len(facts) < 2:
                continue
            lines = "\n".join(
                f"{fact.fact_id}: {fact.text} [quote: '{fact.quote}']" for fact in facts
            )
            output = await self._runner.run(
                "reconcile",
                ReconcileOutput,
                facts=lines,
                document_date=(
                    context.profile.document_date.isoformat()
                    if context.profile.document_date
                    else "unknown"
                ),
            )
            pairs = DocumentReconcileValidator.validate(
                output, {fact.fact_id for fact in facts}
            )
            for pair in pairs:
                await self._apply_pair(pair, context)

    async def _apply_pair(
        self, pair: PairItem, context: DocumentAnalysisContext
    ) -> None:
        """Apply one reconciliation decision to the prepared claims."""
        analysis = context.analysis
        earlier = context.all_facts[pair.earlier]
        later = context.all_facts[pair.later]
        target = context.chunk_analyses[later.chunk_index]
        if pair.relation == "DUPLICATE":
            claim = context.claim_by_fact.get(pair.later)
            if claim is not None:
                target.analysis.claims.remove(claim)
            analysis.counts["reconciled_duplicate"] = (
                analysis.counts.get("reconciled_duplicate", 0) + 1
            )
            return
        kind = "end" if pair.relation == "SUPERSEDES" else "void"
        if pair.relation not in {"SUPERSEDES", "RETRACTED"}:
            return
        marker = context.claims.build(earlier)
        marker.kind = kind
        marker.valid_at = (
            DocumentDateResolver.resolve(
                later.valid_at,
                document_date=context.profile.document_date,
                reference_time=context.reference_time,
            )
            or context.reference_time
        )
        target.analysis.claims.append(marker)
        analysis.counts[f"reconciled_{kind}"] = (
            analysis.counts.get(f"reconciled_{kind}", 0) + 1
        )
