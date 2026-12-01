"""Build the claim rows of validated document facts."""

from __future__ import annotations

from datetime import datetime

from ontogr_mem.ingestion.document_validators import DocFact, DocumentDateResolver
from ontogr_mem.ingestion.documents.registry import DocumentNameCanonicalizer
from ontogr_mem.ingestion.extraction import AnalysisClaim
from ontogr_mem.models.documents import DocumentProfile
from ontogr_mem.models.policy import SourceClass


class DocumentClaimFactory:
    """Build claims that share one document's source and time settings."""

    def __init__(
        self,
        *,
        profile: DocumentProfile,
        source_id: str,
        source_class: SourceClass | None,
        reference_time: datetime,
        canonicalizer: DocumentNameCanonicalizer,
    ) -> None:
        """Bind claim construction to one document analysis."""
        self._profile = profile
        self._source_id = source_id
        self._source_class = source_class
        self._reference_time = reference_time
        self._canonicalizer = canonicalizer

    def build(self, fact: DocFact) -> AnalysisClaim:
        """Build the claim row of one validated document fact."""
        valid_at = DocumentDateResolver.resolve(
            fact.valid_at,
            document_date=self._profile.document_date,
            reference_time=self._reference_time,
        )
        return AnalysisClaim(
            subject=self._canonicalizer.canonical(fact.subject),
            predicate=fact.predicate,
            object_name=self._canonicalizer.canonical(fact.object_text),
            fact=fact.text,
            kind="void" if fact.retracted else "assert",
            modality="asserted",
            valid_at=valid_at or self._reference_time,
            invalid_at=None,
            observed_at=self._reference_time,
            source_id=self._source_id,
            source_class=self._source_class or SourceClass.UNLABELED,
            inferred=False,
            hint_down=1 if self._profile.hint_down else 0,
            via=[],
        )
