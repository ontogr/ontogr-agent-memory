"""Inputs to pure derivation."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from ontogr_mem.models.claims import ReportLink
from ontogr_mem.models.policy import SourceClass


MIN = datetime.min.replace(tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class DerivationClaim:
    """One source's statement about a single slot.

    ``kind`` is ``assert``, ``end`` or ``void`` for an asserted statement or
    marker. A non-asserted modality may be carried in ``modality`` or in
    ``kind`` so that a claim read from the memory store can be routed without a
    second conversion.

    Attributes:
        claim_uuid: Identifier of the claim within the slot.
        value: Stated object entity UUID after merges are followed.
        kind: Assertion or marker kind, or a non-asserted modality name.
        valid_at: Start of the stated validity. None sorts first.
        invalid_at: Stated end of the validity.
        observed_at: Last time a source affirmed the statement.
        recorded_at: When the system recorded the statement.
        source_id: Source that made the statement.
        source_class: Class of the source under the authority policy.
        inferred: Whether the statement was inferred rather than stated.
        hint_down: Levels a document asked to lower the rank by.
        origin_id: Origin of copied text, when one was detected.
        episode_uuid: Episode that carried the statement.
        modality: Modality of the statement. Defaults to ``asserted``.
    """

    claim_uuid: str
    value: str
    kind: str = "assert"
    valid_at: datetime | None = None
    invalid_at: datetime | None = None
    observed_at: datetime | None = None
    recorded_at: datetime | None = None
    source_id: str | None = None
    source_class: SourceClass | str | None = None
    inferred: bool = False
    hint_down: int = 0
    origin_id: str | None = None
    episode_uuid: str = ""
    modality: str = "asserted"


@dataclass(frozen=True, slots=True)
class ReportRank:
    """The credibility of one reported claim's speaker chain.

    Attributes:
        claim_uuid: Reported claim the chain belongs to.
        chain: Speaker names from the original asserter to the last reporter.
        rank: Credibility after the weakest link and hop penalties.
    """

    claim_uuid: str
    chain: tuple[str, ...]
    rank: int


class ReportRanker:
    """Rank reported claims by their weakest speaker and relay count."""

    def __init__(
        self,
        class_rank: Mapping[SourceClass, int],
        predicate_rank: Mapping[SourceClass, int] | None = None,
    ) -> None:
        """Bind the class ranks and any predicate override used by the slot."""
        self._class_rank = class_rank
        self._predicate_rank = predicate_rank or {}

    def report_credibility(
        self, chain_ranks: Sequence[int], hop_penalty: int = 1
    ) -> int:
        """Return the weakest link minus one per extra hop, floored at zero."""
        if not chain_ranks:
            return 0
        return max(0, min(chain_ranks) - hop_penalty * (len(chain_ranks) - 1))

    def rank(self, claim_uuid: str, links: Sequence[ReportLink]) -> ReportRank:
        """Rank one report from the classes of speakers in its chain."""
        chain_ranks = [self._link_rank(link.source_class) for link in links]
        return ReportRank(
            claim_uuid,
            tuple(link.name for link in links),
            self.report_credibility(chain_ranks),
        )

    def notes(self, reports: Sequence[ReportRank]) -> dict[str, list[str]]:
        """Return one explanation note per report, strongest first."""
        ordered = sorted(reports, key=lambda item: (-item.rank, item.claim_uuid))
        return {
            report.claim_uuid: [
                f"report rank {report.rank} via {' -> '.join(report.chain)}"
            ]
            for report in ordered
        }

    def _link_rank(self, source_class: SourceClass) -> int:
        """Return a speaker's class rank under the predicate override."""
        fallback = self._class_rank.get(SourceClass.UNLABELED, 0)
        base = self._class_rank.get(source_class, fallback)
        return self._predicate_rank.get(source_class, base)
