"""Compute one consolidation run from stored rows, without writing anything.

Each node and each current edge gets an importance score from its recency, access
count, mention or claim count, degree and feedback weight. Current edges whose score
is below the archive threshold, and that are old enough, are queued for archiving.
Nodes are scored but never archived, because archiving a node would detach its
current edges from the projection.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

from ontogr_mem.governance.consolidation_settings import ConsolidationSettings
from ontogr_mem.governance.importance import feedback_weight, importance
from ontogr_mem.models.consolidation import (
    ArchivedItem,
    ImportanceScore,
    ItemActivity,
)


@dataclass(frozen=True, slots=True)
class ConsolidationPlan:
    """The scores and archive decisions of one run.

    Attributes:
        scores: One score per node and per current edge.
        archive: Edges the run archives. Edges already archived are not repeated.
    """

    scores: list[ImportanceScore]
    archive: list[ArchivedItem]

    def counts(self, *, applied: bool) -> dict[str, int]:
        """Return the named counts that a task result reports.

        Args:
            applied: Whether the archive decisions were written.
        """
        return {
            "nodes": sum(1 for score in self.scores if score.kind == "entity"),
            "edges": sum(1 for score in self.scores if score.kind == "fact"),
            "to_archive": len(self.archive),
            "archived": len(self.archive) if applied else 0,
        }


def plan_run(
    *,
    activity: list[ItemActivity],
    feedback: dict[str, list[tuple[datetime, float]]],
    archived: frozenset[str],
    now: datetime,
    settings: ConsolidationSettings,
) -> ConsolidationPlan:
    """Score every item and choose the edges to archive.

    Args:
        activity: Scoring inputs of every node and current edge.
        feedback: Feedback of each target, as (time, score), oldest first.
        archived: Edges that are already archived.
        now: Time of the run.
        settings: Feedback, scoring and archive thresholds.
    """
    scores: list[ImportanceScore] = []
    archive: list[ArchivedItem] = []
    minimum_age = timedelta(days=settings.prune.min_age_days)
    for item in activity:
        weight = feedback_weight(
            feedback.get(item.target_uuid, []), now, settings.feedback
        )
        terms = importance(
            last_seen=max([item.created_at, *item.accesses]),
            now=now,
            count=item.count + len(item.accesses),
            degree=item.degree,
            feedback=weight,
            settings=settings.scoring,
        )
        score = ImportanceScore(
            target_uuid=item.target_uuid,
            kind=item.kind,
            score=terms.score,
            recency=terms.recency,
            frequency=terms.frequency,
            salience=terms.salience,
            feedback=weight,
            computed_at=now,
        )
        scores.append(score)
        if (
            item.kind == "fact"
            and item.target_uuid not in archived
            and terms.score < settings.prune.archive_below
            and now - item.created_at >= minimum_age
        ):
            archive.append(
                ArchivedItem(
                    target_uuid=item.target_uuid,
                    kind="fact",
                    reason=f"score {terms.score:.3f}",
                    archived_at=now,
                )
            )
    return ConsolidationPlan(scores=scores, archive=archive)
