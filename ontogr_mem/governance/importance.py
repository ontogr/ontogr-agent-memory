"""Feedback weights and importance scores of graph items.

A feedback weight starts neutral and moves toward each feedback score by ``alpha``
of the gap. Between updates it decays toward neutral, so an item that receives no
feedback slowly forgets it. Importance is a weighted sum of recency, frequency and
salience, each in [0, 1].
"""

import math
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import NamedTuple

from ontogr_mem.governance.consolidation_settings import (
    FeedbackSettings,
    ScoringSettings,
)


NEUTRAL = 0.5


class ImportanceTerms(NamedTuple):
    """The score and the three terms it is made of."""

    score: float
    recency: float
    frequency: float
    salience: float


def _decay(weight: float, idle: timedelta, beta: float) -> float:
    """Pull a weight toward neutral by ``(1 - beta)`` per idle day."""
    days = max(0.0, idle.total_seconds() / 86400.0)
    return NEUTRAL + (weight - NEUTRAL) * (1.0 - beta) ** days


def feedback_weight(
    events: Sequence[tuple[datetime, float]],
    now: datetime,
    settings: FeedbackSettings,
) -> float:
    """Fold feedback scores in time order into one weight in [0, 1] at ``now``.

    Args:
        events: Pairs of feedback time and score in [0, 1], oldest first.
        now: Time at which the weight is read.
        settings: Update step and decay.

    Returns:
        The neutral weight when there is no feedback.
    """
    weight = NEUTRAL
    last: datetime | None = None
    for at, score in events:
        if last is not None:
            weight = _decay(weight, at - last, settings.decay_beta)
        weight = max(0.0, min(1.0, weight + settings.alpha * (score - weight)))
        last = at
    if last is None:
        return NEUTRAL
    return _decay(weight, now - last, settings.decay_beta)


def recency(last_seen: datetime, now: datetime, half_life_days: float) -> float:
    """Return exponential decay: 1.0 at ``now``, 0.5 after one half-life."""
    age_days = max(0.0, (now - last_seen).total_seconds() / 86400.0)
    return float(0.5 ** (age_days / half_life_days))


def frequency(count: int, cap: int) -> float:
    """Return a log-scaled count that reaches 1.0 at ``cap`` and stays there."""
    if count <= 0:
        return 0.0
    return min(1.0, math.log1p(count) / math.log1p(cap))


def salience(degree: int, feedback: float, degree_cap: int) -> float:
    """Return half of the capped graph degree and half of the feedback weight."""
    return 0.5 * min(1.0, degree / degree_cap) + 0.5 * feedback


def importance(
    *,
    last_seen: datetime,
    now: datetime,
    count: int,
    degree: int,
    feedback: float,
    settings: ScoringSettings,
) -> ImportanceTerms:
    """Return the weighted sum of the three terms for one item."""
    recency_term = recency(last_seen, now, settings.half_life_days)
    frequency_term = frequency(count, settings.frequency_cap)
    salience_term = salience(degree, feedback, settings.degree_cap)
    total = (
        settings.w_recency * recency_term
        + settings.w_frequency * frequency_term
        + settings.w_salience * salience_term
    )
    return ImportanceTerms(total, recency_term, frequency_term, salience_term)
