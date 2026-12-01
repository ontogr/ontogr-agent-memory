"""Per-process token buckets that servers apply to each caller."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal

from ontogr_mem.errors import OntogrMemError


WRITES_PER_MINUTE: Final = 60
"""Default write tokens per caller per minute."""

READS_PER_MINUTE: Final = 600
"""Default read tokens per caller per minute."""

LimitKind = Literal["read", "write"]


class RateLimitedError(OntogrMemError):
    """A caller spent its tokens for one kind of call."""

    code = "rate_limited"


@dataclass
class _Bucket:
    """Tokens left for one caller and kind, and when they were last refilled."""

    tokens: float
    stamp: float


class CallerRateLimiter:
    """Token bucket per caller and kind, held in this process only.

    A new bucket starts full. It refills at the per-minute rate and never holds
    more than one minute of tokens. ``AsyncMemory`` does not call this class;
    servers call ``check`` before they run a request.
    """

    def __init__(
        self,
        *,
        writes_per_minute: int = WRITES_PER_MINUTE,
        reads_per_minute: int = READS_PER_MINUTE,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Set the rates per minute and the clock used for refills."""
        self._writes_per_minute = writes_per_minute
        self._reads_per_minute = reads_per_minute
        self._clock = clock
        # Buckets are never evicted, so memory grows with the number of callers.
        self._buckets: dict[tuple[str, LimitKind], _Bucket] = {}

    def check(self, caller_id: str, kind: LimitKind) -> None:
        """Spend one token for the caller, or refuse when none is left.

        Args:
            caller_id: Id of the caller, as on its principal.
            kind: Which bucket to spend, ``read`` or ``write``.

        Raises:
            RateLimitedError: If the caller's bucket for the kind is empty.
        """
        per_minute = (
            self._writes_per_minute if kind == "write" else self._reads_per_minute
        )
        now = self._clock()
        bucket = self._buckets.setdefault(
            (caller_id, kind), _Bucket(float(per_minute), now)
        )
        bucket.tokens = min(
            float(per_minute),
            bucket.tokens + (now - bucket.stamp) * per_minute / 60.0,
        )
        bucket.stamp = now
        if bucket.tokens < 1.0:
            raise RateLimitedError(f"more than {per_minute} {kind}s per minute")
        bucket.tokens -= 1.0
