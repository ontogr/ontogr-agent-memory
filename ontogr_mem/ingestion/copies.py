"""Hash-only fingerprints and copy detection for written text."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

from ontogr_mem.memory_store.origin_store import OriginStore
from ontogr_mem.models.common import UUIDFactory


_MASK = (1 << 62) - 1
_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class CopyThresholds:
    """Fixed thresholds that decide whether one text copies another.

    Attributes:
        shingle: Number of consecutive word tokens in one shingle.
        min_tokens: Shorter texts are matched exactly only.
        jaccard: Resemblance threshold for a light edit.
        containment: Share of the smaller shingle set needed for an excerpt.
        min_shingles: Shorter side of a contained pair must have this many shingles.
        boilerplate_origins: Origins needed before a shingle is treated as boilerplate.
        min_shared: Shared shingles needed before a candidate is scored.
        max_candidates: Candidates scored for one new text.
        sample: Keep one shingle in this many sampled positions.
    """

    shingle: int = 3
    min_tokens: int = 12
    jaccard: float = 0.40
    containment: float = 0.80
    min_shingles: int = 10
    boilerplate_origins: int = 2
    min_shared: int = 3
    max_candidates: int = 20
    sample: int = 1


@dataclass(frozen=True, slots=True)
class Fingerprint:
    """Hash-only representation of one normalized text.

    Attributes:
        text_hash: SHA-256 of the whitespace-collapsed, casefolded text.
        shingles: Sampled 62-bit digests of overlapping word triples.
        token_count: Number of word tokens in the normalized text.
    """

    text_hash: str
    shingles: frozenset[int]
    token_count: int


@dataclass(frozen=True, slots=True)
class CopyMatch:
    """An earlier text that a new text copies.

    Attributes:
        text_hash: Exact key of the earlier text.
        origin_id: Origin of the first writer of that text.
        kind: One of resemblance, contains or contained.
        jaccard: Division of shared shingles by their union.
        new_in_old: Share of the new text found in the earlier text.
        old_in_new: Share of the earlier text found in the new text.
    """

    text_hash: str
    origin_id: str
    kind: str
    jaccard: float
    new_in_old: float
    old_in_new: float


@dataclass(frozen=True, slots=True)
class CopyRegistration:
    """Decision made when a text is registered.

    Attributes:
        origin_id: Origin of the first writer of this text or its copy source.
        is_copy: Whether a different first writer was found.
        kind: One of new, exact, resemblance, contains or contained.
        text_hash: Exact key of the registered text.
    """

    origin_id: str
    is_copy: bool
    kind: str
    text_hash: str


class CopyFingerprinter:
    """Turn text into normalized keys and sampled hashed shingles."""

    def __init__(self, thresholds: CopyThresholds | None = None) -> None:
        """Use the fixed copy thresholds unless others are supplied."""
        self._thresholds = thresholds or CopyThresholds()

    def text_key(self, text: str) -> str:
        """Return the SHA-256 key of casefolded, whitespace-collapsed text."""
        normalized = " ".join(text.split()).casefold()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def tokens(self, text: str) -> list[str]:
        """Return word tokens after compatibility normalization and casefolding."""
        normalized = unicodedata.normalize("NFKC", text).casefold()
        return _WORD.findall(normalized)

    def fingerprint(self, text: str) -> Fingerprint:
        """Return the sampled shingle set, or an empty set for short text."""
        tokens = self.tokens(text)
        key = self.text_key(text)
        if len(tokens) < self._thresholds.min_tokens:
            return Fingerprint(key, frozenset(), len(tokens))
        width = self._thresholds.shingle
        shingles = {
            value
            for index in range(len(tokens) - width + 1)
            if (value := self._shingle(tokens[index : index + width]))
            % self._thresholds.sample
            == 0
        }
        return Fingerprint(key, frozenset(shingles), len(tokens))

    def _shingle(self, tokens: list[str]) -> int:
        """Hash one word triple into a 62-bit integer."""
        digest = hashlib.blake2b(" ".join(tokens).encode("utf-8"), digest_size=8)
        return int.from_bytes(digest.digest(), "big") & _MASK


class CopyMatcher:
    """Score one fingerprint against earlier texts under fixed thresholds."""

    def __init__(self, thresholds: CopyThresholds | None = None) -> None:
        """Use the fixed copy thresholds unless others are supplied."""
        self._thresholds = thresholds or CopyThresholds()

    def decide(
        self, new: frozenset[int], old: frozenset[int]
    ) -> tuple[str, float, float, float] | None:
        """Return the copy kind and similarity numbers, or None when independent."""
        if not new or not old:
            return None
        shared = len(new & old)
        if shared < self._thresholds.min_shared:
            return None
        jaccard = shared / len(new | old)
        new_in_old = shared / len(new)
        old_in_new = shared / len(old)
        if jaccard >= self._thresholds.jaccard:
            kind = "resemblance"
        elif (
            old_in_new >= self._thresholds.containment
            and len(old) >= self._thresholds.min_shingles
        ):
            kind = "contains"
        elif (
            new_in_old >= self._thresholds.containment
            and len(new) >= self._thresholds.min_shingles
        ):
            kind = "contained"
        else:
            return None
        return kind, jaccard, new_in_old, old_in_new

    def best_match(
        self,
        fingerprint: Fingerprint,
        candidates: list[tuple[str, str, frozenset[int], int]],
        counts: dict[int, int],
    ) -> CopyMatch | None:
        """Return the earliest, most alike candidate after removing boilerplate."""
        boilerplate = {
            shingle
            for shingle, writers in counts.items()
            if writers >= self._thresholds.boilerplate_origins
        }
        new = fingerprint.shingles - boilerplate
        if len(new) < self._thresholds.min_shingles:
            return None
        best: tuple[tuple[float, int, str], CopyMatch] | None = None
        for text_hash, origin_id, old, seq in candidates:
            decision = self.decide(new, old - boilerplate)
            if decision is None:
                continue
            kind, jaccard, new_in_old, old_in_new = decision
            rank = (jaccard, -seq, text_hash)
            if best is None or rank > best[0]:
                match = CopyMatch(
                    text_hash, origin_id, kind, jaccard, new_in_old, old_in_new
                )
                best = (rank, match)
        return None if best is None else best[1]


class CopyDetector:
    """Register text under the first writer's origin, including light copies."""

    def __init__(
        self,
        fingerprinter: CopyFingerprinter | None = None,
        decider: CopyMatcher | None = None,
        thresholds: CopyThresholds | None = None,
    ) -> None:
        """Bind the fingerprinter, scorer and fixed thresholds."""
        self._thresholds = thresholds or CopyThresholds()
        self._fingerprinter = fingerprinter or CopyFingerprinter(self._thresholds)
        self._decider = decider or CopyMatcher(self._thresholds)

    def register(
        self,
        transaction: OriginStore,
        graph_uuid: str,
        text: str,
        source: str,
    ) -> CopyRegistration:
        """Record one text and return the origin shared by all its copies.

        An exact repeat takes the stored origin directly. A light edit is scored
        against the most shared earlier texts. The same source editing its own
        text keeps that source's origin and is not reported as a copy.
        """
        key = self._fingerprinter.text_key(text)
        source_origin = UUIDFactory.deterministic("origin", source)
        known = transaction.origin_of_text(graph_uuid, key)
        if known is not None:
            return CopyRegistration(known, known != source_origin, "exact", key)
        fingerprint = self._fingerprinter.fingerprint(text)
        match = self._find_match(transaction, graph_uuid, key, fingerprint)
        if match is not None and match.origin_id == source_origin:
            match = None
        origin_id = match.origin_id if match is not None else source_origin
        transaction.insert_origin(
            graph_uuid,
            origin_id,
            key,
            sorted(fingerprint.shingles) if fingerprint else [],
        )
        if match is None:
            return CopyRegistration(origin_id, False, "new", key)
        return CopyRegistration(origin_id, True, match.kind, key)

    def _find_match(
        self,
        transaction: OriginStore,
        graph_uuid: str,
        key: str,
        fingerprint: Fingerprint | None,
    ) -> CopyMatch | None:
        """Score the stored candidates that share one of this text's shingles."""
        if fingerprint is None:
            return None
        shingles = sorted(fingerprint.shingles)
        if not shingles:
            return None
        rows = transaction.origin_candidates(
            graph_uuid, key, shingles, max_candidates=self._thresholds.max_candidates
        )
        if not rows:
            return None
        sets = {
            text_hash: transaction.origin_shingles(graph_uuid, text_hash)
            for text_hash, _, _ in rows
        }
        candidates = [
            (text_hash, origin_id, sets[text_hash], seq)
            for text_hash, origin_id, seq in rows
        ]
        counts = transaction.origin_shingle_counts(graph_uuid, shingles)
        return self._decider.best_match(fingerprint, candidates, counts)
