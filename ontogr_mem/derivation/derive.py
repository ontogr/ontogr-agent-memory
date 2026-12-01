"""Pure derivation of a believed timeline from claims."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Literal

from ontogr_mem.derivation.claims import MIN, DerivationClaim
from ontogr_mem.derivation.policy import AuthorityRanker
from ontogr_mem.models.policy import AuthorityPolicy


_DROPPED_MODALITIES = frozenset({"planned", "hypothetical", "reported"})
_SPECIAL_MODALITIES = frozenset({"obligation", "permission"})
_MODALITY_KINDS = _DROPPED_MODALITIES | _SPECIAL_MODALITIES


@dataclass(frozen=True, slots=True)
class TimelineSegment:
    """One stretch of the believed timeline for a slot.

    Attributes:
        claim_uuids: Claims that support this stretch.
        value: Believed value, an object entity UUID.
        valid_at: Start of the stretch.
        invalid_at: End of the stretch, or None while it is open.
        disputed: Whether equal-ranked claims disagree at the start.
        closed_by_claim_uuid: Claim or marker that closed an open stretch.
    """

    claim_uuids: tuple[str, ...]
    value: str
    valid_at: datetime
    invalid_at: datetime | None
    disputed: bool = False
    closed_by_claim_uuid: str | None = None


@dataclass(frozen=True)
class Derivation:
    """The believed timeline of one slot, with the reason for each decision.

    Attributes:
        pieces: Believed stretches, sorted by start.
        overridden: Claims wholly covered by a higher-ranked affirmation.
        voided: Pairs of removed claim UUID and void marker UUID.
        ignored_markers: Pairs of marker UUID and the reason it was ignored.
        disputes: Groups of equal-ranked claims that disagree at one start.
        extents: Affirmed span of each live claim.
        ranks: Rank of each claim under the policy.
        notes: Status notes by claim UUID.
    """

    pieces: tuple[TimelineSegment, ...]
    overridden: tuple[str, ...]
    voided: tuple[tuple[str, str], ...]
    ignored_markers: tuple[tuple[str, str], ...]
    disputes: tuple[tuple[str, ...], ...]
    extents: Mapping[str, tuple[datetime, datetime]]
    ranks: Mapping[str, int]
    notes: Mapping[str, tuple[str, ...]]

    def value_at(self, moment: datetime) -> str | None:
        """Return the believed value at ``moment``, or None when there is none."""
        for piece in self.pieces:
            if piece.valid_at <= moment and (
                piece.invalid_at is None or moment < piece.invalid_at
            ):
                return piece.value
        return None


class ClaimDeriver:
    """Derive the believed timeline of one slot from its claims."""

    def __init__(
        self,
        *,
        policy: AuthorityPolicy,
        predicate: str,
        cardinality: Literal["single", "multi", "judged"],
    ) -> None:
        """Bind the policy, predicate and cardinality used for the slot."""
        self._policy = policy
        self._predicate = predicate
        self._cardinality = cardinality
        self._ranker = AuthorityRanker(policy)

    def derive(self, claims: Sequence[DerivationClaim]) -> Derivation:
        """Derive the believed timeline of one slot.

        The result depends only on the set of claims, the policy and the markers.
        It does not depend on claim order. Asserted claims and their end or void
        markers take part; other modalities are ignored by this method.

        Args:
            claims: Claims of one slot, in any order.

        Returns:
            The believed timeline and the reason for each decision.
        """
        asserted = [claim for claim in claims if self._modality(claim) == "asserted"]
        return self._derive(asserted, multivalued=self._cardinality == "multi")

    def derive_slot(
        self,
        claims: Sequence[DerivationClaim],
        conflicts: set[frozenset[str]],
    ) -> list[Derivation]:
        """Derive the facts of one slot under its cardinality and modalities.

        A declared ``single`` slot resolves conflicts and a ``multi`` slot keeps
        every value. An undeclared slot is ``judged``: only values linked by a
        stored judgment conflict. Obligations and permissions keep their stated
        intervals without conflicting. Planned, hypothetical and reported claims
        make no fact.

        Args:
            claims: Claims of one slot, in any order.
            conflicts: Pairs of values that a stored judgment links.

        Returns:
            One derivation per resolved component or special claim.
        """
        asserted: list[DerivationClaim] = []
        special: list[DerivationClaim] = []
        dropped: list[DerivationClaim] = []
        for claim in claims:
            modality = self._modality(claim)
            if modality in _DROPPED_MODALITIES:
                dropped.append(claim)
            elif modality in _SPECIAL_MODALITIES:
                special.append(claim)
            else:
                asserted.append(claim)

        results: list[Derivation] = []
        if self._cardinality == "single":
            results.append(self._derive(asserted, multivalued=False))
        elif self._cardinality == "multi":
            results.append(self._derive(asserted, multivalued=True))
        else:
            results.extend(self._derive_judged(asserted, conflicts))

        for claim in special:
            markers = [
                other
                for other in claims
                if self._modality(other) == "asserted"
                and other.kind in ("end", "void")
                and self._norm(other.value) == self._norm(claim.value)
            ]
            results.append(
                self._derive(
                    [replace(claim, kind="assert"), *markers], multivalued=True
                )
            )

        if dropped:
            notes = {
                claim.claim_uuid: (f"ignored: {self._modality(claim)} modality",)
                for claim in dropped
            }
            if results:
                first = results[0]
                results[0] = replace(first, notes={**first.notes, **notes})
            else:
                results.append(Derivation((), (), (), (), (), {}, {}, notes))
        return results

    def _derive(
        self,
        claims: Sequence[DerivationClaim],
        *,
        multivalued: bool,
    ) -> Derivation:
        """Derive one timeline with explicit conflict resolution.

        The result depends only on the set of claims, the policy and the markers.
        It does not depend on claim order. Asserted claims and their end or void
        markers take part; other modalities are ignored by this method.

        Args:
            claims: Claims of one slot, in any order.
            multivalued: Keep every value instead of resolving conflicts by rank.

        Returns:
            The believed timeline and the reason for each decision.
        """
        active: list[DerivationClaim] = []
        for claim in claims:
            kind = self._assertion_kind(claim)
            if kind is not None:
                active.append(
                    claim if claim.kind == kind else replace(claim, kind=kind)
                )

        ranks = {c.claim_uuid: self._ranker.rank_of(c, self._predicate) for c in active}
        notes: dict[str, list[str]] = {c.claim_uuid: [] for c in active}
        asserts = {c.claim_uuid: c for c in active if c.kind == "assert"}
        ends = {claim_uuid: c.invalid_at for claim_uuid, c in asserts.items()}
        voided, ignored, ended_by = self._apply_markers(
            active, asserts, ranks, ends, notes
        )
        gone = {claim_uuid for claim_uuid, _ in voided}
        live = {c: claim for c, claim in asserts.items() if c not in gone}

        extents: dict[str, tuple[datetime, datetime]] = {}
        for claim_uuid, claim in live.items():
            start = claim.valid_at or MIN
            extents[claim_uuid] = (
                start,
                max(start, self._affirmed_end(claim, ends[claim_uuid])),
            )

        disputes = () if multivalued else self._find_disputes(live, extents, ranks)
        disputed_ids = {claim_uuid for group in disputes for claim_uuid in group}
        overridden: list[str] = []
        pieces = self._build_pieces(
            live,
            extents=extents,
            ends=ends,
            ranks=ranks,
            notes=notes,
            overridden=overridden,
            ended_by=ended_by,
            disputed_ids=disputed_ids,
            multivalued=multivalued,
        )
        final = self._finalize_pieces(pieces, multivalued)
        return Derivation(
            pieces=self._merge_pieces(final),
            overridden=tuple(sorted(overridden)),
            voided=tuple(sorted(voided)),
            ignored_markers=tuple(sorted(ignored)),
            disputes=disputes,
            extents=extents,
            ranks=ranks,
            notes={claim_uuid: tuple(value) for claim_uuid, value in notes.items()},
        )

    def _derive_judged(
        self,
        claims: Sequence[DerivationClaim],
        conflicts: set[frozenset[str]],
    ) -> list[Derivation]:
        """Derive each component linked by stored judgments as a single slot."""
        values = {self._norm(claim.value) for claim in claims}
        parent = {value: value for value in values}

        def find(value: str) -> str:
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value

        for pair in conflicts:
            members = [
                self._norm(value) for value in pair if self._norm(value) in parent
            ]
            if len(members) < 2:
                continue
            for other in members[1:]:
                root_a, root_b = find(members[0]), find(other)
                if root_a != root_b:
                    parent[root_b] = root_a

        components: dict[str, set[str]] = {}
        for value in values:
            components.setdefault(find(value), set()).add(value)

        results: list[Derivation] = []
        for members in components.values():
            subset = [claim for claim in claims if self._norm(claim.value) in members]
            results.append(self._derive(subset, multivalued=len(members) == 1))
        return results

    def _apply_markers(
        self,
        claims: Sequence[DerivationClaim],
        asserts: Mapping[str, DerivationClaim],
        ranks: Mapping[str, int],
        ends: dict[str, datetime | None],
        notes: dict[str, list[str]],
    ) -> tuple[list[tuple[str, str]], list[tuple[str, str]], dict[str, str]]:
        """Apply void and end markers, gated by rank.

        A lower-ranked end still applies after the claim's last confirmation,
        because the claim could not have known about the later change.
        """
        # A correction is a void recorded in one episode with a replacement that
        # restates the same value, as an edge update writes them.
        restated = {
            (claim.episode_uuid, self._norm(claim.value)) for claim in asserts.values()
        }
        voided: list[tuple[str, str]] = []
        ignored: list[tuple[str, str]] = []
        ended_by: dict[str, str] = {}
        for marker in sorted(
            (c for c in claims if c.kind in ("end", "void")),
            key=lambda c: c.claim_uuid,
        ):
            target = self._norm(marker.value)
            moment = marker.valid_at
            for claim_uuid in sorted(asserts):
                claim = asserts[claim_uuid]
                if self._norm(claim.value) != target:
                    continue
                # A correction voids the statements made before it, never its
                # own replacement or one that a later correction recorded.
                if (
                    marker.kind == "void"
                    and marker.episode_uuid is not None
                    and (marker.episode_uuid, target) in restated
                    and (
                        claim.episode_uuid == marker.episode_uuid
                        or (claim.recorded_at or MIN) > (marker.recorded_at or MIN)
                    )
                ):
                    continue
                if marker.kind == "end":
                    start = claim.valid_at or MIN
                    confirmed = claim.invalid_at
                    if (
                        moment is None
                        or moment <= start
                        or (confirmed is not None and confirmed <= moment)
                    ):
                        continue
                if ranks[marker.claim_uuid] >= ranks[claim_uuid]:
                    if marker.kind == "void":
                        voided.append((claim_uuid, marker.claim_uuid))
                        notes[claim_uuid].append(f"voided by {marker.claim_uuid}")
                    elif moment is not None and self._is_earlier_end(
                        moment, ends[claim_uuid]
                    ):
                        ends[claim_uuid] = moment
                        ended_by[claim_uuid] = marker.claim_uuid
                        notes[claim_uuid].append(
                            f"ended at {moment:%Y-%m-%d} by {marker.claim_uuid}"
                        )
                elif (
                    marker.kind == "end"
                    and moment is not None
                    and moment >= self._affirmed_end(claim, claim.invalid_at)
                ):
                    if self._is_earlier_end(moment, ends[claim_uuid]):
                        ends[claim_uuid] = moment
                        ended_by[claim_uuid] = marker.claim_uuid
                        notes[claim_uuid].append(
                            f"ended at {moment:%Y-%m-%d} by {marker.claim_uuid} "
                            "after its last confirmation"
                        )
                else:
                    ignored.append((marker.claim_uuid, f"outranked by {claim_uuid}"))
                    notes[marker.claim_uuid].append(
                        f"ignored: outranked by {claim_uuid}"
                    )
        return voided, ignored, ended_by

    def _is_earlier_end(self, moment: datetime, current_end: datetime | None) -> bool:
        """Return whether an end at ``moment`` is earlier than the current end."""
        return current_end is None or moment < current_end

    def _find_disputes(
        self,
        live: Mapping[str, DerivationClaim],
        extents: Mapping[str, tuple[datetime, datetime]],
        ranks: Mapping[str, int],
    ) -> tuple[tuple[str, ...], ...]:
        """Group equal-ranked claims that start together with different values."""
        disputes: list[tuple[str, ...]] = []
        for rank in sorted(set(ranks.values())):
            layer = [claim_uuid for claim_uuid in live if ranks[claim_uuid] == rank]
            by_start: dict[datetime, list[str]] = {}
            for claim_uuid in layer:
                by_start.setdefault(extents[claim_uuid][0], []).append(claim_uuid)
            for group in by_start.values():
                if (
                    len({self._norm(live[claim_uuid].value) for claim_uuid in group})
                    > 1
                ):
                    disputes.append(tuple(sorted(group)))
        return tuple(sorted(set(disputes)))

    def _remaining_spans(
        self,
        start: datetime,
        end: datetime,
        other: list[tuple[datetime, datetime]],
    ) -> list[tuple[datetime, datetime]]:
        """Return the parts of one span that no covering span overlaps."""
        remaining = [(start, end)]
        for a, b in sorted(other):
            nxt: list[tuple[datetime, datetime]] = []
            for x, y in remaining:
                if y <= a or b <= x or (x == y and not (a <= x < b)):
                    nxt.append((x, y))
                    continue
                if x < a:
                    nxt.append((x, a))
                if b < y:
                    nxt.append((b, y))
            remaining = nxt
        if start == end:
            remaining = [] if any(a <= start < b for a, b in other) else [(start, end)]
        return remaining

    def _build_pieces(
        self,
        live: Mapping[str, DerivationClaim],
        *,
        extents: Mapping[str, tuple[datetime, datetime]],
        ends: Mapping[str, datetime | None],
        ranks: Mapping[str, int],
        notes: dict[str, list[str]],
        overridden: list[str],
        ended_by: Mapping[str, str],
        disputed_ids: set[str],
        multivalued: bool,
    ) -> list[tuple[TimelineSegment, bool]]:
        """Clip each live claim to the part no stronger claim affirms."""
        pieces: list[tuple[TimelineSegment, bool]] = []
        if multivalued:
            for claim_uuid in sorted(live):
                start, _ = extents[claim_uuid]
                piece = TimelineSegment(
                    (claim_uuid,),
                    live[claim_uuid].value,
                    start,
                    ends[claim_uuid],
                    claim_uuid in disputed_ids,
                    ended_by.get(claim_uuid),
                )
                pieces.append((piece, False))
            return pieces

        covered: list[tuple[datetime, datetime, str]] = []
        for rank in sorted({ranks[claim_uuid] for claim_uuid in live}, reverse=True):
            layer = sorted(
                (c for c in live if ranks[c] == rank),
                key=lambda c: (extents[c][0], c),
            )
            layer_pieces: list[tuple[datetime, datetime, datetime, str]] = []
            for claim_uuid in sorted(
                layer, key=lambda c: (extents[c][0], c), reverse=True
            ):
                value = self._norm(live[claim_uuid].value)
                start, end = extents[claim_uuid]
                other = [(a, b) for a, b, v in covered if v != value]
                other += [
                    (a, b) for st, a, b, v in layer_pieces if v != value and st > start
                ]
                remaining = self._remaining_spans(start, end, other)
                if not remaining:
                    overridden.append(claim_uuid)
                    notes[claim_uuid].append(
                        "overridden: wholly covered by other claims"
                    )
                    continue
                if remaining != [(start, end)]:
                    notes[claim_uuid].append(
                        "clipped to the part no stronger claim affirms"
                    )
                for x, y in remaining:
                    persists = ends[claim_uuid] is None and y == extents[claim_uuid][1]
                    piece = TimelineSegment(
                        (claim_uuid,),
                        live[claim_uuid].value,
                        x,
                        y,
                        claim_uuid in disputed_ids,
                        ended_by.get(claim_uuid),
                    )
                    pieces.append((piece, persists))
                    layer_pieces.append((start, x, y, value))
            covered.extend((a, b, v) for _, a, b, v in layer_pieces)
        return pieces

    def _finalize_pieces(
        self, pieces: list[tuple[TimelineSegment, bool]], multivalued: bool
    ) -> list[TimelineSegment]:
        """Extend each persisting stretch to the start of the next one."""
        pieces.sort(key=lambda item: (item[0].valid_at, item[0].claim_uuids[0]))
        final: list[TimelineSegment] = []
        for index, (piece, persists) in enumerate(pieces):
            invalid_at = piece.invalid_at
            closed_by = piece.closed_by_claim_uuid
            if persists and not multivalued:
                following = [
                    (next_piece.valid_at, next_piece.claim_uuids[0])
                    for next_piece, _ in pieces[index + 1 :]
                    if next_piece.valid_at >= (piece.invalid_at or MIN)
                    and next_piece.valid_at > piece.valid_at
                ]
                if following:
                    invalid_at, closed_by = min(following)
                else:
                    invalid_at = None
            final.append(
                replace(piece, invalid_at=invalid_at, closed_by_claim_uuid=closed_by)
            )
        return final

    def _merge_pieces(
        self, final: Sequence[TimelineSegment]
    ) -> tuple[TimelineSegment, ...]:
        """Combine pieces of one value whose stretches of time overlap or touch."""
        merged: list[TimelineSegment] = []
        latest: dict[str, int] = {}
        for piece in sorted(
            final, key=lambda item: (item.valid_at, item.claim_uuids[0])
        ):
            value = self._norm(piece.value)
            index = latest.get(value)
            last = None if index is None else merged[index]
            if (
                index is None
                or last is None
                or (last.invalid_at is not None and piece.valid_at > last.invalid_at)
            ):
                latest[value] = len(merged)
                merged.append(piece)
                continue
            merged[index] = replace(
                last,
                claim_uuids=last.claim_uuids + piece.claim_uuids,
                invalid_at=(
                    None
                    if last.invalid_at is None or piece.invalid_at is None
                    else max(last.invalid_at, piece.invalid_at)
                ),
                disputed=last.disputed or piece.disputed,
                closed_by_claim_uuid=(
                    None
                    if last.invalid_at is None or piece.invalid_at is None
                    else piece.closed_by_claim_uuid or last.closed_by_claim_uuid
                ),
            )
        return tuple(merged)

    def _norm(self, value: str) -> str:
        """Normalize a value for comparison of claims about the same slot."""
        return " ".join(value.split()).casefold()

    def _assertion_kind(self, claim: DerivationClaim) -> str | None:
        """Return the assertion or marker kind, or None for another modality."""
        if claim.kind in ("assert", "end", "void"):
            return claim.kind
        if claim.kind == "asserted":
            return "assert"
        return None

    def _modality(self, claim: DerivationClaim) -> str:
        """Return the claim's modality, accepting it in either field."""
        if claim.modality != "asserted":
            return claim.modality
        if claim.kind in _MODALITY_KINDS:
            return claim.kind
        return "asserted"

    def _affirmed_end(
        self, claim: DerivationClaim, stated_end: datetime | None
    ) -> datetime:
        """Return the last instant the claim affirms its value."""
        if stated_end is not None:
            return stated_end
        return claim.observed_at or claim.recorded_at or MIN
