"""Check facts that a host extracted from source text and analyze them.

The host sends the source text and the facts it read from it. Each fact is checked
with the claim checks that extraction applies to model output, using the text as
the only evidence. Accepted facts become the same analysis payload that an
extracted episode produces, so commit, projection and derivation are shared.
No language model is called.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.ingestion.extraction import (
    AnalysisPayload,
    ClaimClassifier,
    EpisodeExtractor,
    ExtractedClaim,
    ExtractedEntityWithAttributes,
    ExtractionOutputWithAttributes,
)
from ontogr_mem.models.common import GraphKey, NameNormalizer
from ontogr_mem.models.episodes import SourcedFact
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.models.records import EpisodeRecord


if TYPE_CHECKING:
    from ontogr_mem.ingestion.pipeline import EpisodeResolver


MAX_HOST_FACTS = 1000


def check_host_facts(content: str, facts: Sequence[SourcedFact]) -> None:
    """Raise InvalidRequestError at the first fact that fails a text check.

    The quote, both names and every string attribute value must occur in the
    content after whitespace collapse. Each fact must also pass the claim checks
    that extraction applies, such as a valid predicate and an ordered time window.

    Args:
        content: Source text that the facts were read from.
        facts: Host facts in the order the host sent them.

    Raises:
        InvalidRequestError: A fact fails a check. The message names its index.
    """
    classifier = ClaimClassifier(
        source="text",
        caller_source_id=None,
        caller_class=None,
        speaker=None,
        document_id=None,
        episode_uuid=None,
        user_keys=set(),
    )
    for index, fact in enumerate(facts):
        reason = _failed_check(content, fact, classifier)
        if reason is not None:
            raise InvalidRequestError(
                f"facts[{index}] failed the {reason} check.", "facts"
            )


def _failed_check(
    content: str, fact: SourcedFact, classifier: ClaimClassifier
) -> str | None:
    """Return the name of the first failed check for one fact, or None."""
    nodes = (fact.subject, fact.object)
    for node in nodes:
        if not ClaimClassifier.quote_in(node.name, content):
            return "name_not_in_text"
        for value in node.attributes.values():
            if isinstance(value, str) and not ClaimClassifier.quote_in(value, content):
                return "attribute_not_in_text"
    if NameNormalizer.key(fact.subject.name) == NameNormalizer.key(fact.object.name):
        return "self_relation"
    return classifier.classify(
        _as_claim(fact),
        content=content,
        known_keys={NameNormalizer.key(node.name) for node in nodes},
    )


def _iso(moment: datetime | None) -> str | None:
    """Return the ISO-8601 form of a time, or None."""
    return None if moment is None else moment.isoformat()


def _as_claim(fact: SourcedFact) -> ExtractedClaim:
    """Express a host fact in the shape that extraction output uses."""
    return ExtractedClaim(
        subject=fact.subject.name,
        predicate=fact.predicate,
        object_entity=fact.object.name,
        fact=fact.fact,
        kind="assert",
        modality=fact.modality,
        valid_at=_iso(fact.valid_at),
        invalid_at=_iso(fact.invalid_at),
        quote=fact.quote,
    )


def _host_output(facts: Sequence[SourcedFact]) -> ExtractionOutputWithAttributes:
    """Merge the endpoints of host facts into entities and claims.

    An entity named by several facts keeps the first type, quote and attribute
    value of each attribute name.
    """
    entities: dict[str, ExtractedEntityWithAttributes] = {}
    for fact in facts:
        for node in (fact.subject, fact.object):
            key = NameNormalizer.key(node.name)
            entity = entities.get(key)
            if entity is None:
                entities[key] = ExtractedEntityWithAttributes(
                    name=node.name,
                    type=node.type,
                    quote=fact.quote,
                    attributes=dict(node.attributes),
                )
                continue
            for name, value in node.attributes.items():
                entity.attributes.setdefault(name, value)
    return ExtractionOutputWithAttributes(
        entities=list(entities.values()),
        claims=[_as_claim(fact) for fact in facts],
    )


class SourcedFactAnalyzer:
    """Build the analysis payload of an episode's host-supplied facts."""

    def __init__(self, resolver: EpisodeResolver) -> None:
        """Resolve entities with the resolver that episode analysis uses."""
        self._resolver = resolver

    async def analyze(
        self,
        key: GraphKey,
        episode: EpisodeRecord,
        facts: Sequence[SourcedFact],
        *,
        strict: bool = False,
    ) -> AnalysisPayload:
        """Analyze host facts that were checked against the episode text.

        The facts must already have passed `check_host_facts`. The source class
        comes from the episode's caller-supplied class only; the text never raises
        it, as with extracted claims.

        Args:
            key: Tenant and graph of the episode.
            episode: Episode whose content the facts were read from.
            facts: Host facts that passed the text checks.
            strict: Whether entities and edges outside the effective types are
                dropped.

        Returns:
            The analysis payload, with the same shape as an extracted episode.
        """
        started_at = datetime.now(UTC)
        context = await self._resolver.read_context(key, episode)
        user_keys = {
            NameNormalizer.key(name) for name in context.user_names if name.strip()
        }
        analysis = EpisodeExtractor.build_payload(
            _host_output(facts),
            classifier=ClaimClassifier(
                source="text",
                caller_source_id=episode.source_id,
                caller_class=(
                    SourceClass(episode.source_class) if episode.source_class else None
                ),
                speaker=episode.speaker,
                document_id=episode.document_id,
                episode_uuid=episode.uuid,
                user_keys=user_keys,
            ),
            content=episode.content,
            source="text",
            reference_time=episode.reference_time,
            user_keys=user_keys,
            actor_keys=user_keys,
            ontology=context.ontology,
            strict=strict,
        )
        return await self._resolver.resolve(
            key, episode, context, analysis, started_at=started_at
        )
