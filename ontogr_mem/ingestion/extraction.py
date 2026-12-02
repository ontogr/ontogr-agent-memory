"""Typed extraction of entities and claims from one episode.

The model call returns a fixed Pydantic shape. Items that fail content checks are
dropped and counted before the result becomes an ``AnalysisPayload`` for the
commit stage.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models import Model

from ontogr_mem.inference.language_models import LanguageModelFactory
from ontogr_mem.models.claims import Modality, ReportLink
from ontogr_mem.models.common import NameNormalizer
from ontogr_mem.models.ontology import Ontology
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.prompts.extraction import (
    EXTRACTION_INSTRUCTIONS,
    ExtractionPromptBuilder,
    ExtractionSource,
)


_PREDICATE_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*$")
_PARTIAL_DATE_PATTERN = re.compile(r"\d{4}(-\d{2})?")
_PREDICATE_MAX_LENGTH = 50
_CONTEXT_EPISODE_LIMIT = 10
ClaimKind = Literal["assert", "end", "void"]
AttributeValue = str | int | float | bool


class ExtractedEntity(BaseModel):
    """An entity emitted by the extraction model.

    Attributes:
        name: The name as written in the episode.
        type: A short lowercase entity type.
        quote: A span of the episode that supports the entity.
    """

    name: str
    type: str
    quote: str


class ExtractedClaim(BaseModel):
    """A claim emitted by the extraction model.

    Attributes:
        subject: Name of the subject entity.
        predicate: Upper snake case relation name.
        object_entity: Name of the object entity, or None for a literal object.
        fact: One sentence stating the claim.
        kind: Assert, end or void marker.
        modality: How the statement was put.
        valid_at: ISO-8601 start from the text, or None.
        invalid_at: ISO-8601 end from the text, or None.
        quote: A span of the episode that supports the claim.
        inferred: True when the text implies the claim without stating it.
        hint_down: Whole number of ranks to lower the source.
        via: Speaker names from the original speaker to the immediate reporter.
    """

    subject: str
    predicate: str
    object_entity: str | None = None
    fact: str
    kind: ClaimKind = "assert"
    modality: Modality = Modality.ASSERTED
    valid_at: str | None = None
    invalid_at: str | None = None
    quote: str
    inferred: bool = False
    hint_down: int = 0
    via: list[str] = Field(default_factory=list)


class ExtractedEntityWithAttributes(ExtractedEntity):
    """An extracted entity that carries values for its declared properties."""

    attributes: dict[str, AttributeValue] = Field(default_factory=dict)


class ExtractionOutput(BaseModel):
    """Typed response of one extraction call."""

    entities: list[ExtractedEntity] = Field(default_factory=list)
    claims: list[ExtractedClaim] = Field(default_factory=list)


class ExtractionOutputWithAttributes(BaseModel):
    """Extraction response used when the ontology declares properties."""

    entities: list[ExtractedEntityWithAttributes] = Field(default_factory=list)
    claims: list[ExtractedClaim] = Field(default_factory=list)


class AnalysisEntity(BaseModel):
    """An entity resolved within one episode.

    Attributes:
        name: The canonical name used for this episode.
        type: Short lowercase entity type.
        quote: Supporting span from the episode.
        is_user: True when the name resolves to the graph's user node.
    """

    name: str
    type: str
    quote: str
    is_user: bool = False
    attributes: dict[str, Any] = Field(default_factory=dict)
    resolved_uuid: str | None = None
    planned_uuid: str | None = None


class AnalysisClaim(BaseModel):
    """A validated claim ready for the commit stage.

    Attributes:
        subject: Canonical name of the subject entity.
        predicate: Upper snake case relation name.
        object_name: Canonical name of the object entity.
        fact: One sentence stating the claim.
        kind: Assert, end or void marker.
        modality: How the statement was put.
        valid_at: Start of the stated interval in UTC, or None.
        invalid_at: End of the stated interval in UTC, or None.
        observed_at: Episode reference time in UTC.
        source_id: Identity of the source that delivered the episode.
        source_class: Trust class of the source.
        inferred: True when the text implied the claim.
        hint_down: Whole number of ranks to lower the source.
        via: Speaker names from the original speaker to the immediate reporter.
    """

    subject: str
    predicate: str
    object_name: str
    fact: str
    kind: ClaimKind
    modality: Modality
    valid_at: datetime | None
    invalid_at: datetime | None
    observed_at: datetime
    source_id: str
    source_class: SourceClass
    inferred: bool
    hint_down: int
    via: list[str]

    def report_links(self, uuid_by_name: Mapping[str, str]) -> list[ReportLink]:
        """Build the reporter chain from resolved entity UUIDs.

        Args:
            uuid_by_name: Entity UUIDs keyed by name. Names are matched after
                whitespace collapse and casefold.

        Returns:
            Report links ordered from the original speaker to the immediate
            reporter. Names without a UUID are skipped.
        """
        by_key = {NameNormalizer.key(name): uuid for name, uuid in uuid_by_name.items()}
        links: list[ReportLink] = []
        for name in self.via:
            node_uuid = by_key.get(NameNormalizer.key(name))
            if node_uuid is None:
                continue
            links.append(
                ReportLink(
                    name=NameNormalizer.collapse(name),
                    node_uuid=node_uuid,
                    source_class=self.source_class,
                )
            )
        return links


class AnalysisPayload(BaseModel):
    """Result of analysis stored in the task payload for commit.

    Serialize with ``model_dump(mode="json")`` when writing the task stage and
    rebuild with ``model_validate`` when resuming. The carry-along ontology keeps
    resolution rules stable if settings change while a task is queued. The commit
    stage assigns entity UUIDs and the recorded time.
    """

    entities: list[AnalysisEntity] = Field(default_factory=list)
    claims: list[AnalysisClaim] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    analysis_started_at: datetime | None = None
    judgments: list[dict[str, Any]] = Field(default_factory=list)
    ontology: Ontology | None = None


class ClaimClassifier:
    """Decide whether an extracted claim is kept and how it is attributed."""

    def __init__(
        self,
        *,
        source: ExtractionSource,
        caller_source_id: str | None,
        caller_class: SourceClass | None,
        speaker: str | None,
        document_id: str | None,
        episode_uuid: str | None,
        user_keys: set[str],
    ) -> None:
        """Bind the episode context shared by the classification methods."""
        self._source = source
        self._caller_source_id = caller_source_id
        self._caller_class = caller_class
        self._speaker = speaker
        self._document_id = document_id
        self._episode_uuid = episode_uuid
        self._user_keys = user_keys

    @staticmethod
    def quote_in(quote: str | None, content: str) -> bool:
        """Report whether a quote appears in the content after whitespace collapse."""
        return bool(
            quote
            and quote.strip()
            and NameNormalizer.collapse(quote) in NameNormalizer.collapse(content)
        )

    @staticmethod
    def as_utc(value: datetime) -> datetime:
        """Return a datetime in UTC, treating a naive value as UTC."""
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @classmethod
    def parse_iso(cls, value: str | None) -> datetime | None:
        """Parse an ISO-8601 string into UTC, or None when it is not a date.

        A value given to the month or the year starts at its first day.
        """
        if value is None:
            return None
        if _PARTIAL_DATE_PATTERN.fullmatch(value):
            value = f"{value}-01-01"[:10]
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        return cls.as_utc(parsed)

    def classify(
        self,
        claim: ExtractedClaim,
        *,
        content: str,
        known_keys: set[str],
    ) -> str | None:
        """Return the reason a claim must be dropped, or None when it is kept.

        Args:
            claim: Claim emitted by the model.
            content: Episode text used to check the supporting quote.
            known_keys: Exact-match keys of this episode's names and the user node.

        Returns:
            A stable drop reason, or None for a valid claim.
        """
        valid_at = self.parse_iso(claim.valid_at)
        invalid_at = self.parse_iso(claim.invalid_at)
        object_entity = claim.object_entity
        predicate = claim.predicate
        checks = (
            ("subject_not_entity", NameNormalizer.key(claim.subject) not in known_keys),
            ("missing_object", not object_entity or not object_entity.strip()),
            (
                "object_not_entity",
                object_entity is not None
                and NameNormalizer.key(object_entity) not in known_keys,
            ),
            (
                "invalid_predicate",
                not predicate
                or len(predicate) > _PREDICATE_MAX_LENGTH
                or not _PREDICATE_PATTERN.fullmatch(predicate),
            ),
            ("missing_fact", not claim.fact.strip()),
            ("quote_not_in_text", not self.quote_in(claim.quote, content)),
            (
                "invalid_date",
                (claim.valid_at is not None and valid_at is None)
                or (claim.invalid_at is not None and invalid_at is None),
            ),
            (
                "inverted_time_window",
                valid_at is not None
                and invalid_at is not None
                and invalid_at < valid_at,
            ),
            ("missing_speaker_chain", claim.modality == "reported" and not claim.via),
            (
                "speaker_not_entity",
                any(NameNormalizer.key(name) not in known_keys for name in claim.via),
            ),
        )
        for reason, failed in checks:
            if failed:
                return reason
        return None

    def source_class(self, claim: ExtractedClaim) -> SourceClass:
        """Return the source class of one claim.

        A caller class applies to every claim. Without one, a message from the user
        about the user is self, another message is third party, and text or JSON is
        unlabeled. Text never raises its own class.
        """
        if self._caller_class is not None:
            return self._caller_class
        if self._source != "message":
            return SourceClass.UNLABELED
        speaker_key = NameNormalizer.key(self._speaker) if self._speaker else ""
        subject_key = NameNormalizer.key(claim.subject)
        if speaker_key in self._user_keys and subject_key in self._user_keys:
            return SourceClass.SELF
        return SourceClass.THIRD_PARTY

    def source_id(self) -> str:
        """Return the source identity for one claim."""
        if self._caller_source_id:
            return self._caller_source_id
        if self._speaker:
            return f"speaker:{NameNormalizer.key(self._speaker)}"
        if self._document_id:
            return f"document:{self._document_id}"
        return f"episode:{self._episode_uuid or ''}"


class EpisodeExtractor:
    """Extract and validate the entities and claims of one episode."""

    def __init__(self, model: Model) -> None:
        """Use one language model for every extraction call."""
        self._model = model

    async def extract(
        self,
        *,
        content: str,
        source: ExtractionSource,
        reference_time: datetime,
        speaker: str | None = None,
        document_id: str | None = None,
        episode_uuid: str | None = None,
        source_id: str | None = None,
        source_class: SourceClass | None = None,
        source_description: str | None = None,
        previous_episodes: Sequence[str] = (),
        user_names: Sequence[str] = (),
        ontology: Ontology | None = None,
        instructions: Sequence[str] = (),
        strict: bool = False,
    ) -> AnalysisPayload:
        """Extract and validate the entities and claims of one episode.

        The model is called once. An output that fails the typed shape is retried
        once by the agent; a second failure propagates to the caller, which maps it
        to the ``extraction_failed`` task error. Analysis writes nothing.

        Args:
            content: Episode text to extract from.
            source: Episode source kind.
            reference_time: Stored episode time used as the observation time.
            speaker: Speaker of a message episode, when present.
            document_id: Document identifier of the episode, when present.
            episode_uuid: Identifier of the episode, for the default source id.
            source_id: Caller supplied source identity.
            source_class: Caller supplied trust class for every claim.
            source_description: Caller supplied description of the source.
            previous_episodes: Earlier episode texts, oldest first, used as context.
            user_names: Names that resolve to the graph's user node.
            ontology: Effective types used to classify entities and edges.
            instructions: Domain instructions shown to the extraction model.
            strict: Whether undeclared entities and edge types are dropped.

        Returns:
            The validated analysis payload for the commit stage.
        """
        declared_properties = bool(
            ontology and any(item.properties for item in ontology.entity_types)
        )
        request = LanguageModelFactory.request_settings(self._model)
        agent = Agent(
            self._model,
            output_type=request.output(
                ExtractionOutputWithAttributes
                if declared_properties
                else ExtractionOutput
            ),
            model_settings=request.model_settings,
            instructions=EXTRACTION_INSTRUCTIONS,
            retries=1,
        )
        prompt = ExtractionPromptBuilder.build(
            content=content,
            source=source,
            reference_time=reference_time,
            source_description=source_description,
            previous_episodes=list(previous_episodes)[-_CONTEXT_EPISODE_LIMIT:],
            ontology=ontology,
            instructions=instructions,
            strict=strict,
        )
        result = await agent.run(prompt)
        user_keys = {NameNormalizer.key(name) for name in user_names if name.strip()}
        actor_keys = set(user_keys)
        if speaker and speaker.strip():
            actor_keys.add(NameNormalizer.key(speaker))
        classifier = ClaimClassifier(
            source=source,
            caller_source_id=source_id,
            caller_class=source_class,
            speaker=speaker,
            document_id=document_id,
            episode_uuid=episode_uuid,
            user_keys=user_keys,
        )
        return self.build_payload(
            result.output,
            classifier=classifier,
            content=content,
            source=source,
            reference_time=reference_time,
            user_keys=user_keys,
            actor_keys=actor_keys,
            ontology=ontology,
            strict=strict,
        )

    @staticmethod
    def build_payload(
        output: ExtractionOutput | ExtractionOutputWithAttributes,
        *,
        classifier: ClaimClassifier,
        content: str,
        source: ExtractionSource,
        reference_time: datetime,
        user_keys: set[str],
        actor_keys: set[str],
        ontology: Ontology | None,
        strict: bool,
    ) -> AnalysisPayload:
        """Validate model output and build the analysis payload."""
        entities, counts = EpisodeExtractor._merge_exact_names(
            output.entities,
            content=content,
            user_keys=user_keys,
            actor_keys=actor_keys,
            ontology=ontology,
            strict=strict,
        )
        known_keys = {
            NameNormalizer.key(entity.name) for entity in entities
        } | user_keys
        observed_at = classifier.as_utc(reference_time)
        edge_names = {item.name for item in ontology.edge_types} if ontology else set()
        predicate_by_alias = {
            alias: item.name
            for item in (ontology.edge_types if ontology else [])
            for alias in item.aliases
        }
        claims: list[AnalysisClaim] = []
        for claim in output.claims:
            predicate = predicate_by_alias.get(claim.predicate, claim.predicate)
            if strict and edge_names and predicate not in edge_names:
                EpisodeExtractor._bump(counts, "claim_edge_type_undeclared")
                continue
            reason = classifier.classify(claim, content=content, known_keys=known_keys)
            if reason is not None:
                EpisodeExtractor._bump(counts, reason)
                continue
            valid_at = classifier.parse_iso(claim.valid_at)
            invalid_at = classifier.parse_iso(claim.invalid_at)
            # Derivation reads the stop date of an end marker from valid_at.
            if claim.kind == "end":
                valid_at, invalid_at = invalid_at or valid_at, None
            if (
                valid_at is None
                and source == "message"
                and claim.modality == "asserted"
            ):
                valid_at = observed_at
            claims.append(
                AnalysisClaim(
                    subject=NameNormalizer.collapse(claim.subject),
                    predicate=predicate,
                    object_name=NameNormalizer.collapse(claim.object_entity or ""),
                    fact=claim.fact,
                    kind=claim.kind,
                    modality=claim.modality,
                    valid_at=valid_at,
                    invalid_at=invalid_at,
                    observed_at=observed_at,
                    source_id=classifier.source_id(),
                    source_class=classifier.source_class(claim),
                    inferred=claim.inferred,
                    hint_down=max(0, claim.hint_down),
                    via=[NameNormalizer.collapse(name) for name in claim.via],
                )
            )
        return AnalysisPayload(entities=entities, claims=claims, counts=counts)

    @staticmethod
    def _merge_exact_names(
        entities: Sequence[ExtractedEntity],
        *,
        content: str,
        user_keys: set[str],
        actor_keys: set[str],
        ontology: Ontology | None,
        strict: bool,
    ) -> tuple[list[AnalysisEntity], dict[str, int]]:
        """Collapse names and keep only types and attributes the ontology allows.

        A name that matches the user node name, user id, first name or full name is
        marked as the user entity. An entity must have a supporting quote in the
        episode and a name that is the speaker or appears in the episode text.
        Declared property values are checked against their type and must appear in
        the episode text when they are strings. Undeclared values are dropped.

        Args:
            entities: Entities emitted by the model.
            content: Episode text used to check supporting quotes and names.
            user_keys: Exact-match keys of the names that resolve to the user node.
            actor_keys: Keys of the user names and the speaker of the episode.
            ontology: Effective types that classify this episode.
            strict: Whether entities outside the declared types are dropped.

        Returns:
            The resolved entities and counts of dropped or merged items.
        """
        by_key: dict[str, AnalysisEntity] = {}
        counts: dict[str, int] = {}
        declared = (
            {item.name: item for item in ontology.entity_types} if ontology else {}
        )
        by_fold = {name.casefold(): name for name in declared}
        for item in declared.values():
            for alias in item.aliases:
                by_fold.setdefault(alias.casefold(), item.name)
        for entity in entities:
            key = NameNormalizer.key(entity.name)
            if not key:
                EpisodeExtractor._bump(counts, "entity_missing_name")
                continue
            if not ClaimClassifier.quote_in(entity.quote, content):
                EpisodeExtractor._bump(counts, "entity_quote_not_in_text")
                continue
            if key not in actor_keys and key not in NameNormalizer.key(content):
                EpisodeExtractor._bump(counts, "entity_name_not_in_text")
                continue
            if key in by_key:
                EpisodeExtractor._bump(counts, "entity_duplicate_name")
                continue
            is_user = key in user_keys
            label = (
                "User"
                if is_user
                else EpisodeExtractor._canonical_type(
                    NameNormalizer.collapse(entity.type) or "other", by_fold, declared
                )
            )
            if strict and declared and label not in declared and label != "User":
                EpisodeExtractor._bump(counts, "entity_type_undeclared")
                continue
            entity_type = declared.get(label)
            raw_attributes = getattr(entity, "attributes", {})
            attributes, reasons = EpisodeExtractor._typed_attributes(
                raw_attributes, entity_type, content=content
            )
            for reason in reasons:
                EpisodeExtractor._bump(counts, reason)
            by_key[key] = AnalysisEntity(
                name=NameNormalizer.collapse(entity.name),
                type=label,
                quote=entity.quote,
                is_user=is_user,
                attributes=attributes,
            )
        return list(by_key.values()), counts

    @staticmethod
    def _canonical_type(
        value: str, by_fold: Mapping[str, str], declared: Mapping[str, Any]
    ) -> str:
        """Map a model supplied type to a declared type name when possible."""
        if value in declared:
            return value
        folded = by_fold.get(value.casefold())
        if folded is not None:
            return folded
        if value.casefold() in {"entity", "user", "other"}:
            return value.capitalize()
        return value

    @classmethod
    def _typed_attributes(
        cls, values: Mapping[str, Any], entity_type: Any | None, *, content: str
    ) -> tuple[dict[str, AttributeValue], list[str]]:
        """Keep declared properties whose value matches the declared type.

        A string value is kept only when it appears in the episode text.
        """
        if entity_type is None or not values:
            return {}, ["attribute_undeclared"] if values else []
        properties = {item.name: item for item in entity_type.properties}
        kept: dict[str, AttributeValue] = {}
        reasons: list[str] = []
        for name, value in values.items():
            prop = properties.get(name)
            if prop is None:
                reasons.append("attribute_undeclared")
                continue
            checked = cls._check_attribute(value, prop.type)
            if checked is None or (isinstance(checked, str) and len(checked) > 500):
                reasons.append("attribute_invalid")
                continue
            if isinstance(checked, str) and not ClaimClassifier.quote_in(
                checked, content
            ):
                reasons.append("attribute_not_in_text")
                continue
            kept[name] = checked
        return kept, reasons

    @staticmethod
    def _check_attribute(value: Any, kind: str) -> AttributeValue | None:
        """Convert a declared property value without widening its type."""
        if kind == "text" and isinstance(value, str):
            return value
        if kind == "int" and isinstance(value, int) and not isinstance(value, bool):
            return value
        if (
            kind == "float"
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        ):
            return float(value)
        if kind == "boolean" and isinstance(value, bool):
            return value
        return None

    @staticmethod
    def _bump(counts: dict[str, int], reason: str) -> None:
        """Add one to a drop reason."""
        counts[reason] = counts.get(reason, 0) + 1
