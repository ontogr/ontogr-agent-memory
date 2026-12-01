"""Submit episode writes and run their resumable ingestion stages."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, cast
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_ai.models import Model

from ontogr_mem.context.instructions import InstructionsService
from ontogr_mem.derivation.apply import SlotFactRefresher
from ontogr_mem.errors import ConfigurationError, InvalidRequestError
from ontogr_mem.inference.embedders import EmbeddingCache
from ontogr_mem.inference.ports import ContentHash, Embedder
from ontogr_mem.ingestion.extraction import (
    AnalysisEntity,
    AnalysisPayload,
    EpisodeExtractor,
)
from ontogr_mem.ingestion.input_errors import InputDeletedError
from ontogr_mem.ingestion.judgment import JudgmentService, SlotJudgment
from ontogr_mem.ingestion.ontology_config import OntologyResolver
from ontogr_mem.ingestion.resolution import EntityResolver
from ontogr_mem.ingestion.session import GraphTaskSession
from ontogr_mem.ingestion.sourced_facts import (
    MAX_HOST_FACTS,
    SourcedFactAnalyzer,
    check_host_facts,
)
from ontogr_mem.ingestion.stages import IngestionStages
from ontogr_mem.ingestion.submission import WriteRequest
from ontogr_mem.ingestion.summaries import EntitySummarizer
from ontogr_mem.ingestion.user_node import UserNode
from ontogr_mem.ingestion.user_summary import UserSummaryError, UserSummaryService
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models._validation import FieldValidator, MetadataValue
from ontogr_mem.models.common import GraphKey, NameNormalizer, UUIDFactory
from ontogr_mem.models.episodes import AddEpisodeResult, Episode, SourcedFact
from ontogr_mem.models.ontology import Ontology
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.models.records import (
    ClaimedTask,
    ClaimRecord,
    EntityRecord,
    EpisodeRecord,
    MentionRecord,
)
from ontogr_mem.models.tasks import TaskResult
from ontogr_mem.projection.projector import OutboxProjector
from ontogr_mem.projection.records import OutboxBatch
from ontogr_mem.prompts.extraction import ExtractionSource


class EpisodeSubmission(BaseModel):
    """Validated arguments of one episode submission."""

    model_config = ConfigDict(extra="forbid")

    data: str = Field(max_length=10_000)
    type: Literal["text", "json", "message"] = "text"  # noqa: A002
    speaker: str | None = Field(default=None, max_length=500)
    reference_time: datetime | None = None
    document_id: str | None = Field(default=None, min_length=1, max_length=100)
    source_description: str | None = Field(default=None, max_length=500)
    metadata: dict[str, MetadataValue] | None = None
    source_id: str | None = Field(default=None, max_length=500)
    source_class: SourceClass | None = None
    strict_ontology: bool = False
    facts: list[SourcedFact] | None = Field(default=None, max_length=MAX_HOST_FACTS)

    @field_validator("document_id")
    @classmethod
    def _document_id(cls, value: str | None) -> str | None:
        """Reject blank ids, reserved characters and control characters."""
        if value is not None and (
            not value.strip()
            or any(char in value for char in "/?#")
            or any(ord(char) < 32 or ord(char) == 127 for char in value)
        ):
            raise ValueError("document_id contains invalid characters")
        return value

    @field_validator("reference_time")
    @classmethod
    def _reference_time(cls, value: datetime | None) -> datetime | None:
        """Require an explicit time zone on a reference time."""
        if value is not None and value.tzinfo is None:
            raise ValueError("reference_time must be timezone-aware")
        return value

    @field_validator("metadata")
    @classmethod
    def _metadata(
        cls, value: dict[str, MetadataValue] | None
    ) -> dict[str, MetadataValue] | None:
        """Reject metadata keys or values outside the accepted shapes."""
        checked = FieldValidator.check_metadata(value)
        if checked is not None and len(checked) > 10:
            raise ValueError("metadata has too many keys")
        return checked


class EpisodeIngestionService:
    """Store episodes and queue the tasks that extract memory from them."""

    METHOD = "graph.episode.add"

    def __init__(
        self, memory_store: MemoryStore, *, llm: Model | None, embedder: Embedder | None
    ) -> None:
        """Queue episodes for the configured models."""
        self._memory_store = memory_store
        self._llm = llm
        self._embedder = embedder

    async def submit(
        self,
        key: GraphKey,
        *,
        data: str,
        type: str = "text",  # noqa: A002
        speaker: str | None = None,
        reference_time: datetime | None = None,
        document_id: str | None = None,
        source_description: str | None = None,
        metadata: dict[str, Any] | None = None,
        source_id: str | None = None,
        source_class: SourceClass | None = None,
        strict_ontology: bool = False,
        facts: Sequence[SourcedFact] | None = None,
        idempotency_key: str | None = None,
    ) -> AddEpisodeResult:
        """Store an episode and its pending task without calling a model.

        The episode and task are written in one transaction. A repeated key returns
        the first episode and task when the request is unchanged. With ``facts``,
        the task checks the facts against the text and needs no language model.

        Args:
            key: Tenant and graph that receive the episode.
            data: Source content, at most 10000 characters.
            type: Source kind, one of text, json or message.
            speaker: Speaker of a message source.
            reference_time: Time the content refers to, with a time zone. Defaults
                to the submission time.
            document_id: Caller identifier of the source document.
            source_description: Description of the source.
            metadata: Caller metadata with at most ten scalar keys.
            source_id: Caller supplied source identity.
            source_class: Caller supplied authority class.
            strict_ontology: Drop entities and edges outside the effective types.
            facts: Facts the host found in ``data``. Each quote and name must occur
                in ``data``; a failing fact rejects the whole request. Without
                facts, the language model extracts them.
            idempotency_key: Tenant-scoped key that collapses repeated requests.

        Returns:
            The stored episode and the task that will process it.

        Raises:
            InvalidRequestError: An argument fails validation or a fact fails a
                text check.
            ConfigurationError: The embedder is absent, or the language model is
                absent for an episode without facts.
            IdempotencyConflictError: The key belongs to a different request.
        """
        try:
            submission = EpisodeSubmission.model_validate(
                {
                    "data": data,
                    "type": type,
                    "speaker": speaker,
                    "reference_time": reference_time,
                    "document_id": document_id,
                    "source_description": source_description,
                    "metadata": metadata,
                    "source_id": source_id,
                    "source_class": source_class,
                    "strict_ontology": strict_ontology,
                    "facts": None if facts is None else list(facts),
                }
            )
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error
        if submission.type == "json":
            try:
                json.loads(submission.data)
            except ValueError as error:
                raise InvalidRequestError(
                    "data must contain valid JSON.", "data"
                ) from error
        if submission.facts is not None:
            check_host_facts(submission.data, submission.facts)
        request = WriteRequest(
            key.tenant,
            self.METHOD,
            {"graph_uuid": key.graph_uuid, **submission.model_dump(mode="json")},
            idempotency_key=idempotency_key,
        )
        if self._embedder is None or (submission.facts is None and self._llm is None):
            raise ConfigurationError(
                "Adding an episode requires an embedder, and a language model "
                "unless facts are given."
            )
        episode_uuid = UUIDFactory.deterministic(
            key.tenant, key.graph_uuid, request.unit_id
        )

        def work(transaction: MemoryStoreTransaction) -> AddEpisodeResult:
            task = request.find_existing(transaction)
            if task is None:
                payload: dict[str, Any] = {
                    "episode_uuid": episode_uuid,
                    "strict_ontology": submission.strict_ontology,
                }
                task_type = EpisodeIngestionProcessor.task_type
                if submission.facts is not None:
                    payload["facts"] = [
                        fact.model_dump(mode="json") for fact in submission.facts
                    ]
                    task_type = SourcedFactIngestionProcessor.task_type
                task = request.insert_task(
                    transaction, key.graph_uuid, payload, task_type=task_type
                )
                now = datetime.now(UTC)
                transaction.insert_episode(
                    key.tenant,
                    EpisodeRecord(
                        uuid=episode_uuid,
                        tenant=key.tenant,
                        graph_uuid=key.graph_uuid,
                        content=submission.data,
                        source=submission.type,
                        speaker=submission.speaker,
                        source_description=submission.source_description,
                        document_id=submission.document_id,
                        reference_time=submission.reference_time or now,
                        metadata=submission.metadata or {},
                        source_id=submission.source_id,
                        source_class=submission.source_class,
                        processed=False,
                        task_uuid=task.uuid,
                        created_at=now,
                    ),
                )
            episode = transaction.get_episode(key.graph_uuid, episode_uuid)
            if episode is None:
                raise InvalidRequestError(
                    "The reserved episode is missing.", "idempotency_key"
                )
            return AddEpisodeResult(episode=Episode.from_record(episode), task=task)

        return await self._memory_store.write(work)


@dataclass(frozen=True, slots=True)
class EpisodeContext:
    """Graph state and earlier episodes that one analysis reads.

    Attributes:
        user_names: Names that resolve to the graph's user node.
        previous: Earlier episode texts, oldest first.
        entities: Entities of the graph at read time.
        ontology: Effective types of the graph.
        user_entity: The graph's user entity, or None before it exists.
        roots: Canonical entity UUID for each entity UUID that was read.
        instructions: Domain instructions for the extraction model.
    """

    user_names: list[str]
    previous: list[str]
    entities: list[EntityRecord]
    ontology: Ontology
    user_entity: EntityRecord | None
    roots: dict[str, str]
    instructions: list[str]


class EpisodeResolver:
    """Read an episode's graph context and resolve analyzed entities against it."""

    CONTEXT_LIMIT = 10

    def __init__(
        self,
        memory_store: MemoryStore,
        embeddings: EmbeddingCache,
        small_llm: Model | None,
        instructions: InstructionsService,
    ) -> None:
        """Resolve entities with one embedding cache and an optional small model."""
        self._memory_store = memory_store
        self._embeddings = embeddings
        self._small_llm = small_llm
        self._instructions = instructions
        self._ontology = OntologyResolver()

    async def read_context(
        self, key: GraphKey, episode: EpisodeRecord
    ) -> EpisodeContext:
        """Read the graph state that analysis needs in one store read."""

        def read(transaction: MemoryStoreTransaction) -> EpisodeContext:
            user_node = UserNode.load(transaction, key)
            entities: list[EntityRecord] = []
            cursor: str | None = None
            while True:
                page = transaction.list_entities(
                    key.graph_uuid,
                    order_by="created_at",
                    order="asc",
                    page_size=200,
                    cursor=cursor,
                )
                entities.extend(page.items)
                if page.next_cursor is None:
                    break
                cursor = page.next_cursor
            ontology = self._ontology.resolve(transaction, key)
            instructions = self._instructions.read(
                transaction, key, "extraction"
            ).instructions
            roots = {
                entity.uuid: transaction.resolve_entity(key.graph_uuid, entity.uuid)
                for entity in entities
            }
            return EpisodeContext(
                user_names=user_node.names,
                previous=self.previous_contents(transaction, episode),
                entities=entities,
                ontology=ontology,
                user_entity=user_node.entity,
                roots=roots,
                instructions=[item.text for item in instructions],
            )

        return await self._memory_store.read(read)

    async def resolve(
        self,
        key: GraphKey,
        episode: EpisodeRecord,
        context: EpisodeContext,
        analysis: AnalysisPayload,
        *,
        started_at: datetime,
    ) -> AnalysisPayload:
        """Resolve each analyzed entity and judge its claims against the graph.

        Args:
            key: Tenant and graph of the episode.
            episode: Episode being analyzed.
            context: Graph state read for this episode.
            analysis: Entities and claims found in the episode text.
            started_at: Time the analysis started.

        Returns:
            The analysis with resolved entity UUIDs, judgments and the ontology.
        """
        entities = context.entities
        roots = context.roots
        user_entity = context.user_entity
        ontology = context.ontology
        previous = context.previous
        vectors = await self._embeddings.ensure(
            key,
            [
                episode.content,
                *(entity.name for entity in analysis.entities),
                *(claim.fact for claim in analysis.claims),
                *(entity.name for entity in entities),
            ],
        )
        vector_by_entity = {
            entity.uuid: vectors.get(ContentHash.of(entity.name), [])
            for entity in entities
        }
        uuid_by_name = {
            NameNormalizer.key(entity.name): roots[entity.uuid] for entity in entities
        }
        resolver = EntityResolver()
        resolved_entities: list[AnalysisEntity] = []
        snapshot = resolver.candidate_snapshot(entities, roots)
        for entity in analysis.entities:
            if entity.is_user and user_entity is not None:
                resolution_uuid = roots.get(user_entity.uuid, user_entity.uuid)
            else:
                decision = await resolver.resolve_mention(
                    name=entity.name,
                    label=entity.type,
                    attributes=entity.attributes,
                    entities=entities,
                    ontology=ontology,
                    user_entity=user_entity,
                    resolve=roots,
                    model=self._small_llm,
                    vector=vectors.get(ContentHash.of(entity.name)),
                    vectors=vector_by_entity,
                    content=episode.content,
                    previous_episodes=previous,
                    snapshot=snapshot,
                )
                resolution_uuid = decision.entity_uuid
            planned_uuid = None
            if resolution_uuid is None and not entity.is_user:
                planned_uuid = str(uuid4())
                roots[planned_uuid] = planned_uuid
                uuid_by_name[NameNormalizer.key(entity.name)] = planned_uuid
                candidate = self._new_candidate(key, entity, planned_uuid, started_at)
                resolver.register_candidate(snapshot, candidate)
                vector_by_entity[planned_uuid] = vectors.get(
                    ContentHash.of(entity.name), []
                )
            resolved = entity.model_copy(
                update={
                    "resolved_uuid": resolution_uuid,
                    "planned_uuid": planned_uuid,
                }
            )
            resolved_entities.append(resolved)
            if resolution_uuid is not None:
                uuid_by_name[NameNormalizer.key(entity.name)] = resolution_uuid

        root_by_name = {
            NameNormalizer.key(entity.name): entity.resolved_uuid
            for entity in resolved_entities
            if entity.resolved_uuid is not None
        }
        old_claims = await self._memory_store.read(
            lambda transaction: self._existing_slot_claims(
                transaction, key, analysis.claims, uuid_by_name, roots
            )
        )
        judgments = await JudgmentService().analyze(
            self._small_llm,
            ontology=ontology,
            claims=analysis.claims,
            entities=entities
            + [
                self._new_candidate(key, entity, entity.planned_uuid, started_at)
                for entity in resolved_entities
                if entity.planned_uuid is not None
            ],
            uuid_by_name=uuid_by_name,
            root_by_name=root_by_name,
            existing_by_slot=old_claims,
        )
        return analysis.model_copy(
            update={
                "entities": resolved_entities,
                "analysis_started_at": started_at,
                "judgments": [item.model_dump(mode="json") for item in judgments],
                "ontology": ontology,
            }
        )

    def _new_candidate(
        self,
        key: GraphKey,
        entity: AnalysisEntity,
        uuid: str | None,
        created_at: datetime,
    ) -> EntityRecord:
        """Build an in-memory entity candidate for later mentions in one episode."""
        label = NameNormalizer.collapse(entity.type) or "other"
        return EntityRecord(
            uuid=uuid or str(uuid4()),
            tenant=key.tenant,
            graph_uuid=key.graph_uuid,
            name=entity.name,
            labels=["Entity"] if label.casefold() == "entity" else ["Entity", label],
            attributes=entity.attributes,
            created_at=created_at,
        )

    def _existing_slot_claims(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claims: list[Any],
        uuid_by_name: dict[str, str],
        roots: dict[str, str],
    ) -> dict[tuple[str, str], list[ClaimRecord]]:
        """Read existing claims for each undeclared slot mentioned in analysis."""
        result: dict[tuple[str, str], list[ClaimRecord]] = {}
        for claim in claims:
            subject_key = NameNormalizer.key(claim.subject)
            subject_uuid = uuid_by_name.get(subject_key)
            if subject_uuid is None:
                continue
            root = roots.get(subject_uuid, subject_uuid)
            subjects = {root, subject_uuid}
            subjects.update(
                merge.loser_uuid
                for merge in transaction.active_merges(key.graph_uuid)
                if transaction.resolve_entity(key.graph_uuid, merge.loser_uuid) == root
            )
            result[(root, claim.predicate)] = transaction.claims_of_slot(
                key.graph_uuid, sorted(subjects), claim.predicate
            )
        return result

    @classmethod
    def previous_contents(
        cls, transaction: MemoryStoreTransaction, episode: EpisodeRecord
    ) -> list[str]:
        """Return the earlier processed episodes that give context, oldest first."""
        found = transaction.recent_episodes(
            episode.graph_uuid,
            document_id=episode.document_id,
            before=episode.reference_time,
            limit=cls.CONTEXT_LIMIT,
        )
        return [item.content for item in reversed(found) if item.uuid != episode.uuid]


class EpisodeAnalyzer:
    """Extract entities and claims from an episode without changing the record."""

    def __init__(
        self,
        memory_store: MemoryStore,
        extractor: EpisodeExtractor,
        embeddings: EmbeddingCache,
        small_llm: Model | None = None,
        instructions: InstructionsService | None = None,
    ) -> None:
        """Analyze episodes with an extractor and cache the commit's vectors."""
        self._memory_store = memory_store
        self._extractor = extractor
        self._resolver = EpisodeResolver(
            memory_store,
            embeddings,
            small_llm,
            instructions or InstructionsService(memory_store),
        )

    async def analyze(
        self, key: GraphKey, episode: EpisodeRecord, *, strict: bool = False
    ) -> AnalysisPayload:
        """Extract the episode and cache the vectors its commit will need."""
        started_at = datetime.now(UTC)
        context = await self._resolver.read_context(key, episode)
        analysis = await self._extractor.extract(
            content=episode.content,
            source=cast(ExtractionSource, episode.source),
            reference_time=episode.reference_time,
            speaker=episode.speaker,
            document_id=episode.document_id,
            episode_uuid=episode.uuid,
            source_id=episode.source_id,
            source_class=(
                SourceClass(episode.source_class) if episode.source_class else None
            ),
            source_description=episode.source_description,
            previous_episodes=context.previous,
            user_names=context.user_names,
            ontology=context.ontology,
            instructions=context.instructions,
            strict=strict,
        )
        return await self._resolver.resolve(
            key, episode, context, analysis, started_at=started_at
        )


class EpisodeCommit:
    """Write an analysis as entities, mentions and claims, then derive its slots."""

    def __init__(
        self,
        key: GraphKey,
        episode: EpisodeRecord,
        analysis: AnalysisPayload,
        task_uuid: str,
    ) -> None:
        """Prepare the commit of one analyzed episode."""
        self._key = key
        self._episode = episode
        self._analysis = analysis
        self._task_uuid = task_uuid

    def apply(self, transaction: MemoryStoreTransaction, now: datetime) -> TaskResult:
        """Change the record in the caller's transaction.

        Args:
            transaction: Write transaction.
            now: Commit time.

        Returns:
            The identifiers the episode produced.

        Raises:
            InputDeletedError: The graph or episode was removed before commit.
        """
        if transaction.graph_is_deleting(self._key.tenant, self._key.graph_uuid):
            raise InputDeletedError("graph_deleted")
        if transaction.get_episode(self._key.graph_uuid, self._episode.uuid) is None:
            raise InputDeletedError("episode_deleted")
        ontology = self._analysis.ontology or OntologyResolver().resolve(
            transaction, self._key
        )
        transaction.set_episode_ontology_version(
            self._key.graph_uuid, self._episode.uuid, ontology.version
        )
        batch = OutboxBatch(transaction, self._key.graph_uuid)
        entity_uuids, uuid_by_name = self._write_entities(transaction, now)
        mentions = [
            MentionRecord(
                uuid=str(uuid4()),
                graph_uuid=self._key.graph_uuid,
                episode_uuid=self._episode.uuid,
                entity_uuid=entity_uuid,
                name=entity.name,
                created_at=now,
            )
            for entity, entity_uuid in zip(
                self._analysis.entities, entity_uuids, strict=True
            )
        ]
        transaction.insert_mentions(mentions)
        mentioned = transaction.get_entities(
            self._key.graph_uuid, list(dict.fromkeys(entity_uuids))
        )
        for record in mentioned:
            batch.entity(record)
        batch.episode(self._episode, mentions)

        claims = self._claims(uuid_by_name, now)
        transaction.insert_claims(self._key.tenant, claims)
        JudgmentService().store(
            transaction,
            self._key.graph_uuid,
            [SlotJudgment.model_validate(row) for row in self._analysis.judgments],
            uuid_by_name=uuid_by_name,
            now=now,
        )
        for claim in claims:
            batch.claim(claim)
        changed = [
            fact
            for subject_uuid, predicate in sorted(
                {(claim.subject_uuid, claim.predicate) for claim in claims}
            )
            for fact in SlotFactRefresher().rederive_slot(
                transaction, self._key, subject_uuid, predicate, now=now
            )
        ]
        for fact in changed:
            batch.fact(fact)
        batch.append(self._task_uuid)
        return TaskResult(
            episode_uuid=self._episode.uuid,
            node_uuids=list(dict.fromkeys(entity_uuids)),
            claim_uuids=[claim.uuid for claim in claims],
            edge_uuids=[fact.uuid for fact in changed],
            counts=dict(self._analysis.counts),
        )

    def _write_entities(
        self, transaction: MemoryStoreTransaction, now: datetime
    ) -> tuple[list[str], dict[str, str]]:
        """Insert the extracted entities and map every name to its entity."""
        user_node = UserNode.load(transaction, self._key)
        user_entity = user_node.entity
        entity_uuids: list[str] = []
        uuid_by_name: dict[str, str] = {}
        ontology = self._analysis.ontology or OntologyResolver().resolve(
            transaction, self._key
        )
        after = self._analysis.analysis_started_at or now
        recent = transaction.entities_created_after(self._key.graph_uuid, after)
        local: dict[str, EntityRecord] = {}
        root_of = {
            entity.uuid: transaction.resolve_entity(self._key.graph_uuid, entity.uuid)
            for entity in recent
        }
        for entity in self._analysis.entities:
            if entity.is_user:
                if user_entity is None:
                    user_entity = user_node.new_entity(now)
                    transaction.upsert_entity(self._key.tenant, user_entity)
                record = user_entity
            else:
                record = local.get(entity.resolved_uuid or "")
                if record is None and entity.resolved_uuid is not None:
                    root = transaction.resolve_entity(
                        self._key.graph_uuid, entity.resolved_uuid
                    )
                    found = transaction.get_entities(self._key.graph_uuid, [root])
                    record = found[0] if found else None
                if record is None and entity.resolved_uuid is None:
                    match = EntityResolver().recheck_at_commit(
                        name=entity.name,
                        label=entity.type,
                        attributes=entity.attributes,
                        entities=[*recent, *local.values()],
                        ontology=ontology,
                        resolve=root_of,
                    )
                    if match is not None:
                        record = local.get(match)
                        if record is None:
                            found = transaction.get_entities(
                                self._key.graph_uuid,
                                [
                                    transaction.resolve_entity(
                                        self._key.graph_uuid, match
                                    )
                                ],
                            )
                            record = found[0] if found else None
                if record is None:
                    record = self._new_entity(entity, now, uuid=entity.planned_uuid)
                    transaction.upsert_entity(self._key.tenant, record)
                    local[record.uuid] = record
                    root_of[record.uuid] = record.uuid
                    if entity.planned_uuid is not None:
                        local[entity.planned_uuid] = record
                        root_of[entity.planned_uuid] = record.uuid
            entity_uuids.append(record.uuid)
            uuid_by_name[NameNormalizer.key(entity.name)] = record.uuid
        if user_entity is not None:
            for name in user_node.names:
                uuid_by_name[NameNormalizer.key(name)] = user_entity.uuid
        return entity_uuids, uuid_by_name

    def _new_entity(
        self, entity: AnalysisEntity, now: datetime, *, uuid: str | None = None
    ) -> EntityRecord:
        """Build the memory store row of an extracted entity."""
        label = NameNormalizer.collapse(entity.type) or "other"
        return EntityRecord(
            uuid=uuid or str(uuid4()),
            tenant=self._key.tenant,
            graph_uuid=self._key.graph_uuid,
            name=entity.name,
            labels=["Entity"] if label.casefold() == "entity" else ["Entity", label],
            attributes=entity.attributes,
            created_at=now,
        )

    def _claims(self, uuid_by_name: dict[str, str], now: datetime) -> list[ClaimRecord]:
        """Build the claim rows whose two ends resolved to entities."""
        claims: list[ClaimRecord] = []
        for claim in self._analysis.claims:
            subject_uuid = uuid_by_name.get(NameNormalizer.key(claim.subject))
            object_uuid = uuid_by_name.get(NameNormalizer.key(claim.object_name))
            if subject_uuid is None or object_uuid is None:
                continue
            claims.append(
                ClaimRecord(
                    uuid=str(uuid4()),
                    tenant=self._key.tenant,
                    graph_uuid=self._key.graph_uuid,
                    episode_uuid=self._episode.uuid,
                    subject_uuid=subject_uuid,
                    predicate=claim.predicate,
                    object_uuid=object_uuid,
                    fact=claim.fact,
                    kind=claim.kind,
                    modality=claim.modality,
                    valid_at=claim.valid_at,
                    invalid_at=claim.invalid_at,
                    observed_at=claim.observed_at,
                    recorded_at=now,
                    source_id=claim.source_id,
                    source_class=claim.source_class,
                    inferred=claim.inferred,
                    hint_down=claim.hint_down,
                    via=claim.report_links(uuid_by_name),
                )
            )
        return claims


class EpisodeEnricher:
    """Refresh the summaries of the entities an episode mentions."""

    def __init__(
        self,
        memory_store: MemoryStore,
        summarizer: EntitySummarizer,
        embeddings: EmbeddingCache,
    ) -> None:
        """Summarize episode entities with one summarizer."""
        self._memory_store = memory_store
        self._summarizer = summarizer
        self._embeddings = embeddings

    async def enrich(
        self,
        key: GraphKey,
        episode: EpisodeRecord,
        entity_uuids: list[str],
        task_uuid: str,
        guard: GraphTaskSession,
    ) -> None:
        """Store new summaries and queue their projection.

        The user entity is skipped; it has no generic summary.
        """

        def read(
            transaction: MemoryStoreTransaction,
        ) -> tuple[list[str], list[EntityRecord]]:
            previous = EpisodeResolver.previous_contents(transaction, episode)
            # Summaries refer to entities by index, so the order must be stable.
            found = {
                entity.uuid: entity
                for entity in transaction.get_entities(key.graph_uuid, entity_uuids)
            }
            return previous, [found[uuid] for uuid in entity_uuids if uuid in found]

        previous, entities = await self._memory_store.read(read)
        targets = [entity for entity in entities if not entity.is_user]
        if not targets:
            return
        summaries = await self._summarizer.summarize(
            content=episode.content,
            names=[entity.name for entity in targets],
            previous_episodes=previous,
            existing_summaries=[entity.summary or "" for entity in targets],
        )
        if not summaries:
            return
        await self._embeddings.ensure(
            key, [summaries[index] for index in sorted(summaries)]
        )

        def save(transaction: MemoryStoreTransaction) -> None:
            guard.require_current(transaction)
            for index, summary in summaries.items():
                transaction.update_entity_summary(
                    key.graph_uuid, targets[index].uuid, summary
                )
            batch = OutboxBatch(transaction, key.graph_uuid)
            for entity in transaction.get_entities(
                key.graph_uuid, [targets[index].uuid for index in summaries]
            ):
                batch.entity(entity)
            batch.append(task_uuid)

        if guard.holds_writer:
            await self._memory_store.write(save)
            return
        async with guard.writer_lease(wait=True):
            await self._memory_store.write(save)


async def missing_input_code(
    memory_store: MemoryStore, session: GraphTaskSession
) -> str | None:
    """Return the error code when a task's graph was removed."""
    deleting = await memory_store.read(
        lambda transaction: transaction.graph_is_deleting(
            session.key.tenant, session.key.graph_uuid
        )
    )
    return "graph_deleted" if deleting else None


async def fail_missing_input(
    memory_store: MemoryStore,
    session: GraphTaskSession,
    episode_uuid: str,
    code: str,
) -> None:
    """Fail a task whose episode or graph no longer exists."""
    if code == "episode_deleted":
        await memory_store.write(
            lambda transaction: transaction.fail_episode_tasks(
                session.key.tenant,
                session.key.graph_uuid,
                [episode_uuid],
                code,
            )
        )
        return
    await memory_store.write(
        lambda transaction: transaction.fail_graph_tasks(
            session.key.tenant, session.key.graph_uuid, code
        )
    )


class EpisodeIngestionProcessor:
    """Run the analyze, commit, project and enrich stages of a ``graph.add`` task.

    Each completed stage is saved on the task, so a retry starts after it. A busy
    graph releases the task for a later claim.
    """

    task_type = "graph.add"

    def __init__(
        self,
        memory_store: MemoryStore,
        projector: OutboxProjector,
        analyzer: EpisodeAnalyzer,
        enricher: EpisodeEnricher,
        user_summary: UserSummaryService | None = None,
    ) -> None:
        """Assemble the stages."""
        self._memory_store = memory_store
        self._projector = projector
        self._stages = IngestionStages()
        self._analyzer = analyzer
        self._enricher = enricher
        self._user_summary = user_summary

    async def process(self, claimed: ClaimedTask) -> None:
        """Continue a claimed task from its last completed stage.

        Raises:
            ValueError: The task or its episode is missing required data.
        """
        session = GraphTaskSession(self._memory_store, self._projector, claimed)
        episode_uuid = session.payload["episode_uuid"]
        episode = await self._memory_store.read(
            lambda transaction: transaction.get_episode(
                session.key.graph_uuid, episode_uuid
            )
        )
        if episode is None:
            await fail_missing_input(
                self._memory_store, session, episode_uuid, "episode_deleted"
            )
            return
        missing = await missing_input_code(self._memory_store, session)
        if missing is not None:
            await fail_missing_input(self._memory_store, session, episode_uuid, missing)
            return

        async def enrich(result: TaskResult) -> None:
            await self._enricher.enrich(
                session.key,
                episode,
                result.node_uuids or [],
                session.task_uuid,
                guard=session,
            )
            if self._user_summary is None:
                return
            try:
                await self._user_summary.refresh(session)
            except UserSummaryError:
                # Entity summaries queued above must reach the projection even
                # though the task ends partial.
                async with session.writer_lease(wait=True) as held:
                    if held:
                        await session.project()
                raise

        await self._stages.run(
            session,
            analyze=lambda: self._analyzer.analyze(
                session.key,
                episode,
                strict=bool(session.payload.get("strict_ontology", False)),
            ),
            prepare_commit=lambda payload: (
                EpisodeCommit(
                    session.key,
                    episode,
                    AnalysisPayload.model_validate(payload),
                    session.task_uuid,
                ).apply
            ),
            enrich=enrich,
        )


class SourcedFactIngestionProcessor:
    """Run the analyze, commit, project and enrich stages of a ``graph.fact.add`` task.

    The facts come from the task payload, so the task needs no language model.
    Stages and retries follow ``EpisodeIngestionProcessor``. The enricher is
    absent when no summarizing model is configured.
    """

    task_type = "graph.fact.add"

    def __init__(
        self,
        memory_store: MemoryStore,
        projector: OutboxProjector,
        analyzer: SourcedFactAnalyzer,
        enricher: EpisodeEnricher | None,
        user_summary: UserSummaryService | None = None,
    ) -> None:
        """Assemble the stages."""
        self._memory_store = memory_store
        self._projector = projector
        self._stages = IngestionStages()
        self._analyzer = analyzer
        self._enricher = enricher
        self._user_summary = user_summary

    async def process(self, claimed: ClaimedTask) -> None:
        """Continue a claimed task from its last completed stage."""
        session = GraphTaskSession(self._memory_store, self._projector, claimed)
        episode_uuid = session.payload["episode_uuid"]
        episode = await self._memory_store.read(
            lambda transaction: transaction.get_episode(
                session.key.graph_uuid, episode_uuid
            )
        )
        if episode is None:
            await fail_missing_input(
                self._memory_store, session, episode_uuid, "episode_deleted"
            )
            return
        missing = await missing_input_code(self._memory_store, session)
        if missing is not None:
            await fail_missing_input(self._memory_store, session, episode_uuid, missing)
            return
        facts = [SourcedFact.model_validate(item) for item in session.payload["facts"]]
        strict = bool(session.payload.get("strict_ontology", False))

        async def enrich(result: TaskResult) -> None:
            if self._enricher is not None:
                await self._enricher.enrich(
                    session.key,
                    episode,
                    result.node_uuids or [],
                    session.task_uuid,
                    guard=session,
                )
            if self._user_summary is not None:
                await self._user_summary.refresh(session)

        await self._stages.run(
            session,
            analyze=lambda: self._analyzer.analyze(
                session.key, episode, facts, strict=strict
            ),
            prepare_commit=lambda payload: (
                EpisodeCommit(
                    session.key,
                    episode,
                    AnalysisPayload.model_validate(payload),
                    session.task_uuid,
                ).apply
            ),
            enrich=enrich,
        )
