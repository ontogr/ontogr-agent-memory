"""Direct node and edge writes: how they are queued and how they commit."""

from datetime import datetime
from typing import Any, Protocol

from pydantic import BaseModel, Field

from ontogr_mem.derivation.apply import SlotFactRefresher
from ontogr_mem.errors import InvalidRequestError, NotFoundError
from ontogr_mem.inference.embedders import EmbeddingCache
from ontogr_mem.ingestion.session import GraphTaskSession
from ontogr_mem.ingestion.submission import WriteRequest
from ontogr_mem.ingestion.user_summary import UserSummaryError, UserSummaryService
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey, NameNormalizer, UUIDFactory
from ontogr_mem.models.edges import AddEdgeResult, EdgeNodeRef
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.models.records import (
    ClaimedTask,
    ClaimRecord,
    EntityRecord,
    EpisodeRecord,
    MentionRecord,
)
from ontogr_mem.models.tasks import ErrorBody, Task, TaskResult
from ontogr_mem.observability.redact import redact_text
from ontogr_mem.projection.projector import OutboxProjector
from ontogr_mem.projection.records import OutboxBatch


class PlannedEntity(BaseModel):
    """An entity that a queued write creates when it commits."""

    uuid: str
    name: str
    labels: list[str] = Field(default_factory=list)
    summary: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)

    def to_record(self, key: GraphKey, created_at: datetime) -> EntityRecord:
        """Build the memory store row of the entity."""
        return EntityRecord(
            uuid=self.uuid,
            tenant=key.tenant,
            graph_uuid=key.graph_uuid,
            name=self.name,
            labels=self.labels,
            summary=self.summary,
            attributes=self.attributes,
            created_at=created_at,
        )


class NodeAddPayload(BaseModel):
    """Task payload of ``graph.node.add``."""

    nodes: list[PlannedEntity]


class EdgeAddPayload(BaseModel):
    """Task payload of ``graph.edge.add``."""

    episode_uuid: str
    claim_uuid: str
    edge_uuid: str
    subject_uuid: str
    object_uuid: str
    source_name: str | None
    target_name: str | None
    predicate: str
    fact: str
    valid_at: datetime | None
    invalid_at: datetime | None
    attributes: dict[str, Any]
    metadata: dict[str, Any]
    source_id: str
    source_class: SourceClass
    created_entities: list[PlannedEntity]


class DirectWriteService:
    """Queue node and edge writes that skip analysis."""

    def __init__(self, memory_store: MemoryStore, tenant: str) -> None:
        """Queue writes of one tenant."""
        self._memory_store = memory_store
        self._tenant = tenant

    async def add_nodes(
        self,
        graph_uuid: str,
        *,
        nodes: list[NodeInput],
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue a direct node write.

        Args:
            graph_uuid: Graph to write.
            nodes: Nodes to insert.
            idempotency_key: Tenant-scoped key that collapses repeated requests.

        Returns:
            The queued task, or the original task for a repeated key.

        Raises:
            IdempotencyConflictError: The key belongs to a different request.
        """
        request = WriteRequest(
            self._tenant,
            NodeAddWrite.task_type,
            {
                "graph_uuid": graph_uuid,
                "nodes": [node.model_dump(mode="json") for node in nodes],
            },
            idempotency_key=idempotency_key,
        )
        payload = NodeAddPayload(
            nodes=[
                PlannedEntity(
                    uuid=UUIDFactory.deterministic(
                        "node", graph_uuid, request.task_uuid, str(index)
                    ),
                    name=node.name,
                    labels=[] if node.label is None else [node.label],
                    summary=node.summary,
                    attributes=node.attributes,
                )
                for index, node in enumerate(nodes)
            ]
        )

        def submit(transaction: MemoryStoreTransaction) -> Task:
            return request.find_existing(transaction) or request.insert_task(
                transaction, graph_uuid, payload.model_dump(mode="json")
            )

        return await self._memory_store.write(submit)

    async def add_edge(
        self,
        graph_uuid: str,
        *,
        source_node: EdgeNodeRef,
        target_node: EdgeNodeRef,
        fact_name: str,
        fact: str,
        valid_at: datetime | None = None,
        invalid_at: datetime | None = None,
        attributes: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        source_id: str | None = None,
        source_class: SourceClass | None = None,
        idempotency_key: str | None = None,
    ) -> AddEdgeResult:
        """Queue a direct edge write and return the identifiers it will produce.

        Args:
            graph_uuid: Graph to write.
            source_node: Subject of the statement, by identifier or name.
            target_node: Object of the statement, by identifier or name.
            fact_name: Upper snake case predicate of the statement.
            fact: Text of the statement.
            valid_at: World time the statement starts, when known.
            invalid_at: World time the statement ends, when known.
            attributes: Typed properties of the statement.
            metadata: Metadata carried by the episode.
            source_id: Identifier of the source within its class.
            source_class: Authority class of the source. Defaults to unlabeled.
            idempotency_key: Tenant-scoped key that collapses repeated requests.

        Returns:
            The expected fact and claim identifiers with the queued task.

        Raises:
            IdempotencyConflictError: The key belongs to a different request.
            InvalidRequestError: An edge end has neither a UUID nor a name.
        """
        request = WriteRequest(
            self._tenant,
            EdgeAddWrite.task_type,
            {
                "graph_uuid": graph_uuid,
                "source_node": source_node.model_dump(mode="json"),
                "target_node": target_node.model_dump(mode="json"),
                "fact_name": fact_name,
                "fact": fact,
                "valid_at": valid_at.isoformat() if valid_at else None,
                "invalid_at": invalid_at.isoformat() if invalid_at else None,
                "attributes": attributes or {},
                "metadata": metadata or {},
                "source_id": source_id,
                "source_class": source_class,
            },
            idempotency_key=idempotency_key,
        )
        claim_uuid = UUIDFactory.deterministic("claim", request.task_uuid)
        episode_uuid = UUIDFactory.deterministic(
            self._tenant, graph_uuid, request.unit_id
        )

        def submit(transaction: MemoryStoreTransaction) -> AddEdgeResult:
            existing = request.find_existing(transaction)
            if existing is not None:
                stored = EdgeAddPayload.model_validate(
                    transaction.get_task_payload(self._tenant, existing.uuid)
                )
                return AddEdgeResult(
                    edge_uuid=stored.edge_uuid,
                    claim_uuids=[stored.claim_uuid],
                    task=existing,
                )
            created: list[PlannedEntity] = []
            ends: list[str] = []
            for reference in (source_node, target_node):
                entity_uuid = self._resolve_end(
                    transaction, graph_uuid, reference, created
                )
                if entity_uuid is None:
                    entity = self._planned_end(graph_uuid, reference)
                    created.append(entity)
                    entity_uuid = entity.uuid
                ends.append(entity_uuid)
            subject_uuid, object_uuid = ends
            payload = EdgeAddPayload(
                episode_uuid=episode_uuid,
                claim_uuid=claim_uuid,
                edge_uuid=UUIDFactory.deterministic(
                    "fact",
                    graph_uuid,
                    subject_uuid,
                    fact_name,
                    object_uuid,
                    claim_uuid,
                ),
                subject_uuid=subject_uuid,
                object_uuid=object_uuid,
                source_name=source_node.name,
                target_name=target_node.name,
                predicate=fact_name,
                fact=fact,
                valid_at=valid_at,
                invalid_at=invalid_at,
                attributes=attributes or {},
                metadata=metadata or {},
                source_id=source_id or f"episode:{episode_uuid}",
                source_class=source_class or SourceClass.UNLABELED,
                created_entities=created,
            )
            task = request.insert_task(
                transaction, graph_uuid, payload.model_dump(mode="json")
            )
            return AddEdgeResult(
                edge_uuid=payload.edge_uuid, claim_uuids=[claim_uuid], task=task
            )

        return await self._memory_store.write(submit)

    def _resolve_end(
        self,
        transaction: MemoryStoreTransaction,
        graph_uuid: str,
        reference: EdgeNodeRef,
        created: list[PlannedEntity],
    ) -> str | None:
        """Return the entity an edge end refers to, or None when it must be created."""
        if reference.uuid is not None:
            if not transaction.get_entities(graph_uuid, [reference.uuid]):
                raise NotFoundError(f"Node {reference.uuid} does not exist")
            return reference.uuid
        if reference.name is None:
            raise InvalidRequestError("An edge end needs a uuid or a name.")
        name_key = NameNormalizer.key(reference.name)
        matches = transaction.entities_by_name(graph_uuid, name_key)
        if matches:
            return matches[0].uuid
        return next(
            (
                entity.uuid
                for entity in created
                if NameNormalizer.key(entity.name) == name_key
            ),
            None,
        )

    def _planned_end(self, graph_uuid: str, reference: EdgeNodeRef) -> PlannedEntity:
        """Describe the entity created for an unmatched edge end."""
        return PlannedEntity(
            uuid=UUIDFactory.deterministic(
                "node-name", graph_uuid, NameNormalizer.key(reference.name or "")
            ),
            name=reference.name or "",
            labels=reference.labels,
            summary=reference.summary,
            attributes=reference.attributes,
        )


class GraphWrite(Protocol):
    """One kind of graph change that a task commits without analysis."""

    task_type: str

    def embedded_texts(self, claimed: ClaimedTask) -> list[str]:
        """Return the texts whose vectors the projection will need."""
        ...

    def commit(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claimed: ClaimedTask,
        now: datetime,
    ) -> TaskResult:
        """Change the record and append the matching outbox operations."""
        ...


class NodeAddWrite:
    """Commit the entities of a direct node write."""

    task_type = "graph.node.add"

    def embedded_texts(self, claimed: ClaimedTask) -> list[str]:
        """Return the node names."""
        payload = NodeAddPayload.model_validate(claimed.payload)
        return [node.name for node in payload.nodes]

    def commit(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claimed: ClaimedTask,
        now: datetime,
    ) -> TaskResult:
        """Insert the entities."""
        payload = NodeAddPayload.model_validate(claimed.payload)
        batch = OutboxBatch(transaction, key.graph_uuid)
        for node in payload.nodes:
            record = node.to_record(key, now)
            transaction.upsert_entity(key.tenant, record)
            batch.entity(record)
        batch.append(claimed.task.uuid)
        return TaskResult(node_uuids=[node.uuid for node in payload.nodes])


class EdgeAddWrite:
    """Commit one statement as an episode and a claim, then derive its slot."""

    task_type = "graph.edge.add"

    def embedded_texts(self, claimed: ClaimedTask) -> list[str]:
        """Return the new node names and the statement."""
        payload = EdgeAddPayload.model_validate(claimed.payload)
        return [*(entity.name for entity in payload.created_entities), payload.fact]

    def commit(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claimed: ClaimedTask,
        now: datetime,
    ) -> TaskResult:
        """Insert the episode, new entities, mentions and claim."""
        payload = EdgeAddPayload.model_validate(claimed.payload)
        payload = self._resolve_payload(transaction, key, payload)
        batch = OutboxBatch(transaction, key.graph_uuid)
        episode = EpisodeRecord(
            uuid=payload.episode_uuid,
            tenant=key.tenant,
            graph_uuid=key.graph_uuid,
            content=payload.fact,
            source="fact_triple",
            reference_time=payload.valid_at or now,
            metadata=payload.metadata,
            source_id=payload.source_id,
            source_class=payload.source_class,
            processed=False,
            task_uuid=claimed.task.uuid,
            created_at=now,
        )
        transaction.insert_episode(key.tenant, episode)
        created_records = [
            entity.to_record(key, now) for entity in payload.created_entities
        ]
        for record in created_records:
            transaction.upsert_entity(key.tenant, record)

        names = {entity.uuid: entity.name for entity in payload.created_entities}
        ends = {
            payload.subject_uuid: payload.source_name,
            payload.object_uuid: payload.target_name,
        }
        unnamed = [uuid for uuid, name in ends.items() if name is None]
        names |= {
            entity.uuid: entity.name
            for entity in transaction.get_entities(key.graph_uuid, unnamed)
        }
        mentions = [
            MentionRecord(
                uuid=UUIDFactory.deterministic("mention", episode.uuid, entity_uuid),
                graph_uuid=key.graph_uuid,
                episode_uuid=episode.uuid,
                entity_uuid=entity_uuid,
                name=name or names[entity_uuid],
                created_at=now,
            )
            for entity_uuid, name in ends.items()
        ]
        transaction.insert_mentions(mentions)
        for record in created_records:
            batch.entity(record)
        claim = ClaimRecord(
            uuid=payload.claim_uuid,
            tenant=key.tenant,
            graph_uuid=key.graph_uuid,
            episode_uuid=episode.uuid,
            subject_uuid=payload.subject_uuid,
            predicate=payload.predicate,
            object_uuid=payload.object_uuid,
            fact=payload.fact,
            kind="assert",
            modality="asserted",
            valid_at=payload.valid_at,
            invalid_at=payload.invalid_at,
            observed_at=payload.valid_at or now,
            recorded_at=now,
            source_id=payload.source_id,
            source_class=payload.source_class,
            attributes=payload.attributes,
        )
        transaction.insert_claims(key.tenant, [claim])
        changed = SlotFactRefresher().rederive_slot(
            transaction, key, payload.subject_uuid, payload.predicate, now=now
        )
        batch.episode(episode, mentions)
        batch.claim(claim)
        for fact in changed:
            batch.fact(fact)
        batch.append(claimed.task.uuid)
        holding_fact = next(
            (
                fact.uuid
                for fact in transaction.facts_of_slot(
                    key.graph_uuid, payload.subject_uuid, payload.predicate
                )
                if claim.uuid in fact.claim_uuids
            ),
            None,
        )
        return TaskResult(
            episode_uuid=episode.uuid,
            edge_uuid=holding_fact,
            claim_uuids=[claim.uuid],
            source_node_uuid=payload.subject_uuid,
            target_node_uuid=payload.object_uuid,
            node_uuids=[entity.uuid for entity in payload.created_entities],
        )

    def _resolve_payload(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        payload: EdgeAddPayload,
    ) -> EdgeAddPayload:
        """Resolve named ends at commit time and keep only genuinely new nodes."""
        by_uuid: dict[str, str] = {}
        created: dict[str, PlannedEntity] = {}
        for entity in payload.created_entities:
            name_key = NameNormalizer.key(entity.name)
            if name_key in by_uuid:
                by_uuid[entity.uuid] = by_uuid[name_key]
                continue
            matches = transaction.entities_by_name(key.graph_uuid, name_key)
            if matches:
                actual = transaction.resolve_entity(key.graph_uuid, matches[0].uuid)
            else:
                actual = entity.uuid
                created[actual] = entity
            by_uuid[name_key] = actual
            by_uuid[entity.uuid] = actual

        subject = by_uuid.get(
            NameNormalizer.key(payload.source_name or ""), payload.subject_uuid
        )
        target = by_uuid.get(
            NameNormalizer.key(payload.target_name or ""), payload.object_uuid
        )
        subject = transaction.resolve_entity(key.graph_uuid, subject)
        target = transaction.resolve_entity(key.graph_uuid, target)
        return payload.model_copy(
            update={
                "subject_uuid": subject,
                "object_uuid": target,
                "created_entities": list(created.values()),
                "edge_uuid": UUIDFactory.deterministic(
                    "fact",
                    key.graph_uuid,
                    subject,
                    payload.predicate,
                    target,
                    payload.claim_uuid,
                ),
            }
        )


class GraphWriteProcessor:
    """Run a claimed write: embed, commit under the writer lease, project, finish."""

    def __init__(
        self,
        memory_store: MemoryStore,
        projector: OutboxProjector,
        embeddings: EmbeddingCache,
        write: GraphWrite,
        user_summary: UserSummaryService | None = None,
    ) -> None:
        """Run one kind of graph write."""
        self._memory_store = memory_store
        self._projector = projector
        self._embeddings = embeddings
        self._write = write
        self._user_summary = user_summary

    @property
    def task_type(self) -> str:
        """Return the task type of the write."""
        return self._write.task_type

    async def process(self, claimed: ClaimedTask) -> None:
        """Run the claimed task, skipping a commit that already happened."""
        session = GraphTaskSession(self._memory_store, self._projector, claimed)
        await self._embeddings.ensure(session.key, self._write.embedded_texts(claimed))
        async with session.writer_lease() as held:
            if not held:
                return
            result = session.committed_result
            if result is None:
                result = await session.commit(
                    lambda transaction, now: self._write.commit(
                        transaction, session.key, claimed, now
                    )
                )
            await session.project()
            if self._user_summary is not None:
                try:
                    await self._user_summary.refresh(session)
                except UserSummaryError as error:
                    await session.finish(
                        result,
                        error=ErrorBody(
                            code="enrichment_failed",
                            message=redact_text(str(error)),
                        ),
                    )
                    return
            await session.finish(result)
