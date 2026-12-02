"""Queue and apply reversible entity merges."""

import asyncio
from datetime import datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel

from ontogr_mem.derivation.apply import SlotFactRefresher
from ontogr_mem.errors import InvalidRequestError, MergeBlockedError, NotFoundError
from ontogr_mem.ingestion.submission import WriteRequest
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import METADATA_KEY_PATTERN, GraphKey
from ontogr_mem.models.ontology import Ontology
from ontogr_mem.models.records import ClaimedTask, EntityRecord, MergeRecord
from ontogr_mem.models.tasks import Task, TaskResult
from ontogr_mem.projection.records import OutboxBatch


class MergePayload(BaseModel):
    """Input for a merge or unmerge task."""

    operation: Literal["merge", "unmerge"]
    winner_uuid: str | None = None
    loser_uuid: str | None = None
    merge_uuid: str | None = None
    actor: str
    force: bool = False


class MergeTransaction:
    """Validate and apply merge links inside one memory store transaction."""

    def check(
        self,
        transaction: MemoryStoreTransaction,
        graph_uuid: str,
        winner_uuid: str,
        loser_uuid: str,
        *,
        force: bool,
    ) -> None:
        """Reject invalid, identity-conflicting, or timeline-conflicting merges."""
        winner_uuid = transaction.resolve_entity(graph_uuid, winner_uuid)
        loser_uuid = transaction.resolve_entity(graph_uuid, loser_uuid)
        if winner_uuid == loser_uuid:
            raise InvalidRequestError("A node cannot be merged with itself.")
        entities = transaction.get_entities(graph_uuid, [winner_uuid, loser_uuid])
        by_uuid = {entity.uuid: entity for entity in entities}
        if winner_uuid not in by_uuid or loser_uuid not in by_uuid:
            raise NotFoundError("A merge node does not exist.")
        loser_family = self._family_entities(transaction, graph_uuid, loser_uuid)
        if any(entity.is_user for entity in loser_family):
            raise InvalidRequestError("The user node cannot be merged away.")
        if self._identity_conflicts(
            transaction,
            graph_uuid,
            self._family_entities(transaction, graph_uuid, winner_uuid),
            loser_family,
        ):
            raise MergeBlockedError("The nodes have conflicting identity values.")
        if not force and self._timeline_conflicts(
            transaction, graph_uuid, winner_uuid, loser_uuid
        ):
            raise MergeBlockedError("The nodes have conflicting timelines.")

    def apply(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        payload: MergePayload,
        task_uuid: str,
        now: datetime,
    ) -> TaskResult:
        """Apply a merge or unmerge and derive every affected slot again."""
        batch = OutboxBatch(transaction, key.graph_uuid)
        if payload.operation == "merge":
            winner_uuid = transaction.resolve_entity(
                key.graph_uuid, payload.winner_uuid or ""
            )
            loser_uuid = transaction.resolve_entity(
                key.graph_uuid, payload.loser_uuid or ""
            )
            self.check(
                transaction,
                key.graph_uuid,
                winner_uuid,
                loser_uuid,
                force=payload.force,
            )
            merge = MergeRecord(
                uuid=str(uuid4()),
                graph_uuid=key.graph_uuid,
                winner_uuid=winner_uuid,
                loser_uuid=loser_uuid,
                actor=payload.actor,
                created_at=now,
            )
            transaction.insert_merge(key.graph_uuid, merge)
            changed = self._rederive(
                transaction,
                key,
                [winner_uuid, loser_uuid],
                task_uuid=task_uuid,
                now=now,
                batch=batch,
            )
            return TaskResult(merge_uuid=merge.uuid, edge_uuids=changed)

        merge_uuid = payload.merge_uuid or ""
        merge = next(
            (
                item
                for item in transaction.active_merges(key.graph_uuid)
                if item.uuid == merge_uuid
            ),
            None,
        )
        if merge is None:
            raise NotFoundError("The active merge does not exist.")
        members = set(
            transaction.merge_group(
                key.graph_uuid,
                transaction.resolve_entity(key.graph_uuid, merge.winner_uuid),
            )
        )
        members.update(
            transaction.merge_group(
                key.graph_uuid,
                transaction.resolve_entity(key.graph_uuid, merge.loser_uuid),
            )
        )
        slots = transaction.slots_touching(key.graph_uuid, sorted(members))
        transaction.undo_merge(key.graph_uuid, merge_uuid, now)
        changed: list[str] = []
        seen: set[tuple[str, str]] = set()
        for subject_uuid, predicate in slots:
            root = transaction.resolve_entity(key.graph_uuid, subject_uuid)
            slot = (root, predicate)
            if slot in seen:
                continue
            seen.add(slot)
            for fact in SlotFactRefresher().rederive_slot(
                transaction, key, root, predicate, now=now
            ):
                batch.fact(fact)
                changed.append(fact.uuid)
        batch.append(task_uuid)
        return TaskResult(merge_uuid=merge_uuid, edge_uuids=changed)

    def _rederive(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        entities: list[str],
        *,
        task_uuid: str,
        now: datetime,
        batch: OutboxBatch,
    ) -> list[str]:
        members: set[str] = set()
        for entity_uuid in entities:
            root = transaction.resolve_entity(key.graph_uuid, entity_uuid)
            members.update(transaction.merge_group(key.graph_uuid, root))
        slots = transaction.slots_touching(key.graph_uuid, sorted(members))
        changed: list[str] = []
        seen: set[tuple[str, str]] = set()
        for subject_uuid, predicate in slots:
            root = transaction.resolve_entity(key.graph_uuid, subject_uuid)
            slot = (root, predicate)
            if slot in seen:
                continue
            seen.add(slot)
            for fact in SlotFactRefresher().rederive_slot(
                transaction, key, root, predicate, now=now
            ):
                batch.fact(fact)
                changed.append(fact.uuid)
        batch.append(task_uuid)
        return changed

    def _identity_conflicts(
        self,
        transaction: MemoryStoreTransaction,
        graph_uuid: str,
        winner: list[EntityRecord],
        loser: list[EntityRecord],
    ) -> bool:
        """Compare identity values declared for either entity type."""
        setting = transaction.get_setting(winner[0].tenant, graph_uuid, "ontology")
        ontology = Ontology.model_validate(setting) if setting else Ontology()
        declared: set[str] = set()
        for entity in [*winner, *loser]:
            for label in entity.labels:
                entity_type = next(
                    (item for item in ontology.entity_types if item.name == label),
                    None,
                )
                if entity_type is None:
                    continue
                shared = {item.name for item in entity_type.properties if item.shared}
                declared.update(
                    name
                    for name in entity_type.identity_properties
                    if name not in shared and METADATA_KEY_PATTERN.fullmatch(name)
                )
        return any(
            key in left.attributes
            and key in right.attributes
            and str(left.attributes[key]).strip().casefold()
            != str(right.attributes[key]).strip().casefold()
            for key in declared
            for left in winner
            for right in loser
        )

    def _family_entities(
        self, transaction: MemoryStoreTransaction, graph_uuid: str, root_uuid: str
    ) -> list[EntityRecord]:
        """Return the root and every active alias that resolves to it."""
        return transaction.get_entities(
            graph_uuid,
            sorted(transaction.merge_group(graph_uuid, root_uuid)),
        )

    def _timeline_conflicts(
        self,
        transaction: MemoryStoreTransaction,
        graph_uuid: str,
        winner_uuid: str,
        loser_uuid: str,
    ) -> bool:
        """Find overlapping, bounded assertions on single-valued predicates."""
        winner_entities = self._family_entities(transaction, graph_uuid, winner_uuid)
        loser_entities = self._family_entities(transaction, graph_uuid, loser_uuid)
        winner_members = {entity.uuid for entity in winner_entities}
        loser_members = {entity.uuid for entity in loser_entities}
        members = winner_members | loser_members
        setting = transaction.get_setting(
            winner_entities[0].tenant, graph_uuid, "ontology"
        )
        ontology = Ontology.model_validate(setting) if setting else Ontology()
        single = {
            edge.name for edge in ontology.edge_types if edge.cardinality == "single"
        }
        predicates = {
            predicate
            for subject, predicate in transaction.slots_of_graph(graph_uuid)
            if subject in members
        }
        predicates.update(single)
        for predicate in predicates & single:
            claims = transaction.claims_of_slot(graph_uuid, sorted(members), predicate)
            winner_claims = [
                claim
                for claim in claims
                if transaction.resolve_entity(graph_uuid, claim.subject_uuid)
                == winner_uuid
            ]
            loser_claims = [
                claim
                for claim in claims
                if transaction.resolve_entity(graph_uuid, claim.subject_uuid)
                == loser_uuid
            ]
            for left in winner_claims:
                if left.kind != "assert" or left.modality != "asserted":
                    continue
                for right in loser_claims:
                    if (
                        right.kind != "assert"
                        or right.modality != "asserted"
                        or left.valid_at is None
                        or left.invalid_at is None
                        or right.valid_at is None
                        or right.invalid_at is None
                    ):
                        continue
                    left_value = transaction.resolve_entity(
                        graph_uuid, left.object_uuid
                    )
                    right_value = transaction.resolve_entity(
                        graph_uuid, right.object_uuid
                    )
                    if left_value != right_value and max(
                        left.valid_at, right.valid_at
                    ) < min(left.invalid_at, right.invalid_at):
                        return True
        return False


class MergeWrite:
    """Commit one queued merge task."""

    def __init__(
        self, engine: MergeTransaction, *, operation: Literal["merge", "unmerge"]
    ):
        """Bind the strategy to its merge operation."""
        self._engine = engine
        self._operation = operation
        self.task_type = f"graph.node.{operation}"

    def embedded_texts(self, claimed: ClaimedTask) -> list[str]:
        """Return no new text for a merge task."""
        return []

    def commit(
        self,
        transaction: MemoryStoreTransaction,
        key: GraphKey,
        claimed: ClaimedTask,
        now: datetime,
    ) -> TaskResult:
        """Apply the merge task in the caller's transaction."""
        payload = MergePayload.model_validate(claimed.payload)
        return self._engine.apply(transaction, key, payload, claimed.task.uuid, now)


class MergeService:
    """Submit validated merge requests for one tenant."""

    def __init__(self, memory_store: MemoryStore, tenant: str) -> None:
        """Bind merge submission to the tenant memory store."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._engine = MergeTransaction()

    async def merge(
        self,
        graph_uuid: str,
        *,
        winner_node_uuid: str,
        loser_node_uuid: str,
        actor: str,
        force: bool = False,
        idempotency_key: str | None = None,
    ) -> Task:
        """Validate and queue an entity merge."""
        request = WriteRequest(
            self._tenant,
            "graph.node.merge",
            {
                "graph_uuid": graph_uuid,
                "winner_node_uuid": winner_node_uuid,
                "loser_node_uuid": loser_node_uuid,
                "actor": actor,
                "force": force,
            },
            idempotency_key=idempotency_key,
        )

        def submit(transaction: MemoryStoreTransaction) -> Task:
            existing = request.find_existing(transaction)
            if existing is not None:
                return existing
            self._engine.check(
                transaction,
                graph_uuid,
                winner_node_uuid,
                loser_node_uuid,
                force=force,
            )
            return request.insert_task(
                transaction,
                graph_uuid,
                MergePayload(
                    operation="merge",
                    winner_uuid=winner_node_uuid,
                    loser_uuid=loser_node_uuid,
                    actor=actor,
                    force=force,
                ).model_dump(mode="json"),
            )

        return await self._memory_store.write(submit)

    async def unmerge(
        self,
        graph_uuid: str,
        merge_uuid: str,
        *,
        actor: str,
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue an undo for an active merge."""
        request = WriteRequest(
            self._tenant,
            "graph.node.unmerge",
            {"graph_uuid": graph_uuid, "merge_uuid": merge_uuid, "actor": actor},
            idempotency_key=idempotency_key,
        )

        def submit(transaction: MemoryStoreTransaction) -> Task:
            existing = request.find_existing(transaction)
            if existing is not None:
                return existing
            if not any(
                item.uuid == merge_uuid
                for item in transaction.active_merges(graph_uuid)
            ):
                raise NotFoundError("The active merge does not exist.")
            return request.insert_task(
                transaction,
                graph_uuid,
                MergePayload(
                    operation="unmerge", merge_uuid=merge_uuid, actor=actor
                ).model_dump(mode="json"),
            )

        return await self._memory_store.write(submit)


class MergeCandidateScanner:
    """Propose merges for live roots that share a non-shared identifier."""

    INTERVAL_SECONDS = 300.0

    def __init__(self, memory_store: MemoryStore) -> None:
        """Bind the periodic scan to the shared memory store."""
        self._memory_store = memory_store

    def _all_entities(
        self, transaction: MemoryStoreTransaction, graph_uuid: str
    ) -> list[EntityRecord]:
        """Read every entity root candidate across repository pages."""
        entities: list[EntityRecord] = []
        cursor: str | None = None
        while True:
            page = transaction.list_entities(
                graph_uuid,
                order_by="created_at",
                order="asc",
                page_size=200,
                cursor=cursor,
            )
            entities.extend(page.items)
            if page.next_cursor is None:
                return entities
            cursor = page.next_cursor

    async def run(self) -> None:
        """Scan every served graph until cancelled."""
        while True:
            keys = await self._memory_store.read(
                lambda transaction: transaction.all_graph_keys()
            )
            for key in keys:
                await self.sweep_graph(key)
            await asyncio.sleep(self.INTERVAL_SECONDS)

    async def sweep_graph(self, key: GraphKey) -> None:
        """Queue one merge proposal per eligible identity pair."""

        def candidates(
            transaction: MemoryStoreTransaction,
        ) -> list[tuple[str, str]]:
            roots = [
                entity
                for entity in self._all_entities(transaction, key.graph_uuid)
                if transaction.resolve_entity(key.graph_uuid, entity.uuid)
                == entity.uuid
            ]
            setting = transaction.get_setting(key.tenant, key.graph_uuid, "ontology")
            ontology = Ontology.model_validate(setting) if setting else Ontology()
            historical = {
                frozenset((merge.winner_uuid, merge.loser_uuid))
                for merge in transaction.merge_history(key.graph_uuid)
            }
            by_identity: dict[tuple[str, str, str], list[EntityRecord]] = {}
            for entity in roots:
                for label in entity.labels:
                    entity_type = next(
                        (item for item in ontology.entity_types if item.name == label),
                        None,
                    )
                    if entity_type is None:
                        continue
                    shared = {
                        item.name for item in entity_type.properties if item.shared
                    }
                    for name in entity_type.identity_properties:
                        if name in shared or not METADATA_KEY_PATTERN.fullmatch(name):
                            continue
                        value = entity.attributes.get(name)
                        if value is not None and str(value).strip():
                            normalized = str(value).strip().casefold()
                            by_identity.setdefault(
                                (label, name, normalized), []
                            ).append(entity)
            proposals: set[tuple[str, str]] = set()
            engine = MergeTransaction()
            for entities in by_identity.values():
                for index, left in enumerate(entities):
                    for right in entities[index + 1 :]:
                        pair = frozenset((left.uuid, right.uuid))
                        if len(pair) != 2 or pair in historical:
                            continue
                        older, newer = sorted(
                            (left, right), key=lambda item: (item.created_at, item.uuid)
                        )
                        try:
                            engine.check(
                                transaction,
                                key.graph_uuid,
                                older.uuid,
                                newer.uuid,
                                force=False,
                            )
                        except MergeBlockedError:
                            continue
                        proposals.add((older.uuid, newer.uuid))
            return sorted(proposals)

        for winner_uuid, loser_uuid in await self._memory_store.read(candidates):
            await MergeService(self._memory_store, key.tenant).merge(
                key.graph_uuid,
                winner_node_uuid=winner_uuid,
                loser_node_uuid=loser_uuid,
                actor="system",
                idempotency_key=f"sweep:{winner_uuid}:{loser_uuid}",
            )
