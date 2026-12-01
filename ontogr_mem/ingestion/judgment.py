"""Capture conflict judgments during analysis and store them at commit."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models import Model

from ontogr_mem.inference.language_models import LanguageModelFactory
from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.models.common import NameNormalizer
from ontogr_mem.models.ontology import Ontology
from ontogr_mem.models.records import ClaimRecord, EntityRecord, JudgmentRecord
from ontogr_mem.prompts.judgment import (
    JUDGMENT_INSTRUCTIONS,
    JudgmentOutput,
    JudgmentPromptBuilder,
)


if TYPE_CHECKING:
    from ontogr_mem.ingestion.extraction import AnalysisClaim


class SlotJudgment(BaseModel):
    """An indexed verdict carried from analysis to the commit transaction."""

    subject: str
    predicate: str
    values: list[str]
    conflicts: list[tuple[int, int]]


class JudgmentService:
    """Ask once per undeclared slot and persist the validated verdict."""

    async def analyze(
        self,
        model: Model | None,
        *,
        ontology: Ontology,
        claims: Sequence[AnalysisClaim],
        entities: Sequence[EntityRecord],
        uuid_by_name: Mapping[str, str],
        root_by_name: Mapping[str, str],
        existing_by_slot: Mapping[tuple[str, str], Sequence[ClaimRecord]],
    ) -> list[SlotJudgment]:
        """Return verdicts for undeclared slots touched by new claims."""
        if model is None:
            return []
        entity_by_uuid = {entity.uuid: entity for entity in entities}
        current: dict[tuple[str, str], set[str]] = defaultdict(set)
        subject_names: dict[str, str] = {}
        for claim in claims:
            subject_key = NameNormalizer.key(claim.subject)
            subject_uuid = uuid_by_name.get(subject_key)
            if subject_uuid is None:
                continue
            root = root_by_name.get(subject_key, subject_uuid)
            current[(root, claim.predicate)].add(claim.object_name)
            subject_names[root] = claim.subject
        verdicts: list[SlotJudgment] = []
        for (root, predicate), values in current.items():
            if any(
                edge.name == predicate and edge.cardinality is not None
                for edge in ontology.edge_types
            ):
                continue
            for claim in existing_by_slot.get((root, predicate), ()):
                value_entity = entity_by_uuid.get(claim.object_uuid)
                if value_entity is not None:
                    values.add(value_entity.name)
            distinct = sorted({NameNormalizer.collapse(value) for value in values})
            if len(distinct) < 2:
                continue
            subject_entity = entity_by_uuid.get(root)
            subject_name = (
                subject_entity.name
                if subject_entity is not None
                else NameNormalizer.collapse(subject_names[root])
            )
            request = LanguageModelFactory.request_settings(model)
            result = await Agent(
                model,
                output_type=request.output(JudgmentOutput),
                model_settings=request.model_settings,
                instructions=JUDGMENT_INSTRUCTIONS,
                retries=1,
            ).run(
                JudgmentPromptBuilder.build(
                    subject=subject_name,
                    predicate=predicate,
                    values=distinct,
                )
            )
            pairs = sorted(
                {
                    (min(pair.left, pair.right), max(pair.left, pair.right))
                    for pair in result.output.conflicts
                    if pair.left != pair.right
                    and 0 <= pair.left < len(distinct)
                    and 0 <= pair.right < len(distinct)
                }
            )
            verdicts.append(
                SlotJudgment(
                    subject=subject_name,
                    predicate=predicate,
                    values=distinct,
                    conflicts=pairs,
                )
            )
        return verdicts

    def store(
        self,
        transaction: MemoryStoreTransaction,
        graph_uuid: str,
        verdicts: Sequence[SlotJudgment],
        *,
        uuid_by_name: Mapping[str, str],
        now: datetime,
    ) -> list[JudgmentRecord]:
        """Store verdicts with claim hashes in the caller's transaction."""
        written: list[JudgmentRecord] = []
        for verdict in verdicts:
            subject_uuid = uuid_by_name.get(NameNormalizer.key(verdict.subject))
            if subject_uuid is None:
                matches = transaction.entities_by_name(
                    graph_uuid, NameNormalizer.key(verdict.subject)
                )
                subject_uuid = matches[0].uuid if matches else None
            if subject_uuid is None:
                continue
            values = {
                index: transaction.resolve_entity(graph_uuid, entity_uuid)
                for index, value in enumerate(verdict.values)
                if (
                    entity_uuid := uuid_by_name.get(NameNormalizer.key(value))
                    or self._entity_uuid(transaction, graph_uuid, value)
                )
                is not None
            }
            pairs: list[tuple[str, str]] = [
                (values[left], values[right])
                for left, right in verdict.conflicts
                if left in values and right in values and values[left] != values[right]
            ]
            subjects = {subject_uuid}
            subjects.update(
                merge.loser_uuid
                for merge in transaction.active_merges(graph_uuid)
                if transaction.resolve_entity(graph_uuid, merge.loser_uuid)
                == subject_uuid
            )
            claims = transaction.claims_of_slot(
                graph_uuid, sorted(subjects), verdict.predicate
            )
            covered_values = set(values.values())
            covered = sorted(
                claim.uuid
                for claim in claims
                if transaction.resolve_entity(graph_uuid, claim.object_uuid)
                in covered_values
            )
            claims_hash = hashlib.sha256(
                json.dumps(covered, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            existing = transaction.find_judgments(
                graph_uuid, subject_uuid, verdict.predicate
            )
            if any(row.claims_hash == claims_hash for row in existing):
                continue
            row = JudgmentRecord(
                uuid=str(uuid4()),
                graph_uuid=graph_uuid,
                subject_uuid=subject_uuid,
                predicate=verdict.predicate,
                claims_hash=claims_hash,
                conflicts=[
                    pair if pair[0] <= pair[1] else (pair[1], pair[0]) for pair in pairs
                ],
                created_at=now,
            )
            transaction.insert_judgment(graph_uuid, row)
            written.append(row)
        return written

    def _entity_uuid(
        self, transaction: MemoryStoreTransaction, graph_uuid: str, name: str
    ) -> str | None:
        matches = transaction.entities_by_name(graph_uuid, NameNormalizer.key(name))
        return matches[0].uuid if matches else None
