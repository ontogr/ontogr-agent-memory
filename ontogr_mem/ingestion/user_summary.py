"""Generate and store the summary of a graph's user entity."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models import Model

from ontogr_mem.context.instructions import InstructionsService
from ontogr_mem.inference.language_models import LanguageModelFactory
from ontogr_mem.ingestion.session import GraphTaskSession
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.context import Instruction
from ontogr_mem.models.records import EntityRecord, FactRecord
from ontogr_mem.projection.records import OutboxBatch
from ontogr_mem.prompts.user_summary import (
    SUMMARY_CHAR_TARGET,
    UserSummaryPromptBuilder,
)
from ontogr_mem.search.visibility import FactVisibility


_FACT_TEXT_LIMIT = 500
_FACT_LIMIT = 50


class UserSummaryError(Exception):
    """The language model did not produce a user summary."""


class GeneratedUserSummary(BaseModel):
    """Typed response of one user summary call."""

    summary: str


class UserSummarizer:
    """Summarize the facts about a user with one language model call."""

    def __init__(self, model: Model) -> None:
        """Use one language model for every user summary."""
        self._model = model

    async def summarize(
        self,
        *,
        facts: Sequence[str],
        instructions: Sequence[Instruction],
        previous_summary: str = "",
    ) -> str:
        """Return one profile text for the user.

        Args:
            facts: Current fact texts that touch the user entity.
            instructions: Focus areas the profile must follow.
            previous_summary: Summary already stored on the user entity.

        Returns:
            The generated summary, trimmed to 500 characters. An empty input
            produces an empty result without calling the model.
        """
        if not facts or not instructions:
            return ""
        request = LanguageModelFactory.request_settings(self._model)
        agent = Agent(
            self._model,
            output_type=request.output(GeneratedUserSummary),
            model_settings=request.model_settings,
            instructions=UserSummaryPromptBuilder.instructions(),
            retries=1,
        )
        prompt = UserSummaryPromptBuilder.build(
            facts=facts,
            instructions=instructions,
            previous_summary=previous_summary,
        )
        result = await agent.run(prompt)
        return " ".join(result.output.summary.split())[:SUMMARY_CHAR_TARGET]


class UserSummaryInputs(BaseModel):
    """The stable inputs of one user summary generation."""

    entity: EntityRecord
    facts: list[str]
    previous_summary: str
    instructions: list[Instruction]


class UserSummaryService:
    """Refresh a user summary after a write and project the stored change."""

    STORED_KEY = "user_summary_stored"

    def __init__(
        self,
        memory_store: MemoryStore,
        summarizer: UserSummarizer | None,
        instructions: InstructionsService,
    ) -> None:
        """Bind summary work to its memory store and models."""
        self._memory_store = memory_store
        self._summarizer = summarizer
        self._instructions = instructions

    async def refresh(self, session: GraphTaskSession) -> None:
        """Write an updated summary when instructions and facts are available.

        A graph without a user entity, without resolved instructions or without
        current facts is left unchanged. A task stores its summary once, so a
        resumed task does not summarize its own earlier output.

        Args:
            session: The claimed task. The summary is written under its writer
                lease, which is taken here when the caller does not hold it.

        Raises:
            UserSummaryError: The language model call failed. Store and
                projection errors are raised as they are.
        """
        if self._summarizer is None or session.payload.get(self.STORED_KEY):
            return
        key = session.key
        inputs = await self._memory_store.read(
            lambda transaction: self._load(transaction, key)
        )
        if inputs is None or not inputs.instructions or not inputs.facts:
            return
        try:
            summary = await self._summarizer.summarize(
                facts=inputs.facts,
                instructions=inputs.instructions,
                previous_summary=inputs.previous_summary,
            )
        except Exception as error:
            raise UserSummaryError(str(error)) from error
        if not summary:
            return
        if session.holds_writer:
            await self._store(session, inputs, summary)
            return
        async with session.writer_lease(wait=True):
            await self._store(session, inputs, summary)

    async def _store(
        self, session: GraphTaskSession, inputs: UserSummaryInputs, summary: str
    ) -> None:
        """Save the summary, its projection row and the task marker together."""
        key = session.key
        payload = session.payload | {self.STORED_KEY: True}

        def save(transaction: MemoryStoreTransaction) -> None:
            session.require_task_lease(transaction)
            session.require_writer(transaction)
            transaction.update_entity_summary(
                key.graph_uuid, inputs.entity.uuid, summary
            )
            batch = OutboxBatch(transaction, key.graph_uuid)
            batch.entity(replace(inputs.entity, summary=summary))
            batch.append(session.task_uuid)
            if session.stage is not None:
                transaction.set_task_stage(
                    session.task_uuid, session.stage, payload=payload
                )

        await self._memory_store.write(save)
        session.payload = payload
        await session.project()

    def _load(
        self, transaction: MemoryStoreTransaction, key: GraphKey
    ) -> UserSummaryInputs | None:
        """Read the user entity, its current facts and its effective instructions."""
        entity = transaction.find_user_entity(key.graph_uuid)
        if entity is None:
            return None
        instructions = self._instructions.read(transaction, key, "user_summary")
        if not instructions.instructions:
            return None
        user_uuid = transaction.resolve_entity(key.graph_uuid, entity.uuid)
        facts: list[str] = []
        for fact in transaction.all_facts(key.graph_uuid):
            if not self._is_current(fact):
                continue
            endpoints = {
                transaction.resolve_entity(key.graph_uuid, fact.subject_uuid),
                transaction.resolve_entity(key.graph_uuid, fact.object_uuid),
            }
            if user_uuid not in endpoints:
                continue
            facts.append(fact.fact[:_FACT_TEXT_LIMIT])
        return UserSummaryInputs(
            entity=entity,
            facts=facts[-_FACT_LIMIT:],
            previous_summary=entity.summary or "",
            instructions=instructions.instructions,
        )

    @staticmethod
    def _is_current(fact: FactRecord) -> bool:
        """Report whether a fact state is still part of the current graph."""
        return FactVisibility.current(fact, datetime.now(UTC), None)
