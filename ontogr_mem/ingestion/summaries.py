"""Batch entity summaries produced by the small language model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models import Model

from ontogr_mem.inference.language_models import LanguageModelFactory
from ontogr_mem.ingestion.session import GraphTaskSession
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.records import EntityRecord
from ontogr_mem.projection.records import OutboxBatch
from ontogr_mem.prompts.summaries import (
    SUMMARY_INSTRUCTIONS,
    SummaryPromptBuilder,
)


_STORED_SUMMARY_LIMIT = 500


class SummarizedEntity(BaseModel):
    """One summary emitted by the model.

    Attributes:
        index: Position of the entity in the batch.
        summary: Short factual summary of the entity.
    """

    index: int
    summary: str


class EntitySummaries(BaseModel):
    """Typed response of one batch summary call."""

    summaries: list[SummarizedEntity] = Field(default_factory=list)


class EntitySummarizer:
    """Summarize a batch of entities with one language model call."""

    def __init__(self, model: Model) -> None:
        """Use one small language model for every batch call."""
        self._model = model

    async def summarize(
        self,
        *,
        content: str,
        names: Sequence[str],
        previous_episodes: Sequence[str] = (),
        existing_summaries: Sequence[str] | None = None,
    ) -> dict[int, str]:
        """Return a short summary for each entity that has information.

        One model call covers the whole batch. Returned indices refer to positions
        in ``names``. Summaries are trimmed to 500 characters before storage. No
        model call is made when there are no entities to summarize.

        Args:
            content: Episode text that mentions the entities.
            names: Entity names in the order used by the output indices.
            previous_episodes: Earlier episode texts, oldest first, for context.
            existing_summaries: Stored summaries aligned with ``names``.

        Returns:
            A mapping of entity index to summary. Entities without a summary are
            absent from the mapping.
        """
        if not names:
            return {}
        request = LanguageModelFactory.request_settings(self._model)
        agent = Agent(
            self._model,
            output_type=request.output(EntitySummaries),
            model_settings=request.model_settings,
            instructions=SUMMARY_INSTRUCTIONS,
            retries=1,
        )
        prompt = SummaryPromptBuilder.build(
            content=content,
            names=names,
            previous_episodes=previous_episodes,
            existing_summaries=existing_summaries,
        )
        result = await agent.run(prompt)
        summaries: dict[int, str] = {}
        for item in result.output.summaries:
            if not 0 <= item.index < len(names):
                continue
            text = " ".join(item.summary.split())[:_STORED_SUMMARY_LIMIT]
            if text:
                summaries[item.index] = text
        return summaries


class SummaryRebuilder:
    """Rebuild entity summaries from the episodes left after a delete."""

    def __init__(
        self,
        memory_store: MemoryStore,
        summarizer: EntitySummarizer | None,
    ) -> None:
        """Bind the rebuild to a memory store and optional model."""
        self._memory_store = memory_store
        self._summarizer = summarizer

    async def rebuild_after_delete(
        self, session: GraphTaskSession, removed_episode_uuid: str
    ) -> None:
        """Replace summaries of entities that still have supporting episodes.

        The user entity keeps its identity and is never summarized here. An entity
        the model returns no summary for has its stored summary cleared. A model
        failure leaves every stored summary unchanged.
        """
        if self._summarizer is None:
            return

        key = session.key

        def collect(
            transaction: MemoryStoreTransaction,
        ) -> tuple[list[EntityRecord], str]:
            listed: list[EntityRecord] = []
            cursor: str | None = None
            while True:
                page = transaction.list_entities(
                    key.graph_uuid,
                    order_by="uuid",
                    order="asc",
                    page_size=100,
                    cursor=cursor,
                )
                listed.extend(page.items)
                if page.next_cursor is None:
                    break
                cursor = page.next_cursor
            entities = [
                entity for entity in listed if not entity.is_user and entity.summary
            ]
            targets: list[EntityRecord] = []
            texts: list[str] = []
            for entity in entities:
                episodes = [
                    uuid
                    for uuid in transaction.episodes_of_entity(
                        key.graph_uuid, entity.uuid
                    )
                    if uuid != removed_episode_uuid
                ][:10]
                episode_texts = [
                    episode.content
                    for episode_uuid in episodes
                    if (
                        episode := transaction.get_episode(key.graph_uuid, episode_uuid)
                    )
                    is not None
                ]
                if not episode_texts:
                    continue
                targets.append(entity)
                texts.extend(reversed(episode_texts))
            return targets, "\n".join(texts)

        targets, content = await self._memory_store.read(collect)
        if not targets or not content:
            return
        summaries = await self._summarizer.summarize(
            content=content, names=[entity.name for entity in targets]
        )

        def commit(transaction: MemoryStoreTransaction) -> None:
            session.require_task_lease(transaction)
            session.require_writer(transaction)
            batch = OutboxBatch(transaction, key.graph_uuid)
            for index, entity in enumerate(targets):
                text = summaries.get(index, "")
                transaction.update_entity_summary(key.graph_uuid, entity.uuid, text)
                batch.entity(replace(entity, summary=text))
            batch.append(session.task_uuid)

        await self._memory_store.write(commit)
        await session.project()
