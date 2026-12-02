"""Queue and run ``graph.reflect``, which distils session episodes into lessons.

Episodes are grouped by their ``session_id`` metadata key. A curator call proposes
lessons for each batch of episodes, and a writer call decides each new lesson. A
lesson is stored as pending, as accepted when auto accept is set, or as rejected.
Lessons are stored only; they never become claims or facts. A session's watermark
moves only when every model call for that session succeeded.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior
from pydantic_ai.models import Model

from ontogr_mem.api.graphs import GraphKeyResolver
from ontogr_mem.governance.consolidation_settings import (
    ReflectionSettings,
)
from ontogr_mem.inference.language_models import LanguageModelFactory
from ontogr_mem.ingestion.submission import WriteRequest
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey, IdentifierValidator, UUIDFactory
from ontogr_mem.models.lessons import (
    Lesson,
    LessonStatus,
    LessonVerdict,
    ReflectionWatermark,
)
from ontogr_mem.models.records import ClaimedTask, EpisodeRecord
from ontogr_mem.models.tasks import ErrorBody, Task, TaskResult, TaskStatus
from ontogr_mem.prompts.reflection import (
    CURATOR_INSTRUCTIONS,
    WRITER_INSTRUCTIONS,
    curator_prompt,
    writer_prompt,
)


REFLECT_TASK = "graph.reflect"
SESSION_KEY = "session_id"


class LessonDraft(BaseModel):
    """A lesson proposed from the episodes of one batch.

    Attributes:
        text: Lesson text.
        entry_ids: Identifiers of the episodes the lesson comes from.
    """

    text: str = Field(min_length=1)
    entry_ids: list[str] = Field(default_factory=list)


class CuratorAnswer(BaseModel):
    """The lessons the curator proposes for one batch."""

    lessons: list[LessonDraft] = Field(default_factory=list)


class WriterAnswer(BaseModel):
    """The writer's decision on one proposed lesson."""

    verdict: LessonVerdict


class ReflectionPayload(BaseModel):
    """Task input of ``graph.reflect``.

    Attributes:
        graph_uuid: Graph whose sessions are distilled.
    """

    graph_uuid: str


def normalize_lesson_text(text: str) -> str:
    """Return the text with case and runs of whitespace folded."""
    return " ".join(text.casefold().split())


def lesson_uuid(graph_uuid: str, session_id: str, text: str) -> str:
    """Return the stable identifier of a lesson in one session of one graph.

    The same lesson text from the same session is decided once, whatever its case
    or spacing.
    """
    return UUIDFactory.deterministic(
        "lesson", graph_uuid, session_id, normalize_lesson_text(text)
    )


def status_for(verdict: LessonVerdict, *, auto_accept: bool) -> LessonStatus:
    """Return the review state a writer verdict gives a lesson."""
    if verdict is not LessonVerdict.ACCEPT:
        return LessonStatus.REJECTED
    return LessonStatus.ACCEPTED if auto_accept else LessonStatus.PENDING


def episodes_by_session(
    episodes: Iterable[EpisodeRecord],
) -> dict[str, list[EpisodeRecord]]:
    """Group episodes by their session identifier, oldest first.

    Episodes without a non-blank ``session_id`` string are left out.
    """
    grouped: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for episode in episodes:
        session_id = episode.metadata.get(SESSION_KEY)
        if isinstance(session_id, str) and session_id.strip():
            grouped[session_id].append(episode)
    return {
        session_id: sorted(items, key=lambda item: (item.created_at, item.uuid))
        for session_id, items in grouped.items()
    }


def due_episodes(
    episodes: Sequence[EpisodeRecord], watermark: ReflectionWatermark | None
) -> list[EpisodeRecord]:
    """Return the episodes of one session that come after its watermark.

    Args:
        episodes: Episodes of one session, oldest first.
        watermark: Last finished episode of the session, or None before any run.
    """
    if watermark is None:
        return list(episodes)
    mark = (watermark.created_at, watermark.episode_uuid)
    return [
        episode for episode in episodes if (episode.created_at, episode.uuid) > mark
    ]


def episode_helpfulness(
    fact_scores: Mapping[str, Sequence[float]],
    fact_claims: Mapping[str, Sequence[str]],
    claim_episodes: Mapping[str, str],
) -> dict[str, float]:
    """Return the mean feedback of the facts that cite each episode.

    Args:
        fact_scores: Feedback scores of each fact.
        fact_claims: Claim identifiers that support each fact.
        claim_episodes: Episode that carried each claim.

    Returns:
        The mean score of each episode with rated supporting facts. Episodes
        without rated facts are absent.
    """
    totals: dict[str, list[float]] = defaultdict(list)
    for fact, scores in fact_scores.items():
        episodes = {
            claim_episodes[claim]
            for claim in fact_claims.get(fact, ())
            if claim in claim_episodes
        }
        for episode in episodes:
            totals[episode].extend(scores)
    return {
        episode: sum(scores) / len(scores)
        for episode, scores in totals.items()
        if scores
    }


def _all_episodes(
    transaction: MemoryStoreTransaction, graph_uuid: str
) -> list[EpisodeRecord]:
    """Read every episode of a graph in creation order."""
    found: list[EpisodeRecord] = []
    cursor: str | None = None
    while True:
        page = transaction.list_episodes(
            graph_uuid,
            document_id=None,
            order_by="created_at",
            order="asc",
            page_size=200,
            cursor=cursor,
        )
        found.extend(page.items)
        if page.next_cursor is None:
            return found
        cursor = page.next_cursor


def _helpfulness(
    transaction: MemoryStoreTransaction, graph_uuid: str
) -> dict[str, float]:
    """Return each episode's helpfulness from the feedback on its supported facts."""
    fact_scores = {
        target: [score for _time, score in events]
        for target, events in transaction.feedback_events(graph_uuid).items()
    }
    if not fact_scores:
        return {}
    facts = transaction.get_facts(graph_uuid, list(fact_scores))
    fact_claims = {fact.uuid: fact.claim_uuids for fact in facts}
    claim_ids = sorted({claim for claims in fact_claims.values() for claim in claims})
    claims = transaction.get_claims(graph_uuid, claim_ids) if claim_ids else []
    claim_episodes = {claim.uuid: claim.episode_uuid for claim in claims}
    return episode_helpfulness(fact_scores, fact_claims, claim_episodes)


@dataclass
class _Plan:
    """What one run reads before its model calls."""

    due: dict[str, list[EpisodeRecord]]
    helpfulness: dict[str, float]
    lesson_uuids: set[str]
    known: list[str]


@dataclass
class _Run:
    """Agents, counts and state that every session of one run shares."""

    tenant: str
    curator: Agent[None, Any]
    writer: Agent[None, Any]
    known: list[str]
    seen: set[str]
    counts: dict[str, int] = field(
        default_factory=lambda: {
            "sessions": 0,
            "proposed": 0,
            "rejected": 0,
            "duplicates": 0,
        }
    )
    failed: int = 0


class ReflectionService:
    """Queue reflection runs of a graph."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        keys: GraphKeyResolver,
    ) -> None:
        """Bind the service to one tenant's memory store."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = keys

    async def reflect(self, graph_uuid: str) -> Task:
        """Queue one reflection run of a graph.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.

        Returns:
            The queued task. Its result holds the counts of the run.

        Raises:
            InvalidIdentifierError: The graph identifier is malformed.
            NotFoundError: The graph does not exist in the tenant.
        """
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        payload = ReflectionPayload(graph_uuid=key.graph_uuid)
        arguments = payload.model_dump(mode="json")
        request = WriteRequest(self._tenant, REFLECT_TASK, arguments)
        return await self._memory_store.write(
            lambda transaction: request.insert_task(
                transaction, key.graph_uuid, arguments
            )
        )


class ReflectionProcessor:
    """Run a queued reflection: curate and decide lessons for each due session."""

    def __init__(
        self,
        memory_store: MemoryStore,
        settings: ReflectionSettings,
        *,
        llm: Model | None,
        small_llm: Model | None,
    ) -> None:
        """Bind the processor to the memory store, settings and language models.

        The curator runs on ``llm`` and the writer on ``small_llm``. Without
        either model the task ends with a ``no_model`` error and writes nothing.
        """
        self._memory_store = memory_store
        self._settings = settings
        self._curator = (
            None
            if llm is None
            else self._agent(llm, CuratorAnswer, CURATOR_INSTRUCTIONS)
        )
        self._writer = (
            None
            if small_llm is None
            else self._agent(small_llm, WriterAnswer, WRITER_INSTRUCTIONS)
        )

    @property
    def task_type(self) -> str:
        """Return the task type this processor runs."""
        return REFLECT_TASK

    async def process(self, claimed: ClaimedTask) -> None:
        """Distil every session with due episodes and record the counts."""
        payload = ReflectionPayload.model_validate(claimed.payload)
        if self._curator is None or self._writer is None:
            await self._finish(
                claimed,
                "partial",
                TaskResult(counts={}),
                ErrorBody(
                    code="no_model",
                    message=(
                        "No language model is configured, so reflection did not run."
                    ),
                ),
            )
            return
        key = GraphKey(claimed.tenant, payload.graph_uuid)
        plan = await self._memory_store.read(
            lambda transaction: self._plan(transaction, key)
        )
        run = _Run(
            tenant=claimed.tenant,
            curator=self._curator,
            writer=self._writer,
            known=list(plan.known),
            seen=set(plan.lesson_uuids),
        )
        for session_id, episodes in sorted(plan.due.items()):
            run.counts["sessions"] += 1
            complete = await self._distil(
                key, session_id, episodes, plan.helpfulness, run
            )
            if complete:
                await self._advance(key, session_id, episodes[-1], run.tenant)
        if run.failed:
            await self._finish(
                claimed,
                "partial",
                TaskResult(counts=run.counts),
                ErrorBody(
                    code="model_failed",
                    message=(
                        f"{run.failed} model call(s) failed. Their sessions are "
                        "retried by the next run."
                    ),
                ),
            )
            return
        await self._finish(claimed, "succeeded", TaskResult(counts=run.counts))

    @staticmethod
    def _agent(
        model: Model, output_type: type[BaseModel], instructions: str
    ) -> Agent[None, Any]:
        """Build the typed agent of one role on one language model."""
        request = LanguageModelFactory.request_settings(model)
        return Agent(
            model,
            output_type=request.output(output_type),
            model_settings=request.model_settings,
            instructions=instructions,
            retries=1,
        )

    def _plan(self, transaction: MemoryStoreTransaction, key: GraphKey) -> _Plan:
        """Read the due episodes, helpfulness and existing lessons of a graph."""
        sessions = episodes_by_session(_all_episodes(transaction, key.graph_uuid))
        due: dict[str, list[EpisodeRecord]] = {}
        for session_id, episodes in sessions.items():
            mark = transaction.get_reflection_watermark(key.graph_uuid, session_id)
            pending = due_episodes(episodes, mark)
            if pending:
                due[session_id] = pending
        helpfulness = _helpfulness(transaction, key.graph_uuid) if due else {}
        return _Plan(
            due=due,
            helpfulness=helpfulness,
            lesson_uuids=transaction.lesson_uuids(key.graph_uuid),
            known=transaction.known_lesson_texts(key.graph_uuid),
        )

    async def _distil(
        self,
        key: GraphKey,
        session_id: str,
        episodes: Sequence[EpisodeRecord],
        helpfulness: Mapping[str, float],
        run: _Run,
    ) -> bool:
        """Decide the lessons of one session in batches.

        Returns:
            Whether every model call for the session succeeded.
        """
        minimum = self._settings.min_helpfulness
        eligible = [
            episode
            for episode in episodes
            if helpfulness.get(episode.uuid, minimum) >= minimum
        ]
        complete = True
        size = self._settings.batch_size
        for start in range(0, len(eligible), size):
            batch = eligible[start : start + size]
            batch_complete = await self._decide_batch(key, session_id, batch, run)
            complete = complete and batch_complete
        return complete

    async def _decide_batch(
        self,
        key: GraphKey,
        session_id: str,
        batch: Sequence[EpisodeRecord],
        run: _Run,
    ) -> bool:
        """Curate one batch and decide each new lesson it proposes.

        A lesson that cites no episode of its batch is rejected as unsupported
        without a writer call. Lessons already stored for the session count as
        duplicates and cost no model call.
        """
        texts = {episode.uuid: episode.content for episode in batch}
        try:
            curated = await run.curator.run(
                curator_prompt([(episode.uuid, episode.content) for episode in batch])
            )
        except (ModelAPIError, UnexpectedModelBehavior):
            run.failed += 1
            return False
        decided: list[Lesson] = []
        complete = True
        now = datetime.now(UTC)
        for draft in curated.output.lessons:
            identifier = lesson_uuid(key.graph_uuid, session_id, draft.text)
            if identifier in run.seen:
                run.counts["duplicates"] += 1
                continue
            sources = [
                entry_id
                for entry_id in dict.fromkeys(draft.entry_ids)
                if entry_id in texts
            ]
            verdict: LessonVerdict | None = LessonVerdict.UNSUPPORTED
            if sources:
                verdict = await self._judge(
                    draft.text, [texts[entry_id] for entry_id in sources], run
                )
            if verdict is None:
                complete = False
                continue
            run.seen.add(identifier)
            decided.append(
                Lesson(
                    uuid=identifier,
                    graph_uuid=key.graph_uuid,
                    session_id=session_id,
                    text=draft.text,
                    source_uuids=sources,
                    status=status_for(verdict, auto_accept=self._settings.auto_accept),
                    reason="" if verdict is LessonVerdict.ACCEPT else verdict.value,
                    created_at=now,
                )
            )
            if verdict is LessonVerdict.ACCEPT:
                run.known.append(draft.text)
                run.counts["proposed"] += 1
            else:
                run.counts["rejected"] += 1
        if decided:
            await self._memory_store.write(
                lambda transaction: transaction.insert_lessons(run.tenant, decided)
            )
        return complete

    async def _judge(
        self, text: str, sources: list[str], run: _Run
    ) -> LessonVerdict | None:
        """Return the writer's verdict, or None when the call failed."""
        prompt = writer_prompt(lesson=text, sources=sources, known=run.known)
        try:
            result = await run.writer.run(prompt)
        except (ModelAPIError, UnexpectedModelBehavior):
            run.failed += 1
            return None
        return result.output.verdict

    async def _advance(
        self, key: GraphKey, session_id: str, last: EpisodeRecord, tenant: str
    ) -> None:
        """Move a session's watermark to its newest finished episode."""
        mark = ReflectionWatermark(
            graph_uuid=key.graph_uuid,
            session_id=session_id,
            created_at=last.created_at,
            episode_uuid=last.uuid,
        )
        await self._memory_store.write(
            lambda transaction: transaction.set_reflection_watermark(tenant, mark)
        )

    async def _finish(
        self,
        claimed: ClaimedTask,
        status: TaskStatus,
        result: TaskResult,
        error: ErrorBody | None = None,
    ) -> None:
        """Mark the task with its final status, result and error."""
        await self._memory_store.write(
            lambda transaction: transaction.finish_task(
                claimed.task.uuid,
                claimed.owner,
                status,
                result=result,
                error=error,
            )
        )
