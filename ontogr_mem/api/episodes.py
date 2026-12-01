"""Episode namespace: read source records from the memory store."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal

from pydantic_ai.models import Model

from ontogr_mem.api.graphs import GraphKeyResolver
from ontogr_mem.api.validation import ListQueryValidator
from ontogr_mem.errors import ConfigurationError, InvalidRequestError, NotFoundError
from ontogr_mem.inference.ports import Embedder
from ontogr_mem.ingestion.delete_writes import DeletionWriteService
from ontogr_mem.ingestion.ontology_config import OntologyResolver
from ontogr_mem.ingestion.pipeline import EpisodeIngestionService
from ontogr_mem.ingestion.update_writes import GraphUpdateService
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import (
    METADATA_KEY_PATTERN,
    IdentifierValidator,
    Page,
)
from ontogr_mem.models.episodes import AddEpisodeResult, Episode, SourcedFact
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.models.records import ClaimRecord, EpisodeRecord
from ontogr_mem.models.search import SearchFilters, SearchFilterValidator
from ontogr_mem.models.tasks import Task
from ontogr_mem.search.validation import SearchRequestValidator


_EPISODE_ORDER = frozenset({"uuid", "created_at", "reference_time"})
EpisodeSource = Literal["text", "json", "message", "fact_triple"]


class EpisodeMetadataAssembler:
    """Collect metadata from supporting episodes for public records."""

    def __init__(self, transaction: MemoryStoreTransaction, graph_uuid: str) -> None:
        """Bind collection to one read transaction and graph."""
        self._transaction = transaction
        self._graph_uuid = graph_uuid

    def union(self, episode_uuids: list[str]) -> dict[str, Any]:
        """Union the metadata of supporting episodes into list-valued entries."""
        metadata: dict[str, list[Any]] = {}
        for episode_uuid in episode_uuids:
            episode = self._transaction.get_episode(self._graph_uuid, episode_uuid)
            if episode is None:
                continue
            for key, value in episode.metadata.items():
                values = metadata.setdefault(key, [])
                for item in value if isinstance(value, list) else [value]:
                    if item not in values:
                        values.append(item)
        return dict(metadata)

    def supporting(
        self, claims: Sequence[ClaimRecord]
    ) -> tuple[list[str], dict[str, Any]]:
        """Return distinct supporting episode UUIDs and their unioned metadata."""
        episode_uuids = list(dict.fromkeys(claim.episode_uuid for claim in claims))
        return episode_uuids, self.union(episode_uuids)


class EpisodeMetadataValidator:
    """Merge metadata updates without changing an episode's source fields."""

    MAX_KEYS = 10

    def merge(
        self, existing: dict[str, Any], supplied: dict[str, Any]
    ) -> dict[str, Any]:
        """Apply additions and removals, then enforce the key limit."""
        merged = dict(existing)
        additions: dict[str, Any] = {}
        for key, value in supplied.items():
            if value is None:
                merged.pop(key, None)
                continue
            self._check(key, value)
            additions[key] = value
        merged.update(additions)
        if len(merged) > self.MAX_KEYS:
            raise InvalidRequestError(
                "Episode metadata holds at most ten keys.", "metadata"
            )
        return merged

    @staticmethod
    def _check(key: str, value: Any) -> None:
        """Reject a metadata key or value outside the supported shape."""
        if not METADATA_KEY_PATTERN.fullmatch(key):
            raise InvalidRequestError("Invalid metadata key.", "metadata")
        scalars = (str, int, float, bool)
        if isinstance(value, list):
            if not value or not all(isinstance(item, scalars) for item in value):
                raise InvalidRequestError(
                    "Metadata arrays must be non-empty and scalar.", "metadata"
                )
        elif not isinstance(value, scalars):
            raise InvalidRequestError(
                "Metadata values must be scalar or scalar arrays.", "metadata"
            )


class Episodes:
    """Read source episodes from one tenant's memory store."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        keys: GraphKeyResolver,
        queries: ListQueryValidator,
        llm: Model | None = None,
        embedder: Embedder | None = None,
        updates: GraphUpdateService | None = None,
        deletions: DeletionWriteService | None = None,
    ) -> None:
        """Bind the namespace to a memory store, its collaborators and ingest models."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = keys
        self._queries = queries
        self._llm = llm
        self._embedder = embedder
        self._updates = updates
        self._deletions = deletions
        self._metadata_validator = EpisodeMetadataValidator()

    async def add(
        self,
        graph_uuid: str,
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
        """Store an episode and its pending extraction task.

        Without ``facts`` the language model extracts the memory. With ``facts``,
        the host's facts are checked against the text and no model is called.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            data: Source content, at most 10000 characters.
            type: Source kind, one of text, json or message.
            speaker: Speaker of a message source.
            reference_time: Time the content refers to, with a time zone.
            document_id: Caller identifier of the source document.
            source_description: Description of the source.
            metadata: Caller metadata with at most ten scalar keys.
            source_id: Caller supplied source identity.
            source_class: Caller supplied authority class.
            strict_ontology: Drop entities and edges outside the effective types.
            facts: Facts the host found in ``data``. Each quote and name must
                occur in ``data``; a failing fact rejects the whole request.
            idempotency_key: Tenant-scoped key that collapses repeated requests.

        Returns:
            The stored episode and the task that will extract it.

        Raises:
            ConfigurationError: The embedder is absent, or the language model is
                absent for an episode without facts.
            InvalidIdentifierError: The graph identifier is malformed.
            InvalidRequestError: A submission argument fails validation.
            NotFoundError: The graph does not exist in the tenant.
        """
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        service = EpisodeIngestionService(
            self._memory_store, llm=self._llm, embedder=self._embedder
        )
        return await service.submit(
            key,
            data=data,
            type=type,
            speaker=speaker,
            reference_time=reference_time,
            document_id=document_id,
            source_description=source_description,
            metadata=metadata,
            source_id=source_id,
            source_class=source_class,
            strict_ontology=strict_ontology,
            facts=facts,
            idempotency_key=idempotency_key,
        )

    async def update(
        self,
        graph_uuid: str,
        episode_uuid: str,
        *,
        metadata: dict[str, Any],
    ) -> Episode:
        """Merge metadata keys into an episode and return the updated record.

        A null value removes a key; an omitted key keeps its stored value. The
        content, source and reference time are never changed.
        """
        if self._updates is None:
            raise ConfigurationError("Episode updates are not configured.")
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        episode_id = IdentifierValidator.parse_uuid(episode_uuid, "episode_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        record = await self._updates.update_episode(
            key,
            episode_id,
            metadata=metadata,
            merge=self._metadata_validator.merge,
        )
        return await self.get(graph_uuid, record.uuid)

    async def delete(
        self,
        graph_uuid: str,
        episode_uuid: str,
        *,
        idempotency_key: str | None = None,
    ) -> Task:
        """Queue removal of an episode, its claims and unsupported records."""
        if self._deletions is None:
            raise ConfigurationError("Episode deletes are not configured.")
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        episode_id = IdentifierValidator.parse_uuid(episode_uuid, "episode_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        return await self._deletions.delete_episode(
            key.graph_uuid, episode_id, idempotency_key=idempotency_key
        )

    async def get(self, graph_uuid: str, episode_uuid: str) -> Episode:
        """Return one episode by its identifier.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            episode_uuid: UUID of the episode to read.

        Returns:
            The stored episode, whether or not extraction has finished.

        Raises:
            InvalidIdentifierError: An identifier is malformed.
            NotFoundError: The graph or episode does not exist in the tenant.
        """
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        episode_id = IdentifierValidator.parse_uuid(episode_uuid, "episode_uuid")

        def work(transaction: MemoryStoreTransaction) -> EpisodeRecord | None:
            key = self._keys.resolve(transaction, identifier)
            return transaction.get_episode(key.graph_uuid, episode_id)

        episode = await self._memory_store.read(work)
        if episode is None:
            raise NotFoundError(f"Episode {episode_id} does not exist")
        return Episode.from_record(episode)

    async def list_stale(
        self,
        graph_uuid: str,
        *,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[Episode]:
        """Return one page of episodes extracted under an ontology that has changed.

        An episode is stale when the ontology version recorded by its extraction
        differs from the version now in force for the graph. This covers changes
        to the tenant default that the graph inherits and switches between the
        graph override and the default. Episodes without an extraction are never
        stale.

        To refresh a stale episode, add its content again with
        ``graph.episode.add`` so it is extracted under the current ontology, then
        delete the old episode with ``graph.episode.delete``.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            page_size: Maximum number of episodes in the page.
            cursor: Opaque cursor from an earlier page.

        Returns:
            A page of stale episodes, newest first, with a cursor when more remain.

        Raises:
            InvalidIdentifierError: The graph identifier is malformed.
            InvalidRequestError: A list argument is invalid.
            NotFoundError: The graph does not exist in the tenant.
        """
        self._queries.validate_list(
            order_by="created_at",
            order="desc",
            page_size=page_size,
            allowed_orders=_EPISODE_ORDER,
            entity_name="episodes",
        )
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")

        def work(transaction: MemoryStoreTransaction) -> Page[Episode]:
            key = self._keys.resolve(transaction, identifier)
            version = OntologyResolver().resolve(transaction, key).version
            page = transaction.list_stale_episodes(
                key.graph_uuid,
                ontology_version=version,
                page_size=page_size,
                cursor=cursor,
            )
            return Page[Episode](
                items=[Episode.from_record(episode) for episode in page.items],
                next_cursor=page.next_cursor,
                total_size=page.total_size,
            )

        return await self._memory_store.read(work)

    async def list(
        self,
        graph_uuid: str,
        *,
        document_id: str | None = None,
        order_by: str = "created_at",
        order: Literal["asc", "desc"] = "desc",
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[Episode]:
        """Return one page of episodes, optionally limited to one document.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            document_id: Caller identifier of the source document.
            order_by: Sort field, one of created_at, reference_time or uuid.
            order: Sort direction.
            filters: Zep filters from the episode search scope.
            page_size: Maximum number of episodes in the page.
            cursor: Opaque cursor from an earlier page.

        Returns:
            A page of episodes with a cursor when more episodes remain.

        Raises:
            InvalidIdentifierError: The graph identifier is malformed.
            InvalidRequestError: A list argument is invalid.
            NotFoundError: The graph does not exist in the tenant.
        """
        self._queries.validate_list(
            order_by=order_by,
            order=order,
            page_size=page_size,
            allowed_orders=_EPISODE_ORDER,
            entity_name="episodes",
        )
        validated = SearchFilterValidator.normalize(filters)
        SearchFilterValidator.check_scope(
            validated, SearchRequestValidator.scope("episodes")
        )
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")

        def work(transaction: MemoryStoreTransaction) -> Page[Episode]:
            key = self._keys.resolve(transaction, identifier)
            page = transaction.list_episodes(
                key.graph_uuid,
                document_id=document_id,
                order_by=order_by,
                order=order,
                filters=validated,
                page_size=page_size,
                cursor=cursor,
            )
            return Page[Episode](
                items=[Episode.from_record(episode) for episode in page.items],
                next_cursor=page.next_cursor,
                total_size=page.total_size,
            )

        return await self._memory_store.read(work)
