"""Episode namespace: read source records from the memory store."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from ontogr_mem.api.graphs import GraphKeyResolver
from ontogr_mem.api.validation import ListQueryValidator
from ontogr_mem.errors import NotFoundError
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import IdentifierValidator, Page
from ontogr_mem.models.episodes import Episode
from ontogr_mem.models.records import ClaimRecord, EpisodeRecord
from ontogr_mem.models.search import SearchFilters, SearchFilterValidator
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


class Episodes:
    """Read source episodes from one tenant's memory store."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        keys: GraphKeyResolver,
        queries: ListQueryValidator,
    ) -> None:
        """Bind the namespace to a memory store, one tenant, and its collaborators."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = keys
        self._queries = queries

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
