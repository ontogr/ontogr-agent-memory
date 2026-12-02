"""Tenant-scoped operations for context templates."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ontogr_mem.api.graphs import GraphKeyResolver
from ontogr_mem.api.search import Search
from ontogr_mem.context.assembly import ContextAssembler
from ontogr_mem.context.templates import ContextTemplateParser, TextSegment
from ontogr_mem.errors import InvalidRequestError, NotFoundError
from ontogr_mem.inference.ports import CrossEncoder
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import GraphKey, IdentifierValidator, Page
from ontogr_mem.models.context import ContextTemplate, GraphContext
from ontogr_mem.models.edges import Edge
from ontogr_mem.models.episodes import Episode
from ontogr_mem.models.nodes import Node
from ontogr_mem.models.search import SearchFilters


class _TemplateCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    template: str


class _TemplateUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=100)
    template: str | None = None


class _TemplateList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=100)
    page_size: int = Field(default=50, ge=1, le=200)
    cursor: str | None = None


class Context:
    """Create and manage parsed context templates within one tenant."""

    def __init__(self, memory_store: MemoryStore, tenant: str) -> None:
        """Bind template operations to one tenant."""
        self._memory_store = memory_store
        self._tenant = tenant

    async def create_template(self, *, name: str, template: str) -> ContextTemplate:
        """Validate and store a context template."""
        try:
            request = _TemplateCreate(name=name, template=template)
            ContextTemplateParser().parse_template(request.template)
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error
        item = ContextTemplate(
            uuid=str(uuid4()),
            name=request.name,
            template=request.template,
            created_at=datetime.now(UTC),
        )

        def work(transaction: MemoryStoreTransaction) -> ContextTemplate:
            return transaction.insert_template(self._tenant, item)

        return await self._memory_store.write(work)

    async def get_template(self, template_uuid: str) -> ContextTemplate:
        """Return a template by UUID."""
        identifier = IdentifierValidator.parse_uuid(template_uuid, "template_uuid")

        def work(transaction: MemoryStoreTransaction) -> ContextTemplate | None:
            return transaction.get_template(self._tenant, identifier)

        item = await self._memory_store.read(work)
        if item is None:
            raise NotFoundError(f"Context template {identifier} does not exist")
        return item

    async def list_templates(
        self,
        *,
        name: str | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[ContextTemplate]:
        """Return a page of templates, optionally filtered by name."""
        try:
            request = _TemplateList(name=name, page_size=page_size, cursor=cursor)
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error

        def work(transaction: MemoryStoreTransaction) -> Page[ContextTemplate]:
            return transaction.list_templates(
                self._tenant,
                name=request.name,
                page_size=request.page_size,
                cursor=request.cursor,
            )

        return await self._memory_store.read(work)

    async def update_template(
        self,
        template_uuid: str,
        *,
        name: str | None = None,
        template: str | None = None,
    ) -> ContextTemplate:
        """Update supplied fields on a stored template."""
        identifier = IdentifierValidator.parse_uuid(template_uuid, "template_uuid")
        try:
            changes = _TemplateUpdate(name=name, template=template)
            if changes.template is not None:
                ContextTemplateParser().parse_template(changes.template)
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error

        def work(transaction: MemoryStoreTransaction) -> ContextTemplate:
            existing = transaction.get_template(self._tenant, identifier)
            if existing is None:
                raise NotFoundError(f"Context template {identifier} does not exist")
            updated = existing.model_copy(
                update={
                    key: value
                    for key, value in changes.model_dump(exclude_unset=True).items()
                    if value is not None
                }
            )
            return transaction.update_template(self._tenant, updated)

        return await self._memory_store.write(work)

    async def delete_template(self, template_uuid: str) -> None:
        """Delete a stored template."""
        identifier = IdentifierValidator.parse_uuid(template_uuid, "template_uuid")

        def work(transaction: MemoryStoreTransaction) -> bool:
            return transaction.delete_template(self._tenant, identifier)

        if not await self._memory_store.write(work):
            raise NotFoundError(f"Context template {identifier} does not exist")


class ContextBuilder:
    """Search the projection and assemble one context block for a graph."""

    PAGE_SIZE = 50

    def __init__(
        self,
        memory_store: MemoryStore,
        keys: GraphKeyResolver,
        search: Search,
        cross_encoder: CrossEncoder | None,
    ) -> None:
        """Bind context building to its memory store, search port and ranker."""
        self._memory_store = memory_store
        self._keys = keys
        self._search = search
        self._assembler = ContextAssembler()
        self._cross_encoder = cross_encoder
        self._parser = ContextTemplateParser()

    async def build(
        self,
        key: GraphKey,
        *,
        query: str,
        max_characters: int,
        template: str | None,
        include_results: bool,
        as_of: datetime | None,
        known_at: datetime | None,
    ) -> GraphContext:
        """Return a ranked block or a rendered template within the budget."""
        edges: dict[str, Edge] = {}
        nodes: dict[str, Node] = {}
        episodes: dict[str, Episode] = {}
        degraded: set[str] = set()
        summary = ""
        if template is None:
            for edge in await self._edges(
                key,
                query,
                self.PAGE_SIZE,
                None,
                as_of=as_of,
                known_at=known_at,
                degraded=degraded,
            ):
                edges[edge.uuid] = edge
            for node in await self._nodes(
                key, query, self.PAGE_SIZE, None, degraded=degraded
            ):
                nodes[node.uuid] = node
        else:
            summary_needed = False
            for segment in self._parser.parse_template(template):
                if isinstance(segment, TextSegment):
                    continue
                summary_needed |= segment.name == "user_summary"
                limit = segment.limit or 5
                if segment.name == "edges":
                    found = await self._edges(
                        key,
                        query,
                        limit,
                        segment.types,
                        as_of=as_of,
                        known_at=known_at,
                        degraded=degraded,
                    )
                    edges.update({item.uuid: item for item in found})
                elif segment.name == "entities":
                    found_nodes = await self._nodes(
                        key, query, limit, segment.types, degraded=degraded
                    )
                    nodes.update({item.uuid: item for item in found_nodes})
                elif segment.name == "episodes":
                    found_episodes = await self._episodes(
                        key, query, limit, degraded=degraded
                    )
                    episodes.update({item.uuid: item for item in found_episodes})
            if summary_needed:
                summary = await self._user_summary(key)

        context = await self._assembler.assemble_context(
            query=query,
            max_characters=max_characters,
            edges=list(edges.values()),
            nodes=list(nodes.values()),
            episodes=list(episodes.values()),
            user_summary=summary,
            template=template,
            cross_encoder=self._cross_encoder,
            include_results=include_results,
        )
        return context.model_copy(update={"degraded": sorted(degraded)})

    async def _edges(
        self,
        key: GraphKey,
        query: str,
        limit: int,
        types: tuple[str, ...] | None,
        *,
        as_of: datetime | None,
        known_at: datetime | None,
        degraded: set[str],
    ) -> list[Edge]:
        """Page edge search up to the requested variable limit."""
        items: list[Edge] = []
        cursor: str | None = None
        filters: SearchFilters | None = None
        if types:
            filters = SearchFilters(edge_types=list(types))
        while len(items) < limit:
            page = await self._search.search_edges(
                key.graph_uuid,
                query=query,
                filters=filters,
                as_of=as_of,
                known_at=known_at,
                page_size=self.PAGE_SIZE,
                cursor=cursor,
            )
            items.extend(page.items)
            degraded.update(page.degraded)
            if page.next_cursor is None:
                break
            cursor = page.next_cursor
        return items[:limit]

    async def _nodes(
        self,
        key: GraphKey,
        query: str,
        limit: int,
        types: tuple[str, ...] | None,
        *,
        degraded: set[str],
    ) -> list[Node]:
        """Page node search up to the requested variable limit."""
        items: list[Node] = []
        cursor: str | None = None
        filters: SearchFilters | None = None
        if types:
            filters = SearchFilters(node_labels=list(types))
        while len(items) < limit:
            page = await self._search.search_nodes(
                key.graph_uuid,
                query=query,
                filters=filters,
                page_size=self.PAGE_SIZE,
                cursor=cursor,
            )
            items.extend(page.items)
            degraded.update(page.degraded)
            if page.next_cursor is None:
                break
            cursor = page.next_cursor
        return items[:limit]

    async def _episodes(
        self, key: GraphKey, query: str, limit: int, *, degraded: set[str]
    ) -> list[Episode]:
        """Page episode search up to the requested variable limit."""
        items: list[Episode] = []
        cursor: str | None = None
        while len(items) < limit:
            page = await self._search.search_episodes(
                key.graph_uuid,
                query=query,
                page_size=self.PAGE_SIZE,
                cursor=cursor,
            )
            items.extend(page.items)
            degraded.update(page.degraded)
            if page.next_cursor is None:
                break
            cursor = page.next_cursor
        return items[:limit]

    async def _user_summary(self, key: GraphKey) -> str:
        """Read the summary stored on the graph's user entity."""

        def work(transaction: MemoryStoreTransaction) -> str:
            entity = transaction.find_user_entity(key.graph_uuid)
            return entity.summary if entity is not None and entity.summary else ""

        return await self._memory_store.read(work)
