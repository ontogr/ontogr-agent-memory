"""Graph namespace: create, read, list and update graphs."""

from __future__ import annotations

import builtins
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal, Protocol
from uuid import uuid4

from pydantic import ValidationError

from ontogr_mem.context.instructions import InstructionsService
from ontogr_mem.errors import ConfigurationError, InvalidRequestError, NotFoundError
from ontogr_mem.inference.ports import Embedder
from ontogr_mem.ingestion.delete_writes import DeletionWriteService
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.claims import Claim, Modality
from ontogr_mem.models.common import (
    GraphKey,
    IdentifierValidator,
    Page,
    SearchPage,
)
from ontogr_mem.models.consolidation import ConsolidationReport
from ontogr_mem.models.context import (
    ContextRequest,
    GraphContext,
    Instruction,
    InstructionSet,
)
from ontogr_mem.models.edges import Edge
from ontogr_mem.models.episodes import Episode
from ontogr_mem.models.graphs import (
    Graph,
    GraphCreate,
    GraphList,
    GraphLookup,
    GraphOrderBy,
    GraphUpdate,
)
from ontogr_mem.models.nodes import Node
from ontogr_mem.models.ontology import EdgeType, EntityType, Ontology
from ontogr_mem.models.search import SearchFilters, Subgraph
from ontogr_mem.models.tasks import Task
from ontogr_mem.ontology import OntologyService
from ontogr_mem.projection.ports import Projection


if TYPE_CHECKING:
    from ontogr_mem.api.claims import Claims
    from ontogr_mem.api.documents import Documents
    from ontogr_mem.api.edges import Edges
    from ontogr_mem.api.episodes import Episodes
    from ontogr_mem.api.feedback import Feedback
    from ontogr_mem.api.lessons import Lessons
    from ontogr_mem.api.nodes import Nodes
    from ontogr_mem.api.review import Reviews
    from ontogr_mem.api.search import Search
    from ontogr_mem.governance.consolidation import ConsolidationService
    from ontogr_mem.governance.reflection import ReflectionService


class ContextBuilderPort(Protocol):
    """Assemble a context block for one resolved graph."""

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
        """Return a block within the character budget."""


class GraphKeyResolver:
    """Resolve graph and user UUIDs to the graph that holds their records."""

    def __init__(self, tenant: str) -> None:
        """Bind resolution to one tenant."""
        self._tenant = tenant

    def resolve(self, transaction: MemoryStoreTransaction, uuid: str) -> GraphKey:
        """Resolve a graph UUID or a user UUID to the graph that holds its data.

        Args:
            transaction: Read transaction used for both lookups.
            uuid: UUID of a graph or of a user.

        Returns:
            The key of the graph to read.

        Raises:
            NotFoundError: The UUID names neither a graph nor a user in the tenant.
        """
        graph = transaction.get_graph(self._tenant, uuid)
        if graph is not None:
            return GraphKey(self._tenant, graph.uuid)
        user = transaction.get_user(self._tenant, uuid)
        if user is None:
            raise NotFoundError(f"Graph {uuid} does not exist")
        return GraphKey(self._tenant, user.graph_uuid)


class Graphs:
    """Operations on graphs in one tenant.

    Graph reads accept either a graph UUID or the UUID of the user who owns the
    graph. All methods are async and scoped to the tenant given at construction.
    """

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        keys: GraphKeyResolver,
        node: Nodes,
        edge: Edges,
        episode: Episodes,
        claim: Claims,
        document: "Documents",
        review: "Reviews",
        feedback: "Feedback",
        consolidation: "ConsolidationService",
        reflection: "ReflectionService",
        lesson: "Lessons",
        instructions: InstructionsService,
        ontology: OntologyService,
        search: Search,
        context: ContextBuilderPort,
        projection: Projection | None = None,
        embedder: Embedder | None = None,
        deletions: DeletionWriteService | None = None,
    ) -> None:
        """Bind the namespace to the memory store, one tenant, and its collaborators."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = keys
        self._context = context
        self.node = node
        self.edge = edge
        self.episode = episode
        self.claim = claim
        self.document = document
        self.review = review
        self.feedback = feedback
        self._consolidation = consolidation
        self._reflection = reflection
        self.lesson = lesson
        self._instructions = instructions
        self._ontology = ontology
        self.search = search
        self._projection = projection
        self._embedder = embedder
        self._deletions = deletions

    async def create(
        self,
        *,
        graph_id: str | None = None,
        name: str | None = None,
        description: str | None = None,
        time_zone: str | None = None,
    ) -> Graph:
        """Create a standalone graph with optional metadata.

        Args:
            graph_id: External identifier, unique per tenant.
            name: Display name of the graph.
            description: Routing text describing the graph.
            time_zone: IANA time zone name.

        Returns:
            The stored graph with its generated UUID.

        Raises:
            InvalidRequestError: A field fails validation.
            AlreadyExistsError: The graph_id is already used in this tenant.
        """
        try:
            request = GraphCreate(
                graph_id=graph_id,
                name=name,
                description=description,
                time_zone=time_zone,
            )
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error

        now = datetime.now(UTC)
        graph = Graph(
            uuid=str(uuid4()),
            graph_id=request.graph_id,
            type="standard",
            name=request.name,
            description=request.description,
            time_zone=request.time_zone,
            user_uuid=None,
            created_at=now,
            updated_at=now,
        )

        def work(transaction: MemoryStoreTransaction) -> Graph:
            return transaction.insert_graph(self._tenant, graph)

        return await self._memory_store.write(work)

    async def get(self, graph_uuid: str) -> Graph:
        """Return one graph by graph UUID or by the UUID of its user.

        Args:
            graph_uuid: UUID of a graph or of a user.

        Returns:
            The stored graph.

        Raises:
            InvalidIdentifierError: The UUID is malformed.
            NotFoundError: No matching graph exists in the tenant.
        """
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")

        def work(transaction: MemoryStoreTransaction) -> Graph | None:
            key = self._keys.resolve(transaction, identifier)
            return transaction.get_graph(self._tenant, key.graph_uuid)

        graph = await self._memory_store.read(work)
        if graph is None:
            raise NotFoundError(f"Graph {identifier} does not exist")
        return graph

    async def lookup(self, *, graph_id: str) -> Graph:
        """Return one standalone graph by its external identifier.

        Args:
            graph_id: External identifier assigned at creation.

        Returns:
            The stored graph.

        Raises:
            InvalidRequestError: The identifier is empty or too long.
            NotFoundError: No graph with this identifier exists in the tenant.
        """
        try:
            request = GraphLookup(graph_id=graph_id)
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error

        def work(transaction: MemoryStoreTransaction) -> Graph | None:
            return transaction.find_graph_by_graph_id(self._tenant, request.graph_id)

        graph = await self._memory_store.read(work)
        if graph is None:
            raise NotFoundError(f"Graph id {request.graph_id} does not exist")
        return graph

    async def update(
        self,
        graph_uuid: str,
        *,
        name: str | None = None,
        description: str | None = None,
        time_zone: str | None = None,
    ) -> Graph:
        """Change only the fields that are passed as non-None values.

        Args:
            graph_uuid: UUID of a graph or of a user.
            name: Replacement display name.
            description: Replacement routing text.
            time_zone: Replacement IANA time zone name.

        Returns:
            The stored graph after the update.

        Raises:
            InvalidIdentifierError: The UUID is malformed.
            InvalidRequestError: A supplied field fails validation.
            NotFoundError: No matching graph exists in the tenant.
        """
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        try:
            request = GraphUpdate(
                name=name, description=description, time_zone=time_zone
            )
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error

        changes = {
            key: value
            for key, value in request.model_dump(exclude_unset=True).items()
            if value is not None
        }
        changes["updated_at"] = datetime.now(UTC)

        def write(transaction: MemoryStoreTransaction) -> Graph:
            key = self._keys.resolve(transaction, identifier)
            existing = transaction.get_graph(self._tenant, key.graph_uuid)
            if existing is None:
                raise NotFoundError(f"Graph {identifier} does not exist")
            return transaction.update_graph(
                self._tenant, existing.model_copy(update=changes)
            )

        return await self._memory_store.write(write)

    async def delete(
        self, graph_uuid: str, *, idempotency_key: str | None = None
    ) -> Task:
        """Queue permanent removal of a standard graph and its projection.

        A user graph is rejected. Calling this method marks the graph deleting
        and fails its unfinished tasks before the removal task runs.

        Raises:
            ConfigurationError: Deletion is not configured.
            InvalidIdentifierError: The graph UUID is malformed.
            InvalidRequestError: The graph is a user graph.
            NotFoundError: No matching graph exists in the tenant.
        """
        if self._deletions is None:
            raise ConfigurationError("Graph deletes are not configured.")
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        return await self._deletions.delete_graph(
            identifier,
            idempotency_key=idempotency_key,
        )

    async def consolidate(self, graph_uuid: str, *, dry_run: bool = True) -> Task:
        """Queue a consolidation run that scores items and archives cold facts.

        The run applies stored feedback, computes importance scores, archives
        current facts whose score is below the configured threshold, and records
        the counts in the task result. A dry run computes the same counts and
        changes nothing. Archived facts leave the projection and the default edge
        reads, and ``graph.edge.get`` and ``graph.edge.list`` accept
        ``include_archived=True`` to read them.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            dry_run: Compute the run without writing scores or archive rows.

        Returns:
            The queued task.

        Raises:
            InvalidIdentifierError: The graph identifier is malformed.
            NotFoundError: The graph does not exist in the tenant.
        """
        return await self._consolidation.consolidate(graph_uuid, dry_run=dry_run)

    async def reflect(self, graph_uuid: str) -> Task:
        """Queue a reflection run that distils session episodes into lessons.

        Episodes are grouped by their ``session_id`` metadata key, and episodes
        without that key are skipped. Each new lesson is stored as pending, as
        accepted when auto accept is configured, or as rejected. Resolve pending
        lessons with ``graph.lesson.resolve``. Accepted lessons are never added as
        claims or facts.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.

        Returns:
            The queued task. Its result holds the counts of the run. Without a
            language model the task ends as partial with the error code
            ``no_model``.

        Raises:
            InvalidIdentifierError: The graph identifier is malformed.
            NotFoundError: The graph does not exist in the tenant.
        """
        return await self._reflection.reflect(graph_uuid)

    async def consolidation_report(self, graph_uuid: str) -> ConsolidationReport:
        """Return the importance scores and archived facts stored for a graph.

        Raises:
            InvalidIdentifierError: The graph identifier is malformed.
            NotFoundError: The graph does not exist in the tenant.
        """
        return await self._consolidation.report(graph_uuid)

    async def list(
        self,
        *,
        search: str | None = None,
        order_by: GraphOrderBy = "created_at",
        order: Literal["asc", "desc"] = "desc",
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[Graph]:
        """Return one page of graphs, including user graphs.

        Args:
            search: Case-insensitive substring over graph ID and name.
            order_by: Sort field, one of created_at, graph_id or name.
            order: Sort direction, asc or desc.
            page_size: Maximum number of graphs to return.
            cursor: Opaque cursor from an earlier page.

        Returns:
            A page of graphs with a total count and a next cursor when applicable.

        Raises:
            InvalidRequestError: A list argument fails validation.
        """
        try:
            request = GraphList(
                search=search,
                order_by=order_by,
                order=order,
                page_size=page_size,
                cursor=cursor,
            )
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error

        def work(transaction: MemoryStoreTransaction) -> Page[Graph]:
            return transaction.list_graphs(
                self._tenant,
                search=request.search,
                order_by=request.order_by,
                order=request.order,
                page_size=request.page_size,
                cursor=request.cursor,
            )

        return await self._memory_store.read(work)

    async def get_instructions(self, graph_uuid: str) -> InstructionSet:
        """Return the graph's effective extraction instructions."""
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        return await self._memory_store.read(
            lambda transaction: self._instructions.read(
                transaction,
                self._keys.resolve(transaction, identifier),
                "extraction",
            )
        )

    async def set_instructions(
        self, graph_uuid: str, *, instructions: Sequence[Instruction]
    ) -> InstructionSet:
        """Replace the graph's extraction instructions or inherit the tenant default."""
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        value = self._instructions.validate("extraction", list(instructions))
        return await self._memory_store.write(
            lambda transaction: self._instructions.write(
                transaction,
                self._keys.resolve(transaction, identifier),
                "extraction",
                value,
            )
        )

    async def get_ontology(self, graph_uuid: str) -> Ontology:
        """Return the closest ontology that applies to this graph."""
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        return await self._memory_store.read(
            lambda transaction: self._ontology.read(
                transaction, self._keys.resolve(transaction, identifier)
            )
        )

    async def set_ontology(
        self,
        graph_uuid: str,
        *,
        entity_types: builtins.list[EntityType],
        edge_types: builtins.list[EdgeType],
    ) -> Ontology:
        """Replace the graph's ontology and rederive slots whose cardinality changed."""
        value = self._ontology.validate(
            entity_types=entity_types, edge_types=edge_types
        )
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        if self._projection is not None and self._embedder is not None:
            await self._projection.ensure_graph(key, self._embedder.dimensions)
        return await self._ontology.replace(key, value)

    async def get_context(
        self,
        graph_uuid: str,
        *,
        query: str,
        max_characters: int = 2500,
        template_uuid: str | None = None,
        include_results: bool = False,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
    ) -> GraphContext:
        """Return one context block for a query, with optional source records.

        Args:
            graph_uuid: UUID of a graph or of its user.
            query: Text used to rank the records behind the block.
            max_characters: Character budget, from 1 to 50000.
            template_uuid: Saved layout to render instead of the default block.
            include_results: Return the selected edges, nodes and episodes.
            as_of: World time used to select valid facts.
            known_at: Time whose stored fact states should be returned.

        Returns:
            The rendered block, its truncation flag and the requested records.

        Raises:
            InvalidRequestError: Query, budget or time filter is invalid.
            InvalidIdentifierError: A UUID is malformed.
            NotFoundError: The graph or the template does not exist.
        """
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        try:
            request = ContextRequest(
                query=query,
                max_characters=max_characters,
                template_uuid=template_uuid,
                include_results=include_results,
                as_of=as_of,
                known_at=known_at,
            )
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error
        template_identifier = (
            None
            if request.template_uuid is None
            else IdentifierValidator.parse_uuid(request.template_uuid, "template_uuid")
        )

        def read_template(transaction: MemoryStoreTransaction) -> str | None:
            if template_identifier is None:
                return None
            item = transaction.get_template(self._tenant, template_identifier)
            if item is None:
                raise NotFoundError(
                    f"Context template {template_identifier} does not exist"
                )
            return item.template

        template = await self._memory_store.read(read_template)
        key = await self._memory_store.read(
            lambda transaction: self._keys.resolve(transaction, identifier)
        )
        return await self._context.build(
            key,
            query=request.query,
            max_characters=request.max_characters,
            template=template,
            include_results=request.include_results,
            as_of=request.as_of,
            known_at=request.known_at,
        )

    async def search_edges(
        self,
        graph_uuid: str | Sequence[str],
        *,
        query: str,
        reranker: str = "rrf",
        mmr_lambda: float | None = None,
        center_node_uuid: str | None = None,
        filters: SearchFilters | None = None,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> SearchPage[Edge]:
        """Search facts with one reranker and optional time filters.

        Pass a list of up to ten graph UUIDs to search them together. Results are
        fused across the graphs, each keeps its ``graph_uuid``, and a cursor is
        rejected.
        """
        return await self.search.search_edges(
            graph_uuid,
            query=query,
            reranker=reranker,
            mmr_lambda=mmr_lambda,
            center_node_uuid=center_node_uuid,
            filters=filters,
            as_of=as_of,
            known_at=known_at,
            page_size=page_size,
            cursor=cursor,
        )

    async def search_nodes(
        self,
        graph_uuid: str | Sequence[str],
        *,
        query: str,
        reranker: str = "rrf",
        mmr_lambda: float | None = None,
        center_node_uuid: str | None = None,
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> SearchPage[Node]:
        """Search entities with one reranker, in one or several graphs."""
        return await self.search.search_nodes(
            graph_uuid,
            query=query,
            reranker=reranker,
            mmr_lambda=mmr_lambda,
            center_node_uuid=center_node_uuid,
            filters=filters,
            page_size=page_size,
            cursor=cursor,
        )

    async def search_episodes(
        self,
        graph_uuid: str | Sequence[str],
        *,
        query: str,
        reranker: str = "rrf",
        mmr_lambda: float | None = None,
        filters: SearchFilters | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> SearchPage[Episode]:
        """Search source episodes with one reranker, in one or several graphs."""
        return await self.search.search_episodes(
            graph_uuid,
            query=query,
            reranker=reranker,
            mmr_lambda=mmr_lambda,
            filters=filters,
            page_size=page_size,
            cursor=cursor,
        )

    async def search_claims(
        self,
        graph_uuid: str,
        *,
        query: str,
        modalities: Sequence[Modality | str] | None = None,
        limit: int = 50,
    ) -> Page[Claim]:
        """Search claims, optionally limited to a set of modalities."""
        return await self.search.search_claims(
            graph_uuid, query=query, modalities=modalities, limit=limit
        )

    async def get_subgraph(
        self,
        graph_uuid: str,
        *,
        seed_node_uuids: Sequence[str],
        depth: int = 1,
        direction: Literal["out", "in", "both"] = "both",
        max_nodes: int = 100,
        max_edges: int = 200,
    ) -> Subgraph:
        """Read a bounded neighborhood around the seed entities."""
        return await self.search.get_subgraph(
            graph_uuid,
            seed_node_uuids=seed_node_uuids,
            depth=depth,
            direction=direction,
            max_nodes=max_nodes,
            max_edges=max_edges,
        )
