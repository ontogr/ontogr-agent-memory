"""User namespace: create, read, list and update users."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import ValidationError

from ontogr_mem.api.episodes import EpisodeMetadataAssembler
from ontogr_mem.context.instructions import InstructionsService
from ontogr_mem.errors import ConfigurationError, InvalidRequestError, NotFoundError
from ontogr_mem.inference.embedders import EmbeddingCache
from ontogr_mem.inference.ports import Embedder
from ontogr_mem.ingestion.delete_writes import DeletionWriteService
from ontogr_mem.ingestion.lease import GraphWriterLease
from ontogr_mem.ingestion.user_node import UserNode
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models._validation import MetadataValue
from ontogr_mem.models.common import GraphKey, IdentifierValidator, Page
from ontogr_mem.models.context import Instruction, InstructionSet
from ontogr_mem.models.graphs import Graph
from ontogr_mem.models.nodes import Node
from ontogr_mem.models.tasks import Task
from ontogr_mem.models.users import (
    EmailLookup,
    SortOrder,
    User,
    UserCreate,
    UserList,
    UserLookup,
    UserOrderBy,
    UserUpdate,
)
from ontogr_mem.projection.ports import Projection
from ontogr_mem.projection.projector import OutboxProjector
from ontogr_mem.projection.records import OutboxBatch


class Users:
    """Operations on users in one tenant.

    The namespace validates request values before it opens a memory store transaction.
    All methods are async and every read is scoped to the tenant given at construction.
    """

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        instructions: InstructionsService,
        projection: Projection | None = None,
        embedder: Embedder | None = None,
        deletions: DeletionWriteService | None = None,
    ) -> None:
        """Bind the namespace to a memory store, collaborators and graph adapters."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._instructions = instructions
        self._projection = projection
        self._embedder = embedder
        self._deletions = deletions

    async def create(
        self,
        *,
        user_id: str | None = None,
        email: str | None = None,
        first_name: str | None = None,
        last_name: str | None = None,
        metadata: dict[str, MetadataValue] | None = None,
        time_zone: str | None = None,
        disable_default_ontology: bool = False,
    ) -> User:
        """Create a user and the user graph that stores its memory.

        Args:
            user_id: External identifier, unique per tenant.
            email: Email address of the person.
            first_name: Given name of the person.
            last_name: Family name of the person.
            metadata: Caller-defined scalar values.
            time_zone: IANA time zone name.
            disable_default_ontology: Whether to skip the default graph types.

        Returns:
            The stored user with its generated UUID and graph UUID.

        Raises:
            InvalidRequestError: A field fails validation.
            AlreadyExistsError: The user_id is already used in this tenant.
        """
        try:
            request = UserCreate(
                user_id=user_id,
                email=email,
                first_name=first_name,
                last_name=last_name,
                metadata=metadata,
                time_zone=time_zone,
                disable_default_ontology=disable_default_ontology,
            )
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error

        now = datetime.now(UTC)
        user_uuid = str(uuid4())
        graph_uuid = str(uuid4())
        graph = Graph(
            uuid=graph_uuid,
            graph_id=None,
            type="user",
            name=None,
            description=None,
            time_zone=request.time_zone,
            user_uuid=user_uuid,
            created_at=now,
            updated_at=now,
        )
        user = User(
            uuid=user_uuid,
            user_id=request.user_id,
            email=request.email,
            first_name=request.first_name,
            last_name=request.last_name,
            metadata=request.metadata,
            time_zone=request.time_zone,
            disable_default_ontology=request.disable_default_ontology,
            graph_uuid=graph_uuid,
            created_at=now,
        )

        def work(transaction: MemoryStoreTransaction) -> User:
            return transaction.insert_user(self._tenant, user, graph)

        return await self._memory_store.write(work)

    async def get(self, uuid: str) -> User:
        """Return one user by UUID.

        Args:
            uuid: UUID of the user.

        Returns:
            The stored user.

        Raises:
            InvalidIdentifierError: The UUID is malformed.
            NotFoundError: No user with this UUID exists in the tenant.
        """
        identifier = IdentifierValidator.parse_uuid(uuid, "uuid")

        def work(transaction: MemoryStoreTransaction) -> User | None:
            return transaction.get_user(self._tenant, identifier)

        user = await self._memory_store.read(work)
        if user is None:
            raise NotFoundError(f"User {identifier} does not exist")
        return user

    async def get_node(self, user_uuid: str) -> Node:
        """Return the user node, creating it once when an embedder is configured.

        Args:
            user_uuid: UUID of the user whose graph holds the node.

        Returns:
            The user node with its newest supporting episodes.

        Raises:
            ConfigurationError: The user node does not exist yet and no embedder
                or projection is configured.
            InvalidIdentifierError: The UUID is malformed.
            NotFoundError: No user with this UUID exists in the tenant.
        """
        identifier = IdentifierValidator.parse_uuid(user_uuid, "user_uuid")

        def find_user(transaction: MemoryStoreTransaction) -> User | None:
            return transaction.get_user(self._tenant, identifier)

        user = await self._memory_store.read(find_user)
        if user is None:
            raise NotFoundError(f"User {identifier} does not exist")
        key = GraphKey(self._tenant, user.graph_uuid)
        lease = GraphWriterLease(self._memory_store, key.graph_uuid)
        async with lease:
            node = await self._memory_store.read(
                lambda transaction: UserNode.load(transaction, key)
            )
            entity = node.entity
            if entity is None:
                if self._embedder is None or self._projection is None:
                    raise ConfigurationError(
                        "An embedder is required to create the user node."
                    )
                entity = node.new_entity(datetime.now(UTC))
                await EmbeddingCache(self._memory_store, self._embedder).ensure(
                    key, [entity.name]
                )

                def commit(transaction: MemoryStoreTransaction) -> None:
                    lease.require_current(transaction)
                    transaction.upsert_entity(self._tenant, entity)
                    batch = OutboxBatch(transaction, key.graph_uuid)
                    batch.entity(entity)
                    batch.append("")

                await self._memory_store.write(commit)
                await OutboxProjector(self._memory_store, self._projection).project(
                    key, require_writer=lease.require_current
                )

        def read_node(transaction: MemoryStoreTransaction) -> Node:
            episodes = transaction.episodes_of_entity(key.graph_uuid, entity.uuid)
            metadata = EpisodeMetadataAssembler(transaction, key.graph_uuid).union(
                episodes[:100]
            )
            return Node.from_record(
                entity,
                episode_uuids=episodes,
                metadata=metadata,
                user_uuid=identifier,
            )

        return await self._memory_store.read(read_node)

    async def lookup(self, *, user_id: str) -> User:
        """Return one user by its external identifier.

        Args:
            user_id: External identifier assigned at creation.

        Returns:
            The stored user.

        Raises:
            InvalidRequestError: The identifier is empty or too long.
            NotFoundError: No user with this identifier exists in the tenant.
        """
        try:
            request = UserLookup(user_id=user_id)
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error

        def work(transaction: MemoryStoreTransaction) -> User | None:
            return transaction.find_user_by_user_id(self._tenant, request.user_id)

        user = await self._memory_store.read(work)
        if user is None:
            raise NotFoundError(f"User id {request.user_id} does not exist")
        return user

    async def get_by_email(self, *, email: str) -> User:
        """Return the one user whose normalized email matches the given address.

        Args:
            email: Plain email address.

        Returns:
            The stored user.

        Raises:
            InvalidRequestError: The email is malformed or matches two users.
            NotFoundError: No user with this email exists in the tenant.
        """
        try:
            request = EmailLookup(email=email)
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error

        normalized = request.email.lower()

        def work(transaction: MemoryStoreTransaction) -> list[User]:
            return transaction.find_users_by_email(self._tenant, normalized)

        users = await self._memory_store.read(work)
        if not users:
            raise NotFoundError(f"Email {normalized} does not match a user")
        if len(users) > 1:
            raise InvalidRequestError("Email matches more than one user", param="email")
        return users[0]

    async def update(
        self,
        uuid: str,
        *,
        email: str | None = None,
        first_name: str | None = None,
        last_name: str | None = None,
        metadata: dict[str, MetadataValue] | None = None,
        time_zone: str | None = None,
        disable_default_ontology: bool | None = None,
    ) -> User:
        """Change only the fields that are passed as non-None values.

        Args:
            uuid: UUID of the user.
            email: Replacement email address.
            first_name: Replacement given name.
            last_name: Replacement family name.
            metadata: Replacement metadata map.
            time_zone: Replacement IANA time zone name.
            disable_default_ontology: Replacement default-ontology flag.

        Returns:
            The stored user after the update.

        Raises:
            InvalidIdentifierError: The UUID is malformed.
            InvalidRequestError: A supplied field fails validation.
            NotFoundError: No user with this UUID exists in the tenant.
        """
        identifier = IdentifierValidator.parse_uuid(uuid, "uuid")
        try:
            request = UserUpdate(
                email=email,
                first_name=first_name,
                last_name=last_name,
                metadata=metadata,
                time_zone=time_zone,
                disable_default_ontology=disable_default_ontology,
            )
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error

        changes = {
            key: value
            for key, value in request.model_dump(exclude_unset=True).items()
            if value is not None
        }

        def write(transaction: MemoryStoreTransaction) -> User:
            existing = transaction.get_user(self._tenant, identifier)
            if existing is None:
                raise NotFoundError(f"User {identifier} does not exist")
            return transaction.update_user(
                self._tenant, existing.model_copy(update=changes)
            )

        if "first_name" not in changes and "last_name" not in changes:
            return await self._memory_store.write(write)

        existing = await self._memory_store.read(
            lambda transaction: transaction.get_user(self._tenant, identifier)
        )
        if existing is None:
            raise NotFoundError(f"User {identifier} does not exist")
        key = GraphKey(self._tenant, existing.graph_uuid)
        lease = GraphWriterLease(self._memory_store, key.graph_uuid)
        async with lease:
            if self._embedder is not None and self._projection is not None:
                renamed_name = (
                    UserNode(key, None, existing.model_copy(update=changes))
                    .new_entity(datetime.now(UTC))
                    .name
                )
                await EmbeddingCache(self._memory_store, self._embedder).ensure(
                    key, [renamed_name]
                )

            def rename(transaction: MemoryStoreTransaction) -> User:
                lease.require_current(transaction)
                updated = write(transaction)
                node = UserNode.load(transaction, key)
                if node.entity is not None:
                    name = node.new_entity(node.entity.created_at).name
                    if name != node.entity.name:
                        renamed = replace(node.entity, name=name)
                        transaction.upsert_entity(self._tenant, renamed)
                        batch = OutboxBatch(transaction, key.graph_uuid)
                        batch.entity(renamed)
                        batch.append("")
                return updated

            user = await self._memory_store.write(rename)
            if self._projection is not None:
                await OutboxProjector(self._memory_store, self._projection).project(
                    key, require_writer=lease.require_current
                )
        return user

    async def delete(self, uuid: str, *, idempotency_key: str | None = None) -> Task:
        """Queue removal of a user, the user graph and its projection."""
        if self._deletions is None:
            raise ConfigurationError("User deletes are not configured.")
        identifier = IdentifierValidator.parse_uuid(uuid, "uuid")
        return await self._deletions.delete_user(
            identifier, idempotency_key=idempotency_key
        )

    async def list(
        self,
        *,
        search: str | None = None,
        order_by: UserOrderBy = "created_at",
        order: SortOrder = "desc",
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[User]:
        """Return one page of users, optionally filtered by a search term.

        Args:
            search: Case-insensitive substring over user ID, email and names.
            order_by: Sort field, one of created_at, user_id or email.
            order: Sort direction, asc or desc.
            page_size: Maximum number of users to return.
            cursor: Opaque cursor from an earlier page.

        Returns:
            A page of users with a total count and a next cursor when applicable.

        Raises:
            InvalidRequestError: A list argument fails validation.
        """
        try:
            request = UserList(
                search=search,
                order_by=order_by,
                order=order,
                page_size=page_size,
                cursor=cursor,
            )
        except ValidationError as error:
            raise InvalidRequestError.from_validation(error) from error

        def work(transaction: MemoryStoreTransaction) -> Page[User]:
            return transaction.list_users(
                self._tenant,
                search=request.search,
                order_by=request.order_by,
                order=request.order,
                page_size=request.page_size,
                cursor=request.cursor,
            )

        return await self._memory_store.read(work)

    async def get_summary_instructions(self, user_uuid: str) -> InstructionSet:
        """Read the instructions that shape this user's summary."""
        return await self._instructions.get_summary(self._tenant, user_uuid)

    async def set_summary_instructions(
        self, user_uuid: str, *, instructions: Sequence[Instruction]
    ) -> InstructionSet:
        """Replace the instructions that shape this user's summary."""
        return await self._instructions.set_summary(
            self._tenant, user_uuid, instructions=list(instructions)
        )
