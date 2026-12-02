"""Claim namespace: read source claims from the memory store."""

from __future__ import annotations

from ontogr_mem.api.graphs import GraphKeyResolver
from ontogr_mem.api.validation import ListQueryValidator
from ontogr_mem.errors import NotFoundError
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.claims import Claim, Modality
from ontogr_mem.models.common import IdentifierValidator, Page
from ontogr_mem.models.records import ClaimRecord


_MODALITIES = frozenset(modality.value for modality in Modality)


class Claims:
    """Read source claims from one tenant's memory store."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        keys: GraphKeyResolver,
        queries: ListQueryValidator,
    ) -> None:
        """Bind the namespace to a memory store, one tenant and its collaborators."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = keys
        self._queries = queries

    async def get(self, graph_uuid: str, claim_uuid: str) -> Claim:
        """Return one claim by its identifier.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            claim_uuid: UUID of the claim to read.

        Returns:
            The stored claim with its source and authority class.

        Raises:
            InvalidIdentifierError: An identifier is malformed.
            NotFoundError: The graph or claim does not exist in the tenant.
        """
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        claim_id = IdentifierValidator.parse_uuid(claim_uuid, "claim_uuid")

        def work(transaction: MemoryStoreTransaction) -> ClaimRecord | None:
            key = self._keys.resolve(transaction, identifier)
            claims = transaction.get_claims(key.graph_uuid, [claim_id])
            return claims[0] if claims else None

        claim = await self._memory_store.read(work)
        if claim is None:
            raise NotFoundError(f"Claim {claim_id} does not exist")
        return Claim.from_record(claim)

    async def list(
        self,
        graph_uuid: str,
        *,
        node_uuid: str | None = None,
        episode_uuid: str | None = None,
        modality: str | None = None,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> Page[Claim]:
        """Return one page of claims, optionally limited to a node or episode.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            node_uuid: Return claims whose subject or object is this node.
            episode_uuid: Return claims carried by this episode.
            modality: Return claims with this modality.
            page_size: Maximum number of claims in the page.
            cursor: Opaque cursor from an earlier page.

        Returns:
            A page of claims with a cursor when more claims remain.

        Raises:
            InvalidIdentifierError: An identifier is malformed.
            InvalidRequestError: A list argument is invalid.
            NotFoundError: The graph does not exist in the tenant.
        """
        self._queries.validate_list(
            modality=modality, page_size=page_size, allowed_modalities=_MODALITIES
        )
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        entity_uuid = (
            IdentifierValidator.parse_uuid(node_uuid, "node_uuid")
            if node_uuid is not None
            else None
        )
        episode_id = (
            IdentifierValidator.parse_uuid(episode_uuid, "episode_uuid")
            if episode_uuid is not None
            else None
        )

        def work(transaction: MemoryStoreTransaction) -> Page[Claim]:
            key = self._keys.resolve(transaction, identifier)
            page = transaction.list_claims(
                key.graph_uuid,
                entity_uuid=entity_uuid,
                episode_uuid=episode_id,
                modality=modality,
                page_size=page_size,
                cursor=cursor,
            )
            return Page[Claim](
                items=[Claim.from_record(claim) for claim in page.items],
                next_cursor=page.next_cursor,
                total_size=page.total_size,
            )

        return await self._memory_store.read(work)
