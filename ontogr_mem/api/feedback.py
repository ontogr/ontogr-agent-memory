"""Feedback namespace: rate a node or an edge for importance scoring."""

from datetime import UTC, datetime
from uuid import uuid4

from ontogr_mem.api.graphs import GraphKeyResolver
from ontogr_mem.errors import InvalidRequestError, NotFoundError
from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction
from ontogr_mem.models.common import IdentifierValidator
from ontogr_mem.models.consolidation import FeedbackRecord, ItemKind


class Feedback:
    """Record ratings that the consolidation task folds into importance scores."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tenant: str,
        *,
        keys: GraphKeyResolver,
    ) -> None:
        """Bind the namespace to one tenant's memory store."""
        self._memory_store = memory_store
        self._tenant = tenant
        self._keys = keys

    async def add(
        self,
        graph_uuid: str,
        *,
        node_uuid: str | None = None,
        edge_uuid: str | None = None,
        score: float,
        note: str | None = None,
    ) -> FeedbackRecord:
        """Record a rating of one node or one edge.

        Feedback is stored at once and does not queue a task. Scores change at the
        next consolidation run that is not a dry run.

        Args:
            graph_uuid: UUID of a graph or of the user who owns it.
            node_uuid: Node to rate. Give this or ``edge_uuid``, not both.
            edge_uuid: Edge to rate. Give this or ``node_uuid``, not both.
            score: Rating in [0, 1], where 1 means the item is useful.
            note: Optional free text kept with the rating.

        Returns:
            The stored feedback.

        Raises:
            InvalidIdentifierError: An identifier is malformed.
            InvalidRequestError: Both or neither target is given, the score is
                outside [0, 1], or the note is blank.
            NotFoundError: The graph or the target does not exist.
        """
        if not 0.0 <= score <= 1.0:
            raise InvalidRequestError("score must be between 0 and 1.", "score")
        if note is not None and not note.strip():
            raise InvalidRequestError("note must not be empty.", "note")
        identifier = IdentifierValidator.parse_uuid(graph_uuid, "graph_uuid")
        kind: ItemKind
        if node_uuid is not None and edge_uuid is None:
            kind = "entity"
            target = IdentifierValidator.parse_uuid(node_uuid, "node_uuid")
        elif edge_uuid is not None and node_uuid is None:
            kind = "fact"
            target = IdentifierValidator.parse_uuid(edge_uuid, "edge_uuid")
        else:
            raise InvalidRequestError(
                "Give exactly one of node_uuid or edge_uuid.", "node_uuid"
            )

        def work(transaction: MemoryStoreTransaction) -> FeedbackRecord:
            key = self._keys.resolve(transaction, identifier)
            if kind == "entity":
                found = transaction.get_entities(key.graph_uuid, [target])
            else:
                found = transaction.get_facts(key.graph_uuid, [target])
            if not found:
                raise NotFoundError(f"{kind.capitalize()} {target} does not exist")
            record = FeedbackRecord(
                uuid=str(uuid4()),
                graph_uuid=key.graph_uuid,
                target_uuid=target,
                kind=kind,
                score=score,
                note=note,
                created_at=datetime.now(UTC),
            )
            transaction.insert_feedback(self._tenant, record)
            return record

        return await self._memory_store.write(work)
