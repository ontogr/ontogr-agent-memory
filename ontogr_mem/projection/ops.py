"""Projection operations carried by the transactional outbox."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal, Union


ENTITY = "entity"
EPISODE = "episode"
CLAIM = "claim"
FACT = "fact"


@dataclass(frozen=True, slots=True)
class MentionReference:
    """The entity an episode mentions and the edge that records the mention.

    Attributes:
        uuid: Mention record identifier, used as the MENTIONS edge identifier.
        entity_uuid: Identifier of the mentioned entity.
        name: Name recorded at the mention, when available.
    """

    uuid: str
    entity_uuid: str
    name: str | None = None


@dataclass(frozen=True, slots=True)
class UpsertEntity:
    """Create or update an Entity node.

    Attributes:
        uuid: Entity identifier.
        name: Entity name, also the text embedded into name_embedding.
        labels: Labels stored on the node. The User label is added for a user node.
        summary: Entity summary.
        attributes: Entity attributes, also written as attr_ properties.
        metadata: Metadata union of supporting episodes, written as meta_ lists.
        is_user: Whether this entity is the graph's user node.
        created_at: Creation time as UTC ISO 8601 text.
    """

    uuid: str
    name: str
    labels: list[str] = field(default_factory=list)
    summary: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    is_user: bool = False
    created_at: str | None = None

    def embedded_texts(self) -> list[str]:
        """Return the texts that need a vector in the projection."""
        return [self.name] if self.name else []


@dataclass(frozen=True, slots=True)
class UpsertEpisode:
    """Create or update an Episodic node and its MENTIONS edges.

    Attributes:
        uuid: Episode identifier.
        content: Episode content, also the text embedded into content_embedding.
        source: Episode source.
        source_description: Description of the source.
        document_id: Document identifier, when the episode came from a document.
        reference_time: Time the episode refers to.
        metadata: Episode metadata, also written as list valued meta_ properties.
        source_id: Identifier of the original source.
        source_class: Source class used by derivation.
        created_at: Creation time as UTC ISO 8601 text.
        mentions: Entities mentioned by this episode.
    """

    uuid: str
    content: str
    source: str = "text"
    source_description: str | None = None
    document_id: str | None = None
    reference_time: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    source_id: str | None = None
    source_class: str | None = None
    created_at: str | None = None
    mentions: list[MentionReference] = field(default_factory=list)

    def embedded_texts(self) -> list[str]:
        """Return the texts that need a vector in the projection."""
        return [self.content] if self.content else []


@dataclass(frozen=True, slots=True)
class UpsertClaim:
    """Create or update a Claim node.

    Attributes:
        uuid: Claim identifier.
        fact: Claim text, also the text embedded into fact_embedding.
        kind: Assert, end or void.
        modality: Claim modality.
        subject_uuid: Subject entity identifier.
        predicate: Claim predicate.
        object_uuid: Object entity identifier.
        episode_uuid: Supporting episode identifier.
        valid_at: Start of the claimed interval.
        invalid_at: End of the claimed interval.
        observed_at: Time the claim was observed.
        recorded_at: Time the claim was recorded.
        source_id: Identifier of the claim's source.
        source_class: Source class used by derivation.
        inferred: Whether the claim was inferred.
        via: Report links carried by the claim.
        attributes: Claim attributes, also written as attr_ properties.
    """

    uuid: str
    fact: str
    kind: str
    modality: str
    subject_uuid: str | None = None
    predicate: str | None = None
    object_uuid: str | None = None
    episode_uuid: str | None = None
    valid_at: str | None = None
    invalid_at: str | None = None
    observed_at: str | None = None
    recorded_at: str | None = None
    source_id: str | None = None
    source_class: str | None = None
    inferred: bool = False
    via: list[dict[str, Any]] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)

    def embedded_texts(self) -> list[str]:
        """Return the texts that need a vector in the projection."""
        return [self.fact] if self.fact else []


@dataclass(frozen=True, slots=True)
class UpsertFact:
    """Create or update a RELATES_TO edge for a derived fact.

    Attributes:
        uuid: Fact identifier.
        subject_uuid: Source entity identifier.
        predicate: Predicate, stored on the edge as name.
        object_uuid: Target entity identifier.
        fact: Fact text, also the text embedded into fact_embedding.
        modality: Fact modality.
        valid_at: Start of the valid interval.
        invalid_at: End of the valid interval.
        expired_at: Time the fact was superseded by a correction.
        retired_at: Time the fact stopped being derived.
        invalidated_by_episode_uuid: Episode that ended the fact.
        disputed: Whether supporting claims disagree.
        review_reason: Reason the fact was marked for review.
        claim_uuids: Supporting claim identifiers.
        attributes: Fact attributes, also written as attr_ properties.
        metadata: Metadata union of supporting episodes, written as meta_ lists.
        created_at: Creation time as UTC ISO 8601 text.
        updated_at: Last update time as UTC ISO 8601 text.
    """

    uuid: str
    subject_uuid: str
    predicate: str
    object_uuid: str
    fact: str
    modality: str = "asserted"
    valid_at: str | None = None
    invalid_at: str | None = None
    expired_at: str | None = None
    retired_at: str | None = None
    invalidated_by_episode_uuid: str | None = None
    disputed: bool = False
    review_reason: str | None = None
    claim_uuids: list[str] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str | None = None
    updated_at: str | None = None

    def embedded_texts(self) -> list[str]:
        """Return the texts that need a vector in the projection."""
        return [self.fact] if self.fact else []


@dataclass(frozen=True, slots=True)
class Delete:
    """Remove a projected record by identifier.

    Attributes:
        kind: One of entity, episode, claim or fact.
        uuid: Identifier of the record to remove.
    """

    kind: Literal["entity", "episode", "claim", "fact"]
    uuid: str

    def embedded_texts(self) -> list[str]:
        """Return the texts that need a vector in the projection."""
        return []


ProjectionOp = Union[UpsertEntity, UpsertEpisode, UpsertClaim, UpsertFact, Delete]
OpType = type[UpsertEntity | UpsertEpisode | UpsertClaim | UpsertFact | Delete]

_OP_NAMES: dict[OpType, str] = {}
_TYPES: dict[str, OpType] = {}

_OP_NAMES.update(
    {
        UpsertEntity: "upsert_entity",
        UpsertEpisode: "upsert_episode",
        UpsertClaim: "upsert_claim",
        UpsertFact: "upsert_fact",
        Delete: "delete",
    }
)
_TYPES.update({name: kind for kind, name in _OP_NAMES.items()})


class ProjectionOpCodec:
    """Convert operations to and from the JSON payloads stored in the outbox."""

    @staticmethod
    def encode(op: ProjectionOp) -> dict[str, Any]:
        """Convert an operation to a JSON serializable dictionary.

        Args:
            op: Operation to encode.

        Returns:
            The operation fields with an ``op`` discriminator.
        """
        return {**asdict(op), "op": _OP_NAMES[type(op)]}

    @staticmethod
    def decode(payload: dict[str, Any]) -> ProjectionOp:
        """Rebuild one operation from its payload.

        Args:
            payload: A decoded JSON operation.

        Returns:
            The operation described by the payload.

        Raises:
            ValueError: The payload has no known operation name.
        """
        kind = _TYPES.get(str(payload.get("op")))
        if kind is None:
            raise ValueError(f"unknown projection operation: {payload.get('op')!r}")
        values = {
            item.name: payload[item.name]
            for item in fields(kind)
            if item.name in payload
        }
        if kind is UpsertEpisode and "mentions" in values:
            values["mentions"] = [
                MentionReference(**item) for item in values["mentions"]
            ]
        return kind(**values)

    @classmethod
    def decode_row(
        cls, payload: dict[str, Any] | list[dict[str, Any]]
    ) -> list[ProjectionOp]:
        """Rebuild the operations of one outbox row in their recorded order.

        Args:
            payload: One operation payload, or a list of them.

        Returns:
            The decoded operations.
        """
        items = [payload] if isinstance(payload, dict) else payload
        return [cls.decode(item) for item in items]
