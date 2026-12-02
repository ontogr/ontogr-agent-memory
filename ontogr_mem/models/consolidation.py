"""Models of feedback, importance scores and archived facts."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


ItemKind = Literal["entity", "fact"]


class FeedbackRecord(BaseModel):
    """One piece of feedback on a node or an edge.

    Attributes:
        uuid: Feedback identifier.
        graph_uuid: Graph that holds the target.
        target_uuid: Node or edge the feedback is about.
        kind: Whether the target is a node (entity) or an edge (fact).
        score: Rating in [0, 1], where 1 means the item is useful.
        note: Free text kept with the rating.
        created_at: Time the feedback was recorded.
    """

    model_config = ConfigDict(frozen=True)

    uuid: str
    graph_uuid: str
    target_uuid: str
    kind: ItemKind
    score: float
    note: str | None = None
    created_at: datetime


class ItemActivity(BaseModel):
    """The inputs of one item's importance score, read from stored rows.

    Attributes:
        target_uuid: Node or edge identifier.
        kind: Whether the item is a node or an edge.
        created_at: Time the item was first recorded.
        count: Mentions or supporting claims, before recorded accesses.
        degree: Current facts that touch a node. Always 0 for an edge.
        accesses: Times the item was accessed, from the access events.
    """

    model_config = ConfigDict(frozen=True)

    target_uuid: str
    kind: ItemKind
    created_at: datetime
    count: int
    degree: int
    accesses: list[datetime]


class ImportanceScore(BaseModel):
    """The stored importance of one node or edge.

    Attributes:
        target_uuid: Node or edge identifier.
        kind: Whether the item is a node or an edge.
        score: Weighted importance in [0, 1].
        recency: Recency term in [0, 1].
        frequency: Frequency term in [0, 1].
        salience: Salience term in [0, 1].
        feedback: Feedback weight in [0, 1]; 0.5 when the item has no feedback.
        computed_at: Time of the run that computed the score.
    """

    model_config = ConfigDict(frozen=True)

    target_uuid: str
    kind: ItemKind
    score: float
    recency: float
    frequency: float
    salience: float
    feedback: float
    computed_at: datetime


class ArchivedItem(BaseModel):
    """A fact hidden from default reads and from the projection.

    Attributes:
        target_uuid: Edge identifier.
        kind: Always ``fact``; nodes are not archived.
        reason: Why the item was archived.
        archived_at: Time of the run that archived the item.
    """

    model_config = ConfigDict(frozen=True)

    target_uuid: str
    kind: Literal["fact"]
    reason: str
    archived_at: datetime


class ConsolidationReport(BaseModel):
    """The latest stored importance scores and archived facts of a graph.

    Attributes:
        graph_uuid: Graph the report describes.
        scores: Importance scores from the latest non-dry run.
        archived: Facts archived by any run.
    """

    model_config = ConfigDict(frozen=True)

    graph_uuid: str
    scores: list[ImportanceScore]
    archived: list[ArchivedItem]
