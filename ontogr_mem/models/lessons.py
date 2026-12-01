"""Models of reflection lessons and the progress markers of reflection."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class LessonStatus(StrEnum):
    """Review state of a lesson."""

    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class LessonVerdict(StrEnum):
    """The writer's decision on one proposed lesson."""

    ACCEPT = "accept"
    ALREADY_KNOWN = "already_known"
    NOT_DURABLE = "not_durable"
    UNSUPPORTED = "unsupported"


class Lesson(BaseModel):
    """A lesson distilled from the episodes of one session.

    Attributes:
        uuid: Stable identifier of the session and the normalized lesson text.
        graph_uuid: Graph that holds the lesson.
        session_id: Value of the ``session_id`` metadata key of the source episodes.
        text: Lesson text written by the curator.
        source_uuids: Episodes the lesson cites.
        status: Review state of the lesson.
        reason: Verdict name of a rejected lesson, or the reviewer decision.
        created_at: Time the lesson was first stored.
    """

    model_config = ConfigDict(frozen=True)

    uuid: str
    graph_uuid: str
    session_id: str
    text: str
    source_uuids: list[str]
    status: LessonStatus
    reason: str = ""
    created_at: datetime


class ReflectionWatermark(BaseModel):
    """The last episode of a session that reflection has finished.

    Attributes:
        graph_uuid: Graph that holds the session.
        session_id: Session the watermark belongs to.
        created_at: Creation time of the last finished episode.
        episode_uuid: Identifier of the last finished episode, which breaks ties
            between episodes created at the same time.
    """

    model_config = ConfigDict(frozen=True)

    graph_uuid: str
    session_id: str
    created_at: datetime
    episode_uuid: str
