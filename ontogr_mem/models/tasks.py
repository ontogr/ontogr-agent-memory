"""Public task records and validated request models for the task namespace."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field


_MAX_TYPE_LENGTH = 500

TaskStatus: TypeAlias = Literal[
    "pending", "processing", "succeeded", "partial", "failed"
]


class TaskProgress(BaseModel):
    """Last processing stage reported by a worker for a task.

    Attributes:
        stage: Name of the stage, such as analyze, commit, project or enrich.
    """

    stage: str


class TaskResult(BaseModel):
    """Identifiers and counts produced when a task succeeds or partially succeeds.

    Attributes:
        episode_uuid: Episode written by the task.
        episode_uuids: Episodes written by the task.
        node_uuids: Nodes written by the task.
        edge_uuid: Edge written by the task.
        edge_uuids: Edges written by the task.
        source_node_uuid: Source node of a written edge.
        target_node_uuid: Target node of a written edge.
        claim_uuids: Claims written by the task.
        document_uuid: Document written by the task.
        merge_uuid: Merge recorded by the task.
        counts: Named counts reported by the task.
    """

    episode_uuid: str | None = None
    episode_uuids: list[str] | None = None
    node_uuids: list[str] | None = None
    edge_uuid: str | None = None
    edge_uuids: list[str] | None = None
    source_node_uuid: str | None = None
    target_node_uuid: str | None = None
    claim_uuids: list[str] | None = None
    document_uuid: str | None = None
    merge_uuid: str | None = None
    counts: dict[str, int] | None = None


class ErrorBody(BaseModel):
    """Error information attached to a failed or partial task.

    Attributes:
        code: Stable error code.
        message: Human-readable explanation.
        param: Name of the request field that caused the error.
        details: Additional structured context.
        request_id: Identifier of the request that produced the error.
    """

    code: str | None = None
    message: str | None = None
    param: str | None = None
    details: Any | None = None
    request_id: str | None = None


class Task(BaseModel):
    """A record tracking asynchronous work in one tenant.

    Attributes:
        uuid: Server-generated identifier used to address the task.
        type: Kind of operation the task tracks.
        status: Current state of the task.
        progress: Last stage reported by a worker.
        result: Output produced once the task succeeded or partially succeeded.
        error: Error produced by a failed or partial task.
        created_at: Time the task was queued, in UTC.
        updated_at: Time the task was last changed, in UTC.
        started_at: Time a worker first claimed the task.
        completed_at: Time the task reached a final status.
    """

    uuid: str
    type: str
    status: TaskStatus
    progress: TaskProgress | None = None
    result: TaskResult | None = None
    error: ErrorBody | None = None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


class TaskList(BaseModel):
    """Validated arguments accepted by ``task.list``.

    Attributes:
        status: Only tasks in this state are returned.
        type: Only tasks of this kind are returned.
        page_size: Maximum number of tasks in one page.
        cursor: Opaque cursor from an earlier page.
    """

    model_config = ConfigDict(extra="forbid")

    status: TaskStatus | None = None
    type: str | None = Field(default=None, max_length=_MAX_TYPE_LENGTH)
    page_size: int = Field(default=50, ge=1, le=200)
    cursor: str | None = None


class TaskWait(BaseModel):
    """Validated arguments accepted by ``task.wait``.

    Attributes:
        timeout: Seconds to wait for a final status before raising a timeout.
    """

    model_config = ConfigDict(extra="forbid")

    timeout: float = Field(default=60.0, ge=0.0)
