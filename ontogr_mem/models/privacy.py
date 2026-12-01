"""Public models for privacy operations."""

from typing import TypeAlias

from pydantic import BaseModel


ErasureValue: TypeAlias = (
    str | int | float | bool | None | list["ErasureValue"] | dict[str, "ErasureValue"]
)
ErasureRow: TypeAlias = dict[str, ErasureValue]
ErasureRows: TypeAlias = dict[str, list[ErasureRow]]


class ErasurePlan(BaseModel):
    """Describe the records an erasure would remove or rewrite.

    Attributes:
        plan_token: Stateless token bound to the graph version and row counts.
        graph_uuid: Graph that contains the person's data.
        node_uuid: Entity selected for erasure.
        counts: Planned deletions and text rewrites by storage table.
        unreachable: Data stores or identity forms this operation cannot reach.
    """

    plan_token: str
    graph_uuid: str
    node_uuid: str
    counts: dict[str, int]
    unreachable: list[str]
