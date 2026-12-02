"""Record connector: tabular rows as json episodes."""

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ontogr_mem.ingestion.connectors.base import EpisodeSubmission
from ontogr_mem.models.episodes import ExtractedNode, SourcedFact


@dataclass(frozen=True, slots=True)
class RecordFactMapping:
    """Builds one host fact per row from two columns and a predicate.

    Attributes:
        subject_column: Column whose value names the fact's subject.
        subject_type: Entity type of the subject.
        predicate: Upper snake case relation name, such as ``HAS_TIER``.
        object_column: Column whose value names the fact's object.
        object_type: Entity type of the object.
    """

    subject_column: str
    subject_type: str
    predicate: str
    object_column: str
    object_type: str


@dataclass(frozen=True, slots=True)
class RecordInput:
    """One row from a system of record.

    A mapping turns the row into a host fact, so no language model is needed to
    extract it.
    """

    system: str
    table: str
    primary_key: str
    row: dict[str, Any]
    updated_at: datetime
    mapping: RecordFactMapping | None = None


def _row_fact(row: dict[str, Any], mapping: RecordFactMapping) -> SourcedFact:
    """Build a host fact whose quote is the object column as written in the json."""
    subject = str(row[mapping.subject_column])
    value = row[mapping.object_column]
    obj = str(value)
    return SourcedFact(
        subject=ExtractedNode(name=subject, type=mapping.subject_type),
        predicate=mapping.predicate,
        object=ExtractedNode(name=obj, type=mapping.object_type),
        fact=f"{subject} {mapping.predicate} {obj}.",
        quote=json.dumps({mapping.object_column: value}, default=str)[1:-1],
    )


class RecordConnector:
    """Maps a row to a json episode, with a host fact when a mapping is given.

    The update time is the reference time and part of the idempotency key. A
    repeated row returns the first episode, and a row with a new update time
    creates a new episode, so the row keeps a history.
    """

    def build(self, item: RecordInput) -> EpisodeSubmission:
        """Return the arguments for one record episode."""
        submission: EpisodeSubmission = {
            "data": json.dumps(item.row, sort_keys=True, default=str),
            "type": "json",
            "reference_time": item.updated_at,
            "source_id": f"{item.system}:{item.table}:{item.primary_key}",
            "metadata": {"table": item.table},
            "idempotency_key": (
                f"record:{item.system}:{item.table}:{item.primary_key}"
                f":{item.updated_at.isoformat()}"
            ),
        }
        if item.mapping is not None:
            submission["facts"] = [_row_fact(item.row, item.mapping)]
        return submission
