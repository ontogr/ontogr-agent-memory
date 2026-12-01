"""Opaque cursors and page selection for searches and fact lists."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from ontogr_mem.errors import InvalidRequestError
from ontogr_mem.models.common import GraphKey, Page
from ontogr_mem.models.records import FactRecord
from ontogr_mem.models.search import SearchFilters


class SearchCursor:
    """Encode a paging marker together with a hash of the other arguments."""

    @staticmethod
    def _canonical(value: Any) -> Any:
        """Normalize arguments so a cursor hash survives model transitions."""
        if isinstance(value, datetime):
            return value.astimezone(UTC).isoformat()
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")
        if isinstance(value, Mapping):
            return {key: SearchCursor._canonical(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [SearchCursor._canonical(item) for item in value]
        return value

    @classmethod
    def encode(cls, arguments: Mapping[str, Any], marker: str | int) -> str:
        """Return an opaque cursor for one page."""
        text = json.dumps(
            cls._canonical(arguments), sort_keys=True, separators=(",", ":")
        )
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        payload = json.dumps({"marker": marker, "hash": digest}, sort_keys=True)
        return (
            base64.urlsafe_b64encode(payload.encode("utf-8"))
            .decode("ascii")
            .rstrip("=")
        )

    @classmethod
    def decode(cls, arguments: Mapping[str, Any], cursor: str) -> str | int:
        """Return the marker of a cursor issued for the same arguments."""
        try:
            padded = cursor + "=" * (-len(cursor) % 4)
            payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
            text = json.dumps(
                cls._canonical(arguments), sort_keys=True, separators=(",", ":")
            )
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if payload["hash"] != digest:
                raise ValueError("cursor arguments differ")
            marker = payload["marker"]
            if not isinstance(marker, (str, int)):
                raise ValueError("bad cursor marker")
            return marker
        except (KeyError, TypeError, ValueError) as error:
            raise InvalidRequestError(
                "Cursor does not match these arguments.", "cursor"
            ) from error


class SearchPageBuilder:
    """Bind cursor arguments to search pages and slice ranked results."""

    @staticmethod
    def arguments(
        scope: str,
        key: GraphKey,
        *,
        query: str,
        reranker: str,
        mmr_lambda: float | None,
        center_node_uuid: str | None,
        filters: SearchFilters | None,
        as_of: datetime | None,
        known_at: datetime | None,
        page_size: int,
    ) -> dict[str, Any]:
        """Collect the arguments bound to a search cursor."""
        return {
            "scope": scope,
            "graph_uuid": key.graph_uuid,
            "query": query,
            "reranker": reranker,
            "mmr_lambda": mmr_lambda,
            "center_node_uuid": center_node_uuid,
            "filters": filters,
            "as_of": as_of,
            "known_at": known_at,
            "page_size": page_size,
        }

    @staticmethod
    def offset(arguments: Mapping[str, Any], cursor: str | None) -> int:
        """Return the offset of a cursor, or zero for a first page."""
        if cursor is None:
            return 0
        marker = SearchCursor.decode(arguments, cursor)
        if isinstance(marker, bool) or not isinstance(marker, int) or marker < 0:
            raise InvalidRequestError(
                "Cursor does not match these arguments.", "cursor"
            )
        return marker

    @staticmethod
    def select(
        ordered: Sequence[str],
        records: Mapping[str, Any],
        scores: Mapping[str, float],
        *,
        offset: int,
        page_size: int,
        arguments: Mapping[str, Any],
    ) -> tuple[list[str], str | None]:
        """Return selected UUIDs and a cursor when more visible records remain."""
        visible = [uuid for uuid in ordered if uuid in records]
        selected = visible[offset : offset + page_size]
        next_cursor = (
            SearchCursor.encode(arguments, offset + page_size)
            if offset + page_size < len(visible)
            else None
        )
        return selected, next_cursor


class RecordPageBuilder:
    """Page fact records selected from historical states."""

    def page(
        self,
        facts: Sequence[FactRecord],
        *,
        order_by: str,
        order: Literal["asc", "desc"],
        page_size: int,
        cursor: str | None,
        query: Mapping[str, Any],
    ) -> Page[FactRecord]:
        """Return one ordered page and a cursor for the next one.

        The cursor is bound to ``query`` together with the ordering and page size,
        so it can only continue the listing that issued it.
        """
        arguments = {
            **query,
            "order_by": order_by,
            "order": order,
            "page_size": page_size,
        }

        def sort_value(fact: FactRecord) -> str:
            value = getattr(fact, order_by)
            return (
                value.isoformat() if isinstance(value, datetime) else str(value or "")
            )

        rows = sorted(
            facts,
            key=lambda fact: (
                getattr(fact, order_by) is not None,
                sort_value(fact),
                fact.uuid,
            ),
            reverse=order == "desc",
        )
        start = 0
        if cursor is not None:
            marker = SearchCursor.decode(arguments, cursor)
            if not isinstance(marker, str):
                raise InvalidRequestError(
                    "Cursor does not match these arguments.", "cursor"
                )
            positions = {fact.uuid: index for index, fact in enumerate(rows)}
            if marker not in positions:
                raise InvalidRequestError(
                    "Cursor does not match these arguments.", "cursor"
                )
            start = positions[marker] + 1
        selected = rows[start : start + page_size]
        next_cursor = (
            SearchCursor.encode(arguments, selected[-1].uuid)
            if start + page_size < len(rows) and selected
            else None
        )
        return Page[FactRecord](items=list(selected), next_cursor=next_cursor)
