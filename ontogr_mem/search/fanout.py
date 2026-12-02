"""Fuse ranked search pages from several graphs into one page."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from typing import TypeVar

from ontogr_mem.models.common import GraphKey, SearchPage
from ontogr_mem.models.edges import Edge
from ontogr_mem.models.episodes import Episode
from ontogr_mem.models.nodes import Node


T = TypeVar("T", Edge, Node, Episode)


def fuse_pages(pages: Sequence[SearchPage[T]], *, page_size: int) -> SearchPage[T]:
    """Fuse one ranked page per graph with reciprocal rank fusion.

    A record is identified by its graph and its UUID, so the same UUID in two
    graphs yields two items. Each record's score is the sum of ``1 / rank``
    over the pages that hold it, with ranks counted from one. Equal scores
    sort by graph UUID, then record UUID.

    Args:
        pages: One ranked page for each graph, best first.
        page_size: Maximum number of fused items to return.

    Returns:
        The best ``page_size`` items with their fused scores, the union of the
        degraded parts, and no cursor.
    """
    scores: dict[tuple[str, str], float] = defaultdict(float)
    records: dict[tuple[str, str], T] = {}
    for page in pages:
        for rank, item in enumerate(page.items, start=1):
            identity = (item.graph_uuid, item.uuid)
            scores[identity] += 1.0 / rank
            records[identity] = item
    ordered = sorted(scores, key=lambda identity: (-scores[identity], identity))
    items = [
        records[identity].model_copy(update={"score": scores[identity]})
        for identity in ordered[:page_size]
    ]
    degraded = sorted({name for page in pages for name in page.degraded})
    return SearchPage[T](items=items, next_cursor=None, degraded=degraded)


async def search_graphs(
    keys: Sequence[GraphKey],
    *,
    page_size: int,
    search: Callable[[GraphKey], Awaitable[SearchPage[T]]],
) -> SearchPage[T]:
    """Run one search per graph and fuse the pages it returns.

    Args:
        keys: Graphs to search, in the order the caller listed them.
        page_size: Maximum number of fused items to return.
        search: Runs the search for one graph with a first page of
            ``page_size`` items.

    Returns:
        The fused page from ``fuse_pages``.
    """
    pages = [await search(key) for key in keys]
    return fuse_pages(pages, page_size=page_size)
