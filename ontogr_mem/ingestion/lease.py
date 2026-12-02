"""Serialize memory store commits and projection updates for one graph."""

import asyncio
import time
from types import TracebackType
from uuid import uuid4

from ontogr_mem.memory_store.ports import MemoryStore, MemoryStoreTransaction


class WriterLeaseLostError(RuntimeError):
    """A graph writer no longer owns its fencing token."""


class TaskLeaseLostError(RuntimeError):
    """A worker no longer holds the lease of its task."""


class GraphWriterLease:
    """Hold the single writer lease of a graph for the length of a block.

    Entering the block returns True when the lease is held. With ``wait=False``
    it returns False at once if another writer holds the lease.
    """

    TTL_SECONDS = 60.0
    RETRY_SECONDS = 0.05

    def __init__(
        self,
        memory_store: MemoryStore,
        graph_uuid: str,
        *,
        owner: str | None = None,
        wait: bool = True,
    ) -> None:
        """Prepare a lease on one graph without acquiring it."""
        self._memory_store = memory_store
        self._graph_uuid = graph_uuid
        self._owner = owner or str(uuid4())
        self._wait = wait
        self._fence: int | None = None
        self._renewal: asyncio.Task[None] | None = None

    async def __aenter__(self) -> bool:
        """Acquire the lease, waiting for it when configured to."""
        while True:
            self._fence = await self._memory_store.write(
                lambda transaction: transaction.acquire_writer(
                    self._graph_uuid, self._owner, self.TTL_SECONDS
                )
            )
            if self._fence is not None or not self._wait:
                if self._fence is not None:
                    self._renewal = asyncio.create_task(self._renew())
                return self._fence is not None
            await asyncio.sleep(self.RETRY_SECONDS)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the lease if this block holds it."""
        fence, self._fence = self._fence, None
        renewal, self._renewal = self._renewal, None
        renewal_error: BaseException | None = None
        if renewal is not None:
            renewal.cancel()
            try:
                await renewal
            except asyncio.CancelledError:
                pass
            except BaseException as error:
                renewal_error = error
        try:
            if fence is not None:
                await self._memory_store.write(
                    lambda transaction: transaction.release_writer(
                        self._graph_uuid, self._owner, fence
                    )
                )
        except BaseException:
            if exc is None:
                raise
        finally:
            if renewal_error is not None and exc is None:
                raise renewal_error

    def require_current(self, transaction: MemoryStoreTransaction) -> None:
        """Fail the caller's transaction unless this lease still holds the graph.

        Raises:
            WriterLeaseLostError: The lease was never held, expired or moved.
        """
        if self._fence is None or not transaction.writer_is_current(
            self._graph_uuid, self._owner, self._fence
        ):
            raise WriterLeaseLostError("The graph writer lease expired.")

    @property
    def fence(self) -> int | None:
        """Return the current fencing token while the lease is held."""
        return self._fence

    async def _renew(self) -> None:
        """Renew the lease until the context exits or its fence is lost.

        A failed renewal is retried on the next interval. The lease counts as lost
        only when no renewal has succeeded for a full TTL.
        """
        last_renewed = time.monotonic()
        while True:
            await asyncio.sleep(self.TTL_SECONDS / 3)
            fence_token = self._fence
            if fence_token is None:
                return
            try:
                renewed = await self._memory_store.write(
                    lambda transaction, token=fence_token: transaction.renew_writer(
                        self._graph_uuid,
                        self._owner,
                        fence=token,
                        ttl=self.TTL_SECONDS,
                    )
                )
            except Exception as error:
                if time.monotonic() - last_renewed >= self.TTL_SECONDS:
                    raise WriterLeaseLostError(
                        "The graph writer lease expired."
                    ) from error
                continue
            if not renewed:
                raise WriterLeaseLostError("The graph writer lease expired.")
            last_renewed = time.monotonic()
