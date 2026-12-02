"""Queue write requests so that a retried request returns the first task."""

import hashlib
import json
from typing import Any
from uuid import uuid4

from ontogr_mem.errors import IdempotencyConflictError, InvalidRequestError
from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.models.common import UUIDFactory
from ontogr_mem.models.tasks import Task


class WriteRequest:
    """One write call, identified by its method, arguments and idempotency key.

    Attributes:
        task_uuid: Task identifier, stable across retries that share a key.
        unit_id: The idempotency key, or the task identifier when there is none.
    """

    MAX_KEY_LENGTH = 500

    def __init__(
        self,
        tenant: str,
        method: str,
        arguments: dict[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> None:
        """Describe one request.

        Args:
            tenant: Tenant that owns the key and the task.
            method: Public method being called, such as ``graph.node.add``.
            arguments: JSON serializable arguments, including the graph.
            idempotency_key: Tenant-scoped key that collapses repeated requests.

        Raises:
            InvalidRequestError: The key is empty or too long.
        """
        if idempotency_key is not None and not (
            1 <= len(idempotency_key) <= self.MAX_KEY_LENGTH
        ):
            raise InvalidRequestError(
                "idempotency_key has an invalid length.", "idempotency_key"
            )
        self._tenant = tenant
        self._method = method
        self._idempotency_key = idempotency_key
        canonical = json.dumps(
            {"method": method, "arguments": arguments},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        self._fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self.task_uuid = (
            str(uuid4())
            if idempotency_key is None
            else UUIDFactory.deterministic("task", tenant, method, idempotency_key)
        )
        self.unit_id = idempotency_key or self.task_uuid

    def find_existing(self, transaction: MemoryStoreTransaction) -> Task | None:
        """Reserve the key, or return the task of an earlier identical request.

        A failed earlier task is queued again.

        Args:
            transaction: Write transaction that also inserts the task of a new request.

        Returns:
            The earlier task, or None when this request is new.

        Raises:
            IdempotencyConflictError: The key belongs to a different request.
        """
        if self._idempotency_key is None:
            return None
        reserved = transaction.reserve_idempotency_key(
            self._tenant,
            self._idempotency_key,
            self._method,
            self._fingerprint,
            self.task_uuid,
        )
        if reserved is None:
            return None
        method, fingerprint, task_uuid = reserved
        if method != self._method or fingerprint != self._fingerprint:
            raise IdempotencyConflictError(
                "This idempotency key belongs to another request.",
                "idempotency_key",
            )
        task = transaction.get_task(self._tenant, task_uuid)
        if task is None:
            raise IdempotencyConflictError(
                "The reserved task is missing.", "idempotency_key"
            )
        if task.status == "failed":
            return transaction.requeue_task(self._tenant, task_uuid)
        return task

    def insert_task(
        self,
        transaction: MemoryStoreTransaction,
        graph_uuid: str,
        payload: dict[str, Any],
        *,
        task_type: str | None = None,
    ) -> Task:
        """Queue the task of a new request.

        Args:
            transaction: Write transaction.
            graph_uuid: Graph the task changes.
            payload: JSON serializable input of the task.
            task_type: Task type when it differs from the method name.

        Returns:
            The pending task.
        """
        if transaction.tenant_clear_pending(self._tenant):
            raise InvalidRequestError("The tenant is being cleared.", "tenant")
        return transaction.insert_task(
            self._tenant,
            graph_uuid,
            task_type or self._method,
            payload,
            uuid=self.task_uuid,
        )
