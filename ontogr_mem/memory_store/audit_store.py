"""Port for the hash-chained audit log."""

from typing import Any, Protocol


class AuditStore(Protocol):
    """Append and read audit entries in one transaction."""

    def append_audit(
        self, tenant: str, actor: str, action: str, payload: dict[str, Any]
    ) -> None:
        """Append one entry chained to the last hash in the tenant's log."""

    def list_audit(self, tenant: str) -> list[dict[str, Any]]:
        """Return every audit entry of a tenant in sequence order."""
