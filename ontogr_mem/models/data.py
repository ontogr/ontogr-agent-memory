"""Records for tenant statistics, export, audit reads and tenant clearing."""

from typing import Any

from pydantic import BaseModel


TENANT_CLEAR_TASK = "tenant.clear"


class DataStats(BaseModel):
    """Row counts of one tenant.

    Attributes:
        users: Users of the tenant.
        graphs: Standard and user graphs of the tenant.
        episodes: Episodes stored in the tenant's graphs.
        entities: Entities stored in the tenant's graphs.
        claims: Claims stored in the tenant's graphs.
        facts: Facts stored in the tenant's graphs, keyed by status.
        tasks: Task records of the tenant.
    """

    users: int
    graphs: int
    episodes: int
    entities: int
    claims: int
    facts: dict[str, int]
    tasks: int


class AuditEntry(BaseModel):
    """One audit log entry and the hash that seals it.

    Attributes:
        seq: Position in the global audit chain.
        tenant: Tenant the entry was written for.
        actor: Name of the actor that caused the entry.
        action: Action name.
        payload: Structured details of the action.
        created_at: Encoded time the entry was written.
        prev_hash: Hash of the entry before this one in the chain.
        hash: Hash of this entry.
    """

    seq: int
    tenant: str
    actor: str
    action: str
    payload: dict[str, Any]
    created_at: str
    prev_hash: str
    hash: str


class AuditPage(BaseModel):
    """A page of a tenant's audit entries and the state of the hash chain.

    Attributes:
        entries: Entries of the tenant in sequence order.
        next_cursor: Cursor of the following page, or None on the last page.
        chain_valid: Whether every entry of the whole chain hashes correctly and
            links to the entry before it.
    """

    entries: list[AuditEntry]
    next_cursor: str | None
    chain_valid: bool


class ClearPlan(BaseModel):
    """Row counts of a tenant and the token that binds a clear to them.

    Attributes:
        plan_token: Token that ``clear`` accepts while the tenant is unchanged.
        counts: Rows per table that a clear would remove.
    """

    plan_token: str
    counts: dict[str, int]
