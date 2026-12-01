"""Callers and the grants they hold on each tenant."""

from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from ontogr_mem.models.common import TENANT_PATTERN


class Grant(StrEnum):
    """One permission on one tenant. ``admin`` implies every other grant."""

    READ = "read"
    WRITE = "write"
    FORGET = "forget"
    SHARE = "share"
    EXPORT = "export"
    ADMIN = "admin"


def _check_tenant_key(value: str) -> str:
    """Accept only tenant ids that the client accepts."""
    if not TENANT_PATTERN.fullmatch(value):
        raise ValueError("grant keys must be valid tenant ids")
    return value


TenantKey = Annotated[str, AfterValidator(_check_tenant_key)]


class Principal(BaseModel):
    """A caller with grants on the tenants it may use.

    A tenant without an entry in ``grants`` gives the caller nothing there.

    Attributes:
        id: Stable id of the caller. It is written to the audit log.
        grants: Grants held on each tenant id.
    """

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    grants: dict[TenantKey, frozenset[Grant]] = Field(default_factory=dict)

    def holds(self, tenant: str, grant: Grant) -> bool:
        """Return whether the grant, or admin, is held on the tenant.

        Args:
            tenant: Tenant id to check.
            grant: The grant the operation needs.

        Returns:
            True when the tenant carries the grant or the admin grant.
        """
        held = self.grants.get(tenant, frozenset())
        return grant in held or Grant.ADMIN in held
