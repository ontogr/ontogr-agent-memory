"""Port for reading and writing context templates."""

from typing import Protocol

from ontogr_mem.models.common import Page
from ontogr_mem.models.context import ContextTemplate


class TemplateStore(Protocol):
    """Read and change context templates in one transaction."""

    def insert_template(
        self, tenant: str, template: ContextTemplate
    ) -> ContextTemplate:
        """Insert a context template with a tenant-unique name."""

    def get_template(self, tenant: str, uuid: str) -> ContextTemplate | None:
        """Read the tenant's template by UUID."""

    def list_templates(
        self, tenant: str, *, name: str | None, page_size: int, cursor: str | None
    ) -> Page[ContextTemplate]:
        """List the tenant's templates, newest first."""

    def update_template(
        self, tenant: str, template: ContextTemplate
    ) -> ContextTemplate:
        """Replace a template's name and content within the tenant."""

    def delete_template(self, tenant: str, uuid: str) -> bool:
        """Delete a tenant's template and report whether it existed."""
