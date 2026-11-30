"""Store tenant-owned context templates."""

from collections.abc import Mapping
from typing import Any

from ontogr_mem.errors import AlreadyExistsError
from ontogr_mem.models.common import Page
from ontogr_mem.models.context import ContextTemplate
from ontogr_mem.relational_store.sql.codecs import TimestampCodec
from ontogr_mem.relational_store.sql.repository import Repository


class TemplateRepository(Repository):
    """Read and write context templates on one database connection."""

    def insert_template(
        self, tenant: str, template: ContextTemplate
    ) -> ContextTemplate:
        """Insert a context template with a tenant-unique name."""
        inserted = self._connection.execute(
            """
            INSERT INTO context_templates (uuid, tenant, name, template, created_at)
            VALUES (?, ?, ?, ?, ?) ON CONFLICT (tenant, name) DO NOTHING
            """,
            (
                template.uuid,
                tenant,
                template.name,
                template.template,
                TimestampCodec.encode(template.created_at),
            ),
        )
        if not inserted.rowcount:
            raise AlreadyExistsError("This template name already exists.", "name")
        return template

    def get_template(self, tenant: str, uuid: str) -> ContextTemplate | None:
        """Read the tenant's template by UUID."""
        return self._one(
            self._template,
            "SELECT * FROM context_templates WHERE tenant = ? AND uuid = ?",
            tenant,
            uuid,
        )

    def list_templates(
        self, tenant: str, *, name: str | None, page_size: int, cursor: str | None
    ) -> Page[ContextTemplate]:
        """List the tenant's templates, newest first."""
        terms = ["tenant = ?"]
        values = [tenant]
        if name is not None:
            terms.append("name = ?")
            values.append(name)
        return self._page(
            self._template,
            "context_templates",
            terms,
            values,
            column="created_at",
            order="desc",
            page_size=page_size,
            cursor=cursor,
        )

    def update_template(
        self, tenant: str, template: ContextTemplate
    ) -> ContextTemplate:
        """Replace a template's name and content within the tenant."""
        try:
            self._connection.execute(
                "UPDATE context_templates SET name = ?, template = ? "
                "WHERE tenant = ? AND uuid = ?",
                (template.name, template.template, tenant, template.uuid),
            )
        except Exception as error:
            if not self._dialect.is_unique_violation(error):
                raise
            raise AlreadyExistsError(
                "This template name already exists.", "name"
            ) from error
        return template

    def delete_template(self, tenant: str, uuid: str) -> bool:
        """Delete a tenant's template and report whether it existed."""
        deleted = self._connection.execute(
            "DELETE FROM context_templates WHERE tenant = ? AND uuid = ?",
            (tenant, uuid),
        )
        return deleted.rowcount == 1

    def _template(self, values: Mapping[str, Any]) -> ContextTemplate:
        return self._record(ContextTemplate, values)
