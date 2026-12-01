"""Settings for one MCP server process."""

import re
from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


TENANT_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,60}")

ALL_TOOLS = (
    "search_memory",
    "search_facts",
    "search_claims",
    "get_entity",
    "list_entities",
    "get_ontology",
    "stale_episodes",
    "get_job",
    "add_memory",
    "write_facts",
    "forget_memory",
    "get_skill",
)


class McpSettings(BaseSettings):
    """Configure one MCP process from MEMORY_MCP_ variables.

    Attributes:
        host: Interface the http transport binds to. Env: MEMORY_MCP_HOST.
        port: Port the http transport binds to. None selects a free port. Env:
            MEMORY_MCP_PORT.
        server_url: URL of a running memory server. Env: MEMORY_MCP_SERVER_URL.
        tenant: Tenant id the server reads and writes. A blank value counts as
            None. Env: MEMORY_MCP_TENANT.
        api_key: Bearer token http clients must send. None disables the check.
            A blank value counts as None. Env: MEMORY_MCP_API_KEY.
        tools: Names of the tools to register. The registration order is fixed. Env:
            MEMORY_MCP_TOOLS as a comma separated list.
        skills_extension: Whether the server advertises the skills extension.
            Env: MEMORY_MCP_SKILLS_EXTENSION.
        ontology: Path to the ontology file used by the server. Env:
            MEMORY_MCP_ONTOLOGY.
    """

    model_config = SettingsConfigDict(
        env_prefix="MEMORY_MCP_", env_file=".env", extra="ignore", frozen=True
    )

    host: str = "127.0.0.1"
    port: int | None = Field(default=None, ge=1, le=65535)
    server_url: str | None = None
    tenant: str | None = None
    api_key: SecretStr | None = None
    tools: Annotated[tuple[str, ...], NoDecode] = ALL_TOOLS
    skills_extension: bool = True
    ontology: Path | None = None

    @field_validator("tenant", mode="before")
    @classmethod
    def _empty_tenant(cls, value: object) -> object:
        """Map a blank tenant to None so a blank variable selects no tenant."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("tenant")
    @classmethod
    def _tenant(cls, value: str | None) -> str | None:
        """Accept an unset tenant or an id of 1 to 60 ASCII letters, digits, - or _."""
        if value is not None and not TENANT_ID_PATTERN.fullmatch(value):
            raise ValueError(
                "use 1 to 60 ASCII letters, digits, hyphens, or underscores"
            )
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_key(cls, value: object) -> object:
        """Map a blank key to None so a blank variable disables the check.

        A SecretStr is checked by its secret text. A key counts as blank when it
        has only whitespace. Any other key is returned unchanged, including one
        with spaces around its text.
        """
        text = value.get_secret_value() if isinstance(value, SecretStr) else value
        if isinstance(text, str) and not text.strip():
            return None
        return value

    @field_validator("ontology", mode="before")
    @classmethod
    def _empty_ontology(cls, value: object) -> object:
        """Map a blank ontology path to None."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("server_url", mode="before")
    @classmethod
    def _empty_server_url(cls, value: object) -> object:
        """Map a blank server URL to None."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("tools", mode="before")
    @classmethod
    def _tools(cls, value: object) -> tuple[str, ...]:
        """Parse the tool list and reject names outside ALL_TOOLS."""
        if isinstance(value, str):
            names = tuple(part.strip() for part in value.split(",") if part.strip())
        elif isinstance(value, (list, tuple)) and all(
            isinstance(item, str) for item in value
        ):
            names = tuple(value)
        else:
            raise ValueError("tools must be a comma list or sequence of names")
        unknown = set(names) - set(ALL_TOOLS)
        if unknown:
            raise ValueError(f"unknown MCP tools: {', '.join(sorted(unknown))}")
        return tuple(dict.fromkeys(names))
