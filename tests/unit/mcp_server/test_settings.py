"""Settings for the MCP server, read from MEMORY_MCP_ variables."""

from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from ontogr_mem.mcp_server.settings import McpSettings


MCP_ENV_NAMES = (
    "MEMORY_MCP_HOST",
    "MEMORY_MCP_PORT",
    "MEMORY_MCP_TENANT",
    "MEMORY_MCP_API_KEY",
    "MEMORY_MCP_TOOLS",
    "MEMORY_MCP_SKILLS_EXTENSION",
    "MEMORY_MCP_ONTOLOGY",
)

DEFAULT_TOOLS = (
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


@pytest.fixture(autouse=True)
def clear_mcp_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset the MEMORY_MCP_ variables before each test."""
    for name in MCP_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


class TestMcpSettings:
    """Values and validation rules for the MCP server settings."""

    def test_defaults_leave_tenant_and_server_endpoint_unset(self):
        """Without variables, tenant and endpoint values remain optional."""
        settings = McpSettings(_env_file=None)

        assert settings.host == "127.0.0.1"
        assert settings.port is None
        assert settings.server_url is None
        assert settings.tenant is None
        assert settings.api_key is None
        assert settings.tools == DEFAULT_TOOLS
        assert settings.skills_extension is True

    def test_reads_ontology_path_from_environment(self, monkeypatch):
        """The ontology environment variable is parsed as a path."""
        monkeypatch.setenv("MEMORY_MCP_ONTOLOGY", "/tmp/o.yaml")

        settings = McpSettings(_env_file=None)

        assert settings.ontology == Path("/tmp/o.yaml")

    def test_empty_ontology_environment_value_is_none(self, monkeypatch):
        """An empty ontology environment value means no configured path."""
        monkeypatch.setenv("MEMORY_MCP_ONTOLOGY", "")

        settings = McpSettings(_env_file=None)

        assert settings.ontology is None

    @pytest.mark.parametrize("tenant", ["", "   "])
    def test_blank_tenant_environment_value_is_none(self, monkeypatch, tenant):
        """A blank tenant variable, as a plugin passes by default, means no tenant."""
        monkeypatch.setenv("MEMORY_MCP_TENANT", tenant)

        settings = McpSettings(_env_file=None)

        assert settings.tenant is None

    def test_reads_server_url_port_and_optional_tenant(self, monkeypatch):
        """Endpoint and tenant configuration are read from the environment."""
        monkeypatch.setenv("MEMORY_MCP_SERVER_URL", "http://localhost:9000")
        monkeypatch.setenv("MEMORY_MCP_PORT", "9000")
        monkeypatch.setenv("MEMORY_MCP_TENANT", "team-a")

        settings = McpSettings(_env_file=None)

        assert settings.server_url == "http://localhost:9000"
        assert settings.port == 9000
        assert settings.tenant == "team-a"

    @pytest.mark.parametrize("port", ["0", "70000"])
    def test_rejects_port_outside_one_to_65535(self, monkeypatch, port):
        """Ports must be between 1 and 65535 inclusive."""
        monkeypatch.setenv("MEMORY_MCP_PORT", port)

        with pytest.raises(ValidationError):
            McpSettings(_env_file=None)

    @pytest.mark.parametrize("tenant", ["a.b", "x" * 61])
    def test_rejects_tenant_ids_that_tenant_rules_refuse(self, monkeypatch, tenant):
        """Tenant ids use the same rules as validate_tenant_id."""
        monkeypatch.setenv("MEMORY_MCP_TENANT", tenant)

        with pytest.raises(ValidationError):
            McpSettings(_env_file=None)

    def test_parses_comma_separated_tools_and_trims_whitespace(self, monkeypatch):
        """Spaces around each comma separated name are ignored."""
        monkeypatch.setenv("MEMORY_MCP_TOOLS", "search_memory, get_entity")

        settings = McpSettings(_env_file=None)

        assert settings.tools == ("search_memory", "get_entity")

    def test_removes_duplicate_tool_names_keeping_first_order(self, monkeypatch):
        """A repeated tool name is listed once, at its first position."""
        monkeypatch.setenv("MEMORY_MCP_TOOLS", "get_entity,search_memory,get_entity")

        settings = McpSettings(_env_file=None)

        assert settings.tools == ("get_entity", "search_memory")

    def test_empty_tools_variable_enables_no_tools(self, monkeypatch):
        """An empty MEMORY_MCP_TOOLS value gives an empty tuple."""
        monkeypatch.setenv("MEMORY_MCP_TOOLS", "")

        settings = McpSettings(_env_file=None)

        assert settings.tools == ()

    def test_constructor_accepts_an_empty_tools_tuple(self):
        """Passing tools=() directly enables no tools."""
        settings = McpSettings(_env_file=None, tools=())

        assert settings.tools == ()

    def test_rejects_unknown_tool_and_names_it_in_the_error(self, monkeypatch):
        """The validation message includes the unknown tool name."""
        monkeypatch.setenv("MEMORY_MCP_TOOLS", "search_memory,drop_database")

        with pytest.raises(ValidationError) as excinfo:
            McpSettings(_env_file=None)

        assert "drop_database" in excinfo.value.errors()[0]["msg"]

    def test_blank_api_key_is_treated_as_unset(self, monkeypatch):
        """An empty MEMORY_MCP_API_KEY means no bearer token is required."""
        monkeypatch.setenv("MEMORY_MCP_API_KEY", "")

        settings = McpSettings(_env_file=None)

        assert settings.api_key is None

    @pytest.mark.parametrize("blank_key", [SecretStr(""), "   "])
    def test_blank_api_key_argument_is_treated_as_unset(self, blank_key):
        """An empty or whitespace-only key passed to the constructor is None."""
        settings = McpSettings(_env_file=None, api_key=blank_key)

        assert settings.api_key is None

    def test_whitespace_only_api_key_variable_is_treated_as_unset(self, monkeypatch):
        """A key variable that holds only spaces means no bearer token is required."""
        monkeypatch.setenv("MEMORY_MCP_API_KEY", "  ")

        settings = McpSettings(_env_file=None)

        assert settings.api_key is None

    @pytest.mark.parametrize("key", ["s3cret", " key "])
    def test_non_blank_api_key_is_kept_unchanged(self, monkeypatch, key):
        """A key that has text is kept as written, including its outer spaces."""
        monkeypatch.setenv("MEMORY_MCP_API_KEY", key)

        settings = McpSettings(_env_file=None)

        assert isinstance(settings.api_key, SecretStr)
        assert settings.api_key.get_secret_value() == key

    def test_api_key_is_secret_and_absent_from_repr(self, monkeypatch):
        """The key is stored as SecretStr and repr does not reveal it."""
        monkeypatch.setenv("MEMORY_MCP_API_KEY", "sentinel-key")

        settings = McpSettings(_env_file=None)

        assert isinstance(settings.api_key, SecretStr)
        assert settings.api_key.get_secret_value() == "sentinel-key"
        assert "sentinel-key" not in repr(settings)

    def test_skills_extension_can_be_disabled(self, monkeypatch):
        """MEMORY_MCP_SKILLS_EXTENSION=false turns the skills extension off."""
        monkeypatch.setenv("MEMORY_MCP_SKILLS_EXTENSION", "false")

        settings = McpSettings(_env_file=None)

        assert settings.skills_extension is False
