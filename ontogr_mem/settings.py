"""Read configuration from the environment and the working directory's .env."""

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing_extensions import Self


class MemorySettings(BaseSettings):
    """Configure persistent state for the memory client.

    Attributes:
        data_dir: Directory for default database files. Env: MEMORY_DATA_DIR.
        state_url: SQLite or PostgreSQL database URL. Env: MEMORY_STATE_URL.
        graph_url: FalkorDB connection URL. Env: MEMORY_GRAPH_URL.
        embedding_provider: Embedding adapter. The value "auto" selects no
            provider. Env: MEMORY_EMBEDDING_PROVIDER.
        embedding_model: Model identifier. Env: MEMORY_EMBEDDING_MODEL.
        embedding_base_url: Remote endpoint. Env: MEMORY_EMBEDDING_BASE_URL.
        embedding_api_key: Endpoint credential. Env: MEMORY_EMBEDDING_API_KEY.
        embedding_dimensions: Vector length. Env: MEMORY_EMBEDDING_DIMENSIONS.
        embedding_fastembed_kwargs: Options. Env: MEMORY_EMBEDDING_FASTEMBED_KWARGS.
        embedding_batch_size: Texts per request. Env: MEMORY_EMBEDDING_BATCH_SIZE.
        llm_base_url: Chat endpoint URL. Env: LLM_BASE_URL.
        llm_model: Main model identifier. Env: LLM_MODEL.
        llm_api_key: Chat endpoint credential. Env: LLM_API_KEY.
        llm_small_model: Model identifier for shorter calls. Env: LLM_SMALL_MODEL.
        reranker_model: Optional local cross-encoder. Env: MEMORY_RERANKER_MODEL.
    """

    model_config = SettingsConfigDict(
        env_prefix="MEMORY_", env_file=".env", extra="ignore", populate_by_name=True
    )

    data_dir: Path = Path("~/.ontogr_mem")
    state_url: str = ""

    graph_url: str = "redis://localhost:6379"
    embedding_provider: Literal["fastembed", "endpoint"] | None = None
    embedding_model: str | None = None
    embedding_base_url: str | None = None
    embedding_api_key: SecretStr | None = None
    embedding_dimensions: int | None = Field(default=None, gt=0)
    embedding_fastembed_kwargs: dict[str, Any] | None = None
    embedding_batch_size: int = Field(default=64, gt=0)
    llm_base_url: str | None = Field(default=None, validation_alias="LLM_BASE_URL")
    llm_model: str | None = Field(default=None, validation_alias="LLM_MODEL")
    llm_api_key: SecretStr | None = Field(default=None, validation_alias="LLM_API_KEY")
    llm_small_model: str | None = Field(
        default=None, validation_alias="LLM_SMALL_MODEL"
    )
    reranker_model: str | None = None

    @field_validator("embedding_provider", mode="before")
    @classmethod
    def unset_embedding_provider_for_auto_or_blank(cls, value: object) -> object:
        """Store None for "auto" and blank values so no provider is selected."""
        if isinstance(value, str) and value.strip() in ("", "auto"):
            return None
        return value

    @model_validator(mode="after")
    def resolve_state_path(self) -> Self:
        """Resolve the default database path against the configured directory."""
        self.data_dir = self.data_dir.expanduser()
        if not self.state_url:
            self.state_url = f"sqlite:///{self.data_dir / 'ontogr_mem.sqlite3'}"
        return self
