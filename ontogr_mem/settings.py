"""Read configuration from the environment and the working directory's .env."""

import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from typing_extensions import Self

from ontogr_mem.paths import data_directory


LlmOutputMode = Literal["tool", "native", "prompted"]
LlmReasoningEffort = Literal["minimal", "low", "medium", "high", "xhigh", "max"]


class MemorySettings(BaseSettings):
    """Configure persistent state for the memory client.

    Attributes:
        data_dir: Per-user data directory, which also holds the default state file
            and the server files. Env: MEMORY_DATA_DIR.
        state_url: SQLite or PostgreSQL database URL. Env: MEMORY_STATE_URL.
        graph_url: Graph store URL. A redis or falkor URL selects FalkorDB, and a
            bolt or neo4j URL selects Neo4j. Env: MEMORY_GRAPH_URL.
        embedding_provider: Embedding adapter. The value "auto" selects no
            provider. Env: MEMORY_EMBEDDING_PROVIDER.
        embedding_model: Model identifier. Env: MEMORY_EMBEDDING_MODEL.
        embedding_base_url: Remote endpoint. Env: MEMORY_EMBEDDING_BASE_URL.
        embedding_api_key: Endpoint credential. Env: MEMORY_EMBEDDING_API_KEY.
        embedding_dimensions: Vector length. Env: MEMORY_EMBEDDING_DIMENSIONS.
        embedding_fastembed_kwargs: Options. Env: MEMORY_EMBEDDING_FASTEMBED_KWARGS.
        embedding_batch_size: Texts per request. Env: MEMORY_EMBEDDING_BATCH_SIZE.
        embedding_requests_per_minute: Endpoint request starts allowed in any
            rolling minute, or unset for no limit.
            Env: MEMORY_EMBEDDING_REQUESTS_PER_MINUTE.
        embedding_breaker_threshold: Consecutive endpoint failures that open the
            circuit, or unset to disable it. Env: MEMORY_EMBEDDING_BREAKER_THRESHOLD.
        embedding_breaker_recovery_s: Seconds an open circuit waits before it
            allows one probe request. Env: MEMORY_EMBEDDING_BREAKER_RECOVERY_S.
        llm_base_url: Chat endpoint URL. Env: LLM_BASE_URL.
        llm_model: Main model identifier. Env: LLM_MODEL.
        llm_api_key: Chat endpoint credential. Env: LLM_API_KEY.
        llm_small_model: Model identifier for shorter calls. Env: LLM_SMALL_MODEL.
        llm_max_output_tokens: Output token cap per request.
            Env: LLM_MAX_OUTPUT_TOKENS.
        llm_timeout_s: Timeout in seconds for each model request.
            Env: LLM_TIMEOUT_S.
        llm_reasoning_effort: Reasoning effort sent with each request.
            Env: LLM_REASONING_EFFORT.
        llm_extra_body: JSON object merged into each request body.
            Env: LLM_EXTRA_BODY.
        llm_output_mode: How structured output is requested: "tool" (tool
            calls, the default), "native" (JSON schema output) or "prompted".
            Env: LLM_OUTPUT_MODE.
        llm_max_concurrency: Model requests in flight across the main and
            small models. Env: LLM_MAX_CONCURRENCY.
        reranker_model: Optional local cross-encoder. Env: MEMORY_RERANKER_MODEL.
    """

    model_config = SettingsConfigDict(
        env_prefix="MEMORY_", env_file=".env", extra="ignore", populate_by_name=True
    )

    data_dir: Path = Field(default_factory=data_directory)
    state_url: str = ""

    graph_url: str = "redis://localhost:6379"
    embedding_provider: Literal["fastembed", "endpoint"] | None = None
    embedding_model: str | None = None
    embedding_base_url: str | None = None
    embedding_api_key: SecretStr | None = None
    embedding_dimensions: int | None = Field(default=None, gt=0)
    embedding_fastembed_kwargs: dict[str, Any] | None = None
    embedding_batch_size: int = Field(default=64, gt=0)
    embedding_requests_per_minute: int | None = Field(default=None, gt=0)
    embedding_breaker_threshold: int | None = Field(default=None, gt=0)
    embedding_breaker_recovery_s: float = Field(default=30.0, gt=0)
    llm_base_url: str | None = Field(default=None, validation_alias="LLM_BASE_URL")
    llm_model: str | None = Field(default=None, validation_alias="LLM_MODEL")
    llm_api_key: SecretStr | None = Field(default=None, validation_alias="LLM_API_KEY")
    llm_small_model: str | None = Field(
        default=None, validation_alias="LLM_SMALL_MODEL"
    )
    llm_max_output_tokens: int | None = Field(
        default=None, gt=0, validation_alias="LLM_MAX_OUTPUT_TOKENS"
    )
    llm_timeout_s: float | None = Field(
        default=None, gt=0, validation_alias="LLM_TIMEOUT_S"
    )
    llm_reasoning_effort: LlmReasoningEffort | None = Field(
        default=None, validation_alias="LLM_REASONING_EFFORT"
    )
    llm_extra_body: Annotated[dict[str, Any] | None, NoDecode] = Field(
        default=None, validation_alias="LLM_EXTRA_BODY"
    )
    llm_output_mode: LlmOutputMode = Field(
        default="tool", validation_alias="LLM_OUTPUT_MODE"
    )
    llm_max_concurrency: int | None = Field(
        default=None, gt=0, validation_alias="LLM_MAX_CONCURRENCY"
    )
    reranker_model: str | None = None

    @field_validator("embedding_provider", mode="before")
    @classmethod
    def unset_embedding_provider_for_auto_or_blank(cls, value: object) -> object:
        """Store None for "auto" and blank values so no provider is selected."""
        if isinstance(value, str) and value.strip() in ("", "auto"):
            return None
        return value

    @field_validator(
        "embedding_requests_per_minute",
        "embedding_breaker_threshold",
        mode="before",
    )
    @classmethod
    def unset_embedding_protection_blank_values(cls, value: object) -> object:
        """Store None for blank strings so the optional protection is off."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "llm_max_output_tokens",
        "llm_timeout_s",
        "llm_reasoning_effort",
        "llm_max_concurrency",
        mode="before",
    )
    @classmethod
    def unset_llm_blank_values(cls, value: object) -> object:
        """Store None for blank strings so the optional LLM setting is unset."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("llm_output_mode", mode="before")
    @classmethod
    def default_blank_llm_output_mode(cls, value: object) -> object:
        """Use tool-call output when the environment value is blank."""
        if isinstance(value, str) and not value.strip():
            return "tool"
        return value

    @field_validator("llm_extra_body", mode="before")
    @classmethod
    def decode_llm_extra_body(cls, value: object) -> object:
        """Decode the JSON object from the environment; blank means unset."""
        if not isinstance(value, str):
            return value
        if not value.strip():
            return None
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("LLM_EXTRA_BODY must be a JSON object") from error
        if not isinstance(decoded, dict):
            raise ValueError("LLM_EXTRA_BODY must be a JSON object")
        return decoded

    @model_validator(mode="after")
    def resolve_state_path(self) -> Self:
        """Resolve the default database path against the configured directory."""
        self.data_dir = self.data_dir.expanduser()
        if not self.state_url:
            self.state_url = f"sqlite:///{self.data_dir / 'ontogr_mem.sqlite3'}"
        return self
