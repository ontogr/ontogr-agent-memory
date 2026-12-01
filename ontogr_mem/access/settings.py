"""Environment settings for the per-caller rate limits."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ontogr_mem.access.rate_limit import READS_PER_MINUTE, WRITES_PER_MINUTE


class AccessSettings(BaseSettings):
    """Rates that a server applies to each caller in its process.

    Environment variables use the ``MEMORY_ACCESS_`` prefix.

    Attributes:
        writes_per_minute: Write calls per caller per minute. Env:
            ``MEMORY_ACCESS_WRITES_PER_MINUTE``.
        reads_per_minute: Read calls per caller per minute. Env:
            ``MEMORY_ACCESS_READS_PER_MINUTE``.
    """

    model_config = SettingsConfigDict(
        env_prefix="MEMORY_ACCESS_",
        env_file=".env",
        extra="ignore",
        frozen=True,
    )

    writes_per_minute: int = Field(default=WRITES_PER_MINUTE, ge=1)
    reads_per_minute: int = Field(default=READS_PER_MINUTE, ge=1)
