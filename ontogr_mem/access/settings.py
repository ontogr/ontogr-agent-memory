"""Environment settings for the server's grants and per-caller rate limits."""

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ontogr_mem.access.principal import Grant
from ontogr_mem.access.rate_limit import READS_PER_MINUTE, WRITES_PER_MINUTE


class AccessSettings(BaseSettings):
    """Grants and rates that a server applies in its process.

    Rate variables use the ``MEMORY_ACCESS_`` prefix. The grants variable is
    ``MEMORY_GRANTS`` without a prefix, as it was before the access package.

    Attributes:
        grants: Comma-separated grant names that the server's callers hold.
            Env: ``MEMORY_GRANTS``.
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

    grants: str = Field(default="read,write,forget", validation_alias="MEMORY_GRANTS")
    writes_per_minute: int = Field(default=WRITES_PER_MINUTE, ge=1)
    reads_per_minute: int = Field(default=READS_PER_MINUTE, ge=1)

    @field_validator("grants")
    @classmethod
    def validate_grants(cls, value: str) -> str:
        """Validate and normalize the comma-separated grant names."""
        names = [name.strip() for name in value.split(",")]
        if not names or any(not name for name in names):
            raise ValueError("grants must contain one or more grant names")
        try:
            return ",".join(Grant(name).value for name in names)
        except ValueError as error:
            raise ValueError("grants must be valid Grant values") from error

    def granted(self) -> frozenset[Grant]:
        """Return the grants named by the grants setting."""
        return frozenset(Grant(name) for name in self.grants.split(","))
