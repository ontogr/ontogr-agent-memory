"""Locate the FalkorDB instance used by integration tests."""

import os


def falkordb_url() -> str:
    """Return the configured integration graph URL."""
    return os.environ.get("INTEGRATION_FALKORDB_URL", "redis://localhost:16379")
