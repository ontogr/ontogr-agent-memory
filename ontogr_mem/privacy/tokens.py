"""Build and parse stateless erasure plan tokens."""

import hashlib
import json

from ontogr_mem.errors import InvalidRequestError


class ErasureTokenFactory:
    """Create version-bound tokens for erasure plans."""

    def create(
        self, graph_uuid: str, node_uuid: str, version: int, counts: dict[str, int]
    ) -> str:
        """Serialize plan identity, memory store version and a digest of its counts."""
        canonical = json.dumps(counts, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        return f"{graph_uuid}:{node_uuid}:{version}:{digest}"

    def parse(self, token: str) -> tuple[str, str, int, str]:
        """Return the graph, node, version and count digest from a token."""
        try:
            graph_uuid, node_uuid, version, digest = token.split(":", 3)
            return graph_uuid, node_uuid, int(version), digest
        except (ValueError, AttributeError) as error:
            raise InvalidRequestError(
                "Invalid erasure plan token.", "plan_token"
            ) from error
