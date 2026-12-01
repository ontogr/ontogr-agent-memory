"""Canonical encoding and hashing of audit log entries."""

import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any


class AuditChain:
    """Encode audit entries so that a change to any field breaks the chain."""

    @staticmethod
    def canonical_json(payload: object) -> str:
        """Encode a JSON-compatible value in a stable form."""
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    @classmethod
    def digest(
        cls,
        *,
        seq: int,
        tenant: str,
        actor: str,
        action: str,
        payload: dict[str, Any],
        created_at: str,
        prev_hash: str,
    ) -> str:
        """Return the hash of one entry and the hash of the entry before it."""
        content = {
            "seq": seq,
            "tenant": tenant,
            "actor": actor,
            "action": action,
            "payload": payload,
            "created_at": created_at,
            "prev_hash": prev_hash,
        }
        return hashlib.sha256(cls.canonical_json(content).encode("utf-8")).hexdigest()

    @classmethod
    def verify(cls, entries: Iterable[Mapping[str, Any]]) -> bool:
        """Return whether every entry hashes correctly and links to the one before.

        Args:
            entries: Entries in sequence order, with decoded payloads. The first
                entry must link to the empty previous hash.
        """
        previous_hash = ""
        for entry in entries:
            if entry["prev_hash"] != previous_hash:
                return False
            digest = cls.digest(
                seq=entry["seq"],
                tenant=entry["tenant"],
                actor=entry["actor"],
                action=entry["action"],
                payload=entry["payload"],
                created_at=entry["created_at"],
                prev_hash=entry["prev_hash"],
            )
            if entry["hash"] != digest:
                return False
            previous_hash = digest
        return True
