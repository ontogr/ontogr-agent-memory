"""Erase document rows that sit outside the memory store's core erasure tables."""

from __future__ import annotations

import json
import re
from typing import Any

from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.privacy.discovery import ErasureDiscovery


class DocumentErasure:
    """Remove documents about an erased person and scrub the ones that remain."""

    def erase(
        self,
        transaction: MemoryStoreTransaction,
        discovery: ErasureDiscovery,
        replacement: str,
    ) -> dict[str, int]:
        """Delete selected document rows and rewrite identity in the survivors.

        Args:
            transaction: Transaction already holding the erasure's memory store changes.
            discovery: Identity forms and row identifiers selected for erasure.
            replacement: Text written in place of each matched identity form.

        Returns:
            Per-table counts of the rows whose text changed.
        """
        rows = discovery.rows.get("documents", [])
        if not rows:
            return {}
        matcher = self._matcher(discovery.strings)
        selected = set(discovery.deleted.get("documents", []))
        graph_uuid = str(rows[0]["graph_uuid"])
        changed = 0
        if matcher is not None:
            for row in rows:
                if row["uuid"] in selected:
                    continue
                document_id = self._scrub(row["document_id"], matcher, replacement)
                title = self._scrub(row.get("title"), matcher, replacement)
                profile = self._scrub_json(row.get("profile"), matcher, replacement)
                registry = self._scrub_json(row.get("registry"), matcher, replacement)
                if (
                    document_id != row["document_id"]
                    or title != row.get("title")
                    or profile != self._decode(row.get("profile"))
                    or registry != self._decode(row.get("registry"))
                ):
                    transaction.update_document_text(
                        str(row["tenant"]),
                        str(row["uuid"]),
                        document_id=document_id,
                        title=title,
                        profile=profile,
                        registry=registry,
                    )
                    changed += 1
        transaction.delete_documents(graph_uuid, sorted(selected))
        return {"documents_scrubbed": changed}

    def _matcher(self, strings: list[str]) -> re.Pattern[str] | None:
        """Build a word-bounded matcher for the recorded identity forms."""
        forms = sorted(
            {" ".join(value.split()) for value in strings if len(value.strip()) >= 2},
            key=len,
            reverse=True,
        )
        if not forms:
            return None
        return re.compile(
            r"(?<!\w)(?:" + "|".join(re.escape(form) for form in forms) + r")(?!\w)",
            re.IGNORECASE,
        )

    def _scrub(self, value: Any, matcher: re.Pattern[str], replacement: str) -> Any:
        """Replace identity forms inside a scalar or nested JSON value."""
        if isinstance(value, str):
            return matcher.sub(replacement, value)
        if isinstance(value, list):
            return [self._scrub(item, matcher, replacement) for item in value]
        if isinstance(value, dict):
            return {
                self._scrub(key, matcher, replacement): self._scrub(
                    item, matcher, replacement
                )
                for key, item in value.items()
            }
        return value

    def _decode(self, raw: Any) -> dict[str, Any]:
        """Decode a stored JSON column, treating missing values as empty."""
        if not isinstance(raw, str):
            return dict(raw) if isinstance(raw, dict) else {}
        try:
            decoded = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return {}
        return decoded if isinstance(decoded, dict) else {}

    def _scrub_json(
        self, raw: Any, matcher: re.Pattern[str], replacement: str
    ) -> dict[str, Any]:
        """Scrub one stored JSON column and return its decoded value."""
        decoded = self._decode(raw)
        scrubbed = self._scrub(decoded, matcher, replacement)
        return scrubbed if isinstance(scrubbed, dict) else decoded
