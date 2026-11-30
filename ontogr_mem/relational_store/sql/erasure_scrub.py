"""Rewrite stored text and reseal the audit chain after an erasure."""

import json
import re
from collections.abc import Mapping
from typing import Any, Callable

from ontogr_mem.governance.audit import AuditChain
from ontogr_mem.relational_store.sql.dialect import SqlDialect
from ontogr_mem.relational_store.sql.erasure_columns import (
    ERASURE_TABLES,
    JSON_COLUMNS,
)


class ErasureTextScrubber:
    """Replace recorded identity text on one transaction."""

    _connection: Any
    _dialect: SqlDialect
    append_audit: Callable[..., None]

    def _matcher(self, strings: list[str]) -> re.Pattern[str] | None:
        """Build a word-bounded matcher for exact stored strings."""
        forms = sorted(
            {" ".join(item.split()) for item in strings if len(item.strip()) >= 2},
            key=len,
            reverse=True,
        )
        if not forms:
            return None
        return re.compile(
            r"(?<!\w)(?:" + "|".join(re.escape(item) for item in forms) + r")(?!\w)",
            re.IGNORECASE,
        )

    def _scrub_value(
        self, value: Any, matcher: re.Pattern[str], replacement: str
    ) -> Any:
        """Replace matching strings inside a scalar, list or mapping."""
        if isinstance(value, str):
            return matcher.sub(replacement, value)
        if isinstance(value, list):
            return [self._scrub_value(item, matcher, replacement) for item in value]
        if isinstance(value, dict):
            return {
                self._scrub_value(key, matcher, replacement): self._scrub_value(
                    item, matcher, replacement
                )
                for key, item in value.items()
            }
        return value

    def scrub_records(
        self,
        graph_uuid: str,
        strings: list[str],
        replacement: str,
        *,
        dry_run: bool = False,
    ) -> dict[str, int]:
        """Rewrite graph and tenant text columns and count changed rows."""
        matcher = self._matcher(strings)
        if matcher is None:
            return {}
        changed: dict[str, int] = {}
        graph = self._connection.execute(
            "SELECT tenant FROM graphs WHERE uuid=?", (graph_uuid,)
        ).fetchone()
        for table, spec in ERASURE_TABLES.items():
            scope = spec.scrub_scope
            if scope is None or (scope == "tenant" and graph is None):
                continue
            value = graph["tenant"] if scope == "tenant" else graph_uuid
            selected = spec.text
            for row in self._rows(table, scope, selected, value):
                updates = self._updates(row, selected, matcher, replacement)
                if not updates:
                    continue
                changed[table] = changed.get(table, 0) + 1
                if not dry_run:
                    assignments = ", ".join(f"{column}=?" for column in updates)
                    key_columns = self._dialect.row_identifier(table)
                    row_identifier = " AND ".join(
                        f"{column} = ?" for column in key_columns
                    )
                    key_values = tuple(
                        row[f"_row_id_{index}"] for index in range(len(key_columns))
                    )
                    self._connection.execute(
                        f"UPDATE {table} SET {assignments} WHERE {row_identifier}",
                        (*updates.values(), *key_values),
                    )
        return changed

    def rewrite_audit(
        self,
        tenant: str,
        replacements: dict[str, str],
        *,
        actor: str,
        plan_token: str,
        event: dict[str, Any] | None = None,
    ) -> int:
        """Replace audit identities and reseal the chain from the first change."""
        matcher = self._matcher(list(replacements))
        rows = self._connection.execute(
            "SELECT * FROM audit_log WHERE tenant=? ORDER BY seq", (tenant,)
        ).fetchall()
        token = next(iter(replacements.values()), "[erased]")
        payload_event = event or {"erasure": plan_token}
        if matcher is None or not rows:
            self.append_audit(tenant, actor, "erasure_rewrite", payload_event)
            return 0
        changed = {
            index: (
                matcher.sub(
                    lambda match: replacements.get(match.group(0).casefold(), token),
                    row["payload"],
                ),
                matcher.sub(token, row["actor"]),
            )
            for index, row in enumerate(rows)
            if matcher.search(row["payload"]) or matcher.search(row["actor"])
        }
        if not changed:
            self.append_audit(tenant, actor, "erasure_rewrite", payload_event)
            return 0
        self._reseqment(rows, changed)
        self.append_audit(tenant, actor, "erasure_rewrite", payload_event)
        return len(changed)

    def _reseqment(
        self,
        rows: list[Any],
        changed: dict[int, tuple[str, str]],
    ) -> None:
        """Update the changed audit rows and every hash that follows them."""
        first = min(changed)
        previous = rows[first - 1]["hash"] if first else ""
        for index in range(first, len(rows)):
            row = rows[index]
            payload, actor = changed.get(index, (row["payload"], row["actor"]))
            digest = AuditChain.digest(
                seq=row["seq"],
                tenant=row["tenant"],
                actor=actor,
                action=row["action"],
                payload=json.loads(payload),
                created_at=row["created_at"],
                prev_hash=previous,
            )
            self._connection.execute(
                "UPDATE audit_log SET actor=?, payload=?, prev_hash=?, hash=? "
                "WHERE seq=?",
                (actor, payload, previous, digest, row["seq"]),
            )
            previous = digest

    def _rows(
        self, table: str, scope: str, columns: tuple[str, ...], value: str
    ) -> list[Mapping[str, Any]]:
        """Select the rows and columns to inspect."""
        key_columns = self._dialect.row_identifier(table)
        key_select = ", ".join(
            f"{column} AS _row_id_{index}" for index, column in enumerate(key_columns)
        )
        return self._connection.execute(
            f"SELECT {key_select}, {', '.join(columns)} FROM {table} WHERE {scope} = ?",
            (value,),
        ).fetchall()

    def _updates(
        self,
        row: Mapping[str, Any],
        columns: tuple[str, ...],
        matcher: re.Pattern[str],
        replacement: str,
    ) -> dict[str, str]:
        """Build the changed columns of one row."""
        updates: dict[str, str] = {}
        for column in columns:
            original = row[column]
            if original is None:
                continue
            encoded = self._encode(original, column, matcher, replacement)
            if encoded != original:
                updates[column] = encoded
        return updates

    def _encode(
        self, original: str, column: str, matcher: re.Pattern[str], replacement: str
    ) -> str:
        """Rewrite one column, decoding JSON columns first."""
        if column not in JSON_COLUMNS:
            return matcher.sub(replacement, original)
        try:
            parsed = json.loads(original)
        except (TypeError, json.JSONDecodeError):
            return matcher.sub(replacement, original)
        updated = self._scrub_value(parsed, matcher, replacement)
        return json.dumps(updated, sort_keys=True, separators=(",", ":"))
