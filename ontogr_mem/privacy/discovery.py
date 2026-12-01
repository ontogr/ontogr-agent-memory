"""Derive the identity forms and rows that one person's erasure must change."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

from ontogr_mem.models.common import NameNormalizer
from ontogr_mem.models.privacy import ErasureRow, ErasureRows, ErasureValue


@dataclass(frozen=True, slots=True)
class ErasureDiscovery:
    """The result of discovering one person's recorded data.

    Attributes:
        rows: Stored rows keyed by table name.
        strings: Exact identity forms and longer strings that contain them.
        deleted: Row identifiers to remove, keyed by table name.
        episode_ids: Episodes about or by the person, which are removed.
        rewritten_claims: Kept claims whose episode text names the person.
        texts: Text values read from the rows, for cached-vector cleanup.
        found: Whether the selected entity exists.
    """

    rows: ErasureRows = field(default_factory=dict)
    strings: list[str] = field(default_factory=list)
    deleted: dict[str, list[str]] = field(default_factory=dict)
    episode_ids: list[str] = field(default_factory=list)
    rewritten_claims: list[str] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    found: bool = False

    def deletion_counts(self) -> dict[str, int]:
        """Return counts for nonempty deletion groups."""
        return {
            f"{table}_deleted": len(values)
            for table, values in sorted(self.deleted.items())
            if values
        }


class IdentityDiscovery:
    """Find identity forms from stored records and classify the linked rows."""

    _IDENTIFIER_KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "alias",
            "aliases",
            "email",
            "first_name",
            "full_name",
            "handle",
            "identifier",
            "last_name",
            "name",
            "phone",
            "user_id",
            "username",
        }
    )
    # Developer identifiers of a deleted row. Speakers and actors can name other
    # people, so they are matched by identity form only.
    _IDENTIFIER_COLUMNS: ClassVar[frozenset[str]] = frozenset(
        {"document_id", "key", "source_description", "source_id"}
    )
    _TEXT_COLUMNS: ClassVar[frozenset[str]] = frozenset(
        {
            "actor",
            "attributes",
            "content",
            "conflicts",
            "description",
            "error",
            "fact",
            "metadata",
            "name",
            "op",
            "payload",
            "reason",
            "result",
            "source_description",
            "source_id",
            "summary",
            "template",
            "text",
            "user_id",
            "via",
        }
    )

    def discover(
        self,
        rows: ErasureRows,
        entity_uuid: str,
    ) -> ErasureDiscovery:
        """Build identity forms, deletion sets and scrub strings from stored rows.

        Args:
            rows: Rows read from the memory store, keyed by table name.
            entity_uuid: Entity selected for erasure.

        Returns:
            The discovery result, with ``found`` false when the entity is absent.
        """
        entity = self._one(rows.get("entities", []), entity_uuid)
        if entity is None:
            return ErasureDiscovery()
        forms = self._forms(rows, entity, entity_uuid)
        pattern = self._pattern(forms)
        document_uuids = self._documents(rows, pattern)
        touched = self._episodes(rows, entity_uuid, pattern, document_uuids)
        document_uuids.update(
            str(episode["document_uuid"])
            for episode in rows.get("episodes", [])
            if str(episode["uuid"]) in touched and episode.get("document_uuid")
        )
        person = {entity_uuid}
        if self._is_owner(rows, entity):
            person.update(
                str(row["uuid"])
                for row in rows.get("entities", [])
                if row.get("is_user")
            )
        episode_ids = self._removable(rows, person, pattern, touched, document_uuids)
        deleted = self._deleted(rows, entity_uuid, episode_ids, document_uuids)
        deleted_ids = {uuid for values in deleted.values() for uuid in values}
        strings = sorted(
            {*self._strings(forms, rows, deleted), *deleted_ids},
            key=len,
            reverse=True,
        )
        deleted["lessons"] = self._lessons(rows, deleted, strings)
        texts = self._texts(rows)
        return ErasureDiscovery(
            rows=rows,
            strings=strings,
            deleted=deleted,
            episode_ids=sorted(episode_ids),
            rewritten_claims=sorted(
                str(claim["uuid"])
                for claim in rows.get("claims", [])
                if str(claim["episode_uuid"]) in touched - episode_ids
                and str(claim["uuid"]) not in deleted_ids
            ),
            texts=texts,
            found=True,
        )

    def _one(self, rows: list[ErasureRow], uuid: str) -> ErasureRow | None:
        """Return the row with the given identifier, if present."""
        return next((row for row in rows if row.get("uuid") == uuid), None)

    def _forms(
        self,
        rows: ErasureRows,
        entity: ErasureRow,
        entity_uuid: str,
    ) -> list[str]:
        """Collect the exact forms that identify the person in stored text."""
        forms = {str(entity["name"])}
        forms.update(self._identifier_values(entity.get("attributes")))
        forms.update(self._related_forms(rows, entity_uuid))
        if self._is_owner(rows, entity):
            forms.update(self._user_forms(rows))
        useful = {
            " ".join(value.split())
            for value in forms
            if isinstance(value, str) and len(value.strip()) >= 2
        }
        return sorted(useful, key=len, reverse=True)

    def _is_owner(self, rows: ErasureRows, entity: ErasureRow) -> bool:
        """Report whether the entity stands for the owner of a user graph."""
        if entity.get("is_user"):
            return True
        users = rows.get("users", [])
        if not users:
            return False
        full_name = " ".join(
            part
            for part in (users[0].get("first_name"), users[0].get("last_name"))
            if isinstance(part, str) and part
        )
        owner_names = {
            NameNormalizer.key(name)
            for name in (full_name, users[0].get("user_id"))
            if isinstance(name, str) and name
        }
        return NameNormalizer.key(str(entity["name"])) in owner_names

    def _related_forms(self, rows: ErasureRows, entity_uuid: str) -> set[str]:
        """Read aliases from mentions, report links and merge partners."""
        forms: set[str] = set()
        for mention in rows.get("mentions", []):
            if mention.get("entity_uuid") == entity_uuid:
                forms.add(str(mention["name"]))
        for claim in rows.get("claims", []):
            if entity_uuid in (claim.get("subject_uuid"), claim.get("object_uuid")):
                links = claim.get("via")
                if isinstance(links, list):
                    for link in links:
                        if (
                            isinstance(link, dict)
                            and link.get("node_uuid") == entity_uuid
                        ):
                            forms.add(str(link.get("name", "")))
        for merge in rows.get("merges", []):
            winner, loser = merge.get("winner_uuid"), merge.get("loser_uuid")
            if entity_uuid not in (winner, loser):
                continue
            other = loser if winner == entity_uuid else winner
            alias = self._one(rows.get("entities", []), str(other))
            if alias is not None:
                forms.add(str(alias["name"]))
        return forms

    def _user_forms(self, rows: ErasureRows) -> set[str]:
        """Read identifiers and aliases from the graph's user profile."""
        forms: set[str] = set()
        users = rows.get("users", [])
        if users:
            user = users[0]
            for column in ("user_id", "email", "email_normalized"):
                if user.get(column):
                    forms.add(str(user[column]))
            full_name = " ".join(
                part
                for part in (user.get("first_name"), user.get("last_name"))
                if isinstance(part, str) and part
            )
            if full_name:
                forms.add(full_name)
            elif user.get("first_name"):
                forms.add(str(user["first_name"]))
            elif user.get("last_name"):
                forms.add(str(user["last_name"]))
            forms.update(self._identifier_values(user.get("metadata")))
        return forms

    def _identifier_values(self, raw: ErasureValue) -> list[str]:
        """Read named identity values from a JSON column."""
        if not isinstance(raw, dict):
            return []
        values: list[str] = []
        for key, value in raw.items():
            if str(key).casefold() not in self._IDENTIFIER_KEYS:
                continue
            if isinstance(value, str):
                values.append(value)
            elif isinstance(value, list):
                values.extend(item for item in value if isinstance(item, str))
        return values

    def _pattern(self, forms: list[str]) -> re.Pattern[str] | None:
        """Build a word-bounded matcher for the identity forms."""
        if not forms:
            return None
        return re.compile(
            r"(?<!\w)(?:" + "|".join(re.escape(form) for form in forms) + r")(?!\w)",
            re.IGNORECASE,
        )

    def _documents(
        self,
        rows: ErasureRows,
        pattern: re.Pattern[str] | None,
    ) -> set[str]:
        """Select documents whose title, profile or registry name the person."""
        if pattern is None:
            return set()
        found: set[str] = set()
        for document in rows.get("documents", []):
            values = [
                str(value)
                for value in (
                    document.get("title"),
                    document.get("profile"),
                    document.get("registry"),
                )
                if value is not None
            ]
            if any(pattern.search(value) for value in values):
                found.add(str(document["uuid"]))
        return found

    def _episodes(
        self,
        rows: ErasureRows,
        entity_uuid: str,
        pattern: re.Pattern[str] | None,
        document_uuids: set[str],
    ) -> set[str]:
        """Find episodes about the person, including chunks of erased documents."""
        found = {
            str(mention["episode_uuid"])
            for mention in rows.get("mentions", [])
            if mention.get("entity_uuid") == entity_uuid
        }
        found.update(
            str(episode["uuid"])
            for episode in rows.get("episodes", [])
            if episode.get("document_uuid") in document_uuids
        )
        if pattern is None:
            return found
        for episode in rows.get("episodes", []):
            values = [
                text
                for column, value in episode.items()
                if column in self._TEXT_COLUMNS
                for text in self._nested(value)
            ]
            if any(pattern.search(value) for value in values):
                found.add(str(episode["uuid"]))
        return found

    def _removable(
        self,
        rows: ErasureRows,
        person: set[str],
        pattern: re.Pattern[str] | None,
        touched: set[str],
        document_uuids: set[str],
    ) -> set[str]:
        """Choose the touched episodes to remove rather than rewrite.

        Chunks of erased documents go. An episode that supports a claim about
        other people stays, with the person's identity removed from its text.
        Without such a claim it goes when it is by the person or mentions nobody
        else, and also when all of its claims are about the person.
        """
        claimed: set[str] = set()
        claims_about_others: set[str] = set()
        for claim in rows.get("claims", []):
            episode_uuid = str(claim["episode_uuid"])
            claimed.add(episode_uuid)
            if not person.intersection(
                (claim.get("subject_uuid"), claim.get("object_uuid"))
            ):
                claims_about_others.add(episode_uuid)
        mentions_others = {
            str(mention["episode_uuid"])
            for mention in rows.get("mentions", [])
            if mention.get("entity_uuid") not in person
        }
        removable: set[str] = set()
        for episode in rows.get("episodes", []):
            uuid = str(episode["uuid"])
            if uuid not in touched:
                continue
            if episode.get("document_uuid") in document_uuids:
                removable.add(uuid)
                continue
            if uuid in claims_about_others:
                continue
            speaker = str(episode.get("speaker") or "")
            if (
                uuid in claimed
                or uuid not in mentions_others
                or (pattern is not None and pattern.search(speaker))
            ):
                removable.add(uuid)
        return removable

    def _deleted(
        self,
        rows: ErasureRows,
        entity_uuid: str,
        episode_ids: set[str],
        document_uuids: set[str],
    ) -> dict[str, list[str]]:
        """Choose rows to remove, keeping claims about other people."""
        claims = [
            str(claim["uuid"])
            for claim in rows.get("claims", [])
            if entity_uuid in (claim.get("subject_uuid"), claim.get("object_uuid"))
        ]
        gone_claims = set(claims)
        facts = [
            str(fact["uuid"])
            for fact in rows.get("facts", [])
            if entity_uuid in (fact.get("subject_uuid"), fact.get("object_uuid"))
            or (
                isinstance(support := fact.get("claim_uuids"), list)
                and any(
                    uuid in gone_claims for uuid in support if isinstance(uuid, str)
                )
            )
        ]
        gone_facts = set(facts)
        return {
            "documents": sorted(document_uuids),
            "entities": [entity_uuid],
            "episodes": sorted(episode_ids),
            "claims": claims,
            "facts": facts,
            "mentions": [
                str(row["uuid"])
                for row in rows.get("mentions", [])
                if row.get("entity_uuid") == entity_uuid
                or row.get("episode_uuid") in episode_ids
            ],
            "merges": [
                str(row["uuid"])
                for row in rows.get("merges", [])
                if entity_uuid in (row.get("winner_uuid"), row.get("loser_uuid"))
            ],
            "judgments": [
                str(row["uuid"])
                for row in rows.get("judgments", [])
                if row.get("subject_uuid") == entity_uuid
            ],
            "reviews": [
                str(row["uuid"])
                for row in rows.get("reviews", [])
                if row.get("fact_uuid") in gone_facts
            ],
            "outbox": [],
        }

    def _strings(
        self,
        forms: list[str],
        rows: ErasureRows,
        deleted: dict[str, list[str]],
    ) -> list[str]:
        """Return identity forms and identifiers of rows selected for erasure."""
        found = set(forms)
        for table, uuids in deleted.items():
            gone = set(uuids)
            for row in rows.get(table, []):
                if row.get("uuid") not in gone:
                    continue
                for column in self._IDENTIFIER_COLUMNS:
                    value = row.get(column)
                    # A speaker source names whoever spoke, who may be someone else.
                    if (
                        isinstance(value, str)
                        and len(value.strip()) >= 2
                        and not value.startswith("speaker:")
                    ):
                        found.add(" ".join(value.split()))
                for column in ("attributes", "metadata"):
                    found.update(self._identifier_values(row.get(column)))
        episodes = set(deleted.get("episodes", []))
        task_uuids = {
            str(task["uuid"])
            for task in rows.get("tasks", [])
            if self._task_mentions(task, deleted.get("entities", []), episodes)
        }
        for key_row in rows.get("idempotency_keys", []):
            if key_row.get("task_uuid") in task_uuids and key_row.get("key"):
                found.add(str(key_row["key"]))
        return sorted(found, key=len, reverse=True)

    def _task_mentions(
        self,
        task: ErasureRow,
        entities: list[str],
        episodes: set[str],
    ) -> bool:
        """Report whether a task carries an erased entity or episode."""
        payload = task.get("payload")
        episode_uuid = (
            payload.get("episode_uuid") if isinstance(payload, dict) else None
        )
        if isinstance(episode_uuid, str) and episode_uuid in episodes:
            return True
        encoded = json.dumps(payload, sort_keys=True)
        return any(entity in encoded for entity in entities)

    def _lessons(
        self,
        rows: ErasureRows,
        deleted: dict[str, list[str]],
        strings: list[str],
    ) -> list[str]:
        """Choose lessons that cite an erased episode or entity, or name an identifier.

        A lesson is matched by its cited episodes and entities, and by the word-bounded
        identity strings and identifiers of the erased rows in its text.
        """
        gone = {*deleted.get("episodes", []), *deleted.get("entities", [])}
        pattern = self._pattern(strings)
        found: list[str] = []
        for lesson in rows.get("lessons", []):
            sources = lesson.get("source_uuids")
            cited = isinstance(sources, list) and any(
                source in gone for source in sources
            )
            text = lesson.get("text")
            named = (
                pattern is not None
                and isinstance(text, str)
                and pattern.search(text) is not None
            )
            if cited or named:
                found.append(str(lesson["uuid"]))
        return sorted(found)

    def _texts(self, rows: ErasureRows) -> list[str]:
        """Collect every stored text value so cached vectors can be dropped."""
        found: set[str] = set()
        for values in rows.values():
            for row in values:
                found.update(self._row_strings(row))
        return sorted(found)

    def _row_strings(self, row: Mapping[str, ErasureValue]) -> list[str]:
        """Return the text values of one row, including nested JSON strings."""
        strings: list[str] = []
        for column, value in row.items():
            if column == "table" or value is None:
                continue
            if isinstance(value, (str, list, dict)):
                strings.extend(self._nested(value))
        return strings

    def _nested(self, value: ErasureValue) -> list[str]:
        """Flatten a decoded JSON value into its strings and keys."""
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, Mapping):
            return [
                item
                for key, nested in value.items()
                for item in [str(key), *self._nested(nested)]
            ]
        if isinstance(value, list):
            return [item for nested in value for item in self._nested(nested)]
        return []
