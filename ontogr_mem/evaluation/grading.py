"""Compare the values a gold case saved with its expectations."""

import re
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from typing import Any, ClassVar

from pydantic import BaseModel

from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.ontology import EdgeType, EntityProperty, EntityType
from ontogr_mem.models.policy import AuthorityPolicy


_DATE_PREFIX = re.compile(r"\d{4}(-\d{2})?")


class SavedValues:
    """Values a case saved from its client calls, addressed by dotted paths."""

    _MODEL_TYPES: ClassVar[dict[str, type[BaseModel]]] = {
        model.__name__: model
        for model in (
            AuthorityPolicy,
            EdgeNodeRef,
            EdgeType,
            EntityProperty,
            EntityType,
        )
    }

    def __init__(self) -> None:
        """Start with nothing saved."""
        self._values: dict[str, Any] = {}

    def save(self, target: str | dict[str, str], result: Any) -> None:
        """Save a call result under one name, or parts of it under several aliases.

        Args:
            target: A name, or a mapping of alias to a path inside the result. An
                empty path stands for the whole result.
            result: Value returned by the client.
        """
        if isinstance(target, str):
            self._values[target] = result
            return
        for alias, path in target.items():
            self._values[alias] = result if path == "" else self.read(path, result)

    def get(self, path: str) -> Any:
        """Read a saved value, matching the longest saved alias first."""
        components = path.split(".")
        for length in range(len(components), 0, -1):
            alias = ".".join(components[:length])
            if alias in self._values:
                return self._follow(self._values[alias], components[length:])
        return self._follow(self._values, components)

    def read(self, path: str, value: Any) -> Any:
        """Follow a dotted path through attributes, mapping keys and list indexes."""
        return self._follow(value, path.split("."))

    def resolve(self, value: Any) -> Any:
        """Replace ``$path`` references, encoded timestamps and public models.

        A mapping with a ``$model`` key becomes that public input model.
        """
        if isinstance(value, str) and value.startswith("$"):
            return self.get(value[1:])
        if isinstance(value, dict):
            if set(value) == {"datetime"}:
                return datetime.fromisoformat(str(value["datetime"]))
            if "$model" in value:
                model = self._MODEL_TYPES[str(value["$model"])]
                return model.model_validate(
                    {
                        key: self.resolve(item)
                        for key, item in value.items()
                        if key != "$model"
                    }
                )
            return {key: self.resolve(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.resolve(item) for item in value]
        return value

    def _follow(self, current: Any, components: Sequence[str]) -> Any:
        for component in components:
            if isinstance(current, dict):
                current = current[component]
            elif component.isdecimal() and isinstance(current, (list, tuple)):
                current = current[int(component)]
            else:
                current = getattr(current, component)
        return current


class ExpectationGrader:
    """Grade one check of a gold case against the saved values."""

    def __init__(self, saved: SavedValues) -> None:
        """Grade against one case's saved values."""
        self._saved = saved

    def grade(self, check: dict[str, Any]) -> list[str]:
        """Return a description of every mismatch of one check.

        Args:
            check: A ``path`` and one expectation: ``equals``, ``equals_saved``,
                ``contains``, ``exists``, ``length``, ``rows``, ``contains_match``,
                ``absent_match``, ``match_count``, ``prefixes`` or ``max_length``.

        Returns:
            Mismatch descriptions, empty when the check holds.

        Raises:
            ValueError: The check names no known expectation.
        """
        expectations: dict[str, Callable[[Any, Any], list[str]]] = {
            "equals": self._equals,
            "equals_saved": self._equals_saved,
            "contains": self._contains,
            "exists": self._exists,
            "length": self._length,
            "rows": self._missing_rows,
            "contains_match": self._contains_match,
            "absent_match": self._absent_match,
            "match_count": self._match_count,
            "prefixes": self._prefixes,
            "max_length": self._max_length,
        }
        path = str(check["path"])
        label = str(check.get("name", path))
        try:
            actual = self._saved.get(path)
        except (KeyError, AttributeError, IndexError):
            if check.get("exists") is not False:
                return [f"{label}: missing saved value {path}"]
            actual = None
        for name, compare in expectations.items():
            if name not in check:
                continue
            if actual is None and name in ("contains", "length"):
                return [f"{label}: expected {name}, got no value"]
            return [f"{label}: {problem}" for problem in compare(actual, check[name])]
        raise ValueError(f"{label}: the check states no known expectation")

    def _equals(self, actual: Any, wanted: Any) -> list[str]:
        expected = self._saved.resolve(wanted)
        return [] if actual == expected else [f"expected {expected!r}, got {actual!r}"]

    def _equals_saved(self, actual: Any, saved_path: str) -> list[str]:
        expected = self._saved.get(saved_path)
        if actual == expected:
            return []
        return [f"expected saved {expected!r}, got {actual!r}"]

    def _contains(self, actual: Any, wanted: Any) -> list[str]:
        expected = self._saved.resolve(wanted)
        return [] if expected in actual else [f"expected {expected!r} in {actual!r}"]

    def _exists(self, actual: Any, wanted: bool) -> list[str]:
        if (actual is not None) == wanted:
            return []
        return [f"expected exists={wanted}, got {actual!r}"]

    def _length(self, actual: Any, wanted: int) -> list[str]:
        if len(actual) == wanted:
            return []
        return [f"expected length {wanted}, got {len(actual)}"]

    def _contains_match(self, actual: Any, wanted: dict[str, Any]) -> list[str]:
        fields = self._saved.resolve(wanted)
        if any(self._matches(item, fields) for item in self._items(actual)):
            return []
        return [f"no item matches {fields!r}"]

    def _absent_match(self, actual: Any, wanted: dict[str, Any]) -> list[str]:
        fields = self._saved.resolve(wanted)
        if not any(self._matches(item, fields) for item in self._items(actual)):
            return []
        return [f"an item matches {fields!r}"]

    def _match_count(self, actual: Any, wanted: dict[str, Any]) -> list[str]:
        fields = self._saved.resolve(wanted["fields"])
        count = sum(self._matches(item, fields) for item in self._items(actual))
        if count == wanted["count"]:
            return []
        return [f"expected {wanted['count']} matches, got {count}"]

    def _prefixes(self, actual: Any, wanted: Sequence[str]) -> list[str]:
        contents = [self._content(item) for item in actual]
        if len(contents) != len(wanted):
            return [f"expected {len(wanted)} items, got {len(contents)}"]
        return [
            f"item {index}: expected prefix {prefix!r}, got {content!r}"
            for index, (content, prefix) in enumerate(
                zip(contents, wanted, strict=True)
            )
            if not content.lstrip().startswith(prefix.strip())
        ]

    def _max_length(self, actual: Any, wanted: int) -> list[str]:
        return [
            f"item {index}: expected at most {wanted} characters, got {length}"
            for index, length in enumerate(len(self._content(item)) for item in actual)
            if length > wanted
        ]

    def _content(self, item: Any) -> str:
        return getattr(item, "content", item)

    def _missing_rows(
        self, values: Any, expected: Sequence[dict[str, Any]]
    ) -> list[str]:
        """Match each expected row against one distinct item of a saved list."""
        if not isinstance(values, (list, tuple)):
            return [f"expected a list of rows, got {values!r}"]
        remaining = list(values)
        problems: list[str] = []
        for row in expected:
            for index, value in enumerate(remaining):
                if all(
                    self._saved.read(field, value) == want
                    for field, want in row.items()
                ):
                    remaining.pop(index)
                    break
            else:
                problems.append(f"missing row {row!r}")
        return problems

    def _items(self, value: Any) -> list[Any]:
        """Return the records of a saved page or sequence."""
        if isinstance(value, (list, tuple)):
            return list(value)
        if hasattr(value, "items") and not callable(value.items):
            return list(value.items)
        return []

    def _matches(self, item: Any, fields: dict[str, Any]) -> bool:
        """Report whether one record satisfies every expected field."""
        for key, expected in fields.items():
            if key == "active":
                actual = (
                    getattr(item, "invalid_at", None) is None
                    and getattr(item, "expired_at", None) is None
                )
                if actual != expected:
                    return False
                continue
            if key == "type":
                labels = getattr(item, "labels", [])
                if not any(
                    isinstance(label, str) and label.casefold() == expected.casefold()
                    for label in labels
                ):
                    return False
                continue
            actual = self._saved.read(key, item)
            if not self._field_matches(actual, expected):
                return False
        return True

    def _field_matches(self, actual: Any, expected: Any) -> bool:
        """Compare one field with a literal, date, precision or list constraint."""
        if isinstance(expected, dict):
            return self._constraint_matches(actual, expected)
        if expected is None:
            return actual is None
        if isinstance(expected, datetime):
            if expected.tzinfo is None:
                expected = expected.replace(tzinfo=UTC)
            return actual == expected
        if isinstance(expected, date):
            return (
                actual.date() == expected
                if isinstance(actual, datetime)
                else actual == expected
            )
        if isinstance(expected, str) and _DATE_PREFIX.fullmatch(expected):
            return isinstance(actual, datetime) and actual.isoformat().startswith(
                expected
            )
        return actual == expected

    def _constraint_matches(self, actual: Any, expected: dict[str, Any]) -> bool:
        """Compare one field with an encoded date, text, size or name constraint."""
        constraints: dict[str, Callable[[Any, Any], bool]] = {
            "date": lambda value, _: self._date_matches(value, expected),
            "null_or_prefix": lambda value, prefix: (
                value is None
                or (
                    isinstance(value, datetime) and value.isoformat().startswith(prefix)
                )
            ),
            "contains": lambda value, part: (
                isinstance(value, (list, tuple, str)) and part in value
            ),
            "icontains": lambda value, part: (
                isinstance(value, str) and part.casefold() in value.casefold()
            ),
            "length": lambda value, size: (
                hasattr(value, "__len__") and len(value) == size
            ),
            "names": lambda value, names: self._names(value) == list(names),
            "names_contain": lambda value, name: name in self._names(value),
        }
        return any(
            matches(actual, expected[key])
            for key, matches in constraints.items()
            if key in expected
        )

    def _names(self, value: Any) -> list[Any]:
        if not isinstance(value, (list, tuple)):
            return []
        return [getattr(item, "name", item) for item in value]

    def _date_matches(self, actual: Any, expected: dict[str, Any]) -> bool:
        """Compare a recorded time with the stated date and precision."""
        moment = datetime.fromisoformat(str(expected["date"]).replace("Z", "+00:00"))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        if not isinstance(actual, datetime):
            return False
        tolerance = expected.get("tolerance_days")
        if tolerance is not None:
            return abs((actual - moment).days) <= int(tolerance)
        if expected.get("precision") == "day":
            return actual.date() == moment.date()
        return actual == moment
