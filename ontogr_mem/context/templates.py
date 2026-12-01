"""Parsing and validation of context template text."""

import re
from dataclasses import dataclass
from typing import Literal

from ontogr_mem.errors import InvalidRequestError


_MAX_TEMPLATE_CHARACTERS = 1200
_MAX_LIMIT = 1000
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

VariableName = Literal["edges", "entities", "episodes", "user_summary"]


@dataclass(frozen=True, slots=True)
class TextSegment:
    """Literal template text between variables.

    Attributes:
        text: Text kept exactly as written in the template.
    """

    text: str


@dataclass(frozen=True, slots=True)
class VariableSegment:
    """A `%{name key=value ...}` variable in a template.

    Attributes:
        name: Data scope to render.
        limit: Maximum item count, or None when the variable omits it.
        types: Edge predicates or entity labels to keep, or None for all.
        include_attributes: Whether to render attributes, or None when the
            variable does not accept the parameter.
    """

    name: VariableName
    limit: int | None = None
    types: tuple[str, ...] | None = None
    include_attributes: bool | None = None


Segment = TextSegment | VariableSegment


class ContextTemplateParser:
    """Parse and validate context template text."""

    def parse_template(self, text: str) -> list[Segment]:
        """Split template text into literal and variable segments.

        Validation rejects text longer than 1200 characters, unsupported
        variables, and parameters that a variable does not accept. It also
        rejects repeated parameters and malformed `limit`, `types` and
        `include_attributes` values.

        Args:
            text: Template text to parse.

        Returns:
            Segments in template order, with adjacent literal runs merged.

        Raises:
            InvalidRequestError: `param` is `template` when the text is invalid.
        """
        if len(text) > _MAX_TEMPLATE_CHARACTERS:
            raise self._invalid("A template holds at most 1200 characters")

        segments: list[Segment] = []
        position = 0
        while True:
            start = text.find("%{", position)
            if start == -1:
                if position < len(text):
                    segments.append(TextSegment(text=text[position:]))
                break
            if start > position:
                segments.append(TextSegment(text=text[position:start]))
            end = text.find("}", start + 2)
            if end == -1:
                raise self._invalid("An unclosed variable must end with }")
            segments.append(self._parse_variable(text[start + 2 : end]))
            position = end + 1
        return segments

    def _invalid(self, message: str) -> InvalidRequestError:
        return InvalidRequestError(message, param="template")

    def _parse_variable(self, body: str) -> VariableSegment:
        tokens = self._split_parameters(body)
        if not tokens:
            raise self._invalid("A variable needs a name")
        name = tokens[0]
        match name:
            case "edges" | "entities":
                allowed = {"limit", "types", "include_attributes"}
            case "episodes":
                allowed = {"limit"}
            case "user_summary":
                allowed = set()
            case _:
                raise self._invalid(f"Unsupported template variable: {name}")

        limit, types, include_attributes = self._parse_parameters(
            tokens[1:], allowed, name
        )
        return VariableSegment(
            name=name,
            limit=limit,
            types=types,
            include_attributes=include_attributes,
        )

    def _parse_parameters(
        self, tokens: list[str], allowed: set[str], name: str
    ) -> tuple[int | None, tuple[str, ...] | None, bool | None]:
        limit: int | None = None
        types: tuple[str, ...] | None = None
        include_attributes: bool | None = None
        seen: set[str] = set()

        for token in tokens:
            key, separator, value = token.partition("=")
            if not separator or not key:
                raise self._invalid(f"Invalid template parameter: {token}")
            if key in seen:
                raise self._invalid(f"Repeated template parameter: {key}")
            if key not in allowed:
                raise self._invalid(f"Parameter {key} is not supported by {name}")
            seen.add(key)

            if key == "limit":
                limit = self._parse_limit(value)
            elif key == "types":
                types = self._parse_types(value)
            elif value == "true":
                include_attributes = True
            elif value == "false":
                include_attributes = False
            else:
                raise self._invalid("include_attributes must be true or false")

        return limit, types, include_attributes

    def _parse_limit(self, value: str) -> int:
        if not value.isdecimal():
            raise self._invalid(f"limit must be an integer: {value}")
        limit = int(value)
        if not 1 <= limit <= _MAX_LIMIT:
            raise self._invalid("limit must be between 1 and 1000")
        return limit

    def _split_parameters(self, body: str) -> list[str]:
        tokens: list[str] = []
        current: list[str] = []
        depth = 0
        for character in body:
            if character == "[":
                depth += 1
            elif character == "]":
                depth -= 1
                if depth < 0:
                    raise self._invalid("Unbalanced brackets in a template variable")
            if character.isspace() and depth == 0:
                if current:
                    tokens.append("".join(current))
                    current = []
            else:
                current.append(character)
        if depth != 0:
            raise self._invalid("Unbalanced brackets in a template variable")
        if current:
            tokens.append("".join(current))
        return tokens

    def _parse_types(self, value: str) -> tuple[str, ...]:
        if not value.startswith("[") or not value.endswith("]"):
            raise self._invalid("types must be a bracketed list of identifiers")
        names = tuple(part.strip() for part in value[1:-1].split(","))
        if not names or any(not _IDENTIFIER.fullmatch(name) for name in names):
            raise self._invalid("types must be a bracketed list of identifiers")
        return tuple(dict.fromkeys(names))
