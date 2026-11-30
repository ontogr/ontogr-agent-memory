"""Convert memory store values to and from database column representations."""

import json
from base64 import urlsafe_b64decode, urlsafe_b64encode
from datetime import UTC, datetime
from typing import Any

from ontogr_mem.errors import InvalidRequestError


class TimestampCodec:
    """Convert between datetimes and the ISO 8601 text stored in the memory store."""

    @staticmethod
    def encode(value: datetime) -> str:
        """Format a datetime as microsecond UTC text that sorts chronologically."""
        return value.astimezone(UTC).isoformat(timespec="microseconds")

    @staticmethod
    def encode_optional(value: datetime | None) -> str | None:
        """Format a nullable datetime, keeping None as SQL NULL."""
        return None if value is None else TimestampCodec.encode(value)

    @staticmethod
    def decode(value: Any) -> datetime | None:
        """Parse a stored timestamp, leaving None or a datetime unchanged."""
        if value is None or isinstance(value, datetime):
            return value
        return datetime.fromisoformat(value)


class CursorCodec:
    """Encode and decode the opaque cursors used by memory store listings."""

    @staticmethod
    def decode(cursor: str) -> tuple[int, str, str]:
        """Read a nullable sort value and a UUID from an opaque page cursor.

        Raises:
            InvalidRequestError: If the cursor is not an encoded value and UUID pair.
        """
        try:
            pair = json.loads(urlsafe_b64decode(cursor))
        except (ValueError, TypeError) as error:
            raise InvalidRequestError("Invalid page cursor.", "cursor") from error
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or (pair[0] is not None and not isinstance(pair[0], str))
            or not isinstance(pair[1], str)
        ):
            raise InvalidRequestError("Invalid page cursor.", "cursor")
        return int(pair[0] is not None), pair[0] or "", pair[1]

    @staticmethod
    def encode(value: str | None, uuid: str) -> str:
        """Write a sort value and UUID as an opaque page cursor."""
        return urlsafe_b64encode(json.dumps([value, uuid]).encode()).decode()


class JsonCodec:
    """Convert typed values to and from JSON text columns."""

    @staticmethod
    def dump(value: Any) -> str | None:
        """Encode a nullable value as JSON, keeping None as SQL NULL."""
        return None if value is None else json.dumps(value)

    @staticmethod
    def load(value: Any) -> Any:
        """Decode a JSON column, accepting values that are already decoded."""
        return json.loads(value) if isinstance(value, str) else value
