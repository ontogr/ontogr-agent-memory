"""Shared field validation for user and graph request models."""

from __future__ import annotations

import re
from typing import TypeAlias
from zoneinfo import ZoneInfo

from ontogr_mem.models.common import METADATA_KEY_PATTERN


_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

MetadataValue: TypeAlias = str | int | float | bool | list[str | int | float | bool]


class FieldValidator:
    """Validate request fields shared by the public input models."""

    @staticmethod
    def clean_email(value: str | None) -> str | None:
        """Strip an email address and reject anything that is not a plain address."""
        if value is None:
            return None
        cleaned = value.strip()
        if _EMAIL_PATTERN.fullmatch(cleaned) is None:
            raise ValueError("must be a valid email address")
        return cleaned

    @staticmethod
    def check_metadata(
        value: dict[str, MetadataValue] | None,
    ) -> dict[str, MetadataValue] | None:
        """Reject metadata keys and values outside the supported shape."""
        if value is None:
            return None
        for key, item in value.items():
            if re.fullmatch(METADATA_KEY_PATTERN, key) is None:
                raise ValueError("metadata keys use letters, digits and underscores")
            if isinstance(item, list):
                valid_scalars = all(
                    isinstance(element, (str, int, float, bool)) for element in item
                )
                if not item or not valid_scalars:
                    raise ValueError("metadata arrays must be non-empty and scalar")
            elif not isinstance(item, (str, int, float, bool)):
                raise ValueError("metadata values must be scalar or scalar arrays")
        return value

    @staticmethod
    def check_time_zone(value: str | None) -> str | None:
        """Reject names that are not IANA time zones."""
        if value is None:
            return None
        try:
            ZoneInfo(value)
        except (KeyError, ValueError) as error:
            raise ValueError("must be an IANA time zone name") from error
        return value
