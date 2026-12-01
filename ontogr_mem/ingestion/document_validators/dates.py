"""Resolve dates stated in document text against the document's own date."""

from __future__ import annotations

from datetime import UTC, date, datetime


class DocumentDateResolver:
    """Resolve dates stated in text against the document's own date."""

    @classmethod
    def resolve(  # noqa: PLR0911
        cls,
        value: str | None,
        *,
        document_date: date | None,
        reference_time: datetime,
    ) -> datetime | None:
        """Return a UTC datetime for an ISO value or a relative phrase."""
        if value is None or not value.strip():
            return None
        text = value.strip()
        try:
            parsed = date.fromisoformat(text[:10])
            return datetime(parsed.year, parsed.month, parsed.day, tzinfo=UTC)
        except ValueError:
            pass
        if document_date is not None:
            anchor = datetime.combine(document_date, datetime.min.time(), tzinfo=UTC)
        else:
            anchor = reference_time.astimezone(UTC)
        phrase = text.casefold()
        if phrase in {"last month", "previous month"}:
            return cls._shift_month(anchor, -1)
        if phrase in {"this month", "current month"}:
            return anchor.replace(day=1)
        if phrase in {"last year", "previous year"}:
            return cls._shift_month(anchor, -12)
        if phrase in {"this year", "current year"}:
            return anchor.replace(month=1, day=1)
        try:
            padded = f"{text}-01-01" if len(text) == 4 else f"{text[:7]}-01"
            month = date.fromisoformat(padded[:10])
            return datetime(month.year, month.month, 1, tzinfo=UTC)
        except ValueError:
            return None

    @staticmethod
    def _shift_month(anchor: datetime, months: int) -> datetime:
        index = anchor.year * 12 + anchor.month - 1 + months
        return datetime(index // 12, index % 12 + 1, 1, tzinfo=UTC)
