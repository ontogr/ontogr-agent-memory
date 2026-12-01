"""Gold cases for extraction excluded."""

EXCLUDED_DATA: list[dict[str, object]] = [
    {
        "id": "extraction-P5",
        "category": "extraction",
        "excluded_reason": (
            "The alternatives differ only in write actions and extraction "
            "confidence, which the public client does not report."
        ),
    },
    {
        "id": "extraction-O3",
        "category": "extraction",
        "excluded_reason": (
            "The case checks an audit row count and a per-episode write "
            "action, neither of which the public client reports."
        ),
    },
]
