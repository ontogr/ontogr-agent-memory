"""Collect the documents gold cases in their original order."""

from typing import Any

from ontogr_mem.evaluation.cases._documents_chunks import CHUNKS_DATA
from ontogr_mem.evaluation.cases._documents_excluded import EXCLUDED_DATA
from ontogr_mem.evaluation.cases._documents_quotes_and_tables import (
    QUOTES_AND_TABLES_DATA,
)
from ontogr_mem.evaluation.cases._documents_references import REFERENCES_DATA
from ontogr_mem.evaluation.cases._documents_revisions import REVISIONS_DATA


DOCUMENT_CASES: list[dict[str, Any]] = [
    *CHUNKS_DATA,
    *REFERENCES_DATA,
    *QUOTES_AND_TABLES_DATA,
    *REVISIONS_DATA,
    *EXCLUDED_DATA,
]
