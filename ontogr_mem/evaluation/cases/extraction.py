"""Collect the extraction gold cases in their original order."""

from ontogr_mem.evaluation.cases._extraction_excluded import EXCLUDED_DATA
from ontogr_mem.evaluation.cases._extraction_modality import MODALITY_DATA
from ontogr_mem.evaluation.cases._extraction_names import NAMES_DATA
from ontogr_mem.evaluation.cases._extraction_ontology import ONTOLOGY_DATA
from ontogr_mem.evaluation.cases._extraction_retractions import RETRACTIONS_DATA


EXTRACTION_CASES: list[dict[str, object]] = [
    *NAMES_DATA,
    *MODALITY_DATA,
    *ONTOLOGY_DATA,
    *RETRACTIONS_DATA,
    *EXCLUDED_DATA,
]
