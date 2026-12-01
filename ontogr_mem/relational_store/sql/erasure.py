"""Compose the storage responsibilities used to erase one person."""

from ontogr_mem.relational_store.sql.erasure_identity import ErasureRowReader
from ontogr_mem.relational_store.sql.erasure_purge import ErasureRowPurger
from ontogr_mem.relational_store.sql.erasure_scrub import ErasureTextScrubber
from ontogr_mem.relational_store.sql.snapshot import ProjectionSnapshotRepository


class ErasureRepository(
    ErasureRowReader,
    ErasureRowPurger,
    ErasureTextScrubber,
    ProjectionSnapshotRepository,
):
    """Expose erasure storage steps on one transaction connection."""
