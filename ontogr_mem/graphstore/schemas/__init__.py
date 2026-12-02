"""Registry of schema parts declared by graph storage and memory components."""

from ontogr_mem.graphstore.indices import SchemaPart
from ontogr_mem.graphstore.schemas.kernel import KERNEL


ALL: tuple[SchemaPart, ...] = (KERNEL,)


__all__ = [
    "ALL",
    "KERNEL",
]
