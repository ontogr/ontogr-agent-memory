"""Neo4j backend of the graph store. Needs the `neo4j` extra."""

from ontogr_mem._extras import import_extra


import_extra("neo4j", "neo4j")
