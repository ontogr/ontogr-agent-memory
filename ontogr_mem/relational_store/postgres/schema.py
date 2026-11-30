"""PostgreSQL schema statements for the relational memory store."""

import re

from ontogr_mem.relational_store.sqlite.schema import SqliteSchema


class PostgresSchema:
    """Convert the shared SQLite table definitions to PostgreSQL types."""

    @classmethod
    def statements(cls) -> tuple[str, ...]:
        """Return PostgreSQL table and index statements."""
        script = SqliteSchema.SCRIPT
        script = re.sub(
            r"\b(seq) INTEGER PRIMARY KEY AUTOINCREMENT\b",
            r"\1 BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY",
            script,
        )
        script = re.sub(r"\bvector BLOB\b", "vector BYTEA", script)
        script = re.sub(
            r"\b(writer_until|lease_until|confidence) REAL\b",
            r"\1 DOUBLE PRECISION",
            script,
        )
        script = re.sub(
            r"(?m)^(\s*(?:disable_default_ontology|processed|is_user|inferred|"
            r"hint_down|disputed)\s+)INTEGER\b",
            r"\1SMALLINT",
            script,
        )
        # SQLite integers hold 64 bits, so counters need the same range here.
        script = re.sub(r"\bINTEGER\b", "BIGINT", script)
        script = re.sub(r"\bTEXT\b", 'TEXT COLLATE "C"', script)
        script = script.replace(
            "INSERT OR IGNORE INTO task_sequence (singleton, value) VALUES (1, 0);",
            "INSERT INTO task_sequence (singleton, value) VALUES (1, 0) "
            "ON CONFLICT (singleton) DO NOTHING;",
        )
        script = script.replace(
            "CREATE UNIQUE INDEX IF NOT EXISTS user_entity_per_graph\n"
            "    ON entities (graph_uuid) WHERE is_user;",
            "CREATE UNIQUE INDEX IF NOT EXISTS user_entity_per_graph\n"
            "    ON entities (graph_uuid) WHERE is_user = 1;",
        )
        script = script.replace(
            "CREATE TABLE IF NOT EXISTS origins (\n",
            "CREATE TABLE IF NOT EXISTS origins (\n"
            "    seq BIGINT GENERATED ALWAYS AS IDENTITY,\n",
        )
        return tuple(
            statement.strip() for statement in script.split(";") if statement.strip()
        )
