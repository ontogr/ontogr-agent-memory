"""SQLite schema statements for the relational memory store."""

import re


class SqliteSchema:
    """Create the SQLite tables used by the memory store."""

    GRAPHS_SCHEMA = """
CREATE TABLE IF NOT EXISTS graphs (
    uuid TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    graph_id TEXT,
    type TEXT NOT NULL CHECK (type IN ('user', 'standard')),
    name TEXT,
    description TEXT,
    time_zone TEXT,
    user_uuid TEXT,
    embedding_model TEXT,
    embedding_dimensions INTEGER,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'deleting')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (tenant, graph_id)
);
CREATE INDEX IF NOT EXISTS graphs_by_tenant ON graphs (tenant, created_at, uuid);
CREATE TABLE IF NOT EXISTS graph_state (
    graph_uuid TEXT PRIMARY KEY,
    version INTEGER NOT NULL DEFAULT 0,
    writer_owner TEXT,
    writer_until REAL,
    writer_fence INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS settings (
    tenant TEXT NOT NULL,
    graph_uuid TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (tenant, graph_uuid, kind)
);
"""

    USERS_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    uuid TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    user_id TEXT NOT NULL,
    email TEXT,
    email_normalized TEXT,
    first_name TEXT,
    last_name TEXT,
    metadata TEXT,
    time_zone TEXT,
    disable_default_ontology INTEGER NOT NULL,
    graph_uuid TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (tenant, user_id)
);
CREATE INDEX IF NOT EXISTS users_by_email ON users (tenant, email_normalized);
CREATE INDEX IF NOT EXISTS users_by_tenant ON users (tenant, created_at, uuid);
"""

    TASKS_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    uuid TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    graph_uuid TEXT,
    type TEXT NOT NULL,
    status TEXT NOT NULL,
    payload TEXT NOT NULL,
    result TEXT,
    error TEXT,
    stage TEXT,
    lease_owner TEXT,
    lease_until REAL,
    attempts INTEGER NOT NULL DEFAULT 0,
    queue_seq INTEGER NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT
);
CREATE INDEX IF NOT EXISTS tasks_by_tenant ON tasks (tenant, created_at, uuid);
CREATE INDEX IF NOT EXISTS task_claim_order ON tasks (status, queue_seq);
CREATE TABLE IF NOT EXISTS task_sequence (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    value INTEGER NOT NULL
);
INSERT OR IGNORE INTO task_sequence (singleton, value) VALUES (1, 0);
CREATE TABLE IF NOT EXISTS idempotency_keys (
    tenant TEXT NOT NULL,
    key TEXT NOT NULL,
    method TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    task_uuid TEXT NOT NULL,
    PRIMARY KEY (tenant, key)
);
"""

    EPISODES_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    uuid TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    graph_uuid TEXT NOT NULL,
    content TEXT NOT NULL,
    source TEXT NOT NULL,
    speaker TEXT,
    source_description TEXT,
    document_id TEXT,
    document_uuid TEXT,
    reference_time TEXT NOT NULL,
    metadata TEXT,
    source_id TEXT,
    source_class TEXT,
    processed INTEGER NOT NULL,
    task_uuid TEXT,
    ontology_version INTEGER,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS episodes_by_graph ON episodes (graph_uuid, created_at, uuid);
CREATE INDEX IF NOT EXISTS episodes_by_document
    ON episodes (graph_uuid, document_id, created_at, uuid);
CREATE TABLE IF NOT EXISTS mentions (
    uuid TEXT PRIMARY KEY,
    graph_uuid TEXT NOT NULL,
    episode_uuid TEXT NOT NULL,
    entity_uuid TEXT NOT NULL,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS mentions_by_entity
    ON mentions (graph_uuid, entity_uuid, created_at, episode_uuid);
CREATE INDEX IF NOT EXISTS mentions_by_episode ON mentions (graph_uuid, episode_uuid);
"""

    ENTITIES_SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (
    uuid TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    graph_uuid TEXT NOT NULL,
    name TEXT NOT NULL,
    labels TEXT NOT NULL,
    summary TEXT,
    attributes TEXT,
    is_user INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS entities_by_graph ON entities (graph_uuid, created_at, uuid);
CREATE UNIQUE INDEX IF NOT EXISTS user_entity_per_graph
    ON entities (graph_uuid) WHERE is_user;
"""

    CLAIMS_SCHEMA = """
CREATE TABLE IF NOT EXISTS claims (
    uuid TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    graph_uuid TEXT NOT NULL,
    episode_uuid TEXT NOT NULL,
    subject_uuid TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object_uuid TEXT NOT NULL,
    fact TEXT NOT NULL,
    kind TEXT NOT NULL,
    modality TEXT NOT NULL,
    valid_at TEXT,
    invalid_at TEXT,
    observed_at TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    source_id TEXT,
    source_class TEXT NOT NULL,
    inferred INTEGER NOT NULL,
    hint_down INTEGER NOT NULL,
    origin_id TEXT,
    via TEXT NOT NULL,
    attributes TEXT
);
CREATE INDEX IF NOT EXISTS claims_by_slot
    ON claims (graph_uuid, subject_uuid, predicate);
CREATE INDEX IF NOT EXISTS claims_by_episode ON claims (graph_uuid, episode_uuid);
CREATE INDEX IF NOT EXISTS claims_by_object ON claims (graph_uuid, object_uuid);
"""

    FACTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    uuid TEXT PRIMARY KEY,
    graph_uuid TEXT NOT NULL,
    subject_uuid TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object_uuid TEXT NOT NULL,
    fact TEXT NOT NULL,
    modality TEXT NOT NULL,
    valid_at TEXT,
    invalid_at TEXT,
    expired_at TEXT,
    retired_at TEXT,
    invalidated_by_episode_uuid TEXT,
    disputed INTEGER NOT NULL,
    review_reason TEXT,
    support_count INTEGER,
    confidence REAL,
    claim_uuids TEXT NOT NULL,
    attributes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS facts_by_slot ON facts (graph_uuid, subject_uuid, predicate);
CREATE TABLE IF NOT EXISTS fact_history (
    fact_uuid TEXT NOT NULL,
    graph_uuid TEXT NOT NULL,
    known_from TEXT NOT NULL,
    known_to TEXT,
    state TEXT NOT NULL,
    PRIMARY KEY (fact_uuid, known_from)
);
CREATE INDEX IF NOT EXISTS fact_history_by_graph
    ON fact_history (graph_uuid, known_from, known_to);
"""

    PROJECTION_SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    text_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (text_hash, model)
);
CREATE TABLE IF NOT EXISTS outbox (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    graph_uuid TEXT NOT NULL,
    task_uuid TEXT NOT NULL,
    op TEXT NOT NULL,
    applied_at TEXT
);
CREATE INDEX IF NOT EXISTS pending_outbox
    ON outbox (graph_uuid, seq) WHERE applied_at IS NULL;
"""

    TEMPLATES_SCHEMA = """
CREATE TABLE IF NOT EXISTS context_templates (
    uuid TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    name TEXT NOT NULL,
    template TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (tenant, name)
);
"""

    POLICIES_SCHEMA = """
CREATE TABLE IF NOT EXISTS policies (
    tenant TEXT NOT NULL,
    graph_uuid TEXT NOT NULL,
    version INTEGER NOT NULL,
    payload TEXT NOT NULL,
    actor TEXT,
    reason TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (tenant, graph_uuid, version)
);
"""

    REVIEWS_SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
    uuid TEXT PRIMARY KEY,
    graph_uuid TEXT NOT NULL,
    fact_uuid TEXT NOT NULL,
    kind TEXT NOT NULL,
    reason TEXT NOT NULL,
    claim_uuids TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    actor TEXT
);
CREATE INDEX IF NOT EXISTS reviews_by_graph ON reviews (graph_uuid, status, created_at);
"""

    AUDIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
    seq INTEGER PRIMARY KEY,
    tenant TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_by_tenant ON audit_log (tenant, seq);
"""

    MERGES_SCHEMA = """
CREATE TABLE IF NOT EXISTS merges (
    uuid TEXT PRIMARY KEY,
    graph_uuid TEXT NOT NULL,
    winner_uuid TEXT NOT NULL,
    loser_uuid TEXT NOT NULL,
    reason TEXT,
    actor TEXT,
    created_at TEXT NOT NULL,
    undone_at TEXT
);
CREATE INDEX IF NOT EXISTS active_merges_by_graph
    ON merges (graph_uuid, undone_at, created_at);
"""

    JUDGMENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS judgments (
    uuid TEXT PRIMARY KEY,
    graph_uuid TEXT NOT NULL,
    subject_uuid TEXT NOT NULL,
    predicate TEXT NOT NULL,
    claims_hash TEXT NOT NULL,
    conflicts TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS judgments_by_slot
    ON judgments (graph_uuid, subject_uuid, predicate, created_at);
"""

    DOCUMENTS_SCHEMA = """
    CREATE TABLE IF NOT EXISTS documents (
        uuid TEXT PRIMARY KEY,
        tenant TEXT NOT NULL,
        graph_uuid TEXT NOT NULL,
        document_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        supersedes_uuid TEXT,
        title TEXT,
        profile TEXT,
        registry TEXT,
        content_hash TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS documents_by_graph
        ON documents (tenant, graph_uuid, document_id, version, uuid);
    """

    ORIGINS_SCHEMA = """
CREATE TABLE IF NOT EXISTS origins (
    graph_uuid TEXT NOT NULL,
    origin_id TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    shingle INTEGER NOT NULL,
    PRIMARY KEY (graph_uuid, origin_id, text_hash, shingle)
);
CREATE INDEX IF NOT EXISTS origins_by_hash ON origins (graph_uuid, text_hash);
CREATE INDEX IF NOT EXISTS origins_by_shingle ON origins (graph_uuid, shingle);
CREATE INDEX IF NOT EXISTS origins_by_origin ON origins (graph_uuid, origin_id);
"""

    CONSOLIDATION_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    uuid TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    graph_uuid TEXT NOT NULL,
    target_uuid TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('entity', 'fact')),
    score REAL NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS feedback_by_target
    ON feedback (graph_uuid, target_uuid, created_at, uuid);
CREATE TABLE IF NOT EXISTS access_events (
    uuid TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    graph_uuid TEXT NOT NULL,
    target_uuid TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('entity', 'fact')),
    accessed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS access_events_by_target
    ON access_events (graph_uuid, target_uuid, accessed_at);
CREATE TABLE IF NOT EXISTS importance (
    tenant TEXT NOT NULL,
    graph_uuid TEXT NOT NULL,
    target_uuid TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('entity', 'fact')),
    score REAL NOT NULL,
    recency REAL NOT NULL,
    frequency REAL NOT NULL,
    salience REAL NOT NULL,
    feedback REAL NOT NULL,
    computed_at TEXT NOT NULL,
    PRIMARY KEY (graph_uuid, target_uuid)
);
CREATE TABLE IF NOT EXISTS archive (
    tenant TEXT NOT NULL,
    graph_uuid TEXT NOT NULL,
    target_uuid TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('fact')),
    reason TEXT NOT NULL,
    archived_at TEXT NOT NULL,
    PRIMARY KEY (graph_uuid, target_uuid)
);
"""

    LESSONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS lessons (
    uuid TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    graph_uuid TEXT NOT NULL,
    session_id TEXT NOT NULL,
    text TEXT NOT NULL,
    source_uuids TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'accepted', 'rejected')),
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS lessons_by_graph
    ON lessons (graph_uuid, created_at, uuid);
CREATE TABLE IF NOT EXISTS reflection_watermarks (
    tenant TEXT NOT NULL,
    graph_uuid TEXT NOT NULL,
    session_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    episode_uuid TEXT NOT NULL,
    PRIMARY KEY (graph_uuid, session_id)
);
"""

    SCRIPT = "\n".join(
        (
            GRAPHS_SCHEMA,
            USERS_SCHEMA,
            TASKS_SCHEMA,
            EPISODES_SCHEMA,
            ENTITIES_SCHEMA,
            CLAIMS_SCHEMA,
            FACTS_SCHEMA,
            PROJECTION_SCHEMA,
            TEMPLATES_SCHEMA,
            POLICIES_SCHEMA,
            REVIEWS_SCHEMA,
            AUDIT_SCHEMA,
            MERGES_SCHEMA,
            JUDGMENTS_SCHEMA,
            DOCUMENTS_SCHEMA,
            ORIGINS_SCHEMA,
            CONSOLIDATION_SCHEMA,
            LESSONS_SCHEMA,
        )
    )

    @classmethod
    def declared_tables(cls) -> frozenset[str]:
        """Return the names of the tables this schema creates."""
        statements = " ".join(
            value for value in vars(cls).values() if isinstance(value, str)
        )
        return frozenset(re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", statements))
