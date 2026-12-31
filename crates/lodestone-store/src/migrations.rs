//! Idempotent SQLite WAL schema migrations and pod-profile-scaled PRAGMA configuration.

use lodestone_core::{now_unix_secs, PodProfile, StoreError};
use rusqlite::{Connection, OpenFlags};
use std::path::Path;

/// Current schema migration version applied by [`run_migrations`].
pub const CURRENT_SCHEMA_VERSION: i64 = 4;

/// SQLite busy timeout in milliseconds configured on writer and reader connections.
pub const SQLITE_BUSY_TIMEOUT_MS: i64 = 15_000;

/// Full idempotent v1 DDL creating all LODESTONE persistence tables and indices.
const SCHEMA_V1_DDL: &str = r#"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at INTEGER NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_sequence (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    next_seq INTEGER NOT NULL
);
INSERT OR IGNORE INTO sync_sequence (id, next_seq) VALUES (1, 0);

CREATE TABLE IF NOT EXISTS programs (
    program_id TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    active INTEGER NOT NULL,
    offers_bounty INTEGER NOT NULL,
    managed INTEGER NOT NULL,
    policy_json TEXT NOT NULL,
    payout_table_json TEXT NOT NULL,
    includes_json TEXT NOT NULL,
    excludes_json TEXT NOT NULL,
    scope_blake3 TEXT NOT NULL,
    policy_blake3 TEXT NOT NULL,
    fetched_at_unix INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_programs_active ON programs(active);
CREATE INDEX IF NOT EXISTS idx_programs_sync_seq ON programs(sync_seq);

CREATE TABLE IF NOT EXISTS scope_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    program_id TEXT NOT NULL,
    scope_blake3 TEXT NOT NULL,
    policy_blake3 TEXT NOT NULL,
    includes_json TEXT NOT NULL,
    excludes_json TEXT NOT NULL,
    policy_json TEXT NOT NULL,
    captured_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scope_snapshots_program
    ON scope_snapshots(program_id, captured_at DESC);

CREATE TABLE IF NOT EXISTS delta_events (
    event_id TEXT PRIMARY KEY,
    program_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    canonical_key TEXT NOT NULL,
    detail_json TEXT NOT NULL,
    detected_at_unix INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_delta_events_program
    ON delta_events(program_id, detected_at_unix DESC);

CREATE TABLE IF NOT EXISTS assets (
    asset_id TEXT PRIMARY KEY,
    program_id TEXT NOT NULL,
    canonical_value TEXT NOT NULL,
    asset_kind TEXT NOT NULL,
    scope_distance INTEGER NOT NULL DEFAULT 0,
    hop_depth INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    first_seen_at INTEGER NOT NULL,
    last_seen_at INTEGER NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL,
    UNIQUE(program_id, canonical_value)
);
CREATE INDEX IF NOT EXISTS idx_assets_program_active
    ON assets(program_id, active);
CREATE INDEX IF NOT EXISTS idx_assets_sync_seq ON assets(sync_seq);

CREATE TABLE IF NOT EXISTS asset_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    program_id TEXT NOT NULL,
    asset_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    content_blake3 TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    observed_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_asset_snapshots_lookup
    ON asset_snapshots(program_id, asset_id, stage, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_asset_snapshots_sync_seq ON asset_snapshots(sync_seq);

CREATE TABLE IF NOT EXISTS artifact_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    program_id TEXT NOT NULL,
    origin TEXT NOT NULL,
    artifact_kind TEXT NOT NULL,
    content_blake3 TEXT NOT NULL,
    previous_blake3 TEXT,
    diff_summary_json TEXT NOT NULL,
    captured_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_artifact_snapshots_lookup
    ON artifact_snapshots(program_id, origin, artifact_kind, captured_at DESC);
CREATE INDEX IF NOT EXISTS idx_artifact_snapshots_sync_seq ON artifact_snapshots(sync_seq);

CREATE TABLE IF NOT EXISTS stage_watermarks (
    program_id TEXT NOT NULL,
    asset_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    content_blake3 TEXT NOT NULL,
    last_completed_at INTEGER NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL,
    PRIMARY KEY (program_id, asset_id, stage)
);
CREATE INDEX IF NOT EXISTS idx_stage_watermarks_sync_seq ON stage_watermarks(sync_seq);

CREATE TABLE IF NOT EXISTS work_units (
    work_id TEXT PRIMARY KEY,
    program_id TEXT NOT NULL,
    asset_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    priority_score REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN (
        'queued',
        'leased',
        'running',
        'completed',
        'failed_retryable',
        'failed_permanent',
        'paused_backoff',
        'cancelled_scope_revoked'
    )),
    attempt_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    leased_by TEXT,
    lease_expires_at INTEGER,
    resume_at_unix INTEGER,
    checkpoint_json TEXT,
    created_at_unix INTEGER NOT NULL,
    updated_at_unix INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_work_units_ready
    ON work_units(status, priority_score DESC, created_at_unix ASC);
CREATE INDEX IF NOT EXISTS idx_work_units_lease_expiry
    ON work_units(status, lease_expires_at);
CREATE INDEX IF NOT EXISTS idx_work_units_program_asset
    ON work_units(program_id, asset_id, status);

CREATE TABLE IF NOT EXISTS findings (
    finding_key TEXT PRIMARY KEY,
    program_id TEXT NOT NULL,
    platform TEXT NOT NULL,
    target_url TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    matcher_name TEXT NOT NULL,
    title TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN (
        'info',
        'low',
        'medium',
        'high',
        'critical'
    )),
    status TEXT NOT NULL CHECK (status IN (
        'candidate',
        'corroborated',
        'disputed_needs_human_review',
        'pending_human_review',
        'transient_or_false_positive',
        'suppressed_noise'
    )),
    cwe_id TEXT,
    cve_id TEXT,
    cvss_vector TEXT,
    cvss_score REAL,
    evidence_json TEXT NOT NULL,
    first_seen_unix INTEGER NOT NULL,
    last_seen_unix INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_findings_program_status
    ON findings(program_id, status, severity);
CREATE INDEX IF NOT EXISTS idx_findings_sync_seq ON findings(sync_seq);

CREATE TABLE IF NOT EXISTS hypotheses (
    hypothesis_id TEXT PRIMARY KEY,
    program_id TEXT NOT NULL,
    target TEXT NOT NULL,
    vuln_class TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN (
        'candidate',
        'probing',
        'awaiting_oracle',
        'corroborated',
        'refuted',
        'budget_exhausted',
        'blocked_compliance'
    )),
    log_odds REAL NOT NULL,
    probe_budget_remaining INTEGER NOT NULL,
    stagnant_probe_streak INTEGER NOT NULL,
    hypothesis_json TEXT NOT NULL,
    created_at_unix INTEGER NOT NULL,
    updated_at_unix INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_hypotheses_program_state
    ON hypotheses(program_id, state);
CREATE INDEX IF NOT EXISTS idx_hypotheses_sync_seq ON hypotheses(sync_seq);

CREATE TABLE IF NOT EXISTS hypothesis_edges (
    parent_hypothesis_id TEXT NOT NULL,
    child_hypothesis_id TEXT NOT NULL,
    relation TEXT NOT NULL DEFAULT 'chains_to',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL,
    PRIMARY KEY (parent_hypothesis_id, child_hypothesis_id)
);
CREATE INDEX IF NOT EXISTS idx_hypothesis_edges_child
    ON hypothesis_edges(child_hypothesis_id);
CREATE INDEX IF NOT EXISTS idx_hypothesis_edges_sync_seq ON hypothesis_edges(sync_seq);

CREATE TABLE IF NOT EXISTS graph_nodes (
    node_id TEXT PRIMARY KEY,
    program_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    canonical_key TEXT NOT NULL,
    scope_distance INTEGER NOT NULL,
    hop_depth INTEGER NOT NULL,
    metadata_json TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL,
    UNIQUE(program_id, kind, canonical_key)
);
CREATE INDEX IF NOT EXISTS idx_graph_nodes_program_dist
    ON graph_nodes(program_id, scope_distance);
CREATE INDEX IF NOT EXISTS idx_graph_nodes_sync_seq ON graph_nodes(sync_seq);

CREATE TABLE IF NOT EXISTS graph_edges (
    src_node_id TEXT NOT NULL,
    dst_node_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    weight_millis INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL,
    PRIMARY KEY (src_node_id, dst_node_id, relation)
);
CREATE INDEX IF NOT EXISTS idx_graph_edges_src ON graph_edges(src_node_id);
CREATE INDEX IF NOT EXISTS idx_graph_edges_dst ON graph_edges(dst_node_id);
CREATE INDEX IF NOT EXISTS idx_graph_edges_sync_seq ON graph_edges(sync_seq);

CREATE TABLE IF NOT EXISTS chaos_program_state (
    program_id TEXT PRIMARY KEY,
    chaos_name TEXT NOT NULL,
    chaos_url TEXT NOT NULL,
    etag TEXT,
    last_modified TEXT,
    last_updated TEXT NOT NULL,
    last_count INTEGER NOT NULL,
    seen_hashes_zblob BLOB NOT NULL,
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chaos_program_state_sync_seq
    ON chaos_program_state(sync_seq);

CREATE TABLE IF NOT EXISTS stack_cwe_priors (
    stack_fingerprint TEXT NOT NULL,
    cwe_id TEXT NOT NULL,
    alpha REAL NOT NULL,
    beta REAL NOT NULL,
    sample_count INTEGER NOT NULL,
    prior_prob REAL NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL,
    PRIMARY KEY (stack_fingerprint, cwe_id)
);
CREATE INDEX IF NOT EXISTS idx_stack_cwe_priors_sync_seq
    ON stack_cwe_priors(sync_seq);

CREATE TABLE IF NOT EXISTS latent_prototypes (
    prototype_id TEXT PRIMARY KEY,
    vuln_class TEXT NOT NULL,
    stack_tag TEXT NOT NULL,
    centroid_blob BLOB NOT NULL,
    radius REAL NOT NULL,
    support_count INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_latent_prototypes_class
    ON latent_prototypes(vuln_class, stack_tag);
CREATE INDEX IF NOT EXISTS idx_latent_prototypes_sync_seq
    ON latent_prototypes(sync_seq);

CREATE TABLE IF NOT EXISTS calibration_telemetry (
    sample_id TEXT PRIMARY KEY,
    decision_id TEXT NOT NULL,
    tier_used INTEGER NOT NULL,
    task TEXT NOT NULL,
    predicted_prob REAL NOT NULL,
    baseline_prob REAL NOT NULL,
    observed_outcome INTEGER,
    ttfvb_secs REAL,
    pod_secs_saved REAL NOT NULL DEFAULT 0.0,
    recorded_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_calibration_telemetry_task
    ON calibration_telemetry(task, recorded_at DESC);

CREATE TABLE IF NOT EXISTS bandit_shard_stats (
    bandit_key TEXT NOT NULL,
    source_shard TEXT NOT NULL,
    alpha REAL NOT NULL DEFAULT 0.0,
    beta REAL NOT NULL DEFAULT 0.0,
    pulls INTEGER NOT NULL DEFAULT 0,
    reward_sum REAL NOT NULL DEFAULT 0.0,
    lints_a_json TEXT NOT NULL DEFAULT '[]',
    lints_b_json TEXT NOT NULL DEFAULT '[]',
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL,
    PRIMARY KEY (bandit_key, source_shard)
);
CREATE INDEX IF NOT EXISTS idx_bandit_shard_stats_sync_seq
    ON bandit_shard_stats(sync_seq);

CREATE TABLE IF NOT EXISTS bandit_state (
    bandit_key TEXT PRIMARY KEY,
    alpha REAL NOT NULL DEFAULT 0.0,
    beta REAL NOT NULL DEFAULT 0.0,
    pulls INTEGER NOT NULL DEFAULT 0,
    reward_sum REAL NOT NULL DEFAULT 0.0,
    lints_a_json TEXT NOT NULL DEFAULT '[]',
    lints_b_json TEXT NOT NULL DEFAULT '[]',
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bandit_state_sync_seq ON bandit_state(sync_seq);

CREATE TABLE IF NOT EXISTS jepa_checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    model_version TEXT NOT NULL,
    step_count INTEGER NOT NULL,
    loss_ema REAL NOT NULL,
    crc32 INTEGER NOT NULL,
    weights_zblob BLOB NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    sync_seq INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jepa_checkpoints_step
    ON jepa_checkpoints(step_count DESC, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_jepa_checkpoints_sync_seq
    ON jepa_checkpoints(sync_seq);

CREATE TABLE IF NOT EXISTS audit_log (
    audit_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    program_id TEXT,
    actor TEXT NOT NULL,
    summary TEXT NOT NULL,
    detail_json TEXT NOT NULL,
    recorded_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_log_time
    ON audit_log(recorded_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_log_program
    ON audit_log(program_id, recorded_at DESC);

CREATE TABLE IF NOT EXISTS sync_cursors (
    peer_id TEXT PRIMARY KEY,
    last_exported_seq INTEGER NOT NULL DEFAULT 0,
    last_imported_seq INTEGER NOT NULL DEFAULT 0,
    last_exported_merkle_blake3 TEXT,
    last_imported_merkle_blake3 TEXT,
    updated_at INTEGER NOT NULL
);
"#;

/// Idempotent v2 index optimization DDL eliminating full-table scans and temp B-tree sorts
/// across all hot lease, listing, scope-revocation, and sync queries while dropping redundant
/// indexes (`idx_graph_edges_src` is covered by the primary key).
const SCHEMA_V2_DDL: &str = r#"
DROP INDEX IF EXISTS idx_programs_active;
CREATE INDEX IF NOT EXISTS idx_programs_active_id
    ON programs(active, program_id ASC);

DROP INDEX IF EXISTS idx_scope_snapshots_program;
CREATE INDEX IF NOT EXISTS idx_scope_snapshots_program_v2
    ON scope_snapshots(program_id, captured_at DESC, snapshot_id DESC);

DROP INDEX IF EXISTS idx_delta_events_program;
CREATE INDEX IF NOT EXISTS idx_delta_events_program_v2
    ON delta_events(program_id, detected_at_unix DESC, event_id DESC);
CREATE INDEX IF NOT EXISTS idx_delta_events_time
    ON delta_events(detected_at_unix DESC, event_id DESC);
CREATE INDEX IF NOT EXISTS idx_delta_events_program_kind_time
    ON delta_events(program_id, kind, detected_at_unix DESC, event_id DESC);
CREATE INDEX IF NOT EXISTS idx_delta_events_kind_time
    ON delta_events(kind, detected_at_unix DESC, event_id DESC);

DROP INDEX IF EXISTS idx_assets_program_active;
CREATE INDEX IF NOT EXISTS idx_assets_program_active_seen
    ON assets(program_id, active, last_seen_at DESC, canonical_value ASC);
CREATE INDEX IF NOT EXISTS idx_assets_program_seen
    ON assets(program_id, last_seen_at DESC, canonical_value ASC);

CREATE INDEX IF NOT EXISTS idx_asset_snapshots_asset_time
    ON asset_snapshots(program_id, asset_id, observed_at DESC, snapshot_id DESC);

DROP INDEX IF EXISTS idx_artifact_snapshots_lookup;
CREATE INDEX IF NOT EXISTS idx_artifact_snapshots_lookup_v2
    ON artifact_snapshots(program_id, origin, artifact_kind, captured_at DESC, snapshot_id DESC);

DROP INDEX IF EXISTS idx_work_units_ready;
DROP INDEX IF EXISTS idx_work_units_program_asset;
CREATE INDEX IF NOT EXISTS idx_work_units_ready_v2
    ON work_units(status, priority_score DESC, created_at_unix ASC, work_id ASC);
CREATE INDEX IF NOT EXISTS idx_work_units_resume
    ON work_units(status, resume_at_unix);
CREATE INDEX IF NOT EXISTS idx_work_units_program_status_prio
    ON work_units(program_id, status, priority_score DESC, created_at_unix ASC);
CREATE INDEX IF NOT EXISTS idx_work_units_program_prio
    ON work_units(program_id, priority_score DESC, created_at_unix ASC);
CREATE INDEX IF NOT EXISTS idx_work_units_priority
    ON work_units(priority_score DESC, created_at_unix ASC);

DROP INDEX IF EXISTS idx_findings_program_status;
CREATE INDEX IF NOT EXISTS idx_findings_program_status_seen
    ON findings(program_id, status, last_seen_unix DESC, finding_key ASC);
CREATE INDEX IF NOT EXISTS idx_findings_program_seen
    ON findings(program_id, last_seen_unix DESC, finding_key ASC);
CREATE INDEX IF NOT EXISTS idx_findings_status_seen
    ON findings(status, last_seen_unix DESC, finding_key ASC);
CREATE INDEX IF NOT EXISTS idx_findings_seen
    ON findings(last_seen_unix DESC, finding_key ASC);

DROP INDEX IF EXISTS idx_hypotheses_program_state;
CREATE INDEX IF NOT EXISTS idx_hypotheses_program_state_odds
    ON hypotheses(program_id, state, log_odds DESC, updated_at_unix DESC);
CREATE INDEX IF NOT EXISTS idx_hypotheses_program_odds
    ON hypotheses(program_id, log_odds DESC, updated_at_unix DESC);

DROP INDEX IF EXISTS idx_graph_nodes_program_dist;
CREATE INDEX IF NOT EXISTS idx_graph_nodes_program_dist_id
    ON graph_nodes(program_id, scope_distance ASC, node_id ASC);

DROP INDEX IF EXISTS idx_graph_edges_src;

CREATE INDEX IF NOT EXISTS idx_stack_cwe_priors_rank
    ON stack_cwe_priors(stack_fingerprint, prior_prob DESC, cwe_id ASC);

DROP INDEX IF EXISTS idx_latent_prototypes_class;
CREATE INDEX IF NOT EXISTS idx_latent_prototypes_class_support
    ON latent_prototypes(vuln_class, support_count DESC, prototype_id ASC);
CREATE INDEX IF NOT EXISTS idx_latent_prototypes_support
    ON latent_prototypes(support_count DESC, prototype_id ASC);

DROP INDEX IF EXISTS idx_calibration_telemetry_task;
CREATE INDEX IF NOT EXISTS idx_calibration_telemetry_task_v2
    ON calibration_telemetry(task, recorded_at DESC, sample_id DESC);
CREATE INDEX IF NOT EXISTS idx_calibration_telemetry_time
    ON calibration_telemetry(recorded_at DESC, sample_id DESC);

DROP INDEX IF EXISTS idx_audit_log_time;
DROP INDEX IF EXISTS idx_audit_log_program;
CREATE INDEX IF NOT EXISTS idx_audit_log_time_v2
    ON audit_log(recorded_at DESC, audit_id DESC);
CREATE INDEX IF NOT EXISTS idx_audit_log_program_v2
    ON audit_log(program_id, recorded_at DESC, audit_id DESC);
"#;

/// Idempotent v3 index optimization DDL restoring `idx_work_units_program_asset`, appending
/// `work_id ASC` tie-breakers to work-unit priority indexes, adding ordered asset/graph/hypothesis
/// indexes so every hot query executes with `0 SCAN` and `0 TEMP B-TREE`.
const SCHEMA_V3_DDL: &str = r#"
CREATE INDEX IF NOT EXISTS idx_work_units_program_asset
    ON work_units(program_id, asset_id, status);

DROP INDEX IF EXISTS idx_work_units_program_status_prio;
CREATE INDEX IF NOT EXISTS idx_work_units_program_status_prio
    ON work_units(program_id, status, priority_score DESC, created_at_unix ASC, work_id ASC);
DROP INDEX IF EXISTS idx_work_units_program_prio;
CREATE INDEX IF NOT EXISTS idx_work_units_program_prio
    ON work_units(program_id, priority_score DESC, created_at_unix ASC, work_id ASC);
DROP INDEX IF EXISTS idx_work_units_priority;
CREATE INDEX IF NOT EXISTS idx_work_units_priority
    ON work_units(priority_score DESC, created_at_unix ASC, work_id ASC);

DROP INDEX IF EXISTS idx_graph_nodes_program_node;
CREATE UNIQUE INDEX IF NOT EXISTS idx_graph_nodes_program_node
    ON graph_nodes(program_id, node_id ASC);

DROP INDEX IF EXISTS idx_hypothesis_edges_child;
CREATE INDEX IF NOT EXISTS idx_hypothesis_edges_parent_created
    ON hypothesis_edges(parent_hypothesis_id, created_at ASC, child_hypothesis_id ASC);
CREATE INDEX IF NOT EXISTS idx_hypothesis_edges_child_created
    ON hypothesis_edges(child_hypothesis_id, created_at ASC, parent_hypothesis_id ASC);
"#;

/// Idempotent v4 cleanup DDL dropping the unused `idx_assets_program_{active_,}dist_id`
/// indexes so asset upserts carry zero redundant index write overhead.
const SCHEMA_V4_DDL: &str = r#"
DROP INDEX IF EXISTS idx_assets_program_active_dist_id;
DROP INDEX IF EXISTS idx_assets_program_dist_id;
"#;

/// Canonical list of all core tables guaranteed to exist after [`run_migrations`].
pub const EXPECTED_TABLES: &[&str] = &[
    "schema_migrations",
    "sync_sequence",
    "programs",
    "scope_snapshots",
    "delta_events",
    "assets",
    "asset_snapshots",
    "artifact_snapshots",
    "stage_watermarks",
    "work_units",
    "findings",
    "hypotheses",
    "hypothesis_edges",
    "graph_nodes",
    "graph_edges",
    "chaos_program_state",
    "stack_cwe_priors",
    "latent_prototypes",
    "calibration_telemetry",
    "bandit_shard_stats",
    "bandit_state",
    "jepa_checkpoints",
    "audit_log",
    "sync_cursors",
];

/// Opens and configures the dedicated single-writer SQLite WAL connection scaled by [`PodProfile`].
///
/// # Errors
/// Returns [`StoreError::Sqlite`] if parent directory creation, database opening, or PRAGMA setup fails.
pub fn open_writer_connection(path: &Path, profile: PodProfile) -> Result<Connection, StoreError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                StoreError::Sqlite(format!(
                    "failed to create database directory `{}`: {e}",
                    parent.display()
                ))
            })?;
        }
    }

    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
        | OpenFlags::SQLITE_OPEN_CREATE
        | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(path, flags)
        .map_err(|e| StoreError::Sqlite(format!("failed to open writer DB: {e}")))?;

    configure_writer_pragmas(&conn, profile)?;
    run_migrations(&conn)?;
    Ok(conn)
}

/// Opens and configures a read-only SQLite connection for the `spawn_blocking` reader pool,
/// scaled by [`PodProfile`].
///
/// # Errors
/// Returns [`StoreError::Sqlite`] if opening or configuring the read-only connection fails.
pub fn open_reader_connection(path: &Path, profile: PodProfile) -> Result<Connection, StoreError> {
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(path, flags)
        .map_err(|e| StoreError::Sqlite(format!("failed to open reader DB: {e}")))?;

    configure_reader_pragmas(&conn, profile)?;
    Ok(conn)
}

/// Applies WAL mode and pod-profile memory PRAGMAs onto the writer connection.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] if any PRAGMA fails or WAL mode could not be activated.
pub fn configure_writer_pragmas(conn: &Connection, profile: PodProfile) -> Result<(), StoreError> {
    let budget = profile.budget();
    let mode: String = conn
        .query_row("PRAGMA journal_mode = WAL;", [], |row| row.get(0))
        .map_err(|e| StoreError::Sqlite(format!("failed to enable WAL mode: {e}")))?;
    if !mode.eq_ignore_ascii_case("wal") {
        return Err(StoreError::Sqlite(format!(
            "SQLite refused WAL journal_mode (got `{mode}`); file-backed database required"
        )));
    }

    let sql = format!(
        "PRAGMA synchronous = NORMAL;\
         PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS};\
         PRAGMA cache_size = {};\
         PRAGMA mmap_size = {};\
         PRAGMA temp_store = MEMORY;\
         PRAGMA wal_autocheckpoint = 4096;",
        budget.sqlite_cache_kib, budget.sqlite_mmap_bytes
    );
    conn.execute_batch(&sql)
        .map_err(|e| StoreError::Sqlite(format!("writer PRAGMA setup failed: {e}")))
}

/// Applies read-only safety and pod-profile memory PRAGMAs onto a pooled reader connection.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] if any PRAGMA fails.
pub fn configure_reader_pragmas(conn: &Connection, profile: PodProfile) -> Result<(), StoreError> {
    let budget = profile.budget();
    let sql = format!(
        "PRAGMA query_only = ON;\
         PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS};\
         PRAGMA cache_size = {};\
         PRAGMA mmap_size = {};\
         PRAGMA temp_store = MEMORY;",
        budget.sqlite_cache_kib, budget.sqlite_mmap_bytes
    );
    conn.execute_batch(&sql)
        .map_err(|e| StoreError::Sqlite(format!("reader PRAGMA setup failed: {e}")))
}

/// Reads the highest applied version in `schema_migrations`, returning `0` when the table does
/// not exist yet or is empty.
fn read_schema_version(conn: &Connection) -> Result<i64, StoreError> {
    let table_exists: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations'",
            [],
            |r| r.get(0),
        )
        .map_err(|e| StoreError::Sqlite(format!("schema_migrations check failed: {e}")))?;
    if table_exists == 0 {
        return Ok(0);
    }
    conn.query_row(
        "SELECT COALESCE(MAX(version), 0) FROM schema_migrations;",
        [],
        |r| r.get(0),
    )
    .map_err(|e| StoreError::Sqlite(format!("reading schema_migrations version failed: {e}")))
}

/// Applies all idempotent schema migrations inside an immediate transaction, gating each DDL
/// batch on `current_version < target_version` so already-migrated databases never drop or
/// rebuild indexes on startup.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] if DDL execution fails.
pub fn run_migrations(conn: &Connection) -> Result<(), StoreError> {
    if read_schema_version(conn)? >= CURRENT_SCHEMA_VERSION {
        return Ok(());
    }

    conn.execute_batch("BEGIN IMMEDIATE;")
        .map_err(|e| StoreError::Sqlite(format!("migration BEGIN IMMEDIATE failed: {e}")))?;

    let apply_res = (|| -> Result<(), StoreError> {
        let mut current = read_schema_version(conn)?;
        let now = now_unix_secs();

        if current < 1 {
            conn.execute_batch(SCHEMA_V1_DDL)
                .map_err(|e| StoreError::Sqlite(format!("v1 schema DDL failed: {e}")))?;
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at, description) \
                 VALUES (?1, ?2, ?3)",
                rusqlite::params![1_i64, now, "LODESTONE v1 complete WAL schema"],
            )
            .map_err(|e| {
                StoreError::Sqlite(format!("recording v1 schema_migrations failed: {e}"))
            })?;
            current = 1;
        }

        if current < 2 {
            conn.execute_batch(SCHEMA_V2_DDL)
                .map_err(|e| StoreError::Sqlite(format!("v2 index optimization DDL failed: {e}")))?;
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at, description) \
                 VALUES (?1, ?2, ?3)",
                rusqlite::params![
                    2_i64,
                    now,
                    "LODESTONE v2 covering/ordered hot-path indexes & redundant index cleanup"
                ],
            )
            .map_err(|e| {
                StoreError::Sqlite(format!("recording v2 schema_migrations failed: {e}"))
            })?;
            current = 2;
        }

        if current < 3 {
            conn.execute_batch(SCHEMA_V3_DDL)
                .map_err(|e| StoreError::Sqlite(format!("v3 index optimization DDL failed: {e}")))?;
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at, description) \
                 VALUES (?1, ?2, ?3)",
                rusqlite::params![
                    3_i64,
                    now,
                    "LODESTONE v3 zero-scan zero-temp-btree covering indexes & scope-cancel index"
                ],
            )
            .map_err(|e| {
                StoreError::Sqlite(format!("recording v3 schema_migrations failed: {e}"))
            })?;
            current = 3;
        }

        if current < 4 {
            conn.execute_batch(SCHEMA_V4_DDL)
                .map_err(|e| StoreError::Sqlite(format!("v4 index cleanup DDL failed: {e}")))?;
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at, description) \
                 VALUES (?1, ?2, ?3)",
                rusqlite::params![
                    CURRENT_SCHEMA_VERSION,
                    now,
                    "LODESTONE v4 drop unused asset scope_distance indexes"
                ],
            )
            .map_err(|e| {
                StoreError::Sqlite(format!("recording v4 schema_migrations failed: {e}"))
            })?;
        }
        Ok(())
    })();

    match apply_res {
        Ok(()) => {
            conn.execute_batch("COMMIT;")
                .map_err(|e| StoreError::Sqlite(format!("migration COMMIT failed: {e}")))?;
            Ok(())
        }
        Err(err) => {
            let _ = conn.execute_batch("ROLLBACK;");
            Err(err)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn migrations_are_idempotent_and_apply_profile_pragmas() {
        for (profile, expected_cache, expected_mmap) in [
            (PodProfile::Small2Gb, -4000_i64, 0_i64),
            (PodProfile::Standard4Gb, -8000_i64, 16 * 1024 * 1024_i64),
            (PodProfile::Performance8Gb, -8000_i64, 16 * 1024 * 1024_i64),
        ] {
            let dir = TempDir::new().expect("tempdir");
            let db_path = dir.path().join("lodestone.db");
            let conn = open_writer_connection(&db_path, profile).expect("open writer");
            let schema_ver_before: i64 = conn
                .query_row("PRAGMA schema_version;", [], |r| r.get(0))
                .expect("schema_version before");
            // Re-running migrations must be a strict zero-DDL no-op (never drop/rebuild indexes).
            run_migrations(&conn).expect("idempotent re-migration");
            let schema_ver_after: i64 = conn
                .query_row("PRAGMA schema_version;", [], |r| r.get(0))
                .expect("schema_version after");
            assert_eq!(
                schema_ver_before, schema_ver_after,
                "repeated run_migrations must not modify sqlite schema_version"
            );

            let cache_size: i64 = conn
                .query_row("PRAGMA cache_size;", [], |r| r.get(0))
                .expect("cache_size");
            assert_eq!(cache_size, expected_cache);

            let mmap_size: i64 = conn
                .query_row("PRAGMA mmap_size;", [], |r| r.get(0))
                .expect("mmap_size");
            assert_eq!(mmap_size, expected_mmap);

            let journal_mode: String = conn
                .query_row("PRAGMA journal_mode;", [], |r| r.get(0))
                .expect("journal_mode");
            assert!(journal_mode.eq_ignore_ascii_case("wal"));

            let wal_autocheckpoint: i64 = conn
                .query_row("PRAGMA wal_autocheckpoint;", [], |r| r.get(0))
                .expect("wal_autocheckpoint");
            assert_eq!(wal_autocheckpoint, 4096);

            for table in EXPECTED_TABLES {
                let exists: i64 = conn
                    .query_row(
                        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
                        rusqlite::params![table],
                        |r| r.get(0),
                    )
                    .expect("sqlite_master lookup");
                assert_eq!(exists, 1, "missing expected table `{table}`");
            }

            // Reader connection must enforce query_only = ON and identical profile cache/mmap.
            let reader = open_reader_connection(&db_path, profile).expect("open reader");
            let query_only: i64 = reader
                .query_row("PRAGMA query_only;", [], |r| r.get(0))
                .expect("query_only");
            assert_eq!(query_only, 1);
            let r_cache: i64 = reader
                .query_row("PRAGMA cache_size;", [], |r| r.get(0))
                .expect("reader cache");
            assert_eq!(r_cache, expected_cache);
            assert!(reader.execute("DELETE FROM sync_cursors", []).is_err());

            let max_version: i64 = conn
                .query_row("SELECT MAX(version) FROM schema_migrations;", [], |r| {
                    r.get(0)
                })
                .expect("schema version");
            assert_eq!(max_version, CURRENT_SCHEMA_VERSION);

            // Redundant idx_graph_edges_src must be dropped in v2.
            let redundant_idx: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_graph_edges_src'",
                    [],
                    |r| r.get(0),
                )
                .expect("redundant index check");
            assert_eq!(redundant_idx, 0);
        }
    }

    #[test]
    fn v1_database_upgrades_cleanly_to_v2_indexes() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("upgrade_v1.db");
        let conn = Connection::open(&db_path).expect("open raw");
        configure_writer_pragmas(&conn, PodProfile::Standard4Gb).expect("pragmas");
        conn.execute_batch(SCHEMA_V1_DDL).expect("apply v1");
        conn.execute(
            "INSERT INTO schema_migrations (version, applied_at, description) VALUES (1, 100, 'v1')",
            [],
        )
        .expect("record v1");

        // Confirm v1 had the redundant index before upgrade.
        let before: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_graph_edges_src'",
                [],
                |r| r.get(0),
            )
            .expect("before");
        assert_eq!(before, 1);

        run_migrations(&conn).expect("upgrade to v2");
        let after: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_graph_edges_src'",
                [],
                |r| r.get(0),
            )
            .expect("after");
        assert_eq!(after, 0);

        for expected_idx in [
            "idx_work_units_ready_v2",
            "idx_work_units_resume",
            "idx_work_units_program_status_prio",
            "idx_work_units_program_prio",
            "idx_work_units_priority",
            "idx_work_units_program_asset",
            "idx_graph_nodes_program_node",
            "idx_hypothesis_edges_parent_created",
            "idx_hypothesis_edges_child_created",
            "idx_findings_status_seen",
            "idx_findings_seen",
            "idx_delta_events_time",
            "idx_delta_events_kind_time",
            "idx_programs_active_id",
        ] {
            let exists: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = ?1",
                    rusqlite::params![expected_idx],
                    |r| r.get(0),
                )
                .expect("index check");
            assert_eq!(exists, 1, "missing v3/v4 index `{expected_idx}`");
        }

        // Unused asset scope_distance indexes must not exist at v4.
        for dropped_idx in [
            "idx_assets_program_active_dist_id",
            "idx_assets_program_dist_id",
        ] {
            let exists: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = ?1",
                    rusqlite::params![dropped_idx],
                    |r| r.get(0),
                )
                .expect("dropped index check");
            assert_eq!(exists, 0, "unused index `{dropped_idx}` must be dropped");
        }
    }

    #[test]
    fn v3_database_upgrades_to_v4_dropping_unused_asset_dist_indexes_and_error_paths_fail_closed() {
        let dir = TempDir::new().expect("tempdir");

        // 1. V3 database with legacy unused asset distance indexes upgrades cleanly to v4.
        let v3_path = dir.path().join("upgrade_v3.db");
        let conn = Connection::open(&v3_path).expect("open v3");
        configure_writer_pragmas(&conn, PodProfile::Small2Gb).expect("pragmas");
        conn.execute_batch(SCHEMA_V1_DDL).expect("v1");
        conn.execute_batch(SCHEMA_V2_DDL).expect("v2");
        conn.execute_batch(SCHEMA_V3_DDL).expect("v3");
        conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS idx_assets_program_active_dist_id \
                 ON assets(program_id, active, scope_distance ASC, asset_id ASC); \
             CREATE INDEX IF NOT EXISTS idx_assets_program_dist_id \
                 ON assets(program_id, scope_distance ASC, asset_id ASC);",
        )
        .expect("seed legacy dist indexes");
        conn.execute(
            "INSERT INTO schema_migrations (version, applied_at, description) VALUES (3, 300, 'v3')",
            [],
        )
        .expect("record v3");
        run_migrations(&conn).expect("upgrade v3 -> v4");
        let active_dist: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_assets_program_active_dist_id'",
                [],
                |r| r.get(0),
            )
            .expect("check");
        assert_eq!(active_dist, 0);

        // 2. Parent directory creation failure (regular file used as parent directory).
        let blocking_file = dir.path().join("not_a_dir");
        std::fs::write(&blocking_file, b"x").expect("write blocking file");
        let err = open_writer_connection(&blocking_file.join("child.db"), PodProfile::Small2Gb)
            .expect_err("file as parent dir must fail");
        assert!(matches!(err, StoreError::Sqlite(_)));

        // 3. Reader connection on non-existent DB fails cleanly.
        let err = open_reader_connection(&dir.path().join("missing.db"), PodProfile::Small2Gb)
            .expect_err("missing reader db must fail");
        assert!(matches!(err, StoreError::Sqlite(_)));

        // 4. In-memory DB rejects WAL journal_mode fail-closed.
        let mem = Connection::open_in_memory().expect("mem");
        let err = configure_writer_pragmas(&mem, PodProfile::Small2Gb)
            .expect_err("in-memory WAL must fail closed");
        assert!(err.to_string().contains("WAL"));

        // 5. Migration rollback path on read-only connection / corrupt schema_migrations table.
        let ro_reader = open_reader_connection(&v3_path, PodProfile::Small2Gb).expect("ro");
        assert!(run_migrations(&ro_reader).is_ok()); // already at v4 -> zero-write no-op!
        let v0_path = dir.path().join("v0_ro.db");
        let v0_w = Connection::open(&v0_path).expect("v0 write");
        v0_w.execute_batch("CREATE TABLE dummy (id INTEGER);")
            .expect("dummy");
        drop(v0_w);
        let v0_ro = open_reader_connection(&v0_path, PodProfile::Small2Gb).expect("v0 ro");
        let ro_mig_err = run_migrations(&v0_ro).expect_err("v0 migration on read-only must fail");
        assert!(matches!(ro_mig_err, StoreError::Sqlite(_)));

        // Force an error *inside* the migration transaction (after BEGIN IMMEDIATE) to exercise ROLLBACK.
        let bad_path = dir.path().join("bad_mig.db");
        let bad_conn = Connection::open(&bad_path).expect("bad conn");
        configure_writer_pragmas(&bad_conn, PodProfile::Small2Gb).expect("pragmas");
        bad_conn
            .execute_batch(
                "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at INTEGER, description TEXT); \
                 INSERT INTO schema_migrations (version, applied_at, description) VALUES (1, 1, 'v1');",
            )
            .expect("partial v1");
        // Version claims 1, but v1 tables don't exist so v2 CREATE INDEX fails -> hits ROLLBACK!
        let rollback_err =
            run_migrations(&bad_conn).expect_err("missing tables for v2 must fail & rollback");
        assert!(matches!(rollback_err, StoreError::Sqlite(_)));
    }
}
