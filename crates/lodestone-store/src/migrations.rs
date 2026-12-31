//! Idempotent SQLite WAL schema migrations and pod-profile-scaled PRAGMA configuration.

use lodestone_core::{now_unix_secs, PodProfile, SecretRedactor, StoreError};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use std::path::Path;

/// Current schema migration version applied by [`run_migrations`].
pub const CURRENT_SCHEMA_VERSION: i64 = 5;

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

/// Idempotent v5 DDL creating the zero-dep SQLite FTS5 full-text search index over
/// secret-scrubbed programs, assets, findings, and hypotheses (`#400` §4 Rank 4) plus an
/// `O(log N)` `(entity_kind, entity_id) -> fts_rowid` mapping table for fast upserts.
const SCHEMA_V5_DDL: &str = r#"
CREATE TABLE IF NOT EXISTS lodestone_search_fts_map (
    entity_kind TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    fts_rowid INTEGER NOT NULL,
    PRIMARY KEY (entity_kind, entity_id)
);
CREATE VIRTUAL TABLE IF NOT EXISTS lodestone_search_fts USING fts5(
    entity_kind UNINDEXED,
    entity_id UNINDEXED,
    program_id UNINDEXED,
    title,
    body,
    tokenize = 'porter unicode61'
);
"#;

const MAX_FTS_TITLE_BYTES: usize = 512;
const MAX_FTS_BODY_BYTES: usize = 8_192;

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Secret-scrubs and upserts a single entity into `lodestone_search_fts` using the `O(log N)`
/// `lodestone_search_fts_map` rowid index so zero unredacted secrets ever enter FTS5 and bulk
/// upserts never degrade to `O(N^2)`.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] if any SQLite statement fails.
pub(crate) fn upsert_fts_document(
    conn: &Connection,
    entity_kind: &str,
    entity_id: &str,
    program_id: &str,
    raw_title: &str,
    raw_body: &str,
) -> Result<(), StoreError> {
    let redactor = SecretRedactor::new();
    let title_scrubbed = redactor.scrub(raw_title);
    let body_scrubbed = redactor.scrub(raw_body);
    let title = truncate_utf8_bytes(&title_scrubbed, MAX_FTS_TITLE_BYTES);
    let body = truncate_utf8_bytes(&body_scrubbed, MAX_FTS_BODY_BYTES);

    let prev_rowid: Option<i64> = {
        let mut stmt = conn
            .prepare_cached(
                "SELECT fts_rowid FROM lodestone_search_fts_map \
                 WHERE entity_kind = ?1 AND entity_id = ?2",
            )
            .map_err(|e| StoreError::Sqlite(format!("fts map lookup failed: {e}")))?;
        stmt.query_row(params![entity_kind, entity_id], |r| r.get(0))
            .optional()
            .map_err(|e| StoreError::Sqlite(format!("fts map query failed: {e}")))?
    };

    if let Some(old_rowid) = prev_rowid {
        let mut del_stmt = conn
            .prepare_cached("DELETE FROM lodestone_search_fts WHERE rowid = ?1")
            .map_err(|e| StoreError::Sqlite(format!("fts delete prepare failed: {e}")))?;
        del_stmt
            .execute(params![old_rowid])
            .map_err(|e| StoreError::Sqlite(format!("fts delete execute failed: {e}")))?;
    }

    {
        let mut ins_stmt = conn
            .prepare_cached(
                "INSERT INTO lodestone_search_fts \
                 (entity_kind, entity_id, program_id, title, body) \
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )
            .map_err(|e| StoreError::Sqlite(format!("fts insert prepare failed: {e}")))?;
        ins_stmt
            .execute(params![entity_kind, entity_id, program_id, title, body])
            .map_err(|e| StoreError::Sqlite(format!("fts insert execute failed: {e}")))?;
    }
    let new_rowid = conn.last_insert_rowid();

    let mut map_stmt = conn
        .prepare_cached(
            "INSERT INTO lodestone_search_fts_map (entity_kind, entity_id, fts_rowid) \
             VALUES (?1, ?2, ?3) \
             ON CONFLICT(entity_kind, entity_id) DO UPDATE SET fts_rowid = excluded.fts_rowid",
        )
        .map_err(|e| StoreError::Sqlite(format!("fts map upsert prepare failed: {e}")))?;
    map_stmt
        .execute(params![entity_kind, entity_id, new_rowid])
        .map_err(|e| StoreError::Sqlite(format!("fts map upsert execute failed: {e}")))?;
    Ok(())
}

fn backfill_fts_from_existing_tables(conn: &Connection) -> Result<(), StoreError> {
    conn.execute_batch("DELETE FROM lodestone_search_fts; DELETE FROM lodestone_search_fts_map;")
        .map_err(|e| StoreError::Sqlite(format!("fts backfill reset failed: {e}")))?;

    // 1. Backfill `programs`.
    let prog_rows: Vec<(String, String, String, String)> = {
        let mut stmt = conn
            .prepare("SELECT program_id, platform, name, url FROM programs")
            .map_err(|e| StoreError::Sqlite(format!("fts backfill programs prepare: {e}")))?;
        let iter = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .map_err(|e| StoreError::Sqlite(format!("fts backfill programs query: {e}")))?;
        let mut rows = Vec::new();
        for item in iter {
            rows.push(
                item.map_err(|e| StoreError::Sqlite(format!("fts backfill program row: {e}")))?,
            );
        }
        rows
    };
    for (pid, platform, name, url) in prog_rows {
        let title = format!("{name} ({pid})");
        let body = format!("{platform} {pid} {name} {url}");
        upsert_fts_document(conn, "program", &pid, &pid, &title, &body)?;
    }

    // 2. Backfill `assets`.
    let asset_rows: Vec<(String, String, String, String, String)> = {
        let mut stmt = conn
            .prepare(
                "SELECT asset_id, program_id, canonical_value, asset_kind, metadata_json FROM assets",
            )
            .map_err(|e| StoreError::Sqlite(format!("fts backfill assets prepare: {e}")))?;
        let iter = stmt
            .query_map([], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
            })
            .map_err(|e| StoreError::Sqlite(format!("fts backfill assets query: {e}")))?;
        let mut rows = Vec::new();
        for item in iter {
            rows.push(
                item.map_err(|e| StoreError::Sqlite(format!("fts backfill asset row: {e}")))?,
            );
        }
        rows
    };
    for (aid, pid, canonical_value, asset_kind, metadata_json) in asset_rows {
        let body = format!("{asset_kind} {canonical_value} {metadata_json}");
        upsert_fts_document(conn, "asset", &aid, &pid, &canonical_value, &body)?;
    }

    // 3. Backfill `findings`.
    struct BackfillFindingRow {
        key: String,
        pid: String,
        title: String,
        severity: String,
        status: String,
        target_url: String,
        rule_id: String,
        cwe: Option<String>,
        cve: Option<String>,
        evidence_json: String,
    }
    let finding_rows: Vec<BackfillFindingRow> = {
        let mut stmt = conn
            .prepare(
                "SELECT finding_key, program_id, title, severity, status, target_url, rule_id, \
                        cwe_id, cve_id, evidence_json \
                 FROM findings",
            )
            .map_err(|e| StoreError::Sqlite(format!("fts backfill findings prepare: {e}")))?;
        let iter = stmt
            .query_map([], |r| {
                Ok(BackfillFindingRow {
                    key: r.get(0)?,
                    pid: r.get(1)?,
                    title: r.get(2)?,
                    severity: r.get(3)?,
                    status: r.get(4)?,
                    target_url: r.get(5)?,
                    rule_id: r.get(6)?,
                    cwe: r.get(7)?,
                    cve: r.get(8)?,
                    evidence_json: r.get(9)?,
                })
            })
            .map_err(|e| StoreError::Sqlite(format!("fts backfill findings query: {e}")))?;
        let mut rows = Vec::new();
        for item in iter {
            rows.push(
                item.map_err(|e| StoreError::Sqlite(format!("fts backfill finding row: {e}")))?,
            );
        }
        rows
    };
    for row in finding_rows {
        let cwe_s = row.cwe.as_deref().unwrap_or("");
        let cve_s = row.cve.as_deref().unwrap_or("");
        let evidence_excerpt = serde_json::from_str::<serde_json::Value>(&row.evidence_json)
            .ok()
            .and_then(|v| {
                v.get("redacted_evidence")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
            })
            .unwrap_or_default();
        let body = format!(
            "{} {} {} {} {} {} {}",
            row.severity, row.status, row.target_url, row.rule_id, cwe_s, cve_s, evidence_excerpt
        );
        upsert_fts_document(conn, "finding", &row.key, &row.pid, &row.title, &body)?;
    }

    // 4. Backfill `hypotheses`.
    let hyp_rows: Vec<(String, String, String, String, String)> = {
        let mut stmt = conn
            .prepare("SELECT hypothesis_id, program_id, target, vuln_class, state FROM hypotheses")
            .map_err(|e| StoreError::Sqlite(format!("fts backfill hypotheses prepare: {e}")))?;
        let iter = stmt
            .query_map([], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
            })
            .map_err(|e| StoreError::Sqlite(format!("fts backfill hypotheses query: {e}")))?;
        let mut rows = Vec::new();
        for item in iter {
            rows.push(
                item.map_err(|e| StoreError::Sqlite(format!("fts backfill hypothesis row: {e}")))?,
            );
        }
        rows
    };
    for (hid, pid, target, vuln_class, state) in hyp_rows {
        let title = format!("{vuln_class} {target}");
        let body = format!("{state} {vuln_class} {target} {hid}");
        upsert_fts_document(conn, "hypothesis", &hid, &pid, &title, &body)?;
    }

    Ok(())
}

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
    "lodestone_search_fts",
    "lodestone_search_fts_map",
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
            conn.execute_batch(SCHEMA_V2_DDL).map_err(|e| {
                StoreError::Sqlite(format!("v2 index optimization DDL failed: {e}"))
            })?;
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
            conn.execute_batch(SCHEMA_V3_DDL).map_err(|e| {
                StoreError::Sqlite(format!("v3 index optimization DDL failed: {e}"))
            })?;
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
                    4_i64,
                    now,
                    "LODESTONE v4 drop unused asset scope_distance indexes"
                ],
            )
            .map_err(|e| {
                StoreError::Sqlite(format!("recording v4 schema_migrations failed: {e}"))
            })?;
            current = 4;
        }

        if current < 5 {
            conn.execute_batch(SCHEMA_V5_DDL)
                .map_err(|e| StoreError::Sqlite(format!("v5 FTS5 search DDL failed: {e}")))?;
            backfill_fts_from_existing_tables(conn)?;
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at, description) \
                 VALUES (?1, ?2, ?3)",
                rusqlite::params![
                    CURRENT_SCHEMA_VERSION,
                    now,
                    "LODESTONE v5 SQLite FTS5 secret-scrubbed full-text search index & backfill"
                ],
            )
            .map_err(|e| {
                StoreError::Sqlite(format!("recording v5 schema_migrations failed: {e}"))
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

    #[test]
    fn v4_database_upgrades_to_v5_fts5_with_secret_scrubbed_backfill() {
        let dir = TempDir::new().expect("tempdir");
        let v4_path = dir.path().join("upgrade_v4.db");
        let conn = Connection::open(&v4_path).expect("open v4");
        configure_writer_pragmas(&conn, PodProfile::Small2Gb).expect("pragmas");
        conn.execute_batch(SCHEMA_V1_DDL).expect("v1");
        conn.execute_batch(SCHEMA_V2_DDL).expect("v2");
        conn.execute_batch(SCHEMA_V3_DDL).expect("v3");
        conn.execute_batch(SCHEMA_V4_DDL).expect("v4");
        conn.execute(
            "INSERT INTO schema_migrations (version, applied_at, description) VALUES (4, 400, 'v4')",
            [],
        )
        .expect("record v4");

        // Seed v4 rows across programs, assets, findings (with raw Bearer secret!), and hypotheses.
        let synthetic_tok = ["bearer", "live", "backfill", "secret999"].join("_");
        let evidence_json = serde_json::json!({
            "redacted_evidence": format!("Authorization: Bearer {synthetic_tok}\nGraphQL IDOR proof")
        })
        .to_string();
        conn.execute(
            "INSERT INTO programs (program_id, platform, name, url, active, offers_bounty, managed, \
                policy_json, payout_table_json, includes_json, excludes_json, scope_blake3, \
                policy_blake3, fetched_at_unix, updated_at, sync_seq) \
             VALUES ('hackerone:acme', 'hackerone', 'Acme Payments', 'https://hackerone.com/acme', \
                     1, 1, 1, '{}', '{}', '[]', '[]', 's1', 'p1', 100, 100, 1)",
            [],
        )
        .expect("seed program");
        conn.execute(
            "INSERT INTO assets (asset_id, program_id, canonical_value, asset_kind, scope_distance, \
                hop_depth, active, first_seen_at, last_seen_at, metadata_json, updated_at, sync_seq) \
             VALUES ('ast_1', 'hackerone:acme', 'checkout.acme.example', 'fqdn', 0, 0, 1, 100, 100, \
                     '{\"tech\":\"nextjs\"}', 100, 2)",
            [],
        )
        .expect("seed asset");
        conn.execute(
            "INSERT INTO findings (finding_key, program_id, platform, target_url, rule_id, matcher_name, \
                title, severity, status, cwe_id, cve_id, cvss_vector, cvss_score, evidence_json, \
                first_seen_unix, last_seen_unix, updated_at, sync_seq) \
             VALUES ('fk_1', 'hackerone:acme', 'hackerone', 'https://checkout.acme.example/api', \
                     'idor-graphql', 'body', 'GraphQL IDOR on Billing', 'high', 'pending_human_review', \
                     'CWE-639', NULL, NULL, 8.2, ?1, 100, 100, 100, 3)",
            params![evidence_json],
        )
        .expect("seed finding");
        conn.execute(
            "INSERT INTO hypotheses (hypothesis_id, program_id, target, vuln_class, state, log_odds, \
                probe_budget_remaining, stagnant_probe_streak, hypothesis_json, created_at_unix, \
                updated_at_unix, sync_seq) \
             VALUES ('hyp_1', 'hackerone:acme', 'https://checkout.acme.example/graphql', 'CWE-639', \
                     'probing', 1.2, 6, 0, '{}', 100, 100, 4)",
            [],
        )
        .expect("seed hypothesis");

        run_migrations(&conn).expect("upgrade v4 -> v5");

        let max_ver: i64 = conn
            .query_row("SELECT MAX(version) FROM schema_migrations", [], |r| {
                r.get(0)
            })
            .expect("ver");
        assert_eq!(max_ver, 5);

        let fts_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM lodestone_search_fts", [], |r| {
                r.get(0)
            })
            .expect("fts count");
        assert_eq!(fts_count, 4);

        // Verify raw secret was scrubbed before entering FTS5!
        let leaked_hits: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM lodestone_search_fts WHERE lodestone_search_fts MATCH ?1",
                params![format!("\"{synthetic_tok}\"")],
                |r| r.get(0),
            )
            .expect("leak check");
        assert_eq!(leaked_hits, 0, "unredacted secret must never enter FTS5");

        let idor_hits: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM lodestone_search_fts WHERE lodestone_search_fts MATCH '\"graphql\"* \"idor\"*'",
                [],
                |r| r.get(0),
            )
            .expect("idor match");
        assert_eq!(idor_hits, 1);
    }
}
