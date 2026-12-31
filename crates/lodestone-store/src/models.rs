//! Typed persistence models, telemetry counters, and Chaos hash-blob codecs for `lodestone-store`.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::Duration;

use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use lodestone_core::{PodProfile, ShardConfig, Stage, StoreError};
use serde::{Deserialize, Serialize};

/// Default maximum number of operations accumulated in a batched write transaction.
pub const DEFAULT_BATCH_MAX_OPS: usize = 128;

/// Default maximum latency before flushing pending batched writes (250 ms).
pub const DEFAULT_BATCH_FLUSH_INTERVAL: Duration = Duration::from_millis(250);

/// Default interval between periodic `PRAGMA wal_checkpoint(PASSIVE)` passes (60 s).
pub const DEFAULT_CHECKPOINT_INTERVAL: Duration = Duration::from_secs(60);

/// Default WAL file size ceiling (32 MiB) above which periodic checkpointing escalates to `TRUNCATE`.
pub const DEFAULT_WAL_TRUNCATE_THRESHOLD_BYTES: u64 = 32 * 1024 * 1024;

/// Default upper bound on concurrent in-flight write commands queued to the SQLite actor.
pub const DEFAULT_MAX_IN_FLIGHT_WRITES: usize = 4096;

/// Hard decompression cap for Chaos `seen_hashes_zblob` (64 MiB uncompressed = 8M `u64` hashes).
pub const MAX_CHAOS_HASH_BLOB_UNCOMPRESSED_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum row limit accepted by paginated store queries (prevents `usize::MAX as i64 == -1`
/// SQLite unbounded `LIMIT -1` OOM attacks).
pub const MAX_QUERY_LIMIT: usize = 10_000;

/// Safely clamps a `usize` query limit into `[0, MAX_QUERY_LIMIT]` as a non-negative SQLite `i64`.
#[must_use]
pub(crate) fn clamp_query_limit(limit: usize) -> i64 {
    i64::try_from(limit.min(MAX_QUERY_LIMIT)).unwrap_or(10_000)
}

/// Compact RFC 4648 base64 serde helper for binary blob fields in synced CRDT records
/// (~1.33x JSON overhead instead of ~3.6x JSON `[u8]` byte arrays), while still accepting
/// legacy JSON byte arrays on deserialization for backwards compatibility.
mod serde_bytes_b64 {
    use std::fmt;

    use serde::de::{self, SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};

    pub(crate) fn serialize<S>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let encoded = crate::sync::base64_encode(bytes);
        serializer.serialize_str(&encoded)
    }

    pub(crate) fn deserialize<'de, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct BytesOrBase64Visitor;

        impl<'de> Visitor<'de> for BytesOrBase64Visitor {
            type Value = Vec<u8>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a standard base64 string or a JSON array of u8 bytes")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                crate::sync::base64_decode(v).map_err(de::Error::custom)
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let cap = seq.size_hint().unwrap_or(0).min(64 * 1024);
                let mut out = Vec::with_capacity(cap);
                while let Some(b) = seq.next_element::<u8>()? {
                    out.push(b);
                }
                Ok(out)
            }
        }

        deserializer.deserialize_any(BytesOrBase64Visitor)
    }
}

/// Runtime configuration for [`crate::LodestoneStore`].
#[derive(Debug, Clone)]
pub struct StoreConfig {
    /// Path to the file-backed SQLite database (WAL mode requires a filesystem path).
    pub db_path: PathBuf,
    /// Hardware pod profile controlling SQLite `cache_size`, `mmap_size`, and reader pool size.
    pub profile: PodProfile,
    /// Logical shard identifier stamped onto local CRDT bandit contributions (e.g. `"shard:0/1"`).
    pub shard_id: String,
    /// Maximum batched write operations committed in a single transaction (default `128`).
    pub batch_max_ops: usize,
    /// Maximum wait duration before flushing a partial write batch (default `250 ms`).
    pub batch_flush_interval: Duration,
    /// Interval between periodic `PRAGMA wal_checkpoint(PASSIVE)` runs (default `60 s`).
    pub checkpoint_interval: Duration,
    /// WAL byte ceiling above which checkpointing upgrades to `TRUNCATE` (default `32 MiB`).
    pub wal_truncate_threshold_bytes: u64,
    /// Maximum in-flight write requests permitted before applying async backpressure.
    pub max_in_flight_writes: usize,
}

impl StoreConfig {
    /// Creates a [`StoreConfig`] for `db_path` scaled to `profile`.
    #[must_use]
    pub fn new(db_path: impl Into<PathBuf>, profile: PodProfile) -> Self {
        Self {
            db_path: db_path.into(),
            profile,
            shard_id: "shard:0/1".to_owned(),
            batch_max_ops: DEFAULT_BATCH_MAX_OPS,
            batch_flush_interval: DEFAULT_BATCH_FLUSH_INTERVAL,
            checkpoint_interval: DEFAULT_CHECKPOINT_INTERVAL,
            wal_truncate_threshold_bytes: DEFAULT_WAL_TRUNCATE_THRESHOLD_BYTES,
            max_in_flight_writes: DEFAULT_MAX_IN_FLIGHT_WRITES,
        }
    }

    /// Configures the logical shard identity from a [`ShardConfig`].
    #[must_use]
    pub fn with_shard(mut self, shard: ShardConfig) -> Self {
        self.shard_id = format!("shard:{}/{}", shard.index, shard.total);
        self
    }

    /// Overrides the maximum batched write size (clamped to `>= 1`).
    #[must_use]
    pub fn with_batch_max_ops(mut self, max_ops: usize) -> Self {
        self.batch_max_ops = max_ops.max(1);
        self
    }

    /// Overrides the batched write flush interval.
    #[must_use]
    pub fn with_batch_flush_interval(mut self, interval: Duration) -> Self {
        self.batch_flush_interval = interval;
        self
    }

    /// Overrides the periodic passive WAL checkpoint interval.
    #[must_use]
    pub fn with_checkpoint_interval(mut self, interval: Duration) -> Self {
        self.checkpoint_interval = interval;
        self
    }

    /// Overrides the WAL byte threshold for automatic `TRUNCATE` escalation.
    #[must_use]
    pub fn with_wal_truncate_threshold_bytes(mut self, bytes: u64) -> Self {
        self.wal_truncate_threshold_bytes = bytes;
        self
    }

    /// Overrides the maximum in-flight write queue bound (clamped to `>= 1`).
    #[must_use]
    pub fn with_max_in_flight_writes(mut self, max_in_flight: usize) -> Self {
        self.max_in_flight_writes = max_in_flight.max(1);
        self
    }
}

/// Persisted immutable history snapshot of a program's scope & policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeSnapshotRecord {
    /// Deterministic or unique snapshot ID.
    pub snapshot_id: String,
    /// Owning program ID.
    pub program_id: String,
    /// BLAKE3 digest of canonical sorted scope rules.
    pub scope_blake3: String,
    /// BLAKE3 digest of canonical policy JSON.
    pub policy_blake3: String,
    /// Serialized include rules JSON.
    pub includes_json: String,
    /// Serialized exclude rules JSON.
    pub excludes_json: String,
    /// Serialized policy JSON.
    pub policy_json: String,
    /// UNIX timestamp (seconds) when captured.
    pub captured_at: i64,
}

/// Outcome returned by an atomic [`crate::LodestoneStore::scope_snapshot_swap`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeSwapResult {
    /// Snapshot ID inserted into `scope_snapshots`.
    pub snapshot_id: String,
    /// Number of newly inserted `delta_events` rows.
    pub delta_events_inserted: u64,
    /// Number of active/queued `work_units` atomically cancelled due to scope revocation or exclusions.
    pub work_units_cancelled: u64,
    /// Number of active `assets` rows deactivated due to newly excluded or removed scope rules.
    pub assets_deactivated: u64,
    /// Number of non-terminal `hypotheses` marked `blocked_compliance` on excluded targets.
    pub hypotheses_blocked: u64,
}

/// Canonical persisted asset entry (`UNIQUE(program_id, canonical_value)`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetRecord {
    /// Deterministic asset ID (`blake3(program_id || "\0" || canonical_value)[..24]`).
    pub asset_id: String,
    /// Owning program ID.
    pub program_id: String,
    /// Normalized canonical value (e.g. lowercase FQDN, URL, CIDR, or repo key).
    pub canonical_value: String,
    /// Asset kind label (e.g. `"fqdn"`, `"url"`, `"ip"`, `"cidr"`, `"repo"`).
    pub asset_kind: String,
    /// BBOT-style scope distance (`0` = in-scope active, `1` = passive affiliate/bucket/CNAME).
    pub scope_distance: u8,
    /// Discovery hop depth (`<= 2`).
    pub hop_depth: u8,
    /// Whether this asset is currently active in scope.
    pub active: bool,
    /// UNIX timestamp (seconds) first observed.
    pub first_seen_at: i64,
    /// UNIX timestamp (seconds) last observed.
    pub last_seen_at: i64,
    /// Compact JSON metadata payload.
    pub metadata_json: String,
    /// Last modification timestamp (UNIX seconds) for LWW CRDT merge.
    pub updated_at: i64,
}

impl AssetRecord {
    /// Computes the canonical deterministic `asset_id` for `(program_id, canonical_value)`.
    #[must_use]
    pub fn deterministic_id(program_id: &str, canonical_value: &str) -> String {
        let mut material = Vec::with_capacity(program_id.len() + canonical_value.len() + 1);
        material.extend_from_slice(program_id.as_bytes());
        material.push(0x00);
        material.extend_from_slice(canonical_value.as_bytes());
        let hex = lodestone_core::blake3_hex(&material);
        format!("ast_{}", &hex[..24])
    }
}

/// Historical stage observation snapshot for an asset (`asset_snapshots`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetSnapshot {
    /// Unique snapshot identifier.
    pub snapshot_id: String,
    /// Owning program ID.
    pub program_id: String,
    /// Asset identifier.
    pub asset_id: String,
    /// Pipeline stage that produced this observation.
    pub stage: Stage,
    /// Content-addressed BLAKE3 hash of the normalized observation payload.
    pub content_blake3: String,
    /// Serialized observation JSON (e.g. HTTP/TLS/DNS/OriginBaseline).
    pub snapshot_json: String,
    /// Observation timestamp (UNIX seconds).
    pub observed_at: i64,
    /// Last modification timestamp (UNIX seconds).
    pub updated_at: i64,
}

/// Historical semantic artifact snapshot for Next.js/Vite/OpenAPI/GraphQL diffing (`artifact_snapshots`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactSnapshot {
    /// Unique snapshot identifier.
    pub snapshot_id: String,
    /// Owning program ID.
    pub program_id: String,
    /// Origin URL (e.g. `"https://app.example.com"`).
    pub origin: String,
    /// Artifact class (`"nextjs_manifest"`, `"vite_manifest"`, `"sourcemap"`, `"openapi"`, `"graphql"`).
    pub artifact_kind: String,
    /// Current canonical JCS BLAKE3 hash.
    pub content_blake3: String,
    /// Previous canonical JCS BLAKE3 hash (`None` on first capture).
    pub previous_blake3: Option<String>,
    /// Serialized [`lodestone_core::ArtifactDiffSummary`] or raw normalized artifact JSON.
    pub diff_summary_json: String,
    /// Capture timestamp (UNIX seconds).
    pub captured_at: i64,
    /// Last modification timestamp (UNIX seconds).
    pub updated_at: i64,
}

/// Content-addressed incremental stage completion watermark (`stage_watermarks`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageWatermark {
    /// Owning program ID.
    pub program_id: String,
    /// Asset identifier.
    pub asset_id: String,
    /// Pipeline stage.
    pub stage: Stage,
    /// BLAKE3 digest of last processed input/output state.
    pub content_blake3: String,
    /// UNIX timestamp (seconds) of last completion.
    pub last_completed_at: i64,
    /// Compact metadata JSON (e.g. template bundle digest or cursor).
    pub metadata_json: String,
    /// Last modification timestamp (UNIX seconds).
    pub updated_at: i64,
}

/// Directed chain link between two persisted hypotheses (`hypothesis_edges`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HypothesisEdge {
    /// Upstream parent hypothesis ID.
    pub parent_hypothesis_id: String,
    /// Downstream child hypothesis ID.
    pub child_hypothesis_id: String,
    /// Relationship tag (e.g. `"chains_to"`, `"enables"`, `"escalates"`).
    pub relation: String,
    /// Creation timestamp (UNIX seconds).
    pub created_at: i64,
    /// Last update timestamp (UNIX seconds).
    pub updated_at: i64,
}

/// Persisted incremental state for a `chaos.projectdiscovery.io` tracked program (`chaos_program_state`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChaosProgramState {
    /// Canonical program ID (`PRIMARY KEY`).
    pub program_id: String,
    /// Program display name from Chaos `index.json`.
    pub chaos_name: String,
    /// Pinned Chaos `.zip` URL.
    pub chaos_url: String,
    /// Last HTTP `ETag` header observed.
    pub etag: Option<String>,
    /// Last HTTP `Last-Modified` header observed.
    pub last_modified: Option<String>,
    /// Last RFC 3339 nanosecond `last_updated` timestamp from Chaos `index.json` or Boresight seed.
    pub last_updated: String,
    /// Last observed subdomain count.
    pub last_count: u64,
    /// Gzip-compressed sorted little-endian `u64` BLAKE3 prefixes of previously seen FQDNs.
    #[serde(with = "serde_bytes_b64")]
    pub seen_hashes_zblob: Vec<u8>,
    /// Last modification timestamp (UNIX seconds).
    pub updated_at: i64,
}

/// Lightweight blob-less metadata projection of [`ChaosProgramState`] (`chaos_program_state`).
///
/// Omits `seen_hashes_zblob` so dashboard/control-plane snapshots never read megabytes of
/// compressed subdomain hash blobs from SQLite when only counts and watermarks are needed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChaosProgramSummary {
    /// Canonical program ID (`PRIMARY KEY`).
    pub program_id: String,
    /// Program display name from Chaos `index.json`.
    pub chaos_name: String,
    /// Pinned Chaos `.zip` URL.
    pub chaos_url: String,
    /// Last HTTP `ETag` header observed.
    pub etag: Option<String>,
    /// Last HTTP `Last-Modified` header observed.
    pub last_modified: Option<String>,
    /// Last RFC 3339 nanosecond `last_updated` timestamp from Chaos `index.json` or Boresight seed.
    pub last_updated: String,
    /// Last observed subdomain count.
    pub last_count: u64,
    /// Last modification timestamp (UNIX seconds).
    pub updated_at: i64,
}

/// Cross-program tech-stack to CWE transfer-learning prior (`stack_cwe_priors`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StackCwePrior {
    /// Canonical normalized technology-stack fingerprint.
    pub stack_fingerprint: String,
    /// Target CWE identifier (e.g. `"CWE-639"`).
    pub cwe_id: String,
    /// Beta prior positive pseudo-count `alpha`.
    pub alpha: f64,
    /// Beta prior negative pseudo-count `beta`.
    pub beta: f64,
    /// Total labeled observations backing this prior.
    pub sample_count: u64,
    /// Cached posterior mean probability `alpha / (alpha + beta)`.
    pub prior_prob: f64,
    /// Auxiliary JSON metadata (e.g. source handles or CVEs).
    pub metadata_json: String,
    /// Last modification timestamp (UNIX seconds).
    pub updated_at: i64,
}

/// Persisted LeJEPA latent vulnerability prototype centroid (`latent_prototypes`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatentPrototype {
    /// Unique prototype identifier.
    pub prototype_id: String,
    /// Vulnerability class / CWE label.
    pub vuln_class: String,
    /// Associated tech stack tag.
    pub stack_tag: String,
    /// Packed little-endian IEEE-754 `f32` centroid vector bytes.
    #[serde(with = "serde_bytes_b64")]
    pub centroid_blob: Vec<u8>,
    /// Effective hypersphere radius in latent space.
    pub radius: f64,
    /// Number of verified samples supporting this prototype.
    pub support_count: u64,
    /// Last modification timestamp (UNIX seconds).
    pub updated_at: i64,
}

/// Single calibration/scorecard observation row (`calibration_telemetry`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationSample {
    /// Unique sample identifier.
    pub sample_id: String,
    /// Corresponding [`lodestone_core::DecisionReceipt::decision_id`].
    pub decision_id: String,
    /// AI tier that produced the prediction (`0`, `1`, `15`, `2`, `3`).
    pub tier_used: u8,
    /// Task label (e.g. `"next_stage"`, `"fp_filter"`).
    pub task: String,
    /// Calibrated probability emitted by the AI tier (`[0.0, 1.0]`).
    pub predicted_prob: f64,
    /// Baseline Tier-0 probability for Brier Skill Score comparison (`[0.0, 1.0]`).
    pub baseline_prob: f64,
    /// Optional binary ground-truth label (`Some(true)` = corroborated, `Some(false)` = FP/refuted).
    pub observed_outcome: Option<bool>,
    /// Optional time-to-first-verified-bug in seconds on causal delta fast-track.
    pub ttfvb_secs: Option<f64>,
    /// Pod-seconds saved by STADS optimal stopping on this sample.
    pub pod_secs_saved: f64,
    /// UNIX timestamp (seconds) when recorded.
    pub recorded_at: i64,
    /// Last update timestamp (UNIX seconds).
    pub updated_at: i64,
}

/// Additive local update applied to a shard's bandit sufficient statistics (`bandit_state`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BanditShardDelta {
    /// Logical bandit key (e.g. `"hackerone:acme:targeted_detection"` or `"global:lints"`).
    pub bandit_key: String,
    /// Positive Beta/Thompson increment (`>= 0.0`).
    pub alpha_delta: f64,
    /// Negative Beta/Thompson increment (`>= 0.0`).
    pub beta_delta: f64,
    /// Number of pulls added (`>= 0`).
    pub pulls_delta: u64,
    /// Observed reward sum added.
    pub reward_delta: f64,
    /// Optional additive LinTS sufficient-statistics matrix delta `phi * phi^T` (e.g. 576 floats).
    pub lints_a_delta: Vec<f64>,
    /// Optional additive LinTS sufficient-statistics RHS delta `y * phi` (e.g. 24 floats).
    pub lints_b_delta: Vec<f64>,
    /// Observation timestamp (UNIX seconds).
    pub updated_at: i64,
}

/// Per-shard monotonic sufficient-statistics state (the ACI CRDT unit synced across fleet pods).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BanditShardContribution {
    /// Logical bandit key.
    pub bandit_key: String,
    /// Originating shard identifier (e.g. `"shard:0/2"`).
    pub source_shard: String,
    /// Cumulative positive Beta/Thompson statistic from `source_shard`.
    pub alpha: f64,
    /// Cumulative negative Beta/Thompson statistic from `source_shard`.
    pub beta: f64,
    /// Cumulative pull count from `source_shard`.
    pub pulls: u64,
    /// Cumulative reward sum from `source_shard`.
    pub reward_sum: f64,
    /// Cumulative LinTS outer-product sufficient statistics `sum(phi * phi^T)` from `source_shard`.
    pub lints_a: Vec<f64>,
    /// Cumulative LinTS reward-feature sufficient statistics `sum(y * phi)` from `source_shard`.
    pub lints_b: Vec<f64>,
    /// Last modification timestamp (UNIX seconds).
    pub updated_at: i64,
}

/// Materialized fleet-wide merged bandit state stored in `bandit_state`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BanditStateRecord {
    /// Logical bandit key (`PRIMARY KEY`).
    pub bandit_key: String,
    /// Merged positive Beta/Thompson sufficient statistic across all shards.
    pub alpha: f64,
    /// Merged negative Beta/Thompson sufficient statistic across all shards.
    pub beta: f64,
    /// Merged pull count across all shards.
    pub pulls: u64,
    /// Merged reward sum across all shards.
    pub reward_sum: f64,
    /// Merged LinTS outer-product matrix sum `sum_s A_s`.
    pub lints_a: Vec<f64>,
    /// Merged LinTS reward-feature vector sum `sum_s b_s`.
    pub lints_b: Vec<f64>,
    /// Last modification timestamp (UNIX seconds).
    pub updated_at: i64,
}

/// Persisted LeJEPA model checkpoint with integrity CRC32 (`jepa_checkpoints`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JepaCheckpointRecord {
    /// Unique checkpoint identifier.
    pub checkpoint_id: String,
    /// Architecture / schema version tag.
    pub model_version: String,
    /// Training step count.
    pub step_count: u64,
    /// Exponential moving average loss.
    pub loss_ema: f64,
    /// CRC32 checksum of `weights_zblob`.
    pub crc32: u32,
    /// Gzip-compressed serialized model weights.
    #[serde(with = "serde_bytes_b64")]
    pub weights_zblob: Vec<u8>,
    /// Auxiliary metrics JSON.
    pub metrics_json: String,
    /// Creation timestamp (UNIX seconds).
    pub created_at: i64,
    /// Last modification timestamp (UNIX seconds).
    pub updated_at: i64,
}

/// Append-only compliance and decision audit log entry (`audit_log`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditLogEntry {
    /// Unique audit entry ID.
    pub audit_id: String,
    /// Categorized event name (e.g. `"scope_swap"`, `"lease_dead_letter"`, `"sync_import"`).
    pub event_type: String,
    /// Optional owning program ID.
    pub program_id: Option<String>,
    /// Subsystem or worker actor name.
    pub actor: String,
    /// Short redacted human-readable summary.
    pub summary: String,
    /// Structured JSON detail payload.
    pub detail_json: String,
    /// UNIX timestamp (seconds) when recorded.
    pub recorded_at: i64,
}

/// Persisted logical synchronization cursor for a peer shard or export stream (`sync_cursors`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncCursorRecord {
    /// Peer or logical cursor key (e.g. `"shard:0/2"` or `"local_export"`).
    pub peer_id: String,
    /// Highest local `sync_seq` exported to this peer.
    pub last_exported_seq: i64,
    /// Highest remote `cursor_to` imported from this peer.
    pub last_imported_seq: i64,
    /// BLAKE3 Merkle v2 root hex of the most recent bundle exported to this peer.
    pub last_exported_merkle_blake3: Option<String>,
    /// BLAKE3 Merkle v2 root hex of the most recent bundle imported from this peer.
    pub last_imported_merkle_blake3: Option<String>,
    /// Last modification timestamp (UNIX seconds).
    pub updated_at: i64,
}

/// WAL checkpoint mode executed by the writer actor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WalCheckpointMode {
    /// Non-blocking `PRAGMA wal_checkpoint(PASSIVE)`.
    Passive,
    /// Truncating `PRAGMA wal_checkpoint(TRUNCATE)`.
    Truncate,
}

/// Diagnostics returned by a WAL checkpoint invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalCheckpointStats {
    /// Mode executed.
    pub mode: WalCheckpointMode,
    /// Non-zero if SQLite could not checkpoint all frames due to active readers (`busy` column).
    pub busy: i64,
    /// Total frames currently in the WAL file (`log` column).
    pub log_frames: i64,
    /// Frames successfully moved back to the main DB file (`checkpointed` column).
    pub checkpointed_frames: i64,
    /// WAL file size in bytes immediately before checkpointing.
    pub wal_bytes_before: u64,
    /// WAL file size in bytes immediately after checkpointing.
    pub wal_bytes_after: u64,
}

/// Outcome of reclaiming expired work-unit leases.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseReclaimStats {
    /// Expired leases returned to `queued` for crash recovery.
    pub requeued: u64,
    /// Expired leases moved to `failed_permanent` dead-letter (`attempt_count >= max_attempts`).
    pub dead_lettered: u64,
}

/// Live operational telemetry snapshot exposed by [`crate::LodestoneStore::metrics`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreMetrics {
    /// Total immediate `BEGIN IMMEDIATE` RPC transactions committed.
    pub immediate_writes: u64,
    /// Total individual batched write operations committed.
    pub batched_ops_committed: u64,
    /// Total batched transactions flushed.
    pub batch_flushes: u64,
    /// Total `SQLITE_BUSY` errors encountered across writer and read pool (target: `0`).
    pub sqlite_busy_errors: u64,
    /// Total `PRAGMA wal_checkpoint(PASSIVE)` calls executed.
    pub wal_checkpoints_passive: u64,
    /// Total `PRAGMA wal_checkpoint(TRUNCATE)` calls executed.
    pub wal_checkpoints_truncate: u64,
    /// Last measured WAL file size in bytes.
    pub last_wal_bytes: u64,
    /// Configured size of the `spawn_blocking` read-only connection pool.
    pub read_pool_size: usize,
}

/// BM25-ranked full-text search hit returned by [`crate::LodestoneStore::search_fts`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    /// Indexed entity category (`"program"`, `"asset"`, `"finding"`, or `"hypothesis"`).
    pub entity_kind: String,
    /// Primary identifier of the matched entity (`program_id`, `asset_id`, `finding_key`, or `hypothesis_id`).
    pub entity_id: String,
    /// Owning program identifier.
    pub program_id: String,
    /// Secret-scrubbed display title.
    pub title: String,
    /// Secret-scrubbed FTS5 match snippet.
    pub snippet: String,
    /// Non-negative BM25 relevance score derived from SQLite FTS5 `-bm25()` (higher = more relevant).
    pub bm25_score: f64,
}

/// Encodes a slice of 64-bit FQDN BLAKE3 prefixes into a canonical gzip-compressed
/// sorted & deduplicated little-endian byte blob (`chaos_program_state.seen_hashes_zblob`).
///
/// # Errors
/// Returns [`StoreError::Serialization`] if gzip compression fails.
pub fn encode_seen_hashes_zblob(hashes: &[u64]) -> Result<Vec<u8>, StoreError> {
    let mut sorted = hashes.to_vec();
    sorted.sort_unstable();
    sorted.dedup();

    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    for h in sorted {
        encoder
            .write_all(&h.to_le_bytes())
            .map_err(|e| StoreError::Serialization(format!("gzip write failed: {e}")))?;
    }
    encoder
        .finish()
        .map_err(|e| StoreError::Serialization(format!("gzip finish failed: {e}")))
}

/// Decodes a `chaos_program_state.seen_hashes_zblob` back into a sorted vector of `u64`
/// BLAKE3 prefixes, enforcing a strict decompression-bomb ceiling
/// ([`MAX_CHAOS_HASH_BLOB_UNCOMPRESSED_BYTES`]).
///
/// # Errors
/// Returns [`StoreError::Serialization`] if the blob is corrupt, truncated, or exceeds the cap.
pub fn decode_seen_hashes_zblob(zblob: &[u8]) -> Result<Vec<u64>, StoreError> {
    if zblob.is_empty() {
        return Ok(Vec::new());
    }
    let decoder = MultiGzDecoder::new(zblob);
    let mut limited = decoder.take(MAX_CHAOS_HASH_BLOB_UNCOMPRESSED_BYTES + 1);
    let mut raw = Vec::new();
    limited
        .read_to_end(&mut raw)
        .map_err(|e| StoreError::Serialization(format!("gzip decode failed: {e}")))?;
    if (raw.len() as u64) > MAX_CHAOS_HASH_BLOB_UNCOMPRESSED_BYTES {
        return Err(StoreError::Serialization(format!(
            "seen_hashes_zblob exceeded uncompressed cap of {MAX_CHAOS_HASH_BLOB_UNCOMPRESSED_BYTES} bytes"
        )));
    }
    if raw.len() % 8 != 0 {
        return Err(StoreError::Serialization(format!(
            "seen_hashes_zblob length {} is not a multiple of 8 bytes",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(raw.len() / 8);
    for chunk in raw.chunks_exact(8) {
        out.push(u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]));
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_query_limit_bounds_zero_normal_and_usize_max() {
        assert_eq!(clamp_query_limit(0), 0);
        assert_eq!(clamp_query_limit(1), 1);
        assert_eq!(clamp_query_limit(250), 250);
        assert_eq!(clamp_query_limit(MAX_QUERY_LIMIT), MAX_QUERY_LIMIT as i64);
        assert_eq!(clamp_query_limit(usize::MAX), MAX_QUERY_LIMIT as i64);
    }

    #[test]
    fn zblob_codec_handles_multi_member_gzip_sorting_dedup_truncation_and_bomb() {
        // Multi-member gzip with unsorted + duplicate hashes decodes to sorted unique set.
        let mut enc1 = GzEncoder::new(Vec::new(), Compression::fast());
        for h in [30_u64, 10_u64, 20_u64] {
            enc1.write_all(&h.to_le_bytes()).expect("w1");
        }
        let mut combined = enc1.finish().expect("f1");

        let mut enc2 = GzEncoder::new(Vec::new(), Compression::fast());
        for h in [20_u64, 5_u64, 40_u64] {
            enc2.write_all(&h.to_le_bytes()).expect("w2");
        }
        combined.extend_from_slice(&enc2.finish().expect("f2"));

        let decoded = decode_seen_hashes_zblob(&combined).expect("multi-member decode");
        assert_eq!(decoded, vec![5, 10, 20, 30, 40]);

        // Empty blob decodes to empty Vec.
        assert!(decode_seen_hashes_zblob(&[]).expect("empty").is_empty());

        // Non-multiple-of-8 payload fails cleanly.
        let mut bad_len_enc = GzEncoder::new(Vec::new(), Compression::fast());
        bad_len_enc.write_all(&[1, 2, 3, 4, 5]).expect("w");
        let bad_len = bad_len_enc.finish().expect("f");
        assert!(decode_seen_hashes_zblob(&bad_len).is_err());

        // Gzip bomb exceeding MAX_CHAOS_HASH_BLOB_UNCOMPRESSED_BYTES fails closed!
        let mut bomb_enc = GzEncoder::new(Vec::new(), Compression::best());
        let chunk = vec![0_u8; 1024 * 1024];
        for _ in 0..65 {
            bomb_enc.write_all(&chunk).expect("bomb write");
        }
        let bomb = bomb_enc.finish().expect("bomb finish");
        let err = decode_seen_hashes_zblob(&bomb).expect_err("bomb must be rejected");
        assert!(err.to_string().contains("exceeded uncompressed cap"));
    }

    #[test]
    fn blob_fields_serialize_compact_base64_and_accept_legacy_byte_arrays() {
        let proto = LatentPrototype {
            prototype_id: "p1".into(),
            vuln_class: "CWE-79".into(),
            stack_tag: "rust".into(),
            centroid_blob: vec![0x01, 0x02, 0x03, 0xff],
            radius: 0.5,
            support_count: 1,
            updated_at: 100,
        };
        let json = serde_json::to_string(&proto).expect("serialize");
        // Compact base64 string `"AQID/w=="`, NOT `[1,2,3,255]`.
        assert!(json.contains("\"AQID/w==\""));
        let rt: LatentPrototype = serde_json::from_str(&json).expect("deserialize b64");
        assert_eq!(rt, proto);

        // Legacy JSON byte-array format still deserializes cleanly for backwards compatibility.
        let legacy = json.replace("\"AQID/w==\"", "[1,2,3,255]");
        let rt_legacy: LatentPrototype = serde_json::from_str(&legacy).expect("deserialize legacy");
        assert_eq!(rt_legacy, proto);
    }
}
