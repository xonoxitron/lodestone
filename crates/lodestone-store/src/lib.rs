//! `lodestone-store` — Dedicated OS-thread SQLite WAL single-writer actor, `spawn_blocking`
//! read-only pool, resumable `work_units` leases, OAM-Lite attack-surface graph, Chaos/CT/Nuclei
//! watermarks, transfer priors, and signed Merkle CRDT delta-snapshot sync.

#![forbid(unsafe_code)]

pub mod actor;
pub mod migrations;
pub mod models;
pub mod sync;

pub use actor::LodestoneStore;
pub use lodestone_core;
pub use migrations::{
    configure_reader_pragmas, configure_writer_pragmas, open_reader_connection,
    open_writer_connection, run_migrations, CURRENT_SCHEMA_VERSION, EXPECTED_TABLES,
    SQLITE_BUSY_TIMEOUT_MS,
};
pub use models::{
    decode_seen_hashes_zblob, encode_seen_hashes_zblob, ArtifactSnapshot, AssetRecord,
    AssetSnapshot, AuditLogEntry, BanditShardContribution, BanditShardDelta, BanditStateRecord,
    CalibrationSample, ChaosProgramState, ChaosProgramSummary, HypothesisEdge,
    JepaCheckpointRecord, LatentPrototype, LeaseReclaimStats, ScopeSnapshotRecord, ScopeSwapResult,
    SearchHit, StackCwePrior, StageWatermark, StoreConfig, StoreMetrics, SyncCursorRecord,
    WalCheckpointMode, WalCheckpointStats, DEFAULT_BATCH_FLUSH_INTERVAL, DEFAULT_BATCH_MAX_OPS,
    DEFAULT_CHECKPOINT_INTERVAL, DEFAULT_MAX_IN_FLIGHT_WRITES,
    DEFAULT_WAL_TRUNCATE_THRESHOLD_BYTES, MAX_CHAOS_HASH_BLOB_UNCOMPRESSED_BYTES, MAX_QUERY_LIMIT,
};
pub use sync::{
    DeltaBundleExporter, DeltaBundleImporter, DeltaImportReport, SyncDeltaRecord,
    MAX_SYNC_COMPRESSED_B64_BYTES, MAX_SYNC_UNCOMPRESSED_BYTES, SYNC_BUNDLE_SCHEMA,
    SYNC_SIGNING_DOMAIN,
};
