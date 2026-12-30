//! Dedicated OS-thread SQLite WAL single-writer actor and `spawn_blocking` read-only pool.
//!
//! Architecture invariants (`#14 §6`):
//! - **Single-Writer OS Thread**: All mutations run on a dedicated `std::thread::spawn` worker
//!   holding the sole read-write `rusqlite::Connection` (`!Send`), guaranteeing zero Tokio worker
//!   thread starvation and `0` `SQLITE_BUSY` contention under heavy async concurrency.
//! - **Split Write Path**:
//!   - *Immediate RPCs* (`BEGIN IMMEDIATE` + `tokio::sync::oneshot`): `ScopeSnapshotSwap`,
//!     `EnqueueWorkUnit`, `LeaseWorkUnit`, `RenewLease`, `CompleteWorkUnit`, `FailWorkUnit`,
//!     `FinishWorkUnit`, `CancelScopeWork`, `InsertFindingDedupe`, `UpsertHypothesis`,
//!     `UpsertHypothesisEdge`, `SwapChaosProgramState`, `UpsertAsset`, `UpsertGraphNode`,
//!     `UpsertGraphEdge`, `UpsertStackCwePrior`, `UpsertLatentPrototype`, `ImportSyncBundle`,
//!     `ForceWalTruncate`, `CheckpointPassive`, `FlushBatched`.
//!   - *Batched Writes* (`<= 128 ops` or `250 ms` timer): `calibration_telemetry`,
//!     `asset_snapshots`, `artifact_snapshots`, `stage_watermarks`, `audit_log`, `bandit_state`
//!     updates, `jepa_checkpoints`, and high-throughput batched asset/graph upserts.
//! - **Periodic WAL Checkpointing**: `PRAGMA wal_checkpoint(PASSIVE)` every 60s, escalating to
//!   `PRAGMA wal_checkpoint(TRUNCATE)` only when `<db>-wal` exceeds `32 MiB` or when the watchdog
//!   invokes [`LodestoneStore::force_wal_truncate`].
//! - **Profile-Scaled Read Pool**: `2` (`2gb`/`4gb`) or `4` (`8gb`) `SQLITE_OPEN_READ_ONLY`
//!   connections dispatched strictly via async semaphore + `tokio::task::spawn_blocking`.

use std::collections::{BTreeSet, VecDeque};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use lodestone_core::{
    blake3_hex, now_unix_secs, to_jcs_bytes, AssetKind, DeltaEvent, DeltaEventKind, Finding,
    FindingStatus, GraphEdge, GraphNode, Hypothesis, HypothesisState, Platform, ProgramRecord,
    ScopeRule, Stage, StateStore, StoreError, WorkUnit, WorkUnitStatus,
};
use rusqlite::{params, Connection, OptionalExtension, Transaction, TransactionBehavior};
use tokio::sync::{oneshot, Notify, OwnedSemaphorePermit, Semaphore};
use tracing::{debug, warn};
use uuid::Uuid;

use crate::migrations::{open_reader_connection, open_writer_connection};
use crate::models::{
    clamp_query_limit, decode_seen_hashes_zblob, encode_seen_hashes_zblob, ArtifactSnapshot,
    AssetRecord, AssetSnapshot, AuditLogEntry, BanditShardContribution, BanditShardDelta,
    BanditStateRecord, CalibrationSample, ChaosProgramState, HypothesisEdge, JepaCheckpointRecord,
    LatentPrototype, LeaseReclaimStats, ScopeSnapshotRecord, ScopeSwapResult, StackCwePrior,
    StageWatermark, StoreConfig, StoreMetrics, SyncCursorRecord, WalCheckpointMode,
    WalCheckpointStats,
};
use crate::sync::{DeltaImportReport, SyncDeltaRecord};

/// Thread-safe, `Clone`-able handle to the LODESTONE SQLite WAL persistence actor and
/// `spawn_blocking` read-only pool.
#[derive(Clone)]
pub struct LodestoneStore {
    inner: Arc<StoreInner>,
}

impl std::fmt::Debug for LodestoneStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LodestoneStore")
            .field("db_path", &self.inner.config.db_path)
            .field("profile", &self.inner.config.profile)
            .field("shard_id", &self.inner.config.shard_id)
            .field("read_pool_size", &self.inner.read_pool.pool_size)
            .finish()
    }
}

struct StoreInner {
    config: StoreConfig,
    queues: Arc<(Mutex<WriterQueues>, Condvar)>,
    immediate_permits: Arc<Semaphore>,
    batched_permits: Arc<Semaphore>,
    read_pool: Arc<ReadPool>,
    metrics: Arc<AtomicStoreMetrics>,
    closed: Arc<AtomicBool>,
    writer_exited: Arc<AtomicBool>,
    shutdown_done: Arc<Notify>,
    writer_handle: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for StoreInner {
    fn drop(&mut self) {
        self.request_shutdown_sync();
    }
}

impl StoreInner {
    fn signal_shutdown(&self) {
        if !self.closed.swap(true, Ordering::SeqCst) {
            let (lock, cvar) = &*self.queues;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard.shutdown = true;
            cvar.notify_all();
        }
    }

    fn request_shutdown_sync(&self) {
        self.signal_shutdown();
        let handle = self
            .writer_handle
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(handle) = handle {
            let is_mt_tokio = tokio::runtime::Handle::try_current()
                .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread);
            if is_mt_tokio {
                tokio::task::block_in_place(|| {
                    let _ = handle.join();
                });
            } else {
                let _ = handle.join();
            }
        }
    }
}

struct WriterQueues {
    immediate: VecDeque<ImmediateOp>,
    batched: VecDeque<(BatchedOp, OwnedSemaphorePermit)>,
    shutdown: bool,
}

struct AtomicStoreMetrics {
    immediate_writes: AtomicU64,
    batched_ops_committed: AtomicU64,
    batch_flushes: AtomicU64,
    sqlite_busy_errors: AtomicU64,
    wal_checkpoints_passive: AtomicU64,
    wal_checkpoints_truncate: AtomicU64,
    last_wal_bytes: AtomicU64,
}

impl AtomicStoreMetrics {
    fn new() -> Self {
        Self {
            immediate_writes: AtomicU64::new(0),
            batched_ops_committed: AtomicU64::new(0),
            batch_flushes: AtomicU64::new(0),
            sqlite_busy_errors: AtomicU64::new(0),
            wal_checkpoints_passive: AtomicU64::new(0),
            wal_checkpoints_truncate: AtomicU64::new(0),
            last_wal_bytes: AtomicU64::new(0),
        }
    }

    fn snapshot(&self, read_pool_size: usize) -> StoreMetrics {
        StoreMetrics {
            immediate_writes: self.immediate_writes.load(Ordering::Relaxed),
            batched_ops_committed: self.batched_ops_committed.load(Ordering::Relaxed),
            batch_flushes: self.batch_flushes.load(Ordering::Relaxed),
            sqlite_busy_errors: self.sqlite_busy_errors.load(Ordering::Relaxed),
            wal_checkpoints_passive: self.wal_checkpoints_passive.load(Ordering::Relaxed),
            wal_checkpoints_truncate: self.wal_checkpoints_truncate.load(Ordering::Relaxed),
            last_wal_bytes: self.last_wal_bytes.load(Ordering::Relaxed),
            read_pool_size,
        }
    }
}

struct ReadPool {
    semaphore: Arc<Semaphore>,
    conns: Arc<Mutex<Vec<Connection>>>,
    pool_size: usize,
}

impl ReadPool {
    fn open(path: &Path, profile: lodestone_core::PodProfile) -> Result<Self, StoreError> {
        let pool_size = profile.budget().sqlite_read_conns.max(1);
        let mut conns = Vec::with_capacity(pool_size);
        for _ in 0..pool_size {
            conns.push(open_reader_connection(path, profile)?);
        }
        Ok(Self {
            semaphore: Arc::new(Semaphore::new(pool_size)),
            conns: Arc::new(Mutex::new(conns)),
            pool_size,
        })
    }

    async fn read<F, T>(&self, metrics: Arc<AtomicStoreMetrics>, f: F) -> Result<T, StoreError>
    where
        F: FnOnce(&Connection) -> Result<T, StoreError> + Send + 'static,
        T: Send + 'static,
    {
        let permit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| StoreError::ActorClosed)?;
        let conns = self.conns.clone();

        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let conn = {
                let mut guard = conns.lock().unwrap_or_else(|p| p.into_inner());
                guard.pop().ok_or_else(|| {
                    StoreError::Sqlite("read connection pool unexpectedly empty".into())
                })?
            };

            struct ReturnGuard {
                conns: Arc<Mutex<Vec<Connection>>>,
                conn: Option<Connection>,
            }
            impl Drop for ReturnGuard {
                fn drop(&mut self) {
                    if let Some(c) = self.conn.take() {
                        let mut guard = self.conns.lock().unwrap_or_else(|p| p.into_inner());
                        guard.push(c);
                    }
                }
            }

            let return_guard = ReturnGuard {
                conns,
                conn: Some(conn),
            };
            let conn_ref = return_guard
                .conn
                .as_ref()
                .ok_or_else(|| StoreError::Sqlite("missing pooled connection".into()))?;
            let res = f(conn_ref);
            if let Err(StoreError::Sqlite(ref msg)) = res {
                let lower = msg.to_ascii_lowercase();
                if lower.contains("sqlite_busy")
                    || lower.contains("database is locked")
                    || lower.contains("database table is locked")
                {
                    metrics.sqlite_busy_errors.fetch_add(1, Ordering::Relaxed);
                }
            }
            res
        })
        .await
        .map_err(|e| StoreError::Sqlite(format!("read spawn_blocking join failed: {e}")))?
    }
}

enum ImmediateOp {
    ScopeSnapshotSwap {
        program: Box<ProgramRecord>,
        deltas: Vec<DeltaEvent>,
        extra_excluded_keys: Vec<String>,
        reply: oneshot::Sender<Result<ScopeSwapResult, StoreError>>,
    },
    InsertDeltaEvents {
        deltas: Vec<DeltaEvent>,
        reply: oneshot::Sender<Result<u64, StoreError>>,
    },
    EnqueueWorkUnits {
        units: Vec<WorkUnit>,
        reply: oneshot::Sender<Result<u64, StoreError>>,
    },
    LeaseWorkUnit {
        worker_id: String,
        lease_ttl_secs: i64,
        now_unix: i64,
        reply: oneshot::Sender<Result<Option<WorkUnit>, StoreError>>,
    },
    RenewLease {
        work_id: String,
        worker_id: String,
        lease_ttl_secs: i64,
        checkpoint_json: Option<String>,
        now_unix: i64,
        reply: oneshot::Sender<Result<(), StoreError>>,
    },
    CompleteWorkUnit {
        work_id: String,
        expected_worker: Option<(String, Option<u32>)>,
        checkpoint_json: Option<String>,
        now_unix: i64,
        reply: oneshot::Sender<Result<(), StoreError>>,
    },
    FailWorkUnit {
        work_id: String,
        expected_worker: Option<(String, Option<u32>)>,
        retryable: bool,
        resume_at_unix: Option<i64>,
        checkpoint_json: Option<String>,
        now_unix: i64,
        reply: oneshot::Sender<Result<WorkUnitStatus, StoreError>>,
    },
    FinishWorkUnit {
        work_id: String,
        expected_worker: Option<(String, Option<u32>)>,
        status: WorkUnitStatus,
        resume_at_unix: Option<i64>,
        checkpoint_json: Option<String>,
        now_unix: i64,
        preempt: bool,
        reply: oneshot::Sender<Result<WorkUnitStatus, StoreError>>,
    },
    ReclaimExpiredLeases {
        now_unix: i64,
        reply: oneshot::Sender<Result<LeaseReclaimStats, StoreError>>,
    },
    RequeueBackoffUnits {
        program_id: String,
        now_unix: i64,
        reply: oneshot::Sender<Result<u64, StoreError>>,
    },
    CancelScopeWork {
        program_id: String,
        canonical_key: Option<String>,
        now_unix: i64,
        reply: oneshot::Sender<Result<u64, StoreError>>,
    },
    InsertFindingDedupe {
        finding: Box<Finding>,
        reply: oneshot::Sender<Result<bool, StoreError>>,
    },
    UpsertHypothesis {
        hypothesis: Box<Hypothesis>,
        reply: oneshot::Sender<Result<(), StoreError>>,
    },
    UpsertHypothesisEdge {
        edge: HypothesisEdge,
        reply: oneshot::Sender<Result<(), StoreError>>,
    },
    SwapChaosProgramState {
        state: ChaosProgramState,
        reply: oneshot::Sender<Result<(), StoreError>>,
    },
    UpsertAsset {
        asset: AssetRecord,
        reply: oneshot::Sender<Result<(), StoreError>>,
    },
    UpsertGraphNode {
        node: GraphNode,
        reply: oneshot::Sender<Result<(), StoreError>>,
    },
    UpsertGraphEdge {
        edge: GraphEdge,
        reply: oneshot::Sender<Result<(), StoreError>>,
    },
    UpsertStackCwePrior {
        prior: StackCwePrior,
        reply: oneshot::Sender<Result<(), StoreError>>,
    },
    UpsertLatentPrototype {
        prototype: LatentPrototype,
        reply: oneshot::Sender<Result<(), StoreError>>,
    },
    RecordExportCursor {
        peer_id: String,
        exported_seq: i64,
        merkle_blake3: String,
        reply: oneshot::Sender<Result<(), StoreError>>,
    },
    ImportSyncBundle {
        peer_id: String,
        cursor_to: i64,
        merkle_blake3: String,
        records: Vec<SyncDeltaRecord>,
        reply: oneshot::Sender<Result<DeltaImportReport, StoreError>>,
    },
    FlushBatched {
        reply: oneshot::Sender<Result<u64, StoreError>>,
    },
    CheckpointPassive {
        reply: oneshot::Sender<Result<WalCheckpointStats, StoreError>>,
    },
    ForceWalTruncate {
        reply: oneshot::Sender<Result<WalCheckpointStats, StoreError>>,
    },
}

enum BatchedOp {
    AssetUpsert(AssetRecord),
    AssetSnapshot(AssetSnapshot),
    ArtifactSnapshot(ArtifactSnapshot),
    StageWatermark(StageWatermark),
    GraphNodeUpsert(GraphNode),
    GraphEdgeUpsert(GraphEdge),
    CalibrationSample(CalibrationSample),
    BanditUpdate(BanditShardDelta),
    JepaCheckpoint(JepaCheckpointRecord),
    AuditLog(AuditLogEntry),
}

impl LodestoneStore {
    /// Opens a file-backed SQLite WAL database, runs idempotent migrations, spawns the dedicated
    /// OS-thread single-writer actor, and initializes the profile-scaled read-only pool.
    ///
    /// # Errors
    /// Returns [`StoreError::Sqlite`] if database opening, migration, pool setup, or OS thread
    /// spawning fails.
    pub fn open(config: StoreConfig) -> Result<Self, StoreError> {
        let writer_conn = open_writer_connection(&config.db_path, config.profile)?;
        let read_pool = Arc::new(ReadPool::open(&config.db_path, config.profile)?);

        let queues = Arc::new((
            Mutex::new(WriterQueues {
                immediate: VecDeque::new(),
                batched: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let metrics = Arc::new(AtomicStoreMetrics::new());
        let bound = config.max_in_flight_writes.max(1);
        let immediate_permits = Arc::new(Semaphore::new(bound));
        let batched_permits = Arc::new(Semaphore::new(bound));

        let thread_config = config.clone();
        let thread_queues = queues.clone();
        let thread_metrics = metrics.clone();
        let closed = Arc::new(AtomicBool::new(false));
        let writer_exited = Arc::new(AtomicBool::new(false));
        let shutdown_done = Arc::new(Notify::new());
        let thread_closed = closed.clone();
        let thread_exited = writer_exited.clone();
        let thread_done = shutdown_done.clone();

        let writer_handle = thread::Builder::new()
            .name("lodestone-sqlite-writer".to_owned())
            .spawn(move || {
                writer_thread_loop(
                    writer_conn,
                    thread_config,
                    thread_queues,
                    thread_metrics,
                    thread_closed,
                    thread_exited,
                    thread_done,
                );
            })
            .map_err(|e| StoreError::Sqlite(format!("failed to spawn writer OS thread: {e}")))?;

        Ok(Self {
            inner: Arc::new(StoreInner {
                config,
                queues,
                immediate_permits,
                batched_permits,
                read_pool,
                metrics,
                closed,
                writer_exited,
                shutdown_done,
                writer_handle: Mutex::new(Some(writer_handle)),
            }),
        })
    }

    /// Returns a snapshot of live store operational counters (including `sqlite_busy_errors`).
    #[must_use]
    pub fn metrics(&self) -> StoreMetrics {
        self.inner.metrics.snapshot(self.inner.read_pool.pool_size)
    }

    /// Returns the configured [`StoreConfig`].
    #[must_use]
    pub fn config(&self) -> &StoreConfig {
        &self.inner.config
    }

    /// Flushes all pending batched writes to SQLite and returns the number of flushed operations.
    ///
    /// # Errors
    /// Returns [`StoreError`] if the writer actor has shut down or flushing fails.
    pub async fn flush_batched(&self) -> Result<u64, StoreError> {
        self.call_immediate(|reply| ImmediateOp::FlushBatched { reply })
            .await
    }

    /// Runs a non-blocking `PRAGMA wal_checkpoint(PASSIVE)` via the writer actor.
    ///
    /// # Errors
    /// Returns [`StoreError`] if checkpointing fails.
    pub async fn checkpoint_passive(&self) -> Result<WalCheckpointStats, StoreError> {
        self.call_immediate(|reply| ImmediateOp::CheckpointPassive { reply })
            .await
    }

    /// Flushes pending batched writes and forces `PRAGMA wal_checkpoint(TRUNCATE)` via the writer
    /// actor (invoked by the cgroup RAM/disk watchdog or operator maintenance).
    ///
    /// # Errors
    /// Returns [`StoreError`] if checkpoint truncation fails.
    pub async fn force_wal_truncate(&self) -> Result<WalCheckpointStats, StoreError> {
        self.call_immediate(|reply| ImmediateOp::ForceWalTruncate { reply })
            .await
    }

    /// Gracefully flushes all pending immediate and batched writes, optimizes SQLite stats,
    /// checkpoints WAL, and stops the dedicated writer OS thread.
    ///
    /// Safe under concurrent callers: every caller waits until the writer thread has fully
    /// flushed and exited before returning.
    ///
    /// # Errors
    /// Returns [`StoreError`] if joining the writer thread fails.
    pub async fn shutdown(&self) -> Result<(), StoreError> {
        if !self.inner.closed.load(Ordering::SeqCst) {
            let _ = self.flush_batched().await;
        }
        self.inner.signal_shutdown();

        let maybe_handle = self
            .inner
            .writer_handle
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();

        if let Some(handle) = maybe_handle {
            tokio::task::spawn_blocking(move || {
                let _ = handle.join();
            })
            .await
            .map_err(|e| StoreError::Sqlite(format!("shutdown join failed: {e}")))?;
        } else {
            while !self.inner.writer_exited.load(Ordering::Acquire) {
                let notified = self.inner.shutdown_done.notified();
                if self.inner.writer_exited.load(Ordering::Acquire) {
                    break;
                }
                notified.await;
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Programs, Scope Snapshots & Delta Events
    // -------------------------------------------------------------------------

    /// Atomically swaps a program's scope/policy snapshot (`BEGIN IMMEDIATE`), inserts immutable
    /// history & delta events, and immediately cancels active/queued work units (and marks assets
    /// inactive / hypotheses `blocked_compliance`) on newly excluded or removed scope entries.
    ///
    /// # Errors
    /// Returns [`StoreError`] if serialization or the atomic transaction fails.
    pub async fn scope_snapshot_swap(
        &self,
        program: ProgramRecord,
        deltas: Vec<DeltaEvent>,
        extra_excluded_keys: Vec<String>,
    ) -> Result<ScopeSwapResult, StoreError> {
        self.call_immediate(|reply| ImmediateOp::ScopeSnapshotSwap {
            program: Box::new(program),
            deltas,
            extra_excluded_keys,
            reply,
        })
        .await
    }

    /// Atomically inserts a batch of [`DeltaEvent`] rows (`BEGIN IMMEDIATE`, `INSERT OR IGNORE`)
    /// without mutating `programs` or inserting synthetic `scope_snapshots` rows.
    ///
    /// Returns the number of newly inserted delta event rows.
    ///
    /// # Errors
    /// Returns [`StoreError`] if serialization or the immediate transaction fails.
    pub async fn insert_delta_events(&self, deltas: Vec<DeltaEvent>) -> Result<u64, StoreError> {
        self.call_immediate(|reply| ImmediateOp::InsertDeltaEvents { deltas, reply })
            .await
    }

    /// Lists historical scope snapshots for `program_id` ordered newest-first.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_scope_snapshots(
        &self,
        program_id: &str,
        limit: usize,
    ) -> Result<Vec<ScopeSnapshotRecord>, StoreError> {
        let pid = program_id.to_owned();
        let lim = clamp_query_limit(limit);
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT snapshot_id, program_id, scope_blake3, policy_blake3, \
                            includes_json, excludes_json, policy_json, captured_at \
                     FROM scope_snapshots \
                     WHERE program_id = ?1 \
                     ORDER BY captured_at DESC, snapshot_id DESC \
                     LIMIT ?2",
                )
                .map_err(map_sql_err)?;
            let rows = stmt
                .query_map(params![pid, lim], |row| {
                    Ok(ScopeSnapshotRecord {
                        snapshot_id: row.get(0)?,
                        program_id: row.get(1)?,
                        scope_blake3: row.get(2)?,
                        policy_blake3: row.get(3)?,
                        includes_json: row.get(4)?,
                        excludes_json: row.get(5)?,
                        policy_json: row.get(6)?,
                        captured_at: row.get(7)?,
                    })
                })
                .map_err(map_sql_err)?;
            collect_rows(rows)
        })
        .await
    }

    /// Lists recent persisted [`DeltaEvent`]s, optionally filtered by `program_id`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_delta_events(
        &self,
        program_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<DeltaEvent>, StoreError> {
        let pid = program_id.map(str::to_owned);
        let lim = clamp_query_limit(limit);
        self.read(move |conn| {
            let sql = if pid.is_some() {
                "SELECT event_id, program_id, kind, canonical_key, detail_json, detected_at_unix \
                 FROM delta_events WHERE program_id = ?1 \
                 ORDER BY detected_at_unix DESC, event_id DESC LIMIT ?2"
            } else {
                "SELECT event_id, program_id, kind, canonical_key, detail_json, detected_at_unix \
                 FROM delta_events \
                 ORDER BY detected_at_unix DESC, event_id DESC LIMIT ?1"
            };
            let mut stmt = conn.prepare_cached(sql).map_err(map_sql_err)?;
            let mut out = Vec::new();
            let mapper = |row: &rusqlite::Row<'_>| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                    row.get::<_, i64>(5)?,
                ))
            };
            let raw_rows = if let Some(p) = pid {
                collect_rows(
                    stmt.query_map(params![p, lim], mapper)
                        .map_err(map_sql_err)?,
                )?
            } else {
                collect_rows(stmt.query_map(params![lim], mapper).map_err(map_sql_err)?)?
            };
            for (event_id, program_id, kind_s, canonical_key, detail_json, detected_at_unix) in
                raw_rows
            {
                let kind = parse_delta_kind(&kind_s)?;
                out.push(DeltaEvent {
                    event_id,
                    program_id,
                    kind,
                    canonical_key,
                    detail_json,
                    detected_at_unix,
                });
            }
            Ok(out)
        })
        .await
    }

    /// Lists recent persisted [`DeltaEvent`]s filtered in SQL by `kinds` BEFORE applying `LIMIT`
    /// (preventing newer unrelated delta events from hiding matching kinds).
    ///
    /// # Errors
    /// Returns [`StoreError`] on serialization or query failure.
    pub async fn list_delta_events_by_kinds(
        &self,
        program_id: Option<&str>,
        kinds: &[DeltaEventKind],
        limit: usize,
    ) -> Result<Vec<DeltaEvent>, StoreError> {
        if kinds.is_empty() {
            return Ok(Vec::new());
        }
        let pid = program_id.map(str::to_owned);
        let mut kind_strs: Vec<String> = Vec::with_capacity(kinds.len());
        for &k in kinds {
            let s = delta_kind_to_str(k)?;
            if !kind_strs.contains(&s) {
                kind_strs.push(s);
            }
        }
        let lim = clamp_query_limit(limit);
        self.read(move |conn| {
            let mut sql = String::from(
                "SELECT event_id, program_id, kind, canonical_key, detail_json, detected_at_unix \
                 FROM delta_events WHERE ",
            );
            let mut bind_vals: Vec<rusqlite::types::Value> =
                Vec::with_capacity(kind_strs.len() + 2);
            if let Some(p) = pid {
                sql.push_str("program_id = ? AND ");
                bind_vals.push(rusqlite::types::Value::Text(p));
            }
            sql.push_str("kind IN (");
            for (idx, ks) in kind_strs.into_iter().enumerate() {
                if idx > 0 {
                    sql.push_str(", ");
                }
                sql.push('?');
                bind_vals.push(rusqlite::types::Value::Text(ks));
            }
            sql.push_str(") ORDER BY detected_at_unix DESC, event_id DESC LIMIT ?");
            bind_vals.push(rusqlite::types::Value::Integer(lim));

            let mut stmt = conn.prepare_cached(&sql).map_err(map_sql_err)?;
            let raw_rows = collect_rows(
                stmt.query_map(rusqlite::params_from_iter(bind_vals), |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, String>(4)?,
                        row.get::<_, i64>(5)?,
                    ))
                })
                .map_err(map_sql_err)?,
            )?;
            let mut out = Vec::with_capacity(raw_rows.len());
            for (event_id, program_id, kind_s, canonical_key, detail_json, detected_at_unix) in
                raw_rows
            {
                out.push(DeltaEvent {
                    event_id,
                    program_id,
                    kind: parse_delta_kind(&kind_s)?,
                    canonical_key,
                    detail_json,
                    detected_at_unix,
                });
            }
            Ok(out)
        })
        .await
    }

    // -------------------------------------------------------------------------
    // Resumable Work Units & Dead-Letter Lease Lifecycle
    // -------------------------------------------------------------------------

    /// Atomically enqueues a single [`WorkUnit`] (`BEGIN IMMEDIATE`).
    ///
    /// # Errors
    /// Returns [`StoreError`] on persistence failure.
    pub async fn enqueue_work_unit(&self, unit: WorkUnit) -> Result<(), StoreError> {
        let _ = self.enqueue_work_units(vec![unit]).await?;
        Ok(())
    }

    /// Atomically enqueues a batch of [`WorkUnit`]s (`BEGIN IMMEDIATE`), returning inserted count.
    ///
    /// # Errors
    /// Returns [`StoreError`] on persistence failure.
    pub async fn enqueue_work_units(&self, units: Vec<WorkUnit>) -> Result<u64, StoreError> {
        self.call_immediate(|reply| ImmediateOp::EnqueueWorkUnits { units, reply })
            .await
    }

    /// Atomically reclaims expired leases and leases the highest-priority ready [`WorkUnit`]
    /// at an explicit UNIX timestamp `now_unix` (`BEGIN IMMEDIATE`).
    ///
    /// # Errors
    /// Returns [`StoreError`] on persistence failure.
    pub async fn lease_next_work_unit_at(
        &self,
        worker_id: &str,
        lease_ttl_secs: i64,
        now_unix: i64,
    ) -> Result<Option<WorkUnit>, StoreError> {
        self.call_immediate(|reply| ImmediateOp::LeaseWorkUnit {
            worker_id: worker_id.to_owned(),
            lease_ttl_secs: lease_ttl_secs.max(1),
            now_unix,
            reply,
        })
        .await
    }

    /// Renews an active lease heartbeat at explicit UNIX timestamp `now_unix` (`BEGIN IMMEDIATE`).
    ///
    /// # Errors
    /// Returns [`StoreError`] if the work unit does not exist or is no longer leased by `worker_id`.
    pub async fn renew_work_lease_at(
        &self,
        work_id: &str,
        worker_id: &str,
        lease_ttl_secs: i64,
        checkpoint_json: Option<String>,
        now_unix: i64,
    ) -> Result<(), StoreError> {
        self.call_immediate(|reply| ImmediateOp::RenewLease {
            work_id: work_id.to_owned(),
            worker_id: worker_id.to_owned(),
            lease_ttl_secs: lease_ttl_secs.max(1),
            checkpoint_json,
            now_unix,
            reply,
        })
        .await
    }

    /// Marks `work_id` as [`WorkUnitStatus::Completed`] (`BEGIN IMMEDIATE`).
    ///
    /// # Errors
    /// Returns [`StoreError::NotFound`] if `work_id` does not exist or [`StoreError::Sqlite`]
    /// if the work unit is not currently leased/running (immutable terminal states return `Ok`).
    pub async fn complete_work_unit(
        &self,
        work_id: &str,
        checkpoint_json: Option<String>,
    ) -> Result<(), StoreError> {
        self.call_immediate(|reply| ImmediateOp::CompleteWorkUnit {
            work_id: work_id.to_owned(),
            expected_worker: None,
            checkpoint_json,
            now_unix: now_unix_secs(),
            reply,
        })
        .await
    }

    /// Marks `work_id` as [`WorkUnitStatus::Completed`] (`BEGIN IMMEDIATE`) strictly enforcing
    /// lease ownership by `worker_id` and optional fencing epoch `expected_attempt`.
    ///
    /// Rejects stale workers whose lease expired and was reclaimed by another worker.
    ///
    /// # Errors
    /// Returns [`StoreError::NotFound`] if `work_id` does not exist or [`StoreError::Sqlite`]
    /// if the work unit is not leased/running by `(worker_id, expected_attempt)`.
    pub async fn complete_work_unit_fenced(
        &self,
        work_id: &str,
        worker_id: &str,
        expected_attempt: Option<u32>,
        checkpoint_json: Option<String>,
    ) -> Result<(), StoreError> {
        self.call_immediate(|reply| ImmediateOp::CompleteWorkUnit {
            work_id: work_id.to_owned(),
            expected_worker: Some((worker_id.to_owned(), expected_attempt)),
            checkpoint_json,
            now_unix: now_unix_secs(),
            reply,
        })
        .await
    }

    /// Records a work unit failure (`BEGIN IMMEDIATE`), automatically dead-lettering to
    /// [`WorkUnitStatus::FailedPermanent`] when `!retryable` or `attempt_count >= max_attempts`.
    ///
    /// Returns the resulting persisted [`WorkUnitStatus`].
    ///
    /// # Errors
    /// Returns [`StoreError::NotFound`] if `work_id` does not exist.
    pub async fn fail_work_unit(
        &self,
        work_id: &str,
        retryable: bool,
        resume_at_unix: Option<i64>,
        checkpoint_json: Option<String>,
    ) -> Result<WorkUnitStatus, StoreError> {
        self.call_immediate(|reply| ImmediateOp::FailWorkUnit {
            work_id: work_id.to_owned(),
            expected_worker: None,
            retryable,
            resume_at_unix,
            checkpoint_json,
            now_unix: now_unix_secs(),
            reply,
        })
        .await
    }

    /// Records a work unit failure (`BEGIN IMMEDIATE`) strictly enforcing lease ownership by
    /// `(worker_id, expected_attempt)` so stale workers cannot clobber a re-leased unit.
    ///
    /// # Errors
    /// Returns [`StoreError::NotFound`] if `work_id` does not exist or [`StoreError::Sqlite`]
    /// if the caller no longer owns the active lease.
    pub async fn fail_work_unit_fenced(
        &self,
        work_id: &str,
        worker_id: &str,
        expected_attempt: Option<u32>,
        retryable: bool,
        resume_at_unix: Option<i64>,
        checkpoint_json: Option<String>,
    ) -> Result<WorkUnitStatus, StoreError> {
        self.call_immediate(|reply| ImmediateOp::FailWorkUnit {
            work_id: work_id.to_owned(),
            expected_worker: Some((worker_id.to_owned(), expected_attempt)),
            retryable,
            resume_at_unix,
            checkpoint_json,
            now_unix: now_unix_secs(),
            reply,
        })
        .await
    }

    /// Transitions a leased/running `work_id` to a valid finish status (`Completed`,
    /// `FailedRetryable`, `FailedPermanent`, `PausedBackoff`, or `CancelledScopeRevoked`)
    /// strictly enforcing `(worker_id, expected_attempt)` ownership (`BEGIN IMMEDIATE`).
    ///
    /// # Errors
    /// Returns [`StoreError::NotFound`] if `work_id` does not exist or [`StoreError::Sqlite`]
    /// if `status` is non-finish (`Queued`/`Leased`/`Running`) or the caller does not own the lease.
    pub async fn finish_work_unit_fenced(
        &self,
        work_id: &str,
        worker_id: &str,
        expected_attempt: Option<u32>,
        status: WorkUnitStatus,
        resume_at_unix: Option<i64>,
        checkpoint_json: Option<String>,
    ) -> Result<WorkUnitStatus, StoreError> {
        self.call_immediate(|reply| ImmediateOp::FinishWorkUnit {
            work_id: work_id.to_owned(),
            expected_worker: Some((worker_id.to_owned(), expected_attempt)),
            status,
            resume_at_unix,
            checkpoint_json,
            now_unix: now_unix_secs(),
            preempt: false,
            reply,
        })
        .await
    }

    /// Explicit watchdog/admin preemption moving an active leased/running `work_id` into
    /// [`WorkUnitStatus::PausedBackoff`] without consuming a failure attempt (preserving any
    /// newer persisted checkpoint via `COALESCE` when `checkpoint_json` is `None`).
    ///
    /// If the work unit already reached a terminal state (`Completed`, `FailedPermanent`,
    /// `CancelledScopeRevoked`), returns that terminal state unchanged.
    ///
    /// # Errors
    /// Returns [`StoreError::NotFound`] if `work_id` does not exist.
    pub async fn preempt_work_unit(
        &self,
        work_id: &str,
        resume_at_unix: i64,
        checkpoint_json: Option<String>,
    ) -> Result<WorkUnitStatus, StoreError> {
        self.call_immediate(|reply| ImmediateOp::FinishWorkUnit {
            work_id: work_id.to_owned(),
            expected_worker: None,
            status: WorkUnitStatus::PausedBackoff,
            resume_at_unix: Some(resume_at_unix),
            checkpoint_json,
            now_unix: now_unix_secs(),
            preempt: true,
            reply,
        })
        .await
    }

    /// Explicitly reclaims expired leases at `now_unix` (`BEGIN IMMEDIATE`), returning requeued
    /// and dead-lettered counts.
    ///
    /// # Errors
    /// Returns [`StoreError`] on transaction failure.
    pub async fn reclaim_expired_leases_at(
        &self,
        now_unix: i64,
    ) -> Result<LeaseReclaimStats, StoreError> {
        self.call_immediate(|reply| ImmediateOp::ReclaimExpiredLeases { now_unix, reply })
            .await
    }

    /// Atomically requeues all non-exhausted (`attempt_count < max_attempts`) `paused_backoff` and
    /// `failed_retryable` work units for `program_id` back to `queued` (`BEGIN IMMEDIATE`),
    /// clearing `resume_at_unix`, `leased_by`, and `lease_expires_at`, and updating
    /// `updated_at_unix` to `now_unix`.
    ///
    /// Exhausted (`attempt_count >= max_attempts`), terminal (`completed`, `failed_permanent`,
    /// `cancelled_scope_revoked`), and active (`queued`, `leased`, `running`) units are left
    /// untouched so exhausted rows can never become permanently un-leasable zombie `queued` rows.
    /// Returns rows affected.
    ///
    /// # Errors
    /// Returns [`StoreError`] on transaction failure.
    pub async fn requeue_backoff_units(
        &self,
        program_id: &str,
        now_unix: i64,
    ) -> Result<u64, StoreError> {
        self.call_immediate(|reply| ImmediateOp::RequeueBackoffUnits {
            program_id: program_id.to_owned(),
            now_unix,
            reply,
        })
        .await
    }

    /// Fetches a [`WorkUnit`] by `work_id`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn get_work_unit(&self, work_id: &str) -> Result<Option<WorkUnit>, StoreError> {
        let wid = work_id.to_owned();
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT work_id, program_id, asset_id, stage, priority_score, status, \
                            attempt_count, max_attempts, leased_by, lease_expires_at, \
                            resume_at_unix, checkpoint_json, created_at_unix, updated_at_unix \
                     FROM work_units WHERE work_id = ?1",
                )
                .map_err(map_sql_err)?;
            let raw = stmt
                .query_row(params![wid], read_work_unit_tuple)
                .optional()
                .map_err(map_sql_err)?;
            raw.map(tuple_to_work_unit).transpose()
        })
        .await
    }

    /// Lists [`WorkUnit`]s optionally filtered by `program_id` and `status`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_work_units(
        &self,
        program_id: Option<&str>,
        status: Option<WorkUnitStatus>,
        limit: usize,
    ) -> Result<Vec<WorkUnit>, StoreError> {
        let pid = program_id.map(str::to_owned);
        let st = status.map(|s| work_status_to_str(s).to_owned());
        let lim = clamp_query_limit(limit);
        self.read(move |conn| {
            let raw = match (pid, st) {
                (Some(p), Some(s)) => query_all(
                    conn,
                    "SELECT work_id, program_id, asset_id, stage, priority_score, status, \
                            attempt_count, max_attempts, leased_by, lease_expires_at, \
                            resume_at_unix, checkpoint_json, created_at_unix, updated_at_unix \
                     FROM work_units WHERE program_id = ?1 AND status = ?2 \
                     ORDER BY priority_score DESC, created_at_unix ASC LIMIT ?3",
                    params![p, s, lim],
                    read_work_unit_tuple,
                )?,
                (Some(p), None) => query_all(
                    conn,
                    "SELECT work_id, program_id, asset_id, stage, priority_score, status, \
                            attempt_count, max_attempts, leased_by, lease_expires_at, \
                            resume_at_unix, checkpoint_json, created_at_unix, updated_at_unix \
                     FROM work_units WHERE program_id = ?1 \
                     ORDER BY priority_score DESC, created_at_unix ASC LIMIT ?2",
                    params![p, lim],
                    read_work_unit_tuple,
                )?,
                (None, Some(s)) => query_all(
                    conn,
                    "SELECT work_id, program_id, asset_id, stage, priority_score, status, \
                            attempt_count, max_attempts, leased_by, lease_expires_at, \
                            resume_at_unix, checkpoint_json, created_at_unix, updated_at_unix \
                     FROM work_units WHERE status = ?1 \
                     ORDER BY priority_score DESC, created_at_unix ASC LIMIT ?2",
                    params![s, lim],
                    read_work_unit_tuple,
                )?,
                (None, None) => query_all(
                    conn,
                    "SELECT work_id, program_id, asset_id, stage, priority_score, status, \
                            attempt_count, max_attempts, leased_by, lease_expires_at, \
                            resume_at_unix, checkpoint_json, created_at_unix, updated_at_unix \
                     FROM work_units \
                     ORDER BY priority_score DESC, created_at_unix ASC LIMIT ?1",
                    params![lim],
                    read_work_unit_tuple,
                )?,
            };
            raw.into_iter().map(tuple_to_work_unit).collect()
        })
        .await
    }

    // -------------------------------------------------------------------------
    // Assets, Asset Snapshots, Artifact Snapshots & Stage Watermarks
    // -------------------------------------------------------------------------

    /// Immediately upserts an [`AssetRecord`] honoring `UNIQUE(program_id, canonical_value)`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on transaction failure.
    pub async fn upsert_asset(&self, asset: AssetRecord) -> Result<(), StoreError> {
        self.call_immediate(|reply| ImmediateOp::UpsertAsset { asset, reply })
            .await
    }

    /// Enqueues an [`AssetRecord`] upsert onto the batched write queue (`<= 128 ops` / `250 ms`).
    ///
    /// # Errors
    /// Returns [`StoreError::ActorClosed`] if the store is shut down.
    pub async fn enqueue_asset_upsert(&self, asset: AssetRecord) -> Result<(), StoreError> {
        self.enqueue_batched(BatchedOp::AssetUpsert(asset)).await
    }

    /// Looks up an [`AssetRecord`] by `(program_id, canonical_value)`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn get_asset(
        &self,
        program_id: &str,
        canonical_value: &str,
    ) -> Result<Option<AssetRecord>, StoreError> {
        let pid = program_id.to_owned();
        let val = canonical_value.to_owned();
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT asset_id, program_id, canonical_value, asset_kind, scope_distance, \
                            hop_depth, active, first_seen_at, last_seen_at, metadata_json, updated_at \
                     FROM assets WHERE program_id = ?1 AND canonical_value = ?2",
                )
                .map_err(map_sql_err)?;
            stmt.query_row(params![pid, val], read_asset_row)
                .optional()
                .map_err(map_sql_err)
        })
        .await
    }

    /// Lists persisted [`AssetRecord`]s for `program_id`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_assets(
        &self,
        program_id: &str,
        active_only: bool,
        limit: usize,
    ) -> Result<Vec<AssetRecord>, StoreError> {
        let pid = program_id.to_owned();
        let lim = clamp_query_limit(limit);
        self.read(move |conn| {
            let sql = if active_only {
                "SELECT asset_id, program_id, canonical_value, asset_kind, scope_distance, \
                        hop_depth, active, first_seen_at, last_seen_at, metadata_json, updated_at \
                 FROM assets WHERE program_id = ?1 AND active = 1 \
                 ORDER BY last_seen_at DESC, canonical_value ASC LIMIT ?2"
            } else {
                "SELECT asset_id, program_id, canonical_value, asset_kind, scope_distance, \
                        hop_depth, active, first_seen_at, last_seen_at, metadata_json, updated_at \
                 FROM assets WHERE program_id = ?1 \
                 ORDER BY last_seen_at DESC, canonical_value ASC LIMIT ?2"
            };
            query_all(conn, sql, params![pid, lim], read_asset_row)
        })
        .await
    }

    /// Enqueues an [`AssetSnapshot`] onto the batched write queue.
    ///
    /// # Errors
    /// Returns [`StoreError::ActorClosed`] if the store is shut down.
    pub async fn enqueue_asset_snapshot(&self, snapshot: AssetSnapshot) -> Result<(), StoreError> {
        self.enqueue_batched(BatchedOp::AssetSnapshot(snapshot))
            .await
    }

    /// Lists recent [`AssetSnapshot`]s for `(program_id, asset_id)`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_asset_snapshots(
        &self,
        program_id: &str,
        asset_id: &str,
        limit: usize,
    ) -> Result<Vec<AssetSnapshot>, StoreError> {
        let pid = program_id.to_owned();
        let aid = asset_id.to_owned();
        let lim = clamp_query_limit(limit);
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT snapshot_id, program_id, asset_id, stage, content_blake3, \
                            snapshot_json, observed_at, updated_at \
                     FROM asset_snapshots \
                     WHERE program_id = ?1 AND asset_id = ?2 \
                     ORDER BY observed_at DESC, snapshot_id DESC LIMIT ?3",
                )
                .map_err(map_sql_err)?;
            let raw = collect_rows(
                stmt.query_map(params![pid, aid, lim], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, String>(4)?,
                        row.get::<_, String>(5)?,
                        row.get::<_, i64>(6)?,
                        row.get::<_, i64>(7)?,
                    ))
                })
                .map_err(map_sql_err)?,
            )?;
            let mut out = Vec::with_capacity(raw.len());
            for (
                snapshot_id,
                program_id,
                asset_id,
                stage_s,
                content_blake3,
                snapshot_json,
                observed_at,
                updated_at,
            ) in raw
            {
                out.push(AssetSnapshot {
                    snapshot_id,
                    program_id,
                    asset_id,
                    stage: parse_stage(&stage_s)?,
                    content_blake3,
                    snapshot_json,
                    observed_at,
                    updated_at,
                });
            }
            Ok(out)
        })
        .await
    }

    /// Enqueues an [`ArtifactSnapshot`] onto the batched write queue.
    ///
    /// # Errors
    /// Returns [`StoreError::ActorClosed`] if the store is shut down.
    pub async fn enqueue_artifact_snapshot(
        &self,
        snapshot: ArtifactSnapshot,
    ) -> Result<(), StoreError> {
        self.enqueue_batched(BatchedOp::ArtifactSnapshot(snapshot))
            .await
    }

    /// Returns the most recent [`ArtifactSnapshot`] for `(program_id, origin, artifact_kind)`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn latest_artifact_snapshot(
        &self,
        program_id: &str,
        origin: &str,
        artifact_kind: &str,
    ) -> Result<Option<ArtifactSnapshot>, StoreError> {
        let pid = program_id.to_owned();
        let orig = origin.to_owned();
        let kind = artifact_kind.to_owned();
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT snapshot_id, program_id, origin, artifact_kind, content_blake3, \
                            previous_blake3, diff_summary_json, captured_at, updated_at \
                     FROM artifact_snapshots \
                     WHERE program_id = ?1 AND origin = ?2 AND artifact_kind = ?3 \
                     ORDER BY captured_at DESC, snapshot_id DESC LIMIT 1",
                )
                .map_err(map_sql_err)?;
            stmt.query_row(params![pid, orig, kind], |row| {
                Ok(ArtifactSnapshot {
                    snapshot_id: row.get(0)?,
                    program_id: row.get(1)?,
                    origin: row.get(2)?,
                    artifact_kind: row.get(3)?,
                    content_blake3: row.get(4)?,
                    previous_blake3: row.get(5)?,
                    diff_summary_json: row.get(6)?,
                    captured_at: row.get(7)?,
                    updated_at: row.get(8)?,
                })
            })
            .optional()
            .map_err(map_sql_err)
        })
        .await
    }

    /// Enqueues a [`StageWatermark`] upsert onto the batched write queue.
    ///
    /// # Errors
    /// Returns [`StoreError::ActorClosed`] if the store is shut down.
    pub async fn enqueue_stage_watermark(
        &self,
        watermark: StageWatermark,
    ) -> Result<(), StoreError> {
        self.enqueue_batched(BatchedOp::StageWatermark(watermark))
            .await
    }

    /// Fetches a [`StageWatermark`] for `(program_id, asset_id, stage)`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn get_stage_watermark(
        &self,
        program_id: &str,
        asset_id: &str,
        stage: Stage,
    ) -> Result<Option<StageWatermark>, StoreError> {
        let pid = program_id.to_owned();
        let aid = asset_id.to_owned();
        let st = stage_to_str(stage).to_owned();
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT program_id, asset_id, stage, content_blake3, last_completed_at, \
                            metadata_json, updated_at \
                     FROM stage_watermarks \
                     WHERE program_id = ?1 AND asset_id = ?2 AND stage = ?3",
                )
                .map_err(map_sql_err)?;
            let raw = stmt
                .query_row(params![pid, aid, st], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, i64>(4)?,
                        row.get::<_, String>(5)?,
                        row.get::<_, i64>(6)?,
                    ))
                })
                .optional()
                .map_err(map_sql_err)?;
            match raw {
                Some((
                    program_id,
                    asset_id,
                    stage_s,
                    content_blake3,
                    last_completed_at,
                    metadata_json,
                    updated_at,
                )) => Ok(Some(StageWatermark {
                    program_id,
                    asset_id,
                    stage: parse_stage(&stage_s)?,
                    content_blake3,
                    last_completed_at,
                    metadata_json,
                    updated_at,
                })),
                None => Ok(None),
            }
        })
        .await
    }

    // -------------------------------------------------------------------------
    // Findings
    // -------------------------------------------------------------------------

    /// Fetches a persisted [`Finding`] by `finding_key`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query or JSON deserialization failure.
    pub async fn get_finding(&self, finding_key: &str) -> Result<Option<Finding>, StoreError> {
        let key = finding_key.to_owned();
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached("SELECT evidence_json FROM findings WHERE finding_key = ?1")
                .map_err(map_sql_err)?;
            let raw: Option<String> = stmt
                .query_row(params![key], |row| row.get(0))
                .optional()
                .map_err(map_sql_err)?;
            match raw {
                Some(json) => {
                    let f: Finding = serde_json::from_str(&json)
                        .map_err(|e| StoreError::Serialization(e.to_string()))?;
                    Ok(Some(f))
                }
                None => Ok(None),
            }
        })
        .await
    }

    /// Lists persisted [`Finding`]s optionally filtered by `program_id` and `status`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query or JSON deserialization failure.
    pub async fn list_findings(
        &self,
        program_id: Option<&str>,
        status: Option<FindingStatus>,
        limit: usize,
    ) -> Result<Vec<Finding>, StoreError> {
        let pid = program_id.map(str::to_owned);
        let st = status.map(|s| finding_status_to_str(s).to_owned());
        let lim = clamp_query_limit(limit);
        self.read(move |conn| {
            let jsons: Vec<String> = match (pid, st) {
                (Some(p), Some(s)) => query_all(
                    conn,
                    "SELECT evidence_json FROM findings \
                     WHERE program_id = ?1 AND status = ?2 \
                     ORDER BY last_seen_unix DESC, finding_key ASC LIMIT ?3",
                    params![p, s, lim],
                    |r| r.get(0),
                )?,
                (Some(p), None) => query_all(
                    conn,
                    "SELECT evidence_json FROM findings \
                     WHERE program_id = ?1 \
                     ORDER BY last_seen_unix DESC, finding_key ASC LIMIT ?2",
                    params![p, lim],
                    |r| r.get(0),
                )?,
                (None, Some(s)) => query_all(
                    conn,
                    "SELECT evidence_json FROM findings \
                     WHERE status = ?1 \
                     ORDER BY last_seen_unix DESC, finding_key ASC LIMIT ?2",
                    params![s, lim],
                    |r| r.get(0),
                )?,
                (None, None) => query_all(
                    conn,
                    "SELECT evidence_json FROM findings \
                     ORDER BY last_seen_unix DESC, finding_key ASC LIMIT ?1",
                    params![lim],
                    |r| r.get(0),
                )?,
            };
            jsons
                .into_iter()
                .map(|j| {
                    serde_json::from_str::<Finding>(&j)
                        .map_err(|e| StoreError::Serialization(e.to_string()))
                })
                .collect()
        })
        .await
    }

    // -------------------------------------------------------------------------
    // Hypotheses & Hypothesis Edges
    // -------------------------------------------------------------------------

    /// Fetches a persisted [`Hypothesis`] by ID.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query or JSON deserialization failure.
    pub async fn get_hypothesis(
        &self,
        hypothesis_id: &str,
    ) -> Result<Option<Hypothesis>, StoreError> {
        let hid = hypothesis_id.to_owned();
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached("SELECT hypothesis_json FROM hypotheses WHERE hypothesis_id = ?1")
                .map_err(map_sql_err)?;
            let raw: Option<String> = stmt
                .query_row(params![hid], |r| r.get(0))
                .optional()
                .map_err(map_sql_err)?;
            match raw {
                Some(j) => Ok(Some(
                    serde_json::from_str(&j)
                        .map_err(|e| StoreError::Serialization(e.to_string()))?,
                )),
                None => Ok(None),
            }
        })
        .await
    }

    /// Lists [`Hypothesis`] rows for `program_id`, optionally filtered by [`HypothesisState`].
    ///
    /// # Errors
    /// Returns [`StoreError`] on query or JSON deserialization failure.
    pub async fn list_hypotheses(
        &self,
        program_id: &str,
        state: Option<HypothesisState>,
        limit: usize,
    ) -> Result<Vec<Hypothesis>, StoreError> {
        let pid = program_id.to_owned();
        let st = state.map(|s| s.as_str().to_owned());
        let lim = clamp_query_limit(limit);
        self.read(move |conn| {
            let jsons: Vec<String> = if let Some(s) = st {
                query_all(
                    conn,
                    "SELECT hypothesis_json FROM hypotheses \
                     WHERE program_id = ?1 AND state = ?2 \
                     ORDER BY log_odds DESC, updated_at_unix DESC LIMIT ?3",
                    params![pid, s, lim],
                    |r| r.get(0),
                )?
            } else {
                query_all(
                    conn,
                    "SELECT hypothesis_json FROM hypotheses \
                     WHERE program_id = ?1 \
                     ORDER BY log_odds DESC, updated_at_unix DESC LIMIT ?2",
                    params![pid, lim],
                    |r| r.get(0),
                )?
            };
            jsons
                .into_iter()
                .map(|j| {
                    serde_json::from_str::<Hypothesis>(&j)
                        .map_err(|e| StoreError::Serialization(e.to_string()))
                })
                .collect()
        })
        .await
    }

    /// Immediately inserts or updates a directed [`HypothesisEdge`] (`BEGIN IMMEDIATE`).
    ///
    /// # Errors
    /// Returns [`StoreError`] on transaction failure.
    pub async fn upsert_hypothesis_edge(&self, edge: HypothesisEdge) -> Result<(), StoreError> {
        self.call_immediate(|reply| ImmediateOp::UpsertHypothesisEdge { edge, reply })
            .await
    }

    /// Lists all [`HypothesisEdge`]s touching `hypothesis_id` (as parent or child).
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_hypothesis_edges(
        &self,
        hypothesis_id: &str,
    ) -> Result<Vec<HypothesisEdge>, StoreError> {
        let hid = hypothesis_id.to_owned();
        self.read(move |conn| {
            query_all(
                conn,
                "SELECT parent_hypothesis_id, child_hypothesis_id, relation, created_at, updated_at \
                 FROM hypothesis_edges \
                 WHERE parent_hypothesis_id = ?1 OR child_hypothesis_id = ?1 \
                 ORDER BY created_at ASC, parent_hypothesis_id ASC, child_hypothesis_id ASC",
                params![hid],
                |row| {
                    Ok(HypothesisEdge {
                        parent_hypothesis_id: row.get(0)?,
                        child_hypothesis_id: row.get(1)?,
                        relation: row.get(2)?,
                        created_at: row.get(3)?,
                        updated_at: row.get(4)?,
                    })
                },
            )
        })
        .await
    }

    // -------------------------------------------------------------------------
    // OAM-Lite Attack-Surface Graph
    // -------------------------------------------------------------------------

    /// Immediately upserts an OAM-Lite [`GraphNode`] (`BEGIN IMMEDIATE`).
    ///
    /// # Errors
    /// Returns [`StoreError`] on transaction failure.
    pub async fn upsert_graph_node(&self, node: GraphNode) -> Result<(), StoreError> {
        self.call_immediate(|reply| ImmediateOp::UpsertGraphNode { node, reply })
            .await
    }

    /// Immediately upserts an OAM-Lite [`GraphEdge`] (`BEGIN IMMEDIATE`).
    ///
    /// # Errors
    /// Returns [`StoreError`] on transaction failure.
    pub async fn upsert_graph_edge(&self, edge: GraphEdge) -> Result<(), StoreError> {
        self.call_immediate(|reply| ImmediateOp::UpsertGraphEdge { edge, reply })
            .await
    }

    /// Enqueues an OAM-Lite [`GraphNode`] onto the batched write queue.
    ///
    /// # Errors
    /// Returns [`StoreError::ActorClosed`] if the store is shut down.
    pub async fn enqueue_graph_node(&self, node: GraphNode) -> Result<(), StoreError> {
        self.enqueue_batched(BatchedOp::GraphNodeUpsert(node)).await
    }

    /// Enqueues an OAM-Lite [`GraphEdge`] onto the batched write queue.
    ///
    /// # Errors
    /// Returns [`StoreError::ActorClosed`] if the store is shut down.
    pub async fn enqueue_graph_edge(&self, edge: GraphEdge) -> Result<(), StoreError> {
        self.enqueue_batched(BatchedOp::GraphEdgeUpsert(edge)).await
    }

    /// Lists [`GraphNode`]s for `program_id`, optionally bounded by `max_scope_distance`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_graph_nodes(
        &self,
        program_id: &str,
        max_scope_distance: Option<u8>,
    ) -> Result<Vec<GraphNode>, StoreError> {
        let pid = program_id.to_owned();
        let max_d = max_scope_distance.map(i64::from);
        self.read(move |conn| {
            if let Some(d) = max_d {
                query_all(
                    conn,
                    "SELECT node_id, program_id, kind, canonical_key, scope_distance, \
                            hop_depth, metadata_json \
                     FROM graph_nodes \
                     WHERE program_id = ?1 AND scope_distance <= ?2 \
                     ORDER BY scope_distance ASC, node_id ASC",
                    params![pid, d],
                    read_graph_node_row,
                )
            } else {
                query_all(
                    conn,
                    "SELECT node_id, program_id, kind, canonical_key, scope_distance, \
                            hop_depth, metadata_json \
                     FROM graph_nodes WHERE program_id = ?1 \
                     ORDER BY scope_distance ASC, node_id ASC",
                    params![pid],
                    read_graph_node_row,
                )
            }
        })
        .await
    }

    /// Lists all [`GraphEdge`]s whose source node belongs to `program_id`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_graph_edges(&self, program_id: &str) -> Result<Vec<GraphEdge>, StoreError> {
        let pid = program_id.to_owned();
        self.read(move |conn| {
            query_all(
                conn,
                "SELECT e.src_node_id, e.dst_node_id, e.relation, e.weight_millis \
                 FROM graph_edges e \
                 INNER JOIN graph_nodes n ON n.node_id = e.src_node_id \
                 WHERE n.program_id = ?1 \
                 ORDER BY e.src_node_id ASC, e.dst_node_id ASC, e.relation ASC",
                params![pid],
                read_graph_edge_row,
            )
        })
        .await
    }

    // -------------------------------------------------------------------------
    // Chaos Public Dataset State
    // -------------------------------------------------------------------------

    /// Atomically swaps the watermark and `seen_hashes_zblob` for a tracked Chaos program
    /// (`BEGIN IMMEDIATE`).
    ///
    /// # Errors
    /// Returns [`StoreError`] on transaction failure.
    pub async fn swap_chaos_program_state(
        &self,
        state: ChaosProgramState,
    ) -> Result<(), StoreError> {
        self.call_immediate(|reply| ImmediateOp::SwapChaosProgramState { state, reply })
            .await
    }

    /// Fetches the persisted [`ChaosProgramState`] for `program_id`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn get_chaos_program_state(
        &self,
        program_id: &str,
    ) -> Result<Option<ChaosProgramState>, StoreError> {
        let pid = program_id.to_owned();
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT program_id, chaos_name, chaos_url, etag, last_modified, \
                            last_updated, last_count, seen_hashes_zblob, updated_at \
                     FROM chaos_program_state WHERE program_id = ?1",
                )
                .map_err(map_sql_err)?;
            stmt.query_row(params![pid], read_chaos_state_row)
                .optional()
                .map_err(map_sql_err)
        })
        .await
    }

    /// Lists all tracked [`ChaosProgramState`] entries.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_chaos_program_states(&self) -> Result<Vec<ChaosProgramState>, StoreError> {
        self.read(move |conn| {
            query_all(
                conn,
                "SELECT program_id, chaos_name, chaos_url, etag, last_modified, \
                        last_updated, last_count, seen_hashes_zblob, updated_at \
                 FROM chaos_program_state ORDER BY program_id ASC",
                [],
                read_chaos_state_row,
            )
        })
        .await
    }

    // -------------------------------------------------------------------------
    // Transfer Priors, Prototypes, Calibration, Bandits, JEPA & Audit Log
    // -------------------------------------------------------------------------

    /// Immediately upserts a [`StackCwePrior`] (`BEGIN IMMEDIATE`).
    ///
    /// # Errors
    /// Returns [`StoreError`] on transaction failure.
    pub async fn upsert_stack_cwe_prior(&self, prior: StackCwePrior) -> Result<(), StoreError> {
        self.call_immediate(|reply| ImmediateOp::UpsertStackCwePrior { prior, reply })
            .await
    }

    /// Lists persisted [`StackCwePrior`] rows matching `stack_fingerprint`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_stack_cwe_priors(
        &self,
        stack_fingerprint: &str,
    ) -> Result<Vec<StackCwePrior>, StoreError> {
        let fp = stack_fingerprint.to_owned();
        self.read(move |conn| {
            query_all(
                conn,
                "SELECT stack_fingerprint, cwe_id, alpha, beta, sample_count, prior_prob, \
                        metadata_json, updated_at \
                 FROM stack_cwe_priors WHERE stack_fingerprint = ?1 \
                 ORDER BY prior_prob DESC, cwe_id ASC",
                params![fp],
                read_stack_cwe_prior_row,
            )
        })
        .await
    }

    /// Immediately upserts a LeJEPA [`LatentPrototype`] (`BEGIN IMMEDIATE`).
    ///
    /// # Errors
    /// Returns [`StoreError`] on transaction failure.
    pub async fn upsert_latent_prototype(
        &self,
        prototype: LatentPrototype,
    ) -> Result<(), StoreError> {
        self.call_immediate(|reply| ImmediateOp::UpsertLatentPrototype { prototype, reply })
            .await
    }

    /// Lists persisted [`LatentPrototype`] centroids, optionally filtered by `vuln_class`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_latent_prototypes(
        &self,
        vuln_class: Option<&str>,
    ) -> Result<Vec<LatentPrototype>, StoreError> {
        let vc = vuln_class.map(str::to_owned);
        self.read(move |conn| {
            if let Some(cls) = vc {
                query_all(
                    conn,
                    "SELECT prototype_id, vuln_class, stack_tag, centroid_blob, radius, \
                            support_count, updated_at \
                     FROM latent_prototypes WHERE vuln_class = ?1 \
                     ORDER BY support_count DESC, prototype_id ASC",
                    params![cls],
                    read_latent_prototype_row,
                )
            } else {
                query_all(
                    conn,
                    "SELECT prototype_id, vuln_class, stack_tag, centroid_blob, radius, \
                            support_count, updated_at \
                     FROM latent_prototypes \
                     ORDER BY support_count DESC, prototype_id ASC",
                    [],
                    read_latent_prototype_row,
                )
            }
        })
        .await
    }

    /// Enqueues a [`CalibrationSample`] onto the batched write queue.
    ///
    /// # Errors
    /// Returns [`StoreError::ActorClosed`] if the store is shut down.
    pub async fn enqueue_calibration_sample(
        &self,
        sample: CalibrationSample,
    ) -> Result<(), StoreError> {
        self.enqueue_batched(BatchedOp::CalibrationSample(sample))
            .await
    }

    /// Lists recent [`CalibrationSample`]s, optionally filtered by `task`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_calibration_samples(
        &self,
        task: Option<&str>,
        limit: usize,
    ) -> Result<Vec<CalibrationSample>, StoreError> {
        let t = task.map(str::to_owned);
        let lim = clamp_query_limit(limit);
        self.read(move |conn| {
            if let Some(task_name) = t {
                query_all(
                    conn,
                    "SELECT sample_id, decision_id, tier_used, task, predicted_prob, \
                            baseline_prob, observed_outcome, ttfvb_secs, pod_secs_saved, \
                            recorded_at, updated_at \
                     FROM calibration_telemetry WHERE task = ?1 \
                     ORDER BY recorded_at DESC, sample_id DESC LIMIT ?2",
                    params![task_name, lim],
                    read_calibration_sample_row,
                )
            } else {
                query_all(
                    conn,
                    "SELECT sample_id, decision_id, tier_used, task, predicted_prob, \
                            baseline_prob, observed_outcome, ttfvb_secs, pod_secs_saved, \
                            recorded_at, updated_at \
                     FROM calibration_telemetry \
                     ORDER BY recorded_at DESC, sample_id DESC LIMIT ?1",
                    params![lim],
                    read_calibration_sample_row,
                )
            }
        })
        .await
    }

    /// Enqueues an additive local [`BanditShardDelta`] update onto the batched write queue.
    ///
    /// Updates this shard's local contribution in `bandit_shard_stats` and materializes the
    /// fleet-wide merged sum into `bandit_state`.
    ///
    /// # Errors
    /// Returns [`StoreError::ActorClosed`] if the store is shut down.
    pub async fn enqueue_bandit_update(&self, delta: BanditShardDelta) -> Result<(), StoreError> {
        self.enqueue_batched(BatchedOp::BanditUpdate(delta)).await
    }

    /// Fetches the materialized fleet-wide [`BanditStateRecord`] for `bandit_key`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn get_bandit_state(
        &self,
        bandit_key: &str,
    ) -> Result<Option<BanditStateRecord>, StoreError> {
        let key = bandit_key.to_owned();
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT bandit_key, alpha, beta, pulls, reward_sum, \
                            lints_a_json, lints_b_json, updated_at \
                     FROM bandit_state WHERE bandit_key = ?1",
                )
                .map_err(map_sql_err)?;
            let raw = stmt
                .query_row(params![key], read_bandit_tuple)
                .optional()
                .map_err(map_sql_err)?;
            raw.map(tuple_to_bandit_state).transpose()
        })
        .await
    }

    /// Lists all materialized [`BanditStateRecord`] entries.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_bandit_states(&self) -> Result<Vec<BanditStateRecord>, StoreError> {
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT bandit_key, alpha, beta, pulls, reward_sum, \
                            lints_a_json, lints_b_json, updated_at \
                     FROM bandit_state ORDER BY bandit_key ASC",
                )
                .map_err(map_sql_err)?;
            let raw = collect_rows(stmt.query_map([], read_bandit_tuple).map_err(map_sql_err)?)?;
            raw.into_iter().map(tuple_to_bandit_state).collect()
        })
        .await
    }

    /// Enqueues a [`JepaCheckpointRecord`] onto the batched write queue.
    ///
    /// # Errors
    /// Returns [`StoreError::ActorClosed`] if the store is shut down.
    pub async fn enqueue_jepa_checkpoint(
        &self,
        checkpoint: JepaCheckpointRecord,
    ) -> Result<(), StoreError> {
        self.enqueue_batched(BatchedOp::JepaCheckpoint(checkpoint))
            .await
    }

    /// Returns the latest persisted [`JepaCheckpointRecord`] ordered by `step_count DESC`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn latest_jepa_checkpoint(&self) -> Result<Option<JepaCheckpointRecord>, StoreError> {
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT checkpoint_id, model_version, step_count, loss_ema, crc32, \
                            weights_zblob, metrics_json, created_at, updated_at \
                     FROM jepa_checkpoints \
                     ORDER BY step_count DESC, created_at DESC LIMIT 1",
                )
                .map_err(map_sql_err)?;
            stmt.query_row([], read_jepa_checkpoint_row)
                .optional()
                .map_err(map_sql_err)
        })
        .await
    }

    /// Enqueues an [`AuditLogEntry`] onto the batched write queue.
    ///
    /// # Errors
    /// Returns [`StoreError::ActorClosed`] if the store is shut down.
    pub async fn enqueue_audit_log(&self, entry: AuditLogEntry) -> Result<(), StoreError> {
        self.enqueue_batched(BatchedOp::AuditLog(entry)).await
    }

    /// Lists recent [`AuditLogEntry`] rows, optionally filtered by `program_id`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_audit_log(
        &self,
        program_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<AuditLogEntry>, StoreError> {
        let pid = program_id.map(str::to_owned);
        let lim = clamp_query_limit(limit);
        self.read(move |conn| {
            if let Some(p) = pid {
                query_all(
                    conn,
                    "SELECT audit_id, event_type, program_id, actor, summary, \
                            detail_json, recorded_at \
                     FROM audit_log WHERE program_id = ?1 \
                     ORDER BY recorded_at DESC, audit_id DESC LIMIT ?2",
                    params![p, lim],
                    read_audit_log_row,
                )
            } else {
                query_all(
                    conn,
                    "SELECT audit_id, event_type, program_id, actor, summary, \
                            detail_json, recorded_at \
                     FROM audit_log \
                     ORDER BY recorded_at DESC, audit_id DESC LIMIT ?1",
                    params![lim],
                    read_audit_log_row,
                )
            }
        })
        .await
    }

    // -------------------------------------------------------------------------
    // Sync Cursors & Internal Sync Bridge Helpers
    // -------------------------------------------------------------------------

    /// Fetches the [`SyncCursorRecord`] for `peer_id`.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn get_sync_cursor(
        &self,
        peer_id: &str,
    ) -> Result<Option<SyncCursorRecord>, StoreError> {
        let peer = peer_id.to_owned();
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT peer_id, last_exported_seq, last_imported_seq, \
                            last_exported_merkle_blake3, last_imported_merkle_blake3, updated_at \
                     FROM sync_cursors WHERE peer_id = ?1",
                )
                .map_err(map_sql_err)?;
            stmt.query_row(params![peer], |row| {
                Ok(SyncCursorRecord {
                    peer_id: row.get(0)?,
                    last_exported_seq: row.get(1)?,
                    last_imported_seq: row.get(2)?,
                    last_exported_merkle_blake3: row.get(3)?,
                    last_imported_merkle_blake3: row.get(4)?,
                    updated_at: row.get(5)?,
                })
            })
            .optional()
            .map_err(map_sql_err)
        })
        .await
    }

    /// Lists all persisted [`SyncCursorRecord`] rows.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn list_sync_cursors(&self) -> Result<Vec<SyncCursorRecord>, StoreError> {
        self.read(move |conn| {
            query_all(
                conn,
                "SELECT peer_id, last_exported_seq, last_imported_seq, \
                        last_exported_merkle_blake3, last_imported_merkle_blake3, updated_at \
                 FROM sync_cursors ORDER BY peer_id ASC",
                [],
                |row| {
                    Ok(SyncCursorRecord {
                        peer_id: row.get(0)?,
                        last_exported_seq: row.get(1)?,
                        last_imported_seq: row.get(2)?,
                        last_exported_merkle_blake3: row.get(3)?,
                        last_imported_merkle_blake3: row.get(4)?,
                        updated_at: row.get(5)?,
                    })
                },
            )
        })
        .await
    }

    /// Returns the current monotonic logical `sync_seq` value.
    ///
    /// # Errors
    /// Returns [`StoreError`] on query failure.
    pub async fn current_sync_seq(&self) -> Result<i64, StoreError> {
        self.read(move |conn| {
            conn.query_row("SELECT next_seq FROM sync_sequence WHERE id = 1", [], |r| {
                r.get(0)
            })
            .map_err(map_sql_err)
        })
        .await
    }

    /// Advances `last_exported_seq` for `peer_id` inside an immediate transaction.
    pub(crate) async fn record_export_cursor(
        &self,
        peer_id: &str,
        exported_seq: i64,
        merkle_blake3: &str,
    ) -> Result<(), StoreError> {
        self.call_immediate(|reply| ImmediateOp::RecordExportCursor {
            peer_id: peer_id.to_owned(),
            exported_seq,
            merkle_blake3: merkle_blake3.to_owned(),
            reply,
        })
        .await
    }

    /// Reads all syncable logical CRDT rows changed after `cursor_from` ordered deterministically.
    pub(crate) async fn read_sync_delta_records_since(
        &self,
        cursor_from: i64,
    ) -> Result<(i64, Vec<SyncDeltaRecord>), StoreError> {
        self.read(move |conn| read_all_sync_records_since(conn, cursor_from))
            .await
    }

    /// Atomically applies a cryptographically verified batch of [`SyncDeltaRecord`]s and updates
    /// `sync_cursors` inside a single `BEGIN IMMEDIATE` transaction.
    pub(crate) async fn apply_verified_sync_bundle(
        &self,
        peer_id: String,
        cursor_to: i64,
        merkle_blake3: String,
        records: Vec<SyncDeltaRecord>,
    ) -> Result<DeltaImportReport, StoreError> {
        self.call_immediate(|reply| ImmediateOp::ImportSyncBundle {
            peer_id,
            cursor_to,
            merkle_blake3,
            records,
            reply,
        })
        .await
    }

    // -------------------------------------------------------------------------
    // Internal Dispatch Helpers
    // -------------------------------------------------------------------------

    async fn read<F, T>(&self, f: F) -> Result<T, StoreError>
    where
        F: FnOnce(&Connection) -> Result<T, StoreError> + Send + 'static,
        T: Send + 'static,
    {
        if self.inner.closed.load(Ordering::SeqCst) {
            return Err(StoreError::ActorClosed);
        }
        self.inner
            .read_pool
            .read(self.inner.metrics.clone(), f)
            .await
    }

    async fn call_immediate<T, F>(&self, build: F) -> Result<T, StoreError>
    where
        F: FnOnce(oneshot::Sender<Result<T, StoreError>>) -> ImmediateOp,
    {
        let _permit = self
            .inner
            .immediate_permits
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| StoreError::ActorClosed)?;

        let (tx, rx) = oneshot::channel();
        {
            let (lock, cvar) = &*self.inner.queues;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            if guard.shutdown {
                return Err(StoreError::ActorClosed);
            }
            guard.immediate.push_back(build(tx));
            cvar.notify_one();
        }
        rx.await.map_err(|_| StoreError::ActorClosed)?
    }

    async fn enqueue_batched(&self, op: BatchedOp) -> Result<(), StoreError> {
        let permit = self
            .inner
            .batched_permits
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| StoreError::ActorClosed)?;

        let (lock, cvar) = &*self.inner.queues;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        if guard.shutdown {
            return Err(StoreError::ActorClosed);
        }
        // Hold `permit` in the queue until the writer thread drains and commits this batch.
        guard.batched.push_back((op, permit));
        cvar.notify_one();
        Ok(())
    }
}

#[async_trait]
impl StateStore for LodestoneStore {
    async fn upsert_program_snapshot(
        &self,
        program: ProgramRecord,
        deltas: Vec<DeltaEvent>,
    ) -> Result<(), StoreError> {
        let _ = self
            .scope_snapshot_swap(program, deltas, Vec::new())
            .await?;
        Ok(())
    }

    async fn get_program(&self, program_id: &str) -> Result<Option<ProgramRecord>, StoreError> {
        let pid = program_id.to_owned();
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT program_id, platform, name, url, active, offers_bounty, managed, \
                            policy_json, payout_table_json, includes_json, excludes_json, \
                            scope_blake3, policy_blake3, fetched_at_unix \
                     FROM programs WHERE program_id = ?1",
                )
                .map_err(map_sql_err)?;
            let raw = stmt
                .query_row(params![pid], read_program_tuple)
                .optional()
                .map_err(map_sql_err)?;
            raw.map(tuple_to_program_record).transpose()
        })
        .await
    }

    async fn list_programs(&self) -> Result<Vec<ProgramRecord>, StoreError> {
        self.read(move |conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT program_id, platform, name, url, active, offers_bounty, managed, \
                            policy_json, payout_table_json, includes_json, excludes_json, \
                            scope_blake3, policy_blake3, fetched_at_unix \
                     FROM programs WHERE active = 1 ORDER BY program_id ASC",
                )
                .map_err(map_sql_err)?;
            let raw = collect_rows(
                stmt.query_map([], read_program_tuple)
                    .map_err(map_sql_err)?,
            )?;
            raw.into_iter().map(tuple_to_program_record).collect()
        })
        .await
    }

    async fn lease_next_work_unit(
        &self,
        worker_id: &str,
        lease_ttl_secs: i64,
    ) -> Result<Option<WorkUnit>, StoreError> {
        self.lease_next_work_unit_at(worker_id, lease_ttl_secs, now_unix_secs())
            .await
    }

    async fn renew_work_lease(
        &self,
        work_id: &str,
        worker_id: &str,
        lease_ttl_secs: i64,
        checkpoint_json: Option<String>,
    ) -> Result<(), StoreError> {
        self.renew_work_lease_at(
            work_id,
            worker_id,
            lease_ttl_secs,
            checkpoint_json,
            now_unix_secs(),
        )
        .await
    }

    async fn finish_work_unit(
        &self,
        work_id: &str,
        status: WorkUnitStatus,
        resume_at_unix: Option<i64>,
        checkpoint_json: Option<String>,
    ) -> Result<(), StoreError> {
        let _ = self
            .call_immediate(|reply| ImmediateOp::FinishWorkUnit {
                work_id: work_id.to_owned(),
                expected_worker: None,
                status,
                resume_at_unix,
                checkpoint_json,
                now_unix: now_unix_secs(),
                preempt: false,
                reply,
            })
            .await?;
        Ok(())
    }

    async fn cancel_scope_work(
        &self,
        program_id: &str,
        canonical_key: Option<&str>,
    ) -> Result<u64, StoreError> {
        self.call_immediate(|reply| ImmediateOp::CancelScopeWork {
            program_id: program_id.to_owned(),
            canonical_key: canonical_key.map(str::to_owned),
            now_unix: now_unix_secs(),
            reply,
        })
        .await
    }

    async fn insert_finding_dedupe(&self, finding: Finding) -> Result<bool, StoreError> {
        self.call_immediate(|reply| ImmediateOp::InsertFindingDedupe {
            finding: Box::new(finding),
            reply,
        })
        .await
    }

    async fn upsert_hypothesis(&self, hypothesis: Hypothesis) -> Result<(), StoreError> {
        self.call_immediate(|reply| ImmediateOp::UpsertHypothesis {
            hypothesis: Box::new(hypothesis),
            reply,
        })
        .await
    }
}

// =============================================================================
// Dedicated OS-Thread Single-Writer Loop & In-Memory Monotonic Sync Sequence
// =============================================================================

/// Single-writer in-memory monotonic `sync_seq` counter flushed once per committed SQLite
/// transaction (eliminating 2 SQL round-trips per mutated row while preserving rollback parity).
struct SyncSeqGen {
    current: i64,
    persisted: i64,
}

impl SyncSeqGen {
    fn load(conn: &Connection) -> Self {
        let current = conn
            .query_row("SELECT next_seq FROM sync_sequence WHERE id = 1", [], |r| {
                r.get::<_, i64>(0)
            })
            .unwrap_or(0);
        Self {
            current,
            persisted: current,
        }
    }

    fn next(&mut self) -> i64 {
        self.current = self.current.saturating_add(1);
        self.current
    }

    fn flush_in_tx(&self, tx: &Connection) -> Result<(), StoreError> {
        if self.current != self.persisted {
            let mut stmt = tx
                .prepare_cached("UPDATE sync_sequence SET next_seq = ?1 WHERE id = 1")
                .map_err(map_sql_err)?;
            stmt.execute(params![self.current]).map_err(map_sql_err)?;
        }
        Ok(())
    }

    fn mark_committed(&mut self) {
        self.persisted = self.current;
    }

    fn rollback_to_persisted(&mut self) {
        self.current = self.persisted;
    }
}

/// Ensures that even if the writer OS thread panics unexpectedly, queued callers are never
/// stranded waiting on `oneshot` receivers or held semaphore permits, and reads fail closed.
struct WriterExitGuard {
    queues: Arc<(Mutex<WriterQueues>, Condvar)>,
    closed: Arc<AtomicBool>,
    writer_exited: Arc<AtomicBool>,
    shutdown_done: Arc<Notify>,
}

impl Drop for WriterExitGuard {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
        let (lock, cvar) = &*self.queues;
        {
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard.shutdown = true;
            guard.immediate.clear();
            guard.batched.clear();
            cvar.notify_all();
        }
        self.writer_exited.store(true, Ordering::Release);
        self.shutdown_done.notify_waiters();
    }
}

fn writer_thread_loop(
    mut conn: Connection,
    config: StoreConfig,
    queues: Arc<(Mutex<WriterQueues>, Condvar)>,
    metrics: Arc<AtomicStoreMetrics>,
    closed: Arc<AtomicBool>,
    writer_exited: Arc<AtomicBool>,
    shutdown_done: Arc<Notify>,
) {
    let _exit_guard = WriterExitGuard {
        queues: queues.clone(),
        closed,
        writer_exited,
        shutdown_done,
    };
    let mut seq_gen = SyncSeqGen::load(&conn);
    let mut batch_deadline: Option<Instant> = None;
    let mut next_checkpoint_at = Instant::now() + config.checkpoint_interval;
    let wal_path = wal_path_for(&config.db_path);

    loop {
        enum NextWork {
            Immediate(Box<ImmediateOp>),
            Batch(Vec<(BatchedOp, OwnedSemaphorePermit)>),
            PeriodicCheckpoint,
            Shutdown,
        }

        let action = {
            let (lock, cvar) = &*queues;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());

            loop {
                if let Some(imm) = guard.immediate.pop_front() {
                    break NextWork::Immediate(Box::new(imm));
                }

                let now = Instant::now();
                if !guard.batched.is_empty() && batch_deadline.is_none() {
                    batch_deadline = Some(now + config.batch_flush_interval);
                }

                let batch_ready = !guard.batched.is_empty()
                    && (guard.batched.len() >= config.batch_max_ops
                        || guard.shutdown
                        || batch_deadline.is_some_and(|dl| now >= dl));
                if batch_ready {
                    let take_n = guard.batched.len().min(config.batch_max_ops);
                    let ops: Vec<(BatchedOp, OwnedSemaphorePermit)> =
                        guard.batched.drain(..take_n).collect();
                    batch_deadline = if guard.batched.is_empty() {
                        None
                    } else {
                        Some(Instant::now() + config.batch_flush_interval)
                    };
                    break NextWork::Batch(ops);
                }

                if guard.shutdown {
                    break NextWork::Shutdown;
                }

                if now >= next_checkpoint_at {
                    next_checkpoint_at = now + config.checkpoint_interval;
                    break NextWork::PeriodicCheckpoint;
                }

                let next_wake = match batch_deadline {
                    Some(dl) => dl.min(next_checkpoint_at),
                    None => next_checkpoint_at,
                };
                let wait_for = next_wake
                    .saturating_duration_since(now)
                    .max(Duration::from_millis(1));
                let (new_guard, _) = cvar
                    .wait_timeout(guard, wait_for)
                    .unwrap_or_else(|p| p.into_inner());
                guard = new_guard;
            }
        };

        match action {
            NextWork::Immediate(op) => {
                // Before causal/revocation barrier operations, drain all queued batched writes
                // in a bounded stabilization loop so buffered asset upserts or telemetry cannot
                // slip behind a scope swap/cancel or delta import/truncate.
                if matches!(
                    *op,
                    ImmediateOp::FlushBatched { .. }
                        | ImmediateOp::ScopeSnapshotSwap { .. }
                        | ImmediateOp::CancelScopeWork { .. }
                        | ImmediateOp::ImportSyncBundle { .. }
                        | ImmediateOp::ForceWalTruncate { .. }
                ) {
                    batch_deadline = None;
                    let mut drained_count = 0_u64;
                    let mut flush_res: Result<(), StoreError> = Ok(());
                    for _ in 0..4 {
                        let drained_items = drain_all_batched(&queues);
                        if drained_items.is_empty() {
                            break;
                        }
                        drained_count = drained_count.saturating_add(drained_items.len() as u64);
                        let (drained_ops, drained_permits): (
                            Vec<BatchedOp>,
                            Vec<OwnedSemaphorePermit>,
                        ) = drained_items.into_iter().unzip();
                        let res = execute_batched_ops(
                            &mut conn,
                            &config.shard_id,
                            &mut seq_gen,
                            drained_ops,
                            &metrics,
                        );
                        drop(drained_permits);
                        if let Err(err) = res {
                            flush_res = Err(err);
                            break;
                        }
                    }
                    if let ImmediateOp::FlushBatched { reply } = *op {
                        let _ = reply.send(flush_res.map(|()| drained_count));
                        continue;
                    }
                    if let Err(err) = flush_res {
                        match *op {
                            ImmediateOp::ScopeSnapshotSwap { reply, .. } => {
                                let _ = reply.send(Err(err));
                            }
                            ImmediateOp::CancelScopeWork { reply, .. } => {
                                let _ = reply.send(Err(err));
                            }
                            ImmediateOp::ImportSyncBundle { reply, .. } => {
                                let _ = reply.send(Err(err));
                            }
                            ImmediateOp::ForceWalTruncate { reply } => {
                                let _ = reply.send(Err(err));
                            }
                            _ => {}
                        }
                        continue;
                    }
                }

                handle_immediate_op(
                    &mut conn,
                    &wal_path,
                    &config.shard_id,
                    &mut seq_gen,
                    *op,
                    &metrics,
                );
            }
            NextWork::Batch(items) => {
                let (ops, permits): (Vec<BatchedOp>, Vec<OwnedSemaphorePermit>) =
                    items.into_iter().unzip();
                if let Err(err) =
                    execute_batched_ops(&mut conn, &config.shard_id, &mut seq_gen, ops, &metrics)
                {
                    warn!(error = %err, "batched SQLite flush encountered error");
                }
                drop(permits);
            }
            NextWork::PeriodicCheckpoint => {
                run_periodic_checkpoint(&conn, &wal_path, &config, &metrics);
            }
            NextWork::Shutdown => {
                // Drain any remaining immediate and batched writes before final optimize + checkpoint.
                loop {
                    let next_imm = {
                        let (lock, _) = &*queues;
                        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                        guard.immediate.pop_front()
                    };
                    if let Some(imm) = next_imm {
                        handle_immediate_op(
                            &mut conn,
                            &wal_path,
                            &config.shard_id,
                            &mut seq_gen,
                            imm,
                            &metrics,
                        );
                        continue;
                    }
                    let remaining = drain_all_batched(&queues);
                    if remaining.is_empty() {
                        break;
                    }
                    let (ops, permits): (Vec<BatchedOp>, Vec<OwnedSemaphorePermit>) =
                        remaining.into_iter().unzip();
                    let _ = execute_batched_ops(
                        &mut conn,
                        &config.shard_id,
                        &mut seq_gen,
                        ops,
                        &metrics,
                    );
                    drop(permits);
                }
                let _ = conn.execute_batch("PRAGMA optimize;");
                let _ =
                    execute_wal_checkpoint(&conn, &wal_path, WalCheckpointMode::Passive, &metrics);
                break;
            }
        }
    }
}

fn drain_all_batched(
    queues: &Arc<(Mutex<WriterQueues>, Condvar)>,
) -> Vec<(BatchedOp, OwnedSemaphorePermit)> {
    let (lock, _) = &**queues;
    let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
    guard.batched.drain(..).collect()
}

fn run_periodic_checkpoint(
    conn: &Connection,
    wal_path: &Path,
    config: &StoreConfig,
    metrics: &AtomicStoreMetrics,
) {
    match execute_wal_checkpoint(conn, wal_path, WalCheckpointMode::Passive, metrics) {
        Ok(stats) => {
            if stats.wal_bytes_after > config.wal_truncate_threshold_bytes {
                debug!(
                    wal_bytes = stats.wal_bytes_after,
                    threshold = config.wal_truncate_threshold_bytes,
                    "WAL exceeded truncate threshold; escalating to TRUNCATE"
                );
                let _ =
                    execute_wal_checkpoint(conn, wal_path, WalCheckpointMode::Truncate, metrics);
            }
        }
        Err(err) => {
            warn!(error = %err, "periodic passive WAL checkpoint failed");
        }
    }
}

fn execute_wal_checkpoint(
    conn: &Connection,
    wal_path: &Path,
    mode: WalCheckpointMode,
    metrics: &AtomicStoreMetrics,
) -> Result<WalCheckpointStats, StoreError> {
    let wal_bytes_before = file_len_or_zero(wal_path);
    let pragma = match mode {
        WalCheckpointMode::Passive => "PRAGMA wal_checkpoint(PASSIVE);",
        WalCheckpointMode::Truncate => "PRAGMA wal_checkpoint(TRUNCATE);",
    };
    let (busy, log_frames, checkpointed_frames): (i64, i64, i64) = conn
        .query_row(pragma, [], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })
        .map_err(|e| track_and_map_err(e, metrics))?;
    let wal_bytes_after = file_len_or_zero(wal_path);

    match mode {
        WalCheckpointMode::Passive => {
            metrics
                .wal_checkpoints_passive
                .fetch_add(1, Ordering::Relaxed);
        }
        WalCheckpointMode::Truncate => {
            metrics
                .wal_checkpoints_truncate
                .fetch_add(1, Ordering::Relaxed);
        }
    }
    metrics
        .last_wal_bytes
        .store(wal_bytes_after, Ordering::Relaxed);

    Ok(WalCheckpointStats {
        mode,
        busy,
        log_frames,
        checkpointed_frames,
        wal_bytes_before,
        wal_bytes_after,
    })
}

fn handle_immediate_op(
    conn: &mut Connection,
    wal_path: &Path,
    local_shard_id: &str,
    seq_gen: &mut SyncSeqGen,
    op: ImmediateOp,
    metrics: &AtomicStoreMetrics,
) {
    match op {
        ImmediateOp::ScopeSnapshotSwap {
            program,
            deltas,
            extra_excluded_keys,
            reply,
        } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, seq| {
                tx_scope_snapshot_swap(tx, seq, &program, &deltas, &extra_excluded_keys)
            });
            let _ = reply.send(res);
        }
        ImmediateOp::InsertDeltaEvents { deltas, reply } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, seq| {
                tx_insert_delta_events(tx, seq, &deltas)
            });
            let _ = reply.send(res);
        }
        ImmediateOp::EnqueueWorkUnits { units, reply } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, _| {
                tx_enqueue_work_units(tx, &units)
            });
            let _ = reply.send(res);
        }
        ImmediateOp::LeaseWorkUnit {
            worker_id,
            lease_ttl_secs,
            now_unix,
            reply,
        } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, _| {
                tx_lease_next_work_unit(tx, &worker_id, lease_ttl_secs, now_unix)
            });
            let _ = reply.send(res);
        }
        ImmediateOp::RenewLease {
            work_id,
            worker_id,
            lease_ttl_secs,
            checkpoint_json,
            now_unix,
            reply,
        } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, _| {
                tx_renew_work_lease(
                    tx,
                    &work_id,
                    &worker_id,
                    lease_ttl_secs,
                    checkpoint_json.as_deref(),
                    now_unix,
                )
            });
            let _ = reply.send(res);
        }
        ImmediateOp::CompleteWorkUnit {
            work_id,
            expected_worker,
            checkpoint_json,
            now_unix,
            reply,
        } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, _| {
                tx_finish_work_unit(
                    tx,
                    &work_id,
                    expected_worker.as_ref().map(|(w, a)| (w.as_str(), *a)),
                    WorkUnitStatus::Completed,
                    None,
                    checkpoint_json.as_deref(),
                    now_unix,
                    false,
                )
                .map(|_| ())
            });
            let _ = reply.send(res);
        }
        ImmediateOp::FailWorkUnit {
            work_id,
            expected_worker,
            retryable,
            resume_at_unix,
            checkpoint_json,
            now_unix,
            reply,
        } => {
            let target_status = if retryable {
                WorkUnitStatus::FailedRetryable
            } else {
                WorkUnitStatus::FailedPermanent
            };
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, _| {
                tx_finish_work_unit(
                    tx,
                    &work_id,
                    expected_worker.as_ref().map(|(w, a)| (w.as_str(), *a)),
                    target_status,
                    resume_at_unix,
                    checkpoint_json.as_deref(),
                    now_unix,
                    false,
                )
            });
            let _ = reply.send(res);
        }
        ImmediateOp::FinishWorkUnit {
            work_id,
            expected_worker,
            status,
            resume_at_unix,
            checkpoint_json,
            now_unix,
            preempt,
            reply,
        } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, _| {
                tx_finish_work_unit(
                    tx,
                    &work_id,
                    expected_worker.as_ref().map(|(w, a)| (w.as_str(), *a)),
                    status,
                    resume_at_unix,
                    checkpoint_json.as_deref(),
                    now_unix,
                    preempt,
                )
            });
            let _ = reply.send(res);
        }
        ImmediateOp::ReclaimExpiredLeases { now_unix, reply } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, _| {
                tx_reclaim_expired_leases(tx, now_unix)
            });
            let _ = reply.send(res);
        }
        ImmediateOp::RequeueBackoffUnits {
            program_id,
            now_unix,
            reply,
        } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, _| {
                tx_requeue_backoff_units(tx, &program_id, now_unix)
            });
            let _ = reply.send(res);
        }
        ImmediateOp::CancelScopeWork {
            program_id,
            canonical_key,
            now_unix,
            reply,
        } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, _| {
                tx_cancel_scope_work(tx, &program_id, canonical_key.as_deref(), now_unix)
            });
            let _ = reply.send(res);
        }
        ImmediateOp::InsertFindingDedupe { finding, reply } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, seq| {
                tx_insert_finding_dedupe(tx, seq, &finding, now_unix_secs())
            });
            let _ = reply.send(res);
        }
        ImmediateOp::UpsertHypothesis { hypothesis, reply } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, seq| {
                tx_upsert_hypothesis(tx, seq, &hypothesis)
            });
            let _ = reply.send(res);
        }
        ImmediateOp::UpsertHypothesisEdge { edge, reply } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, seq| {
                tx_upsert_hypothesis_edge(tx, seq, &edge)
            });
            let _ = reply.send(res);
        }
        ImmediateOp::SwapChaosProgramState { state, reply } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, seq| {
                tx_swap_chaos_state(tx, seq, &state)
            });
            let _ = reply.send(res);
        }
        ImmediateOp::UpsertAsset { asset, reply } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, seq| {
                tx_upsert_asset(tx, seq, &asset)
            });
            let _ = reply.send(res);
        }
        ImmediateOp::UpsertGraphNode { node, reply } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, seq| {
                tx_upsert_graph_node(tx, seq, &node, now_unix_secs())
            });
            let _ = reply.send(res);
        }
        ImmediateOp::UpsertGraphEdge { edge, reply } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, seq| {
                tx_upsert_graph_edge(tx, seq, &edge, now_unix_secs())
            });
            let _ = reply.send(res);
        }
        ImmediateOp::UpsertStackCwePrior { prior, reply } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, seq| {
                tx_upsert_stack_cwe_prior(tx, seq, &prior)
            });
            let _ = reply.send(res);
        }
        ImmediateOp::UpsertLatentPrototype { prototype, reply } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, seq| {
                tx_upsert_latent_prototype(tx, seq, &prototype)
            });
            let _ = reply.send(res);
        }
        ImmediateOp::RecordExportCursor {
            peer_id,
            exported_seq,
            merkle_blake3,
            reply,
        } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, _| {
                tx_record_export_cursor(tx, &peer_id, exported_seq, &merkle_blake3)
            });
            let _ = reply.send(res);
        }
        ImmediateOp::ImportSyncBundle {
            peer_id,
            cursor_to,
            merkle_blake3,
            records,
            reply,
        } => {
            let res = run_immediate_tx(conn, seq_gen, metrics, |tx, seq| {
                tx_import_sync_bundle(
                    tx,
                    seq,
                    local_shard_id,
                    &peer_id,
                    cursor_to,
                    &merkle_blake3,
                    &records,
                )
            });
            let _ = reply.send(res);
        }
        ImmediateOp::FlushBatched { reply } => {
            let _ = reply.send(Ok(0));
        }
        ImmediateOp::CheckpointPassive { reply } => {
            let res = execute_wal_checkpoint(conn, wal_path, WalCheckpointMode::Passive, metrics);
            let _ = reply.send(res);
        }
        ImmediateOp::ForceWalTruncate { reply } => {
            let res = execute_wal_checkpoint(conn, wal_path, WalCheckpointMode::Truncate, metrics);
            let _ = reply.send(res);
        }
    }
}

fn run_immediate_tx<T, F>(
    conn: &mut Connection,
    seq_gen: &mut SyncSeqGen,
    metrics: &AtomicStoreMetrics,
    f: F,
) -> Result<T, StoreError>
where
    F: FnOnce(&Transaction<'_>, &mut SyncSeqGen) -> Result<T, StoreError>,
{
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|e| track_and_map_err(e, metrics))?;
    let val = match f(&tx, seq_gen) {
        Ok(v) => v,
        Err(err) => {
            seq_gen.rollback_to_persisted();
            return Err(err);
        }
    };
    if let Err(err) = seq_gen.flush_in_tx(&tx) {
        seq_gen.rollback_to_persisted();
        return Err(err);
    }
    if let Err(err) = tx.commit() {
        seq_gen.rollback_to_persisted();
        return Err(track_and_map_err(err, metrics));
    }
    seq_gen.mark_committed();
    metrics.immediate_writes.fetch_add(1, Ordering::Relaxed);
    Ok(val)
}

fn execute_batched_ops(
    conn: &mut Connection,
    shard_id: &str,
    seq_gen: &mut SyncSeqGen,
    ops: Vec<BatchedOp>,
    metrics: &AtomicStoreMetrics,
) -> Result<(), StoreError> {
    if ops.is_empty() {
        return Ok(());
    }
    let mut tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|e| track_and_map_err(e, metrics))?;

    let mut committed_ops = 0_u64;
    for op in ops {
        let sp_saved_seq = seq_gen.current;
        let mut sp = match tx.savepoint() {
            Ok(sp) => sp,
            Err(e) => {
                seq_gen.rollback_to_persisted();
                return Err(track_and_map_err(e, metrics));
            }
        };
        let res = match op {
            BatchedOp::AssetUpsert(asset) => tx_upsert_asset(&sp, seq_gen, &asset),
            BatchedOp::AssetSnapshot(snap) => tx_upsert_asset_snapshot(&sp, seq_gen, &snap),
            BatchedOp::ArtifactSnapshot(snap) => tx_upsert_artifact_snapshot(&sp, seq_gen, &snap),
            BatchedOp::StageWatermark(wm) => tx_upsert_stage_watermark(&sp, seq_gen, &wm),
            BatchedOp::GraphNodeUpsert(node) => {
                tx_upsert_graph_node(&sp, seq_gen, &node, now_unix_secs())
            }
            BatchedOp::GraphEdgeUpsert(edge) => {
                tx_upsert_graph_edge(&sp, seq_gen, &edge, now_unix_secs())
            }
            BatchedOp::CalibrationSample(sample) => {
                tx_upsert_calibration_sample(&sp, seq_gen, &sample)
            }
            BatchedOp::BanditUpdate(delta) => {
                tx_apply_local_bandit_delta(&sp, seq_gen, shard_id, &delta)
            }
            BatchedOp::JepaCheckpoint(cp) => tx_upsert_jepa_checkpoint(&sp, seq_gen, &cp),
            BatchedOp::AuditLog(entry) => tx_insert_audit_log(&sp, &entry),
        };
        match res {
            Ok(()) => {
                if let Err(e) = sp.commit() {
                    seq_gen.current = sp_saved_seq;
                    warn!(error = %e, "batched SQLite op savepoint commit failed");
                } else {
                    committed_ops += 1;
                }
            }
            Err(err) => {
                seq_gen.current = sp_saved_seq;
                let _ = sp.rollback();
                warn!(error = %err, "individual batched SQLite op failed inside flush");
            }
        }
    }

    if let Err(err) = seq_gen.flush_in_tx(&tx) {
        seq_gen.rollback_to_persisted();
        return Err(err);
    }
    if let Err(err) = tx.commit() {
        seq_gen.rollback_to_persisted();
        return Err(track_and_map_err(err, metrics));
    }
    seq_gen.mark_committed();
    metrics
        .batched_ops_committed
        .fetch_add(committed_ops, Ordering::Relaxed);
    metrics.batch_flushes.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

// =============================================================================
// Core Transactional Implementations
// =============================================================================

fn tx_insert_delta_events(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    deltas: &[DeltaEvent],
) -> Result<u64, StoreError> {
    let mut stmt = tx
        .prepare_cached(
            "INSERT OR IGNORE INTO delta_events (
                event_id, program_id, kind, canonical_key, detail_json, detected_at_unix, sync_seq
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        )
        .map_err(map_sql_err)?;
    let mut inserted = 0_u64;
    for delta in deltas {
        let kind_str = delta_kind_to_str(delta.kind)?;
        let d_seq = seq_gen.next();
        let changed = stmt
            .execute(params![
                delta.event_id,
                delta.program_id,
                kind_str,
                delta.canonical_key,
                delta.detail_json,
                delta.detected_at_unix,
                d_seq,
            ])
            .map_err(map_sql_err)?;
        inserted += changed as u64;
    }
    Ok(inserted)
}

fn tx_apply_scope_revocations(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    program: &ProgramRecord,
    prev_includes: &[ScopeRule],
    explicit_revoked_keys: &[String],
    now: i64,
) -> Result<(u64, u64, u64), StoreError> {
    // Only include rules that remain `eligible_for_submission == true` keep a target active.
    // An include rule removed, narrowed in-place under the same `rule_id`, OR flipped to
    // `eligible_for_submission == false` triggers immediate revocation unless another
    // submission-eligible include rule still covers the target.
    let active_includes: Vec<&ScopeRule> = program
        .includes
        .iter()
        .filter(|r| r.eligible_for_submission)
        .collect();
    let revoked_includes: Vec<&ScopeRule> = prev_includes
        .iter()
        .filter(|old| {
            old.eligible_for_submission
                && !active_includes.iter().any(|cur| {
                    cur.rule_id == old.rule_id
                        && cur.canonical == old.canonical
                        && cur.kind == old.kind
                })
        })
        .chain(
            program
                .includes
                .iter()
                .filter(|r| !r.eligible_for_submission),
        )
        .collect();

    let is_target_revoked = |target: &str| -> bool {
        if !program.active {
            return true;
        }
        if program
            .excludes
            .iter()
            .any(|r| target_matches_rule(target, r))
        {
            return true;
        }
        if explicit_revoked_keys
            .iter()
            .any(|k| target_matches_key(target, k))
        {
            return true;
        }
        if revoked_includes
            .iter()
            .any(|r| target_matches_rule(target, r))
            && !active_includes
                .iter()
                .any(|r| target_matches_rule(target, r))
        {
            return true;
        }
        false
    };

    // 1. Cancel all non-terminal work units matching revoked/excluded targets (checking BOTH
    // `work_units.asset_id` and joined `assets.canonical_value` so `ast_*` FK IDs cancel too).
    let active_work: Vec<(String, String, Option<String>)> = query_all(
        tx,
        "SELECT w.work_id, w.asset_id, a.canonical_value \
         FROM work_units w \
         LEFT JOIN assets a \
           ON a.program_id = w.program_id AND a.asset_id = w.asset_id \
         WHERE w.program_id = ?1 \
           AND w.status IN ('queued', 'leased', 'running', 'failed_retryable', 'paused_backoff')",
        params![program.program_id],
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<String>>(2)?,
            ))
        },
    )?;
    let mut work_units_cancelled = 0_u64;
    if !active_work.is_empty() {
        let mut cancel_stmt = tx
            .prepare_cached(
                "UPDATE work_units \
                 SET status = 'cancelled_scope_revoked', \
                     leased_by = NULL, \
                     lease_expires_at = NULL, \
                     updated_at_unix = ?1 \
                 WHERE work_id = ?2",
            )
            .map_err(map_sql_err)?;
        for (work_id, asset_id, canonical_value) in active_work {
            if is_target_revoked(&asset_id)
                || canonical_value.as_deref().is_some_and(&is_target_revoked)
            {
                let n = cancel_stmt
                    .execute(params![now, work_id])
                    .map_err(map_sql_err)?;
                work_units_cancelled += n as u64;
            }
        }
    }

    // 2. Deactivate matching active assets.
    let active_assets: Vec<(String, String)> = query_all(
        tx,
        "SELECT asset_id, canonical_value FROM assets \
         WHERE program_id = ?1 AND active = 1",
        params![program.program_id],
        |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
    )?;
    let mut assets_deactivated = 0_u64;
    if !active_assets.is_empty() {
        let mut deact_stmt = tx
            .prepare_cached(
                "UPDATE assets SET active = 0, updated_at = MAX(updated_at, ?1), sync_seq = ?2 \
                 WHERE asset_id = ?3",
            )
            .map_err(map_sql_err)?;
        for (asset_id, canonical_value) in active_assets {
            if is_target_revoked(&canonical_value) || is_target_revoked(&asset_id) {
                let seq = seq_gen.next();
                let n = deact_stmt
                    .execute(params![now, seq, asset_id])
                    .map_err(map_sql_err)?;
                assets_deactivated += n as u64;
            }
        }
    }

    // 3. Mark non-terminal hypotheses on excluded targets as `blocked_compliance`
    // (checking BOTH `h.target` and joined `a.canonical_value` so `ast_*` targets block too).
    let active_hyps: Vec<(String, String, String, Option<String>)> = query_all(
        tx,
        "SELECT h.hypothesis_id, h.target, h.hypothesis_json, a.canonical_value \
         FROM hypotheses h \
         LEFT JOIN assets a \
           ON a.program_id = h.program_id AND a.asset_id = h.target \
         WHERE h.program_id = ?1 \
           AND h.state IN ('candidate', 'probing', 'awaiting_oracle')",
        params![program.program_id],
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?,
            ))
        },
    )?;
    let mut hypotheses_blocked = 0_u64;
    if !active_hyps.is_empty() {
        let mut block_stmt = tx
            .prepare_cached(
                "UPDATE hypotheses \
                 SET state = 'blocked_compliance', \
                     hypothesis_json = ?1, \
                     updated_at_unix = ?2, \
                     sync_seq = ?3 \
                 WHERE hypothesis_id = ?4",
            )
            .map_err(map_sql_err)?;
        for (hyp_id, target, hyp_json, canonical_value) in active_hyps {
            if is_target_revoked(&target)
                || canonical_value.as_deref().is_some_and(&is_target_revoked)
            {
                let mut h: Hypothesis = serde_json::from_str(&hyp_json)
                    .map_err(|e| StoreError::Serialization(e.to_string()))?;
                h.mark_blocked_compliance();
                let updated_json = serde_json::to_string(&h)
                    .map_err(|e| StoreError::Serialization(e.to_string()))?;
                let seq = seq_gen.next();
                let n = block_stmt
                    .execute(params![updated_json, h.updated_at_unix, seq, hyp_id])
                    .map_err(map_sql_err)?;
                hypotheses_blocked += n as u64;
            }
        }
    }

    Ok((work_units_cancelled, assets_deactivated, hypotheses_blocked))
}

fn tx_scope_snapshot_swap(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    program: &ProgramRecord,
    deltas: &[DeltaEvent],
    extra_excluded_keys: &[String],
) -> Result<ScopeSwapResult, StoreError> {
    let now = now_unix_secs();

    // Load previous includes (if any) so removed/narrowed include rules are detected atomically.
    let prev_includes_json: Option<String> = {
        let mut stmt = tx
            .prepare_cached("SELECT includes_json FROM programs WHERE program_id = ?1")
            .map_err(map_sql_err)?;
        stmt.query_row(params![program.program_id], |r| r.get(0))
            .optional()
            .map_err(map_sql_err)?
    };
    let prev_includes: Vec<ScopeRule> = match prev_includes_json {
        Some(raw) => serde_json::from_str(&raw)
            .map_err(|e| StoreError::Serialization(format!("invalid stored includes_json: {e}")))?,
        None => Vec::new(),
    };

    let policy_json = serde_json::to_string(&program.policy)
        .map_err(|e| StoreError::Serialization(e.to_string()))?;
    let payout_table_json = serde_json::to_string(&program.payout_table)
        .map_err(|e| StoreError::Serialization(e.to_string()))?;
    let includes_json = serde_json::to_string(&program.includes)
        .map_err(|e| StoreError::Serialization(e.to_string()))?;
    let excludes_json = serde_json::to_string(&program.excludes)
        .map_err(|e| StoreError::Serialization(e.to_string()))?;

    let prog_seq = seq_gen.next();
    {
        let mut stmt = tx
            .prepare_cached(
                "INSERT INTO programs (
                    program_id, platform, name, url, active, offers_bounty, managed,
                    policy_json, payout_table_json, includes_json, excludes_json,
                    scope_blake3, policy_blake3, fetched_at_unix, updated_at, sync_seq
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)
                 ON CONFLICT(program_id) DO UPDATE SET
                    platform = excluded.platform,
                    name = excluded.name,
                    url = excluded.url,
                    active = excluded.active,
                    offers_bounty = excluded.offers_bounty,
                    managed = excluded.managed,
                    policy_json = excluded.policy_json,
                    payout_table_json = excluded.payout_table_json,
                    includes_json = excluded.includes_json,
                    excludes_json = excluded.excludes_json,
                    scope_blake3 = excluded.scope_blake3,
                    policy_blake3 = excluded.policy_blake3,
                    fetched_at_unix = excluded.fetched_at_unix,
                    updated_at = excluded.updated_at,
                    sync_seq = excluded.sync_seq",
            )
            .map_err(map_sql_err)?;
        stmt.execute(params![
            program.program_id,
            program.platform.slug(),
            program.name,
            program.url,
            i64::from(program.active),
            i64::from(program.offers_bounty),
            i64::from(program.managed),
            policy_json,
            payout_table_json,
            includes_json,
            excludes_json,
            program.scope_blake3,
            program.policy_blake3,
            program.fetched_at_unix,
            now,
            prog_seq,
        ])
        .map_err(map_sql_err)?;
    }

    let snapshot_id = format!("ss_{}", Uuid::now_v7().simple());
    let snap_seq = seq_gen.next();
    {
        let mut stmt = tx
            .prepare_cached(
                "INSERT INTO scope_snapshots (
                    snapshot_id, program_id, scope_blake3, policy_blake3,
                    includes_json, excludes_json, policy_json, captured_at, sync_seq
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            )
            .map_err(map_sql_err)?;
        stmt.execute(params![
            snapshot_id,
            program.program_id,
            program.scope_blake3,
            program.policy_blake3,
            includes_json,
            excludes_json,
            policy_json,
            program.fetched_at_unix.max(now),
            snap_seq,
        ])
        .map_err(map_sql_err)?;
    }

    let mut explicit_revoked_keys: Vec<String> = extra_excluded_keys.to_vec();
    for delta in deltas {
        if matches!(
            delta.kind,
            DeltaEventKind::ExclusionAdded | DeltaEventKind::ScopeAssetRemoved
        ) {
            explicit_revoked_keys.push(delta.canonical_key.clone());
        }
    }
    let delta_events_inserted = tx_insert_delta_events(tx, seq_gen, deltas)?;

    let (work_units_cancelled, assets_deactivated, hypotheses_blocked) =
        tx_apply_scope_revocations(
            tx,
            seq_gen,
            program,
            &prev_includes,
            &explicit_revoked_keys,
            now,
        )?;

    Ok(ScopeSwapResult {
        snapshot_id,
        delta_events_inserted,
        work_units_cancelled,
        assets_deactivated,
        hypotheses_blocked,
    })
}

fn tx_enqueue_work_units(tx: &Transaction<'_>, units: &[WorkUnit]) -> Result<u64, StoreError> {
    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO work_units (
                work_id, program_id, asset_id, stage, priority_score, status,
                attempt_count, max_attempts, leased_by, lease_expires_at,
                resume_at_unix, checkpoint_json, created_at_unix, updated_at_unix
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
             ON CONFLICT(work_id) DO NOTHING",
        )
        .map_err(map_sql_err)?;

    let mut inserted = 0_u64;
    for u in units {
        if matches!(u.status, WorkUnitStatus::Leased | WorkUnitStatus::Running)
            && (u.leased_by.is_none() || u.lease_expires_at.is_none())
        {
            return Err(StoreError::Sqlite(format!(
                "cannot enqueue work_unit `{}` in `{}` state without leased_by and lease_expires_at",
                u.work_id,
                work_status_to_str(u.status)
            )));
        }

        let max_attempts = u.max_attempts.max(1);
        let priority = sanitize_f64(u.priority_score, 0.0);
        let (effective_status, leased_by, lease_expires_at, resume_at_unix) =
            if matches!(
                u.status,
                WorkUnitStatus::Queued | WorkUnitStatus::FailedRetryable
            ) && u.attempt_count >= max_attempts
            {
                (WorkUnitStatus::FailedPermanent, None, None, None)
            } else {
                (
                    u.status,
                    u.leased_by.as_deref(),
                    u.lease_expires_at,
                    u.resume_at_unix,
                )
            };

        let n = stmt
            .execute(params![
                u.work_id,
                u.program_id,
                u.asset_id,
                stage_to_str(u.stage),
                priority,
                work_status_to_str(effective_status),
                i64::from(u.attempt_count),
                i64::from(max_attempts),
                leased_by,
                lease_expires_at,
                resume_at_unix,
                u.checkpoint_json,
                u.created_at_unix,
                u.updated_at_unix,
            ])
            .map_err(map_sql_err)?;
        inserted += n as u64;
    }
    Ok(inserted)
}

fn tx_reclaim_expired_leases(
    tx: &Transaction<'_>,
    now_unix: i64,
) -> Result<LeaseReclaimStats, StoreError> {
    let dead_lettered = {
        let mut stmt = tx
            .prepare_cached(
                "UPDATE work_units \
                 SET status = 'failed_permanent', \
                     leased_by = NULL, \
                     lease_expires_at = NULL, \
                     resume_at_unix = NULL, \
                     updated_at_unix = ?1 \
                 WHERE status IN ('leased', 'running') \
                   AND lease_expires_at IS NOT NULL \
                   AND lease_expires_at <= ?1 \
                   AND attempt_count >= max_attempts",
            )
            .map_err(map_sql_err)?;
        stmt.execute(params![now_unix]).map_err(map_sql_err)? as u64
    };

    let requeued = {
        let mut stmt = tx
            .prepare_cached(
                "UPDATE work_units \
                 SET status = 'queued', \
                     leased_by = NULL, \
                     lease_expires_at = NULL, \
                     updated_at_unix = ?1 \
                 WHERE status IN ('leased', 'running') \
                   AND lease_expires_at IS NOT NULL \
                   AND lease_expires_at <= ?1 \
                   AND attempt_count < max_attempts",
            )
            .map_err(map_sql_err)?;
        stmt.execute(params![now_unix]).map_err(map_sql_err)? as u64
    };

    Ok(LeaseReclaimStats {
        requeued,
        dead_lettered,
    })
}

/// Single-statement `O(E_expired)` hot-path lease reclaimer over
/// `idx_work_units_lease_expiry(status, lease_expires_at)`, avoiding any `O(Q)` scan of
/// queued/retryable rows (`tx_enqueue_work_units` and `tx_finish_work_unit` enforce
/// `attempt_count < max_attempts` on every transition into `'queued'`/`'failed_retryable'`).
fn tx_reclaim_expired_leases_fast(tx: &Transaction<'_>, now_unix: i64) -> Result<u64, StoreError> {
    let mut stmt = tx
        .prepare_cached(
            "UPDATE work_units \
             SET status = CASE \
                     WHEN attempt_count >= max_attempts THEN 'failed_permanent' \
                     ELSE 'queued' \
                 END, \
                 leased_by = NULL, \
                 lease_expires_at = NULL, \
                 resume_at_unix = CASE \
                     WHEN attempt_count >= max_attempts THEN NULL \
                     ELSE resume_at_unix \
                 END, \
                 updated_at_unix = ?1 \
             WHERE status IN ('leased', 'running') \
               AND lease_expires_at IS NOT NULL \
               AND lease_expires_at <= ?1",
        )
        .map_err(map_sql_err)?;
    Ok(stmt.execute(params![now_unix]).map_err(map_sql_err)? as u64)
}

/// Promotes due `failed_retryable` and `paused_backoff` rows into `queued` using
/// `idx_work_units_resume(status, resume_at_unix)` so the hot lease query executes a single
/// `O(log N)` seek on `idx_work_units_ready_v2` with zero temp B-tree sorting.
fn tx_promote_due_retryable_work(tx: &Transaction<'_>, now_unix: i64) -> Result<u64, StoreError> {
    let mut stmt_null = tx
        .prepare_cached(
            "UPDATE work_units \
             SET status = 'queued', \
                 resume_at_unix = NULL, \
                 updated_at_unix = ?1 \
             WHERE status IN ('failed_retryable', 'paused_backoff') \
               AND resume_at_unix IS NULL \
               AND attempt_count < max_attempts",
        )
        .map_err(map_sql_err)?;
    let n1 = stmt_null.execute(params![now_unix]).map_err(map_sql_err)? as u64;

    let mut stmt_due = tx
        .prepare_cached(
            "UPDATE work_units \
             SET status = 'queued', \
                 resume_at_unix = NULL, \
                 updated_at_unix = ?1 \
             WHERE status IN ('failed_retryable', 'paused_backoff') \
               AND resume_at_unix <= ?1 \
               AND attempt_count < max_attempts",
        )
        .map_err(map_sql_err)?;
    let n2 = stmt_due.execute(params![now_unix]).map_err(map_sql_err)? as u64;
    Ok(n1 + n2)
}

fn tx_lease_next_work_unit(
    tx: &Transaction<'_>,
    worker_id: &str,
    lease_ttl_secs: i64,
    now_unix: i64,
) -> Result<Option<WorkUnit>, StoreError> {
    let _ = tx_reclaim_expired_leases_fast(tx, now_unix)?;
    let _ = tx_promote_due_retryable_work(tx, now_unix)?;

    let candidate: Option<WorkUnitTuple> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT work_id, program_id, asset_id, stage, priority_score, status, \
                        attempt_count, max_attempts, leased_by, lease_expires_at, \
                        resume_at_unix, checkpoint_json, created_at_unix, updated_at_unix \
                 FROM work_units \
                 WHERE status = 'queued' \
                   AND attempt_count < max_attempts \
                 ORDER BY priority_score DESC, created_at_unix ASC, work_id ASC \
                 LIMIT 1",
            )
            .map_err(map_sql_err)?;
        stmt.query_row([], read_work_unit_tuple)
            .optional()
            .map_err(map_sql_err)?
    };

    let Some(raw) = candidate else {
        return Ok(None);
    };
    let mut unit = tuple_to_work_unit(raw)?;
    let lease_expires_at = now_unix.saturating_add(lease_ttl_secs.max(1));
    unit.status = WorkUnitStatus::Leased;
    unit.attempt_count = unit.attempt_count.saturating_add(1);
    unit.leased_by = Some(worker_id.to_owned());
    unit.lease_expires_at = Some(lease_expires_at);
    unit.resume_at_unix = None;
    unit.updated_at_unix = now_unix;

    let mut update_stmt = tx
        .prepare_cached(
            "UPDATE work_units \
             SET status = 'leased', \
                 attempt_count = ?1, \
                 leased_by = ?2, \
                 lease_expires_at = ?3, \
                 resume_at_unix = NULL, \
                 updated_at_unix = ?4 \
             WHERE work_id = ?5",
        )
        .map_err(map_sql_err)?;
    update_stmt
        .execute(params![
            i64::from(unit.attempt_count),
            worker_id,
            lease_expires_at,
            now_unix,
            unit.work_id,
        ])
        .map_err(map_sql_err)?;

    Ok(Some(unit))
}

fn tx_renew_work_lease(
    tx: &Transaction<'_>,
    work_id: &str,
    worker_id: &str,
    lease_ttl_secs: i64,
    checkpoint_json: Option<&str>,
    now_unix: i64,
) -> Result<(), StoreError> {
    let existing: Option<(String, Option<String>, Option<i64>)> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT status, leased_by, lease_expires_at FROM work_units WHERE work_id = ?1",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(params![work_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .optional()
            .map_err(map_sql_err)?
    };

    let Some((status, leased_by, current_expires_at)) = existing else {
        return Err(StoreError::NotFound(format!("work_unit `{work_id}`")));
    };
    if !matches!(status.as_str(), "leased" | "running")
        || leased_by.as_deref() != Some(worker_id)
        || current_expires_at.is_none_or(|exp| exp <= now_unix)
    {
        return Err(StoreError::Sqlite(format!(
            "cannot renew work_unit `{work_id}`: status=`{status}`, leased_by=`{leased_by:?}`, \
             lease_expires_at=`{current_expires_at:?}`, now=`{now_unix}`, caller=`{worker_id}`"
        )));
    }

    let lease_expires_at = now_unix.saturating_add(lease_ttl_secs.max(1));
    let mut update_stmt = tx
        .prepare_cached(
            "UPDATE work_units \
             SET status = 'running', \
                 lease_expires_at = ?1, \
                 checkpoint_json = COALESCE(?2, checkpoint_json), \
                 updated_at_unix = ?3 \
             WHERE work_id = ?4",
        )
        .map_err(map_sql_err)?;
    update_stmt
        .execute(params![
            lease_expires_at,
            checkpoint_json,
            now_unix,
            work_id
        ])
        .map_err(map_sql_err)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn tx_finish_work_unit(
    tx: &Transaction<'_>,
    work_id: &str,
    expected_worker: Option<(&str, Option<u32>)>,
    requested_status: WorkUnitStatus,
    resume_at_unix: Option<i64>,
    checkpoint_json: Option<&str>,
    now_unix: i64,
    preempt: bool,
) -> Result<WorkUnitStatus, StoreError> {
    if matches!(
        requested_status,
        WorkUnitStatus::Queued | WorkUnitStatus::Leased | WorkUnitStatus::Running
    ) {
        return Err(StoreError::Sqlite(format!(
            "cannot finish work_unit `{work_id}` into active/queued state `{}`",
            work_status_to_str(requested_status)
        )));
    }

    let existing: Option<(String, i64, i64, Option<String>)> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT status, attempt_count, max_attempts, leased_by \
                 FROM work_units WHERE work_id = ?1",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(params![work_id], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
        })
        .optional()
        .map_err(map_sql_err)?
    };

    let Some((status_str, attempt_count, max_attempts, leased_by)) = existing else {
        return Err(StoreError::NotFound(format!("work_unit `{work_id}`")));
    };

    let current_status = parse_work_status(&status_str)?;
    // Strictly immutable terminal states: a scope-revoked, dead-lettered, or completed unit
    // MUST NEVER be resurrected back into a retryable or active state by a racing worker.
    if matches!(
        current_status,
        WorkUnitStatus::CancelledScopeRevoked
            | WorkUnitStatus::FailedPermanent
            | WorkUnitStatus::Completed
    ) {
        if let Some((worker, _)) = expected_worker {
            return Err(StoreError::Sqlite(format!(
                "fenced finish rejected for work_unit `{work_id}` by worker `{worker}`: \
                 already in terminal state `{}`",
                work_status_to_str(current_status)
            )));
        }
        return Ok(current_status);
    }

    if let Some((worker, expected_attempt)) = expected_worker {
        let attempt_matches = expected_attempt.is_none_or(|att| attempt_count == i64::from(att));
        if !matches!(
            current_status,
            WorkUnitStatus::Leased | WorkUnitStatus::Running
        ) || leased_by.as_deref() != Some(worker)
            || !attempt_matches
        {
            return Err(StoreError::Sqlite(format!(
                "stale or unauthorized lease fence for work_unit `{work_id}`: \
                 status=`{status_str}`, leased_by=`{leased_by:?}`, attempt={attempt_count}, \
                 caller=`{worker}`, expected_attempt=`{expected_attempt:?}`"
            )));
        }
    } else if requested_status != WorkUnitStatus::CancelledScopeRevoked
        && !matches!(
            current_status,
            WorkUnitStatus::Leased | WorkUnitStatus::Running
        )
    {
        return Err(StoreError::Sqlite(format!(
            "cannot finish unleased work_unit `{work_id}` in state `{status_str}` into `{}`",
            work_status_to_str(requested_status)
        )));
    }

    // Watchdog preemption and explicit `PausedBackoff` (429/503/WAF backoff) MUST NOT consume
    // a retry failure attempt so attempt-ceiling units resume cleanly after `resume_at_unix`.
    let new_attempt_count = if (preempt || requested_status == WorkUnitStatus::PausedBackoff)
        && matches!(
            current_status,
            WorkUnitStatus::Leased | WorkUnitStatus::Running
        ) {
        (attempt_count - 1).max(0)
    } else {
        attempt_count
    };

    // Enforce dead-letter ceiling: attempt_count >= max_attempts ALWAYS becomes FailedPermanent.
    let final_status = if requested_status == WorkUnitStatus::FailedRetryable
        && new_attempt_count >= max_attempts
    {
        WorkUnitStatus::FailedPermanent
    } else {
        requested_status
    };

    let effective_resume = match final_status {
        WorkUnitStatus::FailedRetryable | WorkUnitStatus::PausedBackoff => resume_at_unix,
        _ => None,
    };

    let mut update_stmt = tx
        .prepare_cached(
            "UPDATE work_units \
             SET status = ?1, \
                 attempt_count = ?2, \
                 leased_by = NULL, \
                 lease_expires_at = NULL, \
                 resume_at_unix = ?3, \
                 checkpoint_json = COALESCE(?4, checkpoint_json), \
                 updated_at_unix = ?5 \
             WHERE work_id = ?6",
        )
        .map_err(map_sql_err)?;
    update_stmt
        .execute(params![
            work_status_to_str(final_status),
            new_attempt_count,
            effective_resume,
            checkpoint_json,
            now_unix,
            work_id,
        ])
        .map_err(map_sql_err)?;

    Ok(final_status)
}

fn tx_requeue_backoff_units(
    tx: &Transaction<'_>,
    program_id: &str,
    now_unix: i64,
) -> Result<u64, StoreError> {
    let mut stmt = tx
        .prepare_cached(
            "UPDATE work_units \
             SET status = 'queued', \
                 resume_at_unix = NULL, \
                 leased_by = NULL, \
                 lease_expires_at = NULL, \
                 updated_at_unix = ?1 \
             WHERE program_id = ?2 \
               AND status IN ('paused_backoff', 'failed_retryable') \
               AND attempt_count < max_attempts",
        )
        .map_err(map_sql_err)?;
    let n = stmt
        .execute(params![now_unix, program_id])
        .map_err(map_sql_err)?;
    Ok(n as u64)
}

fn tx_cancel_scope_work(
    tx: &Transaction<'_>,
    program_id: &str,
    canonical_key: Option<&str>,
    now_unix: i64,
) -> Result<u64, StoreError> {
    if let Some(key) = canonical_key {
        let active: Vec<(String, String, Option<String>)> = query_all(
            tx,
            "SELECT w.work_id, w.asset_id, a.canonical_value \
             FROM work_units w \
             LEFT JOIN assets a \
               ON a.program_id = w.program_id AND a.asset_id = w.asset_id \
             WHERE w.program_id = ?1 \
               AND w.status IN ('queued', 'leased', 'running', 'failed_retryable', 'paused_backoff')",
            params![program_id],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                ))
            },
        )?;
        let mut cancelled = 0_u64;
        if !active.is_empty() {
            let mut stmt = tx
                .prepare_cached(
                    "UPDATE work_units \
                     SET status = 'cancelled_scope_revoked', \
                         leased_by = NULL, \
                         lease_expires_at = NULL, \
                         updated_at_unix = ?1 \
                     WHERE work_id = ?2",
                )
                .map_err(map_sql_err)?;
            for (work_id, asset_id, canonical_value) in active {
                if target_matches_key(&asset_id, key)
                    || canonical_value
                        .as_deref()
                        .is_some_and(|cv| target_matches_key(cv, key))
                {
                    let n = stmt
                        .execute(params![now_unix, work_id])
                        .map_err(map_sql_err)?;
                    cancelled += n as u64;
                }
            }
        }
        Ok(cancelled)
    } else {
        let mut stmt = tx
            .prepare_cached(
                "UPDATE work_units \
                 SET status = 'cancelled_scope_revoked', \
                     leased_by = NULL, \
                     lease_expires_at = NULL, \
                     updated_at_unix = ?1 \
                 WHERE program_id = ?2 \
                   AND status IN ('queued', 'leased', 'running', 'failed_retryable', 'paused_backoff')",
            )
            .map_err(map_sql_err)?;
        let n = stmt
            .execute(params![now_unix, program_id])
            .map_err(map_sql_err)?;
        Ok(n as u64)
    }
}

fn finding_status_rank(status: FindingStatus) -> u8 {
    match status {
        FindingStatus::Candidate => 0,
        FindingStatus::TransientOrFalsePositive => 1,
        FindingStatus::SuppressedNoise => 2,
        FindingStatus::DisputedNeedsHumanReview => 3,
        FindingStatus::Corroborated => 4,
        FindingStatus::PendingHumanReview => 5,
    }
}

fn sanitize_finding_cvss(score: Option<f32>) -> Option<f32> {
    score.filter(|v| v.is_finite())
}

fn finding_descriptive_hash(f: &Finding) -> Result<String, StoreError> {
    jcs_blake3(&(
        &f.target_url,
        &f.rule_id,
        &f.matcher_name,
        &f.title,
        &f.cwe_id,
        &f.cve_id,
        &f.cvss_vector,
        sanitize_finding_cvss(f.cvss_score).map(f64::from),
        &f.redacted_evidence,
    ))
}

/// Pure Associative, Commutative, Idempotent (ACI) product join-semilattice merge for [`Finding`]:
/// - `first_seen_unix`: `MIN`
/// - `last_seen_unix`: `MAX`
/// - `severity`: `MAX` on total severity order
/// - `status`: `MAX` on injective `finding_status_rank`
/// - `oracle_receipt`: bounded join-semilattice (`None < Some`, `Some` ordered by
///   `(positive_passes, issued_at_unix, jcs_blake3)`)
/// - `duplicate_risk`: bounded join-semilattice (`None < Some`, `Some` ordered by `jcs_blake3`)
/// - descriptive tuple (`target_url`, `rule_id`, `matcher_name`, `title`, `cwe_id`, `cve_id`,
///   `cvss_vector`, `cvss_score`, `redacted_evidence`) + `updated_at`: atomic LWW register keyed
///   by `(updated_at, jcs_blake3(descriptive_tuple))`.
fn merge_finding_records(
    ex: &Finding,
    ex_ts: i64,
    incoming: &Finding,
    incoming_ts: i64,
) -> Result<(Finding, i64, bool), StoreError> {
    let mut ex_clean = ex.clone();
    ex_clean.cvss_score = sanitize_finding_cvss(ex_clean.cvss_score);
    let mut in_clean = incoming.clone();
    in_clean.cvss_score = sanitize_finding_cvss(in_clean.cvss_score);

    let mut merged = ex_clean.clone();
    merged.first_seen_unix = ex_clean.first_seen_unix.min(in_clean.first_seen_unix);
    merged.last_seen_unix = ex_clean.last_seen_unix.max(in_clean.last_seen_unix);
    merged.severity = ex_clean.severity.max(in_clean.severity);
    if finding_status_rank(in_clean.status) > finding_status_rank(ex_clean.status) {
        merged.status = in_clean.status;
    }

    merged.oracle_receipt = match (&ex_clean.oracle_receipt, &in_clean.oracle_receipt) {
        (None, None) => None,
        (Some(a), None) => Some(a.clone()),
        (None, Some(b)) => Some(b.clone()),
        (Some(a), Some(b)) => {
            let ka = (a.positive_passes(), a.issued_at_unix(), jcs_blake3(a)?);
            let kb = (b.positive_passes(), b.issued_at_unix(), jcs_blake3(b)?);
            if kb > ka {
                Some(b.clone())
            } else {
                Some(a.clone())
            }
        }
    };

    merged.duplicate_risk = match (&ex_clean.duplicate_risk, &in_clean.duplicate_risk) {
        (None, None) => None,
        (Some(a), None) => Some(a.clone()),
        (None, Some(b)) => Some(b.clone()),
        (Some(a), Some(b)) => {
            if jcs_blake3(b)? > jcs_blake3(a)? {
                Some(b.clone())
            } else {
                Some(a.clone())
            }
        }
    };

    let ex_desc_h = finding_descriptive_hash(&ex_clean)?;
    let in_desc_h = finding_descriptive_hash(&in_clean)?;
    if lww_wins(ex_ts, &ex_desc_h, incoming_ts, &in_desc_h) {
        merged.target_url = in_clean.target_url;
        merged.rule_id = in_clean.rule_id;
        merged.matcher_name = in_clean.matcher_name;
        merged.title = in_clean.title;
        merged.cwe_id = in_clean.cwe_id;
        merged.cve_id = in_clean.cve_id;
        merged.cvss_vector = in_clean.cvss_vector;
        merged.cvss_score = in_clean.cvss_score;
        merged.redacted_evidence = in_clean.redacted_evidence;
    }

    let merged_ts = ex_ts.max(incoming_ts);
    let mutated = merged != ex_clean || merged_ts != ex_ts;
    Ok((merged, merged_ts, mutated))
}

fn tx_update_finding_row(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    merged: &Finding,
    updated_at: i64,
) -> Result<(), StoreError> {
    let evidence_json =
        serde_json::to_string(merged).map_err(|e| StoreError::Serialization(e.to_string()))?;
    let seq = seq_gen.next();
    let mut stmt = tx
        .prepare_cached(
            "UPDATE findings \
             SET target_url = ?1, rule_id = ?2, matcher_name = ?3, title = ?4, \
                 severity = ?5, status = ?6, cwe_id = ?7, cve_id = ?8, \
                 cvss_vector = ?9, cvss_score = ?10, evidence_json = ?11, \
                 first_seen_unix = ?12, last_seen_unix = ?13, updated_at = ?14, sync_seq = ?15 \
             WHERE finding_key = ?16",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        merged.target_url,
        merged.rule_id,
        merged.matcher_name,
        merged.title,
        merged.severity.as_str(),
        finding_status_to_str(merged.status),
        merged.cwe_id,
        merged.cve_id,
        merged.cvss_vector,
        sanitize_finding_cvss(merged.cvss_score).map(f64::from),
        evidence_json,
        merged.first_seen_unix,
        merged.last_seen_unix,
        updated_at,
        seq,
        merged.finding_key,
    ])
    .map_err(map_sql_err)?;
    Ok(())
}

fn tx_insert_finding_dedupe(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    finding: &Finding,
    updated_at: i64,
) -> Result<bool, StoreError> {
    let existing: Option<(String, i64)> = {
        let mut stmt = tx
            .prepare_cached("SELECT evidence_json, updated_at FROM findings WHERE finding_key = ?1")
            .map_err(map_sql_err)?;
        stmt.query_row(params![finding.finding_key], |r| Ok((r.get(0)?, r.get(1)?)))
            .optional()
            .map_err(map_sql_err)?
    };

    match existing {
        None => {
            let mut clean = finding.clone();
            clean.cvss_score = sanitize_finding_cvss(clean.cvss_score);
            let evidence_json = serde_json::to_string(&clean)
                .map_err(|e| StoreError::Serialization(e.to_string()))?;
            let seq = seq_gen.next();
            let mut stmt = tx
                .prepare_cached(
                    "INSERT INTO findings (
                        finding_key, program_id, platform, target_url, rule_id, matcher_name,
                        title, severity, status, cwe_id, cve_id, cvss_vector, cvss_score,
                        evidence_json, first_seen_unix, last_seen_unix, updated_at, sync_seq
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)",
                )
                .map_err(map_sql_err)?;
            stmt.execute(params![
                clean.finding_key,
                clean.program_id,
                clean.platform.slug(),
                clean.target_url,
                clean.rule_id,
                clean.matcher_name,
                clean.title,
                clean.severity.as_str(),
                finding_status_to_str(clean.status),
                clean.cwe_id,
                clean.cve_id,
                clean.cvss_vector,
                clean.cvss_score.map(f64::from),
                evidence_json,
                clean.first_seen_unix,
                clean.last_seen_unix,
                updated_at,
                seq,
            ])
            .map_err(map_sql_err)?;
            Ok(true)
        }
        Some((existing_json, ex_ts)) => {
            let ex: Finding = serde_json::from_str(&existing_json)
                .map_err(|e| StoreError::Serialization(e.to_string()))?;
            let (merged, merged_ts, mutated) =
                merge_finding_records(&ex, ex_ts, finding, updated_at)?;
            if mutated {
                tx_update_finding_row(tx, seq_gen, &merged, merged_ts)?;
            }
            Ok(false)
        }
    }
}

fn tx_upsert_hypothesis(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    hypothesis: &Hypothesis,
) -> Result<(), StoreError> {
    let hyp_json =
        serde_json::to_string(hypothesis).map_err(|e| StoreError::Serialization(e.to_string()))?;
    let seq = seq_gen.next();
    {
        let mut stmt = tx
            .prepare_cached(
                "INSERT INTO hypotheses (
                    hypothesis_id, program_id, target, vuln_class, state, log_odds,
                    probe_budget_remaining, stagnant_probe_streak, hypothesis_json,
                    created_at_unix, updated_at_unix, sync_seq
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
                 ON CONFLICT(hypothesis_id) DO UPDATE SET
                    state = excluded.state,
                    log_odds = excluded.log_odds,
                    probe_budget_remaining = excluded.probe_budget_remaining,
                    stagnant_probe_streak = excluded.stagnant_probe_streak,
                    hypothesis_json = excluded.hypothesis_json,
                    updated_at_unix = excluded.updated_at_unix,
                    sync_seq = excluded.sync_seq",
            )
            .map_err(map_sql_err)?;
        stmt.execute(params![
            hypothesis.id,
            hypothesis.program_id,
            hypothesis.target,
            hypothesis.vuln_class,
            hypothesis.state.as_str(),
            sanitize_f64(hypothesis.log_odds, 0.0),
            i64::from(hypothesis.probe_budget_remaining),
            i64::from(hypothesis.stagnant_probe_streak),
            hyp_json,
            hypothesis.created_at_unix,
            hypothesis.updated_at_unix,
            seq,
        ])
        .map_err(map_sql_err)?;
    }

    for parent_id in &hypothesis.parent_hypothesis_ids {
        let edge = HypothesisEdge {
            parent_hypothesis_id: parent_id.clone(),
            child_hypothesis_id: hypothesis.id.clone(),
            relation: "chains_to".to_owned(),
            created_at: hypothesis.updated_at_unix,
            updated_at: hypothesis.updated_at_unix,
        };
        tx_upsert_hypothesis_edge(tx, seq_gen, &edge)?;
    }
    Ok(())
}

fn tx_upsert_hypothesis_edge(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    edge: &HypothesisEdge,
) -> Result<(), StoreError> {
    let _ = crdt_merge_hypothesis_edge(tx, seq_gen, edge)?;
    Ok(())
}

fn tx_swap_chaos_state(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    state: &ChaosProgramState,
) -> Result<(), StoreError> {
    let seq = seq_gen.next();
    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO chaos_program_state (
                program_id, chaos_name, chaos_url, etag, last_modified,
                last_updated, last_count, seen_hashes_zblob, updated_at, sync_seq
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT(program_id) DO UPDATE SET
                chaos_name = excluded.chaos_name,
                chaos_url = excluded.chaos_url,
                etag = excluded.etag,
                last_modified = excluded.last_modified,
                last_updated = excluded.last_updated,
                last_count = excluded.last_count,
                seen_hashes_zblob = excluded.seen_hashes_zblob,
                updated_at = excluded.updated_at,
                sync_seq = excluded.sync_seq",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        state.program_id,
        state.chaos_name,
        state.chaos_url,
        state.etag,
        state.last_modified,
        state.last_updated,
        i64::try_from(state.last_count).unwrap_or(i64::MAX),
        state.seen_hashes_zblob,
        state.updated_at,
        seq,
    ])
    .map_err(map_sql_err)?;
    Ok(())
}

fn tx_upsert_asset(
    tx: &Connection,
    seq_gen: &mut SyncSeqGen,
    asset: &AssetRecord,
) -> Result<(), StoreError> {
    let seq = seq_gen.next();
    let mut asset_id = if asset.asset_id.is_empty() {
        AssetRecord::deterministic_id(&asset.program_id, &asset.canonical_value)
    } else {
        asset.asset_id.clone()
    };

    // Guard against primary-key collision where `asset_id` already belongs to a different
    // `(program_id, canonical_value)` pair.
    let pk_owner: Option<(String, String)> = {
        let mut stmt = tx
            .prepare_cached("SELECT program_id, canonical_value FROM assets WHERE asset_id = ?1")
            .map_err(map_sql_err)?;
        stmt.query_row(params![asset_id], |r| Ok((r.get(0)?, r.get(1)?)))
            .optional()
            .map_err(map_sql_err)?
    };
    if let Some((owner_pid, owner_val)) = pk_owner {
        if owner_pid != asset.program_id || owner_val != asset.canonical_value {
            asset_id = AssetRecord::deterministic_id(&asset.program_id, &asset.canonical_value);
        }
    }

    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO assets (
                asset_id, program_id, canonical_value, asset_kind, scope_distance,
                hop_depth, active, first_seen_at, last_seen_at, metadata_json, updated_at, sync_seq
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
             ON CONFLICT(program_id, canonical_value) DO UPDATE SET
                asset_kind = excluded.asset_kind,
                scope_distance = MIN(assets.scope_distance, excluded.scope_distance),
                hop_depth = MIN(assets.hop_depth, excluded.hop_depth),
                active = excluded.active,
                first_seen_at = MIN(assets.first_seen_at, excluded.first_seen_at),
                last_seen_at = MAX(assets.last_seen_at, excluded.last_seen_at),
                metadata_json = excluded.metadata_json,
                updated_at = MAX(assets.updated_at, excluded.updated_at),
                sync_seq = excluded.sync_seq",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        asset_id,
        asset.program_id,
        asset.canonical_value,
        asset.asset_kind,
        i64::from(asset.scope_distance),
        i64::from(asset.hop_depth),
        i64::from(asset.active),
        asset.first_seen_at,
        asset.last_seen_at,
        asset.metadata_json,
        asset.updated_at,
        seq,
    ])
    .map_err(map_sql_err)?;
    Ok(())
}

fn tx_upsert_asset_snapshot(
    tx: &Connection,
    seq_gen: &mut SyncSeqGen,
    snap: &AssetSnapshot,
) -> Result<(), StoreError> {
    let seq = seq_gen.next();
    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO asset_snapshots (
                snapshot_id, program_id, asset_id, stage, content_blake3,
                snapshot_json, observed_at, updated_at, sync_seq
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(snapshot_id) DO UPDATE SET
                content_blake3 = excluded.content_blake3,
                snapshot_json = excluded.snapshot_json,
                observed_at = excluded.observed_at,
                updated_at = excluded.updated_at,
                sync_seq = excluded.sync_seq",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        snap.snapshot_id,
        snap.program_id,
        snap.asset_id,
        stage_to_str(snap.stage),
        snap.content_blake3,
        snap.snapshot_json,
        snap.observed_at,
        snap.updated_at,
        seq,
    ])
    .map_err(map_sql_err)?;
    Ok(())
}

fn tx_upsert_artifact_snapshot(
    tx: &Connection,
    seq_gen: &mut SyncSeqGen,
    snap: &ArtifactSnapshot,
) -> Result<(), StoreError> {
    let seq = seq_gen.next();
    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO artifact_snapshots (
                snapshot_id, program_id, origin, artifact_kind, content_blake3,
                previous_blake3, diff_summary_json, captured_at, updated_at, sync_seq
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT(snapshot_id) DO UPDATE SET
                content_blake3 = excluded.content_blake3,
                previous_blake3 = excluded.previous_blake3,
                diff_summary_json = excluded.diff_summary_json,
                captured_at = excluded.captured_at,
                updated_at = excluded.updated_at,
                sync_seq = excluded.sync_seq",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        snap.snapshot_id,
        snap.program_id,
        snap.origin,
        snap.artifact_kind,
        snap.content_blake3,
        snap.previous_blake3,
        snap.diff_summary_json,
        snap.captured_at,
        snap.updated_at,
        seq,
    ])
    .map_err(map_sql_err)?;
    Ok(())
}

fn tx_upsert_stage_watermark(
    tx: &Connection,
    seq_gen: &mut SyncSeqGen,
    wm: &StageWatermark,
) -> Result<(), StoreError> {
    let seq = seq_gen.next();
    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO stage_watermarks (
                program_id, asset_id, stage, content_blake3,
                last_completed_at, metadata_json, updated_at, sync_seq
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(program_id, asset_id, stage) DO UPDATE SET
                content_blake3 = excluded.content_blake3,
                last_completed_at = excluded.last_completed_at,
                metadata_json = excluded.metadata_json,
                updated_at = excluded.updated_at,
                sync_seq = excluded.sync_seq",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        wm.program_id,
        wm.asset_id,
        stage_to_str(wm.stage),
        wm.content_blake3,
        wm.last_completed_at,
        wm.metadata_json,
        wm.updated_at,
        seq,
    ])
    .map_err(map_sql_err)?;
    Ok(())
}

fn tx_upsert_graph_node(
    tx: &Connection,
    seq_gen: &mut SyncSeqGen,
    node: &GraphNode,
    updated_at: i64,
) -> Result<(), StoreError> {
    let seq = seq_gen.next();
    let existing_id: Option<String> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT node_id FROM graph_nodes \
                 WHERE (program_id = ?1 AND kind = ?2 AND canonical_key = ?3) \
                 LIMIT 1",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(
            params![node.program_id, node.kind, node.canonical_key],
            |r| r.get(0),
        )
        .optional()
        .map_err(map_sql_err)?
    };

    if let Some(eid) = existing_id {
        let mut stmt = tx
            .prepare_cached(
                "UPDATE graph_nodes \
                 SET scope_distance = MIN(scope_distance, ?1), \
                     hop_depth = MIN(hop_depth, ?2), \
                     metadata_json = ?3, \
                     updated_at = ?4, \
                     sync_seq = ?5 \
                 WHERE node_id = ?6",
            )
            .map_err(map_sql_err)?;
        stmt.execute(params![
            i64::from(node.scope_distance),
            i64::from(node.hop_depth),
            node.metadata_json,
            updated_at,
            seq,
            eid,
        ])
        .map_err(map_sql_err)?;
    } else {
        // Avoid PK collision if `node.node_id` is already held by another natural key.
        let id_taken: Option<i64> = {
            let mut stmt = tx
                .prepare_cached("SELECT 1 FROM graph_nodes WHERE node_id = ?1")
                .map_err(map_sql_err)?;
            stmt.query_row(params![node.node_id], |r| r.get(0))
                .optional()
                .map_err(map_sql_err)?
        };
        let insert_id = if id_taken.is_some() {
            lodestone_core::deterministic_graph_node_id(
                &node.program_id,
                &node.kind,
                &node.canonical_key,
            )
        } else {
            node.node_id.clone()
        };
        let mut stmt = tx
            .prepare_cached(
                "INSERT INTO graph_nodes (
                    node_id, program_id, kind, canonical_key, scope_distance,
                    hop_depth, metadata_json, updated_at, sync_seq
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            )
            .map_err(map_sql_err)?;
        stmt.execute(params![
            insert_id,
            node.program_id,
            node.kind,
            node.canonical_key,
            i64::from(node.scope_distance),
            i64::from(node.hop_depth),
            node.metadata_json,
            updated_at,
            seq,
        ])
        .map_err(map_sql_err)?;
    }
    Ok(())
}

fn tx_upsert_graph_edge(
    tx: &Connection,
    seq_gen: &mut SyncSeqGen,
    edge: &GraphEdge,
    updated_at: i64,
) -> Result<(), StoreError> {
    let seq = seq_gen.next();
    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO graph_edges (
                src_node_id, dst_node_id, relation, weight_millis, updated_at, sync_seq
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(src_node_id, dst_node_id, relation) DO UPDATE SET
                weight_millis = excluded.weight_millis,
                updated_at = excluded.updated_at,
                sync_seq = excluded.sync_seq",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        edge.src_node_id,
        edge.dst_node_id,
        edge.relation,
        i64::from(edge.weight_millis),
        updated_at,
        seq,
    ])
    .map_err(map_sql_err)?;
    Ok(())
}

fn tx_upsert_stack_cwe_prior(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    prior: &StackCwePrior,
) -> Result<(), StoreError> {
    let seq = seq_gen.next();
    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO stack_cwe_priors (
                stack_fingerprint, cwe_id, alpha, beta, sample_count,
                prior_prob, metadata_json, updated_at, sync_seq
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(stack_fingerprint, cwe_id) DO UPDATE SET
                alpha = excluded.alpha,
                beta = excluded.beta,
                sample_count = excluded.sample_count,
                prior_prob = excluded.prior_prob,
                metadata_json = excluded.metadata_json,
                updated_at = excluded.updated_at,
                sync_seq = excluded.sync_seq",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        prior.stack_fingerprint,
        prior.cwe_id,
        sanitize_f64(prior.alpha, 1.0),
        sanitize_f64(prior.beta, 1.0),
        i64::try_from(prior.sample_count).unwrap_or(i64::MAX),
        sanitize_f64(prior.prior_prob, 0.5),
        prior.metadata_json,
        prior.updated_at,
        seq,
    ])
    .map_err(map_sql_err)?;
    Ok(())
}

fn tx_upsert_latent_prototype(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    proto: &LatentPrototype,
) -> Result<(), StoreError> {
    let seq = seq_gen.next();
    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO latent_prototypes (
                prototype_id, vuln_class, stack_tag, centroid_blob,
                radius, support_count, updated_at, sync_seq
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(prototype_id) DO UPDATE SET
                vuln_class = excluded.vuln_class,
                stack_tag = excluded.stack_tag,
                centroid_blob = excluded.centroid_blob,
                radius = excluded.radius,
                support_count = excluded.support_count,
                updated_at = excluded.updated_at,
                sync_seq = excluded.sync_seq",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        proto.prototype_id,
        proto.vuln_class,
        proto.stack_tag,
        proto.centroid_blob,
        sanitize_f64(proto.radius, 1.0),
        i64::try_from(proto.support_count).unwrap_or(i64::MAX),
        proto.updated_at,
        seq,
    ])
    .map_err(map_sql_err)?;
    Ok(())
}

fn tx_upsert_calibration_sample(
    tx: &Connection,
    seq_gen: &mut SyncSeqGen,
    sample: &CalibrationSample,
) -> Result<(), StoreError> {
    let seq = seq_gen.next();
    let obs_int: Option<i64> = sample.observed_outcome.map(i64::from);
    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO calibration_telemetry (
                sample_id, decision_id, tier_used, task, predicted_prob, baseline_prob,
                observed_outcome, ttfvb_secs, pod_secs_saved, recorded_at, updated_at, sync_seq
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
             ON CONFLICT(sample_id) DO UPDATE SET
                observed_outcome = COALESCE(excluded.observed_outcome, calibration_telemetry.observed_outcome),
                ttfvb_secs = COALESCE(excluded.ttfvb_secs, calibration_telemetry.ttfvb_secs),
                pod_secs_saved = excluded.pod_secs_saved,
                updated_at = excluded.updated_at,
                sync_seq = excluded.sync_seq",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        sample.sample_id,
        sample.decision_id,
        i64::from(sample.tier_used),
        sample.task,
        sanitize_f64(sample.predicted_prob, 0.5),
        sanitize_f64(sample.baseline_prob, 0.5),
        obs_int,
        sample.ttfvb_secs.map(|v| sanitize_f64(v, 0.0)),
        sanitize_f64(sample.pod_secs_saved, 0.0),
        sample.recorded_at,
        sample.updated_at,
        seq,
    ])
    .map_err(map_sql_err)?;
    Ok(())
}

fn tx_apply_local_bandit_delta(
    tx: &Connection,
    seq_gen: &mut SyncSeqGen,
    source_shard: &str,
    delta: &BanditShardDelta,
) -> Result<(), StoreError> {
    let existing: Option<BanditShardTuple> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT bandit_key, source_shard, alpha, beta, pulls, reward_sum, \
                        lints_a_json, lints_b_json, updated_at \
                 FROM bandit_shard_stats WHERE bandit_key = ?1 AND source_shard = ?2",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(
            params![delta.bandit_key, source_shard],
            read_bandit_shard_tuple,
        )
        .optional()
        .map_err(map_sql_err)?
    };

    let mut contrib = match existing {
        Some(t) => tuple_to_bandit_shard_contrib(t)?,
        None => BanditShardContribution {
            bandit_key: delta.bandit_key.clone(),
            source_shard: source_shard.to_owned(),
            alpha: 0.0,
            beta: 0.0,
            pulls: 0,
            reward_sum: 0.0,
            lints_a: Vec::new(),
            lints_b: Vec::new(),
            updated_at: delta.updated_at,
        },
    };

    contrib.alpha = saturating_add_f64(
        sanitize_nonneg_f64(contrib.alpha),
        sanitize_nonneg_f64(delta.alpha_delta),
    );
    contrib.beta = saturating_add_f64(
        sanitize_nonneg_f64(contrib.beta),
        sanitize_nonneg_f64(delta.beta_delta),
    );
    contrib.pulls = contrib.pulls.saturating_add(delta.pulls_delta);
    contrib.reward_sum = saturating_add_f64(contrib.reward_sum, delta.reward_delta);
    add_vec_f64(&mut contrib.lints_a, &delta.lints_a_delta);
    add_vec_f64(&mut contrib.lints_b, &delta.lints_b_delta);
    contrib.updated_at = contrib.updated_at.max(delta.updated_at);

    let seq = seq_gen.next();
    let a_json = serde_json::to_string(&contrib.lints_a)
        .map_err(|e| StoreError::Serialization(e.to_string()))?;
    let b_json = serde_json::to_string(&contrib.lints_b)
        .map_err(|e| StoreError::Serialization(e.to_string()))?;

    {
        let mut stmt = tx
            .prepare_cached(
                "INSERT INTO bandit_shard_stats (
                    bandit_key, source_shard, alpha, beta, pulls, reward_sum,
                    lints_a_json, lints_b_json, updated_at, sync_seq
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
                 ON CONFLICT(bandit_key, source_shard) DO UPDATE SET
                    alpha = excluded.alpha,
                    beta = excluded.beta,
                    pulls = excluded.pulls,
                    reward_sum = excluded.reward_sum,
                    lints_a_json = excluded.lints_a_json,
                    lints_b_json = excluded.lints_b_json,
                    updated_at = excluded.updated_at,
                    sync_seq = excluded.sync_seq",
            )
            .map_err(map_sql_err)?;
        stmt.execute(params![
            contrib.bandit_key,
            contrib.source_shard,
            contrib.alpha,
            contrib.beta,
            i64::try_from(contrib.pulls).unwrap_or(i64::MAX),
            contrib.reward_sum,
            a_json,
            b_json,
            contrib.updated_at,
            seq,
        ])
        .map_err(map_sql_err)?;
    }

    tx_recompute_bandit_state(tx, &contrib.bandit_key, seq)
}

fn tx_recompute_bandit_state(
    tx: &Connection,
    bandit_key: &str,
    seq: i64,
) -> Result<(), StoreError> {
    let rows: Vec<BanditShardTuple> = query_all(
        tx,
        "SELECT bandit_key, source_shard, alpha, beta, pulls, reward_sum, \
                lints_a_json, lints_b_json, updated_at \
         FROM bandit_shard_stats WHERE bandit_key = ?1 \
         ORDER BY source_shard ASC",
        params![bandit_key],
        read_bandit_shard_tuple,
    )?;

    let mut total_alpha = 0.0_f64;
    let mut total_beta = 0.0_f64;
    let mut total_pulls = 0_u64;
    let mut total_reward = 0.0_f64;
    let mut total_a: Vec<f64> = Vec::new();
    let mut total_b: Vec<f64> = Vec::new();
    let mut max_updated = 0_i64;

    for raw in rows {
        let c = tuple_to_bandit_shard_contrib(raw)?;
        total_alpha = saturating_add_f64(total_alpha, sanitize_nonneg_f64(c.alpha));
        total_beta = saturating_add_f64(total_beta, sanitize_nonneg_f64(c.beta));
        total_pulls = total_pulls.saturating_add(c.pulls);
        total_reward = saturating_add_f64(total_reward, c.reward_sum);
        add_vec_f64(&mut total_a, &c.lints_a);
        add_vec_f64(&mut total_b, &c.lints_b);
        max_updated = max_updated.max(c.updated_at);
    }

    let a_json =
        serde_json::to_string(&total_a).map_err(|e| StoreError::Serialization(e.to_string()))?;
    let b_json =
        serde_json::to_string(&total_b).map_err(|e| StoreError::Serialization(e.to_string()))?;

    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO bandit_state (
                bandit_key, alpha, beta, pulls, reward_sum,
                lints_a_json, lints_b_json, updated_at, sync_seq
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(bandit_key) DO UPDATE SET
                alpha = excluded.alpha,
                beta = excluded.beta,
                pulls = excluded.pulls,
                reward_sum = excluded.reward_sum,
                lints_a_json = excluded.lints_a_json,
                lints_b_json = excluded.lints_b_json,
                updated_at = excluded.updated_at,
                sync_seq = excluded.sync_seq",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        bandit_key,
        total_alpha,
        total_beta,
        i64::try_from(total_pulls).unwrap_or(i64::MAX),
        total_reward,
        a_json,
        b_json,
        max_updated,
        seq,
    ])
    .map_err(map_sql_err)?;
    Ok(())
}

fn tx_upsert_jepa_checkpoint(
    tx: &Connection,
    seq_gen: &mut SyncSeqGen,
    cp: &JepaCheckpointRecord,
) -> Result<(), StoreError> {
    let seq = seq_gen.next();
    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO jepa_checkpoints (
                checkpoint_id, model_version, step_count, loss_ema, crc32,
                weights_zblob, metrics_json, created_at, updated_at, sync_seq
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT(checkpoint_id) DO UPDATE SET
                model_version = excluded.model_version,
                step_count = excluded.step_count,
                loss_ema = excluded.loss_ema,
                crc32 = excluded.crc32,
                weights_zblob = excluded.weights_zblob,
                metrics_json = excluded.metrics_json,
                updated_at = excluded.updated_at,
                sync_seq = excluded.sync_seq",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        cp.checkpoint_id,
        cp.model_version,
        i64::try_from(cp.step_count).unwrap_or(i64::MAX),
        sanitize_f64(cp.loss_ema, 0.0),
        i64::from(cp.crc32),
        cp.weights_zblob,
        cp.metrics_json,
        cp.created_at,
        cp.updated_at,
        seq,
    ])
    .map_err(map_sql_err)?;
    Ok(())
}

fn tx_insert_audit_log(tx: &Connection, entry: &AuditLogEntry) -> Result<(), StoreError> {
    let mut stmt = tx
        .prepare_cached(
            "INSERT OR IGNORE INTO audit_log (
                audit_id, event_type, program_id, actor, summary, detail_json, recorded_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        entry.audit_id,
        entry.event_type,
        entry.program_id,
        entry.actor,
        entry.summary,
        entry.detail_json,
        entry.recorded_at,
    ])
    .map_err(map_sql_err)?;
    Ok(())
}

fn tx_record_export_cursor(
    tx: &Transaction<'_>,
    peer_id: &str,
    exported_seq: i64,
    merkle_blake3: &str,
) -> Result<(), StoreError> {
    let now = now_unix_secs();
    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO sync_cursors (
                peer_id, last_exported_seq, last_imported_seq,
                last_exported_merkle_blake3, last_imported_merkle_blake3, updated_at
             ) VALUES (?1, ?2, 0, ?3, NULL, ?4)
             ON CONFLICT(peer_id) DO UPDATE SET
                last_exported_merkle_blake3 = CASE
                    WHEN excluded.last_exported_seq >= sync_cursors.last_exported_seq
                    THEN excluded.last_exported_merkle_blake3
                    ELSE sync_cursors.last_exported_merkle_blake3
                END,
                last_exported_seq = MAX(sync_cursors.last_exported_seq, excluded.last_exported_seq),
                updated_at = MAX(sync_cursors.updated_at, excluded.updated_at)",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![peer_id, exported_seq, merkle_blake3, now])
        .map_err(map_sql_err)?;
    Ok(())
}

// =============================================================================
// CRDT Delta Export Query & Single-Transaction CRDT Merge Import
// =============================================================================

fn read_all_sync_records_since(
    conn: &Connection,
    cursor_from: i64,
) -> Result<(i64, Vec<SyncDeltaRecord>), StoreError> {
    // Wrap all 15 table reads in a single WAL MVCC read snapshot transaction so concurrent writes
    // cannot slip between earlier and later table scans and be skipped by an advancing cursor.
    conn.execute_batch("BEGIN DEFERRED;").map_err(map_sql_err)?;
    let res = read_all_sync_records_since_in_snapshot(conn, cursor_from);
    match res {
        Ok(val) => {
            conn.execute_batch("COMMIT;").map_err(map_sql_err)?;
            Ok(val)
        }
        Err(err) => {
            let _ = conn.execute_batch("ROLLBACK;");
            Err(err)
        }
    }
}

fn read_all_sync_records_since_in_snapshot(
    conn: &Connection,
    cursor_from: i64,
) -> Result<(i64, Vec<SyncDeltaRecord>), StoreError> {
    let mut stamped: Vec<(i64, &'static str, String, SyncDeltaRecord)> = Vec::new();
    let mut max_seq = cursor_from;

    // 1. programs
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT program_id, platform, name, url, active, offers_bounty, managed, \
                        policy_json, payout_table_json, includes_json, excludes_json, \
                        scope_blake3, policy_blake3, fetched_at_unix, updated_at, sync_seq \
                 FROM programs WHERE sync_seq > ?1 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((
                    read_program_tuple(row)?,
                    row.get::<_, i64>(14)?,
                    row.get::<_, i64>(15)?,
                ))
            })
            .map_err(map_sql_err)?,
        )?;
        for (tup, updated_at, seq) in rows {
            max_seq = max_seq.max(seq);
            let program = tuple_to_program_record(tup)?;
            let key = program.program_id.clone();
            stamped.push((
                seq,
                "01_program",
                key,
                SyncDeltaRecord::Program {
                    program,
                    updated_at,
                },
            ));
        }
    }

    // 2. assets
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT asset_id, program_id, canonical_value, asset_kind, scope_distance, \
                        hop_depth, active, first_seen_at, last_seen_at, metadata_json, updated_at, sync_seq \
                 FROM assets WHERE sync_seq > ?1 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((read_asset_row(row)?, row.get::<_, i64>(11)?))
            })
            .map_err(map_sql_err)?,
        )?;
        for (asset, seq) in rows {
            max_seq = max_seq.max(seq);
            let key = format!("{}:{}", asset.program_id, asset.canonical_value);
            stamped.push((seq, "02_asset", key, SyncDeltaRecord::Asset(asset)));
        }
    }

    // 3. asset_snapshots
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT snapshot_id, program_id, asset_id, stage, content_blake3, \
                        snapshot_json, observed_at, updated_at, sync_seq \
                 FROM asset_snapshots WHERE sync_seq > ?1 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                    row.get::<_, String>(5)?,
                    row.get::<_, i64>(6)?,
                    row.get::<_, i64>(7)?,
                    row.get::<_, i64>(8)?,
                ))
            })
            .map_err(map_sql_err)?,
        )?;
        for (
            snapshot_id,
            program_id,
            asset_id,
            stage_s,
            content_blake3,
            snapshot_json,
            observed_at,
            updated_at,
            seq,
        ) in rows
        {
            max_seq = max_seq.max(seq);
            let key = snapshot_id.clone();
            stamped.push((
                seq,
                "03_asset_snapshot",
                key,
                SyncDeltaRecord::AssetSnapshot(AssetSnapshot {
                    snapshot_id,
                    program_id,
                    asset_id,
                    stage: parse_stage(&stage_s)?,
                    content_blake3,
                    snapshot_json,
                    observed_at,
                    updated_at,
                }),
            ));
        }
    }

    // 4. artifact_snapshots
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT snapshot_id, program_id, origin, artifact_kind, content_blake3, \
                        previous_blake3, diff_summary_json, captured_at, updated_at, sync_seq \
                 FROM artifact_snapshots WHERE sync_seq > ?1 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((
                    ArtifactSnapshot {
                        snapshot_id: row.get(0)?,
                        program_id: row.get(1)?,
                        origin: row.get(2)?,
                        artifact_kind: row.get(3)?,
                        content_blake3: row.get(4)?,
                        previous_blake3: row.get(5)?,
                        diff_summary_json: row.get(6)?,
                        captured_at: row.get(7)?,
                        updated_at: row.get(8)?,
                    },
                    row.get::<_, i64>(9)?,
                ))
            })
            .map_err(map_sql_err)?,
        )?;
        for (snap, seq) in rows {
            max_seq = max_seq.max(seq);
            let key = snap.snapshot_id.clone();
            stamped.push((
                seq,
                "04_artifact_snapshot",
                key,
                SyncDeltaRecord::ArtifactSnapshot(snap),
            ));
        }
    }

    // 5. stage_watermarks
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT program_id, asset_id, stage, content_blake3, last_completed_at, \
                        metadata_json, updated_at, sync_seq \
                 FROM stage_watermarks WHERE sync_seq > ?1 \
                 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, String>(5)?,
                    row.get::<_, i64>(6)?,
                    row.get::<_, i64>(7)?,
                ))
            })
            .map_err(map_sql_err)?,
        )?;
        for (
            program_id,
            asset_id,
            stage_s,
            content_blake3,
            last_completed_at,
            metadata_json,
            updated_at,
            seq,
        ) in rows
        {
            max_seq = max_seq.max(seq);
            let key = format!("{program_id}:{asset_id}:{stage_s}");
            stamped.push((
                seq,
                "05_stage_watermark",
                key,
                SyncDeltaRecord::StageWatermark(StageWatermark {
                    program_id,
                    asset_id,
                    stage: parse_stage(&stage_s)?,
                    content_blake3,
                    last_completed_at,
                    metadata_json,
                    updated_at,
                }),
            ));
        }
    }

    // 6. graph_nodes
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT node_id, program_id, kind, canonical_key, scope_distance, \
                        hop_depth, metadata_json, updated_at, sync_seq \
                 FROM graph_nodes WHERE sync_seq > ?1 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((
                    read_graph_node_row(row)?,
                    row.get::<_, i64>(7)?,
                    row.get::<_, i64>(8)?,
                ))
            })
            .map_err(map_sql_err)?,
        )?;
        for (node, updated_at, seq) in rows {
            max_seq = max_seq.max(seq);
            let key = node.node_id.clone();
            stamped.push((
                seq,
                "06_graph_node",
                key,
                SyncDeltaRecord::GraphNode { node, updated_at },
            ));
        }
    }

    // 7. graph_edges
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT src_node_id, dst_node_id, relation, weight_millis, updated_at, sync_seq \
                 FROM graph_edges WHERE sync_seq > ?1 \
                 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((
                    read_graph_edge_row(row)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, i64>(5)?,
                ))
            })
            .map_err(map_sql_err)?,
        )?;
        for (edge, updated_at, seq) in rows {
            max_seq = max_seq.max(seq);
            let key = format!(
                "{}:{}:{}",
                edge.src_node_id, edge.dst_node_id, edge.relation
            );
            stamped.push((
                seq,
                "07_graph_edge",
                key,
                SyncDeltaRecord::GraphEdge { edge, updated_at },
            ));
        }
    }

    // 8. findings
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT finding_key, evidence_json, updated_at, sync_seq \
                 FROM findings WHERE sync_seq > ?1 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, i64>(3)?,
                ))
            })
            .map_err(map_sql_err)?,
        )?;
        for (key, json, updated_at, seq) in rows {
            max_seq = max_seq.max(seq);
            let finding: Finding = serde_json::from_str(&json)
                .map_err(|e| StoreError::Serialization(e.to_string()))?;
            stamped.push((
                seq,
                "08_finding",
                key,
                SyncDeltaRecord::Finding {
                    finding,
                    updated_at,
                },
            ));
        }
    }

    // 9. hypotheses
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT hypothesis_id, hypothesis_json, sync_seq \
                 FROM hypotheses WHERE sync_seq > ?1 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })
            .map_err(map_sql_err)?,
        )?;
        for (key, json, seq) in rows {
            max_seq = max_seq.max(seq);
            let hyp: Hypothesis = serde_json::from_str(&json)
                .map_err(|e| StoreError::Serialization(e.to_string()))?;
            stamped.push((seq, "09_hypothesis", key, SyncDeltaRecord::Hypothesis(hyp)));
        }
    }

    // 10. hypothesis_edges
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT parent_hypothesis_id, child_hypothesis_id, relation, created_at, updated_at, sync_seq \
                 FROM hypothesis_edges WHERE sync_seq > ?1 \
                 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((
                    HypothesisEdge {
                        parent_hypothesis_id: row.get(0)?,
                        child_hypothesis_id: row.get(1)?,
                        relation: row.get(2)?,
                        created_at: row.get(3)?,
                        updated_at: row.get(4)?,
                    },
                    row.get::<_, i64>(5)?,
                ))
            })
            .map_err(map_sql_err)?,
        )?;
        for (edge, seq) in rows {
            max_seq = max_seq.max(seq);
            let key = format!("{}:{}", edge.parent_hypothesis_id, edge.child_hypothesis_id);
            stamped.push((
                seq,
                "10_hypothesis_edge",
                key,
                SyncDeltaRecord::HypothesisEdge(edge),
            ));
        }
    }

    // 11. chaos_program_state
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT program_id, chaos_name, chaos_url, etag, last_modified, \
                        last_updated, last_count, seen_hashes_zblob, updated_at, sync_seq \
                 FROM chaos_program_state WHERE sync_seq > ?1 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((read_chaos_state_row(row)?, row.get::<_, i64>(9)?))
            })
            .map_err(map_sql_err)?,
        )?;
        for (state, seq) in rows {
            max_seq = max_seq.max(seq);
            let key = state.program_id.clone();
            stamped.push((
                seq,
                "11_chaos_state",
                key,
                SyncDeltaRecord::ChaosProgramState(state),
            ));
        }
    }

    // 12. stack_cwe_priors
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT stack_fingerprint, cwe_id, alpha, beta, sample_count, prior_prob, \
                        metadata_json, updated_at, sync_seq \
                 FROM stack_cwe_priors WHERE sync_seq > ?1 \
                 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((read_stack_cwe_prior_row(row)?, row.get::<_, i64>(8)?))
            })
            .map_err(map_sql_err)?,
        )?;
        for (prior, seq) in rows {
            max_seq = max_seq.max(seq);
            let key = format!("{}:{}", prior.stack_fingerprint, prior.cwe_id);
            stamped.push((
                seq,
                "12_stack_cwe_prior",
                key,
                SyncDeltaRecord::StackCwePrior(prior),
            ));
        }
    }

    // 13. latent_prototypes
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT prototype_id, vuln_class, stack_tag, centroid_blob, radius, \
                        support_count, updated_at, sync_seq \
                 FROM latent_prototypes WHERE sync_seq > ?1 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((read_latent_prototype_row(row)?, row.get::<_, i64>(7)?))
            })
            .map_err(map_sql_err)?,
        )?;
        for (proto, seq) in rows {
            max_seq = max_seq.max(seq);
            let key = proto.prototype_id.clone();
            stamped.push((
                seq,
                "13_latent_prototype",
                key,
                SyncDeltaRecord::LatentPrototype(proto),
            ));
        }
    }

    // 14. bandit_shard_stats (true ACI CRDT per-shard sufficient statistics)
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT bandit_key, source_shard, alpha, beta, pulls, reward_sum, \
                        lints_a_json, lints_b_json, updated_at, sync_seq \
                 FROM bandit_shard_stats WHERE sync_seq > ?1 \
                 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((read_bandit_shard_tuple(row)?, row.get::<_, i64>(9)?))
            })
            .map_err(map_sql_err)?,
        )?;
        for (tup, seq) in rows {
            max_seq = max_seq.max(seq);
            let contrib = tuple_to_bandit_shard_contrib(tup)?;
            let key = format!("{}:{}", contrib.bandit_key, contrib.source_shard);
            stamped.push((
                seq,
                "14_bandit_shard",
                key,
                SyncDeltaRecord::BanditShardStats(contrib),
            ));
        }
    }

    // 15. jepa_checkpoints
    {
        let mut stmt = conn
            .prepare_cached(
                "SELECT checkpoint_id, model_version, step_count, loss_ema, crc32, \
                        weights_zblob, metrics_json, created_at, updated_at, sync_seq \
                 FROM jepa_checkpoints WHERE sync_seq > ?1 ORDER BY sync_seq ASC",
            )
            .map_err(map_sql_err)?;
        let rows = collect_rows(
            stmt.query_map(params![cursor_from], |row| {
                Ok((read_jepa_checkpoint_row(row)?, row.get::<_, i64>(9)?))
            })
            .map_err(map_sql_err)?,
        )?;
        for (cp, seq) in rows {
            max_seq = max_seq.max(seq);
            let key = cp.checkpoint_id.clone();
            stamped.push((
                seq,
                "15_jepa_checkpoint",
                key,
                SyncDeltaRecord::JepaCheckpoint(cp),
            ));
        }
    }

    stamped.sort_by(|a, b| (a.0, a.1, &a.2).cmp(&(b.0, b.1, &b.2)));
    let records = stamped.into_iter().map(|(_, _, _, r)| r).collect();
    Ok((max_seq, records))
}

fn lww_wins(existing_ts: i64, existing_hash: &str, incoming_ts: i64, incoming_hash: &str) -> bool {
    if incoming_ts > existing_ts {
        true
    } else if incoming_ts < existing_ts {
        false
    } else {
        incoming_hash > existing_hash
    }
}

fn jcs_blake3<T: serde::Serialize>(val: &T) -> Result<String, StoreError> {
    let bytes = to_jcs_bytes(val).map_err(StoreError::Core)?;
    Ok(blake3_hex(&bytes))
}

fn tx_import_sync_bundle(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    local_shard_id: &str,
    peer_id: &str,
    cursor_to: i64,
    merkle_blake3: &str,
    records: &[SyncDeltaRecord],
) -> Result<DeltaImportReport, StoreError> {
    let mut report = DeltaImportReport {
        peer_id: peer_id.to_owned(),
        records_inspected: records.len() as u64,
        records_applied: 0,
        records_skipped: 0,
        bandit_keys_recomputed: 0,
        cursor_to,
        merkle_root_blake3: merkle_blake3.to_owned(),
    };

    let mut dirty_bandit_keys: BTreeSet<String> = BTreeSet::new();

    for rec in records {
        let applied = match rec {
            SyncDeltaRecord::Program {
                program,
                updated_at,
            } => crdt_merge_program(tx, seq_gen, program, *updated_at)?,
            SyncDeltaRecord::Asset(asset) => crdt_merge_asset(tx, seq_gen, asset)?,
            SyncDeltaRecord::AssetSnapshot(snap) => crdt_merge_asset_snapshot(tx, seq_gen, snap)?,
            SyncDeltaRecord::ArtifactSnapshot(snap) => {
                crdt_merge_artifact_snapshot(tx, seq_gen, snap)?
            }
            SyncDeltaRecord::StageWatermark(wm) => crdt_merge_stage_watermark(tx, seq_gen, wm)?,
            SyncDeltaRecord::GraphNode { node, updated_at } => {
                crdt_merge_graph_node(tx, seq_gen, node, *updated_at)?
            }
            SyncDeltaRecord::GraphEdge { edge, updated_at } => {
                crdt_merge_graph_edge(tx, seq_gen, edge, *updated_at)?
            }
            SyncDeltaRecord::Finding {
                finding,
                updated_at,
            } => crdt_merge_finding(tx, seq_gen, finding, *updated_at)?,
            SyncDeltaRecord::Hypothesis(hyp) => crdt_merge_hypothesis(tx, seq_gen, hyp)?,
            SyncDeltaRecord::HypothesisEdge(edge) => crdt_merge_hypothesis_edge(tx, seq_gen, edge)?,
            SyncDeltaRecord::ChaosProgramState(state) => {
                crdt_merge_chaos_state(tx, seq_gen, state)?
            }
            SyncDeltaRecord::StackCwePrior(prior) => {
                crdt_merge_stack_cwe_prior(tx, seq_gen, prior)?
            }
            SyncDeltaRecord::LatentPrototype(proto) => {
                crdt_merge_latent_prototype(tx, seq_gen, proto)?
            }
            SyncDeltaRecord::BanditShardStats(contrib) => {
                let changed =
                    crdt_merge_bandit_shard(tx, seq_gen, local_shard_id, peer_id, contrib)?;
                if changed {
                    dirty_bandit_keys.insert(contrib.bandit_key.clone());
                }
                changed
            }
            SyncDeltaRecord::JepaCheckpoint(cp) => crdt_merge_jepa_checkpoint(tx, seq_gen, cp)?,
        };
        if applied {
            report.records_applied += 1;
        } else {
            report.records_skipped += 1;
        }
    }

    for bkey in &dirty_bandit_keys {
        let seq = seq_gen.next();
        tx_recompute_bandit_state(tx, bkey, seq)?;
        report.bandit_keys_recomputed += 1;
    }

    let now = now_unix_secs();
    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO sync_cursors (
                peer_id, last_exported_seq, last_imported_seq,
                last_exported_merkle_blake3, last_imported_merkle_blake3, updated_at
             ) VALUES (?1, 0, ?2, NULL, ?3, ?4)
             ON CONFLICT(peer_id) DO UPDATE SET
                last_imported_merkle_blake3 = CASE
                    WHEN excluded.last_imported_seq >= sync_cursors.last_imported_seq
                    THEN excluded.last_imported_merkle_blake3
                    ELSE sync_cursors.last_imported_merkle_blake3
                END,
                last_imported_seq = MAX(sync_cursors.last_imported_seq, excluded.last_imported_seq),
                updated_at = MAX(sync_cursors.updated_at, excluded.updated_at)",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![peer_id, cursor_to, merkle_blake3, now])
        .map_err(map_sql_err)?;

    Ok(report)
}

fn crdt_merge_program(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    program: &ProgramRecord,
    incoming_ts: i64,
) -> Result<bool, StoreError> {
    let existing: Option<(ProgramTuple, i64)> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT program_id, platform, name, url, active, offers_bounty, managed, \
                        policy_json, payout_table_json, includes_json, excludes_json, \
                        scope_blake3, policy_blake3, fetched_at_unix, updated_at \
                 FROM programs WHERE program_id = ?1",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(params![program.program_id], |row| {
            Ok((read_program_tuple(row)?, row.get::<_, i64>(14)?))
        })
        .optional()
        .map_err(map_sql_err)?
    };

    let prev_includes = if let Some((tup, existing_ts)) = existing {
        let existing_prog = tuple_to_program_record(tup)?;
        let existing_h = jcs_blake3(&existing_prog)?;
        let incoming_h = jcs_blake3(program)?;
        if !lww_wins(existing_ts, &existing_h, incoming_ts, &incoming_h) {
            return Ok(false);
        }
        existing_prog.includes
    } else {
        Vec::new()
    };

    let policy_json = serde_json::to_string(&program.policy)
        .map_err(|e| StoreError::Serialization(e.to_string()))?;
    let payout_table_json = serde_json::to_string(&program.payout_table)
        .map_err(|e| StoreError::Serialization(e.to_string()))?;
    let includes_json = serde_json::to_string(&program.includes)
        .map_err(|e| StoreError::Serialization(e.to_string()))?;
    let excludes_json = serde_json::to_string(&program.excludes)
        .map_err(|e| StoreError::Serialization(e.to_string()))?;
    let seq = seq_gen.next();

    {
        let mut stmt = tx
            .prepare_cached(
                "INSERT INTO programs (
                    program_id, platform, name, url, active, offers_bounty, managed,
                    policy_json, payout_table_json, includes_json, excludes_json,
                    scope_blake3, policy_blake3, fetched_at_unix, updated_at, sync_seq
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)
                 ON CONFLICT(program_id) DO UPDATE SET
                    platform = excluded.platform,
                    name = excluded.name,
                    url = excluded.url,
                    active = excluded.active,
                    offers_bounty = excluded.offers_bounty,
                    managed = excluded.managed,
                    policy_json = excluded.policy_json,
                    payout_table_json = excluded.payout_table_json,
                    includes_json = excluded.includes_json,
                    excludes_json = excluded.excludes_json,
                    scope_blake3 = excluded.scope_blake3,
                    policy_blake3 = excluded.policy_blake3,
                    fetched_at_unix = excluded.fetched_at_unix,
                    updated_at = excluded.updated_at,
                    sync_seq = excluded.sync_seq",
            )
            .map_err(map_sql_err)?;
        stmt.execute(params![
            program.program_id,
            program.platform.slug(),
            program.name,
            program.url,
            i64::from(program.active),
            i64::from(program.offers_bounty),
            i64::from(program.managed),
            policy_json,
            payout_table_json,
            includes_json,
            excludes_json,
            program.scope_blake3,
            program.policy_blake3,
            program.fetched_at_unix,
            incoming_ts,
            seq,
        ])
        .map_err(map_sql_err)?;
    }

    // Safety-critical fleet compliance: applying a peer's newer Program snapshot (new exclusions,
    // narrowed includes, or `active = false`) MUST immediately cancel local matching work units,
    // deactivate local assets, and block local hypotheses in the exact same transaction.
    let _ = tx_apply_scope_revocations(tx, seq_gen, program, &prev_includes, &[], incoming_ts)?;
    Ok(true)
}

fn crdt_merge_asset(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    incoming: &AssetRecord,
) -> Result<bool, StoreError> {
    let existing: Option<AssetRecord> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT asset_id, program_id, canonical_value, asset_kind, scope_distance, \
                        hop_depth, active, first_seen_at, last_seen_at, metadata_json, updated_at \
                 FROM assets WHERE program_id = ?1 AND canonical_value = ?2",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(
            params![incoming.program_id, incoming.canonical_value],
            read_asset_row,
        )
        .optional()
        .map_err(map_sql_err)?
    };

    let Some(ex) = existing else {
        tx_upsert_asset(tx, seq_gen, incoming)?;
        return Ok(true);
    };

    // Pure ACI product lattice:
    //   asset_id       <- MIN(asset_id) (when lexicographically smaller ID is collision-free)
    //   LWW fields     <- LWW(updated_at, jcs_blake3(asset_kind, active, metadata_json))
    //   first_seen_at  <- MIN(first_seen_at)
    //   last_seen_at   <- MAX(last_seen_at)
    //   scope_distance <- MIN(scope_distance)
    //   hop_depth      <- MIN(hop_depth)
    //   updated_at     <- MAX(updated_at)
    let ex_h = jcs_blake3(&(&ex.asset_kind, ex.active, &ex.metadata_json))?;
    let in_h = jcs_blake3(&(
        &incoming.asset_kind,
        incoming.active,
        &incoming.metadata_json,
    ))?;
    let merged_first = ex.first_seen_at.min(incoming.first_seen_at);
    let merged_last = ex.last_seen_at.max(incoming.last_seen_at);
    let merged_dist = ex.scope_distance.min(incoming.scope_distance);
    let merged_hop = ex.hop_depth.min(incoming.hop_depth);

    let chosen_asset_id = if !incoming.asset_id.is_empty() && incoming.asset_id < ex.asset_id {
        let taken: Option<i64> = {
            let mut stmt = tx
                .prepare_cached("SELECT 1 FROM assets WHERE asset_id = ?1")
                .map_err(map_sql_err)?;
            stmt.query_row(params![incoming.asset_id], |r| r.get(0))
                .optional()
                .map_err(map_sql_err)?
        };
        if taken.is_none() {
            incoming.asset_id.as_str()
        } else {
            ex.asset_id.as_str()
        }
    } else {
        ex.asset_id.as_str()
    };

    let winner_is_incoming = lww_wins(ex.updated_at, &ex_h, incoming.updated_at, &in_h);
    let needs_id_update = chosen_asset_id != ex.asset_id;
    let needs_lww_update =
        winner_is_incoming && (in_h != ex_h || incoming.updated_at > ex.updated_at);
    let needs_monotonic_update = merged_first != ex.first_seen_at
        || merged_last != ex.last_seen_at
        || merged_dist != ex.scope_distance
        || merged_hop != ex.hop_depth;

    if !needs_id_update && !needs_lww_update && !needs_monotonic_update {
        return Ok(false);
    }

    let chosen = if winner_is_incoming { incoming } else { &ex };
    let seq = seq_gen.next();
    let mut stmt = tx
        .prepare_cached(
            "UPDATE assets \
             SET asset_id = ?1, asset_kind = ?2, scope_distance = ?3, hop_depth = ?4, \
                 active = ?5, first_seen_at = ?6, last_seen_at = ?7, metadata_json = ?8, \
                 updated_at = ?9, sync_seq = ?10 \
             WHERE program_id = ?11 AND canonical_value = ?12",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        chosen_asset_id,
        chosen.asset_kind,
        i64::from(merged_dist),
        i64::from(merged_hop),
        i64::from(chosen.active),
        merged_first,
        merged_last,
        chosen.metadata_json,
        ex.updated_at.max(incoming.updated_at),
        seq,
        incoming.program_id,
        incoming.canonical_value,
    ])
    .map_err(map_sql_err)?;
    Ok(true)
}

fn crdt_merge_asset_snapshot(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    incoming: &AssetSnapshot,
) -> Result<bool, StoreError> {
    let existing = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT snapshot_id, program_id, asset_id, stage, content_blake3, \
                        snapshot_json, observed_at, updated_at \
                 FROM asset_snapshots WHERE snapshot_id = ?1",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(params![incoming.snapshot_id], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, i64>(6)?,
                row.get::<_, i64>(7)?,
            ))
        })
        .optional()
        .map_err(map_sql_err)?
    };

    if let Some((
        snapshot_id,
        program_id,
        asset_id,
        stage_s,
        content_blake3,
        snapshot_json,
        observed_at,
        updated_at,
    )) = existing
    {
        let ex = AssetSnapshot {
            snapshot_id,
            program_id,
            asset_id,
            stage: parse_stage(&stage_s)?,
            content_blake3,
            snapshot_json,
            observed_at,
            updated_at,
        };
        let ex_h = jcs_blake3(&ex)?;
        let in_h = jcs_blake3(incoming)?;
        if !lww_wins(ex.updated_at, &ex_h, incoming.updated_at, &in_h) {
            return Ok(false);
        }
    }
    tx_upsert_asset_snapshot(tx, seq_gen, incoming)?;
    Ok(true)
}

fn crdt_merge_artifact_snapshot(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    incoming: &ArtifactSnapshot,
) -> Result<bool, StoreError> {
    let existing: Option<ArtifactSnapshot> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT snapshot_id, program_id, origin, artifact_kind, content_blake3, \
                        previous_blake3, diff_summary_json, captured_at, updated_at \
                 FROM artifact_snapshots WHERE snapshot_id = ?1",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(params![incoming.snapshot_id], |row| {
            Ok(ArtifactSnapshot {
                snapshot_id: row.get(0)?,
                program_id: row.get(1)?,
                origin: row.get(2)?,
                artifact_kind: row.get(3)?,
                content_blake3: row.get(4)?,
                previous_blake3: row.get(5)?,
                diff_summary_json: row.get(6)?,
                captured_at: row.get(7)?,
                updated_at: row.get(8)?,
            })
        })
        .optional()
        .map_err(map_sql_err)?
    };

    if let Some(ex) = existing {
        let ex_h = jcs_blake3(&ex)?;
        let in_h = jcs_blake3(incoming)?;
        if !lww_wins(ex.updated_at, &ex_h, incoming.updated_at, &in_h) {
            return Ok(false);
        }
    }
    tx_upsert_artifact_snapshot(tx, seq_gen, incoming)?;
    Ok(true)
}

fn crdt_merge_stage_watermark(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    incoming: &StageWatermark,
) -> Result<bool, StoreError> {
    let existing = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT program_id, asset_id, stage, content_blake3, last_completed_at, \
                        metadata_json, updated_at \
                 FROM stage_watermarks \
                 WHERE program_id = ?1 AND asset_id = ?2 AND stage = ?3",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(
            params![
                incoming.program_id,
                incoming.asset_id,
                stage_to_str(incoming.stage)
            ],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, String>(5)?,
                    row.get::<_, i64>(6)?,
                ))
            },
        )
        .optional()
        .map_err(map_sql_err)?
    };

    if let Some((
        program_id,
        asset_id,
        stage_s,
        content_blake3,
        last_completed_at,
        metadata_json,
        updated_at,
    )) = existing
    {
        let ex = StageWatermark {
            program_id,
            asset_id,
            stage: parse_stage(&stage_s)?,
            content_blake3,
            last_completed_at,
            metadata_json,
            updated_at,
        };
        let ex_h = jcs_blake3(&ex)?;
        let in_h = jcs_blake3(incoming)?;
        if !lww_wins(ex.updated_at, &ex_h, incoming.updated_at, &in_h) {
            return Ok(false);
        }
    }
    tx_upsert_stage_watermark(tx, seq_gen, incoming)?;
    Ok(true)
}

fn crdt_merge_graph_node(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    incoming: &GraphNode,
    incoming_ts: i64,
) -> Result<bool, StoreError> {
    let existing: Option<(GraphNode, i64)> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT node_id, program_id, kind, canonical_key, scope_distance, \
                        hop_depth, metadata_json, updated_at \
                 FROM graph_nodes \
                 WHERE program_id = ?1 AND kind = ?2 AND canonical_key = ?3 \
                 LIMIT 1",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(
            params![incoming.program_id, incoming.kind, incoming.canonical_key],
            |row| Ok((read_graph_node_row(row)?, row.get::<_, i64>(7)?)),
        )
        .optional()
        .map_err(map_sql_err)?
    };

    let Some((ex, ex_ts)) = existing else {
        tx_upsert_graph_node(tx, seq_gen, incoming, incoming_ts)?;
        return Ok(true);
    };

    // Pure ACI product lattice:
    //   node_id        <- MIN(node_id) (when lexicographically smaller ID is collision-free)
    //   metadata_json  <- LWW(updated_at, blake3(metadata_json))
    //   scope_distance <- MIN(scope_distance)
    //   hop_depth      <- MIN(hop_depth)
    //   updated_at     <- MAX(updated_at)
    let ex_h = blake3_hex(ex.metadata_json.as_bytes());
    let in_h = blake3_hex(incoming.metadata_json.as_bytes());
    let winner_is_incoming = lww_wins(ex_ts, &ex_h, incoming_ts, &in_h);
    let merged_dist = ex.scope_distance.min(incoming.scope_distance);
    let merged_hop = ex.hop_depth.min(incoming.hop_depth);

    let chosen_node_id = if incoming.node_id < ex.node_id {
        let taken: Option<i64> = {
            let mut stmt = tx
                .prepare_cached("SELECT 1 FROM graph_nodes WHERE node_id = ?1")
                .map_err(map_sql_err)?;
            stmt.query_row(params![incoming.node_id], |r| r.get(0))
                .optional()
                .map_err(map_sql_err)?
        };
        if taken.is_none() {
            incoming.node_id.as_str()
        } else {
            ex.node_id.as_str()
        }
    } else {
        ex.node_id.as_str()
    };

    let needs_id_update = chosen_node_id != ex.node_id;
    let needs_monotone_update = merged_dist != ex.scope_distance || merged_hop != ex.hop_depth;
    let needs_lww_update =
        winner_is_incoming && (incoming.metadata_json != ex.metadata_json || incoming_ts > ex_ts);

    if !needs_id_update && !needs_lww_update && !needs_monotone_update {
        return Ok(false);
    }

    let chosen_metadata = if winner_is_incoming {
        &incoming.metadata_json
    } else {
        &ex.metadata_json
    };
    let merged_ts = ex_ts.max(incoming_ts);
    let seq = seq_gen.next();
    let mut stmt = tx
        .prepare_cached(
            "UPDATE graph_nodes \
             SET node_id = ?1, \
                 scope_distance = ?2, \
                 hop_depth = ?3, \
                 metadata_json = ?4, \
                 updated_at = ?5, \
                 sync_seq = ?6 \
             WHERE node_id = ?7",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        chosen_node_id,
        i64::from(merged_dist),
        i64::from(merged_hop),
        chosen_metadata,
        merged_ts,
        seq,
        ex.node_id,
    ])
    .map_err(map_sql_err)?;
    Ok(true)
}

fn crdt_merge_graph_edge(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    incoming: &GraphEdge,
    incoming_ts: i64,
) -> Result<bool, StoreError> {
    let existing: Option<(GraphEdge, i64)> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT src_node_id, dst_node_id, relation, weight_millis, updated_at \
                 FROM graph_edges \
                 WHERE src_node_id = ?1 AND dst_node_id = ?2 AND relation = ?3",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(
            params![
                incoming.src_node_id,
                incoming.dst_node_id,
                incoming.relation
            ],
            |row| Ok((read_graph_edge_row(row)?, row.get::<_, i64>(4)?)),
        )
        .optional()
        .map_err(map_sql_err)?
    };

    if let Some((ex, ex_ts)) = existing {
        let ex_h = jcs_blake3(&ex)?;
        let in_h = jcs_blake3(incoming)?;
        if !lww_wins(ex_ts, &ex_h, incoming_ts, &in_h) {
            return Ok(false);
        }
    }
    tx_upsert_graph_edge(tx, seq_gen, incoming, incoming_ts)?;
    Ok(true)
}

fn crdt_merge_finding(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    incoming: &Finding,
    incoming_ts: i64,
) -> Result<bool, StoreError> {
    let existing: Option<(String, i64)> = {
        let mut stmt = tx
            .prepare_cached("SELECT evidence_json, updated_at FROM findings WHERE finding_key = ?1")
            .map_err(map_sql_err)?;
        stmt.query_row(params![incoming.finding_key], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .optional()
        .map_err(map_sql_err)?
    };

    let Some((ex_json, ex_ts)) = existing else {
        let _ = tx_insert_finding_dedupe(tx, seq_gen, incoming, incoming_ts)?;
        return Ok(true);
    };

    let ex: Finding =
        serde_json::from_str(&ex_json).map_err(|e| StoreError::Serialization(e.to_string()))?;
    let (merged, merged_ts, mutated) = merge_finding_records(&ex, ex_ts, incoming, incoming_ts)?;
    if !mutated {
        return Ok(false);
    }

    tx_update_finding_row(tx, seq_gen, &merged, merged_ts)?;
    Ok(true)
}

fn crdt_merge_hypothesis(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    incoming: &Hypothesis,
) -> Result<bool, StoreError> {
    let existing: Option<(String, i64)> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT hypothesis_json, updated_at_unix FROM hypotheses WHERE hypothesis_id = ?1",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(params![incoming.id], |r| Ok((r.get(0)?, r.get(1)?)))
            .optional()
            .map_err(map_sql_err)?
    };

    if let Some((ex_json, ex_ts)) = existing {
        let ex: Hypothesis =
            serde_json::from_str(&ex_json).map_err(|e| StoreError::Serialization(e.to_string()))?;
        let ex_h = jcs_blake3(&ex)?;
        let in_h = jcs_blake3(incoming)?;
        if !lww_wins(ex_ts, &ex_h, incoming.updated_at_unix, &in_h) {
            return Ok(false);
        }
    }
    tx_upsert_hypothesis(tx, seq_gen, incoming)?;
    Ok(true)
}

fn crdt_merge_hypothesis_edge(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    incoming: &HypothesisEdge,
) -> Result<bool, StoreError> {
    let existing: Option<HypothesisEdge> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT parent_hypothesis_id, child_hypothesis_id, relation, created_at, updated_at \
                 FROM hypothesis_edges \
                 WHERE parent_hypothesis_id = ?1 AND child_hypothesis_id = ?2",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(
            params![incoming.parent_hypothesis_id, incoming.child_hypothesis_id],
            |row| {
                Ok(HypothesisEdge {
                    parent_hypothesis_id: row.get(0)?,
                    child_hypothesis_id: row.get(1)?,
                    relation: row.get(2)?,
                    created_at: row.get(3)?,
                    updated_at: row.get(4)?,
                })
            },
        )
        .optional()
        .map_err(map_sql_err)?
    };

    let Some(ex) = existing else {
        let seq = seq_gen.next();
        let mut stmt = tx
            .prepare_cached(
                "INSERT INTO hypothesis_edges (
                    parent_hypothesis_id, child_hypothesis_id, relation, created_at, updated_at, sync_seq
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )
            .map_err(map_sql_err)?;
        stmt.execute(params![
            incoming.parent_hypothesis_id,
            incoming.child_hypothesis_id,
            incoming.relation,
            incoming.created_at,
            incoming.updated_at,
            seq,
        ])
        .map_err(map_sql_err)?;
        return Ok(true);
    };

    let merged_created = ex.created_at.min(incoming.created_at);
    let merged_updated = ex.updated_at.max(incoming.updated_at);
    let ex_h = blake3_hex(ex.relation.as_bytes());
    let in_h = blake3_hex(incoming.relation.as_bytes());
    let chosen_relation = if lww_wins(ex.updated_at, &ex_h, incoming.updated_at, &in_h) {
        &incoming.relation
    } else {
        &ex.relation
    };

    if chosen_relation == &ex.relation
        && merged_created == ex.created_at
        && merged_updated == ex.updated_at
    {
        return Ok(false);
    }

    let seq = seq_gen.next();
    let mut stmt = tx
        .prepare_cached(
            "UPDATE hypothesis_edges \
             SET relation = ?1, created_at = ?2, updated_at = ?3, sync_seq = ?4 \
             WHERE parent_hypothesis_id = ?5 AND child_hypothesis_id = ?6",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        chosen_relation,
        merged_created,
        merged_updated,
        seq,
        incoming.parent_hypothesis_id,
        incoming.child_hypothesis_id,
    ])
    .map_err(map_sql_err)?;
    Ok(true)
}

fn crdt_merge_chaos_state(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    incoming: &ChaosProgramState,
) -> Result<bool, StoreError> {
    let existing: Option<ChaosProgramState> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT program_id, chaos_name, chaos_url, etag, last_modified, \
                        last_updated, last_count, seen_hashes_zblob, updated_at \
                 FROM chaos_program_state WHERE program_id = ?1",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(params![incoming.program_id], read_chaos_state_row)
            .optional()
            .map_err(map_sql_err)?
    };

    let Some(ex) = existing else {
        let in_hashes = decode_seen_hashes_zblob(&incoming.seen_hashes_zblob)?;
        let normalized = ChaosProgramState {
            last_count: incoming.last_count.max(in_hashes.len() as u64),
            seen_hashes_zblob: encode_seen_hashes_zblob(&in_hashes)?,
            ..incoming.clone()
        };
        tx_swap_chaos_state(tx, seq_gen, &normalized)?;
        return Ok(true);
    };

    // Pure ACI product lattice:
    //   seen_hashes  <- Grow-only set union (G-Set) of decoded u64 subdomain hashes
    //   metadata     <- LWW(updated_at, jcs_blake3(chaos_name, chaos_url, etag, last_modified, last_updated))
    //   last_count   <- MAX(union.len(), ex.last_count, incoming.last_count)
    //   updated_at   <- MAX(ex.updated_at, incoming.updated_at)
    let ex_hashes = decode_seen_hashes_zblob(&ex.seen_hashes_zblob)?;
    let in_hashes = decode_seen_hashes_zblob(&incoming.seen_hashes_zblob)?;
    let mut union_set: BTreeSet<u64> = ex_hashes.iter().copied().collect();
    union_set.extend(in_hashes.iter().copied());
    let merged_hashes: Vec<u64> = union_set.into_iter().collect();

    let ex_meta_h = jcs_blake3(&(
        &ex.chaos_name,
        &ex.chaos_url,
        &ex.etag,
        &ex.last_modified,
        &ex.last_updated,
    ))?;
    let in_meta_h = jcs_blake3(&(
        &incoming.chaos_name,
        &incoming.chaos_url,
        &incoming.etag,
        &incoming.last_modified,
        &incoming.last_updated,
    ))?;
    let winner_is_incoming = lww_wins(ex.updated_at, &ex_meta_h, incoming.updated_at, &in_meta_h);
    let merged_count = (merged_hashes.len() as u64)
        .max(ex.last_count)
        .max(incoming.last_count);
    let merged_updated = ex.updated_at.max(incoming.updated_at);

    let hashes_changed = merged_hashes != ex_hashes;
    let meta_changed =
        winner_is_incoming && (in_meta_h != ex_meta_h || incoming.updated_at > ex.updated_at);
    let count_changed = merged_count != ex.last_count;
    let ts_changed = merged_updated != ex.updated_at;

    if !hashes_changed && !meta_changed && !count_changed && !ts_changed {
        return Ok(false);
    }

    let meta_src = if winner_is_incoming { incoming } else { &ex };
    let merged = ChaosProgramState {
        program_id: ex.program_id.clone(),
        chaos_name: meta_src.chaos_name.clone(),
        chaos_url: meta_src.chaos_url.clone(),
        etag: meta_src.etag.clone(),
        last_modified: meta_src.last_modified.clone(),
        last_updated: meta_src.last_updated.clone(),
        last_count: merged_count,
        seen_hashes_zblob: encode_seen_hashes_zblob(&merged_hashes)?,
        updated_at: merged_updated,
    };
    tx_swap_chaos_state(tx, seq_gen, &merged)?;
    Ok(true)
}

fn crdt_merge_stack_cwe_prior(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    incoming: &StackCwePrior,
) -> Result<bool, StoreError> {
    let existing: Option<StackCwePrior> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT stack_fingerprint, cwe_id, alpha, beta, sample_count, prior_prob, \
                        metadata_json, updated_at \
                 FROM stack_cwe_priors WHERE stack_fingerprint = ?1 AND cwe_id = ?2",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(
            params![incoming.stack_fingerprint, incoming.cwe_id],
            read_stack_cwe_prior_row,
        )
        .optional()
        .map_err(map_sql_err)?
    };

    if let Some(ex) = existing {
        let ex_h = jcs_blake3(&ex)?;
        let in_h = jcs_blake3(incoming)?;
        if !lww_wins(ex.updated_at, &ex_h, incoming.updated_at, &in_h) {
            return Ok(false);
        }
    }
    tx_upsert_stack_cwe_prior(tx, seq_gen, incoming)?;
    Ok(true)
}

fn crdt_merge_latent_prototype(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    incoming: &LatentPrototype,
) -> Result<bool, StoreError> {
    let existing: Option<LatentPrototype> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT prototype_id, vuln_class, stack_tag, centroid_blob, radius, \
                        support_count, updated_at \
                 FROM latent_prototypes WHERE prototype_id = ?1",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(params![incoming.prototype_id], read_latent_prototype_row)
            .optional()
            .map_err(map_sql_err)?
    };

    if let Some(ex) = existing {
        let ex_h = jcs_blake3(&ex)?;
        let in_h = jcs_blake3(incoming)?;
        if !lww_wins(ex.updated_at, &ex_h, incoming.updated_at, &in_h) {
            return Ok(false);
        }
    }
    tx_upsert_latent_prototype(tx, seq_gen, incoming)?;
    Ok(true)
}

fn sanitize_bandit_contrib(c: &BanditShardContribution) -> BanditShardContribution {
    BanditShardContribution {
        bandit_key: c.bandit_key.clone(),
        source_shard: c.source_shard.clone(),
        alpha: sanitize_nonneg_f64(c.alpha),
        beta: sanitize_nonneg_f64(c.beta),
        pulls: c.pulls,
        reward_sum: sanitize_f64(c.reward_sum, 0.0),
        lints_a: c.lints_a.iter().map(|&v| sanitize_f64(v, 0.0)).collect(),
        lints_b: c.lints_b.iter().map(|&v| sanitize_f64(v, 0.0)).collect(),
        updated_at: c.updated_at,
    }
}

fn crdt_merge_bandit_shard(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    local_shard_id: &str,
    peer_id: &str,
    incoming: &BanditShardContribution,
) -> Result<bool, StoreError> {
    // Each shard is the sole authority for its own `source_shard` contribution row: remote peers
    // MUST NOT overwrite this shard's local stats (while transitive relay of third-party shards
    // A -> B -> C remains fully permitted!).
    if incoming.source_shard == local_shard_id && peer_id != local_shard_id {
        return Ok(false);
    }

    let clean_in = sanitize_bandit_contrib(incoming);
    let existing: Option<BanditShardTuple> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT bandit_key, source_shard, alpha, beta, pulls, reward_sum, \
                        lints_a_json, lints_b_json, updated_at \
                 FROM bandit_shard_stats WHERE bandit_key = ?1 AND source_shard = ?2",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(
            params![clean_in.bandit_key, clean_in.source_shard],
            read_bandit_shard_tuple,
        )
        .optional()
        .map_err(map_sql_err)?
    };

    if let Some(tup) = existing {
        let ex = sanitize_bandit_contrib(&tuple_to_bandit_shard_contrib(tup)?);
        // Per-shard sufficient statistics are monotonically non-decreasing in (pulls, updated_at).
        if (clean_in.pulls, clean_in.updated_at) < (ex.pulls, ex.updated_at) {
            return Ok(false);
        }
        if (clean_in.pulls, clean_in.updated_at) == (ex.pulls, ex.updated_at) {
            let ex_h = jcs_blake3(&ex)?;
            let in_h = jcs_blake3(&clean_in)?;
            if in_h <= ex_h {
                return Ok(false);
            }
        }
    }

    let seq = seq_gen.next();
    let a_json = serde_json::to_string(&clean_in.lints_a)
        .map_err(|e| StoreError::Serialization(e.to_string()))?;
    let b_json = serde_json::to_string(&clean_in.lints_b)
        .map_err(|e| StoreError::Serialization(e.to_string()))?;

    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO bandit_shard_stats (
                bandit_key, source_shard, alpha, beta, pulls, reward_sum,
                lints_a_json, lints_b_json, updated_at, sync_seq
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT(bandit_key, source_shard) DO UPDATE SET
                alpha = excluded.alpha,
                beta = excluded.beta,
                pulls = excluded.pulls,
                reward_sum = excluded.reward_sum,
                lints_a_json = excluded.lints_a_json,
                lints_b_json = excluded.lints_b_json,
                updated_at = excluded.updated_at,
                sync_seq = excluded.sync_seq",
        )
        .map_err(map_sql_err)?;
    stmt.execute(params![
        clean_in.bandit_key,
        clean_in.source_shard,
        clean_in.alpha,
        clean_in.beta,
        i64::try_from(clean_in.pulls).unwrap_or(i64::MAX),
        clean_in.reward_sum,
        a_json,
        b_json,
        clean_in.updated_at,
        seq,
    ])
    .map_err(map_sql_err)?;
    Ok(true)
}

fn crdt_merge_jepa_checkpoint(
    tx: &Transaction<'_>,
    seq_gen: &mut SyncSeqGen,
    incoming: &JepaCheckpointRecord,
) -> Result<bool, StoreError> {
    let existing: Option<JepaCheckpointRecord> = {
        let mut stmt = tx
            .prepare_cached(
                "SELECT checkpoint_id, model_version, step_count, loss_ema, crc32, \
                        weights_zblob, metrics_json, created_at, updated_at \
                 FROM jepa_checkpoints WHERE checkpoint_id = ?1",
            )
            .map_err(map_sql_err)?;
        stmt.query_row(params![incoming.checkpoint_id], read_jepa_checkpoint_row)
            .optional()
            .map_err(map_sql_err)?
    };

    if let Some(ex) = existing {
        let ex_h = jcs_blake3(&ex)?;
        let in_h = jcs_blake3(incoming)?;
        if !lww_wins(ex.updated_at, &ex_h, incoming.updated_at, &in_h) {
            return Ok(false);
        }
    }
    tx_upsert_jepa_checkpoint(tx, seq_gen, incoming)?;
    Ok(true)
}

// =============================================================================
// Scope Rule & Key Matching Helpers for Atomic Revocation
// =============================================================================

fn extract_host_lower(input: &str) -> Option<String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let after_scheme = match trimmed.find("://") {
        Some(idx)
            if idx > 0
                && trimmed[..idx]
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')) =>
        {
            &trimmed[idx + 3..]
        }
        _ => trimmed,
    };
    let authority = after_scheme.split(['/', '?', '#']).next()?;
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next()?
    } else if IpAddr::from_str(host_port).is_ok() {
        host_port
    } else {
        host_port.split(':').next()?
    };
    let norm = host.trim_end_matches('.').to_ascii_lowercase();
    if norm.is_empty() {
        None
    } else {
        Some(norm)
    }
}

fn split_url_host_port_and_path(input: &str) -> Option<(String, String, Option<u16>, String)> {
    let trimmed = input.trim();
    let (scheme, rest) = if trimmed
        .as_bytes()
        .get(..8)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"https://"))
    {
        ("https", &trimmed[8..])
    } else if trimmed
        .as_bytes()
        .get(..7)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"http://"))
    {
        ("http", &trimmed[7..])
    } else if trimmed
        .as_bytes()
        .get(..6)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"wss://"))
    {
        ("wss", &trimmed[6..])
    } else if trimmed
        .as_bytes()
        .get(..5)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"ws://"))
    {
        ("ws", &trimmed[5..])
    } else {
        return None;
    };
    let (authority, path) = match rest.find(['/', '?', '#']) {
        Some(idx) if rest.as_bytes()[idx] == b'/' => (&rest[..idx], &rest[idx..]),
        Some(idx) => (&rest[..idx], "/"),
        None => (rest, "/"),
    };
    let path_clean = path.split(['?', '#']).next().unwrap_or("/");
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let (host, port) = if let Some(after_open) = host_port.strip_prefix('[') {
        let (ip6, tail) = after_open.split_once(']')?;
        let port = tail.strip_prefix(':').and_then(|p| p.parse::<u16>().ok());
        (ip6.trim_end_matches('.').to_ascii_lowercase(), port)
    } else if let Some((h, p)) = host_port.rsplit_once(':') {
        let port = p.parse::<u16>().ok();
        (h.trim_end_matches('.').to_ascii_lowercase(), port)
    } else {
        (host_port.trim_end_matches('.').to_ascii_lowercase(), None)
    };
    if host.is_empty() {
        return None;
    }
    Some((scheme.to_owned(), host, port, path_clean.to_owned()))
}

fn effective_port(scheme: &str, port: Option<u16>) -> u16 {
    port.unwrap_or(if matches!(scheme, "https" | "wss") {
        443
    } else {
        80
    })
}

fn path_matches_prefix_boundary(path: &str, prefix: &str) -> bool {
    let p_norm = if prefix.is_empty() { "/" } else { prefix };
    if p_norm == "/" {
        return true;
    }
    let trimmed_prefix = p_norm.trim_end_matches('/');
    path == trimmed_prefix
        || path
            .strip_prefix(trimmed_prefix)
            .is_some_and(|rest| rest.starts_with('/'))
}

fn target_matches_rule(target: &str, rule: &ScopeRule) -> bool {
    let target_trim = target.trim();
    if target_trim.eq_ignore_ascii_case(&rule.canonical)
        || target_trim.eq_ignore_ascii_case(&rule.raw_identifier)
    {
        return true;
    }

    match &rule.kind {
        AssetKind::ApexDomain { domain } => {
            let dom = domain.trim_end_matches('.').to_ascii_lowercase();
            extract_host_lower(target_trim).is_some_and(|h| h == dom)
        }
        AssetKind::WildcardDomain {
            base_domain,
            include_apex,
        } => {
            let base = base_domain.trim_end_matches('.').to_ascii_lowercase();
            let suffix = format!(".{base}");
            extract_host_lower(target_trim)
                .is_some_and(|h| h.ends_with(&suffix) || (*include_apex && h == base))
        }
        AssetKind::UrlPrefix {
            scheme,
            host,
            port,
            path_prefix,
        } => {
            let target_host_norm = host.trim_end_matches('.').to_ascii_lowercase();
            if let Some((t_scheme, t_host, t_port, t_path)) =
                split_url_host_port_and_path(target_trim)
            {
                let scheme_ok = scheme
                    .as_deref()
                    .is_none_or(|s| s.eq_ignore_ascii_case(&t_scheme));
                let port_ok = match port {
                    Some(req_port) => effective_port(&t_scheme, t_port) == *req_port,
                    None => true,
                };
                scheme_ok
                    && port_ok
                    && t_host == target_host_norm
                    && path_matches_prefix_boundary(&t_path, path_prefix)
            } else {
                false
            }
        }
        AssetKind::IpAddr { ip } => {
            let ip_s = ip.to_string().to_ascii_lowercase();
            extract_host_lower(target_trim).is_some_and(|h| h == ip_s)
        }
        AssetKind::Cidr { network } => {
            target_trim.eq_ignore_ascii_case(network) || target_in_cidr(target_trim, network)
        }
        AssetKind::Asn { asn } => {
            target_trim.eq_ignore_ascii_case(&format!("AS{asn}")) || target_trim == asn.to_string()
        }
        AssetKind::MobileAppId { app_id, .. } => target_trim.eq_ignore_ascii_case(app_id),
        AssetKind::SourceRepo { host, org, repo } => {
            let canonical = format!("repo:{host}/{org}/{repo}");
            target_trim.eq_ignore_ascii_case(&canonical)
        }
        AssetKind::UnsupportedManual { .. } => false,
    }
}

fn target_in_cidr(target: &str, cidr: &str) -> bool {
    let Some(host) = extract_host_lower(target) else {
        return false;
    };
    let Ok(ip) = IpAddr::from_str(&host) else {
        return false;
    };
    ip_in_cidr(ip, cidr)
}

fn ip_in_cidr(ip: IpAddr, cidr: &str) -> bool {
    let Some((net_str, prefix_str)) = cidr.trim().split_once('/') else {
        return false;
    };
    let Ok(net_ip) = IpAddr::from_str(net_str.trim()) else {
        return false;
    };
    let Ok(prefix) = prefix_str.trim().parse::<u32>() else {
        return false;
    };

    match (ip, net_ip) {
        (IpAddr::V4(addr), IpAddr::V4(net)) if prefix <= 32 => {
            let mask = if prefix == 0 {
                0_u32
            } else {
                !0_u32 << (32 - prefix)
            };
            (u32::from(addr) & mask) == (u32::from(net) & mask)
        }
        (IpAddr::V6(addr), IpAddr::V4(net)) if prefix <= 32 => {
            let Some(v4) = addr.to_ipv4_mapped() else {
                return false;
            };
            let mask = if prefix == 0 {
                0_u32
            } else {
                !0_u32 << (32 - prefix)
            };
            (u32::from(v4) & mask) == (u32::from(net) & mask)
        }
        (IpAddr::V6(addr), IpAddr::V6(net)) if prefix <= 128 => {
            let mask = if prefix == 0 {
                0_u128
            } else {
                !0_u128 << (128 - prefix)
            };
            (u128::from(addr) & mask) == (u128::from(net) & mask)
        }
        _ => false,
    }
}

fn target_matches_key(target: &str, key: &str) -> bool {
    let t = target.trim();
    let k = key.trim();
    if k.is_empty() {
        return false;
    }
    if t.eq_ignore_ascii_case(k) {
        return true;
    }
    if let Some(base) = k.strip_prefix("*.") {
        let base_l = base.trim_end_matches('.').to_ascii_lowercase();
        let suffix = format!(".{base_l}");
        return extract_host_lower(t).is_some_and(|h| h.ends_with(&suffix));
    }
    if let Some((k_scheme, k_host, k_port, k_path)) = split_url_host_port_and_path(k) {
        if let Some((t_scheme, t_host, t_port, t_path)) = split_url_host_port_and_path(t) {
            let port_ok = match k_port {
                Some(req_port) => effective_port(&t_scheme, t_port) == req_port,
                None => true,
            };
            return t_scheme == k_scheme
                && port_ok
                && t_host == k_host
                && path_matches_prefix_boundary(&t_path, &k_path);
        }
        return false;
    }
    if k.contains('/') && target_in_cidr(t, k) {
        return true;
    }
    let key_host = k.trim_end_matches('.').to_ascii_lowercase();
    extract_host_lower(t).is_some_and(|h| h == key_host)
}

// =============================================================================
// Row Readers & Conversion Helpers
// =============================================================================

type ProgramTuple = (
    String,
    String,
    String,
    String,
    i64,
    i64,
    i64,
    String,
    String,
    String,
    String,
    String,
    String,
    i64,
);

type WorkUnitTuple = (
    String,
    String,
    String,
    String,
    f64,
    String,
    i64,
    i64,
    Option<String>,
    Option<i64>,
    Option<i64>,
    Option<String>,
    i64,
    i64,
);

type BanditTuple = (String, f64, f64, i64, f64, String, String, i64);
type BanditShardTuple = (String, String, f64, f64, i64, f64, String, String, i64);

fn read_program_tuple(row: &rusqlite::Row<'_>) -> rusqlite::Result<ProgramTuple> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get(2)?,
        row.get(3)?,
        row.get(4)?,
        row.get(5)?,
        row.get(6)?,
        row.get(7)?,
        row.get(8)?,
        row.get(9)?,
        row.get(10)?,
        row.get(11)?,
        row.get(12)?,
        row.get(13)?,
    ))
}

fn tuple_to_program_record(t: ProgramTuple) -> Result<ProgramRecord, StoreError> {
    let (
        program_id,
        platform_s,
        name,
        url,
        active,
        offers_bounty,
        managed,
        policy_json,
        payout_table_json,
        includes_json,
        excludes_json,
        scope_blake3,
        policy_blake3,
        fetched_at_unix,
    ) = t;
    Ok(ProgramRecord {
        program_id,
        platform: parse_platform(&platform_s)?,
        name,
        url,
        active: active != 0,
        offers_bounty: offers_bounty != 0,
        managed: managed != 0,
        policy: serde_json::from_str(&policy_json)
            .map_err(|e| StoreError::Serialization(e.to_string()))?,
        payout_table: serde_json::from_str(&payout_table_json)
            .map_err(|e| StoreError::Serialization(e.to_string()))?,
        includes: serde_json::from_str(&includes_json)
            .map_err(|e| StoreError::Serialization(e.to_string()))?,
        excludes: serde_json::from_str(&excludes_json)
            .map_err(|e| StoreError::Serialization(e.to_string()))?,
        scope_blake3,
        policy_blake3,
        fetched_at_unix,
    })
}

fn read_work_unit_tuple(row: &rusqlite::Row<'_>) -> rusqlite::Result<WorkUnitTuple> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get(2)?,
        row.get(3)?,
        row.get(4)?,
        row.get(5)?,
        row.get(6)?,
        row.get(7)?,
        row.get(8)?,
        row.get(9)?,
        row.get(10)?,
        row.get(11)?,
        row.get(12)?,
        row.get(13)?,
    ))
}

fn tuple_to_work_unit(t: WorkUnitTuple) -> Result<WorkUnit, StoreError> {
    let (
        work_id,
        program_id,
        asset_id,
        stage_s,
        priority_score,
        status_s,
        attempt_count,
        max_attempts,
        leased_by,
        lease_expires_at,
        resume_at_unix,
        checkpoint_json,
        created_at_unix,
        updated_at_unix,
    ) = t;
    Ok(WorkUnit {
        work_id,
        program_id,
        asset_id,
        stage: parse_stage(&stage_s)?,
        priority_score,
        status: parse_work_status(&status_s)?,
        attempt_count: attempt_count.max(0) as u32,
        max_attempts: max_attempts.max(1) as u32,
        leased_by,
        lease_expires_at,
        resume_at_unix,
        checkpoint_json,
        created_at_unix,
        updated_at_unix,
    })
}

fn read_asset_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<AssetRecord> {
    Ok(AssetRecord {
        asset_id: row.get(0)?,
        program_id: row.get(1)?,
        canonical_value: row.get(2)?,
        asset_kind: row.get(3)?,
        scope_distance: row.get::<_, i64>(4)?.clamp(0, 255) as u8,
        hop_depth: row.get::<_, i64>(5)?.clamp(0, 255) as u8,
        active: row.get::<_, i64>(6)? != 0,
        first_seen_at: row.get(7)?,
        last_seen_at: row.get(8)?,
        metadata_json: row.get(9)?,
        updated_at: row.get(10)?,
    })
}

fn read_graph_node_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<GraphNode> {
    Ok(GraphNode {
        node_id: row.get(0)?,
        program_id: row.get(1)?,
        kind: row.get(2)?,
        canonical_key: row.get(3)?,
        scope_distance: row.get::<_, i64>(4)?.clamp(0, 255) as u8,
        hop_depth: row.get::<_, i64>(5)?.clamp(0, 255) as u8,
        metadata_json: row.get(6)?,
    })
}

fn read_graph_edge_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<GraphEdge> {
    Ok(GraphEdge {
        src_node_id: row.get(0)?,
        dst_node_id: row.get(1)?,
        relation: row.get(2)?,
        weight_millis: row.get::<_, i64>(3)?.max(0) as u32,
    })
}

fn read_chaos_state_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<ChaosProgramState> {
    Ok(ChaosProgramState {
        program_id: row.get(0)?,
        chaos_name: row.get(1)?,
        chaos_url: row.get(2)?,
        etag: row.get(3)?,
        last_modified: row.get(4)?,
        last_updated: row.get(5)?,
        last_count: row.get::<_, i64>(6)?.max(0) as u64,
        seen_hashes_zblob: row.get(7)?,
        updated_at: row.get(8)?,
    })
}

fn read_stack_cwe_prior_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<StackCwePrior> {
    Ok(StackCwePrior {
        stack_fingerprint: row.get(0)?,
        cwe_id: row.get(1)?,
        alpha: row.get(2)?,
        beta: row.get(3)?,
        sample_count: row.get::<_, i64>(4)?.max(0) as u64,
        prior_prob: row.get(5)?,
        metadata_json: row.get(6)?,
        updated_at: row.get(7)?,
    })
}

fn read_latent_prototype_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<LatentPrototype> {
    Ok(LatentPrototype {
        prototype_id: row.get(0)?,
        vuln_class: row.get(1)?,
        stack_tag: row.get(2)?,
        centroid_blob: row.get(3)?,
        radius: row.get(4)?,
        support_count: row.get::<_, i64>(5)?.max(0) as u64,
        updated_at: row.get(6)?,
    })
}

fn read_calibration_sample_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<CalibrationSample> {
    let obs: Option<i64> = row.get(6)?;
    Ok(CalibrationSample {
        sample_id: row.get(0)?,
        decision_id: row.get(1)?,
        tier_used: row.get::<_, i64>(2)?.clamp(0, 255) as u8,
        task: row.get(3)?,
        predicted_prob: row.get(4)?,
        baseline_prob: row.get(5)?,
        observed_outcome: obs.map(|v| v != 0),
        ttfvb_secs: row.get(7)?,
        pod_secs_saved: row.get(8)?,
        recorded_at: row.get(9)?,
        updated_at: row.get(10)?,
    })
}

fn read_bandit_tuple(row: &rusqlite::Row<'_>) -> rusqlite::Result<BanditTuple> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get(2)?,
        row.get(3)?,
        row.get(4)?,
        row.get(5)?,
        row.get(6)?,
        row.get(7)?,
    ))
}

fn tuple_to_bandit_state(t: BanditTuple) -> Result<BanditStateRecord, StoreError> {
    let (bandit_key, alpha, beta, pulls, reward_sum, a_json, b_json, updated_at) = t;
    Ok(BanditStateRecord {
        bandit_key,
        alpha,
        beta,
        pulls: pulls.max(0) as u64,
        reward_sum,
        lints_a: serde_json::from_str(&a_json)
            .map_err(|e| StoreError::Serialization(e.to_string()))?,
        lints_b: serde_json::from_str(&b_json)
            .map_err(|e| StoreError::Serialization(e.to_string()))?,
        updated_at,
    })
}

fn read_bandit_shard_tuple(row: &rusqlite::Row<'_>) -> rusqlite::Result<BanditShardTuple> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get(2)?,
        row.get(3)?,
        row.get(4)?,
        row.get(5)?,
        row.get(6)?,
        row.get(7)?,
        row.get(8)?,
    ))
}

fn tuple_to_bandit_shard_contrib(
    t: BanditShardTuple,
) -> Result<BanditShardContribution, StoreError> {
    let (bandit_key, source_shard, alpha, beta, pulls, reward_sum, a_json, b_json, updated_at) = t;
    Ok(BanditShardContribution {
        bandit_key,
        source_shard,
        alpha,
        beta,
        pulls: pulls.max(0) as u64,
        reward_sum,
        lints_a: serde_json::from_str(&a_json)
            .map_err(|e| StoreError::Serialization(e.to_string()))?,
        lints_b: serde_json::from_str(&b_json)
            .map_err(|e| StoreError::Serialization(e.to_string()))?,
        updated_at,
    })
}

fn read_jepa_checkpoint_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<JepaCheckpointRecord> {
    Ok(JepaCheckpointRecord {
        checkpoint_id: row.get(0)?,
        model_version: row.get(1)?,
        step_count: row.get::<_, i64>(2)?.max(0) as u64,
        loss_ema: row.get(3)?,
        crc32: row.get::<_, i64>(4)?.clamp(0, i64::from(u32::MAX)) as u32,
        weights_zblob: row.get(5)?,
        metrics_json: row.get(6)?,
        created_at: row.get(7)?,
        updated_at: row.get(8)?,
    })
}

fn read_audit_log_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<AuditLogEntry> {
    Ok(AuditLogEntry {
        audit_id: row.get(0)?,
        event_type: row.get(1)?,
        program_id: row.get(2)?,
        actor: row.get(3)?,
        summary: row.get(4)?,
        detail_json: row.get(5)?,
        recorded_at: row.get(6)?,
    })
}

fn add_vec_f64(acc: &mut Vec<f64>, rhs: &[f64]) {
    if rhs.len() > acc.len() {
        acc.resize(rhs.len(), 0.0);
    }
    for (slot, &val) in acc.iter_mut().zip(rhs.iter()) {
        if val.is_finite() {
            *slot = saturating_add_f64(*slot, val);
        }
    }
}

fn sanitize_f64(v: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

fn sanitize_nonneg_f64(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

fn saturating_add_f64(a: f64, b: f64) -> f64 {
    let a = sanitize_f64(a, 0.0);
    let b = sanitize_f64(b, 0.0);
    let sum = a + b;
    if sum.is_finite() {
        sum
    } else if sum.is_sign_positive() {
        f64::MAX
    } else {
        f64::MIN
    }
}

fn wal_path_for(db_path: &Path) -> PathBuf {
    let mut os = db_path.as_os_str().to_os_string();
    os.push("-wal");
    PathBuf::from(os)
}

fn file_len_or_zero(path: &Path) -> u64 {
    std::fs::metadata(path).map_or(0, |m| m.len())
}

fn track_and_map_err(err: rusqlite::Error, metrics: &AtomicStoreMetrics) -> StoreError {
    if let rusqlite::Error::SqliteFailure(ffi_err, _) = err {
        if matches!(
            ffi_err.code,
            rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked
        ) {
            metrics.sqlite_busy_errors.fetch_add(1, Ordering::Relaxed);
        }
    }
    map_sql_err(err)
}

fn map_sql_err(err: rusqlite::Error) -> StoreError {
    StoreError::Sqlite(err.to_string())
}

fn query_all<T, P, F>(conn: &Connection, sql: &str, params: P, f: F) -> Result<Vec<T>, StoreError>
where
    P: rusqlite::Params,
    F: FnMut(&rusqlite::Row<'_>) -> rusqlite::Result<T>,
{
    let mut stmt = conn.prepare_cached(sql).map_err(map_sql_err)?;
    let rows = stmt.query_map(params, f).map_err(map_sql_err)?;
    collect_rows(rows)
}

fn collect_rows<T>(iter: impl Iterator<Item = rusqlite::Result<T>>) -> Result<Vec<T>, StoreError> {
    let mut out = Vec::new();
    for item in iter {
        out.push(item.map_err(map_sql_err)?);
    }
    Ok(out)
}

fn parse_platform(s: &str) -> Result<Platform, StoreError> {
    match s {
        "hackerone" => Ok(Platform::HackerOne),
        "bugcrowd" => Ok(Platform::Bugcrowd),
        "intigriti" => Ok(Platform::Intigriti),
        "yeswehack" => Ok(Platform::YesWeHack),
        "federacy" => Ok(Platform::Federacy),
        "immunefi" => Ok(Platform::Immunefi),
        "hackenproof" => Ok(Platform::HackenProof),
        "bugbountych" => Ok(Platform::BugBountyCh),
        "custom" => Ok(Platform::Custom),
        other => Err(StoreError::Serialization(format!(
            "unknown platform slug `{other}`"
        ))),
    }
}

fn stage_to_str(stage: Stage) -> &'static str {
    match stage {
        Stage::PassiveRecon => "passive_recon",
        Stage::DnsAndPostGate => "dns_and_post_gate",
        Stage::CidrCdnClassify => "cidr_cdn_classify",
        Stage::PortInventory => "port_inventory",
        Stage::HttpTlsFingerprint => "http_tls_fingerprint",
        Stage::CrawlAndArtifactDiff => "crawl_and_artifact_diff",
        Stage::TargetedDetection => "targeted_detection",
        Stage::VerificationAndCvd => "verification_and_cvd",
    }
}

fn parse_stage(s: &str) -> Result<Stage, StoreError> {
    match s {
        "passive_recon" => Ok(Stage::PassiveRecon),
        "dns_and_post_gate" => Ok(Stage::DnsAndPostGate),
        "cidr_cdn_classify" => Ok(Stage::CidrCdnClassify),
        "port_inventory" => Ok(Stage::PortInventory),
        "http_tls_fingerprint" => Ok(Stage::HttpTlsFingerprint),
        "crawl_and_artifact_diff" => Ok(Stage::CrawlAndArtifactDiff),
        "targeted_detection" => Ok(Stage::TargetedDetection),
        "verification_and_cvd" => Ok(Stage::VerificationAndCvd),
        other => Err(StoreError::Serialization(format!(
            "unknown stage `{other}`"
        ))),
    }
}

fn work_status_to_str(status: WorkUnitStatus) -> &'static str {
    match status {
        WorkUnitStatus::Queued => "queued",
        WorkUnitStatus::Leased => "leased",
        WorkUnitStatus::Running => "running",
        WorkUnitStatus::Completed => "completed",
        WorkUnitStatus::FailedRetryable => "failed_retryable",
        WorkUnitStatus::FailedPermanent => "failed_permanent",
        WorkUnitStatus::PausedBackoff => "paused_backoff",
        WorkUnitStatus::CancelledScopeRevoked => "cancelled_scope_revoked",
    }
}

fn parse_work_status(s: &str) -> Result<WorkUnitStatus, StoreError> {
    match s {
        "queued" => Ok(WorkUnitStatus::Queued),
        "leased" => Ok(WorkUnitStatus::Leased),
        "running" => Ok(WorkUnitStatus::Running),
        "completed" => Ok(WorkUnitStatus::Completed),
        "failed_retryable" => Ok(WorkUnitStatus::FailedRetryable),
        "failed_permanent" => Ok(WorkUnitStatus::FailedPermanent),
        "paused_backoff" => Ok(WorkUnitStatus::PausedBackoff),
        "cancelled_scope_revoked" => Ok(WorkUnitStatus::CancelledScopeRevoked),
        other => Err(StoreError::Serialization(format!(
            "unknown work_unit status `{other}`"
        ))),
    }
}

fn finding_status_to_str(status: FindingStatus) -> &'static str {
    match status {
        FindingStatus::Candidate => "candidate",
        FindingStatus::Corroborated => "corroborated",
        FindingStatus::DisputedNeedsHumanReview => "disputed_needs_human_review",
        FindingStatus::PendingHumanReview => "pending_human_review",
        FindingStatus::TransientOrFalsePositive => "transient_or_false_positive",
        FindingStatus::SuppressedNoise => "suppressed_noise",
    }
}

fn delta_kind_to_str(kind: DeltaEventKind) -> Result<String, StoreError> {
    match serde_json::to_value(kind) {
        Ok(serde_json::Value::String(s)) => Ok(s),
        Ok(other) => Err(StoreError::Serialization(format!(
            "unexpected delta kind serialization: {other}"
        ))),
        Err(e) => Err(StoreError::Serialization(e.to_string())),
    }
}

fn parse_delta_kind(s: &str) -> Result<DeltaEventKind, StoreError> {
    serde_json::from_value(serde_json::Value::String(s.to_owned()))
        .map_err(|e| StoreError::Serialization(format!("unknown delta event kind `{s}`: {e}")))
}

#[cfg(test)]
mod tests {
    use lodestone_core::{FindingSeverity, Platform};

    use super::*;

    #[test]
    fn url_helpers_handle_uppercase_schemes_ws_wss_ipv6_and_query_before_slash() {
        assert_eq!(
            extract_host_lower("HTTPS://API.Example.COM:8443/v1?x=1").as_deref(),
            Some("api.example.com")
        );
        assert_eq!(
            extract_host_lower("wss://stream.example.com/ws").as_deref(),
            Some("stream.example.com")
        );
        assert_eq!(
            extract_host_lower("https://example.com?next=/admin").as_deref(),
            Some("example.com")
        );
        assert_eq!(
            extract_host_lower("https://[2001:DB8::1]:8443/v1").as_deref(),
            Some("2001:db8::1")
        );
        assert_eq!(extract_host_lower("   "), None);

        let parsed = split_url_host_port_and_path("HTTPS://Example.COM?next=/admin")
            .expect("query-before-slash must parse");
        assert_eq!(parsed.0, "https");
        assert_eq!(parsed.1, "example.com");
        assert_eq!(parsed.2, None);
        assert_eq!(parsed.3, "/");

        let ws = split_url_host_port_and_path("WSS://ws.example.com/v1/feed#top")
            .expect("wss must parse");
        assert_eq!(ws.0, "wss");
        assert_eq!(ws.1, "ws.example.com");
        assert_eq!(effective_port(&ws.0, ws.2), 443);
        assert_eq!(ws.3, "/v1/feed");
    }

    #[test]
    fn saturating_float_helpers_never_produce_nan_or_inf() {
        assert_eq!(sanitize_nonneg_f64(-10.0), 0.0);
        assert_eq!(sanitize_nonneg_f64(f64::NAN), 0.0);
        assert_eq!(sanitize_nonneg_f64(f64::INFINITY), 0.0);
        assert_eq!(sanitize_nonneg_f64(3.5), 3.5);

        assert_eq!(saturating_add_f64(f64::MAX, f64::MAX), f64::MAX);
        assert_eq!(saturating_add_f64(f64::MIN, f64::MIN), f64::MIN);
        assert_eq!(saturating_add_f64(f64::NAN, 2.0), 2.0);
        assert_eq!(saturating_add_f64(2.0, f64::INFINITY), 2.0);

        let mut acc = vec![f64::MAX, f64::MIN];
        add_vec_f64(&mut acc, &[f64::MAX, f64::MIN, 5.0, f64::NAN]);
        assert_eq!(acc, vec![f64::MAX, f64::MIN, 5.0, 0.0]);
    }

    #[test]
    fn merge_finding_records_is_strictly_associative_commutative_and_idempotent() {
        let mk = |title: &str,
                  sev: FindingSeverity,
                  st: FindingStatus,
                  first: i64,
                  last: i64,
                  cvss: Option<f32>| Finding {
            finding_key: "fk_aci".into(),
            program_id: "p".into(),
            platform: Platform::HackerOne,
            target_url: format!("https://t.test/{title}"),
            rule_id: "r".into(),
            matcher_name: "m".into(),
            title: title.into(),
            severity: sev,
            status: st,
            cwe_id: Some("CWE-79".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: cvss,
            redacted_evidence: format!("ev:{title}"),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: first,
            last_seen_unix: last,
        };

        let a = (
            mk(
                "a",
                FindingSeverity::Low,
                FindingStatus::Candidate,
                10,
                50,
                Some(3.0),
            ),
            100,
        );
        let b = (
            mk(
                "b",
                FindingSeverity::High,
                FindingStatus::Corroborated,
                20,
                40,
                Some(7.5),
            ),
            200,
        );
        let c = (
            mk(
                "c",
                FindingSeverity::Critical,
                FindingStatus::PendingHumanReview,
                15,
                90,
                Some(9.8),
            ),
            200,
        );

        // Idempotence: merge(x, x) == (x, false)
        let (idem, idem_ts, mutated) = merge_finding_records(&a.0, a.1, &a.0, a.1).expect("idem");
        assert!(!mutated);
        assert_eq!(idem, a.0);
        assert_eq!(idem_ts, a.1);

        // Commutativity: merge(a, b) == merge(b, a)
        let (ab, ab_ts, _) = merge_finding_records(&a.0, a.1, &b.0, b.1).expect("ab");
        let (ba, ba_ts, _) = merge_finding_records(&b.0, b.1, &a.0, a.1).expect("ba");
        assert_eq!(ab, ba);
        assert_eq!(ab_ts, ba_ts);

        // Associativity: merge(merge(a, b), c) == merge(a, merge(b, c))
        let (ab_c, ab_c_ts, _) = merge_finding_records(&ab, ab_ts, &c.0, c.1).expect("ab_c");
        let (bc, bc_ts, _) = merge_finding_records(&b.0, b.1, &c.0, c.1).expect("bc");
        let (a_bc, a_bc_ts, _) = merge_finding_records(&a.0, a.1, &bc, bc_ts).expect("a_bc");
        assert_eq!(ab_c, a_bc);
        assert_eq!(ab_c_ts, a_bc_ts);
    }

    #[test]
    fn target_matches_key_handles_wildcards_cidrs_and_uppercase_urls() {
        assert!(target_matches_key("HTTPS://SUB.ACME.TEST/a", "*.acme.test"));
        assert!(!target_matches_key("https://acme.test/a", "*.acme.test"));
        assert!(target_matches_key(
            "HTTPS://APP.ACME.TEST/admin/users",
            "https://app.acme.test/admin"
        ));
        assert!(!target_matches_key(
            "https://app.acme.test/administrator",
            "https://app.acme.test/admin"
        ));
        assert!(!target_matches_key(
            "https://app.acme.test?next=/admin",
            "https://app.acme.test/admin"
        ));
        assert!(target_matches_key(
            "https://[2001:db8::9]:8443/v1",
            "2001:db8::/32"
        ));
        assert!(target_matches_key(
            "http://203.0.113.7:8080/x",
            "203.0.113.0/24"
        ));
        assert!(!target_matches_key("anything", ""));
    }

    #[tokio::test]
    async fn writer_exit_guard_recovers_pending_callers_and_releases_permits_on_panic() {
        let queues = Arc::new((
            Mutex::new(WriterQueues {
                immediate: VecDeque::new(),
                batched: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let closed = Arc::new(AtomicBool::new(false));
        let writer_exited = Arc::new(AtomicBool::new(false));
        let shutdown_done = Arc::new(Notify::new());
        let batched_permits = Arc::new(Semaphore::new(2));

        // Enqueue one pending immediate op and exhaust ALL batched permits.
        let (reply_tx, reply_rx) = oneshot::channel();
        let p1 = batched_permits.clone().acquire_owned().await.expect("p1");
        let p2 = batched_permits.clone().acquire_owned().await.expect("p2");
        assert!(batched_permits.clone().try_acquire_owned().is_err());
        {
            let (lock, _) = &*queues;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard
                .immediate
                .push_back(ImmediateOp::FlushBatched { reply: reply_tx });
            guard.batched.push_back((
                BatchedOp::AuditLog(AuditLogEntry {
                    audit_id: "a1".into(),
                    event_type: "t".into(),
                    program_id: None,
                    actor: "a".into(),
                    summary: "s".into(),
                    detail_json: "{}".into(),
                    recorded_at: 1,
                }),
                p1,
            ));
            guard.batched.push_back((
                BatchedOp::AuditLog(AuditLogEntry {
                    audit_id: "a2".into(),
                    event_type: "t".into(),
                    program_id: None,
                    actor: "a".into(),
                    summary: "s".into(),
                    detail_json: "{}".into(),
                    recorded_at: 2,
                }),
                p2,
            ));
        }

        let notify_fut = shutdown_done.notified();
        let t_queues = queues.clone();
        let t_closed = closed.clone();
        let t_exited = writer_exited.clone();
        let t_done = shutdown_done.clone();
        let handle = thread::spawn(move || {
            let _guard = WriterExitGuard {
                queues: t_queues,
                closed: t_closed,
                writer_exited: t_exited,
                shutdown_done: t_done,
            };
            std::panic::resume_unwind(Box::new("simulated writer panic"));
        });
        assert!(handle.join().is_err());

        // Within 100ms: closed & writer_exited set, shutdown_done notified, immediate caller gets
        // RecvError (-> ActorClosed), and all held batched_permits are released!
        tokio::time::timeout(Duration::from_millis(100), notify_fut)
            .await
            .expect("shutdown_done must notify within 100ms");
        assert!(closed.load(Ordering::SeqCst));
        assert!(writer_exited.load(Ordering::Acquire));
        let imm_res = tokio::time::timeout(Duration::from_millis(100), reply_rx)
            .await
            .expect("immediate waiter must resolve within 100ms");
        assert!(imm_res.is_err());
        let permit_res =
            tokio::time::timeout(Duration::from_millis(100), batched_permits.acquire_owned())
                .await
                .expect("batched permit must release within 100ms");
        assert!(permit_res.is_ok());
    }

    #[tokio::test]
    async fn split_url_and_scope_snapshot_swap_handle_multibyte_utf8_without_panicking() {
        // Direct regression for UTF-8 char-boundary slicing panic (byte offsets 5, 6, 7, 8).
        for non_ascii in [
            "straße.example",
            "€€€",
            "aaaaß.example",
            "aaaaa€example",
            "日本語.example/path",
            "https://straße.example/v1",
        ] {
            let parsed = split_url_host_port_and_path(non_ascii);
            if non_ascii.starts_with("https://") {
                assert!(parsed.is_some());
            } else {
                assert!(parsed.is_none());
            }
        }

        // End-to-end regression: persisting non-ASCII IDN / currency strings in assets,
        // hypotheses, and work_units then running `scope_snapshot_swap` with a `UrlPrefix`
        // rule MUST NOT panic the single SQLite writer actor thread.
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let store = LodestoneStore::open(StoreConfig::new(
            tmp.path().join("utf8-swap.db"),
            lodestone_core::PodProfile::Small2Gb,
        ))
        .expect("open store");

        let url_rule = ScopeRule {
            rule_id: "r_inc_1".into(),
            kind: AssetKind::UrlPrefix {
                scheme: Some("https".into()),
                host: "app.acme.test".into(),
                port: None,
                path_prefix: "/v1".into(),
            },
            raw_identifier: "https://app.acme.test/v1".into(),
            canonical: "https://app.acme.test/v1".into(),
            is_exclusion: false,
            eligible_for_bounty: true,
            eligible_for_submission: true,
            max_severity: None,
            instruction: None,
        };
        let excluded_url_rule = ScopeRule {
            rule_id: "r_exc_1".into(),
            kind: AssetKind::UrlPrefix {
                scheme: Some("https".into()),
                host: "app.acme.test".into(),
                port: None,
                path_prefix: "/v1/admin".into(),
            },
            raw_identifier: "https://app.acme.test/v1/admin".into(),
            canonical: "https://app.acme.test/v1/admin".into(),
            is_exclusion: true,
            eligible_for_bounty: false,
            eligible_for_submission: false,
            max_severity: None,
            instruction: None,
        };

        let mut prog = ProgramRecord {
            program_id: "hackerone:utf8".into(),
            platform: Platform::HackerOne,
            name: "UTF-8 Swap Test".into(),
            url: "https://hackerone.com/utf8".into(),
            active: true,
            offers_bounty: true,
            managed: true,
            policy: lodestone_core::ProgramPolicy::default(),
            payout_table: lodestone_core::PayoutTable::default(),
            includes: vec![url_rule.clone()],
            excludes: vec![],
            scope_blake3: "s1".into(),
            policy_blake3: "p1".into(),
            fetched_at_unix: 1_700_000_000,
        };
        store
            .scope_snapshot_swap(prog.clone(), vec![], vec![])
            .await
            .expect("initial swap");

        for (idx, val) in ["straße.example", "€€€"].into_iter().enumerate() {
            store
                .upsert_asset(AssetRecord {
                    asset_id: format!("asset_utf8_{idx}"),
                    program_id: prog.program_id.clone(),
                    canonical_value: val.into(),
                    asset_kind: "fqdn".into(),
                    scope_distance: 0,
                    hop_depth: 0,
                    active: true,
                    first_seen_at: 1_700_000_000,
                    last_seen_at: 1_700_000_000,
                    metadata_json: "{}".into(),
                    updated_at: 1_700_000_000,
                })
                .await
                .expect("upsert utf8 asset");
            store
                .upsert_hypothesis(Hypothesis {
                    id: format!("hyp_utf8_{idx}"),
                    program_id: prog.program_id.clone(),
                    target: val.into(),
                    vuln_class: "CWE-79".into(),
                    state: lodestone_core::HypothesisState::Candidate,
                    log_odds: 0.0,
                    probe_budget_remaining: 8,
                    stagnant_probe_streak: 0,
                    seen_action_hashes: std::collections::BTreeSet::new(),
                    parent_hypothesis_ids: vec![],
                    proof_receipt: None,
                    created_at_unix: 1_700_000_000,
                    updated_at_unix: 1_700_000_000,
                })
                .await
                .expect("upsert utf8 hyp");
            store
                .enqueue_work_units(vec![WorkUnit {
                    work_id: format!("wu_utf8_{idx}"),
                    program_id: prog.program_id.clone(),
                    asset_id: val.into(),
                    stage: Stage::HttpTlsFingerprint,
                    priority_score: 10.0,
                    status: WorkUnitStatus::Queued,
                    attempt_count: 0,
                    max_attempts: 3,
                    leased_by: None,
                    lease_expires_at: None,
                    resume_at_unix: None,
                    checkpoint_json: None,
                    created_at_unix: 1_700_000_000,
                    updated_at_unix: 1_700_000_000,
                }])
                .await
                .expect("enqueue utf8 work unit");
        }

        // Trigger scope_snapshot_swap adding an excluded UrlPrefix rule so target_matches_rule
        // evaluates EVERY persisted asset, hypothesis, and work unit.
        prog.excludes.push(excluded_url_rule);
        prog.scope_blake3 = "s2".into();
        prog.fetched_at_unix = 1_700_000_010;
        let swap_res = store
            .scope_snapshot_swap(
                prog.clone(),
                vec![],
                vec!["https://app.acme.test/v1/admin".into()],
            )
            .await
            .expect("scope_snapshot_swap must survive multi-byte UTF-8 targets");
        assert!(!swap_res.snapshot_id.is_empty());

        // Writer actor must still be alive and healthy.
        let loaded = store
            .get_program(&prog.program_id)
            .await
            .expect("actor still alive")
            .expect("program present");
        assert_eq!(loaded.scope_blake3, "s2");
        store.shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn sqlite_u64_counters_saturate_at_i64_max_instead_of_wrapping_to_zero() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let store = LodestoneStore::open(StoreConfig::new(
            tmp.path().join("saturate-u64.db"),
            lodestone_core::PodProfile::Small2Gb,
        ))
        .expect("open store");

        let huge = u64::MAX;
        let expected_sat = i64::MAX as u64;

        // 1. chaos_program_state.last_count
        store
            .swap_chaos_program_state(ChaosProgramState {
                program_id: "p:sat".into(),
                chaos_name: "sat".into(),
                chaos_url: "https://chaos.example/sat.zip".into(),
                etag: None,
                last_modified: None,
                last_updated: "2026-12-30".into(),
                last_count: huge,
                seen_hashes_zblob: vec![],
                updated_at: 100,
            })
            .await
            .expect("swap chaos");
        let chaos = store
            .get_chaos_program_state("p:sat")
            .await
            .expect("get chaos")
            .expect("chaos present");
        assert_eq!(chaos.last_count, expected_sat);

        // 2. stack_cwe_priors.sample_count
        store
            .upsert_stack_cwe_prior(StackCwePrior {
                stack_fingerprint: "nginx:1.25".into(),
                cwe_id: "CWE-639".into(),
                alpha: 2.0,
                beta: 3.0,
                sample_count: huge,
                prior_prob: 0.4,
                metadata_json: "{}".into(),
                updated_at: 100,
            })
            .await
            .expect("upsert prior");
        let priors = store
            .list_stack_cwe_priors("nginx:1.25")
            .await
            .expect("list priors");
        assert_eq!(priors[0].sample_count, expected_sat);

        // 3. latent_prototypes.support_count
        store
            .upsert_latent_prototype(LatentPrototype {
                prototype_id: "proto-sat".into(),
                vuln_class: "CWE-639".into(),
                stack_tag: "rust".into(),
                centroid_blob: vec![0, 1, 2, 3],
                radius: 0.5,
                support_count: huge,
                updated_at: 100,
            })
            .await
            .expect("upsert proto");
        let protos = store
            .list_latent_prototypes(Some("CWE-639"))
            .await
            .expect("list protos");
        assert_eq!(protos[0].support_count, expected_sat);

        // 4 & 5. bandit_shard_stats.pulls (local delta) + bandit_state.pulls (recomputed total)
        store
            .enqueue_bandit_update(BanditShardDelta {
                bandit_key: "arm:sat".into(),
                alpha_delta: 1.0,
                beta_delta: 1.0,
                pulls_delta: huge,
                reward_delta: 1.0,
                lints_a_delta: vec![1.0],
                lints_b_delta: vec![0.5],
                updated_at: 100,
            })
            .await
            .expect("enqueue bandit delta");
        // 6. jepa_checkpoints.step_count
        store
            .enqueue_jepa_checkpoint(JepaCheckpointRecord {
                checkpoint_id: "cp-sat".into(),
                model_version: "v1".into(),
                step_count: huge,
                loss_ema: 0.1,
                crc32: 42,
                weights_zblob: vec![1, 2, 3],
                metrics_json: "{}".into(),
                created_at: 100,
                updated_at: 100,
            })
            .await
            .expect("enqueue jepa");
        store.flush_batched().await.expect("flush");

        let bandit = store
            .get_bandit_state("arm:sat")
            .await
            .expect("get bandit")
            .expect("bandit present");
        assert_eq!(bandit.pulls, expected_sat);

        let cp = store
            .latest_jepa_checkpoint()
            .await
            .expect("get cp")
            .expect("cp present");
        assert_eq!(cp.step_count, expected_sat);

        // 7. crdt_merge_bandit_shard.pulls (remote shard import with > i64::MAX pulls)
        let remote_contrib = BanditShardContribution {
            bandit_key: "arm:sat".into(),
            source_shard: "remote-shard-b".into(),
            alpha: 5.0,
            beta: 2.0,
            pulls: huge,
            reward_sum: 4.0,
            lints_a: vec![1.0],
            lints_b: vec![0.5],
            updated_at: 200,
        };
        let import_rep = store
            .apply_verified_sync_bundle(
                "remote-shard-b".into(),
                1,
                "merkle_sat".into(),
                vec![SyncDeltaRecord::BanditShardStats(remote_contrib)],
            )
            .await
            .expect("import remote bandit shard");
        assert_eq!(import_rep.records_applied, 1);

        let merged_bandit = store
            .get_bandit_state("arm:sat")
            .await
            .expect("get merged bandit")
            .expect("merged bandit present");
        assert_eq!(merged_bandit.pulls, expected_sat);

        store.shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn requeue_backoff_units_moves_only_paused_backoff_and_failed_retryable_for_program() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let store = LodestoneStore::open(StoreConfig::new(
            tmp.path().join("requeue-backoff.db"),
            lodestone_core::PodProfile::Small2Gb,
        ))
        .expect("open store");

        let mk = |id: &str, prog: &str, status: WorkUnitStatus, resume: Option<i64>| WorkUnit {
            work_id: id.into(),
            program_id: prog.into(),
            asset_id: format!("https://{id}.example.test/"),
            stage: Stage::HttpTlsFingerprint,
            priority_score: 50.0,
            status,
            attempt_count: 1,
            max_attempts: 5,
            leased_by: Some("stale-worker".into()),
            lease_expires_at: Some(9_999_999_999),
            resume_at_unix: resume,
            checkpoint_json: None,
            created_at_unix: 100,
            updated_at_unix: 100,
        };

        let mut exhausted_backoff = mk(
            "u_exhausted_backoff",
            "p1",
            WorkUnitStatus::PausedBackoff,
            Some(9_999),
        );
        exhausted_backoff.attempt_count = exhausted_backoff.max_attempts;

        store
            .enqueue_work_units(vec![
                mk(
                    "u_backoff",
                    "p1",
                    WorkUnitStatus::PausedBackoff,
                    Some(9_999),
                ),
                mk(
                    "u_retry",
                    "p1",
                    WorkUnitStatus::FailedRetryable,
                    Some(9_999),
                ),
                exhausted_backoff,
                mk("u_perm", "p1", WorkUnitStatus::FailedPermanent, None),
                mk("u_done", "p1", WorkUnitStatus::Completed, None),
                mk("u_other", "p2", WorkUnitStatus::PausedBackoff, Some(9_999)),
            ])
            .await
            .expect("enqueue");

        let affected = store
            .requeue_backoff_units("p1", 5_000)
            .await
            .expect("requeue");
        assert_eq!(affected, 2);

        for id in ["u_backoff", "u_retry"] {
            let wu = store.get_work_unit(id).await.expect("get").expect("exists");
            assert_eq!(wu.status, WorkUnitStatus::Queued);
            assert_eq!(wu.resume_at_unix, None);
            assert_eq!(wu.leased_by, None);
            assert_eq!(wu.lease_expires_at, None);
            assert_eq!(wu.updated_at_unix, 5_000);
        }
        assert_eq!(
            store
                .get_work_unit("u_exhausted_backoff")
                .await
                .expect("get")
                .expect("exists")
                .status,
            WorkUnitStatus::PausedBackoff,
            "exhausted PausedBackoff unit (attempt_count == max_attempts) must NOT become an un-leasable zombie Queued row"
        );
        assert_eq!(
            store
                .get_work_unit("u_perm")
                .await
                .expect("get")
                .expect("exists")
                .status,
            WorkUnitStatus::FailedPermanent
        );
        assert_eq!(
            store
                .get_work_unit("u_done")
                .await
                .expect("get")
                .expect("exists")
                .status,
            WorkUnitStatus::Completed
        );
        assert_eq!(
            store
                .get_work_unit("u_other")
                .await
                .expect("get")
                .expect("exists")
                .status,
            WorkUnitStatus::PausedBackoff
        );

        store.shutdown().await.expect("shutdown");
    }
}
