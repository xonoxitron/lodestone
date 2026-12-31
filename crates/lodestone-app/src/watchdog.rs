//! Cgroup v2 + Cgroup v1 + `/proc/meminfo` Pod Memory Watchdog (`#14 §6`).
//!
//! Enforces progressive OOM prevention on rented 2 GB / 4 GB / 8 GB pods (`1s` poll):
//! - `< 75%` RAM: [`MemoryPressureLevel::Normal`]
//! - `>= 75%` RAM: [`MemoryPressureLevel::Throttle`] (halves new subprocess concurrency)
//! - `>= 85%` RAM: [`MemoryPressureLevel::PauseAndCheckpoint`] (pauses new spawns + triggers
//!   `store.force_wal_truncate()`)
//! - `>= 92%` RAM: [`MemoryPressureLevel::PreemptLowestEv`] (actively preempts the lowest-EV
//!   running heavy child via cooperative `SIGTERM -> 5s -> SIGKILL` cancellation and re-queues
//!   its `work_unit` from its last checkpoint!)
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`) with mockable [`MemoryReader`] and
//! [`ChildPreemptor`] traits for deterministic testing.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use lodestone_core::now_unix_secs;
use lodestone_store::LodestoneStore;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

/// Soft throttle threshold (`75%` of pod/cgroup RAM limit).
pub const THROTTLE_THRESHOLD_PCT: f64 = 75.0;

/// Pause-spawns + WAL-truncate threshold (`85%` of pod/cgroup RAM limit).
pub const PAUSE_CHECKPOINT_THRESHOLD_PCT: f64 = 85.0;

/// Active lowest-EV heavy child preemption threshold (`92%` of pod/cgroup RAM limit).
pub const PREEMPT_THRESHOLD_PCT: f64 = 92.0;

/// Source of a memory usage reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemorySource {
    /// Linux cgroup v2 (`/sys/fs/cgroup/memory.current` & `memory.max`).
    CgroupV2,
    /// Legacy Linux cgroup v1 (`/sys/fs/cgroup/memory/memory.usage_in_bytes` & `memory.limit_in_bytes`).
    CgroupV1,
    /// Host `/proc/meminfo` (`MemTotal - MemAvailable`), bounded by pod profile limit.
    ProcMeminfo,
    /// Deterministic test mock.
    Mock,
}

/// Instantaneous pod memory reading.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MemoryReading {
    /// Currently used RAM bytes.
    pub used_bytes: u64,
    /// Effective RAM ceiling bytes (`>= 1`).
    pub limit_bytes: u64,
    /// Telemetry source.
    pub source: MemorySource,
}

impl MemoryReading {
    /// Memory utilization percentage in `[0.0, 100.0+]`.
    ///
    /// Fails closed to `100.0` when `limit_bytes == 0` and `used_bytes > 0` (never `NaN`/`Inf`).
    #[must_use]
    pub fn usage_pct(self) -> f64 {
        if self.limit_bytes == 0 {
            return if self.used_bytes == 0 { 0.0 } else { 100.0 };
        }
        let pct = (self.used_bytes as f64 / self.limit_bytes as f64) * 100.0;
        if pct.is_finite() {
            pct.max(0.0)
        } else {
            100.0
        }
    }

    /// Classifies this reading into the progressive [`MemoryPressureLevel`].
    #[must_use]
    pub fn pressure_level(self) -> MemoryPressureLevel {
        let pct = self.usage_pct();
        if pct >= PREEMPT_THRESHOLD_PCT {
            MemoryPressureLevel::PreemptLowestEv
        } else if pct >= PAUSE_CHECKPOINT_THRESHOLD_PCT {
            MemoryPressureLevel::PauseAndCheckpoint
        } else if pct >= THROTTLE_THRESHOLD_PCT {
            MemoryPressureLevel::Throttle
        } else {
            MemoryPressureLevel::Normal
        }
    }
}

/// Progressive pod memory pressure states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPressureLevel {
    /// `< 75%` RAM used: full configured pod concurrency.
    Normal,
    /// `75%..85%` RAM used: throttle new subprocess launches.
    Throttle,
    /// `85%..92%` RAM used: pause new spawns and force SQLite WAL truncation.
    PauseAndCheckpoint,
    /// `>= 92%` RAM used: actively preempt lowest-EV running heavy child and re-queue checkpoint.
    PreemptLowestEv,
}

/// Metadata tracking an active subprocess owned by a leased `WorkUnit`.
#[derive(Debug, Clone)]
pub struct ActiveChildHandle {
    /// Leased `work_units.work_id`.
    pub work_id: String,
    /// Owning program identifier so `EmergencyHaltProgram` cancels in-flight children immediately (`#320 #10`).
    pub program_id: String,
    /// Scheduled priority / EV score (`$/pod-sec`; lowest gets preempted first).
    pub priority_score: f64,
    /// True for memory-heavy stages (`nuclei`, `katana`, `dnsx`, `naabu`, `subfinder`).
    pub is_heavy: bool,
    /// Optional serialized resumable checkpoint to persist upon preemption re-queue.
    pub checkpoint_json: Option<String>,
    /// Cooperative cancellation token triggering `TokioCommandExecutor` `SIGTERM -> 5s -> SIGKILL`.
    pub cancel: CancellationToken,
}

/// Snapshot emitted by [`MemoryWatchdog::evaluate_once`] for telemetry, UI, and tests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WatchdogSnapshot {
    /// Measured memory reading.
    pub reading: MemoryReading,
    /// Usage percentage (`0.0..=100.0+`).
    pub usage_pct: f64,
    /// Computed pressure level.
    pub pressure: MemoryPressureLevel,
    /// Whether new spawns are currently paused (`>= 85%`).
    pub spawns_paused: bool,
    /// Whether concurrency is throttled (`>= 75%`).
    pub throttled: bool,
    /// True if `force_wal_truncate()` was triggered during this tick.
    pub wal_truncated: bool,
    /// Work ID preempted and re-queued during this tick, if any (`>= 92%`).
    pub preempted_work_id: Option<String>,
    /// Number of currently tracked active child processes.
    pub active_children: usize,
    /// UNIX timestamp (seconds) of this evaluation.
    pub evaluated_at_unix: i64,
}

/// Pluggable pod memory reader trait.
pub trait MemoryReader: Send + Sync {
    /// Reads current memory usage and ceiling (falling back to `fallback_limit_mib` when
    /// running outside a memory-limited cgroup).
    fn read_memory(&self, fallback_limit_mib: u64) -> MemoryReading;
}

/// Production Linux reader probing cgroup v2 -> cgroup v1 -> `/proc/meminfo` -> `/proc/self/status`.
#[derive(Debug, Default, Clone, Copy)]
pub struct LinuxCgroupMemoryReader;

impl LinuxCgroupMemoryReader {
    /// Reads current process `VmRSS` in bytes from `/proc/self/status` (used for RSS benchmarks).
    #[must_use]
    pub fn read_self_rss_bytes() -> Option<u64> {
        let content = std::fs::read_to_string("/proc/self/status").ok()?;
        parse_proc_status_vm_rss(&content)
    }
}

/// Parses `VmRSS:` (KiB -> bytes) from `/proc/self/status` text.
#[must_use]
pub fn parse_proc_status_vm_rss(status_text: &str) -> Option<u64> {
    for line in status_text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

/// Parses cgroup v2 `memory.current` and `memory.max` strings into a [`MemoryReading`].
#[must_use]
pub fn parse_cgroup_v2_pair(
    current_raw: &str,
    max_raw: &str,
    fallback_limit_bytes: u64,
) -> Option<MemoryReading> {
    let used_bytes: u64 = current_raw.trim().parse().ok()?;
    let limit_bytes = match max_raw.trim() {
        "max" => fallback_limit_bytes,
        num => {
            let parsed: u64 = num.parse().ok()?;
            if parsed == 0 || parsed >= (1_u64 << 60) {
                fallback_limit_bytes
            } else {
                parsed.min(fallback_limit_bytes)
            }
        }
    };
    Some(MemoryReading {
        used_bytes,
        limit_bytes: limit_bytes.max(1),
        source: MemorySource::CgroupV2,
    })
}

/// Parses cgroup v1 `memory.usage_in_bytes` and `memory.limit_in_bytes`.
#[must_use]
pub fn parse_cgroup_v1_pair(
    usage_raw: &str,
    limit_raw: &str,
    fallback_limit_bytes: u64,
) -> Option<MemoryReading> {
    let used_bytes: u64 = usage_raw.trim().parse().ok()?;
    let parsed_limit: u64 = limit_raw.trim().parse().ok()?;
    let limit_bytes = if parsed_limit == 0 || parsed_limit >= (1_u64 << 60) {
        fallback_limit_bytes
    } else {
        parsed_limit.min(fallback_limit_bytes)
    };
    Some(MemoryReading {
        used_bytes,
        limit_bytes: limit_bytes.max(1),
        source: MemorySource::CgroupV1,
    })
}

/// Parses `/proc/meminfo` (`MemTotal` & `MemAvailable`, falling back to `MemFree` in KiB).
#[must_use]
pub fn parse_proc_meminfo(meminfo_text: &str, fallback_limit_bytes: u64) -> Option<MemoryReading> {
    let mut total_kib: Option<u64> = None;
    let mut avail_kib: Option<u64> = None;
    let mut free_kib: Option<u64> = None;
    for line in meminfo_text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            free_kib = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        }
    }
    let total = total_kib?.saturating_mul(1024);
    if total == 0 {
        return None;
    }
    let avail = avail_kib.or(free_kib)?.saturating_mul(1024);
    let host_used = total.saturating_sub(avail);
    // When running outside a cgroup container on a larger dev host, compare self RSS
    // against fallback_limit_bytes unless host memory pressure itself is critical.
    let self_rss = LinuxCgroupMemoryReader::read_self_rss_bytes().unwrap_or(0);
    let used_bytes = if total > fallback_limit_bytes.saturating_mul(2) && self_rss > 0 {
        self_rss
    } else {
        host_used
    };
    let limit_bytes = total.min(fallback_limit_bytes).max(1);
    Some(MemoryReading {
        used_bytes,
        limit_bytes,
        source: MemorySource::ProcMeminfo,
    })
}

impl LinuxCgroupMemoryReader {
    fn read_memory_from_paths(
        cg2_cur: &Path,
        cg2_max: &Path,
        cg1_cur: &Path,
        cg1_max: &Path,
        proc_meminfo: &Path,
        fallback_limit_mib: u64,
    ) -> MemoryReading {
        let fallback_limit_bytes = fallback_limit_mib.max(128).saturating_mul(1024 * 1024);

        // 1. Cgroup v2
        if let (Ok(cur), Ok(max)) = (
            std::fs::read_to_string(cg2_cur),
            std::fs::read_to_string(cg2_max),
        ) {
            if let Some(reading) = parse_cgroup_v2_pair(&cur, &max, fallback_limit_bytes) {
                return reading;
            }
        }

        // 2. Cgroup v1
        if let (Ok(cur), Ok(max)) = (
            std::fs::read_to_string(cg1_cur),
            std::fs::read_to_string(cg1_max),
        ) {
            if let Some(reading) = parse_cgroup_v1_pair(&cur, &max, fallback_limit_bytes) {
                return reading;
            }
        }

        // 3. /proc/meminfo fallback
        if let Ok(meminfo) = std::fs::read_to_string(proc_meminfo) {
            if let Some(reading) = parse_proc_meminfo(&meminfo, fallback_limit_bytes) {
                return reading;
            }
        }

        MemoryReading {
            used_bytes: Self::read_self_rss_bytes().unwrap_or(0),
            limit_bytes: fallback_limit_bytes,
            source: MemorySource::ProcMeminfo,
        }
    }
}

impl MemoryReader for LinuxCgroupMemoryReader {
    fn read_memory(&self, fallback_limit_mib: u64) -> MemoryReading {
        Self::read_memory_from_paths(
            Path::new("/sys/fs/cgroup/memory.current"),
            Path::new("/sys/fs/cgroup/memory.max"),
            Path::new("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
            Path::new("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
            Path::new("/proc/meminfo"),
            fallback_limit_mib,
        )
    }
}

/// Pluggable child-process preemption hook triggered at `>= 92%` RAM.
#[async_trait]
pub trait ChildPreemptor: Send + Sync {
    /// Preempts `child` cleanly (`CancellationToken` -> `SIGTERM -> 5s -> SIGKILL` in executor).
    async fn preempt(&self, child: &ActiveChildHandle) -> Result<(), String>;
}

/// Safe Rust [`ChildPreemptor`] using [`CancellationToken`] to trigger `TokioCommandExecutor`'s
/// `SIGTERM -> 5s grace -> SIGKILL` termination path with zero `unsafe` code.
#[derive(Debug, Default, Clone, Copy)]
pub struct CancellationChildPreemptor;

#[async_trait]
impl ChildPreemptor for CancellationChildPreemptor {
    async fn preempt(&self, child: &ActiveChildHandle) -> Result<(), String> {
        child.cancel.cancel();
        Ok(())
    }
}

/// Progressive pod memory watchdog monitoring cgroup limits and actively preempting
/// lowest-EV heavy children before the kernel OOMKiller strikes.
pub struct MemoryWatchdog {
    limit_mib: u64,
    poll_interval: Duration,
    reader: Arc<dyn MemoryReader>,
    preemptor: Arc<dyn ChildPreemptor>,
    active_children: Mutex<BTreeMap<String, ActiveChildHandle>>,
    last_snapshot: Mutex<WatchdogSnapshot>,
}

impl std::fmt::Debug for MemoryWatchdog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryWatchdog")
            .field("limit_mib", &self.limit_mib)
            .field("poll_interval", &self.poll_interval)
            .field("active_children", &self.active_children.lock().len())
            .finish()
    }
}

impl MemoryWatchdog {
    /// Constructs a production Linux cgroup/meminfo watchdog for `limit_mib`.
    #[must_use]
    pub fn new(limit_mib: u64, poll_interval: Duration) -> Self {
        Self::with_backends(
            limit_mib,
            poll_interval,
            Arc::new(LinuxCgroupMemoryReader),
            Arc::new(CancellationChildPreemptor),
        )
    }

    /// Constructs a [`MemoryWatchdog`] with explicit [`MemoryReader`] and [`ChildPreemptor`]
    /// (ideal for deterministic 75% / 85% / 92% tests).
    #[must_use]
    pub fn with_backends(
        limit_mib: u64,
        poll_interval: Duration,
        reader: Arc<dyn MemoryReader>,
        preemptor: Arc<dyn ChildPreemptor>,
    ) -> Self {
        let initial = reader.read_memory(limit_mib);
        let pressure = initial.pressure_level();
        let snap = WatchdogSnapshot {
            reading: initial,
            usage_pct: initial.usage_pct(),
            pressure,
            spawns_paused: pressure >= MemoryPressureLevel::PauseAndCheckpoint,
            throttled: pressure >= MemoryPressureLevel::Throttle,
            wal_truncated: false,
            preempted_work_id: None,
            active_children: 0,
            evaluated_at_unix: now_unix_secs(),
        };
        Self {
            limit_mib,
            poll_interval,
            reader,
            preemptor,
            active_children: Mutex::new(BTreeMap::new()),
            last_snapshot: Mutex::new(snap),
        }
    }

    /// Registers an active child handle so the watchdog can preempt the lowest-EV heavy
    /// worker if RAM crosses `92%`.
    pub fn register_child(&self, handle: ActiveChildHandle) {
        self.active_children
            .lock()
            .insert(handle.work_id.clone(), handle);
    }

    /// Unregisters a completed child handle.
    pub fn unregister_child(&self, work_id: &str) {
        self.active_children.lock().remove(work_id);
    }

    /// Immediately cancels every active child process belonging to `program_id`
    /// (invoked by `SteeringAction::EmergencyHaltProgram`, `#320 #10`).
    pub fn cancel_program_children(&self, program_id: &str) -> usize {
        let victims: Vec<ActiveChildHandle> = {
            let mut guard = self.active_children.lock();
            let keys: Vec<String> = guard
                .iter()
                .filter(|(_, h)| h.program_id == program_id)
                .map(|(k, _)| k.clone())
                .collect();
            keys.into_iter()
                .filter_map(|k| guard.remove(&k))
                .collect()
        };
        let count = victims.len();
        for child in victims {
            child.cancel.cancel();
        }
        count
    }

    /// Returns the most recently evaluated [`WatchdogSnapshot`].
    #[must_use]
    pub fn last_snapshot(&self) -> WatchdogSnapshot {
        self.last_snapshot.lock().clone()
    }

    /// Returns the polling interval.
    #[must_use]
    pub const fn poll_interval(&self) -> Duration {
        self.poll_interval
    }

    /// Evaluates current memory pressure once, executing:
    /// - `>= 85%`: `store.force_wal_truncate()`
    /// - `>= 92%`: preempts lowest-EV running heavy child (falling back to lowest-EV child)
    ///   and re-queues its `work_unit` in SQLite from its saved `checkpoint_json`.
    pub async fn evaluate_once(&self, store: Option<&LodestoneStore>) -> WatchdogSnapshot {
        let reading = self.reader.read_memory(self.limit_mib);
        let usage_pct = reading.usage_pct();
        let pressure = reading.pressure_level();
        let throttled = pressure >= MemoryPressureLevel::Throttle;
        let spawns_paused = pressure >= MemoryPressureLevel::PauseAndCheckpoint;
        let mut wal_truncated = false;
        let mut preempted_work_id = None;

        if spawns_paused {
            if let Some(st) = store {
                match st.force_wal_truncate().await {
                    Ok(stats) => {
                        wal_truncated = true;
                        info!(
                            usage_pct,
                            log_frames = stats.log_frames,
                            "watchdog >=85% forced WAL truncate"
                        );
                    }
                    Err(err) => {
                        warn!(usage_pct, error = %err, "watchdog WAL truncate failed");
                    }
                }
            }
        }

        if pressure >= MemoryPressureLevel::PreemptLowestEv {
            let victim = {
                let mut guard = self.active_children.lock();
                // Prefer heavy children first; break ties by lowest EV priority_score.
                let victim_key = guard
                    .values()
                    .filter(|c| c.is_heavy)
                    .min_by(|a, b| a.priority_score.total_cmp(&b.priority_score))
                    .or_else(|| {
                        guard
                            .values()
                            .min_by(|a, b| a.priority_score.total_cmp(&b.priority_score))
                    })
                    .map(|c| c.work_id.clone());
                victim_key.and_then(|k| guard.remove(&k))
            };

            if let Some(child) = victim {
                warn!(
                    work_id = %child.work_id,
                    priority = child.priority_score,
                    usage_pct,
                    "watchdog >=92% preempting lowest-EV child and re-queueing from checkpoint"
                );
                if let Err(err) = self.preemptor.preempt(&child).await {
                    warn!(work_id = %child.work_id, error = %err, "child preemptor returned error");
                }
                if let Some(st) = store {
                    let resume_at = now_unix_secs() + 5;
                    let _ = st
                        .preempt_work_unit(&child.work_id, resume_at, child.checkpoint_json.clone())
                        .await;
                }
                preempted_work_id = Some(child.work_id);
            }
        }

        let active_children = self.active_children.lock().len();
        let snap = WatchdogSnapshot {
            reading,
            usage_pct,
            pressure,
            spawns_paused,
            throttled,
            wal_truncated,
            preempted_work_id,
            active_children,
            evaluated_at_unix: now_unix_secs(),
        };
        *self.last_snapshot.lock() = snap.clone();
        snap
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use lodestone_core::{PodProfile, Stage, WorkUnit, WorkUnitStatus};
    use lodestone_store::StoreConfig;
    use tempfile::tempdir;

    use super::*;

    struct MockMemoryReader {
        used_mib: AtomicU64,
        limit_mib: u64,
    }

    impl MockMemoryReader {
        fn new(used_mib: u64, limit_mib: u64) -> Self {
            Self {
                used_mib: AtomicU64::new(used_mib),
                limit_mib,
            }
        }
        fn set_used_mib(&self, mib: u64) {
            self.used_mib.store(mib, Ordering::SeqCst);
        }
    }

    impl MemoryReader for MockMemoryReader {
        fn read_memory(&self, _fallback_limit_mib: u64) -> MemoryReading {
            MemoryReading {
                used_bytes: self.used_mib.load(Ordering::SeqCst) * 1024 * 1024,
                limit_bytes: self.limit_mib * 1024 * 1024,
                source: MemorySource::Mock,
            }
        }
    }

    struct RecordingPreemptor {
        preempted: Mutex<Vec<String>>,
    }

    #[async_trait]
    impl ChildPreemptor for RecordingPreemptor {
        async fn preempt(&self, child: &ActiveChildHandle) -> Result<(), String> {
            child.cancel.cancel();
            self.preempted.lock().push(child.work_id.clone());
            Ok(())
        }
    }

    #[tokio::test]
    async fn watchdog_transitions_75_85_92_and_preempts_lowest_ev_heavy_child() {
        let dir = tempdir().expect("tempdir");
        let store = LodestoneStore::open(StoreConfig::new(
            dir.path().join("watchdog.db"),
            PodProfile::Small2Gb,
        ))
        .expect("open store");

        let now = now_unix_secs();
        let make_unit = |id: &str, prio: f64| WorkUnit {
            work_id: id.into(),
            program_id: "hackerone:acme".into(),
            asset_id: format!("sub-{id}.acme.test"),
            stage: Stage::TargetedDetection,
            priority_score: prio,
            status: WorkUnitStatus::Queued,
            attempt_count: 0,
            max_attempts: 3,
            leased_by: None,
            lease_expires_at: None,
            resume_at_unix: None,
            checkpoint_json: Some(r#"{"cursor":17}"#.into()),
            created_at_unix: now,
            updated_at_unix: now,
        };
        store
            .enqueue_work_units(vec![make_unit("wk-low", 1.2), make_unit("wk-high", 9.5)])
            .await
            .expect("enqueue");
        let leased_high = store
            .lease_next_work_unit_at("w1", 60, now)
            .await
            .expect("lease1")
            .expect("unit1");
        let leased_low = store
            .lease_next_work_unit_at("w2", 60, now)
            .await
            .expect("lease2")
            .expect("unit2");
        assert_eq!(leased_high.work_id, "wk-high");
        assert_eq!(leased_low.work_id, "wk-low");

        let reader = Arc::new(MockMemoryReader::new(1000, 2048));
        let preemptor = Arc::new(RecordingPreemptor {
            preempted: Mutex::new(Vec::new()),
        });
        let wd = MemoryWatchdog::with_backends(
            2048,
            Duration::from_secs(1),
            reader.clone(),
            preemptor.clone(),
        );

        let cancel_low = CancellationToken::new();
        let cancel_high = CancellationToken::new();
        wd.register_child(ActiveChildHandle {
            work_id: "wk-low".into(),
            program_id: "hackerone:acme".into(),
            priority_score: 1.2,
            is_heavy: true,
            checkpoint_json: Some(r#"{"cursor":17,"preempted":true}"#.into()),
            cancel: cancel_low.clone(),
        });
        wd.register_child(ActiveChildHandle {
            work_id: "wk-high".into(),
            program_id: "hackerone:acme".into(),
            priority_score: 9.5,
            is_heavy: true,
            checkpoint_json: None,
            cancel: cancel_high.clone(),
        });

        // < 75%: Normal
        let s0 = wd.evaluate_once(Some(&store)).await;
        assert_eq!(s0.pressure, MemoryPressureLevel::Normal);
        assert!(!s0.throttled && !s0.spawns_paused && !s0.wal_truncated);

        // 78%: Throttle
        reader.set_used_mib(1600);
        let s1 = wd.evaluate_once(Some(&store)).await;
        assert_eq!(s1.pressure, MemoryPressureLevel::Throttle);
        assert!(s1.throttled && !s1.spawns_paused && !s1.wal_truncated);

        // 87%: Pause + WAL truncate
        reader.set_used_mib(1785);
        let s2 = wd.evaluate_once(Some(&store)).await;
        assert_eq!(s2.pressure, MemoryPressureLevel::PauseAndCheckpoint);
        assert!(s2.throttled && s2.spawns_paused && s2.wal_truncated);
        assert!(s2.preempted_work_id.is_none());

        // 94%: Preempt lowest-EV heavy child (`wk-low`) & re-queue checkpoint
        reader.set_used_mib(1930);
        let s3 = wd.evaluate_once(Some(&store)).await;
        assert_eq!(s3.pressure, MemoryPressureLevel::PreemptLowestEv);
        assert_eq!(s3.preempted_work_id.as_deref(), Some("wk-low"));
        assert!(cancel_low.is_cancelled());
        assert!(!cancel_high.is_cancelled());
        assert_eq!(preemptor.preempted.lock().as_slice(), &["wk-low"]);

        let requeued = store
            .get_work_unit("wk-low")
            .await
            .expect("get")
            .expect("exists");
        assert_eq!(requeued.status, WorkUnitStatus::PausedBackoff);
        assert_eq!(
            requeued.attempt_count, 0,
            "preempt_work_unit must refund attempt_count so OOM preemption never dead-letters"
        );
        assert!(requeued
            .checkpoint_json
            .as_deref()
            .unwrap_or("")
            .contains("preempted"));

        store.shutdown().await.expect("shutdown");
    }

    #[test]
    fn cgroup_and_proc_parsers_handle_v2_v1_and_status() {
        let v2 = parse_cgroup_v2_pair("1073741824\n", "2147483648\n", 4 * 1024 * 1024 * 1024)
            .expect("v2");
        assert_eq!(v2.source, MemorySource::CgroupV2);
        assert!((v2.usage_pct() - 50.0).abs() < 0.01);

        let v2_max = parse_cgroup_v2_pair("536870912", "max", 2 * 1024 * 1024 * 1024).expect("max");
        assert!((v2_max.usage_pct() - 25.0).abs() < 0.01);

        let v2_zero = parse_cgroup_v2_pair("1024", "0", 2048).expect("v2 zero fallback");
        assert_eq!(v2_zero.limit_bytes, 2048);
        assert!(parse_cgroup_v2_pair("bad", "max", 2048).is_none());
        assert!(parse_cgroup_v2_pair("1024", "not-a-num", 2048).is_none());

        let v1 = parse_cgroup_v1_pair("104857600", "209715200", 1024 * 1024 * 1024).expect("v1");
        assert_eq!(v1.source, MemorySource::CgroupV1);
        assert!((v1.usage_pct() - 50.0).abs() < 0.01);

        // Cgroup v1 unlimited kernel sentinels (`9223372036854771712`, `u64::MAX`, `0`)
        let v1_sentinel =
            parse_cgroup_v1_pair("100", "9223372036854771712", 4096).expect("v1 sentinel");
        assert_eq!(v1_sentinel.limit_bytes, 4096);
        let v1_umax =
            parse_cgroup_v1_pair("100", &u64::MAX.to_string(), 4096).expect("v1 u64::MAX");
        assert_eq!(v1_umax.limit_bytes, 4096);
        let v1_zero = parse_cgroup_v1_pair("100", "0", 4096).expect("v1 zero");
        assert_eq!(v1_zero.limit_bytes, 4096);
        assert!(parse_cgroup_v1_pair("nope", "1024", 4096).is_none());

        let rss = parse_proc_status_vm_rss("Name:\tlodestone\nVmRSS:\t   24576 kB\n").expect("rss");
        assert_eq!(rss, 24576 * 1024);
        assert!(parse_proc_status_vm_rss("Name:\tlodestone\n").is_none());

        // /proc/meminfo with MemAvailable, fallback to MemFree, zero MemTotal, missing fields
        let mi_avail = "MemTotal:        1024 kB\nMemAvailable:     256 kB\n";
        let r_avail = parse_proc_meminfo(mi_avail, 2 * 1024 * 1024).expect("meminfo avail");
        assert_eq!(r_avail.source, MemorySource::ProcMeminfo);
        assert_eq!(r_avail.used_bytes, 768 * 1024);

        let mi_free = "MemTotal:        1024 kB\nMemFree:          512 kB\n";
        let r_free = parse_proc_meminfo(mi_free, 2 * 1024 * 1024).expect("meminfo free fallback");
        assert_eq!(r_free.used_bytes, 512 * 1024);

        assert!(parse_proc_meminfo("MemTotal: 0 kB\nMemAvailable: 0 kB\n", 1024).is_none());
        assert!(parse_proc_meminfo("MemTotal: 1024 kB\n", 1024).is_none());
    }

    #[test]
    fn memory_reading_limit_zero_fails_closed_without_nan() {
        let zero_zero = MemoryReading {
            used_bytes: 0,
            limit_bytes: 0,
            source: MemorySource::Mock,
        };
        assert_eq!(zero_zero.usage_pct(), 0.0);
        assert_eq!(zero_zero.pressure_level(), MemoryPressureLevel::Normal);

        let used_zero_limit = MemoryReading {
            used_bytes: 1024,
            limit_bytes: 0,
            source: MemorySource::Mock,
        };
        assert_eq!(used_zero_limit.usage_pct(), 100.0);
        assert_eq!(
            used_zero_limit.pressure_level(),
            MemoryPressureLevel::PreemptLowestEv
        );
    }

    #[tokio::test]
    async fn watchdog_unregister_last_snapshot_and_non_heavy_fallback_victim() {
        let reader = Arc::new(MockMemoryReader::new(1950, 2048));
        let preemptor = Arc::new(RecordingPreemptor {
            preempted: Mutex::new(Vec::new()),
        });
        let wd = MemoryWatchdog::with_backends(
            2048,
            Duration::from_millis(250),
            reader,
            preemptor.clone(),
        );
        assert_eq!(wd.poll_interval(), Duration::from_millis(250));
        assert!(format!("{wd:?}").contains("MemoryWatchdog"));

        let c1 = CancellationToken::new();
        let c2 = CancellationToken::new();
        wd.register_child(ActiveChildHandle {
            work_id: "light-a".into(),
            program_id: "hackerone:acme".into(),
            priority_score: 2.0,
            is_heavy: false,
            checkpoint_json: None,
            cancel: c1.clone(),
        });
        wd.register_child(ActiveChildHandle {
            work_id: "light-b".into(),
            program_id: "hackerone:acme".into(),
            priority_score: 5.0,
            is_heavy: false,
            checkpoint_json: None,
            cancel: c2.clone(),
        });
        wd.unregister_child("light-b");

        let snap = wd.evaluate_once(None).await;
        assert_eq!(snap.preempted_work_id.as_deref(), Some("light-a"));
        assert!(c1.is_cancelled());
        assert!(!c2.is_cancelled());
        assert_eq!(
            wd.last_snapshot().preempted_work_id.as_deref(),
            Some("light-a")
        );
        assert_eq!(preemptor.preempted.lock().as_slice(), &["light-a"]);
    }

    #[tokio::test]
    async fn cancellation_child_preemptor_cancels_active_child_at_92pct() {
        let reader = Arc::new(MockMemoryReader::new(1920, 2048));
        let preemptor = Arc::new(CancellationChildPreemptor);
        let wd = MemoryWatchdog::with_backends(2048, Duration::from_millis(100), reader, preemptor);

        let tok = CancellationToken::new();
        wd.register_child(ActiveChildHandle {
            work_id: "active-nuclei-1".into(),
            program_id: "hackerone:acme".into(),
            priority_score: 1.5,
            is_heavy: true,
            checkpoint_json: Some(r#"{"cursor":7}"#.into()),
            cancel: tok.clone(),
        });
        assert!(!tok.is_cancelled());
        let snap = wd.evaluate_once(None).await;
        assert_eq!(snap.preempted_work_id.as_deref(), Some("active-nuclei-1"));
        assert!(tok.is_cancelled(), "CancellationChildPreemptor must cancel token");
    }

    struct FailingPreemptor;

    #[async_trait]
    impl ChildPreemptor for FailingPreemptor {
        async fn preempt(&self, _child: &ActiveChildHandle) -> Result<(), String> {
            Err("simulated preempt error".to_owned())
        }
    }

    #[tokio::test]
    async fn linux_reader_fallback_tiers_and_cancel_program_children_and_preempt_error() {
        let dir = tempdir().expect("tempdir");
        let missing = dir.path().join("missing");

        // 1. Cgroup v2 path succeeds first.
        let cg2_cur = dir.path().join("cg2.cur");
        let cg2_max = dir.path().join("cg2.max");
        std::fs::write(&cg2_cur, "536870912\n").expect("write");
        std::fs::write(&cg2_max, "1073741824\n").expect("write");
        let r_v2 = LinuxCgroupMemoryReader::read_memory_from_paths(
            &cg2_cur, &cg2_max, &missing, &missing, &missing, 2048,
        );
        assert_eq!(r_v2.source, MemorySource::CgroupV2);

        // 2. Cgroup v1 fallback when v2 is absent.
        let cg1_cur = dir.path().join("cg1.cur");
        let cg1_max = dir.path().join("cg1.max");
        std::fs::write(&cg1_cur, "268435456\n").expect("write");
        std::fs::write(&cg1_max, "1073741824\n").expect("write");
        let r_v1 = LinuxCgroupMemoryReader::read_memory_from_paths(
            &missing, &missing, &cg1_cur, &cg1_max, &missing, 2048,
        );
        assert_eq!(r_v1.source, MemorySource::CgroupV1);

        // 3. /proc/meminfo fallback when both cgroups are absent.
        let meminfo = dir.path().join("meminfo");
        std::fs::write(&meminfo, "MemTotal: 1048576 kB\nMemAvailable: 524288 kB\n").expect("write");
        let r_mi = LinuxCgroupMemoryReader::read_memory_from_paths(
            &missing, &missing, &missing, &missing, &meminfo, 2048,
        );
        assert_eq!(r_mi.source, MemorySource::ProcMeminfo);

        // 4. Final self-RSS fallback when all files are missing.
        let r_rss = LinuxCgroupMemoryReader::read_memory_from_paths(
            &missing, &missing, &missing, &missing, &missing, 2048,
        );
        assert_eq!(r_rss.source, MemorySource::ProcMeminfo);
        assert_eq!(r_rss.limit_bytes, 2048 * 1024 * 1024);

        // 5. cancel_program_children cancels ONLY matching program's children (#320 #10).
        let reader = Arc::new(MockMemoryReader::new(1950, 2048));
        let wd = MemoryWatchdog::with_backends(
            2048,
            Duration::from_millis(100),
            reader,
            Arc::new(FailingPreemptor),
        );
        let tok_a = CancellationToken::new();
        let tok_b = CancellationToken::new();
        wd.register_child(ActiveChildHandle {
            work_id: "w-a".into(),
            program_id: "hackerone:alpha".into(),
            priority_score: 1.0,
            is_heavy: true,
            checkpoint_json: None,
            cancel: tok_a.clone(),
        });
        wd.register_child(ActiveChildHandle {
            work_id: "w-b".into(),
            program_id: "hackerone:beta".into(),
            priority_score: 2.0,
            is_heavy: true,
            checkpoint_json: None,
            cancel: tok_b.clone(),
        });
        assert_eq!(wd.cancel_program_children("hackerone:alpha"), 1);
        assert!(tok_a.is_cancelled());
        assert!(!tok_b.is_cancelled());

        // 6. FailingPreemptor error path logs gracefully and still reports preempted_work_id.
        let snap = wd.evaluate_once(None).await;
        assert_eq!(snap.preempted_work_id.as_deref(), Some("w-b"));
    }
}
