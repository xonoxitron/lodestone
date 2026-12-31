//! Dual-level Generic Cell Rate Algorithm (GCRA) rate limiter and respectful adaptive
//! HTTP `429`/`503` + `Retry-After` backoff controller.
//!
//! Enforces exact fractional requests-per-second (RPS) ceilings simultaneously at the
//! **program** level, **per-host** level, and optional **global pod** level using atomic
//! nanosecond integer arithmetic (zero floating-point drift).

use std::borrow::Cow;
use std::collections::HashMap;
use std::time::{Duration, Instant};

use lodestone_core::{nonce_fence_untrusted, now_unix_secs, Untrusted};
use parking_lot::Mutex;
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

/// Hard upper bound for GCRA burst delay-variation tolerance `tau` (`1e15` ns ≈ 11.57 days).
///
/// Prevents `u64` saturation from collapsing `allow_at = tat - tau` to zero and silently
/// disabling rate limiting under extreme `(rps, burst)` pairs.
pub const MAX_BURST_TOLERANCE_NS: u64 = 1_000_000_000_000_000;

const MAX_EPHEMERAL_BUCKETS: usize = 16_384;
const HARD_EPHEMERAL_BUCKETS: usize = 20_480;
const TARGET_EPHEMERAL_BUCKETS: usize = 12_288;
const SWEEP_OP_INTERVAL: u64 = 1024;

/// Which rate-limit tier denied a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RateLimitTier {
    /// Global pod-wide RPS ceiling.
    Pod,
    /// Program-level policy RPS ceiling (`ProgramPolicy::max_rps`).
    Program,
    /// Per-host RPS ceiling.
    Host,
    /// Per-host adaptive `429`/`503`/`Retry-After` compliance backoff pause.
    Backoff,
}

/// Outcome of a rate-limit or backoff admission check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateLimitDecision {
    /// Request is admitted immediately.
    Allowed,
    /// Request must wait `retry_after` before retrying.
    Denied {
        /// Minimum duration to wait before retry.
        retry_after: Duration,
        /// Which tier triggered the denial.
        tier: RateLimitTier,
    },
}

impl RateLimitDecision {
    /// Returns `true` iff the request was admitted.
    #[must_use]
    pub const fn is_allowed(self) -> bool {
        matches!(self, Self::Allowed)
    }
}

/// Configuration for a single GCRA cell bucket (exact fractional RPS + burst).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GcraQuota {
    /// Allowed requests per second (strictly positive; supports fractions like `0.5` or `2.5`).
    pub rps: f64,
    /// Maximum burst size (`>= 1`). A burst of `1` enforces strict spacing `1 / rps`.
    pub burst: u32,
}

impl GcraQuota {
    /// Constructs a validated [`GcraQuota`], clamping `rps` to a safe positive floor and `burst >= 1`.
    #[must_use]
    pub fn new(rps: f64, burst: u32) -> Self {
        Self {
            rps: sanitize_rps(rps),
            burst: burst.max(1),
        }
    }

    /// Returns a validated copy of this quota even if public fields were mutated directly.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self::new(self.rps, self.burst)
    }

    /// Emission interval `T = 1 / rps` in integer nanoseconds (clamped to valid positive bounds).
    #[must_use]
    pub fn emission_interval_ns(self) -> u64 {
        let safe_rps = sanitize_rps(self.rps);
        let ns = (1_000_000_000.0_f64 / safe_rps).round();
        if ns.is_finite() && ns >= 1.0 {
            (ns as u64).max(1)
        } else {
            1_000_000_000
        }
    }

    /// Delay variation tolerance `tau = (burst - 1) * T` in integer nanoseconds, bounded by
    /// [`MAX_BURST_TOLERANCE_NS`] so `u64` saturation can never disable rate limiting.
    #[must_use]
    pub fn burst_tolerance_ns(self) -> u64 {
        let safe_burst = self.burst.max(1);
        let raw =
            u128::from(safe_burst - 1).saturating_mul(u128::from(self.emission_interval_ns()));
        raw.min(u128::from(MAX_BURST_TOLERANCE_NS)) as u64
    }
}

fn sanitize_rps(rps: f64) -> f64 {
    if rps.is_finite() && rps > 0.0 {
        rps.clamp(0.001, 100_000.0)
    } else {
        1.0
    }
}

#[derive(Debug, Clone, Copy)]
struct GcraBucketState {
    quota: GcraQuota,
    /// Theoretical Arrival Time (nanoseconds since limiter epoch).
    tat_ns: u64,
}

impl GcraBucketState {
    fn new(quota: GcraQuota) -> Self {
        Self {
            quota: quota.sanitized(),
            tat_ns: 0,
        }
    }

    fn with_tat(quota: GcraQuota, tat_ns: u64) -> Self {
        Self {
            quota: quota.sanitized(),
            tat_ns,
        }
    }

    /// Evaluates whether an arrival at `now_ns` is admitted, returning either the updated
    /// `tat_ns` to commit or the wait duration in nanoseconds.
    fn evaluate(&self, now_ns: u64) -> Result<u64, u64> {
        let emission_ns = self.quota.emission_interval_ns();
        let tau_ns = self.quota.burst_tolerance_ns();
        let tat = self.tat_ns.max(now_ns);
        let limit_ns = now_ns.saturating_add(tau_ns);
        if tat > limit_ns {
            Err(tat - limit_ns)
        } else {
            Ok(tat.saturating_add(emission_ns))
        }
    }
}

#[derive(Debug)]
struct DualGcraInner {
    epoch: Instant,
    default_program_quota: GcraQuota,
    default_host_quota: GcraQuota,
    pod_bucket: Option<GcraBucketState>,
    /// Persistent custom program quota overrides (never dropped by idle TAT eviction).
    custom_program_quotas: HashMap<String, GcraQuota>,
    /// Persistent custom host quota overrides (never dropped by idle TAT eviction).
    custom_host_quotas: HashMap<String, GcraQuota>,
    /// Ephemeral per-program TAT state.
    program_tats: HashMap<String, u64>,
    /// Ephemeral per-host TAT state.
    host_tats: HashMap<String, u64>,
    program_ops_since_sweep: u64,
    host_ops_since_sweep: u64,
}

/// Dual-level (program + host, with optional pod cap) Generic Cell Rate Algorithm limiter.
///
/// Admission checks are atomic across all levels: if a request is denied by the host bucket,
/// the program and pod buckets are NOT debited (and vice versa).
#[derive(Debug)]
pub struct DualGcraLimiter {
    inner: Mutex<DualGcraInner>,
}

impl DualGcraLimiter {
    /// Creates a new [`DualGcraLimiter`] with default per-program, per-host, and optional pod quotas.
    #[must_use]
    pub fn new(
        default_program_quota: GcraQuota,
        default_host_quota: GcraQuota,
        pod_quota: Option<GcraQuota>,
    ) -> Self {
        Self::with_epoch(
            Instant::now(),
            default_program_quota,
            default_host_quota,
            pod_quota,
        )
    }

    /// Creates a new [`DualGcraLimiter`] anchored at an explicit monotonic `epoch` (useful for
    /// deterministic unit tests).
    #[must_use]
    pub fn with_epoch(
        epoch: Instant,
        default_program_quota: GcraQuota,
        default_host_quota: GcraQuota,
        pod_quota: Option<GcraQuota>,
    ) -> Self {
        Self {
            inner: Mutex::new(DualGcraInner {
                epoch,
                default_program_quota: default_program_quota.sanitized(),
                default_host_quota: default_host_quota.sanitized(),
                pod_bucket: pod_quota.map(GcraBucketState::new),
                custom_program_quotas: HashMap::new(),
                custom_host_quotas: HashMap::new(),
                program_tats: HashMap::new(),
                host_tats: HashMap::new(),
                program_ops_since_sweep: 0,
                host_ops_since_sweep: 0,
            }),
        }
    }

    /// Overrides the quota for a specific `program_id`.
    ///
    /// Custom quotas are stored separately from ephemeral TAT state so idle eviction never
    /// discards configured policy limits.
    pub fn set_program_quota(&self, program_id: impl Into<String>, quota: GcraQuota) {
        let mut inner = self.inner.lock();
        inner
            .custom_program_quotas
            .insert(program_id.into(), quota.sanitized());
    }

    /// Overrides the quota for a specific normalized `host`.
    ///
    /// Custom quotas are stored separately from ephemeral TAT state so idle eviction never
    /// discards configured host limits.
    pub fn set_host_quota(&self, host: impl Into<String>, quota: GcraQuota) {
        let mut inner = self.inner.lock();
        let norm = normalize_host_key(&host.into());
        inner.custom_host_quotas.insert(norm, quota.sanitized());
    }

    /// Non-blocking check at the current monotonic clock instant.
    #[must_use]
    pub fn check(&self, program_id: &str, host: &str) -> RateLimitDecision {
        self.check_at(Instant::now(), program_id, host)
    }

    /// Deterministic non-blocking check at an explicit monotonic [`Instant`].
    ///
    /// Atomically validates pod, program, and host buckets before committing any TAT update.
    #[must_use]
    pub fn check_at(&self, now: Instant, program_id: &str, host: &str) -> RateLimitDecision {
        let norm_host = normalize_host_cow(host);
        let mut inner = self.inner.lock();
        let now_ns = now
            .saturating_duration_since(inner.epoch)
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64;

        let prog_quota = inner
            .custom_program_quotas
            .get(program_id)
            .copied()
            .unwrap_or(inner.default_program_quota);
        let host_quota = inner
            .custom_host_quotas
            .get(norm_host.as_ref())
            .copied()
            .unwrap_or(inner.default_host_quota);

        let prog_tat = inner.program_tats.get(program_id).copied().unwrap_or(0);
        let host_tat = inner
            .host_tats
            .get(norm_host.as_ref())
            .copied()
            .unwrap_or(0);

        // Evaluate all active tiers before mutating any state.
        let pod_eval = inner.pod_bucket.as_ref().map(|b| b.evaluate(now_ns));
        let prog_eval = GcraBucketState::with_tat(prog_quota, prog_tat).evaluate(now_ns);
        let host_eval = GcraBucketState::with_tat(host_quota, host_tat).evaluate(now_ns);

        let mut worst_wait: Option<(u64, RateLimitTier)> = None;
        if let Some(Err(wait)) = pod_eval {
            worst_wait = Some((wait, RateLimitTier::Pod));
        }
        if let Err(wait) = prog_eval {
            if worst_wait.is_none_or(|(w, _)| wait > w) {
                worst_wait = Some((wait, RateLimitTier::Program));
            }
        }
        if let Err(wait) = host_eval {
            if worst_wait.is_none_or(|(w, _)| wait > w) {
                worst_wait = Some((wait, RateLimitTier::Host));
            }
        }

        if let Some((wait_ns, tier)) = worst_wait {
            return RateLimitDecision::Denied {
                retry_after: Duration::from_nanos(wait_ns.max(1)),
                tier,
            };
        }

        // All tiers passed: commit atomically without unnecessary key allocations on hits.
        if let (Some(bucket), Some(Ok(new_tat))) = (inner.pod_bucket.as_mut(), pod_eval) {
            bucket.tat_ns = new_tat;
        }
        if let Ok(new_tat) = prog_eval {
            if let Some(existing) = inner.program_tats.get_mut(program_id) {
                *existing = new_tat;
            } else {
                inner.program_tats.insert(program_id.to_owned(), new_tat);
            }
            inner.program_ops_since_sweep = inner.program_ops_since_sweep.saturating_add(1);
            let prog_ops = inner.program_ops_since_sweep;
            if should_sweep_ephemeral(inner.program_tats.len(), prog_ops) {
                sweep_ephemeral_tats(&mut inner.program_tats, now_ns);
                inner.program_ops_since_sweep = 0;
            }
        }
        if let Ok(new_tat) = host_eval {
            if let Some(existing) = inner.host_tats.get_mut(norm_host.as_ref()) {
                *existing = new_tat;
            } else {
                inner.host_tats.insert(norm_host.into_owned(), new_tat);
            }
            inner.host_ops_since_sweep = inner.host_ops_since_sweep.saturating_add(1);
            let host_ops = inner.host_ops_since_sweep;
            if should_sweep_ephemeral(inner.host_tats.len(), host_ops) {
                sweep_ephemeral_tats(&mut inner.host_tats, now_ns);
                inner.host_ops_since_sweep = 0;
            }
        }

        RateLimitDecision::Allowed
    }

    /// Asynchronously waits until both program and host buckets admit the request, or until
    /// `cancel` triggers.
    ///
    /// Returns `true` when admitted, or `false` if cancelled before admission.
    pub async fn acquire(&self, program_id: &str, host: &str, cancel: &CancellationToken) -> bool {
        loop {
            match self.check(program_id, host) {
                RateLimitDecision::Allowed => return true,
                RateLimitDecision::Denied { retry_after, .. } => {
                    tokio::select! {
                        () = cancel.cancelled() => return false,
                        () = tokio::time::sleep(retry_after) => {}
                    }
                }
            }
        }
    }
}

/// Configuration parameters for [`BackoffController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackoffConfig {
    /// Initial exponential backoff duration on first `429`/`503` (default `1s`).
    pub base_backoff: Duration,
    /// Maximum exponential backoff cap (default `120s`).
    pub max_backoff: Duration,
    /// Hard ceiling for honoring upstream `Retry-After` headers (default `300s`).
    pub max_retry_after: Duration,
    /// EWMA smoothing factor `alpha in (0, 1]` for throttle rate tracking (default `0.25`).
    pub ewma_alpha: f64,
    /// EWMA threshold above which an additional respectful `1.5x` multiplier applies (default `0.5`).
    pub ewma_pressure_threshold: f64,
    /// Optional fixed jitter fraction in `[0.5, 1.0]` for deterministic tests (`None` = OS CSPRNG).
    pub fixed_jitter_factor: Option<f64>,
}

impl Default for BackoffConfig {
    fn default() -> Self {
        Self {
            base_backoff: Duration::from_secs(1),
            max_backoff: Duration::from_secs(120),
            max_retry_after: Duration::from_secs(300),
            ewma_alpha: 0.25,
            ewma_pressure_threshold: 0.5,
            fixed_jitter_factor: None,
        }
    }
}

/// Per-host snapshot of adaptive backoff telemetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HostBackoffSnapshot {
    /// Exponentially weighted moving average of `429`/`503` throttle signals in `[0.0, 1.0]`.
    pub ewma_throttle_rate: f64,
    /// Consecutive `429`/`503` responses observed without an intervening success.
    pub consecutive_throttles: u32,
    /// Remaining pause duration at the queried instant (`None` if not paused).
    pub remaining_pause: Option<Duration>,
    /// UNIX timestamp (seconds) when the current pause expires (`None` if not paused).
    pub resume_at_unix: Option<i64>,
}

#[derive(Debug, Clone, Copy)]
struct HostBackoffState {
    ewma_throttle_rate: f64,
    consecutive_throttles: u32,
    paused_until: Option<Instant>,
    resume_at_unix: Option<i64>,
}

impl Default for HostBackoffState {
    fn default() -> Self {
        Self {
            ewma_throttle_rate: 0.0,
            consecutive_throttles: 0,
            paused_until: None,
            resume_at_unix: None,
        }
    }
}

#[derive(Debug, Default)]
struct BackoffHostsInner {
    hosts: HashMap<String, HostBackoffState>,
    ops_since_sweep: u64,
}

/// Respectful adaptive per-host backoff controller honoring HTTP `Retry-After`,
/// `429`/`503` EWMA throttle pressure, and exponential backoff with CSPRNG jitter.
#[derive(Debug)]
pub struct BackoffController {
    config: BackoffConfig,
    inner: Mutex<BackoffHostsInner>,
}

impl BackoffController {
    /// Creates a new [`BackoffController`] with the given configuration.
    #[must_use]
    pub fn new(config: BackoffConfig) -> Self {
        Self {
            config,
            inner: Mutex::new(BackoffHostsInner::default()),
        }
    }

    /// Checks whether `host` is currently paused at `now`.
    #[must_use]
    pub fn check_host_at(&self, host: &str, now: Instant) -> RateLimitDecision {
        let norm = normalize_host_cow(host);
        let inner = self.inner.lock();
        if let Some(state) = inner.hosts.get(norm.as_ref()) {
            if let Some(until) = state.paused_until {
                if until > now {
                    return RateLimitDecision::Denied {
                        retry_after: until.saturating_duration_since(now),
                        tier: RateLimitTier::Backoff,
                    };
                }
            }
        }
        RateLimitDecision::Allowed
    }

    /// Records an HTTP status code and optional `Retry-After` header for `host` at `(now, now_unix)`.
    ///
    /// Returns the applied backoff pause duration when `status` is `429` or `503`.
    pub fn record_response_at(
        &self,
        host: &str,
        status_code: u16,
        retry_after_header: Option<&str>,
        now: Instant,
        now_unix: i64,
    ) -> Option<Duration> {
        let norm = normalize_host_cow(host);
        let alpha = if self.config.ewma_alpha.is_finite() {
            self.config.ewma_alpha.clamp(0.01, 1.0)
        } else {
            0.25
        };
        let pressure_threshold = if self.config.ewma_pressure_threshold.is_finite() {
            self.config.ewma_pressure_threshold.clamp(0.0, 1.0)
        } else {
            0.5
        };

        let mut inner = self.inner.lock();
        inner.ops_since_sweep = inner.ops_since_sweep.saturating_add(1);
        if should_sweep_ephemeral(inner.hosts.len(), inner.ops_since_sweep) {
            sweep_backoff_hosts(&mut inner.hosts, now);
            inner.ops_since_sweep = 0;
        }
        let state = if inner.hosts.contains_key(norm.as_ref()) {
            inner.hosts.get_mut(norm.as_ref())
        } else {
            Some(inner.hosts.entry(norm.into_owned()).or_default())
        };
        let state = state?;
        if !state.ewma_throttle_rate.is_finite() {
            state.ewma_throttle_rate = 0.0;
        }

        if status_code == 429 || status_code == 503 {
            state.consecutive_throttles = state.consecutive_throttles.saturating_add(1);
            state.ewma_throttle_rate =
                (alpha * 1.0 + (1.0 - alpha) * state.ewma_throttle_rate).clamp(0.0, 1.0);

            let exp_shift = state.consecutive_throttles.saturating_sub(1).min(12);
            let base_ms = self.config.base_backoff.as_millis() as f64;
            let max_ms = self.config.max_backoff.as_millis() as f64;
            let raw_exp_ms = (base_ms * f64::from(1_u32 << exp_shift)).min(max_ms);

            let pressure_mult = if state.ewma_throttle_rate >= pressure_threshold {
                1.5
            } else {
                1.0
            };

            let jitter = self
                .config
                .fixed_jitter_factor
                .filter(|f| f.is_finite())
                .map(|f| f.clamp(0.5, 1.0))
                .unwrap_or_else(csprng_jitter_factor);

            let computed_ms = (raw_exp_ms * pressure_mult * jitter).min(max_ms).max(1.0);
            let mut pause = Duration::from_millis(computed_ms.round() as u64);

            if let Some(header_val) = retry_after_header {
                if let Some(parsed) = parse_retry_after(header_val, now_unix) {
                    pause = pause.max(parsed).min(self.config.max_retry_after);
                }
            }

            state.paused_until = now.checked_add(pause);
            let pause_secs_i64 = i64::try_from(pause.as_secs().max(1)).unwrap_or(i64::MAX);
            state.resume_at_unix = Some(now_unix.saturating_add(pause_secs_i64));
            Some(pause)
        } else {
            state.consecutive_throttles = 0;
            state.ewma_throttle_rate = ((1.0 - alpha) * state.ewma_throttle_rate).clamp(0.0, 1.0);
            if state.paused_until.is_some_and(|until| until <= now) {
                state.paused_until = None;
                state.resume_at_unix = None;
            }
            None
        }
    }

    /// Convenience wrapper using the current system & monotonic clocks.
    pub fn record_response(
        &self,
        host: &str,
        status_code: u16,
        retry_after_header: Option<&str>,
    ) -> Option<Duration> {
        self.record_response_at(
            host,
            status_code,
            retry_after_header,
            Instant::now(),
            now_unix_secs(),
        )
    }

    /// Returns telemetry for `host` at `now`.
    #[must_use]
    pub fn snapshot_at(&self, host: &str, now: Instant) -> HostBackoffSnapshot {
        let norm = normalize_host_cow(host);
        let inner = self.inner.lock();
        let state = inner.hosts.get(norm.as_ref()).copied().unwrap_or_default();
        let remaining_pause = state
            .paused_until
            .filter(|&until| until > now)
            .map(|until| until.saturating_duration_since(now));
        HostBackoffSnapshot {
            ewma_throttle_rate: state.ewma_throttle_rate,
            consecutive_throttles: state.consecutive_throttles,
            remaining_pause,
            resume_at_unix: remaining_pause.and(state.resume_at_unix),
        }
    }

    /// Clears adaptive backoff pause, consecutive throttle count, and EWMA pressure state for a
    /// single normalized `host`.
    pub fn reset_host(&self, host: &str) {
        let norm = normalize_host_cow(host);
        let mut inner = self.inner.lock();
        inner.hosts.remove(norm.as_ref());
    }

    /// Clears adaptive backoff state for every host yielded by `hosts` without affecting other
    /// hosts or programs.
    pub fn reset_hosts<'a, I>(&self, hosts: I)
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut inner = self.inner.lock();
        for host in hosts {
            let norm = normalize_host_cow(host);
            inner.hosts.remove(norm.as_ref());
        }
    }
}

/// Combined dual-level GCRA limiter and adaptive backoff controller for egress compliance.
#[derive(Debug)]
pub struct EgressRateController {
    /// Dual-level (program + host + pod) GCRA rate limiter.
    pub gcra: DualGcraLimiter,
    /// Per-host respectful adaptive backoff controller.
    pub backoff: BackoffController,
}

impl EgressRateController {
    /// Constructs a new [`EgressRateController`].
    #[must_use]
    pub fn new(gcra: DualGcraLimiter, backoff: BackoffController) -> Self {
        Self { gcra, backoff }
    }

    /// Checks backoff FIRST (without burning GCRA tokens if paused), then checks dual-level GCRA.
    #[must_use]
    pub fn check_at(&self, now: Instant, program_id: &str, host: &str) -> RateLimitDecision {
        if let denied @ RateLimitDecision::Denied { .. } = self.backoff.check_host_at(host, now) {
            return denied;
        }
        self.gcra.check_at(now, program_id, host)
    }

    /// Checks backoff and dual-level GCRA at the current monotonic instant.
    #[must_use]
    pub fn check(&self, program_id: &str, host: &str) -> RateLimitDecision {
        self.check_at(Instant::now(), program_id, host)
    }

    /// Clears adaptive backoff state for a single normalized `host`.
    pub fn reset_host_backoff(&self, host: &str) {
        self.backoff.reset_host(host);
    }

    /// Clears adaptive backoff state for every host yielded by `hosts`.
    pub fn reset_hosts_backoff<'a, I>(&self, hosts: I)
    where
        I: IntoIterator<Item = &'a str>,
    {
        self.backoff.reset_hosts(hosts);
    }
}

/// Parses an RFC 9110 §10.2.3 `Retry-After` header value into a [`Duration`].
///
/// Supports both integer `delay-seconds` (e.g. `"120"`) and IMF-fixdate HTTP-date strings
/// (e.g. `"Wed, 21 Oct 2026 07:28:00 GMT"`).
#[must_use]
pub fn parse_retry_after(value: &str, now_unix: i64) -> Option<Duration> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        let secs = trimmed.parse::<u64>().ok()?;
        return Some(Duration::from_secs(secs));
    }
    let target_unix = parse_imf_fixdate_unix(trimmed)?;
    let delta = target_unix.saturating_sub(now_unix).max(0) as u64;
    Some(Duration::from_secs(delta))
}

fn parse_imf_fixdate_unix(input: &str) -> Option<i64> {
    // Format: "Wed, 21 Oct 2015 07:28:00 GMT" (RFC 9110 §5.6.7 IMF-fixdate)
    let (_, rest) = input.split_once(',')?;
    let parts: Vec<&str> = rest.split_whitespace().collect();
    if parts.len() != 5 || !parts[4].eq_ignore_ascii_case("GMT") {
        return None;
    }
    if !is_ascii_digits(parts[0]) || parts[0].len() > 2 {
        return None;
    }
    let day: u32 = parts[0].parse().ok()?;
    let month: u32 = match parts[1].to_ascii_lowercase().as_str() {
        "jan" => 1,
        "feb" => 2,
        "mar" => 3,
        "apr" => 4,
        "may" => 5,
        "jun" => 6,
        "jul" => 7,
        "aug" => 8,
        "sep" => 9,
        "oct" => 10,
        "nov" => 11,
        "dec" => 12,
        _ => return None,
    };
    // Enforce RFC 9110 4-digit year in [1970, 9999] BEFORE calling `days_from_civil`
    // so adversarial years can never trigger arithmetic overflow or wraparound.
    if parts[2].len() != 4 || !is_ascii_digits(parts[2]) {
        return None;
    }
    let year: i64 = parts[2].parse().ok()?;
    if !(1970..=9999).contains(&year) {
        return None;
    }
    let hms: Vec<&str> = parts[3].split(':').collect();
    if hms.len() != 3 || !hms.iter().all(|p| p.len() == 2 && is_ascii_digits(p)) {
        return None;
    }
    let hour: u32 = hms[0].parse().ok()?;
    let min: u32 = hms[1].parse().ok()?;
    let sec: u32 = hms[2].parse().ok()?;
    let dim = days_in_month(year, month);
    if day == 0 || day > dim || hour > 23 || min > 59 || sec > 60 {
        return None;
    }
    let days = days_from_civil(year, month, day);
    let total = days
        .checked_mul(86_400)?
        .checked_add(i64::from(hour) * 3600)?
        .checked_add(i64::from(min) * 60)?
        .checked_add(i64::from(sec.min(59)))?;
    Some(total)
}

fn is_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

const fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

const fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

const fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

fn should_sweep_ephemeral(len: usize, ops_since_sweep: u64) -> bool {
    len >= HARD_EPHEMERAL_BUCKETS
        || (len > MAX_EPHEMERAL_BUCKETS && ops_since_sweep >= SWEEP_OP_INTERVAL)
}

fn sweep_ephemeral_tats(map: &mut HashMap<String, u64>, now_ns: u64) {
    map.retain(|_, tat| *tat > now_ns);
    if map.len() > MAX_EPHEMERAL_BUCKETS {
        let mut tats: Vec<u64> = map.values().copied().collect();
        let drop_count = tats.len().saturating_sub(TARGET_EPHEMERAL_BUCKETS);
        if drop_count > 0 && drop_count < tats.len() {
            let (_, threshold, _) = tats.select_nth_unstable(drop_count);
            let cutoff = *threshold;
            map.retain(|_, tat| *tat >= cutoff);
            if map.len() > TARGET_EPHEMERAL_BUCKETS {
                let overflow = map.len() - TARGET_EPHEMERAL_BUCKETS;
                let tied_victims: Vec<String> = map
                    .iter()
                    .filter(|&(_, tat)| *tat == cutoff)
                    .map(|(k, _)| k.clone())
                    .take(overflow)
                    .collect();
                for k in tied_victims {
                    map.remove(&k);
                }
            }
            if map.len() > MAX_EPHEMERAL_BUCKETS {
                let overflow = map.len() - TARGET_EPHEMERAL_BUCKETS;
                let victims: Vec<String> = map.keys().take(overflow).cloned().collect();
                for k in victims {
                    map.remove(&k);
                }
            }
        }
    }
}

fn sweep_backoff_hosts(map: &mut HashMap<String, HostBackoffState>, now: Instant) {
    map.retain(|_, s| s.paused_until.is_some_and(|u| u > now) || s.ewma_throttle_rate >= 0.01);
    if map.len() > MAX_EPHEMERAL_BUCKETS {
        // Evict non-paused lowest-EWMA entries first to bound memory cleanly without O(N) thrashing.
        let mut scored: Vec<(bool, u64, String)> = map
            .iter()
            .map(|(k, s)| {
                let active_pause = s.paused_until.is_some_and(|u| u > now);
                let ewma_key = (s.ewma_throttle_rate.clamp(0.0, 1.0) * 1_000_000.0) as u64;
                (active_pause, ewma_key, k.clone())
            })
            .collect();
        let drop_count = scored.len().saturating_sub(TARGET_EPHEMERAL_BUCKETS);
        if drop_count > 0 && drop_count < scored.len() {
            scored.select_nth_unstable_by(drop_count, |a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            for (_, _, key) in scored.into_iter().take(drop_count) {
                map.remove(&key);
            }
        }
    }
}

fn normalize_host_key(host: &str) -> String {
    host.trim().trim_end_matches('.').to_ascii_lowercase()
}

fn normalize_host_cow(host: &str) -> Cow<'_, str> {
    let trimmed = host.trim().trim_end_matches('.');
    if trimmed.bytes().all(|b| !b.is_ascii_uppercase()) {
        Cow::Borrowed(trimmed)
    } else {
        Cow::Owned(trimmed.to_ascii_lowercase())
    }
}

/// Generates a uniform jitter multiplier in `[0.5, 1.0]` backed directly by OS CSPRNG.
fn csprng_jitter_factor() -> f64 {
    if let Some(sample) = read_os_csprng_u64() {
        let unit = (sample as f64) / (u64::MAX as f64);
        return 0.5 + 0.5 * unit;
    }
    let raw = Untrusted::new(String::new(), "gcra_jitter_csprng", now_unix_secs());
    let decl = raw.declassify_with(|s| s);
    let (nonce_hex, fenced) = nonce_fence_untrusted(&decl);
    let nonce_hex = Zeroizing::new(nonce_hex);
    let _fenced = Zeroizing::new(fenced);
    let sample = nonce_hex
        .get(..16)
        .and_then(|s| u64::from_str_radix(s, 16).ok())
        .unwrap_or(0);
    let unit = (sample as f64) / (u64::MAX as f64);
    0.5 + 0.5 * unit
}

fn read_os_csprng_u64() -> Option<u64> {
    #[cfg(unix)]
    {
        use std::io::Read;
        let mut f = std::fs::File::open("/dev/urandom").ok()?;
        let mut buf = Zeroizing::new([0_u8; 8]);
        f.read_exact(&mut *buf).ok()?;
        Some(u64::from_le_bytes(*buf))
    }
    #[cfg(not(unix))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_gcra_enforces_exact_fractional_rps_and_atomic_buckets() {
        let t0 = Instant::now();
        // Program allows 2.5 RPS (400ms spacing, burst 1); Host allows 0.5 RPS (2000ms spacing, burst 1).
        let limiter =
            DualGcraLimiter::with_epoch(t0, GcraQuota::new(2.5, 1), GcraQuota::new(0.5, 1), None);

        // Request 1 to host-a at t0 succeeds.
        assert_eq!(
            limiter.check_at(t0, "prog1", "a.example.com"),
            RateLimitDecision::Allowed
        );

        // At t0 + 500ms, program bucket (400ms) is ready, but host-a (2000ms) denies with ~1500ms wait.
        // Importantly, this denial must NOT debit prog1's bucket!
        match limiter.check_at(t0 + Duration::from_millis(500), "prog1", "a.example.com") {
            RateLimitDecision::Denied { retry_after, tier } => {
                assert_eq!(tier, RateLimitTier::Host);
                assert_eq!(retry_after, Duration::from_millis(1500));
            }
            RateLimitDecision::Allowed => panic!("host-a should be rate limited"),
        }

        // Immediately at t0 + 500ms, host-b succeeds because prog1 was NOT debited by the rejected host-a call.
        assert_eq!(
            limiter.check_at(t0 + Duration::from_millis(500), "prog1", "b.example.com"),
            RateLimitDecision::Allowed
        );

        // At t0 + 700ms, host-c is blocked by prog1 (next program slot at t0 + 500ms + 400ms = 900ms).
        match limiter.check_at(t0 + Duration::from_millis(700), "prog1", "c.example.com") {
            RateLimitDecision::Denied { retry_after, tier } => {
                assert_eq!(tier, RateLimitTier::Program);
                assert_eq!(retry_after, Duration::from_millis(200));
            }
            RateLimitDecision::Allowed => panic!("prog1 should be rate limited"),
        }

        // At t0 + 2000ms, host-a is allowed again.
        assert_eq!(
            limiter.check_at(t0 + Duration::from_millis(2000), "prog1", "a.example.com"),
            RateLimitDecision::Allowed
        );
    }

    #[test]
    fn backoff_honors_retry_after_ewma_and_exponential_jitter() {
        let t0 = Instant::now();
        let now_unix = 1_760_000_000_i64;
        let ctrl = BackoffController::new(BackoffConfig {
            base_backoff: Duration::from_secs(2),
            max_backoff: Duration::from_secs(60),
            max_retry_after: Duration::from_secs(180),
            ewma_alpha: 0.5,
            ewma_pressure_threshold: 0.5,
            fixed_jitter_factor: Some(1.0),
        });

        // First 429 without Retry-After: EWMA becomes 0.5 (>= threshold => 1.5x pressure) => 2s * 1.5 = 3s.
        let p1 = ctrl
            .record_response_at("api.example.com", 429, None, t0, now_unix)
            .expect("pause");
        assert_eq!(p1, Duration::from_secs(3));
        assert!(matches!(
            ctrl.check_host_at("api.example.com", t0 + Duration::from_secs(1)),
            RateLimitDecision::Denied {
                tier: RateLimitTier::Backoff,
                ..
            }
        ));

        // Second 503 WITH explicit Retry-After: 45 seconds overrides smaller exponential backoff.
        let p2 = ctrl
            .record_response_at(
                "api.example.com",
                503,
                Some("45"),
                t0 + Duration::from_secs(4),
                now_unix + 4,
            )
            .expect("pause");
        assert_eq!(p2, Duration::from_secs(45));

        let snap = ctrl.snapshot_at("api.example.com", t0 + Duration::from_secs(10));
        assert_eq!(snap.consecutive_throttles, 2);
        assert!(snap.ewma_throttle_rate >= 0.75);
        assert!(snap.remaining_pause.is_some());

        // Recovery on 200 resets consecutive streak and decays EWMA.
        let p3 = ctrl.record_response_at(
            "api.example.com",
            200,
            None,
            t0 + Duration::from_secs(60),
            now_unix + 60,
        );
        assert!(p3.is_none());
        let recovered = ctrl.snapshot_at("api.example.com", t0 + Duration::from_secs(60));
        assert_eq!(recovered.consecutive_throttles, 0);
        assert!(recovered.ewma_throttle_rate < snap.ewma_throttle_rate);
    }

    #[test]
    fn parse_retry_after_handles_delta_and_http_date() {
        assert_eq!(
            parse_retry_after("120", 1_700_000_000),
            Some(Duration::from_secs(120))
        );
        // 2026-12-30T12:00:00Z = 1798632000
        let base = parse_imf_fixdate_unix("Wed, 30 Dec 2026 12:00:00 GMT").expect("valid date");
        assert_eq!(
            parse_retry_after("Wed, 30 Dec 2026 12:01:30 GMT", base),
            Some(Duration::from_secs(90))
        );
        assert_eq!(parse_retry_after("not-a-date", base), None);
    }

    #[test]
    fn parse_retry_after_rejects_extreme_years_without_overflow_panic() {
        let now = 1_760_000_000_i64;
        // Adversarial huge/negative/out-of-range years must return None and NEVER panic.
        for header in [
            "Wed, 21 Oct 100000000000000000 07:28:00 GMT",
            "Wed, 01 Jan 999999999999999999 00:00:00 GMT",
            "Wed, 01 Jan 9223372036854775807 00:00:00 GMT",
            "Wed, 01 Jan -9223372036854775808 00:00:00 GMT",
            "Wed, 01 Jan 0000 00:00:00 GMT",
            "Wed, 01 Jan 1969 23:59:59 GMT",
            "Wed, 01 Jan 10000 00:00:00 GMT",
            "Wed, 29 Feb 2025 00:00:00 GMT",
            "Wed, +21 Oct 2026 07:28:00 GMT",
            "Wed, 21 Oct +2026 07:28:00 GMT",
            "",
            "   ",
            "99999999999999999999999999999",
        ] {
            assert_eq!(
                parse_retry_after(header, now),
                None,
                "adversarial Retry-After `{header}` must be rejected"
            );
        }
        // Valid leap day & RFC 9110 upper year boundary succeed cleanly.
        assert!(parse_imf_fixdate_unix("Thu, 29 Feb 2024 12:00:00 GMT").is_some());
        assert!(parse_imf_fixdate_unix("Fri, 31 Dec 9999 23:59:59 GMT").is_some());
        assert!(parse_imf_fixdate_unix("Thu, 01 Jan 1970 00:00:00 GMT").is_some());
    }

    #[test]
    fn gcra_quota_prevents_u64_saturation_bypass_and_sanitizes_direct_fields() {
        // Direct struct literal with invalid zero/NaN/negative values must still enforce safe spacing.
        let zero_q = GcraQuota { rps: 0.0, burst: 0 };
        assert_eq!(zero_q.emission_interval_ns(), 1_000_000_000);
        assert_eq!(zero_q.burst_tolerance_ns(), 0);

        let nan_q = GcraQuota {
            rps: f64::NAN,
            burst: 2,
        };
        assert_eq!(nan_q.emission_interval_ns(), 1_000_000_000);
        assert_eq!(nan_q.burst_tolerance_ns(), 1_000_000_000);

        // Extreme `(0.001 rps, u32::MAX burst)` must clamp tau <= MAX_BURST_TOLERANCE_NS (no u64::MAX bypass).
        let huge_burst = GcraQuota::new(0.001, u32::MAX);
        assert_eq!(huge_burst.burst_tolerance_ns(), MAX_BURST_TOLERANCE_NS);

        let t0 = Instant::now();
        let limiter = DualGcraLimiter::with_epoch(
            t0,
            GcraQuota::new(100.0, 100),
            GcraQuota { rps: 0.0, burst: 0 },
            None,
        );
        assert_eq!(
            limiter.check_at(t0, "p1", "host.test"),
            RateLimitDecision::Allowed
        );
        assert!(matches!(
            limiter.check_at(t0 + Duration::from_millis(100), "p1", "host.test"),
            RateLimitDecision::Denied {
                tier: RateLimitTier::Host,
                ..
            }
        ));
    }

    #[test]
    fn dual_gcra_preserves_custom_quotas_across_ephemeral_eviction_and_enforces_pod_tier() {
        let t0 = Instant::now();
        let limiter = DualGcraLimiter::with_epoch(
            t0,
            GcraQuota::new(100_000.0, 100_000),
            GcraQuota::new(100_000.0, 100_000),
            None,
        );
        // Configure strict custom host & program quotas (0.5 RPS, burst 1 => 2s spacing).
        limiter.set_host_quota("VIP.Example.Test.", GcraQuota::new(0.5, 1));
        limiter.set_program_quota("prog-strict", GcraQuota::new(0.5, 1));

        // Flood >HARD_EPHEMERAL_BUCKETS distinct hosts to force multiple eviction sweeps.
        let t1 = t0 + Duration::from_secs(10);
        for i in 0..21_000 {
            let host = format!("ephemeral-{i}.example.test");
            let _ = limiter.check_at(t1, "prog-bulk", &host);
        }

        // Custom host quota MUST still be enforced even though VIP host was idle during eviction!
        let t2 = t1 + Duration::from_secs(5);
        assert_eq!(
            limiter.check_at(t2, "prog-bulk", "vip.example.test"),
            RateLimitDecision::Allowed
        );
        match limiter.check_at(
            t2 + Duration::from_millis(500),
            "prog-bulk",
            "vip.example.test",
        ) {
            RateLimitDecision::Denied { tier, retry_after } => {
                assert_eq!(tier, RateLimitTier::Host);
                assert_eq!(retry_after, Duration::from_millis(1500));
            }
            RateLimitDecision::Allowed => panic!("custom host quota was evicted"),
        }

        // Custom program quota MUST still be enforced too!
        assert_eq!(
            limiter.check_at(t2, "prog-strict", "other-a.test"),
            RateLimitDecision::Allowed
        );
        assert!(matches!(
            limiter.check_at(
                t2 + Duration::from_millis(200),
                "prog-strict",
                "other-b.test"
            ),
            RateLimitDecision::Denied {
                tier: RateLimitTier::Program,
                ..
            }
        ));

        // Verify Pod tier enforcement when pod quota is tighter than program/host.
        let pod_limiter = DualGcraLimiter::with_epoch(
            t0,
            GcraQuota::new(100.0, 10),
            GcraQuota::new(100.0, 10),
            Some(GcraQuota::new(1.0, 1)),
        );
        assert_eq!(
            pod_limiter.check_at(t0, "p1", "a.test"),
            RateLimitDecision::Allowed
        );
        assert!(matches!(
            pod_limiter.check_at(t0 + Duration::from_millis(100), "p2", "b.test"),
            RateLimitDecision::Denied {
                tier: RateLimitTier::Pod,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn dual_gcra_acquire_admits_and_respects_cancellation_and_check_wrapper() {
        let limiter = DualGcraLimiter::new(GcraQuota::new(50.0, 1), GcraQuota::new(50.0, 1), None);
        assert_eq!(limiter.check("p1", "h1.test"), RateLimitDecision::Allowed);
        let cancel = CancellationToken::new();
        assert!(limiter.acquire("p1", "h1.test", &cancel).await);

        let slow = DualGcraLimiter::new(GcraQuota::new(0.1, 1), GcraQuota::new(0.1, 1), None);
        assert!(slow.check("p1", "h2.test").is_allowed());
        let cancel2 = CancellationToken::new();
        let trigger = cancel2.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(30)).await;
            trigger.cancel();
        });
        assert!(!slow.acquire("p1", "h2.test", &cancel2).await);
    }

    #[test]
    fn backoff_handles_nan_config_huge_retry_after_and_egress_controller_priority() {
        let t0 = Instant::now();
        let ctrl = BackoffController::new(BackoffConfig {
            base_backoff: Duration::from_secs(2),
            max_backoff: Duration::from_secs(60),
            max_retry_after: Duration::from_secs(u64::MAX),
            ewma_alpha: f64::NAN,
            ewma_pressure_threshold: f64::NAN,
            fixed_jitter_factor: Some(f64::NAN),
        });
        // NaN jitter/alpha must fall back cleanly (never 1ms collapse or NaN EWMA).
        let p1 = ctrl
            .record_response_at("api.test", 429, None, t0, 1_760_000_000)
            .expect("pause");
        assert!(p1 >= Duration::from_secs(1));
        let snap1 = ctrl.snapshot_at("api.test", t0);
        assert!(snap1.ewma_throttle_rate.is_finite() && snap1.ewma_throttle_rate > 0.0);

        // Huge Retry-After seconds with max_retry_after = u64::MAX must NOT panic on Instant add
        // or wrap resume_at_unix negative.
        let p_huge = ctrl
            .record_response_at(
                "huge.test",
                429,
                Some("18446744073709551615"),
                t0,
                1_760_000_000,
            )
            .expect("huge pause");
        assert_eq!(p_huge, Duration::from_secs(u64::MAX));

        // EgressRateController checks backoff FIRST without burning GCRA tokens.
        let egress = EgressRateController::new(
            DualGcraLimiter::with_epoch(t0, GcraQuota::new(1.0, 1), GcraQuota::new(1.0, 1), None),
            BackoffController::new(BackoffConfig {
                fixed_jitter_factor: Some(1.0),
                ..BackoffConfig::default()
            }),
        );
        let _ =
            egress
                .backoff
                .record_response_at("paused.test", 429, Some("10"), t0, 1_760_000_000);
        assert!(matches!(
            egress.check_at(t0 + Duration::from_secs(1), "p1", "paused.test"),
            RateLimitDecision::Denied {
                tier: RateLimitTier::Backoff,
                ..
            }
        ));
        // Program bucket was NOT debited by the backoff rejection -> another host is allowed immediately!
        assert_eq!(
            egress.check_at(t0 + Duration::from_secs(1), "p1", "other.test"),
            RateLimitDecision::Allowed
        );
        assert_eq!(egress.check("p2", "live.test"), RateLimitDecision::Allowed);
    }

    #[test]
    fn gcra_quota_clamps_non_finite_negative_and_fractional_bounds() {
        assert_eq!(GcraQuota::new(f64::INFINITY, 1).rps, 1.0);
        assert_eq!(GcraQuota::new(-5.0, 0).burst, 1);
        assert_eq!(GcraQuota::new(0.000_001, 2).rps, 0.001);
        assert_eq!(GcraQuota::new(999_999.0, 5).rps, 100_000.0);
        assert_eq!(GcraQuota::new(0.5, 3).burst_tolerance_ns(), 4_000_000_000);
    }

    #[test]
    fn backoff_controller_wrapper_and_over_16384_host_eviction_bound() {
        let t0 = Instant::now();
        let ctrl = BackoffController::new(BackoffConfig {
            fixed_jitter_factor: Some(1.0),
            ..BackoffConfig::default()
        });
        assert!(ctrl
            .record_response("live.example.test", 429, Some("2"))
            .is_some());
        assert!(ctrl
            .record_response("live.example.test", 200, None)
            .is_none());

        // Populate >HARD_EPHEMERAL_BUCKETS hosts and ensure map stays bounded cleanly.
        for i in 0..21_000 {
            let h = format!("bhost-{i}.example.test");
            let _ = ctrl.record_response_at(&h, 429, Some("1"), t0, 1_760_000_000);
        }
        let len_after = ctrl.inner.lock().hosts.len();
        assert!(len_after <= HARD_EPHEMERAL_BUCKETS);
    }

    #[test]
    fn parse_retry_after_handles_all_months_leap_second_and_past_dates() {
        let months = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ];
        for m in months {
            let hdr = format!("Mon, 15 {m} 2027 12:30:60 GMT");
            assert!(
                parse_imf_fixdate_unix(&hdr).is_some(),
                "month `{m}` failed to parse"
            );
        }
        // Past date clamps to 0s wait (not negative wrap).
        assert_eq!(
            parse_retry_after("Thu, 01 Jan 1970 00:00:00 GMT", 1_760_000_000),
            Some(Duration::ZERO)
        );
    }

    #[test]
    fn backoff_controller_reset_host_and_reset_hosts_clear_only_targeted_hosts() {
        let t0 = Instant::now();
        let egress = EgressRateController::new(
            DualGcraLimiter::with_epoch(t0, GcraQuota::new(10.0, 5), GcraQuota::new(10.0, 5), None),
            BackoffController::new(BackoffConfig {
                fixed_jitter_factor: Some(1.0),
                ..BackoffConfig::default()
            }),
        );

        let _ =
            egress
                .backoff
                .record_response_at("API.ACME.TEST.", 429, Some("60"), t0, 1_760_000_000);
        let _ =
            egress
                .backoff
                .record_response_at("auth.acme.test", 503, Some("60"), t0, 1_760_000_000);
        let _ = egress.backoff.record_response_at(
            "other.corp.test",
            429,
            Some("60"),
            t0,
            1_760_000_000,
        );

        assert!(matches!(
            egress.check_at(t0, "p1", "api.acme.test"),
            RateLimitDecision::Denied {
                tier: RateLimitTier::Backoff,
                ..
            }
        ));
        assert!(matches!(
            egress.check_at(t0, "p1", "auth.acme.test"),
            RateLimitDecision::Denied {
                tier: RateLimitTier::Backoff,
                ..
            }
        ));

        // Reset single host with case/trailing-dot normalization.
        egress.reset_host_backoff("api.acme.test");
        assert_eq!(
            egress.check_at(t0, "p1", "api.acme.test"),
            RateLimitDecision::Allowed
        );
        let snap_cleared = egress.backoff.snapshot_at("api.acme.test", t0);
        assert_eq!(snap_cleared.consecutive_throttles, 0);
        assert_eq!(snap_cleared.ewma_throttle_rate, 0.0);
        assert!(snap_cleared.remaining_pause.is_none());

        // Other hosts remain paused until explicitly reset.
        assert!(matches!(
            egress.check_at(t0, "p1", "auth.acme.test"),
            RateLimitDecision::Denied {
                tier: RateLimitTier::Backoff,
                ..
            }
        ));

        // Batch reset clears auth.acme.test while leaving unrelated other.corp.test untouched.
        egress.reset_hosts_backoff(["AUTH.ACME.TEST.", "nonexistent.test"]);
        assert_eq!(
            egress.check_at(t0, "p1", "auth.acme.test"),
            RateLimitDecision::Allowed
        );
        assert!(matches!(
            egress.check_at(t0, "p2", "other.corp.test"),
            RateLimitDecision::Denied {
                tier: RateLimitTier::Backoff,
                ..
            }
        ));
    }

    #[test]
    fn sweep_ephemeral_tats_preserves_target_buckets_on_equal_tat_ties() {
        let mut map = HashMap::new();
        let now_ns = 1_000_000_000_u64;
        let tied_tat = now_ns + 5_000_000_000_u64;
        let total = HARD_EPHEMERAL_BUCKETS + 128;
        for i in 0..total {
            map.insert(format!("host-{i}.example.test"), tied_tat);
        }
        // Also insert 10 entries with strictly larger TATs that MUST all survive.
        for i in 0..10 {
            map.insert(
                format!("vip-{i}.example.test"),
                tied_tat + 10_000_000_000_u64,
            );
        }

        sweep_ephemeral_tats(&mut map, now_ns);
        assert_eq!(map.len(), TARGET_EPHEMERAL_BUCKETS);
        for i in 0..10 {
            assert!(
                map.contains_key(&format!("vip-{i}.example.test")),
                "strictly greater TAT entry vip-{i} was unexpectedly evicted"
            );
        }
    }

    proptest::proptest! {
        #[test]
        fn prop_dual_gcra_burst_and_monotonic_tat_invariants(
            rps in 0.5_f64..100.0_f64,
            burst in 1_u32..16_u32,
            step_ms in proptest::collection::vec(0_u64..250_u64, 1..40),
        ) {
            let t0 = Instant::now();
            let quota = GcraQuota::new(rps, burst);
            let limiter = DualGcraLimiter::with_epoch(t0, quota, quota, None);

            // Exactly `burst` requests at `t0` MUST be allowed; the `(burst + 1)`-th MUST be denied.
            for _ in 0..burst {
                proptest::prop_assert_eq!(
                    limiter.check_at(t0, "prog", "host.example"),
                    RateLimitDecision::Allowed
                );
            }
            let denied = limiter.check_at(t0, "prog", "host.example");
            let is_denied = matches!(denied, RateLimitDecision::Denied { .. });
            proptest::prop_assert!(is_denied);

            // Subsequent requests at monotonic timestamps must never panic and retry_after > 0 when denied.
            let mut now = t0;
            for delta in step_ms {
                now += Duration::from_millis(delta);
                if let RateLimitDecision::Denied { retry_after, .. } =
                    limiter.check_at(now, "prog", "host.example")
                {
                    proptest::prop_assert!(retry_after > Duration::ZERO);
                }
            }
        }

        #[test]
        fn prop_parse_retry_after_never_panics_on_arbitrary_input(
            raw in ".{0,128}",
            now_unix in 0_i64..4_000_000_000_i64,
        ) {
            let _ = parse_retry_after(&raw, now_unix);
        }
    }
}
