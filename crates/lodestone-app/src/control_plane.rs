//! Unified Control-Plane Data Contract, Per-Bounty [`SteeringController`],
//! Non-Secret [`SessionRegistry`], and Deterministic [`AlertEngine`].
//!
//! Powers BOTH `lodestone tui` (interactive terminal console), `lodestone ui`
//! (loopback Axum + SSE dashboard), and the MCP control tools through a single
//! secret-redacted, bounded [`ControlPlaneSnapshot`] contract.
//!
//! Security & Governance Invariants:
//! - Every [`SteeringCommand`] passes through [`lodestone_core::BehavioralGatekeeper`]
//!   BEFORE mutating persisted or in-memory state.
//! - Steering can NEVER override [`lodestone_scope::CompiledScopeAst`] exclusions,
//!   exceed `program.policy.max_rps`, or weaken `enforce_zero_auto_submit`.
//! - `<data_dir>/steering-state.json` is written atomically with Unix `0o600`
//!   permissions, refuses symlinks fail-closed, and persists ZERO session tokens
//!   or cookies (only non-secret [`SessionSlotMetadata`]).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use lodestone_core::{
    blake3_hex, AdapterStatus, AuthProfile, BehavioralTelemetry, CalibrationMetrics, Finding,
    FindingStatus, GatekeeperPolicy, GatekeeperReceipt, GatekeeperVerdict, Hypothesis,
    SecretRedactor,
};
use lodestone_evidence::{
    BlastRadiusReport, CollisionAssessment, CollisionCandidate, CollisionVerdict,
    CrossProgramOpportunity, NonCollidingPivot, PivotAdvisoryReport, PortfolioHhiSummary,
    RootCauseClusterReport, ShapleyAttributionReport,
};
use lodestone_runner::{BatchPartitionPlan, PostureDriftSummary};
use lodestone_valuation::{
    CompetitionAssessment, ComplianceThrottleAdvisory, EigPolicySummary, FdrCertificate,
    ProgramLiquidityAssessment, RarityAssessment,
};
use serde::{Deserialize, Serialize};

use crate::daemon::{DoctorReport, RankedTargetEntry};
use crate::watchdog::{MemoryPressureLevel, WatchdogSnapshot};

/// Persisted JSON filename stored inside `<data_dir>` for per-program steering & session metadata.
pub const STEERING_STATE_FILENAME: &str = "steering-state.json";

/// Schema identifier embedded inside `steering-state.json`.
pub const STEERING_STATE_SCHEMA: &str = "lodestone.steering-state/v1";

/// Maximum recent [`GatekeeperReceipt`] entries exposed inside [`ControlPlaneSnapshot`].
pub const MAX_SNAPSHOT_GATEKEEPER_RECEIPTS: usize = 20;

/// Maximum bounded [`ActivityLogEntry`] items retained in the daemon's in-memory ring buffer.
pub const MAX_ACTIVITY_RING_ENTRIES: usize = 200;

/// Maximum recent [`ActivityLogEntry`] items serialized inside [`ControlPlaneSnapshot`].
pub const MAX_SNAPSHOT_ACTIVITY_ENTRIES: usize = 100;

/// Maximum muted asset names included per [`ProgramControlRow`] for removable UI/TUI chips.
pub const MAX_SNAPSHOT_MUTED_ASSETS: usize = 64;

/// Concise, secret-redacted under-the-hood execution log entry powering the live Web UI & TUI stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivityLogEntry {
    /// Monotonically increasing per-process sequence number (`>= 1`).
    pub seq: u64,
    /// UNIX timestamp (seconds) when the activity occurred.
    pub ts_unix: i64,
    /// Severity level (`"info"`, `"ok"`, `"warn"`, `"err"`, `"block"`).
    pub level: String,
    /// Subsystem category (`"stage"`, `"scope"`, `"chaos"`, `"bridge"`, `"gatekeeper"`, `"oracle"`, `"steer"`, `"system"`).
    pub category: String,
    /// Optional canonical owning program identifier.
    #[serde(default)]
    pub program_id: Option<String>,
    /// Optional secret-redacted target hostname or URL.
    #[serde(default)]
    pub target: Option<String>,
    /// Concise single-line human summary (secret-redacted, zero raw Rust `{:?}` dumps).
    pub summary: String,
}

/// Human-readable display label for a [`FindingStatus`] (replaces raw Rust `{:?}` formatting).
#[must_use]
pub const fn finding_status_label(status: FindingStatus) -> &'static str {
    match status {
        FindingStatus::Candidate => "Candidate",
        FindingStatus::Corroborated => "Corroborated",
        FindingStatus::DisputedNeedsHumanReview => "Disputed (Human Review)",
        FindingStatus::PendingHumanReview => "Pending Human Review",
        FindingStatus::TransientOrFalsePositive => "False Positive",
        FindingStatus::SuppressedNoise => "Suppressed Noise",
    }
}

/// Human-readable display label for a [`MemoryPressureLevel`] (replaces raw Rust `{:?}` formatting).
#[must_use]
pub const fn memory_pressure_label(level: MemoryPressureLevel) -> &'static str {
    match level {
        MemoryPressureLevel::Normal => "Normal",
        MemoryPressureLevel::Throttle => "Throttled",
        MemoryPressureLevel::PreemptLowestEv => "Preempting Low-EV Work",
        MemoryPressureLevel::PauseAndCheckpoint => "Paused (RAM Pressure)",
    }
}

/// Human-readable display label for a [`lodestone_runner::BatchExecutionLane`].
#[must_use]
pub const fn execution_lane_label(lane: lodestone_runner::BatchExecutionLane) -> &'static str {
    match lane {
        lodestone_runner::BatchExecutionLane::ImmediateUnauth => "Immediate Unauth",
        lodestone_runner::BatchExecutionLane::ImmediateCredentialed => "Immediate Credentialed",
        lodestone_runner::BatchExecutionLane::SelfServiceAccountQueue => "Test Account Needed",
        lodestone_runner::BatchExecutionLane::ProvisionedAccountWaitQueue => {
            "Provisioned Account Wait"
        }
    }
}

/// Pre-expiry warning horizon (`24 hours`) for provisioned test-account session slots.
pub const SESSION_EXPIRY_WARN_SECS: i64 = 24 * 3600;

/// Minimum allowed operator priority boost multiplier.
pub const MIN_PRIORITY_BOOST: f64 = 0.25;

/// Maximum allowed operator priority boost multiplier.
pub const MAX_PRIORITY_BOOST: f64 = 4.0;

/// Per-program scheduling focus filter controllable live from TUI, Web UI, CLI, or MCP.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramFocusMode {
    /// Balanced scheduling across all in-scope assets and slices.
    #[default]
    All,
    /// Prioritize statistically rare / low-crowding corners via `RarityExplorationEngine`.
    RareCornersFirst,
    /// Focus strictly on targets with recent scope, Chaos, or artifact delta events.
    FreshDeltasOnly,
    /// Focus strictly on targets with `>= 1` provisioned test-account session role.
    CredentialedOnly,
}

impl ProgramFocusMode {
    /// Canonical lowercase snake_case label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::RareCornersFirst => "rare_corners_first",
            Self::FreshDeltasOnly => "fresh_deltas_only",
            Self::CredentialedOnly => "credentialed_only",
        }
    }

    /// Cycles deterministically to the next focus mode (used by the TUI `f` hotkey).
    #[must_use]
    pub const fn cycle_next(self) -> Self {
        match self {
            Self::All => Self::RareCornersFirst,
            Self::RareCornersFirst => Self::FreshDeltasOnly,
            Self::FreshDeltasOnly => Self::CredentialedOnly,
            Self::CredentialedOnly => Self::All,
        }
    }
}

const fn default_true() -> bool {
    true
}

/// Typed per-bounty steering action executed through `DaemonState::apply_steering`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum SteeringAction {
    /// Pause scheduling for one program without pausing other programs.
    PauseProgram {
        /// Canonical program identifier (e.g. `"hackerone:acme"`).
        program_id: String,
    },
    /// Resume a paused or halted program cleanly.
    ResumeProgram {
        /// Canonical program identifier.
        program_id: String,
    },
    /// Adjust EV ranking priority multiplier (`[0.25, 4.0]`) and optional Fast-Lane pin.
    BoostPriority {
        /// Canonical program identifier.
        program_id: String,
        /// Multiplicative EV weight clamped strictly to `[0.25, 4.0]`.
        multiplier: f64,
        /// When `true`, elevates eligible targets into the 20% Delta Fast-Lane.
        #[serde(default)]
        pin_fast_lane: bool,
    },
    /// Reclaim expired leases, pull backoff units due now, requeue dead-letters, reset backoff,
    /// and clear loop-detector history for `program_id`.
    UnstickProgram {
        /// Canonical program identifier.
        program_id: String,
        /// Re-enqueue `FailedPermanent` work units as fresh retryable units preserving checkpoints.
        #[serde(default = "default_true")]
        requeue_dead_letters: bool,
        /// Reset adaptive backoff tracking and clear `BehavioralGatekeeper` loop history.
        #[serde(default = "default_true")]
        reset_backoff: bool,
    },
    /// Dial per-program RPS cap (fail-closed clamped to `<= program.policy.max_rps`).
    SetRpsCap {
        /// Canonical program identifier.
        program_id: String,
        /// Requested maximum requests per second (`> 0`, clamped to policy ceiling).
        max_rps: f64,
    },
    /// Switch the scheduling focus filter for `program_id`.
    SetFocusMode {
        /// Canonical program identifier.
        program_id: String,
        /// Desired focus mode.
        mode: ProgramFocusMode,
    },
    /// Skip or un-skip a noisy asset without altering canonical `CompiledScopeAst`.
    MuteAsset {
        /// Canonical program identifier.
        program_id: String,
        /// Canonical asset hostname or URL identifier.
        asset_canonical: String,
        /// `true` to mute/skip; `false` to restore.
        muted: bool,
    },
    /// Record non-secret metadata for `0`, `1`, or `2` provisioned test-account roles,
    /// immediately unlocking `BatchLanePartitioner`'s `ImmediateCredentialed` lane.
    MarkTestAccountsProvisioned {
        /// Canonical program identifier.
        program_id: String,
        /// Optional specific asset canonical key (`None` applies program-wide).
        #[serde(default)]
        asset_canonical: Option<String>,
        /// Provisioned role count (`0` clears slots, `1` single role, `2` dual-role BOLA/IDOR).
        role_count: u8,
        /// Optional human-readable role labels (e.g. `["user_a", "user_b"]`).
        #[serde(default)]
        role_labels: Vec<String>,
        /// Optional UNIX timestamp (seconds) when credentials expire (triggers `<24h` alert).
        #[serde(default)]
        expires_at_unix: Option<i64>,
    },
    /// Invoke `CollisionAvoidanceEngine` for `source_id` (finding key or hypothesis ID), validate
    /// the top non-colliding pivot through `BehavioralGatekeeper`, and enqueue it into Fast-Lane.
    ForceNonCollidingPivot {
        /// Canonical program identifier.
        program_id: String,
        /// Finding key or hypothesis identifier to pivot away from.
        source_id: String,
    },
    /// Emergency halt for one program: pauses active/queued work and emits a hash-chained receipt.
    EmergencyHaltProgram {
        /// Canonical program identifier.
        program_id: String,
        /// Operator rationale recorded into the audit ledger.
        reason: String,
    },
}

impl SteeringAction {
    /// Returns the target `program_id` addressed by this steering action.
    #[must_use]
    pub fn program_id(&self) -> &str {
        match self {
            Self::PauseProgram { program_id }
            | Self::ResumeProgram { program_id }
            | Self::BoostPriority { program_id, .. }
            | Self::UnstickProgram { program_id, .. }
            | Self::SetRpsCap { program_id, .. }
            | Self::SetFocusMode { program_id, .. }
            | Self::MuteAsset { program_id, .. }
            | Self::MarkTestAccountsProvisioned { program_id, .. }
            | Self::ForceNonCollidingPivot { program_id, .. }
            | Self::EmergencyHaltProgram { program_id, .. } => program_id,
        }
    }

    /// Canonical snake_case name of this action variant.
    #[must_use]
    pub const fn action_name(&self) -> &'static str {
        match self {
            Self::PauseProgram { .. } => "pause_program",
            Self::ResumeProgram { .. } => "resume_program",
            Self::BoostPriority { .. } => "boost_priority",
            Self::UnstickProgram { .. } => "unstick_program",
            Self::SetRpsCap { .. } => "set_rps_cap",
            Self::SetFocusMode { .. } => "set_focus_mode",
            Self::MuteAsset { .. } => "mute_asset",
            Self::MarkTestAccountsProvisioned { .. } => "mark_test_accounts_provisioned",
            Self::ForceNonCollidingPivot { .. } => "force_non_colliding_pivot",
            Self::EmergencyHaltProgram { .. } => "emergency_halt_program",
        }
    }
}

/// Authenticated operator or MCP steering request envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SteeringCommand {
    /// Originating operator/interface label (e.g. `"tui"`, `"web_ui"`, `"cli"`, `"mcp"`).
    pub actor: String,
    /// Concrete steering action to apply.
    pub action: SteeringAction,
    /// Optional human-readable operator justification recorded in `audit_log`.
    #[serde(default)]
    pub reason: Option<String>,
}

/// Persisted per-program steering overrides (never mutates `CompiledScopeAst` or policy caps).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramSteeringState {
    /// Canonical owning program identifier.
    pub program_id: String,
    /// `true` when this program is paused independently of global daemon pause.
    #[serde(default)]
    pub paused: bool,
    /// `true` when emergency-halted via `EmergencyHaltProgram`.
    #[serde(default)]
    pub emergency_halted: bool,
    /// Optional recorded emergency halt rationale.
    #[serde(default)]
    pub halt_reason: Option<String>,
    /// Priority multiplier strictly in `[0.25, 4.0]`.
    #[serde(default = "default_priority_multiplier")]
    pub priority_multiplier: f64,
    /// Pin eligible assets into the 20% Delta Fast-Lane.
    #[serde(default)]
    pub pin_fast_lane: bool,
    /// Active scheduling focus mode.
    #[serde(default)]
    pub focus_mode: ProgramFocusMode,
    /// Optional policy-clamped RPS cap override (`<= program.policy.max_rps`).
    #[serde(default)]
    pub rps_cap_override: Option<f64>,
    /// Muted canonical asset identifiers skipped during ranking and work execution.
    #[serde(default)]
    pub muted_assets: BTreeSet<String>,
    /// UNIX timestamp (seconds) watermark set by `UnstickProgram` to clear stale dead-letter alerts.
    #[serde(default)]
    pub unstuck_after_unix: i64,
    /// UNIX timestamp (seconds) of the last backoff reset for this program.
    #[serde(default)]
    pub backoff_reset_at_unix: i64,
    /// UNIX timestamp (seconds) of the most recent steering update.
    #[serde(default)]
    pub updated_at_unix: i64,
    /// Actor that applied the most recent steering update.
    #[serde(default)]
    pub last_actor: String,
}

const fn default_priority_multiplier() -> f64 {
    1.0
}

impl ProgramSteeringState {
    /// Creates a clean default steering state for `program_id`.
    #[must_use]
    pub fn new(program_id: impl Into<String>) -> Self {
        Self {
            program_id: program_id.into(),
            paused: false,
            emergency_halted: false,
            halt_reason: None,
            priority_multiplier: 1.0,
            pin_fast_lane: false,
            focus_mode: ProgramFocusMode::All,
            rps_cap_override: None,
            muted_assets: BTreeSet::new(),
            unstuck_after_unix: 0,
            backoff_reset_at_unix: 0,
            updated_at_unix: 0,
            last_actor: String::new(),
        }
    }

    /// Returns `true` if scheduling for this program should be skipped.
    #[must_use]
    pub const fn is_stopped(&self) -> bool {
        self.paused || self.emergency_halted
    }
}

/// Deterministic outcome returned by `DaemonState::apply_steering`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SteeringOutcome {
    /// `true` iff `BehavioralGatekeeper` permitted the command and state was applied.
    pub accepted: bool,
    /// Verdict emitted by `BehavioralGatekeeper`.
    pub gatekeeper_verdict: GatekeeperVerdict,
    /// Tamper-evident BLAKE3 hash-chained receipt for this evaluation.
    pub receipt: GatekeeperReceipt,
    /// Human-readable summary describing the applied change or denial reason.
    pub message: String,
    /// Updated persisted per-program steering state when accepted.
    pub updated_program: Option<ProgramSteeringState>,
}

/// Strictly non-secret metadata describing a provisioned researcher test-account session slot.
///
/// Never persists session tokens, cookies, passwords, or API keys to disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSlotMetadata {
    /// Canonical owning program identifier.
    pub program_id: String,
    /// Optional asset-scoped target (`None` means program-wide role).
    #[serde(default)]
    pub asset_canonical: Option<String>,
    /// Role identifier (e.g. `"user_a"`, `"user_b"`).
    pub role_name: String,
    /// Non-secret HTTP header names carried by this role (e.g. `["Authorization"]`).
    #[serde(default)]
    pub header_names: Vec<String>,
    /// UNIX timestamp (seconds) when marked provisioned.
    pub provisioned_at_unix: i64,
    /// Optional UNIX timestamp (seconds) when the session is expected to expire.
    #[serde(default)]
    pub expires_at_unix: Option<i64>,
    /// `true` when the role has been verified healthy for authorized read-only testing.
    #[serde(default = "default_true")]
    pub verified_healthy: bool,
}

impl SessionSlotMetadata {
    /// Returns `true` if this slot is expired at `now_unix`.
    #[must_use]
    pub fn is_expired(&self, now_unix: i64) -> bool {
        self.expires_at_unix.is_some_and(|exp| exp <= now_unix)
    }

    /// Returns `true` if this slot expires within `warn_window_secs` (or is already expired).
    #[must_use]
    pub fn is_expiring_within(&self, now_unix: i64, warn_window_secs: i64) -> bool {
        self.expires_at_unix
            .is_some_and(|exp| exp.saturating_sub(now_unix) <= warn_window_secs)
    }
}

/// Non-secret metadata registry bridging operator-provisioned test accounts into
/// `TargetFootprintInput.available_auth_profiles` and `BatchLanePartitioner`.
///
/// Optional runtime [`AuthProfile`] credentials (which internally zeroize header values) are
/// held strictly in memory (`#[serde(skip)]`) and NEVER written to `steering-state.json`.
#[derive(Debug, Clone, Default)]
pub struct SessionRegistry {
    slots: Vec<SessionSlotMetadata>,
    runtime_profiles: BTreeMap<(String, Option<String>, String), AuthProfile>,
}

impl SessionRegistry {
    /// Builds a [`SessionRegistry`] hydrated from persisted non-secret metadata slots.
    #[must_use]
    pub fn from_metadata(slots: Vec<SessionSlotMetadata>) -> Self {
        Self {
            slots,
            runtime_profiles: BTreeMap::new(),
        }
    }

    /// Returns all tracked non-secret [`SessionSlotMetadata`] entries.
    #[must_use]
    pub fn list_metadata(&self) -> &[SessionSlotMetadata] {
        &self.slots
    }

    /// Attaches an in-memory runtime [`AuthProfile`] (never serialized to disk) and updates its
    /// corresponding non-secret [`SessionSlotMetadata`] entry.
    pub fn register_runtime_profile(
        &mut self,
        program_id: impl Into<String>,
        asset_canonical: Option<String>,
        profile: AuthProfile,
        expires_at_unix: Option<i64>,
        now_unix: i64,
    ) {
        let pid = program_id.into();
        let asset_norm = normalize_opt_asset(asset_canonical.as_deref());
        let role = sanitize_role_name(&profile.role_name, 0);
        let header_names: Vec<String> = profile
            .headers
            .keys()
            .map(|k| sanitize_header_name(k))
            .filter(|k| !k.is_empty())
            .collect();
        self.slots.retain(|s| {
            !(s.program_id == pid && s.asset_canonical == asset_norm && s.role_name == role)
        });
        while self.slots.len() >= MAX_STEERING_SESSION_SLOTS {
            if self.slots.is_empty() {
                break;
            }
            let evicted = self.slots.remove(0);
            self.runtime_profiles.remove(&(
                evicted.program_id,
                evicted.asset_canonical,
                evicted.role_name,
            ));
        }
        self.slots.push(SessionSlotMetadata {
            program_id: pid.clone(),
            asset_canonical: asset_norm.clone(),
            role_name: role.clone(),
            header_names,
            provisioned_at_unix: now_unix,
            expires_at_unix,
            verified_healthy: true,
        });
        self.runtime_profiles
            .insert((pid, asset_norm, role), profile);
    }

    /// Marks `role_count` (`0..=2`) test-account roles provisioned for `(program_id, asset_canonical)`
    /// without storing any secret tokens on disk.
    pub fn mark_provisioned(
        &mut self,
        program_id: &str,
        asset_canonical: Option<&str>,
        role_count: u8,
        role_labels: &[String],
        expires_at_unix: Option<i64>,
        now_unix: i64,
    ) {
        let asset_norm = normalize_opt_asset(asset_canonical);
        let count = usize::from(role_count.min(2));
        self.slots
            .retain(|s| !(s.program_id == program_id && s.asset_canonical == asset_norm));
        self.runtime_profiles
            .retain(|(p, a, _), _| !(p == program_id && *a == asset_norm));

        while self.slots.len().saturating_add(count) > MAX_STEERING_SESSION_SLOTS {
            if self.slots.is_empty() {
                break;
            }
            self.slots.remove(0);
        }

        for idx in 0..count {
            let label = role_labels
                .get(idx)
                .map(|s| sanitize_role_name(s, idx))
                .unwrap_or_else(|| default_role_label(idx));
            self.slots.push(SessionSlotMetadata {
                program_id: program_id.to_owned(),
                asset_canonical: asset_norm.clone(),
                role_name: label,
                header_names: vec!["Authorization".to_owned()],
                provisioned_at_unix: now_unix,
                expires_at_unix,
                verified_healthy: true,
            });
        }
    }

    /// Returns the live usable role count (`0..=2`) for `(program_id, asset_canonical)` at `now_unix`,
    /// combining asset-specific and program-wide non-expired healthy slots.
    #[must_use]
    pub fn available_role_count(
        &self,
        program_id: &str,
        asset_canonical: Option<&str>,
        now_unix: i64,
    ) -> u8 {
        let asset_norm = normalize_opt_asset(asset_canonical);
        let mut distinct_roles = BTreeSet::new();
        for slot in &self.slots {
            if slot.program_id != program_id || !slot.verified_healthy || slot.is_expired(now_unix)
            {
                continue;
            }
            let applies = match (&slot.asset_canonical, &asset_norm) {
                (None, _) => true,
                (Some(sa), Some(ta)) => sa.eq_ignore_ascii_case(ta),
                (Some(_), None) => true,
            };
            if applies {
                distinct_roles.insert(slot.role_name.to_ascii_lowercase());
            }
        }
        u8::try_from(distinct_roles.len().min(2)).unwrap_or(2)
    }

    /// Returns slots expiring within `warn_window_secs` (or already expired) at `now_unix`.
    #[must_use]
    pub fn expiring_soon(&self, now_unix: i64, warn_window_secs: i64) -> Vec<&SessionSlotMetadata> {
        self.slots
            .iter()
            .filter(|s| s.is_expiring_within(now_unix, warn_window_secs))
            .collect()
    }

    /// Returns optional in-memory runtime [`AuthProfile`]s for `(program_id, asset_canonical)`.
    #[must_use]
    pub fn runtime_profiles_for(
        &self,
        program_id: &str,
        asset_canonical: Option<&str>,
    ) -> Vec<AuthProfile> {
        let asset_norm = normalize_opt_asset(asset_canonical);
        self.runtime_profiles
            .iter()
            .filter(|((p, a, _), _)| {
                p == program_id
                    && match (a, &asset_norm) {
                        (None, _) => true,
                        (Some(sa), Some(ta)) => sa.eq_ignore_ascii_case(ta),
                        (Some(_), None) => true,
                    }
            })
            .map(|(_, prof)| prof.clone())
            .collect()
    }
}

fn default_role_label(idx: usize) -> String {
    match idx {
        0 => "role_user_a".to_owned(),
        1 => "role_user_b".to_owned(),
        n => format!("role_{n}"),
    }
}

fn normalize_opt_asset(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
}

fn sanitize_role_name(raw: &str, idx: usize) -> String {
    let clean: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        .take(48)
        .collect();
    if clean.is_empty() {
        default_role_label(idx)
    } else {
        clean
    }
}

fn sanitize_header_name(raw: &str) -> String {
    // Strip everything after ':' or '=' so accidental header values are never persisted.
    let head = raw.split([':', '=']).next().unwrap_or("");
    head.trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        .take(64)
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedSteeringFile {
    schema: String,
    #[serde(default)]
    programs: BTreeMap<String, ProgramSteeringState>,
    #[serde(default)]
    sessions: Vec<SessionSlotMetadata>,
}

/// Hard cap on tracked per-program steering entries (`#273 #21`).
pub const MAX_STEERING_PROGRAMS: usize = 2_048;

/// Hard cap on muted assets retained per program (`#273 #21`).
pub const MAX_MUTED_ASSETS_PER_PROGRAM: usize = 1_024;

/// Hard cap on persisted session metadata slots (`#273 #21`).
pub const MAX_STEERING_SESSION_SLOTS: usize = 2_048;

/// Hard cap on persisted `steering-state.json` size (`4 MiB`, `#320 #32`).
const MAX_STEERING_FILE_BYTES: usize = 4 * 1024 * 1024;

/// Atomic, symlink-safe per-bounty steering & non-secret session metadata controller.
#[derive(Debug, Clone)]
pub struct SteeringController {
    state_path: PathBuf,
    programs: BTreeMap<String, ProgramSteeringState>,
    sessions: SessionRegistry,
}

impl SteeringController {
    /// Loads persisted steering state from `state_path`, or initializes empty state if absent.
    ///
    /// Opens atomically with `O_NOFOLLOW | O_NONBLOCK` + open-fd `fstat` regular-file check
    /// + bounded `4 MiB` read, failing closed on symlinks, FIFOs, oversized files, or corrupt JSON (`#320 #32`).
    ///
    /// # Errors
    /// Returns an error if `state_path` is a symlink/FIFO/oversized, unreadable, or invalid JSON.
    pub fn load_or_default(state_path: PathBuf) -> Result<Self> {
        let Some(raw) = crate::config::read_optional_regular_file_utf8_bounded(
            &state_path,
            MAX_STEERING_FILE_BYTES,
            "steering state",
        )?
        else {
            return Ok(Self {
                state_path,
                programs: BTreeMap::new(),
                sessions: SessionRegistry::default(),
            });
        };
        let parsed: PersistedSteeringFile = serde_json::from_str(&raw).with_context(|| {
            format!("failed to parse steering state `{}`", state_path.display())
        })?;
        let mut programs = parsed.programs;
        for st in programs.values_mut() {
            st.priority_multiplier = sanitize_boost(st.priority_multiplier);
            st.rps_cap_override = st
                .rps_cap_override
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(|v| v.max(0.05));
            st.muted_assets = st
                .muted_assets
                .iter()
                .map(|a| a.trim().to_ascii_lowercase())
                .filter(|a| !a.is_empty())
                .collect();
        }
        Ok(Self {
            state_path,
            programs,
            sessions: SessionRegistry::from_metadata(parsed.sessions),
        })
    }

    /// Returns the persisted file path (`<data_dir>/steering-state.json`).
    #[must_use]
    pub fn state_path(&self) -> &Path {
        &self.state_path
    }

    /// Atomically persists steering state and non-secret session metadata (`0o600` on Unix,
    /// symlink-safe write-temp-sync-rename).
    ///
    /// # Errors
    /// Returns an error if `state_path` is a symlink or atomic write fails.
    pub fn save_atomic(&self) -> Result<()> {
        if let Ok(meta) = std::fs::symlink_metadata(&self.state_path) {
            if !meta.file_type().is_file() {
                bail!(
                    "refusing to overwrite non-regular file or symlink `{}`",
                    self.state_path.display()
                );
            }
        }
        let parent = self
            .state_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;

        let payload = PersistedSteeringFile {
            schema: STEERING_STATE_SCHEMA.to_owned(),
            programs: self.programs.clone(),
            sessions: self.sessions.list_metadata().to_vec(),
        };
        let encoded = serde_json::to_vec_pretty(&payload)?;
        let tmp_name = format!(".steering-state.{}.tmp", uuid::Uuid::new_v4().as_simple());
        let tmp_path = parent.join(tmp_name);

        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&tmp_path)
                .with_context(|| {
                    format!(
                        "failed to create 0600 temp steering file `{}`",
                        tmp_path.display()
                    )
                })?;
            file.write_all(&encoded)?;
            file.sync_all()?;
        }
        #[cfg(not(unix))]
        {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            file.write_all(&encoded)?;
            file.sync_all()?;
        }

        if let Err(err) = std::fs::rename(&tmp_path, &self.state_path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err).with_context(|| {
                format!(
                    "failed to atomically rename `{}` to `{}`",
                    tmp_path.display(),
                    self.state_path.display()
                )
            });
        }
        Ok(())
    }

    /// Returns the persisted steering state for `program_id`, or default un-overridden state.
    #[must_use]
    pub fn program_state(&self, program_id: &str) -> ProgramSteeringState {
        self.programs
            .get(program_id)
            .cloned()
            .unwrap_or_else(|| ProgramSteeringState::new(program_id))
    }

    /// Returns all customized per-program steering records.
    #[must_use]
    pub const fn all_programs(&self) -> &BTreeMap<String, ProgramSteeringState> {
        &self.programs
    }

    /// Borrows the non-secret [`SessionRegistry`].
    #[must_use]
    pub const fn sessions(&self) -> &SessionRegistry {
        &self.sessions
    }

    /// Mutably borrows the non-secret [`SessionRegistry`].
    pub fn sessions_mut(&mut self) -> &mut SessionRegistry {
        &mut self.sessions
    }

    /// Returns mutable access to a program's steering state (creating a default record if absent).
    /// Enforces [`MAX_STEERING_PROGRAMS`] by evicting the oldest updated entry if needed.
    pub fn entry_mut(&mut self, program_id: &str) -> &mut ProgramSteeringState {
        if !self.programs.contains_key(program_id) && self.programs.len() >= MAX_STEERING_PROGRAMS {
            if let Some(oldest_key) = self
                .programs
                .iter()
                .min_by_key(|(_, v)| v.updated_at_unix)
                .map(|(k, _)| k.clone())
            {
                self.programs.remove(&oldest_key);
            }
        }
        self.programs
            .entry(program_id.to_owned())
            .or_insert_with(|| ProgramSteeringState::new(program_id))
    }

    /// Inserts `asset` into `program_id`'s muted set enforcing [`MAX_MUTED_ASSETS_PER_PROGRAM`].
    ///
    /// # Errors
    /// Returns an error if adding a new asset would exceed [`MAX_MUTED_ASSETS_PER_PROGRAM`].
    pub fn insert_muted_asset_capped(&mut self, program_id: &str, asset: String) -> Result<()> {
        let st = self.entry_mut(program_id);
        if !st.muted_assets.contains(&asset)
            && st.muted_assets.len() >= MAX_MUTED_ASSETS_PER_PROGRAM
        {
            bail!(
                "muted_assets cap ({MAX_MUTED_ASSETS_PER_PROGRAM}) reached for `{program_id}`; unmute unused assets first"
            );
        }
        st.muted_assets.insert(asset);
        Ok(())
    }
}

/// Sanitizes an operator boost multiplier strictly inside `[MIN_PRIORITY_BOOST, MAX_PRIORITY_BOOST]`.
#[must_use]
pub fn sanitize_boost(raw: f64) -> f64 {
    if raw.is_finite() {
        raw.clamp(MIN_PRIORITY_BOOST, MAX_PRIORITY_BOOST)
    } else {
        1.0
    }
}

/// Severity tier for immediate actionable control-plane alerts (`Critical > Warn > Info`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlertSeverity {
    /// Immediate operator attention recommended (human-review finding, tripwire, >=85% RAM, stuck).
    Critical,
    /// Actionable degradation or high-EV unlock opportunity.
    Warn,
    /// Informational status or optional improvement hint.
    Info,
}

impl AlertSeverity {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Critical => "critical",
            Self::Warn => "warn",
            Self::Info => "info",
        }
    }
}

/// All 9 canonical actionable alert categories evaluated by [`AlertEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlertKind {
    /// Corroborated / pending-human-review finding awaiting researcher CVD verification.
    FindingPendingHumanReview,
    /// BehavioralGatekeeper tripwire (auto-submit block, taint/scope denial, loop reroute, budget halt, or tarpit).
    GatekeeperTripwire,
    /// Cgroup/meminfo pod memory pressure (`>= 75%` warn, `>= 85%` critical).
    PodMemoryPressure,
    /// Program has dead-lettered (`FailedPermanent`) or overdue backoff work units.
    StuckProgram,
    /// Target host experiencing WAF / 429 / 503 adaptive backoff storm.
    WafBackoffStorm,
    /// High-EV test account onboarding item or `<24h` expiring test-account session.
    HighEvTestAccountNeeded,
    /// Active finding/hypothesis collides with prior art and has `>= 1` non-colliding pivot ready.
    CollisionPivotAvailable,
    /// `AutoDemotionGuard` attenuated AI blend weight due to calibration drift.
    AiAutoDemoted,
    /// Required or optional recon/CVD/sibling binary degraded in `DoctorReport`.
    DependencyDegraded,
}

impl AlertKind {
    /// Canonical snake_case label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FindingPendingHumanReview => "finding_pending_human_review",
            Self::GatekeeperTripwire => "gatekeeper_tripwire",
            Self::PodMemoryPressure => "pod_memory_pressure",
            Self::StuckProgram => "stuck_program",
            Self::WafBackoffStorm => "waf_backoff_storm",
            Self::HighEvTestAccountNeeded => "high_ev_test_account_needed",
            Self::CollisionPivotAvailable => "collision_pivot_available",
            Self::AiAutoDemoted => "ai_auto_demoted",
            Self::DependencyDegraded => "dependency_degraded",
        }
    }
}

/// Structured 1-key / 1-click remediation hint attached to an [`AlertItem`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlertRemediation {
    /// Short operator action label rendered on buttons or TUI status hints.
    pub label: String,
    /// Optional single-key TUI hotkey hint (e.g. `"u"`, `"a"`, `"v"`, `"5"`, `"6"`).
    #[serde(default)]
    pub key_hint: Option<String>,
    /// Optional concrete [`SteeringAction`] executable via `POST /api/steer` or TUI shortcut.
    #[serde(default)]
    pub steering_action: Option<SteeringAction>,
    /// Optional non-destructive CLI command hint.
    #[serde(default)]
    pub cli_hint: Option<String>,
}

/// Single deterministic actionable alert item emitted by [`AlertEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlertItem {
    /// Deterministic BLAKE3-derived alert identifier.
    pub id: String,
    /// Severity tier (`Critical`, `Warn`, `Info`).
    pub severity: AlertSeverity,
    /// Machine-readable alert kind.
    pub kind: AlertKind,
    /// Optional owning program identifier.
    #[serde(default)]
    pub program_id: Option<String>,
    /// Optional canonical target asset identifier.
    #[serde(default)]
    pub asset_canonical: Option<String>,
    /// Secret-redacted concise headline.
    pub title: String,
    /// Secret-redacted actionable explanation.
    pub detail: String,
    /// Optional 1-key / 1-click remediation action.
    #[serde(default)]
    pub remediation: Option<AlertRemediation>,
    /// UNIX timestamp (seconds) when evaluated.
    pub triggered_at_unix: i64,
}

/// Summary alert counters displayed in the persistent top status strip.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlertCounts {
    /// Number of [`AlertSeverity::Critical`] alerts.
    pub critical: usize,
    /// Number of [`AlertSeverity::Warn`] alerts.
    pub warn: usize,
    /// Number of [`AlertSeverity::Info`] alerts.
    pub info: usize,
}

impl AlertCounts {
    /// Computes counts across a slice of [`AlertItem`]s.
    #[must_use]
    pub fn from_alerts(alerts: &[AlertItem]) -> Self {
        let mut out = Self::default();
        for a in alerts {
            match a.severity {
                AlertSeverity::Critical => out.critical += 1,
                AlertSeverity::Warn => out.warn += 1,
                AlertSeverity::Info => out.info += 1,
            }
        }
        out
    }
}

/// Compact per-host WAF/throttle storm observation passed into [`AlertEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WafStormObservation {
    /// Owning program identifier.
    pub program_id: String,
    /// Hostname experiencing adaptive backoff.
    pub host: String,
    /// Current EWMA throttle rate in `[0.0, 1.0]`.
    pub ewma_throttle_rate: f64,
    /// Consecutive 429/503 responses recorded.
    pub consecutive_throttles: u32,
    /// Current effective RPS cap for this program.
    pub current_rps: f64,
}

/// Compact per-program stuck-work summary passed into [`AlertEngine`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StuckProgramObservation {
    /// Owning program identifier.
    pub program_id: String,
    /// Dead-lettered (`FailedPermanent`) units recorded after `unstuck_after_unix`.
    pub dead_letter_count: usize,
    /// Overdue `PausedBackoff` units waiting beyond `resume_at_unix`.
    pub overdue_backoff_count: usize,
}

/// Aggregated read-only inputs supplied to [`AlertEngine::evaluate`].
#[derive(Debug)]
pub struct AlertEvaluationInput<'a> {
    /// Current UNIX timestamp (seconds).
    pub now_unix: i64,
    /// Live watchdog memory snapshot.
    pub watchdog: &'a WatchdogSnapshot,
    /// Live gatekeeper telemetry counters.
    pub gatekeeper_telemetry: &'a BehavioralTelemetry,
    /// Cumulative tarpit/prompt-injection blocks.
    pub tarpit_blocks: u64,
    /// Live calibration & auto-demotion metrics.
    pub scorecard: &'a CalibrationMetrics,
    /// Findings currently persisted in SQLite.
    pub findings: &'a [Finding],
    /// Programs with dead-letter or overdue backoff units.
    pub stuck_programs: &'a [StuckProgramObservation],
    /// Hosts exhibiting elevated WAF/throttle backoff.
    pub waf_storms: &'a [WafStormObservation],
    /// Live shard batch-lane partition plan (for test-account onboarding uplift alerts).
    pub auth_plan: &'a BatchPartitionPlan,
    /// Persisted non-secret session metadata (for `<24h` pre-expiry alerts).
    pub sessions: &'a [SessionSlotMetadata],
    /// Active collision candidates with available non-colliding pivots.
    pub collision_pivots: &'a [CollisionPivotItem],
    /// Compact dependency health summary from cached `DoctorReport`.
    pub doctor: &'a DoctorCompactSummary,
}

/// Deterministic evaluator synthesizing sorted, secret-redacted [`AlertItem`]s across all
/// LODESTONE subsystems.
#[derive(Debug, Default, Clone, Copy)]
pub struct AlertEngine;

impl AlertEngine {
    /// Evaluates all 9 alert categories + `<24h` session pre-expiry warnings, scrubbing text
    /// through [`SecretRedactor`] and sorting deterministically (`Critical > Warn > Info`).
    #[must_use]
    pub fn evaluate(input: &AlertEvaluationInput<'_>) -> Vec<AlertItem> {
        let redactor = SecretRedactor::new();
        let mut alerts = Vec::new();
        let now = input.now_unix;

        // 1. FindingPendingHumanReview (Critical)
        let pending_findings: Vec<&Finding> = input
            .findings
            .iter()
            .filter(|f| {
                matches!(
                    f.status,
                    FindingStatus::Corroborated
                        | FindingStatus::PendingHumanReview
                        | FindingStatus::DisputedNeedsHumanReview
                )
            })
            .collect();
        for f in pending_findings.into_iter().take(10) {
            let clean_title = redactor.redact_str(&f.title).0;
            let clean_url = redactor.redact_str(&f.target_url).0;
            alerts.push(AlertItem {
                id: alert_id("finding_review", Some(&f.program_id), Some(&f.finding_key)),
                severity: AlertSeverity::Critical,
                kind: AlertKind::FindingPendingHumanReview,
                program_id: Some(f.program_id.clone()),
                asset_canonical: Some(clean_url.clone()),
                title: format!("Finding awaiting human review: {clean_title}"),
                detail: format!(
                    "key={} status={} target={} (zero auto-submit enforced)",
                    f.finding_key,
                    finding_status_label(f.status),
                    clean_url
                ),
                remediation: Some(AlertRemediation {
                    label: "Review & prepare CVD draft (Tab 3)".into(),
                    key_hint: Some("3".into()),
                    steering_action: None,
                    cli_hint: Some(format!(
                        "lodestone export --format cvd --finding-key {} --out ./cvd-out",
                        f.finding_key
                    )),
                }),
                triggered_at_unix: now,
            });
        }

        // 2. GatekeeperTripwire (Critical)
        let gk = input.gatekeeper_telemetry;
        if gk.blocked_auto_submit > 0
            || gk.denied_taint > 0
            || gk.denied_scope > 0
            || gk.rerouted_loops > 0
            || gk.halted_budget > 0
            || input.tarpit_blocks > 0
        {
            alerts.push(AlertItem {
                id: alert_id("gatekeeper_tripwire", None, None),
                severity: AlertSeverity::Critical,
                kind: AlertKind::GatekeeperTripwire,
                program_id: None,
                asset_canonical: None,
                title: "BehavioralGatekeeper safety tripwire triggered".into(),
                detail: format!(
                    "blocked_auto_submit={} denied_taint={} denied_scope={} rerouted_loops={} halted_budget={} tarpit_blocks={}",
                    gk.blocked_auto_submit,
                    gk.denied_taint,
                    gk.denied_scope,
                    gk.rerouted_loops,
                    gk.halted_budget,
                    input.tarpit_blocks
                ),
                remediation: Some(AlertRemediation {
                    label: "Inspect hash-chained receipts (Tab 6)".into(),
                    key_hint: Some("6".into()),
                    steering_action: None,
                    cli_hint: Some("lodestone gatekeeper --json".into()),
                }),
                triggered_at_unix: now,
            });
        }

        // 3. PodMemoryPressure (Critical >=85%, Warn >=75%)
        match input.watchdog.pressure {
            MemoryPressureLevel::PauseAndCheckpoint | MemoryPressureLevel::PreemptLowestEv => {
                alerts.push(AlertItem {
                    id: alert_id("pod_memory_critical", None, None),
                    severity: AlertSeverity::Critical,
                    kind: AlertKind::PodMemoryPressure,
                    program_id: None,
                    asset_canonical: None,
                    title: format!(
                        "Pod RAM critical: {:.1}% ({})",
                        input.watchdog.usage_pct,
                        memory_pressure_label(input.watchdog.pressure)
                    ),
                    detail: format!(
                        "spawns_paused={} wal_truncated={} active_children={}",
                        input.watchdog.spawns_paused,
                        input.watchdog.wal_truncated,
                        input.watchdog.active_children
                    ),
                    remediation: Some(AlertRemediation {
                        label: "Pause scheduling or inspect heavy children".into(),
                        key_hint: Some("p".into()),
                        steering_action: None,
                        cli_hint: Some("lodestone doctor --json".into()),
                    }),
                    triggered_at_unix: now,
                });
            }
            MemoryPressureLevel::Throttle => {
                alerts.push(AlertItem {
                    id: alert_id("pod_memory_warn", None, None),
                    severity: AlertSeverity::Warn,
                    kind: AlertKind::PodMemoryPressure,
                    program_id: None,
                    asset_canonical: None,
                    title: format!(
                        "Pod RAM throttled: {:.1}% (>=75%)",
                        input.watchdog.usage_pct
                    ),
                    detail: format!(
                        "Concurrency halved; active_children={}",
                        input.watchdog.active_children
                    ),
                    remediation: Some(AlertRemediation {
                        label: "Monitor watchdog & pod budget (Tab 6)".into(),
                        key_hint: Some("6".into()),
                        steering_action: None,
                        cli_hint: None,
                    }),
                    triggered_at_unix: now,
                });
            }
            MemoryPressureLevel::Normal => {}
        }

        // 4. StuckProgram (Critical >=3 dead-letters, Warn >=1 dead-letter or overdue backoff)
        for st in input.stuck_programs {
            if st.dead_letter_count == 0 && st.overdue_backoff_count == 0 {
                continue;
            }
            let severity = if st.dead_letter_count >= 3 {
                AlertSeverity::Critical
            } else {
                AlertSeverity::Warn
            };
            alerts.push(AlertItem {
                id: alert_id("stuck_program", Some(&st.program_id), None),
                severity,
                kind: AlertKind::StuckProgram,
                program_id: Some(st.program_id.clone()),
                asset_canonical: None,
                title: format!(
                    "Stuck work in {}: {} dead-letters, {} overdue backoff",
                    st.program_id, st.dead_letter_count, st.overdue_backoff_count
                ),
                detail: "Reclaim expired leases, pull backoff units, and requeue checkpoints."
                    .into(),
                remediation: Some(AlertRemediation {
                    label: "Unstick program (u)".into(),
                    key_hint: Some("u".into()),
                    steering_action: Some(SteeringAction::UnstickProgram {
                        program_id: st.program_id.clone(),
                        requeue_dead_letters: true,
                        reset_backoff: true,
                    }),
                    cli_hint: Some(format!(
                        "lodestone steer unstick --program {}",
                        st.program_id
                    )),
                }),
                triggered_at_unix: now,
            });
        }

        // 5. WafBackoffStorm (Warn)
        for wf in input.waf_storms {
            if !wf.ewma_throttle_rate.is_finite() {
                continue;
            }
            if wf.ewma_throttle_rate < 0.5 && wf.consecutive_throttles < 3 {
                continue;
            }
            let cur = wf.current_rps;
            let reduced_rps = if cur.is_finite() && cur > 0.0 {
                (cur * 0.5).max(0.1).min(cur)
            } else {
                0.1
            };
            let display_cur = if cur.is_finite() && cur > 0.0 {
                cur
            } else {
                0.1
            };
            let clean_host = redactor.redact_str(&wf.host).0;
            alerts.push(AlertItem {
                id: alert_id("waf_storm", Some(&wf.program_id), Some(&clean_host)),
                severity: AlertSeverity::Warn,
                kind: AlertKind::WafBackoffStorm,
                program_id: Some(wf.program_id.clone()),
                asset_canonical: Some(clean_host.clone()),
                title: format!(
                    "WAF/429 backoff storm on {} ({:.0}% throttle)",
                    clean_host,
                    wf.ewma_throttle_rate * 100.0
                ),
                detail: format!(
                    "consecutive_throttles={} current_rps={:.2} -> consider dialing to {:.2} RPS",
                    wf.consecutive_throttles, display_cur, reduced_rps
                ),
                remediation: Some(AlertRemediation {
                    label: format!("Dial RPS to {:.2} (d / Enter)", reduced_rps),
                    key_hint: Some("d".into()),
                    steering_action: Some(SteeringAction::SetRpsCap {
                        program_id: wf.program_id.clone(),
                        max_rps: reduced_rps,
                    }),
                    cli_hint: Some(format!(
                        "lodestone steer rps --program {} --max-rps {:.2}",
                        wf.program_id, reduced_rps
                    )),
                }),
                triggered_at_unix: now,
            });
        }

        // 6a. HighEvTestAccountNeeded from BatchPartitionPlan onboarding queues
        let onboarding = input
            .auth_plan
            .self_service_account_queue
            .iter()
            .chain(input.auth_plan.provisioned_account_wait_queue.iter())
            .take(8);
        for item in onboarding {
            let sev = if item.estimated_auth_ev_uplift_usd >= 500.0 {
                AlertSeverity::Warn
            } else {
                AlertSeverity::Info
            };
            let clean_asset = redactor.redact_str(&item.asset_canonical).0;
            let rule_note = item
                .program_email_rule
                .as_deref()
                .map(|r| format!("; rule={}", redactor.redact_str(r).0))
                .unwrap_or_default();
            alerts.push(AlertItem {
                id: alert_id("test_account", Some(&item.program_id), Some(&clean_asset)),
                severity: sev,
                kind: AlertKind::HighEvTestAccountNeeded,
                program_id: Some(item.program_id.clone()),
                asset_canonical: Some(clean_asset.clone()),
                title: format!(
                    "Need {} test account(s) on {} (+${:.0} EV uplift)",
                    item.accounts_needed, clean_asset, item.estimated_auth_ev_uplift_usd
                ),
                detail: format!(
                    "lane={} self_signup={}{}",
                    execution_lane_label(item.lane),
                    item.self_signup_detected,
                    rule_note
                ),
                remediation: Some(AlertRemediation {
                    label: "Mark test accounts provisioned (a)".into(),
                    key_hint: Some("a".into()),
                    steering_action: Some(SteeringAction::MarkTestAccountsProvisioned {
                        program_id: item.program_id.clone(),
                        asset_canonical: Some(clean_asset),
                        role_count: item.accounts_needed.clamp(1, 2),
                        role_labels: Vec::new(),
                        expires_at_unix: None,
                    }),
                    cli_hint: Some(format!(
                        "lodestone steer accounts --program {} --roles {}",
                        item.program_id,
                        item.accounts_needed.clamp(1, 2)
                    )),
                }),
                triggered_at_unix: now,
            });
        }

        // 6b. Pre-expiry (`<24h` or expired) session slot warnings
        for slot in input.sessions {
            if slot.is_expiring_within(now, SESSION_EXPIRY_WARN_SECS) {
                let expired = slot.is_expired(now);
                let remaining_hrs = slot
                    .expires_at_unix
                    .map(|exp| (exp - now).max(0) as f64 / 3600.0)
                    .unwrap_or(0.0);
                // Preserve ALL existing roles for `(program_id, asset_canonical)` so triggering
                // 1-click remediation never erases sibling dual-role sessions.
                let mut sibling_roles: Vec<String> = input
                    .sessions
                    .iter()
                    .filter(|s| {
                        s.program_id == slot.program_id && s.asset_canonical == slot.asset_canonical
                    })
                    .map(|s| s.role_name.clone())
                    .collect();
                let mut seen_roles = BTreeSet::new();
                sibling_roles.retain(|r| seen_roles.insert(r.to_ascii_lowercase()));
                if sibling_roles.is_empty() {
                    sibling_roles.push(slot.role_name.clone());
                }
                sibling_roles.truncate(2);
                let role_count = u8::try_from(sibling_roles.len()).unwrap_or(2).clamp(1, 2);

                let asset_key = slot.asset_canonical.as_deref().unwrap_or("*");
                let id_key = format!("{asset_key}:{}", slot.role_name);
                alerts.push(AlertItem {
                    id: alert_id("session_expiry", Some(&slot.program_id), Some(&id_key)),
                    severity: AlertSeverity::Warn,
                    kind: AlertKind::HighEvTestAccountNeeded,
                    program_id: Some(slot.program_id.clone()),
                    asset_canonical: slot.asset_canonical.clone(),
                    title: if expired {
                        format!(
                            "Test account `{}` expired on {}",
                            slot.role_name, slot.program_id
                        )
                    } else {
                        format!(
                            "Test account `{}` expiring in {:.1}h on {}",
                            slot.role_name, remaining_hrs, slot.program_id
                        )
                    },
                    detail: "Refresh authorized test-account session metadata before dual-role checks pause."
                        .into(),
                    remediation: Some(AlertRemediation {
                        label: "Refresh test account metadata (a)".into(),
                        key_hint: Some("a".into()),
                        steering_action: Some(SteeringAction::MarkTestAccountsProvisioned {
                            program_id: slot.program_id.clone(),
                            asset_canonical: slot.asset_canonical.clone(),
                            role_count,
                            role_labels: sibling_roles,
                            expires_at_unix: Some(now + 7 * 86_400),
                        }),
                        cli_hint: Some(format!(
                            "lodestone steer accounts --program {} --roles {role_count}",
                            slot.program_id
                        )),
                    }),
                    triggered_at_unix: now,
                });
            }
        }

        // 7. CollisionPivotAvailable (Warn)
        for cp in input.collision_pivots {
            if matches!(
                cp.verdict,
                CollisionVerdict::PartialOverlap | CollisionVerdict::HighCollisionDuplicate
            ) && !cp.accepted_pivots.is_empty()
            {
                let clean_target = redactor.redact_str(&cp.target).0;
                alerts.push(AlertItem {
                    id: alert_id("collision_pivot", Some(&cp.program_id), Some(&cp.source_id)),
                    severity: AlertSeverity::Warn,
                    kind: AlertKind::CollisionPivotAvailable,
                    program_id: Some(cp.program_id.clone()),
                    asset_canonical: Some(clean_target),
                    title: format!(
                        "Prior-art collision ({:.0}%) on {} — {} non-colliding pivot(s) ready",
                        cp.collision_prob * 100.0,
                        cp.source_id,
                        cp.accepted_pivots.len()
                    ),
                    detail: format!(
                        "Top pivot: {}",
                        redactor.redact_str(&cp.accepted_pivots[0].title).0
                    ),
                    remediation: Some(AlertRemediation {
                        label: "Force non-colliding pivot (v)".into(),
                        key_hint: Some("v".into()),
                        steering_action: Some(SteeringAction::ForceNonCollidingPivot {
                            program_id: cp.program_id.clone(),
                            source_id: cp.source_id.clone(),
                        }),
                        cli_hint: Some(format!(
                            "lodestone steer pivot --program {} --source-id {}",
                            cp.program_id, cp.source_id
                        )),
                    }),
                    triggered_at_unix: now,
                });
            }
        }

        // 8. AiAutoDemoted (Warn)
        if input.scorecard.auto_demoted {
            alerts.push(AlertItem {
                id: alert_id("ai_auto_demoted", None, None),
                severity: AlertSeverity::Warn,
                kind: AlertKind::AiAutoDemoted,
                program_id: None,
                asset_canonical: None,
                title: "AI AutoDemotionGuard active (Tier-0 fallback weight=0.25)".into(),
                detail: format!(
                    "samples={} bss={:.4} ece={:.4}",
                    input.scorecard.sample_count,
                    input.scorecard.brier_skill_score,
                    input.scorecard.ece
                ),
                remediation: Some(AlertRemediation {
                    label: "Inspect LeJEPA/Venn-Abers/CRC scorecard (Tab 6)".into(),
                    key_hint: Some("6".into()),
                    steering_action: None,
                    cli_hint: Some("lodestone scorecard --json".into()),
                }),
                triggered_at_unix: now,
            });
        }

        // 9. DependencyDegraded (Warn for cvd/core recon bins, Info for optional siblings)
        // Suppress transient background-probing placeholders (`#267 #4`) so one-shot `alerts` /
        // `tui --once` runs on healthy hosts never emit false-positive degraded alerts.
        for dep in input
            .doctor
            .degraded_items
            .iter()
            .filter(|d| !is_transient_probing_status(&d.status))
            .take(6)
        {
            let sev = if dep.category == "cvd" || dep.category == "core_recon" {
                AlertSeverity::Warn
            } else {
                AlertSeverity::Info
            };
            alerts.push(AlertItem {
                id: alert_id("dep_degraded", None, Some(&dep.name)),
                severity: sev,
                kind: AlertKind::DependencyDegraded,
                program_id: None,
                asset_canonical: None,
                title: format!("Dependency degraded: {} ({})", dep.name, dep.status),
                detail: dep.remediation_hint.clone(),
                remediation: Some(AlertRemediation {
                    label: "View DependencyDoctor remediation (Tab 6)".into(),
                    key_hint: Some("6".into()),
                    steering_action: None,
                    cli_hint: Some(dep.remediation_hint.clone()),
                }),
                triggered_at_unix: now,
            });
        }

        alerts.sort_by(|a, b| {
            a.severity
                .cmp(&b.severity)
                .then_with(|| a.kind.cmp(&b.kind))
                .then_with(|| a.program_id.cmp(&b.program_id))
                .then_with(|| a.id.cmp(&b.id))
        });
        alerts
    }
}

fn alert_id(prefix: &str, program_id: Option<&str>, key: Option<&str>) -> String {
    let raw = format!(
        "{}:{}:{}",
        prefix,
        program_id.unwrap_or("-"),
        key.unwrap_or("-")
    );
    let digest = blake3_hex(raw.as_bytes());
    let short: String = digest.chars().take(16).collect();
    format!("alt_{short}")
}

/// Builds a compact [`DoctorCompactSummary`] with exact non-destructive remediation commands.
#[must_use]
pub fn summarize_doctor_report(report: &DoctorReport, cached_at_unix: i64) -> DoctorCompactSummary {
    let mut recon_ready = 0_usize;
    let mut degraded_items = Vec::new();
    let core_recon = ["subfinder", "dnsx", "httpx", "nuclei", "katana"];

    for (name, status) in &report.recon_binaries {
        if matches!(status, AdapterStatus::Ready { .. }) {
            recon_ready += 1;
        } else {
            let category = if core_recon.contains(&name.as_str()) {
                "core_recon"
            } else {
                "optional_recon"
            };
            degraded_items.push(DoctorDependencyHint {
                name: name.clone(),
                category: category.to_owned(),
                status: adapter_status_label(status),
                remediation_hint: non_destructive_remediation_hint(name),
            });
        }
    }

    let mut ecosystem_ready = 0_usize;
    for (name, status) in &report.ecosystem.tools {
        if matches!(status, AdapterStatus::Ready { .. }) {
            ecosystem_ready += 1;
        } else if !is_transient_probing_adapter(status) {
            degraded_items.push(DoctorDependencyHint {
                name: name.clone(),
                category: "ecosystem_sibling".to_owned(),
                status: adapter_status_label(status),
                remediation_hint: non_destructive_remediation_hint(name),
            });
        }
    }

    let cvd_ready = matches!(report.cvd_pipeline_status, AdapterStatus::Ready { .. });
    if !cvd_ready && !is_transient_probing_adapter(&report.cvd_pipeline_status) {
        degraded_items.push(DoctorDependencyHint {
            name: "bounty-report-studio".to_owned(),
            category: "cvd".to_owned(),
            status: adapter_status_label(&report.cvd_pipeline_status),
            remediation_hint: non_destructive_remediation_hint("bounty-report-studio"),
        });
    }

    let probing = cached_at_unix == 0
        && (report
            .ecosystem
            .tools
            .values()
            .any(is_transient_probing_adapter)
            || is_transient_probing_adapter(&report.cvd_pipeline_status));

    DoctorCompactSummary {
        recon_ready,
        recon_total: report.recon_binaries.len(),
        ecosystem_ready,
        ecosystem_total: report.ecosystem.tools.len(),
        cvd_ready,
        degraded_items,
        cached_at_unix,
        probing,
        optional_adapters: report.optional_adapters.clone(),
    }
}

fn is_transient_probing_adapter(status: &AdapterStatus) -> bool {
    matches!(
        status,
        AdapterStatus::DegradedNative { reason }
            if reason.contains("probing ") && reason.contains("in background")
    )
}

fn is_transient_probing_status(label: &str) -> bool {
    label.contains("probing ") && label.contains("in background")
}

fn adapter_status_label(status: &AdapterStatus) -> String {
    match status {
        AdapterStatus::Ready { version, .. } => version
            .as_deref()
            .map_or_else(|| "ready".to_owned(), |v| format!("ready ({v})")),
        AdapterStatus::DegradedNative { reason } => format!("degraded_native: {reason}"),
        AdapterStatus::Unavailable { reason } => format!("unavailable: {reason}"),
    }
}

/// Returns an exact, non-destructive setup hint for a degraded recon or sibling dependency.
#[must_use]
pub fn non_destructive_remediation_hint(tool_name: &str) -> String {
    match tool_name {
        "bounty-report-studio" => {
            "Verify Node.js >=20 and set ecosystem.bounty_studio_cli to bounty-report-studio/cli/bounty-studio.mjs".into()
        }
        "caplock" => {
            "Build sibling caplock (`cargo build --release`) and configure `ecosystem.caplock_wrap_addr` (loopback only) for `caplock wrap`".into()
        }
        "bulkhead" => {
            "Build sibling bulkhead (`cargo build --release`) or pass `--ebpf-mode userspace` inside unprivileged pods without compiled bpf/*.bpf.o".into()
        }
        "boresight" => {
            "Ensure BORESIGHT_DATA_DIR and BORESIGHT_DB point to local boresight data and `/usr/bin/python3` is available".into()
        }
        "subfinder" | "dnsx" | "httpx" | "nuclei" | "katana" | "naabu" | "tlsx" => {
            format!("Install ProjectDiscovery `{tool_name}` via `go install -v github.com/projectdiscovery/{tool_name}/v2/cmd/{tool_name}@latest`")
        }
        other => format!("Install or verify `{other}` on PATH (or configure `[ecosystem]` in lodestone.toml)"),
    }
}

// =============================================================================
// UNIFIED CONTROL-PLANE SNAPSHOT & COLLISION QUERY DTOS
// =============================================================================

/// Persistent top-strip metadata carried in [`ControlPlaneSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlPlaneMeta {
    /// LODESTONE binary version.
    pub version: String,
    /// Active hardware pod profile slug (`"2gb"`, `"4gb"`, `"8gb"`).
    pub profile: String,
    /// Active shard index (`0 <= shard_index < shard_total`).
    pub shard_index: u32,
    /// Total shards in the brokerless fleet.
    pub shard_total: u32,
    /// Global daemon pause status.
    pub paused: bool,
    /// `true` when exposed through a `--read-only` UI server.
    pub read_only: bool,
    /// UNIX timestamp (seconds) when this snapshot was synthesized.
    pub generated_at_unix: i64,
    /// Hard non-overridable attestation (always `true`).
    pub zero_auto_submission_enforced: bool,
    /// Random per-process hex identifier minted at `DaemonState` startup so Web UI & TUI
    /// detect server restarts and stale CSRF sessions cleanly (`#385 #3`).
    #[serde(default)]
    pub boot_id: String,
}

/// Counts of SQLite work queue states for Tab 1 overview.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkQueueCounts {
    /// Work units in `Queued` state.
    pub queued: usize,
    /// Work units in `Leased` or `Running` state.
    pub leased_or_running: usize,
    /// Work units in `PausedBackoff` or `FailedRetryable` state.
    pub paused_backoff: usize,
    /// Work units in `FailedPermanent` dead-letter state.
    pub dead_letter: usize,
    /// Work units in `Completed` state.
    pub completed: usize,
}

/// Compact Chaos dataset tracking summary for Tab 1 overview.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChaosOverviewSummary {
    /// Number of tracked Chaos programs in SQLite.
    pub tracked_programs: usize,
    /// Total hashed subdomains stored across `seen_hashes_zblob`.
    pub total_tracked_hashes: u64,
}

/// High-level KPI overview for Tab 1 (`Overview & Alerts`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverviewSummary {
    /// Total persisted programs in SQLite.
    pub programs_total: usize,
    /// Active programs eligible for scheduling.
    pub programs_active: usize,
    /// Programs currently paused or emergency-halted via steering.
    pub programs_paused: usize,
    /// Work queue status breakdown.
    pub work_queue: WorkQueueCounts,
    /// Chaos public dataset summary.
    pub chaos: ChaosOverviewSummary,
    /// Exact SQLite count of findings awaiting human review
    /// (`Corroborated | PendingHumanReview | DisputedNeedsHumanReview`, never truncated).
    pub findings_pending_review: u64,
    /// Cumulative pod-hours saved by STADS optimal stopping.
    pub pod_hours_saved: f64,
    /// Cumulative reverse-prompt-injection / Markov tarpit blocks.
    pub tarpit_blocks: u64,
    /// Total persisted programs in SQLite (matches full catalog even when `programs` rows are capped).
    #[serde(default)]
    pub total_programs_in_db: usize,
    /// Exact total persisted findings in SQLite across all statuses (never truncated).
    #[serde(default)]
    pub total_findings_in_db: u64,
}

/// Per-program steering & operational status row rendered in Tab 2 (`Programs & Steering`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramControlRow {
    /// Canonical program identifier.
    pub program_id: String,
    /// Program display name.
    pub name: String,
    /// Whether this program pays cash bounties (vs VDP).
    pub offers_bounty: bool,
    /// Whether the program is active in canonical scope.
    pub active: bool,
    /// Operator per-program pause flag.
    pub paused: bool,
    /// Operator emergency halt flag.
    pub emergency_halted: bool,
    /// Optional emergency halt rationale.
    pub halt_reason: Option<String>,
    /// Active scheduling focus mode.
    pub focus_mode: ProgramFocusMode,
    /// Effective priority boost multiplier (`[0.25, 4.0]`).
    pub priority_multiplier: f64,
    /// Whether eligible assets are pinned to the 20% Delta Fast-Lane.
    pub pin_fast_lane: bool,
    /// Active RPS cap (clamped `<= policy_max_rps`).
    pub effective_rps_cap: f64,
    /// Hard upper RPS ceiling from `ProgramPolicy`.
    pub policy_max_rps: f64,
    /// Active dead-letter work units recorded after `unstuck_after_unix`.
    pub dead_letter_count: usize,
    /// Work units currently in `PausedBackoff` / retryable state.
    pub backoff_count: usize,
    /// Work units currently queued.
    pub queued_count: usize,
    /// Number of program hosts currently experiencing elevated WAF/429 backoff.
    pub waf_throttled_hosts: usize,
    /// Live provisioned non-expired test-account role count (`0..=2`).
    pub available_role_count: u8,
    /// Number of muted assets for this program.
    pub muted_asset_count: usize,
    /// Bounded (`<= 64`) list of muted canonical asset identifiers for removable UI/TUI chips (`#385 #15`).
    #[serde(default)]
    pub muted_assets: Vec<String>,
    /// Highest ranked EV (`$/pod-sec`) among this program's currently ranked targets.
    pub top_ev_per_pod_sec: f64,
}

/// Enriched target ranking row combining Tier-0 EV, Bandit, Whittle, Rarity (`1–4x`),
/// Value-per-Step (`E[steps]`, `P(reach)`, `VoS`), and Prior-Art Collision assessment (Tab 3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RankedTargetRow {
    /// Base Tier-0 / Bandit / Whittle / Knapsack ranked entry.
    pub entry: RankedTargetEntry,
    /// Statistical rarity assessment (`1.0..=4.0x` multiplier + explainable corner tags).
    pub rarity: RarityAssessment,
    /// Expected remaining MAPTA steps to deterministic corroboration (`>= 1.0`).
    pub expected_steps: f64,
    /// Wald/SPRT reachability probability within step budget (`[0.0, 1.0]`).
    pub reachability_prob: f64,
    /// Expected net bounty per probe step (`$/step`).
    pub value_per_step_usd: f64,
    /// Prior-art duplicate collision classification.
    pub collision_verdict: CollisionVerdict,
    /// Prior-art duplicate collision probability (`[0.0, 1.0]`).
    pub collision_prob: f64,
}

/// Auth lane partition plan + non-secret session metadata rendered in Tab 4.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuthLanesSnapshot {
    /// Shard-scoped 4-lane batch partition plan.
    pub plan: BatchPartitionPlan,
    /// Non-secret provisioned session slot metadata.
    pub sessions: Vec<SessionSlotMetadata>,
}

/// Single colliding finding or hypothesis paired with its accepted [`NonCollidingPivot`]s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollisionPivotItem {
    /// Finding key or hypothesis ID.
    pub source_id: String,
    /// Owning program identifier.
    pub program_id: String,
    /// Redacted target URL or host.
    pub target: String,
    /// Prior-art collision probability in `[0.0, 1.0]`.
    pub collision_prob: f64,
    /// Prior-art collision classification.
    pub verdict: CollisionVerdict,
    /// Ranked non-colliding research pivots ready for gatekeeper approval.
    pub accepted_pivots: Vec<NonCollidingPivot>,
}

/// Compact cross-layer ChainGraph + Bayesian Noisy-OR + Dinic Min-Cut summary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ChainsSummary {
    /// Total compound attack chains synthesized across analyzed programs.
    pub total_chains: usize,
    /// Maximum Bayesian Noisy-OR aggregate sink risk across analyzed programs.
    pub max_bayesian_sink_risk: f64,
    /// Total minimum-effort Dinic cut choke-point nodes identified.
    pub min_cut_node_count: usize,
}

/// Combined Hypothesis FSM, Collision Pivots, and ChainGraph snapshot rendered in Tab 5.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HypothesesAndCollisionsSnapshot {
    /// Active & recent hypotheses from `HypothesisLedger`.
    pub hypotheses: Vec<Hypothesis>,
    /// Colliding items with non-colliding pivots available.
    pub collision_pivots: Vec<CollisionPivotItem>,
    /// Compact compound chain & min-cut metrics.
    pub chains_summary: ChainsSummary,
}

/// Redacted human-review findings queue rendered in Tab 5 (zero auto-submission enforced).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FindingsReviewSnapshot {
    /// Secret-redacted findings persisted in SQLite.
    pub findings: Vec<Finding>,
    /// `true` when `bounty-report-studio` CVD handoff pipeline is ready.
    pub cvd_ready: bool,
    /// Hard non-overridable attestation (always `true`).
    pub zero_auto_submission_enforced: bool,
}

/// Single degraded dependency with an exact non-destructive remediation command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorDependencyHint {
    /// Tool or binary name.
    pub name: String,
    /// Category (`"core_recon"`, `"optional_recon"`, `"ecosystem_sibling"`, `"cvd"`).
    pub category: String,
    /// Current readiness summary.
    pub status: String,
    /// Non-destructive remediation command or setup instruction.
    pub remediation_hint: String,
}

/// Optional non-core external adapter status (e.g. `blood-browser` read-only SPA engine)
/// surfaced in `lodestone doctor` and control-plane health without inflating core `17/17`
/// recon or `11/11` sibling counts (`#408`, `#409`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptionalAdapterStatus {
    /// Adapter binary name (e.g. `"blood-browser"`).
    pub name: String,
    /// Human-readable role label (e.g. `"Optional SPA Engine"`).
    pub role: String,
    /// `true` when the optional binary is installed on standard search directories.
    pub installed: bool,
    /// Underlying [`AdapterStatus`] reported by `BinaryRegistry::optional_adapter_status`.
    pub status: AdapterStatus,
    /// Concise operator note (e.g. `"optional — offline HAR 1.2 ready"`).
    pub note: String,
}

/// Compact cached dependency summary embedded inside [`ControlPlaneSnapshot`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorCompactSummary {
    /// Ready ProjectDiscovery / recon binaries count.
    pub recon_ready: usize,
    /// Total probed recon binaries count.
    pub recon_total: usize,
    /// Ready sibling security suite tools count.
    pub ecosystem_ready: usize,
    /// Total probed sibling tools count.
    pub ecosystem_total: usize,
    /// `true` when `bounty-report-studio` CLI is ready.
    pub cvd_ready: bool,
    /// Degraded dependencies paired with exact non-destructive setup instructions.
    pub degraded_items: Vec<DoctorDependencyHint>,
    /// UNIX timestamp (seconds) when this cached doctor snapshot was captured.
    pub cached_at_unix: i64,
    /// `true` while background binary/sibling/CVD readiness probing is still warming up (`#385 #19`).
    #[serde(default)]
    pub probing: bool,
    /// Optional non-core external adapters (e.g. `blood-browser`) reported separately from core `17/17`.
    #[serde(default)]
    pub optional_adapters: Vec<OptionalAdapterStatus>,
}

/// Live `BehavioralGatekeeper` status, policy, and hash-chain verification report (Tab 6 & MCP).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GatekeeperStatusSnapshot {
    /// Active immutable gatekeeper policy (`allow_llm_override = false`, `enforce_zero_auto_submit = true`).
    pub policy: GatekeeperPolicy,
    /// Cumulative gatekeeper evaluation & tripwire counters.
    pub telemetry: BehavioralTelemetry,
    /// `true` iff cryptographic BLAKE3 receipt chain verification passed end-to-end.
    pub receipt_chain_valid: bool,
    /// Most recent `<= 20` tamper-evident hash-chained receipts.
    pub recent_receipts: Vec<GatekeeperReceipt>,
    /// Current tracked per-key loop-detector ring buffers (`<= 4096`).
    pub tracked_history_keys: usize,
}

/// Combined Gatekeeper, Calibration Scorecard, and DependencyDoctor view for Tab 6.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GatekeeperAndHealthSnapshot {
    /// Live gatekeeper status and receipts.
    pub gatekeeper: GatekeeperStatusSnapshot,
    /// Live Venn-Abers / CRC / STADS / AutoDemotionGuard metrics.
    pub scorecard: CalibrationMetrics,
    /// Cumulative Tier-1 LeJEPA online training steps.
    pub lejepa_train_steps: u64,
    /// Cached dependency readiness summary.
    pub doctor: DoctorCompactSummary,
}

/// Compact summary of `CompetitionEngine` first-mover duplicate races & zombie SLA alerts (Frontier 1).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CompetitionRaceSummary {
    /// Total active programs evaluated.
    pub programs_evaluated: usize,
    /// Number of programs flagged as `ZombieUnresponsive` or `SlowSlaDegraded`.
    pub zombie_program_count: usize,
    /// Shortest remaining first-mover half-life (hours) across evaluated programs (`None` if empty).
    pub shortest_half_life_hours: Option<f64>,
    /// Highest instantaneous crowd intensity observed (`0.0` if empty).
    pub max_crowd_intensity: f64,
    /// Top evaluated program race assessments (sorted by highest `race_urgency_multiplier`, bounded `<= 25`).
    pub assessments: Vec<CompetitionAssessment>,
    /// Programs exhibiting SLA degradation or zombie behavior (bounded `<= 16`).
    pub zombie_alerts: Vec<ProgramLiquidityAssessment>,
}

/// Compact summary of `ComplianceStressMartingale` passive target stress telemetry (Frontier 6).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ComplianceStressSummary {
    /// Number of distinct target origins currently tracked by the compliance martingale.
    pub tracked_origins: usize,
    /// Active throttle/backoff advisories emitted when Ville stress thresholds are crossed (bounded `<= 25`).
    pub active_advisories: Vec<ComplianceThrottleAdvisory>,
}

/// Combined Shapley-value chain attribution & causal root-cause CVD consolidation report (Frontier 5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChainShapleyClusterSnapshot {
    /// Per-program Shapley value & Grabisch-Roubens synergy attribution reports (bounded `<= 16`).
    pub shapley_reports: Vec<ShapleyAttributionReport>,
    /// Consolidated root-cause CVD bundle plan preventing self-duplicate reports.
    pub root_cause_clusters: Option<RootCauseClusterReport>,
    /// Total self-duplicate disclosure reports prevented across clustered findings.
    pub total_self_duplicates_prevented: usize,
    /// Unconditional zero-auto-submission attestation (always `true`).
    pub auto_submit_prohibited: bool,
}

impl Default for ChainShapleyClusterSnapshot {
    fn default() -> Self {
        Self {
            shapley_reports: Vec::new(),
            root_cause_clusters: None,
            total_self_duplicates_prevented: 0,
            auto_submit_prohibited: true,
        }
    }
}

/// Compact summary of `BlastRadiusCorrelator` cross-program authorized opportunities & portfolio HHI (Frontier 3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlastRadiusSnapshot {
    /// Portfolio vendor-concentration Herfindahl-Hirschman Index (`HHI`) & top vendor shares.
    pub portfolio_hhi: PortfolioHhiSummary,
    /// Per-source-program cross-program blast-radius reports (FIDES Public+Declassified only, bounded `<= 8`).
    pub reports: Vec<BlastRadiusReport>,
    /// Flattened top cross-program opportunities sorted by `blast_ev_usd` (bounded `<= 25`).
    /// Every opportunity strictly enforces `requires_target_scope_recheck`,
    /// `requires_gatekeeper_approval`, `independent_oracle_required`, and `auto_submit_prohibited`.
    pub top_opportunities: Vec<CrossProgramOpportunity>,
    /// Unconditional zero-auto-submission attestation (always `true`).
    pub auto_submit_prohibited: bool,
}

impl Default for BlastRadiusSnapshot {
    fn default() -> Self {
        Self {
            portfolio_hhi: PortfolioHhiSummary {
                total_assets: 0,
                distinct_vendors: 0,
                hhi: 0.0,
                effective_vendor_count: 0.0,
                top_vendor_shares: Vec::new(),
            },
            reports: Vec::new(),
            top_opportunities: Vec::new(),
            auto_submit_prohibited: true,
        }
    }
}

/// Unified snapshot of all 6 SOTA Frontier analytical engines embedded inside [`ControlPlaneSnapshot`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FrontiersSnapshot {
    /// Frontier 1: First-mover duplicate-race half-lives & Empirical-Bayes zombie program SLA summary.
    #[serde(default)]
    pub race_summary: CompetitionRaceSummary,
    /// Frontier 2: Passive 6-axis security-posture lattice regressions & Page-Hinkley boiling-frog summary.
    #[serde(default)]
    pub posture_regressions: PostureDriftSummary,
    /// Frontier 3: FIDES-gated cross-program authorized blast-radius opportunities & portfolio HHI.
    #[serde(default)]
    pub blast_radius: BlastRadiusSnapshot,
    /// Frontier 4: Multi-hypothesis EIG-ROI action rankings, passive role-policy anomalies & marginal test-account ROI.
    #[serde(default)]
    pub eig_policy_summary: Vec<EigPolicySummary>,
    /// Frontier 5: Shapley-value chain attributions & causal root-cause CVD consolidation clusters.
    #[serde(default)]
    pub shapley_clusters: ChainShapleyClusterSnapshot,
    /// Frontier 6a: Wang-Ramdas e-BH fleet-wide finite-sample FDR certificate across hypotheses.
    #[serde(default)]
    pub fdr_certificate: Option<FdrCertificate>,
    /// Frontier 6b: Passive per-origin compliance stress martingale advisories.
    #[serde(default)]
    pub compliance_stress: ComplianceStressSummary,
}

/// Extended calibration scorecard bundled with Frontier 6 SAVI/e-BH FDR certificate and
/// passive compliance stress martingale status (`lodestone scorecard --fdr`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScorecardWithFdr {
    /// Core Venn-Abers / Conformal Risk Control / STADS calibration scorecard.
    pub scorecard: CalibrationMetrics,
    /// Wang-Ramdas e-BH fleet-wide finite-sample FDR certificate.
    pub fdr_certificate: FdrCertificate,
    /// Passive per-origin compliance stress martingale summary.
    pub compliance_stress: ComplianceStressSummary,
}

/// Unified, secret-redacted, bounded control-plane snapshot powering `lodestone tui`,
/// `GET /api/control-plane`, and live operator workflows.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlPlaneSnapshot {
    /// Persistent top-strip metadata.
    pub meta: ControlPlaneMeta,
    /// Live pod memory watchdog snapshot.
    pub watchdog: WatchdogSnapshot,
    /// Sorted actionable alerts (`Critical > Warn > Info`).
    pub alerts: Vec<AlertItem>,
    /// Alert severity counters.
    pub alert_counts: AlertCounts,
    /// Tab 1 KPI overview.
    pub overview: OverviewSummary,
    /// Tab 2 per-program steering & queue status rows.
    pub programs: Vec<ProgramControlRow>,
    /// Tab 3 EV + Rarity + Value-per-Step + Collision rankings.
    pub rankings: Vec<RankedTargetRow>,
    /// Tab 4 4-lane batch partition plan & non-secret session metadata.
    pub auth_lanes: AuthLanesSnapshot,
    /// Tab 5 hypotheses, collision pivots, and compound chain summary.
    pub hypotheses_and_collisions: HypothesesAndCollisionsSnapshot,
    /// Tab 5 redacted human-review findings queue.
    pub findings_review: FindingsReviewSnapshot,
    /// Tab 6 gatekeeper telemetry, receipts, scorecard, and dependency doctor.
    pub gatekeeper_and_health: GatekeeperAndHealthSnapshot,
    /// Additive SOTA Wave 1-2 frontier analytical summaries across all 6 engines.
    #[serde(default)]
    pub frontiers: FrontiersSnapshot,
    /// Bounded (`<= 100`, newest-first) live under-the-hood execution log entries.
    #[serde(default)]
    pub recent_activity: Vec<ActivityLogEntry>,
}

/// Input selector for `DaemonState::check_collision_and_pivots`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CollisionCheckQuery {
    /// Look up an existing persisted finding by `finding_key`.
    FindingKey {
        /// Canonical finding deduplication key.
        finding_key: String,
    },
    /// Look up an existing persisted hypothesis by `(program_id, hypothesis_id)`.
    HypothesisId {
        /// Owning program identifier.
        program_id: String,
        /// Hypothesis identifier.
        hypothesis_id: String,
    },
    /// Evaluate an ad-hoc [`CollisionCandidate`] directly against the indexed corpus.
    Candidate {
        /// Candidate target/CWE/component profile.
        candidate: Box<CollisionCandidate>,
    },
}

/// Combined prior-art collision assessment and ranked non-colliding pivot advisory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollisionCheckResult {
    /// 5-axis bounded prior-art collision assessment.
    pub assessment: CollisionAssessment,
    /// Ranked non-colliding authorized bug bounty pivots with mandatory governance flags.
    pub advisory: PivotAdvisoryReport,
}

#[cfg(test)]
mod tests {
    use lodestone_core::{now_unix_secs, Platform, PodProfile, ShardConfig};
    use lodestone_evidence::{NonCollidingPivot, PivotSource};
    use lodestone_runner::{
        BatchExecutionLane, BatchWorkerAllocation, DetectedAuthMechanism, TestAccountActionItem,
    };
    use tempfile::tempdir;
    use zeroize::Zeroizing;

    use super::*;
    use crate::watchdog::{MemoryReading, MemorySource};

    #[test]
    fn steering_controller_persists_0600_atomically_and_rejects_symlinks() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join(STEERING_STATE_FILENAME);
        let mut ctrl = SteeringController::load_or_default(path.clone()).expect("init empty");
        {
            let st = ctrl.entry_mut("hackerone:acme");
            st.paused = true;
            st.priority_multiplier = sanitize_boost(9.9);
            st.focus_mode = ProgramFocusMode::RareCornersFirst;
            st.muted_assets.insert("noisy.acme.example".into());
        }
        ctrl.sessions_mut().mark_provisioned(
            "hackerone:acme",
            Some("app.acme.example"),
            2,
            &["user_a".into(), "user_b".into()],
            Some(now_unix_secs() + 3600),
            now_unix_secs(),
        );
        ctrl.save_atomic().expect("save atomic");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "steering-state.json must be 0o600");
        }

        let reloaded = SteeringController::load_or_default(path.clone()).expect("reload");
        let st = reloaded.program_state("hackerone:acme");
        assert!(st.paused);
        assert_eq!(st.priority_multiplier, MAX_PRIORITY_BOOST);
        assert_eq!(st.focus_mode, ProgramFocusMode::RareCornersFirst);
        assert!(st.muted_assets.contains("noisy.acme.example"));
        assert_eq!(
            reloaded.sessions().available_role_count(
                "hackerone:acme",
                Some("app.acme.example"),
                now_unix_secs()
            ),
            2
        );

        #[cfg(unix)]
        {
            let real = dir.path().join("real.json");
            let link = dir.path().join("link.json");
            std::fs::write(&real, "{}").unwrap();
            std::os::unix::fs::symlink(&real, &link).unwrap();
            assert!(SteeringController::load_or_default(link.clone()).is_err());
            let bad_ctrl = SteeringController {
                state_path: link,
                programs: BTreeMap::new(),
                sessions: SessionRegistry::default(),
            };
            assert!(bad_ctrl.save_atomic().is_err());
        }
    }

    #[test]
    fn session_registry_never_persists_runtime_secrets_and_flags_pre_expiry() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join(STEERING_STATE_FILENAME);
        let mut ctrl = SteeringController::load_or_default(path.clone()).expect("empty");
        let now = 1_750_000_000_i64;

        let mut headers = BTreeMap::new();
        headers.insert(
            "Authorization".to_owned(),
            Zeroizing::new("Bearer SUPER_SECRET_TOKEN_XYZ".to_owned()),
        );
        let profile = AuthProfile {
            role_name: "user_a".into(),
            headers,
            owner_canaries: vec!["alice@test.local".into()],
        };
        ctrl.sessions_mut().register_runtime_profile(
            "hackerone:acme",
            Some("app.acme.example".to_owned()),
            profile,
            Some(now + 12 * 3600),
            now,
        );
        ctrl.save_atomic().expect("save");

        let disk_text = std::fs::read_to_string(&path).expect("read disk");
        assert!(
            !disk_text.contains("SUPER_SECRET_TOKEN_XYZ"),
            "session token must NEVER touch steering-state.json"
        );
        assert!(disk_text.contains("Authorization"));
        assert_eq!(
            ctrl.sessions()
                .available_role_count("hackerone:acme", Some("app.acme.example"), now),
            1
        );
        assert_eq!(
            ctrl.sessions()
                .expiring_soon(now, SESSION_EXPIRY_WARN_SECS)
                .len(),
            1
        );
        // Once expired, role count drops back to 0 automatically.
        assert_eq!(
            ctrl.sessions().available_role_count(
                "hackerone:acme",
                Some("app.acme.example"),
                now + 13 * 3600
            ),
            0
        );
    }

    #[test]
    fn alert_engine_emits_all_9_kinds_sorted_deterministically_and_redacts_secrets() {
        let now = 1_750_000_000_i64;
        let wd = WatchdogSnapshot {
            reading: MemoryReading {
                used_bytes: 1_900_000_000,
                limit_bytes: 2_000_000_000,
                source: MemorySource::Mock,
            },
            usage_pct: 95.0,
            pressure: MemoryPressureLevel::PreemptLowestEv,
            spawns_paused: true,
            throttled: true,
            wal_truncated: true,
            preempted_work_id: None,
            active_children: 1,
            evaluated_at_unix: now,
        };
        let gk = BehavioralTelemetry {
            blocked_auto_submit: 1,
            ..BehavioralTelemetry::default()
        };
        let sc = CalibrationMetrics {
            sample_count: 80,
            auto_demoted: true,
            ..CalibrationMetrics::default()
        };
        let findings = vec![Finding {
            finding_key: "fk_1".into(),
            program_id: "hackerone:acme".into(),
            platform: Platform::HackerOne,
            target_url: format!(
                "https://api.acme.example/?key={}",
                ["AKIA", "IOSFODNN7EXAMPLE"].concat()
            ),
            rule_id: "r1".into(),
            matcher_name: "m1".into(),
            title: "Exposed admin export".into(),
            severity: lodestone_core::FindingSeverity::High,
            status: FindingStatus::PendingHumanReview,
            cwe_id: Some("CWE-306".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(8.0),
            redacted_evidence: "ok".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: now,
            last_seen_unix: now,
        }];
        let stuck = vec![StuckProgramObservation {
            program_id: "hackerone:acme".into(),
            dead_letter_count: 3,
            overdue_backoff_count: 1,
        }];
        let waf = vec![WafStormObservation {
            program_id: "hackerone:acme".into(),
            host: "api.acme.example".into(),
            ewma_throttle_rate: 0.75,
            consecutive_throttles: 4,
            current_rps: 4.0,
        }];
        let auth_plan = BatchPartitionPlan {
            pod_profile: PodProfile::Small2Gb,
            shard: ShardConfig::default(),
            targets_seen: 1,
            targets_owned_by_shard: 1,
            targets_skipped_other_shards: 0,
            immediate_unauth: Vec::new(),
            immediate_credentialed: Vec::new(),
            self_service_account_queue: vec![TestAccountActionItem {
                program_id: "hackerone:acme".into(),
                asset_canonical: "app.acme.example".into(),
                lane: BatchExecutionLane::SelfServiceAccountQueue,
                accounts_needed: 2,
                self_signup_detected: true,
                signup_url_hints: vec!["/signup".into()],
                program_email_rule: Some("+wearehackerone.com".into()),
                mechanisms: BTreeSet::from([DetectedAuthMechanism::MultiTenantOrgId]),
                estimated_auth_ev_uplift_usd: 1200.0,
                rationale: vec!["dual-role IDOR".into()],
            }],
            provisioned_account_wait_queue: Vec::new(),
            worker_allocation: BatchWorkerAllocation::default(),
            wasted_auth_wall_probes_avoided: 24,
            total_unlocked_ev_if_provisioned_usd: 1200.0,
        };
        let sessions = vec![SessionSlotMetadata {
            program_id: "hackerone:acme".into(),
            asset_canonical: None,
            role_name: "user_a".into(),
            header_names: vec!["Authorization".into()],
            provisioned_at_unix: now - 86_400,
            expires_at_unix: Some(now + 3600),
            verified_healthy: true,
        }];
        let collision_pivots = vec![CollisionPivotItem {
            source_id: "fk_1".into(),
            program_id: "hackerone:acme".into(),
            target: "https://api.acme.example/v1/users/1".into(),
            collision_prob: 0.85,
            verdict: CollisionVerdict::HighCollisionDuplicate,
            accepted_pivots: vec![NonCollidingPivot {
                pivot_id: "pv_1".into(),
                source: PivotSource::BoresightLateral,
                title: "Check CWE-862 on sibling export".into(),
                target_component: "api".into(),
                target_endpoint_template: "/v1/export".into(),
                target_cwe: Some("CWE-862".into()),
                root_cause_tokens: vec!["export".into()],
                root_cause_fingerprint: "fp1".into(),
                expected_collision_prob_after_pivot: 0.12,
                collision_prob_reduction: 0.73,
                novelty_score: 0.9,
                priority_score: 0.88,
                recommended_probe: lodestone_core::ProbeAction::AuthzDiffCheck,
                analytical_rationale: "distinct route".into(),
                chain_evidence: None,
                requires_gatekeeper_approval: true,
                requires_oracle_verification: true,
                auto_submit_prohibited: true,
            }],
        }];
        let doctor = DoctorCompactSummary {
            recon_ready: 1,
            recon_total: 2,
            ecosystem_ready: 1,
            ecosystem_total: 1,
            cvd_ready: false,
            degraded_items: vec![DoctorDependencyHint {
                name: "bounty-report-studio".into(),
                category: "cvd".into(),
                status: "unavailable".into(),
                remediation_hint: non_destructive_remediation_hint("bounty-report-studio"),
            }],
            cached_at_unix: now,
            probing: false,
            optional_adapters: Vec::new(),
        };

        let alerts = AlertEngine::evaluate(&AlertEvaluationInput {
            now_unix: now,
            watchdog: &wd,
            gatekeeper_telemetry: &gk,
            tarpit_blocks: 0,
            scorecard: &sc,
            findings: &findings,
            stuck_programs: &stuck,
            waf_storms: &waf,
            auth_plan: &auth_plan,
            sessions: &sessions,
            collision_pivots: &collision_pivots,
            doctor: &doctor,
        });

        // Verify all 9 alert kinds present + deterministic severity ordering + secret redaction!
        let kinds: BTreeSet<AlertKind> = alerts.iter().map(|a| a.kind).collect();
        assert_eq!(kinds.len(), 9, "all 9 alert kinds must be emitted");
        for win in alerts.windows(2) {
            assert!(win[0].severity <= win[1].severity);
        }
        let counts = AlertCounts::from_alerts(&alerts);
        assert!(counts.critical >= 4);
        assert!(counts.warn >= 5);
        let finding_alert = alerts
            .iter()
            .find(|a| a.kind == AlertKind::FindingPendingHumanReview)
            .expect("finding alert");
        let rem = finding_alert.remediation.as_ref().expect("remediation");
        assert!(
            rem.label.contains("(Tab 3)"),
            "FindingPendingHumanReview label must point to Tab 3, got: {}",
            rem.label
        );
        assert_eq!(rem.key_hint.as_deref(), Some("3"));
        assert!(
            alerts
                .iter()
                .all(|a| !a.detail.contains(&["AKIA", "IOSFODNN7EXAMPLE"].concat())),
            "secrets must be redacted from alert details"
        );
    }

    #[test]
    fn focus_mode_cycles_and_steering_actions_roundtrip_json() {
        let mut m = ProgramFocusMode::All;
        m = m.cycle_next();
        assert_eq!(m, ProgramFocusMode::RareCornersFirst);
        m = m.cycle_next();
        assert_eq!(m, ProgramFocusMode::FreshDeltasOnly);
        m = m.cycle_next();
        assert_eq!(m, ProgramFocusMode::CredentialedOnly);
        m = m.cycle_next();
        assert_eq!(m, ProgramFocusMode::All);

        let samples = vec![
            SteeringAction::PauseProgram {
                program_id: "hackerone:a".into(),
            },
            SteeringAction::ResumeProgram {
                program_id: "hackerone:a".into(),
            },
            SteeringAction::BoostPriority {
                program_id: "hackerone:a".into(),
                multiplier: 2.5,
                pin_fast_lane: true,
            },
            SteeringAction::UnstickProgram {
                program_id: "hackerone:a".into(),
                requeue_dead_letters: true,
                reset_backoff: true,
            },
            SteeringAction::SetRpsCap {
                program_id: "hackerone:a".into(),
                max_rps: 2.0,
            },
            SteeringAction::SetFocusMode {
                program_id: "hackerone:a".into(),
                mode: ProgramFocusMode::RareCornersFirst,
            },
            SteeringAction::MuteAsset {
                program_id: "hackerone:a".into(),
                asset_canonical: "docs.a.test".into(),
                muted: true,
            },
            SteeringAction::MarkTestAccountsProvisioned {
                program_id: "hackerone:a".into(),
                asset_canonical: None,
                role_count: 2,
                role_labels: vec!["u1".into(), "u2".into()],
                expires_at_unix: None,
            },
            SteeringAction::ForceNonCollidingPivot {
                program_id: "hackerone:a".into(),
                source_id: "fk_1".into(),
            },
            SteeringAction::EmergencyHaltProgram {
                program_id: "hackerone:a".into(),
                reason: "manual stop".into(),
            },
        ];
        for act in samples {
            let enc = serde_json::to_string(&act).expect("encode");
            let dec: SteeringAction = serde_json::from_str(&enc).expect("decode");
            assert_eq!(act, dec);
            assert_eq!(dec.program_id(), "hackerone:a");
            assert!(!dec.action_name().is_empty());
        }
    }

    #[test]
    fn session_registry_runtime_profiles_for_and_slot_cap() {
        let now = now_unix_secs();
        let mut reg = SessionRegistry::default();
        let mut headers = BTreeMap::new();
        headers.insert(
            "Authorization".to_owned(),
            Zeroizing::new("Bearer synthetic-test-token".to_owned()),
        );
        let prog_wide = AuthProfile {
            role_name: "user_a".to_owned(),
            headers: headers.clone(),
            owner_canaries: Vec::new(),
        };
        let asset_only = AuthProfile {
            role_name: "user_b".to_owned(),
            headers,
            owner_canaries: Vec::new(),
        };
        reg.register_runtime_profile("hackerone:acme", None, prog_wide, Some(now + 3600), now);
        reg.register_runtime_profile(
            "hackerone:acme",
            Some("api.acme.example".to_owned()),
            asset_only,
            Some(now + 3600),
            now,
        );

        let for_api = reg.runtime_profiles_for("hackerone:acme", Some("API.ACME.EXAMPLE"));
        assert_eq!(for_api.len(), 2);
        let for_other_asset = reg.runtime_profiles_for("hackerone:acme", Some("blog.acme.example"));
        assert_eq!(for_other_asset.len(), 1);
        assert_eq!(for_other_asset[0].role_name, "user_a");
        let for_all = reg.runtime_profiles_for("hackerone:acme", None);
        assert_eq!(for_all.len(), 2);
        assert!(reg.runtime_profiles_for("hackerone:other", None).is_empty());
    }

    #[test]
    fn alert_engine_covers_memory_throttle_suppresses_probing_and_fixes_caplock_bulkhead_hints() {
        let now = now_unix_secs();
        let wd_throttle = WatchdogSnapshot {
            reading: MemoryReading {
                used_bytes: 1600 * 1024 * 1024,
                limit_bytes: 2048 * 1024 * 1024,
                source: MemorySource::Mock,
            },
            usage_pct: 78.1,
            pressure: MemoryPressureLevel::Throttle,
            spawns_paused: false,
            throttled: true,
            wal_truncated: false,
            preempted_work_id: None,
            active_children: 1,
            evaluated_at_unix: now,
        };

        // Doctor with transient "probing ... in background..." must produce ZERO degraded_items (#267 #4).
        let mut eco_tools = BTreeMap::new();
        eco_tools.insert(
            "caplock".to_owned(),
            AdapterStatus::DegradedNative {
                reason: "probing sibling suite in background...".to_owned(),
            },
        );
        eco_tools.insert(
            "bulkhead".to_owned(),
            AdapterStatus::Ready {
                location: "/usr/local/bin/bulkhead".to_owned(),
                version: Some("0.5.0".to_owned()),
            },
        );
        let mut recon = BTreeMap::new();
        recon.insert(
            "subfinder".to_owned(),
            AdapterStatus::Ready {
                location: "/usr/local/bin/subfinder".to_owned(),
                version: Some("2.6.0".to_owned()),
            },
        );
        let doc_report = DoctorReport {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            pod_budget: PodProfile::Small2Gb.budget(),
            shard_index: 0,
            shard_total: 1,
            watchdog: wd_throttle.clone(),
            data_dir_writable: true,
            recon_binaries: recon,
            ecosystem: lodestone_bridges::EcosystemDoctorReport {
                suite_root: PathBuf::from("."),
                pinned_python: PathBuf::from("/usr/bin/python3"),
                tools: eco_tools,
                metadata: BTreeMap::new(),
                diagnostics: Vec::new(),
            },
            cvd_pipeline_status: AdapterStatus::DegradedNative {
                reason: "probing Node.js >=20 & bounty-report-studio readiness in background..."
                    .to_owned(),
            },
            optional_adapters: Vec::new(),
            zero_auto_submission_enforced: true,
        };
        let summary = summarize_doctor_report(&doc_report, 0);
        assert!(
            summary.degraded_items.is_empty(),
            "transient background probing placeholders must not generate degraded_items: {:?}",
            summary.degraded_items
        );

        let empty_auth_plan = BatchPartitionPlan {
            pod_profile: PodProfile::Small2Gb,
            shard: ShardConfig::default(),
            targets_seen: 0,
            targets_owned_by_shard: 0,
            targets_skipped_other_shards: 0,
            immediate_unauth: Vec::new(),
            immediate_credentialed: Vec::new(),
            self_service_account_queue: Vec::new(),
            provisioned_account_wait_queue: Vec::new(),
            worker_allocation: BatchWorkerAllocation::default(),
            wasted_auth_wall_probes_avoided: 0,
            total_unlocked_ev_if_provisioned_usd: 0.0,
        };

        // AlertEngine emits Warn PodMemoryPressure for Throttle and ZERO DependencyDegraded for probing placeholders.
        let alerts = AlertEngine::evaluate(&AlertEvaluationInput {
            now_unix: now,
            watchdog: &wd_throttle,
            gatekeeper_telemetry: &BehavioralTelemetry::default(),
            tarpit_blocks: 0,
            scorecard: &CalibrationMetrics::default(),
            findings: &[],
            stuck_programs: &[],
            waf_storms: &[],
            auth_plan: &empty_auth_plan,
            sessions: &[],
            collision_pivots: &[],
            doctor: &summary,
        });
        assert!(alerts.iter().any(|a| {
            a.kind == AlertKind::PodMemoryPressure && a.severity == AlertSeverity::Warn
        }));
        assert!(!alerts
            .iter()
            .any(|a| a.kind == AlertKind::DependencyDegraded));

        // #267 #8: caplock hint mentions caplock wrap (NOT --ebpf-mode userspace); bulkhead mentions --ebpf-mode userspace.
        let caplock_hint = non_destructive_remediation_hint("caplock");
        assert!(caplock_hint.contains("caplock wrap"));
        assert!(!caplock_hint.contains("--ebpf-mode userspace"));
        let bulkhead_hint = non_destructive_remediation_hint("bulkhead");
        assert!(bulkhead_hint.contains("--ebpf-mode userspace"));

        // #273 #21: muted_assets cap enforced cleanly.
        let dir = tempdir().expect("tempdir");
        let mut ctrl =
            SteeringController::load_or_default(dir.path().join(STEERING_STATE_FILENAME))
                .expect("load");
        for i in 0..MAX_MUTED_ASSETS_PER_PROGRAM {
            ctrl.insert_muted_asset_capped("hackerone:acme", format!("a{i}.acme.example"))
                .expect("within cap");
        }
        assert!(ctrl
            .insert_muted_asset_capped("hackerone:acme", "overflow.acme.example".into())
            .is_err());

        // Exercise remaining enums, defaults, eviction cap, doctor hints, and corrupt-file error path.
        assert_eq!(ctrl.state_path(), dir.path().join(STEERING_STATE_FILENAME));
        assert!(default_true());
        assert!((default_priority_multiplier() - 1.0).abs() < f64::EPSILON);
        assert_eq!(default_role_label(0), "role_user_a");
        assert_eq!(default_role_label(1), "role_user_b");
        assert_eq!(default_role_label(2), "role_2");

        for (mode, s) in [
            (ProgramFocusMode::All, "all"),
            (ProgramFocusMode::RareCornersFirst, "rare_corners_first"),
            (ProgramFocusMode::FreshDeltasOnly, "fresh_deltas_only"),
            (ProgramFocusMode::CredentialedOnly, "credentialed_only"),
        ] {
            assert_eq!(mode.as_str(), s);
        }
        for (sev, s) in [
            (AlertSeverity::Critical, "critical"),
            (AlertSeverity::Warn, "warn"),
            (AlertSeverity::Info, "info"),
        ] {
            assert_eq!(sev.as_str(), s);
        }
        for (kind, s) in [
            (
                AlertKind::FindingPendingHumanReview,
                "finding_pending_human_review",
            ),
            (AlertKind::GatekeeperTripwire, "gatekeeper_tripwire"),
            (AlertKind::PodMemoryPressure, "pod_memory_pressure"),
            (AlertKind::StuckProgram, "stuck_program"),
            (AlertKind::WafBackoffStorm, "waf_backoff_storm"),
            (
                AlertKind::HighEvTestAccountNeeded,
                "high_ev_test_account_needed",
            ),
            (
                AlertKind::CollisionPivotAvailable,
                "collision_pivot_available",
            ),
            (AlertKind::AiAutoDemoted, "ai_auto_demoted"),
            (AlertKind::DependencyDegraded, "dependency_degraded"),
        ] {
            assert_eq!(kind.as_str(), s);
        }

        // Exercise MAX_STEERING_PROGRAMS eviction cap cleanly.
        let mut cap_ctrl =
            SteeringController::load_or_default(dir.path().join("cap-steer.json")).expect("load");
        for i in 0..=(MAX_STEERING_PROGRAMS + 2) {
            let st = cap_ctrl.entry_mut(&format!("hackerone:prog_{i:04}"));
            st.updated_at_unix = i as i64;
        }
        assert!(cap_ctrl.all_programs().len() <= MAX_STEERING_PROGRAMS);

        // Exercise degraded core/optional recon, CVD unavailable, Ready labels, and all hints.
        assert_eq!(
            adapter_status_label(&AdapterStatus::Ready {
                location: "/bin/x".into(),
                version: Some("1.0".into())
            }),
            "ready (1.0)"
        );
        assert_eq!(
            adapter_status_label(&AdapterStatus::Ready {
                location: "/bin/x".into(),
                version: None
            }),
            "ready"
        );
        assert!(non_destructive_remediation_hint("boresight").contains("BORESIGHT_DB"));
        assert!(non_destructive_remediation_hint("httpx").contains("projectdiscovery/httpx"));
        assert!(non_destructive_remediation_hint("bounty-report-studio").contains("Node.js"));
        assert!(non_destructive_remediation_hint("custom-tool").contains("custom-tool"));

        let mut recon_deg = BTreeMap::new();
        recon_deg.insert(
            "httpx".into(),
            AdapterStatus::Unavailable {
                reason: "not found".into(),
            },
        );
        recon_deg.insert(
            "mapcidr".into(),
            AdapterStatus::DegradedNative {
                reason: "optional".into(),
            },
        );
        let doc_deg = DoctorReport {
            recon_binaries: recon_deg,
            cvd_pipeline_status: AdapterStatus::Unavailable {
                reason: "node missing".into(),
            },
            ..doc_report
        };
        let deg_sum = summarize_doctor_report(&doc_deg, now);
        assert!(deg_sum
            .degraded_items
            .iter()
            .any(|d| d.category == "core_recon"));
        assert!(deg_sum
            .degraded_items
            .iter()
            .any(|d| d.category == "optional_recon"));
        assert!(deg_sum.degraded_items.iter().any(|d| d.category == "cvd"));

        // Corrupt persisted steering JSON fails closed.
        let corrupt = dir.path().join("corrupt.json");
        std::fs::write(&corrupt, "{not-valid-json").expect("write corrupt");
        assert!(SteeringController::load_or_default(corrupt).is_err());

        // Oversized steering file fails closed (#320 #32).
        let huge = dir.path().join("huge.json");
        std::fs::write(&huge, vec![b' '; MAX_STEERING_FILE_BYTES + 16]).expect("write huge");
        assert!(SteeringController::load_or_default(huge).is_err());

        // SessionRegistry::register_runtime_profile enforces MAX_STEERING_SESSION_SLOTS (#320 #7).
        let mut reg = SessionRegistry::default();
        for i in 0..=(MAX_STEERING_SESSION_SLOTS + 3) {
            reg.register_runtime_profile(
                format!("hackerone:cap_{i:04}"),
                None,
                AuthProfile {
                    role_name: format!("r{i}"),
                    headers: BTreeMap::new(),
                    owner_canaries: Vec::new(),
                },
                None,
                now,
            );
        }
        assert!(reg.list_metadata().len() <= MAX_STEERING_SESSION_SLOTS);
        assert!(reg.runtime_profiles.len() <= MAX_STEERING_SESSION_SLOTS);
    }
}
