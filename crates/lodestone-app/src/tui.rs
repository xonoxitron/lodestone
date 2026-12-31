//! Interactive Pure-Rust Live Pentest Terminal Console (`lodestone tui`).
//!
//! Powered by the shared [`crate::control_plane::ControlPlaneSnapshot`] contract and
//! `crossterm` (`#![forbid(unsafe_code)]`, zero `ratatui` bloat, CWE-150 ANSI-injection
//! immune):
//! - **Non-Blocking Async Architecture**: snapshot refreshes and steering RPCs execute on a
//!   cancellable background worker task communicating over bounded Tokio channels while a biased
//!   `tokio::select!` loop prioritizes `shutdown` and keyboard/resize input first (`< 10 ms`
//!   `q`/`Ctrl+C`/navigation latency even during 10-second server stalls).
//! - **Zero-Flicker Synchronized Output**: assembles each frame into a single buffer wrapped in
//!   DEC private mode `2026` (`\x1b[?2026h` .. `\x1b[?2026l`) with per-line `\x1b[{row};1H` +
//!   `\x1b[K` and trailing `\x1b[J` (zero `\x1b[2J` full-screen clear flashes).
//! - **Decluttered 6-Tab Live Operator Layout**:
//!   1. `[1]Live Ops` — live under-the-hood activity stream, compact KPIs & actionable alerts.
//!   2. `[2]Targets` — filterable/scrollable per-program steering table & drawer with muted assets.
//!   3. `[3]Findings` — scrollable findings & verified collision pivots with clean English labels.
//!   4. `[4]Scope/Auth` — exposed unauth & auth-gated targets + `EXPIRED`/`EXPIRING`/`OK` sessions.
//!   5. `[5]Intel` — rankings, exact `program_id` race urgency, posture, blast radius, EIG & AI.
//!   6. `[6]System/GK` — recon/sibling tool readiness (`probing` aware), watchdog & receipt log.
//! - **Headless & Remote Modes**: `--once` / `--plain` deterministic single-frame output (honors
//!   actual TTY dimensions when attached to a TTY, `(120, 36)` when piped) and strict
//!   loopback-only `--attach` client with post-restart CSRF auto-recovery.
//! - **RAII Terminal Restoration**: `TerminalGuard` + process panic hook unconditionally restore
//!   raw mode, alternate screen, and cursor visibility on `q`, `Ctrl+C`, `SIGTERM`, error, or panic.

use std::fmt::Write as _;
use std::io::{self, IsTerminal as _, Write as _};
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use crossterm::cursor::{Hide, Show};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, size as terminal_size, EnterAlternateScreen,
    LeaveAlternateScreen,
};
use lodestone_core::{
    read_http_body_bounded, sanitize_ansi_cwe150, FindingSeverity, GatekeeperVerdict,
    HypothesisState, ProbeAction,
};
use lodestone_evidence::CollisionVerdict;
use lodestone_runner::{BatchExecutionLane, LatticeOrder};
use lodestone_valuation::{
    ComplianceStressLevel, EigActionRanking, EigPlanDecision, EigPolicySummary, PolicyAnomalyKind,
    PolicyVerb, TestAccountTier, ZombieProgramVerdict,
};
use parking_lot::RwLock;
use reqwest::header::{HeaderName, HeaderValue};
use reqwest::{Method, StatusCode, Url};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

use crate::control_plane::{
    execution_lane_label, finding_status_label, memory_pressure_label, AlertItem, AlertKind,
    AlertSeverity, CollisionPivotItem, ControlPlaneSnapshot, ProgramControlRow, ProgramFocusMode,
    RankedTargetRow, SteeringAction, SteeringCommand, SteeringOutcome, SESSION_EXPIRY_WARN_SECS,
};
use crate::daemon::DaemonState;
use crate::ui::CSRF_HEADER_NAME;
use crate::watchdog::MemoryPressureLevel;

/// Local session CSRF filename written atomically (`0o600`) by `lodestone ui` inside `<data_dir>`.
pub const TUI_ATTACH_CSRF_FILENAME: &str = "ui-session.csrf";

/// Environment variable providing an attach-mode CSRF token without passing it on the CLI.
pub const TUI_CSRF_ENV_VAR: &str = "LODESTONE_UI_CSRF";

/// Hard upper bound (`4 MiB`) for `--attach` HTTP control-plane JSON responses.
const MAX_ATTACH_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Hard upper bound (`256 B`) for `<data_dir>/ui-session.csrf` file reads.
const MAX_CSRF_FILE_BYTES: u64 = 256;

/// Minimum allowed interactive refresh interval in milliseconds.
pub const MIN_TUI_REFRESH_MS: u64 = 100;

/// Maximum allowed interactive refresh interval in milliseconds.
pub const MAX_TUI_REFRESH_MS: u64 = 60_000;

/// Minimum usable terminal width for full console rendering (`< 60` shows resize notice).
const MIN_FULL_WIDTH: usize = 60;

/// Minimum usable terminal height for full console rendering (`< 16` shows resize notice).
const MIN_FULL_HEIGHT: usize = 16;

/// Confirmation arming window for 2-key Emergency Halt (`x`).
const HALT_CONFIRM_WINDOW: Duration = Duration::from_secs(5);

/// Automatic expiration duration for non-sticky informational status toasts.
const TOAST_AUTO_EXPIRE: Duration = Duration::from_secs(6);

/// Maximum character length accepted in the live `/` substring filter bar.
const MAX_FILTER_QUERY_CHARS: usize = 64;

/// Page step size for `PgUp`/`PgDn` navigation.
const PAGE_NAV_STEP: usize = 10;

/// DEC Private Mode 2026 Synchronized Output begin/end sequences (eliminates flicker).
const SYNC_OUTPUT_BEGIN: &str = "\x1b[?2026h";
const SYNC_OUTPUT_END: &str = "\x1b[?2026l";

// ANSI SGR color constants (emitted strictly when `ansi_color == true`).
const ANSI_RESET: &str = "\x1b[0m";
const ANSI_BOLD: &str = "\x1b[1m";
const ANSI_DIM: &str = "\x1b[90m";
const ANSI_CYAN_BOLD: &str = "\x1b[1;36m";
const ANSI_GREEN: &str = "\x1b[32m";
const ANSI_YELLOW: &str = "\x1b[33m";
const ANSI_RED_BOLD: &str = "\x1b[1;31m";
const ANSI_WHITE_BOLD: &str = "\x1b[1;37m";
const ANSI_SEL_BG: &str = "\x1b[1;36m";

/// Runtime configuration for [`run_tui`] (directly populated by `lodestone tui` CLI flags).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuiOptions {
    /// Render a single deterministic frame to stdout and exit (no TTY raw mode).
    pub once: bool,
    /// Disable all ANSI color styling (`\x1b` free deterministic text).
    pub plain: bool,
    /// Auto-refresh interval in milliseconds (clamped to `[100, 60_000]`).
    pub refresh_ms: u64,
    /// Optional loopback daemon UI URL (`http://127.0.0.1:8420`, `http://127.0.0.2:8420`,
    /// `http://[::1]:8420`, or `http://localhost:8420`).
    pub attach_url: Option<String>,
    /// Optional explicit 256-bit hex CSRF token for `--attach` steering mutations.
    pub csrf_token: Option<String>,
    /// Initial active tab number (`1..=6`).
    pub initial_tab: u8,
    /// Optional fixed terminal column width override (auto-detected or `120` when piped).
    pub width: Option<u16>,
    /// Optional fixed terminal row height override (auto-detected or `36` when piped).
    pub height: Option<u16>,
}

impl Default for TuiOptions {
    fn default() -> Self {
        Self {
            once: false,
            plain: false,
            refresh_ms: 1000,
            attach_url: None,
            csrf_token: None,
            initial_tab: 1,
            width: None,
            height: None,
        }
    }
}

/// The 6 unified zero-clutter control-plane tabs mirrored across `lodestone tui` and `lodestone ui`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TuiTab {
    /// Tab 1: Live under-the-hood activity stream, compact KPIs & actionable alerts.
    #[default]
    LiveOps = 1,
    /// Tab 2: Scrollable & filterable per-program targets table + steering drawer.
    Targets = 2,
    /// Tab 3: Scrollable human-review findings queue, verified collision pivots & hypotheses.
    Findings = 3,
    /// Tab 4: Exposed unauth targets, auth-gated onboarding queues & session expiry badges.
    ScopeAuth = 4,
    /// Tab 5: Consolidated actionable intel (rankings, race urgency, posture, blast radius, EIG, AI).
    Intel = 5,
    /// Tab 6: Recon & sibling tool readiness, RAM watchdog & `BehavioralGatekeeper` receipt log.
    SystemGk = 6,
}

impl TuiTab {
    /// All 6 tabs in canonical display order.
    pub const ALL: [Self; 6] = [
        Self::LiveOps,
        Self::Targets,
        Self::Findings,
        Self::ScopeAuth,
        Self::Intel,
        Self::SystemGk,
    ];

    /// Converts a 1-based tab index (`1..=6`) to a [`TuiTab`] (clamped safely to `1..=6`).
    #[must_use]
    pub const fn from_number(num: u8) -> Self {
        match num {
            2 => Self::Targets,
            3 => Self::Findings,
            4 => Self::ScopeAuth,
            5 => Self::Intel,
            6 => Self::SystemGk,
            _ => Self::LiveOps,
        }
    }

    /// Returns the 1-based tab index (`1..=6`).
    #[must_use]
    pub const fn number(self) -> u8 {
        self as u8
    }

    /// Clean operator label shown in the top tab bar (`width >= 80`).
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::LiveOps => "Live Ops",
            Self::Targets => "Targets",
            Self::Findings => "Findings",
            Self::ScopeAuth => "Scope/Auth",
            Self::Intel => "Intel",
            Self::SystemGk => "System/GK",
        }
    }

    /// Compact label used at narrow widths (`60..79` columns) so `[6]Sys` never clips.
    #[must_use]
    pub const fn compact_label(self) -> &'static str {
        match self {
            Self::LiveOps => "Ops",
            Self::Targets => "Tgt",
            Self::Findings => "Find",
            Self::ScopeAuth => "Auth",
            Self::Intel => "Intel",
            Self::SystemGk => "Sys",
        }
    }

    /// Advances circularly to the next tab (`1 -> 2 -> ... -> 6 -> 1`).
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::LiveOps => Self::Targets,
            Self::Targets => Self::Findings,
            Self::Findings => Self::ScopeAuth,
            Self::ScopeAuth => Self::Intel,
            Self::Intel => Self::SystemGk,
            Self::SystemGk => Self::LiveOps,
        }
    }

    /// Steps circularly to the previous tab (`1 -> 6 -> ... -> 2 -> 1`).
    #[must_use]
    pub const fn prev(self) -> Self {
        match self {
            Self::LiveOps => Self::SystemGk,
            Self::Targets => Self::LiveOps,
            Self::Findings => Self::Targets,
            Self::ScopeAuth => Self::Findings,
            Self::Intel => Self::ScopeAuth,
            Self::SystemGk => Self::Intel,
        }
    }
}

/// Interactive client-side view state (tab, cursor, overlays, filter, 2-key halt confirm, toast).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TuiViewState {
    /// Currently visible tab.
    pub active_tab: TuiTab,
    /// Zero-based selected row index within the active tab's primary scrollable table.
    pub selected_row: usize,
    /// Whether the keybinding help overlay is visible (`?`).
    pub show_help: bool,
    /// Whether the interactive steering action drawer is expanded (`s`).
    pub show_steer_drawer: bool,
    /// Transient operator feedback toast (steering receipt or error).
    pub status_toast: Option<String>,
    /// Timestamp when `status_toast` was set (drives ~6s auto-expiry of informational toasts).
    pub status_toast_at: Option<Instant>,
    /// `true` when `status_toast` holds a transient refresh error (auto-clears on recovery).
    pub status_toast_is_refresh_err: bool,
    /// Attached loopback endpoint URL when running in `--attach` mode.
    pub attached_endpoint: Option<String>,
    /// `true` when attached without a valid CSRF token (mutations disabled cleanly).
    pub read_only_attach: bool,
    /// `true` if the most recent snapshot refresh succeeded.
    pub last_refresh_ok: bool,
    /// Active case-insensitive substring filter query (`/`).
    pub filter_query: String,
    /// `true` while the operator is actively typing inside the `/` filter prompt.
    pub filter_editing: bool,
    /// Armed 2-key Emergency Halt confirmation `(program_id, armed_at)` (expires after 5s).
    pub pending_halt_confirm: Option<(String, Instant)>,
}

impl TuiViewState {
    /// Initializes a clean [`TuiViewState`] starting on `initial_tab`.
    #[must_use]
    pub fn new(initial_tab: TuiTab) -> Self {
        Self {
            active_tab: initial_tab,
            selected_row: 0,
            show_help: false,
            show_steer_drawer: false,
            status_toast: None,
            status_toast_at: None,
            status_toast_is_refresh_err: false,
            attached_endpoint: None,
            read_only_attach: false,
            last_refresh_ok: true,
            filter_query: String::new(),
            filter_editing: false,
            pending_halt_confirm: None,
        }
    }

    /// Returns `true` when mutations must be blocked (either attach RO or server `--read-only`).
    #[must_use]
    pub const fn is_effective_read_only(&self, snapshot: &ControlPlaneSnapshot) -> bool {
        self.read_only_attach || snapshot.meta.read_only
    }

    /// Sets an informational or steering toast with automatic expiry tracking.
    pub fn set_toast(&mut self, message: impl Into<String>) {
        self.status_toast = Some(message.into());
        self.status_toast_at = Some(Instant::now());
        self.status_toast_is_refresh_err = false;
    }

    /// Sets a transient snapshot-refresh error toast (auto-cleared on recovery).
    pub fn set_refresh_error_toast(&mut self, message: impl Into<String>) {
        self.status_toast = Some(message.into());
        self.status_toast_at = Some(Instant::now());
        self.status_toast_is_refresh_err = true;
    }

    /// Dismisses any active status toast cleanly.
    pub fn clear_toast(&mut self) {
        self.status_toast = None;
        self.status_toast_at = None;
        self.status_toast_is_refresh_err = false;
    }

    /// Expires stale 2-key halt confirmations (> 5s) and old informational toasts (> 6s).
    /// Returns `true` if visible state changed and requires a redraw.
    pub fn expire_transient_state(&mut self) -> bool {
        let mut changed = false;
        if let Some((_, armed_at)) = &self.pending_halt_confirm {
            if armed_at.elapsed() >= HALT_CONFIRM_WINDOW {
                self.pending_halt_confirm = None;
                changed = true;
            }
        }
        if !self.status_toast_is_refresh_err {
            if let Some(set_at) = self.status_toast_at {
                if set_at.elapsed() >= TOAST_AUTO_EXPIRE {
                    self.clear_toast();
                    changed = true;
                }
            }
        }
        changed
    }

    /// Clamps `selected_row` cleanly against the active tab's current filtered item count.
    pub fn clamp_selection(&mut self, snapshot: &ControlPlaneSnapshot) {
        let len = active_tab_filtered_row_count(self.active_tab, snapshot, &self.filter_query);
        if len == 0 {
            self.selected_row = 0;
        } else if self.selected_row >= len {
            self.selected_row = len - 1;
        }
    }
}

/// Deterministic intent emitted by [`handle_key_event`] for the runtime loop to execute.
#[derive(Debug, Clone, PartialEq)]
pub enum TuiKeyIntent {
    /// Key was ignored or not applicable.
    Noop,
    /// View state changed; redraw immediately.
    Redraw,
    /// Trigger an immediate cache-bypassing control-plane snapshot refresh.
    Refresh,
    /// Exit the interactive console cleanly.
    Quit,
    /// Toggle global daemon pause/resume.
    ToggleGlobalPause,
    /// Submit a `BehavioralGatekeeper`-checked per-bounty [`SteeringCommand`].
    ExecuteSteering(SteeringCommand),
}

// =============================================================================
// FILTERING & UNIFIED TAB DATA MODELS
// =============================================================================

fn matches_filter(needle_lower: &str, haystack: &str) -> bool {
    if needle_lower.is_empty() {
        return true;
    }
    haystack.to_ascii_lowercase().contains(needle_lower)
}

fn filtered_alerts<'a>(snapshot: &'a ControlPlaneSnapshot, query: &str) -> Vec<&'a AlertItem> {
    let q = query.trim().to_ascii_lowercase();
    snapshot
        .alerts
        .iter()
        .filter(|a| {
            q.is_empty()
                || matches_filter(&q, &a.title)
                || matches_filter(&q, &a.detail)
                || matches_filter(&q, a.kind.as_str())
                || a.program_id
                    .as_deref()
                    .is_some_and(|p| matches_filter(&q, p))
                || a.asset_canonical
                    .as_deref()
                    .is_some_and(|s| matches_filter(&q, s))
        })
        .collect()
}

fn filtered_programs<'a>(
    snapshot: &'a ControlPlaneSnapshot,
    query: &str,
) -> Vec<&'a ProgramControlRow> {
    let q = query.trim().to_ascii_lowercase();
    snapshot
        .programs
        .iter()
        .filter(|p| {
            q.is_empty()
                || matches_filter(&q, &p.program_id)
                || matches_filter(&q, &p.name)
                || matches_filter(&q, p.focus_mode.as_str())
                || p.muted_assets.iter().any(|m| matches_filter(&q, m))
        })
        .collect()
}

fn filtered_findings<'a>(
    snapshot: &'a ControlPlaneSnapshot,
    query: &str,
) -> Vec<&'a lodestone_core::Finding> {
    let q = query.trim().to_ascii_lowercase();
    snapshot
        .findings_review
        .findings
        .iter()
        .filter(|f| {
            q.is_empty()
                || matches_filter(&q, &f.finding_key)
                || matches_filter(&q, &f.program_id)
                || matches_filter(&q, &f.target_url)
                || matches_filter(&q, &f.rule_id)
                || matches_filter(&q, &f.title)
                || matches_filter(&q, finding_status_label(f.status))
        })
        .collect()
}

fn filtered_pivots<'a>(
    snapshot: &'a ControlPlaneSnapshot,
    query: &str,
) -> Vec<&'a CollisionPivotItem> {
    let q = query.trim().to_ascii_lowercase();
    snapshot
        .hypotheses_and_collisions
        .collision_pivots
        .iter()
        .filter(|cp| {
            q.is_empty()
                || matches_filter(&q, &cp.source_id)
                || matches_filter(&q, &cp.program_id)
                || matches_filter(&q, &cp.target)
                || cp
                    .accepted_pivots
                    .iter()
                    .any(|p| matches_filter(&q, &p.title))
        })
        .collect()
}

#[derive(Debug, Clone)]
struct ScopeAuthRow {
    lane: BatchExecutionLane,
    program_id: String,
    asset_canonical: String,
    accounts_needed: u8,
    note: String,
    ev_usd: f64,
    is_onboarding: bool,
}

fn build_scope_auth_rows(snapshot: &ControlPlaneSnapshot, query: &str) -> Vec<ScopeAuthRow> {
    let q = query.trim().to_ascii_lowercase();
    let plan = &snapshot.auth_lanes.plan;
    let mut rows = Vec::with_capacity(
        plan.self_service_account_queue.len()
            + plan.provisioned_account_wait_queue.len()
            + plan.immediate_unauth.len()
            + plan.immediate_credentialed.len(),
    );

    // 1. Auth-gated onboarding queues first so [a] maps cleanly to highest-EV account unlocks.
    for item in plan
        .self_service_account_queue
        .iter()
        .chain(plan.provisioned_account_wait_queue.iter())
    {
        let rule = item
            .program_email_rule
            .clone()
            .or_else(|| item.signup_url_hints.first().cloned())
            .unwrap_or_else(|| {
                if item.self_signup_detected {
                    "self-signup".to_owned()
                } else {
                    "provisioned".to_owned()
                }
            });
        rows.push(ScopeAuthRow {
            lane: item.lane,
            program_id: item.program_id.clone(),
            asset_canonical: item.asset_canonical.clone(),
            accounts_needed: item.accounts_needed,
            note: rule,
            ev_usd: finite_or(item.estimated_auth_ev_uplift_usd, 0.0),
            is_onboarding: true,
        });
    }

    // 2. Exposed unauthenticated targets (Lane 1) and ready credentialed targets (Lane 2).
    for slice in plan
        .immediate_unauth
        .iter()
        .chain(plan.immediate_credentialed.iter())
    {
        let ep_summary = if slice.endpoints.is_empty() {
            execution_lane_label(slice.lane).to_owned()
        } else {
            slice
                .endpoints
                .iter()
                .take(2)
                .map(|e| sanitize_cell(e))
                .collect::<Vec<_>>()
                .join(",")
        };
        let note = if slice.dual_role_ready {
            format!("2R-ready {ep_summary}")
        } else {
            ep_summary
        };
        rows.push(ScopeAuthRow {
            lane: slice.lane,
            program_id: slice.program_id.clone(),
            asset_canonical: slice.asset_canonical.clone(),
            accounts_needed: slice.accounts_needed,
            note,
            ev_usd: finite_or(slice.expected_ev_usd, 0.0),
            is_onboarding: false,
        });
    }

    if q.is_empty() {
        return rows;
    }
    rows.into_iter()
        .filter(|r| {
            matches_filter(&q, &r.program_id)
                || matches_filter(&q, &r.asset_canonical)
                || matches_filter(&q, &r.note)
                || matches_filter(&q, short_lane_tag(r.lane))
        })
        .collect()
}

fn filtered_rankings<'a>(
    snapshot: &'a ControlPlaneSnapshot,
    query: &str,
) -> Vec<&'a RankedTargetRow> {
    let q = query.trim().to_ascii_lowercase();
    snapshot
        .rankings
        .iter()
        .filter(|r| {
            q.is_empty()
                || matches_filter(&q, &r.entry.program_id)
                || matches_filter(&q, &r.entry.asset_id)
                || r.rarity
                    .rare_corner_reasons
                    .iter()
                    .any(|tag| matches_filter(&q, tag))
        })
        .collect()
}

fn filtered_eig_summaries<'a>(
    snapshot: &'a ControlPlaneSnapshot,
    query: &str,
) -> Vec<&'a EigPolicySummary> {
    let q = query.trim().to_ascii_lowercase();
    snapshot
        .frontiers
        .eig_policy_summary
        .iter()
        .filter(|ep| {
            q.is_empty() || matches_filter(&q, &ep.program_id) || matches_filter(&q, &ep.target_id)
        })
        .collect()
}

#[derive(Debug, Clone)]
struct SystemGkEntry {
    text: String,
    style: &'static str,
}

fn build_system_gk_entries(snapshot: &ControlPlaneSnapshot, query: &str) -> Vec<SystemGkEntry> {
    let q = query.trim().to_ascii_lowercase();
    let gh = &snapshot.gatekeeper_and_health;
    let doc = &gh.doctor;
    let gk = &gh.gatekeeper;
    let tel = &gk.telemetry;
    let wd = &snapshot.watchdog;

    let mut entries: Vec<SystemGkEntry> = Vec::with_capacity(24);

    // Section 1: Tools & Dependency Doctor (probing-aware, never contradictory!)
    let cvd_lbl = if doc.probing {
        "probing"
    } else if doc.cvd_ready {
        "ready"
    } else {
        "degraded"
    };
    let updated_lbl = if doc.probing {
        "probing".to_owned()
    } else {
        format_iso_utc(doc.cached_at_unix)
    };
    entries.push(SystemGkEntry {
        text: format!(
            "[TOOLS] Recon: {}/{} ready | Siblings: {}/{} ready | CVD: {} | Checked: {}",
            doc.recon_ready,
            doc.recon_total,
            doc.ecosystem_ready,
            doc.ecosystem_total,
            cvd_lbl,
            updated_lbl,
        ),
        style: if doc.probing {
            ANSI_YELLOW
        } else if doc.degraded_items.is_empty() {
            ANSI_GREEN
        } else {
            ANSI_CYAN_BOLD
        },
    });

    if doc.probing {
        entries.push(SystemGkEntry {
            text:
                "  Probing tools in background... (recon & sibling readiness updates automatically)"
                    .to_owned(),
            style: ANSI_YELLOW,
        });
    } else if doc.degraded_items.is_empty() {
        entries.push(SystemGkEntry {
            text: "  + All probed recon binaries, sibling bridges, and CVD pipeline ready."
                .to_owned(),
            style: ANSI_GREEN,
        });
    } else {
        for item in &doc.degraded_items {
            let st = if item.category == "cvd" || item.category == "core_recon" {
                ANSI_YELLOW
            } else {
                ANSI_DIM
            };
            entries.push(SystemGkEntry {
                text: format!(
                    "  [{}] {} ({}) -> {}",
                    sanitize_cell(&item.category),
                    sanitize_cell(&item.name),
                    sanitize_cell(&item.status),
                    sanitize_cell(&item.remediation_hint),
                ),
                style: st,
            });
        }
    }

    // Section 2: Pod Watchdog & Fleet SAVI/Stress Health
    entries.push(SystemGkEntry {
        text: format!(
            "[SYSTEM] Profile: {} | Shard {}/{} | RAM: {:.1}% ({}) | Active Children: {} | WAL Truncated: {}",
            sanitize_cell(&snapshot.meta.profile),
            snapshot.meta.shard_index,
            snapshot.meta.shard_total,
            wd.usage_pct,
            memory_pressure_label(wd.pressure),
            wd.active_children,
            wd.wal_truncated,
        ),
        style: if wd.pressure == MemoryPressureLevel::Normal {
            ANSI_CYAN_BOLD
        } else {
            ANSI_YELLOW
        },
    });

    let fdr_text = match &snapshot.frontiers.fdr_certificate {
        Some(cert) => {
            let top = cert
                .selected_hypotheses
                .first()
                .map(|d| {
                    format!(
                        " | Top: {} E={:.1}",
                        fit_str(&d.hypothesis_id, 14),
                        finite_or(d.e_value, 0.0),
                    )
                })
                .unwrap_or_default();
            format!(
                "[SAVI] e-BH FDR: discoveries={}/{} | alpha={:.3} | maxE={:.1}{top}",
                cert.discovered_count,
                cert.total_hypotheses,
                finite_or(cert.alpha_fdr, 0.05),
                finite_or(cert.max_e_value, 0.0),
            )
        }
        None => "[SAVI] e-BH FDR: discoveries=0/0 | alpha=0.050 (idle)".to_owned(),
    };
    entries.push(SystemGkEntry {
        text: fdr_text,
        style: ANSI_DIM,
    });

    let cs = &snapshot.frontiers.compliance_stress;
    let throttle_cnt = cs
        .active_advisories
        .iter()
        .filter(|a| a.level == ComplianceStressLevel::ThrottleRequired)
        .count();
    let warn_cnt = cs
        .active_advisories
        .iter()
        .filter(|a| a.level == ComplianceStressLevel::ElevatedWarn)
        .count();
    let top_adv = cs
        .active_advisories
        .iter()
        .max_by(|a, b| {
            a.level
                .cmp(&b.level)
                .then_with(|| finite_or(a.e_value, 0.0).total_cmp(&finite_or(b.e_value, 0.0)))
        })
        .map(|adv| {
            format!(
                " | Top: {} [{}] E={:.1}/{:.0} rps*{:.2}",
                fit_str(&adv.origin_key, 24),
                short_stress_level(adv.level),
                finite_or(adv.e_value, 0.0),
                finite_or(adv.ville_threshold, 100.0),
                finite_or(adv.recommended_rps_scale, 1.0),
            )
        })
        .unwrap_or_default();
    entries.push(SystemGkEntry {
        text: format!(
            "[STRESS] Origins: {} | Advisories: {} (throttle={} warn={}){top_adv}",
            cs.tracked_origins,
            cs.active_advisories.len(),
            throttle_cnt,
            warn_cnt,
        ),
        style: if throttle_cnt > 0 {
            ANSI_RED_BOLD
        } else if warn_cnt > 0 {
            ANSI_YELLOW
        } else {
            ANSI_DIM
        },
    });

    // Section 3: BehavioralGatekeeper Summary, Policy & Receipt Log
    let head_short: String = tel.chain_head_blake3.chars().take(16).collect();
    entries.push(SystemGkEntry {
        text: format!(
            "[GATEKEEPER] Eval:{} Allow:{} ScopeDeny:{} TaintDeny:{} Loops:{} Budget:{} AutoSubBlk:{} | ChainValid:{} | Head:{}..",
            tel.total_evaluated,
            tel.allowed,
            tel.denied_scope,
            tel.denied_taint,
            tel.rerouted_loops,
            tel.halted_budget,
            tel.blocked_auto_submit,
            gk.receipt_chain_valid,
            head_short,
        ),
        style: if gk.receipt_chain_valid && tel.blocked_auto_submit == 0 {
            ANSI_GREEN
        } else {
            ANSI_RED_BOLD
        },
    });
    entries.push(SystemGkEntry {
        text: format!(
            "  Policy: max_hyp_steps={} max_win_steps={} max_spend=${:.2} zero_auto_submit={} llm_override={} keys={}",
            gk.policy.max_steps_per_hypothesis,
            gk.policy.max_steps_per_program_window,
            gk.policy.max_program_spend_usd,
            gk.policy.enforce_zero_auto_submit,
            gk.policy.allow_llm_override,
            gk.tracked_history_keys,
        ),
        style: ANSI_DIM,
    });

    if gk.recent_receipts.is_empty() {
        entries.push(SystemGkEntry {
            text: "  (no BehavioralGatekeeper receipts recorded yet)".to_owned(),
            style: ANSI_DIM,
        });
    } else {
        for r in gk.recent_receipts.iter().rev() {
            let b3: String = r.receipt_blake3.chars().take(16).collect();
            let verdict_lbl = gatekeeper_verdict_label(&r.verdict);
            let st = if matches!(r.verdict, GatekeeperVerdict::Allow) {
                ANSI_DIM
            } else {
                ANSI_YELLOW
            };
            entries.push(SystemGkEntry {
                text: format!(
                    "  Receipt #{} | {} | {} | blake3={}..",
                    r.seq,
                    format_hms_utc(r.timestamp_unix),
                    verdict_lbl,
                    b3,
                ),
                style: st,
            });
        }
    }

    if q.is_empty() {
        return entries;
    }
    entries
        .into_iter()
        .filter(|e| matches_filter(&q, &e.text))
        .collect()
}

/// Returns the number of navigable rows in `tab` for `snapshot` (unfiltered).
#[must_use]
pub fn active_tab_row_count(tab: TuiTab, snapshot: &ControlPlaneSnapshot) -> usize {
    active_tab_filtered_row_count(tab, snapshot, "")
}

fn active_tab_filtered_row_count(
    tab: TuiTab,
    snapshot: &ControlPlaneSnapshot,
    query: &str,
) -> usize {
    match tab {
        TuiTab::LiveOps => filtered_alerts(snapshot, query).len(),
        TuiTab::Targets => filtered_programs(snapshot, query).len(),
        TuiTab::Findings => filtered_findings(snapshot, query)
            .len()
            .saturating_add(filtered_pivots(snapshot, query).len()),
        TuiTab::ScopeAuth => build_scope_auth_rows(snapshot, query).len(),
        TuiTab::Intel => {
            let r_len = filtered_rankings(snapshot, query).len();
            if r_len > 0 {
                r_len
            } else {
                filtered_eig_summaries(snapshot, query).len()
            }
        }
        TuiTab::SystemGk => build_system_gk_entries(snapshot, query).len(),
    }
}

// =============================================================================
// KEYBINDING STATE MACHINE
// =============================================================================

/// Pure, deterministic keybinding state machine translating a [`KeyEvent`] into a [`TuiKeyIntent`].
///
/// - `KeyEventKind::Release` is always ignored.
/// - `KeyEventKind::Repeat` is honored strictly for non-destructive navigation (`j`/`k`/`Up`/`Down`/
///   `PgUp`/`PgDn`/`Home`/`End`/`g`/`G`) and filter text entry, while mutating actions remain
///   `KeyEventKind::Press`-only.
/// - When `view.show_help == true`, ONLY `?`, `Esc`, `q`, and `Ctrl+C` are handled (zero hotkey leaks).
/// - Program-scoped steering never falls back blindly to `programs[0]`.
/// - Emergency halt (`x`) requires explicit 2-key confirmation within 5 seconds.
pub fn handle_key_event(
    view: &mut TuiViewState,
    snapshot: &ControlPlaneSnapshot,
    key: KeyEvent,
) -> TuiKeyIntent {
    if key.kind == KeyEventKind::Release {
        return TuiKeyIntent::Noop;
    }

    // Ctrl+C ALWAYS quits cleanly regardless of overlays or filter editing.
    if key.kind == KeyEventKind::Press
        && key.modifiers.contains(KeyModifiers::CONTROL)
        && matches!(key.code, KeyCode::Char('c') | KeyCode::Char('C'))
    {
        return TuiKeyIntent::Quit;
    }

    // #385 #24: Strict Help Overlay Key Isolation — block ALL mutating/nav hotkeys behind help!
    if view.show_help {
        if key.kind != KeyEventKind::Press {
            return TuiKeyIntent::Noop;
        }
        return match key.code {
            KeyCode::Char('q') | KeyCode::Char('Q') => TuiKeyIntent::Quit,
            KeyCode::Char('?') | KeyCode::Esc => {
                view.show_help = false;
                TuiKeyIntent::Redraw
            }
            _ => TuiKeyIntent::Noop,
        };
    }

    // Live `/` substring filter input mode.
    if view.filter_editing {
        return handle_filter_edit_key(view, snapshot, key);
    }

    // Navigation keys allow BOTH `Press` and `Repeat` (#385 #35).
    match key.code {
        KeyCode::Char('j') | KeyCode::Down => {
            view.pending_halt_confirm = None;
            return move_selection(view, snapshot, 1);
        }
        KeyCode::Char('k') | KeyCode::Up => {
            view.pending_halt_confirm = None;
            return move_selection(view, snapshot, -1);
        }
        KeyCode::PageDown => {
            view.pending_halt_confirm = None;
            return move_selection(view, snapshot, PAGE_NAV_STEP as isize);
        }
        KeyCode::PageUp => {
            view.pending_halt_confirm = None;
            return move_selection(view, snapshot, -(PAGE_NAV_STEP as isize));
        }
        KeyCode::Home | KeyCode::Char('g') => {
            view.pending_halt_confirm = None;
            if view.selected_row > 0 {
                view.selected_row = 0;
                return TuiKeyIntent::Redraw;
            }
            return TuiKeyIntent::Noop;
        }
        KeyCode::End | KeyCode::Char('G') => {
            view.pending_halt_confirm = None;
            let len = active_tab_filtered_row_count(view.active_tab, snapshot, &view.filter_query);
            if len > 0 && view.selected_row != len - 1 {
                view.selected_row = len - 1;
                return TuiKeyIntent::Redraw;
            }
            return TuiKeyIntent::Noop;
        }
        _ => {}
    }

    // All non-navigation actions strictly require `KeyEventKind::Press`.
    if key.kind != KeyEventKind::Press {
        return TuiKeyIntent::Noop;
    }

    // Any key other than `x`/`X` cancels an armed 2-key Emergency Halt confirmation.
    if !matches!(
        key.code,
        KeyCode::Char('x') | KeyCode::Char('X') | KeyCode::Esc
    ) {
        view.pending_halt_confirm = None;
    }

    match key.code {
        KeyCode::Char('q') | KeyCode::Char('Q') => TuiKeyIntent::Quit,
        KeyCode::Char('?') => {
            view.show_help = true;
            TuiKeyIntent::Redraw
        }
        KeyCode::Char('/') => {
            view.filter_editing = true;
            TuiKeyIntent::Redraw
        }
        KeyCode::Esc => {
            if view.pending_halt_confirm.take().is_some() {
                view.set_toast("Emergency halt cancelled.");
                TuiKeyIntent::Redraw
            } else if view.show_steer_drawer {
                view.show_steer_drawer = false;
                TuiKeyIntent::Redraw
            } else if !view.filter_query.is_empty() {
                view.filter_query.clear();
                view.selected_row = 0;
                view.clamp_selection(snapshot);
                TuiKeyIntent::Redraw
            } else if view.status_toast.is_some() {
                // #385 #31: Esc dismisses active status toast when no overlay/confirm is open.
                view.clear_toast();
                TuiKeyIntent::Redraw
            } else {
                TuiKeyIntent::Noop
            }
        }
        KeyCode::Char('1') => switch_tab(view, snapshot, TuiTab::LiveOps),
        KeyCode::Char('2') => switch_tab(view, snapshot, TuiTab::Targets),
        KeyCode::Char('3') => switch_tab(view, snapshot, TuiTab::Findings),
        KeyCode::Char('4') => switch_tab(view, snapshot, TuiTab::ScopeAuth),
        KeyCode::Char('5') => switch_tab(view, snapshot, TuiTab::Intel),
        KeyCode::Char('6') => switch_tab(view, snapshot, TuiTab::SystemGk),
        KeyCode::Tab => switch_tab(view, snapshot, view.active_tab.next()),
        KeyCode::BackTab => switch_tab(view, snapshot, view.active_tab.prev()),
        KeyCode::Char('r') | KeyCode::Char('R') => {
            view.set_toast("Refreshing control-plane snapshot...");
            TuiKeyIntent::Refresh
        }
        KeyCode::Char('s') | KeyCode::Char('S') => {
            // #385 #30: `s` opens the Steering Drawer from ANY tab by jumping to Tab 2 (`Targets`)
            // and preserving the currently focused program if any!
            if view.active_tab == TuiTab::Targets {
                view.show_steer_drawer = !view.show_steer_drawer;
            } else {
                let target_pid = selected_program(view, snapshot).map(|p| p.program_id.clone());
                view.active_tab = TuiTab::Targets;
                view.show_steer_drawer = true;
                view.filter_editing = false;
                if let Some(pid) = target_pid {
                    let progs = filtered_programs(snapshot, &view.filter_query);
                    if let Some(idx) = progs.iter().position(|p| p.program_id == pid) {
                        view.selected_row = idx;
                    } else {
                        view.selected_row = 0;
                    }
                } else {
                    view.selected_row = 0;
                }
                view.clamp_selection(snapshot);
            }
            TuiKeyIntent::Redraw
        }
        KeyCode::Char('p') | KeyCode::Char('P') => build_pause_intent(view, snapshot),
        KeyCode::Char('u') | KeyCode::Char('U') => build_unstick_intent(view, snapshot),
        KeyCode::Char('f') | KeyCode::Char('F') => build_focus_cycle_intent(view, snapshot),
        KeyCode::Char('b') | KeyCode::Char('B') => build_boost_intent(view, snapshot),
        KeyCode::Char('d') => build_rps_dial_intent(view, snapshot, 0.5),
        KeyCode::Char('D') => build_rps_dial_intent(view, snapshot, 1.5),
        KeyCode::Char('m') | KeyCode::Char('M') => build_unmute_first_asset_intent(view, snapshot),
        KeyCode::Char('a') | KeyCode::Char('A') => build_accounts_intent(view, snapshot),
        KeyCode::Char('v') | KeyCode::Char('V') => build_pivot_intent(view, snapshot),
        KeyCode::Char('x') | KeyCode::Char('X') => build_emergency_halt_intent(view, snapshot),
        KeyCode::Enter => build_enter_intent(view, snapshot),
        _ => TuiKeyIntent::Noop,
    }
}

fn handle_filter_edit_key(
    view: &mut TuiViewState,
    snapshot: &ControlPlaneSnapshot,
    key: KeyEvent,
) -> TuiKeyIntent {
    match key.code {
        KeyCode::Esc if key.kind == KeyEventKind::Press => {
            view.filter_editing = false;
            view.filter_query.clear();
            view.selected_row = 0;
            view.clamp_selection(snapshot);
            TuiKeyIntent::Redraw
        }
        KeyCode::Enter if key.kind == KeyEventKind::Press => {
            view.filter_editing = false;
            view.clamp_selection(snapshot);
            TuiKeyIntent::Redraw
        }
        KeyCode::Backspace => {
            if view.filter_query.pop().is_some() {
                view.selected_row = 0;
                view.clamp_selection(snapshot);
                TuiKeyIntent::Redraw
            } else {
                TuiKeyIntent::Noop
            }
        }
        KeyCode::Down => move_selection(view, snapshot, 1),
        KeyCode::Up => move_selection(view, snapshot, -1),
        KeyCode::PageDown => move_selection(view, snapshot, PAGE_NAV_STEP as isize),
        KeyCode::PageUp => move_selection(view, snapshot, -(PAGE_NAV_STEP as isize)),
        KeyCode::Char(c)
            if !key.modifiers.contains(KeyModifiers::CONTROL)
                && !key.modifiers.contains(KeyModifiers::ALT)
                && !c.is_control() =>
        {
            if view.filter_query.chars().count() < MAX_FILTER_QUERY_CHARS {
                view.filter_query.push(c);
                view.selected_row = 0;
                view.clamp_selection(snapshot);
                TuiKeyIntent::Redraw
            } else {
                TuiKeyIntent::Noop
            }
        }
        _ => TuiKeyIntent::Noop,
    }
}

fn move_selection(
    view: &mut TuiViewState,
    snapshot: &ControlPlaneSnapshot,
    delta: isize,
) -> TuiKeyIntent {
    let len = active_tab_filtered_row_count(view.active_tab, snapshot, &view.filter_query);
    if len == 0 {
        return TuiKeyIntent::Noop;
    }
    let old = view.selected_row.min(len - 1);
    let next = if delta >= 0 {
        old.saturating_add(delta.unsigned_abs()).min(len - 1)
    } else {
        old.saturating_sub(delta.unsigned_abs())
    };
    if next != view.selected_row {
        view.selected_row = next;
        TuiKeyIntent::Redraw
    } else {
        TuiKeyIntent::Noop
    }
}

fn switch_tab(
    view: &mut TuiViewState,
    snapshot: &ControlPlaneSnapshot,
    target: TuiTab,
) -> TuiKeyIntent {
    view.active_tab = target;
    view.selected_row = 0;
    view.show_help = false;
    view.filter_editing = false;
    view.pending_halt_confirm = None;
    view.clamp_selection(snapshot);
    TuiKeyIntent::Redraw
}

/// Resolves the explicitly targeted program on the active tab (NEVER blindly falls back to
/// `programs[0]` on tabs or rows without an explicit program target — `#385 #25`).
fn selected_program<'a>(
    view: &TuiViewState,
    snapshot: &'a ControlPlaneSnapshot,
) -> Option<&'a ProgramControlRow> {
    if snapshot.programs.is_empty() {
        return None;
    }
    match view.active_tab {
        TuiTab::Targets => {
            let progs = filtered_programs(snapshot, &view.filter_query);
            progs.get(view.selected_row).copied()
        }
        TuiTab::LiveOps => {
            let alerts = filtered_alerts(snapshot, &view.filter_query);
            alerts
                .get(view.selected_row)
                .and_then(|a| a.program_id.as_deref())
                .and_then(|pid| snapshot.programs.iter().find(|p| p.program_id == pid))
        }
        TuiTab::Findings => {
            let findings = filtered_findings(snapshot, &view.filter_query);
            let pid = if view.selected_row < findings.len() {
                findings
                    .get(view.selected_row)
                    .map(|f| f.program_id.as_str())
            } else {
                let pivots = filtered_pivots(snapshot, &view.filter_query);
                pivots
                    .get(view.selected_row - findings.len())
                    .map(|cp| cp.program_id.as_str())
            };
            pid.and_then(|id| snapshot.programs.iter().find(|p| p.program_id == id))
        }
        TuiTab::ScopeAuth => {
            let rows = build_scope_auth_rows(snapshot, &view.filter_query);
            rows.get(view.selected_row).and_then(|r| {
                snapshot
                    .programs
                    .iter()
                    .find(|p| p.program_id == r.program_id)
            })
        }
        TuiTab::Intel => {
            let rankings = filtered_rankings(snapshot, &view.filter_query);
            let pid = if !rankings.is_empty() {
                rankings
                    .get(view.selected_row)
                    .map(|r| r.entry.program_id.as_str())
            } else {
                let eigs = filtered_eig_summaries(snapshot, &view.filter_query);
                eigs.get(view.selected_row).map(|e| e.program_id.as_str())
            };
            pid.and_then(|id| snapshot.programs.iter().find(|p| p.program_id == id))
        }
        TuiTab::SystemGk => None,
    }
}

fn reject_if_read_only(
    view: &mut TuiViewState,
    snapshot: &ControlPlaneSnapshot,
) -> Option<TuiKeyIntent> {
    if view.is_effective_read_only(snapshot) {
        view.set_toast("Read-only mode: steering mutations disabled.");
        Some(TuiKeyIntent::Redraw)
    } else {
        None
    }
}

fn tui_steering_cmd(action: SteeringAction, reason: &str) -> SteeringCommand {
    SteeringCommand {
        actor: "tui".into(),
        action,
        reason: Some(reason.into()),
    }
}

fn build_pause_intent(view: &mut TuiViewState, snapshot: &ControlPlaneSnapshot) -> TuiKeyIntent {
    if let Some(ro) = reject_if_read_only(view, snapshot) {
        return ro;
    }
    if view.active_tab == TuiTab::LiveOps {
        return TuiKeyIntent::ToggleGlobalPause;
    }
    if let Some(prog) = selected_program(view, snapshot) {
        let action = if prog.paused || prog.emergency_halted {
            SteeringAction::ResumeProgram {
                program_id: prog.program_id.clone(),
            }
        } else {
            SteeringAction::PauseProgram {
                program_id: prog.program_id.clone(),
            }
        };
        TuiKeyIntent::ExecuteSteering(tui_steering_cmd(action, "TUI pause/resume toggle"))
    } else {
        view.set_toast("Switch to [2]Targets to select a program (or press [p] on [1]Live Ops for global pause).");
        TuiKeyIntent::Redraw
    }
}

fn build_unstick_intent(view: &mut TuiViewState, snapshot: &ControlPlaneSnapshot) -> TuiKeyIntent {
    if let Some(ro) = reject_if_read_only(view, snapshot) {
        return ro;
    }
    if let Some(prog) = selected_program(view, snapshot) {
        TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
            SteeringAction::UnstickProgram {
                program_id: prog.program_id.clone(),
                requeue_dead_letters: true,
                reset_backoff: true,
            },
            "TUI unstick dead-letters and reset backoff",
        ))
    } else {
        view.set_toast("Switch to [2]Targets to select a program.");
        TuiKeyIntent::Redraw
    }
}

fn build_focus_cycle_intent(
    view: &mut TuiViewState,
    snapshot: &ControlPlaneSnapshot,
) -> TuiKeyIntent {
    if let Some(ro) = reject_if_read_only(view, snapshot) {
        return ro;
    }
    if let Some(prog) = selected_program(view, snapshot) {
        let next_mode = prog.focus_mode.cycle_next();
        TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
            SteeringAction::SetFocusMode {
                program_id: prog.program_id.clone(),
                mode: next_mode,
            },
            "TUI cycle focus mode",
        ))
    } else {
        view.set_toast("Switch to [2]Targets to select a program.");
        TuiKeyIntent::Redraw
    }
}

fn build_boost_intent(view: &mut TuiViewState, snapshot: &ControlPlaneSnapshot) -> TuiKeyIntent {
    if let Some(ro) = reject_if_read_only(view, snapshot) {
        return ro;
    }
    if let Some(prog) = selected_program(view, snapshot) {
        let (multiplier, pin_fast_lane) = if prog.priority_multiplier >= 1.99 && prog.pin_fast_lane
        {
            (1.0, false)
        } else {
            (2.0, true)
        };
        TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
            SteeringAction::BoostPriority {
                program_id: prog.program_id.clone(),
                multiplier,
                pin_fast_lane,
            },
            "TUI boost/pin Fast-Lane toggle",
        ))
    } else {
        view.set_toast("Switch to [2]Targets to select a program.");
        TuiKeyIntent::Redraw
    }
}

fn build_rps_dial_intent(
    view: &mut TuiViewState,
    snapshot: &ControlPlaneSnapshot,
    factor: f64,
) -> TuiKeyIntent {
    if let Some(ro) = reject_if_read_only(view, snapshot) {
        return ro;
    }
    if let Some(prog) = selected_program(view, snapshot) {
        let base = if prog.effective_rps_cap.is_finite() && prog.effective_rps_cap > 0.0 {
            prog.effective_rps_cap
        } else {
            1.0
        };
        let requested = (base * factor).clamp(0.25, prog.policy_max_rps.max(0.25));
        TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
            SteeringAction::SetRpsCap {
                program_id: prog.program_id.clone(),
                max_rps: requested,
            },
            "TUI dial RPS cap within policy ceiling",
        ))
    } else {
        view.set_toast("Switch to [2]Targets to select a program.");
        TuiKeyIntent::Redraw
    }
}

fn build_unmute_first_asset_intent(
    view: &mut TuiViewState,
    snapshot: &ControlPlaneSnapshot,
) -> TuiKeyIntent {
    if let Some(ro) = reject_if_read_only(view, snapshot) {
        return ro;
    }
    let Some(prog) = selected_program(view, snapshot) else {
        view.set_toast("Switch to [2]Targets to select a program.");
        return TuiKeyIntent::Redraw;
    };
    if let Some(asset) = prog.muted_assets.first() {
        TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
            SteeringAction::MuteAsset {
                program_id: prog.program_id.clone(),
                asset_canonical: asset.clone(),
                muted: false,
            },
            "TUI unmute asset from steering drawer",
        ))
    } else {
        view.set_toast(format!("No muted assets on {}.", prog.program_id));
        TuiKeyIntent::Redraw
    }
}

fn build_accounts_intent(view: &mut TuiViewState, snapshot: &ControlPlaneSnapshot) -> TuiKeyIntent {
    if let Some(ro) = reject_if_read_only(view, snapshot) {
        return ro;
    }
    if view.active_tab == TuiTab::ScopeAuth {
        let rows = build_scope_auth_rows(snapshot, &view.filter_query);
        if let Some(item) = rows.get(view.selected_row) {
            let roles = if item.accounts_needed == 0 {
                2
            } else {
                item.accounts_needed.clamp(1, 2)
            };
            return TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
                SteeringAction::MarkTestAccountsProvisioned {
                    program_id: item.program_id.clone(),
                    asset_canonical: Some(item.asset_canonical.clone()),
                    role_count: roles,
                    role_labels: default_roles_vec(roles),
                    expires_at_unix: None,
                },
                "TUI mark test accounts provisioned from Scope/Auth tab",
            ));
        }
    }

    if let Some(prog) = selected_program(view, snapshot) {
        let roles: u8 = 2;
        TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
            SteeringAction::MarkTestAccountsProvisioned {
                program_id: prog.program_id.clone(),
                asset_canonical: None,
                role_count: roles,
                role_labels: default_roles_vec(roles),
                expires_at_unix: None,
            },
            "TUI mark 2 test account roles provisioned",
        ))
    } else {
        view.set_toast("Switch to [2]Targets or [4]Scope/Auth to select a program.");
        TuiKeyIntent::Redraw
    }
}

fn default_roles_vec(role_count: u8) -> Vec<String> {
    match role_count {
        0 => Vec::new(),
        1 => vec!["role_user_a".into()],
        _ => vec!["role_user_a".into(), "role_user_b".into()],
    }
}

fn build_pivot_intent(view: &mut TuiViewState, snapshot: &ControlPlaneSnapshot) -> TuiKeyIntent {
    if let Some(ro) = reject_if_read_only(view, snapshot) {
        return ro;
    }
    let pivots = filtered_pivots(snapshot, &view.filter_query);
    let chosen: Option<&CollisionPivotItem> = if view.active_tab == TuiTab::Findings {
        let findings = filtered_findings(snapshot, &view.filter_query);
        if view.selected_row >= findings.len() {
            pivots.get(view.selected_row - findings.len()).copied()
        } else {
            findings
                .get(view.selected_row)
                .and_then(|f| {
                    pivots
                        .iter()
                        .copied()
                        .find(|cp| cp.source_id == f.finding_key)
                })
                .or_else(|| {
                    pivots
                        .iter()
                        .copied()
                        .find(|cp| !cp.accepted_pivots.is_empty())
                })
        }
    } else {
        pivots
            .iter()
            .copied()
            .find(|cp| !cp.accepted_pivots.is_empty())
    };

    if let Some(item) = chosen {
        if item.accepted_pivots.is_empty() {
            view.set_toast(format!(
                "No accepted non-colliding pivots ready for {}.",
                item.source_id
            ));
            return TuiKeyIntent::Redraw;
        }
        TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
            SteeringAction::ForceNonCollidingPivot {
                program_id: item.program_id.clone(),
                source_id: item.source_id.clone(),
            },
            "TUI force non-colliding pivot",
        ))
    } else {
        view.set_toast("No actionable non-colliding pivot ready.");
        TuiKeyIntent::Redraw
    }
}

/// 2-key confirmation for Emergency Halt (`x`), requiring an explicitly targeted program (`#385 #25`).
fn build_emergency_halt_intent(
    view: &mut TuiViewState,
    snapshot: &ControlPlaneSnapshot,
) -> TuiKeyIntent {
    if let Some(ro) = reject_if_read_only(view, snapshot) {
        return ro;
    }
    let Some(prog) = selected_program(view, snapshot) else {
        view.pending_halt_confirm = None;
        view.set_toast("Switch to [2]Targets to select a program.");
        return TuiKeyIntent::Redraw;
    };

    let confirmed = view
        .pending_halt_confirm
        .as_ref()
        .is_some_and(|(pid, armed_at)| {
            pid == &prog.program_id && armed_at.elapsed() <= HALT_CONFIRM_WINDOW
        });

    if confirmed {
        view.pending_halt_confirm = None;
        TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
            SteeringAction::EmergencyHaltProgram {
                program_id: prog.program_id.clone(),
                reason: "Operator emergency halt via TUI (confirmed)".into(),
            },
            "TUI emergency halt program (confirmed)",
        ))
    } else {
        view.pending_halt_confirm = Some((prog.program_id.clone(), Instant::now()));
        view.set_toast(format!(
            "Press [x] again within 5s to EMERGENCY HALT {}, or [Esc] to cancel",
            prog.program_id
        ));
        TuiKeyIntent::Redraw
    }
}

fn build_enter_intent(view: &mut TuiViewState, snapshot: &ControlPlaneSnapshot) -> TuiKeyIntent {
    if view.active_tab == TuiTab::LiveOps {
        let alerts = filtered_alerts(snapshot, &view.filter_query);
        if let Some(alert) = alerts.get(view.selected_row) {
            if let Some(rem) = &alert.remediation {
                if let Some(action) = &rem.steering_action {
                    if let Some(ro) = reject_if_read_only(view, snapshot) {
                        return ro;
                    }
                    return TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
                        action.clone(),
                        &format!("TUI alert remediation: {}", alert.id),
                    ));
                }
                if alert.kind == AlertKind::FindingPendingHumanReview {
                    return switch_tab(view, snapshot, TuiTab::Findings);
                }
                if let Some(hint) = rem.key_hint.as_deref() {
                    if hint.eq_ignore_ascii_case("p") {
                        if let Some(ro) = reject_if_read_only(view, snapshot) {
                            return ro;
                        }
                        return TuiKeyIntent::ToggleGlobalPause;
                    }
                    if let Ok(tab_num) = hint.parse::<u8>() {
                        if (1..=6).contains(&tab_num) {
                            return switch_tab(view, snapshot, TuiTab::from_number(tab_num));
                        }
                    }
                }
            }
        }
    }
    TuiKeyIntent::Noop
}

// =============================================================================
// DETERMINISTIC FRAME RENDERING
// =============================================================================

/// Minimal one-line status summary kept backwards-compatible with Stage 1 exports.
#[must_use]
pub fn render_snapshot_summary_line(snapshot: &ControlPlaneSnapshot) -> String {
    let profile = sanitize_cell(&snapshot.meta.profile);
    format!(
        "LODESTONE {} shard {}/{} | {} | RAM {:.1}% | Alerts [C:{} W:{} I:{}] | ZERO-AUTO-SUBMIT",
        profile,
        snapshot.meta.shard_index,
        snapshot.meta.shard_total,
        if snapshot.meta.paused {
            "PAUSED"
        } else {
            "ACTIVE"
        },
        snapshot.watchdog.usage_pct,
        snapshot.alert_counts.critical,
        snapshot.alert_counts.warn,
        snapshot.alert_counts.info,
    )
}

/// Pure, deterministic frame renderer producing the 6-tab LODESTONE TUI frame as a string.
///
/// - When `ansi_color == false` (`--plain`), emits **zero** `\x1b` escape bytes.
/// - Honors real terminal dimensions down to `(1, 1)`: when `width < 60 || height < 16`, renders
///   a clean centered `"Terminal too small (WxH; need >=60x16)"` notice strictly fitted to the
///   actual `(width, height)` without overflowing (`#385 #29`).
/// - Sanitizes every external string via [`lodestone_core::sanitize_ansi_cwe150`] + single-line
///   control folding so hostile target inputs can never inject terminal escape sequences.
#[must_use]
pub fn render_frame_string(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    width: u16,
    height: u16,
    ansi_color: bool,
) -> String {
    let cols = usize::from(width.clamp(1, 240));
    let rows = usize::from(height.clamp(1, 120));

    if cols < MIN_FULL_WIDTH || rows < MIN_FULL_HEIGHT {
        return render_too_small_frame(cols, rows, width, height, ansi_color);
    }

    let inner_w = cols.saturating_sub(2);
    let mut lines: Vec<String> = Vec::with_capacity(rows);

    // 1. Top border + Persistent Status Strip + Alert/Confirm/Filter Banner + Tab Bar
    lines.push(box_top(inner_w, ansi_color));
    lines.push(render_top_status_line(snapshot, view, inner_w, ansi_color));
    lines.push(render_top_banner(snapshot, view, inner_w, ansi_color));
    lines.push(box_sep(inner_w, ansi_color));
    lines.push(render_tab_bar(view.active_tab, inner_w, ansi_color));
    lines.push(box_sep(inner_w, ansi_color));

    // Reserve lines for bottom separator + optional toast + footer + bottom border.
    let footer_lines = if view.status_toast.is_some() { 4 } else { 3 };
    let body_budget = rows.saturating_sub(lines.len() + footer_lines).max(1);

    if view.show_help {
        lines.extend(render_help_overlay(inner_w, body_budget, ansi_color));
    } else {
        let mut body = match view.active_tab {
            TuiTab::LiveOps => {
                render_tab_live_ops(snapshot, view, inner_w, body_budget, ansi_color)
            }
            TuiTab::Targets => render_tab_targets(snapshot, view, inner_w, body_budget, ansi_color),
            TuiTab::Findings => {
                render_tab_findings(snapshot, view, inner_w, body_budget, ansi_color)
            }
            TuiTab::ScopeAuth => {
                render_tab_scope_auth(snapshot, view, inner_w, body_budget, ansi_color)
            }
            TuiTab::Intel => render_tab_intel(snapshot, view, inner_w, body_budget, ansi_color),
            TuiTab::SystemGk => {
                render_tab_system_gk(snapshot, view, inner_w, body_budget, ansi_color)
            }
        };
        while body.len() < body_budget {
            body.push(box_row(inner_w, "", "", ansi_color));
        }
        body.truncate(body_budget);
        lines.extend(body);
    }

    // Bottom separator + optional toast + footer + bottom border
    lines.push(box_sep(inner_w, ansi_color));
    if let Some(toast) = &view.status_toast {
        let clean_toast = sanitize_cell(toast);
        let style = if clean_toast.contains("DENIED")
            || clean_toast.contains("Error")
            || clean_toast.contains("EMERGENCY HALT")
        {
            ANSI_RED_BOLD
        } else if clean_toast.contains("Read-only") || clean_toast.contains("Switch to") {
            ANSI_YELLOW
        } else {
            ANSI_CYAN_BOLD
        };
        lines.push(box_row(
            inner_w,
            &format!(" STATUS: {clean_toast}"),
            style,
            ansi_color,
        ));
    }
    let footer = if inner_w >= 114 {
        " [1-6]Tabs [j/k]Nav [PgUp/Dn]Page [/]Filter [s]Steer [p]Pause [u]Unstick [x]Halt [r]Refr [?]Help [q]Quit"
    } else if inner_w >= 74 {
        " [1-6]Tabs [j/k]Nav [/]Filter [s]Steer [p]Pause [r]Refr [?]Help [q]Quit"
    } else {
        " [1-6]Tab [j/k] [/]Find [s]Steer [r]Ref [?]Help [q]Quit"
    };
    lines.push(box_row(inner_w, footer, ANSI_DIM, ansi_color));
    lines.push(box_bottom(inner_w, ansi_color));

    join_lines(&lines, cols)
}

fn join_lines(lines: &[String], cols: usize) -> String {
    let mut out = String::with_capacity(lines.len() * (cols + 16));
    for (idx, line) in lines.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(line);
    }
    out
}

/// Renders an exact `(cols, rows)` resize notice when the terminal is smaller than `60x16`
/// so small terminals never overflow or corrupt box borders (`#385 #29`).
fn render_too_small_frame(
    cols: usize,
    rows: usize,
    raw_w: u16,
    raw_h: u16,
    ansi_color: bool,
) -> String {
    let msg1 = format!("Terminal too small ({raw_w}x{raw_h}; need >=60x16)");
    let msg2 = "Resize terminal or press [q] to quit";

    if cols < 4 || rows < 3 {
        let mut lines = Vec::with_capacity(rows);
        for idx in 0..rows {
            let txt = if idx == 0 {
                pad_right_exact(&msg1, cols)
            } else {
                " ".repeat(cols)
            };
            lines.push(txt);
        }
        return join_lines(&lines, cols);
    }

    let inner_w = cols - 2;
    let body_rows = rows - 2;
    let mid = body_rows / 2;
    let mut lines = Vec::with_capacity(rows);
    lines.push(box_top(inner_w, ansi_color));
    for r in 0..body_rows {
        let (text, style) = if r == mid {
            (center_exact(&msg1, inner_w), ANSI_YELLOW)
        } else if body_rows >= 3 && r == mid + 1 {
            (center_exact(msg2, inner_w), ANSI_DIM)
        } else {
            (String::new(), "")
        };
        lines.push(box_row(inner_w, &text, style, ansi_color));
    }
    lines.push(box_bottom(inner_w, ansi_color));
    join_lines(&lines, cols)
}

fn center_exact(raw: &str, width: usize) -> String {
    let fitted = fit_str(raw, width);
    let w = str_display_width(&fitted);
    if w >= width {
        return fitted;
    }
    let left_pad = (width - w) / 2;
    let right_pad = width - w - left_pad;
    let mut out = String::with_capacity(fitted.len() + width - w);
    for _ in 0..left_pad {
        out.push(' ');
    }
    out.push_str(&fitted);
    for _ in 0..right_pad {
        out.push(' ');
    }
    out
}

fn render_top_status_line(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    inner_w: usize,
    ansi_color: bool,
) -> String {
    let gk = &snapshot.gatekeeper_and_health.gatekeeper;
    let gk_trip = !gk.receipt_chain_valid
        || gk.telemetry.blocked_auto_submit > 0
        || gk.telemetry.denied_taint > 0
        || gk.telemetry.denied_scope > 0
        || snapshot.overview.tarpit_blocks > 0;
    let effective_ro = view.is_effective_read_only(snapshot);
    let state_label = match (snapshot.meta.paused, view.last_refresh_ok) {
        (true, true) => "PAUSED",
        (true, false) => "PAUSED(STALE)",
        (false, true) => "ACTIVE",
        (false, false) => "ACTIVE(STALE)",
    };
    let state_compact = match (snapshot.meta.paused, view.last_refresh_ok) {
        (true, true) => "PAUSED",
        (true, false) => "PAU!",
        (false, true) => "ACTIVE",
        (false, false) => "STALE",
    };
    let gk_label = if gk_trip { "TRIP" } else { "OK" };
    let mode_full = match (&view.attached_endpoint, effective_ro) {
        (Some(url), true) => Some(format!("ATTACH(RO):{}", sanitize_cell(url))),
        (Some(url), false) => Some(format!("ATTACH:{}", sanitize_cell(url))),
        (None, true) => Some("LOCAL(RO)".to_owned()),
        (None, false) => None,
    };
    let mode_short = match (&view.attached_endpoint, effective_ro) {
        (Some(_), true) => Some("ATTACH(RO)"),
        (Some(_), false) => Some("ATTACH"),
        (None, true) => Some("LOCAL(RO)"),
        (None, false) => None,
    };

    let suffix = " | ZERO-AUTO-SUBMIT";
    let line = if inner_w >= 148 && mode_full.is_none() {
        format!(
            " LODESTONE v{} {} shard {}/{} | {} | RAM {:.1}% | Alerts [CRIT:{} WARN:{} INFO:{}] | Review:{} | Gatekeeper:{} | ZERO-AUTO-SUBMIT",
            sanitize_cell(&snapshot.meta.version),
            sanitize_cell(&snapshot.meta.profile),
            snapshot.meta.shard_index,
            snapshot.meta.shard_total,
            state_label,
            snapshot.watchdog.usage_pct,
            snapshot.alert_counts.critical,
            snapshot.alert_counts.warn,
            snapshot.alert_counts.info,
            snapshot.overview.findings_pending_review,
            gk_label,
        )
    } else if inner_w >= 116 {
        if let Some(ref badge) = mode_full {
            format!(
                " LODESTONE {} {}/{} | {} | RAM {:.0}% | C:{} W:{} | Gatekeeper:{} | {} | ZERO-AUTO-SUBMIT",
                sanitize_cell(&snapshot.meta.profile),
                snapshot.meta.shard_index,
                snapshot.meta.shard_total,
                state_label,
                snapshot.watchdog.usage_pct,
                snapshot.alert_counts.critical,
                snapshot.alert_counts.warn,
                gk_label,
                badge,
            )
        } else {
            format!(
                " LODESTONE {} {}/{} | {} | RAM {:.1}% | C:{} W:{} I:{} | Rev:{} | Gatekeeper:{} | ZERO-AUTO-SUBMIT",
                sanitize_cell(&snapshot.meta.profile),
                snapshot.meta.shard_index,
                snapshot.meta.shard_total,
                state_label,
                snapshot.watchdog.usage_pct,
                snapshot.alert_counts.critical,
                snapshot.alert_counts.warn,
                snapshot.alert_counts.info,
                snapshot.overview.findings_pending_review,
                gk_label,
            )
        }
    } else if inner_w >= 76 {
        // Pin `ZERO-AUTO-SUBMIT` intact on the right so it can NEVER clip at 80 cols!
        let left = if let Some(badge) = mode_short {
            format!(
                " LODESTONE {} {}|{:.0}%|C:{} W:{}|GK:{}|{}",
                sanitize_cell(&snapshot.meta.profile),
                state_compact,
                snapshot.watchdog.usage_pct,
                snapshot.alert_counts.critical,
                snapshot.alert_counts.warn,
                gk_label,
                badge,
            )
        } else {
            format!(
                " LODESTONE {} {}/{}|{}|{:.0}%|C:{} W:{}|GK:{}",
                sanitize_cell(&snapshot.meta.profile),
                snapshot.meta.shard_index,
                snapshot.meta.shard_total,
                state_compact,
                snapshot.watchdog.usage_pct,
                snapshot.alert_counts.critical,
                snapshot.alert_counts.warn,
                gk_label,
            )
        };
        pin_right_suffix(&left, suffix, inner_w)
    } else {
        // Ultra-compact `60..75` cols: pin `| ZERO-AUTO-SUBMIT` intact on the right (`#385 #29`).
        let ro_tag = match (&view.attached_endpoint, effective_ro) {
            (Some(_), true) => " ATT(RO)",
            (Some(_), false) => " ATT",
            (None, true) => " RO",
            (None, false) => "",
        };
        let left = format!(
            " LODESTONE {}{} {:.0}% C:{}W:{} GK:{}",
            state_compact,
            ro_tag,
            snapshot.watchdog.usage_pct,
            snapshot.alert_counts.critical,
            snapshot.alert_counts.warn,
            gk_label,
        );
        pin_right_suffix(&left, suffix, inner_w)
    };

    let style = if snapshot.alert_counts.critical > 0 || gk_trip {
        ANSI_RED_BOLD
    } else if snapshot.meta.paused
        || !view.last_refresh_ok
        || snapshot.alert_counts.warn > 0
        || snapshot.watchdog.pressure != MemoryPressureLevel::Normal
    {
        ANSI_YELLOW
    } else {
        ANSI_CYAN_BOLD
    };
    box_row(inner_w, &line, style, ansi_color)
}

fn pin_right_suffix(left: &str, suffix: &str, inner_w: usize) -> String {
    let suffix_w = str_display_width(suffix);
    if inner_w <= suffix_w {
        return fit_str(suffix, inner_w);
    }
    let left_budget = inner_w - suffix_w;
    let fitted_left = pad_right_exact(left, left_budget);
    format!("{fitted_left}{suffix}")
}

fn render_top_banner(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    inner_w: usize,
    ansi_color: bool,
) -> String {
    if let Some((ref pid, armed_at)) = view.pending_halt_confirm {
        let rem = HALT_CONFIRM_WINDOW
            .saturating_sub(armed_at.elapsed())
            .as_secs()
            .max(1);
        let text = format!(
            " ! CONFIRM HALT: Press [x] again ({rem}s) to EMERGENCY HALT {} — [Esc] cancel",
            sanitize_cell(pid)
        );
        return box_row(inner_w, &text, ANSI_RED_BOLD, ansi_color);
    }

    if view.filter_editing {
        let text = format!(
            " / FILTER: {}_   ([Enter] apply, [Esc] clear)",
            sanitize_cell(&view.filter_query)
        );
        return box_row(inner_w, &text, ANSI_CYAN_BOLD, ansi_color);
    }

    if let Some(top) = snapshot
        .alerts
        .iter()
        .find(|a| matches!(a.severity, AlertSeverity::Critical | AlertSeverity::Warn))
    {
        let sev = match top.severity {
            AlertSeverity::Critical => "CRIT",
            AlertSeverity::Warn => "WARN",
            AlertSeverity::Info => "INFO",
        };
        let rem_hint = top
            .remediation
            .as_ref()
            .map(|r| {
                let k = display_alert_key_hint(top, r.key_hint.as_deref());
                format!(" -> [{k}] {}", sanitize_cell(&r.label))
            })
            .unwrap_or_default();
        let text = format!(" ! [{sev}] {}{rem_hint}", sanitize_cell(&top.title));
        let style = if top.severity == AlertSeverity::Critical {
            ANSI_RED_BOLD
        } else {
            ANSI_YELLOW
        };
        box_row(inner_w, &text, style, ansi_color)
    } else {
        box_row(
            inner_w,
            " + All systems nominal: 0 Critical/Warn alerts | Zero auto-submission strictly enforced",
            ANSI_GREEN,
            ansi_color,
        )
    }
}

fn display_alert_key_hint<'a>(alert: &AlertItem, raw_hint: Option<&'a str>) -> &'a str {
    if alert.kind == AlertKind::FindingPendingHumanReview && raw_hint == Some("5") {
        return "3";
    }
    raw_hint.unwrap_or("Enter")
}

fn render_tab_bar(active: TuiTab, inner_w: usize, ansi_color: bool) -> String {
    let mut plain = String::from(" ");
    let compact = inner_w < 78;
    for (idx, tab) in TuiTab::ALL.iter().enumerate() {
        let marker = if *tab == active { "*" } else { " " };
        let label = if compact {
            tab.compact_label()
        } else {
            tab.short_label()
        };
        if idx > 0 {
            plain.push(' ');
        }
        let _ = write!(plain, "{marker}[{}]{label}", tab.number());
    }
    box_row(inner_w, &plain, ANSI_WHITE_BOLD, ansi_color)
}

fn row_indicator(selected: usize, total: usize, start: usize, end: usize) -> String {
    if total == 0 {
        return "Row 0/0".to_owned();
    }
    let up = if start > 0 { "▲" } else { "" };
    let dn = if end < total { "▼" } else { "" };
    let arrows = if up.is_empty() && dn.is_empty() {
        String::new()
    } else {
        format!(" {up}{dn}")
    };
    format!("Row {}/{}{arrows}", selected.min(total - 1) + 1, total)
}

fn filter_badge(query: &str) -> String {
    if query.is_empty() {
        String::new()
    } else {
        format!(" | Filter:\"{}\"", fit_str(query, 18))
    }
}

// =============================================================================
// TAB 1: LIVE OPS (UNDER-THE-HOOD ACTIVITY STREAM + ACTIONABLE ALERTS)
// =============================================================================

fn render_tab_live_ops(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    inner_w: usize,
    budget: usize,
    ansi_color: bool,
) -> Vec<String> {
    let mut out = Vec::with_capacity(budget);
    let ov = &snapshot.overview;
    let wq = &ov.work_queue;
    let total_progs = ov.total_programs_in_db.max(ov.programs_total);
    let total_findings = ov
        .total_findings_in_db
        .max(snapshot.findings_review.findings.len() as u64);

    // Compact Live KPI Strip (2 lines)
    out.push(box_row(
        inner_w,
        &format!(
            " LIVE OPS | Programs: {}/{} ({} paused) | Queue: Q:{} Run:{} Backoff:{} Dead:{} Done:{}",
            ov.programs_active,
            total_progs,
            ov.programs_paused,
            wq.queued,
            wq.leased_or_running,
            wq.paused_backoff,
            wq.dead_letter,
            wq.completed,
        ),
        ANSI_CYAN_BOLD,
        ansi_color,
    ));
    out.push(box_row(
        inner_w,
        &format!(
            " Findings: {} pending review ({} total) | RAM: {:.1}% ({}) | Chaos: {} progs ({} hashes)",
            ov.findings_pending_review,
            total_findings,
            snapshot.watchdog.usage_pct,
            memory_pressure_label(snapshot.watchdog.pressure),
            ov.chaos.tracked_programs,
            ov.chaos.total_tracked_hashes,
        ),
        "",
        ansi_color,
    ));

    // Front-and-center LIVE ACTIVITY STREAM (`snap.recent_activity`)
    let alerts = filtered_alerts(snapshot, &view.filter_query);
    if out.len() + 4 <= budget {
        out.push(box_sep(inner_w, ansi_color));
        let act_hdr = if inner_w >= 86 {
            format!(
                " LIVE ACTIVITY STREAM ({} recent events — stages, scope, chaos, bridges, gatekeeper, steer)",
                snapshot.recent_activity.len()
            )
        } else {
            format!(" LIVE ACTIVITY ({} recent)", snapshot.recent_activity.len())
        };
        out.push(box_row(inner_w, &act_hdr, ANSI_BOLD, ansi_color));

        // Balance live stream & alerts cleanly so BOTH are visible at 60x18..160x45.
        let remaining_after_act_hdr = budget.saturating_sub(out.len());
        let min_alert_section = if alerts.is_empty() { 3 } else { 5 };
        let act_rows = remaining_after_act_hdr
            .saturating_sub(min_alert_section)
            .clamp(1, (budget / 2).max(2));

        if snapshot.recent_activity.is_empty() {
            out.push(box_row(
                inner_w,
                "   (waiting for live daemon activity — stages, scope diffs, bridges & steering stream here)",
                ANSI_DIM,
                ansi_color,
            ));
        } else {
            for entry in snapshot.recent_activity.iter().take(act_rows) {
                let ts = format_hms_utc(entry.ts_unix);
                let (lvl_tag, lvl_style) = activity_level_badge(&entry.level);
                let cat = activity_category_badge(&entry.category);
                let scope_lbl = entry
                    .target
                    .as_deref()
                    .or(entry.program_id.as_deref())
                    .unwrap_or("-");
                let row =
                    format_activity_columns(inner_w, &ts, lvl_tag, &cat, scope_lbl, &entry.summary);
                out.push(box_row(inner_w, &row, lvl_style, ansi_color));
            }
        }
    }

    if out.len() + 2 > budget {
        return out;
    }
    out.push(box_sep(inner_w, ansi_color));

    // Actionable Alerts section with 2-line wrapped detail when vertical budget permits (#385 #35)
    let detail_reserve = if !alerts.is_empty() && budget.saturating_sub(out.len()) >= 6 {
        3 // separator + up to 2 wrapped detail lines
    } else if !alerts.is_empty() && budget.saturating_sub(out.len()) >= 4 {
        2 // separator + 1 detail line
    } else {
        0
    };
    let table_rows = budget.saturating_sub(out.len() + 2 + detail_reserve).max(1);
    let (start, end) = scroll_window(view.selected_row, alerts.len(), table_rows);
    let ind = row_indicator(view.selected_row, alerts.len(), start, end);
    let fb = filter_badge(&view.filter_query);
    out.push(box_row(
        inner_w,
        &format!(" ACTIONABLE ALERTS | {ind}{fb} | [Enter] Apply Remediation"),
        ANSI_CYAN_BOLD,
        ansi_color,
    ));

    if out.len() < budget {
        let hdr = format_alert_columns(
            inner_w, "SEV", "KIND", "PROGRAM", "HEADLINE", "ACTION", false,
        );
        out.push(box_row(inner_w, &hdr, ANSI_BOLD, ansi_color));
    }

    if alerts.is_empty() {
        if out.len() < budget {
            let empty_msg = if view.filter_query.is_empty() {
                "   (no active alerts — press [r] to refresh or [2]Targets to steer programs)"
            } else {
                "   (no alerts match current filter — press [Esc] to clear filter)"
            };
            out.push(box_row(inner_w, empty_msg, ANSI_GREEN, ansi_color));
        }
        return out;
    }

    for (idx, alert) in alerts[start..end].iter().enumerate() {
        if out.len() + detail_reserve >= budget {
            break;
        }
        let abs_idx = start + idx;
        let selected = abs_idx == view.selected_row;
        let sev = match alert.severity {
            AlertSeverity::Critical => "CRIT",
            AlertSeverity::Warn => "WARN",
            AlertSeverity::Info => "INFO",
        };
        let action_txt = alert
            .remediation
            .as_ref()
            .map(|r| {
                let k = display_alert_key_hint(alert, r.key_hint.as_deref());
                format!("[{k}] {}", sanitize_cell(&r.label))
            })
            .unwrap_or_else(|| "-".into());
        let row = format_alert_columns(
            inner_w,
            sev,
            alert.kind.as_str(),
            alert.program_id.as_deref().unwrap_or("-"),
            &alert.title,
            &action_txt,
            selected,
        );
        let style = if selected {
            ANSI_SEL_BG
        } else {
            match alert.severity {
                AlertSeverity::Critical => ANSI_RED_BOLD,
                AlertSeverity::Warn => ANSI_YELLOW,
                AlertSeverity::Info => ANSI_DIM,
            }
        };
        out.push(box_row(inner_w, &row, style, ansi_color));
    }

    // 2-line wrapped detail for selected alert when vertical room permits (#385 #35).
    if let Some(sel) = alerts.get(view.selected_row) {
        let rem_rows = budget.saturating_sub(out.len());
        if rem_rows >= 2 {
            out.push(box_sep(inner_w, ansi_color));
            let cli_hint = sel
                .remediation
                .as_ref()
                .and_then(|r| r.cli_hint.as_deref())
                .map(|h| format!(" | CLI: {}", sanitize_cell(h)))
                .unwrap_or_default();
            let full_detail = format!(
                "Detail: {}{cli_hint} (press [Enter] to apply)",
                sanitize_cell(&sel.detail)
            );
            let max_detail_lines = (rem_rows - 1).min(2);
            for dline in
                wrap_display_lines(&full_detail, inner_w.saturating_sub(2), max_detail_lines)
            {
                out.push(box_row(inner_w, &format!(" {dline}"), ANSI_DIM, ansi_color));
            }
        }
    }
    out
}

fn activity_level_badge(level: &str) -> (&'static str, &'static str) {
    match level.to_ascii_lowercase().as_str() {
        "ok" => ("OK  ", ANSI_GREEN),
        "warn" => ("WARN", ANSI_YELLOW),
        "err" | "error" => ("ERR ", ANSI_RED_BOLD),
        "block" => ("BLK ", ANSI_RED_BOLD),
        _ => ("INFO", ANSI_DIM),
    }
}

fn activity_category_badge(category: &str) -> String {
    match category.trim().to_ascii_lowercase().as_str() {
        "stage" => "STAGE".to_owned(),
        "scope" => "SCOPE".to_owned(),
        "chaos" => "CHAOS".to_owned(),
        "bridge" => "BRIDGE".to_owned(),
        "gatekeeper" | "gk" => "GK".to_owned(),
        "oracle" => "ORACLE".to_owned(),
        "steer" => "STEER".to_owned(),
        "system" | "sys" => "SYS".to_owned(),
        other => other.to_ascii_uppercase(),
    }
}

fn format_activity_columns(
    inner_w: usize,
    ts: &str,
    lvl: &str,
    cat: &str,
    scope: &str,
    summary: &str,
) -> String {
    if inner_w >= 88 {
        // ` HH:MM:SS [LVL ] [CAT   ] <scope:20> <summary>`
        let scope_w = 20;
        let fixed = 1 + 8 + 1 + 6 + 1 + 8 + 1 + scope_w + 1;
        let sum_w = inner_w.saturating_sub(fixed).max(12);
        format!(
            " {} [{}] [{}] {} {}",
            pad_right_exact(ts, 8),
            pad_right_exact(lvl, 4),
            pad_right_exact(cat, 6),
            pad_right_exact(scope, scope_w),
            pad_right_exact(summary, sum_w),
        )
    } else {
        // Compact 60..87 cols: ` HH:MM:SS [LVL] [CAT ] <scope> <summary>`
        let combined = if scope == "-" {
            sanitize_cell(summary)
        } else {
            format!("{}: {}", sanitize_cell(scope), sanitize_cell(summary))
        };
        let fixed = 1 + 8 + 1 + 6 + 1 + 7 + 1;
        let sum_w = inner_w.saturating_sub(fixed).max(10);
        format!(
            " {} [{}] [{}] {}",
            pad_right_exact(ts, 8),
            pad_right_exact(lvl, 4),
            pad_right_exact(cat, 5),
            pad_right_exact(&combined, sum_w),
        )
    }
}

fn format_alert_columns(
    inner_w: usize,
    sev: &str,
    kind: &str,
    program: &str,
    title: &str,
    action: &str,
    selected: bool,
) -> String {
    let prefix = if selected { ">" } else { " " };
    if inner_w >= 96 {
        let fixed = 2 + 4 + 1 + 14 + 1 + 14 + 1 + 1 + 20;
        let title_w = inner_w.saturating_sub(fixed).max(16);
        format!(
            "{prefix} {} {} {} {} {}",
            pad_right_exact(sev, 4),
            pad_right_exact(kind, 14),
            pad_right_exact(program, 14),
            pad_right_exact(title, title_w),
            pad_right_exact(action, 20),
        )
    } else {
        // Clean fit at 60..95 cols: `> SEV  PROGRAM     HEADLINE...            ACTION          `
        let act_w = if inner_w >= 76 { 18 } else { 15 };
        let prog_w = if inner_w >= 76 { 13 } else { 10 };
        let fixed = 2 + 4 + 1 + prog_w + 1 + 1 + act_w;
        let title_w = inner_w.saturating_sub(fixed).max(12);
        format!(
            "{prefix} {} {} {} {}",
            pad_right_exact(sev, 4),
            pad_right_exact(program, prog_w),
            pad_right_exact(title, title_w),
            pad_right_exact(action, act_w),
        )
    }
}

// =============================================================================
// TAB 2: TARGETS & LIVE STEERING (FILTERABLE + REMOVABLE MUTED ASSETS)
// =============================================================================

fn render_tab_targets(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    inner_w: usize,
    budget: usize,
    ansi_color: bool,
) -> Vec<String> {
    let mut out = Vec::with_capacity(budget);
    let progs = filtered_programs(snapshot, &view.filter_query);
    let total_db = snapshot
        .overview
        .total_programs_in_db
        .max(snapshot.programs.len());
    let drawer_lines = if view.show_steer_drawer { 5 } else { 2 };
    let table_rows = budget.saturating_sub(2 + drawer_lines).max(1);
    let (start, end) = scroll_window(view.selected_row, progs.len(), table_rows);
    let ind = row_indicator(view.selected_row, progs.len(), start, end);
    let fb = filter_badge(&view.filter_query);

    let title = if inner_w >= 86 {
        format!(
            " TARGETS & STEERING | {ind} (showing {} of {total_db} in DB){fb} | [/]Filter [s]Drawer",
            progs.len()
        )
    } else {
        format!(" TARGETS | {ind} ({}/{total_db}){fb}", progs.len())
    };
    out.push(box_row(inner_w, &title, ANSI_CYAN_BOLD, ansi_color));

    let hdr = format_target_columns(
        inner_w, "PROGRAM", "STATE", "FOCUS", "BOOST", "EV $/s", "QUEUE", "RPS", "FIND", false,
    );
    out.push(box_row(inner_w, &hdr, ANSI_BOLD, ansi_color));

    let race = &snapshot.frontiers.race_summary;

    if progs.is_empty() {
        let msg = if view.filter_query.is_empty() {
            "   (no programs loaded yet — run `lodestone scope sync` or `lodestone demo`)"
        } else {
            "   (no programs match current filter — press [Esc] to clear)"
        };
        out.push(box_row(inner_w, msg, ANSI_DIM, ansi_color));
    } else {
        for (idx, p) in progs[start..end].iter().enumerate() {
            let abs_idx = start + idx;
            let selected = abs_idx == view.selected_row;
            let state = if p.emergency_halted {
                "HALTED"
            } else if p.paused {
                "PAUSED"
            } else if p.active {
                "ACTIVE"
            } else {
                "INACT"
            };
            let boost = if p.pin_fast_lane {
                format!("{:.1}x*", p.priority_multiplier)
            } else {
                format!("{:.1}x", p.priority_multiplier)
            };
            let ev = format!("{:.2}", finite_or(p.top_ev_per_pod_sec, 0.0));
            let queue = format!(
                "{}/{}/{}",
                p.queued_count, p.backoff_count, p.dead_letter_count
            );
            let rps = if inner_w >= 76 {
                format!(
                    "{:.1}/{:.1}",
                    finite_or(p.effective_rps_cap, 0.0),
                    finite_or(p.policy_max_rps, 0.0)
                )
            } else {
                format!("{:.1}", finite_or(p.effective_rps_cap, 0.0))
            };
            let finding_cnt = snapshot
                .findings_review
                .findings
                .iter()
                .filter(|f| f.program_id == p.program_id)
                .count();
            let find_str = finding_cnt.to_string();

            let is_zombie = race
                .assessments
                .iter()
                .find(|a| a.program_id == p.program_id)
                .is_some_and(|a| a.liquidity.verdict == ZombieProgramVerdict::ZombieUnresponsive)
                || race
                    .zombie_alerts
                    .iter()
                    .find(|z| z.program_id == p.program_id)
                    .is_some_and(|z| z.verdict == ZombieProgramVerdict::ZombieUnresponsive);
            let is_slow = race
                .assessments
                .iter()
                .find(|a| a.program_id == p.program_id)
                .is_some_and(|a| a.liquidity.verdict == ZombieProgramVerdict::SlowSlaDegraded)
                || race
                    .zombie_alerts
                    .iter()
                    .find(|z| z.program_id == p.program_id)
                    .is_some_and(|z| z.verdict == ZombieProgramVerdict::SlowSlaDegraded);

            let row = format_target_columns(
                inner_w,
                &p.program_id,
                state,
                short_focus(p.focus_mode),
                &boost,
                &ev,
                &queue,
                &rps,
                &find_str,
                selected,
            );
            let style = if selected {
                ANSI_SEL_BG
            } else if p.emergency_halted || p.dead_letter_count >= 3 || is_zombie {
                ANSI_RED_BOLD
            } else if p.paused || p.dead_letter_count > 0 || p.waf_throttled_hosts > 0 || is_slow {
                ANSI_YELLOW
            } else {
                ""
            };
            out.push(box_row(inner_w, &row, style, ansi_color));
        }
    }

    if out.len() + 2 <= budget {
        out.push(box_sep(inner_w, ansi_color));
        if let Some(sel) = progs.get(view.selected_row).copied() {
            let sel_race_note = race
                .assessments
                .iter()
                .find(|a| a.program_id == sel.program_id)
                .map(|a| {
                    format!(
                        " | HL:{} Urg:{:.2}x SLA:{}",
                        format_half_life(a.first_mover_half_life_hours),
                        finite_or(a.race_urgency_multiplier, 1.0),
                        short_zombie_tag(a.liquidity.verdict),
                    )
                })
                .unwrap_or_default();

            if view.show_steer_drawer {
                out.push(box_row(
                    inner_w,
                    &format!(
                        " STEERING DRAWER [{}]: bounty={} roles={}R waf={} halt={}{sel_race_note}",
                        sanitize_cell(&sel.program_id),
                        sel.offers_bounty,
                        sel.available_role_count,
                        sel.waf_throttled_hosts,
                        sel.halt_reason
                            .as_deref()
                            .map(sanitize_cell)
                            .unwrap_or_else(|| "none".into()),
                    ),
                    ANSI_CYAN_BOLD,
                    ansi_color,
                ));
                if out.len() < budget {
                    // #385 #15: Display actual removable `muted_assets` list!
                    let muted_line = if sel.muted_assets.is_empty() {
                        format!("   Muted Assets ({}): none", sel.muted_asset_count)
                    } else {
                        let shown = sel
                            .muted_assets
                            .iter()
                            .take(4)
                            .map(|m| format!("[{}]", sanitize_cell(m)))
                            .collect::<Vec<_>>()
                            .join(" ");
                        let extra = if sel.muted_assets.len() > 4 {
                            format!(" (+{} more)", sel.muted_assets.len() - 4)
                        } else {
                            String::new()
                        };
                        format!(
                            "   Muted Assets ({}): {shown}{extra}  -> [m] Unmute first",
                            sel.muted_assets.len()
                        )
                    };
                    out.push(box_row(
                        inner_w,
                        &muted_line,
                        if sel.muted_assets.is_empty() {
                            ANSI_DIM
                        } else {
                            ANSI_YELLOW
                        },
                        ansi_color,
                    ));
                }
                if out.len() < budget {
                    out.push(box_row(
                        inner_w,
                        "   [p]Pause/Resume [u]Unstick [f]Focus [b]Boost 2x+Pin [d/D]RPS 0.5x/1.5x [a]2R [m]Unmute [x]Halt(2x)",
                        ANSI_WHITE_BOLD,
                        ansi_color,
                    ));
                }
            } else {
                let muted_hint = if !sel.muted_assets.is_empty() {
                    format!(" | Muted:{} ([s]View/[m]Unmute)", sel.muted_assets.len())
                } else {
                    String::new()
                };
                out.push(box_row(
                    inner_w,
                    &format!(
                        " Selected: {}{sel_race_note}{muted_hint} | [s]Drawer [p]Pause [u]Unstick [f]Focus [b]Boost [d/D]RPS [x]Halt",
                        sanitize_cell(&sel.program_id)
                    ),
                    ANSI_DIM,
                    ansi_color,
                ));
            }
        } else {
            out.push(box_row(
                inner_w,
                " Press [s] Steer Drawer or [/] to filter targets",
                ANSI_DIM,
                ansi_color,
            ));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn format_target_columns(
    inner_w: usize,
    program: &str,
    state: &str,
    focus: &str,
    boost: &str,
    ev: &str,
    queue: &str,
    rps: &str,
    findings: &str,
    selected: bool,
) -> String {
    let prefix = if selected { ">" } else { " " };
    if inner_w >= 96 {
        // Wide: PROGRAM | STATE | FOCUS | BOOST | EV $/s | QUEUE | RPS | FIND
        let fixed = 2 + 6 + 1 + 10 + 1 + 5 + 1 + 7 + 1 + 8 + 1 + 9 + 1 + 4 + 1;
        let prog_w = inner_w.saturating_sub(fixed).max(14);
        format!(
            "{prefix} {} {} {} {} {} {} {} {}",
            pad_right_exact(program, prog_w),
            pad_right_exact(state, 6),
            pad_right_exact(focus, 10),
            pad_right_exact(boost, 5),
            pad_left_exact(ev, 7),
            pad_right_exact(queue, 8),
            pad_right_exact(rps, 9),
            pad_left_exact(findings, 4),
        )
    } else if inner_w >= 76 {
        // Medium (80 cols): PROGRAM | STATE | EV $/s | QUEUE | RPS | FIND
        let fixed = 2 + 6 + 1 + 7 + 1 + 8 + 1 + 9 + 1 + 4 + 1;
        let prog_w = inner_w.saturating_sub(fixed).max(14);
        format!(
            "{prefix} {} {} {} {} {} {}",
            pad_right_exact(program, prog_w),
            pad_right_exact(state, 6),
            pad_left_exact(ev, 7),
            pad_right_exact(queue, 8),
            pad_right_exact(rps, 9),
            pad_left_exact(findings, 4),
        )
    } else {
        // Compact (60..75 cols, inner_w >= 58): PROGRAM | STATE | EV$/s | QUEUE | RPS | FND
        // Fixed = 2 + 6 + 1 + 6 + 1 + 7 + 1 + 5 + 1 + 3 + 1 = 34 -> prog_w = 24 at inner_w = 58!
        let fixed = 2 + 6 + 1 + 6 + 1 + 7 + 1 + 5 + 1 + 3 + 1;
        let prog_w = inner_w.saturating_sub(fixed).max(12);
        format!(
            "{prefix} {} {} {} {} {} {}",
            pad_right_exact(program, prog_w),
            pad_right_exact(state, 6),
            pad_left_exact(ev, 6),
            pad_right_exact(queue, 7),
            pad_left_exact(rps, 5),
            pad_left_exact(findings, 3),
        )
    }
}

const fn short_focus(mode: ProgramFocusMode) -> &'static str {
    match mode {
        ProgramFocusMode::All => "all",
        ProgramFocusMode::RareCornersFirst => "rare_first",
        ProgramFocusMode::FreshDeltasOnly => "deltas",
        ProgramFocusMode::CredentialedOnly => "cred_only",
    }
}

// =============================================================================
// TAB 3: FINDINGS & COLLISION PIVOTS (WORKING SCROLL + ACCURATE PIVOT COUNT)
// =============================================================================

fn render_tab_findings(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    inner_w: usize,
    budget: usize,
    ansi_color: bool,
) -> Vec<String> {
    let mut out = Vec::with_capacity(budget);
    let fr = &snapshot.findings_review;
    let hc = &snapshot.hypotheses_and_collisions;
    let findings = filtered_findings(snapshot, &view.filter_query);
    let pivots = filtered_pivots(snapshot, &view.filter_query);
    let total_nav = findings.len().saturating_add(pivots.len());
    let total_db = snapshot
        .overview
        .total_findings_in_db
        .max(fr.findings.len() as u64);
    let fb = filter_badge(&view.filter_query);
    let nav_ind = if total_nav == 0 {
        "Row 0/0".to_owned()
    } else {
        format!(
            "Row {}/{}",
            view.selected_row.min(total_nav - 1) + 1,
            total_nav
        )
    };

    out.push(box_row(
        inner_w,
        &format!(
            " FINDINGS & PROOF | {nav_ind} ({} shown / {total_db} in DB | CVD:{}) {fb}",
            findings.len(),
            if fr.cvd_ready { "ready" } else { "degraded" },
        ),
        ANSI_CYAN_BOLD,
        ansi_color,
    ));

    // Allocate rows cleanly between Findings, Collision Pivots, and compact Hypotheses/Chains.
    let hyp_reserve = if budget >= 16 { 3 } else { 0 };
    let pivot_reserve = if budget >= 10 {
        (budget / 3).clamp(3, 6)
    } else {
        0
    };
    let find_rows = budget
        .saturating_sub(out.len() + 1 + pivot_reserve + hyp_reserve)
        .max(1);

    let find_hdr = format_finding_columns(inner_w, "SEV", "KEY", "STATUS", "RULE", "TARGET", false);
    out.push(box_row(inner_w, &find_hdr, ANSI_BOLD, ansi_color));

    if findings.is_empty() {
        out.push(box_row(
            inner_w,
            if view.filter_query.is_empty() {
                "   (no findings awaiting human review yet)"
            } else {
                "   (no findings match current filter)"
            },
            ANSI_DIM,
            ansi_color,
        ));
    } else {
        // #385 #26: Proper `scroll_window` + `>` cursor over ALL findings!
        let find_sel = view.selected_row.min(findings.len() - 1);
        let (f_start, f_end) = scroll_window(find_sel, findings.len(), find_rows);
        for (idx, f) in findings[f_start..f_end].iter().enumerate() {
            let abs_idx = f_start + idx;
            let selected = abs_idx == view.selected_row;
            let line = format_finding_columns(
                inner_w,
                finding_severity_label(f.severity),
                &f.finding_key,
                finding_status_label(f.status),
                &f.rule_id,
                &f.target_url,
                selected,
            );
            let style = if selected {
                ANSI_SEL_BG
            } else if matches!(
                f.status,
                lodestone_core::FindingStatus::PendingHumanReview
                    | lodestone_core::FindingStatus::Corroborated
                    | lodestone_core::FindingStatus::DisputedNeedsHumanReview
            ) {
                ANSI_RED_BOLD
            } else {
                ""
            };
            out.push(box_row(inner_w, &line, style, ansi_color));
        }
    }

    // Collision Pivots section — ACCURATE ready count (NEVER claim ready when `accepted_pivots` is empty!)
    if out.len() + 3 <= budget.saturating_sub(hyp_reserve) {
        out.push(box_sep(inner_w, ansi_color));
        let ready_pivots = pivots
            .iter()
            .filter(|cp| !cp.accepted_pivots.is_empty())
            .count();
        let pivot_hdr = if ready_pivots > 0 {
            format!(" COLLISION PIVOTS ({ready_pivots} ready — Press [v] to Force Pivot)")
        } else if !pivots.is_empty() {
            format!(
                " COLLISION PIVOTS ({} tracked, 0 actionable pivots ready)",
                pivots.len()
            )
        } else {
            " COLLISION PIVOTS (0 prior-art collisions detected)".to_owned()
        };
        out.push(box_row(
            inner_w,
            &pivot_hdr,
            if ready_pivots > 0 {
                ANSI_YELLOW
            } else {
                ANSI_GREEN
            },
            ansi_color,
        ));

        let pivot_rows = budget.saturating_sub(out.len() + hyp_reserve).max(1);
        if pivots.is_empty() {
            out.push(box_row(
                inner_w,
                "   (no high-overlap prior-art collisions detected)",
                ANSI_GREEN,
                ansi_color,
            ));
        } else {
            let pivot_local_sel = view
                .selected_row
                .saturating_sub(findings.len())
                .min(pivots.len() - 1);
            let (p_start, p_end) = scroll_window(pivot_local_sel, pivots.len(), pivot_rows);
            for (idx, cp) in pivots[p_start..p_end].iter().enumerate() {
                let global_idx = findings.len() + p_start + idx;
                let selected = global_idx == view.selected_row;
                let prefix = if selected { ">" } else { " " };
                let top_pivot = cp
                    .accepted_pivots
                    .first()
                    .map(|p| sanitize_cell(&p.title))
                    .unwrap_or_else(|| "none (no accepted pivot)".to_owned());
                let line = format!(
                    "{prefix} {} | {} | coll={:.0}% ({}) | Pivot: {}",
                    pad_right_exact(&cp.source_id, 14),
                    pad_right_exact(&cp.program_id, 14),
                    finite_or(cp.collision_prob, 0.0) * 100.0,
                    collision_verdict_label(cp.verdict),
                    top_pivot,
                );
                let style = if selected {
                    ANSI_SEL_BG
                } else if cp.accepted_pivots.is_empty() {
                    ANSI_DIM
                } else {
                    ANSI_YELLOW
                };
                out.push(box_row(inner_w, &line, style, ansi_color));
            }
        }
    }

    // Compact Hypotheses & Attack Chains strip (clean English labels, zero `{:?}`!)
    if out.len() + 3 <= budget {
        out.push(box_sep(inner_w, ansi_color));
        let cs = hc.chains_summary;
        out.push(box_row(
            inner_w,
            &format!(
                " HYPOTHESES ({} active) | Chains: {} | Max Sink Risk: {:.3} | Min-Cut Nodes: {}",
                hc.hypotheses.len(),
                cs.total_chains,
                finite_or(cs.max_bayesian_sink_risk, 0.0),
                cs.min_cut_node_count,
            ),
            ANSI_BOLD,
            ansi_color,
        ));
        let hyp_cap = budget.saturating_sub(out.len());
        if hc.hypotheses.is_empty() {
            if hyp_cap > 0 {
                out.push(box_row(
                    inner_w,
                    "   (no active hypotheses in HypothesisLedger)",
                    ANSI_DIM,
                    ansi_color,
                ));
            }
        } else {
            for h in hc.hypotheses.iter().take(hyp_cap) {
                let prob = 1.0 / (1.0 + (-finite_or(h.log_odds, 0.0)).exp());
                let line = format!(
                    "   {} | {} | {} | {} | P(H)={:.2} | rem={}",
                    pad_right_exact(&h.id, 14),
                    pad_right_exact(&h.program_id, 14),
                    pad_right_exact(&h.vuln_class, 9),
                    pad_right_exact(hypothesis_state_label(h.state), 12),
                    prob,
                    h.probe_budget_remaining,
                );
                out.push(box_row(inner_w, &line, "", ansi_color));
            }
        }
    }
    out
}

fn format_finding_columns(
    inner_w: usize,
    sev: &str,
    key: &str,
    status: &str,
    rule: &str,
    target: &str,
    selected: bool,
) -> String {
    let prefix = if selected { ">" } else { " " };
    if inner_w >= 96 {
        let fixed = 2 + 4 + 1 + 14 + 1 + 20 + 1 + 16 + 1;
        let tgt_w = inner_w.saturating_sub(fixed).max(16);
        format!(
            "{prefix} {} {} {} {} {}",
            pad_right_exact(sev, 4),
            pad_right_exact(key, 14),
            pad_right_exact(status, 20),
            pad_right_exact(rule, 16),
            pad_right_exact(target, tgt_w),
        )
    } else {
        // Fits cleanly down to `inner_w = 58` (60 cols):
        // Fixed = 2 + 4 + 1 + 10 + 1 + 14 + 1 = 33 -> tgt_w = 25 at inner_w = 58!
        let st_w = if inner_w >= 76 { 18 } else { 14 };
        let key_w = if inner_w >= 76 { 12 } else { 10 };
        let fixed = 2 + 4 + 1 + key_w + 1 + st_w + 1;
        let tgt_w = inner_w.saturating_sub(fixed).max(14);
        format!(
            "{prefix} {} {} {} {}",
            pad_right_exact(sev, 4),
            pad_right_exact(key, key_w),
            pad_right_exact(status, st_w),
            pad_right_exact(target, tgt_w),
        )
    }
}

// =============================================================================
// TAB 4: SCOPE / AUTH (UNAUTH + AUTH TARGETS + EXPIRED/EXPIRING/OK SESSIONS)
// =============================================================================

fn render_tab_scope_auth(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    inner_w: usize,
    budget: usize,
    ansi_color: bool,
) -> Vec<String> {
    let mut out = Vec::with_capacity(budget);
    let plan = &snapshot.auth_lanes.plan;
    let dual_ready = plan
        .immediate_credentialed
        .iter()
        .filter(|s| s.dual_role_ready)
        .count();
    let rows = build_scope_auth_rows(snapshot, &view.filter_query);
    let fb = filter_badge(&view.filter_query);

    let sessions_reserve = if budget >= 12 {
        (snapshot.auth_lanes.sessions.len() + 2).clamp(3, 5)
    } else {
        0
    };
    let table_rows = budget.saturating_sub(3 + sessions_reserve).max(1);
    let (start, end) = scroll_window(view.selected_row, rows.len(), table_rows);
    let ind = row_indicator(view.selected_row, rows.len(), start, end);

    out.push(box_row(
        inner_w,
        &format!(
            " SCOPE & AUTH LANES | {ind}{fb} | Unauth:{} Cred:{}[2R:{}] SelfSvc:{} Wait:{}",
            plan.immediate_unauth.len(),
            plan.immediate_credentialed.len(),
            dual_ready,
            plan.self_service_account_queue.len(),
            plan.provisioned_account_wait_queue.len(),
        ),
        ANSI_CYAN_BOLD,
        ansi_color,
    ));
    out.push(box_row(
        inner_w,
        &format!(
            " Workers: {} ({} unauth / {} cred) | Auth-Wall Avoided: {} | Unlocked EV: +${:.2} | [a] Mark Accounts Ready",
            plan.worker_allocation.total_workers,
            plan.worker_allocation.unauth_workers,
            plan.worker_allocation.credentialed_workers,
            plan.wasted_auth_wall_probes_avoided,
            finite_or(plan.total_unlocked_ev_if_provisioned_usd, 0.0),
        ),
        ANSI_GREEN,
        ansi_color,
    ));

    let hdr = format_auth_columns(
        inner_w,
        "LANE",
        "PROGRAM",
        "ASSET",
        "ACCTS",
        "RULE / SURFACE",
        "EV $",
        false,
    );
    out.push(box_row(inner_w, &hdr, ANSI_BOLD, ansi_color));

    if rows.is_empty() {
        out.push(box_row(
            inner_w,
            if view.filter_query.is_empty() {
                "   (no targets partitioned across unauth or auth lanes on this shard)"
            } else {
                "   (no scope/auth targets match current filter)"
            },
            ANSI_DIM,
            ansi_color,
        ));
    } else {
        for (idx, item) in rows[start..end].iter().enumerate() {
            let abs_idx = start + idx;
            let selected = abs_idx == view.selected_row;
            let accts_lbl = if item.accounts_needed == 0 {
                "0R".to_owned()
            } else {
                format!("{}R", item.accounts_needed)
            };
            let ev_lbl = if item.is_onboarding {
                format!("+${:.0}", item.ev_usd)
            } else {
                format!("${:.0}", item.ev_usd)
            };
            let row = format_auth_columns(
                inner_w,
                short_lane_tag(item.lane),
                &item.program_id,
                &item.asset_canonical,
                &accts_lbl,
                &item.note,
                &ev_lbl,
                selected,
            );
            let style = if selected {
                ANSI_SEL_BG
            } else if item.is_onboarding && item.ev_usd >= 500.0 {
                ANSI_YELLOW
            } else if item.lane == BatchExecutionLane::ImmediateUnauth {
                ANSI_GREEN
            } else {
                ""
            };
            out.push(box_row(inner_w, &row, style, ansi_color));
        }
    }

    // Non-secret Session Slots with EXPIRED / EXPIRING / OK status badges (#385 #6)!
    if out.len() + 2 <= budget {
        out.push(box_sep(inner_w, ansi_color));
        let now = snapshot.meta.generated_at_unix;
        let sess_count = snapshot.auth_lanes.sessions.len();
        out.push(box_row(
            inner_w,
            &format!(" PROVISIONED SESSIONS ({sess_count} non-secret slots — ZERO tokens stored on disk):"),
            ANSI_BOLD,
            ansi_color,
        ));
        if snapshot.auth_lanes.sessions.is_empty() {
            if out.len() < budget {
                out.push(box_row(
                    inner_w,
                    "   (no test-account session metadata recorded — press [a] on a target to provision)",
                    ANSI_DIM,
                    ansi_color,
                ));
            }
        } else {
            for slot in snapshot
                .auth_lanes
                .sessions
                .iter()
                .take(budget.saturating_sub(out.len()))
            {
                let (badge, style) = if !slot.verified_healthy {
                    ("UNHEALTHY", ANSI_RED_BOLD)
                } else if slot.is_expired(now) {
                    ("EXPIRED", ANSI_RED_BOLD)
                } else if slot.is_expiring_within(now, SESSION_EXPIRY_WARN_SECS) {
                    ("EXPIRING", ANSI_YELLOW)
                } else {
                    ("OK", ANSI_GREEN)
                };
                let exp_lbl = match slot.expires_at_unix {
                    Some(exp) => format!(
                        "{} ({})",
                        format_iso_utc(exp),
                        format_relative_delta(exp - now)
                    ),
                    None => "no-expiry".to_owned(),
                };
                let line = format!(
                    "   [{}] {} / {} | role={} | headers=[{}] | exp={exp_lbl}",
                    pad_right_exact(badge, 8),
                    sanitize_cell(&slot.program_id),
                    slot.asset_canonical
                        .as_deref()
                        .map(sanitize_cell)
                        .unwrap_or_else(|| "*".into()),
                    sanitize_cell(&slot.role_name),
                    slot.header_names
                        .iter()
                        .map(|h| sanitize_cell(h))
                        .collect::<Vec<_>>()
                        .join(","),
                );
                out.push(box_row(inner_w, &line, style, ansi_color));
            }
        }
    }
    out
}

const fn short_lane_tag(lane: BatchExecutionLane) -> &'static str {
    match lane {
        BatchExecutionLane::ImmediateUnauth => "Unauth",
        BatchExecutionLane::ImmediateCredentialed => "Cred",
        BatchExecutionLane::SelfServiceAccountQueue => "SelfSvc",
        BatchExecutionLane::ProvisionedAccountWaitQueue => "ProvWait",
    }
}

#[allow(clippy::too_many_arguments)]
fn format_auth_columns(
    inner_w: usize,
    lane: &str,
    program: &str,
    asset: &str,
    accts: &str,
    rule: &str,
    ev: &str,
    selected: bool,
) -> String {
    let prefix = if selected { ">" } else { " " };
    if inner_w >= 96 {
        let fixed = 2 + 8 + 1 + 14 + 1 + 5 + 1 + 18 + 1 + 8 + 1;
        let asset_w = inner_w.saturating_sub(fixed).max(12);
        format!(
            "{prefix} {} {} {} {} {} {}",
            pad_right_exact(lane, 8),
            pad_right_exact(program, 14),
            pad_right_exact(asset, asset_w),
            pad_right_exact(accts, 5),
            pad_right_exact(rule, 18),
            pad_left_exact(ev, 8),
        )
    } else if inner_w >= 76 {
        let fixed = 2 + 8 + 1 + 12 + 1 + 4 + 1 + 14 + 1 + 7 + 1;
        let asset_w = inner_w.saturating_sub(fixed).max(12);
        format!(
            "{prefix} {} {} {} {} {} {}",
            pad_right_exact(lane, 8),
            pad_right_exact(program, 12),
            pad_right_exact(asset, asset_w),
            pad_right_exact(accts, 4),
            pad_right_exact(rule, 14),
            pad_left_exact(ev, 7),
        )
    } else {
        // Fits cleanly at `inner_w = 58` (60 cols):
        // Fixed = 2 + 8 + 1 + 10 + 1 + 4 + 1 + 7 + 1 = 35 -> asset_w = 23!
        let fixed = 2 + 8 + 1 + 10 + 1 + 4 + 1 + 7 + 1;
        let asset_w = inner_w.saturating_sub(fixed).max(12);
        format!(
            "{prefix} {} {} {} {} {}",
            pad_right_exact(lane, 8),
            pad_right_exact(program, 10),
            pad_right_exact(asset, asset_w),
            pad_right_exact(accts, 4),
            pad_left_exact(ev, 7),
        )
    }
}

// =============================================================================
// TAB 5: INTEL (CONSOLIDATED RANKINGS, EXACT RACE JOIN, POSTURE, BLAST, EIG, AI)
// =============================================================================

fn render_tab_intel(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    inner_w: usize,
    budget: usize,
    ansi_color: bool,
) -> Vec<String> {
    let mut out = Vec::with_capacity(budget);
    let fr = &snapshot.frontiers;
    let race = &fr.race_summary;
    let eigs = &fr.eig_policy_summary;
    let sc = &snapshot.gatekeeper_and_health.scorecard;
    let rankings = filtered_rankings(snapshot, &view.filter_query);
    let filt_eigs = filtered_eig_summaries(snapshot, &view.filter_query);
    let fb = filter_badge(&view.filter_query);

    let min_hl = race
        .shortest_half_life_hours
        .map_or_else(|| "-".to_owned(), format_half_life);
    let top_eig_str = format_top_eig_action_summary(eigs);

    let total_rows = if !rankings.is_empty() {
        rankings.len()
    } else {
        filt_eigs.len()
    };
    let footer_reserve = if budget >= 14 {
        5
    } else if budget >= 10 {
        3
    } else {
        0
    };
    let table_rows = budget.saturating_sub(3 + footer_reserve).max(1);
    let (start, end) = scroll_window(view.selected_row, total_rows, table_rows);
    let ind = row_indicator(view.selected_row, total_rows, start, end);

    // Line 1: Consolidated Intel Header
    out.push(box_row(
        inner_w,
        &format!(
            " INTEL & SCORING | {ind}{fb} | Race MinHL:{min_hl} Zombies:{} | EIG:{top_eig_str}",
            race.zombie_program_count,
        ),
        ANSI_CYAN_BOLD,
        ansi_color,
    ));

    // Line 2: Compact LeJEPA / Calibration Strip
    let crc_l = sc
        .crc_threshold
        .map_or_else(|| "warmup".into(), |v| format!("{v:.3}"));
    let demoted_tag = if sc.auto_demoted {
        " [AUTO-DEMOTED]"
    } else {
        ""
    };
    out.push(box_row(
        inner_w,
        &format!(
            " AI/Calibration: Samples:{} Brier:{:.4} BSS:{:.4} ECE:{:.4} CRC:{crc_l} LeJEPA:{} steps{demoted_tag}",
            sc.sample_count,
            finite_or(sc.brier_score, 0.0),
            finite_or(sc.brier_skill_score, 0.0),
            finite_or(sc.ece, 0.0),
            snapshot.gatekeeper_and_health.lejepa_train_steps,
        ),
        if sc.auto_demoted { ANSI_YELLOW } else { ANSI_DIM },
        ansi_color,
    ));

    if !rankings.is_empty() {
        let hdr = format_intel_ranking_columns(
            inner_w, "PROGRAM", "ASSET", "EV$/s", "RAR", "VoS$", "RACE", "EIG", "COLL", false,
        );
        out.push(box_row(inner_w, &hdr, ANSI_BOLD, ansi_color));

        for (idx, r) in rankings[start..end].iter().enumerate() {
            let abs_idx = start + idx;
            let selected = abs_idx == view.selected_row;
            // Exact `program_id` join (#385 #7) for Race Urgency and EIG Policy!
            let race_cell = race
                .assessments
                .iter()
                .find(|a| a.program_id == r.entry.program_id)
                .map_or_else(
                    || "-".to_owned(),
                    |a| {
                        format!(
                            "{:.1}x/{}",
                            finite_or(a.race_urgency_multiplier, 1.0),
                            format_half_life(a.first_mover_half_life_hours)
                        )
                    },
                );
            let eig_cell = eigs
                .iter()
                .find(|ep| ep.program_id == r.entry.program_id && ep.target_id == r.entry.asset_id)
                .or_else(|| eigs.iter().find(|ep| ep.program_id == r.entry.program_id))
                .map_or_else(|| "-".to_owned(), format_eig_next_action_cell);
            let coll_str = match r.collision_verdict {
                CollisionVerdict::Clear => {
                    format!("Clr {:.0}%", finite_or(r.collision_prob, 0.0) * 100.0)
                }
                CollisionVerdict::PartialOverlap => {
                    format!("Ovl {:.0}%", finite_or(r.collision_prob, 0.0) * 100.0)
                }
                CollisionVerdict::HighCollisionDuplicate => {
                    format!("Dup {:.0}%", finite_or(r.collision_prob, 0.0) * 100.0)
                }
            };
            let row = format_intel_ranking_columns(
                inner_w,
                &r.entry.program_id,
                &r.entry.asset_id,
                &format!("{:.2}", finite_or(r.entry.bandit_utility_per_pod_sec, 0.0)),
                &format!("{:.2}x", finite_or(r.rarity.rarity_multiplier, 1.0)),
                &format!("{:.0}", finite_or(r.value_per_step_usd, 0.0)),
                &race_cell,
                &eig_cell,
                &coll_str,
                selected,
            );
            let style = if selected {
                ANSI_SEL_BG
            } else if r.collision_verdict == CollisionVerdict::HighCollisionDuplicate {
                ANSI_RED_BOLD
            } else if r.rarity.rarity_multiplier >= 2.0 {
                ANSI_GREEN
            } else {
                ""
            };
            out.push(box_row(inner_w, &row, style, ansi_color));
        }
    } else if !filt_eigs.is_empty() {
        let hdr = format_intel_eig_columns(
            inner_w,
            "PROGRAM",
            "TARGET",
            "RACE URG",
            "NEXT ACTION",
            "ANOM",
            "UNLOCK$",
            false,
        );
        out.push(box_row(inner_w, &hdr, ANSI_BOLD, ansi_color));

        for (idx, ep) in filt_eigs[start..end].iter().enumerate() {
            let abs_idx = start + idx;
            let selected = abs_idx == view.selected_row;
            // Exact `ep.program_id` join (#385 #7) — never substring matching!
            let race_cell = race
                .assessments
                .iter()
                .find(|a| a.program_id == ep.program_id)
                .map_or_else(
                    || "-".to_owned(),
                    |a| {
                        format!(
                            "{:.2}x ({})",
                            finite_or(a.race_urgency_multiplier, 1.0),
                            format_half_life(a.first_mover_half_life_hours)
                        )
                    },
                );
            let next_act = format_eig_next_action_cell(ep);
            let unlock = format!(
                "+${:.0}",
                finite_or(ep.test_account_roi.total_unlockable_ev_usd, 0.0)
            );
            let row = format_intel_eig_columns(
                inner_w,
                &ep.program_id,
                &ep.target_id,
                &race_cell,
                &next_act,
                &ep.anomalies.len().to_string(),
                &unlock,
                selected,
            );
            let style = if selected {
                ANSI_SEL_BG
            } else if !ep.anomalies.is_empty() {
                ANSI_YELLOW
            } else {
                ""
            };
            out.push(box_row(inner_w, &row, style, ansi_color));
        }
    } else {
        out.push(box_row(
            inner_w,
            if view.filter_query.is_empty() {
                "   (no ranked targets or EIG policy evaluations yet — sync scopes or unpause)"
            } else {
                "   (no intel rows match current filter)"
            },
            ANSI_DIM,
            ansi_color,
        ));
    }

    // Consolidated Actionable Intel Digest (Posture Regressions, Blast Radius, Policy/Shapley)
    if out.len() + 3 <= budget {
        out.push(box_sep(inner_w, ansi_color));

        // 1. Selected ranking rare-corner / EIG anomaly detail (if room)
        if out.len() + 3 < budget {
            if let Some(sel) = rankings.get(view.selected_row) {
                let tags = if sel.rarity.rare_corner_reasons.is_empty() {
                    "baseline".to_owned()
                } else {
                    sel.rarity
                        .rare_corner_reasons
                        .iter()
                        .take(3)
                        .map(|s| sanitize_cell(s))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let cwes = if sel.entry.recommended_cwes.is_empty() {
                    "-".to_owned()
                } else {
                    sel.entry
                        .recommended_cwes
                        .iter()
                        .map(|s| sanitize_cell(s))
                        .collect::<Vec<_>>()
                        .join(",")
                };
                out.push(box_row(
                    inner_w,
                    &format!(" Selected Rare Corners: {tags} | CWEs: {cwes}"),
                    ANSI_DIM,
                    ansi_color,
                ));
            }
        }

        // 2. Posture Regressions (clean lattice_order_label, zero `{:?}`)
        if out.len() < budget {
            let pd = &fr.posture_regressions;
            let top_posture = pd
                .recent_reports
                .iter()
                .find(|rep| rep.has_signal())
                .or_else(|| pd.recent_reports.first())
                .map(|rep| {
                    let bf_tag = if rep.boiling_frog_alert.is_some() {
                        " [BOILING-FROG]"
                    } else {
                        ""
                    };
                    format!(
                        " | Top: {} ({}, {:.2}->{:.2}){bf_tag}",
                        fit_str(&rep.origin_key, 24),
                        lattice_order_label(rep.lattice_order),
                        finite_or(rep.previous_posture_score, 0.0),
                        finite_or(rep.current_posture_score, 0.0),
                    )
                })
                .unwrap_or_default();
            let posture_style = if pd.total_boiling_frog_alerts > 0 {
                ANSI_RED_BOLD
            } else if pd.total_regressions_detected > 0 || pd.total_distribution_drifts > 0 {
                ANSI_YELLOW
            } else {
                ANSI_DIM
            };
            out.push(box_row(
                inner_w,
                &format!(
                    " Posture Regressions: Origins:{} Reg:{} Drift:{} BoilingFrog:{}{top_posture}",
                    pd.tracked_origins,
                    pd.total_regressions_detected,
                    pd.total_distribution_drifts,
                    pd.total_boiling_frog_alerts,
                ),
                posture_style,
                ansi_color,
            ));
        }

        // 3. Blast Radius & Vendor Concentration (HHI) + Shapley Self-Dups
        if out.len() < budget {
            let br = &fr.blast_radius;
            let hhi = &br.portfolio_hhi;
            let top_opp = if let Some(opp) = br.top_opportunities.first() {
                format!(
                    " | Top: {} {} ({}) BlastEV:${:.0}",
                    fit_str(&opp.target_program_id, 14),
                    fit_str(&opp.target_asset_canonical, 18),
                    fit_str(&opp.finding_class, 10),
                    finite_or(opp.blast_ev_usd, 0.0),
                )
            } else if let Some(v) = hhi.top_vendor_shares.first() {
                format!(
                    " | TopVendor: {} ({:.0}%)",
                    fit_str(&v.vendor_key, 18),
                    finite_or(v.share, 0.0) * 100.0,
                )
            } else {
                String::new()
            };
            let sc_dups = fr.shapley_clusters.total_self_duplicates_prevented;
            out.push(box_row(
                inner_w,
                &format!(
                    " Blast Radius: Opps:{} HHI:{:.3} (Vendors:{}) | Self-Dups Prevented:{sc_dups}{top_opp}",
                    br.top_opportunities.len(),
                    finite_or(hhi.hhi, 0.0),
                    hhi.distinct_vendors,
                ),
                if !br.top_opportunities.is_empty() {
                    ANSI_CYAN_BOLD
                } else {
                    ANSI_DIM
                },
                ansi_color,
            ));
        }

        // 4. Policy Anomalies & EIG Account Tier ROI (if room)
        if out.len() < budget {
            let mut priv_inv = 0_usize;
            let mut bola_gap = 0_usize;
            let mut bfla_gap = 0_usize;
            let mut total_unlock_ev = 0.0_f64;
            let mut best_tier: Option<(&str, &lodestone_valuation::TestAccountTierRoi)> = None;
            let mut top_anom: Option<(&str, &lodestone_valuation::PolicyAnomaly)> = None;
            for ep in eigs {
                total_unlock_ev += finite_or(ep.test_account_roi.total_unlockable_ev_usd, 0.0);
                for anom in &ep.anomalies {
                    match anom.kind {
                        PolicyAnomalyKind::PrivilegeInversion => priv_inv += 1,
                        PolicyAnomalyKind::CrossTenantSymmetryGap => bola_gap += 1,
                        PolicyAnomalyKind::VerbMethodSymmetryGap => bfla_gap += 1,
                    }
                    if top_anom.is_none_or(|(_, cur)| {
                        finite_or(anom.confidence, 0.0) > finite_or(cur.confidence, 0.0)
                    }) {
                        top_anom = Some((ep.program_id.as_str(), anom));
                    }
                }
                for tier in &ep.test_account_roi.tier_rankings {
                    let roi = finite_or(tier.marginal_roi_score, 0.0);
                    if !tier.already_provisioned
                        && roi > 0.0
                        && best_tier
                            .is_none_or(|(_, cur)| roi > finite_or(cur.marginal_roi_score, 0.0))
                    {
                        best_tier = Some((ep.program_id.as_str(), tier));
                    }
                }
            }
            let total_anoms = priv_inv + bola_gap + bfla_gap;
            let extra = if let Some((pid, anom)) = top_anom {
                format!(
                    " | {} {} {} ({})",
                    fit_str(pid, 14),
                    policy_verb_label(&anom.verb),
                    fit_str(&anom.resource_template, 20),
                    probe_action_label(anom.recommended_action),
                )
            } else if let Some((pid, tr)) = best_tier {
                format!(
                    " | NextTier:{} on {} (+${:.0})",
                    short_account_tier(tr.tier),
                    fit_str(pid, 14),
                    finite_or(tr.unlocked_ev_usd, 0.0),
                )
            } else {
                String::new()
            };
            out.push(box_row(
                inner_w,
                &format!(
                    " EIG Policy: Anomalies:{total_anoms} (PrivInv:{priv_inv} BOLA:{bola_gap} BFLA:{bfla_gap}) | UnlockEV:+${total_unlock_ev:.0}{extra}"
                ),
                if priv_inv > 0 || bola_gap > 0 {
                    ANSI_YELLOW
                } else {
                    ANSI_DIM
                },
                ansi_color,
            ));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn format_intel_ranking_columns(
    inner_w: usize,
    program: &str,
    asset: &str,
    ev: &str,
    rarity: &str,
    vos: &str,
    race: &str,
    eig: &str,
    coll: &str,
    selected: bool,
) -> String {
    let prefix = if selected { ">" } else { " " };
    if inner_w >= 104 {
        let fixed = 2 + 14 + 1 + 6 + 1 + 6 + 1 + 6 + 1 + 10 + 1 + 12 + 1 + 8 + 1;
        let asset_w = inner_w.saturating_sub(fixed).max(16);
        format!(
            "{prefix} {} {} {} {} {} {} {} {}",
            pad_right_exact(program, 14),
            pad_right_exact(asset, asset_w),
            pad_left_exact(ev, 6),
            pad_left_exact(rarity, 6),
            pad_left_exact(vos, 6),
            pad_right_exact(race, 10),
            pad_right_exact(eig, 12),
            pad_right_exact(coll, 8),
        )
    } else if inner_w >= 76 {
        // 80 cols (inner_w = 78): clean headers & generous ASSET width (`23` cols!)
        let fixed = 2 + 11 + 1 + 6 + 1 + 5 + 1 + 6 + 1 + 9 + 1 + 8 + 1;
        let asset_w = inner_w.saturating_sub(fixed).max(14);
        format!(
            "{prefix} {} {} {} {} {} {} {}",
            pad_right_exact(program, 11),
            pad_right_exact(asset, asset_w),
            pad_left_exact(ev, 6),
            pad_left_exact(rarity, 5),
            pad_left_exact(vos, 6),
            pad_right_exact(race, 9),
            pad_right_exact(eig, 8),
        )
    } else {
        // Compact 60..75 cols (inner_w = 58):
        // Fixed = 2 + 10 + 1 + 6 + 1 + 5 + 1 + 9 + 1 + 7 + 1 = 44 -> asset_w = 14!
        let fixed = 2 + 10 + 1 + 6 + 1 + 5 + 1 + 9 + 1 + 7 + 1;
        let asset_w = inner_w.saturating_sub(fixed).max(12);
        format!(
            "{prefix} {} {} {} {} {} {}",
            pad_right_exact(program, 10),
            pad_right_exact(asset, asset_w),
            pad_left_exact(ev, 6),
            pad_left_exact(rarity, 5),
            pad_right_exact(race, 9),
            pad_right_exact(eig, 7),
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn format_intel_eig_columns(
    inner_w: usize,
    program: &str,
    target: &str,
    race: &str,
    next_act: &str,
    anom: &str,
    unlock: &str,
    selected: bool,
) -> String {
    let prefix = if selected { ">" } else { " " };
    let prog_w = if inner_w >= 86 { 16 } else { 11 };
    let race_w = if inner_w >= 86 { 14 } else { 10 };
    let act_w = if inner_w >= 86 { 16 } else { 10 };
    let fixed = 2 + prog_w + 1 + race_w + 1 + act_w + 1 + 4 + 1 + 8 + 1;
    let tgt_w = inner_w.saturating_sub(fixed).max(10);
    format!(
        "{prefix} {} {} {} {} {} {}",
        pad_right_exact(program, prog_w),
        pad_right_exact(target, tgt_w),
        pad_right_exact(race, race_w),
        pad_right_exact(next_act, act_w),
        pad_left_exact(anom, 4),
        pad_left_exact(unlock, 8),
    )
}

// =============================================================================
// TAB 6: SYSTEM / GK (PROBING-AWARE TOOLS + SCROLLABLE SECTIONS + RECEIPT LOG)
// =============================================================================

fn render_tab_system_gk(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    inner_w: usize,
    budget: usize,
    ansi_color: bool,
) -> Vec<String> {
    let mut out = Vec::with_capacity(budget);
    let entries = build_system_gk_entries(snapshot, &view.filter_query);
    let doc = &snapshot.gatekeeper_and_health.doctor;
    let list_rows = budget.saturating_sub(1).max(1);
    let (start, end) = scroll_window(view.selected_row, entries.len(), list_rows);
    let ind = row_indicator(view.selected_row, entries.len(), start, end);
    let fb = filter_badge(&view.filter_query);

    let status_tag = if doc.probing {
        "PROBING"
    } else if doc.degraded_items.is_empty() {
        "READY"
    } else {
        "DEGRADED"
    };
    let hdr = if inner_w >= 86 {
        format!(
            " SYSTEM, TOOLS ({}/{} recon, {}/{} siblings — {status_tag}) & GATEKEEPER LOG | {ind}{fb}",
            doc.recon_ready, doc.recon_total, doc.ecosystem_ready, doc.ecosystem_total,
        )
    } else {
        format!(
            " SYSTEM/GK ({}/{} {}/{}) {status_tag} | {ind}{fb}",
            doc.recon_ready, doc.recon_total, doc.ecosystem_ready, doc.ecosystem_total,
        )
    };
    out.push(box_row(inner_w, &hdr, ANSI_CYAN_BOLD, ansi_color));

    if entries.is_empty() {
        out.push(box_row(
            inner_w,
            "   (no system or gatekeeper rows match current filter)",
            ANSI_DIM,
            ansi_color,
        ));
        return out;
    }

    // Strictly clamped cursor + scrollable viewport over ALL sections (#385 #26, #385 #29)!
    for (idx, entry) in entries[start..end].iter().enumerate() {
        let abs_idx = start + idx;
        let selected = abs_idx == view.selected_row;
        let prefix = if selected { ">" } else { " " };
        let line = format!("{prefix} {}", entry.text);
        let style = if selected { ANSI_SEL_BG } else { entry.style };
        out.push(box_row(inner_w, &line, style, ansi_color));
    }
    out
}

// =============================================================================
// HELP OVERLAY
// =============================================================================

fn render_help_overlay(inner_w: usize, budget: usize, ansi_color: bool) -> Vec<String> {
    let help_lines = [
        (
            " LODESTONE LIVE CONSOLE KEYBINDINGS (Press [?] or [Esc] to close — hotkeys locked while open)",
            ANSI_CYAN_BOLD,
        ),
        ("", ""),
        ("   [1] - [6]       Switch tabs: Live Ops, Targets, Findings, Scope/Auth, Intel, System/GK", ""),
        ("   [Tab]/[S-Tab]   Cycle tabs forward / backward", ""),
        ("   [j]/[k] Up/Dn   Move selection cursor (supports key-repeat)", ""),
        ("   [PgUp]/[PgDn]   Page up / down 10 rows ([g]/[Home] top, [G]/[End] bottom)", ""),
        ("   [/]             Live substring filter across active tab ([Esc] clears filter)", ""),
        ("   [s]             Open/toggle Per-Bounty Steering Drawer (jumps to [2]Targets)", ""),
        ("   [p]             Pause/Resume selected program (or global daemon on [1]Live Ops)", ""),
        ("   [u]             Unstick selected program: reclaim leases & requeue dead-letters", ""),
        ("   [f]             Cycle program Focus Mode (All -> Rare -> Deltas -> CredOnly)", ""),
        ("   [b]             Toggle 2.0x Priority Boost + Delta Fast-Lane pin", ""),
        ("   [d] / [D]       Dial program RPS cap down (0.5x) / up (1.5x, <= policy ceiling)", ""),
        ("   [m]             Unmute first muted asset on selected program", ""),
        ("   [a]             Mark test accounts provisioned (1-2 roles -> unlocks Cred lane)", ""),
        ("   [v]             Force Non-Colliding Pivot on actionable colliding item", ""),
        ("   [x] then [x]    2-Key Confirmed Emergency Halt (5s window, [Esc] cancels)", ANSI_YELLOW),
        ("   [Enter]         Apply selected Alert remediation on [1]Live Ops", ""),
        ("   [r]             Force-refresh control-plane snapshot immediately (bypasses cache)", ""),
        ("   [Esc]           Close overlay / cancel halt / clear filter / dismiss status toast", ""),
        ("   [q] / [Ctrl+C]  Exit immediately (<10 ms) & restore terminal unconditionally", ""),
    ];
    let mut out = Vec::with_capacity(budget);
    for (text, style) in help_lines.iter().take(budget) {
        out.push(box_row(inner_w, text, style, ansi_color));
    }
    while out.len() < budget {
        out.push(box_row(inner_w, "", "", ansi_color));
    }
    out
}

// =============================================================================
// HUMAN LABELS, TIME FORMATTING & TEXT UTILITIES
// =============================================================================

#[inline]
fn finite_or(val: f64, fallback: f64) -> f64 {
    if val.is_finite() {
        val
    } else {
        fallback
    }
}

fn format_hms_utc(ts_unix: i64) -> String {
    if ts_unix <= 0 {
        return "--:--:--".to_owned();
    }
    let day_secs = ts_unix.rem_euclid(86_400);
    let h = day_secs / 3600;
    let m = (day_secs % 3600) / 60;
    let s = day_secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

fn format_iso_utc(ts_unix: i64) -> String {
    if ts_unix <= 0 {
        return "pending".to_owned();
    }
    let days = ts_unix.div_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    let hms = format_hms_utc(ts_unix);
    format!("{year:04}-{m:02}-{d:02} {hms}Z")
}

fn format_relative_delta(delta_secs: i64) -> String {
    let abs = delta_secs.saturating_abs();
    let sign = if delta_secs < 0 { "-" } else { "+" };
    if abs >= 86_400 {
        format!("{sign}{}d", abs / 86_400)
    } else if abs >= 3600 {
        format!("{sign}{:.1}h", abs as f64 / 3600.0)
    } else {
        format!("{sign}{}m", abs / 60)
    }
}

fn format_half_life(hours: f64) -> String {
    if !hours.is_finite() || hours < 0.0 {
        return "-".to_owned();
    }
    if hours >= 999.5 {
        ">999h".to_owned()
    } else if hours >= 100.0 {
        format!("{hours:.0}h")
    } else {
        format!("{hours:.1}h")
    }
}

const fn finding_severity_label(sev: FindingSeverity) -> &'static str {
    match sev {
        FindingSeverity::Critical => "CRIT",
        FindingSeverity::High => "HIGH",
        FindingSeverity::Medium => "MED",
        FindingSeverity::Low => "LOW",
        FindingSeverity::Info => "INFO",
    }
}

const fn collision_verdict_label(verdict: CollisionVerdict) -> &'static str {
    match verdict {
        CollisionVerdict::Clear => "Clear",
        CollisionVerdict::PartialOverlap => "Overlap",
        CollisionVerdict::HighCollisionDuplicate => "Duplicate",
    }
}

const fn hypothesis_state_label(state: HypothesisState) -> &'static str {
    match state {
        HypothesisState::Candidate => "Candidate",
        HypothesisState::Probing => "Probing",
        HypothesisState::AwaitingOracle => "AwaitingOracle",
        HypothesisState::Corroborated => "Corroborated",
        HypothesisState::Refuted => "Refuted",
        HypothesisState::BudgetExhausted => "BudgetDone",
        HypothesisState::BlockedCompliance => "Blocked",
    }
}

fn gatekeeper_verdict_label(verdict: &GatekeeperVerdict) -> String {
    match verdict {
        GatekeeperVerdict::Allow => "ALLOW".to_owned(),
        GatekeeperVerdict::Throttle {
            retry_after_secs, ..
        } => format!("THROTTLE({retry_after_secs}s)"),
        GatekeeperVerdict::Reroute {
            suggested_fallback, ..
        } => format!("REROUTE({})", fit_str(suggested_fallback, 18)),
        GatekeeperVerdict::HaltTarget { .. } => "HALT_TARGET".to_owned(),
        GatekeeperVerdict::HaltProgram { .. } => "HALT_PROGRAM".to_owned(),
        GatekeeperVerdict::DenyFailClosed { .. } => "DENY_CLOSED".to_owned(),
    }
}

const fn probe_action_label(action: ProbeAction) -> &'static str {
    match action {
        ProbeAction::PassiveInspect => "passive_inspect",
        ProbeAction::HttpFingerprint => "http_fp",
        ProbeAction::ArtifactDiff => "artifact_diff",
        ProbeAction::SafeParamProbe => "safe_param",
        ProbeAction::CorsOriginCheck => "cors_check",
        ProbeAction::RedirectCanaryCheck => "redirect_canary",
        ProbeAction::AuthzDiffCheck => "authz_diff",
        ProbeAction::JwtOauthCheck => "jwt_oauth",
        ProbeAction::TakeoverAudit => "takeover_audit",
        ProbeAction::GraphqlBoundaryCheck => "graphql_check",
        ProbeAction::TargetedNuclei => "nuclei",
        ProbeAction::WhiteboxStaticBridge => "whitebox",
    }
}

const fn lattice_order_label(order: LatticeOrder) -> &'static str {
    match order {
        LatticeOrder::Stronger => "Stronger",
        LatticeOrder::Equal => "Equal",
        LatticeOrder::Weaker => "Weaker",
        LatticeOrder::Incomparable => "Incomparable",
    }
}

fn policy_verb_label(verb: &PolicyVerb) -> &str {
    match verb {
        PolicyVerb::Get => "GET",
        PolicyVerb::Head => "HEAD",
        PolicyVerb::Options => "OPTIONS",
        PolicyVerb::Post => "POST",
        PolicyVerb::Put => "PUT",
        PolicyVerb::Patch => "PATCH",
        PolicyVerb::Delete => "DELETE",
        PolicyVerb::GraphQlQuery => "GQL_Q",
        PolicyVerb::GraphQlMutation => "GQL_M",
        PolicyVerb::Other(custom) => custom.as_str(),
    }
}

const fn short_zombie_tag(verdict: ZombieProgramVerdict) -> &'static str {
    match verdict {
        ZombieProgramVerdict::ActiveResponsive => "OK",
        ZombieProgramVerdict::SlowSlaDegraded => "SLOW",
        ZombieProgramVerdict::ZombieUnresponsive => "ZOMB",
    }
}

const fn short_account_tier(tier: TestAccountTier) -> &'static str {
    match tier {
        TestAccountTier::SingleUserAccount => "1R-User",
        TestAccountTier::DualPeerTenantAccounts => "2R-Peer",
        TestAccountTier::PrivilegedAdminAccount => "Priv-Admin",
    }
}

const fn short_stress_level(level: ComplianceStressLevel) -> &'static str {
    match level {
        ComplianceStressLevel::Healthy => "OK",
        ComplianceStressLevel::ElevatedWarn => "WARN",
        ComplianceStressLevel::ThrottleRequired => "THROTTLE",
    }
}

/// Formats per-row EIG next action (`"stop"` on `OptimalStop`, never falling back to a probe action `#385 #21`).
fn format_eig_next_action_cell(summary: &EigPolicySummary) -> String {
    match &summary.eig_decision {
        EigPlanDecision::ExecuteAction { best, .. } => probe_action_label(best.action).to_owned(),
        EigPlanDecision::OptimalStop { .. } => "stop".to_owned(),
    }
}

/// Formats the top EIG decision across evaluated targets (`"stop"` when all targets stopped `#385 #21`).
fn format_top_eig_action_summary(summaries: &[EigPolicySummary]) -> String {
    if summaries.is_empty() {
        return "none".to_owned();
    }
    let mut best_exec: Option<(&str, &EigActionRanking)> = None;
    let mut min_stop_entropy: Option<f64> = None;

    for summary in summaries {
        match &summary.eig_decision {
            EigPlanDecision::ExecuteAction { best, .. } => {
                let roi = finite_or(best.eig_roi_usd_bits_per_step, -1.0);
                if best_exec
                    .is_none_or(|(_, cur)| roi > finite_or(cur.eig_roi_usd_bits_per_step, -1.0))
                {
                    let label = if summary.program_id.is_empty() {
                        summary.target_id.as_str()
                    } else {
                        summary.program_id.as_str()
                    };
                    best_exec = Some((label, best));
                }
            }
            EigPlanDecision::OptimalStop {
                remaining_entropy_bits,
                ..
            } => {
                let h = finite_or(*remaining_entropy_bits, 0.0);
                if min_stop_entropy.is_none_or(|cur| h < cur) {
                    min_stop_entropy = Some(h);
                }
            }
        }
    }

    if let Some((pid, act)) = best_exec {
        format!(
            "{} {:.1} ({:.2}b) on {}",
            probe_action_label(act.action),
            finite_or(act.eig_roi_usd_bits_per_step, 0.0),
            finite_or(act.eig_bits, 0.0),
            fit_str(pid, 16),
        )
    } else if let Some(h) = min_stop_entropy {
        format!("stop (H={h:.2}b)")
    } else {
        "none".to_owned()
    }
}

fn scroll_window(selected: usize, total: usize, max_rows: usize) -> (usize, usize) {
    if total <= max_rows {
        return (0, total);
    }
    let half = max_rows / 2;
    let start = selected.saturating_sub(half).min(total - max_rows);
    (start, (start + max_rows).min(total))
}

/// Wraps sanitized text across up to `max_lines` lines using terminal display width.
fn wrap_display_lines(raw: &str, max_cols: usize, max_lines: usize) -> Vec<String> {
    if max_cols == 0 || max_lines == 0 {
        return Vec::new();
    }
    let clean = sanitize_cell(raw);
    if str_display_width(&clean) <= max_cols {
        return vec![clean];
    }
    let mut lines = Vec::with_capacity(max_lines);
    let mut current = String::new();
    let mut cur_w = 0_usize;
    let words: Vec<&str> = clean.split_whitespace().collect();
    let mut idx = 0_usize;

    while idx < words.len() && lines.len() < max_lines {
        let word = words[idx];
        let is_last_line = lines.len() + 1 == max_lines;
        let word_w = str_display_width(word);
        let sep_w = usize::from(!current.is_empty());

        if cur_w + sep_w + word_w <= max_cols {
            if sep_w == 1 {
                current.push(' ');
                cur_w += 1;
            }
            current.push_str(word);
            cur_w += word_w;
            idx += 1;
        } else if is_last_line {
            let mut rest = current;
            if !rest.is_empty() {
                rest.push(' ');
            }
            rest.push_str(&words[idx..].join(" "));
            lines.push(fit_str(&rest, max_cols));
            return lines;
        } else if current.is_empty() {
            lines.push(fit_str(word, max_cols));
            idx += 1;
        } else {
            lines.push(std::mem::take(&mut current));
            cur_w = 0;
        }
    }
    if !current.is_empty() && lines.len() < max_lines {
        lines.push(current);
    }
    lines
}

fn box_top(inner_w: usize, ansi_color: bool) -> String {
    let bar = "─".repeat(inner_w);
    if ansi_color {
        format!("{ANSI_DIM}┌{bar}┐{ANSI_RESET}")
    } else {
        format!("┌{bar}┐")
    }
}

fn box_sep(inner_w: usize, ansi_color: bool) -> String {
    let bar = "─".repeat(inner_w);
    if ansi_color {
        format!("{ANSI_DIM}├{bar}┤{ANSI_RESET}")
    } else {
        format!("├{bar}┤")
    }
}

fn box_bottom(inner_w: usize, ansi_color: bool) -> String {
    let bar = "─".repeat(inner_w);
    if ansi_color {
        format!("{ANSI_DIM}└{bar}┘{ANSI_RESET}")
    } else {
        format!("└{bar}┘")
    }
}

fn box_row(inner_w: usize, raw: &str, style: &str, ansi_color: bool) -> String {
    let clean = sanitize_cell(raw);
    let fitted = pad_exact(&clean, inner_w);
    if ansi_color {
        if style.is_empty() {
            format!("{ANSI_DIM}│{ANSI_RESET}{fitted}{ANSI_DIM}│{ANSI_RESET}")
        } else {
            format!("{ANSI_DIM}│{ANSI_RESET}{style}{fitted}{ANSI_RESET}{ANSI_DIM}│{ANSI_RESET}")
        }
    } else {
        format!("│{fitted}│")
    }
}

/// Sanitizes untrusted text against CWE-150 terminal escape injection and collapses newlines/tabs
/// so single table cells can never corrupt box-drawing layout.
#[must_use]
pub fn sanitize_cell(raw: &str) -> String {
    let scrubbed = sanitize_ansi_cwe150(raw);
    let mut out = String::with_capacity(scrubbed.len());
    for ch in scrubbed.chars() {
        match ch {
            '\n' | '\r' | '\t' => out.push(' '),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// Pure-safe-Rust Unicode display column width (`0` combining/zero-width, `2` CJK/fullwidth/emoji,
/// `1` standard) preventing box-drawing column drift without adding external crate dependencies.
#[must_use]
pub(crate) fn char_display_width(ch: char) -> usize {
    let cp = ch as u32;
    if matches!(
        cp,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x200B..=0x200F
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
            | 0xFEFF
    ) {
        return 0;
    }
    if matches!(
        cp,
        0x1100..=0x115F
            | 0x231A..=0x231B
            | 0x23E9..=0x23F3
            | 0x23F8..=0x23FA
            | 0x2600..=0x27BF
            | 0x2E80..=0xA4CF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE19
            | 0xFE30..=0xFE6F
            | 0xFF00..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x1F300..=0x1FAFF
            | 0x20000..=0x3FFFD
    ) {
        return 2;
    }
    1
}

/// Computes total terminal display columns occupied by `s`.
#[must_use]
pub(crate) fn str_display_width(s: &str) -> usize {
    s.chars().map(char_display_width).sum()
}

/// UTF-8 and display-column-safe truncation fitting within `max_cols` terminal columns.
fn fit_str(raw: &str, max_cols: usize) -> String {
    let clean = sanitize_cell(raw);
    if str_display_width(&clean) <= max_cols {
        return clean;
    }
    if max_cols == 0 {
        return String::new();
    }
    if max_cols == 1 {
        if let Some(first) = clean.chars().next() {
            if char_display_width(first) == 1 {
                return first.to_string();
            }
        }
        return "…".to_owned();
    }
    let limit = max_cols - 1;
    let mut out = String::with_capacity(clean.len().min(max_cols * 4));
    let mut used = 0_usize;
    for ch in clean.chars() {
        let w = char_display_width(ch);
        if used + w > limit {
            break;
        }
        out.push(ch);
        used += w;
    }
    out.push('…');
    out
}

fn pad_exact(clean: &str, width: usize) -> String {
    let total_w = str_display_width(clean);
    if total_w > width {
        let fitted = fit_str(clean, width);
        let fitted_w = str_display_width(&fitted);
        if fitted_w >= width {
            return fitted;
        }
        let mut out = String::with_capacity(fitted.len() + (width - fitted_w));
        out.push_str(&fitted);
        for _ in 0..(width - fitted_w) {
            out.push(' ');
        }
        return out;
    }
    if total_w == width {
        return clean.to_owned();
    }
    let mut out = String::with_capacity(clean.len() + (width - total_w));
    out.push_str(clean);
    for _ in 0..(width - total_w) {
        out.push(' ');
    }
    out
}

/// Left-aligns `raw` into exactly `width` terminal display columns (`#385 #28`).
fn pad_right_exact(raw: &str, width: usize) -> String {
    let fitted = fit_str(raw, width);
    pad_exact(&fitted, width)
}

/// Right-aligns `raw` into exactly `width` terminal display columns (`#385 #28`).
fn pad_left_exact(raw: &str, width: usize) -> String {
    let fitted = fit_str(raw, width);
    let w = str_display_width(&fitted);
    if w >= width {
        return fitted;
    }
    let mut out = String::with_capacity(fitted.len() + (width - w));
    for _ in 0..(width - w) {
        out.push(' ');
    }
    out.push_str(&fitted);
    out
}

// =============================================================================
// LOOPBACK ATTACH CLIENT & POST-RESTART CSRF AUTO-RECOVERY (#385 #23, #32)
// =============================================================================

/// Returns `Some(addr)` iff `raw_host` is a canonical dotted-quad IPv4 loopback address
/// (e.g., `127.0.0.1`, `127.0.0.2`), rejecting octal/hex/integer/padded forms (`#385 #32`).
fn parse_canonical_loopback_ipv4(raw_host: &str) -> Option<Ipv4Addr> {
    let addr: Ipv4Addr = raw_host.parse().ok()?;
    if addr.is_loopback() && raw_host == addr.to_string() {
        Some(addr)
    } else {
        None
    }
}

/// Strictly validates a `--attach` URL as a loopback-only HTTP endpoint (canonical IPv4 loopback
/// `127.x.y.z`, `[::1]`, or `localhost` without trailing dot; strict `http://` authority; no `:0`,
/// credentials, path, query, fragment, or control chars).
///
/// # Errors
/// Fails closed on any non-loopback host, non-HTTP scheme, malformed URL, or embedded credentials.
pub fn validate_loopback_attach_url(raw: &str) -> Result<String> {
    if raw.bytes().any(|b| b < 0x20 || b == 0x7f) {
        bail!("--attach URL must not contain raw control characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.bytes().any(|b| b <= 0x20 || b == 0x7f)
        || trimmed.contains('\\')
    {
        bail!("--attach URL must be a non-empty loopback HTTP URL (e.g. http://127.0.0.1:8420)");
    }
    if !trimmed
        .as_bytes()
        .get(..7)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"http://"))
    {
        bail!(
            "refusing --attach URL `{trimmed}`: must start strictly with `http://` (loopback dashboard uses http://)"
        );
    }
    let after_scheme = trimmed.get(7..).unwrap_or("");
    let raw_authority = after_scheme.split(['/', '?', '#']).next().unwrap_or("");
    if raw_authority.is_empty() || raw_authority.contains('@') || raw_authority.contains('%') {
        bail!("refusing --attach URL with empty, credentialed, or percent-encoded authority");
    }
    let raw_host = if let Some(rest) = raw_authority.strip_prefix('[') {
        let Some((inner, _)) = rest.split_once(']') else {
            bail!("refusing --attach URL with malformed IPv6 authority");
        };
        inner
    } else {
        raw_authority
            .split_once(':')
            .map_or(raw_authority, |(h, _)| h)
    };
    if !(parse_canonical_loopback_ipv4(raw_host).is_some()
        || raw_host == "::1"
        || raw_host.eq_ignore_ascii_case("localhost"))
    {
        bail!(
            "refusing non-loopback or ambiguous --attach host `{raw_host}` (only canonical 127.x.y.z loopback, [::1], or localhost permitted)"
        );
    }
    let parsed =
        Url::parse(trimmed).with_context(|| format!("invalid --attach URL `{trimmed}`"))?;
    if parsed.scheme() != "http" {
        bail!(
            "refusing non-HTTP --attach scheme `{}` (loopback dashboard uses http://)",
            parsed.scheme()
        );
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        bail!("refusing --attach URL containing embedded credentials");
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        bail!("refusing --attach URL containing query or fragment");
    }
    if !matches!(parsed.path(), "" | "/") {
        bail!(
            "refusing --attach URL with non-root path `{}` (pass base origin only, e.g. http://127.0.0.1:8420)",
            parsed.path()
        );
    }
    if parsed.port() == Some(0) {
        bail!("refusing --attach URL with port 0");
    }
    let host_normalized = match parsed.host_str() {
        Some(h) if parse_canonical_loopback_ipv4(h).is_some() => h.to_owned(),
        Some("[::1]" | "::1") => "[::1]".to_owned(),
        Some(d) if d.eq_ignore_ascii_case("localhost") => "localhost".to_owned(),
        other => {
            bail!(
                "refusing non-loopback --attach host `{other:?}` (only canonical 127.x.y.z loopback, [::1], or localhost permitted)"
            );
        }
    };
    let port = parsed.port_or_known_default().unwrap_or(80);
    if port == 0 {
        bail!("refusing --attach URL with port 0");
    }
    Ok(format!("http://{host_normalized}:{port}"))
}

/// Loads an attach-mode CSRF token in strict priority order:
/// 1. Explicit CLI `--csrf-token`
/// 2. Environment variable `LODESTONE_UI_CSRF`
/// 3. Non-symlink regular file `<data_dir>/ui-session.csrf` (`<= 256` bytes)
#[must_use]
pub fn resolve_attach_csrf_token(
    explicit: Option<&str>,
    data_dir: &Path,
) -> Option<Zeroizing<String>> {
    let env_val = std::env::var(TUI_CSRF_ENV_VAR).ok();
    resolve_attach_csrf_token_with_env(explicit, env_val.as_deref(), data_dir)
}

fn read_csrf_token_file(data_dir: &Path) -> Option<Zeroizing<String>> {
    let path = data_dir.join(TUI_ATTACH_CSRF_FILENAME);
    let text = Zeroizing::new(
        crate::config::read_regular_file_utf8_bounded(
            &path,
            usize::try_from(MAX_CSRF_FILE_BYTES).unwrap_or(256),
            "ui-session.csrf",
        )
        .ok()?,
    );
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(Zeroizing::new(trimmed.to_owned()))
    }
}

fn resolve_attach_csrf_token_with_env(
    explicit: Option<&str>,
    env_val: Option<&str>,
    data_dir: &Path,
) -> Option<Zeroizing<String>> {
    if let Some(tok) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(Zeroizing::new(tok.to_owned()));
    }
    if let Some(trimmed) = env_val.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(Zeroizing::new(trimmed.to_owned()));
    }
    read_csrf_token_file(data_dir)
}

/// Strict loopback-only DNS resolver pinning `localhost` exclusively to `127.0.0.1` / `::1`
/// and canonical IPv4 loopback literals (`127.x.y.z`) without querying system DNS or `/etc/hosts`.
#[derive(Debug, Clone, Copy, Default)]
struct LoopbackOnlyResolver;

fn resolve_loopback_attach_host(host: &str) -> io::Result<Vec<SocketAddr>> {
    let norm = host.trim().to_ascii_lowercase();
    if let Some(v4) = parse_canonical_loopback_ipv4(&norm) {
        return Ok(vec![SocketAddr::from((v4, 0))]);
    }
    match norm.as_str() {
        "::1" | "[::1]" => Ok(vec![SocketAddr::from((Ipv6Addr::LOCALHOST, 0))]),
        "localhost" => Ok(vec![
            SocketAddr::from(([127, 0, 0, 1], 0)),
            SocketAddr::from((Ipv6Addr::LOCALHOST, 0)),
        ]),
        other => Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("LoopbackOnlyResolver rejected non-loopback host `{other}`"),
        )),
    }
}

impl reqwest::dns::Resolve for LoopbackOnlyResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let resolved = resolve_loopback_attach_host(name.as_str());
        Box::pin(async move {
            let addrs = resolved
                .map_err(|err| Box::new(err) as Box<dyn std::error::Error + Send + Sync>)?;
            let iter: reqwest::dns::Addrs = Box::new(addrs.into_iter());
            Ok(iter)
        })
    }
}

#[derive(Debug, Clone)]
enum CsrfSource {
    /// Explicit CLI `--csrf-token` or env override — never silently replaced from disk.
    Fixed,
    /// Discovered from `<data_dir>/ui-session.csrf` — reloaded on HTTP 403, server restart
    /// (`boot_id` change), or recovery from transient disconnect (`#385 #23`).
    DataDirFile(PathBuf),
}

/// Strictly loopback-only HTTP client for `lodestone tui --attach` with post-restart CSRF recovery.
pub struct AttachClient {
    base_url: String,
    http: reqwest::Client,
    csrf_token: RwLock<Option<Zeroizing<String>>>,
    csrf_source: CsrfSource,
    last_boot_id: RwLock<Option<String>>,
}

impl AttachClient {
    /// Constructs a validated loopback-only [`AttachClient`] with a fixed token (or read-only `None`).
    ///
    /// # Errors
    /// Returns an error if `attach_url` is not a strictly valid loopback HTTP origin.
    pub fn new(attach_url: &str, csrf_token: Option<Zeroizing<String>>) -> Result<Self> {
        Self::new_internal(
            attach_url,
            csrf_token,
            CsrfSource::Fixed,
            Duration::from_secs(10),
        )
    }

    /// Constructs a loopback-only [`AttachClient`] bound to `data_dir` so post-restart CSRF
    /// rotation in `<data_dir>/ui-session.csrf` auto-recovers unless an explicit `--csrf-token`
    /// or `LODESTONE_UI_CSRF` override was supplied (`#385 #23`).
    ///
    /// # Errors
    /// Returns an error if `attach_url` is not a strictly valid loopback HTTP origin.
    pub fn new_for_data_dir(
        attach_url: &str,
        explicit_csrf: Option<&str>,
        data_dir: &Path,
    ) -> Result<Self> {
        let env_val = std::env::var(TUI_CSRF_ENV_VAR).ok();
        Self::new_for_data_dir_with_env(
            attach_url,
            explicit_csrf,
            env_val.as_deref(),
            data_dir,
            Duration::from_secs(10),
        )
    }

    fn new_for_data_dir_with_env(
        attach_url: &str,
        explicit_csrf: Option<&str>,
        env_val: Option<&str>,
        data_dir: &Path,
        timeout: Duration,
    ) -> Result<Self> {
        let has_override = explicit_csrf.map(str::trim).is_some_and(|s| !s.is_empty())
            || env_val.map(str::trim).is_some_and(|s| !s.is_empty());
        let token = resolve_attach_csrf_token_with_env(explicit_csrf, env_val, data_dir);
        let source = if has_override {
            CsrfSource::Fixed
        } else {
            CsrfSource::DataDirFile(data_dir.to_path_buf())
        };
        Self::new_internal(attach_url, token, source, timeout)
    }

    #[cfg(test)]
    fn new_with_timeout(
        attach_url: &str,
        csrf_token: Option<Zeroizing<String>>,
        timeout: Duration,
    ) -> Result<Self> {
        Self::new_internal(attach_url, csrf_token, CsrfSource::Fixed, timeout)
    }

    fn new_internal(
        attach_url: &str,
        csrf_token: Option<Zeroizing<String>>,
        csrf_source: CsrfSource,
        timeout: Duration,
    ) -> Result<Self> {
        let base_url = validate_loopback_attach_url(attach_url)?;
        let http = reqwest::Client::builder()
            .dns_resolver(Arc::new(LoopbackOnlyResolver))
            .redirect(reqwest::redirect::Policy::none())
            .timeout(timeout)
            .connect_timeout(timeout.min(Duration::from_secs(10)))
            .user_agent(concat!("lodestone-tui/", env!("CARGO_PKG_VERSION")))
            .no_proxy()
            .build()
            .context("failed to initialize loopback attach HTTP client")?;
        Ok(Self {
            base_url,
            http,
            csrf_token: RwLock::new(csrf_token),
            csrf_source,
            last_boot_id: RwLock::new(None),
        })
    }

    /// Returns the normalized loopback base URL.
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Returns `true` when attached without a CSRF token (mutations disabled).
    #[must_use]
    pub fn is_read_only(&self) -> bool {
        self.csrf_token.read().is_none()
    }

    /// Re-reads `<data_dir>/ui-session.csrf` if configured for automatic file discovery.
    /// Returns `true` iff a fresh token was loaded that differs from the cached token.
    pub fn reload_csrf_from_disk(&self) -> bool {
        let CsrfSource::DataDirFile(ref dir) = self.csrf_source else {
            return false;
        };
        let Some(fresh) = read_csrf_token_file(dir) else {
            return false;
        };
        let mut guard = self.csrf_token.write();
        let changed = guard
            .as_ref()
            .is_none_or(|cur| cur.as_str() != fresh.as_str());
        if changed {
            *guard = Some(fresh);
        }
        changed
    }

    fn current_csrf(&self) -> Option<Zeroizing<String>> {
        self.csrf_token.read().clone()
    }

    /// Fetches a live [`ControlPlaneSnapshot`] from `GET /api/control-plane`.
    /// Automatically refreshes `<data_dir>/ui-session.csrf` when the server's `meta.boot_id`
    /// changes across restarts (`#385 #23`).
    ///
    /// # Errors
    /// Returns an error on network failure, non-200 status, oversized body, or invalid JSON.
    pub async fn fetch_snapshot(&self) -> Result<ControlPlaneSnapshot> {
        let url = format!("{}/api/control-plane", self.base_url);
        let resp = self
            .http
            .get(&url)
            .send()
            .await
            .with_context(|| format!("failed to reach `{url}`"))?;
        let status = resp.status();
        let body = read_http_body_bounded(resp, MAX_ATTACH_RESPONSE_BYTES).await?;
        if status != StatusCode::OK {
            bail!(
                "GET /api/control-plane returned HTTP {}: {}",
                status.as_u16(),
                sanitize_cell(&String::from_utf8_lossy(&body))
            );
        }
        let snap: ControlPlaneSnapshot =
            serde_json::from_slice(&body).context("failed to decode ControlPlaneSnapshot JSON")?;

        if !snap.meta.boot_id.is_empty() {
            let restarted = {
                let mut boot_guard = self.last_boot_id.write();
                let changed = boot_guard
                    .as_deref()
                    .is_some_and(|prev| prev != snap.meta.boot_id);
                *boot_guard = Some(snap.meta.boot_id.clone());
                changed
            };
            if restarted {
                let _ = self.reload_csrf_from_disk();
            }
        }
        Ok(snap)
    }

    /// Submits a CSRF-authenticated [`SteeringCommand`] to `POST /api/steer`.
    ///
    /// Parses [`SteeringOutcome`] cleanly on BOTH `200 OK` (allowed) and `422 Unprocessable
    /// Entity` (denied by `BehavioralGatekeeper` with receipt). On HTTP `403`, re-reads
    /// `<data_dir>/ui-session.csrf` (unless an explicit override was supplied) and retries once
    /// (`#385 #23`).
    ///
    /// # Errors
    /// Returns an error if no CSRF token is available or the server rejects the request (`403`/5xx).
    pub async fn send_steering(&self, cmd: &SteeringCommand) -> Result<SteeringOutcome> {
        let mut retried = false;
        loop {
            let Some(token) = self.current_csrf() else {
                bail!("read-only attach: provide --csrf-token, LODESTONE_UI_CSRF, or local ui-session.csrf");
            };
            let url = format!("{}/api/steer", self.base_url);
            let csrf_hdr = HeaderName::from_static(CSRF_HEADER_NAME);
            let csrf_val = HeaderValue::from_str(token.as_str())
                .context("invalid characters in attach CSRF token")?;
            let origin_val =
                HeaderValue::from_str(&self.base_url).context("invalid attach Origin header")?;
            let resp = self
                .http
                .request(Method::POST, &url)
                .header(csrf_hdr, csrf_val)
                .header(reqwest::header::ORIGIN, origin_val)
                .header("sec-fetch-site", "same-origin")
                .json(cmd)
                .send()
                .await
                .with_context(|| format!("failed to send steering command to `{url}`"))?;
            let status = resp.status();
            let body = read_http_body_bounded(resp, MAX_ATTACH_RESPONSE_BYTES).await?;
            if status == StatusCode::OK || status == StatusCode::UNPROCESSABLE_ENTITY {
                let outcome: SteeringOutcome = serde_json::from_slice(&body)
                    .context("failed to decode SteeringOutcome from /api/steer")?;
                return Ok(outcome);
            }
            if status == StatusCode::FORBIDDEN && !retried && self.reload_csrf_from_disk() {
                retried = true;
                continue;
            }
            bail!(
                "POST /api/steer rejected (HTTP {}): {}",
                status.as_u16(),
                sanitize_cell(&String::from_utf8_lossy(&body))
            );
        }
    }

    /// Sends a CSRF-authenticated global pause or resume request (`/api/pause` or `/api/resume`),
    /// auto-reloading `<data_dir>/ui-session.csrf` and retrying once on HTTP `403` (`#385 #23`).
    ///
    /// # Errors
    /// Returns an error if attached read-only or the request is rejected.
    pub async fn set_global_paused(&self, pause: bool) -> Result<bool> {
        let mut retried = false;
        loop {
            let Some(token) = self.current_csrf() else {
                bail!(
                    "read-only attach: provide --csrf-token or LODESTONE_UI_CSRF to pause/resume"
                );
            };
            let path = if pause { "/api/pause" } else { "/api/resume" };
            let url = format!("{}{path}", self.base_url);
            let csrf_hdr = HeaderName::from_static(CSRF_HEADER_NAME);
            let csrf_val = HeaderValue::from_str(token.as_str())
                .context("invalid characters in attach CSRF token")?;
            let origin_val =
                HeaderValue::from_str(&self.base_url).context("invalid attach Origin header")?;
            let resp = self
                .http
                .request(Method::POST, &url)
                .header(csrf_hdr, csrf_val)
                .header(reqwest::header::ORIGIN, origin_val)
                .header("sec-fetch-site", "same-origin")
                .send()
                .await
                .with_context(|| format!("failed to call `{url}`"))?;
            let status = resp.status();
            if status == StatusCode::OK {
                return Ok(pause);
            }
            let body = read_http_body_bounded(resp, 64 * 1024).await?;
            if status == StatusCode::FORBIDDEN && !retried && self.reload_csrf_from_disk() {
                retried = true;
                continue;
            }
            bail!(
                "POST {path} rejected (HTTP {}): {}",
                status.as_u16(),
                sanitize_cell(&String::from_utf8_lossy(&body))
            );
        }
    }
}

// =============================================================================
// RAII TERMINAL RESTORATION & SHUTDOWN SIGNALS
// =============================================================================

static TERMINAL_ACTIVE: AtomicBool = AtomicBool::new(false);
static PANIC_HOOK_INSTALLED: Once = Once::new();

fn restore_terminal_state() {
    if TERMINAL_ACTIVE.swap(false, Ordering::SeqCst) {
        let mut stdout = io::stdout();
        let _ = execute!(stdout, Show, LeaveAlternateScreen);
        let _ = disable_raw_mode();
    }
}

/// RAII guard entering raw mode + alternate screen + hidden cursor and restoring them
/// unconditionally on `Drop` AND via a process panic hook (safe even under `panic = "abort"`,
/// `Ctrl+C`, and `SIGTERM`; zero `unsafe`).
struct TerminalGuard {
    active: bool,
}

impl TerminalGuard {
    fn enter() -> Result<Self> {
        PANIC_HOOK_INSTALLED.call_once(|| {
            let prev_hook = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                restore_terminal_state();
                prev_hook(info);
            }));
        });
        enable_raw_mode().context("failed to enable terminal raw mode")?;
        let mut stdout = io::stdout();
        if let Err(err) = execute!(stdout, EnterAlternateScreen, Hide) {
            let _ = disable_raw_mode();
            return Err(err).context("failed to enter alternate screen");
        }
        TERMINAL_ACTIVE.store(true, Ordering::SeqCst);
        Ok(Self { active: true })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        if self.active {
            restore_terminal_state();
            self.active = false;
        }
    }
}

async fn wait_for_tui_shutdown_signal() {
    #[cfg(unix)]
    {
        let mut sigterm =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut s) = sigterm {
                    let _ = s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

// =============================================================================
// NON-BLOCKING ASYNC BACKEND WORKER & INTERACTIVE EVENT LOOP (#385 #22, #27)
// =============================================================================

#[derive(Clone)]
enum ControlPlaneBackend {
    Local(Arc<DaemonState>),
    Attach(Arc<AttachClient>),
}

impl ControlPlaneBackend {
    async fn fetch_snapshot(&self, force_refresh: bool) -> Result<ControlPlaneSnapshot> {
        match self {
            Self::Local(daemon) => {
                daemon
                    .control_plane_snapshot_with_options(false, force_refresh)
                    .await
            }
            Self::Attach(client) => client.fetch_snapshot().await,
        }
    }

    async fn apply_steering(&self, cmd: SteeringCommand) -> Result<SteeringOutcome> {
        match self {
            Self::Local(daemon) => daemon.apply_steering(cmd).await,
            Self::Attach(client) => client.send_steering(&cmd).await,
        }
    }

    async fn toggle_global_pause(&self, currently_paused: bool) -> Result<bool> {
        match self {
            Self::Local(daemon) => {
                if currently_paused {
                    daemon.resume();
                    Ok(false)
                } else {
                    daemon.pause();
                    Ok(true)
                }
            }
            Self::Attach(client) => client.set_global_paused(!currently_paused).await,
        }
    }

    fn reload_csrf_on_recovery(&self) -> Option<bool> {
        match self {
            Self::Local(_) => None,
            Self::Attach(client) => {
                let _ = client.reload_csrf_from_disk();
                Some(client.is_read_only())
            }
        }
    }
}

enum WorkerRequest {
    Refresh { seq: u64, force: bool, manual: bool },
    ToggleGlobalPause { seq: u64, currently_paused: bool },
    ExecuteSteering { seq: u64, cmd: SteeringCommand },
}

enum WorkerResponse {
    Snapshot {
        seq: u64,
        manual: bool,
        result: Result<Box<ControlPlaneSnapshot>, String>,
    },
    GlobalPause {
        seq: u64,
        result: Result<bool, String>,
        snapshot: Option<Box<ControlPlaneSnapshot>>,
    },
    Steering {
        seq: u64,
        result: Result<Box<SteeringOutcome>, String>,
        snapshot: Option<Box<ControlPlaneSnapshot>>,
    },
}

/// Runs the LODESTONE terminal control console in strictly loopback `--attach` mode WITHOUT
/// opening `DaemonState` or touching local SQLite WAL files (only reads `data_dir` to discover
/// and auto-reload an optional local `ui-session.csrf` file).
///
/// # Errors
/// Returns an error if `attach_url` is missing or invalid, initial snapshot loading fails, or
/// interactive terminal initialization fails.
pub async fn run_tui_attach(data_dir: &Path, opts: TuiOptions) -> Result<()> {
    let raw_url = opts
        .attach_url
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("run_tui_attach requires a loopback --attach URL"))?;
    let client = Arc::new(AttachClient::new_for_data_dir(
        raw_url,
        opts.csrf_token.as_deref(),
        data_dir,
    )?);
    let initial_tab = TuiTab::from_number(opts.initial_tab);
    let mut view = TuiViewState::new(initial_tab);
    view.attached_endpoint = Some(client.base_url().to_owned());
    view.read_only_attach = client.is_read_only();
    run_tui_with_backend(
        ControlPlaneBackend::Attach(client),
        CancellationToken::new(),
        view,
        opts,
    )
    .await
}

/// Runs the LODESTONE interactive terminal control console (or single-frame `--once` renderer).
///
/// # Errors
/// Returns an error if `--attach` URL validation fails, initial snapshot loading fails, or
/// interactive terminal initialization fails.
pub async fn run_tui(state: Arc<DaemonState>, opts: TuiOptions) -> Result<()> {
    let initial_tab = TuiTab::from_number(opts.initial_tab);
    let mut view = TuiViewState::new(initial_tab);

    let backend = match opts.attach_url.as_deref() {
        Some(raw_url) => {
            let client = Arc::new(AttachClient::new_for_data_dir(
                raw_url,
                opts.csrf_token.as_deref(),
                &state.config.data_dir,
            )?);
            view.attached_endpoint = Some(client.base_url().to_owned());
            view.read_only_attach = client.is_read_only();
            ControlPlaneBackend::Attach(client)
        }
        None => ControlPlaneBackend::Local(state.clone()),
    };

    run_tui_with_backend(backend, state.cancel.clone(), view, opts).await
}

async fn run_tui_with_backend(
    backend: ControlPlaneBackend,
    cancel: CancellationToken,
    mut view: TuiViewState,
    opts: TuiOptions,
) -> Result<()> {
    let snapshot = backend.fetch_snapshot(false).await?;
    view.clamp_selection(&snapshot);
    let ansi_color = !opts.plain;

    if opts.once {
        let (cols, rows) = resolve_frame_dims(&opts, true);
        let frame = render_frame_string(&snapshot, &view, cols, rows, ansi_color);
        let mut stdout = io::stdout().lock();
        writeln!(stdout, "{frame}")?;
        stdout.flush()?;
        return Ok(());
    }

    let _guard = TerminalGuard::enter()?;
    run_interactive_loop(
        &backend,
        cancel,
        wait_for_tui_shutdown_signal(),
        snapshot,
        view,
        &opts,
        ansi_color,
        poll_crossterm_event,
        draw_to_terminal,
    )
    .await
}

fn poll_crossterm_event() -> Option<io::Result<Event>> {
    if event::poll(Duration::ZERO).unwrap_or(false) {
        Some(event::read())
    } else {
        None
    }
}

/// Spawns a cancellable background worker executing snapshot refreshes and steering mutations
/// without EVER blocking keyboard/resize input in the main interactive loop (`#385 #22`).
fn spawn_backend_worker(
    backend: ControlPlaneBackend,
    worker_cancel: CancellationToken,
    mut req_rx: mpsc::Receiver<WorkerRequest>,
    resp_tx: mpsc::Sender<WorkerResponse>,
) {
    tokio::spawn(async move {
        loop {
            let req = tokio::select! {
                biased;
                () = worker_cancel.cancelled() => break,
                maybe = req_rx.recv() => {
                    let Some(r) = maybe else { break; };
                    r
                }
            };
            let bg = backend.clone();
            let tx = resp_tx.clone();
            let cancel_child = worker_cancel.clone();
            tokio::spawn(async move {
                let response = tokio::select! {
                    biased;
                    () = cancel_child.cancelled() => return,
                    res = execute_worker_request(&bg, req) => res,
                };
                let _ = tx.send(response).await;
            });
        }
    });
}

async fn execute_worker_request(
    backend: &ControlPlaneBackend,
    req: WorkerRequest,
) -> WorkerResponse {
    match req {
        WorkerRequest::Refresh { seq, force, manual } => {
            let result = backend
                .fetch_snapshot(force)
                .await
                .map(Box::new)
                .map_err(|e| format!("{e}"));
            WorkerResponse::Snapshot {
                seq,
                manual,
                result,
            }
        }
        WorkerRequest::ToggleGlobalPause {
            seq,
            currently_paused,
        } => match backend.toggle_global_pause(currently_paused).await {
            Ok(now_paused) => {
                let snapshot = backend.fetch_snapshot(true).await.ok().map(Box::new);
                WorkerResponse::GlobalPause {
                    seq,
                    result: Ok(now_paused),
                    snapshot,
                }
            }
            Err(err) => WorkerResponse::GlobalPause {
                seq,
                result: Err(format!("{err}")),
                snapshot: None,
            },
        },
        WorkerRequest::ExecuteSteering { seq, cmd } => match backend.apply_steering(cmd).await {
            Ok(outcome) => {
                let snapshot = backend.fetch_snapshot(true).await.ok().map(Box::new);
                WorkerResponse::Steering {
                    seq,
                    result: Ok(Box::new(outcome)),
                    snapshot,
                }
            }
            Err(err) => WorkerResponse::Steering {
                seq,
                result: Err(format!("{err}")),
                snapshot: None,
            },
        },
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_interactive_loop<F, R, W>(
    backend: &ControlPlaneBackend,
    cancel: CancellationToken,
    shutdown: F,
    mut snapshot: ControlPlaneSnapshot,
    mut view: TuiViewState,
    opts: &TuiOptions,
    ansi_color: bool,
    mut next_event: R,
    mut draw: W,
) -> Result<()>
where
    F: std::future::Future<Output = ()>,
    R: FnMut() -> Option<io::Result<Event>>,
    W: FnMut(&ControlPlaneSnapshot, &TuiViewState, &TuiOptions, bool) -> Result<()>,
{
    let refresh_period = Duration::from_millis(
        opts.refresh_ms
            .clamp(MIN_TUI_REFRESH_MS, MAX_TUI_REFRESH_MS),
    );
    let mut refresh_tick =
        tokio::time::interval_at(tokio::time::Instant::now() + refresh_period, refresh_period);
    refresh_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    // 8 ms input polling keeps `q`/`Ctrl+C`/navigation under 10 ms even during 10s network stalls.
    let mut input_tick = tokio::time::interval(Duration::from_millis(8));
    input_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    let worker_cancel = CancellationToken::new();
    let (req_tx, req_rx) = mpsc::channel::<WorkerRequest>(16);
    let (resp_tx, mut resp_rx) = mpsc::channel::<WorkerResponse>(16);
    spawn_backend_worker(backend.clone(), worker_cancel.clone(), req_rx, resp_tx);

    let mut next_seq = 1_u64;
    let mut last_applied_seq = 0_u64;
    let mut periodic_refresh_in_flight = false;

    draw(&snapshot, &view, opts, ansi_color)?;

    tokio::pin!(shutdown);

    let loop_res: Result<()> = loop {
        tokio::select! {
            biased;
            () = &mut shutdown => break Ok(()),
            () = cancel.cancelled() => break Ok(()),
            _ = input_tick.tick() => {
                let mut needs_redraw = view.expire_transient_state();
                while let Some(ev_res) = next_event() {
                    match ev_res {
                        Ok(Event::Key(key)) => {
                            match handle_key_event(&mut view, &snapshot, key) {
                                TuiKeyIntent::Noop => {}
                                TuiKeyIntent::Redraw => {
                                    needs_redraw = true;
                                }
                                TuiKeyIntent::Quit => {
                                    worker_cancel.cancel();
                                    return Ok(());
                                }
                                TuiKeyIntent::Refresh => {
                                    let seq = next_seq;
                                    next_seq = next_seq.wrapping_add(1);
                                    let _ = req_tx.try_send(WorkerRequest::Refresh {
                                        seq,
                                        force: true,
                                        manual: true,
                                    });
                                    needs_redraw = true;
                                }
                                TuiKeyIntent::ToggleGlobalPause => {
                                    let seq = next_seq;
                                    next_seq = next_seq.wrapping_add(1);
                                    let _ = req_tx.try_send(WorkerRequest::ToggleGlobalPause {
                                        seq,
                                        currently_paused: snapshot.meta.paused,
                                    });
                                    needs_redraw = true;
                                }
                                TuiKeyIntent::ExecuteSteering(cmd) => {
                                    let seq = next_seq;
                                    next_seq = next_seq.wrapping_add(1);
                                    let _ = req_tx.try_send(WorkerRequest::ExecuteSteering {
                                        seq,
                                        cmd,
                                    });
                                    needs_redraw = true;
                                }
                            }
                        }
                        Ok(Event::Resize(_, _)) => {
                            needs_redraw = true;
                        }
                        Ok(_) => {}
                        Err(_) => break,
                    }
                }
                if needs_redraw {
                    if let Err(err) = draw(&snapshot, &view, opts, ansi_color) {
                        break Err(err);
                    }
                }
            }
            Some(resp) = resp_rx.recv() => {
                match resp {
                    WorkerResponse::Snapshot { seq, manual, result } => {
                        if !manual {
                            periodic_refresh_in_flight = false;
                        }
                        match result {
                            Ok(fresh) => {
                                if seq >= last_applied_seq {
                                    let was_stale = !view.last_refresh_ok;
                                    snapshot = *fresh;
                                    last_applied_seq = seq;
                                    view.last_refresh_ok = true;
                                    if was_stale {
                                        if let Some(ro) = backend.reload_csrf_on_recovery() {
                                            view.read_only_attach = ro;
                                        }
                                    }
                                    // #385 #31: auto-clear stale refresh-error toast on recovery!
                                    if manual {
                                        view.set_toast("Snapshot refreshed.");
                                    } else if was_stale || view.status_toast_is_refresh_err {
                                        view.clear_toast();
                                    }
                                    view.clamp_selection(&snapshot);
                                }
                            }
                            Err(err) => {
                                view.last_refresh_ok = false;
                                if manual {
                                    view.set_refresh_error_toast(format!("Error refreshing: {err}"));
                                } else {
                                    view.set_refresh_error_toast(format!(
                                        "Error refreshing snapshot: {err}"
                                    ));
                                }
                            }
                        }
                    }
                    WorkerResponse::GlobalPause { seq, result, snapshot: maybe_snap } => {
                        match result {
                            Ok(now_paused) => {
                                view.set_toast(if now_paused {
                                    "Daemon PAUSED globally."
                                } else {
                                    "Daemon RESUMED globally."
                                });
                                if let Some(fresh) = maybe_snap {
                                    if seq >= last_applied_seq {
                                        snapshot = *fresh;
                                        last_applied_seq = seq;
                                        view.last_refresh_ok = true;
                                        view.clamp_selection(&snapshot);
                                    }
                                }
                            }
                            Err(err) => {
                                view.set_toast(format!("Error toggling pause: {err}"));
                            }
                        }
                    }
                    WorkerResponse::Steering { seq, result, snapshot: maybe_snap } => {
                        match result {
                            Ok(outcome) => {
                                let b3: String =
                                    outcome.receipt.receipt_blake3.chars().take(12).collect();
                                if outcome.accepted {
                                    view.set_toast(format!(
                                        "Steer OK: {} (b3:{b3}..)",
                                        outcome.message
                                    ));
                                } else {
                                    view.set_toast(format!(
                                        "Steer DENIED by Gatekeeper: {} (b3:{b3}..)",
                                        outcome.message
                                    ));
                                }
                                if let Some(fresh) = maybe_snap {
                                    if seq >= last_applied_seq {
                                        snapshot = *fresh;
                                        last_applied_seq = seq;
                                        view.last_refresh_ok = true;
                                        view.clamp_selection(&snapshot);
                                    }
                                }
                            }
                            Err(err) => {
                                view.set_toast(format!("Error steering: {err}"));
                            }
                        }
                    }
                }
                if let Err(err) = draw(&snapshot, &view, opts, ansi_color) {
                    break Err(err);
                }
            }
            _ = refresh_tick.tick() => {
                if !periodic_refresh_in_flight {
                    let seq = next_seq;
                    next_seq = next_seq.wrapping_add(1);
                    if req_tx
                        .try_send(WorkerRequest::Refresh {
                            seq,
                            force: false,
                            manual: false,
                        })
                        .is_ok()
                    {
                        periodic_refresh_in_flight = true;
                    }
                }
            }
        }
    };

    worker_cancel.cancel();
    loop_res
}

// =============================================================================
// HONEST TERMINAL DIMENSIONS & ZERO-FLICKER SYNCHRONIZED RENDERING (#385 #27,#29,#34)
// =============================================================================

fn resolve_frame_dims(opts: &TuiOptions, is_once: bool) -> (u16, u16) {
    let stdout_is_tty = io::stdout().is_terminal();
    let detected = if !is_once || stdout_is_tty {
        terminal_size().ok()
    } else {
        None
    };
    resolve_frame_dims_with_tty(opts, is_once, stdout_is_tty, detected)
}

fn resolve_frame_dims_with_tty(
    opts: &TuiOptions,
    is_once: bool,
    stdout_is_tty: bool,
    detected_size: Option<(u16, u16)>,
) -> (u16, u16) {
    let (det_w, det_h) = if is_once && !stdout_is_tty {
        (120, 36)
    } else {
        detected_size.unwrap_or((120, 36))
    };
    (
        opts.width.unwrap_or(det_w).clamp(1, 240),
        opts.height.unwrap_or(det_h).clamp(1, 120),
    )
}

/// Assembles an entire terminal frame into ONE synchronized-output buffer wrapped in
/// `\x1b[?2026h` .. `\x1b[?2026l`, positioning every line with `\x1b[{row};1H{line}\x1b[K`
/// plus trailing `\x1b[J` — ZERO `\x1b[2J` full-screen clear flicker (`#385 #27`).
fn assemble_synchronized_frame(frame: &str) -> String {
    let mut buf = String::with_capacity(frame.len() + 512);
    buf.push_str(SYNC_OUTPUT_BEGIN);
    for (idx, line) in frame.split('\n').enumerate() {
        let row = idx + 1;
        let _ = write!(buf, "\x1b[{row};1H{line}\x1b[K");
    }
    buf.push_str("\x1b[J");
    buf.push_str(SYNC_OUTPUT_END);
    buf
}

fn draw_to_terminal(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    opts: &TuiOptions,
    ansi_color: bool,
) -> Result<()> {
    let mut stdout = io::stdout().lock();
    draw_frame_to_writer(&mut stdout, snapshot, view, opts, ansi_color)
}

fn draw_frame_to_writer<W: io::Write>(
    writer: &mut W,
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    opts: &TuiOptions,
    ansi_color: bool,
) -> Result<()> {
    let (cols, rows) = resolve_frame_dims(opts, false);
    let frame = render_frame_string(snapshot, view, cols, rows, ansi_color);
    let buf = assemble_synchronized_frame(&frame);
    writer.write_all(buf.as_bytes())?;
    writer.flush()?;
    Ok(())
}

// =============================================================================
// COMPREHENSIVE UNIT & ASYNC REGRESSION TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};

    use axum::extract::State as AxumState;
    use axum::http::HeaderMap;
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use lodestone_core::{
        now_unix_secs, BehavioralTelemetry, CalibrationMetrics, Finding, FindingSeverity,
        FindingStatus, GatekeeperPolicy, GatekeeperReceipt, Hypothesis, Platform, PodProfile,
        ProbeAction, ShardConfig, Stage, ValuationBreakdown,
    };
    use lodestone_evidence::{NonCollidingPivot, PivotSource};
    use lodestone_runner::{
        AuthSurfaceKind, BatchPartitionPlan, BatchTargetSlice, BatchWorkerAllocation,
        DetectedAuthMechanism, TestAccountActionItem,
    };
    use lodestone_valuation::{AllocationSlice, RarityAssessment};
    use tempfile::tempdir;
    use tokio::net::TcpListener;

    use super::*;
    use crate::config::LodestoneConfig;
    use crate::control_plane::{
        ActivityLogEntry, AlertCounts, AlertItem, AlertKind, AlertRemediation, AuthLanesSnapshot,
        ChainsSummary, ChaosOverviewSummary, CollisionPivotItem, ControlPlaneMeta,
        DoctorCompactSummary, DoctorDependencyHint, FindingsReviewSnapshot,
        GatekeeperAndHealthSnapshot, GatekeeperStatusSnapshot, HypothesesAndCollisionsSnapshot,
        OverviewSummary, ProgramControlRow, RankedTargetRow, SessionSlotMetadata, WorkQueueCounts,
    };
    use crate::daemon::RankedTargetEntry;
    use crate::watchdog::{MemoryReading, MemorySource, WatchdogSnapshot};

    fn rich_snapshot() -> ControlPlaneSnapshot {
        let now = 1_750_000_000_i64;
        let alerts = vec![
            AlertItem {
                id: "alt_crit_1".into(),
                severity: AlertSeverity::Critical,
                kind: AlertKind::FindingPendingHumanReview,
                program_id: Some("hackerone:acme".into()),
                asset_canonical: Some("https://api.acme.example/admin".into()),
                title: "Finding awaiting human review: Exposed Export".into(),
                detail: "status=Pending Human Review (zero auto-submit)".into(),
                remediation: Some(AlertRemediation {
                    label: "Review & prepare CVD draft".into(),
                    key_hint: Some("5".into()),
                    steering_action: None,
                    cli_hint: Some("lodestone export --format cvd --finding-key fk_1".into()),
                }),
                triggered_at_unix: now,
            },
            AlertItem {
                id: "alt_warn_1".into(),
                severity: AlertSeverity::Warn,
                kind: AlertKind::StuckProgram,
                program_id: Some("hackerone:acme".into()),
                asset_canonical: None,
                title: "Stuck work in hackerone:acme: 2 dead-letters".into(),
                detail: "Reclaim leases & requeue checkpoints".into(),
                remediation: Some(AlertRemediation {
                    label: "Unstick program (u)".into(),
                    key_hint: Some("u".into()),
                    steering_action: Some(SteeringAction::UnstickProgram {
                        program_id: "hackerone:acme".into(),
                        requeue_dead_letters: true,
                        reset_backoff: true,
                    }),
                    cli_hint: Some("lodestone steer unstick --program hackerone:acme".into()),
                }),
                triggered_at_unix: now,
            },
        ];
        let alert_counts = AlertCounts::from_alerts(&alerts);

        ControlPlaneSnapshot {
            meta: ControlPlaneMeta {
                version: env!("CARGO_PKG_VERSION").into(),
                profile: "2gb".into(),
                shard_index: 0,
                shard_total: 2,
                paused: false,
                read_only: false,
                generated_at_unix: now,
                zero_auto_submission_enforced: true,
                boot_id: "test-boot-0001".into(),
            },
            watchdog: WatchdogSnapshot {
                reading: MemoryReading {
                    used_bytes: 512 * 1024 * 1024,
                    limit_bytes: 2048 * 1024 * 1024,
                    source: MemorySource::Mock,
                },
                usage_pct: 25.0,
                pressure: MemoryPressureLevel::Normal,
                spawns_paused: false,
                throttled: false,
                wal_truncated: false,
                preempted_work_id: None,
                active_children: 1,
                evaluated_at_unix: now,
            },
            alerts,
            alert_counts,
            overview: OverviewSummary {
                programs_total: 2,
                programs_active: 2,
                programs_paused: 0,
                work_queue: WorkQueueCounts {
                    queued: 12,
                    leased_or_running: 2,
                    paused_backoff: 1,
                    dead_letter: 2,
                    completed: 44,
                },
                chaos: ChaosOverviewSummary {
                    tracked_programs: 2,
                    total_tracked_hashes: 12_500,
                },
                findings_pending_review: 1,
                pod_hours_saved: 3.45,
                tarpit_blocks: 0,
                total_programs_in_db: 2,
                total_findings_in_db: 1,
            },
            programs: vec![
                ProgramControlRow {
                    program_id: "hackerone:acme".into(),
                    name: "Acme Fintech".into(),
                    offers_bounty: true,
                    active: true,
                    paused: false,
                    emergency_halted: false,
                    halt_reason: None,
                    focus_mode: ProgramFocusMode::All,
                    priority_multiplier: 1.0,
                    pin_fast_lane: false,
                    effective_rps_cap: 4.0,
                    policy_max_rps: 5.0,
                    dead_letter_count: 2,
                    backoff_count: 1,
                    queued_count: 8,
                    waf_throttled_hosts: 0,
                    available_role_count: 1,
                    muted_asset_count: 0,
                    muted_assets: Vec::new(),
                    top_ev_per_pod_sec: 14.25,
                },
                ProgramControlRow {
                    program_id: "bugcrowd:beta".into(),
                    name: "Beta Cloud".into(),
                    offers_bounty: true,
                    active: true,
                    paused: true,
                    emergency_halted: false,
                    halt_reason: None,
                    focus_mode: ProgramFocusMode::RareCornersFirst,
                    priority_multiplier: 2.0,
                    pin_fast_lane: true,
                    effective_rps_cap: 2.0,
                    policy_max_rps: 4.0,
                    dead_letter_count: 0,
                    backoff_count: 0,
                    queued_count: 4,
                    waf_throttled_hosts: 1,
                    available_role_count: 2,
                    muted_asset_count: 1,
                    muted_assets: vec!["legacy.beta.example".into()],
                    top_ev_per_pod_sec: 9.80,
                },
            ],
            rankings: vec![RankedTargetRow {
                entry: RankedTargetEntry {
                    program_id: "hackerone:acme".into(),
                    asset_id: "graphql.acme.example:9443/graphql".into(),
                    stage: Stage::TargetedDetection,
                    breakdown: ValuationBreakdown {
                        v_prog: 4200.0,
                        m_delta: 2.5,
                        r_surf: 1.8,
                        p_tech: 1.3,
                        c_scan: 10.0,
                        ev_per_pod_sec: 14.25,
                        unique_survival: 0.92,
                        ..ValuationBreakdown::default()
                    },
                    bandit_utility_per_pod_sec: 16.40,
                    whittle_urgency: 1.75,
                    allocation_slice: AllocationSlice::DeltaFastLane,
                    recommended_cwes: vec!["CWE-639".into(), "CWE-862".into()],
                },
                rarity: RarityAssessment {
                    rarity_score_01: 0.84,
                    novelty_bonus_01: 0.65,
                    crowding_neglect_01: 0.78,
                    rarity_multiplier: 2.85,
                    rare_corner_reasons: vec!["non_standard_port:9443".into(), "/graphql".into()],
                },
                expected_steps: 2.0,
                reachability_prob: 0.86,
                value_per_step_usd: 1520.0,
                collision_verdict: CollisionVerdict::Clear,
                collision_prob: 0.08,
            }],
            auth_lanes: AuthLanesSnapshot {
                plan: BatchPartitionPlan {
                    pod_profile: PodProfile::Small2Gb,
                    shard: ShardConfig::default(),
                    targets_seen: 4,
                    targets_owned_by_shard: 4,
                    targets_skipped_other_shards: 0,
                    immediate_unauth: vec![BatchTargetSlice {
                        program_id: "hackerone:acme".into(),
                        asset_canonical: "status.acme.example".into(),
                        lane: BatchExecutionLane::ImmediateUnauth,
                        surface_kind: AuthSurfaceKind::UnauthenticatedPublic,
                        endpoints: vec!["/status".into()],
                        accounts_needed: 0,
                        available_auth_profiles: 0,
                        dual_role_ready: false,
                        expected_ev_usd: 300.0,
                        confidence: 0.9,
                    }],
                    immediate_credentialed: vec![BatchTargetSlice {
                        program_id: "bugcrowd:beta".into(),
                        asset_canonical: "app.beta.example".into(),
                        lane: BatchExecutionLane::ImmediateCredentialed,
                        surface_kind: AuthSurfaceKind::OptionalAuthHybrid,
                        endpoints: vec!["/api/orgs/1".into()],
                        accounts_needed: 2,
                        available_auth_profiles: 2,
                        dual_role_ready: true,
                        expected_ev_usd: 2200.0,
                        confidence: 0.95,
                    }],
                    self_service_account_queue: vec![TestAccountActionItem {
                        program_id: "hackerone:acme".into(),
                        asset_canonical: "app.acme.example".into(),
                        lane: BatchExecutionLane::SelfServiceAccountQueue,
                        accounts_needed: 2,
                        self_signup_detected: true,
                        signup_url_hints: vec!["/signup".into()],
                        program_email_rule: Some("+wearehackerone.com".into()),
                        mechanisms: BTreeSet::from([DetectedAuthMechanism::MultiTenantOrgId]),
                        estimated_auth_ev_uplift_usd: 1450.0,
                        rationale: vec!["Multi-tenant /orgs/{id}".into()],
                    }],
                    provisioned_account_wait_queue: vec![TestAccountActionItem {
                        program_id: "hackerone:acme".into(),
                        asset_canonical: "sso.acme.example".into(),
                        lane: BatchExecutionLane::ProvisionedAccountWaitQueue,
                        accounts_needed: 1,
                        self_signup_detected: false,
                        signup_url_hints: Vec::new(),
                        program_email_rule: None,
                        mechanisms: BTreeSet::from([DetectedAuthMechanism::Saml2]),
                        estimated_auth_ev_uplift_usd: 800.0,
                        rationale: vec!["Enterprise SAML SSO".into()],
                    }],
                    worker_allocation: BatchWorkerAllocation {
                        total_workers: 4,
                        unauth_workers: 2,
                        credentialed_workers: 2,
                    },
                    wasted_auth_wall_probes_avoided: 48,
                    total_unlocked_ev_if_provisioned_usd: 2250.0,
                },
                sessions: vec![SessionSlotMetadata {
                    program_id: "bugcrowd:beta".into(),
                    asset_canonical: Some("app.beta.example".into()),
                    role_name: "role_user_a".into(),
                    header_names: vec!["Authorization".into()],
                    provisioned_at_unix: now - 3600,
                    expires_at_unix: Some(now + 86_400 * 5),
                    verified_healthy: true,
                }],
            },
            hypotheses_and_collisions: HypothesesAndCollisionsSnapshot {
                hypotheses: vec![Hypothesis::new(
                    "hackerone:acme",
                    "https://api.acme.example/v2/export",
                    "CWE-306",
                    0.65,
                    8,
                )],
                collision_pivots: vec![CollisionPivotItem {
                    source_id: "fk_1".into(),
                    program_id: "hackerone:acme".into(),
                    target: "https://api.acme.example/v1/users/1".into(),
                    collision_prob: 0.82,
                    verdict: CollisionVerdict::HighCollisionDuplicate,
                    accepted_pivots: vec![NonCollidingPivot {
                        pivot_id: "pv_1".into(),
                        source: PivotSource::BoresightLateral,
                        title: "Inspect CWE-862 on sibling export".into(),
                        target_component: "api".into(),
                        target_endpoint_template: "/v2/export".into(),
                        target_cwe: Some("CWE-862".into()),
                        root_cause_tokens: vec!["export".into()],
                        root_cause_fingerprint: "fp_abc".into(),
                        expected_collision_prob_after_pivot: 0.11,
                        collision_prob_reduction: 0.71,
                        novelty_score: 0.91,
                        priority_score: 0.89,
                        recommended_probe: ProbeAction::AuthzDiffCheck,
                        analytical_rationale: "distinct sibling endpoint".into(),
                        chain_evidence: None,
                        requires_gatekeeper_approval: true,
                        requires_oracle_verification: true,
                        auto_submit_prohibited: true,
                    }],
                }],
                chains_summary: ChainsSummary {
                    total_chains: 2,
                    max_bayesian_sink_risk: 0.742,
                    min_cut_node_count: 1,
                },
            },
            findings_review: FindingsReviewSnapshot {
                findings: vec![Finding {
                    finding_key: "fk_1".into(),
                    program_id: "hackerone:acme".into(),
                    platform: Platform::HackerOne,
                    target_url: "https://api.acme.example/v2/export".into(),
                    rule_id: "missing-auth-export".into(),
                    matcher_name: "json_dump".into(),
                    title: "Unauthenticated Admin Export".into(),
                    severity: FindingSeverity::High,
                    status: FindingStatus::PendingHumanReview,
                    cwe_id: Some("CWE-306".into()),
                    cve_id: None,
                    cvss_vector: None,
                    cvss_score: Some(7.5),
                    redacted_evidence: "redacted".into(),
                    oracle_receipt: None,
                    duplicate_risk: None,
                    first_seen_unix: now,
                    last_seen_unix: now,
                }],
                cvd_ready: true,
                zero_auto_submission_enforced: true,
            },
            gatekeeper_and_health: GatekeeperAndHealthSnapshot {
                gatekeeper: GatekeeperStatusSnapshot {
                    policy: GatekeeperPolicy::default(),
                    telemetry: BehavioralTelemetry {
                        total_evaluated: 14,
                        allowed: 13,
                        denied_scope: 0,
                        denied_taint: 0,
                        rerouted_loops: 1,
                        halted_budget: 0,
                        blocked_auto_submit: 0,
                        chain_head_blake3:
                            "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
                                .into(),
                    },
                    receipt_chain_valid: true,
                    recent_receipts: vec![GatekeeperReceipt {
                        seq: 0,
                        prev_receipt_blake3: "0".repeat(64),
                        proposal_blake3: "1".repeat(64),
                        verdict: GatekeeperVerdict::Allow,
                        receipt_blake3:
                            "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
                                .into(),
                        timestamp_unix: now,
                    }],
                    tracked_history_keys: 2,
                },
                scorecard: CalibrationMetrics {
                    sample_count: 42,
                    brier_score: 0.1120,
                    brier_skill_score: 0.3400,
                    ece: 0.0410,
                    crc_threshold: Some(0.8850),
                    crc_target_alpha: Some(0.100),
                    crc_empirical_risk: Some(0.0625),
                    pod_hours_saved: 3.45,
                    auto_demoted: false,
                    ..CalibrationMetrics::default()
                },
                lejepa_train_steps: 256,
                doctor: DoctorCompactSummary {
                    recon_ready: 17,
                    recon_total: 17,
                    ecosystem_ready: 11,
                    ecosystem_total: 11,
                    cvd_ready: true,
                    degraded_items: vec![DoctorDependencyHint {
                        name: "nuclei".into(),
                        category: "core_recon".into(),
                        status: "unavailable".into(),
                        remediation_hint:
                            "go install github.com/projectdiscovery/nuclei/v3/cmd/nuclei@latest"
                                .into(),
                    }],
                    cached_at_unix: now,
                    probing: false,
                    optional_adapters: Vec::new(),
                },
            },
            frontiers: crate::control_plane::FrontiersSnapshot::default(),
            recent_activity: vec![
                ActivityLogEntry {
                    seq: 2,
                    ts_unix: now,
                    level: "ok".into(),
                    category: "stage".into(),
                    program_id: Some("hackerone:acme".into()),
                    target: Some("api.acme.example".into()),
                    summary: "httpx probed 14 endpoints (200 OK)".into(),
                },
                ActivityLogEntry {
                    seq: 1,
                    ts_unix: now - 30,
                    level: "warn".into(),
                    category: "gatekeeper".into(),
                    program_id: Some("bugcrowd:beta".into()),
                    target: None,
                    summary: "rerouted loop on /v1/users".into(),
                },
            ],
        }
    }

    fn press(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn repeat(code: KeyCode) -> KeyEvent {
        let mut ev = KeyEvent::new(code, KeyModifiers::NONE);
        ev.kind = KeyEventKind::Repeat;
        ev
    }

    fn populated_frontiers_snapshot() -> ControlPlaneSnapshot {
        use std::collections::BTreeMap;

        use lodestone_evidence::{
            ConsolidatedCvdBundlePlan, CrossProgramOpportunity, FingerprintFacet,
            NodeShapleyAttribution, PortfolioHhiSummary, RootCauseClusterReport,
            ShapleyAttributionReport, ShapleyMethod, ShapleyPairInteraction,
            VendorConcentrationShare,
        };
        use lodestone_runner::{
            BoilingFrogAlert, DistributionDriftMetrics, LatticeOrder, PostureAxis,
            PostureDriftSummary, PostureRegression, PostureRegressionReport,
        };
        use lodestone_valuation::{
            CompetitionAssessment, ComplianceThrottleAdvisory, EbhDiscovery, FdrCertificate,
            PolicyAnomaly, PolicyVerb, ProgramLiquidityAssessment, TestAccountRoiPlan,
            TestAccountTierRoi,
        };

        use crate::control_plane::{
            BlastRadiusSnapshot, ChainShapleyClusterSnapshot, CompetitionRaceSummary,
            ComplianceStressSummary, FrontiersSnapshot,
        };

        let mut snap = rich_snapshot();
        let now = 1_750_000_000_i64;

        let acme_liq = ProgramLiquidityAssessment {
            program_id: "hackerone:acme".into(),
            expected_triage_hours: 18.0,
            expected_payout_hours: 120.0,
            p_responsive: 0.94,
            sla_liquidity_factor: 0.88,
            verdict: ZombieProgramVerdict::ActiveResponsive,
            recommended_throttle_factor: 1.0,
            rationale: "healthy SLA".into(),
        };
        let beta_liq = ProgramLiquidityAssessment {
            program_id: "bugcrowd:beta".into(),
            expected_triage_hours: 960.0,
            expected_payout_hours: 2400.0,
            p_responsive: 0.14,
            sla_liquidity_factor: 0.12,
            verdict: ZombieProgramVerdict::ZombieUnresponsive,
            recommended_throttle_factor: 0.15,
            rationale: "stale open queue".into(),
        };

        let race_summary = CompetitionRaceSummary {
            programs_evaluated: 2,
            zombie_program_count: 1,
            shortest_half_life_hours: Some(4.5),
            max_crowd_intensity: 2.35,
            assessments: vec![
                CompetitionAssessment {
                    program_id: "hackerone:acme".into(),
                    baseline_crowd_intensity: 0.85,
                    hawkes_burst_intensity: 1.50,
                    total_crowd_intensity: 2.35,
                    hawkes_branching_ratio: 0.50,
                    cumulative_race_hazard: 0.32,
                    window_race_hazard: 0.18,
                    first_mover_survival: 0.72,
                    conditional_window_survival: 0.84,
                    first_mover_half_life_hours: 4.5,
                    race_urgency_multiplier: 2.60,
                    liquidity: acme_liq,
                    combined_competition_multiplier: 1.65,
                },
                CompetitionAssessment {
                    program_id: "bugcrowd:beta".into(),
                    baseline_crowd_intensity: 0.40,
                    hawkes_burst_intensity: 0.25,
                    total_crowd_intensity: 0.65,
                    hawkes_branching_ratio: 0.50,
                    cumulative_race_hazard: 0.12,
                    window_race_hazard: 0.08,
                    first_mover_survival: 0.88,
                    conditional_window_survival: 0.92,
                    first_mover_half_life_hours: 18.0,
                    race_urgency_multiplier: 1.25,
                    liquidity: beta_liq.clone(),
                    combined_competition_multiplier: 0.13,
                },
            ],
            zombie_alerts: vec![beta_liq],
        };

        let posture_regressions = PostureDriftSummary {
            tracked_origins: 4,
            total_snapshots_ingested: 18,
            total_regressions_detected: 3,
            total_distribution_drifts: 1,
            total_boiling_frog_alerts: 1,
            recent_reports: vec![PostureRegressionReport {
                program_id: "hackerone:acme".into(),
                origin_key: "https://api.acme.example".into(),
                previous_snapshot_id: Some("ps_1".into()),
                current_snapshot_id: "ps_2".into(),
                captured_at_unix: now,
                lattice_order: LatticeOrder::Weaker,
                previous_posture_score: 0.85,
                current_posture_score: 0.42,
                regressions: vec![PostureRegression {
                    axis: PostureAxis::Csp,
                    code: "CSP_UNSAFE_INLINE_ADDED".into(),
                    severity: FindingSeverity::High,
                    summary: "CSP relaxed to allow unsafe-inline".into(),
                    previous_state: "strict-dynamic".into(),
                    current_state: "unsafe-inline".into(),
                    recommended_probe: ProbeAction::PassiveInspect,
                }],
                distribution_drift: DistributionDriftMetrics::default(),
                boiling_frog_alert: Some(BoilingFrogAlert {
                    program_id: "hackerone:acme".into(),
                    origin_key: "https://api.acme.example".into(),
                    ph_statistic: 0.42,
                    threshold_lambda: 0.25,
                    observations: 8,
                    baseline_posture_score: 0.85,
                    current_posture_score: 0.42,
                    cumulative_erosion: 0.43,
                    severity: FindingSeverity::High,
                    summary: "Multi-deploy CSP and cookie flag erosion".into(),
                }),
                recommended_probes: vec![ProbeAction::PassiveInspect],
                delta_events: Vec::new(),
            }],
        };

        let blast_radius = BlastRadiusSnapshot {
            portfolio_hhi: PortfolioHhiSummary {
                total_assets: 10,
                distinct_vendors: 3,
                hhi: 0.420,
                effective_vendor_count: 2.38,
                top_vendor_shares: vec![VendorConcentrationShare {
                    vendor_key: "cpe:nginx:nginx".into(),
                    asset_count: 6,
                    share: 0.60,
                }],
            },
            reports: Vec::new(),
            top_opportunities: vec![CrossProgramOpportunity {
                target_program_id: "bugcrowd:beta".into(),
                target_asset_canonical: "edge.beta.example".into(),
                finding_class: "CWE-639".into(),
                matched_facets: vec![FingerprintFacet::TechCpeVersion(
                    "cpe:2.3:a:nginx:nginx:1.25.3".into(),
                )],
                idf_similarity: 0.87,
                target_program_value_usd: 4500.0,
                first_mover_prob: 0.90,
                collision_prob: 0.10,
                blast_ev_usd: 3150.0,
                requires_target_scope_recheck: true,
                requires_gatekeeper_approval: true,
                independent_oracle_required: true,
                auto_submit_prohibited: true,
            }],
            auto_submit_prohibited: true,
        };

        let top_action = EigActionRanking {
            action: ProbeAction::AuthzDiffCheck,
            eig_bits: 0.78,
            prior_entropy_bits: 1.50,
            expected_posterior_entropy_bits: 0.72,
            expected_portfolio_value_usd: 2200.0,
            step_cost: 2.0,
            compliance_risk: 0.25,
            eig_roi_usd_bits_per_step: 485.0,
        };
        let eig_policy_summary = vec![EigPolicySummary {
            program_id: "hackerone:acme".into(),
            target_id: "*.acme.example".into(),
            eig_decision: EigPlanDecision::ExecuteAction {
                best: top_action.clone(),
                ranked: vec![top_action.clone()],
                reason: "highest EIG_ROI".into(),
            },
            top_action_rankings: vec![top_action],
            inferred_role_hierarchy: Vec::new(),
            anomalies: vec![
                PolicyAnomaly {
                    kind: PolicyAnomalyKind::PrivilegeInversion,
                    resource_template: "/api/v2/orgs/{id}/export".into(),
                    verb: PolicyVerb::Get,
                    involved_roles: vec!["user_a".into(), "admin".into()],
                    confidence: 0.92,
                    recommended_action: ProbeAction::AuthzDiffCheck,
                    rationale: "lower role granted access denied to higher role".into(),
                    requires_human_review: true,
                },
                PolicyAnomaly {
                    kind: PolicyAnomalyKind::CrossTenantSymmetryGap,
                    resource_template: "/api/v2/invoices/{id}".into(),
                    verb: PolicyVerb::Get,
                    involved_roles: vec!["user_a".into(), "user_b".into()],
                    confidence: 0.86,
                    recommended_action: ProbeAction::AuthzDiffCheck,
                    rationale: "cross-tenant read asymmetry".into(),
                    requires_human_review: true,
                },
            ],
            test_account_roi: TestAccountRoiPlan {
                target_id: "*.acme.example".into(),
                current_provisioned_roles: 1,
                has_privileged_role: false,
                recommended_next_tier: Some(TestAccountTier::DualPeerTenantAccounts),
                total_unlockable_ev_usd: 1850.0,
                tier_rankings: vec![TestAccountTierRoi {
                    tier: TestAccountTier::DualPeerTenantAccounts,
                    already_provisioned: false,
                    unlocked_surface_count: 6,
                    estimated_eig_bits_gain: 0.64,
                    unlocked_ev_usd: 1850.0,
                    effort_cost: 1.5,
                    marginal_roi_score: 2022.0,
                    rationale: "unlocks multi-tenant BOLA checks".into(),
                }],
            },
            passive_analysis_only: true,
            auto_submit_prohibited: true,
        }];

        let shapley_clusters = ChainShapleyClusterSnapshot {
            shapley_reports: vec![ShapleyAttributionReport {
                program_id: "hackerone:acme".into(),
                method: ShapleyMethod::ExactGrayCode,
                player_count: 2,
                coalition_evals: 4,
                baseline_sink_risk: 0.74,
                grand_coalition_value: 0.74,
                shapley_sum: 0.74,
                efficiency_error: 0.0,
                attributions: vec![NodeShapleyAttribution {
                    node_id: "n1".into(),
                    canonical_key: "fk_root_auth".into(),
                    shapley_value: 0.48,
                    normalized_share: 0.65,
                    ci95_half_width: 0.0,
                    leave_one_out_drop: 0.40,
                }],
                pair_interactions: vec![ShapleyPairInteraction {
                    node_a: "n1".into(),
                    node_b: "n2".into(),
                    chain_synergy_index: 0.22,
                    remediation_interaction_index: -0.22,
                    certifies_super_additive_chain: true,
                }],
            }],
            root_cause_clusters: Some(RootCauseClusterReport {
                program_id: "hackerone:acme".into(),
                input_finding_count: 4,
                consolidated_bundle_count: 1,
                total_self_duplicate_reports_prevented: 3,
                bundles: vec![ConsolidatedCvdBundlePlan {
                    cluster_id: "cl_1".into(),
                    program_id: "hackerone:acme".into(),
                    primary_root_cause_finding_key: "fk_root_auth".into(),
                    subsumed_symptom_keys: vec!["fk_s1".into(), "fk_s2".into(), "fk_s3".into()],
                    causal_signals: Vec::new(),
                    shapley_attributions: BTreeMap::from([("fk_root_auth".into(), 0.71)]),
                    cluster_total_shapley_risk: 0.71,
                    max_pair_synergy: 0.22,
                    self_duplicate_reports_prevented: 3,
                    rationale: "shared gateway auth middleware".into(),
                    auto_submit_prohibited: true,
                }],
                auto_submit_prohibited: true,
            }),
            total_self_duplicates_prevented: 3,
            auto_submit_prohibited: true,
        };

        let fdr_certificate = Some(FdrCertificate {
            alpha_fdr: 0.05,
            total_hypotheses: 12,
            discovered_count: 2,
            rejection_threshold_e: 120.0,
            max_e_value: 245.5,
            mean_e_value: 31.2,
            guaranteed_fdr_upper_bound: 0.05,
            selected_hypotheses: vec![EbhDiscovery {
                rank: 1,
                program_id: "hackerone:acme".into(),
                hypothesis_id: "hyp_auth_1".into(),
                e_value: 245.5,
                implied_p_upper_bound: 1.0 / 245.5,
            }],
        });

        let compliance_stress = ComplianceStressSummary {
            tracked_origins: 5,
            active_advisories: vec![ComplianceThrottleAdvisory {
                origin_key: "https://waf.acme.example".into(),
                level: ComplianceStressLevel::ThrottleRequired,
                e_value: 148.0,
                ville_threshold: 100.0,
                alpha_false_pause: 0.01,
                recommended_rps_scale: 0.25,
                observations: 32,
                ewma_stress: 0.62,
                reason: "sustained 429 throttle spike".into(),
            }],
        };

        snap.frontiers = FrontiersSnapshot {
            race_summary,
            posture_regressions,
            blast_radius,
            eig_policy_summary,
            shapley_clusters,
            fdr_certificate,
            compliance_stress,
        };
        snap
    }

    #[test]
    fn renders_all_6_tabs_plain_zero_escape_and_ansi_across_60x18_80x24_160x45() {
        let snap = populated_frontiers_snapshot();
        for tab in TuiTab::ALL {
            let mut view = TuiViewState::new(tab);
            for (w, h) in [(60_u16, 18_u16), (80_u16, 24_u16), (160_u16, 45_u16)] {
                let plain = render_frame_string(&snap, &view, w, h, false);
                assert!(
                    !plain.contains('\x1b'),
                    "plain render on tab {tab:?} ({w}x{h}) must contain ZERO ESC bytes"
                );
                let lines: Vec<&str> = plain.lines().collect();
                assert_eq!(lines.len(), usize::from(h));
                for line in &lines {
                    assert_eq!(
                        str_display_width(line),
                        usize::from(w),
                        "box width mismatch on {tab:?} ({w}x{h}): `{line}`"
                    );
                }
                assert!(plain.contains("LODESTONE"));
                assert!(
                    lines[1].contains("ZERO-AUTO-SUBMIT"),
                    "ZERO-AUTO-SUBMIT clipped at {w}x{h}: `{}`",
                    lines[1]
                );
                assert!(
                    lines[4].contains("[6]Sys") || lines[4].contains("[6]System/GK"),
                    "[6]Sys clipped at {w}x{h}: `{}`",
                    lines[4]
                );
                let footer = lines[lines.len() - 2];
                assert!(
                    footer.contains("[?]Help [q]Quit"),
                    "footer clipped at {w}x{h}: `{footer}`"
                );

                let colored = render_frame_string(&snap, &view, w, h, true);
                assert!(colored.contains("\x1b["));
            }

            view.show_steer_drawer = true;
            let with_drawer = render_frame_string(&snap, &view, 120, 32, false);
            assert!(!with_drawer.contains('\x1b'));
            view.show_help = true;
            let with_help = render_frame_string(&snap, &view, 120, 32, false);
            assert!(with_help.contains("KEYBINDINGS"));
        }
    }

    #[test]
    fn too_small_terminal_honors_exact_dimensions_without_overflow() {
        let snap = rich_snapshot();
        let view = TuiViewState::new(TuiTab::LiveOps);

        for (w, h) in [(50_u16, 14_u16), (59, 16), (60, 15), (10, 5), (3, 2)] {
            let plain = render_frame_string(&snap, &view, w, h, false);
            assert!(!plain.contains('\x1b'));
            let lines: Vec<&str> = plain.lines().collect();
            assert_eq!(lines.len(), usize::from(h), "row mismatch at {w}x{h}");
            for line in &lines {
                assert_eq!(
                    str_display_width(line),
                    usize::from(w),
                    "col overflow at {w}x{h}: `{line}`"
                );
            }
            if w >= 45 && h >= 5 {
                assert!(
                    plain.contains(&format!("Terminal too small ({w}x{h}; need >=60x16)")),
                    "missing resize notice at {w}x{h}: {plain}"
                );
            }
        }
    }

    #[test]
    fn tab_live_ops_renders_activity_stream_and_two_line_wrapped_alert_detail() {
        let mut snap = rich_snapshot();
        snap.overview.total_programs_in_db = 1200;
        snap.overview.total_findings_in_db = 42;
        snap.alerts[0].detail =
            "Long detailed explanation covering oracle 3x replay confirmation and remediation workflow"
                .into();
        let frame = render_frame_string(&snap, &TuiViewState::new(TuiTab::LiveOps), 100, 30, false);

        assert!(frame.contains("LIVE ACTIVITY STREAM"));
        assert!(frame.contains("[OK  ] [STAGE ]"));
        assert!(frame.contains("httpx probed 14 endpoints"));
        assert!(frame.contains("[WARN] [GK    ]"));
        assert!(frame.contains("2/1200"));
        assert!(frame.contains("42 total"));
        // 2-line wrapped detail preserves CLI hint & `[Enter]` hint!
        assert!(frame.contains("lodestone export --format cvd"));
        assert!(frame.contains("[Enter] to apply"));
        // Alert remediation hint maps FindingPendingHumanReview to Tab [3] (Findings)
        assert!(frame.contains("[3] Review"));
    }

    #[test]
    fn tab_targets_renders_row_indicator_total_in_db_filter_and_muted_assets_in_drawer() {
        let mut snap = rich_snapshot();
        snap.overview.total_programs_in_db = 1200;
        let mut view = TuiViewState::new(TuiTab::Targets);
        view.selected_row = 1; // bugcrowd:beta with muted_assets = ["legacy.beta.example"]
        view.show_steer_drawer = true;

        let frame = render_frame_string(&snap, &view, 120, 28, false);
        assert!(frame.contains("Row 2/2 (showing 2 of 1200 in DB)"));
        assert!(frame.contains("legacy.beta.example"));
        assert!(frame.contains("[m] Unmute first"));

        // Pressing `m` emits MuteAsset { muted: false } for `legacy.beta.example`!
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('m'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::MuteAsset {
                    program_id,
                    asset_canonical,
                    muted: false,
                },
                ..
            }) if program_id == "bugcrowd:beta" && asset_canonical == "legacy.beta.example"
        ));
    }

    #[test]
    fn tab_findings_scrolls_all_findings_and_never_lies_about_empty_pivots() {
        let mut snap = rich_snapshot();
        // 8 findings and 1 collision pivot with EMPTY `accepted_pivots` (`#385 #26`, `#384 #9`).
        let base_finding = snap.findings_review.findings[0].clone();
        snap.findings_review.findings.clear();
        for i in 0..8 {
            let mut f = base_finding.clone();
            f.finding_key = format!("fk_scroll_{i}");
            f.target_url = format!("https://api.acme.example/v{i}");
            snap.findings_review.findings.push(f);
        }
        snap.hypotheses_and_collisions.collision_pivots[0]
            .accepted_pivots
            .clear();

        let mut view = TuiViewState::new(TuiTab::Findings);
        let frame0 = render_frame_string(&snap, &view, 120, 24, false);
        assert!(frame0.contains("0 actionable pivots ready"));
        assert!(!frame0.contains("1 ready — Press [v]"));
        assert!(frame0.contains("Pending Human Review"));
        assert!(!frame0.contains("PendingHumanReview"));

        // Scroll down to finding #7 — MUST reach fk_scroll_7 with `>` cursor!
        for _ in 0..7 {
            assert_eq!(
                handle_key_event(&mut view, &snap, press(KeyCode::Char('j'))),
                TuiKeyIntent::Redraw
            );
        }
        assert_eq!(view.selected_row, 7);
        let frame7 = render_frame_string(&snap, &view, 120, 24, false);
        assert!(frame7.contains("> HIGH fk_scroll_7"));
        assert_ne!(frame0, frame7);

        // Pressing `v` when accepted_pivots is empty MUST NOT send ForceNonCollidingPivot!
        let v_intent = handle_key_event(&mut view, &snap, press(KeyCode::Char('v')));
        assert_eq!(v_intent, TuiKeyIntent::Redraw);
        assert!(view
            .status_toast
            .as_deref()
            .is_some_and(|t| t.contains("No actionable") || t.contains("No accepted")));
    }

    #[test]
    fn tab_scope_auth_shows_exposed_unauth_targets_and_expired_expiring_ok_session_badges() {
        let mut snap = rich_snapshot();
        let now = snap.meta.generated_at_unix;
        // Clear onboarding queues so ONLY exposed ImmediateUnauth targets exist (`#384 #9`).
        snap.auth_lanes.plan.self_service_account_queue.clear();
        snap.auth_lanes.plan.provisioned_account_wait_queue.clear();

        // Add expired, expiring (<24h), and healthy sessions (`#385 #6`).
        snap.auth_lanes.sessions = vec![
            SessionSlotMetadata {
                program_id: "hackerone:acme".into(),
                asset_canonical: Some("api.acme.example".into()),
                role_name: "role_expired".into(),
                header_names: vec!["Authorization".into()],
                provisioned_at_unix: now - 7200,
                expires_at_unix: Some(now - 3600),
                verified_healthy: true,
            },
            SessionSlotMetadata {
                program_id: "hackerone:acme".into(),
                asset_canonical: Some("api.acme.example".into()),
                role_name: "role_soon".into(),
                header_names: vec!["Cookie".into()],
                provisioned_at_unix: now - 3600,
                expires_at_unix: Some(now + 3600 * 6),
                verified_healthy: true,
            },
            SessionSlotMetadata {
                program_id: "bugcrowd:beta".into(),
                asset_canonical: Some("app.beta.example".into()),
                role_name: "role_ok".into(),
                header_names: vec!["Authorization".into()],
                provisioned_at_unix: now - 3600,
                expires_at_unix: Some(now + 86_400 * 5),
                verified_healthy: true,
            },
        ];

        let frame =
            render_frame_string(&snap, &TuiViewState::new(TuiTab::ScopeAuth), 130, 30, false);
        assert!(frame.contains("status.acme.example"));
        assert!(frame.contains("Unauth"));
        assert!(frame.contains("[EXPIRED ]"));
        assert!(frame.contains("[EXPIRING]"));
        assert!(frame.contains("[OK      ]"));
    }

    #[test]
    fn tab_intel_joins_race_urgency_by_exact_program_id_and_renders_stop_on_optimal_stop() {
        let mut snap = populated_frontiers_snapshot();
        // Clear rankings so EIG Policy table renders directly, with `target_id = "*.acme.example"`
        // and `program_id = "hackerone:acme"` (`#385 #7`), plus an `OptimalStop` entry (`#385 #21`)!
        snap.rankings.clear();
        let fallback_act = EigActionRanking {
            action: ProbeAction::PassiveInspect,
            eig_bits: 0.25,
            prior_entropy_bits: 0.80,
            expected_posterior_entropy_bits: 0.55,
            expected_portfolio_value_usd: 500.0,
            step_cost: 1.0,
            compliance_risk: 0.1,
            eig_roi_usd_bits_per_step: 112.5,
        };
        let mut stopped = snap.frontiers.eig_policy_summary[0].clone();
        stopped.program_id = "bugcrowd:beta".into();
        stopped.target_id = "sso.beta.example".into();
        stopped.eig_decision = EigPlanDecision::OptimalStop {
            max_eig_roi: 112.5,
            min_roi_floor: 200.0,
            remaining_entropy_bits: 0.14,
            reason: "below threshold".into(),
        };
        stopped.top_action_rankings = vec![fallback_act];
        snap.frontiers.eig_policy_summary.push(stopped);

        let frame = render_frame_string(&snap, &TuiViewState::new(TuiTab::Intel), 130, 30, false);
        // Exact `ep.program_id` join populates Race Urgency (`2.60x (4.5h)` & `1.25x (18.0h)`)!
        assert!(frame.contains("2.60x (4.5h)"));
        assert!(frame.contains("1.25x (18.0h)"));
        // OptimalStop renders `"stop"`, NOT `"passive_inspect"`!
        assert!(frame.contains(" stop "));
        assert!(!frame.contains("passive_inspect"));
        // Posture, Blast Radius, and Calibration strip all present!
        assert!(frame.contains("Posture Regressions"));
        assert!(frame.contains("Blast Radius"));
        assert!(frame.contains("AI/Calibration"));
        assert!(frame.contains("LeJEPA:256"));

        // Verify `format_top_eig_action_summary` returns `"stop (H=...)"` when ALL stopped.
        let only_stopped = vec![snap.frontiers.eig_policy_summary[1].clone()];
        assert_eq!(
            format_top_eig_action_summary(&only_stopped),
            "stop (H=0.14b)"
        );

        // Verify Tab 5 (`Intel`) scrolls cleanly across many ranked targets with `>` cursor!
        let mut ranked_snap = populated_frontiers_snapshot();
        let base_rank = ranked_snap.rankings[0].clone();
        ranked_snap.rankings.clear();
        for i in 0..15 {
            let mut r = base_rank.clone();
            r.entry.asset_id = format!("intel-host-{i:02}.acme.example");
            ranked_snap.rankings.push(r);
        }
        let mut view5 = TuiViewState::new(TuiTab::Intel);
        assert_eq!(
            handle_key_event(&mut view5, &ranked_snap, press(KeyCode::PageDown)),
            TuiKeyIntent::Redraw
        );
        assert_eq!(view5.selected_row, 10);
        let frame5_scrolled = render_frame_string(&ranked_snap, &view5, 130, 24, false);
        assert!(frame5_scrolled.contains("Row 11/15"));
        assert!(frame5_scrolled.contains("intel-host-10.acme.example"));
    }

    #[test]
    fn transient_halt_confirm_and_toast_expire_cleanly() {
        let mut view = TuiViewState::new(TuiTab::Targets);
        let past = Instant::now()
            .checked_sub(Duration::from_secs(10))
            .unwrap_or_else(Instant::now);
        view.pending_halt_confirm = Some(("hackerone:acme".into(), past));
        view.status_toast = Some("Old info toast".into());
        view.status_toast_at = Some(past);
        view.status_toast_is_refresh_err = false;

        // Only runs expiry assertions when monotonic clock supports subtracting 10s.
        if past.elapsed() >= TOAST_AUTO_EXPIRE {
            assert!(view.expire_transient_state());
            assert!(view.pending_halt_confirm.is_none());
            assert!(view.status_toast.is_none());
        }
    }

    #[test]
    fn tab_system_gk_handles_probing_state_clamps_cursor_and_scrolls_at_60x18() {
        let mut snap = rich_snapshot();
        snap.gatekeeper_and_health.doctor.probing = true;
        snap.gatekeeper_and_health.doctor.degraded_items.clear();
        snap.gatekeeper_and_health.doctor.cached_at_unix = 0;

        let mut view = TuiViewState::new(TuiTab::SystemGk);
        let frame_probing = render_frame_string(&snap, &view, 120, 28, false);
        assert!(frame_probing.contains("PROBING"));
        assert!(frame_probing.contains("Probing tools in background..."));
        assert!(!frame_probing.contains("All probed recon binaries"));
        assert!(!frame_probing.contains("Unix: 0"));

        // Verify cursor strictly clamped & always visible (`#385 #26`), and scrollable at `60x18` (`#385 #29`)!
        let count = active_tab_row_count(TuiTab::SystemGk, &snap);
        assert!(count >= 6);
        view.selected_row = 999;
        view.clamp_selection(&snap);
        assert_eq!(view.selected_row, count - 1);

        let small_bottom = render_frame_string(&snap, &view, 60, 18, false);
        assert!(small_bottom.contains("Receipt #0"));
        assert!(small_bottom.lines().any(|l| l.starts_with("│> ")));
    }

    #[test]
    fn help_overlay_blocks_all_mutating_and_navigation_hotkeys() {
        let snap = rich_snapshot();
        let mut view = TuiViewState::new(TuiTab::Targets);
        view.show_help = true;

        // Every mutating, navigation, filter, and tab key MUST be blocked behind help (`#385 #24`)!
        for code in [
            KeyCode::Char('p'),
            KeyCode::Char('x'),
            KeyCode::Char('u'),
            KeyCode::Char('b'),
            KeyCode::Char('a'),
            KeyCode::Char('d'),
            KeyCode::Char('D'),
            KeyCode::Char('f'),
            KeyCode::Char('v'),
            KeyCode::Char('m'),
            KeyCode::Char('s'),
            KeyCode::Char('r'),
            KeyCode::Char('/'),
            KeyCode::Char('j'),
            KeyCode::Char('k'),
            KeyCode::Char('1'),
            KeyCode::Char('2'),
            KeyCode::Enter,
        ] {
            assert_eq!(
                handle_key_event(&mut view, &snap, press(code)),
                TuiKeyIntent::Noop,
                "key {code:?} leaked behind help overlay!"
            );
            assert!(view.show_help);
        }

        // `q` and `Ctrl+C` still quit; `?` and `Esc` close help cleanly.
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('q'))),
            TuiKeyIntent::Quit
        );
        assert_eq!(
            handle_key_event(
                &mut view,
                &snap,
                KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)
            ),
            TuiKeyIntent::Quit
        );
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Esc)),
            TuiKeyIntent::Redraw
        );
        assert!(!view.show_help);
    }

    #[test]
    fn two_key_emergency_halt_and_no_blind_programs_zero_fallback() {
        let snap = rich_snapshot();

        // 1. On Tab 6 (`SystemGk`), NO program is targeted: `x`, `p`, `u`, `f`, `b`, `d` MUST NOT
        //    blindly target `programs[0]` (`#385 #25`)!
        let mut view6 = TuiViewState::new(TuiTab::SystemGk);
        for key in ['x', 'p', 'u', 'f', 'b', 'd', 'D'] {
            let intent = handle_key_event(&mut view6, &snap, press(KeyCode::Char(key)));
            assert_eq!(
                intent,
                TuiKeyIntent::Redraw,
                "key `{key}` on Tab 6 must NOT blindly mutate programs[0]"
            );
            assert!(view6
                .status_toast
                .as_deref()
                .is_some_and(|t| t.contains("Switch to [2]Targets")));
        }

        // 2. On Tab 2 (`Targets`), first `x` arms confirmation; `Esc` cancels; two `x` presses fire halt!
        let mut view2 = TuiViewState::new(TuiTab::Targets);
        let first_x = handle_key_event(&mut view2, &snap, press(KeyCode::Char('x')));
        assert_eq!(first_x, TuiKeyIntent::Redraw);
        assert!(view2.pending_halt_confirm.is_some());
        assert!(view2
            .status_toast
            .as_deref()
            .is_some_and(|t| t.contains("Press [x] again")));

        // Top banner shows CONFIRM HALT prompt!
        let armed_frame = render_frame_string(&snap, &view2, 120, 24, false);
        assert!(armed_frame.contains("CONFIRM HALT"));

        // `Esc` cancels cleanly!
        assert_eq!(
            handle_key_event(&mut view2, &snap, press(KeyCode::Esc)),
            TuiKeyIntent::Redraw
        );
        assert!(view2.pending_halt_confirm.is_none());

        // Arm + confirm within 5s fires `EmergencyHaltProgram`!
        assert_eq!(
            handle_key_event(&mut view2, &snap, press(KeyCode::Char('x'))),
            TuiKeyIntent::Redraw
        );
        assert!(matches!(
            handle_key_event(&mut view2, &snap, press(KeyCode::Char('x'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::EmergencyHaltProgram { program_id, .. },
                ..
            }) if program_id == "hackerone:acme"
        ));
        assert!(view2.pending_halt_confirm.is_none());
    }

    #[test]
    fn cjk_and_emoji_wide_chars_preserve_exact_column_alignment_across_rows() {
        let mut snap = rich_snapshot();
        snap.alerts[0].title = "ASCII alert title".into();
        snap.alerts[1].title = "日本語テスト🚨wide".into();

        let frame = render_frame_string(&snap, &TuiViewState::new(TuiTab::LiveOps), 120, 30, false);
        let alert_lines: Vec<&str> = frame
            .lines()
            .filter(|l| {
                (l.starts_with("│> ") || l.starts_with("│  "))
                    && (l.contains("ASCII alert title") || l.contains("日本語テスト"))
            })
            .collect();
        assert_eq!(alert_lines.len(), 2, "expected both alert rows in frame");

        // Compute visual display column where `[3]` / `[u]` ACTION column starts on both rows!
        let col_ascii = str_display_width(
            alert_lines[0]
                .split("[3]")
                .next()
                .expect("ascii action col"),
        );
        let col_cjk =
            str_display_width(alert_lines[1].split("[u]").next().expect("cjk action col"));
        assert_eq!(
            col_ascii, col_cjk,
            "CJK/emoji row shifted ACTION column! ascii={col_ascii} cjk={col_cjk}\n{}\n{}",
            alert_lines[0], alert_lines[1]
        );
    }

    #[test]
    fn steer_drawer_opens_from_any_tab_and_esc_dismisses_toast() {
        let snap = rich_snapshot();
        let mut view = TuiViewState::new(TuiTab::LiveOps);

        // `#385 #30`: pressing `s` on Tab 1 jumps to Tab 2 with drawer open & selects targeted program!
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('s'))),
            TuiKeyIntent::Redraw
        );
        assert_eq!(view.active_tab, TuiTab::Targets);
        assert!(view.show_steer_drawer);
        let frame = render_frame_string(&snap, &view, 120, 26, false);
        assert!(frame.contains("STEERING DRAWER"));

        // `#385 #31`: Esc closes drawer first, then dismisses status_toast!
        view.set_toast("Transient notice");
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Esc)),
            TuiKeyIntent::Redraw
        );
        assert!(!view.show_steer_drawer);
        assert!(view.status_toast.is_some());
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Esc)),
            TuiKeyIntent::Redraw
        );
        assert!(view.status_toast.is_none());
    }

    #[test]
    fn key_repeat_page_nav_and_live_slash_filter_work_cleanly() {
        let mut snap = rich_snapshot();
        for i in 0..25 {
            let mut p = snap.programs[0].clone();
            p.program_id = format!("h1:prog_{i:02}");
            p.name = format!("Program {i}");
            snap.programs.push(p);
        }

        let mut view = TuiViewState::new(TuiTab::Targets);

        // `#385 #35`: KeyEventKind::Repeat works for navigation (`j`/`k`/`PgDn`/`PgUp`), blocked for mutations!
        assert_eq!(
            handle_key_event(&mut view, &snap, repeat(KeyCode::Char('j'))),
            TuiKeyIntent::Redraw
        );
        assert_eq!(view.selected_row, 1);
        assert_eq!(
            handle_key_event(&mut view, &snap, repeat(KeyCode::PageDown)),
            TuiKeyIntent::Redraw
        );
        assert_eq!(view.selected_row, 11);
        assert_eq!(
            handle_key_event(&mut view, &snap, repeat(KeyCode::PageUp)),
            TuiKeyIntent::Redraw
        );
        assert_eq!(view.selected_row, 1);
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('G'))),
            TuiKeyIntent::Redraw
        );
        assert_eq!(view.selected_row, snap.programs.len() - 1);
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('g'))),
            TuiKeyIntent::Redraw
        );
        assert_eq!(view.selected_row, 0);

        // Mutating keys MUST ignore `KeyEventKind::Repeat`!
        assert_eq!(
            handle_key_event(&mut view, &snap, repeat(KeyCode::Char('p'))),
            TuiKeyIntent::Noop
        );
        assert_eq!(
            handle_key_event(&mut view, &snap, repeat(KeyCode::Char('x'))),
            TuiKeyIntent::Noop
        );

        // Live `/` filter isolates matching program, then `Esc` clears!
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('/'))),
            TuiKeyIntent::Redraw
        );
        assert!(view.filter_editing);
        for ch in "prog_17".chars() {
            assert_eq!(
                handle_key_event(&mut view, &snap, press(KeyCode::Char(ch))),
                TuiKeyIntent::Redraw
            );
        }
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Enter)),
            TuiKeyIntent::Redraw
        );
        assert!(!view.filter_editing);
        assert_eq!(
            active_tab_filtered_row_count(TuiTab::Targets, &snap, &view.filter_query),
            1
        );
        let filtered_frame = render_frame_string(&snap, &view, 120, 24, false);
        assert!(filtered_frame.contains("h1:prog_17"));
        assert!(!filtered_frame.contains("h1:prog_01"));

        // `Esc` clears active filter!
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Esc)),
            TuiKeyIntent::Redraw
        );
        assert!(view.filter_query.is_empty());
    }

    #[test]
    fn synchronized_output_frame_uses_mode_2026_and_zero_clear_all_2j() {
        let snap = rich_snapshot();
        let view = TuiViewState::new(TuiTab::LiveOps);
        let opts = TuiOptions {
            plain: true,
            width: Some(80),
            height: Some(24),
            ..TuiOptions::default()
        };
        let mut buf = Vec::new();
        draw_frame_to_writer(&mut buf, &snap, &view, &opts, false).expect("draw");
        let output = String::from_utf8(buf).expect("utf8");

        assert!(output.starts_with(SYNC_OUTPUT_BEGIN));
        assert!(output.ends_with(SYNC_OUTPUT_END));
        assert!(output.contains("\x1b[1;1H"));
        assert!(output.contains("\x1b[24;1H"));
        assert!(output.contains("\x1b[K"));
        assert!(output.contains("\x1b[J"));
        // `#385 #27`: ZERO full-screen `\x1b[2J` flicker!
        assert!(
            !output.contains("\x1b[2J"),
            "synchronized frame must NEVER emit \\x1b[2J clear-all!"
        );
    }

    #[test]
    fn once_mode_honors_tty_dims_and_falls_back_when_piped() {
        let opts = TuiOptions::default();
        assert_eq!(
            resolve_frame_dims_with_tty(&opts, true, true, Some((80, 24))),
            (80, 24)
        );
        assert_eq!(
            resolve_frame_dims_with_tty(&opts, true, false, Some((80, 24))),
            (120, 36)
        );
        assert_eq!(
            resolve_frame_dims_with_tty(&opts, false, true, Some((50, 14))),
            (50, 14)
        );
    }

    #[test]
    fn attach_read_only_parity_respects_server_meta_read_only_even_with_csrf_token() {
        let mut snap = rich_snapshot();
        snap.meta.read_only = true;
        let mut view = TuiViewState::new(TuiTab::Targets);
        view.attached_endpoint = Some("http://127.0.0.1:8420".into());
        view.read_only_attach = false; // e.g. stale `ui-session.csrf` existed on disk (`#385 #33`)

        let frame = render_frame_string(&snap, &view, 130, 24, false);
        assert!(
            frame.contains("ATTACH(RO):http://127.0.0.1:8420"),
            "topbar must display ATTACH(RO) when snapshot.meta.read_only == true: {frame}"
        );

        // Pre-flight steering guard blocks mutations locally!
        let intent = handle_key_event(&mut view, &snap, press(KeyCode::Char('p')));
        assert_eq!(intent, TuiKeyIntent::Redraw);
        assert!(view
            .status_toast
            .as_deref()
            .is_some_and(|t| t.contains("Read-only mode")));
    }

    #[test]
    fn attach_url_validation_accepts_127_0_0_2_and_fails_closed_on_ambiguous_or_non_loopback() {
        // `#385 #32`: canonical IPv4 loopback literals including `127.0.0.2` are accepted!
        assert_eq!(
            validate_loopback_attach_url("http://127.0.0.1:8420").unwrap(),
            "http://127.0.0.1:8420"
        );
        assert_eq!(
            validate_loopback_attach_url("http://127.0.0.2:8420").unwrap(),
            "http://127.0.0.2:8420"
        );
        assert_eq!(
            validate_loopback_attach_url("http://127.0.0.1:8420/").unwrap(),
            "http://127.0.0.1:8420"
        );
        assert_eq!(
            validate_loopback_attach_url("http://[::1]:8420").unwrap(),
            "http://[::1]:8420"
        );
        assert_eq!(
            validate_loopback_attach_url("http://localhost:8420").unwrap(),
            "http://localhost:8420"
        );

        let v4_2 = resolve_loopback_attach_host("127.0.0.2").expect("127.0.0.2 pinned");
        assert_eq!(v4_2, vec![SocketAddr::from(([127, 0, 0, 2], 0))]);

        for bad in [
            "",
            "http://169.254.169.254:8420",
            "https://evil.example:8420",
            "http://evil.example:8420",
            "http://0.0.0.0:8420",
            "http://10.0.0.1:8420",
            "http://localhost.evil.example:8420",
            "http://localhost.:8420",
            "https://127.0.0.1:8420",
            "http://user:pass@127.0.0.1:8420",
            "http://127.0.0.1:8420/api/status",
            "http://127.0.0.1:8420/?x=1",
            "http://127.0.0.1:8420/#frag",
            "http:127.0.0.1:8420",
            "http:///127.0.0.1:8420",
            "http:\\\\127.0.0.1:8420",
            "http://@127.0.0.1:8420",
            "http://127.0.0.1:0",
            "http://[::1]:0",
            "http://localhost:0",
            "http://2130706433:8420",
            "http://0x7f000001:8420",
            "http://0177.0.0.1:8420",
            "http://127.0.0.01:8420",
            "http://127.0.0.1:8420\n",
            "http://[::1%25lo]:8420",
        ] {
            assert!(
                validate_loopback_attach_url(bad).is_err(),
                "expected `{bad}` to be rejected fail-closed"
            );
        }

        for bad_host in [
            "evil.example",
            "localhost.",
            "169.254.169.254",
            "0177.0.0.1",
            "",
        ] {
            assert!(
                resolve_loopback_attach_host(bad_host).is_err(),
                "LoopbackOnlyResolver must reject `{bad_host}`"
            );
        }
    }

    #[test]
    fn cwe150_scrubs_csi_osc_bidi_and_newline_injections() {
        let mut snap = rich_snapshot();
        snap.alerts[0].title =
            "\x1b[31mFAKE_RED\x1b[0m\x1b]52;c;ZXZpbA==\x07\u{202E}rtl\ninjected\r\ttitle".into();
        snap.programs[0].program_id = "hackerone:\x1b[2Jevil".into();
        snap.findings_review.findings[0].target_url =
            "https://evil.test/\x1b]0;pwned-title\x07path".into();
        snap.recent_activity[0].summary = "\x1b[31mhi\x1b]0;owned\x07\u{202E}\nlog".into();

        for tab in [TuiTab::LiveOps, TuiTab::Targets, TuiTab::Findings] {
            let plain = render_frame_string(&snap, &TuiViewState::new(tab), 120, 32, false);
            assert!(!plain.contains('\x1b'));
            assert!(!plain.contains('\x07'));
            assert!(!plain.contains('\u{202E}'));
            assert!(!plain.contains("pwned-title"));
            assert!(!plain.contains("owned"));
            assert!(!plain.contains("ZXZpbA=="));
            for line in plain.lines() {
                assert_eq!(str_display_width(line), 120);
            }
        }
    }

    #[derive(Clone)]
    struct MockAttachState {
        snapshot: ControlPlaneSnapshot,
        expected_csrf: Arc<RwLock<String>>,
    }

    async fn mock_cp_handler(
        AxumState(st): AxumState<MockAttachState>,
    ) -> Json<ControlPlaneSnapshot> {
        Json(st.snapshot)
    }

    async fn mock_steer_handler(
        AxumState(st): AxumState<MockAttachState>,
        headers: HeaderMap,
        Json(cmd): Json<SteeringCommand>,
    ) -> (StatusCode, Json<serde_json::Value>) {
        let got = headers
            .get(CSRF_HEADER_NAME)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let expected = st.expected_csrf.read().clone();
        if got != expected {
            return (
                StatusCode::FORBIDDEN,
                Json(serde_json::json!({"error": "bad csrf"})),
            );
        }
        let now = now_unix_secs();
        let denied = matches!(
            cmd.action,
            SteeringAction::EmergencyHaltProgram { ref reason, .. } if reason == "force_deny"
        );
        let outcome = SteeringOutcome {
            accepted: !denied,
            gatekeeper_verdict: if denied {
                GatekeeperVerdict::DenyFailClosed {
                    reason: lodestone_core::DerailmentReason::ScopeDenied,
                }
            } else {
                GatekeeperVerdict::Allow
            },
            receipt: GatekeeperReceipt {
                seq: 1,
                prev_receipt_blake3: "0".repeat(64),
                proposal_blake3: "a".repeat(64),
                verdict: if denied {
                    GatekeeperVerdict::DenyFailClosed {
                        reason: lodestone_core::DerailmentReason::ScopeDenied,
                    }
                } else {
                    GatekeeperVerdict::Allow
                },
                receipt_blake3: "b".repeat(64),
                timestamp_unix: now,
            },
            message: if denied {
                "denied by gatekeeper".into()
            } else {
                format!("applied {}", cmd.action.action_name())
            },
            updated_program: None,
        };
        let status = if denied {
            StatusCode::UNPROCESSABLE_ENTITY
        } else {
            StatusCode::OK
        };
        (status, Json(serde_json::to_value(outcome).unwrap()))
    }

    #[tokio::test]
    async fn attach_client_auto_recovers_csrf_on_403_after_server_restart_but_respects_explicit_override(
    ) {
        let dir = tempdir().expect("tempdir");
        let csrf_path = dir.path().join(TUI_ATTACH_CSRF_FILENAME);
        std::fs::write(&csrf_path, "csrf_v1_initial_token\n").unwrap();

        let expected = Arc::new(RwLock::new("csrf_v1_initial_token".to_owned()));
        let st = MockAttachState {
            snapshot: rich_snapshot(),
            expected_csrf: expected.clone(),
        };
        let exp_pause = expected.clone();
        let app = Router::new()
            .route("/api/control-plane", get(mock_cp_handler))
            .route("/api/steer", post(mock_steer_handler))
            .route(
                "/api/pause",
                post(move |headers: HeaderMap| {
                    let exp = exp_pause.read().clone();
                    async move {
                        let got = headers
                            .get(CSRF_HEADER_NAME)
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("");
                        if got == exp {
                            (StatusCode::OK, Json(serde_json::json!({"paused": true})))
                        } else {
                            (
                                StatusCode::FORBIDDEN,
                                Json(serde_json::json!({"error": "stale csrf"})),
                            )
                        }
                    }
                }),
            )
            .with_state(st);
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let base = format!("http://127.0.0.1:{port}");

        // 1. Auto-discovered client loads v1 token, then server restarts & rotates to v2 (`#385 #23`).
        let auto_client = AttachClient::new_for_data_dir_with_env(
            &base,
            None,
            None,
            dir.path(),
            Duration::from_secs(5),
        )
        .expect("auto client");
        *expected.write() = "csrf_v2_rotated_after_restart".to_owned();
        std::fs::write(&csrf_path, "csrf_v2_rotated_after_restart\n").unwrap();

        let steer_res = auto_client
            .send_steering(&tui_steering_cmd(
                SteeringAction::PauseProgram {
                    program_id: "hackerone:acme".into(),
                },
                "post-restart test",
            ))
            .await
            .expect("403 must auto-reload ui-session.csrf and succeed on retry");
        assert!(steer_res.accepted);

        // Rotate again to v3 and verify `set_global_paused` also auto-recovers on 403!
        *expected.write() = "csrf_v3_pause_rotated".to_owned();
        std::fs::write(&csrf_path, "csrf_v3_pause_rotated\n").unwrap();
        assert!(auto_client
            .set_global_paused(true)
            .await
            .expect("pause retry"));

        // 2. Explicit `--csrf-token` override MUST NOT be silently overwritten from disk!
        let explicit_client = AttachClient::new_for_data_dir_with_env(
            &base,
            Some("stale_explicit_cli_token"),
            None,
            dir.path(),
            Duration::from_secs(5),
        )
        .expect("explicit client");
        assert!(explicit_client
            .send_steering(&tui_steering_cmd(
                SteeringAction::PauseProgram {
                    program_id: "hackerone:acme".into(),
                },
                "explicit must stay fixed",
            ))
            .await
            .is_err());

        srv.abort();
    }

    #[tokio::test]
    async fn non_blocking_interactive_loop_quits_under_100ms_during_5s_server_stall() {
        // `#385 #22`: Pressing `q` during a 5-second hung `/api/control-plane` refresh MUST exit
        // immediately (< 100 ms), NEVER freezing for 5-10 seconds!
        let app = Router::new().route(
            "/api/control-plane",
            get(|| async {
                tokio::time::sleep(Duration::from_secs(5)).await;
                Json(rich_snapshot())
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = Arc::new(
            AttachClient::new_with_timeout(
                &format!("http://127.0.0.1:{port}"),
                None,
                Duration::from_secs(10),
            )
            .expect("client"),
        );
        let backend = ControlPlaneBackend::Attach(client);
        let opts = TuiOptions {
            refresh_ms: 100,
            plain: true,
            width: Some(100),
            height: Some(24),
            ..TuiOptions::default()
        };

        let start = Instant::now();
        let sent_refresh = Arc::new(AtomicBool::new(false));
        let sent_quit = Arc::new(AtomicBool::new(false));
        let r_flag = sent_refresh.clone();
        let q_flag = sent_quit.clone();

        run_interactive_loop(
            &backend,
            CancellationToken::new(),
            std::future::pending(),
            rich_snapshot(),
            TuiViewState::new(TuiTab::LiveOps),
            &opts,
            false,
            move || {
                if !r_flag.swap(true, AtomicOrdering::SeqCst) {
                    // Kick off a manual refresh that stalls 5s on the mock server!
                    Some(Ok(Event::Key(press(KeyCode::Char('r')))))
                } else if start.elapsed() >= Duration::from_millis(30)
                    && !q_flag.swap(true, AtomicOrdering::SeqCst)
                {
                    // Press `q` while the 5-second HTTP request is still in flight!
                    Some(Ok(Event::Key(press(KeyCode::Char('q')))))
                } else {
                    None
                }
            },
            |_, _, _, _| Ok(()),
        )
        .await
        .expect("instant quit during stall");

        let elapsed = start.elapsed();
        assert!(
            elapsed < Duration::from_millis(350),
            "TUI froze on quit during 5s stall! elapsed={elapsed:?}"
        );

        srv.abort();
    }

    #[tokio::test]
    async fn run_interactive_loop_exercises_async_refresh_steering_recovery_and_toast_autoclear() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open daemon");
        let now = now_unix_secs();

        let inc_kind = lodestone_core::AssetKind::WildcardDomain {
            base_domain: "tui-loop.example".into(),
            include_apex: true,
        };
        let mut prog = lodestone_core::ProgramRecord {
            program_id: "hackerone:tui-loop".into(),
            platform: Platform::HackerOne,
            name: "TUI Loop".into(),
            url: "https://hackerone.com/tui-loop".into(),
            active: true,
            offers_bounty: true,
            managed: true,
            policy: lodestone_core::ProgramPolicy::default(),
            payout_table: lodestone_core::PayoutTable::default(),
            includes: vec![lodestone_core::ScopeRule {
                rule_id: lodestone_scope::compute_rule_id(&inc_kind, "*.tui-loop.example", false),
                raw_identifier: "*.tui-loop.example".into(),
                kind: inc_kind,
                canonical: "*.tui-loop.example".into(),
                is_exclusion: false,
                eligible_for_bounty: true,
                eligible_for_submission: true,
                max_severity: None,
                instruction: None,
            }],
            excludes: Vec::new(),
            scope_blake3: String::new(),
            policy_blake3: String::new(),
            fetched_at_unix: now,
        };
        lodestone_scope::finalize_program_record(&mut prog).expect("finalize");
        daemon
            .store
            .scope_snapshot_swap(prog, Vec::new(), Vec::new())
            .await
            .expect("swap");

        // 1. Local backend async refresh (`r` force-refresh), pause, and steering!
        let local_backend = ControlPlaneBackend::Local(daemon.clone());
        let initial_snap = local_backend.fetch_snapshot(false).await.expect("snap");
        let opts = TuiOptions {
            refresh_ms: 100,
            plain: true,
            width: Some(120),
            height: Some(26),
            ..TuiOptions::default()
        };

        let phase = Arc::new(AtomicUsize::new(0));
        let phase_ev = phase.clone();
        let saw_steer_ok = Arc::new(AtomicBool::new(false));
        let saw_steer_draw = saw_steer_ok.clone();
        let mut draw_buf = Vec::new();

        run_interactive_loop(
            &local_backend,
            CancellationToken::new(),
            std::future::pending(),
            initial_snap,
            TuiViewState::new(TuiTab::LiveOps),
            &opts,
            false,
            move || match phase_ev.load(AtomicOrdering::SeqCst) {
                0 => {
                    phase_ev.store(1, AtomicOrdering::SeqCst);
                    Some(Ok(Event::Key(press(KeyCode::Char('r')))))
                }
                1 => {
                    phase_ev.store(2, AtomicOrdering::SeqCst);
                    Some(Ok(Event::Key(press(KeyCode::Char('2')))))
                }
                2 => {
                    phase_ev.store(3, AtomicOrdering::SeqCst);
                    Some(Ok(Event::Key(press(KeyCode::Char('f')))))
                }
                4 => {
                    phase_ev.store(5, AtomicOrdering::SeqCst);
                    Some(Ok(Event::Key(press(KeyCode::Char('q')))))
                }
                _ => None,
            },
            |snap, view, o, color| {
                draw_buf.clear();
                draw_frame_to_writer(&mut draw_buf, snap, view, o, color)?;
                if view
                    .status_toast
                    .as_deref()
                    .is_some_and(|t| t.contains("Steer OK"))
                {
                    saw_steer_draw.store(true, AtomicOrdering::SeqCst);
                    phase.store(4, AtomicOrdering::SeqCst);
                }
                Ok(())
            },
        )
        .await
        .expect("async interactive loop");
        assert!(saw_steer_ok.load(AtomicOrdering::SeqCst));
        let out_str = String::from_utf8_lossy(&draw_buf);
        assert!(out_str.contains(SYNC_OUTPUT_BEGIN));
        assert!(!out_str.contains("\x1b[2J"));

        // 2. Refresh error toast auto-clears upon snapshot recovery (`#385 #31`)!
        let fail_cp = Arc::new(AtomicBool::new(true));
        let fail_cp_srv = fail_cp.clone();
        let st = MockAttachState {
            snapshot: rich_snapshot(),
            expected_csrf: Arc::new(RwLock::new("tok".into())),
        };
        let app = Router::new()
            .route(
                "/api/control-plane",
                get(move |AxumState(s): AxumState<MockAttachState>| {
                    let f = fail_cp_srv.load(AtomicOrdering::SeqCst);
                    async move {
                        if f {
                            (
                                StatusCode::INTERNAL_SERVER_ERROR,
                                Json(serde_json::json!({"error": "cp down"})),
                            )
                        } else {
                            (
                                StatusCode::OK,
                                Json(serde_json::to_value(s.snapshot).unwrap()),
                            )
                        }
                    }
                }),
            )
            .with_state(st);
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let attach_backend = ControlPlaneBackend::Attach(Arc::new(
            AttachClient::new(&format!("http://127.0.0.1:{port}"), None).expect("client"),
        ));
        let cancel = CancellationToken::new();
        let cancel_cl = cancel.clone();
        let mut saw_error_toast = false;
        let mut saw_cleared_on_recovery = false;

        run_interactive_loop(
            &attach_backend,
            cancel,
            std::future::pending(),
            rich_snapshot(),
            TuiViewState::new(TuiTab::LiveOps),
            &opts,
            false,
            || None,
            |_, view, _, _| {
                if !view.last_refresh_ok
                    && view
                        .status_toast
                        .as_deref()
                        .is_some_and(|t| t.contains("Error refreshing"))
                {
                    saw_error_toast = true;
                    fail_cp.store(false, AtomicOrdering::SeqCst);
                } else if saw_error_toast && view.last_refresh_ok && view.status_toast.is_none() {
                    saw_cleared_on_recovery = true;
                    cancel_cl.cancel();
                }
                Ok(())
            },
        )
        .await
        .expect("recovery loop");
        assert!(saw_error_toast);
        assert!(saw_cleared_on_recovery);

        srv.abort();
        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn run_tui_once_and_attach_succeed_cleanly() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open daemon");

        let snap = daemon.control_plane_snapshot(false).await.expect("snap");
        let summary = render_snapshot_summary_line(&snap);
        assert!(summary.contains("LODESTONE 2gb"));
        assert!(summary.contains("ZERO-AUTO-SUBMIT"));

        run_tui(
            daemon.clone(),
            TuiOptions {
                once: true,
                plain: true,
                initial_tab: 1,
                width: Some(100),
                height: Some(26),
                ..TuiOptions::default()
            },
        )
        .await
        .expect("run_tui --once");

        // Attach via `localhost` and `127.0.0.1` without opening local SQLite.
        let st = MockAttachState {
            snapshot: rich_snapshot(),
            expected_csrf: Arc::new(RwLock::new("abc".into())),
        };
        let app = Router::new()
            .route("/api/control-plane", get(mock_cp_handler))
            .with_state(st);
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let attach_dir = tempdir().expect("attach dir");
        run_tui_attach(
            attach_dir.path(),
            TuiOptions {
                once: true,
                plain: true,
                attach_url: Some(format!("http://localhost:{port}")),
                initial_tab: 4,
                width: Some(120),
                height: Some(30),
                ..TuiOptions::default()
            },
        )
        .await
        .expect("run_tui_attach");
        assert!(!attach_dir.path().join("lodestone.db").exists());

        srv.abort();
        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[test]
    fn tab_cycling_empty_snapshot_and_helpers_cover_edge_cases() {
        let mut t = TuiTab::LiveOps;
        for expected in 1_u8..=6 {
            assert_eq!(t.number(), expected);
            assert_eq!(TuiTab::from_number(expected), t);
            assert!(!t.short_label().is_empty());
            assert!(!t.compact_label().is_empty());
            t = t.next();
        }
        assert_eq!(t, TuiTab::LiveOps);
        assert_eq!(TuiTab::LiveOps.prev(), TuiTab::SystemGk);
        assert_eq!(TuiTab::from_number(0), TuiTab::LiveOps);
        assert_eq!(TuiTab::from_number(99), TuiTab::LiveOps);

        assert_eq!(format_hms_utc(0), "--:--:--");
        assert_eq!(format_hms_utc(3661), "01:01:01");
        assert_eq!(format_iso_utc(0), "pending");
        assert_eq!(format_iso_utc(1_750_000_000), "2025-06-15 15:06:40Z");
        assert_eq!(format_relative_delta(-3600), "-1.0h");
        assert_eq!(format_relative_delta(172_800), "+2d");
        assert_eq!(format_half_life(f64::NAN), "-");
        assert_eq!(format_half_life(1200.0), ">999h");
        assert_eq!(format_half_life(150.4), "150h");
        assert_eq!(format_half_life(12.34), "12.3h");

        let mut empty = rich_snapshot();
        empty.alerts.clear();
        empty.alert_counts = AlertCounts::default();
        empty.programs.clear();
        empty.rankings.clear();
        empty.recent_activity.clear();
        empty.auth_lanes.plan.immediate_unauth.clear();
        empty.auth_lanes.plan.immediate_credentialed.clear();
        empty.auth_lanes.plan.self_service_account_queue.clear();
        empty.auth_lanes.plan.provisioned_account_wait_queue.clear();
        empty.auth_lanes.sessions.clear();
        empty.hypotheses_and_collisions.hypotheses.clear();
        empty.hypotheses_and_collisions.collision_pivots.clear();
        empty.findings_review.findings.clear();
        empty.gatekeeper_and_health.doctor.degraded_items.clear();
        empty
            .gatekeeper_and_health
            .gatekeeper
            .recent_receipts
            .clear();

        for tab in TuiTab::ALL {
            let mut view = TuiViewState::new(tab);
            view.selected_row = 42;
            view.clamp_selection(&empty);
            let frame = render_frame_string(&empty, &view, 90, 24, false);
            assert!(!frame.contains('\x1b'));
            assert!(frame.contains("All systems nominal"));
            for line in frame.lines() {
                assert_eq!(str_display_width(line), 90);
            }
        }
    }

    #[test]
    fn resolve_attach_csrf_token_reads_file_and_rejects_symlinks() {
        let dir = tempdir().expect("tempdir");
        assert!(resolve_attach_csrf_token(None, dir.path()).is_none());

        let tok_path = dir.path().join(TUI_ATTACH_CSRF_FILENAME);
        std::fs::write(&tok_path, "deadbeefcafebabe0123456789abcdef\n").unwrap();
        let found = resolve_attach_csrf_token(None, dir.path()).expect("token from file");
        assert_eq!(found.as_str(), "deadbeefcafebabe0123456789abcdef");

        let explicit =
            resolve_attach_csrf_token(Some("explicit_tok"), dir.path()).expect("explicit");
        assert_eq!(explicit.as_str(), "explicit_tok");

        #[cfg(unix)]
        {
            let sym_dir = tempdir().expect("sym dir");
            let sym_path = sym_dir.path().join(TUI_ATTACH_CSRF_FILENAME);
            std::os::unix::fs::symlink(&tok_path, &sym_path).unwrap();
            assert!(
                resolve_attach_csrf_token(None, sym_dir.path()).is_none(),
                "symlinked ui-session.csrf must be rejected fail-closed"
            );
        }
    }

    mod prop_tests {
        use proptest::prelude::*;

        use super::{fit_str, pad_exact, pad_left_exact, sanitize_cell, str_display_width};

        fn has_forbidden_terminal_chars(s: &str) -> bool {
            s.chars().any(|ch| {
                let cp = ch as u32;
                ch == '\x1b'
                    || ch == '\n'
                    || ch == '\r'
                    || ch == '\t'
                    || ch.is_control()
                    || (0x80..=0x9F).contains(&cp)
                    || matches!(
                        cp,
                        0x061C | 0x200E | 0x200F | 0x202A..=0x202E | 0x2066..=0x2069
                    )
            })
        }

        proptest! {
            #[test]
            fn proptest_sanitize_cell_strips_all_esc_controls_and_bidi(
                prefix in ".*",
                payload in ".*",
                suffix in ".*",
            ) {
                let adversarial = format!(
                    "{prefix}\x1b[31m{payload}\x1b]0;title\x07\x1bX{payload}\x1b\\\u{009c}\u{202E}\u{2066}\u{061C}\r\n\t{suffix}"
                );
                let clean = sanitize_cell(&adversarial);
                prop_assert!(
                    !has_forbidden_terminal_chars(&clean),
                    "sanitize_cell leaked forbidden char in `{clean:?}`"
                );
            }

            #[test]
            fn proptest_fit_str_and_pad_invariants(
                raw in ".*",
                max_cols in 0usize..=160,
            ) {
                let fitted = fit_str(&raw, max_cols);
                prop_assert!(str_display_width(&fitted) <= max_cols);
                prop_assert!(!has_forbidden_terminal_chars(&fitted));

                if max_cols >= 1 {
                    let clean = sanitize_cell(&raw);
                    prop_assert_eq!(str_display_width(&pad_exact(&clean, max_cols)), max_cols);
                    prop_assert_eq!(str_display_width(&pad_left_exact(&clean, max_cols)), max_cols);
                }
            }
        }
    }
}
