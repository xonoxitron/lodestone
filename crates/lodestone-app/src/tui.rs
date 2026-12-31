//! Interactive Pure-Rust Terminal Control Console (`lodestone tui`).
//!
//! Powered by the shared [`crate::control_plane::ControlPlaneSnapshot`] contract and
//! `crossterm` (`#![forbid(unsafe_code)]`, zero `ratatui` bloat, CWE-150 ANSI-injection
//! immune):
//! - **Immediate Visual Clarity**: always-visible top status bar + immediate Critical/Warn
//!   alert banner with 1-key remediation hints + 6 clean box-drawing tabs mirroring `lodestone ui`.
//! - **Per-Bounty Live Steering**: pause/resume, unstick + requeue dead-letters, cycle focus
//!   mode, boost/pin Fast-Lane, dial policy-capped RPS, mark test accounts provisioned (`1`/`2`
//!   roles), force non-colliding pivot, and emergency halt—all gated by `BehavioralGatekeeper`.
//! - **Headless & Remote Modes**: `--once` / `--plain` deterministic single-frame output (no TTY
//!   required) and strict loopback-only `--attach http://127.0.0.1:<port>` client reading
//!   `GET /api/control-plane` and posting CSRF-authenticated `POST /api/steer`.
//! - **RAII Terminal Restoration**: an internal `TerminalGuard` unconditionally restores raw mode,
//!   alternate screen, and cursor visibility on `Drop`.

use std::fmt::Write as _;
use std::io::{self, Write as _};
use std::net::{Ipv6Addr, SocketAddr};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use crossterm::cursor::{Hide, MoveTo, Show};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, size as terminal_size, Clear, ClearType,
    EnterAlternateScreen, LeaveAlternateScreen,
};
use lodestone_core::{read_http_body_bounded, sanitize_ansi_cwe150, GatekeeperVerdict};
use lodestone_evidence::CollisionVerdict;
use lodestone_runner::BatchExecutionLane;
use lodestone_valuation::{
    ComplianceStressLevel, EigActionRanking, EigPlanDecision, EigPolicySummary, PolicyAnomalyKind,
    TestAccountTier, ZombieProgramVerdict,
};
use reqwest::header::{HeaderName, HeaderValue};
use reqwest::{Method, StatusCode, Url};
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

use crate::control_plane::{
    AlertSeverity, ControlPlaneSnapshot, ProgramControlRow, ProgramFocusMode, SteeringAction,
    SteeringCommand, SteeringOutcome,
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
    /// Optional loopback daemon UI URL (`http://127.0.0.1:8420`, `http://[::1]:8420`, or `http://localhost:8420`).
    pub attach_url: Option<String>,
    /// Optional explicit 256-bit hex CSRF token for `--attach` steering mutations.
    pub csrf_token: Option<String>,
    /// Initial active tab number (`1..=6`).
    pub initial_tab: u8,
    /// Optional fixed terminal column width override (auto-detected or `120` in `--once` mode).
    pub width: Option<u16>,
    /// Optional fixed terminal row height override (auto-detected or `36` in `--once` mode).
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

/// The 6 unified control-plane tabs mirrored identically across `lodestone tui` and `lodestone ui`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TuiTab {
    /// Tab 1: Overview KPIs & immediate actionable Alert Stream.
    #[default]
    OverviewAlerts = 1,
    /// Tab 2: Per-program live steering table & action drawer.
    ProgramsSteering = 2,
    /// Tab 3: EV + Rarity (`1–4x`) + Value-per-Step (`VoS`) + Whittle ranking queue.
    RankingsQueue = 3,
    /// Tab 4: 4-lane `BatchPartitionPlan` + test-account onboarding & non-secret sessions.
    AuthBatchLanes = 4,
    /// Tab 5: Human-review findings queue, prior-art collision pivots, hypotheses & chains.
    HypothesesCollisionsFindings = 5,
    /// Tab 6: `BehavioralGatekeeper` receipts, LeJEPA/Venn-Abers/CRC scorecard & `DependencyDoctor`.
    GatekeeperScorecardDoctor = 6,
}

impl TuiTab {
    /// All 6 tabs in canonical display order.
    pub const ALL: [Self; 6] = [
        Self::OverviewAlerts,
        Self::ProgramsSteering,
        Self::RankingsQueue,
        Self::AuthBatchLanes,
        Self::HypothesesCollisionsFindings,
        Self::GatekeeperScorecardDoctor,
    ];

    /// Converts a 1-based tab index (`1..=6`) to a [`TuiTab`] (clamped safely to `1..=6`).
    #[must_use]
    pub const fn from_number(num: u8) -> Self {
        match num {
            2 => Self::ProgramsSteering,
            3 => Self::RankingsQueue,
            4 => Self::AuthBatchLanes,
            5 => Self::HypothesesCollisionsFindings,
            6 => Self::GatekeeperScorecardDoctor,
            _ => Self::OverviewAlerts,
        }
    }

    /// Returns the 1-based tab index (`1..=6`).
    #[must_use]
    pub const fn number(self) -> u8 {
        self as u8
    }

    /// Short label shown in the top tab bar.
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::OverviewAlerts => "Overview",
            Self::ProgramsSteering => "Programs/Steer",
            Self::RankingsQueue => "EV/Rarity/VoS",
            Self::AuthBatchLanes => "Auth/Batch",
            Self::HypothesesCollisionsFindings => "Findings/Pivots",
            Self::GatekeeperScorecardDoctor => "Gatekeeper/AI/Deps",
        }
    }

    /// Advances circularly to the next tab (`1 -> 2 -> ... -> 6 -> 1`).
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::OverviewAlerts => Self::ProgramsSteering,
            Self::ProgramsSteering => Self::RankingsQueue,
            Self::RankingsQueue => Self::AuthBatchLanes,
            Self::AuthBatchLanes => Self::HypothesesCollisionsFindings,
            Self::HypothesesCollisionsFindings => Self::GatekeeperScorecardDoctor,
            Self::GatekeeperScorecardDoctor => Self::OverviewAlerts,
        }
    }

    /// Steps circularly to the previous tab (`1 -> 6 -> ... -> 2 -> 1`).
    #[must_use]
    pub const fn prev(self) -> Self {
        match self {
            Self::OverviewAlerts => Self::GatekeeperScorecardDoctor,
            Self::ProgramsSteering => Self::OverviewAlerts,
            Self::RankingsQueue => Self::ProgramsSteering,
            Self::AuthBatchLanes => Self::RankingsQueue,
            Self::HypothesesCollisionsFindings => Self::AuthBatchLanes,
            Self::GatekeeperScorecardDoctor => Self::HypothesesCollisionsFindings,
        }
    }
}

/// Interactive client-side view state (tab, cursor, overlays, toast feedback, attach mode).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TuiViewState {
    /// Currently visible tab.
    pub active_tab: TuiTab,
    /// Zero-based selected row index within the active tab's primary table.
    pub selected_row: usize,
    /// Whether the keybinding help overlay is visible (`?`).
    pub show_help: bool,
    /// Whether the interactive steering action drawer is expanded (`s`).
    pub show_steer_drawer: bool,
    /// Transient operator feedback toast (steering receipt or error).
    pub status_toast: Option<String>,
    /// Attached loopback endpoint URL when running in `--attach` mode.
    pub attached_endpoint: Option<String>,
    /// `true` when attached without a valid CSRF token (mutations disabled cleanly).
    pub read_only_attach: bool,
    /// `true` if the most recent snapshot refresh succeeded.
    pub last_refresh_ok: bool,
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
            attached_endpoint: None,
            read_only_attach: false,
            last_refresh_ok: true,
        }
    }

    /// Clamps `selected_row` cleanly against the active tab's current item count.
    pub fn clamp_selection(&mut self, snapshot: &ControlPlaneSnapshot) {
        let len = active_tab_row_count(self.active_tab, snapshot);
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
    /// Trigger an immediate control-plane snapshot refresh.
    Refresh,
    /// Exit the interactive console cleanly.
    Quit,
    /// Toggle global daemon pause/resume.
    ToggleGlobalPause,
    /// Submit a `BehavioralGatekeeper`-checked per-bounty [`SteeringCommand`].
    ExecuteSteering(SteeringCommand),
}

/// Returns the number of navigable rows in `tab` for `snapshot`.
#[must_use]
pub fn active_tab_row_count(tab: TuiTab, snapshot: &ControlPlaneSnapshot) -> usize {
    match tab {
        TuiTab::OverviewAlerts => snapshot.alerts.len(),
        TuiTab::ProgramsSteering => snapshot.programs.len(),
        TuiTab::RankingsQueue => snapshot.rankings.len(),
        TuiTab::AuthBatchLanes => snapshot
            .auth_lanes
            .plan
            .self_service_account_queue
            .len()
            .saturating_add(
                snapshot
                    .auth_lanes
                    .plan
                    .provisioned_account_wait_queue
                    .len(),
            ),
        TuiTab::HypothesesCollisionsFindings => {
            if !snapshot
                .hypotheses_and_collisions
                .collision_pivots
                .is_empty()
            {
                snapshot.hypotheses_and_collisions.collision_pivots.len()
            } else {
                snapshot.findings_review.findings.len()
            }
        }
        TuiTab::GatekeeperScorecardDoctor => snapshot
            .gatekeeper_and_health
            .doctor
            .degraded_items
            .len()
            .max(
                snapshot
                    .gatekeeper_and_health
                    .gatekeeper
                    .recent_receipts
                    .len(),
            ),
    }
}

/// Pure, deterministic keybinding state machine translating a [`KeyEvent`] into a [`TuiKeyIntent`].
///
/// Ignores non-`Press` events (such as key-release notifications) so actions never double-fire.
pub fn handle_key_event(
    view: &mut TuiViewState,
    snapshot: &ControlPlaneSnapshot,
    key: KeyEvent,
) -> TuiKeyIntent {
    if key.kind != KeyEventKind::Press {
        return TuiKeyIntent::Noop;
    }

    if key.modifiers.contains(KeyModifiers::CONTROL)
        && matches!(key.code, KeyCode::Char('c') | KeyCode::Char('C'))
    {
        return TuiKeyIntent::Quit;
    }

    match key.code {
        KeyCode::Char('q') | KeyCode::Char('Q') => TuiKeyIntent::Quit,
        KeyCode::Char('?') => {
            view.show_help = !view.show_help;
            TuiKeyIntent::Redraw
        }
        KeyCode::Esc => {
            if view.show_help || view.show_steer_drawer {
                view.show_help = false;
                view.show_steer_drawer = false;
                TuiKeyIntent::Redraw
            } else {
                TuiKeyIntent::Noop
            }
        }
        KeyCode::Char('1') => switch_tab(view, snapshot, TuiTab::OverviewAlerts),
        KeyCode::Char('2') => switch_tab(view, snapshot, TuiTab::ProgramsSteering),
        KeyCode::Char('3') => switch_tab(view, snapshot, TuiTab::RankingsQueue),
        KeyCode::Char('4') => switch_tab(view, snapshot, TuiTab::AuthBatchLanes),
        KeyCode::Char('5') => switch_tab(view, snapshot, TuiTab::HypothesesCollisionsFindings),
        KeyCode::Char('6') => switch_tab(view, snapshot, TuiTab::GatekeeperScorecardDoctor),
        KeyCode::Tab => switch_tab(view, snapshot, view.active_tab.next()),
        KeyCode::BackTab => switch_tab(view, snapshot, view.active_tab.prev()),
        KeyCode::Char('j') | KeyCode::Down => {
            let len = active_tab_row_count(view.active_tab, snapshot);
            if len > 0 {
                view.selected_row = (view.selected_row + 1).min(len - 1);
                TuiKeyIntent::Redraw
            } else {
                TuiKeyIntent::Noop
            }
        }
        KeyCode::Char('k') | KeyCode::Up => {
            if view.selected_row > 0 {
                view.selected_row -= 1;
                TuiKeyIntent::Redraw
            } else {
                TuiKeyIntent::Noop
            }
        }
        KeyCode::Char('r') | KeyCode::Char('R') => {
            view.status_toast = Some("Refreshing control-plane snapshot...".into());
            TuiKeyIntent::Refresh
        }
        KeyCode::Char('s') | KeyCode::Char('S') => {
            view.show_steer_drawer = !view.show_steer_drawer;
            TuiKeyIntent::Redraw
        }
        KeyCode::Char('p') | KeyCode::Char('P') => build_pause_intent(view, snapshot),
        KeyCode::Char('u') | KeyCode::Char('U') => build_unstick_intent(view, snapshot),
        KeyCode::Char('f') | KeyCode::Char('F') => build_focus_cycle_intent(view, snapshot),
        KeyCode::Char('b') | KeyCode::Char('B') => build_boost_intent(view, snapshot),
        KeyCode::Char('d') => build_rps_dial_intent(view, snapshot, 0.5),
        KeyCode::Char('D') => build_rps_dial_intent(view, snapshot, 1.5),
        KeyCode::Char('a') | KeyCode::Char('A') => build_accounts_intent(view, snapshot),
        KeyCode::Char('v') | KeyCode::Char('V') => build_pivot_intent(view, snapshot),
        KeyCode::Char('x') | KeyCode::Char('X') => build_emergency_halt_intent(view, snapshot),
        KeyCode::Enter => build_enter_intent(view, snapshot),
        _ => TuiKeyIntent::Noop,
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
    view.clamp_selection(snapshot);
    TuiKeyIntent::Redraw
}

fn selected_program<'a>(
    view: &TuiViewState,
    snapshot: &'a ControlPlaneSnapshot,
) -> Option<&'a ProgramControlRow> {
    if snapshot.programs.is_empty() {
        return None;
    }
    match view.active_tab {
        TuiTab::ProgramsSteering => snapshot
            .programs
            .get(view.selected_row)
            .or_else(|| snapshot.programs.first()),
        TuiTab::OverviewAlerts => snapshot
            .alerts
            .get(view.selected_row)
            .and_then(|a| a.program_id.as_deref())
            .and_then(|pid| snapshot.programs.iter().find(|p| p.program_id == pid))
            .or_else(|| snapshot.programs.first()),
        TuiTab::RankingsQueue => snapshot
            .rankings
            .get(view.selected_row)
            .and_then(|r| {
                snapshot
                    .programs
                    .iter()
                    .find(|p| p.program_id == r.entry.program_id)
            })
            .or_else(|| snapshot.programs.first()),
        _ => snapshot.programs.first(),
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
    if view.active_tab == TuiTab::OverviewAlerts {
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
        TuiKeyIntent::ToggleGlobalPause
    }
}

fn build_unstick_intent(view: &mut TuiViewState, snapshot: &ControlPlaneSnapshot) -> TuiKeyIntent {
    let target_pid = if view.active_tab == TuiTab::OverviewAlerts {
        snapshot
            .alerts
            .get(view.selected_row)
            .and_then(|a| a.program_id.clone())
            .or_else(|| {
                snapshot
                    .programs
                    .iter()
                    .find(|p| p.dead_letter_count > 0 || p.backoff_count > 0)
                    .map(|p| p.program_id.clone())
            })
            .or_else(|| snapshot.programs.first().map(|p| p.program_id.clone()))
    } else {
        selected_program(view, snapshot).map(|p| p.program_id.clone())
    };
    if let Some(program_id) = target_pid {
        TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
            SteeringAction::UnstickProgram {
                program_id,
                requeue_dead_letters: true,
                reset_backoff: true,
            },
            "TUI unstick dead-letters and reset backoff",
        ))
    } else {
        view.status_toast = Some("No program available to unstick.".into());
        TuiKeyIntent::Redraw
    }
}

fn build_focus_cycle_intent(
    view: &mut TuiViewState,
    snapshot: &ControlPlaneSnapshot,
) -> TuiKeyIntent {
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
        view.status_toast = Some("No program available to switch focus mode.".into());
        TuiKeyIntent::Redraw
    }
}

fn build_boost_intent(view: &mut TuiViewState, snapshot: &ControlPlaneSnapshot) -> TuiKeyIntent {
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
        view.status_toast = Some("No program available to boost.".into());
        TuiKeyIntent::Redraw
    }
}

fn build_rps_dial_intent(
    view: &mut TuiViewState,
    snapshot: &ControlPlaneSnapshot,
    factor: f64,
) -> TuiKeyIntent {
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
        view.status_toast = Some("No program available to adjust RPS cap.".into());
        TuiKeyIntent::Redraw
    }
}

fn build_accounts_intent(view: &mut TuiViewState, snapshot: &ControlPlaneSnapshot) -> TuiKeyIntent {
    // Prefer the selected onboarding item when on Tab 4.
    let onboarding_selected = {
        let plan = &snapshot.auth_lanes.plan;
        let combined: Vec<_> = plan
            .self_service_account_queue
            .iter()
            .chain(plan.provisioned_account_wait_queue.iter())
            .collect();
        if view.active_tab == TuiTab::AuthBatchLanes {
            combined.get(view.selected_row).copied()
        } else {
            combined.first().copied()
        }
    };

    if view.active_tab == TuiTab::AuthBatchLanes {
        if let Some(item) = onboarding_selected {
            let roles = item.accounts_needed.clamp(1, 2);
            return TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
                SteeringAction::MarkTestAccountsProvisioned {
                    program_id: item.program_id.clone(),
                    asset_canonical: Some(item.asset_canonical.clone()),
                    role_count: roles,
                    role_labels: default_roles_vec(roles),
                    expires_at_unix: None,
                },
                "TUI mark test accounts provisioned from Auth/Batch lane",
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
    } else if let Some(item) = onboarding_selected {
        let roles = item.accounts_needed.clamp(1, 2);
        TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
            SteeringAction::MarkTestAccountsProvisioned {
                program_id: item.program_id.clone(),
                asset_canonical: Some(item.asset_canonical.clone()),
                role_count: roles,
                role_labels: default_roles_vec(roles),
                expires_at_unix: None,
            },
            "TUI mark test accounts provisioned",
        ))
    } else {
        view.status_toast = Some("No program or onboarding item available.".into());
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
    let pivots = &snapshot.hypotheses_and_collisions.collision_pivots;
    let chosen = if view.active_tab == TuiTab::HypothesesCollisionsFindings {
        pivots.get(view.selected_row).or_else(|| pivots.first())
    } else {
        pivots.first()
    };
    if let Some(item) = chosen {
        TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
            SteeringAction::ForceNonCollidingPivot {
                program_id: item.program_id.clone(),
                source_id: item.source_id.clone(),
            },
            "TUI force non-colliding pivot",
        ))
    } else {
        view.status_toast = Some("No colliding finding/hypothesis pivot ready.".into());
        TuiKeyIntent::Redraw
    }
}

fn build_emergency_halt_intent(
    view: &mut TuiViewState,
    snapshot: &ControlPlaneSnapshot,
) -> TuiKeyIntent {
    if let Some(prog) = selected_program(view, snapshot) {
        TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
            SteeringAction::EmergencyHaltProgram {
                program_id: prog.program_id.clone(),
                reason: "Operator emergency halt via TUI".into(),
            },
            "TUI emergency halt program",
        ))
    } else {
        view.status_toast = Some("No program available to halt.".into());
        TuiKeyIntent::Redraw
    }
}

fn build_enter_intent(view: &mut TuiViewState, snapshot: &ControlPlaneSnapshot) -> TuiKeyIntent {
    if view.active_tab == TuiTab::OverviewAlerts {
        if let Some(alert) = snapshot.alerts.get(view.selected_row) {
            if let Some(rem) = &alert.remediation {
                if let Some(action) = &rem.steering_action {
                    return TuiKeyIntent::ExecuteSteering(tui_steering_cmd(
                        action.clone(),
                        &format!("TUI alert remediation: {}", alert.id),
                    ));
                }
                if let Some(hint) = rem.key_hint.as_deref() {
                    if hint.eq_ignore_ascii_case("p") {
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

/// Pure, deterministic frame renderer producing the full 6-tab LODESTONE TUI frame as a string.
///
/// - When `ansi_color == false` (`--plain`), emits **zero** `\x1b` escape bytes.
/// - Adapts cleanly across widths `80..=240` (and clamps safely down to `60` without underflow).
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
    let cols = usize::from(width.clamp(60, 240));
    let rows = usize::from(height.clamp(16, 120));
    let inner_w = cols.saturating_sub(2);
    let mut lines: Vec<String> = Vec::with_capacity(rows);

    // 1. Top border + Persistent Status Strip
    lines.push(box_top(inner_w, ansi_color));
    lines.push(render_top_status_line(snapshot, view, inner_w, ansi_color));
    lines.push(render_top_alert_banner(snapshot, inner_w, ansi_color));
    lines.push(box_sep(inner_w, ansi_color));
    lines.push(render_tab_bar(view.active_tab, inner_w, ansi_color));
    lines.push(box_sep(inner_w, ansi_color));

    // Reserve 3 lines for bottom separator + footer/toast + bottom border (plus optional drawer).
    let footer_lines = if view.status_toast.is_some() { 4 } else { 3 };
    let body_budget = rows.saturating_sub(lines.len() + footer_lines).max(6);

    if view.show_help {
        lines.extend(render_help_overlay(inner_w, body_budget, ansi_color));
    } else {
        let mut body = match view.active_tab {
            TuiTab::OverviewAlerts => {
                render_tab_overview(snapshot, view, inner_w, body_budget, ansi_color)
            }
            TuiTab::ProgramsSteering => {
                render_tab_programs(snapshot, view, inner_w, body_budget, ansi_color)
            }
            TuiTab::RankingsQueue => {
                render_tab_rankings(snapshot, view, inner_w, body_budget, ansi_color)
            }
            TuiTab::AuthBatchLanes => {
                render_tab_auth_lanes(snapshot, view, inner_w, body_budget, ansi_color)
            }
            TuiTab::HypothesesCollisionsFindings => {
                render_tab_findings_pivots(snapshot, view, inner_w, body_budget, ansi_color)
            }
            TuiTab::GatekeeperScorecardDoctor => {
                render_tab_gatekeeper_doctor(snapshot, view, inner_w, body_budget, ansi_color)
            }
        };
        while body.len() < body_budget {
            body.push(box_row(inner_w, "", "", ansi_color));
        }
        body.truncate(body_budget);
        lines.extend(body);
    }

    // Footer + optional toast + bottom border
    lines.push(box_sep(inner_w, ansi_color));
    if let Some(toast) = &view.status_toast {
        let clean_toast = sanitize_cell(toast);
        let style = if clean_toast.contains("DENIED") || clean_toast.contains("Error") {
            ANSI_RED_BOLD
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
    let footer = if inner_w >= 112 {
        " [1-6]Tabs [j/k]Nav [s]Steer [p]Pause [u]Unstick [f]Focus [b]Boost [a]Accts [v]Pivot [r]Refresh [?]Help [q]Quit"
    } else {
        " [1-6]Tabs [j/k]Nav [s]Steer [p]Pause [u]Unstk [r]Refr [?]Help [q]Quit"
    };
    lines.push(box_row(inner_w, footer, ANSI_DIM, ansi_color));
    lines.push(box_bottom(inner_w, ansi_color));

    let mut out = String::with_capacity(lines.len() * (cols + 16));
    for (idx, line) in lines.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(line);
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
    let state_label = match (snapshot.meta.paused, view.last_refresh_ok) {
        (true, true) => "PAUSED",
        (true, false) => "PAUSED(STALE)",
        (false, true) => "ACTIVE",
        (false, false) => "ACTIVE(STALE)",
    };
    let gk_label = if gk_trip { "TRIP" } else { "OK" };
    let mode_full = match (&view.attached_endpoint, view.read_only_attach) {
        (Some(url), true) => Some(format!("ATTACH(RO):{}", sanitize_cell(url))),
        (Some(url), false) => Some(format!("ATTACH:{}", sanitize_cell(url))),
        (None, _) if snapshot.meta.read_only => Some("LOCAL(RO)".to_owned()),
        (None, _) => None,
    };
    let mode_short = match (&view.attached_endpoint, view.read_only_attach) {
        (Some(_), true) => Some("ATTACH(RO)"),
        (Some(_), false) => Some("ATTACH"),
        (None, _) if snapshot.meta.read_only => Some("LOCAL(RO)"),
        (None, _) => None,
    };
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
    } else if inner_w >= 132 {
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
    } else if inner_w >= 104 {
        if let Some(ref badge) = mode_full {
            format!(
                " LODESTONE {} {}/{}|{}|RAM {:.0}%|C:{} W:{}|GK:{}|{}|ZERO-AUTO-SUBMIT",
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
    } else if let Some(badge) = mode_short {
        format!(
            " LODESTONE {} {}/{}|{}|{:.0}%|C:{}W:{}|GK:{}|{}|ZERO-AUTO-SUBMIT",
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
            " LODESTONE {} {}/{}|{}|RAM {:.0}%|C:{} W:{}|GK:{}|ZERO-AUTO-SUBMIT",
            sanitize_cell(&snapshot.meta.profile),
            snapshot.meta.shard_index,
            snapshot.meta.shard_total,
            state_label,
            snapshot.watchdog.usage_pct,
            snapshot.alert_counts.critical,
            snapshot.alert_counts.warn,
            gk_label,
        )
    };
    let style = if snapshot.alert_counts.critical > 0 || gk_trip {
        ANSI_RED_BOLD
    } else if snapshot.meta.paused
        || snapshot.alert_counts.warn > 0
        || snapshot.watchdog.pressure != MemoryPressureLevel::Normal
    {
        ANSI_YELLOW
    } else {
        ANSI_CYAN_BOLD
    };
    box_row(inner_w, &line, style, ansi_color)
}

fn render_top_alert_banner(
    snapshot: &ControlPlaneSnapshot,
    inner_w: usize,
    ansi_color: bool,
) -> String {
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
                let k = r.key_hint.as_deref().unwrap_or("Enter");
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

fn render_tab_bar(active: TuiTab, inner_w: usize, ansi_color: bool) -> String {
    let mut plain = String::from(" ");
    let compact = inner_w < 114;
    for tab in TuiTab::ALL {
        let marker = if tab == active { "*" } else { " " };
        let label = if compact {
            match tab {
                TuiTab::OverviewAlerts => "Over",
                TuiTab::ProgramsSteering => "Steer",
                TuiTab::RankingsQueue => "Rank",
                TuiTab::AuthBatchLanes => "Auth",
                TuiTab::HypothesesCollisionsFindings => "Find",
                TuiTab::GatekeeperScorecardDoctor => "Gate/AI",
            }
        } else {
            tab.short_label()
        };
        let sep = if compact { " " } else { "  " };
        let _ = write!(plain, "{marker}[{}]{label}{sep}", tab.number());
    }
    box_row(inner_w, &plain, ANSI_WHITE_BOLD, ansi_color)
}

fn render_tab_overview(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    inner_w: usize,
    budget: usize,
    ansi_color: bool,
) -> Vec<String> {
    let mut out = Vec::with_capacity(budget);
    let ov = &snapshot.overview;
    let wq = &ov.work_queue;
    out.push(box_row(
        inner_w,
        " OVERVIEW KPIs & IMMEDIATE ACTIONABLE ALERT STREAM",
        ANSI_CYAN_BOLD,
        ansi_color,
    ));
    out.push(box_row(
        inner_w,
        &format!(
            " Programs: {}/{} active ({} paused) | Queue: Q:{} Run:{} Backoff:{} Dead:{} Done:{} | Chaos: {} progs ({} hashes)",
            ov.programs_active,
            ov.programs_total,
            ov.programs_paused,
            wq.queued,
            wq.leased_or_running,
            wq.paused_backoff,
            wq.dead_letter,
            wq.completed,
            ov.chaos.tracked_programs,
            ov.chaos.total_tracked_hashes,
        ),
        "",
        ansi_color,
    ));
    out.push(box_row(
        inner_w,
        &format!(
            " Pending Review: {} | STADS Pod-Hours Saved: {:.2}h | Tarpit Blocks: {} | RAM: {:.1}% ({:?}) | WAL Truncated: {}",
            ov.findings_pending_review,
            ov.pod_hours_saved,
            ov.tarpit_blocks,
            snapshot.watchdog.usage_pct,
            snapshot.watchdog.pressure,
            snapshot.watchdog.wal_truncated,
        ),
        "",
        ansi_color,
    ));
    let fr = &snapshot.frontiers;
    let fdr_disc = fr
        .fdr_certificate
        .as_ref()
        .map_or(0, |cert| cert.discovered_count);
    let stress_adv = fr.compliance_stress.active_advisories.len();
    let has_throttle_stress = fr
        .compliance_stress
        .active_advisories
        .iter()
        .any(|adv| adv.level == ComplianceStressLevel::ThrottleRequired);
    let sota_kpi = if inner_w >= 112 {
        format!(
            " SOTA Frontiers: ZombieSLAs:{} | PostureReg:{}(BF:{}) | BlastOpps:{} | SelfDupsSaved:{} | e-BH Disc:{} | StressAdv:{}",
            fr.race_summary.zombie_program_count,
            fr.posture_regressions.total_regressions_detected,
            fr.posture_regressions.total_boiling_frog_alerts,
            fr.blast_radius.top_opportunities.len(),
            fr.shapley_clusters.total_self_duplicates_prevented,
            fdr_disc,
            stress_adv,
        )
    } else {
        format!(
            " SOTA: Zombie:{} | Reg:{}(BF:{}) | Blast:{} | DupSaved:{} | e-BH:{} | Stress:{}",
            fr.race_summary.zombie_program_count,
            fr.posture_regressions.total_regressions_detected,
            fr.posture_regressions.total_boiling_frog_alerts,
            fr.blast_radius.top_opportunities.len(),
            fr.shapley_clusters.total_self_duplicates_prevented,
            fdr_disc,
            stress_adv,
        )
    };
    let sota_style = if has_throttle_stress || fr.posture_regressions.total_boiling_frog_alerts > 0
    {
        ANSI_RED_BOLD
    } else if fr.race_summary.zombie_program_count > 0
        || fr.posture_regressions.total_regressions_detected > 0
        || stress_adv > 0
    {
        ANSI_YELLOW
    } else if !fr.blast_radius.top_opportunities.is_empty()
        || fr.shapley_clusters.total_self_duplicates_prevented > 0
        || fdr_disc > 0
    {
        ANSI_CYAN_BOLD
    } else {
        ANSI_DIM
    };
    out.push(box_row(inner_w, &sota_kpi, sota_style, ansi_color));
    out.push(box_sep(inner_w, ansi_color));

    let hdr = format_alert_columns(
        inner_w,
        "SEV",
        "KIND",
        "PROGRAM",
        "HEADLINE",
        "1-KEY ACTION",
        false,
    );
    out.push(box_row(inner_w, &hdr, ANSI_BOLD, ansi_color));

    if snapshot.alerts.is_empty() {
        out.push(box_row(
            inner_w,
            "   (no active alerts — press [r] to refresh or [2] to inspect programs)",
            ANSI_GREEN,
            ansi_color,
        ));
        return out;
    }

    let detail_reserve = 2;
    let table_rows = budget.saturating_sub(out.len() + detail_reserve).max(1);
    let (start, end) = scroll_window(view.selected_row, snapshot.alerts.len(), table_rows);
    for (idx, alert) in snapshot.alerts[start..end].iter().enumerate() {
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
                let k = r.key_hint.as_deref().unwrap_or("-");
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

    if let Some(sel) = snapshot.alerts.get(view.selected_row) {
        if out.len() + 2 <= budget {
            out.push(box_sep(inner_w, ansi_color));
            let cli_hint = sel
                .remediation
                .as_ref()
                .and_then(|r| r.cli_hint.as_deref())
                .map(|h| format!(" | CLI: {}", sanitize_cell(h)))
                .unwrap_or_default();
            out.push(box_row(
                inner_w,
                &format!(
                    " Detail: {}{cli_hint} (press [Enter] to apply remediation)",
                    sanitize_cell(&sel.detail)
                ),
                ANSI_DIM,
                ansi_color,
            ));
        }
    }
    out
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
    let fixed = 2 + 5 + 16 + 16 + 22 + 5;
    let title_w = inner_w.saturating_sub(fixed).max(12);
    format!(
        "{prefix} {:<4} {:<15} {:<15} {:<title_w$} {}",
        fit_str(sev, 4),
        fit_str(kind, 15),
        fit_str(program, 15),
        fit_str(title, title_w),
        fit_str(action, 22),
    )
}

fn render_tab_programs(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    inner_w: usize,
    budget: usize,
    ansi_color: bool,
) -> Vec<String> {
    let mut out = Vec::with_capacity(budget);
    let race = &snapshot.frontiers.race_summary;
    out.push(box_row(
        inner_w,
        " PER-BOUNTY LIVE STEERING (All Mutations BehavioralGatekeeper-Gated & Audited)",
        ANSI_CYAN_BOLD,
        ansi_color,
    ));
    let min_hl = race
        .shortest_half_life_hours
        .map_or_else(|| "-".to_owned(), format_half_life);
    let max_crowd = finite_or(race.max_crowd_intensity, 0.0);
    let zombie_note = race
        .zombie_alerts
        .first()
        .map(|z| {
            format!(
                " | Alert: {} ({}, L_sla={:.2})",
                fit_str(&z.program_id, 18),
                short_zombie_tag(z.verdict),
                finite_or(z.sla_liquidity_factor, 0.0),
            )
        })
        .unwrap_or_default();
    let has_zombie = race
        .zombie_alerts
        .iter()
        .any(|z| z.verdict == ZombieProgramVerdict::ZombieUnresponsive);
    let race_style = if has_zombie {
        ANSI_RED_BOLD
    } else if race.zombie_program_count > 0 {
        ANSI_YELLOW
    } else if race.programs_evaluated > 0 {
        ANSI_GREEN
    } else {
        ANSI_DIM
    };
    out.push(box_row(
        inner_w,
        &format!(
            " Race/SLA: Eval:{} | MinHalfLife:{} | MaxCrowd:{:.2}/h | ZombieSLAs:{}{zombie_note}",
            race.programs_evaluated, min_hl, max_crowd, race.zombie_program_count,
        ),
        race_style,
        ansi_color,
    ));

    let show_race_col = inner_w >= 96;
    let hdr = format_program_columns(
        inner_w,
        "PROGRAM",
        "STATE",
        "FOCUS",
        "BOOST",
        "RPS/CAP",
        "Q/B/D",
        "ROLES",
        if show_race_col { Some("HL/SLA") } else { None },
        "EV $/ps",
        false,
    );
    out.push(box_row(inner_w, &hdr, ANSI_BOLD, ansi_color));

    let drawer_lines = if view.show_steer_drawer { 5 } else { 2 };
    let table_rows = budget.saturating_sub(out.len() + drawer_lines).max(1);

    if snapshot.programs.is_empty() {
        out.push(box_row(
            inner_w,
            "   (no programs loaded yet — run `lodestone scope sync` or `lodestone demo`)",
            ANSI_DIM,
            ansi_color,
        ));
    } else {
        let (start, end) = scroll_window(view.selected_row, snapshot.programs.len(), table_rows);
        for (idx, p) in snapshot.programs[start..end].iter().enumerate() {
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
            let rps = format!("{:.1}/{:.1}", p.effective_rps_cap, p.policy_max_rps);
            let qbd = format!(
                "{}/{}/{}",
                p.queued_count, p.backoff_count, p.dead_letter_count
            );
            let roles = format!("{}R", p.available_role_count);
            let ev = format!("{:.2}", p.top_ev_per_pod_sec);
            let prog_race = race
                .assessments
                .iter()
                .find(|a| a.program_id == p.program_id);
            let prog_zombie = race
                .zombie_alerts
                .iter()
                .find(|z| z.program_id == p.program_id);
            let race_cell = if let Some(a) = prog_race {
                format!(
                    "{}/{}",
                    format_half_life(a.first_mover_half_life_hours),
                    short_zombie_tag(a.liquidity.verdict),
                )
            } else if let Some(z) = prog_zombie {
                format!("-/{}", short_zombie_tag(z.verdict))
            } else {
                "-".to_owned()
            };
            let is_zombie_row = prog_race
                .is_some_and(|a| a.liquidity.verdict == ZombieProgramVerdict::ZombieUnresponsive)
                || prog_zombie
                    .is_some_and(|z| z.verdict == ZombieProgramVerdict::ZombieUnresponsive);
            let is_slow_row = prog_race
                .is_some_and(|a| a.liquidity.verdict == ZombieProgramVerdict::SlowSlaDegraded)
                || prog_zombie.is_some_and(|z| z.verdict == ZombieProgramVerdict::SlowSlaDegraded);
            let row = format_program_columns(
                inner_w,
                &p.program_id,
                state,
                short_focus(p.focus_mode),
                &boost,
                &rps,
                &qbd,
                &roles,
                if show_race_col {
                    Some(race_cell.as_str())
                } else {
                    None
                },
                &ev,
                selected,
            );
            let style = if selected {
                ANSI_SEL_BG
            } else if p.emergency_halted || p.dead_letter_count >= 3 || is_zombie_row {
                ANSI_RED_BOLD
            } else if p.paused
                || p.dead_letter_count > 0
                || p.waf_throttled_hosts > 0
                || is_slow_row
            {
                ANSI_YELLOW
            } else {
                ""
            };
            out.push(box_row(inner_w, &row, style, ansi_color));
        }
    }

    if out.len() + 2 <= budget {
        out.push(box_sep(inner_w, ansi_color));
        if let Some(sel) = selected_program(view, snapshot) {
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
                        " STEERING DRAWER [{}]: bounty={} muted={} waf_throttled={} halt_reason={}{sel_race_note}",
                        sanitize_cell(&sel.program_id),
                        sel.offers_bounty,
                        sel.muted_asset_count,
                        sel.waf_throttled_hosts,
                        sel.halt_reason
                            .as_deref()
                            .map(sanitize_cell)
                            .unwrap_or_else(|| "none".into()),
                    ),
                    ANSI_CYAN_BOLD,
                    ansi_color,
                ));
                out.push(box_row(
                    inner_w,
                    "   [p] Pause/Resume   [u] Unstick Dead-Letters+Backoff   [f] Cycle Focus Mode   [b] Boost 2x + Pin Fast-Lane",
                    ANSI_WHITE_BOLD,
                    ansi_color,
                ));
                out.push(box_row(
                    inner_w,
                    "   [d/D] Dial RPS 0.5x/1.5x (Policy-Capped)   [a] Mark 2 Test Roles Provisioned   [x] Emergency Halt   [Esc] Close",
                    ANSI_YELLOW,
                    ansi_color,
                ));
            } else {
                out.push(box_row(
                    inner_w,
                    &format!(
                        " Selected: {}{sel_race_note} | [s]Drawer [p]Pause [u]Unstick [f]Focus [b]Boost [d/D]RPS [a]2R [x]Halt",
                        sanitize_cell(&sel.program_id)
                    ),
                    ANSI_DIM,
                    ansi_color,
                ));
            }
        } else {
            out.push(box_row(
                inner_w,
                " Press [s] Steer Drawer (sync scopes first to populate per-bounty controls)",
                ANSI_DIM,
                ansi_color,
            ));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn format_program_columns(
    inner_w: usize,
    program: &str,
    state: &str,
    focus: &str,
    boost: &str,
    rps: &str,
    qbd: &str,
    roles: &str,
    race_sla: Option<&str>,
    ev: &str,
    selected: bool,
) -> String {
    let prefix = if selected { ">" } else { " " };
    if let Some(rs) = race_sla {
        let fixed = 2 + 7 + 11 + 6 + 10 + 9 + 6 + 11 + 8;
        let prog_w = inner_w.saturating_sub(fixed).max(14);
        format!(
            "{prefix} {:<prog_w$} {:<6} {:<10} {:<5} {:<9} {:<8} {:<5} {:<10} {:>7}",
            fit_str(program, prog_w),
            fit_str(state, 6),
            fit_str(focus, 10),
            fit_str(boost, 5),
            fit_str(rps, 9),
            fit_str(qbd, 8),
            fit_str(roles, 5),
            fit_str(rs, 10),
            fit_str(ev, 7),
        )
    } else {
        let fixed = 2 + 7 + 11 + 6 + 10 + 9 + 6 + 8 + 7;
        let prog_w = inner_w.saturating_sub(fixed).max(14);
        format!(
            "{prefix} {:<prog_w$} {:<6} {:<10} {:<5} {:<9} {:<8} {:<5} {:>7}",
            fit_str(program, prog_w),
            fit_str(state, 6),
            fit_str(focus, 10),
            fit_str(boost, 5),
            fit_str(rps, 9),
            fit_str(qbd, 8),
            fit_str(roles, 5),
            fit_str(ev, 7),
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

fn render_tab_rankings(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    inner_w: usize,
    budget: usize,
    ansi_color: bool,
) -> Vec<String> {
    let mut out = Vec::with_capacity(budget);
    let race = &snapshot.frontiers.race_summary;
    let eigs = &snapshot.frontiers.eig_policy_summary;
    out.push(box_row(
        inner_w,
        " EV / RARITY (1-4x) / VALUE-PER-STEP (VoS) / WHITTLE / KNAPSACK QUEUE",
        ANSI_CYAN_BOLD,
        ansi_color,
    ));
    let race_urg_str = race
        .assessments
        .iter()
        .max_by(|a, b| {
            finite_or(a.race_urgency_multiplier, 0.0)
                .total_cmp(&finite_or(b.race_urgency_multiplier, 0.0))
        })
        .map_or_else(
            || "1.00x (-)".to_owned(),
            |top| {
                format!(
                    "{:.2}x ({}, HL {})",
                    finite_or(top.race_urgency_multiplier, 1.0),
                    fit_str(&top.program_id, 16),
                    format_half_life(top.first_mover_half_life_hours),
                )
            },
        );
    let top_eig_str = format_top_eig_action_summary(eigs);
    let frontier_style = if race
        .assessments
        .iter()
        .any(|a| finite_or(a.race_urgency_multiplier, 1.0) >= 2.0)
    {
        ANSI_YELLOW
    } else if !eigs.is_empty() || !race.assessments.is_empty() {
        ANSI_GREEN
    } else {
        ANSI_DIM
    };
    out.push(box_row(
        inner_w,
        &format!(" Frontier: RaceUrg:{race_urg_str} | Top EIG-ROI:{top_eig_str}"),
        frontier_style,
        ansi_color,
    ));
    let hdr = format_ranking_columns(
        inner_w, "PROGRAM", "ASSET", "EV$/ps", "RARITY", "STEPS", "P(RCH)", "VoS$/s", "WHIT",
        "SLICE", "COLL", false,
    );
    out.push(box_row(inner_w, &hdr, ANSI_BOLD, ansi_color));

    if snapshot.rankings.is_empty() {
        out.push(box_row(
            inner_w,
            "   (no ranked targets yet — sync scopes or unpause programs)",
            ANSI_DIM,
            ansi_color,
        ));
        return out;
    }

    let table_rows = budget.saturating_sub(out.len() + 2).max(1);
    let (start, end) = scroll_window(view.selected_row, snapshot.rankings.len(), table_rows);
    for (idx, r) in snapshot.rankings[start..end].iter().enumerate() {
        let abs_idx = start + idx;
        let selected = abs_idx == view.selected_row;
        let slice_str = match r.entry.allocation_slice {
            lodestone_valuation::AllocationSlice::DeltaFastLane => "FastLn",
            lodestone_valuation::AllocationSlice::ExplorationFloor => "Explor",
            lodestone_valuation::AllocationSlice::EvExploitation => "EvCore",
        };
        let coll_str = match r.collision_verdict {
            CollisionVerdict::Clear => format!("Clr {:.0}%", r.collision_prob * 100.0),
            CollisionVerdict::PartialOverlap => format!("Ovl {:.0}%", r.collision_prob * 100.0),
            CollisionVerdict::HighCollisionDuplicate => {
                format!("Dup {:.0}%", r.collision_prob * 100.0)
            }
        };
        let row = format_ranking_columns(
            inner_w,
            &r.entry.program_id,
            &r.entry.asset_id,
            &format!("{:.2}", r.entry.bandit_utility_per_pod_sec),
            &format!("{:.2}x", r.rarity.rarity_multiplier),
            &format!("{:.1}", r.expected_steps),
            &format!("{:.0}%", r.reachability_prob * 100.0),
            &format!("{:.1}", r.value_per_step_usd),
            &format!("{:.2}x", r.entry.whittle_urgency),
            slice_str,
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

    if let Some(sel) = snapshot.rankings.get(view.selected_row) {
        if out.len() + 2 <= budget {
            out.push(box_sep(inner_w, ansi_color));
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
            let sel_race_suffix = race
                .assessments
                .iter()
                .find(|a| a.program_id == sel.entry.program_id)
                .map(|a| {
                    format!(
                        " | Race:{:.2}x HL:{}",
                        finite_or(a.race_urgency_multiplier, 1.0),
                        format_half_life(a.first_mover_half_life_hours),
                    )
                })
                .unwrap_or_default();
            out.push(box_row(
                inner_w,
                &format!(" Rare-Corner Tags: {tags} | Transfer CWEs: {cwes}{sel_race_suffix}"),
                ANSI_DIM,
                ansi_color,
            ));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn format_ranking_columns(
    inner_w: usize,
    program: &str,
    asset: &str,
    ev: &str,
    rarity: &str,
    steps: &str,
    reach: &str,
    vos: &str,
    whittle: &str,
    slice: &str,
    coll: &str,
    selected: bool,
) -> String {
    let prefix = if selected { ">" } else { " " };
    let fixed = 2 + 12 + 7 + 6 + 5 + 6 + 7 + 6 + 6 + 8 + 10;
    let asset_w = inner_w.saturating_sub(fixed).max(10);
    format!(
        "{prefix} {:<11} {:<asset_w$} {:>6} {:>5} {:>4} {:>5} {:>6} {:>5} {:<6} {:<8}",
        fit_str(program, 11),
        fit_str(asset, asset_w),
        fit_str(ev, 6),
        fit_str(rarity, 5),
        fit_str(steps, 4),
        fit_str(reach, 5),
        fit_str(vos, 6),
        fit_str(whittle, 5),
        fit_str(slice, 6),
        fit_str(coll, 8),
    )
}

fn render_tab_auth_lanes(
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

    out.push(box_row(
        inner_w,
        " 4-LANE AUTH FOOTPRINT & PARALLEL BATCH PARTITIONER (Press [a] to Mark Test Accounts Provisioned)",
        ANSI_CYAN_BOLD,
        ansi_color,
    ));
    out.push(box_row(
        inner_w,
        &format!(
            " Workers: {} total ({} unauth / {} cred) | ImmediateUnauth: {} | ImmediateCred: {} [2R Dual-Role: {}]",
            plan.worker_allocation.total_workers,
            plan.worker_allocation.unauth_workers,
            plan.worker_allocation.credentialed_workers,
            plan.immediate_unauth.len(),
            plan.immediate_credentialed.len(),
            dual_ready,
        ),
        "",
        ansi_color,
    ));
    out.push(box_row(
        inner_w,
        &format!(
            " SelfServiceQueue: {} | ProvisionedWaitQueue: {} | Wasted Auth-Wall Probes Avoided: {} | Unlocked EV: ${:.2}",
            plan.self_service_account_queue.len(),
            plan.provisioned_account_wait_queue.len(),
            plan.wasted_auth_wall_probes_avoided,
            plan.total_unlocked_ev_if_provisioned_usd,
        ),
        ANSI_GREEN,
        ansi_color,
    ));
    let eigs = &snapshot.frontiers.eig_policy_summary;
    let mut priv_inv = 0_usize;
    let mut bola_gap = 0_usize;
    let mut bfla_gap = 0_usize;
    let mut total_unlock_ev = 0.0_f64;
    let mut best_tier: Option<(&str, &lodestone_valuation::TestAccountTierRoi)> = None;
    let mut top_anomaly: Option<(&str, &lodestone_valuation::PolicyAnomaly)> = None;
    for eig in eigs {
        total_unlock_ev += finite_or(eig.test_account_roi.total_unlockable_ev_usd, 0.0);
        for anom in &eig.anomalies {
            match anom.kind {
                PolicyAnomalyKind::PrivilegeInversion => priv_inv += 1,
                PolicyAnomalyKind::CrossTenantSymmetryGap => bola_gap += 1,
                PolicyAnomalyKind::VerbMethodSymmetryGap => bfla_gap += 1,
            }
            let take = top_anomaly.is_none_or(|(_, cur)| {
                finite_or(anom.confidence, 0.0) > finite_or(cur.confidence, 0.0)
            });
            if take {
                top_anomaly = Some((eig.target_id.as_str(), anom));
            }
        }
        for tier in &eig.test_account_roi.tier_rankings {
            let roi = finite_or(tier.marginal_roi_score, 0.0);
            if !tier.already_provisioned && roi > 0.0 {
                let take =
                    best_tier.is_none_or(|(_, cur)| roi > finite_or(cur.marginal_roi_score, 0.0));
                if take {
                    best_tier = Some((eig.target_id.as_str(), tier));
                }
            }
        }
    }
    let total_anomalies = priv_inv + bola_gap + bfla_gap;
    let next_tier_str = best_tier.map_or_else(
        || "NextTier:none".to_owned(),
        |(tid, tr)| {
            format!(
                "NextTier:{} ({}, ROI:{:.0}, +${:.0}, +{:.2}b)",
                short_account_tier(tr.tier),
                fit_str(tid, 16),
                finite_or(tr.marginal_roi_score, 0.0),
                finite_or(tr.unlocked_ev_usd, 0.0),
                finite_or(tr.estimated_eig_bits_gain, 0.0),
            )
        },
    );
    let policy_style = if priv_inv > 0 || bola_gap > 0 {
        ANSI_RED_BOLD
    } else if total_anomalies > 0 || total_unlock_ev > 0.0 {
        ANSI_YELLOW
    } else {
        ANSI_DIM
    };
    out.push(box_row(
        inner_w,
        &format!(
            " Policy/AcctROI: Anomalies:{total_anomalies} (PrivInv:{priv_inv} BOLA:{bola_gap} BFLA:{bfla_gap}) | UnlockEV:+${total_unlock_ev:.0} | {next_tier_str}"
        ),
        policy_style,
        ansi_color,
    ));
    if budget >= 18 {
        if let Some((tid, anom)) = top_anomaly {
            out.push(box_row(
                inner_w,
                &format!(
                    "   Top Policy Anomaly [{}] {} | {} ({:?}) conf={:.0}% -> {:?}",
                    anom.kind.as_str(),
                    fit_str(tid, 18),
                    fit_str(&anom.resource_template, 28),
                    anom.verb,
                    finite_or(anom.confidence, 0.0) * 100.0,
                    anom.recommended_action,
                ),
                ANSI_YELLOW,
                ansi_color,
            ));
        }
    }
    out.push(box_sep(inner_w, ansi_color));

    let hdr = format_auth_columns(
        inner_w,
        "LANE",
        "PROGRAM",
        "ASSET",
        "ACCTS",
        "EMAIL / SIGNUP RULE",
        "EV UPLIFT",
        false,
    );
    out.push(box_row(inner_w, &hdr, ANSI_BOLD, ansi_color));

    let onboarding: Vec<_> = plan
        .self_service_account_queue
        .iter()
        .chain(plan.provisioned_account_wait_queue.iter())
        .collect();
    let sessions_reserve = 3.min(budget.saturating_sub(out.len() + 1));
    let queue_rows = budget.saturating_sub(out.len() + sessions_reserve).max(1);

    if onboarding.is_empty() {
        out.push(box_row(
            inner_w,
            "   (no auth-gated onboarding items queued on this shard)",
            ANSI_DIM,
            ansi_color,
        ));
    } else {
        let (start, end) = scroll_window(view.selected_row, onboarding.len(), queue_rows);
        for (idx, item) in onboarding[start..end].iter().enumerate() {
            let abs_idx = start + idx;
            let selected = abs_idx == view.selected_row;
            let lane_lbl = match item.lane {
                BatchExecutionLane::SelfServiceAccountQueue => "SelfSvc",
                BatchExecutionLane::ProvisionedAccountWaitQueue => "ProvWait",
                BatchExecutionLane::ImmediateUnauth => "Unauth",
                BatchExecutionLane::ImmediateCredentialed => "Cred",
            };
            let rule = item
                .program_email_rule
                .clone()
                .or_else(|| item.signup_url_hints.first().cloned())
                .unwrap_or_else(|| {
                    if item.self_signup_detected {
                        "self-signup".into()
                    } else {
                        "provisioned".into()
                    }
                });
            let row = format_auth_columns(
                inner_w,
                lane_lbl,
                &item.program_id,
                &item.asset_canonical,
                &format!("{}R", item.accounts_needed),
                &rule,
                &format!("+${:.0}", item.estimated_auth_ev_uplift_usd),
                selected,
            );
            let style = if selected {
                ANSI_SEL_BG
            } else if item.estimated_auth_ev_uplift_usd >= 500.0 {
                ANSI_YELLOW
            } else {
                ""
            };
            out.push(box_row(inner_w, &row, style, ansi_color));
        }
    }

    if out.len() + 2 <= budget {
        out.push(box_sep(inner_w, ansi_color));
        let sess_count = snapshot.auth_lanes.sessions.len();
        out.push(box_row(
            inner_w,
            &format!(" Provisioned Non-Secret Session Metadata ({sess_count} slots — ZERO tokens persisted on disk):"),
            ANSI_BOLD,
            ansi_color,
        ));
        for slot in snapshot
            .auth_lanes
            .sessions
            .iter()
            .take(budget.saturating_sub(out.len()))
        {
            let exp_lbl = match slot.expires_at_unix {
                Some(exp) => format!("exp={exp}"),
                None => "exp=none".into(),
            };
            out.push(box_row(
                inner_w,
                &format!(
                    "   {} / {} | role={} | headers=[{}] | healthy={} | {exp_lbl}",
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
                    slot.verified_healthy,
                ),
                ANSI_GREEN,
                ansi_color,
            ));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn format_auth_columns(
    inner_w: usize,
    lane: &str,
    program: &str,
    asset: &str,
    accts: &str,
    rule: &str,
    uplift: &str,
    selected: bool,
) -> String {
    let prefix = if selected { ">" } else { " " };
    let fixed = 2 + 9 + 14 + 6 + 20 + 10 + 6;
    let asset_w = inner_w.saturating_sub(fixed).max(10);
    format!(
        "{prefix} {:<8} {:<13} {:<asset_w$} {:<5} {:<19} {:>9}",
        fit_str(lane, 8),
        fit_str(program, 13),
        fit_str(asset, asset_w),
        fit_str(accts, 5),
        fit_str(rule, 19),
        fit_str(uplift, 9),
    )
}

fn render_tab_findings_pivots(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    inner_w: usize,
    budget: usize,
    ansi_color: bool,
) -> Vec<String> {
    let mut out = Vec::with_capacity(budget);
    let fr = &snapshot.findings_review;
    let hc = &snapshot.hypotheses_and_collisions;
    let frontiers_reserve = if budget >= 14 { 4 } else { 0 };
    let core_budget = budget.saturating_sub(frontiers_reserve);

    out.push(box_row(
        inner_w,
        &format!(
            " HUMAN-REVIEW FINDINGS QUEUE ({} findings | CVD Ready: {} | ZERO AUTO-SUBMISSION ENFORCED)",
            fr.findings.len(),
            fr.cvd_ready
        ),
        ANSI_CYAN_BOLD,
        ansi_color,
    ));

    let find_limit = (core_budget / 4).clamp(1, 4);
    if fr.findings.is_empty() {
        out.push(box_row(
            inner_w,
            "   (no findings awaiting human review yet)",
            ANSI_DIM,
            ansi_color,
        ));
    } else {
        for f in fr.findings.iter().take(find_limit) {
            let line = format!(
                "   [{:?}] {} | {:?} | {} -> {}",
                f.severity,
                fit_str(&f.finding_key, 18),
                f.status,
                fit_str(&f.rule_id, 18),
                sanitize_cell(&f.target_url),
            );
            let style = if matches!(
                f.status,
                lodestone_core::FindingStatus::PendingHumanReview
                    | lodestone_core::FindingStatus::Corroborated
            ) {
                ANSI_RED_BOLD
            } else {
                ""
            };
            out.push(box_row(inner_w, &line, style, ansi_color));
        }
    }

    if out.len() + 3 <= core_budget {
        out.push(box_sep(inner_w, ansi_color));
        out.push(box_row(
            inner_w,
            &format!(
                " PRIOR-ART COLLISION AVOIDANCE & NON-COLLIDING PIVOTS ({} ready — Press [v] to Force Pivot)",
                hc.collision_pivots.len()
            ),
            ANSI_YELLOW,
            ansi_color,
        ));
        let pivot_limit = (core_budget / 4).clamp(1, 4);
        if hc.collision_pivots.is_empty() {
            out.push(box_row(
                inner_w,
                "   (no high-overlap prior-art collisions detected)",
                ANSI_GREEN,
                ansi_color,
            ));
        } else {
            let (start, end) =
                scroll_window(view.selected_row, hc.collision_pivots.len(), pivot_limit);
            for (idx, cp) in hc.collision_pivots[start..end].iter().enumerate() {
                let selected = start + idx == view.selected_row;
                let prefix = if selected { ">" } else { " " };
                let top_pivot = cp
                    .accepted_pivots
                    .first()
                    .map(|p| sanitize_cell(&p.title))
                    .unwrap_or_else(|| "none".into());
                let line = format!(
                    "{prefix} {} | {} | coll={:.0}% ({:?}) | Pivot: {}",
                    fit_str(&cp.source_id, 16),
                    fit_str(&cp.program_id, 14),
                    cp.collision_prob * 100.0,
                    cp.verdict,
                    top_pivot,
                );
                let style = if selected { ANSI_SEL_BG } else { ANSI_YELLOW };
                out.push(box_row(inner_w, &line, style, ansi_color));
            }
        }
    }

    if out.len() + 3 <= core_budget {
        out.push(box_sep(inner_w, ansi_color));
        let cs = hc.chains_summary;
        out.push(box_row(
            inner_w,
            &format!(
                " HYPOTHESES FSM ({} active) | ChainGraph: {} chains | Max Bayesian Sink Risk: {:.3} | Dinic Min-Cut Nodes: {}",
                hc.hypotheses.len(),
                cs.total_chains,
                cs.max_bayesian_sink_risk,
                cs.min_cut_node_count,
            ),
            ANSI_BOLD,
            ansi_color,
        ));
        let hyp_cap = core_budget.saturating_sub(out.len()).min(3);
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
                let prob = 1.0 / (1.0 + (-h.log_odds).exp());
                let line = format!(
                    "   {} | {} | {} | {:?} | P(H)={:.2} | rem_budget={}",
                    fit_str(&h.id, 16),
                    fit_str(&h.program_id, 14),
                    fit_str(&h.vuln_class, 10),
                    h.state,
                    prob,
                    h.probe_budget_remaining,
                );
                out.push(box_row(inner_w, &line, "", ansi_color));
            }
        }
    }

    if out.len() + 4 <= budget {
        out.push(box_sep(inner_w, ansi_color));
        let pd = &snapshot.frontiers.posture_regressions;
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
                    " | Top: {} ({:?}, {:.2}->{:.2}){bf_tag}",
                    fit_str(&rep.origin_key, 24),
                    rep.lattice_order,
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
                " Posture Lattice: Origins:{} | Regressions:{} | Drift:{} | BoilingFrog:{}{top_posture}",
                pd.tracked_origins,
                pd.total_regressions_detected,
                pd.total_distribution_drifts,
                pd.total_boiling_frog_alerts,
            ),
            posture_style,
            ansi_color,
        ));

        let br = &snapshot.frontiers.blast_radius;
        let hhi = &br.portfolio_hhi;
        let top_opp = if let Some(opp) = br.top_opportunities.first() {
            format!(
                " | TopOpp: {} {} ({}) BlastEV:${:.0} Sim:{:.2}",
                fit_str(&opp.target_program_id, 15),
                fit_str(&opp.target_asset_canonical, 20),
                fit_str(&opp.finding_class, 12),
                finite_or(opp.blast_ev_usd, 0.0),
                finite_or(opp.idf_similarity, 0.0),
            )
        } else if let Some(v) = hhi.top_vendor_shares.first() {
            format!(
                " | TopVendor: {} ({:.0}%)",
                fit_str(&v.vendor_key, 20),
                finite_or(v.share, 0.0) * 100.0,
            )
        } else {
            String::new()
        };
        let br_style = if !br.top_opportunities.is_empty() {
            ANSI_CYAN_BOLD
        } else {
            ANSI_DIM
        };
        out.push(box_row(
            inner_w,
            &format!(
                " Blast-Radius: Opps:{} | HHI:{:.3} (EffVendors:{:.1}, N:{}){top_opp}",
                br.top_opportunities.len(),
                finite_or(hhi.hhi, 0.0),
                finite_or(hhi.effective_vendor_count, 0.0),
                hhi.distinct_vendors,
            ),
            br_style,
            ansi_color,
        ));

        let sc = &snapshot.frontiers.shapley_clusters;
        let (bundles_cnt, in_findings, primary_note) = match &sc.root_cause_clusters {
            Some(rc) => (
                rc.consolidated_bundle_count,
                rc.input_finding_count,
                rc.bundles
                    .first()
                    .map(|b| {
                        format!(
                            " | Primary:{} (-{} dup, phi={:.2})",
                            fit_str(&b.primary_root_cause_finding_key, 16),
                            b.self_duplicate_reports_prevented,
                            finite_or(b.cluster_total_shapley_risk, 0.0),
                        )
                    })
                    .unwrap_or_default(),
            ),
            None => (0, 0, String::new()),
        };
        let synergy_pairs: usize = sc
            .shapley_reports
            .iter()
            .flat_map(|r| r.pair_interactions.iter())
            .filter(|p| p.certifies_super_additive_chain)
            .count();
        let sc_style = if sc.total_self_duplicates_prevented > 0 || bundles_cnt > 0 {
            ANSI_GREEN
        } else {
            ANSI_DIM
        };
        out.push(box_row(
            inner_w,
            &format!(
                " Shapley/CVD Bundles: {bundles_cnt} ({in_findings} findings) | Self-Dups Prevented: {} | SynergyChains:{synergy_pairs}{primary_note}",
                sc.total_self_duplicates_prevented,
            ),
            sc_style,
            ansi_color,
        ));
    }
    out
}

fn render_tab_gatekeeper_doctor(
    snapshot: &ControlPlaneSnapshot,
    view: &TuiViewState,
    inner_w: usize,
    budget: usize,
    ansi_color: bool,
) -> Vec<String> {
    let mut out = Vec::with_capacity(budget);
    let gh = &snapshot.gatekeeper_and_health;
    let gk = &gh.gatekeeper;
    let tel = &gk.telemetry;
    let head_short: String = tel.chain_head_blake3.chars().take(16).collect();

    out.push(box_row(
        inner_w,
        " BEHAVIORAL GATEKEEPER (Fail-Closed 7-Invariant Hash-Chained Audit Ledger)",
        ANSI_CYAN_BOLD,
        ansi_color,
    ));
    out.push(box_row(
        inner_w,
        &format!(
            " Eval:{} Allow:{} ScopeDeny:{} TaintDeny:{} Loops:{} BudgetHalt:{} AutoSubBlock:{} | ChainValid:{} | Head:{}..",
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
        if gk.receipt_chain_valid && tel.blocked_auto_submit == 0 {
            ANSI_GREEN
        } else {
            ANSI_RED_BOLD
        },
        ansi_color,
    ));
    out.push(box_row(
        inner_w,
        &format!(
            " Policy: max_hyp_steps={} max_win_steps={} max_spend=${:.2} zero_auto_submit={} llm_override={} tracked_keys={}",
            gk.policy.max_steps_per_hypothesis,
            gk.policy.max_steps_per_program_window,
            gk.policy.max_program_spend_usd,
            gk.policy.enforce_zero_auto_submit,
            gk.policy.allow_llm_override,
            gk.tracked_history_keys,
        ),
        ANSI_DIM,
        ansi_color,
    ));

    let receipt_rows = if budget >= 22 {
        (budget / 6).clamp(1, 3)
    } else if budget >= 14 {
        1
    } else {
        0
    };
    for r in gk.recent_receipts.iter().rev().take(receipt_rows) {
        let b3: String = r.receipt_blake3.chars().take(16).collect();
        let line = format!(
            "   Receipt #{} | {:?} | blake3={}.. | ts={}",
            r.seq, r.verdict, b3, r.timestamp_unix
        );
        let style = if matches!(r.verdict, GatekeeperVerdict::Allow) {
            ANSI_DIM
        } else {
            ANSI_YELLOW
        };
        out.push(box_row(inner_w, &line, style, ansi_color));
    }

    if out.len() + 3 <= budget {
        out.push(box_sep(inner_w, ansi_color));
        let sc = &gh.scorecard;
        let crc_l = sc
            .crc_threshold
            .map_or_else(|| "warmup".into(), |v| format!("{v:.4}"));
        let crc_a = sc
            .crc_target_alpha
            .map_or_else(|| "-".into(), |v| format!("{v:.3}"));
        let crc_r = sc
            .crc_empirical_risk
            .map_or_else(|| "-".into(), |v| format!("{v:.4}"));
        out.push(box_row(
            inner_w,
            " LEJEPA / VENN-ABERS / CONFORMAL RISK CONTROL / STADS SCORECARD",
            ANSI_CYAN_BOLD,
            ansi_color,
        ));
        out.push(box_row(
            inner_w,
            &format!(
                " Samples:{} | Brier:{:.4} | BSS:{:.4} | ECE:{:.4} | CRC(lambda={crc_l} alpha={crc_a} risk={crc_r}) | LeJEPA Steps:{} | AutoDemoted:{}",
                sc.sample_count,
                sc.brier_score,
                sc.brier_skill_score,
                sc.ece,
                gh.lejepa_train_steps,
                sc.auto_demoted,
            ),
            if sc.auto_demoted { ANSI_YELLOW } else { "" },
            ansi_color,
        ));
    }

    let savi_rows_needed = if budget >= 20 { 4 } else { 3 };
    if out.len() + savi_rows_needed <= budget {
        out.push(box_sep(inner_w, ansi_color));
        if budget >= 20 {
            out.push(box_row(
                inner_w,
                " SAVI WANG-RAMDAS FLEET e-BH FDR & PAGE e-CUSUM COMPLIANCE STRESS MARTINGALE",
                ANSI_CYAN_BOLD,
                ansi_color,
            ));
        }
        let (fdr_line, fdr_style) = match &snapshot.frontiers.fdr_certificate {
            Some(cert) => {
                let top_disc = cert
                    .selected_hypotheses
                    .first()
                    .map(|d| {
                        format!(
                            " | Top:{} E={:.1}",
                            fit_str(&d.hypothesis_id, 14),
                            finite_or(d.e_value, 0.0),
                        )
                    })
                    .unwrap_or_default();
                let line = format!(
                    " e-BH FDR: discoveries={}/{} | alpha_fdr={:.3} | FDR<={:.3} | E_cut={:.1} | maxE={:.1}{top_disc}",
                    cert.discovered_count,
                    cert.total_hypotheses,
                    finite_or(cert.alpha_fdr, 0.05),
                    finite_or(cert.guaranteed_fdr_upper_bound, 0.0),
                    finite_or(cert.rejection_threshold_e, 0.0),
                    finite_or(cert.max_e_value, 0.0),
                );
                let st = if cert.discovered_count > 0 {
                    ANSI_GREEN
                } else {
                    ANSI_DIM
                };
                (line, st)
            }
            None => (
                " e-BH FDR: discoveries=0/0 | alpha_fdr=0.050 (no active hypotheses evaluated)"
                    .to_owned(),
                ANSI_DIM,
            ),
        };
        out.push(box_row(inner_w, &fdr_line, fdr_style, ansi_color));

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
        let stress_style = if throttle_cnt > 0 {
            ANSI_RED_BOLD
        } else if warn_cnt > 0 {
            ANSI_YELLOW
        } else if cs.tracked_origins > 0 {
            ANSI_GREEN
        } else {
            ANSI_DIM
        };
        out.push(box_row(
            inner_w,
            &format!(
                " Stress e-CUSUM: origins={} | advisories={} (throttle={} warn={}){top_adv}",
                cs.tracked_origins,
                cs.active_advisories.len(),
                throttle_cnt,
                warn_cnt,
            ),
            stress_style,
            ansi_color,
        ));
    }

    if out.len() + 3 <= budget {
        out.push(box_sep(inner_w, ansi_color));
        let doc = &gh.doctor;
        out.push(box_row(
            inner_w,
            &format!(
                " DEPENDENCY DOCTOR (Recon: {}/{} ready | Siblings: {}/{} ready | CVD Ready: {} | Degraded: {})",
                doc.recon_ready,
                doc.recon_total,
                doc.ecosystem_ready,
                doc.ecosystem_total,
                doc.cvd_ready,
                doc.degraded_items.len(),
            ),
            ANSI_BOLD,
            ansi_color,
        ));
        let rem = budget.saturating_sub(out.len());
        if doc.degraded_items.is_empty() {
            if rem > 0 {
                out.push(box_row(
                    inner_w,
                    "   + All probed recon binaries, sibling bridges, and CVD pipeline ready.",
                    ANSI_GREEN,
                    ansi_color,
                ));
            }
        } else {
            let (start, end) = scroll_window(view.selected_row, doc.degraded_items.len(), rem);
            for (idx, item) in doc.degraded_items[start..end].iter().enumerate() {
                let selected = start + idx == view.selected_row;
                let prefix = if selected { ">" } else { " " };
                let line = format!(
                    "{prefix} [{}] {} ({}) -> {}",
                    fit_str(&item.category, 12),
                    fit_str(&item.name, 18),
                    fit_str(&item.status, 18),
                    sanitize_cell(&item.remediation_hint),
                );
                let style = if selected {
                    ANSI_SEL_BG
                } else if item.category == "cvd" || item.category == "core_recon" {
                    ANSI_YELLOW
                } else {
                    ANSI_DIM
                };
                out.push(box_row(inner_w, &line, style, ansi_color));
            }
        }
    }
    out
}

fn render_help_overlay(inner_w: usize, budget: usize, ansi_color: bool) -> Vec<String> {
    let help_lines = [
        (" LODESTONE INTERACTIVE TUI KEYBINDINGS (Press [?] or [Esc] to close)", ANSI_CYAN_BOLD),
        ("", ""),
        ("   [1] - [6]       Switch directly to Tab 1..6 (Tab / Shift+Tab cycle tabs)", ""),
        ("   [j]/[k] Up/Dn   Move selection cursor through active table rows", ""),
        ("   [s]             Toggle interactive Per-Bounty Steering Action Drawer", ""),
        ("   [p]             Pause/Resume selected program (or global daemon on Tab 1)", ""),
        ("   [u]             Unstick program: reclaim leases, pull backoff, requeue dead-letters", ""),
        ("   [f]             Cycle program Focus Mode (All -> RareCorners -> FreshDeltas -> CredOnly)", ""),
        ("   [b]             Toggle 2.0x Priority Boost + Delta Fast-Lane pin on selected program", ""),
        ("   [d] / [D]       Dial program RPS cap down (0.5x) / up (1.5x, strictly <= policy ceiling)", ""),
        ("   [a]             Mark test accounts provisioned (1-2 roles -> unlocks ImmediateCredentialed)", ""),
        ("   [v]             Force Non-Colliding Pivot on selected colliding finding/hypothesis", ""),
        ("   [x]             Emergency Halt selected program (emits hash-chained GatekeeperReceipt)", ANSI_YELLOW),
        ("   [Enter]         Execute selected Alert's 1-key remediation action on Tab 1", ""),
        ("   [r]             Refresh control-plane snapshot immediately", ""),
        ("   [q] / [Ctrl+C]  Exit cleanly and restore terminal state unconditionally", ""),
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

#[inline]
fn finite_or(val: f64, fallback: f64) -> f64 {
    if val.is_finite() {
        val
    } else {
        fallback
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

fn format_top_eig_action_summary(summaries: &[EigPolicySummary]) -> String {
    if summaries.is_empty() {
        return "none".to_owned();
    }
    let mut best_exec: Option<(&str, &EigActionRanking)> = None;
    let mut best_fallback: Option<(&str, &EigActionRanking)> = None;
    let mut min_stop_entropy: Option<f64> = None;

    for summary in summaries {
        match &summary.eig_decision {
            EigPlanDecision::ExecuteAction { best, .. } => {
                let roi = finite_or(best.eig_roi_usd_bits_per_step, -1.0);
                if best_exec
                    .is_none_or(|(_, cur)| roi > finite_or(cur.eig_roi_usd_bits_per_step, -1.0))
                {
                    best_exec = Some((summary.target_id.as_str(), best));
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
                if let Some(first) = summary.top_action_rankings.first() {
                    let roi = finite_or(first.eig_roi_usd_bits_per_step, -1.0);
                    if roi > 0.0
                        && best_fallback.is_none_or(|(_, cur)| {
                            roi > finite_or(cur.eig_roi_usd_bits_per_step, -1.0)
                        })
                    {
                        best_fallback = Some((summary.target_id.as_str(), first));
                    }
                }
            }
        }
    }

    if let Some((tid, act)) = best_exec.or(best_fallback) {
        format!(
            "{:?} {:.1} ({:.2}b) on {}",
            act.action,
            finite_or(act.eig_roi_usd_bits_per_step, 0.0),
            finite_or(act.eig_bits, 0.0),
            fit_str(tid, 18),
        )
    } else if let Some(h) = min_stop_entropy {
        format!("OptimalStop(H={h:.2}b)")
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

/// Strictly validates a `--attach` URL as a loopback-only HTTP endpoint (`127.0.0.1`, `[::1]`,
/// or `localhost` without trailing dot; strict `http://` authority; no `:0`, credentials, path,
/// query, fragment, or control chars).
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
    if !(raw_host == "127.0.0.1"
        || raw_host == "::1"
        || raw_host.eq_ignore_ascii_case("localhost"))
    {
        bail!(
            "refusing non-loopback or ambiguous --attach host `{raw_host}` (only 127.0.0.1, [::1], or localhost permitted)"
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
        Some("127.0.0.1") => "127.0.0.1".to_owned(),
        Some("[::1]" | "::1") => "[::1]".to_owned(),
        Some(d) if d.eq_ignore_ascii_case("localhost") => "localhost".to_owned(),
        other => {
            bail!(
                "refusing non-loopback --attach host `{other:?}` (only 127.0.0.1, [::1], or localhost permitted)"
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

/// Strict loopback-only DNS resolver pinning `localhost` exclusively to `127.0.0.1` / `::1`
/// without querying system DNS or `/etc/hosts` (eliminates public-IP resolution bypasses).
#[derive(Debug, Clone, Copy, Default)]
struct LoopbackOnlyResolver;

fn resolve_loopback_attach_host(host: &str) -> io::Result<Vec<SocketAddr>> {
    let norm = host.trim().to_ascii_lowercase();
    match norm.as_str() {
        "127.0.0.1" => Ok(vec![SocketAddr::from(([127, 0, 0, 1], 0))]),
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

/// Strictly loopback-only HTTP client for `lodestone tui --attach`.
pub struct AttachClient {
    base_url: String,
    http: reqwest::Client,
    csrf_token: Option<Zeroizing<String>>,
}

impl AttachClient {
    /// Constructs a validated loopback-only [`AttachClient`].
    ///
    /// # Errors
    /// Returns an error if `attach_url` is not a strictly valid loopback HTTP origin.
    pub fn new(attach_url: &str, csrf_token: Option<Zeroizing<String>>) -> Result<Self> {
        Self::new_with_timeout(attach_url, csrf_token, Duration::from_secs(10))
    }

    fn new_with_timeout(
        attach_url: &str,
        csrf_token: Option<Zeroizing<String>>,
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
            csrf_token,
        })
    }

    /// Returns the normalized loopback base URL.
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Returns `true` when attached without a CSRF token (mutations disabled).
    #[must_use]
    pub const fn is_read_only(&self) -> bool {
        self.csrf_token.is_none()
    }

    /// Fetches a live [`ControlPlaneSnapshot`] from `GET /api/control-plane`.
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
        Ok(snap)
    }

    /// Submits a CSRF-authenticated [`SteeringCommand`] to `POST /api/steer`.
    ///
    /// Parses [`SteeringOutcome`] cleanly on BOTH `200 OK` (allowed) and `422 Unprocessable
    /// Entity` (denied by `BehavioralGatekeeper` with receipt).
    ///
    /// # Errors
    /// Returns an error if no CSRF token is available or the server rejects the request (`403`/5xx).
    pub async fn send_steering(&self, cmd: &SteeringCommand) -> Result<SteeringOutcome> {
        let Some(token) = self.csrf_token.as_ref() else {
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
        bail!(
            "POST /api/steer rejected (HTTP {}): {}",
            status.as_u16(),
            sanitize_cell(&String::from_utf8_lossy(&body))
        );
    }

    /// Sends a CSRF-authenticated global pause or resume request (`/api/pause` or `/api/resume`).
    ///
    /// # Errors
    /// Returns an error if attached read-only or the request is rejected.
    pub async fn set_global_paused(&self, pause: bool) -> Result<bool> {
        let Some(token) = self.csrf_token.as_ref() else {
            bail!("read-only attach: provide --csrf-token or LODESTONE_UI_CSRF to pause/resume");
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
        if status != StatusCode::OK {
            let body = read_http_body_bounded(resp, 64 * 1024).await?;
            bail!(
                "POST {path} rejected (HTTP {}): {}",
                status.as_u16(),
                sanitize_cell(&String::from_utf8_lossy(&body))
            );
        }
        Ok(pause)
    }
}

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

enum ControlPlaneBackend {
    Local(Arc<DaemonState>),
    Attach(AttachClient),
}

impl ControlPlaneBackend {
    async fn fetch_snapshot(&self) -> Result<ControlPlaneSnapshot> {
        match self {
            Self::Local(daemon) => daemon.control_plane_snapshot(false).await,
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
}

/// Runs the LODESTONE terminal control console in strictly loopback `--attach` mode WITHOUT
/// opening `DaemonState` or touching local SQLite WAL files (only reads `data_dir` to discover
/// an optional local `ui-session.csrf` file).
///
/// # Errors
/// Returns an error if `attach_url` is missing or invalid, initial snapshot loading fails, or
/// interactive terminal initialization fails.
pub async fn run_tui_attach(data_dir: &Path, opts: TuiOptions) -> Result<()> {
    let raw_url = opts
        .attach_url
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("run_tui_attach requires a loopback --attach URL"))?;
    let csrf = resolve_attach_csrf_token(opts.csrf_token.as_deref(), data_dir);
    let client = AttachClient::new(raw_url, csrf)?;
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
            let csrf =
                resolve_attach_csrf_token(opts.csrf_token.as_deref(), &state.config.data_dir);
            let client = AttachClient::new(raw_url, csrf)?;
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
    let snapshot = backend.fetch_snapshot().await?;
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
    let mut input_tick = tokio::time::interval(Duration::from_millis(50));
    input_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    draw(&snapshot, &view, opts, ansi_color)?;

    tokio::pin!(shutdown);

    loop {
        tokio::select! {
            () = &mut shutdown => break,
            () = cancel.cancelled() => break,
            _ = refresh_tick.tick() => {
                match backend.fetch_snapshot().await {
                    Ok(fresh) => {
                        snapshot = fresh;
                        view.last_refresh_ok = true;
                        view.clamp_selection(&snapshot);
                    }
                    Err(err) => {
                        view.last_refresh_ok = false;
                        view.status_toast = Some(format!("Error refreshing snapshot: {err}"));
                    }
                }
                draw(&snapshot, &view, opts, ansi_color)?;
            }
            _ = input_tick.tick() => {
                let mut needs_redraw = false;
                while let Some(ev_res) = next_event() {
                    match ev_res {
                        Ok(Event::Key(key)) => {
                            match handle_key_event(&mut view, &snapshot, key) {
                                TuiKeyIntent::Noop => {}
                                TuiKeyIntent::Redraw => {
                                    needs_redraw = true;
                                }
                                TuiKeyIntent::Quit => {
                                    return Ok(());
                                }
                                TuiKeyIntent::Refresh => {
                                    match backend.fetch_snapshot().await {
                                        Ok(fresh) => {
                                            snapshot = fresh;
                                            view.last_refresh_ok = true;
                                            view.status_toast = Some("Snapshot refreshed.".into());
                                            view.clamp_selection(&snapshot);
                                        }
                                        Err(err) => {
                                            view.last_refresh_ok = false;
                                            view.status_toast = Some(format!("Error refreshing: {err}"));
                                        }
                                    }
                                    needs_redraw = true;
                                }
                                TuiKeyIntent::ToggleGlobalPause => {
                                    match backend.toggle_global_pause(snapshot.meta.paused).await {
                                        Ok(now_paused) => {
                                            view.status_toast = Some(if now_paused {
                                                "Daemon PAUSED globally.".into()
                                            } else {
                                                "Daemon RESUMED globally.".into()
                                            });
                                            if let Ok(fresh) = backend.fetch_snapshot().await {
                                                snapshot = fresh;
                                                view.last_refresh_ok = true;
                                                view.clamp_selection(&snapshot);
                                            }
                                        }
                                        Err(err) => {
                                            view.status_toast = Some(format!("Error toggling pause: {err}"));
                                        }
                                    }
                                    needs_redraw = true;
                                }
                                TuiKeyIntent::ExecuteSteering(cmd) => {
                                    match backend.apply_steering(cmd).await {
                                        Ok(outcome) => {
                                            let b3: String = outcome.receipt.receipt_blake3.chars().take(12).collect();
                                            if outcome.accepted {
                                                view.status_toast = Some(format!(
                                                    "Steer OK: {} (b3:{b3}..)",
                                                    outcome.message
                                                ));
                                            } else {
                                                view.status_toast = Some(format!(
                                                    "Steer DENIED by Gatekeeper: {} (b3:{b3}..)",
                                                    outcome.message
                                                ));
                                            }
                                            if let Ok(fresh) = backend.fetch_snapshot().await {
                                                snapshot = fresh;
                                                view.last_refresh_ok = true;
                                                view.clamp_selection(&snapshot);
                                            }
                                        }
                                        Err(err) => {
                                            view.status_toast = Some(format!("Error steering: {err}"));
                                        }
                                    }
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
                    draw(&snapshot, &view, opts, ansi_color)?;
                }
            }
        }
    }

    Ok(())
}

fn resolve_frame_dims(opts: &TuiOptions, is_once: bool) -> (u16, u16) {
    let (det_w, det_h) = if is_once {
        (120, 36)
    } else {
        terminal_size().unwrap_or((120, 36))
    };
    (
        opts.width.unwrap_or(det_w).clamp(60, 240),
        opts.height.unwrap_or(det_h).clamp(16, 120),
    )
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
    execute!(writer, MoveTo(0, 0), Clear(ClearType::All))?;
    // Raw mode requires explicit `\r\n` line endings for clean column-0 alignment.
    for (idx, line) in frame.split('\n').enumerate() {
        if idx > 0 {
            write!(writer, "\r\n")?;
        }
        write!(writer, "{line}")?;
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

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
        AlertCounts, AlertItem, AlertKind, AlertRemediation, AuthLanesSnapshot, ChainsSummary,
        ChaosOverviewSummary, CollisionPivotItem, ControlPlaneMeta, DoctorCompactSummary,
        DoctorDependencyHint, FindingsReviewSnapshot, GatekeeperAndHealthSnapshot,
        GatekeeperStatusSnapshot, HypothesesAndCollisionsSnapshot, OverviewSummary,
        ProgramControlRow, RankedTargetRow, SessionSlotMetadata, WorkQueueCounts,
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
                detail: "status=PendingHumanReview (zero auto-submit)".into(),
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
                version: "0.1.0".into(),
                profile: "2gb".into(),
                shard_index: 0,
                shard_total: 2,
                paused: false,
                read_only: false,
                generated_at_unix: now,
                zero_auto_submission_enforced: true,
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
                    recon_ready: 14,
                    recon_total: 16,
                    ecosystem_ready: 11,
                    ecosystem_total: 12,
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
                },
            },
            frontiers: crate::control_plane::FrontiersSnapshot::default(),
        }
    }

    fn press(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    #[test]
    fn renders_all_6_tabs_plain_zero_escape_and_ansi_narrow_and_wide() {
        let snap = rich_snapshot();
        for tab in TuiTab::ALL {
            let mut view = TuiViewState::new(tab);
            for (w, h) in [(80_u16, 24_u16), (160_u16, 45_u16)] {
                let plain = render_frame_string(&snap, &view, w, h, false);
                assert!(
                    !plain.contains('\x1b'),
                    "plain render on tab {tab:?} ({w}x{h}) must contain ZERO ESC bytes"
                );
                let lines: Vec<&str> = plain.lines().collect();
                assert_eq!(lines.len(), usize::from(h));
                for line in &lines {
                    assert_eq!(
                        line.chars().count(),
                        usize::from(w),
                        "box alignment broken on tab {tab:?} ({w}x{h}): `{line}`"
                    );
                }
                assert!(plain.contains("LODESTONE"));
                assert!(plain.contains("ZERO-AUTO-SUBMIT"));

                let colored = render_frame_string(&snap, &view, w, h, true);
                assert!(colored.contains("\x1b["));
            }

            // Exercise steer drawer and help overlay too.
            view.show_steer_drawer = true;
            let with_drawer = render_frame_string(&snap, &view, 120, 32, false);
            assert!(!with_drawer.contains('\x1b'));
            view.show_help = true;
            let with_help = render_frame_string(&snap, &view, 120, 32, false);
            assert!(with_help.contains("KEYBINDINGS"));
        }
    }

    #[test]
    fn tab_specific_content_renders_key_domain_signals() {
        let snap = rich_snapshot();

        let t1 = render_frame_string(
            &snap,
            &TuiViewState::new(TuiTab::OverviewAlerts),
            140,
            32,
            false,
        );
        assert!(t1.contains("CRIT"));
        assert!(t1.contains("Exposed Export"));

        let t2 = render_frame_string(
            &snap,
            &TuiViewState::new(TuiTab::ProgramsSteering),
            140,
            32,
            false,
        );
        assert!(t2.contains("hackerone:acme"));
        assert!(t2.contains("bugcrowd:beta"));
        assert!(t2.contains("rare_first"));

        let t3 = render_frame_string(
            &snap,
            &TuiViewState::new(TuiTab::RankingsQueue),
            140,
            32,
            false,
        );
        assert!(t3.contains("2.85x"));
        assert!(t3.contains("1520.0"));
        assert!(t3.contains("non_standard_port:9443"));

        let t4 = render_frame_string(
            &snap,
            &TuiViewState::new(TuiTab::AuthBatchLanes),
            140,
            32,
            false,
        );
        assert!(t4.contains("+wearehackerone.com"));
        assert!(t4.contains("48"));
        assert!(t4.contains("2250.00"));
        assert!(t4.contains("role_user_a"));

        let t5 = render_frame_string(
            &snap,
            &TuiViewState::new(TuiTab::HypothesesCollisionsFindings),
            140,
            36,
            false,
        );
        assert!(t5.contains("fk_1"));
        assert!(t5.contains("Inspect CWE-862"));
        assert!(t5.contains("0.742"));

        let t6 = render_frame_string(
            &snap,
            &TuiViewState::new(TuiTab::GatekeeperScorecardDoctor),
            140,
            36,
            false,
        );
        assert!(t6.contains("ChainValid:true"));
        assert!(t6.contains("0.8850"));
        assert!(t6.contains("nuclei"));
    }

    #[test]
    fn cwe150_scrubs_csi_osc_bidi_and_newline_injections() {
        let mut snap = rich_snapshot();
        snap.alerts[0].title =
            "\x1b[31mFAKE_RED\x1b[0m\x1b]52;c;ZXZpbA==\x07\u{202E}rtl\ninjected\r\ttitle".into();
        snap.programs[0].program_id = "hackerone:\x1b[2Jevil".into();
        snap.findings_review.findings[0].target_url =
            "https://evil.test/\x1b]0;pwned-title\x07path".into();

        for tab in [
            TuiTab::OverviewAlerts,
            TuiTab::ProgramsSteering,
            TuiTab::HypothesesCollisionsFindings,
        ] {
            let plain = render_frame_string(&snap, &TuiViewState::new(tab), 120, 32, false);
            assert!(
                !plain.contains('\x1b'),
                "hostile ESC sequence leaked into plain frame on {tab:?}"
            );
            assert!(!plain.contains('\x07'));
            assert!(!plain.contains('\u{202E}'));
            assert!(!plain.contains("pwned-title"));
            assert!(!plain.contains("ZXZpbA=="));
            // Verify every single line still respects exact box width despite injected newlines.
            for line in plain.lines() {
                assert_eq!(line.chars().count(), 120);
            }
        }
    }

    #[test]
    fn keybinding_state_machine_covers_navigation_overlays_and_all_steering_actions() {
        let snap = rich_snapshot();
        let mut view = TuiViewState::new(TuiTab::OverviewAlerts);

        // Non-press event is ignored cleanly.
        let mut rel = press(KeyCode::Char('q'));
        rel.kind = KeyEventKind::Release;
        assert_eq!(handle_key_event(&mut view, &snap, rel), TuiKeyIntent::Noop);

        // Tab 1: 'p' toggles global pause; 'j'/'k' navigates alerts; Enter fires alert remediation.
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('p'))),
            TuiKeyIntent::ToggleGlobalPause
        );
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('j'))),
            TuiKeyIntent::Redraw
        );
        assert_eq!(view.selected_row, 1);
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Enter)),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::UnstickProgram { .. },
                ..
            })
        ));
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('k'))),
            TuiKeyIntent::Redraw
        );
        assert_eq!(view.selected_row, 0);
        // Enter on alert #0 jumps to Tab 5 (key_hint = "5").
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Enter)),
            TuiKeyIntent::Redraw
        );
        assert_eq!(view.active_tab, TuiTab::HypothesesCollisionsFindings);

        // Tab 5: 'v' triggers ForceNonCollidingPivot.
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('v'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::ForceNonCollidingPivot { source_id, .. },
                ..
            }) if source_id == "fk_1"
        ));

        // Tab 2: 's' steer drawer, 'p' pause program, 'u' unstick, 'f' focus cycle, 'b' boost, 'd'/'D' RPS, 'x' halt.
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('2'))),
            TuiKeyIntent::Redraw
        );
        assert_eq!(view.active_tab, TuiTab::ProgramsSteering);
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('s'))),
            TuiKeyIntent::Redraw
        );
        assert!(view.show_steer_drawer);
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('p'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::PauseProgram { program_id },
                ..
            }) if program_id == "hackerone:acme"
        ));
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('u'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::UnstickProgram {
                    requeue_dead_letters: true,
                    reset_backoff: true,
                    ..
                },
                ..
            })
        ));
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('f'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::SetFocusMode {
                    mode: ProgramFocusMode::RareCornersFirst,
                    ..
                },
                ..
            })
        ));
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('b'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::BoostPriority {
                    pin_fast_lane: true,
                    ..
                },
                ..
            })
        ));
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('d'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::SetRpsCap { max_rps, .. },
                ..
            }) if (max_rps - 2.0).abs() < 1e-6
        ));
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('D'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::SetRpsCap { max_rps, .. },
                ..
            }) if (max_rps - 5.0).abs() < 1e-6
        ));
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('x'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::EmergencyHaltProgram { .. },
                ..
            })
        ));

        // Tab 4: 'a' marks test accounts provisioned for selected onboarding asset.
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('4'))),
            TuiKeyIntent::Redraw
        );
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('a'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::MarkTestAccountsProvisioned {
                    asset_canonical: Some(ref a),
                    role_count: 2,
                    ..
                },
                ..
            }) if a == "app.acme.example"
        ));

        // Help overlay, Esc, Refresh, Quit, Ctrl+C.
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('?'))),
            TuiKeyIntent::Redraw
        );
        assert!(view.show_help);
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Esc)),
            TuiKeyIntent::Redraw
        );
        assert!(!view.show_help);
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('r'))),
            TuiKeyIntent::Refresh
        );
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
    }

    #[test]
    fn attach_url_validation_fails_closed_on_non_loopback_and_malformed_urls() {
        assert_eq!(
            validate_loopback_attach_url("http://127.0.0.1:8420").unwrap(),
            "http://127.0.0.1:8420"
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

        for bad in [
            "",
            "http://169.254.169.254:8420",
            "https://evil.example:8420",
            "http://evil.example:8420",
            "http://0.0.0.0:8420",
            "http://10.0.0.1:8420",
            "http://127.0.0.2:8420",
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
            "http://127.0.0.1:8420\n",
            "http://[::1%25lo]:8420",
        ] {
            assert!(
                validate_loopback_attach_url(bad).is_err(),
                "expected `{bad}` to be rejected fail-closed"
            );
        }

        // LoopbackOnlyResolver pins localhost strictly to loopback IPs (127.0.0.1 / ::1)
        // and rejects any non-loopback hostname without querying external DNS.
        let lh_addrs = resolve_loopback_attach_host("localhost").expect("localhost pinned");
        assert!(!lh_addrs.is_empty());
        assert!(lh_addrs.iter().all(|a| a.ip().is_loopback()));
        let v4_addrs = resolve_loopback_attach_host("127.0.0.1").expect("127.0.0.1 pinned");
        assert_eq!(v4_addrs.len(), 1);
        assert!(v4_addrs[0].ip().is_loopback());
        let v6_addrs = resolve_loopback_attach_host("::1").expect("::1 pinned");
        assert_eq!(v6_addrs.len(), 1);
        assert!(v6_addrs[0].ip().is_loopback());
        for bad_host in ["evil.example", "localhost.", "169.254.169.254", "127.0.0.2", ""] {
            assert!(
                resolve_loopback_attach_host(bad_host).is_err(),
                "LoopbackOnlyResolver must reject `{bad_host}`"
            );
        }
    }

    #[tokio::test]
    async fn attach_client_localhost_connects_via_pinned_loopback_resolver() {
        let app = Router::new().route(
            "/api/control-plane",
            get(|| async { Json(rich_snapshot()) }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = AttachClient::new(&format!("http://localhost:{port}"), None)
            .expect("localhost attach client");
        assert_eq!(client.base_url(), format!("http://localhost:{port}"));
        let snap = client.fetch_snapshot().await.expect("fetch via localhost");
        assert_eq!(snap.meta.profile, "2gb");

        srv.abort();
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

    #[derive(Clone)]
    struct MockAttachState {
        snapshot: ControlPlaneSnapshot,
        expected_csrf: String,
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
        if got != st.expected_csrf {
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
    async fn attach_client_fetches_snapshot_and_handles_200_422_and_read_only_steer() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let csrf = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_owned();
        let st = MockAttachState {
            snapshot: rich_snapshot(),
            expected_csrf: csrf.clone(),
        };
        let app = Router::new()
            .route("/api/control-plane", get(mock_cp_handler))
            .route("/api/steer", post(mock_steer_handler))
            .with_state(st);
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base = format!("http://127.0.0.1:{}", addr.port());

        // 1. Read-only attach fetches snapshot cleanly, blocks steer locally.
        let ro_client = AttachClient::new(&base, None).expect("ro client");
        assert!(ro_client.is_read_only());
        let snap = ro_client.fetch_snapshot().await.expect("fetch snap");
        assert_eq!(snap.meta.profile, "2gb");
        assert!(ro_client
            .send_steering(&tui_steering_cmd(
                SteeringAction::PauseProgram {
                    program_id: "hackerone:acme".into()
                },
                "test"
            ))
            .await
            .is_err());

        // 2. Authenticated attach sends POST /api/steer (200 OK & 422 gatekeeper denial).
        let rw_client = AttachClient::new(&base, Some(Zeroizing::new(csrf))).expect("rw client");
        let ok_res = rw_client
            .send_steering(&tui_steering_cmd(
                SteeringAction::PauseProgram {
                    program_id: "hackerone:acme".into(),
                },
                "test",
            ))
            .await
            .expect("200 steer");
        assert!(ok_res.accepted);
        assert_eq!(ok_res.receipt.receipt_blake3, "b".repeat(64));

        let deny_res = rw_client
            .send_steering(&tui_steering_cmd(
                SteeringAction::EmergencyHaltProgram {
                    program_id: "hackerone:acme".into(),
                    reason: "force_deny".into(),
                },
                "test",
            ))
            .await
            .expect("422 parsed cleanly");
        assert!(!deny_res.accepted);

        srv.abort();
    }

    #[tokio::test]
    async fn run_tui_once_succeeds_against_live_daemon_state() {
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

        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[test]
    fn tab_cycling_and_from_number_cover_all_six_tabs() {
        let mut t = TuiTab::OverviewAlerts;
        for expected in 1_u8..=6 {
            assert_eq!(t.number(), expected);
            assert_eq!(TuiTab::from_number(expected), t);
            assert!(!t.short_label().is_empty());
            t = t.next();
        }
        assert_eq!(t, TuiTab::OverviewAlerts);
        assert_eq!(
            TuiTab::OverviewAlerts.prev(),
            TuiTab::GatekeeperScorecardDoctor
        );
        assert_eq!(TuiTab::from_number(0), TuiTab::OverviewAlerts);
        assert_eq!(TuiTab::from_number(99), TuiTab::OverviewAlerts);

        let snap = rich_snapshot();
        let mut view = TuiViewState::new(TuiTab::OverviewAlerts);
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::Tab)),
            TuiKeyIntent::Redraw
        );
        assert_eq!(view.active_tab, TuiTab::ProgramsSteering);
        assert_eq!(
            handle_key_event(&mut view, &snap, press(KeyCode::BackTab)),
            TuiKeyIntent::Redraw
        );
        assert_eq!(view.active_tab, TuiTab::OverviewAlerts);
    }

    #[test]
    fn empty_snapshot_renders_all_6_tabs_cleanly_and_clamps_selection() {
        let mut snap = rich_snapshot();
        snap.alerts.clear();
        snap.alert_counts = AlertCounts::default();
        snap.programs.clear();
        snap.rankings.clear();
        snap.auth_lanes.plan.self_service_account_queue.clear();
        snap.auth_lanes.plan.provisioned_account_wait_queue.clear();
        snap.auth_lanes.sessions.clear();
        snap.hypotheses_and_collisions.hypotheses.clear();
        snap.hypotheses_and_collisions.collision_pivots.clear();
        snap.findings_review.findings.clear();
        snap.gatekeeper_and_health.doctor.degraded_items.clear();

        for tab in TuiTab::ALL {
            let mut view = TuiViewState::new(tab);
            view.selected_row = 42;
            view.clamp_selection(&snap);
            assert_eq!(view.selected_row, 0);
            let frame = render_frame_string(&snap, &view, 90, 24, false);
            assert!(!frame.contains('\x1b'));
            assert!(frame.contains("All systems nominal"));
            for line in frame.lines() {
                assert_eq!(line.chars().count(), 90);
            }
        }
    }

    #[test]
    fn multibyte_utf8_truncation_and_padding_never_panic_on_char_boundaries() {
        let mut snap = rich_snapshot();
        snap.alerts[0].title =
            "🚨 Résumé café 日本語テスト — über-long-endpoint-name-with-unicode-éééé".into();
        snap.programs[0].program_id = "hackerone:café-東京-🚀".into();
        for w in [60_u16, 80, 120] {
            let out = render_frame_string(
                &snap,
                &TuiViewState::new(TuiTab::OverviewAlerts),
                w,
                22,
                false,
            );
            for line in out.lines() {
                assert_eq!(str_display_width(line), usize::from(w));
            }
        }
        assert_eq!(fit_str("日本語テスト", 4), "日…");
        assert_eq!(fit_str("日本語テスト", 5), "日本…");
        assert!(str_display_width(&fit_str("日本語テスト", 4)) <= 4);
        assert_eq!(fit_str("abc", 1), "a");
        assert_eq!(str_display_width(&pad_exact("é", 4)), 4);
        assert_eq!(str_display_width(&pad_exact("日本語テスト", 10)), 10);
    }

    #[test]
    fn gatekeeper_tripwire_and_status_toast_render_clearly() {
        let mut snap = rich_snapshot();
        snap.gatekeeper_and_health
            .gatekeeper
            .telemetry
            .blocked_auto_submit = 1;
        let mut view = TuiViewState::new(TuiTab::GatekeeperScorecardDoctor);
        view.status_toast = Some("Steer DENIED by Gatekeeper: scope_denied".into());
        view.attached_endpoint = Some("http://127.0.0.1:8420".into());
        view.read_only_attach = true;
        view.last_refresh_ok = false;

        let plain = render_frame_string(&snap, &view, 140, 30, false);
        assert!(plain.contains("Gatekeeper:TRIP"));
        assert!(plain.contains("STALE"));
        assert!(plain.contains("STATUS: Steer DENIED by Gatekeeper"));
        assert!(plain.contains("ATTACH(RO):http://127.0.0.1:8420"));

        let colored = render_frame_string(&snap, &view, 140, 30, true);
        assert!(colored.contains(ANSI_RED_BOLD));
    }

    #[test]
    fn scroll_window_keeps_selected_row_centered_and_in_bounds() {
        assert_eq!(scroll_window(0, 5, 10), (0, 5));
        assert_eq!(scroll_window(0, 20, 6), (0, 6));
        assert_eq!(scroll_window(10, 20, 6), (7, 13));
        assert_eq!(scroll_window(19, 20, 6), (14, 20));
    }

    #[tokio::test]
    async fn attach_client_global_pause_and_resume_and_403_handling() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let csrf = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".to_owned();
        let expected_pause = csrf.clone();
        let expected_resume = csrf.clone();

        let app = Router::new()
            .route(
                "/api/pause",
                post(move |headers: HeaderMap| {
                    let exp = expected_pause.clone();
                    async move {
                        let ok = headers.get(CSRF_HEADER_NAME).and_then(|v| v.to_str().ok())
                            == Some(exp.as_str());
                        if ok {
                            (StatusCode::OK, Json(serde_json::json!({"paused": true})))
                        } else {
                            (
                                StatusCode::FORBIDDEN,
                                Json(serde_json::json!({"error": "csrf"})),
                            )
                        }
                    }
                }),
            )
            .route(
                "/api/resume",
                post(move |headers: HeaderMap| {
                    let exp = expected_resume.clone();
                    async move {
                        let ok = headers.get(CSRF_HEADER_NAME).and_then(|v| v.to_str().ok())
                            == Some(exp.as_str());
                        if ok {
                            (StatusCode::OK, Json(serde_json::json!({"paused": false})))
                        } else {
                            (
                                StatusCode::FORBIDDEN,
                                Json(serde_json::json!({"error": "csrf"})),
                            )
                        }
                    }
                }),
            );
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base = format!("http://127.0.0.1:{}", addr.port());
        let bad_client =
            AttachClient::new(&base, Some(Zeroizing::new("wrong".into()))).expect("bad client");
        assert!(bad_client.set_global_paused(true).await.is_err());

        let ok_client = AttachClient::new(&base, Some(Zeroizing::new(csrf))).expect("ok client");
        assert!(ok_client.set_global_paused(true).await.expect("pause"));
        assert!(!ok_client.set_global_paused(false).await.expect("resume"));

        srv.abort();
    }

    #[tokio::test]
    async fn run_tui_once_attach_fetches_live_loopback_snapshot() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open daemon");

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let st = MockAttachState {
            snapshot: rich_snapshot(),
            expected_csrf: "abc".into(),
        };
        let app = Router::new()
            .route("/api/control-plane", get(mock_cp_handler))
            .with_state(st);
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base = format!("http://127.0.0.1:{}", addr.port());
        run_tui(
            daemon.clone(),
            TuiOptions {
                once: true,
                plain: true,
                attach_url: Some(base),
                initial_tab: 4,
                width: Some(120),
                height: Some(30),
                ..TuiOptions::default()
            },
        )
        .await
        .expect("run_tui --once --attach");

        // Non-loopback attach URL fails closed immediately.
        assert!(run_tui(
            daemon.clone(),
            TuiOptions {
                once: true,
                attach_url: Some("http://169.254.169.254:8420".into()),
                ..TuiOptions::default()
            },
        )
        .await
        .is_err());

        srv.abort();
        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[test]
    fn enter_on_pod_memory_pressure_alert_triggers_toggle_global_pause() {
        let mut snap = rich_snapshot();
        snap.alerts.insert(
            0,
            AlertItem {
                id: "alt_mem_crit".into(),
                severity: AlertSeverity::Critical,
                kind: AlertKind::PodMemoryPressure,
                program_id: None,
                asset_canonical: None,
                title: "Pod RAM critical: 91.0%".into(),
                detail: "spawns_paused=true".into(),
                remediation: Some(AlertRemediation {
                    label: "Pause scheduling or inspect heavy children".into(),
                    key_hint: Some("p".into()),
                    steering_action: None,
                    cli_hint: Some("lodestone doctor --json".into()),
                }),
                triggered_at_unix: now_unix_secs(),
            },
        );
        let mut view = TuiViewState::new(TuiTab::OverviewAlerts);
        view.selected_row = 0;
        let intent = handle_key_event(
            &mut view,
            &snap,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        );
        assert_eq!(intent, TuiKeyIntent::ToggleGlobalPause);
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
            target_id: "hackerone:acme".into(),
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
                target_id: "hackerone:acme".into(),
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
            selected_hypotheses: vec![
                EbhDiscovery {
                    rank: 1,
                    program_id: "hackerone:acme".into(),
                    hypothesis_id: "hyp_auth_1".into(),
                    e_value: 245.5,
                    implied_p_upper_bound: 1.0 / 245.5,
                },
                EbhDiscovery {
                    rank: 2,
                    program_id: "hackerone:acme".into(),
                    hypothesis_id: "hyp_cors_2".into(),
                    e_value: 142.0,
                    implied_p_upper_bound: 1.0 / 142.0,
                },
            ],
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
    fn sota_frontiers_render_across_all_6_tabs_plain_and_styled() {
        let snap = populated_frontiers_snapshot();

        for tab in TuiTab::ALL {
            let view = TuiViewState::new(tab);
            for (w, h) in [(80_u16, 24_u16), (140_u16, 36_u16), (160_u16, 45_u16)] {
                let plain = render_frame_string(&snap, &view, w, h, false);
                assert!(
                    !plain.contains('\x1b'),
                    "plain render with SOTA frontiers on {tab:?} ({w}x{h}) must contain ZERO ESC bytes"
                );
                let lines: Vec<&str> = plain.lines().collect();
                assert_eq!(lines.len(), usize::from(h));
                for line in &lines {
                    assert_eq!(
                        str_display_width(line),
                        usize::from(w),
                        "display width mismatch on {tab:?} ({w}x{h}): `{line}`"
                    );
                }

                let styled = render_frame_string(&snap, &view, w, h, true);
                assert!(styled.contains("\x1b["));
            }
        }

        // Tab 1: compact SOTA KPI strip (all 6 indicators).
        let t1 = render_frame_string(
            &snap,
            &TuiViewState::new(TuiTab::OverviewAlerts),
            140,
            32,
            false,
        );
        assert!(t1.contains("ZombieSLAs:1"));
        assert!(t1.contains("PostureReg:3(BF:1)"));
        assert!(t1.contains("BlastOpps:1"));
        assert!(t1.contains("SelfDupsSaved:3"));
        assert!(t1.contains("e-BH Disc:2"));
        assert!(t1.contains("StressAdv:1"));

        // Tab 2: First-Mover Half-Life & Zombie-SLA indicators.
        let t2 = render_frame_string(
            &snap,
            &TuiViewState::new(TuiTab::ProgramsSteering),
            140,
            32,
            false,
        );
        assert!(t2.contains("MinHalfLife:4.5h"));
        assert!(t2.contains("ZombieSLAs:1"));
        assert!(t2.contains("4.5h/OK"));
        assert!(t2.contains("18.0h/ZOMB"));

        // Tab 3: Competition urgency & top EIG-ROI passive next action.
        let t3 = render_frame_string(
            &snap,
            &TuiViewState::new(TuiTab::RankingsQueue),
            140,
            32,
            false,
        );
        assert!(t3.contains("RaceUrg:2.60x"));
        assert!(t3.contains("AuthzDiffCheck"));
        assert!(t3.contains("485.0"));

        // Tab 4: Marginal Test-Account ROI & Algebraic Role-Policy Anomaly counts/summary.
        let t4 = render_frame_string(
            &snap,
            &TuiViewState::new(TuiTab::AuthBatchLanes),
            140,
            32,
            false,
        );
        assert!(t4.contains("Anomalies:2"));
        assert!(t4.contains("PrivInv:1"));
        assert!(t4.contains("BOLA:1"));
        assert!(t4.contains("UnlockEV:+$1850"));
        assert!(t4.contains("2R-Peer"));
        assert!(t4.contains("/api/v2/orgs/{id}/export"));

        // Tab 5: Posture Lattice/Boiling-Frog, Blast-Radius + HHI, Shapley/CVD Bundles.
        let t5 = render_frame_string(
            &snap,
            &TuiViewState::new(TuiTab::HypothesesCollisionsFindings),
            140,
            36,
            false,
        );
        assert!(t5.contains("Regressions:3"));
        assert!(t5.contains("BoilingFrog:1"));
        assert!(t5.contains("BOILING-FROG"));
        assert!(t5.contains("HHI:0.420"));
        assert!(t5.contains("edge.beta.example"));
        assert!(t5.contains("BlastEV:$3150"));
        assert!(t5.contains("Self-Dups Prevented: 3"));
        assert!(t5.contains("fk_root_auth"));

        // Tab 6: Wang-Ramdas Fleet e-BH FDR Certificate & Page e-CUSUM Stress Martingale.
        let t6 = render_frame_string(
            &snap,
            &TuiViewState::new(TuiTab::GatekeeperScorecardDoctor),
            140,
            36,
            false,
        );
        assert!(t6.contains("discoveries=2/12"));
        assert!(t6.contains("alpha_fdr=0.050"));
        assert!(t6.contains("hyp_auth_1"));
        assert!(t6.contains("advisories=1"));
        assert!(t6.contains("throttle=1"));
        assert!(t6.contains("waf.acme.example"));
        assert!(t6.contains("THROTTLE"));
    }

    #[test]
    fn sota_frontiers_tiny_resize_10x5_cwe150_bidi_and_nonfinite_safe() {
        let mut snap = populated_frontiers_snapshot();
        // Inject hostile ANSI CSI/OSC, bidi overrides, newlines, CJK/emoji, and non-finite floats.
        snap.frontiers.race_summary.shortest_half_life_hours = Some(f64::NAN);
        snap.frontiers.race_summary.max_crowd_intensity = f64::INFINITY;
        snap.frontiers.race_summary.zombie_alerts[0].program_id =
            "\x1b[31mFAKE\x1b]52;c;ZXZpbA==\x07\u{202E}日本語\n🚀".into();
        snap.frontiers.race_summary.assessments[0].race_urgency_multiplier = f64::NAN;
        snap.frontiers.posture_regressions.recent_reports[0].origin_key =
            "https://evil.test/\x1b]0;pwned-posture\x07\u{202E}\npath".into();
        snap.frontiers.blast_radius.portfolio_hhi.hhi = f64::NAN;
        snap.frontiers.blast_radius.top_opportunities[0].target_asset_canonical =
            "edge.\x1b[2Jevil\u{202E}\r\n.test".into();
        snap.frontiers.eig_policy_summary[0].target_id =
            "prog:\x1b[33minject\x07\u{202E}東京".into();
        snap.frontiers.eig_policy_summary[0].anomalies[0].resource_template =
            "/api/\x1b[31mred\nline".into();
        if let Some(rc) = snap.frontiers.shapley_clusters.root_cause_clusters.as_mut() {
            rc.bundles[0].primary_root_cause_finding_key = "fk_\x1b[1mbold\x07\u{202E}\nkey".into();
        }
        if let Some(cert) = snap.frontiers.fdr_certificate.as_mut() {
            cert.selected_hypotheses[0].hypothesis_id =
                "hyp_\x1b]0;pwned-fdr\x07\u{202E}\n1".into();
            cert.max_e_value = f64::INFINITY;
        }
        snap.frontiers.compliance_stress.active_advisories[0].origin_key =
            "https://\x1b[31mwaf\x07\u{202E}\n.example".into();
        snap.frontiers.compliance_stress.active_advisories[0].e_value = f64::NAN;

        for tab in TuiTab::ALL {
            let view = TuiViewState::new(tab);
            for (w, h) in [(10_u16, 5_u16), (60_u16, 16_u16), (120_u16, 32_u16)] {
                let plain = render_frame_string(&snap, &view, w, h, false);
                assert!(!plain.contains('\x1b'), "ESC leaked on {tab:?} ({w}x{h})");
                assert!(!plain.contains('\x07'), "BEL leaked on {tab:?} ({w}x{h})");
                assert!(
                    !plain.contains('\u{202E}'),
                    "bidi RLO leaked on {tab:?} ({w}x{h})"
                );
                assert!(!plain.contains("pwned-posture"));
                assert!(!plain.contains("pwned-fdr"));
                assert!(!plain.contains("ZXZpbA=="));
                assert!(!plain.contains("NaN"));
                assert!(!plain.contains("inf"));
                let expected_w = usize::from(w.clamp(60, 240));
                let expected_h = usize::from(h.clamp(16, 120));
                let lines: Vec<&str> = plain.lines().collect();
                assert_eq!(lines.len(), expected_h);
                for line in &lines {
                    assert_eq!(
                        str_display_width(line),
                        expected_w,
                        "display width drift on {tab:?} ({w}x{h}): `{line}`"
                    );
                }
            }
        }
    }

    #[test]
    fn attach_footer_never_truncates_help_or_quit_and_badge_lives_in_top_strip() {
        let mut snap = rich_snapshot();

        for (attached, ro_attach, local_ro, expected_badge_wide, expected_badge_narrow) in [
            (
                Some("http://127.0.0.1:8420"),
                false,
                false,
                "ATTACH:http://127.0.0.1:8420",
                "ATTACH",
            ),
            (
                Some("http://127.0.0.1:8420"),
                true,
                false,
                "ATTACH(RO):http://127.0.0.1:8420",
                "ATTACH(RO)",
            ),
            (None, false, true, "LOCAL(RO)", "LOCAL(RO)"),
        ] {
            snap.meta.read_only = local_ro;
            let mut view = TuiViewState::new(TuiTab::OverviewAlerts);
            view.attached_endpoint = attached.map(str::to_owned);
            view.read_only_attach = ro_attach;

            for width in [80_u16, 120, 140, 160] {
                let frame = render_frame_string(&snap, &view, width, 24, false);
                let lines: Vec<&str> = frame.lines().collect();
                let top_status = lines[1];
                let footer_line = lines[lines.len() - 2];

                // Footer must NEVER truncate [?]Help [q]Quit and must NOT hold ATTACH/LOCAL(RO).
                assert!(
                    footer_line.contains("[?]Help [q]Quit"),
                    "footer truncated at width={width} (badge={expected_badge_narrow}): `{footer_line}`"
                );
                assert!(!footer_line.contains("ATTACH"));
                assert!(!footer_line.contains("LOCAL(RO)"));

                // Top status strip holds the mode badge cleanly alongside ZERO-AUTO-SUBMIT.
                if width >= 120 {
                    assert!(
                        top_status.contains(expected_badge_wide),
                        "top status missing `{expected_badge_wide}` at width={width}: `{top_status}`"
                    );
                } else {
                    assert!(
                        top_status.contains(expected_badge_narrow),
                        "top status missing `{expected_badge_narrow}` at width={width}: `{top_status}`"
                    );
                }
                assert!(
                    top_status.contains("ZERO-AUTO-SUBMIT"),
                    "top status clipped ZERO-AUTO-SUBMIT at width={width}: `{top_status}`"
                );
                for line in &lines {
                    assert_eq!(str_display_width(line), usize::from(width));
                }
            }
        }
    }

    #[tokio::test]
    async fn control_plane_backend_toggle_global_pause_and_steering_local_and_attach() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open daemon");

        let now = now_unix_secs();
        let inc_kind = lodestone_core::AssetKind::WildcardDomain {
            base_domain: "acme-backend.example".into(),
            include_apex: true,
        };
        let mut prog = lodestone_core::ProgramRecord {
            program_id: "hackerone:acme".into(),
            platform: Platform::HackerOne,
            name: "Acme".into(),
            url: "https://hackerone.com/acme".into(),
            active: true,
            offers_bounty: true,
            managed: true,
            policy: lodestone_core::ProgramPolicy::default(),
            payout_table: lodestone_core::PayoutTable::default(),
            includes: vec![lodestone_core::ScopeRule {
                rule_id: lodestone_scope::compute_rule_id(&inc_kind, "*.acme-backend.example", false),
                raw_identifier: "*.acme-backend.example".into(),
                kind: inc_kind,
                canonical: "*.acme-backend.example".into(),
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

        // 1. Local backend toggle_global_pause + fetch_snapshot + apply_steering.
        let local = ControlPlaneBackend::Local(daemon.clone());
        assert!(local.toggle_global_pause(false).await.expect("local pause"));
        assert!(local.fetch_snapshot().await.expect("snap paused").meta.paused);
        assert!(!local.toggle_global_pause(true).await.expect("local resume"));
        assert!(!local.fetch_snapshot().await.expect("snap resumed").meta.paused);
        let outcome = local
            .apply_steering(tui_steering_cmd(
                SteeringAction::PauseProgram {
                    program_id: "hackerone:acme".into(),
                },
                "local backend test",
            ))
            .await
            .expect("local steer");
        assert!(outcome.accepted);

        // 2. Attach backend toggle_global_pause + fetch_snapshot + apply_steering + read-only err.
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let csrf = "11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff".to_owned();
        let st = MockAttachState {
            snapshot: rich_snapshot(),
            expected_csrf: csrf.clone(),
        };
        let app = Router::new()
            .route("/api/control-plane", get(mock_cp_handler))
            .route("/api/steer", post(mock_steer_handler))
            .route(
                "/api/pause",
                post(|| async { (StatusCode::OK, Json(serde_json::json!({"paused": true}))) }),
            )
            .route(
                "/api/resume",
                post(|| async { (StatusCode::OK, Json(serde_json::json!({"paused": false}))) }),
            )
            .with_state(st);
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base = format!("http://127.0.0.1:{}", addr.port());
        let attach_rw = ControlPlaneBackend::Attach(
            AttachClient::new(&base, Some(Zeroizing::new(csrf))).expect("rw"),
        );
        assert!(attach_rw.toggle_global_pause(false).await.expect("attach pause"));
        assert!(!attach_rw.toggle_global_pause(true).await.expect("attach resume"));
        assert_eq!(attach_rw.fetch_snapshot().await.expect("attach snap").meta.profile, "2gb");
        assert!(
            attach_rw
                .apply_steering(tui_steering_cmd(
                    SteeringAction::PauseProgram {
                        program_id: "hackerone:acme".into(),
                    },
                    "attach backend test",
                ))
                .await
                .expect("attach steer")
                .accepted
        );

        let attach_ro = ControlPlaneBackend::Attach(AttachClient::new(&base, None).expect("ro"));
        assert!(attach_ro.toggle_global_pause(false).await.is_err());

        srv.abort();
        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[test]
    fn intent_builders_cover_accounts_unstick_and_all_empty_program_fallbacks() {
        let mut snap = rich_snapshot();

        // Tab 4 with onboarding item already tested; now test Tab 2 with selected program -> 2 roles.
        let mut view = TuiViewState::new(TuiTab::ProgramsSteering);
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('a'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::MarkTestAccountsProvisioned {
                    asset_canonical: None,
                    role_count: 2,
                    ..
                },
                ..
            })
        ));
        assert!(default_roles_vec(0).is_empty());
        assert_eq!(default_roles_vec(1).len(), 1);
        assert_eq!(default_roles_vec(2).len(), 2);

        // Selected program on Tab 2 paused -> ResumeProgram; boosted -> toggle OFF; non-finite RPS -> 1.0 base.
        view.selected_row = 1; // bugcrowd:beta (paused, priority_multiplier=2.0, pin_fast_lane=true)
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('p'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::ResumeProgram { program_id },
                ..
            }) if program_id == "bugcrowd:beta"
        ));
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('b'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::BoostPriority {
                    multiplier,
                    pin_fast_lane: false,
                    ..
                },
                ..
            }) if (multiplier - 1.0).abs() < 1e-6
        ));
        snap.programs[1].effective_rps_cap = f64::NAN;
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('d'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::SetRpsCap { max_rps, .. },
                ..
            }) if (max_rps - 0.5).abs() < 1e-6
        ));

        // Tab switching keys 1, 3, 6, Down/Up/k-at-0, Esc when no overlay, unknown key.
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Char('1'))), TuiKeyIntent::Redraw);
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Char('k'))), TuiKeyIntent::Noop);
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Esc)), TuiKeyIntent::Noop);
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Char('z'))), TuiKeyIntent::Noop);
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Char('3'))), TuiKeyIntent::Redraw);
        assert_eq!(view.active_tab, TuiTab::RankingsQueue);
        // `selected_program` on Tab 3 and `v` pivot on non-Tab-5.
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('f'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::SetFocusMode { .. },
                ..
            })
        ));
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('v'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::ForceNonCollidingPivot { .. },
                ..
            })
        ));
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Char('6'))), TuiKeyIntent::Redraw);
        assert_eq!(view.active_tab, TuiTab::GatekeeperScorecardDoctor);
        // Enter on non-Tab-1 -> Noop.
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Enter)), TuiKeyIntent::Noop);

        // Tab 1 unstick fallbacks: alert without program_id -> dead_letter program -> first program.
        view.active_tab = TuiTab::OverviewAlerts;
        view.selected_row = 0;
        snap.alerts[0].program_id = None;
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('u'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::UnstickProgram { program_id, .. },
                ..
            }) if program_id == "hackerone:acme"
        ));
        snap.programs[0].dead_letter_count = 0;
        snap.programs[0].backoff_count = 0;
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('u'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::UnstickProgram { program_id, .. },
                ..
            }) if program_id == "hackerone:acme"
        ));
        // Alert with remediation = None -> Enter is Noop.
        snap.alerts[0].remediation = None;
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Enter)), TuiKeyIntent::Noop);

        // Empty programs with onboarding item remaining: build_accounts_intent falls back to onboarding item!
        snap.programs.clear();
        view.active_tab = TuiTab::ProgramsSteering;
        assert!(matches!(
            handle_key_event(&mut view, &snap, press(KeyCode::Char('a'))),
            TuiKeyIntent::ExecuteSteering(SteeringCommand {
                action: SteeringAction::MarkTestAccountsProvisioned {
                    asset_canonical: Some(ref a),
                    ..
                },
                ..
            }) if a == "app.acme.example"
        ));

        // Empty programs + empty onboarding + empty pivots -> all builders fall back gracefully!
        snap.auth_lanes.plan.self_service_account_queue.clear();
        snap.auth_lanes.plan.provisioned_account_wait_queue.clear();
        snap.hypotheses_and_collisions.collision_pivots.clear();
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Down)), TuiKeyIntent::Noop);
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Char('p'))), TuiKeyIntent::ToggleGlobalPause);
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Char('u'))), TuiKeyIntent::Redraw);
        assert!(view.status_toast.as_deref().unwrap().contains("unstick"));
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Char('f'))), TuiKeyIntent::Redraw);
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Char('b'))), TuiKeyIntent::Redraw);
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Char('d'))), TuiKeyIntent::Redraw);
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Char('a'))), TuiKeyIntent::Redraw);
        assert!(view.status_toast.as_deref().unwrap().contains("No program or onboarding"));
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Char('v'))), TuiKeyIntent::Redraw);
        assert_eq!(handle_key_event(&mut view, &snap, press(KeyCode::Char('x'))), TuiKeyIntent::Redraw);
    }

    #[test]
    fn format_top_eig_action_summary_covers_empty_execute_and_optimal_stop() {
        use lodestone_valuation::TestAccountRoiPlan;

        assert_eq!(format_top_eig_action_summary(&[]), "none");

        let make_stop = |tid: &str, h: f64, rankings: Vec<EigActionRanking>| EigPolicySummary {
            target_id: tid.into(),
            eig_decision: EigPlanDecision::OptimalStop {
                max_eig_roi: 0.0,
                min_roi_floor: 1.0,
                remaining_entropy_bits: h,
                reason: "converged".into(),
            },
            top_action_rankings: rankings,
            inferred_role_hierarchy: Vec::new(),
            anomalies: Vec::new(),
            test_account_roi: TestAccountRoiPlan {
                target_id: tid.into(),
                current_provisioned_roles: 0,
                has_privileged_role: false,
                recommended_next_tier: None,
                total_unlockable_ev_usd: 0.0,
                tier_rankings: Vec::new(),
            },
            passive_analysis_only: true,
            auto_submit_prohibited: true,
        };

        // 1. Pure OptimalStop (no positive-ROI fallback actions) reports min entropy.
        let pure_stops = vec![
            make_stop("prog:a", 0.45, Vec::new()),
            make_stop("prog:b", 0.12, Vec::new()),
        ];
        assert_eq!(format_top_eig_action_summary(&pure_stops), "OptimalStop(H=0.12b)");

        // 2. OptimalStop with positive-ROI fallback action chooses highest fallback ROI.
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
        let with_fallback = vec![make_stop("prog:c", 0.20, vec![fallback_act])];
        let fb_str = format_top_eig_action_summary(&with_fallback);
        assert!(fb_str.contains("PassiveInspect"));
        assert!(fb_str.contains("112.5"));
        assert!(fb_str.contains("prog:c"));

        // 3. ExecuteAction overrides fallback and picks the higher ROI action.
        let exec_low = EigActionRanking {
            action: ProbeAction::PassiveInspect,
            eig_bits: 0.30,
            prior_entropy_bits: 1.0,
            expected_posterior_entropy_bits: 0.7,
            expected_portfolio_value_usd: 600.0,
            step_cost: 2.0,
            compliance_risk: 0.1,
            eig_roi_usd_bits_per_step: 90.0,
        };
        let exec_high = EigActionRanking {
            action: ProbeAction::AuthzDiffCheck,
            eig_bits: 0.70,
            prior_entropy_bits: 1.2,
            expected_posterior_entropy_bits: 0.5,
            expected_portfolio_value_usd: 2500.0,
            step_cost: 1.5,
            compliance_risk: 0.2,
            eig_roi_usd_bits_per_step: 640.0,
        };
        let mut s1 = make_stop("prog:lo", 0.5, vec![exec_low.clone()]);
        s1.eig_decision = EigPlanDecision::ExecuteAction {
            best: exec_low,
            ranked: Vec::new(),
            reason: "lo".into(),
        };
        let mut s2 = make_stop("prog:hi", 0.5, vec![exec_high.clone()]);
        s2.eig_decision = EigPlanDecision::ExecuteAction {
            best: exec_high,
            ranked: Vec::new(),
            reason: "hi".into(),
        };
        let exec_str = format_top_eig_action_summary(&[s1, s2]);
        assert!(exec_str.contains("AuthzDiffCheck"));
        assert!(exec_str.contains("640.0"));
        assert!(exec_str.contains("prog:hi"));
    }

    #[tokio::test]
    async fn attach_client_error_handling_timeout_500_invalid_json_readonly_and_auto_csrf() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        // 1. CSRF resolution edge cases (env var, oversized file, empty file, invalid UTF-8, dir).
        let dir = tempdir().expect("tempdir");
        assert_eq!(
            resolve_attach_csrf_token_with_env(None, Some("  env_tok_123  "), dir.path())
                .unwrap()
                .as_str(),
            "env_tok_123"
        );
        let csrf_path = dir.path().join(TUI_ATTACH_CSRF_FILENAME);
        std::fs::write(&csrf_path, "x".repeat(300)).unwrap();
        assert!(resolve_attach_csrf_token_with_env(None, None, dir.path()).is_none());
        std::fs::write(&csrf_path, "   \n  ").unwrap();
        assert!(resolve_attach_csrf_token_with_env(None, None, dir.path()).is_none());
        std::fs::write(&csrf_path, [0xff_u8, 0xfe]).unwrap();
        assert!(resolve_attach_csrf_token_with_env(None, None, dir.path()).is_none());
        std::fs::remove_file(&csrf_path).unwrap();
        std::fs::create_dir(&csrf_path).unwrap();
        assert!(resolve_attach_csrf_token_with_env(None, None, dir.path()).is_none());
        std::fs::remove_dir(&csrf_path).unwrap();

        // 2. Mock server cycling HTTP 500 -> invalid JSON -> slow timeout -> valid snapshot.
        let mode = Arc::new(AtomicUsize::new(0));
        let mode_cp = mode.clone();
        let snap_ok = rich_snapshot();
        let app = Router::new()
            .route(
                "/api/control-plane",
                get(move || {
                    let m = mode_cp.load(AtomicOrdering::SeqCst);
                    let snap = snap_ok.clone();
                    async move {
                        match m {
                            0 => (StatusCode::INTERNAL_SERVER_ERROR, "boom 500".to_owned()),
                            1 => (StatusCode::OK, "{not-valid-json".to_owned()),
                            2 => {
                                tokio::time::sleep(Duration::from_millis(500)).await;
                                (StatusCode::OK, serde_json::to_string(&snap).unwrap())
                            }
                            _ => (StatusCode::OK, serde_json::to_string(&snap).unwrap()),
                        }
                    }
                }),
            )
            .route(
                "/api/steer",
                post(|| async { (StatusCode::INTERNAL_SERVER_ERROR, "steer 500") }),
            )
            .route(
                "/api/pause",
                post(|| async { (StatusCode::INTERNAL_SERVER_ERROR, "pause 500") }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let base = format!("http://127.0.0.1:{}", addr.port());

        let fast_client = AttachClient::new_with_timeout(
            &base,
            Some(Zeroizing::new("tok_ok".into())),
            Duration::from_millis(120),
        )
        .expect("fast client");

        // HTTP 500 on fetch_snapshot
        mode.store(0, AtomicOrdering::SeqCst);
        let err_500 = fast_client.fetch_snapshot().await.unwrap_err().to_string();
        assert!(err_500.contains("HTTP 500"));

        // Invalid JSON on fetch_snapshot
        mode.store(1, AtomicOrdering::SeqCst);
        assert!(fast_client.fetch_snapshot().await.is_err());

        // Timeout on fetch_snapshot
        mode.store(2, AtomicOrdering::SeqCst);
        assert!(fast_client.fetch_snapshot().await.is_err());

        // HTTP 500 on send_steering & set_global_paused
        assert!(fast_client
            .send_steering(&tui_steering_cmd(
                SteeringAction::PauseProgram {
                    program_id: "hackerone:acme".into(),
                },
                "err 500"
            ))
            .await
            .is_err());
        assert!(fast_client.set_global_paused(true).await.is_err());

        // Invalid CSRF header chars rejected cleanly
        let bad_hdr_client =
            AttachClient::new(&base, Some(Zeroizing::new("bad\nheader".into()))).unwrap();
        assert!(bad_hdr_client
            .send_steering(&tui_steering_cmd(
                SteeringAction::PauseProgram {
                    program_id: "hackerone:acme".into(),
                },
                "bad hdr"
            ))
            .await
            .is_err());
        assert!(bad_hdr_client.set_global_paused(true).await.is_err());

        // Read-only pause rejection
        let ro_client = AttachClient::new(&base, None).unwrap();
        assert!(ro_client.set_global_paused(true).await.is_err());

        // 3. `run_tui_attach`: missing URL fails; auto-CSRF discovery + RO both succeed WITHOUT opening SQLite.
        assert!(run_tui_attach(dir.path(), TuiOptions::default()).await.is_err());

        mode.store(3, AtomicOrdering::SeqCst);
        std::fs::write(&csrf_path, "auto_discovered_csrf_token_0123456789\n").unwrap();
        run_tui_attach(
            dir.path(),
            TuiOptions {
                once: true,
                plain: true,
                attach_url: Some(base.clone()),
                width: Some(120),
                height: Some(26),
                ..TuiOptions::default()
            },
        )
        .await
        .expect("run_tui_attach auto-CSRF");
        assert!(
            !dir.path().join("lodestone.db").exists(),
            "run_tui_attach must NOT create local SQLite DB"
        );

        std::fs::remove_file(&csrf_path).unwrap();
        run_tui_attach(
            dir.path(),
            TuiOptions {
                once: true,
                plain: true,
                attach_url: Some(base),
                width: Some(120),
                height: Some(26),
                ..TuiOptions::default()
            },
        )
        .await
        .expect("run_tui_attach RO");

        srv.abort();
    }

    #[tokio::test]
    async fn run_interactive_loop_exercises_keys_refresh_steering_pause_draw_and_cancel() {
        use std::collections::VecDeque;
        use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open daemon");
        let now = now_unix_secs();

        // Seed a program so Tab 2 steering actions execute end-to-end.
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

        let backend = ControlPlaneBackend::Local(daemon.clone());
        let initial_snap = backend.fetch_snapshot().await.expect("snap");
        let opts = TuiOptions {
            refresh_ms: 100,
            plain: true,
            width: Some(120),
            height: Some(26),
            ..TuiOptions::default()
        };

        // 1. Drive scripted key sequence covering: help toggle, tab switch, refresh, global pause+resume,
        //    steering trigger (Tab 2 focus mode), resize, ignored focus event, read err, and quit.
        let mut events: VecDeque<io::Result<Event>> = VecDeque::from(vec![
            Ok(Event::Key(press(KeyCode::Char('?')))),
            Err(io::Error::other("frame break 1")),
            Ok(Event::Key(press(KeyCode::Esc))),
            Ok(Event::Key(press(KeyCode::Char('r')))),
            Ok(Event::Key(press(KeyCode::Char('p')))), // pause globally
            Ok(Event::Key(press(KeyCode::Char('p')))), // resume globally
            Ok(Event::Key(press(KeyCode::Char('2')))), // switch to ProgramsSteering
            Ok(Event::Key(press(KeyCode::Char('f')))), // steering: cycle focus mode
            Ok(Event::Resize(120, 26)),
            Ok(Event::FocusGained),
            Ok(Event::Key(press(KeyCode::Char('z')))), // Noop
            Err(io::Error::other("simulated poll break")),
            Ok(Event::Key(press(KeyCode::Char('q')))), // Quit on next tick
        ]);
        let mut draw_buf = Vec::new();
        let mut draw_count = 0_usize;
        run_interactive_loop(
            &backend,
            CancellationToken::new(),
            std::future::pending(),
            initial_snap.clone(),
            TuiViewState::new(TuiTab::OverviewAlerts),
            &opts,
            false,
            || events.pop_front(),
            |snap, view, o, color| {
                draw_count += 1;
                draw_buf.clear();
                draw_frame_to_writer(&mut draw_buf, snap, view, o, color)
            },
        )
        .await
        .expect("interactive loop quit");
        assert!(draw_count >= 3);
        let rendered = String::from_utf8_lossy(&draw_buf);
        assert!(rendered.contains("LODESTONE"));
        assert!(rendered.contains("\r\n"));

        // 2. Exercise periodic refresh tick + CancellationToken exit.
        let cancel = CancellationToken::new();
        let cancel_clone = cancel.clone();
        let mut ticks = 0_usize;
        run_interactive_loop(
            &backend,
            cancel,
            std::future::pending(),
            initial_snap.clone(),
            TuiViewState::new(TuiTab::OverviewAlerts),
            &opts,
            false,
            || None,
            |_, _, _, _| {
                ticks += 1;
                if ticks >= 2 {
                    cancel_clone.cancel();
                }
                Ok(())
            },
        )
        .await
        .expect("interactive loop cancel");
        assert!(ticks >= 2);

        // 3. Exercise shutdown signal branch directly.
        run_interactive_loop(
            &backend,
            CancellationToken::new(),
            std::future::ready(()),
            initial_snap.clone(),
            TuiViewState::new(TuiTab::OverviewAlerts),
            &opts,
            false,
            || None,
            |_, _, _, _| Ok(()),
        )
        .await
        .expect("interactive loop shutdown");

        // 4. Exercise error toasts (refresh error, pause error, Gatekeeper-denied & error steer)
        //    via a mock attach server!
        let fail_cp = Arc::new(AtomicBool::new(true));
        let fail_cp_cl = fail_cp.clone();
        let csrf = "abcd1234abcd1234abcd1234abcd1234abcd1234abcd1234abcd1234abcd1234".to_owned();
        let st = MockAttachState {
            snapshot: rich_snapshot(),
            expected_csrf: csrf.clone(),
        };
        let app = Router::new()
            .route(
                "/api/control-plane",
                get(move |AxumState(s): AxumState<MockAttachState>| {
                    let f = fail_cp_cl.load(AtomicOrdering::SeqCst);
                    async move {
                        if f {
                            (
                                StatusCode::INTERNAL_SERVER_ERROR,
                                Json(serde_json::json!({"error": "cp down"})),
                            )
                        } else {
                            (StatusCode::OK, Json(serde_json::to_value(s.snapshot).unwrap()))
                        }
                    }
                }),
            )
            .route("/api/steer", post(mock_steer_handler))
            .route(
                "/api/pause",
                post(|| async { (StatusCode::FORBIDDEN, Json(serde_json::json!({"error": "no"}))) }),
            )
            .with_state(st);
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let base = format!("http://127.0.0.1:{}", addr.port());

        // 4a. Failing refresh tick, failing 'r', failing 'p', and failing steer (read-only attach).
        let ro_backend = ControlPlaneBackend::Attach(AttachClient::new(&base, None).unwrap());
        let mut err_events: VecDeque<io::Result<Event>> = VecDeque::from(vec![
            Ok(Event::Key(press(KeyCode::Char('r')))),
            Ok(Event::Key(press(KeyCode::Char('p')))),
            Ok(Event::Key(press(KeyCode::Char('2')))),
            Ok(Event::Key(press(KeyCode::Char('f')))),
        ]);
        let err_cancel = CancellationToken::new();
        let err_cancel_cl = err_cancel.clone();
        let mut saw_stale = false;
        let mut err_draws = 0_usize;
        run_interactive_loop(
            &ro_backend,
            err_cancel,
            std::future::pending(),
            rich_snapshot(),
            TuiViewState::new(TuiTab::OverviewAlerts),
            &opts,
            false,
            || err_events.pop_front(),
            |_, view, _, _| {
                err_draws += 1;
                if !view.last_refresh_ok {
                    saw_stale = true;
                }
                if err_draws >= 3 {
                    err_cancel_cl.cancel();
                }
                Ok(())
            },
        )
        .await
        .expect("error loop");
        assert!(saw_stale);

        // 4b. Gatekeeper-denied 422 outcome toast in interactive loop.
        fail_cp.store(false, AtomicOrdering::SeqCst);
        let rw_backend = ControlPlaneBackend::Attach(
            AttachClient::new(&base, Some(Zeroizing::new(csrf))).unwrap(),
        );
        let mut deny_snap = rich_snapshot();
        // Inject a Tab 1 alert whose remediation triggers mock_steer_handler's `force_deny` 422!
        deny_snap.alerts[0].remediation = Some(AlertRemediation {
            label: "Force deny".into(),
            key_hint: Some("Enter".into()),
            steering_action: Some(SteeringAction::EmergencyHaltProgram {
                program_id: "hackerone:acme".into(),
                reason: "force_deny".into(),
            }),
            cli_hint: None,
        });
        let mut deny_events: VecDeque<Option<io::Result<Event>>> = VecDeque::from(vec![
            Some(Ok(Event::Key(press(KeyCode::Enter)))),
            None, // flush draw after Gatekeeper denial toast before quitting
            Some(Ok(Event::Key(press(KeyCode::Char('q'))))),
        ]);
        let mut saw_denied = false;
        run_interactive_loop(
            &rw_backend,
            CancellationToken::new(),
            std::future::pending(),
            deny_snap,
            TuiViewState::new(TuiTab::OverviewAlerts),
            &opts,
            false,
            || deny_events.pop_front().flatten(),
            |_, view, _, _| {
                if view
                    .status_toast
                    .as_deref()
                    .is_some_and(|t| t.contains("DENIED by Gatekeeper"))
                {
                    saw_denied = true;
                }
                Ok(())
            },
        )
        .await
        .expect("deny loop");
        assert!(saw_denied);

        // Also test resolve_frame_dims defaults (width/height = None).
        let (ow, oh) = resolve_frame_dims(&TuiOptions::default(), true);
        assert_eq!((ow, oh), (120, 36));
        let (iw, ih) = resolve_frame_dims(&TuiOptions::default(), false);
        assert!((60..=240).contains(&iw));
        assert!((16..=120).contains(&ih));

        srv.abort();
        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[test]
    fn render_branch_coverage_styles_helpers_and_edge_variants() {
        use lodestone_valuation::{
            PolicyAnomaly, PolicyVerb, ProgramLiquidityAssessment, TestAccountTierRoi,
        };

        // Helper unit branches.
        assert_eq!(format_half_life(-1.0), "-");
        assert_eq!(format_half_life(f64::NAN), "-");
        assert_eq!(format_half_life(1200.0), ">999h");
        assert_eq!(format_half_life(150.4), "150h");
        assert_eq!(format_half_life(12.34), "12.3h");
        assert_eq!(short_zombie_tag(ZombieProgramVerdict::SlowSlaDegraded), "SLOW");
        assert_eq!(short_account_tier(TestAccountTier::SingleUserAccount), "1R-User");
        assert_eq!(short_account_tier(TestAccountTier::PrivilegedAdminAccount), "Priv-Admin");
        assert_eq!(short_stress_level(ComplianceStressLevel::Healthy), "OK");
        assert_eq!(short_stress_level(ComplianceStressLevel::ElevatedWarn), "WARN");
        assert_eq!(short_focus(ProgramFocusMode::FreshDeltasOnly), "deltas");
        assert_eq!(short_focus(ProgramFocusMode::CredentialedOnly), "cred_only");
        assert_eq!(char_display_width('\u{0301}'), 0);
        assert_eq!(char_display_width('\u{200B}'), 0);
        assert_eq!(fit_str("abc", 0), "");
        assert_eq!(fit_str("日本語", 1), "…");
        assert_eq!(pad_exact("日本語", 4), "日… ");
        assert!(validate_loopback_attach_url("http://127.0.0.1:0").is_err());
        assert!(validate_loopback_attach_url("http://127.0.0.1:\x078420").is_err());

        // Exercise alternate render styles & enum variants across all 6 tabs.
        let mut snap = populated_frontiers_snapshot();
        snap.meta.paused = true;
        // Remove critical alert so top banner shows WARN and alerts table shows INFO.
        snap.alerts.remove(0);
        snap.alerts[0].remediation = None;
        snap.alerts.push(AlertItem {
            id: "alt_info_1".into(),
            severity: AlertSeverity::Info,
            kind: AlertKind::DependencyDegraded,
            program_id: None,
            asset_canonical: None,
            title: "Optional sibling tool not built".into(),
            detail: "info detail".into(),
            remediation: None,
            triggered_at_unix: 1_750_000_000,
        });
        snap.alert_counts = AlertCounts::from_alerts(&snap.alerts);

        // Programs: HALTED + INACT + SlowSlaDegraded + zombie-only fallback (without assessment).
        snap.programs[0].emergency_halted = true;
        snap.programs[1].paused = false;
        snap.programs[1].active = false;
        snap.programs[1].focus_mode = ProgramFocusMode::FreshDeltasOnly;
        snap.frontiers.race_summary.assessments.clear();
        snap.frontiers.race_summary.zombie_alerts = vec![ProgramLiquidityAssessment {
            program_id: "bugcrowd:beta".into(),
            expected_triage_hours: 180.0,
            expected_payout_hours: 400.0,
            p_responsive: 0.60,
            sla_liquidity_factor: 0.45,
            verdict: ZombieProgramVerdict::SlowSlaDegraded,
            recommended_throttle_factor: 0.5,
            rationale: "slow".into(),
        }];

        // Rankings: ExplorationFloor + PartialOverlap + empty tags/cwes, and EvExploitation + HighCollision.
        let mut r2 = snap.rankings[0].clone();
        r2.entry.allocation_slice = AllocationSlice::ExplorationFloor;
        r2.collision_verdict = CollisionVerdict::PartialOverlap;
        r2.rarity.rare_corner_reasons.clear();
        r2.entry.recommended_cwes.clear();
        let mut r3 = snap.rankings[0].clone();
        r3.entry.allocation_slice = AllocationSlice::EvExploitation;
        r3.collision_verdict = CollisionVerdict::HighCollisionDuplicate;
        snap.rankings.push(r2);
        snap.rankings.push(r3);

        // Auth lanes: BFLA anomaly, ImmediateUnauth/ImmediateCredentialed lanes, self_signup=true without hints, session without asset/exp.
        snap.frontiers.eig_policy_summary[0].anomalies = vec![PolicyAnomaly {
            kind: PolicyAnomalyKind::VerbMethodSymmetryGap,
            resource_template: "/api/v2/delete".into(),
            verb: PolicyVerb::Delete,
            involved_roles: vec!["user_a".into()],
            confidence: 0.75,
            recommended_action: ProbeAction::AuthzDiffCheck,
            rationale: "verb gap".into(),
            requires_human_review: true,
        }];
        snap.frontiers.eig_policy_summary[0].test_account_roi.tier_rankings = vec![
            TestAccountTierRoi {
                tier: TestAccountTier::SingleUserAccount,
                already_provisioned: false,
                unlocked_surface_count: 3,
                estimated_eig_bits_gain: 0.4,
                unlocked_ev_usd: 900.0,
                effort_cost: 1.0,
                marginal_roi_score: 500.0,
                rationale: "1r".into(),
            },
        ];
        snap.auth_lanes.plan.self_service_account_queue[0].program_email_rule = None;
        snap.auth_lanes.plan.self_service_account_queue[0].signup_url_hints.clear();
        snap.auth_lanes.plan.self_service_account_queue[0].lane = BatchExecutionLane::ImmediateUnauth;
        snap.auth_lanes.plan.provisioned_account_wait_queue[0].lane =
            BatchExecutionLane::ImmediateCredentialed;
        snap.auth_lanes.sessions[0].asset_canonical = None;
        snap.auth_lanes.sessions[0].expires_at_unix = None;

        // Findings/Pivots: non-pending finding, posture regression without boiling-frog, blast radius vendor-only.
        snap.findings_review.findings[0].status = FindingStatus::Candidate;
        snap.frontiers.posture_regressions.total_boiling_frog_alerts = 0;
        snap.frontiers.posture_regressions.recent_reports[0].boiling_frog_alert = None;
        snap.frontiers.blast_radius.top_opportunities.clear();

        // Gatekeeper/Doctor: non-Allow receipt, crc_threshold=None, auto_demoted=true, ElevatedWarn stress, info degraded item.
        snap.gatekeeper_and_health.gatekeeper.recent_receipts[0].verdict =
            GatekeeperVerdict::Reroute {
                reason: lodestone_core::DerailmentReason::ScopeDenied,
                suggested_fallback: "passive_inspect".into(),
            };
        snap.gatekeeper_and_health.scorecard.crc_threshold = None;
        snap.gatekeeper_and_health.scorecard.crc_target_alpha = None;
        snap.gatekeeper_and_health.scorecard.crc_empirical_risk = None;
        snap.gatekeeper_and_health.scorecard.auto_demoted = true;
        snap.frontiers.compliance_stress.active_advisories[0].level =
            ComplianceStressLevel::ElevatedWarn;
        snap.gatekeeper_and_health.doctor.degraded_items[0].category = "sibling".into();

        for tab in TuiTab::ALL {
            let mut view = TuiViewState::new(tab);
            view.last_refresh_ok = false; // PAUSED(STALE)
            let styled = render_frame_string(&snap, &view, 80, 20, true);
            assert!(styled.contains("\x1b["));
            let wide = render_frame_string(&snap, &view, 140, 28, false);
            assert!(!wide.contains('\x1b'));
        }

        // Also exercise Healthy compliance stress with tracked_origins > 0 and compact Tab 6 budget (< 14).
        snap.frontiers.compliance_stress.active_advisories.clear();
        snap.frontiers.race_summary.zombie_program_count = 0;
        snap.frontiers.posture_regressions.total_regressions_detected = 0;
        let t1_cyan = render_frame_string(
            &snap,
            &TuiViewState::new(TuiTab::OverviewAlerts),
            120,
            24,
            true,
        );
        assert!(t1_cyan.contains("\x1b["));
        let t6_tiny = render_frame_string(
            &snap,
            &TuiViewState::new(TuiTab::GatekeeperScorecardDoctor),
            100,
            16,
            false,
        );
        assert!(!t6_tiny.contains('\x1b'));
    }

    mod prop_tests {
        use proptest::prelude::*;

        use super::{fit_str, pad_exact, sanitize_cell, str_display_width};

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
            fn proptest_fit_str_and_pad_exact_invariants(
                raw in ".*",
                max_cols in 0usize..=160,
            ) {
                let fitted = fit_str(&raw, max_cols);
                prop_assert!(
                    str_display_width(&fitted) <= max_cols,
                    "fit_str exceeded max_cols={max_cols}: width={} str={fitted:?}",
                    str_display_width(&fitted)
                );
                prop_assert!(
                    !has_forbidden_terminal_chars(&fitted),
                    "fit_str leaked forbidden terminal char in `{fitted:?}`"
                );

                if max_cols >= 1 {
                    let clean = sanitize_cell(&raw);
                    let padded = pad_exact(&clean, max_cols);
                    prop_assert_eq!(str_display_width(&padded), max_cols);
                }
            }
        }
    }

    #[test]
    fn tui_tab_prev_and_overview_alert_program_selection_and_stress_sorting() {
        let mut tab = TuiTab::OverviewAlerts;
        let expected_prev = [
            TuiTab::GatekeeperScorecardDoctor,
            TuiTab::HypothesesCollisionsFindings,
            TuiTab::AuthBatchLanes,
            TuiTab::RankingsQueue,
            TuiTab::ProgramsSteering,
            TuiTab::OverviewAlerts,
        ];
        for exp in expected_prev {
            tab = tab.prev();
            assert_eq!(tab, exp);
        }

        let mut snap = rich_snapshot();
        let view = TuiViewState::new(TuiTab::OverviewAlerts);
        assert_eq!(
            selected_program(&view, &snap).map(|p| p.program_id.as_str()),
            Some("hackerone:acme")
        );

        // Multiple compliance stress advisories exercise sorting comparator.
        snap.frontiers.compliance_stress.tracked_origins = 2;
        snap.frontiers.compliance_stress.active_advisories = vec![
            lodestone_valuation::ComplianceThrottleAdvisory {
                origin_key: "https://a.acme.example".into(),
                level: lodestone_valuation::ComplianceStressLevel::ElevatedWarn,
                e_value: 25.0,
                ville_threshold: 100.0,
                alpha_false_pause: 0.01,
                recommended_rps_scale: 0.75,
                observations: 12,
                ewma_stress: 0.4,
                reason: std::borrow::Cow::Borrowed("elevated 429 rate"),
            },
            lodestone_valuation::ComplianceThrottleAdvisory {
                origin_key: "https://b.acme.example".into(),
                level: lodestone_valuation::ComplianceStressLevel::ThrottleRequired,
                e_value: 120.0,
                ville_threshold: 100.0,
                alpha_false_pause: 0.01,
                recommended_rps_scale: 0.25,
                observations: 20,
                ewma_stress: 0.85,
                reason: std::borrow::Cow::Borrowed("sustained waf challenge"),
            },
        ];
        let mut view6 = TuiViewState::new(TuiTab::GatekeeperScorecardDoctor);
        view6.selected_row = 0;
        let rendered = render_frame_string(&snap, &view6, 120, 42, false);
        assert!(rendered.contains("a.acme.example") || rendered.contains("b.acme.example"));
    }
}
