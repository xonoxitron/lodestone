//! Complete `clap` CLI surface for `lodestone` covering all 29 top-level subcommands (`init`,
//! `doctor`, `scope`, `chaos`, `rank`, `scorecard`, `run`, `daemon`, `replay`, `sync`,
//! `findings`, `verify-evidence`, `export`, `ui`, `tui`, `steer`, `alerts`, `footprint`,
//! `collision`, `gatekeeper`, `race`, `drift`, `blast-radius`, `policy-matrix`, `search`,
//! `ingest-har`, `mcp`, `demo`, `bench` — 49 leaf commands total).

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use lodestone_core::{
    now_unix_secs, sanitize_ansi_cwe150, DeltaEventKind, EvidenceBundleV1, FindingSeverity,
    ScopeAction, ScopeCandidate, ScopeEvaluator, SecretRedactor, ShardConfig,
};
use lodestone_evidence::{
    emit_sarif_json, verify_evidence_bundle, verifying_key_from_hex, CollisionCandidate,
    SarifExportOptions,
};
use lodestone_runner::TargetFootprintInput;
use lodestone_scope::{diff_program_records, ChaosSyncConfig, DEFAULT_CHAOS_SYNC_CONCURRENCY};
use owo_colors::OwoColorize;
use tokio_util::sync::CancellationToken;
use tracing::warn;
use tracing_subscriber::EnvFilter;

use crate::config::{parse_pod_profile, pod_profile_slug, LodestoneConfig};
use crate::control_plane::{
    memory_pressure_label, AlertCounts, AlertItem, AlertSeverity, BlastRadiusSnapshot,
    CollisionCheckQuery, CompetitionRaceSummary, GatekeeperStatusSnapshot, ProgramFocusMode,
    SteeringAction, SteeringCommand, MAX_PRIORITY_BOOST, MIN_PRIORITY_BOOST,
};
use crate::daemon::{DaemonState, HarIngestReport, RankedTargetEntry};
use crate::demo::{run_benchmarks, run_demo};
use crate::mcp::{McpProfile, McpServer};
use crate::tui::{run_tui, run_tui_attach, TuiOptions};
use crate::ui::start_ui_server;

/// Hard file size ceiling (`16 MiB`) for `lodestone verify-evidence` reads.
const MAX_EVIDENCE_FILE_BYTES: usize = 16 * 1024 * 1024;

/// LODESTONE — Pure-Safe-Rust Autonomous Bug Bounty & Coordinated Vulnerability Disclosure Engine.
#[derive(Debug, Parser)]
#[command(
    name = "lodestone",
    version,
    about = "Pure-Safe-Rust Autonomous ASM, Quantitative Valuation, LeJEPA/Laya Micro-AI & Zero-Auto-Submission CVD Engine"
)]
pub struct Cli {
    /// Path to declarative `lodestone.toml` configuration file.
    #[arg(long, global = true, env = "LODESTONE_CONFIG")]
    pub config: Option<PathBuf>,

    /// Emit machine-readable JSON on stdout.
    #[arg(long, global = true)]
    pub json: bool,

    /// Disable ANSI color styling in terminal output.
    #[arg(long, global = true)]
    pub no_color: bool,

    /// Emit secret-redacted diagnostic JSONL trace events to stderr (stdout stays 100% pure).
    #[arg(long, global = true, env = "LODESTONE_TRACE_JSONL")]
    pub trace_jsonl: bool,

    /// Override hardware pod profile (`2gb`, `4gb`, or `8gb`).
    #[arg(long, env = "LODESTONE_PROFILE")]
    pub profile: Option<String>,

    /// Override persistent working directory (`lodestone.db`, evidence, exports).
    #[arg(long, global = true, env = "LODESTONE_DATA_DIR")]
    pub data_dir: Option<PathBuf>,

    /// Brokerless fleet shard index (`0 <= index < shard_total`).
    #[arg(long, global = true, env = "LODESTONE_SHARD_INDEX")]
    pub shard_index: Option<u32>,

    /// Total shards in brokerless pod fleet (`>= 1`).
    #[arg(long, global = true, env = "LODESTONE_SHARD_TOTAL")]
    pub shard_total: Option<u32>,

    /// Subcommand to execute.
    #[command(subcommand)]
    pub command: Commands,
}

/// Top-level `lodestone` CLI subcommands.
#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Scaffold a validated `lodestone.toml` and initialize persistent data directories.
    Init(InitArgs),
    /// Inspect all 17 recon binaries (16 PD + massdns), 11 public sibling suite tools, cgroup watchdog, and CVD readiness.
    Doctor,
    /// Manage multi-platform bug bounty scopes, diffs, AST evaluations, and sibling policy exports.
    Scope {
        /// Scope subcommand.
        #[command(subcommand)]
        action: ScopeCommands,
    },
    /// First-class `https://chaos.projectdiscovery.io/` zero-key sync, diff, status, and Boresight 2M seeding.
    Chaos {
        /// Chaos subcommand.
        #[command(subcommand)]
        action: ChaosCommands,
    },
    /// Rank top authorized targets by Tier-0 EV, contextual bandit, and Knapsack slice.
    Rank {
        /// Maximum number of ranked entries to print.
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Display LeJEPA/Venn-Abers Brier, BSS, ECE, STADS pod-hours saved, Auto-Demotion, and optional e-BH FDR certificate.
    Scorecard {
        /// Attach Frontier 6 Wang-Ramdas fleet e-BH FDR certificate and passive compliance stress martingale status.
        #[arg(long)]
        fdr: bool,
    },
    /// Execute bounded autonomous scheduling cycles and exit cleanly.
    Run {
        /// Number of cycles to run (`>= 1`).
        #[arg(long, default_value_t = 1)]
        cycles: u32,
        /// Explicitly authorize active ProjectDiscovery stages (`httpx`/`tlsx`, `katana`, `naabu`, `nuclei`)
        /// strictly routed through loopback `ScopeEgressProxy`, `CompiledScopeAst`, and `BehavioralGatekeeper`.
        #[arg(long)]
        authorized_active: bool,
    },
    /// Run the long-lived autonomous pod daemon with active cgroup watchdog and optional local UI.
    Daemon {
        /// Also launch the embedded loopback telemetry dashboard (`runtime.ui_bind`).
        #[arg(long)]
        with_ui: bool,
        /// Optional maximum ticks before clean shutdown (useful for smoke tests).
        #[arg(long)]
        max_cycles: Option<u32>,
        /// Explicitly authorize active ProjectDiscovery stages (`httpx`/`tlsx`, `katana`, `naabu`, `nuclei`)
        /// strictly routed through loopback `ScopeEgressProxy`, `CompiledScopeAst`, and `BehavioralGatekeeper`.
        #[arg(long)]
        authorized_active: bool,
    },
    /// Deterministically replay offline scope fixtures through AST, diff, valuation, and Tier-1 AI.
    Replay {
        /// Directory containing offline scope fixture `.json` files.
        #[arg(long)]
        dir: PathBuf,
    },
    /// Brokerless Jump-Hash fleet CRDT delta-snapshot export, verified import, and sync status.
    Sync {
        /// Sync subcommand.
        #[command(subcommand)]
        action: SyncCommands,
    },
    /// Inspect corroborated findings, details, and cross-layer ChainGraph compound chains.
    Findings {
        /// Findings subcommand.
        #[command(subcommand)]
        action: FindingsCommands,
    },
    /// Independently verify a sealed RFC 6962 Merkle v2 + Ed25519 `evidence-bundle.json` offline.
    VerifyEvidence {
        /// Path to `evidence-bundle.json`.
        bundle: PathBuf,
        /// Optional expected 64-hex Ed25519 public key (anti-downgrade pin).
        #[arg(long)]
        pubkey: Option<String>,
    },
    /// Export SARIF 2.1.0, `caplock.toml`, `L.A.Z.A.R.U.S.` `allow.txt`, or `bounty-report-studio` CVD draft.
    Export(ExportArgs),
    /// Launch the embedded loopback-only Axum + SSE telemetry & control dashboard.
    Ui {
        /// Loopback bind address (default `127.0.0.1:8420`; non-loopback rejected fail-closed).
        #[arg(long)]
        bind: Option<String>,
        /// Run dashboard in strictly read-only mode (returns HTTP 403 on all mutations).
        #[arg(long)]
        read_only: bool,
    },
    /// Launch the interactive Pure-Rust terminal control console (`--once`/`--plain`/`--attach`).
    Tui {
        /// Render a single deterministic frame to stdout and exit (no TTY required).
        #[arg(long)]
        once: bool,
        /// Disable ANSI color styling (`\x1b`-free deterministic text).
        #[arg(long)]
        plain: bool,
        /// Auto-refresh interval in milliseconds (`100..=60000`).
        #[arg(long, default_value_t = 1000)]
        refresh_ms: u64,
        /// Attach to a running loopback `lodestone ui` daemon URL (e.g. `http://127.0.0.1:8420`).
        #[arg(long)]
        attach: Option<String>,
        /// Optional 256-bit hex CSRF token for `--attach` steering mutations.
        /// Prefer `LODESTONE_UI_CSRF` env var or automatic `<data_dir>/ui-session.csrf` file
        /// rather than CLI argv (which is visible to local users in `/proc/<pid>/cmdline`).
        #[arg(long, env = "LODESTONE_UI_CSRF")]
        csrf_token: Option<String>,
        /// Initial active control-plane tab (`1..=6`).
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=6))]
        tab: u8,
        /// Optional fixed terminal column width override.
        #[arg(long)]
        width: Option<u16>,
        /// Optional fixed terminal row height override.
        #[arg(long)]
        height: Option<u16>,
    },
    /// Apply live per-bounty steering overrides gated by `BehavioralGatekeeper` (zero auto-submit).
    Steer {
        /// Per-bounty steering action to execute.
        #[command(subcommand)]
        action: SteerCommands,
    },
    /// Inspect prioritized control-plane alerts (`critical > warn > info`) with remediation hints.
    Alerts {
        /// Optional severity filter (`critical`, `warn`, `info`).
        #[arg(long, value_enum)]
        severity: Option<CliAlertSeverity>,
        /// Optional program ID filter.
        #[arg(long)]
        program: Option<String>,
    },
    /// Classify passive auth footprints and partition shard targets into 4 parallel execution lanes.
    Footprint {
        /// Optional JSON file containing a `Vec<TargetFootprintInput>` fixture (`<= 16 MiB`).
        #[arg(long)]
        fixture: Option<PathBuf>,
        /// Maximum network-scannable targets to evaluate (default `200`).
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Evaluate 5-axis prior-art duplicate collision and propose ranked non-colliding research pivots.
    Collision {
        /// Stored `finding_key` to check.
        #[arg(long)]
        finding_key: Option<String>,
        /// Owning program ID (required for `--hypothesis-id` or ad-hoc candidate checks).
        #[arg(long)]
        program: Option<String>,
        /// Stored `hypothesis_id` to check (requires `--program`).
        #[arg(long)]
        hypothesis_id: Option<String>,
        /// Ad-hoc candidate title.
        #[arg(long)]
        title: Option<String>,
        /// Optional ad-hoc candidate CWE identifier (e.g. `CWE-639`).
        #[arg(long)]
        cwe: Option<String>,
        /// Ad-hoc candidate target host or URL.
        #[arg(long)]
        target: Option<String>,
        /// Optional ad-hoc candidate component or stack label.
        #[arg(long)]
        component: Option<String>,
    },
    /// Inspect `BehavioralGatekeeper` policy, tripwire telemetry, and BLAKE3 receipt-chain validity.
    Gatekeeper,
    /// Evaluate Frontier 1 First-Mover Duplicate-Race half-lives, Hawkes crowd pressure & zombie SLA liquidity.
    Race {
        /// Optional program ID filter.
        #[arg(long)]
        program: Option<String>,
        /// Maximum prioritized programs to evaluate (default `64`, sorted by bounty/priority/EV).
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Inspect Frontier 2 passive 6-axis security-posture lattice regressions & Page-Hinkley boiling-frog drift.
    Drift {
        /// Optional program ID filter.
        #[arg(long)]
        program: Option<String>,
    },
    /// Run Frontier 3 FIDES-gated cross-program authorized blast-radius correlation & portfolio vendor HHI.
    BlastRadius {
        /// Optional source program ID to correlate against other active authorized programs.
        #[arg(long)]
        program: Option<String>,
        /// Maximum prioritized programs to index (default `64`, sorted by bounty/priority/EV).
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Audit Frontier 4 multi-hypothesis EIG-ROI action plans, passive role-policy anomalies & test-account ROI.
    PolicyMatrix {
        /// Optional program ID filter.
        #[arg(long)]
        program: Option<String>,
        /// Maximum prioritized programs to audit (default `16`, sorted by bounty/priority/EV).
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Full-text BM25 search across indexed programs, assets, findings, and hypotheses (SQLite FTS5).
    Search {
        /// Search query string (safely tokenized for FTS5 prefix & phrase matching).
        query: String,
        /// Optional entity kind filter (`program`, `asset`, `finding`, `hypothesis`).
        #[arg(long, value_enum)]
        kind: Option<CliSearchKind>,
        /// Optional canonical program ID filter.
        #[arg(long)]
        program: Option<String>,
        /// Maximum number of ranked hits to return.
        #[arg(long, default_value_t = 25)]
        limit: usize,
    },
    /// Ingest an offline HAR 1.2 browser archive (`<= 16 MiB`) fail-closed into assets, graph, and posture.
    IngestHar {
        /// Owning canonical program ID (e.g. `hackerone:acme`).
        #[arg(long)]
        program: String,
        /// Path to local HAR 1.2 JSON file.
        #[arg(long)]
        file: PathBuf,
    },
    /// Start the zero-dep stdio JSON-RPC 2.0 MCP server (`2025-11-25`).
    Mcp {
        /// Tool profile: `core` (22 read-only tools) or `full` (27 tools, zero auto-submit).
        #[arg(id = "mcp_profile", long = "profile", value_enum, default_value_t = CliMcpProfile::Core)]
        profile: CliMcpProfile,
        /// Workspace root confining all MCP file paths.
        #[arg(long, default_value = ".")]
        workspace_root: PathBuf,
    },
    /// Run the 100% zero-network E2E showcase across all 9 crates + loopback digital twin.
    Demo {
        /// Output directory for demo artifacts (policies, Merkle bundle, SARIF, CVD package).
        #[arg(long, default_value = "./lodestone-out/demo")]
        out_dir: PathBuf,
    },
    /// Run live Tier-0+1 RSS (`<= 50 MiB`), 10k-job Knapsack, and LeJEPA latency benchmarks.
    Bench,
}

/// Arguments for `lodestone init`.
#[derive(Debug, Args)]
pub struct InitArgs {
    /// Destination path for generated TOML config file.
    #[arg(long, default_value = "./lodestone.toml")]
    pub out: PathBuf,
    /// Overwrite existing file if present.
    #[arg(long)]
    pub force: bool,
}

/// CLI enum wrapper for [`ScopeAction`] rejecting typos fail-closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliScopeAction {
    /// Passive intelligence evaluation only.
    #[value(name = "passive")]
    Passive,
    /// Bounded active non-destructive probing within scope.
    #[value(name = "active_safe", alias = "active-safe")]
    ActiveSafe,
    /// Opt-in authorized read-only multi-role differential auth auditing.
    #[value(name = "authorized_auth_diff", alias = "authorized-auth-diff")]
    AuthorizedAuthDiff,
    /// Authorized whitebox source repository analysis.
    #[value(name = "whitebox_repo", alias = "whitebox-repo")]
    WhiteboxRepo,
}

impl From<CliScopeAction> for ScopeAction {
    fn from(value: CliScopeAction) -> Self {
        match value {
            CliScopeAction::Passive => Self::Passive,
            CliScopeAction::ActiveSafe => Self::ActiveSafe,
            CliScopeAction::AuthorizedAuthDiff => Self::AuthorizedAuthDiff,
            CliScopeAction::WhiteboxRepo => Self::WhiteboxRepo,
        }
    }
}

/// Subcommands under `lodestone scope`.
#[derive(Debug, Subcommand)]
pub enum ScopeCommands {
    /// Synchronize configured local fixtures and/or public bug bounty feeds.
    Sync {
        /// Only ingest local fixtures without making external HTTP calls.
        #[arg(long)]
        offline_only: bool,
    },
    /// Show recent cryptographic scope diff events stored in SQLite.
    Diff {
        /// Optional program ID filter.
        #[arg(long)]
        program: Option<String>,
        /// Maximum events to display.
        #[arg(long, default_value_t = 30)]
        limit: usize,
    },
    /// Evaluate a candidate host, URL, or IP against the compiled fail-closed Scope AST.
    Eval {
        /// Candidate host, URL, or IP literal.
        target: String,
        /// Action mode (`passive`, `active_safe`, `authorized_auth_diff`, `whitebox_repo`).
        #[arg(long, value_enum, default_value_t = CliScopeAction::ActiveSafe)]
        action: CliScopeAction,
    },
    /// Export `caplock.toml` and `L.A.Z.A.R.U.S.` `allow.txt` (+ optional `allow.sig`) for a program.
    Export {
        /// Canonical program ID (e.g. `hackerone:acme`).
        #[arg(long)]
        program: String,
        /// Output directory.
        #[arg(long)]
        out_dir: PathBuf,
    },
}

/// Subcommands under `lodestone chaos`.
#[derive(Debug, Subcommand)]
pub enum ChaosCommands {
    /// Sync tracked programs against `https://chaos-data.projectdiscovery.io/index.json` (zero-key).
    Sync {
        /// Inspect `index.json` statistics only without downloading `.zip` archives.
        #[arg(long)]
        dry_run: bool,
        /// Optional offline Chaos `index.json` fixture file.
        #[arg(long)]
        fixture: Option<PathBuf>,
        /// Optional canonical program ID (e.g. `hackerone:twilio`) or handle slug filter.
        #[arg(long)]
        program: Option<String>,
        /// Maximum changed `.zip` archives to stream per run (defaults to `25` unfiltered live; `0` = unlimited).
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Display Chaos subdomain diff events emitted into the 20% Fast-Lane.
    Diff {
        /// Optional program ID filter.
        #[arg(long)]
        program: Option<String>,
        /// Maximum events to show.
        #[arg(long, default_value_t = 30)]
        limit: usize,
    },
    /// Show tracked Chaos program watermarks and compressed membership hash counts.
    Status,
    /// Cold-start seed Chaos hash watermarks read-only from local `boresight` 2M `.txt.gz` files.
    SeedBoresight {
        /// Optional single HackerOne handle filter (e.g. `shopify`).
        #[arg(long)]
        handle: Option<String>,
    },
}

/// Subcommands under `lodestone sync`.
#[derive(Debug, Subcommand)]
pub enum SyncCommands {
    /// Export a signed RFC 6962 Merkle v2 + Ed25519 CRDT delta bundle since `cursor_from`.
    Export {
        /// Starting logical sync sequence cursor (default `0`).
        #[arg(long, default_value_t = 0)]
        since: i64,
        /// Output bundle JSON path.
        #[arg(long)]
        out: PathBuf,
    },
    /// Cryptographically verify and CRDT-merge a signed peer delta bundle.
    Import {
        /// Input bundle JSON path.
        bundle: PathBuf,
        /// Trusted peer 64-hex Ed25519 verifying key.
        #[arg(long)]
        pubkey: String,
    },
    /// Show shard identity, local sync cursor, and peer sync cursors.
    Status,
}

/// Subcommands under `lodestone findings`.
#[derive(Debug, Subcommand)]
pub enum FindingsCommands {
    /// List findings stored in SQLite (newest first).
    List {
        /// Optional program ID filter.
        #[arg(long)]
        program: Option<String>,
        /// Maximum findings to display.
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Show full JSON/redacted details for one finding key.
    Show {
        /// Canonical `finding_key`.
        finding_key: String,
    },
    /// Synthesize compound chains, Bayesian Noisy-OR risk, Dinic min-cut plan, and optional OAM export.
    Chains {
        /// Optional program ID filter.
        #[arg(long)]
        program: Option<String>,
        /// Include validated OWASP Amass Open Asset Model (OAM) graph export JSON.
        #[arg(long)]
        oam: bool,
    },
    /// Compute Frontier 5 Shapley-value chain attributions & consolidated root-cause CVD clusters (prevents self-duplicates).
    Cluster {
        /// Optional program ID filter.
        #[arg(long)]
        program: Option<String>,
    },
}

/// Export format selector for `lodestone export`.
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ExportFormat {
    /// OASIS SARIF 2.1.0 across stored findings.
    Sarif,
    /// `caplock.toml` + `L.A.Z.A.R.U.S.` `allow.txt` scope policies.
    Policy,
    /// Full `bounty-report-studio` human-review CVD dossier package (ZERO auto-submit).
    Cvd,
}

/// Arguments for `lodestone export`.
#[derive(Debug, Args)]
pub struct ExportArgs {
    /// Target export format.
    #[arg(long, value_enum)]
    pub format: ExportFormat,
    /// Optional program ID (required for `--format policy`).
    #[arg(long)]
    pub program: Option<String>,
    /// Optional finding key (required for `--format cvd`).
    #[arg(long)]
    pub finding_key: Option<String>,
    /// Output file (for `sarif`) or directory (for `policy`/`cvd`).
    #[arg(long)]
    pub out: PathBuf,
}

/// CLI enum wrapper for [`McpProfile`].
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum CliMcpProfile {
    /// 22 strictly read-only tools.
    Core,
    /// All 27 tools (still zero auto-submission).
    Full,
}

/// CLI enum wrapper for FTS5 entity kind filters in `lodestone search`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliSearchKind {
    /// Bug bounty program records.
    #[value(name = "program")]
    Program,
    /// Discovered in-scope assets.
    #[value(name = "asset")]
    Asset,
    /// Corroborated or pending findings.
    #[value(name = "finding")]
    Finding,
    /// Tracked hypothesis FSM nodes.
    #[value(name = "hypothesis")]
    Hypothesis,
}

impl CliSearchKind {
    /// Canonical lowercase FTS5 `entity_kind` string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Program => "program",
            Self::Asset => "asset",
            Self::Finding => "finding",
            Self::Hypothesis => "hypothesis",
        }
    }
}

/// CLI enum wrapper for [`ProgramFocusMode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliFocusMode {
    /// Schedule all eligible assets normally.
    #[value(name = "all")]
    All,
    /// Prioritize high-rarity (`>= 1.5x`) and low-crowding corners first.
    #[value(
        name = "rare_corners_first",
        alias = "rare-corners-first",
        alias = "rare"
    )]
    RareCornersFirst,
    /// Focus strictly on newly detected scope/Chaos/OpenAPI delta assets.
    #[value(
        name = "fresh_deltas_only",
        alias = "fresh-deltas-only",
        alias = "deltas"
    )]
    FreshDeltasOnly,
    /// Focus strictly on targets with provisioned non-secret test-account slots.
    #[value(
        name = "credentialed_only",
        alias = "credentialed-only",
        alias = "cred"
    )]
    CredentialedOnly,
}

impl From<CliFocusMode> for ProgramFocusMode {
    fn from(value: CliFocusMode) -> Self {
        match value {
            CliFocusMode::All => Self::All,
            CliFocusMode::RareCornersFirst => Self::RareCornersFirst,
            CliFocusMode::FreshDeltasOnly => Self::FreshDeltasOnly,
            CliFocusMode::CredentialedOnly => Self::CredentialedOnly,
        }
    }
}

/// CLI enum wrapper for [`AlertSeverity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliAlertSeverity {
    /// Immediate operator intervention recommended.
    #[value(name = "critical")]
    Critical,
    /// Actionable degradation or opportunity warning.
    #[value(name = "warn")]
    Warn,
    /// Informational status notice.
    #[value(name = "info")]
    Info,
}

impl From<CliAlertSeverity> for AlertSeverity {
    fn from(value: CliAlertSeverity) -> Self {
        match value {
            CliAlertSeverity::Critical => Self::Critical,
            CliAlertSeverity::Warn => Self::Warn,
            CliAlertSeverity::Info => Self::Info,
        }
    }
}

/// Subcommands under `lodestone steer` covering all 10 [`SteeringAction`] variants.
#[derive(Debug, Subcommand)]
pub enum SteerCommands {
    /// Pause scheduling for one program without affecting other programs.
    Pause {
        /// Canonical program ID (e.g. `hackerone:acme`).
        #[arg(long)]
        program: String,
        /// Optional audit rationale.
        #[arg(long)]
        reason: Option<String>,
    },
    /// Resume a paused or halted program cleanly.
    Resume {
        /// Canonical program ID.
        #[arg(long)]
        program: String,
        /// Optional audit rationale.
        #[arg(long)]
        reason: Option<String>,
    },
    /// Adjust EV priority multiplier (`[0.25, 4.0]`) and optional Delta Fast-Lane pin.
    Boost {
        /// Canonical program ID.
        #[arg(long)]
        program: String,
        /// Priority multiplier strictly in `[0.25, 4.0]` (fail-closed; no silent clamping).
        #[arg(long, default_value_t = 2.0)]
        multiplier: f64,
        /// Pin eligible targets into the 20% Delta Fast-Lane.
        #[arg(long)]
        pin_fast_lane: bool,
        /// Optional audit rationale.
        #[arg(long)]
        reason: Option<String>,
    },
    /// Reclaim expired leases, requeue dead-letters, reset backoff, and clear loop history.
    Unstick {
        /// Canonical program ID.
        #[arg(long)]
        program: String,
        /// Skip requeuing `FailedPermanent` dead-letter work units.
        #[arg(long)]
        no_requeue_dead_letters: bool,
        /// Skip resetting adaptive backoff and gatekeeper loop history.
        #[arg(long)]
        no_reset_backoff: bool,
        /// Optional audit rationale.
        #[arg(long)]
        reason: Option<String>,
    },
    /// Dial per-program RPS cap (fail-closed clamped to `<= program.policy.max_rps`).
    #[command(alias = "rps")]
    SetRps {
        /// Canonical program ID.
        #[arg(long)]
        program: String,
        /// Requested maximum requests per second (`> 0`).
        #[arg(long)]
        max_rps: f64,
        /// Optional audit rationale.
        #[arg(long)]
        reason: Option<String>,
    },
    /// Switch the scheduling focus filter (`all`, `rare_corners_first`, `fresh_deltas_only`, `credentialed_only`).
    Focus {
        /// Canonical program ID.
        #[arg(long)]
        program: String,
        /// Desired scheduling focus mode.
        #[arg(long, value_enum)]
        mode: CliFocusMode,
        /// Optional audit rationale.
        #[arg(long)]
        reason: Option<String>,
    },
    /// Mute or unmute a noisy asset without modifying canonical `CompiledScopeAst`.
    MuteAsset {
        /// Canonical program ID.
        #[arg(long)]
        program: String,
        /// Canonical asset host or URL.
        #[arg(long)]
        asset: String,
        /// Restore a previously muted asset instead of muting it.
        #[arg(long)]
        unmute: bool,
        /// Optional audit rationale.
        #[arg(long)]
        reason: Option<String>,
    },
    /// Record non-secret metadata for `0`, `1`, or `2` provisioned test-account roles.
    #[command(alias = "accounts")]
    ProvisionAccounts {
        /// Canonical program ID.
        #[arg(long)]
        program: String,
        /// Optional asset scope (omit for program-wide slots).
        #[arg(long)]
        asset: Option<String>,
        /// Provisioned role count (`0`, `1`, or `2`).
        #[arg(long, default_value_t = 1)]
        roles: u8,
        /// Optional repeatable non-secret role labels (e.g. `--label user_a --label user_b`).
        #[arg(long = "label")]
        labels: Vec<String>,
        /// Optional UNIX timestamp (seconds) when provisioned credentials expire.
        #[arg(long)]
        expires_at_unix: Option<i64>,
        /// Optional audit rationale.
        #[arg(long)]
        reason: Option<String>,
    },
    /// Synthesize and Fast-Lane-enqueue the top non-colliding research pivot for a finding/hypothesis.
    Pivot {
        /// Canonical program ID.
        #[arg(long)]
        program: String,
        /// Finding key or hypothesis identifier to pivot away from.
        #[arg(long)]
        source_id: String,
        /// Optional audit rationale.
        #[arg(long)]
        reason: Option<String>,
    },
    /// Emergency halt for one program: pauses active/queued work and emits a hash-chained receipt.
    EmergencyHalt {
        /// Canonical program ID.
        #[arg(long)]
        program: String,
        /// Required operator rationale recorded into the audit ledger.
        #[arg(long)]
        reason: String,
    },
}

/// Resolves `PodBudget::tokio_worker_threads` from parsed CLI `--config` / `--profile`
/// before constructing the Tokio runtime (`#268 #11`).
#[must_use]
pub fn resolve_worker_threads_for_cli(cli: &Cli) -> usize {
    if let Some(ref prof) = cli.profile {
        if let Ok(parsed) = parse_pod_profile(prof) {
            return parsed.budget().tokio_worker_threads.max(1);
        }
    }
    if let Some(ref cfg_path) = cli.config {
        if let Ok(cfg) = LodestoneConfig::load_from_file(cfg_path) {
            return cfg.pod_budget().tokio_worker_threads.max(1);
        }
    }
    LodestoneConfig::default()
        .pod_budget()
        .tokio_worker_threads
        .max(1)
}

/// Entrypoint executing an already-parsed [`Cli`] (used by `main.rs` after sizing the Tokio runtime).
///
/// # Errors
/// Returns an error on invalid config, missing files, or cryptographic/scope failures.
pub async fn run_parsed(cli: Cli) -> Result<ExitCode> {
    init_tracing(cli.json);
    execute_cli(cli).await
}

/// Entrypoint parsing process arguments and executing the selected `lodestone` subcommand.
///
/// # Errors
/// Returns an error on invalid config, missing files, or cryptographic/scope failures.
pub async fn run_from_env() -> Result<ExitCode> {
    let cli = Cli::parse();
    run_parsed(cli).await
}

fn init_tracing(json: bool) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    if json {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .json()
            .try_init();
    } else {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .try_init();
    }
}

struct GlobalOverrides {
    config: Option<PathBuf>,
    profile: Option<String>,
    data_dir: Option<PathBuf>,
    shard_index: Option<u32>,
    shard_total: Option<u32>,
}

fn resolve_config(globals: &GlobalOverrides) -> Result<LodestoneConfig> {
    let mut cfg = match &globals.config {
        Some(path) => LodestoneConfig::load_from_file(path)?,
        None => LodestoneConfig::default(),
    };
    if let Some(ref prof_str) = globals.profile {
        cfg.profile = parse_pod_profile(prof_str)?;
    }
    if let Some(ref dir) = globals.data_dir {
        cfg.data_dir = dir.clone();
    }
    if globals.shard_index.is_some() || globals.shard_total.is_some() {
        let idx = globals.shard_index.unwrap_or(cfg.shard.index);
        let tot = globals.shard_total.unwrap_or(cfg.shard.total);
        cfg.shard = ShardConfig::new(idx, tot)?;
    }
    cfg.validate()?;
    Ok(cfg)
}

enum StatefulCommand {
    Scope {
        action: ScopeCommands,
    },
    Chaos {
        action: ChaosCommands,
    },
    Rank {
        limit: usize,
    },
    Scorecard {
        fdr: bool,
    },
    Run {
        cycles: u32,
        authorized_active: bool,
    },
    Daemon {
        with_ui: bool,
        max_cycles: Option<u32>,
        authorized_active: bool,
    },
    Replay {
        dir: PathBuf,
    },
    Sync {
        action: SyncCommands,
    },
    Findings {
        action: FindingsCommands,
    },
    Export(ExportArgs),
    Ui {
        bind: Option<String>,
        read_only: bool,
    },
    Tui {
        once: bool,
        plain: bool,
        refresh_ms: u64,
        attach: Option<String>,
        csrf_token: Option<String>,
        tab: u8,
        width: Option<u16>,
        height: Option<u16>,
    },
    Steer {
        action: SteerCommands,
    },
    Alerts {
        severity: Option<CliAlertSeverity>,
        program: Option<String>,
    },
    Footprint {
        fixture: Option<PathBuf>,
        limit: Option<usize>,
    },
    Collision {
        finding_key: Option<String>,
        program: Option<String>,
        hypothesis_id: Option<String>,
        title: Option<String>,
        cwe: Option<String>,
        target: Option<String>,
        component: Option<String>,
    },
    Gatekeeper,
    Race {
        program: Option<String>,
        limit: Option<usize>,
    },
    Drift {
        program: Option<String>,
    },
    BlastRadius {
        program: Option<String>,
        limit: Option<usize>,
    },
    PolicyMatrix {
        program: Option<String>,
        limit: Option<usize>,
    },
    Search {
        query: String,
        kind: Option<CliSearchKind>,
        program: Option<String>,
        limit: usize,
    },
    IngestHar {
        program: String,
        file: PathBuf,
    },
    Mcp {
        profile: CliMcpProfile,
        workspace_root: PathBuf,
    },
}

fn cli_command_name(cmd: &Commands) -> &'static str {
    match cmd {
        Commands::Init(_) => "init",
        Commands::Doctor => "doctor",
        Commands::Scope { .. } => "scope",
        Commands::Chaos { .. } => "chaos",
        Commands::Rank { .. } => "rank",
        Commands::Scorecard { .. } => "scorecard",
        Commands::Run { .. } => "run",
        Commands::Daemon { .. } => "daemon",
        Commands::Replay { .. } => "replay",
        Commands::Sync { .. } => "sync",
        Commands::Findings { .. } => "findings",
        Commands::VerifyEvidence { .. } => "verify-evidence",
        Commands::Export(_) => "export",
        Commands::Ui { .. } => "ui",
        Commands::Tui { .. } => "tui",
        Commands::Steer { .. } => "steer",
        Commands::Alerts { .. } => "alerts",
        Commands::Footprint { .. } => "footprint",
        Commands::Collision { .. } => "collision",
        Commands::Gatekeeper => "gatekeeper",
        Commands::Race { .. } => "race",
        Commands::Drift { .. } => "drift",
        Commands::BlastRadius { .. } => "blast-radius",
        Commands::PolicyMatrix { .. } => "policy-matrix",
        Commands::Search { .. } => "search",
        Commands::IngestHar { .. } => "ingest-har",
        Commands::Mcp { .. } => "mcp",
        Commands::Demo { .. } => "demo",
        Commands::Bench => "bench",
    }
}

/// Formats a secret-redacted single-line `--trace-jsonl` diagnostic record (never contains ANSI or raw secrets).
#[must_use]
pub fn format_trace_jsonl_event(
    command: &str,
    event: &str,
    elapsed_ms: u64,
    ok: bool,
    error: Option<&str>,
) -> String {
    let redactor = SecretRedactor::new();
    let mut obj = serde_json::Map::new();
    obj.insert("ts_unix".into(), serde_json::json!(now_unix_secs()));
    obj.insert(
        "event".into(),
        serde_json::json!(sanitize_ansi_cwe150(&redactor.scrub(event))),
    );
    obj.insert(
        "command".into(),
        serde_json::json!(sanitize_ansi_cwe150(&redactor.scrub(command))),
    );
    obj.insert("elapsed_ms".into(), serde_json::json!(elapsed_ms));
    obj.insert("ok".into(), serde_json::json!(ok));
    if let Some(err_str) = error {
        obj.insert(
            "error".into(),
            serde_json::json!(sanitize_ansi_cwe150(&redactor.scrub(err_str))),
        );
    }
    serde_json::Value::Object(obj).to_string()
}

fn emit_trace_jsonl(command: &str, event: &str, elapsed_ms: u64, ok: bool, error: Option<&str>) {
    let line = format_trace_jsonl_event(command, event, elapsed_ms, ok, error);
    eprintln!("{line}");
}

/// Executes a parsed [`Cli`] command cleanly (also callable from integration tests).
///
/// # Errors
/// Returns an error if the underlying operation fails.
pub async fn execute_cli(cli: Cli) -> Result<ExitCode> {
    let trace_jsonl = cli.trace_jsonl;
    let cmd_name = cli_command_name(&cli.command);
    let started = std::time::Instant::now();
    if trace_jsonl {
        emit_trace_jsonl(cmd_name, "command_start", 0, true, None);
    }
    let res = Box::pin(execute_cli_inner(cli)).await;
    if trace_jsonl {
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        match &res {
            Ok(code) => {
                emit_trace_jsonl(
                    cmd_name,
                    "command_end",
                    elapsed_ms,
                    *code == ExitCode::SUCCESS,
                    None,
                );
            }
            Err(err) => {
                let err_msg = format!("{err:#}");
                emit_trace_jsonl(cmd_name, "command_end", elapsed_ms, false, Some(&err_msg));
            }
        }
    }
    res
}

async fn execute_cli_inner(cli: Cli) -> Result<ExitCode> {
    let json_out = cli.json;
    let no_color = cli.no_color;
    let globals = GlobalOverrides {
        config: cli.config,
        profile: cli.profile,
        data_dir: cli.data_dir,
        shard_index: cli.shard_index,
        shard_total: cli.shard_total,
    };

    let stateful = match cli.command {
        Commands::Init(args) => {
            let cfg = resolve_config(&globals)?;
            if args.out.exists() && !args.force {
                bail!(
                    "config `{}` already exists (pass --force to overwrite)",
                    args.out.display()
                );
            }
            if let Some(parent) = args.out.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::write(&args.out, cfg.to_toml_string()?)?;
            let state = DaemonState::open(cfg.clone()).await?;
            state.graceful_shutdown().await?;
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "initialized": true,
                        "config_path": args.out,
                        "data_dir": cfg.data_dir,
                        "profile": pod_profile_slug(cfg.profile),
                    }))?
                );
            } else {
                println!(
                    "Initialized LODESTONE config at {} (profile: {}, data_dir: {})",
                    args.out.display(),
                    pod_profile_slug(cfg.profile),
                    cfg.data_dir.display()
                );
            }
            return Ok(ExitCode::SUCCESS);
        }
        Commands::Bench => {
            let report = run_benchmarks()?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "LODESTONE Pod Benchmark: RSS={:.2} MiB (<=50 MiB: {}), Knapsack 10k={:.2} ms, LeJEPA fwd={:.1} us, 64-batch update={:.2} ms (params={}), Whittle={:.1} ns/asset, Min-Cut={:.1} us",
                    report.tier0_tier1_rss_mib,
                    report.rss_within_50mib_budget,
                    report.knapsack_10k_ms,
                    report.lejepa_forward_us,
                    report.lejepa_64batch_update_ms,
                    report.lejepa_parameter_count,
                    report.whittle_ns_per_asset,
                    report.min_cut_us
                );
            }
            return Ok(ExitCode::SUCCESS);
        }
        Commands::Demo { out_dir } => {
            let cfg = resolve_config(&globals)?;
            let report =
                Box::pin(run_demo(&out_dir, Some(&cfg.ecosystem.bounty_studio_cli))).await?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                let header = if no_color {
                    "LODESTONE Zero-Network E2E Demo: PASS".to_owned()
                } else {
                    "LODESTONE Zero-Network E2E Demo: PASS"
                        .green()
                        .bold()
                        .to_string()
                };
                let b3_prefix: String = report.merkle_root_blake3.chars().take(16).collect();
                println!("{header}");
                println!(
                    "  Scope AST & Exclusions : PASS ({} policies exported)",
                    report.exported_policies.len()
                );
                println!(
                    "  Chaos ZIP Delta        : +{} new subs ({} dirty dropped, {} excluded dropped)",
                    report.chaos_new_subdomains.len(),
                    report.chaos_dirty_dropped,
                    report.chaos_excluded_dropped
                );
                println!(
                    "  OpenAPI Diff & Excavate: +{} routes, {} auth removed, {} redacted artifacts",
                    report.openapi_added_routes.len(),
                    report.openapi_auth_removed.len(),
                    report.excavated_artifacts
                );
                println!(
                    "  Valuation & Tier-1 AI  : EV={:.2} $/ps, Whittle={:.2}x, slice={}, MPC={}",
                    report.valuation_ev_per_pod_sec,
                    report.whittle_urgency_multiplier,
                    report.knapsack_slice,
                    report.ai_selected_action
                );
                println!("  ScopeEgressProxy       : VERIFIED (407/403/200, 0 token leaks)");
                println!(
                    "  Blind 3x+1 Oracle      : {}/3 pass (receipt {}, hypothesis={})",
                    report.oracle_positive_passes,
                    report.oracle_receipt_id,
                    report.hypothesis_state
                );
                println!("  Merkle v2 + Ed25519    : VERIFIED (blake3={b3_prefix}..)");
                println!(
                    "  CVD Handoff            : bounty-report-studio={}, status={}, auto_submitted={}",
                    report.bounty_studio_packaged, report.final_finding_status, report.auto_submitted
                );
            }
            return Ok(ExitCode::SUCCESS);
        }
        Commands::VerifyEvidence { bundle, pubkey } => {
            let raw = crate::config::read_regular_file_utf8_bounded(
                &bundle,
                MAX_EVIDENCE_FILE_BYTES,
                "evidence bundle",
            )?;
            let parsed: EvidenceBundleV1 = serde_json::from_str(&raw)?;
            let expected_vk = match pubkey.as_deref() {
                Some(hex_str) => Some(verifying_key_from_hex(hex_str)?),
                None => None,
            };
            let report = verify_evidence_bundle(&parsed, expected_vk.as_ref())?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Evidence bundle VERIFIED: finding_key={}, leaves={}, blake3={}, pinned_pubkey={}",
                    sanitize_ansi_cwe150(&report.finding_key),
                    report.leaf_count,
                    report.merkle_root_blake3,
                    report.pinned_pubkey_verified
                );
            }
            return Ok(ExitCode::SUCCESS);
        }
        Commands::Doctor => {
            // Standalone doctor does NOT open SQLite or require a writable CWD/data_dir (#267 #7),
            // cleanly reporting `data_dir_writable: false` when invoked from read-only filesystems.
            let cfg = resolve_config(&globals)?;
            let report = DaemonState::doctor_report_standalone(&cfg).await;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                let pd_ready = report
                    .recon_binaries
                    .values()
                    .filter(|s| matches!(s, lodestone_core::AdapterStatus::Ready { .. }))
                    .count();
                let eco_ready = report
                    .ecosystem
                    .tools
                    .values()
                    .filter(|s| matches!(s, lodestone_core::AdapterStatus::Ready { .. }))
                    .count();
                println!(
                    "LODESTONE v{} Doctor (profile={}, shard={}/{})",
                    report.version,
                    pod_profile_slug(report.pod_budget.profile),
                    report.shard_index,
                    report.shard_total
                );
                println!("  Data Dir Writable    : {}", report.data_dir_writable);
                println!(
                    "  Recon Binaries Ready : {}/{}",
                    pd_ready,
                    report.recon_binaries.len()
                );
                println!(
                    "  Sibling Tools Ready  : {}/{}",
                    eco_ready,
                    report.ecosystem.tools.len()
                );
                for opt in &report.optional_adapters {
                    let state_str = if opt.installed {
                        "installed"
                    } else {
                        "optional — offline HAR 1.2 ready"
                    };
                    println!("  {:<20} : {} ({})", opt.role, opt.name, state_str);
                }
                println!(
                    "  Watchdog RAM Usage   : {:.1}% ({})",
                    report.watchdog.usage_pct,
                    memory_pressure_label(report.watchdog.pressure)
                );
                println!(
                    "  Zero Auto-Submit     : {}",
                    report.zero_auto_submission_enforced
                );
            }
            return Ok(ExitCode::SUCCESS);
        }
        Commands::Scope { action } => StatefulCommand::Scope { action },
        Commands::Chaos { action } => StatefulCommand::Chaos { action },
        Commands::Rank { limit } => StatefulCommand::Rank { limit },
        Commands::Scorecard { fdr } => StatefulCommand::Scorecard { fdr },
        Commands::Run {
            cycles,
            authorized_active,
        } => StatefulCommand::Run {
            cycles,
            authorized_active,
        },
        Commands::Daemon {
            with_ui,
            max_cycles,
            authorized_active,
        } => StatefulCommand::Daemon {
            with_ui,
            max_cycles,
            authorized_active,
        },
        Commands::Replay { dir } => StatefulCommand::Replay { dir },
        Commands::Sync { action } => StatefulCommand::Sync { action },
        Commands::Findings { action } => StatefulCommand::Findings { action },
        Commands::Export(args) => StatefulCommand::Export(args),
        Commands::Ui { bind, read_only } => StatefulCommand::Ui { bind, read_only },
        Commands::Tui {
            once,
            plain,
            refresh_ms,
            attach,
            csrf_token,
            tab,
            width,
            height,
        } => {
            warn_if_csrf_token_set(csrf_token.as_deref());
            if let Some(attach_url) = attach {
                let cfg = resolve_config(&globals)?;
                let opts = TuiOptions {
                    once,
                    plain: plain || no_color,
                    refresh_ms,
                    attach_url: Some(attach_url),
                    csrf_token,
                    initial_tab: tab,
                    width,
                    height,
                };
                Box::pin(run_tui_attach(&cfg.data_dir, opts)).await?;
                return Ok(ExitCode::SUCCESS);
            }
            StatefulCommand::Tui {
                once,
                plain,
                refresh_ms,
                attach: None,
                csrf_token,
                tab,
                width,
                height,
            }
        }
        Commands::Steer { action } => StatefulCommand::Steer { action },
        Commands::Alerts { severity, program } => StatefulCommand::Alerts { severity, program },
        Commands::Footprint { fixture, limit } => StatefulCommand::Footprint { fixture, limit },
        Commands::Collision {
            finding_key,
            program,
            hypothesis_id,
            title,
            cwe,
            target,
            component,
        } => StatefulCommand::Collision {
            finding_key,
            program,
            hypothesis_id,
            title,
            cwe,
            target,
            component,
        },
        Commands::Gatekeeper => StatefulCommand::Gatekeeper,
        Commands::Race { program, limit } => StatefulCommand::Race { program, limit },
        Commands::Drift { program } => StatefulCommand::Drift { program },
        Commands::BlastRadius { program, limit } => StatefulCommand::BlastRadius { program, limit },
        Commands::PolicyMatrix { program, limit } => {
            StatefulCommand::PolicyMatrix { program, limit }
        }
        Commands::Search {
            query,
            kind,
            program,
            limit,
        } => StatefulCommand::Search {
            query,
            kind,
            program,
            limit,
        },
        Commands::IngestHar { program, file } => StatefulCommand::IngestHar { program, file },
        Commands::Mcp {
            profile,
            workspace_root,
        } => StatefulCommand::Mcp {
            profile,
            workspace_root,
        },
    };

    let mut cfg = resolve_config(&globals)?;
    if matches!(
        stateful,
        StatefulCommand::Run {
            authorized_active: true,
            ..
        } | StatefulCommand::Daemon {
            authorized_active: true,
            ..
        }
    ) {
        cfg.runtime.enable_active_scanners = true;
        cfg.validate()?;
    }
    let state = Box::pin(DaemonState::open(cfg)).await?;
    let res = Box::pin(execute_stateful_command(
        state.clone(),
        stateful,
        json_out,
        no_color,
    ))
    .await;
    let _ = state.graceful_shutdown().await;
    res
}

fn starts_with_http_scheme(s: &str) -> bool {
    s.as_bytes()
        .get(..7)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"http://"))
        || s.as_bytes()
            .get(..8)
            .is_some_and(|b| b.eq_ignore_ascii_case(b"https://"))
}

async fn wait_for_shutdown_signal() {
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

fn warn_if_csrf_token_set(csrf_token: Option<&str>) -> bool {
    if csrf_token.is_some() {
        warn!(
            "passing --csrf-token on CLI argv exposes the token in /proc/<pid>/cmdline; prefer LODESTONE_UI_CSRF env var or automatic ui-session.csrf file"
        );
        true
    } else {
        false
    }
}

fn read_regular_utf8_bounded(path: &Path, label: &str) -> Result<String> {
    crate::config::read_regular_file_utf8_bounded(path, MAX_EVIDENCE_FILE_BYTES, label)
}

async fn execute_stateful_command(
    state: std::sync::Arc<DaemonState>,
    command: StatefulCommand,
    json_out: bool,
    no_color: bool,
) -> Result<ExitCode> {
    match command {
        StatefulCommand::Scope { action } => match action {
            ScopeCommands::Sync { offline_only } => {
                let summary = state.sync_scopes(offline_only).await?;
                print_value(&summary, json_out)?;
                Ok(ExitCode::SUCCESS)
            }
            ScopeCommands::Diff { program, limit } => {
                let events = state
                    .store
                    .list_delta_events(program.as_deref(), limit)
                    .await?;
                print_value(&events, json_out)?;
                Ok(ExitCode::SUCCESS)
            }
            ScopeCommands::Eval { target, action } => {
                let act: ScopeAction = action.into();
                let ast = state.compile_fleet_scope_ast().await?;
                let cand = if starts_with_http_scheme(&target) {
                    ScopeCandidate::Url { url: target }
                } else if let Ok(ip) = target.parse() {
                    ScopeCandidate::Ip { ip }
                } else {
                    ScopeCandidate::Host { host: target }
                };
                let decision = ast.evaluate(&cand, act);
                let allowed = decision.is_allowed();
                print_value(&decision, json_out)?;
                Ok(if allowed {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(2)
                })
            }
            ScopeCommands::Export { program, out_dir } => {
                let (caplock, lazarus) = state.export_program_policies(&program, &out_dir).await?;
                print_value(
                    &serde_json::json!({
                        "program_id": program,
                        "caplock_toml": caplock,
                        "lazarus_allow_txt": lazarus,
                    }),
                    json_out,
                )?;
                Ok(ExitCode::SUCCESS)
            }
        },
        StatefulCommand::Chaos { action } => match action {
            ChaosCommands::Sync {
                dry_run,
                fixture,
                program,
                limit,
            } => {
                let max_archives = match limit {
                    Some(0) => None,
                    Some(n) => Some(n),
                    None => {
                        if program.is_some() || fixture.is_some() {
                            None
                        } else {
                            Some(25)
                        }
                    }
                };
                let chaos_cfg = ChaosSyncConfig {
                    max_archives,
                    program_filter: program,
                    max_concurrency: DEFAULT_CHAOS_SYNC_CONCURRENCY,
                };
                let report = state
                    .sync_chaos_with_config(dry_run, fixture.as_deref(), &chaos_cfg)
                    .await?;
                print_value(&report, json_out)?;
                Ok(ExitCode::SUCCESS)
            }
            ChaosCommands::Diff { program, limit } => {
                let events = state
                    .store
                    .list_delta_events_by_kinds(
                        program.as_deref(),
                        &[
                            DeltaEventKind::ChaosSubdomainsChanged,
                            DeltaEventKind::SubdomainNewlyResolved,
                            DeltaEventKind::ProgramLaunched,
                        ],
                        limit,
                    )
                    .await?;
                print_value(&events, json_out)?;
                Ok(ExitCode::SUCCESS)
            }
            ChaosCommands::Status => {
                let status = state.chaos_status_summary().await?;
                if json_out {
                    print_value(&status, true)?;
                } else {
                    print_chaos_status_table(&status);
                }
                Ok(ExitCode::SUCCESS)
            }
            ChaosCommands::SeedBoresight { handle } => {
                let res = state.seed_chaos_from_boresight(handle.as_deref()).await?;
                print_value(&res, json_out)?;
                Ok(ExitCode::SUCCESS)
            }
        },
        StatefulCommand::Rank { limit } => {
            let ranked = state.rank_targets(limit).await?;
            if json_out {
                print_value(&ranked, true)?;
            } else {
                print_rank_table(&ranked);
            }
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::Scorecard { fdr } => {
            if fdr {
                let sc = state.scorecard_with_fdr(None).await?;
                print_value(&sc, json_out)?;
            } else {
                let sc = state.scorecard();
                print_value(&sc, json_out)?;
            }
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::Run {
            cycles,
            authorized_active: _,
        } => {
            let mut summaries = Vec::new();
            for _ in 0..cycles.max(1) {
                summaries.push(Box::pin(state.run_single_cycle()).await?);
            }
            print_value(&summaries, json_out)?;
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::Daemon {
            with_ui,
            max_cycles,
            authorized_active: _,
        } => {
            let ui_handle = if with_ui {
                let h = Box::pin(start_ui_server(
                    state.clone(),
                    &state.config.runtime.ui_bind,
                    state.config.runtime.ui_read_only,
                    state.cancel.clone(),
                ))
                .await?;
                eprintln!(
                    "LODESTONE local dashboard listening on http://{}",
                    h.local_addr()
                );
                Some(h)
            } else {
                None
            };

            // Dedicated cgroup/meminfo watchdog polling loop (`watchdog_poll_ms`, default 1s per `#14 §6`).
            let wd_state = state.clone();
            let wd_cancel = state.cancel.clone();
            let wd_task = tokio::spawn(async move {
                let period = wd_state
                    .watchdog
                    .poll_interval()
                    .max(Duration::from_millis(100));
                let mut ticker = tokio::time::interval(period);
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                loop {
                    tokio::select! {
                        () = wd_cancel.cancelled() => break,
                        _ = ticker.tick() => {
                            let _ = wd_state.watchdog.evaluate_once(Some(&wd_state.store)).await;
                        }
                    }
                }
            });

            let mut completed = 0_u32;
            let mut total_work_units_processed = 0_u64;
            let mut total_stopped_early_stads = 0_u64;
            let mut cycle_errors = 0_u32;
            let mut error_backoff_secs = 1_u64;
            let interval = Duration::from_secs(state.config.runtime.cycle_interval_secs.max(1));
            let sync_interval = Duration::from_secs(state.config.scope.sync_interval_secs);
            let mut last_sync = tokio::time::Instant::now();
            let shutdown = wait_for_shutdown_signal();
            tokio::pin!(shutdown);

            loop {
                if max_cycles.is_none()
                    && !state.is_paused()
                    && !sync_interval.is_zero()
                    && last_sync.elapsed() >= sync_interval
                {
                    if let Err(err) = Box::pin(state.sync_scopes(false)).await {
                        warn!(error = %err, "periodic daemon scope sync failed; will retry next window");
                    }
                    if state.config.scope.enable_chaos_public {
                        let periodic_chaos = ChaosSyncConfig {
                            max_archives: Some(25),
                            program_filter: None,
                            max_concurrency: DEFAULT_CHAOS_SYNC_CONCURRENCY,
                        };
                        if let Err(err) =
                            Box::pin(state.sync_chaos_with_config(false, None, &periodic_chaos))
                                .await
                        {
                            warn!(error = %err, "periodic daemon Chaos sync failed; will retry next window");
                        }
                    }
                    last_sync = tokio::time::Instant::now();
                }

                let sleep_for = match Box::pin(state.run_single_cycle()).await {
                    Ok(cyc) => {
                        error_backoff_secs = 1;
                        completed = completed.saturating_add(1);
                        total_work_units_processed =
                            total_work_units_processed.saturating_add(cyc.work_units_processed);
                        total_stopped_early_stads =
                            total_stopped_early_stads.saturating_add(cyc.stopped_early_stads);
                        interval
                    }
                    Err(err) => {
                        warn!(
                            error = %err,
                            backoff_secs = error_backoff_secs,
                            "daemon cycle error; backing off before retry"
                        );
                        let d = Duration::from_secs(error_backoff_secs);
                        error_backoff_secs = (error_backoff_secs.saturating_mul(2)).min(60);
                        completed = completed.saturating_add(1);
                        cycle_errors = cycle_errors.saturating_add(1);
                        d
                    }
                };
                if let Some(max_c) = max_cycles {
                    if completed >= max_c {
                        break;
                    }
                }
                tokio::select! {
                    () = &mut shutdown => break,
                    () = state.cancel.cancelled() => break,
                    () = tokio::time::sleep(sleep_for) => {}
                }
            }
            state.cancel.cancel();
            let _ = wd_task.await;
            if let Some(h) = ui_handle {
                h.shutdown().await;
            }
            let shutdown_summary = serde_json::json!({
                "status": "shutdown",
                "boot_id": state.boot_id(),
                "cycles_completed": completed,
                "work_units_processed": total_work_units_processed,
                "stopped_early_stads": total_stopped_early_stads,
                "cycle_errors": cycle_errors,
                "max_cycles": max_cycles,
                "with_ui": with_ui,
            });
            if json_out {
                print_value(&shutdown_summary, true)?;
            } else {
                println!(
                    "LODESTONE daemon shutdown: cycles={completed}, processed={total_work_units_processed}, stads_saved={total_stopped_early_stads}, errors={cycle_errors}"
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::Replay { dir } => {
            let report = state.replay_offline(&dir).await?;
            print_value(&report, json_out)?;
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::Sync { action } => match action {
            SyncCommands::Export { since, out } => {
                let (bundle, vk) = state.export_sync_bundle(since, &out).await?;
                print_value(
                    &serde_json::json!({
                        "out_path": out,
                        "record_count": bundle.record_count,
                        "cursor_from": bundle.cursor_from,
                        "cursor_to": bundle.cursor_to,
                        "merkle_root_blake3": bundle.merkle_root_blake3,
                        "signer_pubkey_hex": hex::encode(vk.to_bytes()),
                    }),
                    json_out,
                )?;
                Ok(ExitCode::SUCCESS)
            }
            SyncCommands::Import { bundle, pubkey } => {
                let report = state.import_sync_bundle(&bundle, &pubkey).await?;
                print_value(&report, json_out)?;
                Ok(ExitCode::SUCCESS)
            }
            SyncCommands::Status => {
                let cursors = state.store.list_sync_cursors().await?;
                let seq = state.store.current_sync_seq().await?;
                print_value(
                    &serde_json::json!({
                        "shard_index": state.config.shard.index,
                        "shard_total": state.config.shard.total,
                        "current_sync_seq": seq,
                        "peer_cursors": cursors,
                    }),
                    json_out,
                )?;
                Ok(ExitCode::SUCCESS)
            }
        },
        StatefulCommand::Findings { action } => match action {
            FindingsCommands::List { program, limit } => {
                let findings = state
                    .list_redacted_findings(program.as_deref(), None, limit)
                    .await?;
                print_value(&findings, json_out)?;
                Ok(ExitCode::SUCCESS)
            }
            FindingsCommands::Show { finding_key } => {
                let finding = state
                    .get_redacted_finding(&finding_key)
                    .await?
                    .with_context(|| format!("finding `{finding_key}` not found"))?;
                print_value(&finding, json_out)?;
                Ok(ExitCode::SUCCESS)
            }
            FindingsCommands::Chains { program, oam } => {
                let analysis = state.analyze_chains(program.as_deref(), oam).await?;
                print_value(&analysis, json_out)?;
                Ok(ExitCode::SUCCESS)
            }
            FindingsCommands::Cluster { program } => {
                let clusters = state.chain_shapley_cluster(program.as_deref()).await?;
                print_value(&clusters, json_out)?;
                Ok(ExitCode::SUCCESS)
            }
        },
        StatefulCommand::Export(args) => {
            match args.format {
                ExportFormat::Sarif => {
                    let findings = state
                        .list_redacted_findings(args.program.as_deref(), None, 500)
                        .await?;
                    let sarif = emit_sarif_json(&findings, &SarifExportOptions::default())?;
                    if let Some(parent) = args.out.parent() {
                        if !parent.as_os_str().is_empty() {
                            std::fs::create_dir_all(parent)?;
                        }
                    }
                    std::fs::write(&args.out, &sarif)?;
                    print_value(
                        &serde_json::json!({
                            "format": "sarif-2.1.0",
                            "findings_exported": findings.len(),
                            "out": args.out,
                        }),
                        json_out,
                    )?;
                    Ok(ExitCode::SUCCESS)
                }
                ExportFormat::Policy => {
                    let prog = args.program.as_deref().ok_or_else(|| {
                        anyhow::anyhow!("--program is required for --format policy")
                    })?;
                    let (caplock, lazarus) = state.export_program_policies(prog, &args.out).await?;
                    print_value(
                        &serde_json::json!({
                            "program_id": prog,
                            "caplock_toml": caplock,
                            "lazarus_allow_txt": lazarus,
                        }),
                        json_out,
                    )?;
                    Ok(ExitCode::SUCCESS)
                }
                ExportFormat::Cvd => {
                    let fkey = args.finding_key.as_deref().ok_or_else(|| {
                        anyhow::anyhow!("--finding-key is required for --format cvd")
                    })?;
                    let pkg = Box::pin(state.prepare_cvd_draft(fkey, &args.out)).await?;
                    print_value(&pkg, json_out)?;
                    Ok(ExitCode::SUCCESS)
                }
            }
        }
        StatefulCommand::Ui { bind, read_only } => {
            let addr = bind.unwrap_or_else(|| state.config.runtime.ui_bind.clone());
            let ro = read_only || state.config.runtime.ui_read_only;
            let cancel = CancellationToken::new();
            let handle = Box::pin(start_ui_server(state.clone(), &addr, ro, cancel)).await?;
            eprintln!(
                "LODESTONE local dashboard listening on http://{} (read_only={})",
                handle.local_addr(),
                ro
            );
            wait_for_shutdown_signal().await;
            handle.shutdown().await;
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::Tui {
            once,
            plain,
            refresh_ms,
            attach,
            csrf_token,
            tab,
            width,
            height,
        } => {
            let opts = TuiOptions {
                once,
                plain: plain || no_color,
                refresh_ms,
                attach_url: attach,
                csrf_token,
                initial_tab: tab,
                width,
                height,
            };
            Box::pin(run_tui(state, opts)).await?;
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::Steer { action } => {
            let (steering_action, reason) = match action {
                SteerCommands::Pause { program, reason } => (
                    SteeringAction::PauseProgram {
                        program_id: program,
                    },
                    reason,
                ),
                SteerCommands::Resume { program, reason } => (
                    SteeringAction::ResumeProgram {
                        program_id: program,
                    },
                    reason,
                ),
                SteerCommands::Boost {
                    program,
                    multiplier,
                    pin_fast_lane,
                    reason,
                } => {
                    if !multiplier.is_finite()
                        || !(MIN_PRIORITY_BOOST..=MAX_PRIORITY_BOOST).contains(&multiplier)
                    {
                        bail!(
                            "invalid --multiplier `{multiplier}`: must be finite and in [{MIN_PRIORITY_BOOST}, {MAX_PRIORITY_BOOST}] (no silent clamping)"
                        );
                    }
                    (
                        SteeringAction::BoostPriority {
                            program_id: program,
                            multiplier,
                            pin_fast_lane,
                        },
                        reason,
                    )
                }
                SteerCommands::Unstick {
                    program,
                    no_requeue_dead_letters,
                    no_reset_backoff,
                    reason,
                } => (
                    SteeringAction::UnstickProgram {
                        program_id: program,
                        requeue_dead_letters: !no_requeue_dead_letters,
                        reset_backoff: !no_reset_backoff,
                    },
                    reason,
                ),
                SteerCommands::SetRps {
                    program,
                    max_rps,
                    reason,
                } => {
                    if !max_rps.is_finite() || max_rps <= 0.0 {
                        bail!(
                            "invalid --max-rps `{max_rps}`: must be finite and > 0.0 (no silent clamping)"
                        );
                    }
                    (
                        SteeringAction::SetRpsCap {
                            program_id: program,
                            max_rps,
                        },
                        reason,
                    )
                }
                SteerCommands::Focus {
                    program,
                    mode,
                    reason,
                } => (
                    SteeringAction::SetFocusMode {
                        program_id: program,
                        mode: mode.into(),
                    },
                    reason,
                ),
                SteerCommands::MuteAsset {
                    program,
                    asset,
                    unmute,
                    reason,
                } => (
                    SteeringAction::MuteAsset {
                        program_id: program,
                        asset_canonical: asset,
                        muted: !unmute,
                    },
                    reason,
                ),
                SteerCommands::ProvisionAccounts {
                    program,
                    asset,
                    roles,
                    labels,
                    expires_at_unix,
                    reason,
                } => {
                    if roles > 2 {
                        bail!(
                            "invalid --roles `{roles}`: must be in 0..=2 (max dual-role non-secret slots; no silent clamping)"
                        );
                    }
                    (
                        SteeringAction::MarkTestAccountsProvisioned {
                            program_id: program,
                            asset_canonical: asset,
                            role_count: roles,
                            role_labels: labels,
                            expires_at_unix,
                        },
                        reason,
                    )
                }
                SteerCommands::Pivot {
                    program,
                    source_id,
                    reason,
                } => (
                    SteeringAction::ForceNonCollidingPivot {
                        program_id: program,
                        source_id,
                    },
                    reason,
                ),
                SteerCommands::EmergencyHalt { program, reason } => (
                    SteeringAction::EmergencyHaltProgram {
                        program_id: program,
                        reason: reason.clone(),
                    },
                    Some(reason),
                ),
            };
            let outcome = Box::pin(state.apply_steering(SteeringCommand {
                actor: "cli".to_owned(),
                action: steering_action,
                reason,
            }))
            .await?;
            let accepted = outcome.accepted;
            print_value(&outcome, json_out)?;
            Ok(if accepted {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(2)
            })
        }
        StatefulCommand::Alerts { severity, program } => {
            let sev_filter: Option<AlertSeverity> = severity.map(Into::into);
            let mut alerts = Box::pin(state.alerts_snapshot()).await?;
            if let Some(sev) = sev_filter {
                alerts.retain(|a| a.severity == sev);
            }
            if let Some(ref pid) = program {
                alerts.retain(|a| a.program_id.as_deref() == Some(pid.as_str()));
            }
            let counts = AlertCounts::from_alerts(&alerts);
            if json_out {
                print_value(
                    &serde_json::json!({
                        "alert_counts": counts,
                        "alerts": alerts,
                    }),
                    true,
                )?;
            } else {
                print_alerts_table(&counts, &alerts);
            }
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::Footprint { fixture, limit } => {
            let custom_inputs: Option<Vec<TargetFootprintInput>> = match fixture {
                Some(ref path) => {
                    let raw = read_regular_utf8_bounded(path, "footprint fixture")?;
                    let parsed: Vec<TargetFootprintInput> = serde_json::from_str(&raw)
                        .with_context(|| {
                            format!(
                                "failed to parse TargetFootprintInput array in `{}`",
                                path.display()
                            )
                        })?;
                    Some(parsed)
                }
                None => None,
            };
            let max_targets = limit.unwrap_or(200);
            let plan = state
                .footprint_batch_plan_with_limit(custom_inputs.as_deref(), max_targets)
                .await?;
            if json_out {
                print_value(&plan, true)?;
            } else {
                print_footprint_table(&plan, limit.unwrap_or(25));
            }
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::Collision {
            finding_key,
            program,
            hypothesis_id,
            title,
            cwe,
            target,
            component,
        } => {
            let query = if let Some(fk) = finding_key {
                CollisionCheckQuery::FindingKey { finding_key: fk }
            } else if let Some(hid) = hypothesis_id {
                let pid = program.ok_or_else(|| {
                    anyhow::anyhow!("--program is required alongside --hypothesis-id")
                })?;
                CollisionCheckQuery::HypothesisId {
                    program_id: pid,
                    hypothesis_id: hid,
                }
            } else if let (Some(title_str), Some(target_str)) = (title, target) {
                let pid = program.unwrap_or_else(|| "adhoc:cli".to_owned());
                let comp = component.unwrap_or_else(|| "web".to_owned());
                CollisionCheckQuery::Candidate {
                    candidate: Box::new(CollisionCandidate {
                        candidate_id: format!("cli:{pid}:{target_str}"),
                        program_id: pid,
                        target_url: target_str,
                        component: comp,
                        cwe_id: cwe,
                        cve_id: None,
                        rule_id: "cli-candidate".to_owned(),
                        title: title_str,
                        severity: FindingSeverity::Medium,
                        root_cause_tokens: Vec::new(),
                        latent_vec_64: None,
                        graph_node_id: None,
                    }),
                }
            } else {
                bail!(
                    "collision check requires `--finding-key`, `--program` + `--hypothesis-id`, or `--title` + `--target`"
                );
            };
            let result = state.check_collision_and_pivots(&query).await?;
            print_value(&result, json_out)?;
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::Gatekeeper => {
            let status = state.gatekeeper_status_snapshot();
            if json_out {
                print_value(&status, true)?;
            } else {
                print_gatekeeper_table(&status);
            }
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::Race { program, limit } => {
            let summary = state
                .competition_race_snapshot_with_limit(program.as_deref(), limit)
                .await?;
            if json_out {
                print_value(&summary, true)?;
            } else {
                print_race_table(&summary);
            }
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::Drift { program } => {
            let summary = state.posture_drift_report(program.as_deref()).await?;
            print_value(&summary, json_out)?;
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::BlastRadius { program, limit } => {
            let report = state
                .blast_radius_scan_with_limit(program.as_deref(), limit)
                .await?;
            if json_out {
                print_value(&report, true)?;
            } else {
                print_blast_radius_table(&report);
            }
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::PolicyMatrix { program, limit } => {
            let summaries = state
                .policy_matrix_audit_with_limit(program.as_deref(), limit)
                .await?;
            if json_out {
                print_value(&summaries, true)?;
            } else {
                print_policy_matrix_table(&summaries);
            }
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::Search {
            query,
            kind,
            program,
            limit,
        } => {
            let hits = state
                .search_fts(
                    &query,
                    kind.map(CliSearchKind::as_str),
                    program.as_deref(),
                    limit,
                )
                .await?;
            if json_out {
                print_value(
                    &serde_json::json!({
                        "query": query,
                        "count": hits.len(),
                        "hits": hits,
                    }),
                    true,
                )?;
            } else {
                print_search_table(&query, &hits);
            }
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::IngestHar { program, file } => {
            let report = state.ingest_har_surface(&program, &file).await?;
            if json_out {
                print_value(&report, true)?;
            } else {
                print_har_ingest_summary(&report);
            }
            Ok(ExitCode::SUCCESS)
        }
        StatefulCommand::Mcp {
            profile,
            workspace_root,
        } => {
            let mcp_prof = match profile {
                CliMcpProfile::Core => McpProfile::Core,
                CliMcpProfile::Full => McpProfile::Full,
            };
            let mut srv = McpServer::new(state, mcp_prof, workspace_root);
            Box::pin(srv.run_stdio()).await?;
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn print_value<T: serde::Serialize>(val: &T, json_out: bool) -> Result<()> {
    let text = serde_json::to_string_pretty(val)?;
    if json_out {
        println!("{text}");
    } else {
        println!("{}", sanitize_ansi_cwe150(&text));
    }
    Ok(())
}

fn cli_trunc(s: &str, max_chars: usize) -> String {
    let safe = sanitize_ansi_cwe150(s);
    let count = safe.chars().count();
    if count <= max_chars {
        safe
    } else if max_chars <= 3 {
        safe.chars().take(max_chars).collect()
    } else {
        let mut out: String = safe.chars().take(max_chars - 1).collect();
        out.push('…');
        out
    }
}

fn print_rank_table(entries: &[RankedTargetEntry]) {
    if entries.is_empty() {
        println!("No ranked targets available (run `lodestone scope sync` or `lodestone chaos sync` first).");
        return;
    }
    println!(
        "{:<4} {:<28} {:<36} {:>10} {:>7} {:<16}",
        "#", "PROGRAM", "TARGET", "EV $/ps", "WHITTLE", "SLICE"
    );
    for (idx, e) in entries.iter().enumerate() {
        let slice = match e.allocation_slice {
            lodestone_valuation::AllocationSlice::DeltaFastLane => "fast_lane",
            lodestone_valuation::AllocationSlice::ExplorationFloor => "explore",
            lodestone_valuation::AllocationSlice::EvExploitation => "exploit_ev",
        };
        println!(
            "{:<4} {:<28} {:<36} {:>10.2} {:>6.2}x {:<16}",
            idx + 1,
            cli_trunc(&e.program_id, 28),
            cli_trunc(&e.asset_id, 36),
            e.breakdown.ev_per_pod_sec,
            e.whittle_urgency,
            slice
        );
    }
    println!(
        "({} target(s); pass --json for full breakdown)",
        entries.len()
    );
}

fn print_footprint_table(plan: &lodestone_runner::BatchPartitionPlan, row_limit: usize) {
    let cap = row_limit.max(1);
    println!(
        "Auth Footprint Partition (seen={}, shard_owned={}, skipped_other_shards={})",
        plan.targets_seen, plan.targets_owned_by_shard, plan.targets_skipped_other_shards
    );
    println!(
        "  Lane 1 ImmediateUnauth       : {}",
        plan.immediate_unauth.len()
    );
    println!(
        "  Lane 2 ImmediateCredentialed : {}",
        plan.immediate_credentialed.len()
    );
    println!(
        "  Lane 3 SelfServiceAccountQ   : {}",
        plan.self_service_account_queue.len()
    );
    println!(
        "  Lane 4 ProvisionedWaitQ      : {}",
        plan.provisioned_account_wait_queue.len()
    );
    println!(
        "  Auth-Wall Probes Avoided     : {} | Unlockable EV: ${:.0}",
        plan.wasted_auth_wall_probes_avoided, plan.total_unlocked_ev_if_provisioned_usd
    );
    let onboarding_total =
        plan.self_service_account_queue.len() + plan.provisioned_account_wait_queue.len();
    if onboarding_total > 0 {
        println!(
            "\n{:<28} {:<34} {:>5} {:>10} {:<18}",
            "PROGRAM", "ASSET", "ROLES", "EV UPLIFT", "QUEUE"
        );
        for item in plan
            .self_service_account_queue
            .iter()
            .chain(plan.provisioned_account_wait_queue.iter())
            .take(cap)
        {
            let q = match item.lane {
                lodestone_runner::BatchExecutionLane::SelfServiceAccountQueue => "self_signup",
                lodestone_runner::BatchExecutionLane::ProvisionedAccountWaitQueue => {
                    "vendor_provision"
                }
                _ => "other",
            };
            println!(
                "{:<28} {:<34} {:>5} {:>9.0}$ {:<18}",
                cli_trunc(&item.program_id, 28),
                cli_trunc(&item.asset_canonical, 34),
                item.accounts_needed,
                item.estimated_auth_ev_uplift_usd,
                q
            );
        }
    } else if !plan.immediate_unauth.is_empty() || !plan.immediate_credentialed.is_empty() {
        println!(
            "\n{:<28} {:<36} {:>10} {:<20}",
            "PROGRAM", "ASSET", "EV USD", "LANE"
        );
        for s in plan
            .immediate_credentialed
            .iter()
            .chain(plan.immediate_unauth.iter())
            .take(cap)
        {
            let lane = match s.lane {
                lodestone_runner::BatchExecutionLane::ImmediateCredentialed => "credentialed",
                _ => "unauth",
            };
            println!(
                "{:<28} {:<36} {:>9.0}$ {:<20}",
                cli_trunc(&s.program_id, 28),
                cli_trunc(&s.asset_canonical, 36),
                s.expected_ev_usd,
                lane
            );
        }
    }
    println!("(showing up to {cap} rows; pass --json for full batch partition plan)");
}

fn print_race_table(summary: &CompetitionRaceSummary) {
    println!(
        "Frontier 1 Duplicate-Race Summary: evaluated={}, zombies={}, max_crowd={:.2}, shortest_half_life={}",
        summary.programs_evaluated,
        summary.zombie_program_count,
        summary.max_crowd_intensity,
        summary
            .shortest_half_life_hours
            .map_or_else(|| "-".to_owned(), |h| format!("{h:.1}h"))
    );
    if summary.assessments.is_empty() {
        println!("(no active programs evaluated)");
        return;
    }
    println!(
        "{:<30} {:>8} {:>9} {:>8} {:>8} {:<16}",
        "PROGRAM", "URGENCY", "HALF-LIFE", "CROWD", "P(1ST)", "SLA LIQUIDITY"
    );
    for a in &summary.assessments {
        let hl = if a.first_mover_half_life_hours.is_finite() {
            format!("{:.1}h", a.first_mover_half_life_hours)
        } else {
            "-".to_owned()
        };
        let liq = match a.liquidity.verdict {
            lodestone_valuation::ZombieProgramVerdict::ActiveResponsive => "active",
            lodestone_valuation::ZombieProgramVerdict::SlowSlaDegraded => "slow_sla",
            lodestone_valuation::ZombieProgramVerdict::ZombieUnresponsive => "zombie",
        };
        println!(
            "{:<30} {:>7.2}x {:>9} {:>8.2} {:>7.0}% {:<16}",
            cli_trunc(&a.program_id, 30),
            a.race_urgency_multiplier,
            hl,
            a.total_crowd_intensity,
            a.first_mover_survival * 100.0,
            liq
        );
    }
    println!("(pass --json for full competition assessment details)");
}

fn print_policy_matrix_table(summaries: &[lodestone_valuation::EigPolicySummary]) {
    if summaries.is_empty() {
        println!("No Frontier 4 EIG/Role-Policy summaries available.");
        return;
    }
    println!(
        "{:<26} {:<28} {:<18} {:>10} {:>9} {:>10}",
        "PROGRAM", "TARGET", "DECISION", "EIG_ROI", "ANOMALIES", "UNLOCK EV"
    );
    for s in summaries {
        let (decision, roi) = match &s.eig_decision {
            lodestone_valuation::EigPlanDecision::ExecuteAction { best, .. } => {
                let act = serde_json::to_value(best.action)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .unwrap_or_else(|| "probe".to_owned());
                (act, format!("{:.1}", best.eig_roi_usd_bits_per_step))
            }
            lodestone_valuation::EigPlanDecision::OptimalStop {
                remaining_entropy_bits,
                ..
            } => (
                format!("stop(H={remaining_entropy_bits:.2}b)"),
                "0.0".to_owned(),
            ),
        };
        println!(
            "{:<26} {:<28} {:<18} {:>10} {:>9} {:>9.0}$",
            cli_trunc(
                if s.program_id.is_empty() {
                    "-"
                } else {
                    &s.program_id
                },
                26
            ),
            cli_trunc(&s.target_id, 28),
            cli_trunc(&decision, 18),
            roi,
            s.anomalies.len(),
            s.test_account_roi.total_unlockable_ev_usd
        );
    }
    println!(
        "({} program(s) audited; pass --json for full EIG/RBAC matrix)",
        summaries.len()
    );
}

fn print_alerts_table(counts: &AlertCounts, alerts: &[AlertItem]) {
    let total = counts.critical + counts.warn + counts.info;
    println!(
        "Control-Plane Alerts: total={total} (critical={}, warn={}, info={})",
        counts.critical, counts.warn, counts.info
    );
    if alerts.is_empty() {
        println!("  No active alerts.");
        return;
    }
    println!(
        "{:<8} {:<26} {:<44} {:<24}",
        "SEV", "PROGRAM", "TITLE", "HINT"
    );
    for a in alerts.iter().take(50) {
        let sev = match a.severity {
            AlertSeverity::Critical => "CRIT",
            AlertSeverity::Warn => "WARN",
            AlertSeverity::Info => "INFO",
        };
        let hint = a
            .remediation
            .as_ref()
            .map(|r| r.label.as_str())
            .unwrap_or("-");
        println!(
            "{:<8} {:<26} {:<44} {:<24}",
            sev,
            cli_trunc(a.program_id.as_deref().unwrap_or("-"), 26),
            cli_trunc(&a.title, 44),
            cli_trunc(hint, 24)
        );
    }
    if alerts.len() > 50 {
        println!(
            "  ... {} more alert(s) (pass --json for all)",
            alerts.len() - 50
        );
    }
}

fn print_gatekeeper_table(status: &GatekeeperStatusSnapshot) {
    let t = &status.telemetry;
    println!(
        "BehavioralGatekeeper: chain_valid={}, zero_auto_submit={}, llm_override_allowed={}",
        status.receipt_chain_valid,
        status.policy.enforce_zero_auto_submit,
        status.policy.allow_llm_override
    );
    println!(
        "  Evaluated : {} (allowed={}, denied_scope={}, denied_taint={}, rerouted_loops={}, halted_budget={}, blocked_auto_submit={})",
        t.total_evaluated,
        t.allowed,
        t.denied_scope,
        t.denied_taint,
        t.rerouted_loops,
        t.halted_budget,
        t.blocked_auto_submit
    );
    println!(
        "  Chain Head: {} | History Keys: {} | Recent Receipts: {}",
        cli_trunc(&t.chain_head_blake3, 24),
        status.tracked_history_keys,
        status.recent_receipts.len()
    );
}

fn print_chaos_status_table(status: &serde_json::Value) {
    let tracked = status["tracked_programs"].as_u64().unwrap_or(0);
    let total_hashes = status["total_tracked_hashes"].as_u64().unwrap_or(0);
    println!("Chaos Public Dataset Status: tracked_programs={tracked}, total_tracked_hashes={total_hashes}");
    if let Some(progs) = status["programs"].as_array() {
        if progs.is_empty() {
            println!("  (no Chaos programs tracked yet; run `lodestone chaos sync` or `lodestone chaos seed-boresight`)");
            return;
        }
        println!(
            "{:<30} {:<24} {:>12} {:<16}",
            "PROGRAM", "CHAOS NAME", "HASHES", "LAST UPDATED"
        );
        for p in progs.iter().take(40) {
            println!(
                "{:<30} {:<24} {:>12} {:<16}",
                cli_trunc(p["program_id"].as_str().unwrap_or("-"), 30),
                cli_trunc(p["chaos_name"].as_str().unwrap_or("-"), 24),
                p["tracked_hashes"].as_u64().unwrap_or(0),
                cli_trunc(p["last_updated"].as_str().unwrap_or("-"), 16)
            );
        }
        if progs.len() > 40 {
            println!(
                "  ... {} more program(s) (pass --json for all)",
                progs.len() - 40
            );
        }
    }
}

fn print_search_table(query: &str, hits: &[lodestone_store::SearchHit]) {
    if hits.is_empty() {
        println!(
            "No FTS5 matches for \"{}\" (run `lodestone scope sync` or `lodestone ingest-har` first).",
            cli_trunc(query, 64)
        );
        return;
    }
    println!(
        "{:<10} {:<24} {:>7} {:<28} {:<36}",
        "KIND", "PROGRAM", "BM25", "TITLE", "SNIPPET"
    );
    for h in hits {
        println!(
            "{:<10} {:<24} {:>7.2} {:<28} {:<36}",
            cli_trunc(&h.entity_kind, 10),
            cli_trunc(&h.program_id, 24),
            h.bm25_score,
            cli_trunc(&h.title, 28),
            cli_trunc(&h.snippet, 36)
        );
    }
    println!(
        "({} hit(s) for \"{}\"; pass --json for full records)",
        hits.len(),
        cli_trunc(query, 48)
    );
}

fn print_har_ingest_summary(report: &HarIngestReport) {
    println!(
        "HAR 1.2 Surface Ingest ({}): snapshots={}, assets_upserted={}, graph_nodes={}, graph_edges={}, forms={}, xhr_endpoints={}, deltas={}, posture_captures={}, oos_dropped={}",
        cli_trunc(&report.program_id, 48),
        report.snapshots_parsed,
        report.assets_upserted,
        report.graph_nodes_upserted,
        report.graph_edges_upserted,
        report.forms_detected,
        report.xhr_endpoints,
        report.deltas_emitted,
        report.posture_captures_ingested,
        report.dropped_out_of_scope
    );
}

fn print_blast_radius_table(snap: &BlastRadiusSnapshot) {
    let h = &snap.portfolio_hhi;
    println!(
        "Blast-Radius Portfolio: assets={}, vendors={}, HHI={:.4}, eff_vendors={:.2}, reports={}, opportunities={} (auto_submit_prohibited={})",
        h.total_assets,
        h.distinct_vendors,
        h.hhi,
        h.effective_vendor_count,
        snap.reports.len(),
        snap.top_opportunities.len(),
        snap.auto_submit_prohibited
    );
    if !h.top_vendor_shares.is_empty() {
        let top_vendors: Vec<String> = h
            .top_vendor_shares
            .iter()
            .take(5)
            .map(|v| {
                format!(
                    "{} ({}, {:.1}%)",
                    cli_trunc(&v.vendor_key, 22),
                    v.asset_count,
                    v.share * 100.0
                )
            })
            .collect();
        println!("  Top Vendors : {}", top_vendors.join(", "));
    }
    if snap.top_opportunities.is_empty() {
        println!(
            "  (no cross-program blast-radius opportunities matched yet; pass --json for full portfolio detail)"
        );
        return;
    }
    println!(
        "{:<24} {:<30} {:<12} {:>6} {:>6} {:>9}",
        "TARGET PROGRAM", "ASSET", "CLASS", "SIM", "1ST-M", "BLAST EV"
    );
    for opp in snap.top_opportunities.iter().take(25) {
        println!(
            "{:<24} {:<30} {:<12} {:>6.2} {:>6.2} {:>9.0}",
            cli_trunc(&opp.target_program_id, 24),
            cli_trunc(&opp.target_asset_canonical, 30),
            cli_trunc(&opp.finding_class, 12),
            opp.idf_similarity,
            opp.first_mover_prob,
            opp.blast_ev_usd
        );
    }
    if snap.top_opportunities.len() > 25 {
        println!(
            "  ... {} more opportunity(ies) (pass --json for all)",
            snap.top_opportunities.len() - 25
        );
    }
}

/// Utility helper comparing two scope JSON snapshot files offline (used in CLI tests).
///
/// Reads both files strictly via `crate::config::read_regular_file_utf8_bounded`
/// (`O_NOFOLLOW | O_NONBLOCK` + open-fd `fstat` + bounded `16 MiB` limit).
///
/// # Errors
/// Returns an error if either file is non-regular/symlink/FIFO/oversized or cannot be parsed as a
/// [`lodestone_core::ProgramRecord`].
pub fn diff_program_files(
    old_path: &Path,
    new_path: &Path,
) -> Result<Vec<lodestone_core::DeltaEvent>> {
    let old_raw = crate::config::read_regular_file_utf8_bounded(
        old_path,
        MAX_EVIDENCE_FILE_BYTES,
        "old scope snapshot",
    )?;
    let new_raw = crate::config::read_regular_file_utf8_bounded(
        new_path,
        MAX_EVIDENCE_FILE_BYTES,
        "new scope snapshot",
    )?;
    let old: lodestone_core::ProgramRecord = serde_json::from_str(&old_raw)?;
    let new: lodestone_core::ProgramRecord = serde_json::from_str(&new_raw)?;
    Ok(diff_program_records(
        Some(&old),
        &new,
        lodestone_core::now_unix_secs(),
    ))
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;

    fn count_leaf_commands(cmd: &clap::Command) -> usize {
        let subs: Vec<_> = cmd
            .get_subcommands()
            .filter(|s| s.get_name() != "help")
            .collect();
        if subs.is_empty() {
            1
        } else {
            subs.into_iter().map(count_leaf_commands).sum()
        }
    }

    #[test]
    fn cli_command_debug_assert_and_exact_inventory_29_top_49_leaves() {
        let cmd = Cli::command();
        cmd.clone().debug_assert();

        let top_level: Vec<_> = cmd
            .get_subcommands()
            .filter(|s| s.get_name() != "help")
            .collect();
        assert_eq!(top_level.len(), 29, "expected 29 top-level subcommands");
        assert_eq!(
            count_leaf_commands(&cmd),
            49,
            "expected 49 total leaf commands"
        );

        // Verify all 5 SOTA frontier CLI commands + scorecard --fdr + Wave 2C search/ingest-har/--trace-jsonl parse cleanly.
        for argv in [
            vec!["lodestone", "race", "--program", "hackerone:acme", "--json"],
            vec!["lodestone", "drift", "--json"],
            vec!["lodestone", "blast-radius", "--program", "hackerone:acme"],
            vec!["lodestone", "policy-matrix", "--json"],
            vec![
                "lodestone",
                "findings",
                "cluster",
                "--program",
                "hackerone:acme",
                "--json",
            ],
            vec!["lodestone", "scorecard", "--fdr", "--json"],
            vec![
                "lodestone",
                "--trace-jsonl",
                "search",
                "graphql",
                "--kind",
                "finding",
                "--program",
                "hackerone:acme",
                "--limit",
                "10",
                "--json",
            ],
            vec![
                "lodestone",
                "ingest-har",
                "--program",
                "hackerone:acme",
                "--file",
                "./capture.har",
                "--json",
            ],
        ] {
            assert!(
                Cli::try_parse_from(&argv).is_ok(),
                "failed to parse CLI argv {argv:?}"
            );
        }
    }

    #[tokio::test]
    async fn cli_focus_modes_colored_demo_config_workers_and_edge_commands() {
        assert_eq!(
            ProgramFocusMode::from(CliFocusMode::All),
            ProgramFocusMode::All
        );
        assert_eq!(
            ProgramFocusMode::from(CliFocusMode::RareCornersFirst),
            ProgramFocusMode::RareCornersFirst
        );
        assert_eq!(
            ProgramFocusMode::from(CliFocusMode::FreshDeltasOnly),
            ProgramFocusMode::FreshDeltasOnly
        );
        assert_eq!(
            ProgramFocusMode::from(CliFocusMode::CredentialedOnly),
            ProgramFocusMode::CredentialedOnly
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let cfg_path = dir.path().join("lodestone.toml");
        let mut cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Standard4Gb);
        cfg.data_dir = dir.path().join("data");
        std::fs::write(&cfg_path, cfg.to_toml_string().expect("toml")).expect("write cfg");

        let cli_with_cfg = Cli::try_parse_from([
            "lodestone",
            "--config",
            cfg_path.to_str().expect("str"),
            "bench",
        ])
        .expect("parse");
        assert_eq!(
            resolve_worker_threads_for_cli(&cli_with_cfg),
            lodestone_core::PodProfile::Standard4Gb
                .budget()
                .tokio_worker_threads
        );

        // Colored non-JSON Demo output path (`L942-945`)
        let demo_dir = dir.path().join("demo-out");
        let demo_cli = Cli::try_parse_from([
            "lodestone",
            "--data-dir",
            cfg.data_dir.to_str().expect("str"),
            "demo",
            "--out-dir",
            demo_dir.to_str().expect("str"),
        ])
        .expect("parse demo");
        assert_eq!(
            execute_cli(demo_cli).await.expect("demo ok"),
            ExitCode::SUCCESS
        );

        // Footprint invalid fixture JSON error path
        let bad_fp = dir.path().join("bad-fp.json");
        std::fs::write(&bad_fp, "{not-an-array").expect("write");
        let fp_cli = Cli::try_parse_from([
            "lodestone",
            "--data-dir",
            cfg.data_dir.to_str().expect("str"),
            "footprint",
            "--fixture",
            bad_fp.to_str().expect("str"),
        ])
        .expect("parse fp");
        assert!(execute_cli(fp_cli).await.is_err());

        // Collision --program + --hypothesis-id path (errors cleanly when hypothesis absent)
        let coll_cli = Cli::try_parse_from([
            "lodestone",
            "--data-dir",
            cfg.data_dir.to_str().expect("str"),
            "collision",
            "--program",
            "hackerone:acme",
            "--hypothesis-id",
            "hyp_missing",
        ])
        .expect("parse coll");
        let _ = execute_cli(coll_cli).await;
    }

    #[tokio::test]
    async fn cli_diff_program_files_bounded_reader_and_csrf_token_warning() {
        // 1. --csrf-token warning triggers unconditionally whenever csrf_token is Some,
        //    including on `lodestone tui --once --plain --csrf-token ...` WITHOUT `--attach`.
        assert!(!warn_if_csrf_token_set(None));
        let synth_csrf = ["dead", "beef", "0123456789abcdef"].concat();
        assert!(warn_if_csrf_token_set(Some(&synth_csrf)));

        let dir = tempfile::tempdir().expect("tempdir");
        let data_dir = dir.path().join("data");
        let tui_cli = Cli::try_parse_from([
            "lodestone",
            "--data-dir",
            data_dir.to_str().expect("str"),
            "tui",
            "--once",
            "--plain",
            "--csrf-token",
            &synth_csrf,
        ])
        .expect("parse tui without attach");
        assert_eq!(
            execute_cli(tui_cli).await.expect("tui once ok"),
            ExitCode::SUCCESS
        );

        // 2. diff_program_files reads valid snapshots and rejects oversized, symlinks, and FIFOs.
        let now = lodestone_core::now_unix_secs();
        let make_prog = |domain: &str| {
            let kind = lodestone_core::AssetKind::ApexDomain {
                domain: domain.into(),
            };
            let mut rec = lodestone_core::ProgramRecord {
                program_id: "hackerone:diff-test".into(),
                platform: lodestone_core::Platform::HackerOne,
                name: "Diff Test".into(),
                url: "https://hackerone.com/diff-test".into(),
                active: true,
                offers_bounty: true,
                managed: true,
                policy: lodestone_core::ProgramPolicy::default(),
                payout_table: lodestone_core::PayoutTable::default(),
                includes: vec![lodestone_core::ScopeRule {
                    rule_id: lodestone_scope::compute_rule_id(&kind, domain, false),
                    raw_identifier: domain.into(),
                    kind,
                    canonical: domain.into(),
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
            lodestone_scope::finalize_program_record(&mut rec).expect("finalize");
            rec
        };
        let old_path = dir.path().join("old.json");
        let new_path = dir.path().join("new.json");
        std::fs::write(
            &old_path,
            serde_json::to_vec(&make_prog("a.example.test")).unwrap(),
        )
        .unwrap();
        std::fs::write(
            &new_path,
            serde_json::to_vec(&make_prog("b.example.test")).unwrap(),
        )
        .unwrap();
        let deltas = diff_program_files(&old_path, &new_path).expect("diff ok");
        assert!(!deltas.is_empty());

        let huge = dir.path().join("huge.json");
        let f = std::fs::File::create(&huge).unwrap();
        f.set_len((MAX_EVIDENCE_FILE_BYTES as u64) + 32).unwrap();
        drop(f);
        assert!(diff_program_files(&huge, &new_path).is_err());
        assert!(diff_program_files(&old_path, &huge).is_err());

        #[cfg(unix)]
        {
            let sym = dir.path().join("sym.json");
            std::os::unix::fs::symlink(&old_path, &sym).unwrap();
            assert!(diff_program_files(&sym, &new_path).is_err());
            assert!(diff_program_files(&old_path, &sym).is_err());

            let fifo = dir.path().join("pipe.json");
            let status = std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .expect("mkfifo");
            assert!(status.success());
            assert!(diff_program_files(&fifo, &new_path).is_err());
            assert!(diff_program_files(&old_path, &fifo).is_err());
        }
    }
}
