//! Declarative TOML configuration (`lodestone.toml`) with fail-closed safe defaults,
//! small-tier pod profiles (`2gb` / `4gb` / `8gb`), sharding, opt-in Tier-3 Frontier API
//! configuration, and sibling security suite auto-discovery.
//!
//! Security invariants:
//! - Holds ZERO bug bounty platform submission tokens or submission API URLs.
//! - Defaults `runtime.allow_loopback_sim = false` (must remain `false` outside explicit
//!   offline demos/tests).
//! - Defaults `runtime.ui_bind = "127.0.0.1:8420"` and rejects non-loopback UI binds.
//! - Defaults `ecosystem.caplock_wrap_addr = "127.0.0.1:8788"` (avoids `boresight :8787`).
//! - Defaults `ai.allow_remote_tier3 = false` and `ai.frontier = None` (100% offline/local by default).

use std::collections::BTreeMap;
use std::io::Read as _;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use lodestone_ai::{FrontierApiConfig, FrontierProvider};
use lodestone_bridges::{
    default_suite_root, resolve_boresight_data_paths, EcosystemConfig, DEFAULT_CAPLOCK_WRAP_ADDR,
};
use lodestone_core::{PodBudget, PodProfile, ShardConfig};
use lodestone_evidence::discover_default_bounty_studio_cli;
use lodestone_valuation::{ExploreMode, ValuationConfig};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Default local telemetry & control dashboard loopback address.
pub const DEFAULT_UI_BIND: &str = "127.0.0.1:8420";

/// Default local Tier 1.5 Laya ONNX System-1 loopback sidecar address.
pub const DEFAULT_LAYA_ENDPOINT: &str = "http://127.0.0.1:8081";

/// Hard upper bound (`1 MiB`) for declarative `lodestone.toml` config file reads.
pub const MAX_CONFIG_FILE_BYTES: usize = 1024 * 1024;

/// Nuclei tags unconditionally prohibited in `runtime.active_scan_tags` (fail-closed).
const PROHIBITED_ACTIVE_SCAN_TAGS: &[&str] = &["dos", "intrusive", "fuzz", "bruteforce"];

#[cfg(unix)]
pub(crate) const fn unix_nofollow_nonblock_flags() -> Option<i32> {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "x86", target_arch = "riscv64")
    ))]
    {
        Some(0o400000 | 0o004000) // O_NOFOLLOW | O_NONBLOCK
    }
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
    {
        Some(0o100000 | 0o004000) // O_NOFOLLOW | O_NONBLOCK
    }
    #[cfg(any(target_os = "macos", target_os = "freebsd"))]
    {
        Some(0x0100 | 0x0004) // O_NOFOLLOW | O_NONBLOCK
    }
    #[cfg(not(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "riscv64",
                target_arch = "aarch64",
                target_arch = "arm"
            )
        ),
        target_os = "macos",
        target_os = "freebsd"
    )))]
    {
        None
    }
}

/// Atomically opens a regular non-symlink UTF-8 file strictly bounded to `max_bytes`.
///
/// On Unix targets with known `O_NOFOLLOW | O_NONBLOCK` constants, opens with both flags in a
/// single `open(2)` syscall (preventing symlink TOCTOU races and blocking FIFO hangs), then
/// verifies `file.metadata()?.file_type().is_file()` on the open file descriptor (`fstat`),
/// checks byte bounds via `.take(max_bytes + 1)`, and validates UTF-8.
///
/// # Errors
/// Returns an error if the path is missing, a symlink, a FIFO/directory/device, exceeds
/// `max_bytes`, or is not valid UTF-8.
pub(crate) fn read_regular_file_utf8_bounded(
    path: &Path,
    max_bytes: usize,
    label: &str,
) -> Result<String> {
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);

    #[cfg(unix)]
    let need_symlink_precheck = {
        use std::os::unix::fs::OpenOptionsExt;
        if let Some(flags) = unix_nofollow_nonblock_flags() {
            opts.custom_flags(flags);
            false
        } else {
            true
        }
    };
    #[cfg(not(unix))]
    let need_symlink_precheck = true;
    if need_symlink_precheck {
        let meta = std::fs::symlink_metadata(path)
            .with_context(|| format!("failed to inspect {label} `{}`", path.display()))?;
        if !meta.file_type().is_file() {
            bail!(
                "{label} path `{}` must be a regular file (symlinks/FIFOs/devices rejected)",
                path.display()
            );
        }
    }

    let file = opts.open(path).with_context(|| {
        format!(
            "failed to open {label} `{}` (symlinks/non-regular files rejected)",
            path.display()
        )
    })?;
    let fd_meta = file
        .metadata()
        .with_context(|| format!("failed to stat open {label} `{}`", path.display()))?;
    if !fd_meta.file_type().is_file() {
        bail!(
            "{label} path `{}` must be a regular file (FIFOs/directories/devices rejected)",
            path.display()
        );
    }
    if fd_meta.len() > max_bytes as u64 {
        bail!(
            "{label} `{}` exceeds {max_bytes} byte safety limit",
            path.display()
        );
    }

    let mut buf = Vec::new();
    file.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read {label} `{}`", path.display()))?;
    if buf.len() > max_bytes {
        bail!(
            "{label} `{}` exceeds {max_bytes} byte safety limit",
            path.display()
        );
    }
    String::from_utf8(buf)
        .with_context(|| format!("{label} `{}` is not valid UTF-8", path.display()))
}

/// Like [`read_regular_file_utf8_bounded`], returning `Ok(None)` when `path` does not exist
/// while still failing closed on symlinks, FIFOs, directories, oversized files, or invalid UTF-8.
pub(crate) fn read_optional_regular_file_utf8_bounded(
    path: &Path,
    max_bytes: usize,
    label: &str,
) -> Result<Option<String>> {
    match read_regular_file_utf8_bounded(path, max_bytes, label) {
        Ok(raw) => Ok(Some(raw)),
        Err(err)
            if err
                .downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound) =>
        {
            Ok(None)
        }
        Err(err) => Err(err),
    }
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct StrictShardConfig {
    index: u32,
    total: u32,
}

impl Default for StrictShardConfig {
    fn default() -> Self {
        let d = ShardConfig::default();
        Self {
            index: d.index,
            total: d.total,
        }
    }
}

fn deserialize_strict_shard<'de, D>(deserializer: D) -> Result<ShardConfig, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = StrictShardConfig::deserialize(deserializer)?;
    ShardConfig::new(raw.index, raw.total).map_err(serde::de::Error::custom)
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct StrictValuationConfig {
    severity_prior: [f64; 4],
    severity_shrinkage_tau: f64,
    default_tier_medians_usd: [f64; 4],
    default_paid_median_usd: f64,
    vdp_utility_floor_usd: f64,
    vdp_multiplier: f64,
    safe_harbor_full_bonus: f64,
    safe_harbor_partial_bonus: f64,
    safe_harbor_none_penalty: f64,
    ref_triage_hours: f64,
    ref_bounty_hours: f64,
    triage_decay_eta: f64,
    bounty_decay_eta: f64,
    freshness_anti_dup_factor: f64,
    delta_max_boost: f64,
    ref_rps: f64,
    waf_cost_lambda: f64,
    stage_base_costs: [f64; 8],
    stage_prior_hit_rates: [f64; 8],
    stack_prior_overrides: BTreeMap<String, f64>,
}

impl Default for StrictValuationConfig {
    fn default() -> Self {
        let ValuationConfig {
            severity_prior,
            severity_shrinkage_tau,
            default_tier_medians_usd,
            default_paid_median_usd,
            vdp_utility_floor_usd,
            vdp_multiplier,
            safe_harbor_full_bonus,
            safe_harbor_partial_bonus,
            safe_harbor_none_penalty,
            ref_triage_hours,
            ref_bounty_hours,
            triage_decay_eta,
            bounty_decay_eta,
            freshness_anti_dup_factor,
            delta_max_boost,
            ref_rps,
            waf_cost_lambda,
            stage_base_costs,
            stage_prior_hit_rates,
            stack_prior_overrides,
        } = ValuationConfig::default();
        Self {
            severity_prior,
            severity_shrinkage_tau,
            default_tier_medians_usd,
            default_paid_median_usd,
            vdp_utility_floor_usd,
            vdp_multiplier,
            safe_harbor_full_bonus,
            safe_harbor_partial_bonus,
            safe_harbor_none_penalty,
            ref_triage_hours,
            ref_bounty_hours,
            triage_decay_eta,
            bounty_decay_eta,
            freshness_anti_dup_factor,
            delta_max_boost,
            ref_rps,
            waf_cost_lambda,
            stage_base_costs,
            stage_prior_hit_rates,
            stack_prior_overrides,
        }
    }
}

impl From<StrictValuationConfig> for ValuationConfig {
    fn from(s: StrictValuationConfig) -> Self {
        Self {
            severity_prior: s.severity_prior,
            severity_shrinkage_tau: s.severity_shrinkage_tau,
            default_tier_medians_usd: s.default_tier_medians_usd,
            default_paid_median_usd: s.default_paid_median_usd,
            vdp_utility_floor_usd: s.vdp_utility_floor_usd,
            vdp_multiplier: s.vdp_multiplier,
            safe_harbor_full_bonus: s.safe_harbor_full_bonus,
            safe_harbor_partial_bonus: s.safe_harbor_partial_bonus,
            safe_harbor_none_penalty: s.safe_harbor_none_penalty,
            ref_triage_hours: s.ref_triage_hours,
            ref_bounty_hours: s.ref_bounty_hours,
            triage_decay_eta: s.triage_decay_eta,
            bounty_decay_eta: s.bounty_decay_eta,
            freshness_anti_dup_factor: s.freshness_anti_dup_factor,
            delta_max_boost: s.delta_max_boost,
            ref_rps: s.ref_rps,
            waf_cost_lambda: s.waf_cost_lambda,
            stage_base_costs: s.stage_base_costs,
            stage_prior_hit_rates: s.stage_prior_hit_rates,
            stack_prior_overrides: s.stack_prior_overrides,
        }
    }
}

fn deserialize_strict_valuation<'de, D>(deserializer: D) -> Result<ValuationConfig, D::Error>
where
    D: Deserializer<'de>,
{
    StrictValuationConfig::deserialize(deserializer).map(ValuationConfig::from)
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct StrictFrontierApiConfig {
    provider: FrontierProvider,
    model: String,
    base_url_override: Option<String>,
    api_key_env: String,
    allow_remote_tier3: bool,
    max_tokens: u32,
    timeout_secs: u64,
    cost_per_1k_input_usd: f64,
    cost_per_1k_output_usd: f64,
    strict_redact_egress: bool,
    allow_loopback_broker: bool,
}

impl Default for StrictFrontierApiConfig {
    fn default() -> Self {
        let d = FrontierApiConfig::default();
        Self {
            provider: d.provider,
            model: d.model,
            base_url_override: None,
            // Match `FrontierApiConfig`'s serde default (`""`) so provider-specific defaults
            // resolve via `effective_api_key_env()`.
            api_key_env: String::new(),
            allow_remote_tier3: false,
            max_tokens: d.max_tokens,
            timeout_secs: d.timeout_secs,
            cost_per_1k_input_usd: d.cost_per_1k_input_usd,
            cost_per_1k_output_usd: d.cost_per_1k_output_usd,
            strict_redact_egress: true,
            allow_loopback_broker: false,
        }
    }
}

impl From<StrictFrontierApiConfig> for FrontierApiConfig {
    fn from(s: StrictFrontierApiConfig) -> Self {
        Self {
            provider: s.provider,
            model: s.model,
            base_url_override: s.base_url_override,
            api_key_env: s.api_key_env,
            allow_remote_tier3: s.allow_remote_tier3,
            max_tokens: s.max_tokens,
            timeout_secs: s.timeout_secs,
            cost_per_1k_input_usd: s.cost_per_1k_input_usd,
            cost_per_1k_output_usd: s.cost_per_1k_output_usd,
            strict_redact_egress: s.strict_redact_egress,
            allow_loopback_broker: s.allow_loopback_broker,
        }
    }
}

fn deserialize_strict_frontier_opt<'de, D>(
    deserializer: D,
) -> Result<Option<FrontierApiConfig>, D::Error>
where
    D: Deserializer<'de>,
{
    Option::<StrictFrontierApiConfig>::deserialize(deserializer)
        .map(|opt| opt.map(FrontierApiConfig::from))
}

/// Parses human-friendly pod profile labels (`"2gb"`, `"small2_gb"`, `"pod2gb"`, `"4gb"`,
/// `"standard4_gb"`, `"pod4gb"`, `"8gb"`, `"performance8_gb"`, `"pod8gb"`).
///
/// # Errors
/// Returns an error if `raw` does not match a known pod profile.
pub fn parse_pod_profile(raw: &str) -> Result<PodProfile> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "2gb" | "small2_gb" | "small_2gb" | "small" | "pod2gb" | "pod-2gb" => {
            Ok(PodProfile::Small2Gb)
        }
        "4gb" | "standard4_gb" | "standard_4gb" | "standard" | "pod4gb" | "pod-4gb" => {
            Ok(PodProfile::Standard4Gb)
        }
        "8gb" | "performance8_gb" | "performance_8gb" | "performance" | "pod8gb" | "pod-8gb" => {
            Ok(PodProfile::Performance8Gb)
        }
        other => bail!(
            "unknown pod profile `{other}` (expected one of: 2gb, 4gb, 8gb, small2_gb, standard4_gb, performance8_gb)"
        ),
    }
}

/// Canonical short slug for [`PodProfile`] (`"2gb"`, `"4gb"`, or `"8gb"`).
#[must_use]
pub const fn pod_profile_slug(profile: PodProfile) -> &'static str {
    match profile {
        PodProfile::Small2Gb => "2gb",
        PodProfile::Standard4Gb => "4gb",
        PodProfile::Performance8Gb => "8gb",
    }
}

fn serialize_pod_profile<S>(profile: &PodProfile, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    serializer.serialize_str(pod_profile_slug(*profile))
}

fn deserialize_pod_profile<'de, D>(deserializer: D) -> Result<PodProfile, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    parse_pod_profile(&raw).map_err(serde::de::Error::custom)
}

/// Sibling security suite tool discovery and path overrides (`[ecosystem]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EcosystemSettings {
    /// Root directory containing the 11 public sibling suite repositories (`LODESTONE_SUITE_ROOT`).
    pub suite_root: PathBuf,
    /// Optional explicit override for `BORESIGHT_DATA_DIR`.
    pub boresight_data_dir: Option<PathBuf>,
    /// Optional explicit override for `BORESIGHT_DB`.
    pub boresight_db: Option<PathBuf>,
    /// Loopback bind address for `caplock wrap` (default `"127.0.0.1:8788"`, avoiding `boresight :8787`).
    pub caplock_wrap_addr: String,
    /// Path to `bounty-report-studio/cli/bounty-studio.mjs`.
    pub bounty_studio_cli: PathBuf,
}

impl Default for EcosystemSettings {
    fn default() -> Self {
        let eco = EcosystemConfig::from_env();
        let (bs_dir, bs_db) = resolve_boresight_data_paths(&eco.suite_root);
        let default_bs_cli = eco
            .suite_root
            .join("bounty-report-studio")
            .join("cli")
            .join("bounty-studio.mjs");
        let bounty_studio_cli = if default_bs_cli.is_file() {
            default_bs_cli
        } else {
            discover_default_bounty_studio_cli()
        };
        Self {
            suite_root: eco.suite_root,
            boresight_data_dir: Some(bs_dir),
            boresight_db: Some(bs_db),
            caplock_wrap_addr: DEFAULT_CAPLOCK_WRAP_ADDR.to_owned(),
            bounty_studio_cli,
        }
    }
}

/// Authorized scope & Chaos feed ingestion configuration (`[scope]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ScopeSettings {
    /// Enable zero-key `arkadiyt/bounty-targets-data` public scope connector.
    pub enable_bounty_targets_data: bool,
    /// Enable zero-key `https://chaos-data.projectdiscovery.io/index.json` connector.
    pub enable_chaos_public: bool,
    /// Enable zero-key `disclose.io` safe-harbor metadata connector.
    pub enable_disclose_io: bool,
    /// Optional local JSON/TOML scope fixture files (ideal for offline or private programs).
    pub local_fixture_paths: Vec<PathBuf>,
    /// Periodic scope & Chaos sync cadence in seconds (default `1800` = 30 min).
    pub sync_interval_secs: u64,
    /// Paid-bounty-only filter (when `true`, VDP-only programs are excluded from active runs).
    pub paid_bounty_only: bool,
}

impl Default for ScopeSettings {
    fn default() -> Self {
        Self {
            enable_bounty_targets_data: true,
            enable_chaos_public: true,
            enable_disclose_io: true,
            local_fixture_paths: Vec::new(),
            sync_interval_secs: 1800,
            paid_bounty_only: false,
        }
    }
}

/// Quantitative valuation and contextual bandit settings (`[valuation]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ValuationSettings {
    /// Tier-0 EV scoring parameters (`B_bar_p`, VDP weight, SLA decay, crowding, surface weights).
    #[serde(deserialize_with = "deserialize_strict_valuation")]
    pub ev: ValuationConfig,
    /// Exploration policy (`"thompson"` for async multi-worker diversity, `"linucb"` for deterministic replay).
    pub explore_mode: String,
    /// Deterministic PRNG seed for Thompson Sampling / reproducible replay.
    pub bandit_seed: u64,
    /// Scheduling window length in seconds for the Lagrangian Knapsack scheduler.
    pub scheduling_window_secs: f64,
}

impl Default for ValuationSettings {
    fn default() -> Self {
        Self {
            ev: ValuationConfig::default(),
            explore_mode: "thompson".to_owned(),
            bandit_seed: 0x10DE_570E_0000_0001,
            scheduling_window_secs: 60.0,
        }
    }
}

impl ValuationSettings {
    /// Resolves the configured [`ExploreMode`].
    #[must_use]
    pub fn resolved_explore_mode(&self) -> ExploreMode {
        if self.explore_mode.eq_ignore_ascii_case("linucb")
            || self.explore_mode.eq_ignore_ascii_case("deterministic")
            || self
                .explore_mode
                .eq_ignore_ascii_case("deterministic_linucb")
        {
            ExploreMode::DeterministicLinUcb
        } else {
            ExploreMode::ThompsonSampling
        }
    }
}

/// Tiered CPU-first Micro-AI configuration (`[ai]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AiSettings {
    /// Enable optional Tier 1.5 local Laya ONNX System-1 loopback sidecar (`4gb`/`8gb`).
    pub enable_tier15_laya: bool,
    /// Loopback URL for local Laya `/v1/systemone` sidecar (non-loopback rejected fail-closed).
    pub laya_endpoint: String,
    /// Enable optional Tier 2 local `asmie-cli` constrained JSON backend.
    pub enable_tier2_asmie: bool,
    /// Optional explicit path to a verified `>= 1 MiB` `.asmie`/`.gguf` model file.
    pub asmie_model_path: Option<PathBuf>,
    /// Optional local OpenAI-compatible server URL (e.g. `http://127.0.0.1:8080` for `llama-server`).
    pub openai_compat_url: Option<String>,
    /// Optional model identifier for OpenAI-compatible backend.
    pub openai_compat_model: Option<String>,
    /// Explicit opt-in required for remote Tier-3 escalation (MUST stay `false` offline).
    pub allow_remote_tier3: bool,
    /// Optional structured Tier-3 Frontier API-Key LLM configuration (`[ai.frontier]`).
    ///
    /// Fails closed offline by default (`None`, or when present with `allow_remote_tier3 = false`,
    /// `allow_loopback_broker = false`, and `strict_redact_egress = true`).
    #[serde(default, deserialize_with = "deserialize_strict_frontier_opt")]
    pub frontier: Option<FrontierApiConfig>,
    /// Deterministic PRNG seed for Tier-1 LeJEPA + 3-head MPC.
    pub lejepa_seed: u64,
}

impl Default for AiSettings {
    fn default() -> Self {
        Self {
            enable_tier15_laya: false,
            laya_endpoint: DEFAULT_LAYA_ENDPOINT.to_owned(),
            enable_tier2_asmie: false,
            asmie_model_path: None,
            openai_compat_url: None,
            openai_compat_model: None,
            allow_remote_tier3: false,
            frontier: None,
            lejepa_seed: 0x4C4F_4445_5354_4F4E,
        }
    }
}

fn default_active_scan_severities() -> Vec<String> {
    vec![
        "medium".to_owned(),
        "high".to_owned(),
        "critical".to_owned(),
    ]
}

const fn default_active_max_rps() -> f64 {
    5.0
}

const fn default_active_crawl_depth() -> u8 {
    2
}

const fn default_active_top_ports() -> u16 {
    100
}

/// Pod daemon, telemetry dashboard, active scanner controls, and safety runtime settings (`[runtime]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RuntimeSettings {
    /// Loopback bind address for the embedded Axum + SSE telemetry dashboard.
    pub ui_bind: String,
    /// Enforce strictly read-only UI mode (disables pause/resume/sync trigger POSTs).
    pub ui_read_only: bool,
    /// Cgroup v2/v1/`/proc/meminfo` memory watchdog polling interval in milliseconds.
    pub watchdog_poll_ms: u64,
    /// Autonomous cycle tick interval in seconds (`> 0`).
    pub cycle_interval_secs: u64,
    /// Start daemon paused until operator issues resume.
    pub pause_on_start: bool,
    /// Local digital-twin simulation toggle — MUST remain `false` in production configs.
    pub allow_loopback_sim: bool,
    /// Explicit opt-in enabling authorized active ProjectDiscovery stages (`httpx`/`tlsx`, `katana`,
    /// `naabu`, `nuclei`) strictly through the loopback `ScopeEgressProxy` and `BehavioralGatekeeper`.
    /// Defaults to `false` (fail-closed passive-only unless explicitly opted in).
    #[serde(default)]
    pub enable_active_scanners: bool,
    /// Operator-installed Nuclei template paths/directories passed via `-t`.
    #[serde(default)]
    pub active_scan_templates: Vec<PathBuf>,
    /// Operator-configured Nuclei template tags passed via `-tags`.
    #[serde(default)]
    pub active_scan_tags: Vec<String>,
    /// Operator-configured Nuclei severity filter (`info`/`low`/`medium`/`high`/`critical`).
    #[serde(default = "default_active_scan_severities")]
    pub active_scan_severities: Vec<String>,
    /// Maximum active requests per second (always further capped by `ProgramPolicy::max_rps` & pod budget).
    #[serde(default = "default_active_max_rps")]
    pub active_max_rps: f64,
    /// Maximum `katana` crawl depth (`1..=5`, default `2`).
    #[serde(default = "default_active_crawl_depth")]
    pub active_crawl_depth: u8,
    /// Bounded `naabu` `-top-ports` count (`1..=1000`, default `100`).
    #[serde(default = "default_active_top_ports")]
    pub active_top_ports: u16,
}

/// Alias for [`RuntimeSettings`] preserving ergonomics across callers.
pub type RuntimeConfig = RuntimeSettings;

impl Default for RuntimeSettings {
    fn default() -> Self {
        Self {
            ui_bind: DEFAULT_UI_BIND.to_owned(),
            ui_read_only: false,
            watchdog_poll_ms: 1000,
            cycle_interval_secs: 30,
            pause_on_start: false,
            allow_loopback_sim: false,
            enable_active_scanners: false,
            active_scan_templates: Vec::new(),
            active_scan_tags: Vec::new(),
            active_scan_severities: default_active_scan_severities(),
            active_max_rps: default_active_max_rps(),
            active_crawl_depth: default_active_crawl_depth(),
            active_top_ports: default_active_top_ports(),
        }
    }
}

/// Root declarative configuration for LODESTONE (`lodestone.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LodestoneConfig {
    /// Target hardware pod profile (`"2gb"`, `"4gb"`, or `"8gb"`).
    #[serde(
        serialize_with = "serialize_pod_profile",
        deserialize_with = "deserialize_pod_profile"
    )]
    pub profile: PodProfile,
    /// Persistent working directory storing `lodestone.db`, evidence bundles, and exports.
    pub data_dir: PathBuf,
    /// Horizontal fleet shard assignment (`index < total`, zero broker required).
    #[serde(deserialize_with = "deserialize_strict_shard")]
    pub shard: ShardConfig,
    /// Sibling security suite tool discovery & path overrides.
    pub ecosystem: EcosystemSettings,
    /// Scope & Chaos public dataset connectors.
    pub scope: ScopeSettings,
    /// Quantitative EV & contextual bandit settings.
    pub valuation: ValuationSettings,
    /// Tiered Micro-AI settings (Tier 0+1 always active; Tier 1.5/2/3 opt-in).
    pub ai: AiSettings,
    /// Daemon, cgroup watchdog, and local dashboard settings.
    pub runtime: RuntimeSettings,
}

impl Default for LodestoneConfig {
    fn default() -> Self {
        Self::for_profile(PodProfile::Standard4Gb)
    }
}

impl LodestoneConfig {
    /// Constructs a safe, ready-to-run [`LodestoneConfig`] tuned for `profile`.
    #[must_use]
    pub fn for_profile(profile: PodProfile) -> Self {
        let mut cfg = Self {
            profile,
            data_dir: PathBuf::from("./lodestone-data"),
            shard: ShardConfig::default(),
            ecosystem: EcosystemSettings::default(),
            scope: ScopeSettings::default(),
            valuation: ValuationSettings::default(),
            ai: AiSettings::default(),
            runtime: RuntimeSettings::default(),
        };
        if matches!(profile, PodProfile::Small2Gb) {
            cfg.ai.enable_tier15_laya = false;
            cfg.ai.enable_tier2_asmie = false;
        }
        cfg
    }

    /// Loads and validates a [`LodestoneConfig`] from a TOML file on disk.
    ///
    /// Opens the config file atomically with `O_NOFOLLOW | O_NONBLOCK`, verifies it is a regular
    /// file on the open file descriptor, and bounds reads strictly to [`MAX_CONFIG_FILE_BYTES`]
    /// (`1 MiB`).
    ///
    /// # Errors
    /// Returns an error if the file cannot be read, is a symlink/FIFO/oversized, contains invalid
    /// TOML, or fails validation.
    pub fn load_from_file(path: &Path) -> Result<Self> {
        let raw = read_regular_file_utf8_bounded(path, MAX_CONFIG_FILE_BYTES, "config file")?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse TOML config `{}`", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Serializes this configuration to clean, human-readable TOML.
    ///
    /// # Errors
    /// Returns an error if TOML serialization fails.
    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string_pretty(self).context("failed to serialize LodestoneConfig to TOML")
    }

    /// Computes the verified [`PodBudget`] for the active [`PodProfile`].
    #[must_use]
    pub const fn pod_budget(&self) -> PodBudget {
        self.profile.budget()
    }

    /// Resolves the SQLite WAL database path (`<data_dir>/lodestone.db`).
    #[must_use]
    pub fn db_path(&self) -> PathBuf {
        self.data_dir.join("lodestone.db")
    }

    /// Resolves the Ed25519 signing seed path (`<data_dir>/lodestone-signing.key`).
    #[must_use]
    pub fn signing_key_path(&self) -> PathBuf {
        self.data_dir.join("lodestone-signing.key")
    }

    /// Resolves the scratch directory (`<data_dir>/scratch`).
    #[must_use]
    pub fn scratch_dir(&self) -> PathBuf {
        self.data_dir.join("scratch")
    }

    /// Resolves the CVD evidence output directory (`<data_dir>/cvd`).
    #[must_use]
    pub fn cvd_dir(&self) -> PathBuf {
        self.data_dir.join("cvd")
    }

    /// Returns the effective `LODESTONE_SUITE_ROOT` path (falling back to auto-discovery).
    #[must_use]
    pub fn suite_root(&self) -> PathBuf {
        if self.ecosystem.suite_root.as_os_str().is_empty() {
            default_suite_root()
        } else {
            self.ecosystem.suite_root.clone()
        }
    }

    /// Validates all safety, sharding, frontier pricing, and loopback-binding invariants fail-closed.
    ///
    /// # Errors
    /// Returns an error if shard bounds, loopback UI bind, frontier fields, or numeric budgets are invalid.
    pub fn validate(&self) -> Result<()> {
        ShardConfig::new(self.shard.index, self.shard.total)
            .context("invalid [shard] configuration")?;
        if self.data_dir.as_os_str().is_empty() {
            bail!("data_dir must not be empty");
        }
        let ui_sock: SocketAddr = self.runtime.ui_bind.parse().with_context(|| {
            format!(
                "runtime.ui_bind `{}` must be a valid host:port socket address",
                self.runtime.ui_bind
            )
        })?;
        if !ui_sock.ip().is_loopback() {
            bail!(
                "runtime.ui_bind `{}` rejected: LODESTONE UI MUST bind exclusively to a loopback address (127.0.0.1 or [::1])",
                self.runtime.ui_bind
            );
        }
        if self.runtime.watchdog_poll_ms < 100 {
            bail!("runtime.watchdog_poll_ms must be >= 100 ms");
        }
        if self.runtime.cycle_interval_secs == 0 {
            bail!("runtime.cycle_interval_secs must be > 0");
        }
        if self.scope.sync_interval_secs == 0 {
            bail!("scope.sync_interval_secs must be > 0");
        }
        let caplock_sock: SocketAddr =
            self.ecosystem.caplock_wrap_addr.parse().with_context(|| {
                format!(
                    "ecosystem.caplock_wrap_addr `{}` must be a valid host:port socket address",
                    self.ecosystem.caplock_wrap_addr
                )
            })?;
        if !caplock_sock.ip().is_loopback() {
            bail!(
                "ecosystem.caplock_wrap_addr `{}` rejected: caplock wrap MUST bind strictly to a loopback address (127.0.0.1 or [::1])",
                self.ecosystem.caplock_wrap_addr
            );
        }
        let explore_norm = self.valuation.explore_mode.trim().to_ascii_lowercase();
        if !matches!(
            explore_norm.as_str(),
            "thompson" | "thompson_sampling" | "linucb" | "deterministic" | "deterministic_linucb"
        ) {
            bail!(
                "valuation.explore_mode `{}` rejected (expected one of: thompson, thompson_sampling, linucb, deterministic, deterministic_linucb)",
                self.valuation.explore_mode
            );
        }
        validate_loopback_http_url(&self.ai.laya_endpoint, "ai.laya_endpoint")?;
        if let Some(ref compat_url) = self.ai.openai_compat_url {
            if self.ai.allow_remote_tier3 {
                validate_http_url(compat_url, "ai.openai_compat_url", false)?;
            } else {
                validate_loopback_http_url(compat_url, "ai.openai_compat_url")?;
            }
        }
        if let Some(ref model_path) = self.ai.asmie_model_path {
            if model_path.as_os_str().is_empty() {
                bail!("ai.asmie_model_path must not be empty when specified");
            }
        }
        if self.ai.enable_tier2_asmie && self.ai.asmie_model_path.is_none() {
            bail!(
                "ai.enable_tier2_asmie is true but ai.asmie_model_path is unset (specify a verified >=1 MiB .asmie/.gguf model path)"
            );
        }
        if !self.runtime.active_max_rps.is_finite()
            || self.runtime.active_max_rps <= 0.0
            || self.runtime.active_max_rps > 500.0
        {
            bail!("runtime.active_max_rps must be finite and in (0.0, 500.0]");
        }
        if !(1..=5).contains(&self.runtime.active_crawl_depth) {
            bail!("runtime.active_crawl_depth must be in 1..=5");
        }
        if !matches!(self.runtime.active_top_ports, 100 | 1000) {
            bail!("runtime.active_top_ports must be 100 or 1000 (matching real naabu -top-ports)");
        }
        for sev in &self.runtime.active_scan_severities {
            if sev.bytes().any(|b| b < 0x20 || b == 0x7f)
                || sev != sev.trim()
                || !matches!(
                    sev.to_ascii_lowercase().as_str(),
                    "info" | "low" | "medium" | "high" | "critical"
                )
            {
                bail!(
                    "runtime.active_scan_severities contains invalid severity `{sev}` (expected info, low, medium, high, or critical without surrounding whitespace or control chars)"
                );
            }
        }
        for tag in &self.runtime.active_scan_tags {
            if tag.is_empty()
                || tag != tag.trim()
                || tag.bytes().any(|b| b < 0x20 || b == 0x7f)
                || tag.starts_with('-')
                || !tag
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
            {
                bail!("runtime.active_scan_tags contains invalid tag `{tag}`");
            }
            if PROHIBITED_ACTIVE_SCAN_TAGS
                .iter()
                .any(|prohibited| tag.eq_ignore_ascii_case(prohibited))
            {
                bail!(
                    "runtime.active_scan_tags contains prohibited Nuclei tag `{tag}` (dos/intrusive/fuzz/bruteforce are unconditionally forbidden)"
                );
            }
        }
        for tmpl in &self.runtime.active_scan_templates {
            let rendered = tmpl.to_string_lossy();
            let trimmed = rendered.trim();
            if trimmed.is_empty()
                || rendered != trimmed
                || rendered.contains('\0')
                || trimmed.starts_with('-')
                || rendered.bytes().any(|b| b < 0x20 || b == 0x7f)
            {
                bail!("runtime.active_scan_templates contains invalid path `{rendered}`");
            }
        }
        if self.valuation.scheduling_window_secs <= 0.0
            || !self.valuation.scheduling_window_secs.is_finite()
        {
            bail!("valuation.scheduling_window_secs must be finite and > 0");
        }
        validate_valuation_config(&self.valuation.ev)?;
        if let Some(ref frontier) = self.ai.frontier {
            if !self.ai.allow_remote_tier3 && frontier.allow_remote_tier3 {
                bail!(
                    "inconsistent Tier-3 configuration: [ai].allow_remote_tier3 is false while [ai.frontier].allow_remote_tier3 is true; both must be true to permit remote Tier-3 egress"
                );
            }
            if frontier.model.trim().is_empty() {
                bail!("ai.frontier.model must not be empty");
            }
            if frontier.max_tokens == 0 || frontier.max_tokens > 128_000 {
                bail!("ai.frontier.max_tokens must be in 1..=128000");
            }
            if frontier.timeout_secs == 0 || frontier.timeout_secs > 600 {
                bail!("ai.frontier.timeout_secs must be in 1..=600");
            }
            if !frontier.cost_per_1k_input_usd.is_finite() || frontier.cost_per_1k_input_usd < 0.0 {
                bail!("ai.frontier.cost_per_1k_input_usd must be finite and >= 0");
            }
            if !frontier.cost_per_1k_output_usd.is_finite() || frontier.cost_per_1k_output_usd < 0.0
            {
                bail!("ai.frontier.cost_per_1k_output_usd must be finite and >= 0");
            }
            if let Some(ref base_url) = frontier.base_url_override {
                if !frontier.allow_remote_tier3 {
                    validate_loopback_http_url(base_url, "ai.frontier.base_url_override")?;
                } else if !(frontier.allow_loopback_broker
                    && validate_loopback_http_url(base_url, "ai.frontier.base_url_override")
                        .is_ok())
                {
                    validate_http_url(base_url, "ai.frontier.base_url_override", true)?;
                }
            }
        }
        Ok(())
    }
}

fn validate_valuation_config(ev: &ValuationConfig) -> Result<()> {
    for (idx, v) in ev.severity_prior.iter().enumerate() {
        if !v.is_finite() || *v < 0.0 {
            bail!("valuation.ev.severity_prior[{idx}] must be finite and >= 0");
        }
    }
    if !ev.severity_shrinkage_tau.is_finite() || ev.severity_shrinkage_tau < 0.0 {
        bail!("valuation.ev.severity_shrinkage_tau must be finite and >= 0");
    }
    for (idx, v) in ev.default_tier_medians_usd.iter().enumerate() {
        if !v.is_finite() || *v < 0.0 {
            bail!("valuation.ev.default_tier_medians_usd[{idx}] must be finite and >= 0");
        }
    }
    if !ev.default_paid_median_usd.is_finite() || ev.default_paid_median_usd < 0.0 {
        bail!("valuation.ev.default_paid_median_usd must be finite and >= 0");
    }
    if !ev.vdp_utility_floor_usd.is_finite() || ev.vdp_utility_floor_usd < 0.0 {
        bail!("valuation.ev.vdp_utility_floor_usd must be finite and >= 0");
    }
    if !ev.vdp_multiplier.is_finite() || !(0.0..=1.0).contains(&ev.vdp_multiplier) {
        bail!("valuation.ev.vdp_multiplier must be finite and in 0.0..=1.0");
    }
    if !ev.safe_harbor_full_bonus.is_finite() || ev.safe_harbor_full_bonus < 0.0 {
        bail!("valuation.ev.safe_harbor_full_bonus must be finite and >= 0");
    }
    if !ev.safe_harbor_partial_bonus.is_finite() || ev.safe_harbor_partial_bonus < 0.0 {
        bail!("valuation.ev.safe_harbor_partial_bonus must be finite and >= 0");
    }
    if !ev.safe_harbor_none_penalty.is_finite() || ev.safe_harbor_none_penalty < 0.0 {
        bail!("valuation.ev.safe_harbor_none_penalty must be finite and >= 0");
    }
    if !ev.ref_triage_hours.is_finite() || ev.ref_triage_hours <= 0.0 {
        bail!("valuation.ev.ref_triage_hours must be finite and > 0");
    }
    if !ev.ref_bounty_hours.is_finite() || ev.ref_bounty_hours <= 0.0 {
        bail!("valuation.ev.ref_bounty_hours must be finite and > 0");
    }
    if !ev.triage_decay_eta.is_finite() || ev.triage_decay_eta < 0.0 {
        bail!("valuation.ev.triage_decay_eta must be finite and >= 0");
    }
    if !ev.bounty_decay_eta.is_finite() || ev.bounty_decay_eta < 0.0 {
        bail!("valuation.ev.bounty_decay_eta must be finite and >= 0");
    }
    if !ev.freshness_anti_dup_factor.is_finite()
        || !(0.0..=1.0).contains(&ev.freshness_anti_dup_factor)
    {
        bail!("valuation.ev.freshness_anti_dup_factor must be finite and in 0.0..=1.0");
    }
    if !ev.delta_max_boost.is_finite() || ev.delta_max_boost < 0.0 {
        bail!("valuation.ev.delta_max_boost must be finite and >= 0");
    }
    if !ev.ref_rps.is_finite() || ev.ref_rps <= 0.0 {
        bail!("valuation.ev.ref_rps must be finite and > 0");
    }
    if !ev.waf_cost_lambda.is_finite() || ev.waf_cost_lambda < 0.0 {
        bail!("valuation.ev.waf_cost_lambda must be finite and >= 0");
    }
    for (idx, v) in ev.stage_base_costs.iter().enumerate() {
        if !v.is_finite() || *v <= 0.0 {
            bail!("valuation.ev.stage_base_costs[{idx}] must be finite and > 0");
        }
    }
    for (idx, v) in ev.stage_prior_hit_rates.iter().enumerate() {
        if !v.is_finite() || !(0.0..=1.0).contains(v) {
            bail!("valuation.ev.stage_prior_hit_rates[{idx}] must be finite and in 0.0..=1.0");
        }
    }
    for (k, v) in &ev.stack_prior_overrides {
        if !v.is_finite() || *v < 0.0 {
            bail!("valuation.ev.stack_prior_overrides[`{k}`] must be finite and >= 0");
        }
    }
    Ok(())
}

fn validate_http_url(raw: &str, field: &str, require_https: bool) -> Result<reqwest::Url> {
    if raw.bytes().any(|b| b < 0x20 || b == 0x7f) {
        bail!("{field} must not contain raw control characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.bytes().any(|b| b <= 0x20 || b == 0x7f)
        || trimmed.contains('\\')
    {
        bail!(
            "{field} must be a valid HTTP(S) URL without control chars, whitespace, or backslashes"
        );
    }
    let has_https = trimmed
        .as_bytes()
        .get(..8)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"https://"));
    let has_http = trimmed
        .as_bytes()
        .get(..7)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"http://"));
    if require_https {
        if !has_https {
            bail!("{field} `{trimmed}` must start strictly with `https://`");
        }
    } else if !has_http && !has_https {
        bail!("{field} `{trimmed}` must start strictly with `http://` or `https://`");
    }
    let after_scheme = if has_https {
        trimmed.get(8..).unwrap_or("")
    } else {
        trimmed.get(7..).unwrap_or("")
    };
    let authority = after_scheme.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') || authority.contains('%') {
        bail!("{field} `{trimmed}` has empty, credentialed, or percent-encoded authority");
    }
    let parsed = reqwest::Url::parse(trimmed)
        .with_context(|| format!("{field} `{trimmed}` is not a valid URL"))?;
    if require_https {
        if parsed.scheme() != "https" {
            bail!("{field} `{trimmed}` must use https:// scheme");
        }
    } else if !matches!(parsed.scheme(), "http" | "https") {
        bail!("{field} `{trimmed}` must use http:// or https:// scheme");
    }
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        bail!("{field} `{trimmed}` must not include credentials, query, or fragment");
    }
    if parsed.port() == Some(0) {
        bail!("{field} `{trimmed}` must not specify port 0");
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        bail!("{field} `{trimmed}` is missing host");
    }
    Ok(parsed)
}

fn validate_loopback_http_url(raw: &str, field: &str) -> Result<()> {
    let parsed = validate_http_url(raw, field, false)?;
    let Some(host_raw) = parsed.host_str() else {
        bail!("{field} `{raw}` is missing host");
    };
    let unbracketed = host_raw
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host_raw);
    let is_loopback = unbracketed.eq_ignore_ascii_case("localhost")
        || unbracketed
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    if !is_loopback {
        bail!(
            "{field} `{raw}` rejected: MUST target a loopback host (127.0.0.1, [::1], or localhost)"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_roundtrips_toml_for_all_three_pod_profiles() {
        for profile in [
            PodProfile::Small2Gb,
            PodProfile::Standard4Gb,
            PodProfile::Performance8Gb,
        ] {
            let cfg = LodestoneConfig::for_profile(profile);
            cfg.validate().expect("valid default config");
            let toml_str = cfg.to_toml_string().expect("serialize");
            let parsed: LodestoneConfig = toml::from_str(&toml_str).expect("deserialize");
            assert_eq!(parsed.profile, profile);
            assert!(!parsed.runtime.allow_loopback_sim);
            assert!(!parsed.ai.allow_remote_tier3);
            assert_eq!(parsed.ecosystem.caplock_wrap_addr, "127.0.0.1:8788");
            assert_eq!(parsed.runtime.ui_bind, "127.0.0.1:8420");
        }
    }

    #[test]
    fn config_rejects_non_loopback_ui_bind_and_bad_shards() {
        let mut cfg = LodestoneConfig::default();
        cfg.runtime.ui_bind = "0.0.0.0:8420".into();
        assert!(cfg.validate().is_err());

        let cfg2 = LodestoneConfig {
            shard: ShardConfig { index: 2, total: 2 },
            ..LodestoneConfig::default()
        };
        assert!(cfg2.validate().is_err());
    }

    #[test]
    fn pod_profile_parser_accepts_friendly_and_canonical_aliases() {
        assert_eq!(parse_pod_profile("2gb").unwrap(), PodProfile::Small2Gb);
        assert_eq!(
            parse_pod_profile("small2_gb").unwrap(),
            PodProfile::Small2Gb
        );
        assert_eq!(
            parse_pod_profile("pod4gb").unwrap(),
            PodProfile::Standard4Gb
        );
        assert_eq!(
            parse_pod_profile("performance8_gb").unwrap(),
            PodProfile::Performance8Gb
        );
        assert!(parse_pod_profile("16tb").is_err());
    }

    #[test]
    fn config_validation_and_load_from_file_cover_all_error_paths() {
        let dir = tempfile::tempdir().expect("tempdir");

        // Missing file -> error
        assert!(LodestoneConfig::load_from_file(&dir.path().join("missing.toml")).is_err());

        // Malformed TOML -> error
        let bad_toml = dir.path().join("bad.toml");
        std::fs::write(&bad_toml, "profile = [not-valid-toml").unwrap();
        assert!(LodestoneConfig::load_from_file(&bad_toml).is_err());

        // Valid file round-trip
        let good_toml = dir.path().join("good.toml");
        let cfg = LodestoneConfig::for_profile(PodProfile::Standard4Gb);
        std::fs::write(&good_toml, cfg.to_toml_string().unwrap()).unwrap();
        let loaded = LodestoneConfig::load_from_file(&good_toml).expect("load valid toml");
        assert_eq!(loaded.profile, PodProfile::Standard4Gb);

        // Empty data_dir -> error
        let empty_dir = LodestoneConfig {
            data_dir: PathBuf::new(),
            ..LodestoneConfig::default()
        };
        assert!(empty_dir.validate().is_err());

        // Malformed ui_bind -> error
        let mut bad_bind = LodestoneConfig::default();
        bad_bind.runtime.ui_bind = "not-a-socket-addr".into();
        assert!(bad_bind.validate().is_err());

        // watchdog_poll_ms < 100 -> error
        let mut bad_poll = LodestoneConfig::default();
        bad_poll.runtime.watchdog_poll_ms = 50;
        assert!(bad_poll.validate().is_err());

        // scheduling_window_secs <= 0 / NaN / Inf -> error
        for bad_w in [0.0, -5.0, f64::NAN, f64::INFINITY] {
            let mut bad_win = LodestoneConfig::default();
            bad_win.valuation.scheduling_window_secs = bad_w;
            assert!(bad_win.validate().is_err());
        }

        // resolved_explore_mode variants & empty suite_root fallback
        let mut vcfg = ValuationSettings {
            explore_mode: "deterministic_linucb".into(),
            ..ValuationSettings::default()
        };
        assert_eq!(
            vcfg.resolved_explore_mode(),
            lodestone_valuation::ExploreMode::DeterministicLinUcb
        );
        vcfg.explore_mode = "deterministic".into();
        assert_eq!(
            vcfg.resolved_explore_mode(),
            lodestone_valuation::ExploreMode::DeterministicLinUcb
        );
        vcfg.explore_mode = "linucb".into();
        assert_eq!(
            vcfg.resolved_explore_mode(),
            lodestone_valuation::ExploreMode::DeterministicLinUcb
        );
        vcfg.explore_mode = "thompson".into();
        assert_eq!(
            vcfg.resolved_explore_mode(),
            lodestone_valuation::ExploreMode::ThompsonSampling
        );

        let mut root_cfg = LodestoneConfig::default();
        root_cfg.ecosystem.suite_root = PathBuf::new();
        assert_eq!(root_cfg.suite_root(), default_suite_root());
    }

    #[test]
    fn config_frontier_toml_roundtrips_with_fail_closed_defaults() {
        use lodestone_ai::FrontierProvider;

        for (provider_str, expected_provider, model) in [
            ("openai", FrontierProvider::OpenAi, "gpt-4o-mini"),
            (
                "anthropic",
                FrontierProvider::Anthropic,
                "claude-sonnet-4-20250514",
            ),
            ("gemini", FrontierProvider::Gemini, "gemini-2.5-flash"),
            (
                "openai_compatible",
                FrontierProvider::OpenAiCompatible,
                "local-broker-model",
            ),
        ] {
            let raw = format!(
                "profile = \"4gb\"\n[ai.frontier]\nprovider = \"{provider_str}\"\nmodel = \"{model}\"\n"
            );
            let parsed: LodestoneConfig = toml::from_str(&raw).expect("parse frontier toml");
            parsed.validate().expect("valid frontier config");
            let frontier = parsed.ai.frontier.as_ref().expect("frontier present");
            assert_eq!(frontier.provider, expected_provider);
            assert_eq!(frontier.model, model);
            assert!(!frontier.allow_remote_tier3);
            assert!(!frontier.allow_loopback_broker);
            assert!(frontier.strict_redact_egress);

            let serialized = parsed.to_toml_string().expect("reserialize");
            let reparsed: LodestoneConfig = toml::from_str(&serialized).expect("reparse");
            assert_eq!(reparsed.ai.frontier, parsed.ai.frontier);
        }

        // Empty frontier model rejected fail-closed.
        let mut bad = LodestoneConfig::default();
        bad.ai.frontier = Some(FrontierApiConfig {
            model: "   ".into(),
            ..FrontierApiConfig::default()
        });
        assert!(bad.validate().is_err());

        // Negative pricing rejected fail-closed.
        let mut bad_price = LodestoneConfig::default();
        bad_price.ai.frontier = Some(FrontierApiConfig {
            cost_per_1k_input_usd: -0.01,
            ..FrontierApiConfig::default()
        });
        assert!(bad_price.validate().is_err());
    }

    #[test]
    fn config_validates_all_hardening_fields_and_denies_unknown_keys() {
        // Unknown top-level / nested fields fail-closed (#268 #10).
        assert!(
            toml::from_str::<LodestoneConfig>("profile = \"4gb\"\n[egress]\nfoo = 1\n").is_err()
        );
        assert!(toml::from_str::<LodestoneConfig>(
            "profile = \"4gb\"\n[runtime]\nunknown_knob = true\n"
        )
        .is_err());

        // Non-loopback caplock_wrap_addr rejected (#268 #2).
        let mut c = LodestoneConfig::default();
        c.ecosystem.caplock_wrap_addr = "0.0.0.0:8788".into();
        assert!(c.validate().is_err());

        // Typo explore_mode rejected (#268 #6).
        let mut c = LodestoneConfig::default();
        c.valuation.explore_mode = "lin_ucb".into();
        assert!(c.validate().is_err());

        // Non-loopback laya_endpoint rejected (#268 #7).
        let mut c = LodestoneConfig::default();
        c.ai.laya_endpoint = "https://remote.example.com:8081".into();
        assert!(c.validate().is_err());
        c.ai.laya_endpoint = "ftp://127.0.0.1:8081".into();
        assert!(c.validate().is_err());
        c.ai.laya_endpoint = "http://user:pass@127.0.0.1:8081".into();
        assert!(c.validate().is_err());
        c.ai.laya_endpoint = "http://[::1]:8081".into();
        assert!(c.validate().is_ok());

        // enable_tier2_asmie without model path rejected (#268 #8).
        let mut c = LodestoneConfig::default();
        c.ai.enable_tier2_asmie = true;
        c.ai.asmie_model_path = None;
        assert!(c.validate().is_err());
        c.ai.asmie_model_path = Some(PathBuf::new());
        assert!(c.validate().is_err());
        c.ai.asmie_model_path = Some(PathBuf::from("/var/lib/lodestone/model.asmie"));
        assert!(c.validate().is_ok());

        // Zero intervals rejected (#268 #9).
        let mut c = LodestoneConfig::default();
        c.scope.sync_interval_secs = 0;
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.runtime.cycle_interval_secs = 0;
        assert!(c.validate().is_err());

        // Active scanner field validations (#292).
        let mut c = LodestoneConfig::default();
        c.runtime.active_max_rps = 0.0;
        assert!(c.validate().is_err());
        c.runtime.active_max_rps = f64::NAN;
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.runtime.active_crawl_depth = 0;
        assert!(c.validate().is_err());
        c.runtime.active_crawl_depth = 6;
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.runtime.active_top_ports = 0;
        assert!(c.validate().is_err());
        c.runtime.active_top_ports = 50;
        assert!(c.validate().is_err());
        c.runtime.active_top_ports = 1001;
        assert!(c.validate().is_err());
        c.runtime.active_top_ports = 100;
        assert!(c.validate().is_ok());
        c.runtime.active_top_ports = 1000;
        assert!(c.validate().is_ok());
        let mut c = LodestoneConfig::default();
        c.runtime.active_scan_severities = vec!["extreme".into()];
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.runtime.active_scan_tags = vec!["-bad-flag".into()];
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.runtime.active_scan_templates = vec![PathBuf::from("-evil")];
        assert!(c.validate().is_err());

        // Backwards-compatible TOML omitting all new active fields still parses cleanly with defaults.
        let minimal = "profile = \"2gb\"\n[runtime]\nui_bind = \"127.0.0.1:8420\"\n";
        let parsed: LodestoneConfig = toml::from_str(minimal).expect("minimal toml");
        parsed.validate().expect("valid minimal");
        assert!(!parsed.runtime.enable_active_scanners);
        assert_eq!(parsed.runtime.active_crawl_depth, 2);
        assert_eq!(parsed.runtime.active_top_ports, 100);
        assert_eq!(
            parsed.runtime.active_scan_severities,
            vec!["medium", "high", "critical"]
        );
    }

    #[test]
    fn all_deploy_pod_toml_profiles_parse_and_validate_cleanly() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root");
        for name in ["pod-2gb.toml", "pod-4gb.toml", "pod-8gb.toml"] {
            let path = root.join("deploy").join(name);
            let cfg = LodestoneConfig::load_from_file(&path)
                .unwrap_or_else(|e| panic!("failed to load {}: {e:#}", path.display()));
            assert!(!cfg.runtime.allow_loopback_sim);
            assert!(!cfg.runtime.enable_active_scanners);
            assert!(!cfg.ai.allow_remote_tier3);
        }
    }

    #[test]
    fn config_bounded_reader_rejects_oversized_symlink_directory_and_fifo() {
        let dir = tempfile::tempdir().expect("tempdir");

        // Oversized config file (> 1 MiB) rejected fail-closed.
        let huge = dir.path().join("huge.toml");
        let f = std::fs::File::create(&huge).expect("create");
        f.set_len((MAX_CONFIG_FILE_BYTES as u64) + 64)
            .expect("set_len");
        drop(f);
        assert!(LodestoneConfig::load_from_file(&huge).is_err());

        // Directory rejected fail-closed.
        let subdir = dir.path().join("adir");
        std::fs::create_dir(&subdir).expect("mkdir");
        assert!(read_regular_file_utf8_bounded(&subdir, 1024, "test").is_err());

        // Invalid UTF-8 rejected fail-closed.
        let bad_utf8 = dir.path().join("bad-utf8.toml");
        std::fs::write(&bad_utf8, [0xff_u8, 0xfe, 0x80]).expect("write");
        assert!(read_regular_file_utf8_bounded(&bad_utf8, 1024, "test").is_err());

        #[cfg(unix)]
        {
            // Symlink rejected atomically via O_NOFOLLOW.
            let real = dir.path().join("real.toml");
            std::fs::write(&real, "profile = \"2gb\"\n").expect("write real");
            let link = dir.path().join("link.toml");
            std::os::unix::fs::symlink(&real, &link).expect("symlink");
            assert!(LodestoneConfig::load_from_file(&link).is_err());

            // FIFO rejected immediately via O_NONBLOCK + open-fd fstat (zero hang!).
            let fifo = dir.path().join("pipe.toml");
            let status = std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .expect("mkfifo");
            assert!(status.success());
            assert!(LodestoneConfig::load_from_file(&fifo).is_err());
        }
    }

    #[test]
    fn config_wave_d2_hardens_active_scan_urls_valuation_frontier_and_nested_unknown_fields() {
        // 1. Prohibited Nuclei tags (case-insensitive) + untrimmed/control active_scan_* rejected.
        for bad_tag in [
            "dos",
            "DOS",
            "intrusive",
            "Intrusive",
            "fuzz",
            "FUZZ",
            "bruteforce",
            "BruteForce",
            " cve",
            "cve ",
            "cve\n",
            "cve\r",
            "cve\t",
            "cve\x7f",
        ] {
            let mut c = LodestoneConfig::default();
            c.runtime.active_scan_tags = vec![bad_tag.into()];
            assert!(c.validate().is_err(), "expected tag `{bad_tag:?}` rejected");
        }
        let mut ok_tag = LodestoneConfig::default();
        ok_tag.runtime.active_scan_tags =
            vec!["cve".into(), "misconfig".into(), "exposure_v2.1".into()];
        assert!(ok_tag.validate().is_ok());

        for bad_sev in [" medium", "medium ", "medium\n", "high\r", "low\x00"] {
            let mut c = LodestoneConfig::default();
            c.runtime.active_scan_severities = vec![bad_sev.into()];
            assert!(
                c.validate().is_err(),
                "expected severity `{bad_sev:?}` rejected"
            );
        }

        for bad_tmpl in [
            " -evil",
            "-evil",
            " /tmp/a.yaml",
            "/tmp/a.yaml ",
            "/tmp/a.yaml\n",
            "/tmp/a\0b",
        ] {
            let mut c = LodestoneConfig::default();
            c.runtime.active_scan_templates = vec![PathBuf::from(bad_tmpl)];
            assert!(
                c.validate().is_err(),
                "expected template `{bad_tmpl:?}` rejected"
            );
        }
        let mut ok_tmpl = LodestoneConfig::default();
        ok_tmpl.runtime.active_scan_templates = vec![PathBuf::from("/opt/templates/safe.yaml")];
        assert!(ok_tmpl.validate().is_ok());

        // 2. Strict loopback URL validation: WHATWG http: without //, :0, ///, @, control chars.
        for bad_url in [
            "http:127.0.0.1:8081",
            "https:127.0.0.1:8081",
            "http:///127.0.0.1:8081",
            "http:\\\\127.0.0.1:8081",
            "http://127.0.0.1:0",
            "http://[::1]:0",
            "http://localhost:0",
            "http://@127.0.0.1:8081",
            "http://127.0.0.1:8081\n",
            "http://127.0.0.1:8081?q=1",
            "http://127.0.0.1:8081#frag",
            "http://169.254.169.254:8081",
            "http://localhost.:8081",
            "http://[::ffff:127.0.0.1]:8081",
        ] {
            let mut c = LodestoneConfig::default();
            c.ai.laya_endpoint = bad_url.into();
            assert!(
                c.validate().is_err(),
                "expected laya_endpoint `{bad_url:?}` rejected"
            );
        }

        // 3. ai.openai_compat_url validation (loopback-only offline, general HTTP/HTTPS when remote).
        let mut c = LodestoneConfig::default();
        c.ai.openai_compat_url = Some("https://api.openai.com/v1".into());
        assert!(
            c.validate().is_err(),
            "remote openai_compat_url must fail when allow_remote_tier3=false"
        );
        c.ai.openai_compat_url = Some("http://127.0.0.1:8080/v1".into());
        assert!(c.validate().is_ok());
        c.ai.openai_compat_url = Some("http://127.0.0.1:0".into());
        assert!(c.validate().is_err());
        c.ai.allow_remote_tier3 = true;
        c.ai.openai_compat_url = Some("https://api.openai.com/v1".into());
        assert!(c.validate().is_ok());
        c.ai.openai_compat_url = Some("http://user:pass@api.openai.com/v1".into());
        assert!(c.validate().is_err());
        c.ai.openai_compat_url = Some("https://api.openai.com:0/v1".into());
        assert!(c.validate().is_err());

        // 4. valuation.ev numeric bounds validation.
        let mut c = LodestoneConfig::default();
        c.valuation.ev.severity_prior[0] = -0.1;
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.valuation.ev.severity_prior[1] = f64::NAN;
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.valuation.ev.vdp_multiplier = 1.1;
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.valuation.ev.ref_triage_hours = 0.0;
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.valuation.ev.ref_bounty_hours = -1.0;
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.valuation.ev.ref_rps = f64::INFINITY;
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.valuation.ev.delta_max_boost = -0.5;
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.valuation.ev.stage_base_costs[0] = 0.0;
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.valuation.ev.stage_prior_hit_rates[0] = 1.5;
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.valuation
            .ev
            .stack_prior_overrides
            .insert("graphql".into(), f64::NAN);
        assert!(c.validate().is_err());

        // 5. ai.frontier bounds + base_url_override validation.
        let mut c = LodestoneConfig::default();
        c.ai.frontier = Some(FrontierApiConfig {
            max_tokens: 0,
            ..FrontierApiConfig::default()
        });
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.ai.frontier = Some(FrontierApiConfig {
            max_tokens: 128_001,
            ..FrontierApiConfig::default()
        });
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.ai.frontier = Some(FrontierApiConfig {
            timeout_secs: 0,
            ..FrontierApiConfig::default()
        });
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.ai.frontier = Some(FrontierApiConfig {
            timeout_secs: 601,
            ..FrontierApiConfig::default()
        });
        assert!(c.validate().is_err());
        // Offline frontier rejects remote base_url_override, accepts loopback.
        let mut c = LodestoneConfig::default();
        c.ai.frontier = Some(FrontierApiConfig {
            base_url_override: Some("https://openrouter.ai/api/v1".into()),
            ..FrontierApiConfig::default()
        });
        assert!(c.validate().is_err());
        let mut c = LodestoneConfig::default();
        c.ai.frontier = Some(FrontierApiConfig {
            base_url_override: Some("http://127.0.0.1:8788".into()),
            allow_loopback_broker: true,
            ..FrontierApiConfig::default()
        });
        assert!(c.validate().is_ok());
        // Remote frontier requires https:// (rejects plaintext remote http:// & :0 & userinfo).
        let mut c = LodestoneConfig::default();
        c.ai.allow_remote_tier3 = true;
        c.ai.frontier = Some(FrontierApiConfig {
            allow_remote_tier3: true,
            base_url_override: Some("http://openrouter.ai/api/v1".into()),
            ..FrontierApiConfig::default()
        });
        assert!(c.validate().is_err());
        c.ai.frontier = Some(FrontierApiConfig {
            allow_remote_tier3: true,
            base_url_override: Some("https://openrouter.ai:0/api/v1".into()),
            ..FrontierApiConfig::default()
        });
        assert!(c.validate().is_err());
        c.ai.frontier = Some(FrontierApiConfig {
            allow_remote_tier3: true,
            base_url_override: Some("https://openrouter.ai/api/v1".into()),
            ..FrontierApiConfig::default()
        });
        assert!(c.validate().is_ok());

        // 6. Nested deny_unknown_fields on [shard], [valuation.ev], and [ai.frontier].
        assert!(
            toml::from_str::<LodestoneConfig>(
                "profile = \"4gb\"\n[shard]\nindex = 0\ntotal = 1\nextra = 9\n"
            )
            .is_err(),
            "[shard] must reject unknown fields"
        );
        assert!(
            toml::from_str::<LodestoneConfig>(
                "profile = \"4gb\"\n[valuation.ev]\nvdp_multiplier = 0.0\nbogus = 1\n"
            )
            .is_err(),
            "[valuation.ev] must reject unknown fields"
        );
        assert!(
            toml::from_str::<LodestoneConfig>("profile = \"4gb\"\n[ai.frontier]\nprovider = \"openai\"\nmodel = \"gpt-4o-mini\"\nsecret_knob = true\n").is_err(),
            "[ai.frontier] must reject unknown fields"
        );
        // Valid partial [valuation.ev] parses & validates cleanly.
        let valid_ev: LodestoneConfig = toml::from_str(
            "profile = \"4gb\"\n[valuation.ev]\nvdp_multiplier = 0.0\nref_rps = 12.0\n",
        )
        .expect("partial valuation.ev");
        valid_ev.validate().expect("valid partial valuation.ev");
        assert_eq!(valid_ev.valuation.ev.vdp_multiplier, 0.0);
        assert_eq!(valid_ev.valuation.ev.ref_rps, 12.0);
    }

    proptest::proptest! {
        #[test]
        fn prop_config_toml_roundtrip_preserves_invariants(
            profile_idx in 0_u8..3,
            shard_total in 1_u32..=16,
            shard_rem in 0_u32..16,
            poll_ms in 100_u64..=60_000,
            cycle_secs in 1_u64..=3600,
            sync_secs in 1_u64..=86_400,
            active_rps in 1_u32..=100,
            crawl_depth in 1_u8..=5,
            top_ports_idx in 0_u8..2,
            enable_active in proptest::bool::ANY,
        ) {
            let profile = match profile_idx {
                0 => PodProfile::Small2Gb,
                1 => PodProfile::Standard4Gb,
                _ => PodProfile::Performance8Gb,
            };
            let top_ports: u16 = if top_ports_idx == 0 { 100 } else { 1000 };
            let mut cfg = LodestoneConfig::for_profile(profile);
            cfg.shard = ShardConfig::new(shard_rem % shard_total, shard_total).unwrap();
            cfg.runtime.watchdog_poll_ms = poll_ms;
            cfg.runtime.cycle_interval_secs = cycle_secs;
            cfg.scope.sync_interval_secs = sync_secs;
            cfg.runtime.active_max_rps = f64::from(active_rps);
            cfg.runtime.active_crawl_depth = crawl_depth;
            cfg.runtime.active_top_ports = top_ports;
            cfg.runtime.enable_active_scanners = enable_active;
            cfg.validate().unwrap();

            let encoded = cfg.to_toml_string().unwrap();
            let decoded: LodestoneConfig = toml::from_str(&encoded).unwrap();
            decoded.validate().unwrap();
            proptest::prop_assert_eq!(decoded.profile, cfg.profile);
            proptest::prop_assert_eq!(decoded.shard, cfg.shard);
            proptest::prop_assert_eq!(decoded.runtime.enable_active_scanners, enable_active);
            proptest::prop_assert_eq!(decoded.runtime.active_crawl_depth, crawl_depth);
            proptest::prop_assert_eq!(decoded.runtime.active_top_ports, top_ports);
            proptest::prop_assert_eq!(decoded.scope.sync_interval_secs, sync_secs);
        }
    }
}
