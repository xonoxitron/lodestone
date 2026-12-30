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

use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use lodestone_ai::FrontierApiConfig;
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
#[serde(default)]
pub struct EcosystemSettings {
    /// Root directory containing the 12 sibling suite repositories (`LODESTONE_SUITE_ROOT`).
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
#[serde(default)]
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
#[serde(default)]
pub struct ValuationSettings {
    /// Tier-0 EV scoring parameters (`B_bar_p`, VDP weight, SLA decay, crowding, surface weights).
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
#[serde(default)]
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
    #[serde(default)]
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

/// Pod daemon, telemetry dashboard, and safety runtime settings (`[runtime]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeSettings {
    /// Loopback bind address for the embedded Axum + SSE telemetry dashboard.
    pub ui_bind: String,
    /// Enforce strictly read-only UI mode (disables pause/resume/sync trigger POSTs).
    pub ui_read_only: bool,
    /// Cgroup v2/v1/`/proc/meminfo` memory watchdog polling interval in milliseconds.
    pub watchdog_poll_ms: u64,
    /// Autonomous cycle tick interval in seconds.
    pub cycle_interval_secs: u64,
    /// Start daemon paused until operator issues resume.
    pub pause_on_start: bool,
    /// Local digital-twin simulation toggle — MUST remain `false` in production configs.
    pub allow_loopback_sim: bool,
}

impl Default for RuntimeSettings {
    fn default() -> Self {
        Self {
            ui_bind: DEFAULT_UI_BIND.to_owned(),
            ui_read_only: false,
            watchdog_poll_ms: 1000,
            cycle_interval_secs: 30,
            pause_on_start: false,
            allow_loopback_sim: false,
        }
    }
}

/// Root declarative configuration for LODESTONE (`lodestone.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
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
    /// # Errors
    /// Returns an error if the file cannot be read, contains invalid TOML, or fails validation.
    pub fn load_from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read config file `{}`", path.display()))?;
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
        if self.valuation.scheduling_window_secs <= 0.0
            || !self.valuation.scheduling_window_secs.is_finite()
        {
            bail!("valuation.scheduling_window_secs must be finite and > 0");
        }
        if let Some(ref frontier) = self.ai.frontier {
            if !self.ai.allow_remote_tier3 && frontier.allow_remote_tier3 {
                bail!(
                    "inconsistent Tier-3 configuration: [ai].allow_remote_tier3 is false while [ai.frontier].allow_remote_tier3 is true; both must be true to permit remote Tier-3 egress"
                );
            }
            if frontier.model.trim().is_empty() {
                bail!("ai.frontier.model must not be empty");
            }
            if !frontier.cost_per_1k_input_usd.is_finite() || frontier.cost_per_1k_input_usd < 0.0 {
                bail!("ai.frontier.cost_per_1k_input_usd must be finite and >= 0");
            }
            if !frontier.cost_per_1k_output_usd.is_finite() || frontier.cost_per_1k_output_usd < 0.0
            {
                bail!("ai.frontier.cost_per_1k_output_usd must be finite and >= 0");
            }
        }
        Ok(())
    }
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
}
