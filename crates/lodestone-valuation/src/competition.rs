//! First-Mover Duplicate-Race & Program SLA-Liquidity Engine (`competition`).
//!
//! Authorized, scope-governed analytical quantitative economics for autonomous pentest and
//! continuous bug bounty attack-surface monitoring:
//! - **Sub-Critical Hawkes Self-Exciting Crowd Intensity** (Hawkes 1971; Laub et al. 2021):
//!   models hunter-attention bursts following program launches, scope expansions, Chaos
//!   updates, and public disclosures using an `O(1)` recursive exponential kernel with
//!   strictly enforced stability (`alpha / beta <= 0.95`) and inverse damping on
//!   statistically rare corners (`RarityExplorationEngine`).
//! - **Weibull-Hawkes First-Mover Survival & Deadline Urgency**: integrates the coupled
//!   Weibull-Hawkes race hazard via singularity-free 8-point Gauss-Legendre quadrature
//!   (`< 1e-10` error vs closed-form Weibull and high-resolution reference integration)
//!   to compute `P_first_mover in (0, 1]`, exact `first_mover_half_life_hours`, and a
//!   bounded `race_urgency_multiplier in [1.0, 3.5]`.
//! - **Empirical-Bayes Gamma-Exponential Program SLA-Liquidity & Zombie Detector**:
//!   models time-to-triage and time-to-payout with conjugate Gamma-Exponential posteriors
//!   (including exact right-censored survival updates for stale open queues) to compute
//!   discounted NPV liquidity `L_sla(p) = exp(-r * E[T_pay]) * p_responsive(p)` and
//!   detect unresponsive programs ([`ZombieProgramVerdict`]) before burning pod hours.

use std::collections::BTreeMap;

use lodestone_core::ProgramMetrics;
use serde::{Deserialize, Serialize};

use crate::ev::{sanitize_nonneg, sanitize_pos, sanitize_range};
use crate::rarity::{MAX_RARITY_MULTIPLIER, MIN_RARITY_MULTIPLIER};

/// Maximum permitted Hawkes branching ratio `alpha / beta` enforcing strict sub-criticality.
pub const MAX_HAWKES_BRANCHING_RATIO: f64 = 0.95;

/// Minimum allowed race urgency multiplier (no urgency boost).
pub const MIN_RACE_URGENCY_MULTIPLIER: f64 = 1.0;

/// Maximum allowed race urgency multiplier (peak active duplicate-race urgency).
pub const MAX_RACE_URGENCY_MULTIPLIER: f64 = 3.5;

/// Hard upper bound on accumulated Hawkes excitation state `R(t)` for numerical safety.
pub const MAX_HAWKES_EXCITATION: f64 = 10_000.0;

/// Hard upper bound on computed `first_mover_half_life_hours` (1 year = `8,760` hours).
pub const MAX_HALF_LIFE_HOURS: f64 = 8_760.0;

/// Default maximum number of tracked per-program Hawkes states in [`CompetitionEngine`].
pub const DEFAULT_MAX_TRACKED_PROGRAMS: usize = 4_096;

/// Symmetric 8-point Gauss-Legendre quadrature nodes on `[-1, 1]` (exact for degree `<= 15`).
const GL8_NODES: [f64; 8] = [
    -0.960_289_856_497_536_3,
    -0.796_666_477_413_626_7,
    -0.525_532_409_916_329,
    -0.183_434_642_495_649_8,
    0.183_434_642_495_649_8,
    0.525_532_409_916_329,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_3,
];

/// Symmetric 8-point Gauss-Legendre quadrature weights on `[-1, 1]`.
const GL8_WEIGHTS: [f64; 8] = [
    0.101_228_536_290_376_3,
    0.222_381_034_453_374_5,
    0.313_706_645_877_887_3,
    0.362_683_783_378_362,
    0.362_683_783_378_362,
    0.313_706_645_877_887_3,
    0.222_381_034_453_374_5,
    0.101_228_536_290_376_3,
];

/// Tunable configuration for [`CompetitionEngine`] (TOML/JSON-serializable).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "RawCompetitionConfig")]
pub struct CompetitionConfig {
    /// Baseline crowd arrival rate scalar `mu_0` (normalized competitor arrivals per Weibull scale).
    pub base_arrival_rate: f64,
    /// Hawkes self-excitation jump amplitude `alpha` (`hour^-1`), strictly clamped to `<= 0.95 * beta`.
    pub hawkes_alpha_per_hour: f64,
    /// Hawkes exponential decay rate `beta` (`hour^-1`, default `0.08` => `~8.66h` burst half-life).
    pub hawkes_beta_per_hour: f64,
    /// Chaos subdomain logarithmic popularity weight `c_chaos >= 0`.
    pub chaos_popularity_weight: f64,
    /// Additive crowd amplification weight `c_public >= 0` for public (non-private) programs.
    pub public_program_crowd_boost: f64,
    /// Multiplicative crowd discount for invite-only / private programs in `(0.1, 1.0]`.
    pub private_program_crowd_factor: f64,
    /// Weibull shape parameter `k_w > 0` (`< 1` infant-mortality burst, `1` exponential, `> 1` wear-out).
    pub weibull_shape_k: f64,
    /// Weibull characteristic scale `theta_w > 0` in hours (default `48.0` hours).
    pub weibull_scale_hours: f64,
    /// Half-saturation pressure constant governing Michaelis-Menten `race_urgency_multiplier in [1.0, 3.5]`.
    pub urgency_half_saturation: f64,
    /// Conjugate Gamma prior shape `alpha_0 > 1` for Empirical-Bayes SLA estimation (default `6.0`).
    pub sla_prior_shape: f64,
    /// Prior expected time-to-triage in hours (default `72.0` h = 3 days).
    pub prior_triage_hours: f64,
    /// Prior expected time-to-bounty in hours (default `336.0` h = 14 days).
    pub prior_bounty_hours: f64,
    /// Continuous hourly NPV discount rate `r_disc >= 0` on expected payout latency.
    pub payout_discount_rate_per_hour: f64,
    /// Characteristic triage staleness horizon in hours for responsiveness decay (default `720.0` h = 30 d).
    pub triage_staleness_horizon_hours: f64,
    /// Maximum number of per-program Hawkes states retained in memory (pod RAM cap).
    pub max_tracked_programs: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
struct RawCompetitionConfig {
    base_arrival_rate: f64,
    hawkes_alpha_per_hour: f64,
    hawkes_beta_per_hour: f64,
    chaos_popularity_weight: f64,
    public_program_crowd_boost: f64,
    private_program_crowd_factor: f64,
    weibull_shape_k: f64,
    weibull_scale_hours: f64,
    urgency_half_saturation: f64,
    sla_prior_shape: f64,
    prior_triage_hours: f64,
    prior_bounty_hours: f64,
    payout_discount_rate_per_hour: f64,
    triage_staleness_horizon_hours: f64,
    max_tracked_programs: usize,
}

impl Default for RawCompetitionConfig {
    fn default() -> Self {
        let d = CompetitionConfig::default();
        Self {
            base_arrival_rate: d.base_arrival_rate,
            hawkes_alpha_per_hour: d.hawkes_alpha_per_hour,
            hawkes_beta_per_hour: d.hawkes_beta_per_hour,
            chaos_popularity_weight: d.chaos_popularity_weight,
            public_program_crowd_boost: d.public_program_crowd_boost,
            private_program_crowd_factor: d.private_program_crowd_factor,
            weibull_shape_k: d.weibull_shape_k,
            weibull_scale_hours: d.weibull_scale_hours,
            urgency_half_saturation: d.urgency_half_saturation,
            sla_prior_shape: d.sla_prior_shape,
            prior_triage_hours: d.prior_triage_hours,
            prior_bounty_hours: d.prior_bounty_hours,
            payout_discount_rate_per_hour: d.payout_discount_rate_per_hour,
            triage_staleness_horizon_hours: d.triage_staleness_horizon_hours,
            max_tracked_programs: d.max_tracked_programs,
        }
    }
}

impl From<RawCompetitionConfig> for CompetitionConfig {
    fn from(raw: RawCompetitionConfig) -> Self {
        Self {
            base_arrival_rate: raw.base_arrival_rate,
            hawkes_alpha_per_hour: raw.hawkes_alpha_per_hour,
            hawkes_beta_per_hour: raw.hawkes_beta_per_hour,
            chaos_popularity_weight: raw.chaos_popularity_weight,
            public_program_crowd_boost: raw.public_program_crowd_boost,
            private_program_crowd_factor: raw.private_program_crowd_factor,
            weibull_shape_k: raw.weibull_shape_k,
            weibull_scale_hours: raw.weibull_scale_hours,
            urgency_half_saturation: raw.urgency_half_saturation,
            sla_prior_shape: raw.sla_prior_shape,
            prior_triage_hours: raw.prior_triage_hours,
            prior_bounty_hours: raw.prior_bounty_hours,
            payout_discount_rate_per_hour: raw.payout_discount_rate_per_hour,
            triage_staleness_horizon_hours: raw.triage_staleness_horizon_hours,
            max_tracked_programs: raw.max_tracked_programs,
        }
        .sanitized()
    }
}

impl Default for CompetitionConfig {
    fn default() -> Self {
        Self {
            base_arrival_rate: 0.35,
            hawkes_alpha_per_hour: 0.04,
            hawkes_beta_per_hour: 0.08,
            chaos_popularity_weight: 0.14,
            public_program_crowd_boost: 0.35,
            private_program_crowd_factor: 0.45,
            weibull_shape_k: 0.85,
            weibull_scale_hours: 48.0,
            urgency_half_saturation: 0.15,
            sla_prior_shape: 6.0,
            prior_triage_hours: 72.0,
            prior_bounty_hours: 336.0,
            payout_discount_rate_per_hour: 0.0005,
            triage_staleness_horizon_hours: 720.0,
            max_tracked_programs: DEFAULT_MAX_TRACKED_PROGRAMS,
        }
    }
}

impl CompetitionConfig {
    /// Returns a sanitized copy enforcing strict Hawkes sub-criticality (`alpha / beta <= 0.95`)
    /// and finite positive bounds across every parameter.
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let beta = sanitize_pos(self.hawkes_beta_per_hour, 0.08).clamp(1e-3, 100.0);
        let max_alpha = MAX_HAWKES_BRANCHING_RATIO * beta;
        let alpha = sanitize_nonneg(self.hawkes_alpha_per_hour, 0.04).min(max_alpha);
        Self {
            base_arrival_rate: sanitize_pos(self.base_arrival_rate, 0.35).clamp(1e-4, 50.0),
            hawkes_alpha_per_hour: alpha,
            hawkes_beta_per_hour: beta,
            chaos_popularity_weight: sanitize_nonneg(self.chaos_popularity_weight, 0.14).min(2.0),
            public_program_crowd_boost: sanitize_nonneg(self.public_program_crowd_boost, 0.35)
                .min(3.0),
            private_program_crowd_factor: sanitize_range(
                self.private_program_crowd_factor,
                0.10,
                1.0,
                0.45,
            ),
            weibull_shape_k: sanitize_pos(self.weibull_shape_k, 0.85).clamp(0.25, 5.0),
            weibull_scale_hours: sanitize_pos(self.weibull_scale_hours, 48.0).clamp(0.25, 8_760.0),
            urgency_half_saturation: sanitize_pos(self.urgency_half_saturation, 0.15)
                .clamp(1e-3, 10.0),
            sla_prior_shape: sanitize_pos(self.sla_prior_shape, 6.0).clamp(1.5, 100.0),
            prior_triage_hours: sanitize_pos(self.prior_triage_hours, 72.0).clamp(1.0, 4_380.0),
            prior_bounty_hours: sanitize_pos(self.prior_bounty_hours, 336.0).clamp(1.0, 8_760.0),
            payout_discount_rate_per_hour: sanitize_nonneg(
                self.payout_discount_rate_per_hour,
                0.0005,
            )
            .min(0.05),
            triage_staleness_horizon_hours: sanitize_pos(
                self.triage_staleness_horizon_hours,
                720.0,
            )
            .clamp(24.0, 8_760.0),
            max_tracked_programs: self.max_tracked_programs.clamp(16, 65_536),
        }
    }

    /// Returns the effective Hawkes branching ratio `eta = alpha / beta <= 0.95`.
    #[must_use]
    pub fn effective_branching_ratio(&self) -> f64 {
        let cfg = self.sanitized();
        (cfg.hawkes_alpha_per_hour / cfg.hawkes_beta_per_hour)
            .clamp(0.0, MAX_HAWKES_BRANCHING_RATIO)
    }

    /// Returns `true` if the sanitized Hawkes process is strictly sub-critical (`eta < 1.0`).
    #[must_use]
    pub fn is_subcritical(&self) -> bool {
        self.effective_branching_ratio() < 1.0
    }
}

/// Kind of crowd-exciting external event feeding the Hawkes point process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrowdEventKind {
    /// New public/private bug-bounty program launched.
    ProgramLaunch,
    /// ProjectDiscovery Chaos subdomain delta or public dataset broadcast.
    ChaosBroadcast,
    /// Scope asset or wildcard expansion announced.
    ScopeExpansion,
    /// Publicly disclosed report or high-profile advisory on this program.
    PublicDisclosure,
    /// Bounty table upgrade attracting fresh researcher attention.
    BountyUpgrade,
}

impl CrowdEventKind {
    /// Canonical relative Hawkes excitation weight `w_e > 0` for this crowd event.
    #[must_use]
    pub const fn default_weight(self) -> f64 {
        match self {
            Self::ProgramLaunch => 2.5,
            Self::ChaosBroadcast => 1.8,
            Self::ScopeExpansion => 1.5,
            Self::PublicDisclosure => 1.2,
            Self::BountyUpgrade => 1.4,
        }
    }
}

/// `O(1)` recursive per-program Hawkes excitation state (`R(t_k)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HawkesProgramState {
    /// Canonical program identifier.
    pub program_id: String,
    /// UNIX timestamp (seconds) of the most recent recorded crowd event.
    pub last_event_unix: Option<i64>,
    /// Post-event recursive exponential kernel sum `S(t_k) = sum_i w_i * exp(-beta * (t_k - t_i))`.
    pub recursive_excitation: f64,
    /// Total crowd events observed for this program.
    pub event_count: u64,
}

impl HawkesProgramState {
    /// Creates an empty quiet [`HawkesProgramState`] with zero residual excitation.
    #[must_use]
    pub fn new(program_id: impl Into<String>) -> Self {
        Self {
            program_id: program_id.into(),
            last_event_unix: None,
            recursive_excitation: 0.0,
            event_count: 0,
        }
    }

    /// Evaluates decayed recursive kernel sum `S(now_unix)` at `now_unix` in `O(1)`.
    #[must_use]
    pub fn decayed_sum_at(&self, now_unix: i64, beta_per_hour: f64) -> f64 {
        let beta = sanitize_pos(beta_per_hour, 0.08).clamp(1e-3, 100.0);
        let base = sanitize_nonneg(self.recursive_excitation, 0.0).min(MAX_HAWKES_EXCITATION);
        let Some(last) = self.last_event_unix else {
            return 0.0;
        };
        let dt_hours = (now_unix.saturating_sub(last).max(0) as f64) / 3600.0;
        let arg = -beta * dt_hours;
        if arg < -700.0 {
            0.0
        } else {
            (base * arg.exp()).clamp(0.0, MAX_HAWKES_EXCITATION)
        }
    }

    /// Records a crowd event at `event_unix` with weight `weight > 0` in `O(1)`.
    ///
    /// Out-of-order historical events (`event_unix < last_event_unix`) are folded accurately
    /// using exponential kernel commutativity without moving `last_event_unix` backwards.
    pub fn record_event(&mut self, event_unix: i64, weight: f64, beta_per_hour: f64) {
        let beta = sanitize_pos(beta_per_hour, 0.08).clamp(1e-3, 100.0);
        let w = sanitize_pos(weight, 1.0).clamp(0.05, 10.0);
        let prev = sanitize_nonneg(self.recursive_excitation, 0.0).min(MAX_HAWKES_EXCITATION);

        match self.last_event_unix {
            None => {
                self.last_event_unix = Some(event_unix);
                self.recursive_excitation = w.min(MAX_HAWKES_EXCITATION);
            }
            Some(last) if event_unix >= last => {
                let dt_hours = (event_unix.saturating_sub(last) as f64) / 3600.0;
                let decay = if -beta * dt_hours < -700.0 {
                    0.0
                } else {
                    (-beta * dt_hours).exp()
                };
                self.last_event_unix = Some(event_unix);
                // Equivalent to pre-event recurrence R_pre(t_k) = exp(-beta*dt) * (w + R_pre(t_{k-1}))
                self.recursive_excitation = (prev * decay + w).clamp(0.0, MAX_HAWKES_EXCITATION);
            }
            Some(last) => {
                let lag_hours = (last.saturating_sub(event_unix) as f64) / 3600.0;
                let decay = if -beta * lag_hours < -700.0 {
                    0.0
                } else {
                    (-beta * lag_hours).exp()
                };
                self.recursive_excitation = (prev + w * decay).clamp(0.0, MAX_HAWKES_EXCITATION);
            }
        }
        self.event_count = self.event_count.saturating_add(1);
    }
}

/// Responsiveness & abandonment classification emitted by [`ProgramResponsivenessModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZombieProgramVerdict {
    /// Program triages and pays within healthy empirical bounds (`L_sla >= 0.45`).
    ActiveResponsive,
    /// Program shows degraded SLA latency or rising unresolved queue (`0.18 <= L_sla < 0.45`).
    SlowSlaDegraded,
    /// Program appears abandoned or severely unresponsive (`L_sla < 0.18` or stale queue).
    ZombieUnresponsive,
}

impl ZombieProgramVerdict {
    /// Canonical lowercase snake_case label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ActiveResponsive => "active_responsive",
            Self::SlowSlaDegraded => "slow_sla_degraded",
            Self::ZombieUnresponsive => "zombie_unresponsive",
        }
    }
}

/// Empirical-Bayes program SLA & payout-liquidity evaluation output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramLiquidityAssessment {
    /// Canonical program identifier.
    pub program_id: String,
    /// Conjugate Gamma-Exponential posterior expected time-to-triage (hours).
    pub expected_triage_hours: f64,
    /// Conjugate Gamma-Exponential posterior expected time-to-payout (hours).
    pub expected_payout_hours: f64,
    /// Empirical-Bayes probability the program is actively responsive in `(0, 1]`.
    pub p_responsive: f64,
    /// Discounted NPV payout liquidity factor `L_sla(p) = exp(-r * E[T_pay]) * p_responsive in (0, 1]`.
    pub sla_liquidity_factor: f64,
    /// Zombie / SLA health verdict.
    pub verdict: ZombieProgramVerdict,
    /// Recommended scheduling throttle factor in `[0.10, 1.0]` (`1.0` for active programs).
    pub recommended_throttle_factor: f64,
    /// Concise audit rationale suitable for Control Plane / TUI / MCP output.
    pub rationale: String,
}

/// Input parameters for evaluating a single `(program, asset, delta)` duplicate race.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompetitionRaceInput {
    /// Elapsed hours `delta_age >= 0` since the asset or delta first became observable.
    pub delta_age_hours: f64,
    /// Estimated investigation/corroboration lead time `tau_lead >= 0` in hours.
    pub investigation_lead_hours: f64,
    /// Number of known Chaos subdomains on this program (popularity amplifier).
    pub chaos_subdomain_count: u64,
    /// Rarity exploration multiplier from [`crate::rarity::RarityExplorationEngine`] in `[1.0, 4.0]`.
    pub rarity_multiplier: f64,
    /// Optional oldest unresolved open report age in hours (right-censored SLA survival signal).
    pub stale_queue_age_hours: Option<f64>,
    /// Evaluation timestamp (UNIX seconds) for decaying recorded Hawkes events.
    pub now_unix: i64,
}

impl Default for CompetitionRaceInput {
    fn default() -> Self {
        Self {
            delta_age_hours: 1.0,
            investigation_lead_hours: 2.0,
            chaos_subdomain_count: 0,
            rarity_multiplier: MIN_RARITY_MULTIPLIER,
            stale_queue_age_hours: None,
            now_unix: 0,
        }
    }
}

/// Complete First-Mover Duplicate-Race & Program SLA-Liquidity assessment (ControlPlane/MCP DTO).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompetitionAssessment {
    /// Canonical program identifier.
    pub program_id: String,
    /// Effective baseline crowd arrival rate `mu_eff = mu_p * g_pop * g_rarity > 0`.
    pub baseline_crowd_intensity: f64,
    /// Decayed Hawkes self-exciting burst intensity `alpha * S(now) >= 0`.
    pub hawkes_burst_intensity: f64,
    /// Total instantaneous crowd intensity `lambda_crowd(now) = mu_eff + alpha * S(now)`.
    pub total_crowd_intensity: f64,
    /// Effective Hawkes branching ratio `alpha / beta <= 0.95`.
    pub hawkes_branching_ratio: f64,
    /// Cumulative elapsed + lead-time race hazard `H_total(0, delta_age + lead_time) >= 0`.
    pub cumulative_race_hazard: f64,
    /// Incremental hazard over our remaining investigation window `[delta_age, delta_age + lead_time]`.
    pub window_race_hazard: f64,
    /// First-mover survival probability `P(first_mover | delta_age, lead_time) = exp(-H_total) in (0, 1]`.
    pub first_mover_survival: f64,
    /// Conditional survival over the remaining investigation window `exp(-H_window) in (0, 1]`.
    pub conditional_window_survival: f64,
    /// Exact remaining hours from `delta_age` until conditional survival drops by 50% (`ln 2` hazard).
    pub first_mover_half_life_hours: f64,
    /// Bounded urgency multiplier in `[1.0, 3.5]` peaking when fresh assets face active crowd pressure.
    pub race_urgency_multiplier: f64,
    /// Empirical-Bayes program SLA-liquidity & zombie evaluation.
    pub liquidity: ProgramLiquidityAssessment,
    /// Combined competition EV factor `first_mover_survival * sla_liquidity_factor * race_urgency_multiplier`.
    pub combined_competition_multiplier: f64,
}

/// Serializable snapshot of [`CompetitionEngine`] state for persistence or CRDT/control-plane export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompetitionSnapshot {
    /// Active sanitized engine configuration.
    pub config: CompetitionConfig,
    /// Tracked per-program Hawkes excitation states.
    pub program_states: Vec<HawkesProgramState>,
}

/// Evaluates the exact coupled Weibull-Hawkes hazard integral over `[a_hours, b_hours]`
/// (`0 <= a_hours <= b_hours`) using singularity-free 8-point Gauss-Legendre quadrature:
///
/// $$H(a, b) = \int_{a}^{b} \left(\mu_{\text{eff}} + E_0 e^{-\beta u}\right) \frac{k_w}{\theta_w}\left(\frac{u}{\theta_w}\right)^{k_w - 1} du$$
///
/// - When `E_0 == 0` (pure Weibull), exact to `< 1e-14` for all `k_w in [0.25, 5.0]`.
/// - When `E_0 > 0`, splits rapid exponential decay intervals (`beta * (b - a) > 6.0`) into
///   at most 2 smooth 8-point panels, achieving `< 1e-10` accuracy in `< 300 ns`.
#[must_use]
pub fn integrate_weibull_hawkes_hazard(
    a_hours: f64,
    b_hours: f64,
    mu_eff: f64,
    hawkes_e0: f64,
    beta_per_hour: f64,
    weibull_k: f64,
    weibull_theta_hours: f64,
) -> f64 {
    let a = sanitize_nonneg(a_hours, 0.0).min(100_000.0);
    let b = sanitize_nonneg(b_hours, a).min(100_000.0);
    if b <= a {
        return 0.0;
    }

    let mu = sanitize_nonneg(mu_eff, 0.0).min(10_000.0);
    let e0 = sanitize_nonneg(hawkes_e0, 0.0).min(100_000.0);
    let beta = sanitize_pos(beta_per_hour, 0.08).clamp(1e-3, 100.0);
    let k = sanitize_pos(weibull_k, 0.85).clamp(0.25, 5.0);
    let theta = sanitize_pos(weibull_theta_hours, 48.0).clamp(0.25, 8_760.0);

    // Closed-form constant baseline integral evaluated via 8-pt GL on y = (u / theta)^k
    // (< 1e-14 exactness for constant mu across all k in [0.25, 5.0]), plus unified
    // singularity-free adaptive GL8 in the y = (u / theta)^k coordinate for the Hawkes burst term.
    let base = gl8_weibull_baseline_y(a, b, mu, k, theta);
    let burst = if e0 <= 1e-15 {
        0.0
    } else {
        integrate_hawkes_burst_gl8(a, b, 0.0, e0, beta, k, theta)
    };
    sanitize_nonneg(base + burst, 0.0).min(1e12)
}

/// Exact closed-form integral of the constant baseline `mu * h_W(u)` over `[a, b]`
/// in the cumulative-hazard coordinate `y = (u / theta)^k`: `mu * (y_b - y_a)`.
///
/// Uses `ya * expm1(k * ln_1p((b - a) / a))` when `(b - a) < 1e-3 * a` to eliminate
/// catastrophic cancellation on narrow windows while achieving `< 1e-15` accuracy in `O(1)`.
#[inline]
fn gl8_weibull_baseline_y(a: f64, b: f64, mu: f64, k: f64, theta: f64) -> f64 {
    if b <= a || mu <= 0.0 {
        return 0.0;
    }
    let dy = weibull_delta_y(a, b, k, theta);
    sanitize_nonneg(mu * dy, 0.0)
}

/// Cancellation-free `y(b) - y(a) = (b / theta)^k - (a / theta)^k` for `0 <= a <= b`.
#[inline]
fn weibull_delta_y(a: f64, b: f64, k: f64, theta: f64) -> f64 {
    if b <= a {
        return 0.0;
    }
    let span = b - a;
    if a > 0.0 && span < 1e-3 * a {
        let ya = (a / theta).powf(k);
        let dy = ya * (k * (span / a).ln_1p()).exp_m1();
        return sanitize_nonneg(dy, 0.0);
    }
    let ya = (a / theta).powf(k);
    let yb = (b / theta).powf(k);
    sanitize_nonneg(yb - ya, 0.0)
}

/// Converts a positive Weibull cumulative-hazard offset `dy = y - y_a` back into
/// `tau = u - a >= 0` without catastrophic cancellation when `dy << y_a`.
#[inline]
fn dy_to_tau(a: f64, ya: f64, dy: f64, inv_k: f64, theta: f64) -> f64 {
    if !dy.is_finite() || dy <= 0.0 {
        return 0.0;
    }
    if a > 0.0 && ya > 0.0 && dy < 1e-3 * ya {
        return sanitize_nonneg(a * (inv_k * (dy / ya).ln_1p()).exp_m1(), 0.0);
    }
    sanitize_nonneg(theta * (ya + dy).powf(inv_k) - a, 0.0)
}

/// Exact Kummer all-positive lower-incomplete-gamma power series for
/// `Phi(u) = int_0^u exp(-beta * t) * (k / theta) * (t / theta)^(k - 1) dt`
/// valid with `< 1e-15` relative accuracy for `beta * u <= 1.5` (zero subtraction cancellation).
#[inline]
fn kummer_lower_incomplete_gamma_unit(u: f64, beta: f64, k: f64, theta: f64) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }
    let x = beta * u;
    let y = (u / theta).powf(k);
    if !y.is_finite() || y <= 0.0 {
        return 0.0;
    }
    let mut term = 1.0_f64;
    let mut acc = 1.0_f64;
    for n in 1_u32..32 {
        term *= x / (k + f64::from(n));
        acc += term;
        if term <= 1e-16 * acc {
            break;
        }
    }
    sanitize_nonneg(y * (-x).exp() * acc, 0.0)
}

/// Single 8-point Gauss-Legendre panel over `u in [a + tau0, a + tau1]` for the unit
/// Hawkes burst integrand `exp(-beta * (a - a_ref + tau)) * (k / theta) * (u / theta)^(k - 1)`.
#[inline]
fn gl8_burst_panel_tau(
    a: f64,
    tau0: f64,
    tau1: f64,
    base_lag: f64,
    beta: f64,
    k: f64,
    theta: f64,
) -> f64 {
    let half = 0.5 * (tau1 - tau0);
    if !half.is_finite() || half <= 0.0 {
        return 0.0;
    }
    let mid = 0.5 * (tau0 + tau1);
    let inv_theta = 1.0 / theta;
    let km1 = k - 1.0;
    let mut acc = 0.0_f64;
    for i in 0..8 {
        let tau = mid + half * GL8_NODES[i];
        let arg = -beta * (base_lag + tau).max(0.0);
        if arg >= -700.0 {
            let u = a + tau;
            acc += GL8_WEIGHTS[i] * arg.exp() * (u * inv_theta).powf(km1);
        }
    }
    sanitize_nonneg(half * (k * inv_theta) * acc, 0.0)
}

/// Fast singularity-free, overflow-free, cancellation-free unit Hawkes burst integrator:
///
/// $$J = \int_{a + \tau_0}^{a + \tau_1} \exp\!\left(-\beta(u - a_{\text{ref}})\right)
///       \frac{k}{\theta}\left(\frac{u}{\theta}\right)^{k-1} du$$
///
/// Combines:
/// - Exact closed form for `k == 1.0`,
/// - Exact Kummer all-positive lower-incomplete-gamma power series for `beta * u <= 1.5`
///   (eliminating the `u^{k-1}` branch-point DFS completely),
/// - Geometric 8-point Gauss-Legendre panels away from `u = 0`, with a bounded 1-2 level
///   adaptive split guard for steep exponents (`k < 0.5 || k > 2.5`) or far tails (`u > 16 / beta`).
///
/// Achieves `< 1e-11` relative accuracy across all `k in [0.25, 5.0]` in `~300 ns` (`O(1)` panels,
/// zero heap allocation, zero recursion).
fn integrate_hawkes_burst_unit_tau(
    a: f64,
    tau0: f64,
    tau1: f64,
    a_ref: f64,
    beta: f64,
    k: f64,
    theta: f64,
) -> f64 {
    if tau1 <= tau0 {
        return 0.0;
    }
    let inv_beta = 1.0 / beta;
    // Relative to u0 = a + tau0, `(u / u0)^4 * exp(-beta * (u - u0)) < 1e-16` past 55 e-foldings.
    let tau1_eff = tau1.min(tau0 + 55.0 * inv_beta);
    if tau1_eff <= tau0 {
        return 0.0;
    }

    let base_lag = (a - a_ref).max(0.0);

    // Exact closed form when k == 1.0 (exponential Weibull).
    if (k - 1.0).abs() <= 1e-15 {
        let arg0 = -beta * (base_lag + tau0).max(0.0);
        let arg1 = -beta * (base_lag + tau1_eff).max(0.0);
        let e0 = if arg0 >= -700.0 { arg0.exp() } else { 0.0 };
        let e1 = if arg1 >= -700.0 { arg1.exp() } else { 0.0 };
        return sanitize_nonneg((e0 - e1) / (beta * theta), 0.0);
    }

    let steep_k = !(0.5..=2.5).contains(&k);

    // Ultra-fast single-panel path for narrow intervals bounded away from the u = 0 branch point
    // (the dominant path inside incremental Newton-Raphson iterations).
    let u0 = a + tau0;
    let u1 = a + tau1_eff;
    let span_efold = beta * (tau1_eff - tau0);
    if u0 > 0.0 && u1 <= 2.0 * u0 && span_efold <= 3.0 {
        if steep_k && (span_efold > 1.0 || u1 > 1.5 * u0) {
            let tm = 0.5 * (tau0 + tau1_eff);
            return gl8_burst_panel_tau(a, tau0, tm, base_lag, beta, k, theta)
                + gl8_burst_panel_tau(a, tm, tau1_eff, base_lag, beta, k, theta);
        }
        return gl8_burst_panel_tau(a, tau0, tau1_eff, base_lag, beta, k, theta);
    }

    let mut total = 0.0_f64;
    let mut cur_tau = tau0;
    let u_ser = 1.5 * inv_beta;

    // Region 1: near u = 0 branch point (`u <= 1.5 / beta`), handled by exact Kummer power series
    // (or direct GL8 when strictly separated from 0 with narrow ratio `u_hi <= 2 * u_cur`).
    if a + cur_tau < u_ser {
        let tau_hi = tau1_eff.min(u_ser - a);
        let u_cur = a + cur_tau;
        let u_hi = a + tau_hi;
        if u_cur > 0.0 && u_hi <= 2.0 * u_cur {
            if steep_k {
                let tm = 0.5 * (cur_tau + tau_hi);
                total += gl8_burst_panel_tau(a, cur_tau, tm, base_lag, beta, k, theta)
                    + gl8_burst_panel_tau(a, tm, tau_hi, base_lag, beta, k, theta);
            } else {
                total += gl8_burst_panel_tau(a, cur_tau, tau_hi, base_lag, beta, k, theta);
            }
        } else {
            // beta * a_ref <= beta * u_cur < 1.5 => exp(beta * a_ref) <= e^1.5 (~4.48), overflow-free!
            let scale = (beta * a_ref).exp();
            let diff = (kummer_lower_incomplete_gamma_unit(u_hi, beta, k, theta)
                - kummer_lower_incomplete_gamma_unit(u_cur, beta, k, theta))
            .max(0.0);
            total += scale * diff;
        }
        cur_tau = tau_hi;
    }

    if cur_tau >= tau1_eff {
        return sanitize_nonneg(total, 0.0);
    }

    // Region 2: smooth geometric GL8 panels on `[a + cur_tau, a + tau1_eff]` (`u >= 1.5 / beta`).
    let max_dtau = 3.0 * inv_beta;
    let ratio_step = if steep_k { 1.0 } else { 1.5 }; // u_next <= (1 + ratio_step) * u_cur
    let u_far = 16.0 * inv_beta;

    while cur_tau < tau1_eff {
        let u_cur = a + cur_tau;
        let next_tau = tau1_eff
            .min(cur_tau + max_dtau)
            .min(cur_tau + u_cur * ratio_step);
        if next_tau <= cur_tau {
            break;
        }
        if steep_k || (a + next_tau) > u_far {
            let coarse = gl8_burst_panel_tau(a, cur_tau, next_tau, base_lag, beta, k, theta);
            let tm = 0.5 * (cur_tau + next_tau);
            let fine = gl8_burst_panel_tau(a, cur_tau, tm, base_lag, beta, k, theta)
                + gl8_burst_panel_tau(a, tm, next_tau, base_lag, beta, k, theta);
            let tol = 1e-12 * fine.abs().max(1e-15);
            if (fine - coarse).abs() <= tol {
                total += fine;
            } else {
                let q1 = 0.5 * (cur_tau + tm);
                let q3 = 0.5 * (tm + next_tau);
                total += gl8_burst_panel_tau(a, cur_tau, q1, base_lag, beta, k, theta)
                    + gl8_burst_panel_tau(a, q1, tm, base_lag, beta, k, theta)
                    + gl8_burst_panel_tau(a, tm, q3, base_lag, beta, k, theta)
                    + gl8_burst_panel_tau(a, q3, next_tau, base_lag, beta, k, theta);
            }
        } else {
            total += gl8_burst_panel_tau(a, cur_tau, next_tau, base_lag, beta, k, theta);
        }
        cur_tau = next_tau;
    }

    sanitize_nonneg(total, 0.0)
}

/// Unified, overflow-free, singularity-free fast integrator for the Hawkes burst hazard over
/// `[a, b]` with exponential reference anchored at `a_ref <= a`:
///
/// $$I_{\text{burst}} = E_{\text{ref}} \int_{a}^{b} \exp\!\left(-\beta(u - a_{\text{ref}})\right)
///                      \frac{k}{\theta}\left(\frac{u}{\theta}\right)^{k-1} du$$
///
/// Achieves `< 1e-11` relative accuracy across all `k in [0.25, 5.0]`, all `a >= a_ref >= 0`,
/// zero heap allocation, zero recursion, and strictly bounded `O(1)` panel count.
fn integrate_hawkes_burst_gl8(
    a: f64,
    b: f64,
    a_ref: f64,
    e_ref: f64,
    beta: f64,
    k: f64,
    theta: f64,
) -> f64 {
    if b <= a || e_ref <= 0.0 {
        return 0.0;
    }
    let unit = integrate_hawkes_burst_unit_tau(a, 0.0, b - a, a_ref, beta, k, theta);
    sanitize_nonneg(e_ref * unit, 0.0)
}

/// Empirical-Bayes Gamma-Exponential program triage/payout SLA & zombie detector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "RawProgramResponsivenessModel")]
pub struct ProgramResponsivenessModel {
    config: CompetitionConfig,
}

#[derive(Debug, Clone, Deserialize)]
struct RawProgramResponsivenessModel {
    #[serde(default)]
    config: CompetitionConfig,
}

impl From<RawProgramResponsivenessModel> for ProgramResponsivenessModel {
    fn from(raw: RawProgramResponsivenessModel) -> Self {
        Self::new(raw.config)
    }
}

impl Default for ProgramResponsivenessModel {
    fn default() -> Self {
        Self::new(CompetitionConfig::default())
    }
}

impl ProgramResponsivenessModel {
    /// Constructs a [`ProgramResponsivenessModel`] with sanitized configuration.
    #[must_use]
    pub fn new(config: CompetitionConfig) -> Self {
        Self {
            config: config.sanitized(),
        }
    }

    /// Evaluates Empirical-Bayes SLA liquidity `L_sla(p) = exp(-r * E[T_pay]) * p_responsive(p)`
    /// and classifies unresponsive programs ([`ZombieProgramVerdict`]).
    ///
    /// Incorporates optional `stale_queue_age_hours` as an exact right-censored survival
    /// observation (`+W` waiting time, `+0` events) in the Gamma-Exponential triage posterior.
    #[must_use]
    pub fn evaluate(
        &self,
        program: &ProgramMetrics,
        stale_queue_age_hours: Option<f64>,
    ) -> ProgramLiquidityAssessment {
        let alpha0 = self.config.sla_prior_shape;
        let prior_triage = self.config.prior_triage_hours;
        let prior_bounty = self.config.prior_bounty_hours;
        let beta_triage_0 = (alpha0 - 1.0) * prior_triage;
        let beta_bounty_0 = (alpha0 - 1.0) * prior_bounty;

        let n_resolved = f64::from(program.resolved_count).min(500.0);
        let n_total_hist = (f64::from(program.resolved_count)
            + f64::from(program.na_informative_count))
        .min(500.0);

        // Observed median triage/bounty hours; convert median to exponential mean via 1 / ln(2)
        // when provided, bounded safely to [0.5h, 8760h].
        let inv_ln2 = 1.0 / std::f64::consts::LN_2;
        let (n_triage_obs, obs_triage_sum) = match program.median_triage_hours {
            Some(m) if m.is_finite() && m >= 0.0 => {
                let n = n_total_hist.max(1.0);
                let mean_est = (m * inv_ln2).clamp(0.5, MAX_HALF_LIFE_HOURS);
                (n, n * mean_est)
            }
            _ => (0.0, 0.0),
        };

        let (n_bounty_obs, obs_bounty_sum) = match program.median_bounty_hours {
            Some(m) if m.is_finite() && m >= 0.0 => {
                let n = n_resolved.max(1.0);
                let mean_est = (m * inv_ln2).clamp(1.0, MAX_HALF_LIFE_HOURS);
                (n, n * mean_est)
            }
            _ => (0.0, 0.0),
        };

        // Right-censored open waiting queue adds waiting time to scale without incrementing events.
        let censored_wait = stale_queue_age_hours
            .map(|w| sanitize_nonneg(w, 0.0).min(MAX_HALF_LIFE_HOURS))
            .unwrap_or(0.0);
        // Amplify censored silence weight when a program has zero recent resolved reports.
        let censored_multiplier = if program.resolved_count == 0 {
            alpha0
        } else {
            (alpha0 * 0.5).max(1.0)
        };

        let expected_triage_hours = sanitize_range(
            (beta_triage_0 + obs_triage_sum + censored_multiplier * censored_wait)
                / (alpha0 + n_triage_obs - 1.0),
            0.5,
            MAX_HALF_LIFE_HOURS,
            prior_triage.clamp(0.5, MAX_HALF_LIFE_HOURS),
        );

        let expected_payout_hours = sanitize_range(
            (beta_bounty_0 + obs_bounty_sum + censored_multiplier * censored_wait)
                / (alpha0 + n_bounty_obs - 1.0),
            1.0,
            MAX_HALF_LIFE_HOURS,
            prior_bounty.clamp(1.0, MAX_HALF_LIFE_HOURS),
        );

        // Empirical-Bayes acceptance probability * exponential responsiveness decay.
        let valid = f64::from(program.resolved_count);
        let na_inf = f64::from(program.na_informative_count);
        let p_accept = (valid + 4.0) / (valid + na_inf + 6.0);
        let p_timely = (-expected_triage_hours / self.config.triage_staleness_horizon_hours).exp();
        let p_responsive = sanitize_range(p_accept * p_timely, 1e-4, 1.0, 0.5);

        // Discounted NPV liquidity factor L_sla(p) = exp(-r * E[T_pay]) * p_responsive.
        let npv_discount =
            (-self.config.payout_discount_rate_per_hour * expected_payout_hours).exp();
        let sla_liquidity_factor = sanitize_range(npv_discount * p_responsive, 1e-4, 1.0, 0.5);

        let (verdict, recommended_throttle_factor, rationale) = if sla_liquidity_factor < 0.18
            || expected_triage_hours > 1_080.0
            || censored_wait > 1_440.0
        {
            (
                ZombieProgramVerdict::ZombieUnresponsive,
                0.15,
                format!(
                    "zombie SLA risk: E[triage]={expected_triage_hours:.0}h, E[pay]={expected_payout_hours:.0}h, L_sla={sla_liquidity_factor:.3}"
                ),
            )
        } else if sla_liquidity_factor < 0.45
            || expected_triage_hours > 336.0
            || censored_wait > 504.0
        {
            (
                ZombieProgramVerdict::SlowSlaDegraded,
                0.55,
                format!(
                    "degraded SLA liquidity: E[triage]={expected_triage_hours:.0}h, E[pay]={expected_payout_hours:.0}h, L_sla={sla_liquidity_factor:.3}"
                ),
            )
        } else {
            (
                ZombieProgramVerdict::ActiveResponsive,
                1.0,
                format!(
                    "healthy SLA liquidity: E[triage]={expected_triage_hours:.0}h, E[pay]={expected_payout_hours:.0}h, L_sla={sla_liquidity_factor:.3}"
                ),
            )
        };

        ProgramLiquidityAssessment {
            program_id: program.program_id.clone(),
            expected_triage_hours,
            expected_payout_hours,
            p_responsive,
            sla_liquidity_factor,
            verdict,
            recommended_throttle_factor,
            rationale,
        }
    }
}

/// First-Mover Duplicate-Race & Program SLA-Liquidity Engine (`~5 us/asset`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "RawCompetitionEngine")]
pub struct CompetitionEngine {
    config: CompetitionConfig,
    program_states: BTreeMap<String, HawkesProgramState>,
    responsiveness: ProgramResponsivenessModel,
}

#[derive(Debug, Clone, Deserialize)]
struct RawCompetitionEngine {
    #[serde(default)]
    config: CompetitionConfig,
    #[serde(default)]
    program_states: BTreeMap<String, HawkesProgramState>,
    #[serde(default)]
    responsiveness: Option<ProgramResponsivenessModel>,
}

impl From<RawCompetitionEngine> for CompetitionEngine {
    fn from(raw: RawCompetitionEngine) -> Self {
        let cfg = raw.config.sanitized();
        let responsiveness = raw
            .responsiveness
            .map(|r| ProgramResponsivenessModel::new(r.config))
            .unwrap_or_else(|| ProgramResponsivenessModel::new(cfg.clone()));
        let mut program_states = BTreeMap::new();
        for (k, st) in raw.program_states {
            if program_states.len() >= cfg.max_tracked_programs {
                break;
            }
            if !k.trim().is_empty() && !st.program_id.trim().is_empty() {
                program_states.insert(
                    k,
                    HawkesProgramState {
                        program_id: st.program_id,
                        last_event_unix: st.last_event_unix,
                        recursive_excitation: sanitize_nonneg(st.recursive_excitation, 0.0)
                            .min(MAX_HAWKES_EXCITATION),
                        event_count: st.event_count,
                    },
                );
            }
        }
        Self {
            config: cfg,
            program_states,
            responsiveness,
        }
    }
}

impl Default for CompetitionEngine {
    fn default() -> Self {
        Self::new(CompetitionConfig::default())
    }
}

impl CompetitionEngine {
    /// Creates a new [`CompetitionEngine`] enforcing strict Hawkes sub-criticality.
    #[must_use]
    pub fn new(config: CompetitionConfig) -> Self {
        let cfg = config.sanitized();
        let responsiveness = ProgramResponsivenessModel::new(cfg.clone());
        Self {
            config: cfg,
            program_states: BTreeMap::new(),
            responsiveness,
        }
    }

    /// Returns a shared reference to the active sanitized [`CompetitionConfig`].
    #[must_use]
    pub fn config(&self) -> &CompetitionConfig {
        &self.config
    }

    /// Returns the number of tracked per-program Hawkes states.
    #[must_use]
    pub fn tracked_program_count(&self) -> usize {
        self.program_states.len()
    }

    /// Records a crowd-exciting event (`ProgramLaunch`, `ChaosBroadcast`, `ScopeExpansion`,
    /// `PublicDisclosure`, or `BountyUpgrade`) for `program_id` in `O(1)` time.
    pub fn record_crowd_event(&mut self, program_id: &str, kind: CrowdEventKind, event_unix: i64) {
        self.record_weighted_crowd_event(program_id, kind.default_weight(), event_unix);
    }

    /// Records a crowd-exciting event with an explicit positive weight in `O(1)` time.
    pub fn record_weighted_crowd_event(&mut self, program_id: &str, weight: f64, event_unix: i64) {
        if program_id.trim().is_empty() {
            return;
        }
        if !self.program_states.contains_key(program_id)
            && self.program_states.len() >= self.config.max_tracked_programs
        {
            // Evict the stalest program deterministically to respect pod RAM cap.
            if let Some(evict_key) = self
                .program_states
                .iter()
                .min_by_key(|(_, st)| {
                    (
                        st.last_event_unix.unwrap_or(i64::MIN),
                        st.program_id.clone(),
                    )
                })
                .map(|(k, _)| k.clone())
            {
                self.program_states.remove(&evict_key);
            }
        }
        let beta = self.config.hawkes_beta_per_hour;
        self.program_states
            .entry(program_id.to_owned())
            .or_insert_with(|| HawkesProgramState::new(program_id))
            .record_event(event_unix, weight, beta);
    }

    /// Returns the current Hawkes state for `program_id`, if recorded.
    #[must_use]
    pub fn program_state(&self, program_id: &str) -> Option<&HawkesProgramState> {
        self.program_states.get(program_id)
    }

    /// Evaluates the coupled Weibull-Hawkes duplicate-race survival, first-mover half-life,
    /// urgency multiplier, and Empirical-Bayes program SLA liquidity for `(program, input)`.
    #[must_use]
    pub fn evaluate(
        &self,
        program: &ProgramMetrics,
        input: &CompetitionRaceInput,
    ) -> CompetitionAssessment {
        let mu_eff = self.compute_effective_baseline_intensity(
            program,
            input.chaos_subdomain_count,
            input.rarity_multiplier,
        );

        let beta = self.config.hawkes_beta_per_hour;
        let alpha = self.config.hawkes_alpha_per_hour;
        let rarity_damping = (1.0
            / sanitize_range(
                input.rarity_multiplier,
                MIN_RARITY_MULTIPLIER,
                MAX_RARITY_MULTIPLIER,
                1.0,
            ))
        .clamp(0.25, 1.0);

        let decayed_sum = self
            .program_states
            .get(&program.program_id)
            .map(|st| st.decayed_sum_at(input.now_unix, beta))
            .unwrap_or(0.0);
        let hawkes_burst_now =
            sanitize_nonneg(alpha * decayed_sum * rarity_damping, 0.0).min(MAX_HAWKES_EXCITATION);
        let total_crowd_intensity = mu_eff + hawkes_burst_now;

        let delta_age = sanitize_nonneg(input.delta_age_hours, 0.0).min(MAX_HALF_LIFE_HOURS);
        let lead_time = sanitize_nonneg(input.investigation_lead_hours, 0.0).min(720.0);

        // Project Hawkes burst intensity cleanly across [0, delta_age + lead_time]:
        // - For elapsed interval [0, delta_age], reconstruct capped burst level at discovery
        //   without unbounded blowup (`exp(min(beta * delta_age, 8.0))`), bounded by MAX_HAWKES_EXCITATION.
        let hawkes_e0_elapsed = if hawkes_burst_now > 0.0 {
            let growth = (beta * delta_age).min(8.0).exp();
            (hawkes_burst_now * growth).min(MAX_HAWKES_EXCITATION)
        } else {
            0.0
        };
        let elapsed_hazard = integrate_weibull_hawkes_hazard(
            0.0,
            delta_age,
            mu_eff,
            hawkes_e0_elapsed,
            beta,
            self.config.weibull_shape_k,
            self.config.weibull_scale_hours,
        );

        // Future window [delta_age, delta_age + lead_time]: shift Hawkes burst anchored at now (u = delta_age).
        let window_hazard = integrate_window_hazard(
            delta_age,
            lead_time,
            mu_eff,
            hawkes_burst_now,
            beta,
            self.config.weibull_shape_k,
            self.config.weibull_scale_hours,
        );

        let cumulative_race_hazard =
            sanitize_nonneg(elapsed_hazard + window_hazard, 0.0).min(700.0);
        let first_mover_survival = (-cumulative_race_hazard).exp().clamp(1e-300, 1.0);
        let conditional_window_survival = (-window_hazard).exp().clamp(1e-300, 1.0);

        // Exact remaining hours from delta_age until conditional survival falls by 50% (H_window == ln 2).
        let first_mover_half_life_hours = solve_remaining_half_life_hours(
            delta_age,
            mu_eff,
            hawkes_burst_now,
            beta,
            self.config.weibull_shape_k,
            self.config.weibull_scale_hours,
        );

        // Immediate loss-of-survival probability during our investigation window:
        //   decay_pressure = P(unclaimed at delta_age) - P(unclaimed at delta_age + lead_time)
        // High when the asset is still fresh AND active crowd hazard is rapidly eroding first-mover odds.
        let p_unclaimed_now = (-elapsed_hazard).exp().clamp(0.0, 1.0);
        let decay_pressure =
            (p_unclaimed_now * (1.0 - conditional_window_survival)).clamp(0.0, 1.0);
        let urgency_ratio = decay_pressure / (decay_pressure + self.config.urgency_half_saturation);
        let race_urgency_multiplier = sanitize_range(
            MIN_RACE_URGENCY_MULTIPLIER
                + (MAX_RACE_URGENCY_MULTIPLIER - MIN_RACE_URGENCY_MULTIPLIER) * urgency_ratio,
            MIN_RACE_URGENCY_MULTIPLIER,
            MAX_RACE_URGENCY_MULTIPLIER,
            MIN_RACE_URGENCY_MULTIPLIER,
        );

        let liquidity = self
            .responsiveness
            .evaluate(program, input.stale_queue_age_hours);
        let combined_competition_multiplier = sanitize_nonneg(
            first_mover_survival * liquidity.sla_liquidity_factor * race_urgency_multiplier,
            0.0,
        )
        .min(MAX_RACE_URGENCY_MULTIPLIER);

        CompetitionAssessment {
            program_id: program.program_id.clone(),
            baseline_crowd_intensity: mu_eff,
            hawkes_burst_intensity: hawkes_burst_now,
            total_crowd_intensity,
            hawkes_branching_ratio: self.config.effective_branching_ratio(),
            cumulative_race_hazard,
            window_race_hazard: window_hazard,
            first_mover_survival,
            conditional_window_survival,
            first_mover_half_life_hours,
            race_urgency_multiplier,
            liquidity,
            combined_competition_multiplier,
        }
    }

    /// Exports a serializable snapshot of all Hawkes states and configuration.
    #[must_use]
    pub fn snapshot(&self) -> CompetitionSnapshot {
        CompetitionSnapshot {
            config: self.config.clone(),
            program_states: self.program_states.values().cloned().collect(),
        }
    }

    /// Restores a [`CompetitionEngine`] from a serialized [`CompetitionSnapshot`].
    #[must_use]
    pub fn from_snapshot(snap: CompetitionSnapshot) -> Self {
        let mut engine = Self::new(snap.config);
        for st in snap.program_states {
            if engine.program_states.len() >= engine.config.max_tracked_programs {
                break;
            }
            if !st.program_id.trim().is_empty() {
                engine.program_states.insert(
                    st.program_id.clone(),
                    HawkesProgramState {
                        program_id: st.program_id,
                        last_event_unix: st.last_event_unix,
                        recursive_excitation: sanitize_nonneg(st.recursive_excitation, 0.0)
                            .min(MAX_HAWKES_EXCITATION),
                        event_count: st.event_count,
                    },
                );
            }
        }
        engine
    }

    fn compute_effective_baseline_intensity(
        &self,
        program: &ProgramMetrics,
        chaos_subdomains: u64,
        rarity_multiplier: f64,
    ) -> f64 {
        let assets = f64::from(program.in_scope_asset_count.max(1));
        let hunters_per_asset = f64::from(program.active_hunters) / assets;
        let age_days = sanitize_nonneg(program.program_age_days, 30.0).clamp(30.0, 36_500.0);
        let resolved_per_day = f64::from(program.resolved_count) / age_days;

        let privacy_factor = if program.is_private {
            self.config.private_program_crowd_factor
        } else {
            1.0
        };
        let bounty_factor = if program.offers_bounty { 1.0 } else { 0.40 };

        let mu_p = self.config.base_arrival_rate
            * (1.0 + 0.20 * (1.0 + hunters_per_asset).ln() + 0.30 * (1.0 + resolved_per_day).ln())
            * privacy_factor
            * bounty_factor;

        let chaos_term =
            self.config.chaos_popularity_weight * (1.0 + (chaos_subdomains as f64)).ln();
        let pub_term = if program.is_private {
            0.0
        } else {
            self.config.public_program_crowd_boost
        };
        let g_pop = (1.0 + chaos_term + pub_term).clamp(1.0, 5.0);

        let rarity_clamped = sanitize_range(
            rarity_multiplier,
            MIN_RARITY_MULTIPLIER,
            MAX_RARITY_MULTIPLIER,
            1.0,
        );
        let g_rarity = (1.0 / rarity_clamped).clamp(0.25, 1.0);

        sanitize_pos(mu_p * g_pop * g_rarity, 1e-4).clamp(1e-4, 500.0)
    }
}

/// Integrates the future race window `[delta_age, delta_age + lead_time]` where Hawkes burst
/// intensity equals `hawkes_burst_now` at `u = delta_age` and decays as `exp(-beta * (u - delta_age))`.
fn integrate_window_hazard(
    delta_age: f64,
    lead_time: f64,
    mu_eff: f64,
    hawkes_burst_now: f64,
    beta: f64,
    k: f64,
    theta: f64,
) -> f64 {
    if lead_time <= 0.0 {
        return 0.0;
    }
    let b = (delta_age + lead_time).min(100_000.0);
    // Re-anchor: E_now * exp(-beta * (u - delta_age)) is evaluated directly via shifted GL8 so
    // `exp(beta * delta_age)` can NEVER overflow for arbitrarily large `delta_age`.
    let base = integrate_weibull_hawkes_hazard(delta_age, b, mu_eff, 0.0, beta, k, theta);
    if hawkes_burst_now <= 1e-15 {
        return base.min(700.0);
    }
    let burst =
        integrate_shifted_hawkes_window(delta_age, lead_time, hawkes_burst_now, beta, k, theta);
    sanitize_nonneg(base + burst, 0.0).min(700.0)
}

/// Overflow-free, singularity-free fast integral of `hawkes_now * exp(-beta * (u - delta_age)) * h_W(u)`
/// over `u in [delta_age, delta_age + lead_time]`, continuous across `delta_age == 0.0` and `delta_age > 0.0`.
fn integrate_shifted_hawkes_window(
    delta_age: f64,
    lead_time: f64,
    hawkes_now: f64,
    beta: f64,
    k: f64,
    theta: f64,
) -> f64 {
    if lead_time <= 0.0 || hawkes_now <= 0.0 {
        return 0.0;
    }
    let a = sanitize_nonneg(delta_age, 0.0).min(100_000.0);
    let b = (a + sanitize_nonneg(lead_time, 0.0)).min(100_000.0);
    integrate_hawkes_burst_gl8(a, b, a, hawkes_now, beta, k, theta)
}

/// Solves `H_window(delta_age, h_half) = ln(2)` for `h_half in [0.0, MAX_HALF_LIFE_HOURS]`
/// in `O(1)` time (`< 0.1 us` quiet pure Weibull; `~3-4 us` active Hawkes burst at `< 1e-10`
/// relative error):
/// - Exact closed-form pure Weibull when `hawkes_burst_now <= 1e-15`.
/// - Safeguarded incremental Newton-Raphson in the cumulative-hazard offset coordinate
///   `dy = (u / theta)^k - (a / theta)^k` exploiting strict concavity `F'(y) > 0, F''(y) <= 0`
///   and the exact analytical bracket `[ln(2) / (mu_eff + E_now), ln(2) / mu_eff]`.
fn solve_remaining_half_life_hours(
    delta_age: f64,
    mu_eff: f64,
    hawkes_burst_now: f64,
    beta: f64,
    k: f64,
    theta: f64,
) -> f64 {
    let target = std::f64::consts::LN_2;
    let a = sanitize_nonneg(delta_age, 0.0).min(100_000.0);
    let mu = sanitize_nonneg(mu_eff, 0.0).min(10_000.0);
    let e_now = sanitize_nonneg(hawkes_burst_now, 0.0).min(100_000.0);
    let beta_c = sanitize_pos(beta, 0.08).clamp(1e-3, 100.0);
    let k_c = sanitize_pos(k, 0.85).clamp(0.25, 5.0);
    let theta_c = sanitize_pos(theta, 48.0).clamp(0.25, 8_760.0);
    let inv_k = 1.0 / k_c;

    let u_max = (a + MAX_HALF_LIFE_HOURS).min(100_000.0);
    let tau_max = (u_max - a).max(0.0);
    if tau_max <= 0.0 || (mu <= 0.0 && e_now <= 1e-15) {
        return MAX_HALF_LIFE_HOURS;
    }
    let ya = (a / theta_c).powf(k_c);
    let dy_max = weibull_delta_y(a, u_max, k_c, theta_c);

    // 1. Exact closed-form pure Weibull (`E_now <= 1e-15`).
    if e_now <= 1e-15 {
        if mu <= 0.0 {
            return MAX_HALF_LIFE_HOURS;
        }
        let dy = target / mu;
        if !dy.is_finite() || dy >= dy_max {
            return MAX_HALF_LIFE_HOURS;
        }
        return sanitize_range(
            dy_to_tau(a, ya, dy, inv_k, theta_c),
            0.0,
            MAX_HALF_LIFE_HOURS,
            MAX_HALF_LIFE_HOURS,
        );
    }

    // 2. Active Hawkes burst: analytical bracket in `dy = y - y_a` space:
    //    `mu <= F'(y) <= mu + e_now` => `ln2 / (mu + e_now) <= dy* <= ln2 / mu`.
    let dy_lo_init = target / (mu + e_now);
    if !dy_lo_init.is_finite() || dy_lo_init >= dy_max {
        return MAX_HALF_LIFE_HOURS;
    }
    let dy_hi_init = if mu <= 0.0 {
        dy_max
    } else {
        (target / mu).min(dy_max)
    };

    let delta_h = |tau0: f64, tau1: f64, dy0: f64, dy1: f64| -> f64 {
        let base = mu * (dy1 - dy0).max(0.0);
        let burst =
            e_now * integrate_hawkes_burst_unit_tau(a, tau0, tau1, a, beta_c, k_c, theta_c);
        sanitize_nonneg(base + burst, 0.0)
    };

    let deriv_y = |tau: f64| -> f64 {
        let arg = -beta_c * tau.max(0.0);
        let decay = if arg >= -700.0 { arg.exp() } else { 0.0 };
        mu + e_now * decay
    };

    // Initial evaluation at exact lower bracket `dy_lo_init` (concave F => F(dy_lo_init) <= ln 2).
    let mut dy_cur = dy_lo_init;
    let mut tau_cur = dy_to_tau(a, ya, dy_cur, inv_k, theta_c);
    let mut f_cur = delta_h(0.0, tau_cur, 0.0, dy_cur);

    let mut lo = dy_cur;
    let mut tau_lo = tau_cur;
    let mut f_lo = f_cur;
    let mut hi = dy_hi_init;
    if f_cur >= target {
        lo = 0.0;
        tau_lo = 0.0;
        f_lo = 0.0;
        hi = dy_cur;
    }

    let mut checked_ymax = false;
    for _ in 0..24 {
        let err = f_cur - target;
        if err.abs() <= 1e-13 * target {
            break;
        }
        let fp = deriv_y(tau_cur);
        let mut dy_new = if fp > 1e-30 {
            dy_cur - err / fp
        } else {
            0.5 * (lo + hi)
        };

        // If derivative vanished (`fp <= 1e-30`) or Newton reaches the upper horizon cap `dy_max`,
        // verify incrementally whether a root even exists within `MAX_HALF_LIFE_HOURS`.
        if (fp <= 1e-30 || dy_new >= dy_max) && hi == dy_max && !checked_ymax {
            checked_ymax = true;
            let f_max = if dy_cur < dy_max {
                f_cur + delta_h(tau_cur, tau_max, dy_cur, dy_max)
            } else {
                f_cur
            };
            if f_max < target {
                return MAX_HALF_LIFE_HOURS;
            }
            if dy_new >= dy_max {
                dy_new = 0.5 * (lo + dy_max);
            }
        }

        // Bracket safeguard inside `(lo, hi)`, allowing exact convergence to the finite upper
        // bracket `hi = ln2 / mu` when `hi < dy_max` (e.g. steep Weibull with fast-decay burst).
        let allow_upper =
            hi < dy_max && dy_cur < hi && dy_new >= hi && dy_new <= hi * (1.0 + 1e-12);
        if allow_upper {
            dy_new = hi;
        } else if !(dy_new > lo && dy_new < hi) {
            dy_new = 0.5 * (lo + hi);
        }

        let tau_new = dy_to_tau(a, ya, dy_new, inv_k, theta_c);
        let f_new = if dy_new > dy_cur {
            f_cur + delta_h(tau_cur, tau_new, dy_cur, dy_new)
        } else if (dy_new - lo) < (dy_cur - dy_new) {
            f_lo + delta_h(tau_lo, tau_new, lo, dy_new)
        } else {
            (f_cur - delta_h(tau_new, tau_cur, dy_new, dy_cur)).max(0.0)
        };

        dy_cur = dy_new;
        tau_cur = tau_new;
        f_cur = f_new;
        if f_cur < target {
            lo = dy_cur;
            tau_lo = tau_cur;
            f_lo = f_cur;
        } else {
            hi = dy_cur;
        }

        if (hi - lo) <= 1e-13 * dy_cur.max(1e-15) {
            break;
        }
    }

    sanitize_range(tau_cur, 0.0, MAX_HALF_LIFE_HOURS, MAX_HALF_LIFE_HOURS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lodestone_core::{PayoutTable, SafeHarborTier};
    use proptest::prelude::*;

    fn sample_program(
        private: bool,
        triage_h: Option<f64>,
        bounty_h: Option<f64>,
    ) -> ProgramMetrics {
        ProgramMetrics {
            program_id: "hackerone:acme".into(),
            offers_bounty: true,
            is_private: private,
            safe_harbor: SafeHarborTier::Full,
            payout_table: PayoutTable {
                low: Some((500, 1_000)),
                medium: Some((2_000, 5_000)),
                high: Some((7_500, 15_000)),
                critical: Some((20_000, 50_000)),
            },
            historical_severity_counts: [10, 12, 5, 2],
            resolved_count: 40,
            na_informative_count: 8,
            active_hunters: 60,
            program_age_days: 180.0,
            in_scope_asset_count: 20,
            median_triage_hours: triage_h,
            median_bounty_hours: bounty_h,
            max_rps: 10.0,
        }
    }

    #[test]
    fn gl8_matches_closed_form_weibull_under_1e10() {
        for &k in &[0.35, 0.70, 0.85, 1.0, 1.5, 2.5, 4.0] {
            for &theta in &[6.0, 48.0, 240.0] {
                let mu = 0.73;
                let a = 0.0;
                let b = 36.0;
                let numeric = integrate_weibull_hawkes_hazard(a, b, mu, 0.0, 0.08, k, theta);
                let exact = mu * ((b / theta).powf(k) - (a / theta).powf(k));
                assert!(
                    (numeric - exact).abs() < 1e-10,
                    "k={k}, theta={theta}: numeric={numeric}, exact={exact}"
                );
            }
        }
    }

    #[test]
    fn gl8_matches_closed_form_hawkes_exponential_under_1e10() {
        // When k = 1.0 (exponential Weibull), h_W(u) = 1/theta and the integral has exact closed form:
        //   H(a, b) = (mu * (b - a) + (e0 / beta) * (exp(-beta*a) - exp(-beta*b))) / theta
        for &(a, b, beta) in &[
            (0.0, 12.0, 0.08),
            (2.0, 24.0, 0.25),
            (0.0, 200.0, 0.50),
            (5.0, 500.0, 1.20),
        ] {
            let mu = 0.42;
            let e0 = 1.85;
            let theta = 48.0;
            let numeric = integrate_weibull_hawkes_hazard(a, b, mu, e0, beta, 1.0, theta);
            let exact =
                (mu * (b - a) + (e0 / beta) * ((-beta * a).exp() - (-beta * b).exp())) / theta;
            assert!(
                (numeric - exact).abs() < 1e-10,
                "a={a}, b={b}, beta={beta}: numeric={numeric}, exact={exact}"
            );
        }
    }

    #[test]
    fn hawkes_subcritical_clamping_and_o1_decay() {
        let cfg = CompetitionConfig {
            hawkes_alpha_per_hour: 99.0,
            hawkes_beta_per_hour: 0.20,
            ..CompetitionConfig::default()
        };
        assert!(cfg.is_subcritical());
        assert!((cfg.effective_branching_ratio() - MAX_HAWKES_BRANCHING_RATIO).abs() < 1e-12);

        let mut engine = CompetitionEngine::new(cfg);
        let t0 = 1_700_000_000_i64;
        engine.record_crowd_event("hackerone:acme", CrowdEventKind::ProgramLaunch, t0);
        let s_now = engine
            .program_state("hackerone:acme")
            .map(|s| s.decayed_sum_at(t0, 0.20))
            .unwrap_or(0.0);
        let s_later = engine
            .program_state("hackerone:acme")
            .map(|s| s.decayed_sum_at(t0 + 3600 * 10, 0.20))
            .unwrap_or(0.0);
        assert!(s_now > s_later && s_later > 0.0);
        assert!((s_later - s_now * (-2.0_f64).exp()).abs() < 1e-12);

        // Out-of-order historical event merges accurately without moving timestamp backwards.
        engine.record_crowd_event("hackerone:acme", CrowdEventKind::ChaosBroadcast, t0 - 3600);
        let st = engine.program_state("hackerone:acme");
        assert_eq!(st.and_then(|s| s.last_event_unix), Some(t0));
        assert_eq!(st.map(|s| s.event_count), Some(2));
    }

    #[test]
    fn rare_corner_and_private_program_survive_better_than_crowded_public() {
        let mut engine = CompetitionEngine::default();
        let now = 1_700_500_000_i64;
        engine.record_crowd_event("hackerone:acme", CrowdEventKind::ChaosBroadcast, now - 600);

        let public_prog = sample_program(false, Some(24.0), Some(120.0));
        let private_prog = sample_program(true, Some(24.0), Some(120.0));

        let crowded = engine.evaluate(
            &public_prog,
            &CompetitionRaceInput {
                delta_age_hours: 4.0,
                investigation_lead_hours: 3.0,
                chaos_subdomain_count: 20_000,
                rarity_multiplier: 1.0,
                stale_queue_age_hours: None,
                now_unix: now,
            },
        );
        let rare_private = engine.evaluate(
            &private_prog,
            &CompetitionRaceInput {
                delta_age_hours: 4.0,
                investigation_lead_hours: 3.0,
                chaos_subdomain_count: 50,
                rarity_multiplier: 3.5,
                stale_queue_age_hours: None,
                now_unix: now,
            },
        );

        assert!(rare_private.first_mover_survival > crowded.first_mover_survival);
        assert!(rare_private.first_mover_half_life_hours > crowded.first_mover_half_life_hours);
        assert!((0.0..=1.0).contains(&crowded.first_mover_survival));
        assert!((MIN_RACE_URGENCY_MULTIPLIER..=MAX_RACE_URGENCY_MULTIPLIER)
            .contains(&crowded.race_urgency_multiplier));
    }

    #[test]
    fn zombie_program_detector_flags_stalled_programs() {
        let model = ProgramResponsivenessModel::default();

        let healthy = sample_program(true, Some(16.0), Some(96.0));
        let h_eval = model.evaluate(&healthy, Some(12.0));
        assert_eq!(h_eval.verdict, ZombieProgramVerdict::ActiveResponsive);
        assert!(h_eval.sla_liquidity_factor >= 0.45);
        assert!((h_eval.recommended_throttle_factor - 1.0).abs() < 1e-12);

        let mut zombie = sample_program(false, Some(1_500.0), Some(3_000.0));
        zombie.resolved_count = 1;
        zombie.na_informative_count = 25;
        let z_eval = model.evaluate(&zombie, Some(1_800.0));
        assert_eq!(z_eval.verdict, ZombieProgramVerdict::ZombieUnresponsive);
        assert!(z_eval.sla_liquidity_factor < 0.18);
        assert!(z_eval.recommended_throttle_factor < 0.5);
    }

    #[test]
    fn nan_inf_and_extreme_inputs_stay_strictly_finite_and_bounded() {
        let cfg = CompetitionConfig {
            base_arrival_rate: f64::NAN,
            hawkes_alpha_per_hour: f64::INFINITY,
            hawkes_beta_per_hour: -5.0,
            weibull_shape_k: f64::NEG_INFINITY,
            weibull_scale_hours: 0.0,
            ..CompetitionConfig::default()
        };
        assert!(cfg.is_subcritical());

        let mut engine = CompetitionEngine::new(cfg);
        engine.record_weighted_crowd_event("prog:weird", f64::NAN, i64::MAX);
        engine.record_weighted_crowd_event("prog:weird", f64::INFINITY, i64::MIN);

        let mut prog = sample_program(false, Some(f64::NAN), Some(f64::INFINITY));
        prog.program_id = "prog:weird".into();
        prog.program_age_days = f64::NEG_INFINITY;

        let out = engine.evaluate(
            &prog,
            &CompetitionRaceInput {
                delta_age_hours: f64::NAN,
                investigation_lead_hours: f64::INFINITY,
                chaos_subdomain_count: u64::MAX,
                rarity_multiplier: f64::NAN,
                stale_queue_age_hours: Some(f64::INFINITY),
                now_unix: i64::MAX,
            },
        );
        assert!(
            out.first_mover_survival.is_finite()
                && out.first_mover_survival > 0.0
                && out.first_mover_survival <= 1.0
        );
        assert!(
            out.race_urgency_multiplier.is_finite()
                && (MIN_RACE_URGENCY_MULTIPLIER..=MAX_RACE_URGENCY_MULTIPLIER)
                    .contains(&out.race_urgency_multiplier)
        );
        assert!(
            out.first_mover_half_life_hours.is_finite()
                && (0.0..=MAX_HALF_LIFE_HOURS).contains(&out.first_mover_half_life_hours)
        );
        assert!(
            out.liquidity.sla_liquidity_factor.is_finite()
                && out.liquidity.sla_liquidity_factor > 0.0
                && out.liquidity.sla_liquidity_factor <= 1.0
        );
    }

    #[test]
    fn snapshot_roundtrip_eviction_and_strict_cash_vdp_zero_preservation() {
        let cfg = CompetitionConfig {
            max_tracked_programs: 16,
            ..CompetitionConfig::default()
        };
        let mut engine = CompetitionEngine::new(cfg);
        let t0 = 1_700_000_000_i64;
        for i in 0..24_i64 {
            engine.record_crowd_event(
                &format!("prog:{i:02}"),
                CrowdEventKind::ScopeExpansion,
                t0 + i * 60,
            );
        }
        assert_eq!(engine.tracked_program_count(), 16);

        let snap = engine.snapshot();
        let json = serde_json::to_string(&snap).expect("snapshot json");
        let parsed: CompetitionSnapshot = serde_json::from_str(&json).expect("decode snapshot");
        let restored = CompetitionEngine::from_snapshot(parsed);
        assert_eq!(restored.tracked_program_count(), 16);

        let mut vdp = sample_program(false, Some(24.0), Some(120.0));
        vdp.offers_bounty = false;
        let assess = restored.evaluate(
            &vdp,
            &CompetitionRaceInput {
                now_unix: t0 + 3600,
                ..CompetitionRaceInput::default()
            },
        );
        let scorer = crate::ev::EvScorer::new(crate::ev::ValuationConfig::strict_cash_roi());
        let bd = scorer.score_with_competition(
            &vdp,
            &lodestone_core::AssetObservables::default(),
            &[],
            lodestone_core::Stage::TargetedDetection,
            t0 + 3600,
            &assess,
        );
        assert_eq!(bd.ev_per_pod_sec, 0.0);
    }

    #[test]
    fn adaptive_gl8_matches_high_res_reference_under_1e10_for_all_k_and_delta_ages() {
        // High-resolution 20,000-step composite Simpson reference using the smooth substitution
        // `u = theta * z^12` (`z = (u / theta)^(1/12)`, `h_W(u) du = 12 * k * z^(12*k - 1) dz`),
        // where `12*k - 1 >= 2.0` for all `k >= 0.25` (C^2+ smooth -> `< 1e-13` reference accuracy).
        let ref_integral =
            |a: f64, b: f64, a_ref: f64, e_ref: f64, beta: f64, k: f64, theta: f64| -> f64 {
                let za = (a / theta).powf(1.0 / 12.0);
                let zb = (b / theta).powf(1.0 / 12.0);
                let n = 20_000_usize;
                let h = (zb - za) / (n as f64);
                let f = |z: f64| -> f64 {
                    let u = theta * z.powi(12);
                    let jac = 12.0 * k * z.powf(12.0 * k - 1.0);
                    (-beta * (u - a_ref).max(0.0)).exp() * jac
                };
                let mut sum = f(za) + f(zb);
                for i in 1..n {
                    let z = za + (i as f64) * h;
                    sum += if i % 2 == 0 { 2.0 } else { 4.0 } * f(z);
                }
                e_ref * sum * h / 3.0
            };

        let beta = 0.08;
        let theta = 48.0;
        let e_ref = 2.0;
        let lead = 10.0;

        for &k in &[0.25, 0.35, 0.85, 1.0, 1.1, 2.5, 4.0] {
            // Check both unshifted [0, 10] and shifted [delta_age, delta_age + 10] including tiny delta_age = 1e-6!
            let unshifted_num =
                integrate_weibull_hawkes_hazard(0.0, lead, 0.0, e_ref, beta, k, theta);
            let unshifted_ref = ref_integral(0.0, lead, 0.0, e_ref, beta, k, theta);
            let unshifted_rel = (unshifted_num - unshifted_ref).abs() / unshifted_ref.max(1e-12);
            assert!(
                unshifted_rel < 1e-10,
                "unshifted k={k}: num={unshifted_num}, ref={unshifted_ref}, rel={unshifted_rel:e}"
            );

            for &delta_age in &[0.0, 1e-6, 0.01, 2.0] {
                let shifted_num =
                    integrate_shifted_hawkes_window(delta_age, lead, e_ref, beta, k, theta);
                let shifted_ref = ref_integral(
                    delta_age,
                    delta_age + lead,
                    delta_age,
                    e_ref,
                    beta,
                    k,
                    theta,
                );
                let shifted_rel = (shifted_num - shifted_ref).abs() / shifted_ref.max(1e-12);
                assert!(
                    shifted_rel < 1e-10,
                    "shifted k={k}, delta_age={delta_age}: num={shifted_num}, ref={shifted_ref}, rel={shifted_rel:e}"
                );
            }

            // Exact continuity check between delta_age = 0.0 and delta_age = 1e-6 against reference:
            let w0 = integrate_shifted_hawkes_window(0.0, lead, e_ref, beta, k, theta);
            let w_eps = integrate_shifted_hawkes_window(1e-6, lead, e_ref, beta, k, theta);
            let ref0 = ref_integral(0.0, lead, 0.0, e_ref, beta, k, theta);
            let ref_eps = ref_integral(1e-6, 1e-6 + lead, 1e-6, e_ref, beta, k, theta);
            assert!(
                ((w0 - w_eps) - (ref0 - ref_eps)).abs() < 1e-10,
                "discontinuity vs exact at k={k}: num_diff={}, ref_diff={}",
                w0 - w_eps,
                ref0 - ref_eps
            );
        }
    }

    proptest! {
        #[test]
        fn prop_hawkes_subcritical_and_survival_monotone_in_age_and_rarity(
            alpha in -10.0_f64..100.0,
            beta in -1.0_f64..10.0,
            age_lo in 0.0_f64..200.0,
            age_delta in 0.01_f64..200.0,
            lead in 0.0_f64..48.0,
            rarity_lo in 1.0_f64..2.5,
            rarity_boost in 0.05_f64..1.5,
            k in 0.25_f64..4.0,
            theta in 1.0_f64..500.0,
        ) {
            let cfg = CompetitionConfig {
                hawkes_alpha_per_hour: alpha,
                hawkes_beta_per_hour: beta,
                weibull_shape_k: k,
                weibull_scale_hours: theta,
                ..CompetitionConfig::default()
            };
            prop_assert!(cfg.is_subcritical());
            prop_assert!(cfg.effective_branching_ratio() <= MAX_HAWKES_BRANCHING_RATIO + 1e-12);

            let engine = CompetitionEngine::new(cfg);
            let prog = sample_program(false, Some(36.0), Some(168.0));

            let early = engine.evaluate(
                &prog,
                &CompetitionRaceInput {
                    delta_age_hours: age_lo,
                    investigation_lead_hours: lead,
                    chaos_subdomain_count: 500,
                    rarity_multiplier: rarity_lo,
                    stale_queue_age_hours: None,
                    now_unix: 1_700_000_000,
                },
            );
            let older = engine.evaluate(
                &prog,
                &CompetitionRaceInput {
                    delta_age_hours: age_lo + age_delta,
                    investigation_lead_hours: lead,
                    chaos_subdomain_count: 500,
                    rarity_multiplier: rarity_lo,
                    stale_queue_age_hours: None,
                    now_unix: 1_700_000_000,
                },
            );
            let rarer = engine.evaluate(
                &prog,
                &CompetitionRaceInput {
                    delta_age_hours: age_lo,
                    investigation_lead_hours: lead,
                    chaos_subdomain_count: 500,
                    rarity_multiplier: (rarity_lo + rarity_boost).min(MAX_RARITY_MULTIPLIER),
                    stale_queue_age_hours: None,
                    now_unix: 1_700_000_000,
                },
            );

            // Bounds hold unconditionally.
            prop_assert!(early.first_mover_survival > 0.0 && early.first_mover_survival <= 1.0);
            prop_assert!(older.first_mover_survival > 0.0 && older.first_mover_survival <= 1.0);
            prop_assert!(
                early.race_urgency_multiplier >= MIN_RACE_URGENCY_MULTIPLIER
                    && early.race_urgency_multiplier <= MAX_RACE_URGENCY_MULTIPLIER
            );
            prop_assert!(
                early.liquidity.sla_liquidity_factor > 0.0
                    && early.liquidity.sla_liquidity_factor <= 1.0
            );

            // Monotonicity: older delta has <= survival; rarer corner has >= survival.
            prop_assert!(older.first_mover_survival <= early.first_mover_survival + 1e-12);
            prop_assert!(rarer.first_mover_survival >= early.first_mover_survival - 1e-12);
        }

        #[test]
        fn prop_gl8_weibull_exact_against_closed_form(
            k in 0.25_f64..4.5,
            theta in 1.0_f64..1000.0,
            mu in 0.001_f64..20.0,
            a in 0.0_f64..50.0,
            span in 0.01_f64..200.0,
        ) {
            let b = a + span;
            let num = integrate_weibull_hawkes_hazard(a, b, mu, 0.0, 0.08, k, theta);
            let exact = (mu * ((b / theta).powf(k) - (a / theta).powf(k))).min(1e12);
            prop_assert!((num - exact).abs() <= 1e-10 * (1.0 + exact));
        }
    }

    /// Reference adaptive 8-point Gauss-Legendre quadrature in `y = (u / theta)^k` space
    /// (independent oracle verifying the fast Kummer + geometric GL8 + incremental Newton solver).
    fn reference_adaptive_gl8_window_hazard(
        delta_age: f64,
        lead_time: f64,
        mu_eff: f64,
        hawkes_burst_now: f64,
        beta: f64,
        k: f64,
        theta: f64,
    ) -> f64 {
        if lead_time <= 0.0 {
            return 0.0;
        }
        let a = delta_age.max(0.0);
        let b = (a + lead_time).min(100_000.0);
        let base = mu_eff * ((b / theta).powf(k) - (a / theta).powf(k)).max(0.0);
        if hawkes_burst_now <= 1e-15 {
            return base.min(700.0);
        }
        let inv_k = 1.0 / k;
        let gl8_y = |ylo: f64, yhi: f64| -> f64 {
            let half = 0.5 * (yhi - ylo);
            if half <= 0.0 {
                return 0.0;
            }
            let mid = 0.5 * (ylo + yhi);
            let mut acc = 0.0_f64;
            for i in 0..8 {
                let y = (mid + half * GL8_NODES[i]).max(0.0);
                let u = theta * y.powf(inv_k);
                let arg = -beta * (u - a).max(0.0);
                if arg >= -700.0 {
                    acc += GL8_WEIGHTS[i] * arg.exp();
                }
            }
            (half * acc).max(0.0)
        };
        const EFOLDS: [f64; 6] = [1.5, 4.0, 9.0, 18.0, 35.0, 55.0];
        let mut unit = 0.0_f64;
        let mut cur_u = a;
        for &ef in &EFOLDS {
            let next_u = (a + ef / beta).min(b);
            if next_u <= cur_u {
                continue;
            }
            let y0 = (cur_u / theta).powf(k);
            let y1 = (next_u / theta).powf(k);
            let mut stack = vec![(y0, y1, gl8_y(y0, y1), 0_u8)];
            while let Some((lo, hi, coarse, depth)) = stack.pop() {
                let mid = 0.5 * (lo + hi);
                let left = gl8_y(lo, mid);
                let right = gl8_y(mid, hi);
                let fine = left + right;
                if (fine - coarse).abs() <= 1e-13 * fine.abs().max(1e-16) || depth >= 28 {
                    unit += fine;
                } else {
                    stack.push((mid, hi, right, depth + 1));
                    stack.push((lo, mid, left, depth + 1));
                }
            }
            cur_u = next_u;
            if cur_u >= b {
                break;
            }
        }
        (base + hawkes_burst_now * unit).min(700.0)
    }

    fn reference_bisect_half_life(
        delta_age: f64,
        mu_eff: f64,
        hawkes_burst_now: f64,
        beta: f64,
        k: f64,
        theta: f64,
    ) -> f64 {
        let target = std::f64::consts::LN_2;
        let eval = |tau: f64| {
            reference_adaptive_gl8_window_hazard(
                delta_age,
                tau,
                mu_eff,
                hawkes_burst_now,
                beta,
                k,
                theta,
            )
        };
        if eval(MAX_HALF_LIFE_HOURS) < target {
            return MAX_HALF_LIFE_HOURS;
        }
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        while hi < MAX_HALF_LIFE_HOURS && eval(hi) < target {
            lo = hi;
            hi = (hi * 2.0).min(MAX_HALF_LIFE_HOURS);
        }
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            if eval(mid) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    #[test]
    fn fast_solver_matches_reference_adaptive_gl8_under_1e9_across_k_quiet_and_burst() {
        let theta = 48.0;
        for &k in &[0.25, 0.35, 0.50, 0.85, 1.0, 1.5, 2.5, 3.5, 5.0] {
            for &beta in &[0.02, 0.08, 0.50] {
                for &delta_age in &[0.0, 1e-6, 0.5, 12.0, 200.0] {
                    for &e_now in &[0.0, 0.4, 8.0, 80.0] {
                        let mu = 0.35;
                        // 1. Window hazard parity
                        let fast_h =
                            integrate_window_hazard(delta_age, 12.0, mu, e_now, beta, k, theta);
                        let ref_h = reference_adaptive_gl8_window_hazard(
                            delta_age, 12.0, mu, e_now, beta, k, theta,
                        );
                        let rel_h = (fast_h - ref_h).abs() / ref_h.max(1e-12);
                        assert!(
                            rel_h <= 1e-9,
                            "hazard mismatch k={k} beta={beta} age={delta_age} E={e_now}: fast={fast_h}, ref={ref_h}, rel={rel_h:e}"
                        );

                        // 2. Half-life parity (quiet closed-form + burst incremental Newton-Raphson)
                        let fast_hl =
                            solve_remaining_half_life_hours(delta_age, mu, e_now, beta, k, theta);
                        let ref_hl =
                            reference_bisect_half_life(delta_age, mu, e_now, beta, k, theta);
                        let rel_hl = (fast_hl - ref_hl).abs() / ref_hl.max(1e-12);
                        assert!(
                            rel_hl <= 1e-9,
                            "half-life mismatch k={k} beta={beta} age={delta_age} E={e_now}: fast={fast_hl}, ref={ref_hl}, rel={rel_hl:e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn quiet_window_hazard_is_capped_at_700_and_deserialized_models_sanitize() {
        // #273 #33: quiet integrate_window_hazard (hawkes_burst_now <= 1e-15) must cap at 700.0
        // so window_race_hazard never exceeds cumulative_race_hazard.
        let w = integrate_window_hazard(0.0, 500.0, 5_000.0, 0.0, 0.08, 1.5, 48.0);
        assert!(w <= 700.0 && (w - 700.0).abs() < 1e-12, "got {w}");

        let engine = CompetitionEngine::default();
        let mut big_prog = sample_program(false, Some(24.0), Some(120.0));
        big_prog.active_hunters = 500_000;
        let out = engine.evaluate(
            &big_prog,
            &CompetitionRaceInput {
                delta_age_hours: 1.0,
                investigation_lead_hours: 720.0,
                chaos_subdomain_count: 100_000,
                rarity_multiplier: 1.0,
                stale_queue_age_hours: None,
                now_unix: 1_700_000_000,
            },
        );
        assert!(out.window_race_hazard <= out.cumulative_race_hazard + 1e-12);
        assert!(out.window_race_hazard <= 700.0);

        // #273 #33: deserializing unsanitized CompetitionConfig / ProgramResponsivenessModel /
        // CompetitionEngine with sla_prior_shape = 1.0 must sanitize and never produce 0.0/0.0 NaN.
        let raw_cfg_json = r#"{
            "base_arrival_rate": -5.0,
            "hawkes_alpha_per_hour": 500.0,
            "hawkes_beta_per_hour": 0.1,
            "chaos_popularity_weight": 99.0,
            "public_program_crowd_boost": -2.0,
            "private_program_crowd_factor": 0.0,
            "weibull_shape_k": 0.0,
            "weibull_scale_hours": -10.0,
            "urgency_half_saturation": 0.0,
            "sla_prior_shape": 1.0,
            "prior_triage_hours": -1.0,
            "prior_bounty_hours": 0.0,
            "payout_discount_rate_per_hour": 5.0,
            "triage_staleness_horizon_hours": 0.0,
            "max_tracked_programs": 9999999
        }"#;
        let cfg: CompetitionConfig =
            serde_json::from_str(raw_cfg_json).expect("deser sanitized CompetitionConfig");
        assert!(cfg.is_subcritical());
        assert!(cfg.sla_prior_shape >= 1.5);
        assert!(cfg.max_tracked_programs <= 65_536);

        let raw_model_json = format!(r#"{{"config":{raw_cfg_json}}}"#);
        let model: ProgramResponsivenessModel =
            serde_json::from_str(&raw_model_json).expect("deser ProgramResponsivenessModel");
        let empty_prog = sample_program(true, None, None);
        let liq = model.evaluate(&empty_prog, None);
        assert!(liq.expected_triage_hours.is_finite() && liq.expected_triage_hours >= 0.5);
        assert!(liq.expected_payout_hours.is_finite() && liq.expected_payout_hours >= 1.0);
        assert!(liq.sla_liquidity_factor.is_finite() && liq.sla_liquidity_factor > 0.0);

        let raw_engine_json = format!(
            r#"{{"config":{raw_cfg_json},"program_states":{{"p1":{{"program_id":"p1","last_event_unix":100,"recursive_excitation":1e99,"event_count":3}},"  ":{{"program_id":"  ","last_event_unix":100,"recursive_excitation":1.0,"event_count":1}}}}}}"#
        );
        let eng: CompetitionEngine =
            serde_json::from_str(&raw_engine_json).expect("deser CompetitionEngine");
        assert_eq!(eng.tracked_program_count(), 1);
        assert!(eng.config().is_subcritical());
        assert!(
            eng.program_state("p1")
                .map(|s| s.recursive_excitation <= MAX_HAWKES_EXCITATION)
                .unwrap_or(false)
        );
    }

    #[test]
    fn verdict_labels_slow_sla_degraded_crowd_events_and_empty_program_guards() {
        assert_eq!(
            ZombieProgramVerdict::ActiveResponsive.as_str(),
            "active_responsive"
        );
        assert_eq!(
            ZombieProgramVerdict::SlowSlaDegraded.as_str(),
            "slow_sla_degraded"
        );
        assert_eq!(
            ZombieProgramVerdict::ZombieUnresponsive.as_str(),
            "zombie_unresponsive"
        );
        assert!(CrowdEventKind::PublicDisclosure.default_weight() > 0.0);
        assert!(CrowdEventKind::BountyUpgrade.default_weight() > 0.0);

        let model = ProgramResponsivenessModel::default();
        let slow = sample_program(false, Some(220.0), Some(480.0));
        let eval_slow = model.evaluate(&slow, Some(100.0));
        assert_eq!(eval_slow.verdict, ZombieProgramVerdict::SlowSlaDegraded);
        assert!((eval_slow.recommended_throttle_factor - 0.55).abs() < 1e-12);

        let mut zero_resolved = sample_program(false, Some(300.0), Some(700.0));
        zero_resolved.resolved_count = 0;
        let eval_zero = model.evaluate(&zero_resolved, Some(520.0));
        assert_eq!(eval_zero.verdict, ZombieProgramVerdict::ZombieUnresponsive);

        let mut eng = CompetitionEngine::default();
        eng.record_crowd_event("   ", CrowdEventKind::BountyUpgrade, 100);
        assert_eq!(eng.tracked_program_count(), 0);
        assert_eq!(
            eng.program_state("missing"),
            None
        );
        let st_empty = HawkesProgramState::new("quiet");
        assert_eq!(st_empty.decayed_sum_at(10_000, 0.08), 0.0);
        assert_eq!(
            integrate_weibull_hawkes_hazard(10.0, 5.0, 1.0, 1.0, 0.08, 0.85, 48.0),
            0.0
        );
        assert_eq!(
            integrate_window_hazard(10.0, 0.0, 1.0, 1.0, 0.08, 0.85, 48.0),
            0.0
        );
        // Zero mu_eff and zero burst -> hits MAX_HALF_LIFE_HOURS cleanly.
        assert_eq!(
            solve_remaining_half_life_hours(0.0, 0.0, 0.0, 0.08, 0.85, 48.0),
            MAX_HALF_LIFE_HOURS
        );
        // Huge burst but tiny mu with tiny horizon -> verifies bounded convergence.
        let hl_zero_mu = solve_remaining_half_life_hours(0.0, 0.0, 0.001, 0.5, 0.85, 48.0);
        assert_eq!(hl_zero_mu, MAX_HALF_LIFE_HOURS);
    }

    #[test]
    fn steep_weibull_fast_decay_burst_and_vanishing_derivative_maintain_1e10_precision() {
        // #320 #25: Steep Weibull (`k=5, theta=48, beta=100, mu=0.5, e_now=0.5`) where exact
        // Newton root lands on upper bracket `hi = ln(2)/mu < dy_max`!
        let cases = [
            (0.0, 0.5, 0.5, 100.0, 5.0, 48.0),
            (1.0, 0.5, 0.5, 100.0, 5.0, 48.0),
            (0.0, 0.25, 2.0, 200.0, 4.5, 72.0),
            (0.0, 0.0, 0.5, 100.0, 5.0, 48.0), // fp <= 1e-30 after burst decays with mu == 0
        ];
        for (a, mu, e_now, beta, k, theta) in cases {
            let fast = solve_remaining_half_life_hours(a, mu, e_now, beta, k, theta);
            let ref_hl = reference_bisect_half_life(a, mu, e_now, beta, k, theta);
            let rel_err = (fast - ref_hl).abs() / ref_hl.max(1.0);
            assert!(
                rel_err <= 1e-10,
                "steep Weibull case (a={a}, mu={mu}, e_now={e_now}, beta={beta}, k={k}, theta={theta}): fast={fast} ref={ref_hl} rel_err={rel_err:.3e}"
            );
        }
    }
}
