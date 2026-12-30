//! Min-Step / Max-Bounty Sequential Decision Planner (`ValuePerStepPlanner`).
//!
//! Minimizes expected MAPTA probe steps to deterministic corroboration while maximizing expected
//! net bounty (`$/step`) across candidate `(target_id, hypothesis_id, candidate_action)` tuples:
//!
//! - **Expected Remaining Steps**:
//!   $$E[\text{steps}] = \max\left(1.0,\ \left\lceil \frac{\max(0.0,\ L^* - L_t)}{\max(\Delta L_k,\ 0.05)} \right\rceil\right)$$
//!   where $L_t \in [-8, 8]$ is the current Bayesian log-odds belief, $L^*$ is the corroboration
//!   threshold (default $\text{logit}(0.75) = \ln 3 \approx 1.0986$), and $\Delta L_k$ is the
//!   expected action log-odds information gain (from `JepaMpcPlanner` or stage/action priors).
//! - **Wald / SPRT Reachability Probability** $P(\text{corroborate within } B_{\text{steps}})$:
//!   combines the posterior hypothesis probability $\sigma(L_t)$ with the exact closed-form
//!   Inverse-Gaussian / Wald first-passage probability across the log-odds barrier $g = L^* - L_t$
//!   within remaining step budget $B_{\text{steps}}$ (using overflow-free scaled complementary error
//!   function `erfcx`).
//! - **Expected Net Bounty per Step (`VoS`)**:
//!   $$\text{VoS} = \frac{P(\text{reach}) \cdot V_{\text{net}} \cdot (1 - p_{\text{collision}})}{E[\text{steps}] \cdot c_k}$$
//!   where $V_{\text{net}}$ already incorporates program value, uniqueness survival, rarity
//!   exploration multiplier, and Whittle rescan urgency.
//! - **Opportunity-Cost Shadow Price & Stopping Integration**: emits an actionable
//!   [`StepPlanDecision`] (`ExecuteBestAction`, `PivotToRarerCorner`, or `OptimalStop`) along with
//!   the full deterministically ranked `Vec<RankedStepCandidate>`.

use serde::{Deserialize, Serialize};

use lodestone_core::{Hypothesis, HypothesisId, ProbeAction, StoppingDecision, ValuationBreakdown};

use crate::ev::{sanitize_nonneg, sanitize_pos, sanitize_range, sigmoid};
use crate::rarity::{RarityAssessment, MAX_RARITY_MULTIPLIER, MIN_RARITY_MULTIPLIER};

/// Default corroboration probability threshold (`0.75`, matching `HypothesisLedger::AwaitingOracle`).
pub const DEFAULT_CORROBORATION_PROB: f64 = 0.75;

/// Default floor on action information gain `Delta L_k` in `E[steps]` (`0.05`).
pub const DEFAULT_MIN_INFO_GAIN_FLOOR: f64 = 0.05;

/// Minimum allowed clamped log-odds (`-8.0`, matching `lodestone_core::Hypothesis`).
pub const MIN_LOG_ODDS: f64 = -8.0;

/// Maximum allowed clamped log-odds (`+8.0`, matching `lodestone_core::Hypothesis`).
pub const MAX_LOG_ODDS: f64 = 8.0;

/// Numerically guarded log-odds transform `logit(p) = ln(p / (1 - p))`.
#[inline]
#[must_use]
pub fn logit(prob: f64) -> f64 {
    if !prob.is_finite() {
        return 0.0;
    }
    let clamped = prob.clamp(1e-4, 1.0 - 1e-4);
    (clamped / (1.0 - clamped))
        .ln()
        .clamp(MIN_LOG_ODDS, MAX_LOG_ODDS)
}

/// Default corroboration log-odds threshold `L* = logit(0.75) = ln(3)`.
#[inline]
#[must_use]
pub fn default_corroboration_log_odds() -> f64 {
    logit(DEFAULT_CORROBORATION_PROB)
}

/// Canonical relative step cost `c_k > 0` for each closed [`ProbeAction`], aligned with
/// `JepaMpcPlanner`'s action cost model.
#[must_use]
pub const fn default_action_step_cost(action: ProbeAction) -> f64 {
    match action {
        ProbeAction::PassiveInspect => 0.25,
        ProbeAction::HttpFingerprint => 0.50,
        ProbeAction::ArtifactDiff => 1.20,
        ProbeAction::SafeParamProbe => 1.80,
        ProbeAction::CorsOriginCheck => 0.60,
        ProbeAction::RedirectCanaryCheck => 0.70,
        ProbeAction::AuthzDiffCheck => 1.40,
        ProbeAction::JwtOauthCheck => 0.80,
        ProbeAction::TakeoverAudit => 0.70,
        ProbeAction::GraphqlBoundaryCheck => 1.00,
        ProbeAction::TargetedNuclei => 2.50,
        ProbeAction::WhiteboxStaticBridge => 1.50,
    }
}

/// Default prior log-odds information gain `Delta L_k` per step for each closed [`ProbeAction`]
/// when no counterfactual `JepaMpcPlanner` quote is available.
#[must_use]
pub const fn default_action_info_gain(action: ProbeAction) -> f64 {
    match action {
        ProbeAction::PassiveInspect => 0.25,
        ProbeAction::HttpFingerprint => 0.40,
        ProbeAction::ArtifactDiff => 0.75,
        ProbeAction::SafeParamProbe => 0.85,
        ProbeAction::CorsOriginCheck => 0.90,
        ProbeAction::RedirectCanaryCheck => 0.95,
        ProbeAction::AuthzDiffCheck => 1.25,
        ProbeAction::JwtOauthCheck => 1.10,
        ProbeAction::TakeoverAudit => 1.20,
        ProbeAction::GraphqlBoundaryCheck => 1.15,
        ProbeAction::TargetedNuclei => 1.35,
        ProbeAction::WhiteboxStaticBridge => 1.45,
    }
}

/// Composes expected net payout `V_net = V_prog * S_unique * M_rarity * whittle_urgency`,
/// preserving exact `0.0` whenever `v_prog <= 0.0` or non-finite.
#[must_use]
pub fn compose_net_payout_usd(
    v_prog: f64,
    unique_survival: f64,
    rarity_multiplier: f64,
    whittle_urgency: f64,
) -> f64 {
    if !v_prog.is_finite() || v_prog <= 0.0 {
        return 0.0;
    }
    let v = v_prog.min(1e9);
    let s_unique = sanitize_range(unique_survival, 0.0, 1.0, 1.0);
    let m_rarity = sanitize_range(
        rarity_multiplier,
        MIN_RARITY_MULTIPLIER,
        MAX_RARITY_MULTIPLIER,
        MIN_RARITY_MULTIPLIER,
    );
    let m_whittle = sanitize_range(whittle_urgency, 1.0, 3.0, 1.0);
    let out = v * s_unique * m_rarity * m_whittle;
    if out.is_finite() && out > 0.0 {
        out.min(1e12)
    } else {
        0.0
    }
}

/// Derives expected net payout `V_net` directly from a [`ValuationBreakdown`] (whose `v_prog`
/// already factors `unique_survival`), a [`RarityAssessment`], and a bounded `[1.0, 3.0]`
/// Whittle rescan urgency multiplier. Preserves exact `0.0` on paused or strict-cash VDP targets.
#[must_use]
pub fn net_payout_from_breakdown(
    bd: &ValuationBreakdown,
    rarity: &RarityAssessment,
    whittle_urgency: f64,
) -> f64 {
    if !bd.ev_per_pod_sec.is_finite() || bd.ev_per_pod_sec <= 0.0 {
        return 0.0;
    }
    compose_net_payout_usd(bd.v_prog, 1.0, rarity.rarity_multiplier, whittle_urgency)
}

/// Composes expected net payout `V_net` incorporating first-mover duplicate-race survival,
/// Empirical-Bayes program SLA liquidity, rarity exploration, Whittle rescan urgency, and
/// active duplicate-race urgency (`[1.0, 3.5]`). Preserves exact `0.0` when `v_prog <= 0.0`.
#[must_use]
pub fn compose_net_payout_with_competition(
    v_prog: f64,
    first_mover_survival: f64,
    sla_liquidity_factor: f64,
    rarity_multiplier: f64,
    whittle_urgency: f64,
    race_urgency_multiplier: f64,
) -> f64 {
    let base = compose_net_payout_usd(
        v_prog,
        first_mover_survival,
        rarity_multiplier,
        whittle_urgency,
    );
    if base <= 0.0 {
        return 0.0;
    }
    let liq = sanitize_range(sla_liquidity_factor, 0.0, 1.0, 1.0);
    let race_urg = sanitize_range(
        race_urgency_multiplier,
        crate::competition::MIN_RACE_URGENCY_MULTIPLIER,
        crate::competition::MAX_RACE_URGENCY_MULTIPLIER,
        crate::competition::MIN_RACE_URGENCY_MULTIPLIER,
    );
    let out = base * liq * race_urg;
    if out.is_finite() && out > 0.0 {
        out.min(1e12)
    } else {
        0.0
    }
}

/// Derives expected net payout `V_net` from a [`ValuationBreakdown`], [`RarityAssessment`],
/// Whittle urgency, and [`crate::competition::CompetitionAssessment`].
///
/// Uses the pre-survival, pre-responsiveness base program value
/// `expected_payout_usd * bounty_multiplier * safe_harbor_multiplier` so `first_mover_survival`
/// and `sla_liquidity_factor` are NEVER double-counted whether `bd` originated from
/// [`lodestone_core::ValuationScorer::score`] or [`crate::ev::EvScorer::score_with_competition`].
/// Preserves exact `0.0` on paused or strict-cash VDP targets.
#[must_use]
pub fn net_payout_from_breakdown_with_competition(
    bd: &ValuationBreakdown,
    rarity: &RarityAssessment,
    whittle_urgency: f64,
    assessment: &crate::competition::CompetitionAssessment,
) -> f64 {
    if !bd.ev_per_pod_sec.is_finite() || bd.ev_per_pod_sec <= 0.0 {
        return 0.0;
    }
    let base_v_prog = sanitize_nonneg(
        bd.expected_payout_usd * bd.bounty_multiplier * bd.safe_harbor_multiplier,
        0.0,
    );
    compose_net_payout_with_competition(
        base_v_prog,
        assessment.first_mover_survival,
        assessment.liquidity.sla_liquidity_factor,
        rarity.rarity_multiplier,
        whittle_urgency,
        assessment.race_urgency_multiplier,
    )
}

/// Configuration for [`ValuePerStepPlanner`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepPlannerConfig {
    /// Corroboration log-odds threshold `L*` (default `logit(0.75) ~= 1.0986`).
    pub corroboration_log_odds_threshold: f64,
    /// Minimum information gain denominator floor in `E[steps]` (default `0.05`).
    pub min_info_gain_floor: f64,
    /// Multiplier applied to `shadow_price_usd_per_step` for `OptimalStop` (default `1.0` so
    /// `VoS < shadow_price` triggers `OptimalStop`).
    pub shadow_price_stop_multiplier: f64,
    /// Absolute minimum `VoS` (`$/step`) required to keep probing even when `shadow_price == 0.0`.
    pub min_vos_floor_usd_per_step: f64,
    /// Minimum `rarity_multiplier` on a winning alternative corner to classify as
    /// [`StepPlanDecision::PivotToRarerCorner`] (default `1.25`).
    pub pivot_min_rarity_multiplier: f64,
    /// Collision probability threshold above which a current/saturated corner triggers pivot
    /// detection toward a lower-collision rarer corner (default `0.35`).
    pub pivot_collision_threshold: f64,
}

impl Default for StepPlannerConfig {
    fn default() -> Self {
        Self {
            corroboration_log_odds_threshold: default_corroboration_log_odds(),
            min_info_gain_floor: DEFAULT_MIN_INFO_GAIN_FLOOR,
            shadow_price_stop_multiplier: 1.0,
            min_vos_floor_usd_per_step: 1e-6,
            pivot_min_rarity_multiplier: 1.25,
            pivot_collision_threshold: 0.35,
        }
    }
}

impl StepPlannerConfig {
    fn sanitized(self) -> Self {
        Self {
            corroboration_log_odds_threshold: sanitize_range(
                self.corroboration_log_odds_threshold,
                -6.0,
                MAX_LOG_ODDS,
                default_corroboration_log_odds(),
            ),
            min_info_gain_floor: sanitize_pos(
                self.min_info_gain_floor,
                DEFAULT_MIN_INFO_GAIN_FLOOR,
            )
            .clamp(1e-3, 2.0),
            shadow_price_stop_multiplier: sanitize_nonneg(self.shadow_price_stop_multiplier, 1.0)
                .min(100.0),
            min_vos_floor_usd_per_step: sanitize_nonneg(self.min_vos_floor_usd_per_step, 1e-6)
                .min(1e9),
            pivot_min_rarity_multiplier: sanitize_range(
                self.pivot_min_rarity_multiplier,
                MIN_RARITY_MULTIPLIER,
                MAX_RARITY_MULTIPLIER,
                1.25,
            ),
            pivot_collision_threshold: sanitize_range(
                self.pivot_collision_threshold,
                0.0,
                1.0,
                0.35,
            ),
        }
    }
}

/// Input candidate evaluated by [`ValuePerStepPlanner`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepCandidate {
    /// Canonical target/asset identifier.
    pub target_id: String,
    /// Hypothesis identifier inside [`lodestone_core::HypothesisLedger`].
    pub hypothesis_id: HypothesisId,
    /// Candidate closed non-destructive probe action.
    pub candidate_action: ProbeAction,
    /// Current Bayesian log-odds belief `L_t` (clamped to `[-8.0, 8.0]`).
    pub current_log_odds: f64,
    /// Expected log-odds information gain `Delta L_k` per step (from `JepaMpcPlanner` / prior).
    pub expected_info_gain_delta_l: f64,
    /// Relative step cost `c_k > 0`.
    pub step_cost: f64,
    /// Expected net payout `V_net` (USD) already incorporating `V_prog * S_unique * M_rarity * whittle_urgency`.
    pub expected_net_payout_usd: f64,
    /// Estimated duplicate/hunter collision probability `p_collision in [0.0, 1.0]`.
    pub collision_prob: f64,
    /// Rarity exploration multiplier `[1.0, 4.0]` for this corner (defaults to `1.0`).
    #[serde(default = "default_rarity_multiplier")]
    pub rarity_multiplier: f64,
    /// Marks whether this candidate continues the currently active target/corner.
    #[serde(default)]
    pub is_current_target: bool,
}

const fn default_rarity_multiplier() -> f64 {
    MIN_RARITY_MULTIPLIER
}

impl StepCandidate {
    /// Constructs a [`StepCandidate`] directly from a [`Hypothesis`], using canonical action
    /// step costs by default.
    #[must_use]
    pub fn from_hypothesis(
        hypothesis: &Hypothesis,
        candidate_action: ProbeAction,
        expected_info_gain_delta_l: f64,
        expected_net_payout_usd: f64,
        collision_prob: f64,
        rarity_multiplier: f64,
    ) -> Self {
        Self {
            target_id: hypothesis.target.clone(),
            hypothesis_id: hypothesis.id.clone(),
            candidate_action,
            current_log_odds: hypothesis.log_odds,
            expected_info_gain_delta_l,
            step_cost: default_action_step_cost(candidate_action),
            expected_net_payout_usd,
            collision_prob,
            rarity_multiplier: sanitize_range(
                rarity_multiplier,
                MIN_RARITY_MULTIPLIER,
                MAX_RARITY_MULTIPLIER,
                MIN_RARITY_MULTIPLIER,
            ),
            is_current_target: false,
        }
    }
}

/// Evaluated candidate with exact expected-steps, reachability, and `$/step` breakdown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedStepCandidate {
    /// Canonical target/asset identifier.
    pub target_id: String,
    /// Hypothesis identifier.
    pub hypothesis_id: HypothesisId,
    /// Closed probe action.
    pub candidate_action: ProbeAction,
    /// Sanitized current Bayesian log-odds `L_t` in `[-8.0, 8.0]`.
    pub current_log_odds: f64,
    /// Current posterior belief probability `p_t = sigmoid(L_t)`.
    pub current_belief_prob: f64,
    /// Remaining log-odds gap `max(0.0, L* - L_t)`.
    pub log_odds_gap: f64,
    /// Sanitized expected action information gain `Delta L_k >= 0.0`.
    pub expected_info_gain_delta_l: f64,
    /// Expected remaining steps `max(1.0, ceil(gap / max(Delta L_k, floor)))`.
    pub expected_remaining_steps: f64,
    /// Sanitized positive step cost `c_k > 0`.
    pub step_cost: f64,
    /// Sanitized expected net payout `V_net >= 0` (USD).
    pub expected_net_payout_usd: f64,
    /// Sanitized collision probability `p_collision in [0.0, 1.0]`.
    pub collision_prob: f64,
    /// Collision survival multiplier `1 - p_collision in [0.0, 1.0]`.
    pub collision_survival: f64,
    /// Sanitized rarity exploration multiplier in `[1.0, 4.0]`.
    pub rarity_multiplier: f64,
    /// Wald/SPRT corroboration reachability probability `P(corroborate within B_steps)` in `[0.0, 1.0]`.
    pub reachability_prob: f64,
    /// Expected Net Bounty per Step (`$/step`):
    /// `(P(reach) * V_net * (1 - p_collision)) / (E[steps] * c_k)`.
    pub value_per_step_usd: f64,
    /// Whether this candidate belonged to the caller's active/current target.
    pub is_current_target: bool,
}

/// Sequential decision verdict emitted by [`ValuePerStepPlanner`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum StepPlanDecision {
    /// Execute the highest `VoS` (`$/step`) action on the top-ranked candidate.
    ExecuteBestAction {
        /// Top-ranked candidate to execute next.
        candidate: RankedStepCandidate,
        /// Human-readable audit rationale.
        reason: String,
    },
    /// Pivot away from a saturated, common, or high-collision corner toward a rarer higher-VoS corner.
    PivotToRarerCorner {
        /// Winning rarer-corner candidate.
        candidate: RankedStepCandidate,
        /// Optional target identifier being pivoted away from.
        from_target_id: Option<String>,
        /// Human-readable audit rationale.
        reason: String,
    },
    /// Stop probing because remaining step budget is zero or best `VoS` falls below shadow price.
    OptimalStop {
        /// Highest `VoS` (`$/step`) among evaluated candidates (`0.0` if empty or budget exhausted).
        best_vos_usd_per_step: f64,
        /// Effective opportunity-cost shadow price threshold (`$/step`).
        shadow_price_threshold_usd_per_step: f64,
        /// Machine-readable stopping reason.
        reason: String,
    },
}

/// Complete output of [`ValuePerStepPlanner::plan`], pairing the actionable [`StepPlanDecision`]
/// with the full deterministically ranked candidate list.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepPlan {
    /// Selected sequential decision verdict.
    pub decision: StepPlanDecision,
    /// All evaluated candidates sorted descending by `value_per_step_usd`.
    pub ranked: Vec<RankedStepCandidate>,
    /// Remaining MAPTA step budget `B_steps` evaluated.
    pub remaining_step_budget: u32,
    /// Corroboration log-odds threshold `L*` used.
    pub corroboration_log_odds_threshold: f64,
    /// Effective shadow-price threshold (`$/step`).
    pub shadow_price_threshold_usd_per_step: f64,
}

/// Computes expected remaining steps to corroboration:
/// $$E[\text{steps}] = \max\left(1.0,\ \left\lceil \frac{\max(0.0,\ L^* - L_t)}{\max(\Delta L_k,\ \text{floor})} \right\rceil\right)$$
#[must_use]
pub fn expected_remaining_steps(
    current_log_odds: f64,
    threshold_log_odds: f64,
    delta_l: f64,
    min_delta_floor: f64,
) -> f64 {
    let l_t = sanitize_range(current_log_odds, MIN_LOG_ODDS, MAX_LOG_ODDS, 0.0);
    let l_star = sanitize_range(
        threshold_log_odds,
        -6.0,
        MAX_LOG_ODDS,
        default_corroboration_log_odds(),
    );
    let floor = sanitize_pos(min_delta_floor, DEFAULT_MIN_INFO_GAIN_FLOOR).clamp(1e-3, 2.0);
    let gain = sanitize_nonneg(delta_l, 0.0).min(100.0).max(floor);
    let gap = (l_star - l_t).max(0.0);
    let raw = (gap / gain).ceil();
    if raw.is_finite() && raw >= 1.0 {
        raw
    } else {
        1.0
    }
}

/// Computes the Bayesian-Wald / SPRT reachability probability `P(corroborate within B_steps)` in `[0.0, 1.0]`.
///
/// Combines the current posterior hypothesis probability `sigmoid(L_t)` with the exact
/// Inverse-Gaussian / Wald Brownian first-passage probability across the log-odds barrier
/// `g = max(0, L* - L_t)` with LLR drift `mu = Delta L_k` and canonical LLR variance `sigma^2 = 2 * mu`
/// over horizon `B_steps`.
///
/// Guarantees exact `0.0` when `remaining_step_budget == 0`, strict finiteness (`0` `NaN`/`Inf`),
/// and monotone scaling in `L_t`, `Delta L_k`, and `B_steps`.
#[must_use]
pub fn wald_reachability_probability(
    current_log_odds: f64,
    threshold_log_odds: f64,
    delta_l: f64,
    remaining_step_budget: u32,
) -> f64 {
    if remaining_step_budget == 0 {
        return 0.0;
    }

    let l_t = sanitize_range(current_log_odds, MIN_LOG_ODDS, MAX_LOG_ODDS, 0.0);
    let l_star = sanitize_range(
        threshold_log_odds,
        -6.0,
        MAX_LOG_ODDS,
        default_corroboration_log_odds(),
    );
    let p_true = sigmoid(l_t).clamp(0.0, 1.0);
    let gap = (l_star - l_t).max(0.0);

    if gap <= 1e-12 {
        // Already at or above corroboration threshold; 1 verification step fits in budget >= 1.
        return p_true;
    }

    let mu = sanitize_nonneg(delta_l, 0.0).min(100.0);
    if mu <= 1e-12 {
        // Zero information gain cannot advance L_t across a strictly positive gap.
        return 0.0;
    }

    let b = f64::from(remaining_step_budget);
    let mu_b = mu * b;
    let denom = (2.0 * mu_b).sqrt();
    if !denom.is_finite() || denom <= 1e-12 {
        return 0.0;
    }

    // Exact Inverse-Gaussian / Wald first-passage CDF for canonical LLR process (drift=mu, var=2*mu):
    //   P(tau_g <= B | H_1) = Phi((mu*B - g) / sqrt(2*mu*B))
    //                       + 0.5 * exp(-(mu*B - g)^2 / (4*mu*B)) * erfcx((mu*B + g) / (2*sqrt(mu*B)))
    // The second term is algebraically identical to exp(g) * Phi(-(mu*B + g) / sqrt(2*mu*B))
    // while strictly eliminating exp(g) overflow for all g >= 0.
    let z1 = (mu_b - gap) / denom;
    let term1 = standard_normal_cdf(z1);

    let quad_exp = -((mu_b - gap) * (mu_b - gap)) / (4.0 * mu_b);
    let term2 = if quad_exp < -700.0 {
        0.0
    } else {
        let x2 = (mu_b + gap) / (2.0 * mu_b.sqrt());
        0.5 * quad_exp.exp() * erfcx_nonneg(x2)
    };

    let p_hit_given_h1 = sanitize_range(term1 + term2, 0.0, 1.0, 0.0);
    sanitize_range(p_true * p_hit_given_h1, 0.0, 1.0, 0.0)
}

/// Scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)` for `x >= 0`,
/// unconditionally finite in `(0, 1]` with `< 1e-6` error across `[0, +inf)`.
#[inline]
fn erfcx_nonneg(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_sign_positive() { 0.0 } else { 1.0 };
    }
    let x = x.max(0.0);
    if x < 4.0 {
        // Abramowitz & Stegun 7.1.26 rational polynomial (`|err| < 1.5e-7`).
        let t = 1.0 / (1.0 + 0.327_591_1 * x);
        let poly = t
            * (0.254_829_592
                + t * (-0.284_496_736
                    + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
        poly.clamp(0.0, 1.0)
    } else {
        // Exact asymptotic continued fraction for `x >= 4.0` (`|err| < 1e-6`, decays as `1/(sqrt(pi)*x)`).
        const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;
        let cf = x + 0.5 / (x + 1.0 / (x + 1.5 / (x + 2.0 / x)));
        (INV_SQRT_PI / cf).clamp(0.0, 1.0)
    }
}

/// Standard normal CDF `Phi(z)` accurate to `< 1e-6` across `(-inf, +inf)`, strictly finite.
#[inline]
fn standard_normal_cdf(z: f64) -> f64 {
    if !z.is_finite() {
        return if z.is_sign_positive() { 1.0 } else { 0.0 };
    }
    let half_z2 = 0.5 * z * z;
    if half_z2 > 700.0 {
        return if z >= 0.0 { 1.0 } else { 0.0 };
    }
    let tail = 0.5 * (-half_z2).exp() * erfcx_nonneg(z.abs() * std::f64::consts::FRAC_1_SQRT_2);
    if z >= 0.0 {
        (1.0 - tail).clamp(0.0, 1.0)
    } else {
        tail.clamp(0.0, 1.0)
    }
}

/// Min-Step / Max-Bounty Sequential Decision Planner (`ValuePerStepPlanner`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValuePerStepPlanner {
    config: StepPlannerConfig,
}

impl Default for ValuePerStepPlanner {
    fn default() -> Self {
        Self::new(StepPlannerConfig::default())
    }
}

impl ValuePerStepPlanner {
    /// Creates a new [`ValuePerStepPlanner`] with explicit [`StepPlannerConfig`].
    #[must_use]
    pub fn new(config: StepPlannerConfig) -> Self {
        Self {
            config: config.sanitized(),
        }
    }

    /// Returns a shared reference to the active [`StepPlannerConfig`].
    #[must_use]
    pub const fn config(&self) -> &StepPlannerConfig {
        &self.config
    }

    /// Evaluates one [`StepCandidate`] under `remaining_step_budget`, computing exact expected
    /// steps, Wald reachability probability, and expected net bounty per step (`$/step`).
    #[must_use]
    pub fn evaluate_candidate(
        &self,
        candidate: &StepCandidate,
        remaining_step_budget: u32,
        current_target_override: Option<&str>,
    ) -> RankedStepCandidate {
        let l_t = sanitize_range(candidate.current_log_odds, MIN_LOG_ODDS, MAX_LOG_ODDS, 0.0);
        let l_star = self.config.corroboration_log_odds_threshold;
        let current_belief_prob = sigmoid(l_t).clamp(0.0, 1.0);
        let log_odds_gap = (l_star - l_t).max(0.0);
        let delta_l = sanitize_nonneg(candidate.expected_info_gain_delta_l, 0.0).min(100.0);
        let expected_steps =
            expected_remaining_steps(l_t, l_star, delta_l, self.config.min_info_gain_floor);
        let step_cost = sanitize_pos(candidate.step_cost, 1.0).clamp(1e-3, 1e4);
        let v_net = sanitize_nonneg(candidate.expected_net_payout_usd, 0.0).min(1e12);
        let collision_prob = sanitize_range(candidate.collision_prob, 0.0, 1.0, 0.0);
        let collision_survival = (1.0 - collision_prob).clamp(0.0, 1.0);
        let rarity_multiplier = sanitize_range(
            candidate.rarity_multiplier,
            MIN_RARITY_MULTIPLIER,
            MAX_RARITY_MULTIPLIER,
            MIN_RARITY_MULTIPLIER,
        );
        let reachability_prob =
            wald_reachability_probability(l_t, l_star, delta_l, remaining_step_budget);

        let denom = expected_steps * step_cost;
        let raw_vos = if denom > 0.0 && denom.is_finite() {
            (reachability_prob * v_net * collision_survival) / denom
        } else {
            0.0
        };
        let value_per_step_usd = if raw_vos.is_finite() && raw_vos > 0.0 {
            raw_vos
        } else {
            0.0
        };

        let is_current_target = match current_target_override {
            Some(cur) => candidate.target_id == cur,
            None => candidate.is_current_target,
        };

        RankedStepCandidate {
            target_id: candidate.target_id.clone(),
            hypothesis_id: candidate.hypothesis_id.clone(),
            candidate_action: candidate.candidate_action,
            current_log_odds: l_t,
            current_belief_prob,
            log_odds_gap,
            expected_info_gain_delta_l: delta_l,
            expected_remaining_steps: expected_steps,
            step_cost,
            expected_net_payout_usd: v_net,
            collision_prob,
            collision_survival,
            rarity_multiplier,
            reachability_prob,
            value_per_step_usd,
            is_current_target,
        }
    }

    /// Evaluates and ranks `candidates`, emitting [`StepPlanDecision`] alongside the full
    /// ranked breakdown (`Vec<RankedStepCandidate>`).
    #[must_use]
    pub fn plan(
        &self,
        candidates: &[StepCandidate],
        remaining_step_budget: u32,
        shadow_price_usd_per_step: f64,
    ) -> StepPlan {
        self.plan_with_stopping_decision(
            candidates,
            remaining_step_budget,
            shadow_price_usd_per_step,
            None,
            None,
        )
    }

    /// Evaluates and ranks `candidates` with an explicit `current_target_id` to detect
    /// [`StepPlanDecision::PivotToRarerCorner`] transitions cleanly.
    #[must_use]
    pub fn plan_with_current_target(
        &self,
        candidates: &[StepCandidate],
        remaining_step_budget: u32,
        shadow_price_usd_per_step: f64,
        current_target_id: Option<&str>,
    ) -> StepPlan {
        self.plan_with_stopping_decision(
            candidates,
            remaining_step_budget,
            shadow_price_usd_per_step,
            current_target_id,
            None,
        )
    }

    /// Full planner entry point integrating an optional STADS [`StoppingDecision`] from
    /// [`crate::stopping::OptimalStoppingTracker`] alongside the shadow price threshold.
    ///
    /// When `stopping_decision` signals [`StoppingDecision::OptimalStop`] for the current target:
    /// - If a viable non-current candidate clears the shadow price threshold, pivots away
    ///   ([`StepPlanDecision::PivotToRarerCorner`] or [`StepPlanDecision::ExecuteBestAction`]).
    /// - Otherwise emits [`StepPlanDecision::OptimalStop`] with reason `"stads_optimal_stop"`.
    #[must_use]
    pub fn plan_with_stopping_decision(
        &self,
        candidates: &[StepCandidate],
        remaining_step_budget: u32,
        shadow_price_usd_per_step: f64,
        current_target_id: Option<&str>,
        stopping_decision: Option<&StoppingDecision>,
    ) -> StepPlan {
        let clean_shadow = sanitize_nonneg(shadow_price_usd_per_step, 0.0).min(1e12);
        let effective_threshold = (clean_shadow * self.config.shadow_price_stop_multiplier)
            .max(self.config.min_vos_floor_usd_per_step);
        let l_star = self.config.corroboration_log_odds_threshold;

        let mut ranked: Vec<RankedStepCandidate> = candidates
            .iter()
            .map(|c| self.evaluate_candidate(c, remaining_step_budget, current_target_id))
            .collect();

        ranked.sort_unstable_by(cmp_ranked_candidate_desc);

        if remaining_step_budget == 0 {
            return StepPlan {
                decision: StepPlanDecision::OptimalStop {
                    best_vos_usd_per_step: 0.0,
                    shadow_price_threshold_usd_per_step: effective_threshold,
                    reason: "step_budget_exhausted".to_string(),
                },
                ranked,
                remaining_step_budget,
                corroboration_log_odds_threshold: l_star,
                shadow_price_threshold_usd_per_step: effective_threshold,
            };
        }

        if ranked.is_empty() {
            return StepPlan {
                decision: StepPlanDecision::OptimalStop {
                    best_vos_usd_per_step: 0.0,
                    shadow_price_threshold_usd_per_step: effective_threshold,
                    reason: "no_candidates".to_string(),
                },
                ranked,
                remaining_step_budget,
                corroboration_log_odds_threshold: l_star,
                shadow_price_threshold_usd_per_step: effective_threshold,
            };
        }

        let current_stopped = matches!(
            stopping_decision,
            Some(StoppingDecision::OptimalStop { .. })
        );

        // If STADS says OptimalStop on the current target, choose the best non-current alternative.
        let selected_opt = if current_stopped {
            ranked.iter().find(|r| !r.is_current_target)
        } else {
            ranked.first()
        };

        let Some(best) = selected_opt else {
            let best_vos = ranked.first().map_or(0.0, |r| r.value_per_step_usd);
            return StepPlan {
                decision: StepPlanDecision::OptimalStop {
                    best_vos_usd_per_step: best_vos,
                    shadow_price_threshold_usd_per_step: effective_threshold,
                    reason: "stads_optimal_stop".to_string(),
                },
                ranked,
                remaining_step_budget,
                corroboration_log_odds_threshold: l_star,
                shadow_price_threshold_usd_per_step: effective_threshold,
            };
        };

        if best.value_per_step_usd < effective_threshold || best.value_per_step_usd <= 0.0 {
            return StepPlan {
                decision: StepPlanDecision::OptimalStop {
                    best_vos_usd_per_step: best.value_per_step_usd,
                    shadow_price_threshold_usd_per_step: effective_threshold,
                    reason: "vos_below_shadow_price".to_string(),
                },
                ranked,
                remaining_step_budget,
                corroboration_log_odds_threshold: l_star,
                shadow_price_threshold_usd_per_step: effective_threshold,
            };
        }

        let best_current = ranked.iter().find(|r| r.is_current_target);

        // Detect pivot to a rarer, less-colliding corner.
        let decision = if let Some(cur) = best_current {
            let is_switch = !best.is_current_target;
            let rarer_than_cur = best.rarity_multiplier > cur.rarity_multiplier + 1e-9;
            let cur_colliding = cur.collision_prob >= self.config.pivot_collision_threshold;
            let qualifies_pivot = is_switch
                && (current_stopped
                    || (best.rarity_multiplier >= self.config.pivot_min_rarity_multiplier
                        && (rarer_than_cur || cur_colliding))
                    || (cur_colliding
                        && best.collision_prob + 1e-9 < cur.collision_prob
                        && best.rarity_multiplier >= cur.rarity_multiplier));

            if qualifies_pivot {
                StepPlanDecision::PivotToRarerCorner {
                    candidate: best.clone(),
                    from_target_id: Some(cur.target_id.clone()),
                    reason: format!(
                        "pivoting from `{}` (VoS=${:.2}/step, rarity={:.2}x, coll={:.0}%) to rarer corner `{}` (VoS=${:.2}/step, E[steps]={:.0}, rarity={:.2}x, coll={:.0}%)",
                        cur.target_id,
                        cur.value_per_step_usd,
                        cur.rarity_multiplier,
                        cur.collision_prob * 100.0,
                        best.target_id,
                        best.value_per_step_usd,
                        best.expected_remaining_steps,
                        best.rarity_multiplier,
                        best.collision_prob * 100.0,
                    ),
                }
            } else {
                StepPlanDecision::ExecuteBestAction {
                    candidate: best.clone(),
                    reason: format!(
                        "executing `{:?}` on `{}` (VoS=${:.2}/step, E[steps]={:.0}, P(reach)={:.1}%)",
                        best.candidate_action,
                        best.target_id,
                        best.value_per_step_usd,
                        best.expected_remaining_steps,
                        best.reachability_prob * 100.0,
                    ),
                }
            }
        } else {
            // No explicit current target flagged: check if a rarer low-collision corner overtook
            // a high-collision saturated alternative on a different target.
            let colliding_alt = ranked.iter().find(|alt| {
                alt.target_id != best.target_id
                    && alt.collision_prob >= self.config.pivot_collision_threshold
                    && best.collision_prob + 1e-9 < alt.collision_prob
                    && best.rarity_multiplier >= self.config.pivot_min_rarity_multiplier
                    && best.rarity_multiplier > alt.rarity_multiplier + 1e-9
            });
            if let Some(alt) = colliding_alt {
                StepPlanDecision::PivotToRarerCorner {
                    candidate: best.clone(),
                    from_target_id: Some(alt.target_id.clone()),
                    reason: format!(
                        "pivoting past colliding corner `{}` (coll={:.0}%, rarity={:.2}x) to rarer corner `{}` (VoS=${:.2}/step, E[steps]={:.0}, rarity={:.2}x, coll={:.0}%)",
                        alt.target_id,
                        alt.collision_prob * 100.0,
                        alt.rarity_multiplier,
                        best.target_id,
                        best.value_per_step_usd,
                        best.expected_remaining_steps,
                        best.rarity_multiplier,
                        best.collision_prob * 100.0,
                    ),
                }
            } else {
                StepPlanDecision::ExecuteBestAction {
                    candidate: best.clone(),
                    reason: format!(
                        "executing `{:?}` on `{}` (VoS=${:.2}/step, E[steps]={:.0}, P(reach)={:.1}%)",
                        best.candidate_action,
                        best.target_id,
                        best.value_per_step_usd,
                        best.expected_remaining_steps,
                        best.reachability_prob * 100.0,
                    ),
                }
            }
        };

        StepPlan {
            decision,
            ranked,
            remaining_step_budget,
            corroboration_log_odds_threshold: l_star,
            shadow_price_threshold_usd_per_step: effective_threshold,
        }
    }

    /// Evaluates sequential candidates integrating an anytime-valid [`crate::e_value::EProcessDecision`]
    /// alongside STADS optimal stopping.
    ///
    /// When `e_decision` signals [`crate::e_value::EProcessDecision::FutilityPrune`] for the
    /// current target, behaves strictly fail-closed on the pruned corner: pivots to the highest-VoS
    /// alternative target if one clears the shadow price, otherwise emits
    /// [`StepPlanDecision::OptimalStop`] with reason `"e_process_futility_prune"`.
    #[must_use]
    pub fn plan_with_e_process(
        &self,
        candidates: &[StepCandidate],
        remaining_step_budget: u32,
        shadow_price_usd_per_step: f64,
        current_target_id: Option<&str>,
        stopping_decision: Option<&StoppingDecision>,
        e_decision: Option<&crate::e_value::EProcessDecision>,
    ) -> StepPlan {
        if matches!(
            e_decision,
            Some(crate::e_value::EProcessDecision::FutilityPrune { .. })
        ) {
            let synthetic_stop = StoppingDecision::OptimalStop {
                coverage_hat: 1.0,
                p_new: 0.0,
                saved_pod_secs: 0.0,
                reason: "e_process_futility_prune".to_string(),
            };
            let mut plan = self.plan_with_stopping_decision(
                candidates,
                remaining_step_budget,
                shadow_price_usd_per_step,
                current_target_id,
                Some(&synthetic_stop),
            );
            if let StepPlanDecision::OptimalStop { ref mut reason, .. } = plan.decision {
                if reason == "stads_optimal_stop" {
                    *reason = "e_process_futility_prune".to_string();
                }
            }
            return plan;
        }

        self.plan_with_stopping_decision(
            candidates,
            remaining_step_budget,
            shadow_price_usd_per_step,
            current_target_id,
            stopping_decision,
        )
    }
}

fn cmp_ranked_candidate_desc(
    a: &RankedStepCandidate,
    b: &RankedStepCandidate,
) -> std::cmp::Ordering {
    b.value_per_step_usd
        .total_cmp(&a.value_per_step_usd)
        .then_with(|| {
            a.expected_remaining_steps
                .total_cmp(&b.expected_remaining_steps)
        })
        .then_with(|| b.rarity_multiplier.total_cmp(&a.rarity_multiplier))
        .then_with(|| a.target_id.cmp(&b.target_id))
        .then_with(|| a.hypothesis_id.cmp(&b.hypothesis_id))
        .then_with(|| a.candidate_action.cmp(&b.candidate_action))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ev::EvScorer;
    use crate::rarity::{RarityExplorationEngine, RarityFeatureProfile};
    use crate::whittle::AssetKindBucket;
    use lodestone_core::{
        AssetObservables, PayoutTable, ProgramMetrics, SafeHarborTier, Stage, ValuationScorer,
    };
    use proptest::prelude::*;

    #[allow(clippy::too_many_arguments)]
    fn mk_candidate(
        target_id: &str,
        hyp_id: &str,
        action: ProbeAction,
        log_odds: f64,
        delta_l: f64,
        step_cost: f64,
        v_net: f64,
        collision_prob: f64,
        rarity_multiplier: f64,
    ) -> StepCandidate {
        StepCandidate {
            target_id: target_id.into(),
            hypothesis_id: hyp_id.into(),
            candidate_action: action,
            current_log_odds: log_odds,
            expected_info_gain_delta_l: delta_l,
            step_cost,
            expected_net_payout_usd: v_net,
            collision_prob,
            rarity_multiplier,
            is_current_target: false,
        }
    }

    #[test]
    fn min_step_high_bounty_path_strictly_outranks_slow_low_yield_path() {
        let planner = ValuePerStepPlanner::default();
        let fast_high = mk_candidate(
            "api.fintech.example",
            "hyp_fast",
            ProbeAction::AuthzDiffCheck,
            0.40, // p ~= 0.60, close to corroboration
            1.20, // high info gain -> E[steps] = 1
            1.0,  // low step cost
            8_000.0,
            0.05,
            1.0,
        );
        let slow_low = mk_candidate(
            "legacy.fintech.example",
            "hyp_slow",
            ProbeAction::SafeParamProbe,
            -1.80, // far from corroboration
            0.30,  // slow gain -> E[steps] = 10
            2.0,   // expensive step
            600.0,
            0.05,
            1.0,
        );

        let plan = planner.plan(&[slow_low, fast_high], 8, 10.0);
        assert_eq!(plan.ranked.len(), 2);
        assert_eq!(plan.ranked[0].hypothesis_id, "hyp_fast");
        assert_eq!(plan.ranked[0].expected_remaining_steps, 1.0);
        assert!(plan.ranked[1].expected_remaining_steps >= 9.0);
        assert!(plan.ranked[0].value_per_step_usd > plan.ranked[1].value_per_step_usd * 20.0);

        match plan.decision {
            StepPlanDecision::ExecuteBestAction { candidate, .. } => {
                assert_eq!(candidate.hypothesis_id, "hyp_fast");
            }
            other => panic!("expected ExecuteBestAction, got {other:?}"),
        }
    }

    #[test]
    fn high_collision_risk_shifts_selection_and_pivots_to_rarer_non_colliding_corner() {
        let planner = ValuePerStepPlanner::default();
        let mut colliding_common = mk_candidate(
            "www.acme.example",
            "hyp_xss",
            ProbeAction::CorsOriginCheck,
            0.50,
            1.0,
            1.0,
            4_000.0,
            0.90, // 90% collision risk on crowded surface
            1.0,
        );
        colliding_common.is_current_target = true;

        let rarer_alt = mk_candidate(
            "grpc-stg.acme.example:50051",
            "hyp_smuggle",
            ProbeAction::GraphqlBoundaryCheck,
            0.20,
            1.1,
            1.0,
            3_600.0,
            0.05, // low collision risk
            2.8,  // rare corner
        );

        let plan = planner.plan(&[colliding_common, rarer_alt], 6, 5.0);
        assert_eq!(plan.ranked[0].target_id, "grpc-stg.acme.example:50051");
        assert!(plan.ranked[0].value_per_step_usd > plan.ranked[1].value_per_step_usd * 4.0);

        match plan.decision {
            StepPlanDecision::PivotToRarerCorner {
                candidate,
                from_target_id,
                ..
            } => {
                assert_eq!(candidate.target_id, "grpc-stg.acme.example:50051");
                assert_eq!(from_target_id.as_deref(), Some("www.acme.example"));
            }
            other => panic!("expected PivotToRarerCorner, got {other:?}"),
        }
    }

    #[test]
    fn pivot_detected_even_without_explicit_current_target_flag_when_collision_displaces_common() {
        let planner = ValuePerStepPlanner::default();
        let colliding = mk_candidate(
            "www.acme.example",
            "hyp_1",
            ProbeAction::HttpFingerprint,
            0.50,
            1.0,
            1.0,
            3_000.0,
            0.85,
            1.0,
        );
        let rare = mk_candidate(
            "soap-internal.acme.example:9443",
            "hyp_2",
            ProbeAction::ArtifactDiff,
            0.30,
            1.0,
            1.0,
            3_000.0,
            0.05,
            2.6,
        );

        let plan = planner.plan(&[colliding, rare], 6, 1.0);
        assert!(matches!(
            plan.decision,
            StepPlanDecision::PivotToRarerCorner { .. }
        ));
    }

    #[test]
    fn optimal_stop_fires_when_vos_below_shadow_price_or_budget_is_zero() {
        let planner = ValuePerStepPlanner::default();
        let cand = mk_candidate(
            "api.acme.example",
            "hyp_low",
            ProbeAction::PassiveInspect,
            0.0,
            0.5,
            1.0,
            200.0,
            0.10,
            1.0,
        );

        // 1. Budget == 0 must emit OptimalStop with reachability == 0 and VoS == 0
        let zero_budget_plan = planner.plan(std::slice::from_ref(&cand), 0, 0.0);
        assert_eq!(zero_budget_plan.ranked[0].reachability_prob, 0.0);
        assert_eq!(zero_budget_plan.ranked[0].value_per_step_usd, 0.0);
        match zero_budget_plan.decision {
            StepPlanDecision::OptimalStop {
                best_vos_usd_per_step,
                reason,
                ..
            } => {
                assert_eq!(best_vos_usd_per_step, 0.0);
                assert_eq!(reason, "step_budget_exhausted");
            }
            other => panic!("expected OptimalStop for B_steps == 0, got {other:?}"),
        }

        // 2. Shadow price strictly above VoS must emit OptimalStop
        let eval = planner.evaluate_candidate(&cand, 5, None);
        assert!(eval.value_per_step_usd > 0.0);
        let high_shadow = eval.value_per_step_usd + 1.0;
        let stop_plan = planner.plan(std::slice::from_ref(&cand), 5, high_shadow);
        match stop_plan.decision {
            StepPlanDecision::OptimalStop {
                best_vos_usd_per_step,
                shadow_price_threshold_usd_per_step,
                reason,
            } => {
                assert!(best_vos_usd_per_step < shadow_price_threshold_usd_per_step);
                assert_eq!(reason, "vos_below_shadow_price");
            }
            other => panic!("expected OptimalStop for VoS < shadow_price, got {other:?}"),
        }

        // 3. Empty candidates emits OptimalStop
        let empty_plan = planner.plan(&[], 5, 0.0);
        assert!(matches!(
            empty_plan.decision,
            StepPlanDecision::OptimalStop { ref reason, .. } if reason == "no_candidates"
        ));
    }

    #[test]
    fn exact_expected_remaining_steps_and_vos_arithmetic() {
        let l_star = default_corroboration_log_odds();
        assert!((l_star - 3.0_f64.ln()).abs() < 1e-12);

        // Already at or above threshold -> E[steps] == 1.0
        assert_eq!(expected_remaining_steps(l_star, l_star, 0.5, 0.05), 1.0);
        assert_eq!(expected_remaining_steps(4.0, l_star, 0.01, 0.05), 1.0);

        // Floor of 0.05 on tiny delta_l
        let gap = l_star - 0.0;
        let expected_floor_steps = (gap / 0.05).ceil();
        assert_eq!(
            expected_remaining_steps(0.0, l_star, 0.0, 0.05),
            expected_floor_steps
        );
        assert_eq!(
            expected_remaining_steps(0.0, l_star, 0.01, 0.05),
            expected_floor_steps
        );

        // Exact VoS identity check: VoS = P(reach) * V_net * (1 - p_coll) / (E[steps] * c_k)
        let planner = ValuePerStepPlanner::default();
        let cand = mk_candidate(
            "t.example",
            "h1",
            ProbeAction::JwtOauthCheck,
            0.2,
            0.45,
            1.5,
            2_500.0,
            0.25,
            1.8,
        );
        let r = planner.evaluate_candidate(&cand, 6, None);
        let manual_vos =
            (r.reachability_prob * 2_500.0 * 0.75) / (r.expected_remaining_steps * 1.5);
        assert!((r.value_per_step_usd - manual_vos).abs() < 1e-10);
    }

    #[test]
    fn wald_reachability_is_monotone_in_budget_info_gain_and_log_odds() {
        let l_star = default_corroboration_log_odds();

        // Monotone in budget B_steps
        let p_b0 = wald_reachability_probability(0.0, l_star, 0.4, 0);
        let p_b1 = wald_reachability_probability(0.0, l_star, 0.4, 1);
        let p_b3 = wald_reachability_probability(0.0, l_star, 0.4, 3);
        let p_b10 = wald_reachability_probability(0.0, l_star, 0.4, 10);
        assert_eq!(p_b0, 0.0);
        assert!(p_b1 > p_b0 && p_b3 > p_b1 && p_b10 > p_b3 && p_b10 <= 0.500001);

        // Monotone in Delta L_k
        let p_g0 = wald_reachability_probability(0.0, l_star, 0.0, 5);
        let p_g_low = wald_reachability_probability(0.0, l_star, 0.15, 5);
        let p_g_mid = wald_reachability_probability(0.0, l_star, 0.50, 5);
        let p_g_hi = wald_reachability_probability(0.0, l_star, 2.00, 5);
        assert_eq!(p_g0, 0.0);
        assert!(p_g_low > 0.0 && p_g_mid > p_g_low && p_g_hi > p_g_mid);

        // Monotone in current log-odds L_t
        let p_l_neg = wald_reachability_probability(-2.0, l_star, 0.5, 5);
        let p_l_zero = wald_reachability_probability(0.0, l_star, 0.5, 5);
        let p_l_pos = wald_reachability_probability(0.8, l_star, 0.5, 5);
        let p_l_above = wald_reachability_probability(2.0, l_star, 0.5, 5);
        assert!(p_l_neg < p_l_zero && p_l_zero < p_l_pos && p_l_pos < p_l_above);
    }

    #[test]
    fn stads_optimal_stop_forces_pivot_to_alternative_or_halts_if_none() {
        let planner = ValuePerStepPlanner::default();
        let current = mk_candidate(
            "saturated.acme.example",
            "h_cur",
            ProbeAction::ArtifactDiff,
            0.60,
            1.2,
            1.0,
            5_000.0,
            0.10,
            1.0,
        );
        let rarer_alt = mk_candidate(
            "stg-graphql.acme.example:9443",
            "h_alt",
            ProbeAction::GraphqlBoundaryCheck,
            0.10,
            1.0,
            1.0,
            2_500.0,
            0.05,
            2.4,
        );
        let stads_stop = StoppingDecision::OptimalStop {
            coverage_hat: 0.99,
            p_new: 0.04,
            saved_pod_secs: 60.0,
            reason: "consecutive_zero_novelty".into(),
        };

        // With viable alternative: pivots away from STADS-stopped current target
        let pivot_plan = planner.plan_with_stopping_decision(
            &[current.clone(), rarer_alt],
            6,
            5.0,
            Some("saturated.acme.example"),
            Some(&stads_stop),
        );
        match pivot_plan.decision {
            StepPlanDecision::PivotToRarerCorner {
                candidate,
                from_target_id,
                ..
            } => {
                assert_eq!(candidate.target_id, "stg-graphql.acme.example:9443");
                assert_eq!(from_target_id.as_deref(), Some("saturated.acme.example"));
            }
            other => panic!("expected PivotToRarerCorner on STADS stop, got {other:?}"),
        }

        // Without any alternative: halts cleanly with OptimalStop("stads_optimal_stop")
        let stop_plan = planner.plan_with_stopping_decision(
            &[current],
            6,
            5.0,
            Some("saturated.acme.example"),
            Some(&stads_stop),
        );
        assert!(matches!(
            stop_plan.decision,
            StepPlanDecision::OptimalStop { ref reason, .. } if reason == "stads_optimal_stop"
        ));
    }

    #[test]
    fn composes_with_hypothesis_valuation_breakdown_rarity_and_whittle() {
        let scorer = EvScorer::default();
        let mut rarity_engine = RarityExplorationEngine::default();
        let common_prof = RarityFeatureProfile {
            asset_kind: AssetKindBucket::ApexDomain,
            port: Some(443),
            tech_stack: vec!["wordpress".into()],
            endpoint_archetypes: vec!["static_web".into()],
            subdomain_pattern: "www_apex".into(),
            cwe_families: vec!["CWE-79".into()],
            crowding_density: 15.0,
        };
        for _ in 0..50 {
            rarity_engine.observe_profile(&common_prof);
        }

        let rare_prof = RarityFeatureProfile {
            asset_kind: AssetKindBucket::UrlPrefix,
            port: Some(50051),
            tech_stack: vec!["hasura".into()],
            endpoint_archetypes: vec!["/grpc".into(), "/graphql".into()],
            subdomain_pattern: "staging_dev_uat".into(),
            cwe_families: vec!["CWE-444".into()],
            crowding_density: 0.5,
        };
        let rare_assess = rarity_engine.assess(&rare_prof);

        let program = ProgramMetrics {
            program_id: "hackerone:fintech".into(),
            offers_bounty: true,
            is_private: true,
            safe_harbor: SafeHarborTier::Full,
            payout_table: PayoutTable {
                low: Some((500, 1_000)),
                medium: Some((2_500, 5_000)),
                high: Some((8_000, 15_000)),
                critical: Some((20_000, 40_000)),
            },
            max_rps: 8.0,
            ..ProgramMetrics::default()
        };
        let asset = AssetObservables {
            asset_id: "stg-grpc.fintech.example".into(),
            has_api_or_graphql: true,
            is_admin_or_staging: true,
            ..AssetObservables::default()
        };
        let bd = scorer.score(
            &program,
            &asset,
            &[],
            Stage::TargetedDetection,
            1_700_000_000,
        );
        let v_net = net_payout_from_breakdown(&bd, &rare_assess, 1.8);
        assert!(v_net > bd.v_prog);

        let hyp = Hypothesis::new(
            "hackerone:fintech",
            "stg-grpc.fintech.example",
            "CWE-444",
            0.55,
            8,
        );
        let cand = StepCandidate::from_hypothesis(
            &hyp,
            ProbeAction::GraphqlBoundaryCheck,
            default_action_info_gain(ProbeAction::GraphqlBoundaryCheck),
            v_net,
            0.05,
            rare_assess.rarity_multiplier,
        );
        let planner = ValuePerStepPlanner::default();
        let plan = planner.plan(&[cand], u32::from(hyp.probe_budget_remaining), 25.0);
        assert!(matches!(
            plan.decision,
            StepPlanDecision::ExecuteBestAction { .. }
        ));
        assert!(plan.ranked[0].value_per_step_usd > 25.0);

        // Zero EV breakdown (e.g. strict-cash VDP) yields exact 0.0 net payout
        let mut zero_bd = bd;
        zero_bd.ev_per_pod_sec = 0.0;
        assert_eq!(net_payout_from_breakdown(&zero_bd, &rare_assess, 2.5), 0.0);
    }

    #[test]
    fn deterministic_tie_breaking_and_serde_roundtrip() {
        let planner = ValuePerStepPlanner::default();
        let c1 = mk_candidate(
            "b.example",
            "h2",
            ProbeAction::AuthzDiffCheck,
            0.0,
            0.5,
            1.0,
            1_000.0,
            0.1,
            1.5,
        );
        let c2 = mk_candidate(
            "a.example",
            "h1",
            ProbeAction::AuthzDiffCheck,
            0.0,
            0.5,
            1.0,
            1_000.0,
            0.1,
            1.5,
        );
        let p1 = planner.plan(&[c1.clone(), c2.clone()], 5, 1.0);
        let p2 = planner.plan(&[c2, c1], 5, 1.0);
        assert_eq!(p1, p2);
        assert_eq!(p1.ranked[0].target_id, "a.example");

        let json = serde_json::to_string(&p1).expect("serialize StepPlan");
        let parsed: StepPlan = serde_json::from_str(&json).expect("deserialize StepPlan");
        assert_eq!(p1, parsed);
    }

    #[test]
    fn erfcx_and_normal_cdf_accuracy_across_full_domain() {
        assert!((standard_normal_cdf(0.0) - 0.5).abs() < 1e-6);
        assert!((standard_normal_cdf(1.959_964) - 0.975).abs() < 1e-4);
        assert!((standard_normal_cdf(-1.959_964) - 0.025).abs() < 1e-4);
        assert!((standard_normal_cdf(10.0) - 1.0).abs() < 1e-12);
        assert!(standard_normal_cdf(-10.0) < 1e-12);
        assert_eq!(standard_normal_cdf(f64::INFINITY), 1.0);
        assert_eq!(standard_normal_cdf(f64::NEG_INFINITY), 0.0);
        assert!((erfcx_nonneg(0.0) - 1.0).abs() < 1e-6);
        assert!((erfcx_nonneg(4.0) - 0.136_999_5).abs() < 1e-5);
        assert!(erfcx_nonneg(1e6).is_finite() && erfcx_nonneg(1e6) >= 0.0);
    }

    #[test]
    fn default_action_tables_cover_all_12_probe_actions_with_positive_values() {
        let all = [
            ProbeAction::PassiveInspect,
            ProbeAction::HttpFingerprint,
            ProbeAction::ArtifactDiff,
            ProbeAction::SafeParamProbe,
            ProbeAction::CorsOriginCheck,
            ProbeAction::RedirectCanaryCheck,
            ProbeAction::AuthzDiffCheck,
            ProbeAction::JwtOauthCheck,
            ProbeAction::TakeoverAudit,
            ProbeAction::GraphqlBoundaryCheck,
            ProbeAction::TargetedNuclei,
            ProbeAction::WhiteboxStaticBridge,
        ];
        for act in all {
            assert!(default_action_step_cost(act) > 0.0);
            assert!(default_action_info_gain(act) > 0.0);
        }
    }

    #[test]
    fn full_collision_probability_yields_zero_vos_and_optimal_stop() {
        let planner = ValuePerStepPlanner::default();
        let collided = mk_candidate(
            "dupe.acme.example",
            "h_dupe",
            ProbeAction::AuthzDiffCheck,
            0.80,
            1.20,
            1.0,
            10_000.0,
            1.0, // 100% collided
            1.0,
        );
        let plan = planner.plan(&[collided], 6, 0.0);
        assert_eq!(plan.ranked[0].collision_survival, 0.0);
        assert_eq!(plan.ranked[0].value_per_step_usd, 0.0);
        assert!(matches!(
            plan.decision,
            StepPlanDecision::OptimalStop { ref reason, .. } if reason == "vos_below_shadow_price"
        ));
    }

    #[test]
    fn lower_step_cost_scales_vos_inversely_and_wins_ranking() {
        let planner = ValuePerStepPlanner::default();
        let expensive = mk_candidate(
            "a.example",
            "h_exp",
            ProbeAction::TargetedNuclei,
            0.30,
            1.0,
            2.5,
            3_000.0,
            0.10,
            1.0,
        );
        let cheap = mk_candidate(
            "b.example",
            "h_cheap",
            ProbeAction::CorsOriginCheck,
            0.30,
            1.0,
            0.5,
            3_000.0,
            0.10,
            1.0,
        );
        let plan = planner.plan(&[expensive, cheap], 6, 1.0);
        assert_eq!(plan.ranked[0].hypothesis_id, "h_cheap");
        let ratio = plan.ranked[0].value_per_step_usd / plan.ranked[1].value_per_step_usd;
        assert!((ratio - 5.0).abs() < 1e-9);
    }

    #[test]
    fn custom_corroboration_threshold_updates_steps_reachability_and_vos() {
        let strict_cfg = StepPlannerConfig {
            corroboration_log_odds_threshold: logit(0.95),
            ..StepPlannerConfig::default()
        };
        let lenient_cfg = StepPlannerConfig {
            corroboration_log_odds_threshold: logit(0.60),
            ..StepPlannerConfig::default()
        };
        let strict_planner = ValuePerStepPlanner::new(strict_cfg);
        let lenient_planner = ValuePerStepPlanner::new(lenient_cfg);

        let cand = mk_candidate(
            "api.example",
            "h1",
            ProbeAction::AuthzDiffCheck,
            0.20,
            0.70,
            1.0,
            4_000.0,
            0.05,
            1.0,
        );
        let r_strict = strict_planner.evaluate_candidate(&cand, 4, None);
        let r_lenient = lenient_planner.evaluate_candidate(&cand, 4, None);

        assert!(r_strict.expected_remaining_steps > r_lenient.expected_remaining_steps);
        assert!(r_strict.reachability_prob < r_lenient.reachability_prob);
        assert!(r_strict.value_per_step_usd < r_lenient.value_per_step_usd);
    }

    #[test]
    fn current_target_override_triggers_pivot_without_mutating_candidate_flags() {
        let planner = ValuePerStepPlanner::default();
        let cur = mk_candidate(
            "www.acme.example",
            "h_cur",
            ProbeAction::HttpFingerprint,
            0.10,
            0.80,
            1.0,
            1_000.0,
            0.20,
            1.0,
        );
        let rare = mk_candidate(
            "stg-grpc.acme.example:50051",
            "h_rare",
            ProbeAction::GraphqlBoundaryCheck,
            0.40,
            1.10,
            1.0,
            4_000.0,
            0.05,
            3.0,
        );
        let plan = planner.plan_with_current_target(&[cur, rare], 6, 5.0, Some("www.acme.example"));
        match plan.decision {
            StepPlanDecision::PivotToRarerCorner {
                candidate,
                from_target_id,
                ..
            } => {
                assert_eq!(candidate.target_id, "stg-grpc.acme.example:50051");
                assert_eq!(from_target_id.as_deref(), Some("www.acme.example"));
            }
            other => panic!("expected PivotToRarerCorner, got {other:?}"),
        }
    }

    #[test]
    fn staying_on_best_current_target_emits_execute_best_action_not_pivot() {
        let planner = ValuePerStepPlanner::default();
        let mut cur_rare = mk_candidate(
            "stg-grpc.acme.example:50051",
            "h_cur",
            ProbeAction::GraphqlBoundaryCheck,
            0.70,
            1.20,
            1.0,
            6_000.0,
            0.02,
            3.2,
        );
        cur_rare.is_current_target = true;

        let alt = mk_candidate(
            "www.acme.example",
            "h_alt",
            ProbeAction::HttpFingerprint,
            0.0,
            0.50,
            1.0,
            800.0,
            0.50,
            1.0,
        );

        let plan = planner.plan(&[cur_rare, alt], 6, 10.0);
        match plan.decision {
            StepPlanDecision::ExecuteBestAction { candidate, .. } => {
                assert_eq!(candidate.target_id, "stg-grpc.acme.example:50051");
            }
            other => panic!("expected ExecuteBestAction, got {other:?}"),
        }
    }

    #[test]
    fn zero_info_gain_below_vs_above_corroboration_threshold() {
        let l_star = default_corroboration_log_odds();
        // Below threshold with 0 info gain => cannot reach corroboration
        assert_eq!(wald_reachability_probability(0.0, l_star, 0.0, 10), 0.0);

        // Already at/above threshold with 0 extra info gain => 1 confirmation step suffices
        let p_above = wald_reachability_probability(l_star + 0.5, l_star, 0.0, 1);
        assert!((p_above - sigmoid(l_star + 0.5)).abs() < 1e-12);
        assert_eq!(
            expected_remaining_steps(l_star + 0.5, l_star, 0.0, 0.05),
            1.0
        );
    }

    #[test]
    fn non_finite_shadow_price_and_bad_config_are_sanitized_safely() {
        let bad_cfg = StepPlannerConfig {
            corroboration_log_odds_threshold: f64::NAN,
            min_info_gain_floor: -1.0,
            shadow_price_stop_multiplier: f64::NAN,
            min_vos_floor_usd_per_step: f64::NEG_INFINITY,
            pivot_min_rarity_multiplier: 99.0,
            pivot_collision_threshold: f64::INFINITY,
        };
        let planner = ValuePerStepPlanner::new(bad_cfg);
        assert!(
            (planner.config().corroboration_log_odds_threshold - default_corroboration_log_odds())
                .abs()
                < 1e-12
        );
        assert!(planner.config().min_info_gain_floor > 0.0);

        let cand = mk_candidate(
            "ok.example",
            "h_ok",
            ProbeAction::AuthzDiffCheck,
            0.4,
            1.0,
            1.0,
            2_000.0,
            0.1,
            1.5,
        );
        let plan_nan = planner.plan(std::slice::from_ref(&cand), 5, f64::NAN);
        let plan_neg = planner.plan(std::slice::from_ref(&cand), 5, -50.0);
        assert!(matches!(
            plan_nan.decision,
            StepPlanDecision::ExecuteBestAction { .. }
        ));
        assert!(matches!(
            plan_neg.decision,
            StepPlanDecision::ExecuteBestAction { .. }
        ));
        assert!(plan_nan.shadow_price_threshold_usd_per_step.is_finite());
    }

    #[test]
    fn logit_handles_boundary_and_non_finite_probabilities() {
        assert_eq!(logit(f64::NAN), 0.0);
        assert_eq!(logit(f64::INFINITY), 0.0);
        assert!((logit(0.5)).abs() < 1e-12);
        assert!((logit(0.75) - 3.0_f64.ln()).abs() < 1e-12);
        assert!(logit(0.0).is_finite() && logit(0.0) >= MIN_LOG_ODDS);
        assert!(logit(1.0).is_finite() && logit(1.0) <= MAX_LOG_ODDS);
    }

    proptest! {
        #[test]
        fn prop_vos_monotone_in_payout_and_anti_monotone_in_collision_and_step_cost(
            log_odds in -3.0_f64..2.0_f64,
            delta_l in 0.1_f64..3.0_f64,
            budget in 1_u32..16_u32,
            v_lo in 100.0_f64..5_000.0_f64,
            v_extra in 1.0_f64..5_000.0_f64,
            c_lo in 0.2_f64..2.0_f64,
            c_extra in 0.1_f64..3.0_f64,
            coll_lo in 0.0_f64..0.5_f64,
            coll_extra in 0.01_f64..0.49_f64,
        ) {
            let planner = ValuePerStepPlanner::default();
            let base = mk_candidate(
                "t.example",
                "h1",
                ProbeAction::AuthzDiffCheck,
                log_odds,
                delta_l,
                c_lo,
                v_lo,
                coll_lo,
                1.0,
            );
            let higher_payout = StepCandidate {
                expected_net_payout_usd: v_lo + v_extra,
                ..base.clone()
            };
            let higher_cost = StepCandidate {
                step_cost: c_lo + c_extra,
                ..base.clone()
            };
            let higher_coll = StepCandidate {
                collision_prob: coll_lo + coll_extra,
                ..base.clone()
            };

            let r_base = planner.evaluate_candidate(&base, budget, None);
            let r_pay = planner.evaluate_candidate(&higher_payout, budget, None);
            let r_cost = planner.evaluate_candidate(&higher_cost, budget, None);
            let r_coll = planner.evaluate_candidate(&higher_coll, budget, None);

            prop_assert!(r_pay.value_per_step_usd >= r_base.value_per_step_usd);
            prop_assert!(r_cost.value_per_step_usd <= r_base.value_per_step_usd);
            prop_assert!(r_coll.value_per_step_usd <= r_base.value_per_step_usd);
        }
        #[test]
        fn prop_step_planner_never_produces_nan_or_inf_on_extreme_inputs(
            log_odds in prop_oneof![
                Just(f64::NAN),
                Just(f64::INFINITY),
                Just(f64::NEG_INFINITY),
                -100.0_f64..100.0_f64,
            ],
            delta_l in prop_oneof![
                Just(f64::NAN),
                Just(f64::INFINITY),
                Just(f64::NEG_INFINITY),
                -50.0_f64..50.0_f64,
            ],
            step_cost in prop_oneof![
                Just(f64::NAN),
                Just(f64::INFINITY),
                Just(0.0),
                -10.0_f64..1e5_f64,
            ],
            v_net in prop_oneof![
                Just(f64::NAN),
                Just(f64::INFINITY),
                Just(f64::NEG_INFINITY),
                -1e6_f64..1e9_f64,
            ],
            collision in prop_oneof![
                Just(f64::NAN),
                Just(f64::INFINITY),
                Just(f64::NEG_INFINITY),
                -5.0_f64..5.0_f64,
            ],
            rarity in prop_oneof![
                Just(f64::NAN),
                Just(f64::INFINITY),
                -5.0_f64..10.0_f64,
            ],
            shadow in prop_oneof![
                Just(f64::NAN),
                Just(f64::INFINITY),
                Just(f64::NEG_INFINITY),
                -100.0_f64..1e6_f64,
            ],
            budget in 0_u32..64_u32,
        ) {
            let planner = ValuePerStepPlanner::default();
            let c = StepCandidate {
                target_id: "prop.example".into(),
                hypothesis_id: "hyp_prop".into(),
                candidate_action: ProbeAction::AuthzDiffCheck,
                current_log_odds: log_odds,
                expected_info_gain_delta_l: delta_l,
                step_cost,
                expected_net_payout_usd: v_net,
                collision_prob: collision,
                rarity_multiplier: rarity,
                is_current_target: false,
            };
            let plan = planner.plan(&[c], budget, shadow);
            prop_assert_eq!(plan.ranked.len(), 1);
            let r = &plan.ranked[0];
            prop_assert!(r.current_log_odds.is_finite());
            prop_assert!(r.current_belief_prob.is_finite() && (0.0..=1.0).contains(&r.current_belief_prob));
            prop_assert!(r.log_odds_gap.is_finite() && r.log_odds_gap >= 0.0);
            prop_assert!(r.expected_remaining_steps.is_finite() && r.expected_remaining_steps >= 1.0);
            prop_assert!(r.step_cost.is_finite() && r.step_cost > 0.0);
            prop_assert!(r.collision_prob.is_finite() && (0.0..=1.0).contains(&r.collision_prob));
            prop_assert!(r.collision_survival.is_finite() && (0.0..=1.0).contains(&r.collision_survival));
            prop_assert!(r.rarity_multiplier.is_finite() && (1.0..=4.0).contains(&r.rarity_multiplier));
            prop_assert!(r.reachability_prob.is_finite() && (0.0..=1.0).contains(&r.reachability_prob));
            prop_assert!(r.value_per_step_usd.is_finite() && r.value_per_step_usd >= 0.0);

            if budget == 0 {
                prop_assert_eq!(r.reachability_prob, 0.0);
                prop_assert_eq!(r.value_per_step_usd, 0.0);
                let is_stop = matches!(plan.decision, StepPlanDecision::OptimalStop { .. });
                prop_assert!(is_stop, "expected OptimalStop when budget == 0");
            }
            if !v_net.is_finite() || v_net <= 0.0 {
                prop_assert_eq!(r.value_per_step_usd, 0.0);
                let is_stop = matches!(plan.decision, StepPlanDecision::OptimalStop { .. });
                prop_assert!(is_stop, "expected OptimalStop when v_net <= 0 or non-finite");
            }
        }

        #[test]
        fn prop_compose_net_payout_preserves_zero_and_finiteness(
            v_prog in prop_oneof![Just(f64::NAN), Just(0.0), -10.0_f64..1e7_f64],
            s_unique in prop_oneof![Just(f64::NAN), -1.0_f64..2.0_f64],
            m_rarity in prop_oneof![Just(f64::NAN), -2.0_f64..10.0_f64],
            m_whittle in prop_oneof![Just(f64::NAN), -2.0_f64..10.0_f64],
        ) {
            let v = compose_net_payout_usd(v_prog, s_unique, m_rarity, m_whittle);
            prop_assert!(v.is_finite() && v >= 0.0);
            if !v_prog.is_finite() || v_prog <= 0.0 {
                prop_assert_eq!(v, 0.0);
            }
        }
    }

    #[test]
    fn net_payout_from_breakdown_with_competition_never_double_counts_survival_or_liquidity() {
        use crate::competition::{CompetitionEngine, CompetitionRaceInput};
        use crate::ev::EvScorer;
        use crate::rarity::{RarityExplorationEngine, RarityFeatureProfile};
        use crate::whittle::AssetKindBucket;
        use lodestone_core::{
            AssetObservables, PayoutTable, ProgramMetrics, SafeHarborTier, Stage, ValuationScorer,
        };

        let scorer = EvScorer::default();
        let program = ProgramMetrics {
            program_id: "hackerone:nodouble".into(),
            offers_bounty: true,
            is_private: false,
            safe_harbor: SafeHarborTier::Full,
            payout_table: PayoutTable {
                low: Some((500, 1_000)),
                medium: Some((2_000, 5_000)),
                high: Some((7_500, 15_000)),
                critical: Some((20_000, 50_000)),
            },
            historical_severity_counts: [5, 10, 6, 2],
            resolved_count: 23,
            na_informative_count: 4,
            active_hunters: 30,
            program_age_days: 120.0,
            in_scope_asset_count: 10,
            median_triage_hours: Some(24.0),
            median_bounty_hours: Some(120.0),
            max_rps: 8.0,
        };
        let asset = AssetObservables::default();
        let now = 1_700_200_000_i64;
        let comp = CompetitionEngine::default().evaluate(
            &program,
            &CompetitionRaceInput {
                delta_age_hours: 12.0,
                investigation_lead_hours: 4.0,
                chaos_subdomain_count: 1_000,
                rarity_multiplier: 1.5,
                stale_queue_age_hours: Some(24.0),
                now_unix: now,
            },
        );
        let rarity = RarityExplorationEngine::default().assess(&RarityFeatureProfile {
            asset_kind: AssetKindBucket::UrlPrefix,
            ..RarityFeatureProfile::default()
        });

        let bd_base = scorer.score(&program, &asset, &[], Stage::TargetedDetection, now);
        let bd_comp = scorer.score_with_competition(
            &program,
            &asset,
            &[],
            Stage::TargetedDetection,
            now,
            &comp,
        );

        let v_from_base = net_payout_from_breakdown_with_competition(&bd_base, &rarity, 1.4, &comp);
        let v_from_comp = net_payout_from_breakdown_with_competition(&bd_comp, &rarity, 1.4, &comp);

        assert!(v_from_base > 0.0);
        assert!(
            (v_from_base - v_from_comp).abs() < 1e-12,
            "must match identically without squaring survival/liquidity: base={v_from_base}, comp={v_from_comp}"
        );
    }
}
