//! Safe Anytime-Valid Inference (SAVI): ONS Betting-Score e-Process, Fleet-Wide e-BH FDR
//! Controller, and Passive Target-Stress Compliance Martingale (`e_value`).
//!
//! Grounded in Grünwald, de Heide & Koolen (*JRSS-B* 2024, "Safe Testing"), Waudby-Smith &
//! Ramdas (*JRSS-B* 2024, "Estimating Means of Bounded Random Variables by Betting"), Wang &
//! Ramdas (*Annals of Statistics* 2022, "False Discovery Rate Control with e-Values"), and
//! Ville's Inequality (1939).
//!
//! Three `O(1)` pure-safe-Rust statistical engines (`< 100 ns/probe`, zero new dependencies):
//! - [`HypothesisEProcess`]: nonnegative Online-Newton-Step (ONS) betting-score test martingale
//!   (`E_0 = 1`, `E_{H0}[e_t | F_{t-1}] <= 1`). By Ville's inequality,
//!   `P_{H0}(exists t >= 1 : E_t >= 1/alpha) <= alpha` holds at **every** arbitrary stopping
//!   time — immune to adaptive peeking, live operator steering, or pod preemption. Gates entry
//!   into `AwaitingOracle` (mandatory `3x+1` `BlindOracleVerifier`) and early futility pruning.
//! - [`FleetEbhController`]: Wang-Ramdas e-BH procedure over `M` concurrent hypotheses across
//!   programs, returning an [`FdrCertificate`] guaranteeing finite-sample `FDR <= alpha_fdr`
//!   under **arbitrary unknown correlation** between endpoints and subdomains.
//! - [`ComplianceStressMartingale`]: Ville-bounded e-process monitoring passive per-origin
//!   `429`/`5xx`/latency streams to emit calibrated throttle advisories for `BehavioralGatekeeper`
//!   with provably bounded false-pause probability.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::ev::{sanitize_nonneg, sanitize_pos, sanitize_range};

/// ONS exp-concavity step constant `2 / (2 - ln 3) ~= 2.218824`.
const ONS_STEP_COEFF: f64 = 2.0 / (2.0 - 1.098_612_288_668_109_8);

/// Symmetric numerical log-wealth clamp preventing IEEE-754 exp overflow/underflow.
const MAX_ABS_LOG_E: f64 = 500.0;

/// Default maximum number of origins tracked by [`ComplianceStressMartingale`].
pub const DEFAULT_MAX_TRACKED_ORIGINS: usize = 4_096;

/// Configuration for [`HypothesisEProcess`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(from = "RawEProcessConfig")]
pub struct EProcessConfig {
    /// Null hypothesis upper-bound mean `mu_0 in [0.05, 0.90]` on bounded evidence scores `X_t in [0, 1]`
    /// (default `0.50`, corresponding to neutral likelihood ratio `LR == 1.0`).
    pub null_mean_mu0: f64,
    /// Minimum alternative hypothesis mean `mu_alt in (mu_0, 0.98]` used by the dual futility
    /// martingale to test early futility (`H_1: E[X] >= mu_alt` vs benign null, default `0.65`).
    #[serde(default = "default_alt_mean_mu1")]
    pub alt_mean_mu1: f64,
    /// Target anytime-valid Type-I error bound `alpha in [1e-6, 0.50]` (default `0.05` => `E_t >= 20`).
    pub alpha_type1: f64,
    /// Futility pruning Type-II bound `beta_futility in [1e-4, 0.80]` (default `0.15`): prunes
    /// strictly when the dual futility test martingale crosses `E_null >= 1 / beta_futility`,
    /// guaranteeing Ville's anytime-valid premature-discard bound `P_{H1}(prune) <= beta_futility`.
    pub futility_e_floor: f64,
    /// Minimum sequential observations before early futility pruning activates (default `4`).
    pub min_steps_for_futility: u32,
    /// Maximum safety cap on ONS bet fraction as a share of `1 / mu_0` in `(0.05, 0.75]` (default `0.50`).
    pub max_bet_safety_share: f64,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default)]
struct RawEProcessConfig {
    null_mean_mu0: f64,
    alt_mean_mu1: f64,
    alpha_type1: f64,
    futility_e_floor: f64,
    min_steps_for_futility: u32,
    max_bet_safety_share: f64,
}

impl Default for RawEProcessConfig {
    fn default() -> Self {
        let d = EProcessConfig::default();
        Self {
            null_mean_mu0: d.null_mean_mu0,
            alt_mean_mu1: d.alt_mean_mu1,
            alpha_type1: d.alpha_type1,
            futility_e_floor: d.futility_e_floor,
            min_steps_for_futility: d.min_steps_for_futility,
            max_bet_safety_share: d.max_bet_safety_share,
        }
    }
}

impl From<RawEProcessConfig> for EProcessConfig {
    fn from(raw: RawEProcessConfig) -> Self {
        Self {
            null_mean_mu0: raw.null_mean_mu0,
            alt_mean_mu1: raw.alt_mean_mu1,
            alpha_type1: raw.alpha_type1,
            futility_e_floor: raw.futility_e_floor,
            min_steps_for_futility: raw.min_steps_for_futility,
            max_bet_safety_share: raw.max_bet_safety_share,
        }
        .sanitized()
    }
}

const fn default_alt_mean_mu1() -> f64 {
    0.65
}

impl Default for EProcessConfig {
    fn default() -> Self {
        Self {
            null_mean_mu0: 0.50,
            alt_mean_mu1: default_alt_mean_mu1(),
            alpha_type1: 0.05,
            futility_e_floor: 0.15,
            min_steps_for_futility: 4,
            max_bet_safety_share: 0.50,
        }
    }
}

impl EProcessConfig {
    /// Returns a sanitized copy with strictly valid finite bounds.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let mu0 = sanitize_range(self.null_mean_mu0, 0.05, 0.90, 0.50);
        let mu1 = sanitize_range(self.alt_mean_mu1, mu0 + 0.05, 0.98, (mu0 + 0.15).min(0.95));
        Self {
            null_mean_mu0: mu0,
            alt_mean_mu1: mu1,
            alpha_type1: sanitize_range(self.alpha_type1, 1e-6, 0.50, 0.05),
            futility_e_floor: sanitize_range(self.futility_e_floor, 1e-4, 0.80, 0.15),
            min_steps_for_futility: self.min_steps_for_futility.clamp(1, 1_000),
            max_bet_safety_share: sanitize_range(self.max_bet_safety_share, 0.05, 0.75, 0.50),
        }
    }

    /// Returns the Ville rejection threshold `1 / alpha_type1`.
    #[must_use]
    pub fn ville_threshold(self) -> f64 {
        let cfg = self.sanitized();
        1.0 / cfg.alpha_type1
    }

    /// Returns the dual futility Ville threshold `1 / futility_e_floor`.
    #[must_use]
    pub fn futility_ville_threshold(self) -> f64 {
        let cfg = self.sanitized();
        1.0 / cfg.futility_e_floor
    }

    /// Returns the strict upper bound `lambda_max = max_bet_safety_share / mu_0`, guaranteeing
    /// `1 + lambda * (X - mu_0) >= 1 - max_bet_safety_share > 0` for all `X in [0, 1]`.
    #[must_use]
    pub fn max_bet_lambda(self) -> f64 {
        let cfg = self.sanitized();
        cfg.max_bet_safety_share / cfg.null_mean_mu0
    }

    /// Returns the strict upper bound on the dual futility ONS bet fraction `max_bet_safety_share / (1 - mu_alt)`.
    #[must_use]
    pub fn max_futility_bet_lambda(self) -> f64 {
        let cfg = self.sanitized();
        cfg.max_bet_safety_share / (1.0 - cfg.alt_mean_mu1)
    }
}

/// Anytime-valid sequential gating decision emitted by [`HypothesisEProcess`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum EProcessDecision {
    /// Test martingale crossed Ville's threshold `1 / alpha`; ready to enter mandatory `AwaitingOracle`
    /// verification (never bypasses deterministic `OracleProofReceipt`).
    ReadyForOracle {
        /// Current e-value `E_t >= 1 / alpha`.
        e_value: f64,
        /// Running maximum `sup_{s <= t} E_s`.
        max_e_value: f64,
        /// Ville threshold `1 / alpha`.
        ville_threshold: f64,
        /// Anytime-valid implied p-value upper bound `min(1, 1 / max_e_value)`.
        anytime_p_upper_bound: f64,
        /// Observations recorded so far.
        steps: u32,
    },
    /// Dual futility martingale crossed `1 / futility_e_floor` after `min_steps_for_futility`;
    /// prune hypothesis early with Ville-bounded premature-discard probability `<= futility_e_floor`.
    FutilityPrune {
        /// Current primary e-value `E_t`.
        e_value: f64,
        /// Configured futility Type-II error bound `futility_e_floor`.
        futility_floor: f64,
        /// Observations recorded so far.
        steps: u32,
    },
    /// Insufficient evidence to trigger oracle or futility prune; continue bounded safe probing.
    ContinueProbing {
        /// Current e-value `E_t`.
        e_value: f64,
        /// Next predictable ONS betting fraction `lambda_{t+1}`.
        next_bet_lambda: f64,
        /// Normalized log-progress toward Ville threshold in `[0.0, 1.0)`.
        progress_to_oracle: f64,
        /// Observations recorded so far.
        steps: u32,
    },
}

/// Per-hypothesis Dual ONS Betting-Score Test Martingale (`O(1)` memory & `< 40 ns/probe`).
///
/// Tracks BOTH the primary discovery martingale (`E_t` against `H_0: E[X] <= mu_0`) and the
/// dual futility martingale (`E_null` against `H_1: E[X] >= mu_alt`), providing simultaneous
/// Ville-bounded Type-I false-oracle (`<= alpha_type1`) and Type-II false-futility
/// (`<= futility_e_floor`) guarantees at arbitrary adaptive stopping times.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "RawHypothesisEProcess")]
pub struct HypothesisEProcess {
    config: EProcessConfig,
    /// Accumulated primary log wealth `ln(E_t)` clamped to `[-500, 500]`.
    log_e_value: f64,
    /// Running supremum `max_{0 <= s <= t} ln(E_s)` for Ville stopped-martingale tracking.
    max_log_e_value: f64,
    /// Predictable primary ONS bet fraction `lambda_t in [0, lambda_max]` for the NEXT observation.
    next_bet_lambda: f64,
    /// Primary ONS cumulative squared gradient normalizer `A_t >= 1.0`.
    ons_grad_sq_sum: f64,
    /// Accumulated dual futility log wealth `ln(E_null)` testing `H_1: E[X] >= mu_alt`.
    #[serde(default)]
    futility_log_e_value: f64,
    /// Running supremum `max_{0 <= s <= t} ln(E_null,s)`.
    #[serde(default)]
    max_futility_log_e_value: f64,
    /// Predictable dual futility ONS bet fraction for the NEXT observation.
    #[serde(default)]
    futility_next_bet_lambda: f64,
    /// Dual futility ONS cumulative squared gradient normalizer `>= 1.0`.
    #[serde(default = "default_one")]
    futility_ons_grad_sq_sum: f64,
    /// Total observations ingested.
    steps: u32,
    /// Running empirical mean of observed bounded evidence scores `X_t in [0, 1]`.
    mean_score: f64,
    /// Precomputed `1.0 / alpha_type1`.
    #[serde(skip)]
    cached_ville_threshold: f64,
    /// Precomputed `ln(1.0 / alpha_type1).max(1e-6)`.
    #[serde(skip)]
    cached_log_ville_threshold: f64,
    /// Precomputed `ln(1.0 / futility_e_floor)`.
    #[serde(skip)]
    cached_log_futility_threshold: f64,
    /// Precomputed `max_bet_safety_share / null_mean_mu0`.
    #[serde(skip)]
    cached_max_bet_lambda: f64,
    /// Precomputed `max_bet_safety_share / (1.0 - alt_mean_mu1)`.
    #[serde(skip)]
    cached_max_futility_bet_lambda: f64,
    /// Precomputed `1.0 - max_bet_safety_share`.
    #[serde(skip)]
    cached_min_factor: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct RawHypothesisEProcess {
    #[serde(default)]
    config: EProcessConfig,
    #[serde(default)]
    log_e_value: f64,
    #[serde(default)]
    max_log_e_value: f64,
    #[serde(default)]
    next_bet_lambda: f64,
    #[serde(default = "default_one")]
    ons_grad_sq_sum: f64,
    #[serde(default)]
    futility_log_e_value: f64,
    #[serde(default)]
    max_futility_log_e_value: f64,
    #[serde(default)]
    futility_next_bet_lambda: f64,
    #[serde(default = "default_one")]
    futility_ons_grad_sq_sum: f64,
    #[serde(default)]
    steps: u32,
    #[serde(default)]
    mean_score: f64,
}

impl From<RawHypothesisEProcess> for HypothesisEProcess {
    fn from(raw: RawHypothesisEProcess) -> Self {
        let mut ep = Self::new(raw.config);
        ep.log_e_value = sanitize_range(raw.log_e_value, -MAX_ABS_LOG_E, MAX_ABS_LOG_E, 0.0);
        ep.max_log_e_value = sanitize_range(raw.max_log_e_value, 0.0, MAX_ABS_LOG_E, 0.0)
            .max(ep.log_e_value.max(0.0));
        ep.next_bet_lambda =
            sanitize_range(raw.next_bet_lambda, 0.0, ep.cached_max_bet_lambda, 0.0);
        ep.ons_grad_sq_sum = sanitize_range(raw.ons_grad_sq_sum, 1.0, 1e12, 1.0);
        ep.futility_log_e_value =
            sanitize_range(raw.futility_log_e_value, -MAX_ABS_LOG_E, MAX_ABS_LOG_E, 0.0);
        ep.max_futility_log_e_value =
            sanitize_range(raw.max_futility_log_e_value, 0.0, MAX_ABS_LOG_E, 0.0)
                .max(ep.futility_log_e_value.max(0.0));
        ep.futility_next_bet_lambda = sanitize_range(
            raw.futility_next_bet_lambda,
            0.0,
            ep.cached_max_futility_bet_lambda,
            0.0,
        );
        ep.futility_ons_grad_sq_sum = sanitize_range(raw.futility_ons_grad_sq_sum, 1.0, 1e12, 1.0);
        ep.steps = raw.steps;
        ep.mean_score = sanitize_range(raw.mean_score, 0.0, 1.0, 0.0);
        ep
    }
}

const fn default_one() -> f64 {
    1.0
}

impl Default for HypothesisEProcess {
    fn default() -> Self {
        Self::new(EProcessConfig::default())
    }
}

impl HypothesisEProcess {
    /// Initializes a fresh dual test martingale at `E_0 = 1.0`, `E_null,0 = 1.0`.
    #[must_use]
    pub fn new(config: EProcessConfig) -> Self {
        let cfg = config.sanitized();
        let ville_threshold = 1.0 / cfg.alpha_type1;
        let log_ville_threshold = ville_threshold.ln().max(1e-6);
        let log_futility_threshold = (1.0 / cfg.futility_e_floor).ln();
        let max_bet_lambda = cfg.max_bet_safety_share / cfg.null_mean_mu0;
        let max_futility_bet_lambda = cfg.max_bet_safety_share / (1.0 - cfg.alt_mean_mu1);
        let min_factor = 1.0 - cfg.max_bet_safety_share;
        Self {
            config: cfg,
            log_e_value: 0.0,
            max_log_e_value: 0.0,
            next_bet_lambda: 0.0,
            ons_grad_sq_sum: 1.0,
            futility_log_e_value: 0.0,
            max_futility_log_e_value: 0.0,
            futility_next_bet_lambda: 0.0,
            futility_ons_grad_sq_sum: 1.0,
            steps: 0,
            mean_score: 0.0,
            cached_ville_threshold: ville_threshold,
            cached_log_ville_threshold: log_ville_threshold,
            cached_log_futility_threshold: log_futility_threshold,
            cached_max_bet_lambda: max_bet_lambda,
            cached_max_futility_bet_lambda: max_futility_bet_lambda,
            cached_min_factor: min_factor,
        }
    }

    /// Returns the active sanitized [`EProcessConfig`].
    #[must_use]
    pub fn config(&self) -> EProcessConfig {
        self.config
    }

    /// Returns the current e-value `E_t = exp(log_e_value) > 0`.
    #[must_use]
    pub fn e_value(&self) -> f64 {
        self.log_e_value.clamp(-MAX_ABS_LOG_E, MAX_ABS_LOG_E).exp()
    }

    /// Returns the running supremum `sup_{s <= t} E_s >= 1.0` (stopped e-process).
    #[must_use]
    pub fn max_e_value(&self) -> f64 {
        self.max_log_e_value.clamp(0.0, MAX_ABS_LOG_E).exp()
    }

    /// Returns the running supremum of the dual futility martingale `sup_{s <= t} E_null,s >= 1.0`.
    #[must_use]
    pub fn max_futility_e_value(&self) -> f64 {
        self.max_futility_log_e_value
            .clamp(0.0, MAX_ABS_LOG_E)
            .exp()
    }

    /// Returns the natural log of the current e-value `ln(E_t)`.
    #[must_use]
    pub fn log_e_value(&self) -> f64 {
        self.log_e_value
    }

    /// Returns the anytime-valid p-value upper bound `min(1.0, 1.0 / max_e_value)`.
    #[must_use]
    pub fn anytime_p_upper_bound(&self) -> f64 {
        (1.0 / self.max_e_value()).clamp(0.0, 1.0)
    }

    /// Returns the predictable ONS betting fraction `lambda_{t+1}` that will be applied on the next step.
    #[must_use]
    pub fn next_bet_lambda(&self) -> f64 {
        self.next_bet_lambda
    }

    /// Returns the number of observations processed so far.
    #[must_use]
    pub fn steps(&self) -> u32 {
        self.steps
    }

    /// Returns the running mean of observed scores `X_t in [0, 1]`.
    #[must_use]
    pub fn mean_score(&self) -> f64 {
        self.mean_score
    }

    /// Ingests one bounded differential evidence score `x_t in [0, 1]` (non-finite inputs map
    /// fail-closed to `mu_0`, contributing `e_t = 1.0` with zero wealth gain) and returns the
    /// updated [`EProcessDecision`].
    pub fn observe_score(&mut self, raw_score: f64) -> EProcessDecision {
        let mu0 = self.config.null_mean_mu0;
        let x = sanitize_range(raw_score, 0.0, 1.0, mu0);
        let lambda_max = self.cached_max_bet_lambda;
        let min_factor = self.cached_min_factor;
        let lambda_t = sanitize_range(self.next_bet_lambda, 0.0, lambda_max, 0.0);

        let diff = x - mu0;
        // Strict nonnegativity invariant: 1 + lambda_t * (x - mu0) >= 1 - max_bet_safety_share >= 0.25.
        let factor = if lambda_t == 0.0 {
            1.0
        } else {
            let f = (1.0 + lambda_t * diff).max(min_factor);
            self.log_e_value = (self.log_e_value + f.ln()).clamp(-MAX_ABS_LOG_E, MAX_ABS_LOG_E);
            if self.log_e_value > self.max_log_e_value {
                self.max_log_e_value = self.log_e_value;
            }
            f
        };

        // Predictable Online Newton Step update for the NEXT step `lambda_{t+1}`:
        //   g_t = d/dlambda ln(1 + lambda * (x - mu0)) = (x - mu0) / (1 + lambda * (x - mu0))
        // Skip accumulating squared gradient on boundary-clamped no-op steps (`lambda == 0 && grad < 0`)
        // so long quiet stretches never desensitize the adaptive ONS step size while staying
        // strictly F_t-predictable.
        let grad = diff / factor;
        if lambda_t > 0.0 || grad > 0.0 {
            self.ons_grad_sq_sum = (self.ons_grad_sq_sum + grad * grad).clamp(1.0, 1e12);
        }
        let updated_lambda = lambda_t + ONS_STEP_COEFF * (grad / self.ons_grad_sq_sum);
        self.next_bet_lambda = sanitize_range(updated_lambda, 0.0, lambda_max, 0.0);

        // Dual futility martingale on Y_t = 1 - X_t with null ceiling mu_fut0 = 1 - alt_mean_mu1:
        // Under H_1 (E[X] >= alt_mean_mu1), E[Y_t] <= mu_fut0, so E_null is a valid supermartingale
        // giving Ville-bounded false-futility probability <= futility_e_floor.
        let y = 1.0 - x;
        let mu_fut0 = 1.0 - self.config.alt_mean_mu1;
        let fut_lambda_max = self.cached_max_futility_bet_lambda;
        let fut_lambda_t = sanitize_range(self.futility_next_bet_lambda, 0.0, fut_lambda_max, 0.0);
        let fut_diff = y - mu_fut0;
        let fut_factor = if fut_lambda_t == 0.0 {
            1.0
        } else {
            let f = (1.0 + fut_lambda_t * fut_diff).max(min_factor);
            self.futility_log_e_value =
                (self.futility_log_e_value + f.ln()).clamp(-MAX_ABS_LOG_E, MAX_ABS_LOG_E);
            if self.futility_log_e_value > self.max_futility_log_e_value {
                self.max_futility_log_e_value = self.futility_log_e_value;
            }
            f
        };
        let fut_grad = fut_diff / fut_factor;
        if fut_lambda_t > 0.0 || fut_grad > 0.0 {
            self.futility_ons_grad_sq_sum =
                (self.futility_ons_grad_sq_sum + fut_grad * fut_grad).clamp(1.0, 1e12);
        }
        let fut_updated =
            fut_lambda_t + ONS_STEP_COEFF * (fut_grad / self.futility_ons_grad_sq_sum);
        self.futility_next_bet_lambda = sanitize_range(fut_updated, 0.0, fut_lambda_max, 0.0);

        self.steps = self.steps.saturating_add(1);
        let n = f64::from(self.steps);
        self.mean_score += (x - self.mean_score) / n;

        self.decision()
    }

    /// Maps a positive probe likelihood ratio `LR = P(obs | H_1) / P(obs | H_0)` into a bounded
    /// score `x_t = LR / (1 + LR) in (0, 1)` (with neutral `LR = 1.0 -> 0.50`) and ingests it
    /// into the ONS betting-score martingale.
    pub fn observe_likelihood_ratio(&mut self, likelihood_ratio: f64) -> EProcessDecision {
        let lr = if likelihood_ratio.is_finite() && likelihood_ratio >= 0.0 {
            likelihood_ratio.clamp(1e-6, 1e6)
        } else {
            1.0
        };
        let score = lr / (1.0 + lr);
        self.observe_score(score)
    }

    /// Evaluates the current anytime-valid gating decision without mutating state.
    #[must_use]
    pub fn decision(&self) -> EProcessDecision {
        let e_val = if self.log_e_value == 0.0 {
            1.0
        } else {
            self.e_value()
        };

        if self.max_log_e_value >= self.cached_log_ville_threshold {
            let max_e = self.max_e_value();
            return EProcessDecision::ReadyForOracle {
                e_value: e_val,
                max_e_value: max_e,
                ville_threshold: self.cached_ville_threshold,
                anytime_p_upper_bound: (1.0 / max_e).clamp(0.0, 1.0),
                steps: self.steps,
            };
        }

        // Gate FutilityPrune STRICTLY on the valid dual futility test martingale so Ville's
        // anytime-valid Type-II bound `P_{H1}(exists t: prune) <= futility_e_floor` holds cleanly.
        if self.steps >= self.config.min_steps_for_futility
            && self.max_futility_log_e_value >= self.cached_log_futility_threshold
        {
            return EProcessDecision::FutilityPrune {
                e_value: e_val,
                futility_floor: self.config.futility_e_floor,
                steps: self.steps,
            };
        }

        let progress =
            (self.max_log_e_value / self.cached_log_ville_threshold).clamp(0.0, 0.999_999);
        EProcessDecision::ContinueProbing {
            e_value: e_val,
            next_bet_lambda: self.next_bet_lambda,
            progress_to_oracle: progress,
            steps: self.steps,
        }
    }
}

/// Input candidate submitted to [`FleetEbhController`] for fleet-wide FDR control.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FleetHypothesisEValue {
    /// Owning program identifier.
    pub program_id: String,
    /// Hypothesis identifier inside `HypothesisLedger`.
    pub hypothesis_id: String,
    /// Nonnegative e-value `E_i >= 0` (typically `HypothesisEProcess::max_e_value()` or `e_value()`).
    pub e_value: f64,
}

/// Accepted discovery certified by the Wang-Ramdas e-BH procedure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EbhDiscovery {
    /// 1-based descending rank `k` inside the e-BH order statistics.
    pub rank: usize,
    /// Owning program identifier.
    pub program_id: String,
    /// Accepted hypothesis identifier.
    pub hypothesis_id: String,
    /// Sanitized e-value `E_(k)`.
    pub e_value: f64,
    /// Implied anytime-valid p-value upper bound `min(1.0, 1.0 / E_(k))`.
    pub implied_p_upper_bound: f64,
}

/// Fleet-wide finite-sample False Discovery Rate certificate emitted by [`FleetEbhController`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FdrCertificate {
    /// Target FDR ceiling `alpha_fdr in (0, 1)`.
    pub alpha_fdr: f64,
    /// Total concurrent hypotheses `M` evaluated across the fleet.
    pub total_hypotheses: usize,
    /// Number of e-BH accepted hypotheses `k*`.
    pub discovered_count: usize,
    /// Effective e-value cutoff `M / (alpha_fdr * max(k*, 1))`.
    pub rejection_threshold_e: f64,
    /// Largest observed e-value across the batch (`0.0` if empty).
    pub max_e_value: f64,
    /// Mean sanitized e-value across the batch (`0.0` if empty).
    pub mean_e_value: f64,
    /// Provable finite-sample FDR upper bound (`<= alpha_fdr`, valid under arbitrary correlation).
    pub guaranteed_fdr_upper_bound: f64,
    /// Deterministically sorted accepted discoveries (`len == discovered_count`).
    pub selected_hypotheses: Vec<EbhDiscovery>,
}

/// Wang-Ramdas e-BH Fleet-Wide False Discovery Rate Controller (*Annals of Statistics* 2022).
///
/// Guarantees exact finite-sample `FDR <= alpha_fdr` across arbitrarily dependent endpoints,
/// subdomains, and multi-program probes without requiring independence or PRDS assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FleetEbhController {
    /// Target False Discovery Rate ceiling `alpha_fdr in [1e-4, 0.50]` (default `0.05`).
    pub alpha_fdr: f64,
}

impl Default for FleetEbhController {
    fn default() -> Self {
        Self::new(0.05)
    }
}

impl FleetEbhController {
    /// Creates a [`FleetEbhController`] with target FDR ceiling `alpha_fdr in [1e-4, 0.50]`.
    #[must_use]
    pub fn new(alpha_fdr: f64) -> Self {
        Self {
            alpha_fdr: sanitize_range(alpha_fdr, 1e-4, 0.50, 0.05),
        }
    }

    /// Evaluates the Wang-Ramdas e-BH procedure:
    /// `k* = max { k in 1..=M : E_(k) >= M / (alpha_fdr * k) }`.
    #[must_use]
    pub fn evaluate(&self, candidates: &[FleetHypothesisEValue]) -> FdrCertificate {
        let alpha = sanitize_range(self.alpha_fdr, 1e-4, 0.50, 0.05);
        let m = candidates.len();
        if m == 0 {
            return FdrCertificate {
                alpha_fdr: alpha,
                total_hypotheses: 0,
                discovered_count: 0,
                rejection_threshold_e: 1.0 / alpha,
                max_e_value: 0.0,
                mean_e_value: 0.0,
                guaranteed_fdr_upper_bound: 0.0,
                selected_hypotheses: Vec::new(),
            };
        }

        let mut sanitized: Vec<(&str, &str, f64)> = Vec::with_capacity(m);
        let mut sum_e = 0.0_f64;
        for c in candidates {
            let e = sanitize_nonneg(c.e_value, 0.0).min(1e300);
            sum_e += e;
            sanitized.push((c.program_id.as_str(), c.hypothesis_id.as_str(), e));
        }

        // Deterministic descending sort by e_value, tie-broken lexicographically by (program_id, hypothesis_id).
        sanitized.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| a.0.cmp(b.0))
                .then_with(|| a.1.cmp(b.1))
        });

        let m_f64 = m as f64;
        let mut k_star = 0_usize;
        for (idx, item) in sanitized.iter().enumerate() {
            let k = idx + 1;
            let cutoff = m_f64 / (alpha * (k as f64));
            if item.2 >= cutoff {
                k_star = k;
            }
        }

        let rejection_threshold_e = m_f64 / (alpha * (k_star.max(1) as f64));
        let max_e_value = sanitized[0].2;
        let mean_e_value = sanitize_nonneg(sum_e / m_f64, 0.0);
        let guaranteed_fdr_upper_bound = if k_star == 0 { 0.0 } else { alpha };

        let selected_hypotheses: Vec<EbhDiscovery> = sanitized
            .into_iter()
            .take(k_star)
            .enumerate()
            .map(|(idx, (pid, hid, e))| EbhDiscovery {
                rank: idx + 1,
                program_id: pid.to_owned(),
                hypothesis_id: hid.to_owned(),
                e_value: e,
                implied_p_upper_bound: if e > 0.0 { (1.0 / e).min(1.0) } else { 1.0 },
            })
            .collect();

        FdrCertificate {
            alpha_fdr: alpha,
            total_hypotheses: m,
            discovered_count: k_star,
            rejection_threshold_e,
            max_e_value,
            mean_e_value,
            guaranteed_fdr_upper_bound,
            selected_hypotheses,
        }
    }
}

/// Configuration for [`ComplianceStressMartingale`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(from = "RawComplianceMartingaleConfig")]
pub struct ComplianceMartingaleConfig {
    /// Acceptable healthy baseline stress mean `mu_healthy in [0.02, 0.40]` (default `0.08`).
    pub healthy_stress_mean: f64,
    /// Anytime-valid false-pause probability ceiling `alpha_stress in [1e-5, 0.20]` (default `0.01` => `E >= 100`).
    pub alpha_false_pause: f64,
    /// Latency inflation ratio above which mild stress begins (default `2.0x` baseline).
    pub latency_warn_ratio: f64,
    /// Latency inflation ratio at which latency stress saturates at `0.75` (default `8.0x` baseline).
    pub latency_severe_ratio: f64,
    /// EWMA smoothing factor for telemetry reporting in `(0.01, 0.90]` (default `0.15`).
    pub ewma_alpha: f64,
    /// Maximum number of distinct origins retained in memory (pod RAM cap).
    pub max_tracked_origins: usize,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default)]
struct RawComplianceMartingaleConfig {
    healthy_stress_mean: f64,
    alpha_false_pause: f64,
    latency_warn_ratio: f64,
    latency_severe_ratio: f64,
    ewma_alpha: f64,
    max_tracked_origins: usize,
}

impl Default for RawComplianceMartingaleConfig {
    fn default() -> Self {
        let d = ComplianceMartingaleConfig::default();
        Self {
            healthy_stress_mean: d.healthy_stress_mean,
            alpha_false_pause: d.alpha_false_pause,
            latency_warn_ratio: d.latency_warn_ratio,
            latency_severe_ratio: d.latency_severe_ratio,
            ewma_alpha: d.ewma_alpha,
            max_tracked_origins: d.max_tracked_origins,
        }
    }
}

impl From<RawComplianceMartingaleConfig> for ComplianceMartingaleConfig {
    fn from(raw: RawComplianceMartingaleConfig) -> Self {
        Self {
            healthy_stress_mean: raw.healthy_stress_mean,
            alpha_false_pause: raw.alpha_false_pause,
            latency_warn_ratio: raw.latency_warn_ratio,
            latency_severe_ratio: raw.latency_severe_ratio,
            ewma_alpha: raw.ewma_alpha,
            max_tracked_origins: raw.max_tracked_origins,
        }
        .sanitized()
    }
}

impl Default for ComplianceMartingaleConfig {
    fn default() -> Self {
        Self {
            healthy_stress_mean: 0.08,
            alpha_false_pause: 0.01,
            latency_warn_ratio: 2.0,
            latency_severe_ratio: 8.0,
            ewma_alpha: 0.15,
            max_tracked_origins: DEFAULT_MAX_TRACKED_ORIGINS,
        }
    }
}

impl ComplianceMartingaleConfig {
    /// Returns a sanitized copy with strictly valid finite bounds.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let warn = sanitize_pos(self.latency_warn_ratio, 2.0).clamp(1.1, 50.0);
        let severe = sanitize_pos(self.latency_severe_ratio, 8.0).clamp(warn + 0.5, 200.0);
        Self {
            healthy_stress_mean: sanitize_range(self.healthy_stress_mean, 0.02, 0.40, 0.08),
            alpha_false_pause: sanitize_range(self.alpha_false_pause, 1e-5, 0.20, 0.01),
            latency_warn_ratio: warn,
            latency_severe_ratio: severe,
            ewma_alpha: sanitize_range(self.ewma_alpha, 0.01, 0.90, 0.15),
            max_tracked_origins: self.max_tracked_origins.clamp(16, 65_536),
        }
    }
}

/// Passive target-origin stress severity classified by [`ComplianceStressMartingale`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComplianceStressLevel {
    /// Origin telemetry remains consistent with healthy baseline operation.
    Healthy,
    /// Martingale crossed the early warning threshold (`0.25 / alpha`); proactively trim RPS.
    ElevatedWarn,
    /// Martingale crossed Ville's threshold (`1.0 / alpha`); `BehavioralGatekeeper` throttle required.
    ThrottleRequired,
}

impl ComplianceStressLevel {
    /// Canonical lowercase snake_case label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::ElevatedWarn => "elevated_warn",
            Self::ThrottleRequired => "throttle_required",
        }
    }
}

/// Passive per-origin telemetry sample fed into [`ComplianceStressMartingale`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PassiveResponseTelemetry {
    /// Observed HTTP status code (`0` if connection/timeout error).
    pub status_code: u16,
    /// Observed response latency in milliseconds.
    pub latency_ms: f64,
    /// Reference baseline latency for this origin in milliseconds (`> 0`).
    pub baseline_latency_ms: f64,
}

/// Calibrated throttle advisory emitted for `BehavioralGatekeeper` & Control Plane telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComplianceThrottleAdvisory {
    /// Canonical origin key (e.g. `"https://api.example.test"`).
    pub origin_key: String,
    /// Classified stress severity.
    pub level: ComplianceStressLevel,
    /// Current compliance test-martingale e-value `E_t`.
    pub e_value: f64,
    /// Ville rejection ceiling `1 / alpha_false_pause`.
    pub ville_threshold: f64,
    /// Provable anytime-valid false-pause bound `alpha_false_pause`.
    pub alpha_false_pause: f64,
    /// Recommended multiplicative RPS scale factor in `[0.20, 1.0]`.
    pub recommended_rps_scale: f64,
    /// Total passive responses observed for this origin since last reset.
    pub observations: u64,
    /// EWMA stress indicator in `[0.0, 1.0]`.
    pub ewma_stress: f64,
    /// Concise audit rationale (`Cow::Borrowed` on healthy fast path for zero allocation).
    pub reason: Cow<'static, str>,
}

/// Canonicalizes an origin key identically across `observe_stress_score`, `advisory`, and
/// `reset_after_cooldown`.
#[inline]
fn normalize_origin_key(origin_key: &str) -> &str {
    let trimmed = origin_key.trim();
    if trimmed.is_empty() {
        "unknown_origin"
    } else {
        trimmed
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct OriginStressState {
    /// Page e-CUSUM change-point e-detector log-wealth `log(M_t) >= 0.0` (Shin, Ramdas & Rinaldo 2024).
    cusum_log_e: f64,
    /// Predictable ONS bet fraction `lambda_t in [0, lambda_max]` for the next observation.
    next_bet_lambda: f64,
    /// ONS cumulative squared gradient normalizer `A_t >= 1.0` (reset cleanly at `cusum_log_e == 0.0`).
    ons_grad_sq_sum: f64,
    ewma_stress: f64,
    observations: u64,
    last_updated_seq: u64,
}

impl OriginStressState {
    const fn new(seq: u64) -> Self {
        Self {
            cusum_log_e: 0.0,
            next_bet_lambda: 0.0,
            ons_grad_sq_sum: 1.0,
            ewma_stress: 0.0,
            observations: 0,
            last_updated_seq: seq,
        }
    }

    fn sanitized(self, lambda_max: f64) -> Self {
        Self {
            cusum_log_e: sanitize_range(self.cusum_log_e, 0.0, MAX_ABS_LOG_E, 0.0),
            next_bet_lambda: sanitize_range(self.next_bet_lambda, 0.0, lambda_max, 0.0),
            ons_grad_sq_sum: sanitize_range(self.ons_grad_sq_sum, 1.0, 1e12, 1.0),
            ewma_stress: sanitize_range(self.ewma_stress, 0.0, 1.0, 0.0),
            observations: self.observations,
            last_updated_seq: self.last_updated_seq,
        }
    }

    /// Updates the Page e-CUSUM e-detector: `M_t = max(1, M_{t-1} * e_t)` with clean regime
    /// reset whenever `M_t == 1` and `stress <= mu0`, preventing desensitization across long
    /// healthy stretches while guaranteeing Lorden/e-CUSUM ARL `>= 1 / alpha`.
    #[inline]
    fn observe_ecusum(&mut self, stress: f64, mu0: f64, lambda_max: f64, min_factor: f64) {
        let lambda_t = sanitize_range(self.next_bet_lambda, 0.0, lambda_max, 0.0);
        let diff = stress - mu0;

        // Zero-transcendental fast path when in clean pre-change baseline regime:
        // lambda_t == 0 => factor == 1 => ln(factor) == 0, and stress <= mu0 keeps state reset.
        if lambda_t == 0.0 && self.cusum_log_e <= 1e-15 && diff <= 0.0 {
            self.cusum_log_e = 0.0;
            self.next_bet_lambda = 0.0;
            self.ons_grad_sq_sum = 1.0;
            return;
        }

        let factor = if lambda_t == 0.0 {
            1.0
        } else {
            let f = (1.0 + lambda_t * diff).max(min_factor);
            // Page e-CUSUM reflection at 0.0 (`M_t >= 1.0`): prevents negative-wealth burial.
            self.cusum_log_e = (self.cusum_log_e + f.ln()).clamp(0.0, MAX_ABS_LOG_E);
            f
        };

        if self.cusum_log_e <= 1e-15 && diff <= 0.0 {
            // Back in clean pre-change baseline regime: reset ONS state so future bursts are
            // detected with full sensitivity even after 50,000+ healthy 200 OKs.
            self.cusum_log_e = 0.0;
            self.next_bet_lambda = 0.0;
            self.ons_grad_sq_sum = 1.0;
        } else {
            let grad = diff / factor;
            if lambda_t > 0.0 || grad > 0.0 {
                self.ons_grad_sq_sum = (self.ons_grad_sq_sum + grad * grad).clamp(1.0, 1e12);
            }
            let updated = lambda_t + ONS_STEP_COEFF * (grad / self.ons_grad_sq_sum);
            self.next_bet_lambda = sanitize_range(updated, 0.0, lambda_max, 0.0);
        }
    }
}

/// Ville-bounded passive target-stress compliance martingale tracker across authorized origins.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "RawComplianceStressMartingale")]
pub struct ComplianceStressMartingale {
    config: ComplianceMartingaleConfig,
    origins: BTreeMap<String, OriginStressState>,
    update_seq: u64,
    #[serde(skip)]
    lru_queue: VecDeque<(u64, String)>,
    #[serde(skip)]
    cached_ville_threshold: f64,
    #[serde(skip)]
    cached_warn_threshold: f64,
    #[serde(skip)]
    cached_log_ville_threshold: f64,
    #[serde(skip)]
    cached_log_warn_threshold: f64,
    #[serde(skip)]
    cached_lambda_max: f64,
    #[serde(skip)]
    cached_inv_latency_span: f64,
}

impl PartialEq for ComplianceStressMartingale {
    fn eq(&self, other: &Self) -> bool {
        self.config == other.config
            && self.origins == other.origins
            && self.update_seq == other.update_seq
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawComplianceStressMartingale {
    #[serde(default)]
    config: ComplianceMartingaleConfig,
    #[serde(default)]
    origins: BTreeMap<String, OriginStressState>,
    #[serde(default)]
    update_seq: u64,
}

impl From<RawComplianceStressMartingale> for ComplianceStressMartingale {
    fn from(raw: RawComplianceStressMartingale) -> Self {
        let mut tracker = Self::new(raw.config);
        let cap = tracker.config.max_tracked_origins;
        let lambda_max = tracker.cached_lambda_max;
        let mut entries: Vec<(String, OriginStressState)> = raw
            .origins
            .into_iter()
            .map(|(k, st)| {
                (
                    normalize_origin_key(&k).to_owned(),
                    st.sanitized(lambda_max),
                )
            })
            .collect();
        // Retain the most recently updated origins if deserialized payload exceeds cap.
        entries.sort_by(|(ka, sa), (kb, sb)| {
            sb.last_updated_seq
                .cmp(&sa.last_updated_seq)
                .then_with(|| ka.cmp(kb))
        });
        entries.truncate(cap);
        // Populate LRU queue oldest-first so eviction pops the stalest origin in O(1).
        entries.sort_by(|(ka, sa), (kb, sb)| {
            sa.last_updated_seq
                .cmp(&sb.last_updated_seq)
                .then_with(|| ka.cmp(kb))
        });
        let mut max_seq = raw.update_seq;
        for (k, st) in entries {
            max_seq = max_seq.max(st.last_updated_seq);
            tracker
                .lru_queue
                .push_back((st.last_updated_seq, k.clone()));
            tracker.origins.insert(k, st);
        }
        tracker.update_seq = max_seq;
        tracker
    }
}

impl Default for ComplianceStressMartingale {
    fn default() -> Self {
        Self::new(ComplianceMartingaleConfig::default())
    }
}

impl ComplianceStressMartingale {
    /// Safety bet share used by the Page e-CUSUM compliance detector.
    const ECUSUM_MAX_BET_SHARE: f64 = 0.45;
    /// Minimum factor `1.0 - ECUSUM_MAX_BET_SHARE`.
    const ECUSUM_MIN_FACTOR: f64 = 1.0 - Self::ECUSUM_MAX_BET_SHARE;

    /// Creates a new [`ComplianceStressMartingale`] with sanitized bounds.
    #[must_use]
    pub fn new(config: ComplianceMartingaleConfig) -> Self {
        let cfg = config.sanitized();
        let ville_threshold = 1.0 / cfg.alpha_false_pause;
        let warn_threshold = (0.25 * ville_threshold).max(2.0);
        let span = (cfg.latency_severe_ratio - cfg.latency_warn_ratio).max(0.5);
        Self {
            config: cfg,
            origins: BTreeMap::new(),
            update_seq: 0,
            lru_queue: VecDeque::new(),
            cached_ville_threshold: ville_threshold,
            cached_warn_threshold: warn_threshold,
            cached_log_ville_threshold: ville_threshold.ln(),
            cached_log_warn_threshold: warn_threshold.ln(),
            cached_lambda_max: Self::ECUSUM_MAX_BET_SHARE / cfg.healthy_stress_mean,
            cached_inv_latency_span: 0.75 / span,
        }
    }

    /// Returns the sanitized configuration.
    #[must_use]
    pub fn config(&self) -> ComplianceMartingaleConfig {
        self.config
    }

    /// Returns the number of tracked origins.
    #[must_use]
    pub fn tracked_origin_count(&self) -> usize {
        self.origins.len()
    }

    /// Maps a passive response telemetry sample into a bounded stress indicator `S_t in [0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn compute_stress_score(&self, sample: PassiveResponseTelemetry) -> f64 {
        let status_stress: f64 = match sample.status_code {
            0 | 429 | 503 => 1.0,
            500..=599 => 0.85,
            _ => 0.0,
        };

        let base_ms = sanitize_pos(sample.baseline_latency_ms, 100.0).clamp(1.0, 600_000.0);
        let obs_ms = sanitize_nonneg(sample.latency_ms, base_ms).min(600_000.0);
        let ratio = obs_ms / base_ms;
        let latency_stress = ((ratio - self.config.latency_warn_ratio)
            * self.cached_inv_latency_span)
            .clamp(0.0, 0.75);

        status_stress.max(latency_stress).clamp(0.0, 1.0)
    }

    /// Ingests one passive telemetry sample for `origin_key` and returns the calibrated
    /// [`ComplianceThrottleAdvisory`].
    pub fn observe(
        &mut self,
        origin_key: &str,
        sample: PassiveResponseTelemetry,
    ) -> ComplianceThrottleAdvisory {
        let stress = self.compute_stress_score(sample);
        self.observe_stress_score(origin_key, stress)
    }

    /// Rebuilds `lru_queue` from live `origins` sorted ascending by `(last_updated_seq, key)`
    /// whenever queue length exceeds `2 * max_tracked_origins`, guaranteeing exact 1:1 live
    /// coverage, zero tombstones, strict LRU eviction order, and `O(max_tracked_origins)` memory.
    fn compact_lru_queue_if_needed(&mut self) {
        let cap = self.config.max_tracked_origins.saturating_mul(2);
        if self.lru_queue.len() > cap {
            let mut live: Vec<(u64, String)> = self
                .origins
                .iter()
                .map(|(k, st)| (st.last_updated_seq, k.clone()))
                .collect();
            live.sort_by(|(sa, ka), (sb, kb)| sa.cmp(sb).then_with(|| ka.cmp(kb)));
            self.lru_queue.clear();
            self.lru_queue.extend(live);
        }
    }

    /// Evicts one stale origin in `O(1)` amortized time using the lazy-refresh LRU queue
    /// (bounded scan <= 64 probes so steady-state `M = 4096` stays strictly sub-microsecond).
    fn evict_one_lru_origin(&mut self) {
        let mut refreshed: Vec<(u64, String)> = Vec::new();
        let mut best_idx: Option<usize> = None;
        for _ in 0..64 {
            let Some((queued_seq, candidate_key)) = self.lru_queue.pop_front() else {
                break;
            };
            let Some(st) = self.origins.get(&candidate_key) else {
                // Already removed via `reset_after_cooldown`; discard stale queue entry.
                continue;
            };
            if st.last_updated_seq == queued_seq {
                for item in refreshed {
                    self.lru_queue.push_back(item);
                }
                self.origins.remove(&candidate_key);
                self.compact_lru_queue_if_needed();
                return;
            }
            // Entry was refreshed since queued: hold aside to re-queue at the back, tracking the
            // stalest seen candidate so we can evict it WITHOUT re-pushing a tombstone.
            let current_seq = st.last_updated_seq;
            let idx = refreshed.len();
            if best_idx.is_none_or(|b| current_seq < refreshed[b].0) {
                best_idx = Some(idx);
            }
            refreshed.push((current_seq, candidate_key));
        }

        if let Some(b_idx) = best_idx {
            let (_, evict_key) = refreshed.swap_remove(b_idx);
            for item in refreshed {
                self.lru_queue.push_back(item);
            }
            self.origins.remove(&evict_key);
        } else {
            for item in refreshed {
                self.lru_queue.push_back(item);
            }
            if let Some(evict) = self
                .origins
                .iter()
                .min_by(|(ka, sa), (kb, sb)| {
                    sa.last_updated_seq
                        .cmp(&sb.last_updated_seq)
                        .then_with(|| ka.cmp(kb))
                })
                .map(|(k, _)| k.clone())
            {
                self.origins.remove(&evict);
            }
        }
        self.compact_lru_queue_if_needed();
    }

    /// Ingests an explicit bounded stress score `s_t in [0.0, 1.0]` for `origin_key`.
    pub fn observe_stress_score(
        &mut self,
        origin_key: &str,
        raw_stress_score: f64,
    ) -> ComplianceThrottleAdvisory {
        let effective_key = normalize_origin_key(origin_key);
        let stress = sanitize_range(raw_stress_score, 0.0, 1.0, self.config.healthy_stress_mean);

        self.update_seq = self.update_seq.saturating_add(1);
        let seq = self.update_seq;
        let mu0 = self.config.healthy_stress_mean;
        let ewma_alpha = self.config.ewma_alpha;
        let lambda_max = self.cached_lambda_max;
        let ville_threshold = self.cached_ville_threshold;
        let warn_threshold = self.cached_warn_threshold;
        let log_ville_threshold = self.cached_log_ville_threshold;
        let log_warn_threshold = self.cached_log_warn_threshold;
        let alpha_false_pause = self.config.alpha_false_pause;

        let state_snapshot = if let Some(entry) = self.origins.get_mut(effective_key) {
            entry.observe_ecusum(stress, mu0, lambda_max, Self::ECUSUM_MIN_FACTOR);
            entry.observations = entry.observations.saturating_add(1);
            entry.ewma_stress = if entry.observations == 1 {
                stress
            } else {
                (1.0 - ewma_alpha) * entry.ewma_stress + ewma_alpha * stress
            };
            entry.last_updated_seq = seq;
            (entry.cusum_log_e, entry.observations, entry.ewma_stress)
        } else {
            if self.origins.len() >= self.config.max_tracked_origins {
                self.evict_one_lru_origin();
            }
            let owned = effective_key.to_owned();
            let mut st = OriginStressState::new(seq);
            st.observe_ecusum(stress, mu0, lambda_max, Self::ECUSUM_MIN_FACTOR);
            st.observations = 1;
            st.ewma_stress = stress;
            let snap = (st.cusum_log_e, st.observations, st.ewma_stress);
            self.lru_queue.push_back((seq, owned.clone()));
            self.origins.insert(owned, st);
            self.compact_lru_queue_if_needed();
            snap
        };

        Self::build_advisory_fast(
            effective_key,
            state_snapshot.0,
            state_snapshot.1,
            state_snapshot.2,
            ville_threshold,
            warn_threshold,
            log_ville_threshold,
            log_warn_threshold,
            alpha_false_pause,
        )
    }

    /// Reads the current advisory for `origin_key` without mutating state.
    #[must_use]
    pub fn advisory(&self, origin_key: &str) -> Option<ComplianceThrottleAdvisory> {
        let key = normalize_origin_key(origin_key);
        self.origins.get(key).map(|st| {
            Self::build_advisory_fast(
                key,
                st.cusum_log_e,
                st.observations,
                st.ewma_stress,
                self.cached_ville_threshold,
                self.cached_warn_threshold,
                self.cached_log_ville_threshold,
                self.cached_log_warn_threshold,
                self.config.alpha_false_pause,
            )
        })
    }

    /// Resets the compliance martingale for `origin_key` after an operator-confirmed cooldown.
    pub fn reset_after_cooldown(&mut self, origin_key: &str) -> bool {
        self.origins
            .remove(normalize_origin_key(origin_key))
            .is_some()
    }

    /// Returns all currently elevated or throttle-required advisories sorted descending by e-value.
    #[must_use]
    pub fn active_advisories(&self) -> Vec<ComplianceThrottleAdvisory> {
        let mut out: Vec<ComplianceThrottleAdvisory> = self
            .origins
            .iter()
            .filter(|(_, st)| st.cusum_log_e >= self.cached_log_warn_threshold)
            .map(|(k, st)| {
                Self::build_advisory_fast(
                    k,
                    st.cusum_log_e,
                    st.observations,
                    st.ewma_stress,
                    self.cached_ville_threshold,
                    self.cached_warn_threshold,
                    self.cached_log_ville_threshold,
                    self.cached_log_warn_threshold,
                    self.config.alpha_false_pause,
                )
            })
            .collect();
        out.sort_by(|a, b| {
            b.level
                .cmp(&a.level)
                .then_with(|| b.e_value.total_cmp(&a.e_value))
                .then_with(|| a.origin_key.cmp(&b.origin_key))
        });
        out
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn build_advisory_fast(
        origin_key: &str,
        cusum_log_e: f64,
        observations: u64,
        ewma_stress: f64,
        ville_threshold: f64,
        warn_threshold: f64,
        log_ville_threshold: f64,
        log_warn_threshold: f64,
        alpha_false_pause: f64,
    ) -> ComplianceThrottleAdvisory {
        let e_val = if cusum_log_e <= 0.0 {
            1.0
        } else {
            cusum_log_e.min(MAX_ABS_LOG_E).exp()
        };

        let (level, recommended_rps_scale, reason) = if cusum_log_e >= log_ville_threshold {
            (
                ComplianceStressLevel::ThrottleRequired,
                0.20,
                Cow::Owned(format!(
                    "Ville compliance martingale crossed {e_val:.1} >= {ville_threshold:.1} (alpha={alpha_false_pause:.3}, ewma_stress={ewma_stress:.2}); throttle required"
                )),
            )
        } else if cusum_log_e >= log_warn_threshold {
            (
                ComplianceStressLevel::ElevatedWarn,
                0.50,
                Cow::Owned(format!(
                    "elevated target stress martingale {e_val:.1} >= {warn_threshold:.1} (ewma_stress={ewma_stress:.2}); trim RPS"
                )),
            )
        } else {
            (
                ComplianceStressLevel::Healthy,
                1.0,
                Cow::Borrowed("origin within baseline stress"),
            )
        };

        ComplianceThrottleAdvisory {
            origin_key: origin_key.to_owned(),
            level,
            e_value: e_val,
            ville_threshold,
            alpha_false_pause,
            recommended_rps_scale,
            observations,
            ewma_stress,
            reason,
        }
    }
}

/// Deterministic helper comparing two `f64` e-values descending without `NaN` panics.
#[inline]
#[must_use]
pub fn cmp_e_value_desc(a: f64, b: f64) -> Ordering {
    sanitize_nonneg(b, 0.0).total_cmp(&sanitize_nonneg(a, 0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use rand::Rng as _;
    use rand_chacha::ChaCha8Rng;
    use rand_core::SeedableRng as _;

    #[test]
    fn ville_inequality_holds_under_null_and_random_optional_stopping() {
        // Empirical calibration proof: across 2,000 independent null trajectories where
        // E[X_t] == mu_0 == 0.50 and an adversary peeks at EVERY step (worst-case optional stopping)
        // up to horizon T = 60, the crossing rate P(exists t <= T : E_t >= 1/alpha) MUST be <= alpha!
        let alpha = 0.05;
        let cfg = EProcessConfig {
            null_mean_mu0: 0.50,
            alpha_type1: alpha,
            ..EProcessConfig::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(0x5A51_E7A1_u64);
        let trials = 2_000_usize;
        let mut false_crossings = 0_usize;

        for _ in 0..trials {
            let mut ep = HypothesisEProcess::new(cfg);
            let mut crossed = false;
            for _ in 0..60 {
                // Bernoulli(0.5) has maximal variance among [0, 1] null distributions with mean 0.5.
                let x = if rng.gen::<bool>() { 1.0 } else { 0.0 };
                if matches!(ep.observe_score(x), EProcessDecision::ReadyForOracle { .. }) {
                    crossed = true;
                    break;
                }
            }
            if crossed {
                false_crossings += 1;
            }
        }

        let empirical_type1 = (false_crossings as f64) / (trials as f64);
        // Theoretical Ville bound guarantees <= 0.05 (empirically much tighter for ONS ~0.01-0.04).
        assert!(
            empirical_type1 <= alpha + 0.01,
            "Ville Type-I bound violated: empirical={empirical_type1:.4} > alpha={alpha}"
        );
    }

    #[test]
    fn dual_futility_martingale_respects_ville_type2_bound_under_alternative() {
        // Under H_1 where E[X_t] == alt_mean_mu1 == 0.65, premature futility pruning rate
        // across arbitrary peeking MUST stay <= futility_e_floor (0.15) by Ville's inequality!
        let cfg = EProcessConfig {
            null_mean_mu0: 0.50,
            alt_mean_mu1: 0.65,
            alpha_type1: 0.05,
            futility_e_floor: 0.15,
            min_steps_for_futility: 4,
            max_bet_safety_share: 0.50,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(0xF071_1170_u64);
        let trials = 1_500_usize;
        let mut false_prunes = 0_usize;

        for _ in 0..trials {
            let mut ep = HypothesisEProcess::new(cfg);
            for _ in 0..40 {
                let x = if rng.gen::<f64>() < 0.65 { 1.0 } else { 0.0 };
                match ep.observe_score(x) {
                    EProcessDecision::FutilityPrune { .. } => {
                        false_prunes += 1;
                        break;
                    }
                    EProcessDecision::ReadyForOracle { .. } => break,
                    EProcessDecision::ContinueProbing { .. } => {}
                }
            }
        }
        let empirical_false_prune = (false_prunes as f64) / (trials as f64);
        assert!(
            empirical_false_prune <= cfg.futility_e_floor + 0.01,
            "Ville Type-II futility bound violated: empirical={empirical_false_prune:.4} > {}",
            cfg.futility_e_floor
        );
    }

    #[test]
    fn alternative_signal_crosses_ville_threshold_and_null_signal_futility_prunes() {
        let mut strong = HypothesisEProcess::default();
        let mut reached_oracle = false;
        for _ in 0..25 {
            if matches!(
                strong.observe_likelihood_ratio(6.0),
                EProcessDecision::ReadyForOracle { .. }
            ) {
                reached_oracle = true;
                break;
            }
        }
        assert!(reached_oracle, "strong LR=6.0 signal should reach oracle");
        assert!(strong.max_e_value() >= 20.0);
        assert!(strong.anytime_p_upper_bound() <= 0.05);

        let mut weak = HypothesisEProcess::default();
        // Prime ONS with one positive probe so lambda > 0, then observe sustained null evidence.
        let _ = weak.observe_score(0.85);
        let mut pruned = false;
        for _ in 0..16 {
            if matches!(
                weak.observe_score(0.05),
                EProcessDecision::FutilityPrune { .. }
            ) {
                pruned = true;
                break;
            }
        }
        assert!(
            pruned,
            "sustained negative evidence after positive bet should futility prune"
        );
    }

    #[test]
    fn ebh_controller_handles_empty_all_null_and_mixed_batches() {
        let ctrl = FleetEbhController::new(0.05);

        // Empty batch
        let empty = ctrl.evaluate(&[]);
        assert_eq!(empty.total_hypotheses, 0);
        assert_eq!(empty.discovered_count, 0);
        assert_eq!(empty.guaranteed_fdr_upper_bound, 0.0);
        assert!(empty.rejection_threshold_e.is_finite());

        // Mixed batch of M = 10 hypotheses at alpha = 0.05:
        // k=1 requires E >= 200; k=2 requires E >= 100; k=3 requires E >= 66.67; k=4 requires E >= 50.
        let batch = vec![
            FleetHypothesisEValue {
                program_id: "p1".into(),
                hypothesis_id: "h1".into(),
                e_value: 250.0,
            },
            FleetHypothesisEValue {
                program_id: "p1".into(),
                hypothesis_id: "h2".into(),
                e_value: 110.0,
            },
            FleetHypothesisEValue {
                program_id: "p2".into(),
                hypothesis_id: "h3".into(),
                e_value: 70.0,
            },
            FleetHypothesisEValue {
                program_id: "p2".into(),
                hypothesis_id: "h4".into(),
                e_value: 12.0,
            },
            FleetHypothesisEValue {
                program_id: "p3".into(),
                hypothesis_id: "h5".into(),
                e_value: 1.5,
            },
            FleetHypothesisEValue {
                program_id: "p3".into(),
                hypothesis_id: "h6".into(),
                e_value: 0.4,
            },
            FleetHypothesisEValue {
                program_id: "p3".into(),
                hypothesis_id: "h7".into(),
                e_value: f64::NAN,
            },
            FleetHypothesisEValue {
                program_id: "p3".into(),
                hypothesis_id: "h8".into(),
                e_value: -5.0,
            },
            FleetHypothesisEValue {
                program_id: "p3".into(),
                hypothesis_id: "h9".into(),
                e_value: 0.9,
            },
            FleetHypothesisEValue {
                program_id: "p3".into(),
                hypothesis_id: "h10".into(),
                e_value: 0.2,
            },
        ];

        let cert = ctrl.evaluate(&batch);
        assert_eq!(cert.total_hypotheses, 10);
        assert_eq!(cert.discovered_count, 3);
        assert!((cert.guaranteed_fdr_upper_bound - 0.05).abs() < 1e-12);
        assert_eq!(cert.selected_hypotheses[0].hypothesis_id, "h1");
        assert_eq!(cert.selected_hypotheses[1].hypothesis_id, "h2");
        assert_eq!(cert.selected_hypotheses[2].hypothesis_id, "h3");
        assert!(cert.selected_hypotheses[0].implied_p_upper_bound <= 0.0041);
    }

    #[test]
    fn compliance_stress_martingale_escalates_on_429_storm_and_stays_calm_on_200s() {
        let mut guard = ComplianceStressMartingale::default();
        let origin = "https://api.acme.test";

        // 50 healthy 200 OK responses -> must remain Healthy.
        for _ in 0..50 {
            let adv = guard.observe(
                origin,
                PassiveResponseTelemetry {
                    status_code: 200,
                    latency_ms: 110.0,
                    baseline_latency_ms: 100.0,
                },
            );
            assert_eq!(adv.level, ComplianceStressLevel::Healthy);
            assert!((adv.recommended_rps_scale - 1.0).abs() < 1e-12);
        }

        // Sustained 429 storm -> rapidly escalates to ThrottleRequired.
        let mut throttled = false;
        for _ in 0..15 {
            let adv = guard.observe(
                origin,
                PassiveResponseTelemetry {
                    status_code: 429,
                    latency_ms: 900.0,
                    baseline_latency_ms: 100.0,
                },
            );
            if adv.level == ComplianceStressLevel::ThrottleRequired {
                throttled = true;
                assert!(adv.recommended_rps_scale <= 0.25);
                break;
            }
        }
        assert!(
            throttled,
            "sustained 429 burst must trigger ThrottleRequired"
        );
        assert_eq!(guard.active_advisories().len(), 1);
        assert!(guard.reset_after_cooldown(origin));
        assert!(guard.active_advisories().is_empty());
    }

    #[test]
    fn ecusum_stays_alert_after_20000_healthy_requests_and_controls_noisy_healthy_false_pauses() {
        // 1. After 20,000 healthy 200 OKs, a 15-request 429 storm MUST still trigger ThrottleRequired.
        let mut guard = ComplianceStressMartingale::default();
        let origin = "https://longlived.acme.test";
        let ok_sample = PassiveResponseTelemetry {
            status_code: 200,
            latency_ms: 95.0,
            baseline_latency_ms: 100.0,
        };
        for _ in 0..20_000 {
            let _ = guard.observe(origin, ok_sample);
        }
        let mut throttled = false;
        for _ in 0..15 {
            let adv = guard.observe(
                origin,
                PassiveResponseTelemetry {
                    status_code: 429,
                    latency_ms: 850.0,
                    baseline_latency_ms: 100.0,
                },
            );
            if adv.level == ComplianceStressLevel::ThrottleRequired {
                throttled = true;
                break;
            }
        }
        assert!(
            throttled,
            "Page e-CUSUM must trigger ThrottleRequired even after 20,000 healthy 200 OKs"
        );

        // 2. Transient 429 blip followed by healthy traffic recovers cleanly to Healthy without burying future storms.
        let mut recovery_guard = ComplianceStressMartingale::default();
        let orig2 = "https://recover.acme.test";
        for _ in 0..3 {
            let _ = recovery_guard.observe(
                orig2,
                PassiveResponseTelemetry {
                    status_code: 429,
                    latency_ms: 500.0,
                    baseline_latency_ms: 100.0,
                },
            );
        }
        for _ in 0..80 {
            let _ = recovery_guard.observe(orig2, ok_sample);
        }
        assert_eq!(
            recovery_guard.advisory(orig2).map(|a| a.level),
            Some(ComplianceStressLevel::Healthy)
        );
        let mut re_throttled = false;
        for _ in 0..15 {
            let adv = recovery_guard.observe(
                orig2,
                PassiveResponseTelemetry {
                    status_code: 429,
                    latency_ms: 850.0,
                    baseline_latency_ms: 100.0,
                },
            );
            if adv.level == ComplianceStressLevel::ThrottleRequired {
                re_throttled = true;
                break;
            }
        }
        assert!(
            re_throttled,
            "Page e-CUSUM must detect second 429 storm after recovery without negative-wealth burial"
        );

        // 3. Noisy healthy traffic with mean stress <= 0.08 across 2,000 samples respects low false-pause bound.
        let mut rng = ChaCha8Rng::seed_from_u64(0xEC05_0429_u64);
        let mut noisy_guard = ComplianceStressMartingale::default();
        let mut false_throttles = 0_usize;
        for _ in 0..2_000 {
            let status = if rng.gen::<f64>() < 0.06 { 500 } else { 200 };
            let adv = noisy_guard.observe(
                "https://noisy-healthy.acme.test",
                PassiveResponseTelemetry {
                    status_code: status,
                    latency_ms: 110.0,
                    baseline_latency_ms: 100.0,
                },
            );
            if adv.level == ComplianceStressLevel::ThrottleRequired {
                false_throttles += 1;
                let _ = noisy_guard.reset_after_cooldown("https://noisy-healthy.acme.test");
            }
        }
        // With alpha = 0.01 (ARL >= 100, empirically >> 500 for ONS e-CUSUM), false pauses over 2,000 healthy
        // samples must remain well below 20 (<= 1% rate).
        assert!(
            false_throttles <= 20,
            "excessive false throttles under healthy noisy traffic: {false_throttles}/2000"
        );
    }

    #[test]
    fn dual_futility_ville_type2_bound_holds_at_tight_separation() {
        // Tight separation: mu0 = 0.50, alt_mean_mu1 = 0.55 across futility_e_floor in [0.15, 0.30].
        for &beta_fut in &[0.15, 0.30] {
            let cfg = EProcessConfig {
                null_mean_mu0: 0.50,
                alt_mean_mu1: 0.55,
                alpha_type1: 0.05,
                futility_e_floor: beta_fut,
                min_steps_for_futility: 4,
                max_bet_safety_share: 0.50,
            };
            let mut rng = ChaCha8Rng::seed_from_u64(0x7164_7000_u64 ^ beta_fut.to_bits());
            let trials = 4_000_usize;
            let mut false_prunes = 0_usize;
            for _ in 0..trials {
                let mut ep = HypothesisEProcess::new(cfg);
                for _ in 0..40 {
                    let x = if rng.gen::<f64>() < 0.55 { 1.0 } else { 0.0 };
                    match ep.observe_score(x) {
                        EProcessDecision::FutilityPrune { .. } => {
                            false_prunes += 1;
                            break;
                        }
                        EProcessDecision::ReadyForOracle { .. } => break,
                        EProcessDecision::ContinueProbing { .. } => {}
                    }
                }
            }
            let rate = (false_prunes as f64) / (trials as f64);
            assert!(
                rate <= beta_fut + 0.01,
                "tight-separation Ville Type-II bound violated for beta={beta_fut}: rate={rate:.4}"
            );
        }
    }

    #[test]
    fn nan_inf_inputs_never_corrupt_martingales() {
        let mut ep = HypothesisEProcess::new(EProcessConfig {
            null_mean_mu0: f64::NAN,
            alt_mean_mu1: f64::NEG_INFINITY,
            alpha_type1: -1.0,
            futility_e_floor: f64::INFINITY,
            min_steps_for_futility: 0,
            max_bet_safety_share: f64::NAN,
        });
        let _ = ep.observe_score(f64::NAN);
        let _ = ep.observe_score(f64::INFINITY);
        let _ = ep.observe_score(f64::NEG_INFINITY);
        let _ = ep.observe_likelihood_ratio(f64::NAN);
        let _ = ep.observe_likelihood_ratio(f64::INFINITY);
        assert!(ep.e_value().is_finite() && ep.e_value() > 0.0);
        assert!(ep.max_e_value().is_finite() && ep.max_e_value() >= 1.0);
        assert!(ep.next_bet_lambda().is_finite() && ep.next_bet_lambda() >= 0.0);
    }

    proptest! {
        #[test]
        fn prop_ebh_monotone_in_alpha_and_e_values(
            e_vals in proptest::collection::vec(0.0_f64..500.0, 0..40),
            alpha_lo in 0.005_f64..0.20,
            alpha_delta in 0.001_f64..0.20,
        ) {
            let candidates: Vec<FleetHypothesisEValue> = e_vals
                .iter()
                .enumerate()
                .map(|(i, &e)| FleetHypothesisEValue {
                    program_id: format!("prog_{}", i % 4),
                    hypothesis_id: format!("hyp_{i}"),
                    e_value: e,
                })
                .collect();

            let c_lo = FleetEbhController::new(alpha_lo).evaluate(&candidates);
            let c_hi = FleetEbhController::new((alpha_lo + alpha_delta).min(0.50)).evaluate(&candidates);

            prop_assert!(c_hi.discovered_count >= c_lo.discovered_count);
            prop_assert!(c_lo.guaranteed_fdr_upper_bound <= c_lo.alpha_fdr + 1e-12);
            prop_assert!(c_hi.guaranteed_fdr_upper_bound <= c_hi.alpha_fdr + 1e-12);

            // Scaling all e-values upward can never decrease discovered_count.
            let boosted: Vec<FleetHypothesisEValue> = candidates
                .iter()
                .map(|c| FleetHypothesisEValue {
                    e_value: c.e_value * 1.5,
                    ..c.clone()
                })
                .collect();
            let c_boost = FleetEbhController::new(alpha_lo).evaluate(&boosted);
            prop_assert!(c_boost.discovered_count >= c_lo.discovered_count);
        }

        #[test]
        fn prop_e_process_strictly_positive_and_martingale_increment_valid(
            scores in proptest::collection::vec(-5.0_f64..5.0, 1..40),
            mu0 in 0.05_f64..0.85,
        ) {
            let cfg = EProcessConfig {
                null_mean_mu0: mu0,
                alt_mean_mu1: (mu0 + 0.10).min(0.95),
                ..EProcessConfig::default()
            };
            let mut ep = HypothesisEProcess::new(cfg);
            let lambda_max = cfg.max_bet_lambda();
            for s in scores {
                let _ = ep.observe_score(s);
                prop_assert!(ep.e_value().is_finite() && ep.e_value() > 0.0);
                prop_assert!(ep.max_e_value() >= 1.0);
                prop_assert!(ep.next_bet_lambda() >= 0.0 && ep.next_bet_lambda() <= lambda_max + 1e-12);
                prop_assert!((0.0..=1.0).contains(&ep.anytime_p_upper_bound()));
            }
        }
    }

    #[test]
    fn shared_normalize_origin_key_deser_sanitization_cow_reason_and_lru_eviction() {
        // #273 #33: observe(""), advisory(""), and reset_after_cooldown("") share normalize_origin_key.
        let mut guard = ComplianceStressMartingale::default();
        let adv = guard.observe(
            "   ",
            PassiveResponseTelemetry {
                status_code: 200,
                latency_ms: 90.0,
                baseline_latency_ms: 100.0,
            },
        );
        assert_eq!(adv.origin_key, "unknown_origin");
        assert_eq!(adv.level, ComplianceStressLevel::Healthy);
        assert!(matches!(adv.reason, Cow::Borrowed(_)));
        assert_eq!(guard.tracked_origin_count(), 1);

        let looked_up = guard
            .advisory("")
            .expect("blank key resolves to unknown_origin");
        assert_eq!(looked_up.origin_key, "unknown_origin");
        assert_eq!(looked_up.observations, 1);
        assert!(guard.reset_after_cooldown("   "));
        assert!(guard.advisory("").is_none());

        // Verify Cow<'static, str> preserves `.into()` ergonomics and JSON serde compatibility.
        let manual = ComplianceThrottleAdvisory {
            origin_key: "https://api.example.test".into(),
            level: ComplianceStressLevel::ElevatedWarn,
            e_value: 30.0,
            ville_threshold: 100.0,
            alpha_false_pause: 0.01,
            recommended_rps_scale: 0.5,
            observations: 12,
            ewma_stress: 0.4,
            reason: "lit reason".into(),
        };
        let encoded = serde_json::to_string(&manual).expect("serialize advisory");
        let decoded: ComplianceThrottleAdvisory =
            serde_json::from_str(&encoded).expect("deserialize advisory");
        assert_eq!(manual, decoded);

        // #273 #33: deserialized HypothesisEProcess & ComplianceStressMartingale sanitize corrupt payloads.
        let corrupt_ep_json = r#"{
            "config": {
                "null_mean_mu0": -10.0,
                "alt_mean_mu1": 0.0,
                "alpha_type1": -5.0,
                "futility_e_floor": 99.0,
                "min_steps_for_futility": 0,
                "max_bet_safety_share": 5.0
            },
            "log_e_value": 1e99,
            "max_log_e_value": -5.0,
            "next_bet_lambda": 999.0,
            "ons_grad_sq_sum": -1.0,
            "steps": 5,
            "mean_score": 9.0
        }"#;
        let mut ep: HypothesisEProcess =
            serde_json::from_str(corrupt_ep_json).expect("deser sanitized HypothesisEProcess");
        assert!((0.05..=0.90).contains(&ep.config().null_mean_mu0));
        assert!(ep.config().alt_mean_mu1 > ep.config().null_mean_mu0);
        assert!(ep.e_value().is_finite() && ep.max_e_value().is_finite());
        assert_eq!(ep.steps(), 5);
        assert!(ep.mean_score() <= 1.0 && ep.log_e_value().is_finite());
        let _ = ep.observe_score(0.7);
        assert!(ep.e_value().is_finite());

        let corrupt_cm_json = r#"{
            "config": {
                "healthy_stress_mean": -1.0,
                "alpha_false_pause": 99.0,
                "latency_warn_ratio": 0.0,
                "latency_severe_ratio": -5.0,
                "ewma_alpha": 5.0,
                "max_tracked_origins": 16
            },
            "origins": {
                "  ": {
                    "cusum_log_e": -10.0,
                    "next_bet_lambda": 999.0,
                    "ons_grad_sq_sum": 0.0,
                    "ewma_stress": 5.0,
                    "observations": 2,
                    "last_updated_seq": 10
                }
            },
            "update_seq": 1
        }"#;
        let mut cm: ComplianceStressMartingale = serde_json::from_str(corrupt_cm_json)
            .expect("deser sanitized ComplianceStressMartingale");
        assert!(cm.config().healthy_stress_mean >= 0.02);
        assert!(cm.config().latency_severe_ratio > cm.config().latency_warn_ratio);
        assert!(cm.advisory("").is_some());

        // Fast LRU eviction at capacity retains recently-refreshed origin #0 and stays bounded.
        for i in 0..16_usize {
            let _ = cm.observe_stress_score(&format!("https://o{i}.example"), 0.0);
        }
        assert_eq!(cm.tracked_origin_count(), 16);
        // Refresh o0 so it is newer than o1..o15, then insert 25 more distinct origins.
        let _ = cm.observe_stress_score("https://o0.example", 0.0);
        for i in 16..40_usize {
            let _ = cm.observe_stress_score(&format!("https://o{i}.example"), 0.0);
        }
        assert_eq!(cm.tracked_origin_count(), 16);

        // Stress level labels & cmp_e_value_desc coverage.
        assert_eq!(ComplianceStressLevel::Healthy.as_str(), "healthy");
        assert_eq!(
            ComplianceStressLevel::ElevatedWarn.as_str(),
            "elevated_warn"
        );
        assert_eq!(
            ComplianceStressLevel::ThrottleRequired.as_str(),
            "throttle_required"
        );
        assert_eq!(cmp_e_value_desc(10.0, 2.0), Ordering::Less);
        assert_eq!(cmp_e_value_desc(f64::NAN, 5.0), Ordering::Greater);

        // Cover EProcessConfig helper accessors, max_futility_e_value, ElevatedWarn, PartialEq,
        // and LRU eviction when all entries are refreshed + reset_after_cooldown stale queue entries.
        let ecfg = EProcessConfig::default();
        assert!((ecfg.ville_threshold() - 20.0).abs() < 1e-12);
        assert!((ecfg.futility_ville_threshold() - (1.0 / 0.15)).abs() < 1e-12);
        assert!(ecfg.max_futility_bet_lambda() > 0.0);
        assert!(ep.max_futility_e_value() >= 1.0);

        let mut cm2 = ComplianceStressMartingale::new(ComplianceMartingaleConfig {
            max_tracked_origins: 16,
            ..ComplianceMartingaleConfig::default()
        });
        assert_eq!(cm2, cm2.clone());
        // Drive an origin into ElevatedWarn (between 25 and 100) before ThrottleRequired.
        let mut saw_warn = false;
        for _ in 0..20 {
            let a = cm2.observe_stress_score("https://warn.example", 0.90);
            if a.level == ComplianceStressLevel::ElevatedWarn {
                saw_warn = true;
                assert!(a.reason.contains("elevated target stress"));
                assert_eq!(cm2.active_advisories().len(), 1);
                break;
            }
        }
        assert!(saw_warn, "expected ElevatedWarn before ThrottleRequired");

        // Trigger stale-queue skip after reset_after_cooldown + full refresh fallback in LRU eviction.
        let mut cm3 = ComplianceStressMartingale::new(ComplianceMartingaleConfig {
            max_tracked_origins: 16,
            ..ComplianceMartingaleConfig::default()
        });
        for i in 0..16_usize {
            let _ = cm3.observe_stress_score(&format!("https://a{i}.example"), 0.0);
        }
        assert!(cm3.reset_after_cooldown("https://a0.example"));
        let _ = cm3.observe_stress_score("https://a16.example", 0.0);
        // Refresh all 16 live origins so every queued seq is stale, forcing best_fallback eviction.
        for i in 1..=16_usize {
            let _ = cm3.observe_stress_score(&format!("https://a{i}.example"), 0.0);
        }
        let _ = cm3.observe_stress_score("https://a17.example", 0.0);
        assert_eq!(cm3.tracked_origin_count(), 16);

        // Serde roundtrip with > cap origins truncates cleanly to max_tracked_origins.
        let mut json_origins = serde_json::Map::new();
        for i in 0..24_u64 {
            json_origins.insert(
                format!("https://ser{i}.example"),
                serde_json::json!({
                    "cusum_log_e": 0.0,
                    "next_bet_lambda": 0.0,
                    "ons_grad_sq_sum": 1.0,
                    "ewma_stress": 0.0,
                    "observations": 1,
                    "last_updated_seq": i
                }),
            );
        }
        let oversized = serde_json::json!({
            "config": {
                "healthy_stress_mean": 0.08,
                "alpha_false_pause": 0.01,
                "latency_warn_ratio": 2.0,
                "latency_severe_ratio": 8.0,
                "ewma_alpha": 0.15,
                "max_tracked_origins": 16
            },
            "origins": json_origins,
            "update_seq": 24
        });
        let cm_deser: ComplianceStressMartingale =
            serde_json::from_value(oversized).expect("deser oversized ComplianceStressMartingale");
        assert_eq!(cm_deser.tracked_origin_count(), 16);
    }

    #[test]
    fn compliance_martingale_lru_queue_stays_bounded_under_observe_reset_churn_and_best_fallback() {
        // #320 #16: Repeated observe + reset_after_cooldown must compact `lru_queue` cleanly!
        let mut cm = ComplianceStressMartingale::new(ComplianceMartingaleConfig {
            max_tracked_origins: 16,
            ..ComplianceMartingaleConfig::default()
        });
        for _ in 0..5_000 {
            let _ = cm.observe_stress_score("https://churn.example", 0.9);
            assert!(cm.reset_after_cooldown("https://churn.example"));
        }
        assert_eq!(cm.tracked_origin_count(), 0);
        assert!(
            cm.lru_queue.len() <= 32,
            "lru_queue leaked unboundedly: len={}",
            cm.lru_queue.len()
        );

        // #320 #16: Evicting via `best_fallback` must NOT re-push the evicted key as a tombstone!
        let mut cm2 = ComplianceStressMartingale::new(ComplianceMartingaleConfig {
            max_tracked_origins: 16,
            ..ComplianceMartingaleConfig::default()
        });
        for i in 0..16_usize {
            let _ = cm2.observe_stress_score(&format!("https://o{i}.example"), 0.0);
        }
        // Refresh all 16 entries in order so every initial queued seq is stale and o0 is stalest.
        for i in 0..16_usize {
            let _ = cm2.observe_stress_score(&format!("https://o{i}.example"), 0.0);
        }
        let _ = cm2.observe_stress_score("https://o16.example", 0.0);
        assert_eq!(cm2.tracked_origin_count(), 16);
        assert!(cm2.advisory("https://o0.example").is_none());
        assert!(
            !cm2.lru_queue.iter().any(|(_, k)| k == "https://o0.example"),
            "evicted best_fallback key must not be re-pushed to lru_queue"
        );
        assert!(cm2.lru_queue.len() <= 32);

        // #350 #1: Compaction after observing `o0..o14` twice + churning `churn` 18x MUST retain
        // all 15 live origins in strict LRU order and evict the oldest (`o0`, `o1`, ...) — NEVER
        // dropping updated origins or inverting LRU into MRU/LIFO!
        let mut cm3 = ComplianceStressMartingale::new(ComplianceMartingaleConfig {
            max_tracked_origins: 16,
            ..ComplianceMartingaleConfig::default()
        });
        for i in 0..15_usize {
            let _ = cm3.observe_stress_score(&format!("https://o{i}.example"), 0.05);
        }
        // Observe `o0..o14` a second time so every live origin has `last_updated_seq > queued_seq`.
        for i in 0..15_usize {
            let _ = cm3.observe_stress_score(&format!("https://o{i}.example"), 0.05);
        }
        // Churn `"churn"` 18 times to push `lru_queue.len()` past `2 * 16 = 32` and force compaction.
        for _ in 0..18_usize {
            let _ = cm3.observe_stress_score("https://churn.example", 0.1);
            assert!(cm3.reset_after_cooldown("https://churn.example"));
        }
        assert_eq!(cm3.tracked_origin_count(), 15);
        // Compaction fires on the 18th `observe_stress_score` (while `"churn"` is still live -> 16),
        // then `reset_after_cooldown` removes `"churn"` leaving 15 live entries (+ 1 trailing removed entry).
        assert!(
            cm3.lru_queue.len() <= 16,
            "compaction must bound lru_queue to live entries: got {}",
            cm3.lru_queue.len()
        );
        let live_order: Vec<&str> = cm3
            .lru_queue
            .iter()
            .filter(|(_, k)| cm3.origins.contains_key(k))
            .map(|(_, k)| k.as_str())
            .collect();
        let expected_order: Vec<String> = (0..15_usize)
            .map(|i| format!("https://o{i}.example"))
            .collect();
        assert_eq!(
            live_order,
            expected_order
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            "compaction must preserve all 15 updated live origins in exact ascending LRU order"
        );

        // Now add two brand-new stressed origins (`new0`, `new1`): `new0` fills slot 16, and
        // `new1` MUST evict the oldest origin (`o0`), NOT the newly arrived `new0`!
        let _ = cm3.observe_stress_score("https://new0.example", 0.95);
        let _ = cm3.observe_stress_score("https://new1.example", 0.95);
        assert_eq!(cm3.tracked_origin_count(), 16);
        assert!(
            cm3.advisory("https://o0.example").is_none(),
            "oldest origin o0 must be evicted first"
        );
        assert!(
            cm3.advisory("https://new0.example").is_some(),
            "newly arrived stressed origin new0 must NOT be evicted in MRU/LIFO order"
        );
        assert!(
            cm3.advisory("https://new1.example").is_some(),
            "newly arrived stressed origin new1 must remain tracked"
        );
        // Verify `new0` can accumulate martingale stress across further arrivals (evicting `o1`..`o4`).
        for j in 2..6_usize {
            let _ = cm3.observe_stress_score(&format!("https://new{j}.example"), 0.5);
            let _ = cm3.observe_stress_score("https://new0.example", 1.0);
        }
        let new0_adv = cm3
            .advisory("https://new0.example")
            .expect("new0 remains tracked and accumulating");
        assert!(new0_adv.observations >= 5);
        assert!(new0_adv.e_value > 1.0);
    }
}
