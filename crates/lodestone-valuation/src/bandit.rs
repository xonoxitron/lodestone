//! Hierarchical Discounted Beta-Gamma + Direct-Cholesky 24×24 Contextual LinTS/LinUCB Bandit
//! with Brokerless Fleet CRDT Sufficient-Statistics Merge.
//!
//! Design invariants (`#8 §1.4`, `#14 §7`, `#21` Inn-10):
//! - Per-`(program, stage)` Beta-Gamma posterior with forgetting factor `gamma = 0.985`
//!   and smooth cold-start ramp `rho_arm = n / (n + 20)`.
//! - Two-speed credit assignment: immediate proxy signals (valid signal, FP, WAF storm)
//!   plus delayed retroactive ground-truth attribution (triaged bounty, duplicate, N/A) via `decision_id`.
//! - Contextual residual model (`d_b = 24`) maintains `A = lambda_r * I + M` where
//!   `M <- gamma * M + phi * phi^T` is strictly positive semi-definite, guaranteeing `A` is
//!   **unconditionally SPD** without matrix inversion drift, solved via direct 24×24 Cholesky
//!   `L L^T = A` (`< 8 us`).
//! - Skips residual update whenever `EV_0 <= 1e-9` (e.g. VDP with `gamma_VDP = 0`) and
//!   clamps `y_resid` strictly to `[-3.0, +3.0]`.
//! - Multi-shard fleet convergence via a join-semilattice CRDT (`BanditCrdtState`):
//!   merging is **commutative, associative, and idempotent**, preserving SPD across shards.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Beta, Distribution, Gamma, StandardNormal};
use serde::{Deserialize, Serialize};

use lodestone_core::{
    AssetObservables, FindingSeverity, ProgramMetrics, Stage, ValuationBreakdown,
};

use crate::ev::{sanitize_nonneg, sanitize_range};

/// Contextual bandit feature dimension (`d_b = 24`).
pub const CONTEXT_DIM: usize = 24;

/// 24-dimensional contextual feature vector for LinTS / LinUCB.
pub type ContextVec = [f64; CONTEXT_DIM];

/// Composite arm key `(program_id, stage)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BanditArmKey {
    /// Canonical program ID.
    pub program_id: String,
    /// Pipeline stage.
    pub stage: Stage,
}

impl BanditArmKey {
    /// Creates a new [`BanditArmKey`].
    #[must_use]
    pub fn new(program_id: impl Into<String>, stage: Stage) -> Self {
        Self {
            program_id: program_id.into(),
            stage,
        }
    }
}

/// Exploration strategy selector for [`ContextualBandit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExploreMode {
    /// Stochastic Thompson Sampling (default for parallel worker diversity).
    ThompsonSampling,
    /// Fully deterministic LinUCB + posterior-mean Beta-Gamma (for replay/tests).
    DeterministicLinUcb,
}

/// Immediate proxy feedback observed right after a probe/stage executes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProxyOutcome {
    /// Stage finished cleanly with no notable signal.
    NoSignal,
    /// Valid high-entropy endpoint, secret candidate, or behavioral anomaly discovered.
    ValidSignal {
        /// Shaped positive reward (typically `0.05..=0.50`).
        reward: f64,
        /// Confidence weight (`0.1..=1.0`) added to `alpha`.
        confidence_weight: f64,
    },
    /// Corroborated non-FP finding verified by deterministic oracle.
    CorroboratedFinding {
        /// Severity tier of corroborated finding.
        severity: FindingSeverity,
    },
    /// HTTP 429 / WAF block storm observed on this host.
    WafOrRateLimitStorm,
    /// Candidate rejected as false positive or negative-control failure.
    ConfirmedFalsePositive,
}

/// Delayed ground-truth feedback arriving days/weeks later from platform triage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DelayedOutcome {
    /// Platform triaged/accepted the finding with optional monetary bounty.
    TriagedValid {
        /// Awarded bounty in USD (`0.0` if VDP or pending).
        bounty_usd: f64,
        /// Final platform severity.
        severity: FindingSeverity,
    },
    /// Platform marked finding as duplicate (updates empirical duplicate residual).
    Duplicate,
    /// Platform closed finding as Not Applicable / Informative.
    NotApplicable,
}

/// Feedback event submitted to [`ContextualBandit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BanditFeedback {
    /// Decision identifier returned by [`ContextualBandit::quote`].
    pub decision_id: String,
    /// Arm key (used if `decision_id` was evicted from local ring or replayed).
    pub arm: BanditArmKey,
    /// Optional explicit context snapshot fallback if `decision_id` is not in memory.
    pub fallback_context: Option<DecisionSnapshot>,
    /// Immediate or delayed outcome payload.
    pub outcome: FeedbackKind,
}

/// Unified feedback payload (immediate proxy or delayed ground truth).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "speed", rename_all = "snake_case")]
pub enum FeedbackKind {
    /// Fast immediate proxy outcome.
    Immediate(ProxyOutcome),
    /// Delayed ground-truth platform triage outcome.
    Delayed(DelayedOutcome),
}

/// Minimal context captured at quote time for two-speed retroactive attribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionSnapshot {
    /// Arm key.
    pub arm: BanditArmKey,
    /// Context feature vector `phi(x)`.
    pub phi: Vec<f64>,
    /// Static prior `EV_0` at decision time.
    pub ev0: f64,
    /// Estimated pod-second cost `C_scan` at decision time.
    pub cost_pod_sec: f64,
}

/// Output quote emitted by [`ContextualBandit::quote`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BanditQuote {
    /// Unique decision identifier for two-speed credit assignment.
    pub decision_id: String,
    /// Arm evaluated.
    pub arm: BanditArmKey,
    /// Static prior `EV_0`.
    pub ev0: f64,
    /// Combined online utility `U(p, a, s)` (`$/pod-sec`).
    pub utility_per_pod_sec: f64,
    /// Context epistemic uncertainty `sqrt(phi^T A^{-1} phi)` used for Knapsack Exploration Floor.
    pub uncertainty_sigma: f64,
    /// Smooth cold-start ramp `rho_arm = n / (n + 20) in [0, 1)`.
    pub cold_start_rho: f64,
    /// Contextual multiplier `exp(clip(w^T phi, -1.5, 1.5))`.
    pub contextual_multiplier: f64,
}

/// Configuration for [`ContextualBandit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BanditConfig {
    /// Exponential forgetting factor `gamma in (0.9, 1.0]` (default `0.985`).
    pub discount_gamma: f64,
    /// Ridge regularization `lambda_r > 0` for `A = lambda_r * I + M` (default `1.0`).
    pub ridge_lambda: f64,
    /// Cold-start ramp warm-up observations `n_warm` (`rho = n / (n + n_warm)`, default `20.0`).
    pub cold_start_warm_n: f64,
    /// Thompson Sampling posterior scale `nu` (default `0.35`).
    pub ts_scale_nu: f64,
    /// Deterministic LinUCB exploration bonus `alpha_ucb` (default `0.50`).
    pub ucb_alpha: f64,
    /// Global stage prior `(alpha_0, beta_0, k_0, lambda_0)`.
    pub prior_alpha: f64,
    /// Global Beta failure prior `beta_0`.
    pub prior_beta: f64,
    /// Global Gamma shape prior `k_0`.
    pub prior_gamma_k: f64,
    /// Global Gamma rate prior `lambda_0`.
    pub prior_gamma_lambda: f64,
    /// Maximum pending `decision_id` records kept in RAM ring buffer.
    pub max_pending_decisions: usize,
    /// Deterministic PRNG seed for Thompson Sampling.
    pub rng_seed: u64,
}

impl Default for BanditConfig {
    fn default() -> Self {
        Self {
            discount_gamma: 0.985,
            ridge_lambda: 1.0,
            cold_start_warm_n: 20.0,
            ts_scale_nu: 0.35,
            ucb_alpha: 0.50,
            prior_alpha: 1.0,
            prior_beta: 9.0,
            prior_gamma_k: 1.0,
            prior_gamma_lambda: 1.0,
            max_pending_decisions: 8_192,
            rng_seed: 0x10DE_570E_BA1D_1701,
        }
    }
}

/// Additive discounted sufficient statistics for one arm on one shard.
///
/// Using the exact algebraic identity `alpha_t = alpha_0 + delta_alpha_t` where
/// `delta_alpha_{t+1} = gamma * delta_alpha_t + increment`, merging across shards is simply
/// summing `delta_*` over shard IDs (associative, commutative, idempotent join-semilattice!).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ArmSufficientStats {
    /// Discounted accumulated success weight above `prior_alpha`.
    pub delta_alpha: f64,
    /// Discounted accumulated failure/penalty weight above `prior_beta`.
    pub delta_beta: f64,
    /// Discounted accumulated conditional reward shape above `prior_gamma_k`.
    pub delta_k: f64,
    /// Discounted accumulated conditional reward count above `prior_gamma_lambda`.
    pub delta_lambda: f64,
    /// Monotone count of observations on this shard.
    pub observations: u64,
    /// Discounted duplicate count observed on this shard.
    pub dup_hits: f64,
    /// Discounted total triaged count observed on this shard.
    pub dup_trials: f64,
}

/// Per-shard CRDT sufficient-statistics container.
///
/// Only the owning shard mutates its own [`ShardSufficientStats`] and monotonically
/// increments `epoch`. `lin_m_flat` stores the `24x24` PSD matrix `M = A - lambda_r * I`
/// (`576` `f64`s = `4.6 KiB`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardSufficientStats {
    /// Monotonic logical revision counter incremented on every update on this shard.
    pub epoch: u64,
    /// Per-arm additive discounted Beta-Gamma sufficient statistics.
    pub arms: BTreeMap<BanditArmKey, ArmSufficientStats>,
    /// Flattened row-major 24×24 PSD matrix `M = A - lambda_r * I` (`len == 576`).
    pub lin_m_flat: Vec<f64>,
    /// 24-dim ridge right-hand side vector `b` (`len == 24`).
    pub lin_b: Vec<f64>,
    /// Total contextual regression updates applied on this shard.
    pub lin_updates: u64,
}

impl Default for ShardSufficientStats {
    fn default() -> Self {
        Self {
            epoch: 0,
            arms: BTreeMap::new(),
            lin_m_flat: vec![0.0; CONTEXT_DIM * CONTEXT_DIM],
            lin_b: vec![0.0; CONTEXT_DIM],
            lin_updates: 0,
        }
    }
}

/// Join-semilattice CRDT state enabling brokerless fleet convergence across shards.
///
/// Merging satisfies:
/// - **Commutativity**: `merge(A, B) == merge(B, A)`
/// - **Associativity**: `merge(merge(A, B), C) == merge(A, merge(B, C))`
/// - **Idempotency**: `merge(A, A) == A`
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BanditCrdtState {
    /// Map from `shard_id` -> latest monotonic sufficient statistics from that shard.
    pub shards: BTreeMap<String, ShardSufficientStats>,
}

impl BanditCrdtState {
    /// Merges `other` into `self` as a join-semilattice (takes higher `epoch` per shard,
    /// with deterministic BLAKE3 digest tie-breaking on equal epochs so split-brain merges
    /// remain strictly commutative, associative, and idempotent).
    pub fn merge_from(&mut self, other: &Self) {
        for (shard_id, remote) in &other.shards {
            let should_replace = match self.shards.get(shard_id) {
                None => true,
                Some(local) => match local.epoch.cmp(&remote.epoch) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Greater => false,
                    std::cmp::Ordering::Equal => {
                        shard_state_digest(remote) > shard_state_digest(local)
                    }
                },
            };
            if should_replace {
                self.shards.insert(shard_id.clone(), remote.clone());
            }
        }
    }

    /// Pure functional join returning `merge(self, other)`.
    #[must_use]
    pub fn merged(&self, other: &Self) -> Self {
        let mut out = self.clone();
        out.merge_from(other);
        out
    }
}

#[inline]
fn canonical_f64_le_bytes(v: f64) -> [u8; 8] {
    let bits = if v.is_nan() {
        u64::MAX
    } else if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    };
    bits.to_le_bytes()
}

/// Computes a deterministic canonical BLAKE3 digest of a shard's sufficient statistics for
/// commutative equal-epoch tie-breaking.
fn shard_state_digest(s: &ShardSufficientStats) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"lodestone.bandit_shard/v1\0");
    hasher.update(&s.epoch.to_le_bytes());
    hasher.update(&s.lin_updates.to_le_bytes());
    hasher.update(&(s.arms.len() as u64).to_le_bytes());
    for (arm, st) in &s.arms {
        hasher.update(&(arm.program_id.len() as u64).to_le_bytes());
        hasher.update(arm.program_id.as_bytes());
        hasher.update(&[arm.stage.index() as u8]);
        hasher.update(&canonical_f64_le_bytes(st.delta_alpha));
        hasher.update(&canonical_f64_le_bytes(st.delta_beta));
        hasher.update(&canonical_f64_le_bytes(st.delta_k));
        hasher.update(&canonical_f64_le_bytes(st.delta_lambda));
        hasher.update(&st.observations.to_le_bytes());
        hasher.update(&canonical_f64_le_bytes(st.dup_hits));
        hasher.update(&canonical_f64_le_bytes(st.dup_trials));
    }
    hasher.update(&(s.lin_m_flat.len() as u64).to_le_bytes());
    for &v in &s.lin_m_flat {
        hasher.update(&canonical_f64_le_bytes(v));
    }
    hasher.update(&(s.lin_b.len() as u64).to_le_bytes());
    for &v in &s.lin_b {
        hasher.update(&canonical_f64_le_bytes(v));
    }
    *hasher.finalize().as_bytes()
}

/// Effective aggregated posterior of an arm across all shards in the fleet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArmPosterior {
    /// Effective Beta `alpha > 0`.
    pub alpha: f64,
    /// Effective Beta `beta > 0`.
    pub beta: f64,
    /// Effective Gamma shape `k > 0`.
    pub gamma_k: f64,
    /// Effective Gamma rate `lambda > 0`.
    pub gamma_lambda: f64,
    /// Total observations across shards.
    pub observations: u64,
    /// Empirical duplicate rate residual (`dup_hits / dup_trials`, `0.0` if no data).
    pub empirical_dup_rate: f64,
}

/// Hierarchical Discounted Beta-Gamma + Direct-Cholesky 24×24 Contextual LinTS/LinUCB Bandit.
#[derive(Debug, Clone)]
pub struct ContextualBandit {
    shard_id: String,
    config: BanditConfig,
    crdt: BanditCrdtState,
    rng: ChaCha8Rng,
    next_decision_seq: u64,
    pending_order: VecDeque<String>,
    pending_map: BTreeMap<String, DecisionSnapshot>,
    applied_immediate_order: VecDeque<String>,
    applied_immediate_ids: BTreeSet<String>,
    applied_delayed_order: VecDeque<String>,
    applied_delayed_ids: BTreeSet<String>,
    /// Cached `24x24` Cholesky factor `L` of `A = lambda_r * I + sum_s M_s`.
    cached_l_chol: [[f64; CONTEXT_DIM]; CONTEXT_DIM],
    /// Cached ridge solution `w_hat = A^{-1} b`.
    cached_w_hat: ContextVec,
    /// Invalidated on local linear-system feedback updates or CRDT shard merges.
    linear_cache_dirty: bool,
}

impl ContextualBandit {
    /// Creates a new [`ContextualBandit`] owned by `shard_id`.
    #[must_use]
    pub fn new(shard_id: impl Into<String>, config: BanditConfig) -> Self {
        let sid = shard_id.into();
        let mut crdt = BanditCrdtState::default();
        crdt.shards
            .insert(sid.clone(), ShardSufficientStats::default());
        let rng = ChaCha8Rng::seed_from_u64(config.rng_seed);
        Self {
            shard_id: sid,
            config,
            crdt,
            rng,
            next_decision_seq: 0,
            pending_order: VecDeque::new(),
            pending_map: BTreeMap::new(),
            applied_immediate_order: VecDeque::new(),
            applied_immediate_ids: BTreeSet::new(),
            applied_delayed_order: VecDeque::new(),
            applied_delayed_ids: BTreeSet::new(),
            cached_l_chol: [[0.0_f64; CONTEXT_DIM]; CONTEXT_DIM],
            cached_w_hat: [0.0_f64; CONTEXT_DIM],
            linear_cache_dirty: true,
        }
    }

    /// Exports a clone of the CRDT state for brokerless delta-bundle sync or SQLite checkpointing.
    #[must_use]
    pub fn export_crdt_state(&self) -> BanditCrdtState {
        self.crdt.clone()
    }

    /// Merges a remote [`BanditCrdtState`] into this bandit (idempotent, associative, commutative).
    pub fn merge_crdt_state(&mut self, remote: &BanditCrdtState) {
        self.crdt.merge_from(remote);
        self.crdt.shards.entry(self.shard_id.clone()).or_default();
        self.linear_cache_dirty = true;
    }

    /// Returns the aggregated fleet posterior for `arm`.
    #[must_use]
    pub fn arm_posterior(&self, arm: &BanditArmKey) -> ArmPosterior {
        let mut d_alpha = 0.0_f64;
        let mut d_beta = 0.0_f64;
        let mut d_k = 0.0_f64;
        let mut d_lambda = 0.0_f64;
        let mut obs = 0_u64;
        let mut dup_hits = 0.0_f64;
        let mut dup_trials = 0.0_f64;

        for shard in self.crdt.shards.values() {
            if let Some(st) = shard.arms.get(arm) {
                d_alpha += sanitize_nonneg(st.delta_alpha, 0.0);
                d_beta += sanitize_nonneg(st.delta_beta, 0.0);
                d_k += sanitize_nonneg(st.delta_k, 0.0);
                d_lambda += sanitize_nonneg(st.delta_lambda, 0.0);
                obs = obs.saturating_add(st.observations);
                dup_hits += sanitize_nonneg(st.dup_hits, 0.0);
                dup_trials += sanitize_nonneg(st.dup_trials, 0.0);
            }
        }

        let prior_alpha = sanitize_range(self.config.prior_alpha, 1e-3, 1e6, 1.0);
        let prior_beta = sanitize_range(self.config.prior_beta, 1e-3, 1e6, 9.0);
        let prior_gamma_k = sanitize_range(self.config.prior_gamma_k, 1e-3, 1e6, 1.0);
        let prior_gamma_lambda = sanitize_range(self.config.prior_gamma_lambda, 1e-3, 1e6, 1.0);

        let alpha = (prior_alpha + d_alpha).max(1e-3);
        let beta = (prior_beta + d_beta).max(1e-3);
        let gamma_k = (prior_gamma_k + d_k).max(1e-3);
        let gamma_lambda = (prior_gamma_lambda + d_lambda).max(1e-3);
        let empirical_dup_rate = if dup_trials > 1e-6 {
            (dup_hits / dup_trials).clamp(0.0, 1.0)
        } else {
            0.0
        };

        ArmPosterior {
            alpha,
            beta,
            gamma_k,
            gamma_lambda,
            observations: obs,
            empirical_dup_rate,
        }
    }

    /// Reconstructs the aggregated `24x24` precision matrix `A = lambda_r * I + sum_s M_s` and `b`.
    #[must_use]
    pub fn aggregated_linear_system(&self) -> ([[f64; CONTEXT_DIM]; CONTEXT_DIM], ContextVec) {
        let lam = sanitize_range(self.config.ridge_lambda, 1e-4, 1e3, 1.0);
        let mut a = [[0.0_f64; CONTEXT_DIM]; CONTEXT_DIM];
        let mut b = [0.0_f64; CONTEXT_DIM];

        for (i, row) in a.iter_mut().enumerate() {
            row[i] = lam;
        }

        for shard in self.crdt.shards.values() {
            if shard.lin_m_flat.len() == CONTEXT_DIM * CONTEXT_DIM {
                for (r, row) in a.iter_mut().enumerate() {
                    let row_off = r * CONTEXT_DIM;
                    for (c, cell) in row.iter_mut().enumerate() {
                        let v = shard.lin_m_flat[row_off + c];
                        if v.is_finite() {
                            *cell += v;
                        }
                    }
                }
            }
            if shard.lin_b.len() == CONTEXT_DIM {
                for (cell, &v) in b.iter_mut().zip(shard.lin_b.iter()) {
                    if v.is_finite() {
                        *cell += v;
                    }
                }
            }
        }

        // Symmetrize defensively against floating-point rounding drift.
        for r in 0..CONTEXT_DIM {
            let (top, bottom) = a.split_at_mut(r + 1);
            let row_r = &mut top[r];
            for (offset, row_c) in bottom.iter_mut().enumerate() {
                let c = r + 1 + offset;
                let avg = 0.5 * (row_r[c] + row_c[r]);
                row_r[c] = avg;
                row_c[r] = avg;
            }
        }

        (a, b)
    }

    /// Quotes online utility `U(p, a, s)` and records a `decision_id` for delayed credit assignment.
    pub fn quote(
        &mut self,
        arm: BanditArmKey,
        ev0: f64,
        cost_pod_sec: f64,
        phi: &ContextVec,
        mode: ExploreMode,
    ) -> BanditQuote {
        let clean_ev0 = sanitize_nonneg(ev0, 0.0);
        let clean_cost = if cost_pod_sec.is_finite() && cost_pod_sec > 0.0 {
            cost_pod_sec
        } else {
            1.0
        };
        let clean_phi = sanitize_context(phi);

        let post = self.arm_posterior(&arm);
        let prior_alpha = sanitize_range(self.config.prior_alpha, 1e-3, 1e6, 1.0);
        let prior_beta = sanitize_range(self.config.prior_beta, 1e-3, 1e6, 9.0);
        let prior_gamma_k = sanitize_range(self.config.prior_gamma_k, 1e-3, 1e6, 1.0);
        let prior_gamma_lambda = sanitize_range(self.config.prior_gamma_lambda, 1e-3, 1e6, 1.0);
        let theta_0 = prior_alpha / (prior_alpha + prior_beta);
        let mu_0 = prior_gamma_k / prior_gamma_lambda;

        if self.linear_cache_dirty {
            let (a_mat, b_vec) = self.aggregated_linear_system();
            let l_chol = cholesky_decompose_spd(&a_mat);
            let w_hat = cholesky_solve(&l_chol, &b_vec);
            self.cached_l_chol = l_chol;
            self.cached_w_hat = w_hat;
            self.linear_cache_dirty = false;
        }
        let l_chol = &self.cached_l_chol;
        let w_hat = &self.cached_w_hat;

        // Exact non-negative epistemic std: sigma = ||L^{-1} phi||_2 = sqrt(phi^T A^{-1} phi).
        let linv_phi = solve_lower(l_chol, &clean_phi);
        let var_phi: f64 = linv_phi.iter().map(|v| v * v).sum();
        let uncertainty_sigma = if var_phi.is_finite() && var_phi > 0.0 {
            var_phi.sqrt()
        } else {
            0.0
        };

        let ucb_alpha = sanitize_range(self.config.ucb_alpha, 0.0, 10.0, 0.50);
        let ts_scale_nu = sanitize_range(self.config.ts_scale_nu, 0.0, 2.0, 0.35);

        let (theta_draw, mu_draw, lin_score) = match mode {
            ExploreMode::DeterministicLinUcb => {
                let theta_mean = post.alpha / (post.alpha + post.beta);
                let mu_mean = post.gamma_k / post.gamma_lambda;
                let mean_dot = dot(w_hat, &clean_phi);
                let ucb = mean_dot + ucb_alpha * uncertainty_sigma;
                (theta_mean, mu_mean, ucb)
            }
            ExploreMode::ThompsonSampling => {
                let theta_s = Beta::new(post.alpha, post.beta)
                    .map(|dist| dist.sample(&mut self.rng))
                    .unwrap_or(post.alpha / (post.alpha + post.beta));
                let mu_s = Gamma::new(post.gamma_k, 1.0 / post.gamma_lambda)
                    .map(|dist| dist.sample(&mut self.rng))
                    .unwrap_or(post.gamma_k / post.gamma_lambda);

                let mut z = [0.0_f64; CONTEXT_DIM];
                for slot in &mut z {
                    *slot = StandardNormal.sample(&mut self.rng);
                }
                // Solve L^T delta = z => Cov(delta) = (L L^T)^{-1} = A^{-1}.
                let delta = solve_upper_transpose(l_chol, &z);
                let mut w_tilde = [0.0_f64; CONTEXT_DIM];
                for i in 0..CONTEXT_DIM {
                    w_tilde[i] = w_hat[i] + ts_scale_nu * delta[i];
                }
                (theta_s, mu_s, dot(&w_tilde, &clean_phi))
            }
        };

        let warm = sanitize_range(self.config.cold_start_warm_n, 1.0, 1e6, 20.0);
        let n_obs = post.observations as f64;
        let cold_start_rho = (n_obs / (n_obs + warm)).clamp(0.0, 1.0);

        let ratio = sanitize_range(
            (theta_draw / theta_0.max(1e-6)) * (mu_draw / mu_0.max(1e-6)),
            0.05,
            20.0,
            1.0,
        );
        let arm_factor = ratio.powf(cold_start_rho);
        let contextual_multiplier = sanitize_range(lin_score, -1.5, 1.5, 0.0).exp();

        let raw_u = clean_ev0 * arm_factor * contextual_multiplier;
        let utility_per_pod_sec = if raw_u.is_finite() && raw_u > 0.0 {
            raw_u
        } else {
            0.0
        };

        self.next_decision_seq = self.next_decision_seq.wrapping_add(1);
        let decision_id = format!("dec_{}_{:08x}", self.shard_id, self.next_decision_seq);

        self.remember_decision(
            decision_id.clone(),
            DecisionSnapshot {
                arm: arm.clone(),
                phi: clean_phi.to_vec(),
                ev0: clean_ev0,
                cost_pod_sec: clean_cost,
            },
        );

        BanditQuote {
            decision_id,
            arm,
            ev0: clean_ev0,
            utility_per_pod_sec,
            uncertainty_sigma,
            cold_start_rho,
            contextual_multiplier,
        }
    }

    /// Applies immediate proxy or delayed ground-truth feedback to the local shard statistics.
    ///
    /// Deduplicates replayed feedback of the same speed (`Immediate` or `Delayed`) for the same
    /// non-empty `decision_id` so two-speed credit assignment allows at most one `Immediate`
    /// plus one `Delayed` update per decision without double-counting.
    pub fn record_feedback(&mut self, fb: &BanditFeedback) {
        let _ = self.record_feedback_checked(fb);
    }

    /// Applies feedback like [`Self::record_feedback`], returning `true` if applied or `false`
    /// if skipped as a duplicate replay of the same `(decision_id, feedback_speed)`.
    pub fn record_feedback_checked(&mut self, fb: &BanditFeedback) -> bool {
        let is_delayed = matches!(fb.outcome, FeedbackKind::Delayed(_));
        if !fb.decision_id.is_empty() && !self.mark_feedback_applied(&fb.decision_id, is_delayed) {
            return false;
        }

        let snap = self
            .pending_map
            .get(&fb.decision_id)
            .cloned()
            .or_else(|| fb.fallback_context.clone());

        let (d_alpha, d_beta, d_k, d_lambda, r_obs, dup_hit, dup_trial) = match fb.outcome {
            FeedbackKind::Immediate(ProxyOutcome::NoSignal) => (0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            FeedbackKind::Immediate(ProxyOutcome::ValidSignal {
                reward,
                confidence_weight,
            }) => {
                let r = sanitize_range(reward, 0.01, 5.0, 0.10);
                let w = sanitize_range(confidence_weight, 0.05, 2.0, 0.40);
                (w, 0.0, r, 1.0, r, 0.0, 0.0)
            }
            FeedbackKind::Immediate(ProxyOutcome::CorroboratedFinding { severity }) => {
                let r = severity_proxy_reward(severity);
                (1.0, 0.0, r, 1.0, r, 0.0, 0.0)
            }
            FeedbackKind::Immediate(ProxyOutcome::WafOrRateLimitStorm) => {
                (0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0)
            }
            FeedbackKind::Immediate(ProxyOutcome::ConfirmedFalsePositive) => {
                (0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            }
            FeedbackKind::Delayed(DelayedOutcome::TriagedValid {
                bounty_usd,
                severity,
            }) => {
                let b = sanitize_nonneg(bounty_usd, 0.0).min(1e12);
                let r = (1.0 + b / 100.0).ln().max(severity_proxy_reward(severity));
                (2.0, 0.0, r, 1.0, r, 0.0, 1.0)
            }
            FeedbackKind::Delayed(DelayedOutcome::Duplicate) => {
                (0.25, 0.75, 0.25, 1.0, 0.25, 1.0, 1.0)
            }
            FeedbackKind::Delayed(DelayedOutcome::NotApplicable) => {
                (0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0)
            }
        };

        let gamma = sanitize_range(self.config.discount_gamma, 0.90, 1.0, 0.985);
        let shard = self.crdt.shards.entry(self.shard_id.clone()).or_default();
        shard.epoch = shard.epoch.saturating_add(1);

        let arm_stats = shard.arms.entry(fb.arm.clone()).or_default();
        arm_stats.delta_alpha = sanitize_nonneg(
            gamma * sanitize_nonneg(arm_stats.delta_alpha, 0.0) + d_alpha,
            0.0,
        );
        arm_stats.delta_beta = sanitize_nonneg(
            gamma * sanitize_nonneg(arm_stats.delta_beta, 0.0) + d_beta,
            0.0,
        );
        arm_stats.delta_k =
            sanitize_nonneg(gamma * sanitize_nonneg(arm_stats.delta_k, 0.0) + d_k, 0.0);
        arm_stats.delta_lambda = sanitize_nonneg(
            gamma * sanitize_nonneg(arm_stats.delta_lambda, 0.0) + d_lambda,
            0.0,
        );
        arm_stats.observations = arm_stats.observations.saturating_add(1);
        arm_stats.dup_hits = sanitize_nonneg(
            gamma * sanitize_nonneg(arm_stats.dup_hits, 0.0) + dup_hit,
            0.0,
        );
        arm_stats.dup_trials = sanitize_nonneg(
            gamma * sanitize_nonneg(arm_stats.dup_trials, 0.0) + dup_trial,
            0.0,
        );

        // Contextual LinTS / LinUCB discounted SPD update (`#14 §7` guardrails + `#98 #1` unit parity):
        // Compare `r_obs` and `expected_r_log = ln(1 + expected_r_usd / 100)` in the EXACT same
        // log-USD unit space; skip whenever EV_0 <= 1e-9 (e.g. strict-cash VDP) and clamp to [-3, +3].
        if let Some(ctx) = snap {
            if ctx.ev0.is_finite() && ctx.ev0 > 1e-9 && ctx.phi.len() == CONTEXT_DIM {
                let mut phi = [0.0_f64; CONTEXT_DIM];
                phi.copy_from_slice(&ctx.phi);
                let phi = sanitize_context(&phi);

                let cost_clean = sanitize_range(ctx.cost_pod_sec, 1e-3, 1e6, 1.0);
                let expected_r_usd = sanitize_range(ctx.ev0 * cost_clean, 1e-6, 1e12, 1.0);
                let expected_r_log = (1.0 + expected_r_usd / 100.0).ln();
                let raw_resid = ((r_obs + 1e-4) / (expected_r_log + 1e-4)).ln();
                let y_resid = sanitize_range(raw_resid, -3.0, 3.0, 0.0);

                if shard.lin_m_flat.len() != CONTEXT_DIM * CONTEXT_DIM {
                    shard.lin_m_flat.resize(CONTEXT_DIM * CONTEXT_DIM, 0.0);
                }
                if shard.lin_b.len() != CONTEXT_DIM {
                    shard.lin_b.resize(CONTEXT_DIM, 0.0);
                }

                // M <- gamma * M + phi * phi^T  (exact equivalence to A <- gamma*A + (1-gamma)*lambda*I + phi*phi^T)
                for (r, &pr) in phi.iter().enumerate() {
                    let row_off = r * CONTEXT_DIM;
                    for (c, &pc) in phi.iter().enumerate() {
                        let prev_m = shard.lin_m_flat[row_off + c];
                        let clean_m = if prev_m.is_finite() { prev_m } else { 0.0 };
                        shard.lin_m_flat[row_off + c] = gamma * clean_m + pr * pc;
                    }
                    let prev_b = shard.lin_b[r];
                    let clean_b = if prev_b.is_finite() { prev_b } else { 0.0 };
                    shard.lin_b[r] = gamma * clean_b + pr * y_resid;
                }
                shard.lin_updates = shard.lin_updates.saturating_add(1);
                self.linear_cache_dirty = true;
            }
        }

        true
    }

    fn mark_feedback_applied(&mut self, decision_id: &str, is_delayed: bool) -> bool {
        let cap = self.config.max_pending_decisions.max(64).saturating_mul(2);
        let (order, set) = if is_delayed {
            (
                &mut self.applied_delayed_order,
                &mut self.applied_delayed_ids,
            )
        } else {
            (
                &mut self.applied_immediate_order,
                &mut self.applied_immediate_ids,
            )
        };
        if set.contains(decision_id) {
            return false;
        }
        while order.len() >= cap {
            if let Some(old_id) = order.pop_front() {
                set.remove(&old_id);
            }
        }
        let owned = decision_id.to_string();
        order.push_back(owned.clone());
        set.insert(owned);
        true
    }

    fn remember_decision(&mut self, id: String, snap: DecisionSnapshot) {
        let cap = self.config.max_pending_decisions.max(64);
        while self.pending_order.len() >= cap {
            if let Some(old_id) = self.pending_order.pop_front() {
                self.pending_map.remove(&old_id);
            }
        }
        self.pending_order.push_back(id.clone());
        self.pending_map.insert(id, snap);
    }
}

/// Builds the canonical 24-dimensional contextual bandit feature vector `phi(x)` (`#8 §1.4`).
#[must_use]
pub fn build_context_vector(
    bd: &ValuationBreakdown,
    program: &ProgramMetrics,
    asset: &AssetObservables,
    stage: Stage,
    jepa_energy_z: f64,
    jepa_ood_norm: f64,
    is_novel_delta: bool,
) -> ContextVec {
    let mut phi = [0.0_f64; CONTEXT_DIM];
    phi[0] = (1.0 + sanitize_nonneg(bd.v_prog, 0.0))
        .ln()
        .clamp(0.0, 12.0)
        / 12.0;
    phi[1] = sanitize_range(bd.m_delta, 1.0, 7.0, 1.0).ln();
    phi[2] = sanitize_range(bd.r_surf, 0.2, 5.0, 1.0).ln();
    phi[3] = sanitize_range(bd.p_tech, 1.0, 4.0, 1.0).ln();
    phi[4] = sanitize_range(jepa_energy_z, -4.0, 6.0, 0.0) / 6.0;
    phi[5] = sanitize_range(jepa_ood_norm, 0.0, 6.0, 1.0) / 6.0;
    phi[6] = sanitize_range(asset.ewma_block_rate, 0.0, 1.0, 0.0);

    // Stage one-hot: indices 7..15 (8 dims)
    phi[7 + stage.index()] = 1.0;

    // Coarse tech cluster indicators: indices 15..21 (6 dims)
    // Check JavaScript/Node before JVM so `"javascript"` does not falsely match `"java"`.
    for t in &asset.technologies {
        let lower = t.to_ascii_lowercase();
        if lower.contains("javascript")
            || lower.contains("typescript")
            || lower.contains("node")
            || lower.contains("next")
            || lower.contains("express")
        {
            phi[17] = 1.0;
        } else if lower.contains("java") || lower.contains("spring") || lower.contains("tomcat") {
            phi[15] = 1.0;
        } else if lower.contains("php") || lower.contains("wordpress") || lower.contains("drupal") {
            phi[16] = 1.0;
        } else if lower.contains("python") || lower.contains("django") || lower.contains("fastapi")
        {
            phi[18] = 1.0;
        } else if lower.contains("graphql") || lower.contains("grpc") || lower.contains("openapi") {
            phi[19] = 1.0;
        } else if lower.contains("k8s") || lower.contains("kube") || lower.contains("aws") {
            phi[20] = 1.0;
        }
    }

    phi[21] = (1.0 + sanitize_nonneg(asset.hours_since_last_scan, 0.0).min(8_760.0)).ln() / 9.1;
    phi[22] = if is_novel_delta { 1.0 } else { 0.0 };
    phi[23] = if program.is_private { 1.0 } else { 0.0 };

    sanitize_context(&phi)
}

fn severity_proxy_reward(sev: FindingSeverity) -> f64 {
    match sev {
        FindingSeverity::Info => 0.10,
        FindingSeverity::Low => 0.35,
        FindingSeverity::Medium => 0.80,
        FindingSeverity::High => 1.80,
        FindingSeverity::Critical => 3.50,
    }
}

fn sanitize_context(phi: &ContextVec) -> ContextVec {
    let mut out = [0.0_f64; CONTEXT_DIM];
    for i in 0..CONTEXT_DIM {
        out[i] = sanitize_range(phi[i], -6.0, 6.0, 0.0);
    }
    out
}

#[inline]
fn dot(a: &ContextVec, b: &ContextVec) -> f64 {
    let mut acc = 0.0_f64;
    for i in 0..CONTEXT_DIM {
        acc += a[i] * b[i];
    }
    acc
}

/// Direct `24x24` Cholesky decomposition `L L^T = A` for symmetric positive-definite `A`.
///
/// Guarantees a finite, invertible lower-triangular factor `L` with positive diagonal entries.
#[must_use]
pub fn cholesky_decompose_spd(
    a: &[[f64; CONTEXT_DIM]; CONTEXT_DIM],
) -> [[f64; CONTEXT_DIM]; CONTEXT_DIM] {
    let mut jitter = 0.0_f64;
    for attempt in 0..6 {
        let mut l = [[0.0_f64; CONTEXT_DIM]; CONTEXT_DIM];
        let mut ok = true;
        for i in 0..CONTEXT_DIM {
            for j in 0..=i {
                let mut sum = a[i][j] + if i == j { jitter } else { 0.0 };
                for (&lik, &ljk) in l[i].iter().zip(l[j].iter()).take(j) {
                    sum -= lik * ljk;
                }
                if i == j {
                    if !sum.is_finite() || sum <= 1e-12 {
                        ok = false;
                        break;
                    }
                    l[i][j] = sum.sqrt();
                } else {
                    l[i][j] = sum / l[j][j];
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            return l;
        }
        jitter = if attempt == 0 { 1e-6 } else { jitter * 100.0 };
    }

    // Unreachable for valid lambda_r * I + PSD, but fail-safe to identity.
    let mut eye = [[0.0_f64; CONTEXT_DIM]; CONTEXT_DIM];
    for (i, row) in eye.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    eye
}

/// Forward substitution solving `L * y = rhs`.
#[must_use]
pub fn solve_lower(l: &[[f64; CONTEXT_DIM]; CONTEXT_DIM], rhs: &ContextVec) -> ContextVec {
    let mut y = [0.0_f64; CONTEXT_DIM];
    for i in 0..CONTEXT_DIM {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= l[i][k] * y[k];
        }
        y[i] = sum / l[i][i];
    }
    y
}

/// Backward substitution solving `L^T * x = y`.
#[must_use]
pub fn solve_upper_transpose(l: &[[f64; CONTEXT_DIM]; CONTEXT_DIM], y: &ContextVec) -> ContextVec {
    let mut x = [0.0_f64; CONTEXT_DIM];
    for i in (0..CONTEXT_DIM).rev() {
        let mut sum = y[i];
        for k in (i + 1)..CONTEXT_DIM {
            sum -= l[k][i] * x[k];
        }
        x[i] = sum / l[i][i];
    }
    x
}

/// Solves `A * x = b` via precomputed Cholesky factor `L` (`L L^T = A`).
#[must_use]
pub fn cholesky_solve(l: &[[f64; CONTEXT_DIM]; CONTEXT_DIM], b: &ContextVec) -> ContextVec {
    let y = solve_lower(l, b);
    solve_upper_transpose(l, &y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn unit_phi(idx: usize) -> ContextVec {
        let mut p = [0.0_f64; CONTEXT_DIM];
        p[idx % CONTEXT_DIM] = 1.0;
        p
    }

    #[test]
    fn skips_linear_update_when_ev0_is_zero_vdp() {
        let mut bandit = ContextualBandit::new("shard-0", BanditConfig::default());
        let arm = BanditArmKey::new("hackerone:vdp", Stage::TargetedDetection);
        let phi = unit_phi(3);
        let q = bandit.quote(
            arm.clone(),
            0.0,
            2.0,
            &phi,
            ExploreMode::DeterministicLinUcb,
        );
        assert_eq!(q.utility_per_pod_sec, 0.0);

        bandit.record_feedback(&BanditFeedback {
            decision_id: q.decision_id,
            arm,
            fallback_context: None,
            outcome: FeedbackKind::Immediate(ProxyOutcome::ValidSignal {
                reward: 0.5,
                confidence_weight: 0.8,
            }),
        });

        let state = bandit.export_crdt_state();
        let shard = state.shards.get("shard-0").expect("shard-0 exists");
        assert_eq!(
            shard.lin_updates, 0,
            "EV_0 == 0 must skip linear residual update"
        );
        assert!(shard.lin_b.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn deterministic_linucb_and_seeded_lints_are_reproducible() {
        let arm = BanditArmKey::new("hackerone:acme", Stage::CrawlAndArtifactDiff);
        let phi = unit_phi(5);

        let mut b1 = ContextualBandit::new("s0", BanditConfig::default());
        let mut b2 = ContextualBandit::new("s0", BanditConfig::default());

        for _ in 0..10 {
            let q1 = b1.quote(
                arm.clone(),
                12.0,
                2.0,
                &phi,
                ExploreMode::DeterministicLinUcb,
            );
            let q2 = b2.quote(
                arm.clone(),
                12.0,
                2.0,
                &phi,
                ExploreMode::DeterministicLinUcb,
            );
            assert!((q1.utility_per_pod_sec - q2.utility_per_pod_sec).abs() < 1e-12);
            assert!((q1.uncertainty_sigma - q2.uncertainty_sigma).abs() < 1e-12);

            let t1 = b1.quote(arm.clone(), 12.0, 2.0, &phi, ExploreMode::ThompsonSampling);
            let t2 = b2.quote(arm.clone(), 12.0, 2.0, &phi, ExploreMode::ThompsonSampling);
            assert!((t1.utility_per_pod_sec - t2.utility_per_pod_sec).abs() < 1e-12);
        }
    }

    #[test]
    fn two_speed_delayed_credit_assignment_updates_posterior_and_dup_rate() {
        let mut bandit = ContextualBandit::new("s0", BanditConfig::default());
        let arm = BanditArmKey::new("bugcrowd:corp", Stage::TargetedDetection);
        let phi = unit_phi(1);

        let q1 = bandit.quote(
            arm.clone(),
            20.0,
            3.5,
            &phi,
            ExploreMode::DeterministicLinUcb,
        );
        let q2 = bandit.quote(
            arm.clone(),
            20.0,
            3.5,
            &phi,
            ExploreMode::DeterministicLinUcb,
        );

        bandit.record_feedback(&BanditFeedback {
            decision_id: q1.decision_id,
            arm: arm.clone(),
            fallback_context: None,
            outcome: FeedbackKind::Delayed(DelayedOutcome::TriagedValid {
                bounty_usd: 2500.0,
                severity: FindingSeverity::High,
            }),
        });
        bandit.record_feedback(&BanditFeedback {
            decision_id: q2.decision_id,
            arm: arm.clone(),
            fallback_context: None,
            outcome: FeedbackKind::Delayed(DelayedOutcome::Duplicate),
        });

        let post = bandit.arm_posterior(&arm);
        assert_eq!(post.observations, 2);
        assert!(post.alpha > 2.5);
        assert!(post.empirical_dup_rate > 0.45 && post.empirical_dup_rate < 0.55);
    }

    #[test]
    fn cholesky_remains_spd_over_500_random_discounted_updates() {
        let mut bandit = ContextualBandit::new("spd-test", BanditConfig::default());
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let arm = BanditArmKey::new("hackerone:spd", Stage::TargetedDetection);

        for step in 0..500 {
            let mut phi = [0.0_f64; CONTEXT_DIM];
            for slot in &mut phi {
                *slot = StandardNormal.sample(&mut rng);
            }
            let q = bandit.quote(
                arm.clone(),
                15.0 + (step % 5) as f64,
                2.0,
                &phi,
                ExploreMode::ThompsonSampling,
            );
            assert!(q.utility_per_pod_sec.is_finite() && q.utility_per_pod_sec >= 0.0);
            assert!(q.uncertainty_sigma.is_finite() && q.uncertainty_sigma >= 0.0);

            let outcome = if step % 7 == 0 {
                FeedbackKind::Immediate(ProxyOutcome::CorroboratedFinding {
                    severity: FindingSeverity::Medium,
                })
            } else if step % 5 == 0 {
                FeedbackKind::Immediate(ProxyOutcome::WafOrRateLimitStorm)
            } else {
                FeedbackKind::Immediate(ProxyOutcome::NoSignal)
            };
            bandit.record_feedback(&BanditFeedback {
                decision_id: q.decision_id,
                arm: arm.clone(),
                fallback_context: None,
                outcome,
            });
        }

        let (a, b) = bandit.aggregated_linear_system();
        let l = cholesky_decompose_spd(&a);
        // Verify exact reconstruction L * L^T == A within floating-point precision.
        for (i, row_a) in a.iter().enumerate() {
            assert!(l[i][i] > 0.0 && l[i][i].is_finite());
            for (j, &a_ij) in row_a.iter().enumerate() {
                let prod: f64 = l[i]
                    .iter()
                    .zip(l[j].iter())
                    .take(i.min(j) + 1)
                    .map(|(&lik, &ljk)| lik * ljk)
                    .sum();
                assert!(
                    (prod - a_ij).abs() < 1e-8,
                    "Cholesky mismatch at ({i},{j}): prod={prod}, a={a_ij}"
                );
            }
        }
        let w = cholesky_solve(&l, &b);
        assert!(w.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn crdt_merge_is_associative_commutative_and_idempotent() {
        let arm_a = BanditArmKey::new("h1:alpha", Stage::TargetedDetection);
        let arm_b = BanditArmKey::new("h1:beta", Stage::CrawlAndArtifactDiff);

        let mut s0 = ContextualBandit::new("shard-0", BanditConfig::default());
        let mut s1 = ContextualBandit::new("shard-1", BanditConfig::default());
        let mut s2 = ContextualBandit::new("shard-2", BanditConfig::default());

        let q0 = s0.quote(
            arm_a.clone(),
            10.0,
            2.0,
            &unit_phi(0),
            ExploreMode::DeterministicLinUcb,
        );
        s0.record_feedback(&BanditFeedback {
            decision_id: q0.decision_id,
            arm: arm_a.clone(),
            fallback_context: None,
            outcome: FeedbackKind::Immediate(ProxyOutcome::CorroboratedFinding {
                severity: FindingSeverity::High,
            }),
        });

        let q1 = s1.quote(
            arm_a.clone(),
            12.0,
            2.0,
            &unit_phi(1),
            ExploreMode::DeterministicLinUcb,
        );
        s1.record_feedback(&BanditFeedback {
            decision_id: q1.decision_id,
            arm: arm_a.clone(),
            fallback_context: None,
            outcome: FeedbackKind::Immediate(ProxyOutcome::WafOrRateLimitStorm),
        });

        let q2 = s2.quote(
            arm_b.clone(),
            8.0,
            1.5,
            &unit_phi(2),
            ExploreMode::DeterministicLinUcb,
        );
        s2.record_feedback(&BanditFeedback {
            decision_id: q2.decision_id,
            arm: arm_b,
            fallback_context: None,
            outcome: FeedbackKind::Delayed(DelayedOutcome::TriagedValid {
                bounty_usd: 1500.0,
                severity: FindingSeverity::Medium,
            }),
        });

        let a = s0.export_crdt_state();
        let b = s1.export_crdt_state();
        let c = s2.export_crdt_state();

        // Idempotency: merge(A, A) == A
        assert_eq!(a.merged(&a), a);

        // Commutativity: merge(A, B) == merge(B, A)
        assert_eq!(a.merged(&b), b.merged(&a));

        // Associativity: merge(merge(A, B), C) == merge(A, merge(B, C))
        let lhs = a.merged(&b).merged(&c);
        let rhs = a.merged(&b.merged(&c));
        assert_eq!(lhs, rhs);

        // Aggregated system after fleet merge stays SPD
        s0.merge_crdt_state(&rhs);
        let (mat, _) = s0.aggregated_linear_system();
        let chol = cholesky_decompose_spd(&mat);
        assert!(chol.iter().enumerate().all(|(i, row)| row[i] > 0.99));
        assert_eq!(s0.arm_posterior(&arm_a).observations, 2);
    }

    #[test]
    fn cold_start_ramp_and_residual_clamping_hold() {
        let mut bandit = ContextualBandit::new("clamp-test", BanditConfig::default());
        let arm = BanditArmKey::new("h1:clamp", Stage::TargetedDetection);
        let phi = unit_phi(0);

        let q0 = bandit.quote(
            arm.clone(),
            1.0,
            1.0,
            &phi,
            ExploreMode::DeterministicLinUcb,
        );
        assert_eq!(q0.cold_start_rho, 0.0, "0 observations => rho_arm = 0");

        // Feed huge outlier bounty -> y_resid must stay clamped to <= +3.0
        bandit.record_feedback(&BanditFeedback {
            decision_id: q0.decision_id,
            arm: arm.clone(),
            fallback_context: None,
            outcome: FeedbackKind::Delayed(DelayedOutcome::TriagedValid {
                bounty_usd: 1_000_000_000.0,
                severity: FindingSeverity::Critical,
            }),
        });

        let state = bandit.export_crdt_state();
        let b0 = state.shards["clamp-test"].lin_b[0];
        assert!(
            (-3.0 - 1e-9..=3.0 + 1e-9).contains(&b0),
            "b[0] unclamped: {b0}"
        );

        // After 20 observations total, rho_arm should equal 20 / (20 + 20) = 0.5
        for _ in 0..19 {
            let q = bandit.quote(
                arm.clone(),
                10.0,
                1.0,
                &phi,
                ExploreMode::DeterministicLinUcb,
            );
            bandit.record_feedback(&BanditFeedback {
                decision_id: q.decision_id,
                arm: arm.clone(),
                fallback_context: None,
                outcome: FeedbackKind::Immediate(ProxyOutcome::NoSignal),
            });
        }
        let q20 = bandit.quote(arm, 10.0, 1.0, &phi, ExploreMode::DeterministicLinUcb);
        assert!((q20.cold_start_rho - 0.5).abs() < 1e-9);
    }

    #[test]
    fn y_resid_usd_scale_orders_50k_bounty_above_corroborated_above_no_signal() {
        // Exact #98 #1 counterexample: EV_0 = $200/ps, C_scan = 3.5 -> expected_r = $700.
        let arm = BanditArmKey::new("hackerone:flagship", Stage::TargetedDetection);
        let phi = unit_phi(0);

        let run_single = |outcome: FeedbackKind| -> f64 {
            let mut b = ContextualBandit::new("unit-check", BanditConfig::default());
            let q = b.quote(
                arm.clone(),
                200.0,
                3.5,
                &phi,
                ExploreMode::DeterministicLinUcb,
            );
            b.record_feedback(&BanditFeedback {
                decision_id: q.decision_id,
                arm: arm.clone(),
                fallback_context: None,
                outcome,
            });
            b.export_crdt_state().shards["unit-check"].lin_b[0]
        };

        let resid_50k = run_single(FeedbackKind::Delayed(DelayedOutcome::TriagedValid {
            bounty_usd: 50_000.0,
            severity: FindingSeverity::Critical,
        }));
        let resid_corrob_crit =
            run_single(FeedbackKind::Immediate(ProxyOutcome::CorroboratedFinding {
                severity: FindingSeverity::Critical,
            }));
        let resid_corrob_high =
            run_single(FeedbackKind::Immediate(ProxyOutcome::CorroboratedFinding {
                severity: FindingSeverity::High,
            }));
        let resid_no_signal = run_single(FeedbackKind::Immediate(ProxyOutcome::NoSignal));

        assert!(
            resid_50k > 0.8,
            "$50k critical bounty must yield strong positive residual, got {resid_50k}"
        );
        assert!(
            resid_corrob_crit > 0.0,
            "corroborated critical finding should be positive at EV_0=200/C=3.5, got {resid_corrob_crit}"
        );
        assert!(
            resid_no_signal < -2.0,
            "NoSignal must produce strong negative residual, got {resid_no_signal}"
        );
        assert!(
            resid_50k > resid_corrob_crit
                && resid_corrob_crit > resid_corrob_high
                && resid_corrob_high > resid_no_signal,
            "expected strict ordering 50k ({resid_50k}) > corrob_crit ({resid_corrob_crit}) > corrob_high ({resid_corrob_high}) > no_signal ({resid_no_signal})"
        );
    }

    #[test]
    fn cholesky_spd_stress_5000_extreme_collinear_and_subnormal_updates() {
        let mut bandit = ContextualBandit::new("spd-5000", BanditConfig::default());
        let arm = BanditArmKey::new("hackerone:stress", Stage::TargetedDetection);

        for step in 0..5_000_usize {
            let mut phi = [0.0_f64; CONTEXT_DIM];
            match step % 4 {
                0 => {
                    // Collinear ±6.0 extremes
                    let sign = if (step / 4) % 2 == 0 { 6.0 } else { -6.0 };
                    phi.fill(sign);
                }
                1 => {
                    // Subnormal magnitudes
                    for (i, slot) in phi.iter_mut().enumerate() {
                        *slot = if i % 2 == 0 { 1e-308 } else { -1e-308 };
                    }
                }
                2 => {
                    // Rank-2 subspace
                    phi[step % CONTEXT_DIM] = 4.5;
                    phi[(step + 7) % CONTEXT_DIM] = -3.2;
                }
                _ => {
                    // Single coordinate spike
                    phi[step % CONTEXT_DIM] = 6.0;
                }
            }

            let q = bandit.quote(
                arm.clone(),
                150.0,
                2.5,
                &phi,
                ExploreMode::DeterministicLinUcb,
            );
            assert!(q.utility_per_pod_sec.is_finite() && q.utility_per_pod_sec >= 0.0);
            let outcome = if step % 11 == 0 {
                FeedbackKind::Delayed(DelayedOutcome::TriagedValid {
                    bounty_usd: 12_000.0,
                    severity: FindingSeverity::High,
                })
            } else {
                FeedbackKind::Immediate(ProxyOutcome::NoSignal)
            };
            bandit.record_feedback(&BanditFeedback {
                decision_id: q.decision_id,
                arm: arm.clone(),
                fallback_context: None,
                outcome,
            });
        }

        let (a, b) = bandit.aggregated_linear_system();
        let l = cholesky_decompose_spd(&a);
        let mut max_recon_err = 0.0_f64;
        for (i, row_a) in a.iter().enumerate() {
            assert!(
                l[i][i] > 0.5 && l[i][i].is_finite(),
                "diag {i} = {}",
                l[i][i]
            );
            for (j, &a_ij) in row_a.iter().enumerate() {
                let prod: f64 = l[i]
                    .iter()
                    .zip(l[j].iter())
                    .take(i.min(j) + 1)
                    .map(|(&lik, &ljk)| lik * ljk)
                    .sum();
                max_recon_err = max_recon_err.max((prod - a_ij).abs());
            }
        }
        assert!(
            max_recon_err < 1e-8,
            "Cholesky reconstruction error too high after 5000 steps: {max_recon_err}"
        );

        let w = cholesky_solve(&l, &b);
        assert!(w.iter().all(|v| v.is_finite()));
        let mut res_sq = 0.0_f64;
        let mut b_sq = 0.0_f64;
        for i in 0..CONTEXT_DIM {
            let aw_i: f64 = a[i].iter().zip(w.iter()).map(|(&aij, &wj)| aij * wj).sum();
            res_sq += (aw_i - b[i]).powi(2);
            b_sq += b[i].powi(2);
        }
        let rel_err = res_sq.sqrt() / b_sq.sqrt().max(1e-12);
        assert!(rel_err < 1e-10, "Cholesky relative solve err = {rel_err}");
    }

    #[test]
    fn crdt_merge_from_equal_epoch_split_brain_is_commutative_and_associative() {
        let arm = BanditArmKey::new("h1:split", Stage::TargetedDetection);

        // Create 3 divergent replicas sharing the SAME shard_id and SAME epoch == 1
        let make_replica = |bounty: f64| -> BanditCrdtState {
            let mut b = ContextualBandit::new("shared-shard", BanditConfig::default());
            let q = b.quote(
                arm.clone(),
                50.0,
                2.0,
                &unit_phi(2),
                ExploreMode::DeterministicLinUcb,
            );
            b.record_feedback(&BanditFeedback {
                decision_id: q.decision_id,
                arm: arm.clone(),
                fallback_context: None,
                outcome: FeedbackKind::Delayed(DelayedOutcome::TriagedValid {
                    bounty_usd: bounty,
                    severity: FindingSeverity::High,
                }),
            });
            b.export_crdt_state()
        };

        let r1 = make_replica(500.0);
        let r2 = make_replica(5_000.0);
        let r3 = make_replica(25_000.0);
        assert_eq!(r1.shards["shared-shard"].epoch, 1);
        assert_eq!(r2.shards["shared-shard"].epoch, 1);
        assert_eq!(r3.shards["shared-shard"].epoch, 1);
        assert_ne!(r1, r2);

        // Commutative merge_from on equal epoch
        let mut m12 = r1.clone();
        m12.merge_from(&r2);
        let mut m21 = r2.clone();
        m21.merge_from(&r1);
        assert_eq!(m12, m21, "equal-epoch merge_from must be commutative");

        // Associative across all 3 equal-epoch replicas
        let mut lhs = r1.clone();
        lhs.merge_from(&r2);
        lhs.merge_from(&r3);
        let mut rhs_inner = r2.clone();
        rhs_inner.merge_from(&r3);
        let mut rhs = r1.clone();
        rhs.merge_from(&rhs_inner);
        assert_eq!(lhs, rhs, "equal-epoch merge_from must be associative");

        // Idempotent
        let before = lhs.clone();
        lhs.merge_from(&before);
        assert_eq!(lhs, before);
    }

    #[test]
    fn nan_and_inf_context_and_config_never_poison_bandit() {
        let poison_cfg = BanditConfig {
            discount_gamma: f64::NAN,
            ridge_lambda: f64::NAN,
            cold_start_warm_n: f64::NAN,
            ts_scale_nu: f64::INFINITY,
            ucb_alpha: f64::NAN,
            prior_alpha: f64::NAN,
            prior_beta: f64::NEG_INFINITY,
            prior_gamma_k: f64::NAN,
            prior_gamma_lambda: f64::NAN,
            max_pending_decisions: 16,
            rng_seed: 7,
        };
        let mut bandit = ContextualBandit::new("nan-pod", poison_cfg);
        let arm = BanditArmKey::new("h1:nan", Stage::HttpTlsFingerprint);
        let mut nan_phi = [f64::NAN; CONTEXT_DIM];
        nan_phi[0] = f64::INFINITY;
        nan_phi[1] = f64::NEG_INFINITY;

        let q_ucb = bandit.quote(
            arm.clone(),
            f64::NAN,
            f64::NEG_INFINITY,
            &nan_phi,
            ExploreMode::DeterministicLinUcb,
        );
        assert!(q_ucb.utility_per_pod_sec.is_finite() && q_ucb.utility_per_pod_sec == 0.0);
        assert!(q_ucb.uncertainty_sigma.is_finite() && q_ucb.uncertainty_sigma >= 0.0);

        let q_ts = bandit.quote(
            arm.clone(),
            100.0,
            2.0,
            &nan_phi,
            ExploreMode::ThompsonSampling,
        );
        assert!(q_ts.utility_per_pod_sec.is_finite() && q_ts.utility_per_pod_sec > 0.0);

        bandit.record_feedback(&BanditFeedback {
            decision_id: q_ts.decision_id,
            arm: arm.clone(),
            fallback_context: None,
            outcome: FeedbackKind::Delayed(DelayedOutcome::TriagedValid {
                bounty_usd: f64::INFINITY,
                severity: FindingSeverity::Critical,
            }),
        });

        let post = bandit.arm_posterior(&arm);
        assert!(post.alpha.is_finite() && post.beta.is_finite());
        assert!(post.gamma_k.is_finite() && post.gamma_lambda.is_finite());
        let (a, b) = bandit.aggregated_linear_system();
        assert!(a.iter().flatten().all(|v| v.is_finite()));
        assert!(b.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn two_speed_replay_dedup_allows_immediate_plus_delayed_and_blocks_duplicates() {
        let mut bandit = ContextualBandit::new("dedup-pod", BanditConfig::default());
        let arm = BanditArmKey::new("h1:dedup", Stage::TargetedDetection);
        let phi = unit_phi(4);

        let q = bandit.quote(
            arm.clone(),
            40.0,
            2.0,
            &phi,
            ExploreMode::DeterministicLinUcb,
        );

        let imm = BanditFeedback {
            decision_id: q.decision_id.clone(),
            arm: arm.clone(),
            fallback_context: None,
            outcome: FeedbackKind::Immediate(ProxyOutcome::ConfirmedFalsePositive),
        };
        assert!(bandit.record_feedback_checked(&imm));
        assert!(
            !bandit.record_feedback_checked(&imm),
            "replayed Immediate must be skipped"
        );
        assert_eq!(bandit.arm_posterior(&arm).observations, 1);

        // Delayed feedback on the SAME decision_id IS allowed once
        let del = BanditFeedback {
            decision_id: q.decision_id.clone(),
            arm: arm.clone(),
            fallback_context: None,
            outcome: FeedbackKind::Delayed(DelayedOutcome::NotApplicable),
        };
        assert!(bandit.record_feedback_checked(&del));
        let snap_after_first = bandit.export_crdt_state();
        assert_eq!(bandit.arm_posterior(&arm).observations, 2);

        // Replaying the same Delayed feedback MUST be a complete no-op
        assert!(
            !bandit.record_feedback_checked(&del),
            "replayed Delayed must be skipped"
        );
        assert_eq!(bandit.export_crdt_state(), snap_after_first);

        // Fallback context works when decision_id was never seen locally
        let fb_fallback = BanditFeedback {
            decision_id: "remote_dec_99".into(),
            arm: arm.clone(),
            fallback_context: Some(DecisionSnapshot {
                arm: arm.clone(),
                phi: phi.to_vec(),
                ev0: 100.0,
                cost_pod_sec: 2.0,
            }),
            outcome: FeedbackKind::Immediate(ProxyOutcome::ValidSignal {
                reward: 1.5,
                confidence_weight: 0.9,
            }),
        };
        assert!(bandit.record_feedback_checked(&fb_fallback));
        assert_eq!(bandit.arm_posterior(&arm).observations, 3);
    }

    #[test]
    fn solve_lower_and_solve_upper_transpose_and_context_vector_tech_clusters() {
        // Direct verification of solve_lower & solve_upper_transpose on a non-trivial SPD matrix
        let mut a = [[0.0_f64; CONTEXT_DIM]; CONTEXT_DIM];
        for i in 0..CONTEXT_DIM {
            a[i][i] = 4.0 + (i as f64) * 0.25;
            if i + 1 < CONTEXT_DIM {
                a[i][i + 1] = 0.75;
                a[i + 1][i] = 0.75;
            }
        }
        let l = cholesky_decompose_spd(&a);
        let rhs: ContextVec = core::array::from_fn(|i| (i as f64) * 0.3 - 2.0);
        let y = solve_lower(&l, &rhs);
        for i in 0..CONTEXT_DIM {
            let ly_i: f64 = (0..=i).map(|k| l[i][k] * y[k]).sum();
            assert!((ly_i - rhs[i]).abs() < 1e-11);
        }
        let x = solve_upper_transpose(&l, &y);
        for i in 0..CONTEXT_DIM {
            let ltx_i: f64 = (i..CONTEXT_DIM).map(|k| l[k][i] * x[k]).sum();
            assert!((ltx_i - y[i]).abs() < 1e-11);
        }

        // Indefinite matrix gracefully falls back without NaN/Inf
        let bad = [[-1e9_f64; CONTEXT_DIM]; CONTEXT_DIM];
        let l_fallback = cholesky_decompose_spd(&bad);
        assert!(l_fallback
            .iter()
            .enumerate()
            .all(|(i, r)| r[i] > 0.0 && r[i].is_finite()));

        // build_context_vector: "javascript" must map to phi[17] (JS/Node), NOT phi[15] (JVM)!
        let bd = ValuationBreakdown {
            expected_payout_usd: 1000.0,
            bounty_multiplier: 1.0,
            safe_harbor_multiplier: 1.0,
            responsiveness_quality: 0.8,
            unique_survival: 0.7,
            v_prog: 560.0,
            m_delta: 2.0,
            r_surf: 1.5,
            p_tech: 1.4,
            c_scan: 2.0,
            ev_per_pod_sec: 120.0,
        };
        let prog = ProgramMetrics::default();
        let js_asset = AssetObservables {
            technologies: vec![
                "JavaScript".into(),
                "PHP".into(),
                "Python".into(),
                "GraphQL".into(),
                "AWS".into(),
            ],
            ..AssetObservables::default()
        };
        let phi_js =
            build_context_vector(&bd, &prog, &js_asset, Stage::PassiveRecon, 1.0, 0.5, false);
        assert_eq!(
            phi_js[15], 0.0,
            "JavaScript must NOT trigger JVM cluster phi[15]"
        );
        assert_eq!(phi_js[16], 1.0, "PHP cluster");
        assert_eq!(phi_js[17], 1.0, "JavaScript -> JS/Node cluster");
        assert_eq!(phi_js[18], 1.0, "Python cluster");
        assert_eq!(phi_js[19], 1.0, "GraphQL cluster");
        assert_eq!(phi_js[20], 1.0, "AWS/K8s cluster");
        assert_eq!(phi_js[7 + Stage::PassiveRecon.index()], 1.0);

        let java_asset = AssetObservables {
            technologies: vec!["Java".into()],
            ..AssetObservables::default()
        };
        let phi_java = build_context_vector(
            &bd,
            &prog,
            &java_asset,
            Stage::VerificationAndCvd,
            0.0,
            0.0,
            true,
        );
        assert_eq!(phi_java[15], 1.0, "Java must trigger JVM cluster phi[15]");
        assert_eq!(phi_java[17], 0.0);
        assert_eq!(phi_java[7 + Stage::VerificationAndCvd.index()], 1.0);
        assert_eq!(phi_java[22], 1.0);
    }

    #[test]
    fn contextual_bandit_learns_positive_multiplier_for_50k_bounties_vs_no_signal() {
        let mut bandit = ContextualBandit::new("learn-pod", BanditConfig::default());
        let arm = BanditArmKey::new("hackerone:enterprise", Stage::TargetedDetection);
        let phi_good = unit_phi(0);
        let phi_bad = unit_phi(1);

        for _ in 0..12 {
            let qg = bandit.quote(
                arm.clone(),
                200.0,
                3.5,
                &phi_good,
                ExploreMode::DeterministicLinUcb,
            );
            bandit.record_feedback(&BanditFeedback {
                decision_id: qg.decision_id,
                arm: arm.clone(),
                fallback_context: None,
                outcome: FeedbackKind::Delayed(DelayedOutcome::TriagedValid {
                    bounty_usd: 50_000.0,
                    severity: FindingSeverity::Critical,
                }),
            });

            let qb = bandit.quote(
                arm.clone(),
                200.0,
                3.5,
                &phi_bad,
                ExploreMode::DeterministicLinUcb,
            );
            bandit.record_feedback(&BanditFeedback {
                decision_id: qb.decision_id,
                arm: arm.clone(),
                fallback_context: None,
                outcome: FeedbackKind::Immediate(ProxyOutcome::NoSignal),
            });
        }

        // Evaluate pure exploitation (ucb_alpha = 0) to verify learned contextual lift direction
        let mut eval_bandit = ContextualBandit::new(
            "eval-pod",
            BanditConfig {
                ucb_alpha: 0.0,
                ..BanditConfig::default()
            },
        );
        eval_bandit.merge_crdt_state(&bandit.export_crdt_state());
        let q_good = eval_bandit.quote(
            arm.clone(),
            200.0,
            3.5,
            &phi_good,
            ExploreMode::DeterministicLinUcb,
        );
        let q_bad = eval_bandit.quote(arm, 200.0, 3.5, &phi_bad, ExploreMode::DeterministicLinUcb);
        assert!(
            q_good.contextual_multiplier > 1.5,
            "50k bounty feature should get >1.5x lift, got {}",
            q_good.contextual_multiplier
        );
        assert!(
            q_bad.contextual_multiplier < 0.5,
            "NoSignal feature should get <0.5x penalty, got {}",
            q_bad.contextual_multiplier
        );
        assert!(q_good.utility_per_pod_sec > q_bad.utility_per_pod_sec * 3.0);
    }

    #[test]
    fn linucb_exploration_bonus_and_lints_favor_high_yield_arm() {
        let good_arm = BanditArmKey::new("h1:gold", Stage::TargetedDetection);
        let bad_arm = BanditArmKey::new("h1:waf", Stage::TargetedDetection);
        let phi = unit_phi(6);

        let mut low_ucb = ContextualBandit::new(
            "u0",
            BanditConfig {
                ucb_alpha: 0.1,
                ..BanditConfig::default()
            },
        );
        let mut high_ucb = ContextualBandit::new(
            "u1",
            BanditConfig {
                ucb_alpha: 1.0,
                ..BanditConfig::default()
            },
        );
        let q_lo = low_ucb.quote(
            good_arm.clone(),
            50.0,
            2.0,
            &phi,
            ExploreMode::DeterministicLinUcb,
        );
        let q_hi = high_ucb.quote(
            good_arm.clone(),
            50.0,
            2.0,
            &phi,
            ExploreMode::DeterministicLinUcb,
        );
        assert!(q_hi.utility_per_pod_sec > q_lo.utility_per_pod_sec);

        // Train good_arm vs bad_arm and check both LinUCB and average LinTS prefer good_arm
        let mut bandit = ContextualBandit::new("cmp", BanditConfig::default());
        for _ in 0..30 {
            let qg = bandit.quote(
                good_arm.clone(),
                50.0,
                2.0,
                &phi,
                ExploreMode::DeterministicLinUcb,
            );
            bandit.record_feedback(&BanditFeedback {
                decision_id: qg.decision_id,
                arm: good_arm.clone(),
                fallback_context: None,
                outcome: FeedbackKind::Immediate(ProxyOutcome::CorroboratedFinding {
                    severity: FindingSeverity::High,
                }),
            });

            let qb = bandit.quote(
                bad_arm.clone(),
                50.0,
                2.0,
                &phi,
                ExploreMode::DeterministicLinUcb,
            );
            bandit.record_feedback(&BanditFeedback {
                decision_id: qb.decision_id,
                arm: bad_arm.clone(),
                fallback_context: None,
                outcome: FeedbackKind::Immediate(ProxyOutcome::WafOrRateLimitStorm),
            });
        }

        let ucb_good = bandit.quote(
            good_arm.clone(),
            50.0,
            2.0,
            &phi,
            ExploreMode::DeterministicLinUcb,
        );
        let ucb_bad = bandit.quote(
            bad_arm.clone(),
            50.0,
            2.0,
            &phi,
            ExploreMode::DeterministicLinUcb,
        );
        assert!(ucb_good.utility_per_pod_sec > ucb_bad.utility_per_pod_sec * 2.0);

        let mut ts_good_sum = 0.0_f64;
        let mut ts_bad_sum = 0.0_f64;
        for _ in 0..20 {
            ts_good_sum += bandit
                .quote(
                    good_arm.clone(),
                    50.0,
                    2.0,
                    &phi,
                    ExploreMode::ThompsonSampling,
                )
                .utility_per_pod_sec;
            ts_bad_sum += bandit
                .quote(
                    bad_arm.clone(),
                    50.0,
                    2.0,
                    &phi,
                    ExploreMode::ThompsonSampling,
                )
                .utility_per_pod_sec;
        }
        assert!(ts_good_sum > ts_bad_sum * 2.0);
    }

    #[test]
    fn crdt_merge_from_prefers_higher_epoch_and_canonicalizes_signed_zero() {
        let mut b = ContextualBandit::new("s0", BanditConfig::default());
        let arm = BanditArmKey::new("h1:ep", Stage::TargetedDetection);
        let q1 = b.quote(
            arm.clone(),
            20.0,
            1.0,
            &unit_phi(0),
            ExploreMode::DeterministicLinUcb,
        );
        b.record_feedback(&BanditFeedback {
            decision_id: q1.decision_id,
            arm: arm.clone(),
            fallback_context: None,
            outcome: FeedbackKind::Immediate(ProxyOutcome::NoSignal),
        });
        let ep1 = b.export_crdt_state();

        let q2 = b.quote(
            arm.clone(),
            20.0,
            1.0,
            &unit_phi(0),
            ExploreMode::DeterministicLinUcb,
        );
        b.record_feedback(&BanditFeedback {
            decision_id: q2.decision_id,
            arm,
            fallback_context: None,
            outcome: FeedbackKind::Immediate(ProxyOutcome::CorroboratedFinding {
                severity: FindingSeverity::Medium,
            }),
        });
        let ep2 = b.export_crdt_state();
        assert_eq!(ep1.shards["s0"].epoch, 1);
        assert_eq!(ep2.shards["s0"].epoch, 2);

        // Merging lower epoch into higher epoch keeps higher epoch
        let mut higher = ep2.clone();
        higher.merge_from(&ep1);
        assert_eq!(higher, ep2);

        // Merging higher epoch into lower epoch advances to higher epoch
        let mut lower = ep1.clone();
        lower.merge_from(&ep2);
        assert_eq!(lower, ep2);

        // Signed -0.0 and +0.0 hash identically
        let mut pos_z = ShardSufficientStats::default();
        let mut neg_z = ShardSufficientStats::default();
        pos_z.lin_b[0] = 0.0;
        neg_z.lin_b[0] = -0.0;
        assert_eq!(shard_state_digest(&pos_z), shard_state_digest(&neg_z));
    }

    proptest! {
        #[test]
        fn prop_cholesky_always_spd_for_random_rank1_updates(
            steps in prop::collection::vec(
                (prop::array::uniform24(-5.0_f64..5.0_f64), -10.0_f64..10.0_f64),
                1..40
            )
        ) {
            let mut bandit = ContextualBandit::new("prop-shard", BanditConfig::default());
            let arm = BanditArmKey::new("h1:prop", Stage::HttpTlsFingerprint);
            for (phi, r) in steps {
                let q = bandit.quote(arm.clone(), 5.0, 1.0, &phi, ExploreMode::DeterministicLinUcb);
                bandit.record_feedback(&BanditFeedback {
                    decision_id: q.decision_id,
                    arm: arm.clone(),
                    fallback_context: None,
                    outcome: FeedbackKind::Immediate(ProxyOutcome::ValidSignal {
                        reward: r.abs(),
                        confidence_weight: 0.5,
                    }),
                });
            }
            let (mat, b) = bandit.aggregated_linear_system();
            let l = cholesky_decompose_spd(&mat);
            for (i, row_l) in l.iter().enumerate() {
                prop_assert!(row_l[i] > 0.0 && row_l[i].is_finite());
            }
            let w = cholesky_solve(&l, &b);
            prop_assert!(w.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn cached_cholesky_matches_fresh_solve_across_quotes_feedback_and_crdt_merge() {
        let mut bandit = ContextualBandit::new("cache-s0", BanditConfig::default());
        let mut peer = ContextualBandit::new("cache-s1", BanditConfig::default());
        let arm = BanditArmKey::new("h1:cache", Stage::TargetedDetection);

        let verify_cache_parity = |b: &mut ContextualBandit, phi: &ContextVec| {
            let q = b.quote(
                arm.clone(),
                50.0,
                2.0,
                phi,
                ExploreMode::DeterministicLinUcb,
            );
            let (a_mat, b_vec) = b.aggregated_linear_system();
            let l_ref = cholesky_decompose_spd(&a_mat);
            let w_ref = cholesky_solve(&l_ref, &b_vec);
            let linv_phi = solve_lower(&l_ref, &sanitize_context(phi));
            let expected_sigma = linv_phi.iter().map(|v| v * v).sum::<f64>().sqrt();
            let expected_mult = (dot(&w_ref, &sanitize_context(phi))
                + b.config.ucb_alpha * expected_sigma)
                .clamp(-1.5, 1.5)
                .exp();
            assert!(
                (q.uncertainty_sigma - expected_sigma).abs() < 1e-12,
                "sigma mismatch: got {}, expected {expected_sigma}",
                q.uncertainty_sigma
            );
            assert!(
                (q.contextual_multiplier - expected_mult).abs() < 1e-12,
                "mult mismatch: got {}, expected {expected_mult}",
                q.contextual_multiplier
            );
            q
        };

        // 1. Multiple consecutive quotes hit cache identically
        let phi_a = unit_phi(2);
        let phi_b = unit_phi(9);
        let q1 = verify_cache_parity(&mut bandit, &phi_a);
        let _q2 = verify_cache_parity(&mut bandit, &phi_b);

        // 2. Non-zero feedback invalidates cache and matches fresh Cholesky solve
        bandit.record_feedback(&BanditFeedback {
            decision_id: q1.decision_id,
            arm: arm.clone(),
            fallback_context: None,
            outcome: FeedbackKind::Delayed(DelayedOutcome::TriagedValid {
                bounty_usd: 8_000.0,
                severity: FindingSeverity::High,
            }),
        });
        let _q3 = verify_cache_parity(&mut bandit, &phi_a);
        let _q4 = verify_cache_parity(&mut bandit, &phi_b);

        // 3. CRDT shard merge invalidates cache and matches fresh Cholesky solve
        let qp = peer.quote(
            arm.clone(),
            75.0,
            1.5,
            &phi_b,
            ExploreMode::DeterministicLinUcb,
        );
        peer.record_feedback(&BanditFeedback {
            decision_id: qp.decision_id,
            arm: arm.clone(),
            fallback_context: None,
            outcome: FeedbackKind::Immediate(ProxyOutcome::CorroboratedFinding {
                severity: FindingSeverity::Critical,
            }),
        });
        bandit.merge_crdt_state(&peer.export_crdt_state());
        let _q5 = verify_cache_parity(&mut bandit, &phi_a);
        let _q6 = verify_cache_parity(&mut bandit, &phi_b);
    }
}
