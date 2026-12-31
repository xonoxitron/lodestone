//! Information-Theoretic Multi-Hypothesis EIG Planner & Passive Role-Policy Matrix Invariant
//! Solver (`eig_policy`).
//!
//! Authorized, scope-governed analytical decision theory for autonomous pentest and bug bounty
//! assessment — zero custom exploit payloads, zero credential storage, zero external dependencies:
//! - [`ExpectedInformationGainPlanner`] (Lindley 1956; Bayesian Optimal Experimental Design):
//!   maintains a normalized joint belief simplex `b in Delta^{H-1}` across competing hypotheses
//!   on an asset together with Dirichlet-updated observation likelihoods `P(O | H_i, a)` over
//!   closed non-destructive [`ProbeAction`]s. Computes exact mutual information in Shannon bits
//!   (`EIG(a; b) = H_2(b) - sum_o P(o | a, b) H_2(P(H | o, a, b)) >= 0`), compliance-weighted
//!   information ROI (`EIG_ROI = EIG * E_b[V_net] / (c_step * (1 + lambda_risk * r_compliance))`),
//!   exact Bayesian posterior updates, and exact multi-action submodular mutual information.
//! - [`RolePolicyMatrixSolver`]: offline black-box RBAC/ABAC/multi-tenant access-control tensor
//!   (`Role x ResourceTemplate x PolicyVerb -> PolicyCellState`) built strictly from passive
//!   OpenAPI/GraphQL specifications and authorized read-only differential verdicts
//!   ([`lodestone_core::AuthDiffVerdict`]). Infers role partial order `(R, <=)`, checks algebraic
//!   access-control invariants (*Privilege Inversion*, *Cross-Tenant Symmetry Gap*, and
//!   *Verb/Method Symmetry Gap*), and computes marginal test-account provisioning ROI
//!   ([`TestAccountRoiPlan`]) for `1` vs `2` peer vs privileged roles.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use lodestone_core::{AuthDiffVerdict, ProbeAction, SecretRedactor};
use serde::{Deserialize, Serialize};

use crate::ev::{sanitize_nonneg, sanitize_pos, sanitize_range};
use crate::step_planner::default_action_step_cost;

/// Number of canonical discrete observation buckets per closed [`ProbeAction`].
pub const NUM_OUTCOME_BUCKETS: usize = 4;

/// Hard upper bound on competing hypotheses in one joint asset belief simplex (pod RAM / CPU cap).
pub const MAX_JOINT_HYPOTHESES: usize = 32;

/// Hard upper bound on tracked policy observations inside one [`RolePolicyMatrixSolver`].
pub const MAX_POLICY_CELLS: usize = 8_192;

/// Hard upper bound on Dirichlet likelihood table entries inside [`ExpectedInformationGainPlanner`].
pub const MAX_DIRICHLET_ENTRIES: usize = 1_024;

/// Compile-time attestation that `eig_policy` is strictly passive/analytical with zero auto-submit.
pub const EIG_POLICY_PASSIVE_ONLY: bool = true;

/// Discrete observation outcome bucket returned by a bounded non-destructive [`ProbeAction`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeOutcomeBucket {
    /// Expected benign / baseline / clean deny response (no anomaly).
    NoSignal = 0,
    /// Mild structural, header, or metadata anomaly consistent with multiple hypotheses.
    WeakAnomaly = 1,
    /// Clear passive or read-only differential anomaly strongly separating hypotheses.
    StrongDifferential = 2,
    /// WAF/429/auth-wall or non-diagnostic block yielding minimal separation.
    ComplianceBlock = 3,
}

impl ProbeOutcomeBucket {
    /// All four canonical observation outcome buckets in index order `0..4`.
    pub const ALL: [Self; NUM_OUTCOME_BUCKETS] = [
        Self::NoSignal,
        Self::WeakAnomaly,
        Self::StrongDifferential,
        Self::ComplianceBlock,
    ];

    /// Zero-based array index (`0..4`).
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Canonical compliance-risk weight `r_compliance(a) in [0.0, 1.0]` for each closed [`ProbeAction`].
///
/// Strictly passive/offline actions carry near-zero risk while broader active-safe checks carry
/// higher weight so `EIG_ROI` naturally prefers cheap, ultra-low-risk disambiguators first.
#[must_use]
pub const fn default_action_compliance_risk(action: ProbeAction) -> f64 {
    match action {
        ProbeAction::PassiveInspect => 0.01,
        ProbeAction::WhiteboxStaticBridge => 0.02,
        ProbeAction::ArtifactDiff => 0.04,
        ProbeAction::HttpFingerprint => 0.05,
        ProbeAction::TakeoverAudit => 0.08,
        ProbeAction::JwtOauthCheck => 0.12,
        ProbeAction::CorsOriginCheck => 0.15,
        ProbeAction::RedirectCanaryCheck => 0.18,
        ProbeAction::GraphqlBoundaryCheck => 0.20,
        ProbeAction::AuthzDiffCheck => 0.25,
        ProbeAction::SafeParamProbe => 0.30,
        ProbeAction::TargetedNuclei => 0.45,
    }
}

/// Closed list of all 12 allowlisted non-destructive [`ProbeAction`] variants.
pub const ALL_CLOSED_ACTIONS: [ProbeAction; 12] = [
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

/// Normalizes an arbitrary non-negative weight slice into a valid probability simplex
/// (`sum == 1.0`, every entry finite in `[0.0, 1.0]`).
///
/// Falls back to the uniform distribution `1 / n` if all weights are zero or non-finite.
#[must_use]
pub fn normalize_simplex(weights: &[f64]) -> Vec<f64> {
    let n = weights.len();
    if n == 0 {
        return Vec::new();
    }
    let mut cleaned: Vec<f64> = weights
        .iter()
        .map(|&w| sanitize_nonneg(w, 0.0).min(1e150))
        .collect();
    let sum: f64 = cleaned.iter().sum();
    if !sum.is_finite() || sum <= 1e-300 {
        let u = 1.0 / (n as f64);
        return vec![u; n];
    }
    for p in &mut cleaned {
        *p = (*p / sum).clamp(0.0, 1.0);
    }
    // Second pass corrects any tiny ULP drift so sum == 1.0 to machine precision.
    let s2: f64 = cleaned.iter().sum();
    if s2.is_finite() && s2 > 0.0 {
        for p in &mut cleaned {
            *p /= s2;
        }
    }
    cleaned
}

/// Bitmask position for each closed allowlisted [`ProbeAction`] variant (`0..12`).
#[inline]
const fn probe_action_bit(action: ProbeAction) -> u16 {
    match action {
        ProbeAction::PassiveInspect => 1 << 0,
        ProbeAction::HttpFingerprint => 1 << 1,
        ProbeAction::ArtifactDiff => 1 << 2,
        ProbeAction::SafeParamProbe => 1 << 3,
        ProbeAction::CorsOriginCheck => 1 << 4,
        ProbeAction::RedirectCanaryCheck => 1 << 5,
        ProbeAction::AuthzDiffCheck => 1 << 6,
        ProbeAction::JwtOauthCheck => 1 << 7,
        ProbeAction::TakeoverAudit => 1 << 8,
        ProbeAction::GraphqlBoundaryCheck => 1 << 9,
        ProbeAction::TargetedNuclei => 1 << 10,
        ProbeAction::WhiteboxStaticBridge => 1 << 11,
    }
}

/// Normalizes up to `MAX_JOINT_HYPOTHESES` weights into a stack-allocated simplex slice,
/// returning the written length `h <= MAX_JOINT_HYPOTHESES` with zero heap allocation.
#[inline]
fn normalize_simplex_into(weights: &[f64], out: &mut [f64; MAX_JOINT_HYPOTHESES]) -> usize {
    let n = weights.len().min(MAX_JOINT_HYPOTHESES);
    if n == 0 {
        return 0;
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        let v = sanitize_nonneg(weights[i], 0.0).min(1e150);
        out[i] = v;
        sum += v;
    }
    if !sum.is_finite() || sum <= 1e-300 {
        let u = 1.0 / (n as f64);
        for slot in out.iter_mut().take(n) {
            *slot = u;
        }
        return n;
    }
    let mut s2 = 0.0_f64;
    for slot in out.iter_mut().take(n) {
        let p = (*slot / sum).clamp(0.0, 1.0);
        *slot = p;
        s2 += p;
    }
    if s2.is_finite() && s2 > 0.0 {
        for slot in out.iter_mut().take(n) {
            *slot /= s2;
        }
    }
    n
}

/// Computes Shannon entropy in bits directly on an already-normalized simplex (zero heap alloc).
#[inline]
fn shannon_entropy_bits_normalized(probs: &[f64]) -> f64 {
    if probs.len() <= 1 {
        return 0.0;
    }
    let mut h = 0.0_f64;
    for &pi in probs {
        if pi > 1e-300 {
            h -= pi * pi.log2();
        }
    }
    sanitize_nonneg(h, 0.0)
}

/// Computes Shannon entropy in **bits** (`log2`): `H_2(p) = -sum_i p_i log2(p_i) >= 0.0`.
#[must_use]
pub fn shannon_entropy_bits(probs: &[f64]) -> f64 {
    if probs.len() <= 1 {
        return 0.0;
    }
    if probs.len() <= MAX_JOINT_HYPOTHESES {
        let mut buf = [0.0_f64; MAX_JOINT_HYPOTHESES];
        let n = normalize_simplex_into(probs, &mut buf);
        return shannon_entropy_bits_normalized(&buf[..n]);
    }
    let p = normalize_simplex(probs);
    shannon_entropy_bits_normalized(&p)
}

/// Zero-allocation EIG calculation when `b` is already normalized and each row of `likelihoods`
/// is already normalized (stack fast path for `h <= MAX_JOINT_HYPOTHESES`).
#[inline]
fn compute_eig_bits_from_normalized(b: &[f64], rows: &[[f64; NUM_OUTCOME_BUCKETS]]) -> f64 {
    let h = b.len().min(rows.len());
    if h <= 1 {
        return 0.0;
    }
    let mut marginal = [0.0_f64; NUM_OUTCOME_BUCKETS];
    for i in 0..h {
        let bi = b[i];
        let row = rows[i];
        for o in 0..NUM_OUTCOME_BUCKETS {
            marginal[o] += bi * row[o];
        }
    }

    let mut mi = 0.0_f64;
    for o in 0..NUM_OUTCOME_BUCKETS {
        let po = marginal[o];
        if po <= 1e-300 {
            continue;
        }
        let inv_po = 1.0 / po;
        for i in 0..h {
            let r_io = rows[i][o];
            let joint = b[i] * r_io;
            if joint > 1e-300 {
                let ratio = r_io * inv_po;
                if ratio > 0.0 && ratio.is_finite() {
                    mi += joint * ratio.log2();
                }
            }
        }
    }

    if !mi.is_finite() || mi <= 1e-15 {
        0.0
    } else {
        mi.min((h as f64).log2())
    }
}

/// Computes exact Expected Information Gain (mutual information `I(H; O | a)`) in **Shannon bits**
/// given a belief distribution `belief` over `H` hypotheses and a row-stochastic likelihood matrix
/// `likelihoods` (`likelihoods[i][o] = P(O = o | H_i, a)`).
///
/// Uses the exact KL-divergence identity:
/// $$I(H; O \mid a) = \sum_{o} \sum_{i : b_i L_{i,o} > 0} b_i L_{i,o} \log_2\!\left(\frac{L_{i,o}}{p(o)}\right) \ge 0$$
/// which guarantees exact `0.0` for identical/uninformative likelihood rows and strict
/// non-negativity across all finite/degenerate inputs.
#[must_use]
pub fn compute_eig_bits(belief: &[f64], likelihoods: &[[f64; NUM_OUTCOME_BUCKETS]]) -> f64 {
    let h = belief.len().min(likelihoods.len());
    if h <= 1 {
        return 0.0;
    }
    if h <= MAX_JOINT_HYPOTHESES {
        let mut b_buf = [0.0_f64; MAX_JOINT_HYPOTHESES];
        let mut rows_buf = [[0.0_f64; NUM_OUTCOME_BUCKETS]; MAX_JOINT_HYPOTHESES];
        normalize_simplex_into(&belief[..h], &mut b_buf);
        for i in 0..h {
            rows_buf[i] = normalize_outcome_row(likelihoods[i]);
        }
        return compute_eig_bits_from_normalized(&b_buf[..h], &rows_buf[..h]);
    }

    let b = normalize_simplex(&belief[..h]);
    let mut rows: Vec<[f64; NUM_OUTCOME_BUCKETS]> = Vec::with_capacity(h);
    for row in likelihoods.iter().take(h) {
        rows.push(normalize_outcome_row(*row));
    }
    compute_eig_bits_from_normalized(&b, &rows)
}

/// Computes exact joint mutual information `I(H; O_1, ..., O_k)` in **Shannon bits** for a sequence
/// of up to `4` conditionally independent action likelihood matrices (`4^k <= 256` joint outcomes),
/// verifying submodular diminishing returns of sequential experiments.
#[must_use]
pub fn compute_joint_eig_bits(
    belief: &[f64],
    action_likelihoods: &[Vec<[f64; NUM_OUTCOME_BUCKETS]>],
) -> f64 {
    let h = belief.len();
    if h <= 1 || action_likelihoods.is_empty() {
        return 0.0;
    }
    let k = action_likelihoods.len().min(4);
    let b = normalize_simplex(belief);

    let mut norm_mats: Vec<Vec<[f64; NUM_OUTCOME_BUCKETS]>> = Vec::with_capacity(k);
    for mat in action_likelihoods.iter().take(k) {
        if mat.len() < h {
            return 0.0;
        }
        let rows: Vec<[f64; NUM_OUTCOME_BUCKETS]> = mat
            .iter()
            .take(h)
            .map(|&r| normalize_outcome_row(r))
            .collect();
        norm_mats.push(rows);
    }

    let total_outcomes = NUM_OUTCOME_BUCKETS.pow(k as u32);
    let mut mi = 0.0_f64;
    let mut hyp_probs = vec![0.0_f64; h];

    for code in 0..total_outcomes {
        let mut po = 0.0_f64;
        for i in 0..h {
            let mut prod = 1.0_f64;
            let mut rem = code;
            for mat in &norm_mats {
                let o = rem % NUM_OUTCOME_BUCKETS;
                rem /= NUM_OUTCOME_BUCKETS;
                prod *= mat[i][o];
            }
            hyp_probs[i] = prod;
            po += b[i] * prod;
        }
        if po <= 1e-300 {
            continue;
        }
        for i in 0..h {
            let joint = b[i] * hyp_probs[i];
            if joint > 1e-300 {
                let ratio = hyp_probs[i] / po;
                if ratio > 0.0 && ratio.is_finite() {
                    mi += joint * ratio.log2();
                }
            }
        }
    }

    if !mi.is_finite() || mi <= 1e-15 {
        0.0
    } else {
        mi.min((h as f64).log2())
    }
}

#[inline]
fn normalize_outcome_row(raw: [f64; NUM_OUTCOME_BUCKETS]) -> [f64; NUM_OUTCOME_BUCKETS] {
    let mut out = [0.0_f64; NUM_OUTCOME_BUCKETS];
    let mut sum = 0.0_f64;
    for i in 0..NUM_OUTCOME_BUCKETS {
        let v = sanitize_nonneg(raw[i], 0.0).min(1e150);
        out[i] = v;
        sum += v;
    }
    if !sum.is_finite() || sum <= 1e-300 {
        return [0.25; NUM_OUTCOME_BUCKETS];
    }
    for v in &mut out {
        *v /= sum;
    }
    out
}

/// Specification of one competing hypothesis inside a joint asset belief simplex.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointHypothesisSpec {
    /// Unique hypothesis identifier.
    pub hypothesis_id: String,
    /// Canonical vulnerability or benign class slug (e.g. `"bola_idor"`, `"bfla"`, `"cors"`, `"benign_null"`).
    pub hypothesis_class: String,
    /// Prior probability weight (normalized automatically across the simplex).
    pub prior_prob: f64,
    /// Expected net bounty/impact value in USD if this hypothesis holds (`0.0` for null/benign).
    pub expected_net_value_usd: f64,
    /// Marks whether this entry represents the null / benign ("no vulnerability") hypothesis.
    #[serde(default)]
    pub is_null_hypothesis: bool,
}

/// Configuration for [`ExpectedInformationGainPlanner`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EigPlannerConfig {
    /// Compliance-risk penalty weight `lambda_risk >= 0` in `cost * (1 + lambda_risk * r_compliance)` (default `2.5`).
    pub compliance_risk_lambda: f64,
    /// Minimum `EIG_ROI` (`USD * bits / weighted-step`) required to continue probing (default `1.0`).
    pub min_eig_roi_floor: f64,
    /// Minimum raw `EIG` in bits required to recommend an action (default `0.005` bits).
    pub min_eig_bits_floor: f64,
    /// Prior Dirichlet concentration scale for built-in likelihood tables (default `10.0`).
    pub dirichlet_prior_strength: f64,
}

impl Default for EigPlannerConfig {
    fn default() -> Self {
        Self {
            compliance_risk_lambda: 2.5,
            min_eig_roi_floor: 1.0,
            min_eig_bits_floor: 0.005,
            dirichlet_prior_strength: 10.0,
        }
    }
}

impl EigPlannerConfig {
    /// Returns a sanitized finite copy.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            compliance_risk_lambda: sanitize_nonneg(self.compliance_risk_lambda, 2.5).min(50.0),
            min_eig_roi_floor: sanitize_nonneg(self.min_eig_roi_floor, 1.0).min(1e9),
            min_eig_bits_floor: sanitize_range(self.min_eig_bits_floor, 0.0, 4.0, 0.005),
            dirichlet_prior_strength: sanitize_pos(self.dirichlet_prior_strength, 10.0)
                .clamp(1.0, 1_000.0),
        }
    }
}

/// Ranked non-destructive action scored by [`ExpectedInformationGainPlanner`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EigActionRanking {
    /// Closed allowlisted non-destructive probe action.
    pub action: ProbeAction,
    /// Exact mutual information `EIG(a; b) = I(H; O | a)` in Shannon bits (`>= 0.0`).
    pub eig_bits: f64,
    /// Prior joint Shannon entropy `H_2(b)` in bits.
    pub prior_entropy_bits: f64,
    /// Expected posterior Shannon entropy `E_O[H_2(P(H | O, a))]` in bits.
    pub expected_posterior_entropy_bits: f64,
    /// Expected non-null hypothesis net value `E_b[V_net(H)]` in USD.
    pub expected_portfolio_value_usd: f64,
    /// Canonical relative step cost `c_step(a) > 0`.
    pub step_cost: f64,
    /// Compliance risk weight `r_compliance(a) in [0, 1]`.
    pub compliance_risk: f64,
    /// Compliance- and cost-adjusted information ROI:
    /// `EIG(a; b) * E_b[V_net(H)] / (c_step(a) * (1 + lambda_risk * r_compliance(a)))`.
    pub eig_roi_usd_bits_per_step: f64,
}

/// Actionable decision emitted by [`ExpectedInformationGainPlanner::select_next_action`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum EigPlanDecision {
    /// Execute the highest compliance-weighted `EIG_ROI` non-destructive action.
    ExecuteAction {
        /// Top-ranked action.
        best: EigActionRanking,
        /// Full deterministically ranked candidate actions.
        ranked: Vec<EigActionRanking>,
        /// Audit rationale.
        reason: String,
    },
    /// Stop probing because remaining expected information ROI fell below floor.
    OptimalStop {
        /// Highest `EIG_ROI` observed (`0.0` if empty or collapsed belief).
        max_eig_roi: f64,
        /// Effective configured floor.
        min_roi_floor: f64,
        /// Remaining prior entropy in bits.
        remaining_entropy_bits: f64,
        /// Machine-readable stopping reason.
        reason: String,
    },
}

/// Result of applying an exact Bayesian belief update after observing one probe outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeliefUpdateResult {
    /// Updated strictly normalized posterior simplex (`sum == 1.0`).
    pub posterior: Vec<f64>,
    /// Prior entropy `H_2(b)` in bits.
    pub prior_entropy_bits: f64,
    /// Posterior entropy `H_2(b')` in bits.
    pub posterior_entropy_bits: f64,
    /// Realized information gain `D_KL(b' || b)` in bits (`>= 0.0`).
    pub kl_divergence_bits: f64,
    /// Marginal probability `P(O = outcome | a, b)` of the observed bucket.
    pub observation_marginal_prob: f64,
}

/// Bayesian Optimal Experimental Design (Lindley 1956) multi-hypothesis EIG planner (`< 20 us`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpectedInformationGainPlanner {
    config: EigPlannerConfig,
    /// Online Dirichlet pseudo-counts keyed by `(ProbeAction, canonical_class_slug)`.
    dirichlet_counts: BTreeMap<(ProbeAction, String), [f64; NUM_OUTCOME_BUCKETS]>,
}

impl Default for ExpectedInformationGainPlanner {
    fn default() -> Self {
        Self::new(EigPlannerConfig::default())
    }
}

impl ExpectedInformationGainPlanner {
    /// Creates a new [`ExpectedInformationGainPlanner`] with sanitized configuration.
    #[must_use]
    pub fn new(config: EigPlannerConfig) -> Self {
        Self {
            config: config.sanitized(),
            dirichlet_counts: BTreeMap::new(),
        }
    }

    /// Returns the active sanitized configuration.
    #[must_use]
    pub fn config(&self) -> EigPlannerConfig {
        self.config
    }

    /// Records an observed empirical `(action, hypothesis_class, outcome)` count into the
    /// conjugate Dirichlet likelihood table so `P(O | H, a)` adapts online from real engagements.
    pub fn observe_dirichlet_outcome(
        &mut self,
        action: ProbeAction,
        hypothesis_class: &str,
        outcome: ProbeOutcomeBucket,
        weight: f64,
    ) {
        let key = (action, canonical_class_key(hypothesis_class));
        if !self.dirichlet_counts.contains_key(&key)
            && self.dirichlet_counts.len() >= MAX_DIRICHLET_ENTRIES
        {
            return;
        }
        let w = sanitize_pos(weight, 1.0).clamp(0.01, 100.0);
        let prior = self.prior_dirichlet_counts(action, &key.1);
        let entry = self.dirichlet_counts.entry(key).or_insert(prior);
        let idx = outcome.index();
        entry[idx] = (entry[idx] + w).min(1e9);
    }

    /// Sets explicit likelihood row probabilities for `(action, hypothesis_class)` scaled by
    /// `dirichlet_prior_strength`.
    pub fn set_likelihood_row(
        &mut self,
        action: ProbeAction,
        hypothesis_class: &str,
        probs: [f64; NUM_OUTCOME_BUCKETS],
    ) {
        let key = (action, canonical_class_key(hypothesis_class));
        if !self.dirichlet_counts.contains_key(&key)
            && self.dirichlet_counts.len() >= MAX_DIRICHLET_ENTRIES
        {
            return;
        }
        let norm = normalize_outcome_row(probs);
        let scale = self.config.dirichlet_prior_strength;
        let mut counts = [0.0_f64; NUM_OUTCOME_BUCKETS];
        for i in 0..NUM_OUTCOME_BUCKETS {
            counts[i] = (norm[i] * scale).max(1e-6);
        }
        self.dirichlet_counts.insert(key, counts);
    }

    /// Returns the current Dirichlet-posterior predictive likelihood row `P(O | H_class, action)`.
    #[must_use]
    pub fn likelihood_row(
        &self,
        action: ProbeAction,
        hypothesis_class: &str,
    ) -> [f64; NUM_OUTCOME_BUCKETS] {
        let cls = canonical_class_cow(hypothesis_class);
        if self.dirichlet_counts.is_empty() {
            return normalize_outcome_row(builtin_likelihood_profile(action, cls.as_ref()));
        }
        let counts = self
            .dirichlet_counts
            .get(&(action, cls.into_owned()))
            .copied()
            .unwrap_or_else(|| {
                let c = canonical_class_cow(hypothesis_class);
                self.prior_dirichlet_counts(action, c.as_ref())
            });
        normalize_outcome_row(counts)
    }

    /// Builds the `H x 4` likelihood matrix for `action` across `hypotheses`.
    #[must_use]
    pub fn likelihood_matrix(
        &self,
        action: ProbeAction,
        hypotheses: &[JointHypothesisSpec],
    ) -> Vec<[f64; NUM_OUTCOME_BUCKETS]> {
        hypotheses
            .iter()
            .take(MAX_JOINT_HYPOTHESES)
            .map(|h| self.likelihood_row(action, &h.hypothesis_class))
            .collect()
    }

    /// Ranks `candidate_actions` descending by compliance-weighted `EIG_ROI` over the joint
    /// belief simplex `hypotheses`.
    #[must_use]
    pub fn rank_actions(
        &self,
        hypotheses: &[JointHypothesisSpec],
        candidate_actions: &[ProbeAction],
    ) -> Vec<EigActionRanking> {
        let capped: &[JointHypothesisSpec] =
            &hypotheses[..hypotheses.len().min(MAX_JOINT_HYPOTHESES)];
        let h = capped.len();
        if h == 0 || candidate_actions.is_empty() {
            return Vec::new();
        }

        let mut raw_priors = [0.0_f64; MAX_JOINT_HYPOTHESES];
        for (i, hyp) in capped.iter().enumerate() {
            raw_priors[i] = hyp.prior_prob;
        }
        let mut belief_buf = [0.0_f64; MAX_JOINT_HYPOTHESES];
        normalize_simplex_into(&raw_priors[..h], &mut belief_buf);
        let belief = &belief_buf[..h];
        let prior_h = shannon_entropy_bits_normalized(belief);

        let mut expected_v = 0.0_f64;
        for (hyp, &p) in capped.iter().zip(belief.iter()) {
            if !hyp.is_null_hypothesis {
                expected_v += p * sanitize_nonneg(hyp.expected_net_value_usd, 0.0).min(1e9);
            }
        }

        // Canonicalize hypothesis class keys ONCE before the 12-action loop (zero-alloc borrow
        // when already trimmed ASCII lowercase).
        let mut canonical_classes: [Cow<'_, str>; MAX_JOINT_HYPOTHESES] =
            std::array::from_fn(|_| Cow::Borrowed(""));
        for (i, hyp) in capped.iter().enumerate() {
            canonical_classes[i] = canonical_class_cow(&hyp.hypothesis_class);
        }

        let has_overrides = !self.dirichlet_counts.is_empty();
        let mut lookup_key = if has_overrides {
            Some((ProbeAction::PassiveInspect, String::with_capacity(32)))
        } else {
            None
        };

        let mut mat_buf = [[0.0_f64; NUM_OUTCOME_BUCKETS]; MAX_JOINT_HYPOTHESES];
        let mut seen_mask = 0_u16;
        let mut ranked = Vec::with_capacity(candidate_actions.len().min(ALL_CLOSED_ACTIONS.len()));
        for &action in candidate_actions {
            let bit = probe_action_bit(action);
            if (seen_mask & bit) != 0 {
                continue;
            }
            seen_mask |= bit;

            for i in 0..h {
                let cls = canonical_classes[i].as_ref();
                let row = if let Some(ref mut key_buf) = lookup_key {
                    key_buf.0 = action;
                    key_buf.1.clear();
                    key_buf.1.push_str(cls);
                    if let Some(&counts) = self.dirichlet_counts.get(key_buf) {
                        normalize_outcome_row(counts)
                    } else {
                        normalize_outcome_row(builtin_likelihood_profile(action, cls))
                    }
                } else {
                    normalize_outcome_row(builtin_likelihood_profile(action, cls))
                };
                mat_buf[i] = row;
            }

            let eig = compute_eig_bits_from_normalized(belief, &mat_buf[..h]);
            let post_h = (prior_h - eig).max(0.0);
            let step_cost = default_action_step_cost(action);
            let comp_risk = default_action_compliance_risk(action);
            let denom = step_cost * (1.0 + self.config.compliance_risk_lambda * comp_risk);
            let eig_roi = if denom > 1e-12 && expected_v > 0.0 {
                sanitize_nonneg((eig * expected_v) / denom, 0.0).min(1e12)
            } else {
                0.0
            };
            ranked.push(EigActionRanking {
                action,
                eig_bits: eig,
                prior_entropy_bits: prior_h,
                expected_posterior_entropy_bits: post_h,
                expected_portfolio_value_usd: expected_v,
                step_cost,
                compliance_risk: comp_risk,
                eig_roi_usd_bits_per_step: eig_roi,
            });
        }

        ranked.sort_by(|a, b| {
            b.eig_roi_usd_bits_per_step
                .total_cmp(&a.eig_roi_usd_bits_per_step)
                .then_with(|| b.eig_bits.total_cmp(&a.eig_bits))
                .then_with(|| a.step_cost.total_cmp(&b.step_cost))
                .then_with(|| a.action.cmp(&b.action))
        });
        ranked
    }

    /// Selects the highest compliance-weighted `EIG_ROI` non-destructive action or emits
    /// [`EigPlanDecision::OptimalStop`] if information gain drops below floor.
    #[must_use]
    pub fn select_next_action(
        &self,
        hypotheses: &[JointHypothesisSpec],
        candidate_actions: &[ProbeAction],
    ) -> EigPlanDecision {
        self.select_next_action_with_rankings(hypotheses, candidate_actions)
            .0
    }

    fn select_next_action_with_rankings(
        &self,
        hypotheses: &[JointHypothesisSpec],
        candidate_actions: &[ProbeAction],
    ) -> (EigPlanDecision, Vec<EigActionRanking>) {
        let capped: &[JointHypothesisSpec] =
            &hypotheses[..hypotheses.len().min(MAX_JOINT_HYPOTHESES)];
        let ranked = self.rank_actions(capped, candidate_actions);

        let Some(best) = ranked.first().cloned() else {
            let mut raw_priors = [0.0_f64; MAX_JOINT_HYPOTHESES];
            for (i, hyp) in capped.iter().enumerate() {
                raw_priors[i] = hyp.prior_prob;
            }
            let remaining_h = shannon_entropy_bits(&raw_priors[..capped.len()]);
            return (
                EigPlanDecision::OptimalStop {
                    max_eig_roi: 0.0,
                    min_roi_floor: self.config.min_eig_roi_floor,
                    remaining_entropy_bits: remaining_h,
                    reason: "no_hypotheses_or_actions".to_string(),
                },
                ranked,
            );
        };

        let remaining_h = best.prior_entropy_bits;
        if best.eig_bits < self.config.min_eig_bits_floor
            || best.eig_roi_usd_bits_per_step < self.config.min_eig_roi_floor
        {
            return (
                EigPlanDecision::OptimalStop {
                    max_eig_roi: best.eig_roi_usd_bits_per_step,
                    min_roi_floor: self.config.min_eig_roi_floor,
                    remaining_entropy_bits: remaining_h,
                    reason: format!(
                        "eig_roi_below_floor (best={:.3} < {:.3}, eig={:.4} bits)",
                        best.eig_roi_usd_bits_per_step,
                        self.config.min_eig_roi_floor,
                        best.eig_bits
                    ),
                },
                ranked,
            );
        }

        let reason = format!(
            "selected `{:?}` (EIG={:.3} bits, EIG-ROI=${:.2}*bits/step, cost={:.2}, risk={:.2})",
            best.action,
            best.eig_bits,
            best.eig_roi_usd_bits_per_step,
            best.step_cost,
            best.compliance_risk
        );
        let top = ranked.clone();
        (
            EigPlanDecision::ExecuteAction {
                best,
                ranked,
                reason,
            },
            top,
        )
    }

    /// Computes exact Bayesian posterior belief `P(H | outcome, action, b)` strictly normalized
    /// to `sum == 1.0`.
    #[must_use]
    pub fn update_belief(
        &self,
        hypotheses: &[JointHypothesisSpec],
        action: ProbeAction,
        outcome: ProbeOutcomeBucket,
    ) -> BeliefUpdateResult {
        let capped: &[JointHypothesisSpec] =
            &hypotheses[..hypotheses.len().min(MAX_JOINT_HYPOTHESES)];
        if capped.is_empty() {
            return BeliefUpdateResult {
                posterior: Vec::new(),
                prior_entropy_bits: 0.0,
                posterior_entropy_bits: 0.0,
                kl_divergence_bits: 0.0,
                observation_marginal_prob: 0.0,
            };
        }
        let raw_priors: Vec<f64> = capped.iter().map(|h| h.prior_prob).collect();
        let prior = normalize_simplex(&raw_priors);
        let prior_h = shannon_entropy_bits(&prior);
        let o_idx = outcome.index();

        let mut unnorm = Vec::with_capacity(capped.len());
        let mut marginal = 0.0_f64;
        for (h, &p) in capped.iter().zip(prior.iter()) {
            let lik = self.likelihood_row(action, &h.hypothesis_class)[o_idx];
            let w = p * lik;
            unnorm.push(w);
            marginal += w;
        }

        let posterior = if marginal > 1e-300 && marginal.is_finite() {
            normalize_simplex(&unnorm)
        } else {
            // Fail-closed: zero-likelihood observation leaves prior intact without NaN.
            prior.clone()
        };
        let post_h = shannon_entropy_bits(&posterior);

        let mut kl = 0.0_f64;
        for (&q, &p) in posterior.iter().zip(prior.iter()) {
            if q > 1e-300 && p > 1e-300 {
                kl += q * (q / p).log2();
            }
        }
        let kl_divergence_bits = if kl.is_finite() && kl > 1e-15 {
            kl
        } else {
            0.0
        };

        BeliefUpdateResult {
            posterior,
            prior_entropy_bits: prior_h,
            posterior_entropy_bits: post_h,
            kl_divergence_bits,
            observation_marginal_prob: sanitize_range(marginal, 0.0, 1.0, 0.0),
        }
    }

    fn prior_dirichlet_counts(&self, action: ProbeAction, cls: &str) -> [f64; NUM_OUTCOME_BUCKETS] {
        let base = builtin_likelihood_profile(action, cls);
        let scale = self.config.dirichlet_prior_strength;
        [
            base[0] * scale,
            base[1] * scale,
            base[2] * scale,
            base[3] * scale,
        ]
    }
}

fn canonical_class_key(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

#[inline]
fn canonical_class_cow(raw: &str) -> Cow<'_, str> {
    let trimmed = raw.trim();
    if trimmed.bytes().any(|b| b.is_ascii_uppercase()) {
        Cow::Owned(trimmed.to_ascii_lowercase())
    } else {
        Cow::Borrowed(trimmed)
    }
}

/// Domain-calibrated non-destructive likelihood profile `[NoSignal, WeakAnomaly, StrongDiff, Block]`.
fn builtin_likelihood_profile(action: ProbeAction, cls: &str) -> [f64; NUM_OUTCOME_BUCKETS] {
    if cls.contains("benign") || cls.contains("null") || cls.contains("none") {
        return match action {
            ProbeAction::PassiveInspect
            | ProbeAction::ArtifactDiff
            | ProbeAction::HttpFingerprint => [0.84, 0.11, 0.02, 0.03],
            ProbeAction::TargetedNuclei | ProbeAction::SafeParamProbe => [0.72, 0.12, 0.03, 0.13],
            _ => [0.80, 0.10, 0.02, 0.08],
        };
    }

    let direct_match = matches!(
        (action, cls),
        (ProbeAction::AuthzDiffCheck, c) if c.contains("bola") || c.contains("idor") || c.contains("bfla") || c.contains("authz")
    ) || matches!(
        (action, cls),
        (ProbeAction::CorsOriginCheck, c) if c.contains("cors")
    ) || matches!(
        (action, cls),
        (ProbeAction::JwtOauthCheck, c) if c.contains("jwt") || c.contains("oauth") || c.contains("oidc")
    ) || matches!(
        (action, cls),
        (ProbeAction::RedirectCanaryCheck, c) if c.contains("redirect")
    ) || matches!(
        (action, cls),
        (ProbeAction::TakeoverAudit, c) if c.contains("takeover") || c.contains("dns")
    ) || matches!(
        (action, cls),
        (ProbeAction::GraphqlBoundaryCheck, c) if c.contains("graphql")
    ) || matches!(
        (action, cls),
        (ProbeAction::WhiteboxStaticBridge, c) if c.contains("sast") || c.contains("authz") || c.contains("bola") || c.contains("bfla")
    );

    if direct_match {
        return [0.10, 0.18, 0.66, 0.06];
    }

    // Broad passive/cheap disambiguators provide moderate signal across multiple classes simultaneously.
    match action {
        ProbeAction::ArtifactDiff => {
            if cls.contains("bola")
                || cls.contains("bfla")
                || cls.contains("graphql")
                || cls.contains("authz")
                || cls.contains("jwt")
            {
                [0.24, 0.36, 0.36, 0.04]
            } else {
                [0.50, 0.30, 0.16, 0.04]
            }
        }
        ProbeAction::HttpFingerprint => {
            if cls.contains("cors") || cls.contains("redirect") || cls.contains("jwt") {
                [0.30, 0.40, 0.25, 0.05]
            } else {
                [0.52, 0.30, 0.13, 0.05]
            }
        }
        ProbeAction::PassiveInspect => [0.46, 0.32, 0.18, 0.04],
        ProbeAction::TargetedNuclei => [0.28, 0.24, 0.36, 0.12],
        ProbeAction::SafeParamProbe => [0.34, 0.28, 0.26, 0.12],
        _ => [0.58, 0.24, 0.10, 0.08],
    }
}

// ============================================================================
// Part B: Passive Black-Box RBAC/ABAC/Multi-Tenant Role-Policy Matrix Solver
// ============================================================================

/// Canonical HTTP or GraphQL operation verb inside the access-control tensor.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyVerb {
    /// HTTP `GET`.
    Get,
    /// HTTP `HEAD`.
    Head,
    /// HTTP `OPTIONS`.
    Options,
    /// HTTP `POST`.
    Post,
    /// HTTP `PUT`.
    Put,
    /// HTTP `PATCH`.
    Patch,
    /// HTTP `DELETE`.
    Delete,
    /// GraphQL read `query`.
    GraphQlQuery,
    /// GraphQL write `mutation`.
    GraphQlMutation,
    /// Custom normalized uppercase verb.
    Other(String),
}

impl PolicyVerb {
    /// Parses a method/operation label into a canonical [`PolicyVerb`].
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_uppercase().as_str() {
            "GET" => Self::Get,
            "HEAD" => Self::Head,
            "OPTIONS" => Self::Options,
            "POST" => Self::Post,
            "PUT" => Self::Put,
            "PATCH" => Self::Patch,
            "DELETE" => Self::Delete,
            "QUERY" | "GRAPHQL_QUERY" => Self::GraphQlQuery,
            "MUTATION" | "GRAPHQL_MUTATION" => Self::GraphQlMutation,
            other => Self::Other(other.to_owned()),
        }
    }

    /// Returns `true` if this operation mutates state (`POST`, `PUT`, `PATCH`, `DELETE`, `GraphQlMutation`).
    #[must_use]
    pub const fn is_state_mutating(&self) -> bool {
        matches!(
            self,
            Self::Post | Self::Put | Self::Patch | Self::Delete | Self::GraphQlMutation
        )
    }

    /// Canonical string label.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Get => "GET",
            Self::Head => "HEAD",
            Self::Options => "OPTIONS",
            Self::Post => "POST",
            Self::Put => "PUT",
            Self::Patch => "PATCH",
            Self::Delete => "DELETE",
            Self::GraphQlQuery => "GRAPHQL_QUERY",
            Self::GraphQlMutation => "GRAPHQL_MUTATION",
            Self::Other(s) => s.as_str(),
        }
    }
}

/// Observed access-control cell state inside `Role x ResourceTemplate x PolicyVerb`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyCellState {
    /// Role is allowed to invoke this `(resource_template, verb)`.
    Allow,
    /// Role is cleanly denied (`401`/`403`/schema-enforced guard).
    Deny,
    /// Endpoint exists in passive spec/crawl, but this role has not yet been tested.
    Unknown,
    /// Observed differential access-control drift (e.g. canary leak or unexpected cross-role match).
    Drift,
}

impl PolicyCellState {
    /// Returns `true` if the role effectively exercised access (`Allow` or `Drift`).
    #[must_use]
    pub const fn grants_access(self) -> bool {
        matches!(self, Self::Allow | Self::Drift)
    }
}

/// Passive, credential-free observation of one `(role, resource_template, verb)` cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyObservation {
    /// Logical role identifier (e.g. `"unauth"`, `"tenant_a_user"`, `"tenant_b_user"`, `"admin"`).
    pub role_id: String,
    /// Optional tenant identifier for multi-tenant horizontal symmetry checks (e.g. `"tenant_a"`).
    #[serde(default)]
    pub tenant_id: Option<String>,
    /// Optional explicit privilege rank (`0 = unauth`, `10 = user`, `20 = manager`, `30 = admin`).
    #[serde(default)]
    pub declared_privilege_rank: Option<u8>,
    /// Parameterized resource path/URL (automatically normalized & secret-scrubbed on ingest).
    pub resource_template: String,
    /// HTTP or GraphQL operation verb.
    pub verb: PolicyVerb,
    /// Observed access-control state (`Allow`, `Deny`, `Unknown`, `Drift`).
    pub state: PolicyCellState,
    /// Optional tenant identifier that owns the observed resource instance (for BOLA symmetry checks).
    #[serde(default)]
    pub resource_owner_tenant: Option<String>,
    /// `true` if passive OpenAPI/GraphQL metadata documents an explicit tenant-scoping guard/predicate.
    #[serde(default)]
    pub has_tenant_scope_predicate: bool,
    /// Security scheme names declared on this operation in OpenAPI/GraphQL (empty => anonymous/unlisted).
    #[serde(default)]
    pub openapi_security_schemes: Vec<String>,
    /// Optional structural response hash (e.g. `tag_skeleton_simhash64` or JSON key hash) — never raw body.
    #[serde(default)]
    pub observed_structural_hash: Option<u64>,
    /// Optional expected finding value in USD for this endpoint (feeds marginal test-account ROI).
    #[serde(default = "default_endpoint_ev")]
    pub expected_finding_ev_usd: f64,
}

const fn default_endpoint_ev() -> f64 {
    1_000.0
}

/// Directed edge `lower_role < higher_role` inside the inferred role partial-order DAG `(R, <=)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RoleOrderEdge {
    /// Strictly lower-privilege role.
    pub lower_role: String,
    /// Strictly higher-privilege role.
    pub higher_role: String,
    /// Basis of inference (`"declared_or_semantic_tier"` or `"allow_set_inclusion"`).
    pub basis: String,
}

/// Algebraic access-control invariant violation category detected passively.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyAnomalyKind {
    /// Monotonicity violation: `r1 < r2` granted access where higher role `r2` is denied.
    PrivilegeInversion,
    /// Horizontal multi-tenant symmetry gap indicating a potential BOLA / IDOR surface.
    CrossTenantSymmetryGap,
    /// Vertical verb/method symmetry gap indicating a potential BFLA / missing auth guard.
    VerbMethodSymmetryGap,
}

impl PolicyAnomalyKind {
    /// Canonical lowercase snake_case label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PrivilegeInversion => "privilege_inversion",
            Self::CrossTenantSymmetryGap => "cross_tenant_symmetry_gap",
            Self::VerbMethodSymmetryGap => "verb_method_symmetry_gap",
        }
    }
}

/// Single algebraic anomaly emitted by [`RolePolicyMatrixSolver`] strictly for authorized review.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyAnomaly {
    /// Anomaly class.
    pub kind: PolicyAnomalyKind,
    /// Parameterized resource template (scrubbed of secrets and raw IDs).
    pub resource_template: String,
    /// Affected operation verb.
    pub verb: PolicyVerb,
    /// Involved logical roles (never credentials).
    pub involved_roles: Vec<String>,
    /// Confidence score in `(0.0, 1.0]`.
    pub confidence: f64,
    /// Recommended non-destructive read-only follow-up [`ProbeAction`].
    pub recommended_action: ProbeAction,
    /// Concise mathematical invariant rationale.
    pub rationale: String,
    /// Hard governance attestation: requires authorized verification & never auto-submits.
    pub requires_human_review: bool,
}

/// Provisioning tier evaluated by [`TestAccountRoiPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TestAccountTier {
    /// Provision 1 standard authenticated account (`Unauth -> User`).
    SingleUserAccount,
    /// Provision a 2nd peer account in a distinct tenant (`TenantA + TenantB` for BOLA/IDOR symmetry).
    DualPeerTenantAccounts,
    /// Provision an elevated/privileged account (`User + Admin/Manager` for BFLA & privilege inversion).
    PrivilegedAdminAccount,
}

impl TestAccountTier {
    /// Canonical lowercase snake_case label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleUserAccount => "single_user_account",
            Self::DualPeerTenantAccounts => "dual_peer_tenant_accounts",
            Self::PrivilegedAdminAccount => "privileged_admin_account",
        }
    }

    /// Relative onboarding effort cost in account-units (`1.0`, `1.5`, `3.0`).
    #[must_use]
    pub const fn onboarding_effort_cost(self) -> f64 {
        match self {
            Self::SingleUserAccount => 1.0,
            Self::DualPeerTenantAccounts => 1.5,
            Self::PrivilegedAdminAccount => 3.0,
        }
    }
}

/// Marginal EV + EIG uplift estimate for provisioning one [`TestAccountTier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TestAccountTierRoi {
    /// Evaluated provisioning tier.
    pub tier: TestAccountTier,
    /// Whether this tier is already satisfied by `current_provisioned_roles`.
    pub already_provisioned: bool,
    /// Count of previously unverified `(resource, verb)` surfaces unlocked by this tier.
    pub unlocked_surface_count: usize,
    /// Estimated mutual-information gain in Shannon bits unlocked by this tier.
    pub estimated_eig_bits_gain: f64,
    /// Expected net bounty uplift in USD unlocked by this tier.
    pub unlocked_ev_usd: f64,
    /// Relative manual onboarding effort cost.
    pub effort_cost: f64,
    /// Marginal ROI score `unlocked_ev_usd * (1 + estimated_eig_bits_gain) / effort_cost`.
    pub marginal_roi_score: f64,
    /// Concise operator guidance suitable for Control Plane Tab 4 / `BatchLanePartitioner`.
    pub rationale: String,
}

/// Ranked marginal test-account provisioning plan emitted by [`RolePolicyMatrixSolver`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TestAccountRoiPlan {
    /// Target identifier analyzed.
    pub target_id: String,
    /// Number of usable non-anonymous roles currently provisioned (`0`, `1`, `>= 2`).
    pub current_provisioned_roles: u8,
    /// Whether an elevated/privileged role is already provisioned.
    pub has_privileged_role: bool,
    /// Highest-ROI unprovisioned tier to onboard next (`None` if no unprovisioned tier has positive ROI).
    pub recommended_next_tier: Option<TestAccountTier>,
    /// Total incremental EV in USD unlockable across all unprovisioned tiers.
    pub total_unlockable_ev_usd: f64,
    /// All three tiers sorted descending by `marginal_roi_score`.
    pub tier_rankings: Vec<TestAccountTierRoi>,
}

/// Complete Control-Plane / CLI / MCP / TUI / Web UI DTO combining EIG planning and role-policy analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EigPolicySummary {
    /// Canonical owning program identifier (e.g. `"hackerone:acme"`) for exact cross-frontier joins.
    #[serde(default)]
    pub program_id: String,
    /// Canonical target identifier.
    pub target_id: String,
    /// Actionable EIG sequential decision.
    pub eig_decision: EigPlanDecision,
    /// Top ranked non-destructive actions by `EIG_ROI`.
    pub top_action_rankings: Vec<EigActionRanking>,
    /// Inferred role partial-order DAG edges `(R, <=)`.
    pub inferred_role_hierarchy: Vec<RoleOrderEdge>,
    /// Algebraic access-control anomalies detected passively.
    pub anomalies: Vec<PolicyAnomaly>,
    /// Ranked marginal test-account provisioning ROI plan.
    pub test_account_roi: TestAccountRoiPlan,
    /// Attests that analysis is 100% passive/offline with zero active exploitation.
    pub passive_analysis_only: bool,
    /// Attests that automated disclosure submission is strictly prohibited.
    pub auto_submit_prohibited: bool,
}

impl EigPolicySummary {
    /// Attaches the owning canonical `program_id` (scrubbed via [`SecretRedactor`]) to this summary.
    #[must_use]
    pub fn with_program_id(mut self, program_id: impl Into<String>) -> Self {
        let raw = program_id.into();
        self.program_id = SecretRedactor::new().scrub(raw.trim());
        self
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct StoredCell {
    state: PolicyCellState,
    tenant_id: Option<String>,
    resource_owner_tenant: Option<String>,
    /// Tracks per-owner merged access states (`owner_tenant -> PolicyCellState`) across both
    /// same-tenant and foreign-tenant observations so `CrossTenantSymmetryGap` is emitted strictly
    /// when a foreign owner's resource actually granted access (zero false positives on secure
    /// two-tenant audits where foreign access is `Deny` and same-tenant baseline is `Allow`).
    #[serde(default)]
    owner_accesses: BTreeMap<String, PolicyCellState>,
    has_tenant_scope_predicate: bool,
    security_schemes: BTreeSet<String>,
    structural_hash: Option<u64>,
    expected_ev_usd: f64,
}

/// Passive Black-Box RBAC/ABAC/Multi-Tenant Role-Policy Matrix Invariant Solver (`< 30 us/asset`).
#[derive(Debug, Clone, Default)]
pub struct RolePolicyMatrixSolver {
    redactor: SecretRedactor,
    /// Known role metadata: `role_id -> (tenant_id, declared_privilege_rank)`.
    roles: BTreeMap<String, (Option<String>, Option<u8>)>,
    /// Sparse tensor keyed by `(role_id, resource_template, verb)`.
    cells: BTreeMap<(String, String, PolicyVerb), StoredCell>,
}

impl RolePolicyMatrixSolver {
    /// Creates an empty [`RolePolicyMatrixSolver`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the total number of stored sparse tensor cells.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Ingests one passive, secret-scrubbed [`PolicyObservation`] into the sparse tensor.
    ///
    /// Enforces `MAX_POLICY_CELLS` memory ceiling and normalizes concrete numeric/UUID path IDs
    /// into `{id}` templates while scrubbing any accidental token fragments via [`SecretRedactor`].
    pub fn observe(&mut self, obs: &PolicyObservation) {
        let role_id = normalize_role_id(&self.redactor.scrub(&obs.role_id));
        if role_id.is_empty() {
            return;
        }
        let resource = parameterize_resource_template(&self.redactor.scrub(&obs.resource_template));
        if resource.is_empty() {
            return;
        }
        let verb = sanitize_policy_verb(&self.redactor, &obs.verb);
        let key = (role_id.clone(), resource, verb);
        if !self.cells.contains_key(&key) && self.cells.len() >= MAX_POLICY_CELLS {
            return;
        }

        let tenant_clean = obs
            .tenant_id
            .as_deref()
            .map(|t| normalize_role_id(&self.redactor.scrub(t)))
            .filter(|t| !t.is_empty());
        let owner_clean = obs
            .resource_owner_tenant
            .as_deref()
            .map(|t| normalize_role_id(&self.redactor.scrub(t)))
            .filter(|t| !t.is_empty());

        let role_entry = self.roles.entry(role_id).or_insert((None, None));
        if role_entry.0.is_none() {
            role_entry.0 = tenant_clean.clone();
        }
        if let Some(rank) = obs.declared_privilege_rank {
            role_entry.1 = Some(rank);
        }

        let schemes: BTreeSet<String> = obs
            .openapi_security_schemes
            .iter()
            .map(|s| self.redactor.scrub(s).trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        let ev = sanitize_nonneg(obs.expected_finding_ev_usd, default_endpoint_ev()).min(1e9);

        let mut initial_owners = BTreeMap::new();
        if let Some(owner_t) = &owner_clean {
            initial_owners.insert(owner_t.clone(), obs.state);
        }

        self.cells
            .entry(key)
            .and_modify(|existing| {
                // Drift dominates Allow dominates Deny dominates Unknown.
                existing.state = merge_cell_state(existing.state, obs.state);
                if existing.tenant_id.is_none() {
                    existing.tenant_id = tenant_clean.clone();
                }
                if existing.resource_owner_tenant.is_none() {
                    existing.resource_owner_tenant = owner_clean.clone();
                }
                if let Some(owner_t) = owner_clean.as_deref() {
                    if existing.owner_accesses.contains_key(owner_t)
                        || existing.owner_accesses.len() < 64
                    {
                        existing
                            .owner_accesses
                            .entry(owner_t.to_owned())
                            .and_modify(|st| *st = merge_cell_state(*st, obs.state))
                            .or_insert(obs.state);
                    }
                }
                existing.has_tenant_scope_predicate |= obs.has_tenant_scope_predicate;
                existing.security_schemes.extend(schemes.iter().cloned());
                if obs.observed_structural_hash.is_some() {
                    existing.structural_hash = obs.observed_structural_hash;
                }
                existing.expected_ev_usd = existing.expected_ev_usd.max(ev);
            })
            .or_insert(StoredCell {
                state: obs.state,
                tenant_id: tenant_clean,
                resource_owner_tenant: owner_clean,
                owner_accesses: initial_owners,
                has_tenant_scope_predicate: obs.has_tenant_scope_predicate,
                security_schemes: schemes,
                structural_hash: obs.observed_structural_hash,
                expected_ev_usd: ev,
            });
    }

    /// Ingests an offline [`AuthDiffVerdict`] (comparing `owner_role` vs `tested_role`) directly
    /// into the access-control tensor without retaining any credentials.
    pub fn ingest_auth_diff_verdict(
        &mut self,
        verdict: &AuthDiffVerdict,
        owner_role: &str,
        owner_tenant: Option<&str>,
        tested_role: &str,
        tested_tenant: Option<&str>,
        expected_ev_usd: f64,
    ) {
        let verb = PolicyVerb::parse(&verdict.method);
        let cls = verdict.classification.trim().to_ascii_lowercase();
        let tested_state = if verdict.owner_canary_leaked
            || cls.contains("bola")
            || cls.contains("idor")
            || cls.contains("bfla")
        {
            PolicyCellState::Drift
        } else if cls.contains("denied") || cls.contains("soft_404") {
            PolicyCellState::Deny
        } else {
            PolicyCellState::Unknown
        };

        // Record owner baseline as Allow on its own resource.
        self.observe(&PolicyObservation {
            role_id: owner_role.to_owned(),
            tenant_id: owner_tenant.map(str::to_owned),
            declared_privilege_rank: None,
            resource_template: verdict.url.clone(),
            verb: verb.clone(),
            state: PolicyCellState::Allow,
            resource_owner_tenant: owner_tenant.map(str::to_owned),
            has_tenant_scope_predicate: false,
            openapi_security_schemes: Vec::new(),
            observed_structural_hash: None,
            expected_finding_ev_usd: expected_ev_usd,
        });

        // Record tested peer/unauth role verdict against owner's resource.
        self.observe(&PolicyObservation {
            role_id: tested_role.to_owned(),
            tenant_id: tested_tenant.map(str::to_owned),
            declared_privilege_rank: None,
            resource_template: verdict.url.clone(),
            verb,
            state: tested_state,
            resource_owner_tenant: owner_tenant.map(str::to_owned),
            has_tenant_scope_predicate: false,
            openapi_security_schemes: Vec::new(),
            observed_structural_hash: None,
            expected_finding_ev_usd: expected_ev_usd,
        });
    }

    /// Infers the role partial-order DAG `(R, <=)` combining explicit/semantic tiers and observed
    /// strict Allow-set inclusion (`Allow(r1) ⊂ Allow(r2)`).
    #[must_use]
    pub fn infer_role_hierarchy(&self) -> Vec<RoleOrderEdge> {
        let role_names: Vec<String> = self.roles.keys().cloned().collect();
        let mut allow_sets: BTreeMap<&str, BTreeSet<(&str, &PolicyVerb)>> = BTreeMap::new();
        for ((role, res, verb), cell) in &self.cells {
            if cell.state.grants_access() {
                allow_sets
                    .entry(role.as_str())
                    .or_default()
                    .insert((res.as_str(), verb));
            }
        }

        let mut edges = Vec::new();
        for i in 0..role_names.len() {
            for j in 0..role_names.len() {
                if i == j {
                    continue;
                }
                let r1 = &role_names[i];
                let r2 = &role_names[j];
                let rank1 = self.effective_role_rank(r1);
                let rank2 = self.effective_role_rank(r2);

                if rank1 < rank2 {
                    edges.push(RoleOrderEdge {
                        lower_role: r1.clone(),
                        higher_role: r2.clone(),
                        basis: "declared_or_semantic_tier".to_string(),
                    });
                } else if rank1 == rank2 {
                    // Only infer inclusion edge between distinct equal-rank roles when they are
                    // NOT peer tenants of the same tier (peer tenants are incomparable horizontally).
                    let t1 = self.roles.get(r1).and_then(|v| v.0.as_deref());
                    let t2 = self.roles.get(r2).and_then(|v| v.0.as_deref());
                    let distinct_peer_tenants = matches!((t1, t2), (Some(a), Some(b)) if a != b);
                    if !distinct_peer_tenants {
                        let s1 = allow_sets.get(r1.as_str());
                        let s2 = allow_sets.get(r2.as_str());
                        if let (Some(a), Some(b)) = (s1, s2) {
                            if !a.is_empty() && a.len() < b.len() && a.is_subset(b) {
                                edges.push(RoleOrderEdge {
                                    lower_role: r1.clone(),
                                    higher_role: r2.clone(),
                                    basis: "allow_set_inclusion".to_string(),
                                });
                            }
                        }
                    }
                }
            }
        }

        edges.sort();
        edges.dedup();
        edges
    }

    /// Evaluates all algebraic access-control invariants (*Privilege Inversion*, *Cross-Tenant
    /// Symmetry Gap*, and *Verb/Method Symmetry Gap*) across the observed passive tensor.
    #[must_use]
    pub fn detect_anomalies(&self) -> Vec<PolicyAnomaly> {
        let hierarchy = self.infer_role_hierarchy();
        self.detect_anomalies_with_hierarchy(&hierarchy)
    }

    /// Evaluates all algebraic access-control invariants using a precomputed role partial-order
    /// `hierarchy` (avoiding duplicate `infer_role_hierarchy()` work inside [`Self::summarize_with_eig`]).
    #[must_use]
    pub fn detect_anomalies_with_hierarchy(
        &self,
        hierarchy: &[RoleOrderEdge],
    ) -> Vec<PolicyAnomaly> {
        let mut anomalies = Vec::new();

        // Index observed cells by (resource_template, verb) for O(R) pairwise comparison.
        let mut by_op: BTreeMap<(&str, &PolicyVerb), Vec<(&str, &StoredCell)>> = BTreeMap::new();
        let mut by_res: BTreeMap<&str, Vec<(&str, &PolicyVerb, &StoredCell)>> = BTreeMap::new();
        for ((role, res, verb), cell) in &self.cells {
            by_op
                .entry((res.as_str(), verb))
                .or_default()
                .push((role.as_str(), cell));
            by_res
                .entry(res.as_str())
                .or_default()
                .push((role.as_str(), verb, cell));
        }

        // 1. Privilege Inversion: lower role r1 < r2 allowed/drift where higher role r2 is denied.
        let order_set: BTreeSet<(&str, &str)> = hierarchy
            .iter()
            .map(|e| (e.lower_role.as_str(), e.higher_role.as_str()))
            .collect();

        for ((res, verb), entries) in &by_op {
            for &(r_low, c_low) in entries {
                if !c_low.state.grants_access() {
                    continue;
                }
                for &(r_high, c_high) in entries {
                    if c_high.state != PolicyCellState::Deny {
                        continue;
                    }
                    if order_set.contains(&(r_low, r_high)) {
                        let conf = if c_low.state == PolicyCellState::Drift {
                            0.92
                        } else {
                            0.82
                        };
                        anomalies.push(PolicyAnomaly {
                            kind: PolicyAnomalyKind::PrivilegeInversion,
                            resource_template: (*res).to_owned(),
                            verb: (*verb).clone(),
                            involved_roles: vec![r_low.to_owned(), r_high.to_owned()],
                            confidence: conf,
                            recommended_action: ProbeAction::AuthzDiffCheck,
                            rationale: format!(
                                "monotonicity violation: lower role `{r_low}` ({:?}) permitted on {} `{res}` while higher role `{r_high}` is denied",
                                c_low.state,
                                verb.as_str()
                            ),
                            requires_human_review: true,
                        });
                    }
                }
            }
        }

        // 2. Cross-Tenant Symmetry Gap (Horizontal BOLA/IDOR candidate).
        for ((res, verb), entries) in &by_op {
            let has_param_id = res.contains("{id}");
            for &(role, cell) in entries {
                let role_tenant = cell
                    .tenant_id
                    .as_deref()
                    .or_else(|| self.roles.get(role).and_then(|v| v.0.as_deref()));

                // 2a. Explicit cross-tenant access emitted SOLELY from per-owner `owner_accesses`
                // where a foreign owner's resource actually granted access (`Allow` or `Drift`).
                if let Some(rt) = role_tenant {
                    for (owner_t, &owner_state) in &cell.owner_accesses {
                        if rt != owner_t.as_str() && owner_state.grants_access() {
                            let conf = if owner_state == PolicyCellState::Drift {
                                0.95
                            } else {
                                0.85
                            };
                            anomalies.push(PolicyAnomaly {
                                kind: PolicyAnomalyKind::CrossTenantSymmetryGap,
                                resource_template: (*res).to_owned(),
                                verb: (*verb).clone(),
                                involved_roles: vec![role.to_owned(), format!("owner:{owner_t}")],
                                confidence: conf,
                                recommended_action: ProbeAction::AuthzDiffCheck,
                                rationale: format!(
                                    "cross-tenant isolation gap: role `{role}` (tenant `{rt}`) received {owner_state:?} on tenant `{owner_t}` resource {} `{res}`",
                                    verb.as_str()
                                ),
                                requires_human_review: true,
                            });
                        }
                    }
                }
            }

            // 2b. Peer tenants sharing identical structural hash on parameterized resource without tenant predicate.
            if has_param_id {
                for i in 0..entries.len() {
                    let (r1, c1) = entries[i];
                    let t1 = c1
                        .tenant_id
                        .as_deref()
                        .or_else(|| self.roles.get(r1).and_then(|v| v.0.as_deref()));
                    if !c1.state.grants_access() || c1.has_tenant_scope_predicate {
                        continue;
                    }
                    for &(r2, c2) in entries.iter().skip(i + 1) {
                        let t2 = c2
                            .tenant_id
                            .as_deref()
                            .or_else(|| self.roles.get(r2).and_then(|v| v.0.as_deref()));
                        if !c2.state.grants_access() || c2.has_tenant_scope_predicate {
                            continue;
                        }
                        if let (Some(a), Some(b), Some(h1), Some(h2)) =
                            (t1, t2, c1.structural_hash, c2.structural_hash)
                        {
                            if a != b && h1 == h2 {
                                anomalies.push(PolicyAnomaly {
                                    kind: PolicyAnomalyKind::CrossTenantSymmetryGap,
                                    resource_template: (*res).to_owned(),
                                    verb: (*verb).clone(),
                                    involved_roles: vec![r1.to_owned(), r2.to_owned()],
                                    confidence: 0.78,
                                    recommended_action: ProbeAction::AuthzDiffCheck,
                                    rationale: format!(
                                        "cross-tenant structural hash collision without tenant predicate between `{r1}` (`{a}`) and `{r2}` (`{b}`) on {} `{res}`",
                                        verb.as_str()
                                    ),
                                    requires_human_review: true,
                                });
                            }
                        }
                    }
                }
            }
        }

        // 3. Verb/Method Symmetry Gap (Vertical BFLA / missing security scheme on sibling verb).
        for (res, entries) in &by_res {
            let max_schemes_on_res = entries
                .iter()
                .map(|(_, _, c)| c.security_schemes.len())
                .max()
                .unwrap_or(0);
            let mut read_roles_denied_or_strict: BTreeSet<&str> = BTreeSet::new();
            for &(role, verb, cell) in entries {
                if !verb.is_state_mutating() && cell.state == PolicyCellState::Deny {
                    read_roles_denied_or_strict.insert(role);
                }
            }

            let mut flagged_verb_role: BTreeSet<(&str, &PolicyVerb)> = BTreeSet::new();
            for &(role, verb, cell) in entries {
                if !verb.is_state_mutating() {
                    continue;
                }
                let rank = self.effective_role_rank(role);
                let unauth_or_low_write = rank < 30 && cell.state.grants_access();
                let scheme_drop = max_schemes_on_res > 0
                    && cell.security_schemes.is_empty()
                    && cell.state != PolicyCellState::Deny
                    && rank < 30;
                let stricter_read_denied =
                    read_roles_denied_or_strict.contains(role) && cell.state.grants_access();
                let explicit_drift = cell.state == PolicyCellState::Drift && rank < 30;

                if (scheme_drop
                    || stricter_read_denied
                    || explicit_drift
                    || (rank == 0 && unauth_or_low_write))
                    && flagged_verb_role.insert((role, verb))
                {
                    let conf = if explicit_drift || stricter_read_denied {
                        0.90
                    } else if scheme_drop {
                        0.80
                    } else {
                        0.74
                    };
                    anomalies.push(PolicyAnomaly {
                        kind: PolicyAnomalyKind::VerbMethodSymmetryGap,
                        resource_template: (*res).to_owned(),
                        verb: verb.clone(),
                        involved_roles: vec![role.to_owned()],
                        confidence: conf,
                        recommended_action: if matches!(verb, PolicyVerb::GraphQlMutation) {
                            ProbeAction::GraphqlBoundaryCheck
                        } else {
                            ProbeAction::AuthzDiffCheck
                        },
                        rationale: format!(
                            "verb/method symmetry gap on `{res}`: mutating {} accessible/unguarded for `{role}` (schemes={}, max_sibling_schemes={max_schemes_on_res})",
                            verb.as_str(),
                            cell.security_schemes.len()
                        ),
                        requires_human_review: true,
                    });
                }
            }
        }

        // Deterministic sort: highest confidence first, then kind, resource, verb, roles.
        anomalies.sort_by(|a, b| {
            b.confidence
                .total_cmp(&a.confidence)
                .then_with(|| a.kind.cmp(&b.kind))
                .then_with(|| a.resource_template.cmp(&b.resource_template))
                .then_with(|| a.verb.cmp(&b.verb))
                .then_with(|| a.involved_roles.cmp(&b.involved_roles))
        });
        anomalies
    }

    /// Computes exact marginal test-account provisioning ROI ([`TestAccountRoiPlan`]) across
    /// `SingleUserAccount`, `DualPeerTenantAccounts`, and `PrivilegedAdminAccount`.
    #[must_use]
    pub fn compute_test_account_roi(
        &self,
        target_id: &str,
        current_provisioned_roles: u8,
        has_privileged_role: bool,
    ) -> TestAccountRoiPlan {
        // Group distinct (resource_template, verb) surfaces with their max expected EV & properties.
        let mut surfaces: BTreeMap<(&str, &PolicyVerb), (f64, bool, bool, bool)> = BTreeMap::new();
        for ((role, res, verb), cell) in &self.cells {
            let is_cell_multi_tenant = res.contains("{id}")
                || cell.resource_owner_tenant.is_some()
                || !cell.owner_accesses.is_empty();
            let entry = surfaces.entry((res.as_str(), verb)).or_insert((
                0.0,
                is_cell_multi_tenant,
                verb.is_state_mutating() || is_privileged_resource(res),
                false,
            ));
            entry.0 = entry.0.max(cell.expected_ev_usd);
            entry.1 |= is_cell_multi_tenant;
            if role == "unauth" && cell.state == PolicyCellState::Deny
                || !cell.security_schemes.is_empty()
                || cell.state == PolicyCellState::Unknown
            {
                entry.3 = true;
            }
        }

        let mut single_count = 0_usize;
        let mut single_ev = 0.0_f64;
        let mut dual_count = 0_usize;
        let mut dual_ev = 0.0_f64;
        let mut priv_count = 0_usize;
        let mut priv_ev = 0.0_f64;

        for &(ev, is_multi_tenant, is_priv_or_mutating, needs_auth) in surfaces.values() {
            if needs_auth {
                single_count += 1;
                single_ev += ev * 0.35;
            }
            if is_multi_tenant {
                dual_count += 1;
                // Multi-tenant BOLA/IDOR surfaces carry high marginal discovery probability with 2 peers.
                dual_ev += ev * 0.55;
            }
            if is_priv_or_mutating {
                priv_count += 1;
                priv_ev += ev * 0.45;
            }
        }

        let build_tier = |tier: TestAccountTier,
                          already_provisioned: bool,
                          count: usize,
                          unlocked_ev: f64,
                          bits_per_surface: f64,
                          desc: &str|
         -> TestAccountTierRoi {
            let effort = tier.onboarding_effort_cost();
            let eig_gain = if count == 0 {
                0.0
            } else {
                ((1.0 + (count as f64)).log2() * bits_per_surface).min(8.0)
            };
            let clean_ev = if already_provisioned {
                0.0
            } else {
                sanitize_nonneg(unlocked_ev, 0.0).min(1e9)
            };
            let roi = if already_provisioned || clean_ev <= 0.0 {
                0.0
            } else {
                (clean_ev * (1.0 + eig_gain)) / effort
            };
            TestAccountTierRoi {
                tier,
                already_provisioned,
                unlocked_surface_count: count,
                estimated_eig_bits_gain: if already_provisioned { 0.0 } else { eig_gain },
                unlocked_ev_usd: clean_ev,
                effort_cost: effort,
                marginal_roi_score: roi,
                rationale: if already_provisioned {
                    format!("{desc} already provisioned")
                } else {
                    format!(
                        "{desc}: unlocks {count} surface(s), +${clean_ev:.0} EV, +{eig_gain:.2} bits EIG (ROI={roi:.1})"
                    )
                },
            }
        };

        let mut tier_rankings = vec![
            build_tier(
                TestAccountTier::SingleUserAccount,
                current_provisioned_roles >= 1,
                single_count,
                single_ev,
                0.55,
                "1st user account (Unauth->User)",
            ),
            build_tier(
                TestAccountTier::DualPeerTenantAccounts,
                current_provisioned_roles >= 2,
                dual_count,
                dual_ev,
                0.85,
                "2nd peer tenant account (horizontal BOLA/IDOR symmetry)",
            ),
            build_tier(
                TestAccountTier::PrivilegedAdminAccount,
                has_privileged_role,
                priv_count,
                priv_ev,
                0.70,
                "privileged/admin role (vertical BFLA & privilege-inversion matrix)",
            ),
        ];

        tier_rankings.sort_by(|a, b| {
            b.marginal_roi_score
                .total_cmp(&a.marginal_roi_score)
                .then_with(|| a.tier.cmp(&b.tier))
        });

        let recommended_next_tier = tier_rankings
            .iter()
            .find(|r| !r.already_provisioned && r.marginal_roi_score > 0.0)
            .map(|r| r.tier);
        let total_unlockable_ev_usd = tier_rankings.iter().map(|r| r.unlocked_ev_usd).sum();

        TestAccountRoiPlan {
            target_id: self.redactor.scrub(target_id),
            current_provisioned_roles,
            has_privileged_role,
            recommended_next_tier,
            total_unlockable_ev_usd,
            tier_rankings,
        }
    }

    /// Produces a unified [`EigPolicySummary`] combining [`ExpectedInformationGainPlanner`]
    /// action rankings with this solver's inferred role hierarchy, anomalies, and test-account ROI.
    #[must_use]
    pub fn summarize_with_eig(
        &self,
        target_id: &str,
        planner: &ExpectedInformationGainPlanner,
        hypotheses: &[JointHypothesisSpec],
        candidate_actions: &[ProbeAction],
        current_provisioned_roles: u8,
        has_privileged_role: bool,
    ) -> EigPolicySummary {
        let (eig_decision, top_action_rankings) =
            planner.select_next_action_with_rankings(hypotheses, candidate_actions);
        let inferred_role_hierarchy = self.infer_role_hierarchy();
        let anomalies = self.detect_anomalies_with_hierarchy(&inferred_role_hierarchy);
        let test_account_roi = self.compute_test_account_roi(
            target_id,
            current_provisioned_roles,
            has_privileged_role,
        );

        EigPolicySummary {
            program_id: String::new(),
            target_id: self.redactor.scrub(target_id),
            eig_decision,
            top_action_rankings,
            inferred_role_hierarchy,
            anomalies,
            test_account_roi,
            passive_analysis_only: EIG_POLICY_PASSIVE_ONLY,
            auto_submit_prohibited: true,
        }
    }

    fn effective_role_rank(&self, role_id: &str) -> u8 {
        if let Some((_, Some(explicit))) = self.roles.get(role_id) {
            return *explicit;
        }
        infer_semantic_role_rank(role_id)
    }
}

fn sanitize_policy_verb(redactor: &SecretRedactor, verb: &PolicyVerb) -> PolicyVerb {
    match verb {
        PolicyVerb::Other(raw) => {
            let scrubbed = redactor.scrub(raw);
            let clean: String = scrubbed
                .trim()
                .to_ascii_uppercase()
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
                .take(32)
                .collect();
            if clean.is_empty() {
                PolicyVerb::Other("UNKNOWN".to_string())
            } else {
                PolicyVerb::parse(&clean)
            }
        }
        standard => standard.clone(),
    }
}

fn merge_cell_state(a: PolicyCellState, b: PolicyCellState) -> PolicyCellState {
    use PolicyCellState::{Allow, Deny, Drift, Unknown};
    match (a, b) {
        (Drift, _) | (_, Drift) => Drift,
        (Allow, _) | (_, Allow) => Allow,
        (Deny, _) | (_, Deny) => Deny,
        (Unknown, Unknown) => Unknown,
    }
}

fn normalize_role_id(raw: &str) -> String {
    raw.trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | ':'))
        .take(64)
        .collect()
}

fn infer_semantic_role_rank(role_id: &str) -> u8 {
    let r = role_id.to_ascii_lowercase();
    if r == "unauth" || r.contains("anon") || r.contains("public") {
        0
    } else if r.contains("guest") || r.contains("readonly") || r.contains("viewer") {
        5
    } else if r.contains("superadmin") || r.contains("root") || r.contains("owner") {
        40
    } else if r.contains("admin") || r.contains("operator") {
        30
    } else if r.contains("manager")
        || r.contains("mod")
        || r.contains("staff")
        || r.contains("support")
    {
        20
    } else {
        10
    }
}

fn is_privileged_resource(resource_template: &str) -> bool {
    let lower = resource_template.to_ascii_lowercase();
    lower.contains("/admin")
        || lower.contains("/internal")
        || lower.contains("/roles")
        || lower.contains("/permissions")
        || lower.contains("/billing")
        || lower.contains("/settings")
        || lower.contains("mutation")
}

/// Normalizes a URL or path into a clean parameterized resource template (stripping query strings,
/// fragments, and collapsing numeric/UUID/hex path IDs into `{id}`).
#[must_use]
pub fn parameterize_resource_template(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    // Strip query string and fragment safely on ASCII delimiters.
    let no_qf = trimmed.split(['?', '#']).next().unwrap_or(trimmed);
    // Strip scheme + host case-insensitively on ASCII byte boundaries (UTF-8 char-boundary safe).
    let path_part = if no_qf
        .as_bytes()
        .get(..8)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"https://"))
    {
        let rest = &no_qf[8..];
        rest.find('/').map_or("/", |idx| &rest[idx..])
    } else if no_qf
        .as_bytes()
        .get(..7)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"http://"))
    {
        let rest = &no_qf[7..];
        rest.find('/').map_or("/", |idx| &rest[idx..])
    } else {
        no_qf
    };

    let mut out = String::with_capacity(path_part.len().min(256));
    for seg in path_part.split('/') {
        if seg.is_empty() {
            continue;
        }
        // Strip accidental schemeless userinfo@host prefix segments so credentials never persist.
        if out.is_empty() && seg.contains('@') {
            continue;
        }
        out.push('/');
        if is_identifier_segment(seg) {
            out.push_str("{id}");
        } else {
            out.push_str(&seg.to_ascii_lowercase());
        }
        if out.len() >= 256 {
            break;
        }
    }
    if out.is_empty() {
        "/".to_string()
    } else {
        out
    }
}

fn is_identifier_segment(seg: &str) -> bool {
    if seg.starts_with('{') && seg.ends_with('}') && seg.len() >= 3 {
        return true;
    }
    if seg.starts_with(':') && seg.len() >= 2 {
        return true;
    }
    if seg.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    // UUID-like or >= 16-char hex/base64url opaque token segments.
    let hex_dash = seg.len() >= 16 && seg.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-');
    hex_dash
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn sample_hypotheses() -> Vec<JointHypothesisSpec> {
        vec![
            JointHypothesisSpec {
                hypothesis_id: "h_bola".into(),
                hypothesis_class: "bola_idor".into(),
                prior_prob: 0.30,
                expected_net_value_usd: 4_500.0,
                is_null_hypothesis: false,
            },
            JointHypothesisSpec {
                hypothesis_id: "h_cors".into(),
                hypothesis_class: "cors".into(),
                prior_prob: 0.25,
                expected_net_value_usd: 1_200.0,
                is_null_hypothesis: false,
            },
            JointHypothesisSpec {
                hypothesis_id: "h_null".into(),
                hypothesis_class: "benign_null".into(),
                prior_prob: 0.45,
                expected_net_value_usd: 0.0,
                is_null_hypothesis: true,
            },
        ]
    }

    #[test]
    fn eig_is_zero_for_uninformative_rows_and_maximal_for_perfect_oracle() {
        let belief = [0.25, 0.35, 0.40];
        let uninformative = [[0.4, 0.3, 0.2, 0.1]; 3];
        assert_eq!(compute_eig_bits(&belief, &uninformative), 0.0);

        // Perfect noiseless classifier maps each hypothesis to a distinct outcome bucket.
        let oracle = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let eig = compute_eig_bits(&belief, &oracle);
        let h = shannon_entropy_bits(&belief);
        assert!((eig - h).abs() < 1e-12, "eig={eig}, h={h}");
    }

    #[test]
    fn eig_planner_ranks_cheap_disambiguator_and_updates_belief_cleanly() {
        let mut planner = ExpectedInformationGainPlanner::default();
        let hyps = sample_hypotheses();
        let decision = planner.select_next_action(
            &hyps,
            &[
                ProbeAction::ArtifactDiff,
                ProbeAction::AuthzDiffCheck,
                ProbeAction::TargetedNuclei,
            ],
        );
        assert!(matches!(decision, EigPlanDecision::ExecuteAction { .. }));

        // Observe StrongDifferential from AuthzDiffCheck -> posterior mass shifts strongly to h_bola.
        let upd = planner.update_belief(
            &hyps,
            ProbeAction::AuthzDiffCheck,
            ProbeOutcomeBucket::StrongDifferential,
        );
        let sum: f64 = upd.posterior.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(upd.posterior[0] > hyps[0].prior_prob);
        assert!(upd.kl_divergence_bits > 0.0);

        // Dirichlet update adapts online without NaN.
        planner.observe_dirichlet_outcome(
            ProbeAction::AuthzDiffCheck,
            "bola_idor",
            ProbeOutcomeBucket::StrongDifferential,
            5.0,
        );
        let row = planner.likelihood_row(ProbeAction::AuthzDiffCheck, "bola_idor");
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(row[ProbeOutcomeBucket::StrongDifferential.index()] > 0.65);
    }

    #[test]
    fn role_policy_solver_detects_all_three_algebraic_anomalies_and_ranks_account_roi() {
        let mut solver = RolePolicyMatrixSolver::new();

        // 1. Privilege Inversion: unauth Allowed on /api/v1/admin/audit while admin Denied.
        solver.observe(&PolicyObservation {
            role_id: "unauth".into(),
            tenant_id: None,
            declared_privilege_rank: Some(0),
            resource_template: "https://api.acme.test/api/v1/admin/audit".into(),
            verb: PolicyVerb::Get,
            state: PolicyCellState::Allow,
            resource_owner_tenant: None,
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec![],
            observed_structural_hash: None,
            expected_finding_ev_usd: 5_000.0,
        });
        solver.observe(&PolicyObservation {
            role_id: "admin".into(),
            tenant_id: None,
            declared_privilege_rank: Some(30),
            resource_template: "https://api.acme.test/api/v1/admin/audit".into(),
            verb: PolicyVerb::Get,
            state: PolicyCellState::Deny,
            resource_owner_tenant: None,
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec!["bearerAuth".into()],
            observed_structural_hash: None,
            expected_finding_ev_usd: 5_000.0,
        });

        // 2. Cross-Tenant Symmetry Gap via AuthDiffVerdict (tenant_b leaks tenant_a invoice).
        solver.ingest_auth_diff_verdict(
            &AuthDiffVerdict {
                url: "https://api.acme.test/api/v1/orgs/101/invoices/999123".into(),
                method: "GET".into(),
                classification: "bola_idor_candidate".into(),
                latent_leak_ratio: 0.91,
                json_schema_jaccard: 0.98,
                owner_canary_leaked: true,
                double_replay_confirmed: true,
            },
            "tenant_a_user",
            Some("tenant_a"),
            "tenant_b_user",
            Some("tenant_b"),
            6_000.0,
        );

        // 3. Verb/Method Symmetry Gap: GET guarded with bearerAuth, DELETE unguarded for user!
        solver.observe(&PolicyObservation {
            role_id: "tenant_a_user".into(),
            tenant_id: Some("tenant_a".into()),
            declared_privilege_rank: Some(10),
            resource_template: "/api/v1/projects/42".into(),
            verb: PolicyVerb::Get,
            state: PolicyCellState::Allow,
            resource_owner_tenant: Some("tenant_a".into()),
            has_tenant_scope_predicate: true,
            openapi_security_schemes: vec!["bearerAuth".into()],
            observed_structural_hash: Some(0xABCD),
            expected_finding_ev_usd: 3_000.0,
        });
        solver.observe(&PolicyObservation {
            role_id: "tenant_a_user".into(),
            tenant_id: Some("tenant_a".into()),
            declared_privilege_rank: Some(10),
            resource_template: "/api/v1/projects/42".into(),
            verb: PolicyVerb::Delete,
            state: PolicyCellState::Allow,
            resource_owner_tenant: Some("tenant_a".into()),
            has_tenant_scope_predicate: true,
            openapi_security_schemes: vec![],
            observed_structural_hash: None,
            expected_finding_ev_usd: 3_000.0,
        });

        let hierarchy = solver.infer_role_hierarchy();
        assert!(hierarchy
            .iter()
            .any(|e| e.lower_role == "unauth" && e.higher_role == "admin"));

        let anomalies = solver.detect_anomalies();
        assert!(anomalies
            .iter()
            .any(|a| a.kind == PolicyAnomalyKind::PrivilegeInversion));
        assert!(anomalies
            .iter()
            .any(|a| a.kind == PolicyAnomalyKind::CrossTenantSymmetryGap));
        assert!(anomalies
            .iter()
            .any(|a| a.kind == PolicyAnomalyKind::VerbMethodSymmetryGap));
        assert!(anomalies.iter().all(|a| a.requires_human_review));

        // 4. Test-Account ROI when 1 account is already provisioned -> DualPeerTenantAccounts wins!
        let roi_1 = solver.compute_test_account_roi("api.acme.test", 1, false);
        assert_eq!(
            roi_1.recommended_next_tier,
            Some(TestAccountTier::DualPeerTenantAccounts)
        );
        assert!(roi_1.total_unlockable_ev_usd > 0.0);

        let summary = solver.summarize_with_eig(
            "api.acme.test",
            &ExpectedInformationGainPlanner::default(),
            &sample_hypotheses(),
            &ALL_CLOSED_ACTIONS,
            1,
            false,
        );
        assert!(summary.passive_analysis_only);
        assert!(summary.auto_submit_prohibited);
        assert!(!summary.top_action_rankings.is_empty());
    }

    #[test]
    fn degenerate_empty_single_and_nan_inputs_never_panic_or_produce_nan() {
        let planner = ExpectedInformationGainPlanner::new(EigPlannerConfig {
            compliance_risk_lambda: f64::NAN,
            min_eig_roi_floor: f64::NEG_INFINITY,
            min_eig_bits_floor: f64::INFINITY,
            dirichlet_prior_strength: -5.0,
        });
        assert!(matches!(
            planner.select_next_action(&[], &ALL_CLOSED_ACTIONS),
            EigPlanDecision::OptimalStop { .. }
        ));

        let single = vec![JointHypothesisSpec {
            hypothesis_id: "only".into(),
            hypothesis_class: "bola_idor".into(),
            prior_prob: f64::NAN,
            expected_net_value_usd: f64::INFINITY,
            is_null_hypothesis: false,
        }];
        let ranked = planner.rank_actions(&single, &[ProbeAction::AuthzDiffCheck]);
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].eig_bits, 0.0);
        assert!(ranked[0].eig_roi_usd_bits_per_step.is_finite());

        let upd = planner.update_belief(
            &single,
            ProbeAction::AuthzDiffCheck,
            ProbeOutcomeBucket::NoSignal,
        );
        assert_eq!(upd.posterior, vec![1.0]);

        // Multibyte UTF-8 & secret-scrubbing safety in RolePolicyMatrixSolver:
        let gh_tok = ["ghp", "0123456789abcdefghijklmnopqrstuvwxyz"].join("_");
        assert_eq!(
            parameterize_resource_template(&format!(
                "HTTPS://café.example/api/v1/users/999?token={gh_tok}"
            )),
            "/api/v1/users/{id}"
        );
        assert_eq!(parameterize_resource_template("€€€"), "/€€€");
    }

    #[test]
    fn symmetric_two_tenant_bola_is_preserved_after_same_tenant_allow_and_clean_deny_never_false_triggers_bfla(
    ) {
        let mut solver = RolePolicyMatrixSolver::new();

        // 1. Symmetric 2-tenant audit on /api/v1/invoices/{id}:
        // First tenant_a legitimately accesses its OWN invoice (`Allow`, owner = tenant_a),
        // then AuthDiffVerdict confirms tenant_a leaking tenant_b's invoice (`Drift`, owner = tenant_b).
        solver.observe(&PolicyObservation {
            role_id: "tenant_a_user".into(),
            tenant_id: Some("tenant_a".into()),
            declared_privilege_rank: Some(10),
            resource_template: "https://api.acme.test/api/v1/invoices/1001".into(),
            verb: PolicyVerb::Get,
            state: PolicyCellState::Allow,
            resource_owner_tenant: Some("tenant_a".into()),
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec!["bearerAuth".into()],
            observed_structural_hash: None,
            expected_finding_ev_usd: 5_000.0,
        });
        solver.ingest_auth_diff_verdict(
            &AuthDiffVerdict {
                url: "https://api.acme.test/api/v1/invoices/2002".into(),
                method: "GET".into(),
                classification: "bola_idor_candidate".into(),
                latent_leak_ratio: 0.94,
                json_schema_jaccard: 0.97,
                owner_canary_leaked: true,
                double_replay_confirmed: true,
            },
            "tenant_b_user",
            Some("tenant_b"),
            "tenant_a_user",
            Some("tenant_a"),
            5_000.0,
        );

        let anomalies = solver.detect_anomalies();
        assert!(
            anomalies.iter().any(|a| {
                a.kind == PolicyAnomalyKind::CrossTenantSymmetryGap
                    && a.involved_roles.contains(&"tenant_a_user".to_string())
                    && a.involved_roles.contains(&"owner:tenant_b".to_string())
            }),
            "confirmed cross-tenant BOLA must not be masked by prior same-tenant Allow: {anomalies:?}"
        );

        // 2. Clean 403 Deny on DELETE (with empty schemes from AuthDiffVerdict) alongside
        // bearerAuth-guarded GET must NEVER trigger a false-positive VerbMethodSymmetryGap.
        let mut clean_solver = RolePolicyMatrixSolver::new();
        clean_solver.observe(&PolicyObservation {
            role_id: "tenant_a_user".into(),
            tenant_id: Some("tenant_a".into()),
            declared_privilege_rank: Some(10),
            resource_template: "/api/v1/projects/42".into(),
            verb: PolicyVerb::Get,
            state: PolicyCellState::Allow,
            resource_owner_tenant: Some("tenant_a".into()),
            has_tenant_scope_predicate: true,
            openapi_security_schemes: vec!["bearerAuth".into()],
            observed_structural_hash: None,
            expected_finding_ev_usd: 3_000.0,
        });
        clean_solver.observe(&PolicyObservation {
            role_id: "unauth".into(),
            tenant_id: None,
            declared_privilege_rank: Some(0),
            resource_template: "/api/v1/projects/42".into(),
            verb: PolicyVerb::Delete,
            state: PolicyCellState::Deny,
            resource_owner_tenant: Some("tenant_a".into()),
            has_tenant_scope_predicate: true,
            openapi_security_schemes: vec![],
            observed_structural_hash: None,
            expected_finding_ev_usd: 3_000.0,
        });
        clean_solver.observe(&PolicyObservation {
            role_id: "admin".into(),
            tenant_id: Some("tenant_a".into()),
            declared_privilege_rank: Some(30),
            resource_template: "/api/v1/projects/42".into(),
            verb: PolicyVerb::Delete,
            state: PolicyCellState::Allow,
            resource_owner_tenant: Some("tenant_a".into()),
            has_tenant_scope_predicate: true,
            openapi_security_schemes: vec![],
            observed_structural_hash: None,
            expected_finding_ev_usd: 3_000.0,
        });
        let clean_anomalies = clean_solver.detect_anomalies();
        assert!(
            !clean_anomalies
                .iter()
                .any(|a| a.kind == PolicyAnomalyKind::VerbMethodSymmetryGap),
            "clean 403 Deny or admin Delete must not fire VerbMethodSymmetryGap: {clean_anomalies:?}"
        );

        // 3. PolicyVerb::Other must scrub embedded secrets before storage & reporting.
        let mut verb_solver = RolePolicyMatrixSolver::new();
        let raw_secret = ["ghp", "0123456789abcdefghijklmnopqrstuvwxyz"].join("_");
        verb_solver.observe(&PolicyObservation {
            role_id: "unauth".into(),
            tenant_id: None,
            declared_privilege_rank: Some(0),
            resource_template: "/api/v1/cache/99".into(),
            verb: PolicyVerb::Other(format!("PURGE {raw_secret}")),
            state: PolicyCellState::Allow,
            resource_owner_tenant: None,
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec![],
            observed_structural_hash: None,
            expected_finding_ev_usd: 1_000.0,
        });
        verb_solver.observe(&PolicyObservation {
            role_id: "admin".into(),
            tenant_id: None,
            declared_privilege_rank: Some(30),
            resource_template: "/api/v1/cache/99".into(),
            verb: PolicyVerb::Other(format!("PURGE {raw_secret}")),
            state: PolicyCellState::Deny,
            resource_owner_tenant: None,
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec!["bearerAuth".into()],
            observed_structural_hash: None,
            expected_finding_ev_usd: 1_000.0,
        });
        let json = serde_json::to_string(&verb_solver.detect_anomalies()).expect("serialize");
        assert!(
            !json.contains("0123456789"),
            "raw secret leaked via PolicyVerb::Other: {json}"
        );
    }

    proptest! {
        #[test]
        fn prop_eig_nonnegative_and_bounded_by_prior_entropy(
            priors in proptest::collection::vec(-1.0_f64..10.0, 1..10),
            liks in proptest::collection::vec(
                [0.0_f64..5.0, 0.0_f64..5.0, 0.0_f64..5.0, 0.0_f64..5.0],
                1..10,
            ),
        ) {
            let h = priors.len().min(liks.len());
            let eig = compute_eig_bits(&priors[..h], &liks[..h]);
            let ent = shannon_entropy_bits(&priors[..h]);
            prop_assert!(eig.is_finite() && eig >= 0.0);
            prop_assert!(eig <= ent + 1e-12);
        }

        #[test]
        fn prop_bayesian_posterior_always_valid_simplex(
            priors in proptest::collection::vec(0.0_f64..10.0, 1..8),
            outcome_idx in 0_usize..NUM_OUTCOME_BUCKETS,
        ) {
            let hyps: Vec<JointHypothesisSpec> = priors
                .iter()
                .enumerate()
                .map(|(i, &p)| JointHypothesisSpec {
                    hypothesis_id: format!("h_{i}"),
                    hypothesis_class: if i == 0 { "benign_null".into() } else { format!("class_{i}") },
                    prior_prob: p,
                    expected_net_value_usd: 1_000.0,
                    is_null_hypothesis: i == 0,
                })
                .collect();
            let planner = ExpectedInformationGainPlanner::default();
            let upd = planner.update_belief(&hyps, ProbeAction::ArtifactDiff, ProbeOutcomeBucket::ALL[outcome_idx]);
            prop_assert_eq!(upd.posterior.len(), hyps.len());
            let sum: f64 = upd.posterior.iter().sum();
            prop_assert!((sum - 1.0).abs() <= 1e-10);
            prop_assert!(upd.posterior.iter().all(|&p| p.is_finite() && (0.0..=1.0).contains(&p)));
            prop_assert!(upd.kl_divergence_bits.is_finite() && upd.kl_divergence_bits >= 0.0);
        }

        #[test]
        fn prop_joint_eig_exhibits_monotone_submodular_diminishing_returns(
            priors in proptest::collection::vec(0.1_f64..5.0, 2..6),
            row_a in proptest::collection::vec(
                [0.05_f64..5.0, 0.05_f64..5.0, 0.05_f64..5.0, 0.05_f64..5.0],
                6..7,
            ),
            row_b in proptest::collection::vec(
                [0.05_f64..5.0, 0.05_f64..5.0, 0.05_f64..5.0, 0.05_f64..5.0],
                6..7,
            ),
            row_c in proptest::collection::vec(
                [0.05_f64..5.0, 0.05_f64..5.0, 0.05_f64..5.0, 0.05_f64..5.0],
                6..7,
            ),
        ) {
            // For conditionally independent experiments given H, mutual information I(H; O_S) is
            // strictly monotone AND submodular (Krause & Guestrin 2005):
            //   I(H; O_c | O_a) >= I(H; O_c | O_a, O_b)
            // Equivalently:
            //   [I(H; O_a, O_c) - I(H; O_a)] >= [I(H; O_a, O_b, O_c) - I(H; O_a, O_b)]
            let h = priors.len();
            let ma = row_a[..h].to_vec();
            let mb = row_b[..h].to_vec();
            let mc = row_c[..h].to_vec();

            let i_a = compute_joint_eig_bits(&priors, std::slice::from_ref(&ma));
            let i_ab = compute_joint_eig_bits(&priors, &[ma.clone(), mb.clone()]);
            let i_ac = compute_joint_eig_bits(&priors, &[ma.clone(), mc.clone()]);
            let i_abc = compute_joint_eig_bits(&priors, &[ma, mb, mc]);

            // Monotonicity: adding experiment B or C never decreases joint mutual information.
            prop_assert!(i_ab >= i_a - 1e-11);
            prop_assert!(i_ac >= i_a - 1e-11);
            prop_assert!(i_abc >= i_ab - 1e-11);

            // Submodularity (diminishing marginal information gain):
            let gain_small = i_ac - i_a;
            let gain_large = i_abc - i_ab;
            prop_assert!(
                gain_small >= gain_large - 1e-10,
                "submodularity violated: gain_small={gain_small}, gain_large={gain_large}"
            );
        }
    }

    #[test]
    fn secure_two_tenant_audit_never_false_triggers_cross_tenant_gap_and_roi_ors_multi_tenant() {
        // #273 #15 reproducer: secure 2-tenant audit with two clean Denied cross-tenant checks
        // followed by own-tenant baselines MUST emit ZERO CrossTenantSymmetryGap anomalies.
        let mut solver = RolePolicyMatrixSolver::new();
        solver.ingest_auth_diff_verdict(
            &AuthDiffVerdict {
                url: "https://api.acme.test/api/v1/invoices/2002".into(),
                method: "GET".into(),
                classification: "clean_denied".into(),
                latent_leak_ratio: 0.05,
                json_schema_jaccard: 0.10,
                owner_canary_leaked: false,
                double_replay_confirmed: false,
            },
            "tenant_b_user",
            Some("tenant_b"),
            "tenant_a_user",
            Some("tenant_a"),
            4_000.0,
        );
        solver.ingest_auth_diff_verdict(
            &AuthDiffVerdict {
                url: "https://api.acme.test/api/v1/invoices/1001".into(),
                method: "GET".into(),
                classification: "clean_denied".into(),
                latent_leak_ratio: 0.04,
                json_schema_jaccard: 0.08,
                owner_canary_leaked: false,
                double_replay_confirmed: false,
            },
            "tenant_a_user",
            Some("tenant_a"),
            "tenant_b_user",
            Some("tenant_b"),
            4_000.0,
        );

        let anomalies = solver.detect_anomalies();
        assert!(
            !anomalies
                .iter()
                .any(|a| a.kind == PolicyAnomalyKind::CrossTenantSymmetryGap),
            "secure 2-tenant audit falsely triggered CrossTenantSymmetryGap: {anomalies:?}"
        );
        assert_eq!(solver.cell_count(), 2);

        // #273 #15 ROI flag OR regression: earlier role lacks resource_owner_tenant on a non-{id}
        // URL, later role supplies resource_owner_tenant -> surface must be marked multi-tenant!
        let mut roi_solver = RolePolicyMatrixSolver::new();
        roi_solver.observe(&PolicyObservation {
            role_id: "unauth".into(),
            tenant_id: None,
            declared_privilege_rank: Some(0),
            resource_template: "/api/v1/org/export".into(),
            verb: PolicyVerb::Get,
            state: PolicyCellState::Deny,
            resource_owner_tenant: None,
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec!["bearerAuth".into()],
            observed_structural_hash: None,
            expected_finding_ev_usd: 4_000.0,
        });
        roi_solver.observe(&PolicyObservation {
            role_id: "tenant_a_user".into(),
            tenant_id: Some("tenant_a".into()),
            declared_privilege_rank: Some(10),
            resource_template: "/api/v1/org/export".into(),
            verb: PolicyVerb::Get,
            state: PolicyCellState::Allow,
            resource_owner_tenant: Some("tenant_a".into()),
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec!["bearerAuth".into()],
            observed_structural_hash: None,
            expected_finding_ev_usd: 4_000.0,
        });
        let roi = roi_solver.compute_test_account_roi("api.acme.test", 1, false);
        assert_eq!(
            roi.recommended_next_tier,
            Some(TestAccountTier::DualPeerTenantAccounts)
        );
        let dual_tier = roi
            .tier_rankings
            .iter()
            .find(|t| t.tier == TestAccountTier::DualPeerTenantAccounts)
            .expect("dual tier present");
        assert_eq!(dual_tier.unlocked_surface_count, 1);
    }

    #[test]
    fn coverage_set_likelihood_row_optimal_stop_drift_and_hash_collision_anomalies() {
        // 1. set_likelihood_row + non-empty dirichlet_counts rank_actions + duplicate actions mask
        let mut planner = ExpectedInformationGainPlanner::new(EigPlannerConfig {
            min_eig_roi_floor: 1.0,
            min_eig_bits_floor: 0.005,
            ..EigPlannerConfig::default()
        });
        assert!((planner.config().compliance_risk_lambda - 2.5).abs() < 1e-12);
        planner.set_likelihood_row(
            ProbeAction::CorsOriginCheck,
            "  BOLA_IDOR ",
            [0.05, 0.05, 0.85, 0.05],
        );
        let row = planner.likelihood_row(ProbeAction::CorsOriginCheck, "bola_idor");
        assert!((row[ProbeOutcomeBucket::StrongDifferential.index()] - 0.85).abs() < 1e-9);

        let hyps = sample_hypotheses();
        let dup_actions = [
            ProbeAction::CorsOriginCheck,
            ProbeAction::CorsOriginCheck,
            ProbeAction::AuthzDiffCheck,
            ProbeAction::PassiveInspect,
        ];
        let ranked = planner.rank_actions(&hyps, &dup_actions);
        assert_eq!(ranked.len(), 3, "duplicate actions must be deduplicated");
        let mat = planner.likelihood_matrix(ProbeAction::CorsOriginCheck, &hyps);
        assert_eq!(mat.len(), hyps.len());

        // 2. OptimalStop when EIG-ROI falls below floor (both direct and via summarize_with_eig)
        let strict_planner = ExpectedInformationGainPlanner::new(EigPlannerConfig {
            min_eig_roi_floor: 1e9,
            min_eig_bits_floor: 0.005,
            ..EigPlannerConfig::default()
        });
        let stop_dec = strict_planner.select_next_action(&hyps, &ALL_CLOSED_ACTIONS);
        assert!(matches!(
            stop_dec,
            EigPlanDecision::OptimalStop { ref reason, .. } if reason.contains("eig_roi_below_floor")
        ));

        // 3. Cross-tenant Drift (0.95) and Allow (0.85) + structural hash collision (0.78)
        let mut solver = RolePolicyMatrixSolver::new();
        // Direct Allow on foreign owner's resource -> confidence 0.85
        solver.observe(&PolicyObservation {
            role_id: "tenant_a_user".into(),
            tenant_id: Some("tenant_a".into()),
            declared_privilege_rank: Some(10),
            resource_template: "/api/v1/reports/42".into(),
            verb: PolicyVerb::Get,
            state: PolicyCellState::Allow,
            resource_owner_tenant: Some("tenant_b".into()),
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec!["bearerAuth".into()],
            observed_structural_hash: Some(0xDEAD_BEEF),
            expected_finding_ev_usd: 3_000.0,
        });
        // Peer tenant_b accesses same template with identical structural hash -> collision 0.78
        solver.observe(&PolicyObservation {
            role_id: "tenant_b_user".into(),
            tenant_id: Some("tenant_b".into()),
            declared_privilege_rank: Some(10),
            resource_template: "/api/v1/reports/99".into(),
            verb: PolicyVerb::Get,
            state: PolicyCellState::Allow,
            resource_owner_tenant: Some("tenant_b".into()),
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec!["bearerAuth".into()],
            observed_structural_hash: Some(0xDEAD_BEEF),
            expected_finding_ev_usd: 3_000.0,
        });
        // Cross-tenant Drift -> confidence 0.95
        solver.observe(&PolicyObservation {
            role_id: "tenant_b_user".into(),
            tenant_id: Some("tenant_b".into()),
            declared_privilege_rank: Some(10),
            resource_template: "/api/v1/secrets/77".into(),
            verb: PolicyVerb::Get,
            state: PolicyCellState::Drift,
            resource_owner_tenant: Some("tenant_a".into()),
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec![],
            observed_structural_hash: None,
            expected_finding_ev_usd: 8_000.0,
        });
        // GraphQL Mutation VerbMethodSymmetryGap + allow_set_inclusion edge
        solver.observe(&PolicyObservation {
            role_id: "member_basic".into(),
            tenant_id: None,
            declared_privilege_rank: None,
            resource_template: "/graphql".into(),
            verb: PolicyVerb::GraphQlQuery,
            state: PolicyCellState::Allow,
            resource_owner_tenant: None,
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec!["bearerAuth".into()],
            observed_structural_hash: None,
            expected_finding_ev_usd: 2_000.0,
        });
        solver.observe(&PolicyObservation {
            role_id: "member_power".into(),
            tenant_id: None,
            declared_privilege_rank: None,
            resource_template: "/graphql".into(),
            verb: PolicyVerb::GraphQlQuery,
            state: PolicyCellState::Allow,
            resource_owner_tenant: None,
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec!["bearerAuth".into()],
            observed_structural_hash: None,
            expected_finding_ev_usd: 2_000.0,
        });
        solver.observe(&PolicyObservation {
            role_id: "member_power".into(),
            tenant_id: None,
            declared_privilege_rank: None,
            resource_template: "/graphql".into(),
            verb: PolicyVerb::GraphQlMutation,
            state: PolicyCellState::Drift,
            resource_owner_tenant: None,
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec![],
            observed_structural_hash: None,
            expected_finding_ev_usd: 4_000.0,
        });

        let hierarchy = solver.infer_role_hierarchy();
        assert!(hierarchy.iter().any(|e| e.lower_role == "member_basic"
            && e.higher_role == "member_power"
            && e.basis == "allow_set_inclusion"));

        let anomalies = solver.detect_anomalies_with_hierarchy(&hierarchy);
        assert_eq!(anomalies, solver.detect_anomalies());
        assert!(anomalies.iter().any(|a| {
            a.kind == PolicyAnomalyKind::CrossTenantSymmetryGap
                && (a.confidence - 0.95).abs() < 1e-9
        }));
        assert!(anomalies.iter().any(|a| {
            a.kind == PolicyAnomalyKind::CrossTenantSymmetryGap
                && (a.confidence - 0.85).abs() < 1e-9
        }));
        assert!(anomalies.iter().any(|a| {
            a.kind == PolicyAnomalyKind::CrossTenantSymmetryGap
                && (a.confidence - 0.78).abs() < 1e-9
                && a.rationale.contains("structural hash collision")
        }));
        assert!(anomalies.iter().any(|a| {
            a.kind == PolicyAnomalyKind::VerbMethodSymmetryGap
                && a.recommended_action == ProbeAction::GraphqlBoundaryCheck
        }));

        let summary = solver.summarize_with_eig(
            "api.acme.test",
            &strict_planner,
            &hyps,
            &ALL_CLOSED_ACTIONS,
            2,
            true,
        );
        assert!(matches!(
            summary.eig_decision,
            EigPlanDecision::OptimalStop { .. }
        ));
        assert!(!summary.top_action_rankings.is_empty());

        // 4. Enum & utility branch coverage (PolicyVerb, PolicyAnomalyKind, TestAccountTier, >32 hyps)
        for (raw, expected) in [
            ("GET", PolicyVerb::Get),
            ("HEAD", PolicyVerb::Head),
            ("OPTIONS", PolicyVerb::Options),
            ("POST", PolicyVerb::Post),
            ("PUT", PolicyVerb::Put),
            ("PATCH", PolicyVerb::Patch),
            ("DELETE", PolicyVerb::Delete),
            ("QUERY", PolicyVerb::GraphQlQuery),
            ("MUTATION", PolicyVerb::GraphQlMutation),
            ("TRACE", PolicyVerb::Other("TRACE".into())),
        ] {
            let parsed = PolicyVerb::parse(raw);
            assert_eq!(parsed, expected);
            assert!(!parsed.as_str().is_empty());
        }
        assert_eq!(
            PolicyAnomalyKind::PrivilegeInversion.as_str(),
            "privilege_inversion"
        );
        assert_eq!(
            PolicyAnomalyKind::CrossTenantSymmetryGap.as_str(),
            "cross_tenant_symmetry_gap"
        );
        assert_eq!(
            PolicyAnomalyKind::VerbMethodSymmetryGap.as_str(),
            "verb_method_symmetry_gap"
        );
        assert_eq!(
            TestAccountTier::SingleUserAccount.as_str(),
            "single_user_account"
        );
        assert_eq!(
            TestAccountTier::DualPeerTenantAccounts.as_str(),
            "dual_peer_tenant_accounts"
        );
        assert_eq!(
            TestAccountTier::PrivilegedAdminAccount.as_str(),
            "privileged_admin_account"
        );

        // > 32 hypotheses exercises heap fallback paths of shannon_entropy_bits & compute_eig_bits
        let big_b = vec![1.0_f64; 40];
        let big_l: Vec<[f64; NUM_OUTCOME_BUCKETS]> = (0..40)
            .map(|i| {
                let mut r = [0.1_f64; NUM_OUTCOME_BUCKETS];
                r[i % NUM_OUTCOME_BUCKETS] = 0.7;
                r
            })
            .collect();
        assert!(shannon_entropy_bits(&big_b) > 5.0);
        assert!(compute_eig_bits(&big_b, &big_l) > 0.5);
        assert_eq!(compute_joint_eig_bits(&[0.5, 0.5], &[]), 0.0);
        assert_eq!(compute_joint_eig_bits(&[0.5, 0.5], &[vec![[0.5; 4]]]), 0.0);
        assert_eq!(
            parameterize_resource_template(
                "http://user:pass@host.test/api/:orgId/550e8400-e29b-41d4-a716-446655440000"
            ),
            "/api/{id}/{id}"
        );
        assert_eq!(parameterize_resource_template("   "), "");
        assert_eq!(parameterize_resource_template("user@host/"), "/");
        assert!(planner
            .update_belief(
                &[],
                ProbeAction::PassiveInspect,
                ProbeOutcomeBucket::NoSignal
            )
            .posterior
            .is_empty());
    }
}
