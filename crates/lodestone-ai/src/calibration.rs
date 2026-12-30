//! **Distribution-Free Online Calibration (`VennAbersCalibrator`), Conformal Risk Control
//! (`ConformalRiskController`: Split CRC + Online Conformal PID), Brier/ECE
//! `CalibrationScorecard`, and `AutoDemotionGuard` (`#20` I7, `#93` Upgrade #1)**.
//!
//! - Pure-safe-Rust `O(N log N)` Pool-Adjacent-Violators Algorithm (PAVA) isotonic regression
//!   (zero `.unwrap()`/`.expect()`).
//! - Sliding-window (`W = 256`) Inductive Venn-Abers Predictor outputting finite-sample calibrated
//!   bounds `(p_0, p_1)`, minimax point estimate `p_cal = p_1 / (1 - p_0 + p_1)`, and epistemic
//!   uncertainty width `u_va = |p_1 - p_0|`.
//! - **Conformal Risk Control (Angelopoulos et al., ICLR 2024, `arXiv:2208.02814`)** +
//!   **Online Conformal PID Control (Angelopoulos, Candès, Tibshirani, NeurIPS 2023,
//!   `arXiv:2307.16895`)** providing finite-sample false-alert risk control
//!   `E[L_{n+1}(lambda_hat)] <= alpha` and non-stationary drift tracking.
//! - Continuous Brier Score, Brier Skill Score (`BSS`), 10-bin equal-mass Adaptive ECE, TTFVB,
//!   shadow counterfactual `$/pod-hour` uplift, and fail-closed `AutoDemotionGuard` clamping AI
//!   weight to `0.25` whenever `BSS < -0.05` or `ECE > 0.15` over `>= 64` labeled samples.

use std::collections::VecDeque;

use lodestone_core::{CalibrationMetrics, VennAbersInterval};
use serde::{Deserialize, Serialize};

/// Default sliding calibration window size per System-1 binary head.
pub const DEFAULT_VENN_ABERS_WINDOW: usize = 256;
/// Default sliding window for Brier/ECE telemetry.
pub const DEFAULT_SCORECARD_WINDOW: usize = 500;
/// Entropy threshold for System-1 -> System-2 escalation (`#8 §4.1`).
pub const DEFAULT_ENTROPY_ESCALATION_THRESHOLD: f64 = 0.35;
/// Venn-Abers epistemic interval width threshold for escalation (`#20` I7).
pub const DEFAULT_VENN_ABERS_WIDTH_THRESHOLD: f64 = 0.25;
/// Default target false-alert risk level `alpha` for Conformal Risk Control (`5%`).
pub const DEFAULT_CRC_ALPHA: f64 = 0.05;
/// Default sliding window capacity for Split CRC & Conformal PID.
pub const DEFAULT_CRC_WINDOW: usize = 256;

#[derive(Debug, Clone, Copy)]
struct PavBlock {
    sum_y: f64,
    weight: f64,
    count: usize,
}

impl PavBlock {
    #[inline]
    fn mean(self) -> f64 {
        self.sum_y / self.weight.max(1e-12)
    }
}

/// Fits a non-decreasing isotonic regression via Pool-Adjacent-Violators (PAVA).
///
/// Exact ties in `scores` are grouped into a single initial block so identical scores always
/// receive identical fitted probabilities and non-decreasing order holds strictly for every
/// `scores[i] <= scores[j]`. Non-finite scores preserve sign monotonicity (`+Inf -> +1e6`,
/// `-Inf -> -1e6`, `NaN -> 0.0`).
#[must_use]
pub fn pava_isotonic(scores: &[f64], labels: &[f64]) -> Vec<f64> {
    let n = scores.len().min(labels.len());
    if n == 0 {
        return Vec::new();
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let sa = sanitize_score_f64(scores[a]);
        let sb = sanitize_score_f64(scores[b]);
        sa.total_cmp(&sb).then_with(|| a.cmp(&b))
    });

    let mut blocks: Vec<PavBlock> = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        let x0 = sanitize_score_f64(scores[order[i]]);
        let mut sum_y = sanitize_f64(labels[order[i]]).clamp(0.0, 1.0);
        let mut count = 1_usize;
        while i + count < n && sanitize_score_f64(scores[order[i + count]]) == x0 {
            sum_y += sanitize_f64(labels[order[i + count]]).clamp(0.0, 1.0);
            count += 1;
        }
        blocks.push(PavBlock {
            sum_y,
            weight: count as f64,
            count,
        });
        while blocks.len() > 1 {
            let k = blocks.len();
            if blocks[k - 2].mean() > blocks[k - 1].mean() {
                if let Some(right) = blocks.pop() {
                    if let Some(left) = blocks.last_mut() {
                        left.sum_y += right.sum_y;
                        left.weight += right.weight;
                        left.count += right.count;
                    }
                }
            } else {
                break;
            }
        }
        i += count;
    }

    let mut fitted = vec![0.0_f64; n];
    let mut cursor = 0_usize;
    for blk in blocks {
        let val = blk.mean().clamp(0.0, 1.0);
        for _ in 0..blk.count {
            fitted[order[cursor]] = val;
            cursor += 1;
        }
    }
    fitted
}

/// Sliding-window Inductive Venn-Abers Predictor (`W = 256`) for distribution-free binary calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VennAbersCalibrator {
    capacity: usize,
    samples: VecDeque<(f64, bool)>,
}

impl Default for VennAbersCalibrator {
    fn default() -> Self {
        Self::new(DEFAULT_VENN_ABERS_WINDOW)
    }
}

impl VennAbersCalibrator {
    /// Creates an empty calibrator with sliding window size `capacity`.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(8);
        Self {
            capacity: cap,
            samples: VecDeque::with_capacity(cap),
        }
    }

    /// Number of labeled calibration outcomes currently in the window.
    #[must_use]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// True if no calibration observations have been recorded yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Records a new labeled outcome `(raw_score, outcome)` into the sliding window.
    pub fn observe(&mut self, raw_score: f64, outcome: bool) {
        let s = sanitize_score_f64(raw_score);
        if self.samples.len() >= self.capacity {
            self.samples.pop_front();
        }
        self.samples.push_back((s, outcome));
    }

    /// Computes distribution-free Venn-Abers bounds `(p_0, p_1)`, minimax `p_cal`, and
    /// epistemic uncertainty width `u_va = |p_1 - p_0|` for `raw_score`.
    #[must_use]
    pub fn predict(&self, raw_score: f64) -> VennAbersInterval {
        let s = sanitize_score_f64(raw_score);
        if self.samples.len() < 4 {
            // Cold-start conservative wide interval so router knows support is thin.
            let p_raw = sigmoid_f64(s);
            let p0 = (p_raw * 0.5).clamp(0.0, 1.0);
            let p1 = (p_raw * 0.5 + 0.5).clamp(p0, 1.0);
            return VennAbersInterval::from_bounds(p0, p1);
        }

        let n = self.samples.len();
        let mut scores = Vec::with_capacity(n + 1);
        let mut labels0 = Vec::with_capacity(n + 1);
        let mut labels1 = Vec::with_capacity(n + 1);
        for &(sc, y) in &self.samples {
            scores.push(sc);
            let yf = if y { 1.0 } else { 0.0 };
            labels0.push(yf);
            labels1.push(yf);
        }
        scores.push(s);
        labels0.push(0.0);
        labels1.push(1.0);

        let fit0 = pava_isotonic(&scores, &labels0);
        let fit1 = pava_isotonic(&scores, &labels1);
        VennAbersInterval::from_bounds(fit0[n], fit1[n])
    }

    /// Returns `true` when either Shannon entropy (`>= 0.35`) or Venn-Abers interval width
    /// (`>= 0.25`) indicates the System-1 decision should escalate to Tier 2 (`#20` I7).
    #[must_use]
    pub fn should_escalate(interval: &VennAbersInterval, entropy_norm: f64) -> bool {
        let h = sanitize_f64(entropy_norm);
        h >= DEFAULT_ENTROPY_ESCALATION_THRESHOLD
            || interval.uncertainty_width >= DEFAULT_VENN_ABERS_WIDTH_THRESHOLD
    }
}

// ============================================================================
// Conformal Risk Control (Split CRC + Online Conformal PID, #93 Upgrade #1)
// ============================================================================

/// Configuration for [`ConformalRiskController`] (`arXiv:2208.02814` + `arXiv:2307.16895`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConformalRiskConfig {
    /// Target expected false-alert risk ceiling `alpha in [0.005, 0.50]` (default `0.05`).
    pub target_alpha: f64,
    /// Sliding calibration window `W` for Split CRC (`default 256`).
    pub window_capacity: usize,
    /// Proportional step size `eta` for Online Conformal PID (default `0.05`).
    pub pid_eta: f64,
    /// Integral gain `k_I` for Online Conformal PID drift recovery (default `0.02`).
    pub pid_ki: f64,
    /// Tanh saturator scale `C_I` for integrator `I_t` (default `1.0`).
    pub pid_ci: f64,
    /// Exponential decay `rho in (0, 1]` on integrator `I_t` (default `0.95`).
    pub pid_decay: f64,
    /// Lower clamp `lambda_min` on alert threshold (default `0.05`).
    pub lambda_min: f64,
    /// Upper clamp `lambda_max` on alert threshold (default `0.99`).
    pub lambda_max: f64,
}

impl Default for ConformalRiskConfig {
    fn default() -> Self {
        Self {
            target_alpha: DEFAULT_CRC_ALPHA,
            window_capacity: DEFAULT_CRC_WINDOW,
            pid_eta: 0.05,
            pid_ki: 0.02,
            pid_ci: 1.0,
            pid_decay: 0.95,
            lambda_min: 0.05,
            lambda_max: 0.99,
        }
    }
}

impl ConformalRiskConfig {
    fn sanitized(self) -> Self {
        let target_alpha = if self.target_alpha.is_finite() {
            self.target_alpha.clamp(0.005, 0.50)
        } else {
            DEFAULT_CRC_ALPHA
        };
        let window_capacity = self.window_capacity.clamp(16, 4_096);
        let pid_eta = if self.pid_eta.is_finite() {
            self.pid_eta.clamp(0.0, 1.0)
        } else {
            0.05
        };
        let pid_ki = if self.pid_ki.is_finite() {
            self.pid_ki.clamp(0.0, 1.0)
        } else {
            0.02
        };
        let pid_ci = if self.pid_ci.is_finite() && self.pid_ci > 1e-6 {
            self.pid_ci.clamp(0.05, 100.0)
        } else {
            1.0
        };
        let pid_decay = if self.pid_decay.is_finite() {
            self.pid_decay.clamp(0.1, 1.0)
        } else {
            0.95
        };
        let lo = if self.lambda_min.is_finite() {
            self.lambda_min.clamp(0.0, 0.95)
        } else {
            0.05
        };
        let hi = if self.lambda_max.is_finite() {
            self.lambda_max.clamp(lo + 0.01, 1.0)
        } else {
            0.99_f64.max(lo + 0.01).min(1.0)
        };
        Self {
            target_alpha,
            window_capacity,
            pid_eta,
            pid_ki,
            pid_ci,
            pid_decay,
            lambda_min: lo,
            lambda_max: hi,
        }
    }
}

/// Pure-safe-Rust **Split Conformal Risk Control** (`arXiv:2208.02814`) +
/// **Online Conformal PID Controller** (`arXiv:2307.16895`) for finite-sample false-alert
/// risk control over calibrated anomaly/finding scores in `[0, 1]`.
///
/// - **Split CRC** finds the smallest threshold `lambda_hat in [lambda_min, lambda_max]` such that
///   `(n / (n + 1)) * R_hat_n(lambda) + 1 / (n + 1) <= alpha`, where `L_i(lambda) = 1[s_i >= lambda && y_i == 0]`
///   is the bounded (`B = 1`) monotone false-alert loss, guaranteeing `E[L_{n+1}(lambda_hat)] <= alpha`.
/// - **Online Conformal PID** updates
///   `I_{t+1} = rho * I_t + (l_t - alpha)` and
///   `lambda_{t+1} = clamp(lambda_t + eta * (l_t - alpha) + k_I * tanh(I_{t+1} / C_I), lambda_min, lambda_max)`
///   to maintain long-run false-alert rate near `alpha` under non-stationary WAF/target drift.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConformalRiskController {
    cfg: ConformalRiskConfig,
    window: VecDeque<(f64, bool)>,
    /// Current Online Conformal PID threshold `lambda_t`.
    pid_lambda: f64,
    /// Cached finite-sample Split CRC threshold `lambda_hat`.
    split_lambda: f64,
    /// Exponentially decayed integral error `I_t`.
    integrator: f64,
    /// Rolling window of realized online false-alert losses `l_t in {0.0, 1.0}`.
    recent_losses: VecDeque<f64>,
    total_observed: u64,
}

impl Default for ConformalRiskController {
    fn default() -> Self {
        Self::new(ConformalRiskConfig::default())
    }
}

impl ConformalRiskController {
    /// Creates a new [`ConformalRiskController`] with sanitized [`ConformalRiskConfig`].
    #[must_use]
    pub fn new(cfg: ConformalRiskConfig) -> Self {
        let cfg = cfg.sanitized();
        let initial_lambda = (1.0 - cfg.target_alpha).clamp(cfg.lambda_min, cfg.lambda_max);
        Self {
            window: VecDeque::with_capacity(cfg.window_capacity),
            pid_lambda: initial_lambda,
            split_lambda: cfg.lambda_max,
            integrator: 0.0,
            recent_losses: VecDeque::with_capacity(cfg.window_capacity),
            total_observed: 0,
            cfg,
        }
    }

    /// Target expected false-alert risk ceiling `alpha`.
    #[must_use]
    pub const fn target_alpha(&self) -> f64 {
        self.cfg.target_alpha
    }

    /// Number of observations currently stored in the sliding CRC window.
    #[must_use]
    pub fn window_len(&self) -> usize {
        self.window.len()
    }

    /// Total labeled outcomes observed across lifetime.
    #[must_use]
    pub const fn total_observed(&self) -> u64 {
        self.total_observed
    }

    /// Exact finite-sample Split CRC threshold `lambda_hat` (`arXiv:2208.02814`).
    #[must_use]
    pub const fn split_crc_threshold(&self) -> f64 {
        self.split_lambda
    }

    /// Online Conformal PID adaptive threshold `lambda_t` (`arXiv:2307.16895`).
    #[must_use]
    pub const fn online_pid_threshold(&self) -> f64 {
        self.pid_lambda
    }

    /// Active conservative decision threshold (`max(split_lambda, pid_lambda)` once Split CRC
    /// has sufficient sample support `(n + 1) * alpha >= 1`, otherwise `pid_lambda` clamped in
    /// `[lambda_min, lambda_max]`).
    #[must_use]
    pub fn active_threshold(&self) -> f64 {
        let n = self.window.len();
        let split_feasible = ((n + 1) as f64) * self.cfg.target_alpha >= 1.0;
        let raw = if split_feasible {
            self.split_lambda.max(self.pid_lambda)
        } else {
            self.pid_lambda
        };
        raw.clamp(self.cfg.lambda_min, self.cfg.lambda_max)
    }

    /// Returns `true` iff `score >= active_threshold()`, controlling expected false-alert risk.
    #[must_use]
    pub fn should_alert(&self, score: f64) -> bool {
        let s = sanitize_f64(score).clamp(0.0, 1.0);
        s >= self.active_threshold()
    }

    /// Empirical false-alert risk over the sliding window evaluated at `split_crc_threshold`,
    /// or online realized loss rate if Split CRC is still in cold start.
    #[must_use]
    pub fn empirical_risk(&self) -> f64 {
        if self.recent_losses.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.recent_losses.iter().sum();
        (sum / self.recent_losses.len() as f64).clamp(0.0, 1.0)
    }

    /// Evaluates empirical false-alert risk `R_hat_n(lambda) = (1/n) sum 1[s_i >= lambda && !y_i]`
    /// on the current sliding calibration window.
    #[must_use]
    pub fn window_risk_at(&self, lambda: f64) -> f64 {
        if self.window.is_empty() {
            return 0.0;
        }
        let lam = sanitize_f64(lambda).clamp(0.0, 1.0);
        let fp = self.window.iter().filter(|&&(s, y)| !y && s >= lam).count();
        (fp as f64) / (self.window.len() as f64)
    }

    /// Records a labeled `(score, outcome_positive)` observation, updating BOTH the Online
    /// Conformal PID controller and the exact finite-sample Split CRC threshold.
    ///
    /// Returns the realized binary false-alert loss `l_t in {0.0, 1.0}` incurred at the
    /// pre-update threshold.
    pub fn observe(&mut self, score: f64, outcome_positive: bool) -> f64 {
        let s = sanitize_f64(score).clamp(0.0, 1.0);

        // 1. Evaluate realized false-alert loss at current PID threshold (before updating).
        let loss_t = if !outcome_positive && s >= self.pid_lambda {
            1.0
        } else {
            0.0
        };

        // 2. Online Conformal PID update (`arXiv:2307.16895`):
        //    I_{t+1} = rho * I_t + (l_t - alpha)
        //    lambda_{t+1} = clamp(lambda_t + eta*(l_t - alpha) + k_I*tanh(I_{t+1}/C_I), lo, hi)
        let err = loss_t - self.cfg.target_alpha;
        self.integrator = (self.cfg.pid_decay * self.integrator + err).clamp(-100.0, 100.0);
        let pid_delta =
            self.cfg.pid_eta * err + self.cfg.pid_ki * (self.integrator / self.cfg.pid_ci).tanh();
        self.pid_lambda =
            (self.pid_lambda + pid_delta).clamp(self.cfg.lambda_min, self.cfg.lambda_max);

        if self.recent_losses.len() >= self.cfg.window_capacity {
            self.recent_losses.pop_front();
        }
        self.recent_losses.push_back(loss_t);

        // 3. Push into sliding calibration window and recompute exact finite-sample Split CRC.
        if self.window.len() >= self.cfg.window_capacity {
            self.window.pop_front();
        }
        self.window.push_back((s, outcome_positive));
        self.total_observed = self.total_observed.saturating_add(1);
        self.split_lambda = self.recompute_split_crc();

        loss_t
    }

    /// Computes exact Split CRC (`arXiv:2208.02814`):
    /// `lambda_hat = inf { lambda in [lambda_min, lambda_max] : (fp(lambda) + 1) / (n + 1) <= alpha }`.
    fn recompute_split_crc(&self) -> f64 {
        let n = self.window.len();
        if n == 0 {
            return self.cfg.lambda_max;
        }
        let max_fp_allowed_f = self.cfg.target_alpha * ((n + 1) as f64) - 1.0;
        if max_fp_allowed_f < 0.0 {
            // Finite-sample bound B/(n+1) > alpha -> fail closed at lambda_max!
            return self.cfg.lambda_max;
        }
        let max_fp_allowed = (max_fp_allowed_f + 1e-12).floor() as usize;

        // Collect all negative-label scores; fp(lambda) = count(neg_score >= lambda).
        let mut neg_scores: Vec<f64> = self
            .window
            .iter()
            .filter_map(|&(s, y)| if !y { Some(s) } else { None })
            .collect();
        if neg_scores.len() <= max_fp_allowed {
            return self.cfg.lambda_min;
        }
        // Sort descending so neg_scores[max_fp_allowed] is the largest negative score that
        // MUST be excluded (lambda > neg_scores[max_fp_allowed]) to keep fp(lambda) <= max_fp_allowed.
        neg_scores.sort_by(|a, b| b.total_cmp(a));
        let boundary = neg_scores[max_fp_allowed];
        let eps = 1e-9_f64;
        (boundary + eps).clamp(self.cfg.lambda_min, self.cfg.lambda_max)
    }
}

/// Fail-safe self-demotion guard preventing poorly calibrated AI from hurting Tier-0 EV.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoDemotionGuard {
    /// Minimum labeled outcomes before demotion can trigger (default `64`).
    pub min_samples: u64,
    /// Minimum acceptable Brier Skill Score (default `-0.05`).
    pub min_bss: f64,
    /// Maximum acceptable 10-bin ECE (default `0.15`).
    pub max_ece: f64,
    /// Clamped AI blend weight while demoted (default `0.25`).
    pub demoted_weight: f64,
    /// Active demotion state.
    pub demoted: bool,
}

impl Default for AutoDemotionGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoDemotionGuard {
    /// Creates an [`AutoDemotionGuard`] with `#20` I7 thresholds (`n >= 64`, `BSS < -0.05`, `ECE > 0.15`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            min_samples: 64,
            min_bss: -0.05,
            max_ece: 0.15,
            demoted_weight: 0.25,
            demoted: false,
        }
    }

    /// Evaluates current calibration telemetry and updates demotion state with recovery hysteresis.
    ///
    /// Fails closed (triggers demotion) on non-finite `bss` or `ece` once `sample_count >= min_samples`.
    pub fn evaluate(&mut self, sample_count: u64, bss: f64, ece: f64) -> bool {
        if sample_count < self.min_samples {
            self.demoted = false;
            return false;
        }
        if !bss.is_finite() || !ece.is_finite() {
            self.demoted = true;
            return true;
        }
        if bss < self.min_bss || ece > self.max_ece {
            self.demoted = true;
        } else if self.demoted && bss >= 0.0 && ece <= 0.10 {
            // Hysteresis prevents flapping right on the boundary.
            self.demoted = false;
        }
        self.demoted
    }

    /// Returns `0.25` while demoted, otherwise `1.0`.
    #[must_use]
    pub const fn effective_ai_weight(&self) -> f64 {
        if self.demoted {
            self.demoted_weight
        } else {
            1.0
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct CalibrationSample {
    pred_prob: f64,
    outcome: bool,
    tier_used: u8,
}

/// Continuous online calibration, Conformal Risk Control, shadow uplift, and TTFVB scorecard (`#20` I7).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationScorecard {
    window_capacity: usize,
    samples: VecDeque<CalibrationSample>,
    total_samples: u64,
    ttfvb_secs: VecDeque<f64>,
    fp_total: u64,
    fp_rejected: u64,
    exploit_reward_sum: f64,
    exploit_count: u64,
    explore_reward_sum: f64,
    explore_count: u64,
    pod_hours_saved: f64,
    guard: AutoDemotionGuard,
    #[serde(default)]
    conformal: ConformalRiskController,
}

impl Default for CalibrationScorecard {
    fn default() -> Self {
        Self::new(DEFAULT_SCORECARD_WINDOW)
    }
}

impl CalibrationScorecard {
    /// Creates a fresh [`CalibrationScorecard`] with sliding window `window_capacity` (`>= 64` so
    /// [`AutoDemotionGuard`] is always reachable).
    #[must_use]
    pub fn new(window_capacity: usize) -> Self {
        let cap = window_capacity.max(64);
        Self {
            window_capacity: cap,
            samples: VecDeque::with_capacity(cap),
            total_samples: 0,
            ttfvb_secs: VecDeque::with_capacity(128),
            fp_total: 0,
            fp_rejected: 0,
            exploit_reward_sum: 0.0,
            exploit_count: 0,
            explore_reward_sum: 0.0,
            explore_count: 0,
            pod_hours_saved: 0.0,
            guard: AutoDemotionGuard::new(),
            conformal: ConformalRiskController::default(),
        }
    }

    /// Borrows the internal [`ConformalRiskController`].
    #[must_use]
    pub const fn conformal(&self) -> &ConformalRiskController {
        &self.conformal
    }

    /// Mutably borrows the internal [`ConformalRiskController`].
    pub fn conformal_mut(&mut self) -> &mut ConformalRiskController {
        &mut self.conformal
    }

    /// Records a calibrated prediction `(pred_prob, outcome, tier_used)`, updates
    /// [`ConformalRiskController`], and re-evaluates [`AutoDemotionGuard`].
    pub fn record_prediction(&mut self, pred_prob: f64, outcome: bool, tier_used: u8) {
        let p = sanitize_f64(pred_prob).clamp(0.0, 1.0);
        if self.samples.len() >= self.window_capacity {
            self.samples.pop_front();
        }
        self.samples.push_back(CalibrationSample {
            pred_prob: p,
            outcome,
            tier_used,
        });
        self.total_samples = self.total_samples.saturating_add(1);
        let _ = self.conformal.observe(p, outcome);
        let (_, bss, ece) = self.compute_brier_and_ece();
        self.guard.evaluate(self.samples.len() as u64, bss, ece);
    }

    /// Records a Time-to-First-Corroborated-Bug duration on a causal delta fast-track mission.
    pub fn record_ttfvb(&mut self, secs: f64) {
        if secs.is_finite() && secs >= 0.0 {
            if self.ttfvb_secs.len() >= 128 {
                self.ttfvb_secs.pop_front();
            }
            self.ttfvb_secs.push_back(secs);
        }
    }

    /// Records a false-positive rejection event (`rejected = true` if caught before human review).
    pub fn record_fp_disposition(&mut self, rejected: bool) {
        self.fp_total = self.fp_total.saturating_add(1);
        if rejected {
            self.fp_rejected = self.fp_rejected.saturating_add(1);
        }
    }

    /// Records a shadow counterfactual reward (`is_exploitation = true` for AI-ranked 70% slice,
    /// `false` for the 10% baseline exploration floor).
    pub fn record_shadow_reward(&mut self, is_exploitation: bool, usd_per_pod_sec: f64) {
        if !usd_per_pod_sec.is_finite() || usd_per_pod_sec < 0.0 {
            return;
        }
        if is_exploitation {
            self.exploit_reward_sum += usd_per_pod_sec;
            self.exploit_count = self.exploit_count.saturating_add(1);
        } else {
            self.explore_reward_sum += usd_per_pod_sec;
            self.explore_count = self.explore_count.saturating_add(1);
        }
    }

    /// Adds pod-seconds saved by STADS optimal stopping into cumulative pod-hours saved.
    pub fn add_pod_secs_saved(&mut self, saved_pod_secs: f64) {
        if saved_pod_secs.is_finite() && saved_pod_secs > 0.0 {
            self.pod_hours_saved += saved_pod_secs / 3600.0;
        }
    }

    /// Borrows the internal [`AutoDemotionGuard`].
    #[must_use]
    pub const fn guard(&self) -> &AutoDemotionGuard {
        &self.guard
    }

    /// Effective AI blend weight (`1.0` healthy, `0.25` when auto-demoted).
    #[must_use]
    pub const fn effective_ai_weight(&self) -> f64 {
        self.guard.effective_ai_weight()
    }

    /// Computes `(brier_score, brier_skill_score, ece_10bin_equal_mass)` over the sliding window.
    ///
    /// When the window has zero outcome variance (`bs_clim == 0`, e.g. all-negative quiet stretch),
    /// `brier_skill_score` is reported as `0.0` (undefined climatology reference) so ECE and Brier
    /// govern calibration without spurious all-negative BSS demotions.
    #[must_use]
    pub fn compute_brier_and_ece(&self) -> (f64, f64, f64) {
        let n = self.samples.len();
        if n == 0 {
            return (0.0, 0.0, 0.0);
        }
        let nf = n as f64;
        let mut brier_sum = 0.0_f64;
        let mut y_sum = 0.0_f64;
        for s in &self.samples {
            let y = if s.outcome { 1.0 } else { 0.0 };
            let diff = s.pred_prob - y;
            brier_sum += diff * diff;
            y_sum += y;
        }
        let brier = brier_sum / nf;
        let y_bar = y_sum / nf;
        let bs_clim = y_bar * (1.0 - y_bar);
        let bss = if bs_clim > 1e-9 {
            1.0 - brier / bs_clim
        } else {
            0.0
        };

        // 10-bin equal-mass adaptive ECE.
        let mut sorted: Vec<(f64, f64)> = self
            .samples
            .iter()
            .map(|s| (s.pred_prob, if s.outcome { 1.0 } else { 0.0 }))
            .collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

        let num_bins = 10_usize.min(n);
        let mut ece = 0.0_f64;
        for bin in 0..num_bins {
            let start = (bin * n) / num_bins;
            let end = ((bin + 1) * n) / num_bins;
            if start >= end {
                continue;
            }
            let slice = &sorted[start..end];
            let m = slice.len() as f64;
            let avg_conf = slice.iter().map(|&(p, _)| p).sum::<f64>() / m;
            let avg_acc = slice.iter().map(|&(_, y)| y).sum::<f64>() / m;
            ece += (m / nf) * (avg_conf - avg_acc).abs();
        }

        (brier, bss, ece.clamp(0.0, 1.0))
    }

    /// Exports the live [`CalibrationMetrics`] snapshot for `lodestone scorecard`, UI, and MCP.
    #[must_use]
    pub fn to_metrics(&self) -> CalibrationMetrics {
        let (brier_score, brier_skill_score, ece) = self.compute_brier_and_ece();
        let median_ttfvb_secs = if self.ttfvb_secs.is_empty() {
            None
        } else {
            let mut vals: Vec<f64> = self.ttfvb_secs.iter().copied().collect();
            vals.sort_by(f64::total_cmp);
            let mid = vals.len() / 2;
            let med = if vals.len() % 2 == 1 {
                vals[mid]
            } else {
                0.5 * (vals[mid - 1] + vals[mid])
            };
            Some(med)
        };
        let fp_rejection_rate = if self.fp_total == 0 {
            0.0
        } else {
            self.fp_rejected as f64 / self.fp_total as f64
        };
        let shadow_uplift_ratio = if self.exploit_count > 0 && self.explore_count > 0 {
            let mean_exploit = self.exploit_reward_sum / self.exploit_count as f64;
            let mean_explore = self.explore_reward_sum / self.explore_count as f64;
            if mean_explore > 1e-12 {
                mean_exploit / mean_explore
            } else {
                1.0
            }
        } else {
            1.0
        };

        let (crc_threshold, crc_target_alpha, crc_empirical_risk) =
            if self.conformal.total_observed() > 0 {
                (
                    Some(self.conformal.active_threshold()),
                    Some(self.conformal.target_alpha()),
                    Some(self.conformal.empirical_risk()),
                )
            } else {
                (None, Some(self.conformal.target_alpha()), None)
            };

        CalibrationMetrics {
            sample_count: self.total_samples,
            brier_score,
            brier_skill_score,
            ece,
            median_ttfvb_secs,
            fp_rejection_rate,
            shadow_uplift_ratio,
            pod_hours_saved: self.pod_hours_saved,
            auto_demoted: self.guard.demoted,
            crc_threshold,
            crc_target_alpha,
            crc_empirical_risk,
        }
    }
}

#[inline]
fn sanitize_f64(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

#[inline]
fn sanitize_score_f64(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else if x.is_nan() {
        0.0
    } else if x.is_sign_positive() {
        1e6
    } else {
        -1e6
    }
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    proptest! {
        #[test]
        fn pava_is_monotone_and_venn_abers_bounds_are_ordered(
            pairs in prop::collection::vec((-5.0_f64..5.0_f64, any::<bool>()), 5..40),
            query in -6.0_f64..6.0_f64
        ) {
            let scores: Vec<f64> = pairs.iter().map(|&(s, _)| s).collect();
            let labels: Vec<f64> = pairs.iter().map(|&(_, y)| if y { 1.0 } else { 0.0 }).collect();
            let fitted = pava_isotonic(&scores, &labels);
            prop_assert_eq!(fitted.len(), scores.len());

            let mut idx: Vec<usize> = (0..scores.len()).collect();
            idx.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
            for w in idx.windows(2) {
                prop_assert!(fitted[w[0]] <= fitted[w[1]] + 1e-12);
            }

            let mut va = VennAbersCalibrator::new(256);
            for &(s, y) in &pairs {
                va.observe(s, y);
            }
            let iv = va.predict(query);
            prop_assert!(iv.p0 >= 0.0 && iv.p0 <= iv.p_cal + 1e-12);
            prop_assert!(iv.p_cal <= iv.p1 + 1e-12 && iv.p1 <= 1.0);
            prop_assert!(iv.uncertainty_width >= 0.0 && iv.uncertainty_width <= 1.0 + 1e-12);
        }
    }

    #[test]
    fn pava_and_venn_abers_handle_all_corner_cases_including_infinities() {
        assert!(pava_isotonic(&[], &[]).is_empty());
        assert_eq!(pava_isotonic(&[1.0], &[0.0]), vec![0.0]);
        assert_eq!(pava_isotonic(&[1.0], &[1.0]), vec![1.0]);
        assert_eq!(
            pava_isotonic(&[3.0, 1.0, 2.0], &[0.0, 0.0, 0.0]),
            vec![0.0, 0.0, 0.0]
        );
        assert_eq!(
            pava_isotonic(&[3.0, 1.0, 2.0], &[1.0, 1.0, 1.0]),
            vec![1.0, 1.0, 1.0]
        );
        let ties = pava_isotonic(&[-0.0, 0.0, 0.0], &[1.0, 0.0, 0.0]);
        assert!((ties[0] - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(ties[0], ties[1]);
        assert_eq!(ties[1], ties[2]);

        // +Inf must stay >= finite positive score, -Inf <= finite negative score!
        let inf_fit = pava_isotonic(
            &[f64::NEG_INFINITY, 0.0, 2.0, f64::INFINITY],
            &[0.0, 0.0, 1.0, 1.0],
        );
        assert!(inf_fit[0] <= inf_fit[1] && inf_fit[1] <= inf_fit[2] && inf_fit[2] <= inf_fit[3]);

        // Escalation predicate triggers on high entropy or wide Venn-Abers interval.
        let mut va = VennAbersCalibrator::new(64);
        let cold = va.predict(0.0);
        assert!(VennAbersCalibrator::should_escalate(&cold, 0.1));
        for i in 0..32 {
            va.observe(i as f64 * 0.1 - 1.6, i >= 16);
        }
        let sharp = va.predict(3.0);
        assert!(!VennAbersCalibrator::should_escalate(&sharp, 0.1));
        assert!(VennAbersCalibrator::should_escalate(&sharp, 0.40));
    }

    #[test]
    fn conformal_risk_controller_guarantees_finite_sample_fdr_and_tracks_drift() {
        let mut crc = ConformalRiskController::new(ConformalRiskConfig {
            target_alpha: 0.05,
            window_capacity: 256,
            ..ConformalRiskConfig::default()
        });
        assert_eq!(crc.window_len(), 0);
        assert!((crc.split_crc_threshold() - 0.99).abs() < 1e-9);

        // Regime 1: well-separated negatives in [0.05, 0.55] and positives in [0.75, 0.98].
        for i in 0..200_u32 {
            let is_pos = i % 4 == 0;
            let score = if is_pos {
                0.75 + ((i % 20) as f64) * 0.01
            } else {
                0.05 + ((i % 50) as f64) * 0.01
            };
            let _ = crc.observe(score, is_pos);
        }
        let lam_split = crc.split_crc_threshold();
        let emp_split_risk = crc.window_risk_at(lam_split);
        let finite_sample_rhs = (200.0 / 201.0) * emp_split_risk + (1.0 / 201.0);
        assert!(
            finite_sample_rhs <= 0.05 + 1e-9,
            "Split CRC finite-sample bound violated: {finite_sample_rhs}"
        );
        assert!(
            lam_split < 0.75,
            "threshold should admit positives: {lam_split}"
        );
        assert!(crc.should_alert(0.95));
        assert!(!crc.should_alert(0.10));

        // Regime 2: sudden WAF shift produces false-positive burst at high scores (0.85).
        // Online Conformal PID must raise threshold promptly to restore false-alert rate!
        let pid_before = crc.online_pid_threshold();
        for _ in 0..40 {
            let _ = crc.observe(0.88, false);
        }
        assert!(
            crc.online_pid_threshold() > pid_before,
            "Conformal PID must tighten threshold under FP drift: before={pid_before}, after={}",
            crc.online_pid_threshold()
        );
    }

    #[test]
    fn auto_demotion_guard_triggers_recovers_fails_closed_on_nan_and_populates_crc_metrics() {
        let mut sc = CalibrationScorecard::new(32); // clamped up to 64 so guard stays reachable!
        for i in 0..63 {
            sc.record_prediction(0.95, i % 5 == 0, 1);
        }
        assert!(!sc.guard().demoted);
        assert_eq!(sc.effective_ai_weight(), 1.0);

        // 64th sample triggers AutoDemotionGuard!
        sc.record_prediction(0.95, false, 1);
        let m = sc.to_metrics();
        assert!(m.auto_demoted);
        assert!(m.brier_skill_score < -0.05);
        assert!(m.ece > 0.15);
        assert!(m.crc_threshold.is_some());
        assert_eq!(m.crc_target_alpha, Some(DEFAULT_CRC_ALPHA));
        assert!(m.crc_empirical_risk.is_some());
        assert_eq!(sc.effective_ai_weight(), 0.25);

        // All-false quiet stretch with well-calibrated low probabilities (p=0.05) must NOT trigger demotion.
        let mut sc_quiet = CalibrationScorecard::new(128);
        for _ in 0..80 {
            sc_quiet.record_prediction(0.05, false, 1);
        }
        let mq = sc_quiet.to_metrics();
        assert!(!mq.auto_demoted);
        assert_eq!(mq.brier_skill_score, 0.0);

        // Guard hysteresis recovery & NaN fail-closed behavior.
        let mut guard = AutoDemotionGuard::new();
        assert!(guard.evaluate(64, -0.06, 0.05));
        assert!(guard.evaluate(64, -0.01, 0.05)); // still demoted inside hysteresis band
        assert!(guard.evaluate(64, 0.02, 0.12)); // ece > 0.10 keeps demoted
        assert!(!guard.evaluate(64, 0.02, 0.08)); // recovers cleanly
        assert!(guard.evaluate(64, f64::NAN, 0.05)); // fails closed on NaN!

        // Shadow uplift & TTFVB & pod-hours saved telemetry check.
        sc.record_ttfvb(12.0);
        sc.record_ttfvb(18.0);
        sc.record_fp_disposition(true);
        sc.record_fp_disposition(false);
        sc.record_shadow_reward(true, 4.0);
        sc.record_shadow_reward(false, 2.0);
        sc.add_pod_secs_saved(1800.0);
        let m2 = sc.to_metrics();
        assert_eq!(m2.median_ttfvb_secs, Some(15.0));
        assert!((m2.fp_rejection_rate - 0.5).abs() < 1e-9);
        assert!((m2.shadow_uplift_ratio - 2.0).abs() < 1e-9);
        assert!((m2.pod_hours_saved - 0.5).abs() < 1e-9);
    }
}
