//! Pure-safe-Rust **LeJEPA + SIGReg** latent world model (`#8 §3`, `#14 §7`).
//!
//! - **State Encoder `E_phi: R^160 -> R^64`**: `Linear(160->128) + LN + SiLU -> ResBlock(128->128->128) -> Linear(128->64)`.
//! - **Action-Conditioned Predictor `P_theta: R^64 x R^32 -> R^64`**: `Linear(96->128) + LN + SiLU -> Linear(128->64)`.
//! - **Day-1 Auxiliary Masked Predictor `P_mask: R^64 -> R^64`**: 25% feature masking for single-snapshot learning before rescans.
//! - **4 Calibrated Native Laya Decision Heads `H_psi(R^129)`**: `Bool` anomaly, `Bool` FP/WAF noise, `Choice(8)` next stage, `Score(0..4)` ordinal severity.
//! - **SIGReg (Balestriero & LeCun)**: Sketched Isotropic Gaussian Regularization via `M = 32` random 1D unit slices and `K = 17`-node Epps-Pulley characteristic-function quadrature accelerated via exact trigonometric angle-addition recurrence.
//! - **Pure-Safe-Rust Performance (`#![forbid(unsafe_code)]`)**: Transposed `[in_dim, out_dim]` weight layout with 4-batch register-blocked GEMM, pre-allocated `TrainScratch`, zero-allocation stack forward path, Fenwick-tree `O(B log N)` priority replay sampler, active-layer two-phase atomic AdamW, and IEEE CRC32 binary checkpoints.

use lodestone_core::{ActionVector32, AiError, FeatureVector160};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_core::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::features::sanitize_f32;

/// Canonical latent embedding dimension (`d = 64`).
pub const LATENT_DIM: usize = 64;
/// Input state vector dimension.
pub const STATE_DIM: usize = 160;
/// Input action vector dimension.
pub const ACTION_DIM: usize = 32;
/// Number of Native Laya `Choice` stage options.
pub const NUM_STAGE_CHOICES: usize = 8;
/// Number of Native Laya ordinal `Score` severity buckets (`0..=4`).
pub const NUM_SEVERITY_SCORES: usize = 5;
/// Default replay ring capacity (`16,384` transitions ~11 MB RAM).
pub const DEFAULT_REPLAY_CAPACITY: usize = 16_384;

const CHECKPOINT_MAGIC: &[u8; 8] = b"LDSTJEPA";
const CHECKPOINT_VERSION: u32 = 1;
const MAX_STAGE_JSON_BYTES: usize = 64 * 1024;
const MAX_CHECKPOINT_WEIGHT_ABS: f32 = 1e6;
const MAX_P2_MARKER_ABS: f64 = 1e12;
const MAX_P2_MARKER_POS: i64 = i64::MAX / 2;
const MIN_STAGE_SAMPLES_FOR_ZSCORE: u64 = 32;
const MAD_FLOOR: f32 = 0.05;
const COLD_START_STEPS: f32 = 200.0;
const GLOBAL_GRAD_CLIP: f32 = 1.0;
const MAX_ADAMW_BIAS_STEP: u64 = 100_000;
const HIDDEN_DIM: usize = 128;
const HEAD_HIDDEN_DIM: usize = 64;
const HEAD_IN_DIM: usize = LATENT_DIM * 2 + 1;
const SIGREG_K_NODES: usize = 17;

mod serde_latent_array {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::LATENT_DIM;

    pub fn serialize<S: Serializer>(arr: &[f32; LATENT_DIM], s: S) -> Result<S::Ok, S::Error> {
        arr.as_slice().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[f32; LATENT_DIM], D::Error> {
        let v = Vec::<f32>::deserialize(d)?;
        v.try_into().map_err(|vec: Vec<f32>| {
            serde::de::Error::invalid_length(vec.len(), &"64-element latent array")
        })
    }
}

/// Precomputed Epps-Pulley quadrature nodes `q_k = k * (3.0 / 16.0)` for `k = 0..17`.
const SIGREG_Q_NODES: [f32; SIGREG_K_NODES] = [
    0.0, 0.1875, 0.375, 0.5625, 0.75, 0.9375, 1.125, 1.3125, 1.5, 1.6875, 1.875, 2.0625, 2.25,
    2.4375, 2.625, 2.8125, 3.0,
];

/// Precomputed standard-normal target characteristic function `phi_0(q_k) = exp(-0.5 * q_k^2)`.
const SIGREG_TARGET_CF: [f32; SIGREG_K_NODES] = [
    1.0,
    0.982_575_5,
    0.932_102_5,
    0.853_676_4,
    0.754_839_6,
    0.644_389_03,
    0.531_096_76,
    0.422_609_96,
    0.324_652_46,
    0.240_776_39,
    0.172_416_37,
    0.119_204_864,
    0.079_559_51,
    0.051_269_84,
    0.031_894_192,
    0.019_156_52,
    0.011_108_996,
];

/// Precomputed trapezoid weights `w_k = phi_0(q_k) * dq * trap_k` (`dq = 3/16 = 0.1875`).
const SIGREG_W_NODES: [f32; SIGREG_K_NODES] = [
    0.093_75,
    0.184_232_9,
    0.174_769_22,
    0.160_064_32,
    0.141_532_42,
    0.120_822_94,
    0.099_580_64,
    0.079_239_37,
    0.060_872_34,
    0.045_145_57,
    0.032_328_07,
    0.022_350_913,
    0.014_917_408,
    0.009_613_095,
    0.005_980_161,
    0.003_591_847_4,
    0.001_041_468_4,
];

/// Canonical 8-way `Choice` labels emitted by Native Laya Head 3.
pub const STAGE_CHOICE_LABELS: [&str; NUM_STAGE_CHOICES] = [
    "skip",
    "passive_only",
    "crawl_js",
    "api_inspect",
    "targeted_templates",
    "safe_auth_check",
    "escalate_tier2",
    "backoff",
];

/// Canonical 5-level ordinal severity labels emitted by Native Laya Head 4.
pub const SEVERITY_SCORE_LABELS: [&str; NUM_SEVERITY_SCORES] =
    ["noise", "low", "med", "high", "crit"];

/// Optional supervised outcome labels attached to a replay transition for RLCD head updates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeadLabels {
    /// Ground-truth high-value anomaly indicator (`Head 1`).
    pub is_high_value_anomaly: Option<bool>,
    /// Ground-truth FP / WAF noise indicator (`Head 2`).
    pub is_likely_fp_or_waf_noise: Option<bool>,
    /// Ground-truth next-stage choice index `0..8` (`Head 3`).
    pub next_stage_choice: Option<usize>,
    /// Ground-truth ordinal severity level `0..5` (`Head 4`).
    pub severity_ordinal: Option<usize>,
}

/// Replay buffer entry storing either a `(x_t, a_t, x_{t+1})` transition or a Day-1 single snapshot.
#[derive(Debug, Clone)]
pub struct TransitionRecord {
    /// Pre-action state `x_t`.
    pub x_t: FeatureVector160,
    /// Action taken `a_t`.
    pub a_t: ActionVector32,
    /// Optional post-action state `x_{t+1}` (`None` activates 25%-masked Day-1 SSL).
    pub x_next: Option<FeatureVector160>,
    /// Stage index (`0..8`) for per-stage P^2 energy statistics.
    pub stage_idx: usize,
    /// Sampling priority weight (`>= 0.1`).
    pub priority: f32,
    /// Optional outcome labels for RLCD proper-scoring head updates.
    pub labels: Option<HeadLabels>,
}

/// Result of scoring a `(x_t, a_t, x_{t+1})` transition with [`LeJepaWorldModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JepaAssessment {
    /// Encoded pre-action latent `z_t`.
    #[serde(with = "serde_latent_array")]
    pub z_t: [f32; LATENT_DIM],
    /// Predicted post-action latent `z_hat_{t+1}`.
    #[serde(with = "serde_latent_array")]
    pub z_hat_next: [f32; LATENT_DIM],
    /// Actual post-action latent `z_{t+1}`.
    #[serde(with = "serde_latent_array")]
    pub z_next: [f32; LATENT_DIM],
    /// Euclidean latent prediction error `E_t = ||z_hat - z_next||_2`.
    pub prediction_energy: f32,
    /// Robust P^2 MAD z-score (`0.0` until `n_stage_samples >= 32`).
    pub energy_z_score: f32,
    /// Isotropic OOD squared-norm ratio `||z_next||_2^2 / 64`.
    pub ood_norm_ratio: f32,
    /// Cold-start ramped anomaly probability in `[0.0, 1.0]`.
    pub anomaly_prob: f32,
    /// Active cold-start blend weight `w_jepa = min(1.0, steps / 200.0)`.
    pub cold_start_weight: f32,
    /// Native Laya head predictions on `[z_t; z_next - z_t; E_t]`.
    pub head_outputs: LayaHeadOutputs,
}

/// Calibrated probabilities returned by all 4 Native Laya heads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayaHeadOutputs {
    /// `Head 1`: probability of high-value anomaly.
    pub p_high_value_anomaly: f32,
    /// `Head 2`: probability of FP / WAF noise.
    pub p_likely_fp_or_waf_noise: f32,
    /// `Head 3`: probability distribution over the 8 next-stage actions.
    pub next_stage_probs: [f32; NUM_STAGE_CHOICES],
    /// `Head 4`: probability distribution over the 5 ordinal severity levels.
    pub severity_probs: [f32; NUM_SEVERITY_SCORES],
    /// Expected ordinal severity in `[0.0, 4.0]`.
    pub expected_severity: f32,
    /// Raw pre-temperature logits for Venn-Abers binary calibration `[anomaly, fp]`.
    pub raw_binary_logits: [f32; 2],
}

/// Metrics emitted by each online LeJEPA + SIGReg mini-batch optimization step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainMetrics {
    /// Completed optimization step counter.
    pub step: u64,
    /// Total weighted loss `(1 - lambda_sig) * L_pred + lambda_sig * L_sigreg + L_head`.
    pub total_loss: f32,
    /// Latent prediction MSE loss `L_pred`.
    pub pred_loss: f32,
    /// Epps-Pulley SIGReg loss `L_sigreg`.
    pub sigreg_loss: f32,
    /// RLCD proper-scoring head loss `L_head` (`0.0` if no labels in batch).
    pub head_loss: f32,
    /// Pre-clip global L2 gradient norm.
    pub grad_norm: f32,
    /// True if the step was skipped due to non-finite gradients/weights.
    pub skipped_non_finite: bool,
}

/// Core world-model trait matching `#8 §5`.
pub trait LatentWorldModel: Send + Sync {
    /// Encodes a normalized 160-d state into a 64-d latent vector.
    fn encode(&self, x: &FeatureVector160) -> [f32; LATENT_DIM];

    /// Predicts `z_hat_{t+1}` from `(x_t, a_t)` and scores anomaly/OOD/Laya heads against `x_next`.
    fn predict_and_score(
        &mut self,
        x_t: &FeatureVector160,
        a_t: &ActionVector32,
        x_next: &FeatureVector160,
        stage_idx: usize,
    ) -> JepaAssessment;

    /// Pushes a new transition or Day-1 snapshot into the prioritized replay ring.
    fn push_transition(&mut self, tr: TransitionRecord);

    /// Runs a single bounded mini-batch LeJEPA + SIGReg + RLCD online step if enough samples exist.
    fn online_step(&mut self) -> Option<TrainMetrics>;

    /// Serializes weights and stats to an integrity-checked CRC32 binary checkpoint.
    fn save_bytes(&self) -> Vec<u8>;

    /// Restores weights and stats from a CRC32 binary checkpoint (fail-closed on tamper).
    fn load_bytes(&mut self, bytes: &[u8]) -> Result<(), AiError>;
}

// ============================================================================
// Fenwick Tree (Binary Indexed Tree) for O(log N) Priority Replay Sampling
// ============================================================================

#[derive(Debug, Clone)]
struct PriorityFenwick {
    cap: usize,
    tree: Vec<f64>,
    weights: Vec<f64>,
    total: f64,
}

impl PriorityFenwick {
    fn new(cap: usize) -> Self {
        let c = cap.max(1);
        Self {
            cap: c,
            tree: vec![0.0; c + 1],
            weights: vec![0.0; c],
            total: 0.0,
        }
    }

    fn set(&mut self, idx: usize, new_weight: f64) {
        if idx >= self.cap {
            return;
        }
        let w = if new_weight.is_finite() {
            new_weight.clamp(0.1, 1e6)
        } else {
            0.1
        };
        let delta = w - self.weights[idx];
        self.weights[idx] = w;
        self.total = (self.total + delta).max(0.0);
        let mut i = idx + 1;
        while i <= self.cap {
            self.tree[i] += delta;
            i += i & i.wrapping_neg();
        }
    }

    /// Finds the smallest index `idx < active_len` whose cumulative weight exceeds `target`.
    fn sample_index(&self, target: f64, active_len: usize) -> usize {
        if active_len <= 1 {
            return 0;
        }
        let mut bit = 1_usize;
        while (bit << 1) <= active_len {
            bit <<= 1;
        }
        let mut idx = 0_usize;
        let mut rem = target.max(0.0);
        while bit > 0 {
            let next = idx + bit;
            if next <= active_len && self.tree[next] < rem {
                rem -= self.tree[next];
                idx = next;
            }
            bit >>= 1;
        }
        idx.min(active_len - 1)
    }

    #[inline]
    fn total(&self) -> f64 {
        self.total
    }
}

// ============================================================================
// Pure-Safe-Rust Neural Primitives (Transposed W_t Layout + Register Blocking)
// ============================================================================

/// Fully-connected linear layer storing transposed weights `w_t: [in_dim, out_dim]` so inner
/// loops execute contiguous unit-stride AXPY over `out_dim` (`64` or `128`), enabling LLVM
/// SSE2/AVX2 auto-vectorization without horizontal reductions or `unsafe`.
#[derive(Debug, Clone)]
pub(crate) struct LinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Transposed weight matrix `[in_dim, out_dim]`: `w_t[k * out_dim + o]`.
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub dw: Vec<f32>,
    pub db: Vec<f32>,
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
}

impl LinearLayer {
    pub(crate) fn new(in_dim: usize, out_dim: usize, rng: &mut ChaCha8Rng) -> Self {
        let limit = (6.0_f32 / (in_dim + out_dim) as f32).sqrt();
        let n = in_dim * out_dim;
        let mut w = Vec::with_capacity(n);
        for _ in 0..n {
            w.push(rng.gen_range(-limit..limit));
        }
        Self {
            in_dim,
            out_dim,
            w,
            b: vec![0.0; out_dim],
            dw: vec![0.0; n],
            db: vec![0.0; out_dim],
            mw: vec![0.0; n],
            vw: vec![0.0; n],
            mb: vec![0.0; out_dim],
            vb: vec![0.0; out_dim],
        }
    }

    pub(crate) fn param_count(&self) -> usize {
        self.w.len() + self.b.len()
    }

    /// Zero-allocation single-sample forward: `out[o] = b[o] + sum_k x[k] * w_t[k, o]`.
    #[inline]
    pub(crate) fn forward_single_into(&self, x: &[f32], out: &mut [f32]) {
        let k_dim = self.in_dim;
        let n_dim = self.out_dim;
        let out_slice = &mut out[..n_dim];
        out_slice.copy_from_slice(&self.b);
        for (k, &xk) in x.iter().enumerate().take(k_dim) {
            let wrow = &self.w[k * n_dim..(k + 1) * n_dim];
            for (o_slot, &wk) in out_slice.iter_mut().zip(wrow.iter()) {
                *o_slot += xk * wk;
            }
        }
    }

    /// 4-batch register-blocked batched GEMM forward: `Y[b, o] = b[o] + sum_k X[b, k] * W_t[k, o]`.
    pub(crate) fn forward_batch_into(&self, x: &[f32], y: &mut [f32], batch: usize) {
        let k_dim = self.in_dim;
        let n_dim = self.out_dim;
        let mut bi = 0_usize;
        while bi + 4 <= batch {
            let (y01, y23) = y[bi * n_dim..(bi + 4) * n_dim].split_at_mut(2 * n_dim);
            let (y0, y1) = y01.split_at_mut(n_dim);
            let (y2, y3) = y23.split_at_mut(n_dim);
            y0.copy_from_slice(&self.b);
            y1.copy_from_slice(&self.b);
            y2.copy_from_slice(&self.b);
            y3.copy_from_slice(&self.b);
            let x0 = &x[bi * k_dim..(bi + 1) * k_dim];
            let x1 = &x[(bi + 1) * k_dim..(bi + 2) * k_dim];
            let x2 = &x[(bi + 2) * k_dim..(bi + 3) * k_dim];
            let x3 = &x[(bi + 3) * k_dim..(bi + 4) * k_dim];
            for k in 0..k_dim {
                let wrow = &self.w[k * n_dim..(k + 1) * n_dim];
                let a0 = x0[k];
                let a1 = x1[k];
                let a2 = x2[k];
                let a3 = x3[k];
                for o in 0..n_dim {
                    let wk = wrow[o];
                    y0[o] += a0 * wk;
                    y1[o] += a1 * wk;
                    y2[o] += a2 * wk;
                    y3[o] += a3 * wk;
                }
            }
            bi += 4;
        }
        while bi < batch {
            let xb = &x[bi * k_dim..(bi + 1) * k_dim];
            let yb = &mut y[bi * n_dim..(bi + 1) * n_dim];
            self.forward_single_into(xb, yb);
            bi += 1;
        }
    }

    /// Zero-allocation single-sample backward accumulating into `self.dw`/`self.db` and
    /// optionally writing `dx` (when `Some`).
    pub(crate) fn backward_single_into(&mut self, x: &[f32], dy: &[f32], dx: Option<&mut [f32]>) {
        let k_dim = self.in_dim;
        let n_dim = self.out_dim;
        let dy_slice = &dy[..n_dim];
        for (db_slot, &g) in self.db.iter_mut().zip(dy_slice.iter()) {
            *db_slot += g;
        }
        if let Some(dx_buf) = dx {
            for k in 0..k_dim {
                let xk = x[k];
                let base = k * n_dim;
                let dw_row = &mut self.dw[base..base + n_dim];
                let w_row = &self.w[base..base + n_dim];
                let mut acc = 0.0_f32;
                for o in 0..n_dim {
                    let g = dy_slice[o];
                    dw_row[o] += xk * g;
                    acc += g * w_row[o];
                }
                dx_buf[k] = acc;
            }
        } else {
            for (k, &xk) in x.iter().enumerate().take(k_dim) {
                let base = k * n_dim;
                let dw_row = &mut self.dw[base..base + n_dim];
                for (dw_slot, &g) in dw_row.iter_mut().zip(dy_slice.iter()) {
                    *dw_slot += xk * g;
                }
            }
        }
    }

    /// 4-batch register-blocked batched GEMM backward accumulating into `self.dw`/`self.db`
    /// and optionally writing `dx` (`None` skips wasted input gradient on `EncoderNet::fc1`).
    pub(crate) fn backward_batch_into(
        &mut self,
        x: &[f32],
        dy: &[f32],
        dx: Option<&mut [f32]>,
        batch: usize,
    ) {
        let k_dim = self.in_dim;
        let n_dim = self.out_dim;

        // 1. Accumulate db[o] += sum_b dy[b, o]
        for bi in 0..batch {
            let dyb = &dy[bi * n_dim..(bi + 1) * n_dim];
            for (db_slot, &g) in self.db.iter_mut().zip(dyb.iter()) {
                *db_slot += g;
            }
        }

        // 2. Accumulate dW_t[k, o] += sum_b X[b, k] * dy[b, o] (4-batch unrolled, unit-stride o)
        for k in 0..k_dim {
            let dw_row = &mut self.dw[k * n_dim..(k + 1) * n_dim];
            let mut bi = 0_usize;
            while bi + 4 <= batch {
                let x0 = x[bi * k_dim + k];
                let x1 = x[(bi + 1) * k_dim + k];
                let x2 = x[(bi + 2) * k_dim + k];
                let x3 = x[(bi + 3) * k_dim + k];
                let dy0 = &dy[bi * n_dim..(bi + 1) * n_dim];
                let dy1 = &dy[(bi + 1) * n_dim..(bi + 2) * n_dim];
                let dy2 = &dy[(bi + 2) * n_dim..(bi + 3) * n_dim];
                let dy3 = &dy[(bi + 3) * n_dim..(bi + 4) * n_dim];
                for o in 0..n_dim {
                    dw_row[o] += x0 * dy0[o] + x1 * dy1[o] + x2 * dy2[o] + x3 * dy3[o];
                }
                bi += 4;
            }
            while bi < batch {
                let xb = x[bi * k_dim + k];
                let dyb = &dy[bi * n_dim..(bi + 1) * n_dim];
                for (dw_slot, &g) in dw_row.iter_mut().zip(dyb.iter()) {
                    *dw_slot += xb * g;
                }
                bi += 1;
            }
        }

        // 3. Optional dX[b, k] = sum_o dy[b, o] * W_t[k, o] (4 batch rows share W_t[k, :],
        //    with 8-lane `[f32; 8]` accumulators for AVX2 FMA auto-vectorization).
        if let Some(dx_buf) = dx {
            let chunks8 = n_dim / 8;
            let rem_start = chunks8 * 8;
            let mut bi = 0_usize;
            while bi + 4 <= batch {
                let dy0 = &dy[bi * n_dim..(bi + 1) * n_dim];
                let dy1 = &dy[(bi + 1) * n_dim..(bi + 2) * n_dim];
                let dy2 = &dy[(bi + 2) * n_dim..(bi + 3) * n_dim];
                let dy3 = &dy[(bi + 3) * n_dim..(bi + 4) * n_dim];
                for k in 0..k_dim {
                    let wrow = &self.w[k * n_dim..(k + 1) * n_dim];
                    let mut a0 = [0.0_f32; 8];
                    let mut a1 = [0.0_f32; 8];
                    let mut a2 = [0.0_f32; 8];
                    let mut a3 = [0.0_f32; 8];
                    for c in 0..chunks8 {
                        let base = c * 8;
                        for lane in 0..8 {
                            let o = base + lane;
                            let wko = wrow[o];
                            a0[lane] += dy0[o] * wko;
                            a1[lane] += dy1[o] * wko;
                            a2[lane] += dy2[o] * wko;
                            a3[lane] += dy3[o] * wko;
                        }
                    }
                    let mut s0 =
                        (a0[0] + a0[1]) + (a0[2] + a0[3]) + (a0[4] + a0[5]) + (a0[6] + a0[7]);
                    let mut s1 =
                        (a1[0] + a1[1]) + (a1[2] + a1[3]) + (a1[4] + a1[5]) + (a1[6] + a1[7]);
                    let mut s2 =
                        (a2[0] + a2[1]) + (a2[2] + a2[3]) + (a2[4] + a2[5]) + (a2[6] + a2[7]);
                    let mut s3 =
                        (a3[0] + a3[1]) + (a3[2] + a3[3]) + (a3[4] + a3[5]) + (a3[6] + a3[7]);
                    for o in rem_start..n_dim {
                        let wko = wrow[o];
                        s0 += dy0[o] * wko;
                        s1 += dy1[o] * wko;
                        s2 += dy2[o] * wko;
                        s3 += dy3[o] * wko;
                    }
                    dx_buf[bi * k_dim + k] = s0;
                    dx_buf[(bi + 1) * k_dim + k] = s1;
                    dx_buf[(bi + 2) * k_dim + k] = s2;
                    dx_buf[(bi + 3) * k_dim + k] = s3;
                }
                bi += 4;
            }
            while bi < batch {
                let dyb = &dy[bi * n_dim..(bi + 1) * n_dim];
                for k in 0..k_dim {
                    let wrow = &self.w[k * n_dim..(k + 1) * n_dim];
                    let mut a = [0.0_f32; 8];
                    for c in 0..chunks8 {
                        let base = c * 8;
                        for (lane, acc) in a.iter_mut().enumerate() {
                            let o = base + lane;
                            *acc += dyb[o] * wrow[o];
                        }
                    }
                    let mut s = (a[0] + a[1]) + (a[2] + a[3]) + (a[4] + a[5]) + (a[6] + a[7]);
                    for o in rem_start..n_dim {
                        s += dyb[o] * wrow[o];
                    }
                    dx_buf[bi * k_dim + k] = s;
                }
                bi += 1;
            }
        }
    }

    pub(crate) fn zero_grad(&mut self) {
        self.dw.fill(0.0);
        self.db.fill(0.0);
    }

    pub(crate) fn reset_optimizer_state(&mut self) {
        self.mw.fill(0.0);
        self.vw.fill(0.0);
        self.mb.fill(0.0);
        self.vb.fill(0.0);
    }

    pub(crate) fn grad_norm_sq(&self) -> f64 {
        let sw: f64 = self.dw.iter().map(|&g| f64::from(g) * f64::from(g)).sum();
        let sb: f64 = self.db.iter().map(|&g| f64::from(g) * f64::from(g)).sum();
        sw + sb
    }

    pub(crate) fn all_grads_finite(&self) -> bool {
        self.dw.iter().all(|g| g.is_finite()) && self.db.iter().all(|g| g.is_finite())
    }

    pub(crate) fn validate_adamw_step(
        &self,
        scale: f32,
        lr: f32,
        weight_decay: f32,
        step: u64,
    ) -> bool {
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let eps = 1e-8_f32;
        let t = step.clamp(1, MAX_ADAMW_BIAS_STEP) as i32;
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);
        if !bc1.is_finite() || !bc2.is_finite() || bc1 <= 0.0 || bc2 <= 0.0 {
            return false;
        }
        let inv_bc1 = bc1.recip();
        let inv_bc2 = bc2.recip();
        let lr_step = lr * inv_bc1;
        let wd_keep = 1.0 - lr * weight_decay;
        if !lr_step.is_finite() || !wd_keep.is_finite() {
            return false;
        }
        let fast_coeff_safe = lr_step.abs() <= 1e4 && wd_keep.abs() <= 2.0;

        for i in 0..self.w.len() {
            let g = self.dw[i] * scale;
            let m = beta1 * self.mw[i] + (1.0 - beta1) * g;
            let v = beta2 * self.vw[i] + (1.0 - beta2) * g * g;
            let v_hat = v * inv_bc2;
            if !m.is_finite() || !v.is_finite() || !v_hat.is_finite() || v_hat < 0.0 {
                return false;
            }
            let w = self.w[i];
            if !(fast_coeff_safe && w.abs() < 1e25 && m.abs() < 1e25) {
                let next_w = w * wd_keep - lr_step * m / (v_hat.sqrt() + eps);
                if !next_w.is_finite() {
                    return false;
                }
            }
        }
        for i in 0..self.b.len() {
            let g = self.db[i] * scale;
            let m = beta1 * self.mb[i] + (1.0 - beta1) * g;
            let v = beta2 * self.vb[i] + (1.0 - beta2) * g * g;
            let v_hat = v * inv_bc2;
            if !m.is_finite() || !v.is_finite() || !v_hat.is_finite() || v_hat < 0.0 {
                return false;
            }
            let b = self.b[i];
            if !(fast_coeff_safe && b.abs() < 1e25 && m.abs() < 1e25) {
                let next_b = b - lr_step * m / (v_hat.sqrt() + eps);
                if !next_b.is_finite() {
                    return false;
                }
            }
        }
        true
    }

    pub(crate) fn commit_adamw_step(&mut self, scale: f32, lr: f32, weight_decay: f32, step: u64) {
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let eps = 1e-8_f32;
        let t = step.clamp(1, MAX_ADAMW_BIAS_STEP) as i32;
        let inv_bc1 = (1.0 - beta1.powi(t)).recip();
        let inv_bc2 = (1.0 - beta2.powi(t)).recip();
        let lr_step = lr * inv_bc1;
        let wd_keep = 1.0 - lr * weight_decay;

        for i in 0..self.w.len() {
            let g = self.dw[i] * scale;
            let m = beta1 * self.mw[i] + (1.0 - beta1) * g;
            let v = beta2 * self.vw[i] + (1.0 - beta2) * g * g;
            self.mw[i] = m;
            self.vw[i] = v;
            self.w[i] = self.w[i] * wd_keep - lr_step * m / ((v * inv_bc2).sqrt() + eps);
        }
        for i in 0..self.b.len() {
            let g = self.db[i] * scale;
            let m = beta1 * self.mb[i] + (1.0 - beta1) * g;
            let v = beta2 * self.vb[i] + (1.0 - beta2) * g * g;
            self.mb[i] = m;
            self.vb[i] = v;
            self.b[i] -= lr_step * m / ((v * inv_bc2).sqrt() + eps);
        }
    }

    pub(crate) fn write_weights(&self, out: &mut Vec<f32>) {
        out.extend_from_slice(&self.w);
        out.extend_from_slice(&self.b);
    }

    pub(crate) fn read_weights(
        &mut self,
        slice: &[f32],
        cursor: &mut usize,
    ) -> Result<(), AiError> {
        let wn = self.w.len();
        let bn = self.b.len();
        let end = cursor
            .checked_add(wn)
            .and_then(|v| v.checked_add(bn))
            .ok_or_else(|| AiError::CorruptCheckpoint("linear weight offset overflow".into()))?;
        if end > slice.len() {
            return Err(AiError::CorruptCheckpoint(
                "truncated linear weights in checkpoint".into(),
            ));
        }
        self.w.copy_from_slice(&slice[*cursor..*cursor + wn]);
        *cursor += wn;
        self.b.copy_from_slice(&slice[*cursor..*cursor + bn]);
        *cursor += bn;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub(crate) struct LayerNormLayer {
    pub dim: usize,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
    pub dgamma: Vec<f32>,
    pub dbeta: Vec<f32>,
    mg: Vec<f32>,
    vg: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
}

impl LayerNormLayer {
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            dim,
            gamma: vec![1.0; dim],
            beta: vec![0.0; dim],
            dgamma: vec![0.0; dim],
            dbeta: vec![0.0; dim],
            mg: vec![0.0; dim],
            vg: vec![0.0; dim],
            mb: vec![0.0; dim],
            vb: vec![0.0; dim],
        }
    }

    pub(crate) fn param_count(&self) -> usize {
        self.gamma.len() + self.beta.len()
    }

    /// Zero-allocation single-sample LayerNorm (+ optional fused SiLU) for inference.
    #[inline]
    pub(crate) fn forward_single_into(&self, x: &[f32], out: &mut [f32], apply_silu: bool) {
        let d = self.dim;
        let inv_n = (d as f32).recip();
        let xb = &x[..d];
        let mut s = 0.0_f32;
        for &v in xb {
            s += v;
        }
        let mean = s * inv_n;
        let mut vs = 0.0_f32;
        for &v in xb {
            let diff = v - mean;
            vs += diff * diff;
        }
        let istd = (vs * inv_n + 1e-5_f32).sqrt().recip();
        let ob = &mut out[..d];
        if apply_silu {
            for i in 0..d {
                let y = self.gamma[i] * ((xb[i] - mean) * istd) + self.beta[i];
                ob[i] = y * sigmoid_f32(y);
            }
        } else {
            for i in 0..d {
                ob[i] = self.gamma[i] * ((xb[i] - mean) * istd) + self.beta[i];
            }
        }
    }

    /// Zero-allocation batched LayerNorm (+ optional fused SiLU) caching `x_hat`, `inv_std`, `pre_silu`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_batch_cached(
        &self,
        x: &[f32],
        x_hat: &mut [f32],
        inv_std: &mut [f32],
        pre_silu: &mut [f32],
        out: &mut [f32],
        batch: usize,
        apply_silu: bool,
    ) {
        let d = self.dim;
        let inv_n = (d as f32).recip();
        for (bi, inv_std_slot) in inv_std.iter_mut().enumerate().take(batch) {
            let off = bi * d;
            let xb = &x[off..off + d];
            let mut s = 0.0_f32;
            for &v in xb {
                s += v;
            }
            let mean = s * inv_n;
            let mut vs = 0.0_f32;
            for &v in xb {
                let diff = v - mean;
                vs += diff * diff;
            }
            let istd = (vs * inv_n + 1e-5_f32).sqrt().recip();
            *inv_std_slot = istd;
            let xhb = &mut x_hat[off..off + d];
            let psb = &mut pre_silu[off..off + d];
            let ob = &mut out[off..off + d];
            if apply_silu {
                for i in 0..d {
                    let xh = (xb[i] - mean) * istd;
                    xhb[i] = xh;
                    let ps = self.gamma[i] * xh + self.beta[i];
                    psb[i] = ps;
                    ob[i] = ps * sigmoid_f32(ps);
                }
            } else {
                for i in 0..d {
                    let xh = (xb[i] - mean) * istd;
                    xhb[i] = xh;
                    let ps = self.gamma[i] * xh + self.beta[i];
                    psb[i] = ps;
                    ob[i] = ps;
                }
            }
        }
    }

    /// Zero-allocation batched LayerNorm forward without cache writes (for stop-grad targets).
    pub(crate) fn forward_batch_no_cache(
        &self,
        x: &[f32],
        out: &mut [f32],
        batch: usize,
        apply_silu: bool,
    ) {
        let d = self.dim;
        for bi in 0..batch {
            let off = bi * d;
            self.forward_single_into(&x[off..off + d], &mut out[off..off + d], apply_silu);
        }
    }

    /// Zero-allocation batched backward fused with optional SiLU derivative.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_batch_fused(
        &mut self,
        dout: &[f32],
        pre_silu: &[f32],
        x_hat: &[f32],
        inv_std: &[f32],
        dx: &mut [f32],
        batch: usize,
        has_silu: bool,
    ) {
        let d = self.dim;
        let inv_n = (d as f32).recip();
        let mut dxh_buf = [0.0_f32; HIDDEN_DIM];
        for (bi, &istd) in inv_std.iter().enumerate().take(batch) {
            let off = bi * d;
            let mut sum_dxh = 0.0_f32;
            let mut sum_dxh_xh = 0.0_f32;
            for i in 0..d {
                let g_raw = dout[off + i];
                let g = if has_silu {
                    let v = pre_silu[off + i];
                    let sig = sigmoid_f32(v);
                    g_raw * sig * (1.0 + v * (1.0 - sig))
                } else {
                    g_raw
                };
                let xh = x_hat[off + i];
                self.dgamma[i] += g * xh;
                self.dbeta[i] += g;
                let dxh = g * self.gamma[i];
                dxh_buf[i] = dxh;
                sum_dxh += dxh;
                sum_dxh_xh += dxh * xh;
            }
            let c1 = sum_dxh * inv_n;
            let c2 = sum_dxh_xh * inv_n;
            for i in 0..d {
                dx[off + i] = (dxh_buf[i] - c1 - x_hat[off + i] * c2) * istd;
            }
        }
    }

    pub(crate) fn zero_grad(&mut self) {
        self.dgamma.fill(0.0);
        self.dbeta.fill(0.0);
    }

    pub(crate) fn reset_optimizer_state(&mut self) {
        self.mg.fill(0.0);
        self.vg.fill(0.0);
        self.mb.fill(0.0);
        self.vb.fill(0.0);
    }

    pub(crate) fn grad_norm_sq(&self) -> f64 {
        let sg: f64 = self
            .dgamma
            .iter()
            .map(|&g| f64::from(g) * f64::from(g))
            .sum();
        let sb: f64 = self
            .dbeta
            .iter()
            .map(|&g| f64::from(g) * f64::from(g))
            .sum();
        sg + sb
    }

    pub(crate) fn all_grads_finite(&self) -> bool {
        self.dgamma.iter().all(|g| g.is_finite()) && self.dbeta.iter().all(|g| g.is_finite())
    }

    pub(crate) fn validate_adamw_step(&self, scale: f32, lr: f32, step: u64) -> bool {
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let eps = 1e-8_f32;
        let t = step.clamp(1, MAX_ADAMW_BIAS_STEP) as i32;
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);
        if !bc1.is_finite() || !bc2.is_finite() || bc1 <= 0.0 || bc2 <= 0.0 {
            return false;
        }
        let inv_bc1 = bc1.recip();
        let inv_bc2 = bc2.recip();
        let lr_step = lr * inv_bc1;
        if !lr_step.is_finite() {
            return false;
        }
        let fast_coeff_safe = lr_step.abs() <= 1e4;
        for i in 0..self.dim {
            let gg = self.dgamma[i] * scale;
            let mg = beta1 * self.mg[i] + (1.0 - beta1) * gg;
            let vg = beta2 * self.vg[i] + (1.0 - beta2) * gg * gg;
            let vg_hat = vg * inv_bc2;

            let gb = self.dbeta[i] * scale;
            let mb = beta1 * self.mb[i] + (1.0 - beta1) * gb;
            let vb = beta2 * self.vb[i] + (1.0 - beta2) * gb * gb;
            let vb_hat = vb * inv_bc2;

            if !mg.is_finite()
                || !vg.is_finite()
                || !vg_hat.is_finite()
                || vg_hat < 0.0
                || !mb.is_finite()
                || !vb.is_finite()
                || !vb_hat.is_finite()
                || vb_hat < 0.0
            {
                return false;
            }
            if !(fast_coeff_safe
                && self.gamma[i].abs() < 1e25
                && mg.abs() < 1e25
                && self.beta[i].abs() < 1e25
                && mb.abs() < 1e25)
            {
                let next_g = self.gamma[i] - lr_step * mg / (vg_hat.sqrt() + eps);
                let next_b = self.beta[i] - lr_step * mb / (vb_hat.sqrt() + eps);
                if !next_g.is_finite() || !next_b.is_finite() {
                    return false;
                }
            }
        }
        true
    }

    pub(crate) fn commit_adamw_step(&mut self, scale: f32, lr: f32, step: u64) {
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let eps = 1e-8_f32;
        let t = step.clamp(1, MAX_ADAMW_BIAS_STEP) as i32;
        let inv_bc1 = (1.0 - beta1.powi(t)).recip();
        let inv_bc2 = (1.0 - beta2.powi(t)).recip();
        let lr_step = lr * inv_bc1;
        for i in 0..self.dim {
            let gg = self.dgamma[i] * scale;
            let mg = beta1 * self.mg[i] + (1.0 - beta1) * gg;
            let vg = beta2 * self.vg[i] + (1.0 - beta2) * gg * gg;
            self.mg[i] = mg;
            self.vg[i] = vg;
            self.gamma[i] -= lr_step * mg / ((vg * inv_bc2).sqrt() + eps);

            let gb = self.dbeta[i] * scale;
            let mb = beta1 * self.mb[i] + (1.0 - beta1) * gb;
            let vb = beta2 * self.vb[i] + (1.0 - beta2) * gb * gb;
            self.mb[i] = mb;
            self.vb[i] = vb;
            self.beta[i] -= lr_step * mb / ((vb * inv_bc2).sqrt() + eps);
        }
    }

    pub(crate) fn write_weights(&self, out: &mut Vec<f32>) {
        out.extend_from_slice(&self.gamma);
        out.extend_from_slice(&self.beta);
    }

    pub(crate) fn read_weights(
        &mut self,
        slice: &[f32],
        cursor: &mut usize,
    ) -> Result<(), AiError> {
        let n = self.dim;
        let end = cursor
            .checked_add(n)
            .and_then(|v| v.checked_add(n))
            .ok_or_else(|| AiError::CorruptCheckpoint("layernorm offset overflow".into()))?;
        if end > slice.len() {
            return Err(AiError::CorruptCheckpoint(
                "truncated layernorm weights in checkpoint".into(),
            ));
        }
        self.gamma.copy_from_slice(&slice[*cursor..*cursor + n]);
        *cursor += n;
        self.beta.copy_from_slice(&slice[*cursor..*cursor + n]);
        *cursor += n;
        Ok(())
    }
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_nan() {
            0.5
        } else if x.is_sign_positive() {
            1.0
        } else {
            0.0
        };
    }
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn softmax_scaled_fixed<const K: usize>(logits: &[f32; K], temp: f32) -> [f32; K] {
    let safe_temp = if temp.is_finite() {
        temp.clamp(0.25, 5.0)
    } else {
        1.0
    };
    let inv_t = safe_temp.recip();
    let mut clean = [0.0_f32; K];
    let mut max_v = f32::NEG_INFINITY;
    for i in 0..K {
        let s = sanitize_f32(logits[i]) * inv_t;
        clean[i] = s;
        if s > max_v {
            max_v = s;
        }
    }
    if !max_v.is_finite() {
        return [1.0 / K as f32; K];
    }
    let mut out = [0.0_f32; K];
    let mut sum = 0.0_f32;
    for i in 0..K {
        let e = (clean[i] - max_v).exp();
        let e_safe = if e.is_finite() { e } else { 0.0 };
        out[i] = e_safe;
        sum += e_safe;
    }
    if !sum.is_finite() || sum <= 1e-12 {
        return [1.0 / K as f32; K];
    }
    let inv_sum = sum.recip();
    for v in &mut out {
        *v = (*v * inv_sum).clamp(0.0, 1.0);
    }
    out
}

// ============================================================================
// Pre-Allocated Zero-Heap-Allocation Training Scratch Workspace
// ============================================================================

#[derive(Debug, Clone)]
struct EncoderBatchScratch {
    cap: usize,
    z1: Vec<f32>,
    ln1_xhat: Vec<f32>,
    ln1_istd: Vec<f32>,
    pre_silu1: Vec<f32>,
    h1: Vec<f32>,
    rz1: Vec<f32>,
    rln1_xhat: Vec<f32>,
    rln1_istd: Vec<f32>,
    pre_res1: Vec<f32>,
    r1: Vec<f32>,
    rz2: Vec<f32>,
    rln2_xhat: Vec<f32>,
    rln2_istd: Vec<f32>,
    r2: Vec<f32>,
    pre_res2: Vec<f32>,
    h2: Vec<f32>,
    // Backward scratch
    d_pre_res2: Vec<f32>,
    d_buf_a: Vec<f32>,
    d_buf_b: Vec<f32>,
}

impl EncoderBatchScratch {
    fn new(cap: usize) -> Self {
        let c = cap.max(1);
        Self {
            cap: c,
            z1: vec![0.0; c * HIDDEN_DIM],
            ln1_xhat: vec![0.0; c * HIDDEN_DIM],
            ln1_istd: vec![0.0; c],
            pre_silu1: vec![0.0; c * HIDDEN_DIM],
            h1: vec![0.0; c * HIDDEN_DIM],
            rz1: vec![0.0; c * HIDDEN_DIM],
            rln1_xhat: vec![0.0; c * HIDDEN_DIM],
            rln1_istd: vec![0.0; c],
            pre_res1: vec![0.0; c * HIDDEN_DIM],
            r1: vec![0.0; c * HIDDEN_DIM],
            rz2: vec![0.0; c * HIDDEN_DIM],
            rln2_xhat: vec![0.0; c * HIDDEN_DIM],
            rln2_istd: vec![0.0; c],
            r2: vec![0.0; c * HIDDEN_DIM],
            pre_res2: vec![0.0; c * HIDDEN_DIM],
            h2: vec![0.0; c * HIDDEN_DIM],
            d_pre_res2: vec![0.0; c * HIDDEN_DIM],
            d_buf_a: vec![0.0; c * HIDDEN_DIM],
            d_buf_b: vec![0.0; c * HIDDEN_DIM],
        }
    }

    fn ensure_cap(&mut self, batch: usize) {
        if batch > self.cap {
            *self = Self::new(batch);
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PredictorBatchScratch {
    cap: usize,
    z1: Vec<f32>,
    ln1_xhat: Vec<f32>,
    ln1_istd: Vec<f32>,
    pre_silu: Vec<f32>,
    h: Vec<f32>,
    d_buf_a: Vec<f32>,
    d_buf_b: Vec<f32>,
}

impl PredictorBatchScratch {
    pub(crate) fn new(cap: usize) -> Self {
        let c = cap.max(1);
        Self {
            cap: c,
            z1: vec![0.0; c * HIDDEN_DIM],
            ln1_xhat: vec![0.0; c * HIDDEN_DIM],
            ln1_istd: vec![0.0; c],
            pre_silu: vec![0.0; c * HIDDEN_DIM],
            h: vec![0.0; c * HIDDEN_DIM],
            d_buf_a: vec![0.0; c * HIDDEN_DIM],
            d_buf_b: vec![0.0; c * HIDDEN_DIM],
        }
    }

    pub(crate) fn ensure_cap(&mut self, batch: usize) {
        if batch > self.cap {
            *self = Self::new(batch);
        }
    }
}

#[derive(Debug, Clone)]
struct TrainScratch {
    cap: usize,
    batch_indices: Vec<usize>,
    norm_indices: Vec<usize>,
    mask_indices: Vec<usize>,
    x_ctx: Vec<f32>,
    x_tgt: Vec<f32>,
    z_ctx: Vec<f32>,
    z_tgt: Vec<f32>,
    z_ctx_arr: Vec<[f32; LATENT_DIM]>,
    pred_in: Vec<f32>,
    z_hat: Vec<f32>,
    d_zhat: Vec<f32>,
    d_pred_in: Vec<f32>,
    d_mask_in: Vec<f32>,
    dz_ctx: Vec<f32>,
    enc: EncoderBatchScratch,
    enc_tgt_a: Vec<f32>,
    enc_tgt_b: Vec<f32>,
    enc_tgt_c: Vec<f32>,
    pred: PredictorBatchScratch,
    mask_pred: PredictorBatchScratch,
    sig_grads: Vec<[f32; LATENT_DIM]>,
    sig_proj: Vec<f32>,
    sig_sin1: Vec<f32>,
    sig_cos1: Vec<f32>,
    sig_sink: Vec<f32>,
    sig_cosk: Vec<f32>,
    sig_dproj: Vec<f32>,
}

impl TrainScratch {
    fn new(cap: usize) -> Self {
        let c = cap.max(1);
        Self {
            cap: c,
            batch_indices: Vec::with_capacity(c),
            norm_indices: Vec::with_capacity(c),
            mask_indices: Vec::with_capacity(c),
            x_ctx: vec![0.0; c * STATE_DIM],
            x_tgt: vec![0.0; c * STATE_DIM],
            z_ctx: vec![0.0; c * LATENT_DIM],
            z_tgt: vec![0.0; c * LATENT_DIM],
            z_ctx_arr: vec![[0.0; LATENT_DIM]; c],
            pred_in: vec![0.0; c * (LATENT_DIM + ACTION_DIM)],
            z_hat: vec![0.0; c * LATENT_DIM],
            d_zhat: vec![0.0; c * LATENT_DIM],
            d_pred_in: vec![0.0; c * (LATENT_DIM + ACTION_DIM)],
            d_mask_in: vec![0.0; c * LATENT_DIM],
            dz_ctx: vec![0.0; c * LATENT_DIM],
            enc: EncoderBatchScratch::new(c),
            enc_tgt_a: vec![0.0; c * HIDDEN_DIM],
            enc_tgt_b: vec![0.0; c * HIDDEN_DIM],
            enc_tgt_c: vec![0.0; c * HIDDEN_DIM],
            pred: PredictorBatchScratch::new(c),
            mask_pred: PredictorBatchScratch::new(c),
            sig_grads: vec![[0.0; LATENT_DIM]; c],
            sig_proj: vec![0.0; c],
            sig_sin1: vec![0.0; c],
            sig_cos1: vec![0.0; c],
            sig_sink: vec![0.0; c],
            sig_cosk: vec![0.0; c],
            sig_dproj: vec![0.0; c],
        }
    }

    fn ensure_cap(&mut self, batch: usize) {
        if batch > self.cap {
            *self = Self::new(batch);
        }
    }
}

// ============================================================================
// Encoder, Predictor, Masked Predictor & Native Laya Heads
// ============================================================================

#[derive(Debug, Clone)]
struct EncoderNet {
    fc1: LinearLayer,
    ln1: LayerNormLayer,
    res_fc1: LinearLayer,
    res_ln1: LayerNormLayer,
    res_fc2: LinearLayer,
    res_ln2: LayerNormLayer,
    fc_out: LinearLayer,
}

impl EncoderNet {
    fn new(rng: &mut ChaCha8Rng) -> Self {
        Self {
            fc1: LinearLayer::new(STATE_DIM, HIDDEN_DIM, rng),
            ln1: LayerNormLayer::new(HIDDEN_DIM),
            res_fc1: LinearLayer::new(HIDDEN_DIM, HIDDEN_DIM, rng),
            res_ln1: LayerNormLayer::new(HIDDEN_DIM),
            res_fc2: LinearLayer::new(HIDDEN_DIM, HIDDEN_DIM, rng),
            res_ln2: LayerNormLayer::new(HIDDEN_DIM),
            fc_out: LinearLayer::new(HIDDEN_DIM, LATENT_DIM, rng),
        }
    }

    fn param_count(&self) -> usize {
        self.fc1.param_count()
            + self.ln1.param_count()
            + self.res_fc1.param_count()
            + self.res_ln1.param_count()
            + self.res_fc2.param_count()
            + self.res_ln2.param_count()
            + self.fc_out.param_count()
    }

    /// Zero-allocation stack-buffered single-sample forward pass (`~15 us`).
    fn forward_single(&self, x: &[f32; STATE_DIM]) -> [f32; LATENT_DIM] {
        let mut clean_x = [0.0_f32; STATE_DIM];
        for (dst, &src) in clean_x.iter_mut().zip(x.iter()) {
            *dst = sanitize_f32(src).clamp(-1e4, 1e4);
        }
        let mut buf1 = [0.0_f32; HIDDEN_DIM];
        let mut h1 = [0.0_f32; HIDDEN_DIM];
        let mut r1 = [0.0_f32; HIDDEN_DIM];
        let mut r2 = [0.0_f32; HIDDEN_DIM];

        self.fc1.forward_single_into(&clean_x, &mut buf1);
        self.ln1.forward_single_into(&buf1, &mut h1, true);

        self.res_fc1.forward_single_into(&h1, &mut buf1);
        self.res_ln1.forward_single_into(&buf1, &mut r1, true);

        self.res_fc2.forward_single_into(&r1, &mut buf1);
        self.res_ln2.forward_single_into(&buf1, &mut r2, false);

        for i in 0..HIDDEN_DIM {
            let v = sanitize_f32(h1[i] + r2[i]);
            buf1[i] = v * sigmoid_f32(v);
        }

        let mut z = [0.0_f32; LATENT_DIM];
        self.fc_out.forward_single_into(&buf1, &mut z);
        for v in &mut z {
            *v = sanitize_f32(*v);
        }
        z
    }

    /// Zero-allocation batched forward writing intermediate caches for backward.
    fn forward_batch_cached(
        &self,
        x: &[f32],
        z_out: &mut [f32],
        sc: &mut EncoderBatchScratch,
        batch: usize,
    ) {
        sc.ensure_cap(batch);
        self.fc1.forward_batch_into(x, &mut sc.z1, batch);
        self.ln1.forward_batch_cached(
            &sc.z1,
            &mut sc.ln1_xhat,
            &mut sc.ln1_istd,
            &mut sc.pre_silu1,
            &mut sc.h1,
            batch,
            true,
        );

        self.res_fc1.forward_batch_into(&sc.h1, &mut sc.rz1, batch);
        self.res_ln1.forward_batch_cached(
            &sc.rz1,
            &mut sc.rln1_xhat,
            &mut sc.rln1_istd,
            &mut sc.pre_res1,
            &mut sc.r1,
            batch,
            true,
        );

        self.res_fc2.forward_batch_into(&sc.r1, &mut sc.rz2, batch);
        self.res_ln2.forward_batch_cached(
            &sc.rz2,
            &mut sc.rln2_xhat,
            &mut sc.rln2_istd,
            &mut sc.r2,
            &mut sc.pre_res2,
            batch,
            false,
        );

        let n = batch * HIDDEN_DIM;
        for i in 0..n {
            let v = sc.h1[i] + sc.r2[i];
            sc.pre_res2[i] = v;
            sc.h2[i] = v * sigmoid_f32(v);
        }

        self.fc_out.forward_batch_into(&sc.h2, z_out, batch);
    }

    /// Zero-allocation batched stop-grad forward (no backward cache writes).
    fn forward_batch_no_cache(
        &self,
        x: &[f32],
        z_out: &mut [f32],
        buf_a: &mut [f32],
        buf_b: &mut [f32],
        buf_c: &mut [f32],
        batch: usize,
    ) {
        self.fc1.forward_batch_into(x, buf_a, batch);
        self.ln1.forward_batch_no_cache(buf_a, buf_b, batch, true);

        self.res_fc1.forward_batch_into(buf_b, buf_a, batch);
        self.res_ln1
            .forward_batch_no_cache(buf_a, buf_c, batch, true);

        self.res_fc2.forward_batch_into(buf_c, buf_a, batch);
        self.res_ln2
            .forward_batch_no_cache(buf_a, buf_c, batch, false);

        let n = batch * HIDDEN_DIM;
        for i in 0..n {
            let v = buf_b[i] + buf_c[i];
            buf_a[i] = v * sigmoid_f32(v);
        }

        self.fc_out.forward_batch_into(buf_a, z_out, batch);
    }

    /// Zero-allocation batched backward (skips unused `dx` on `fc1`).
    fn backward_batch(
        &mut self,
        x: &[f32],
        dz: &[f32],
        sc: &mut EncoderBatchScratch,
        batch: usize,
    ) {
        self.fc_out
            .backward_batch_into(&sc.h2, dz, Some(&mut sc.d_pre_res2), batch);

        let n = batch * HIDDEN_DIM;
        for i in 0..n {
            let v = sc.pre_res2[i];
            let s = sigmoid_f32(v);
            sc.d_pre_res2[i] *= s * (1.0 + v * (1.0 - s));
        }

        self.res_ln2.backward_batch_fused(
            &sc.d_pre_res2,
            &sc.r2,
            &sc.rln2_xhat,
            &sc.rln2_istd,
            &mut sc.d_buf_a,
            batch,
            false,
        );
        self.res_fc2
            .backward_batch_into(&sc.r1, &sc.d_buf_a, Some(&mut sc.d_buf_b), batch);

        self.res_ln1.backward_batch_fused(
            &sc.d_buf_b,
            &sc.pre_res1,
            &sc.rln1_xhat,
            &sc.rln1_istd,
            &mut sc.d_buf_a,
            batch,
            true,
        );
        self.res_fc1
            .backward_batch_into(&sc.h1, &sc.d_buf_a, Some(&mut sc.d_buf_b), batch);

        // Merge residual skip gradient (+d_pre_res2) with res_fc1 input gradient.
        for i in 0..n {
            sc.d_buf_b[i] += sc.d_pre_res2[i];
        }

        self.ln1.backward_batch_fused(
            &sc.d_buf_b,
            &sc.pre_silu1,
            &sc.ln1_xhat,
            &sc.ln1_istd,
            &mut sc.d_buf_a,
            batch,
            true,
        );
        // Encoder input `x` is fixed data; skip wasted `dx` computation on `fc1`.
        self.fc1.backward_batch_into(x, &sc.d_buf_a, None, batch);
    }

    fn zero_grad(&mut self) {
        self.fc1.zero_grad();
        self.ln1.zero_grad();
        self.res_fc1.zero_grad();
        self.res_ln1.zero_grad();
        self.res_fc2.zero_grad();
        self.res_ln2.zero_grad();
        self.fc_out.zero_grad();
    }

    fn reset_optimizer_state(&mut self) {
        self.fc1.reset_optimizer_state();
        self.ln1.reset_optimizer_state();
        self.res_fc1.reset_optimizer_state();
        self.res_ln1.reset_optimizer_state();
        self.res_fc2.reset_optimizer_state();
        self.res_ln2.reset_optimizer_state();
        self.fc_out.reset_optimizer_state();
    }

    fn grad_norm_sq(&self) -> f64 {
        self.fc1.grad_norm_sq()
            + self.ln1.grad_norm_sq()
            + self.res_fc1.grad_norm_sq()
            + self.res_ln1.grad_norm_sq()
            + self.res_fc2.grad_norm_sq()
            + self.res_ln2.grad_norm_sq()
            + self.fc_out.grad_norm_sq()
    }

    fn all_grads_finite(&self) -> bool {
        self.fc1.all_grads_finite()
            && self.ln1.all_grads_finite()
            && self.res_fc1.all_grads_finite()
            && self.res_ln1.all_grads_finite()
            && self.res_fc2.all_grads_finite()
            && self.res_ln2.all_grads_finite()
            && self.fc_out.all_grads_finite()
    }

    fn validate_adamw_step(&self, scale: f32, lr: f32, wd: f32, step: u64) -> bool {
        self.fc1.validate_adamw_step(scale, lr, wd, step)
            && self.ln1.validate_adamw_step(scale, lr, step)
            && self.res_fc1.validate_adamw_step(scale, lr, wd, step)
            && self.res_ln1.validate_adamw_step(scale, lr, step)
            && self.res_fc2.validate_adamw_step(scale, lr, wd, step)
            && self.res_ln2.validate_adamw_step(scale, lr, step)
            && self.fc_out.validate_adamw_step(scale, lr, wd, step)
    }

    fn commit_adamw_step(&mut self, scale: f32, lr: f32, wd: f32, step: u64) {
        self.fc1.commit_adamw_step(scale, lr, wd, step);
        self.ln1.commit_adamw_step(scale, lr, step);
        self.res_fc1.commit_adamw_step(scale, lr, wd, step);
        self.res_ln1.commit_adamw_step(scale, lr, step);
        self.res_fc2.commit_adamw_step(scale, lr, wd, step);
        self.res_ln2.commit_adamw_step(scale, lr, step);
        self.fc_out.commit_adamw_step(scale, lr, wd, step);
    }

    fn write_weights(&self, out: &mut Vec<f32>) {
        self.fc1.write_weights(out);
        self.ln1.write_weights(out);
        self.res_fc1.write_weights(out);
        self.res_ln1.write_weights(out);
        self.res_fc2.write_weights(out);
        self.res_ln2.write_weights(out);
        self.fc_out.write_weights(out);
    }

    fn read_weights(&mut self, slice: &[f32], cursor: &mut usize) -> Result<(), AiError> {
        self.fc1.read_weights(slice, cursor)?;
        self.ln1.read_weights(slice, cursor)?;
        self.res_fc1.read_weights(slice, cursor)?;
        self.res_ln1.read_weights(slice, cursor)?;
        self.res_fc2.read_weights(slice, cursor)?;
        self.res_ln2.read_weights(slice, cursor)?;
        self.fc_out.read_weights(slice, cursor)?;
        Ok(())
    }
}

/// Action-conditioned latent predictor `P_theta: R^96 -> R^64` (shared with `mpc.rs`).
#[derive(Debug, Clone)]
pub(crate) struct PredictorNet {
    fc1: LinearLayer,
    ln1: LayerNormLayer,
    fc2: LinearLayer,
}

impl PredictorNet {
    pub(crate) fn new(in_dim: usize, rng: &mut ChaCha8Rng) -> Self {
        Self {
            fc1: LinearLayer::new(in_dim, HIDDEN_DIM, rng),
            ln1: LayerNormLayer::new(HIDDEN_DIM),
            fc2: LinearLayer::new(HIDDEN_DIM, LATENT_DIM, rng),
        }
    }

    pub(crate) fn param_count(&self) -> usize {
        self.fc1.param_count() + self.ln1.param_count() + self.fc2.param_count()
    }

    /// Zero-allocation single-sample action prediction.
    pub(crate) fn predict_action_single(
        &self,
        z_t: &[f32; LATENT_DIM],
        a_t: &[f32; ACTION_DIM],
    ) -> [f32; LATENT_DIM] {
        let mut concat = [0.0_f32; LATENT_DIM + ACTION_DIM];
        concat[..LATENT_DIM].copy_from_slice(z_t);
        concat[LATENT_DIM..].copy_from_slice(a_t);
        let mut z1 = [0.0_f32; HIDDEN_DIM];
        let mut h = [0.0_f32; HIDDEN_DIM];
        self.fc1.forward_single_into(&concat, &mut z1);
        self.ln1.forward_single_into(&z1, &mut h, true);
        let mut out = [0.0_f32; LATENT_DIM];
        self.fc2.forward_single_into(&h, &mut out);
        out
    }

    /// Zero-allocation batched forward without cache (used by `JepaMpcPlanner`).
    pub(crate) fn forward_batch_no_cache(
        &self,
        input: &[f32],
        out: &mut [f32],
        buf_a: &mut [f32],
        buf_b: &mut [f32],
        batch: usize,
    ) {
        self.fc1.forward_batch_into(input, buf_a, batch);
        self.ln1.forward_batch_no_cache(buf_a, buf_b, batch, true);
        self.fc2.forward_batch_into(buf_b, out, batch);
    }

    /// Zero-allocation batched forward with backward cache.
    pub(crate) fn forward_batch_cached(
        &self,
        input: &[f32],
        out: &mut [f32],
        sc: &mut PredictorBatchScratch,
        batch: usize,
    ) {
        sc.ensure_cap(batch);
        self.fc1.forward_batch_into(input, &mut sc.z1, batch);
        self.ln1.forward_batch_cached(
            &sc.z1,
            &mut sc.ln1_xhat,
            &mut sc.ln1_istd,
            &mut sc.pre_silu,
            &mut sc.h,
            batch,
            true,
        );
        self.fc2.forward_batch_into(&sc.h, out, batch);
    }

    /// Zero-allocation batched backward (optionally writing input gradients `d_input`).
    pub(crate) fn backward_batch(
        &mut self,
        input: &[f32],
        dout: &[f32],
        d_input: Option<&mut [f32]>,
        sc: &mut PredictorBatchScratch,
        batch: usize,
    ) {
        self.fc2
            .backward_batch_into(&sc.h, dout, Some(&mut sc.d_buf_a), batch);
        self.ln1.backward_batch_fused(
            &sc.d_buf_a,
            &sc.pre_silu,
            &sc.ln1_xhat,
            &sc.ln1_istd,
            &mut sc.d_buf_b,
            batch,
            true,
        );
        self.fc1
            .backward_batch_into(input, &sc.d_buf_b, d_input, batch);
    }

    pub(crate) fn zero_grad(&mut self) {
        self.fc1.zero_grad();
        self.ln1.zero_grad();
        self.fc2.zero_grad();
    }

    pub(crate) fn reset_optimizer_state(&mut self) {
        self.fc1.reset_optimizer_state();
        self.ln1.reset_optimizer_state();
        self.fc2.reset_optimizer_state();
    }

    pub(crate) fn grad_norm_sq(&self) -> f64 {
        self.fc1.grad_norm_sq() + self.ln1.grad_norm_sq() + self.fc2.grad_norm_sq()
    }

    pub(crate) fn all_grads_finite(&self) -> bool {
        self.fc1.all_grads_finite() && self.ln1.all_grads_finite() && self.fc2.all_grads_finite()
    }

    pub(crate) fn validate_adamw_step(&self, scale: f32, lr: f32, wd: f32, step: u64) -> bool {
        self.fc1.validate_adamw_step(scale, lr, wd, step)
            && self.ln1.validate_adamw_step(scale, lr, step)
            && self.fc2.validate_adamw_step(scale, lr, wd, step)
    }

    pub(crate) fn commit_adamw_step(&mut self, scale: f32, lr: f32, wd: f32, step: u64) {
        self.fc1.commit_adamw_step(scale, lr, wd, step);
        self.ln1.commit_adamw_step(scale, lr, step);
        self.fc2.commit_adamw_step(scale, lr, wd, step);
    }

    pub(crate) fn write_weights(&self, out: &mut Vec<f32>) {
        self.fc1.write_weights(out);
        self.ln1.write_weights(out);
        self.fc2.write_weights(out);
    }

    pub(crate) fn read_weights(
        &mut self,
        slice: &[f32],
        cursor: &mut usize,
    ) -> Result<(), AiError> {
        self.fc1.read_weights(slice, cursor)?;
        self.ln1.read_weights(slice, cursor)?;
        self.fc2.read_weights(slice, cursor)?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct LayaHeadsNet {
    shared: LinearLayer,
    head_anomaly: LinearLayer,
    head_fp: LinearLayer,
    head_stage: LinearLayer,
    head_severity: LinearLayer,
    temperatures: [f32; 4],
}

struct LayaHeadsStackCache {
    input: [f32; HEAD_IN_DIM],
    pre_silu: [f32; HEAD_HIDDEN_DIM],
    h: [f32; HEAD_HIDDEN_DIM],
}

impl LayaHeadsNet {
    fn new(rng: &mut ChaCha8Rng) -> Self {
        Self {
            shared: LinearLayer::new(HEAD_IN_DIM, HEAD_HIDDEN_DIM, rng),
            head_anomaly: LinearLayer::new(HEAD_HIDDEN_DIM, 1, rng),
            head_fp: LinearLayer::new(HEAD_HIDDEN_DIM, 1, rng),
            head_stage: LinearLayer::new(HEAD_HIDDEN_DIM, NUM_STAGE_CHOICES, rng),
            head_severity: LinearLayer::new(HEAD_HIDDEN_DIM, NUM_SEVERITY_SCORES, rng),
            temperatures: [1.0; 4],
        }
    }

    fn param_count(&self) -> usize {
        self.shared.param_count()
            + self.head_anomaly.param_count()
            + self.head_fp.param_count()
            + self.head_stage.param_count()
            + self.head_severity.param_count()
    }

    #[inline]
    fn build_input_stack(
        z_t: &[f32; LATENT_DIM],
        delta_z: &[f32; LATENT_DIM],
        energy: f32,
    ) -> [f32; HEAD_IN_DIM] {
        let mut inp = [0.0_f32; HEAD_IN_DIM];
        for i in 0..LATENT_DIM {
            inp[i] = sanitize_f32(z_t[i]).clamp(-1e4, 1e4);
            inp[LATENT_DIM + i] = sanitize_f32(delta_z[i]).clamp(-1e4, 1e4);
        }
        inp[LATENT_DIM * 2] = sanitize_f32(energy).clamp(0.0, 20.0);
        inp
    }

    /// Zero-allocation stack-buffered single-sample forward pass.
    fn forward_single(
        &self,
        z_t: &[f32; LATENT_DIM],
        delta_z: &[f32; LATENT_DIM],
        energy: f32,
    ) -> (LayaHeadOutputs, LayaHeadsStackCache) {
        let input = Self::build_input_stack(z_t, delta_z, energy);
        let mut pre_silu = [0.0_f32; HEAD_HIDDEN_DIM];
        self.shared.forward_single_into(&input, &mut pre_silu);
        let mut h = [0.0_f32; HEAD_HIDDEN_DIM];
        for i in 0..HEAD_HIDDEN_DIM {
            let v = pre_silu[i];
            h[i] = v * sigmoid_f32(v);
        }

        let out = self.decode_from_hidden(&h);
        (out, LayaHeadsStackCache { input, pre_silu, h })
    }

    #[inline]
    fn decode_from_hidden(&self, h: &[f32]) -> LayaHeadOutputs {
        let mut l_anom_arr = [0.0_f32; 1];
        let mut l_fp_arr = [0.0_f32; 1];
        let mut l_stage = [0.0_f32; NUM_STAGE_CHOICES];
        let mut l_sev = [0.0_f32; NUM_SEVERITY_SCORES];
        self.head_anomaly.forward_single_into(h, &mut l_anom_arr);
        self.head_fp.forward_single_into(h, &mut l_fp_arr);
        self.head_stage.forward_single_into(h, &mut l_stage);
        self.head_severity.forward_single_into(h, &mut l_sev);

        let l_anom = sanitize_f32(l_anom_arr[0]);
        let l_fp = sanitize_f32(l_fp_arr[0]);
        let p_anom = sigmoid_f32(l_anom / self.temperatures[0].clamp(0.25, 5.0));
        let p_fp = sigmoid_f32(l_fp / self.temperatures[1].clamp(0.25, 5.0));
        let next_stage_probs = softmax_scaled_fixed(&l_stage, self.temperatures[2]);
        let severity_probs = softmax_scaled_fixed(&l_sev, self.temperatures[3]);
        let expected_severity: f32 = severity_probs
            .iter()
            .enumerate()
            .map(|(idx, &p)| idx as f32 * p)
            .sum();

        LayaHeadOutputs {
            p_high_value_anomaly: p_anom,
            p_likely_fp_or_waf_noise: p_fp,
            next_stage_probs,
            severity_probs,
            expected_severity: sanitize_f32(expected_severity).clamp(0.0, 4.0),
            raw_binary_logits: [l_anom, l_fp],
        }
    }

    /// Zero-allocation batched evaluation over `batch <= 12` imagined MPC rollouts.
    fn forward_batch_into(
        &self,
        inputs: &[f32],
        shared_buf: &mut [f32],
        batch: usize,
        out: &mut Vec<LayaHeadOutputs>,
    ) {
        self.shared.forward_batch_into(inputs, shared_buf, batch);
        let total = batch * HEAD_HIDDEN_DIM;
        for v in &mut shared_buf[..total] {
            *v *= sigmoid_f32(*v);
        }
        out.clear();
        for bi in 0..batch {
            let h = &shared_buf[bi * HEAD_HIDDEN_DIM..(bi + 1) * HEAD_HIDDEN_DIM];
            out.push(self.decode_from_hidden(h));
        }
    }

    /// Accumulates RLCD proper-scoring (CrossEntropy + 0.5 * Brier) gradients for labeled heads.
    fn backward_labels_single(
        &mut self,
        out: &LayaHeadOutputs,
        cache: &LayaHeadsStackCache,
        labels: &HeadLabels,
        batch_scale: f32,
        d_in_out: &mut [f32; HEAD_IN_DIM],
    ) -> f32 {
        let mut total_loss = 0.0_f32;
        let mut dh = [0.0_f32; HEAD_HIDDEN_DIM];
        let mut d_sub = [0.0_f32; HEAD_HIDDEN_DIM];

        if let Some(y_bool) = labels.is_high_value_anomaly {
            let y = if y_bool { 1.0_f32 } else { 0.0_f32 };
            let p = out.p_high_value_anomaly.clamp(1e-6, 1.0 - 1e-6);
            let ce = -(y * p.ln() + (1.0 - y) * (1.0 - p).ln());
            let brier = 0.5 * (p - y) * (p - y);
            total_loss += ce + brier;
            let inv_t = self.temperatures[0].clamp(0.25, 5.0).recip();
            let dl = batch_scale * ((p - y) + (p - y) * p * (1.0 - p)) * inv_t;
            self.head_anomaly
                .backward_single_into(&cache.h, &[dl], Some(&mut d_sub));
            for i in 0..HEAD_HIDDEN_DIM {
                dh[i] += d_sub[i];
            }
        }

        if let Some(y_bool) = labels.is_likely_fp_or_waf_noise {
            let y = if y_bool { 1.0_f32 } else { 0.0_f32 };
            let p = out.p_likely_fp_or_waf_noise.clamp(1e-6, 1.0 - 1e-6);
            let ce = -(y * p.ln() + (1.0 - y) * (1.0 - p).ln());
            let brier = 0.5 * (p - y) * (p - y);
            total_loss += ce + brier;
            let inv_t = self.temperatures[1].clamp(0.25, 5.0).recip();
            let dl = batch_scale * ((p - y) + (p - y) * p * (1.0 - p)) * inv_t;
            self.head_fp
                .backward_single_into(&cache.h, &[dl], Some(&mut d_sub));
            for i in 0..HEAD_HIDDEN_DIM {
                dh[i] += d_sub[i];
            }
        }

        if let Some(y_idx) = labels.next_stage_choice {
            if y_idx < NUM_STAGE_CHOICES {
                let inv_t = self.temperatures[2].clamp(0.25, 5.0).recip();
                let (loss, dl) =
                    ce_brier_multiclass_fixed(&out.next_stage_probs, y_idx, inv_t, batch_scale);
                total_loss += loss;
                self.head_stage
                    .backward_single_into(&cache.h, &dl, Some(&mut d_sub));
                for i in 0..HEAD_HIDDEN_DIM {
                    dh[i] += d_sub[i];
                }
            }
        }

        if let Some(y_idx) = labels.severity_ordinal {
            if y_idx < NUM_SEVERITY_SCORES {
                let inv_t = self.temperatures[3].clamp(0.25, 5.0).recip();
                let (loss, dl) =
                    ce_brier_multiclass_fixed(&out.severity_probs, y_idx, inv_t, batch_scale);
                total_loss += loss;
                self.head_severity
                    .backward_single_into(&cache.h, &dl, Some(&mut d_sub));
                for i in 0..HEAD_HIDDEN_DIM {
                    dh[i] += d_sub[i];
                }
            }
        }

        let mut d_pre = [0.0_f32; HEAD_HIDDEN_DIM];
        for i in 0..HEAD_HIDDEN_DIM {
            let v = cache.pre_silu[i];
            let s = sigmoid_f32(v);
            d_pre[i] = dh[i] * s * (1.0 + v * (1.0 - s));
        }
        self.shared
            .backward_single_into(&cache.input, &d_pre, Some(d_in_out));
        total_loss
    }

    fn zero_grad(&mut self) {
        self.shared.zero_grad();
        self.head_anomaly.zero_grad();
        self.head_fp.zero_grad();
        self.head_stage.zero_grad();
        self.head_severity.zero_grad();
    }

    fn reset_optimizer_state(&mut self) {
        self.shared.reset_optimizer_state();
        self.head_anomaly.reset_optimizer_state();
        self.head_fp.reset_optimizer_state();
        self.head_stage.reset_optimizer_state();
        self.head_severity.reset_optimizer_state();
    }

    fn grad_norm_sq(&self) -> f64 {
        self.shared.grad_norm_sq()
            + self.head_anomaly.grad_norm_sq()
            + self.head_fp.grad_norm_sq()
            + self.head_stage.grad_norm_sq()
            + self.head_severity.grad_norm_sq()
    }

    fn all_grads_finite(&self) -> bool {
        self.shared.all_grads_finite()
            && self.head_anomaly.all_grads_finite()
            && self.head_fp.all_grads_finite()
            && self.head_stage.all_grads_finite()
            && self.head_severity.all_grads_finite()
    }

    fn validate_adamw_step(&self, scale: f32, lr: f32, wd: f32, step: u64) -> bool {
        self.shared.validate_adamw_step(scale, lr, wd, step)
            && self.head_anomaly.validate_adamw_step(scale, lr, wd, step)
            && self.head_fp.validate_adamw_step(scale, lr, wd, step)
            && self.head_stage.validate_adamw_step(scale, lr, wd, step)
            && self.head_severity.validate_adamw_step(scale, lr, wd, step)
    }

    fn commit_adamw_step(&mut self, scale: f32, lr: f32, wd: f32, step: u64) {
        self.shared.commit_adamw_step(scale, lr, wd, step);
        self.head_anomaly.commit_adamw_step(scale, lr, wd, step);
        self.head_fp.commit_adamw_step(scale, lr, wd, step);
        self.head_stage.commit_adamw_step(scale, lr, wd, step);
        self.head_severity.commit_adamw_step(scale, lr, wd, step);
    }

    fn write_weights(&self, out: &mut Vec<f32>) {
        self.shared.write_weights(out);
        self.head_anomaly.write_weights(out);
        self.head_fp.write_weights(out);
        self.head_stage.write_weights(out);
        self.head_severity.write_weights(out);
        out.extend_from_slice(&self.temperatures);
    }

    fn read_weights(&mut self, slice: &[f32], cursor: &mut usize) -> Result<(), AiError> {
        self.shared.read_weights(slice, cursor)?;
        self.head_anomaly.read_weights(slice, cursor)?;
        self.head_fp.read_weights(slice, cursor)?;
        self.head_stage.read_weights(slice, cursor)?;
        self.head_severity.read_weights(slice, cursor)?;
        let end = cursor
            .checked_add(4)
            .ok_or_else(|| AiError::CorruptCheckpoint("temperature offset overflow".into()))?;
        if end > slice.len() {
            return Err(AiError::CorruptCheckpoint(
                "truncated temperature scalars in checkpoint".into(),
            ));
        }
        for i in 0..4 {
            self.temperatures[i] = sanitize_f32(slice[*cursor + i]).clamp(0.25, 5.0);
        }
        *cursor += 4;
        Ok(())
    }
}

fn ce_brier_multiclass_fixed<const K: usize>(
    probs: &[f32; K],
    y_idx: usize,
    inv_t: f32,
    scale: f32,
) -> (f32, [f32; K]) {
    let py = probs[y_idx].clamp(1e-6, 1.0);
    let ce = -py.ln();
    let mut brier = 0.0_f32;
    let mut diff = [0.0_f32; K];
    let mut dot_pd = 0.0_f32;
    for i in 0..K {
        let e_i = if i == y_idx { 1.0_f32 } else { 0.0_f32 };
        let d = probs[i] - e_i;
        diff[i] = d;
        brier += 0.5 * d * d;
        dot_pd += probs[i] * d;
    }
    let mut dl = [0.0_f32; K];
    for j in 0..K {
        let g_ce = diff[j];
        let g_brier = probs[j] * (diff[j] - dot_pd);
        dl[j] = scale * (g_ce + g_brier) * inv_t;
    }
    (ce + brier, dl)
}

// ============================================================================
// SIGReg: Sketched Isotropic Gaussian Regularizer (Angle-Addition Recurrence)
// ============================================================================

/// Zero-allocation Epps-Pulley SIGReg kernel using exact trigonometric angle-addition recurrence.
///
/// Computes `(sin(dq * s), cos(dq * s))` once per `(slice, sample)` (`2,048` calls vs `139,264`),
/// skips identically-zero `k = 0`, and reuses `(cos_k, sin_k)` directly for analytical gradients.
#[allow(clippy::too_many_arguments)]
fn sigreg_loss_and_grad_into(
    embeddings: &[[f32; LATENT_DIM]],
    rng: &mut ChaCha8Rng,
    num_slices: usize,
    grads: &mut [[f32; LATENT_DIM]],
    proj: &mut [f32],
    sin1: &mut [f32],
    cos1: &mut [f32],
    sin_k: &mut [f32],
    cos_k: &mut [f32],
    d_proj: &mut [f32],
) -> f32 {
    let b = embeddings.len();
    for g in grads.iter_mut().take(b) {
        *g = [0.0; LATENT_DIM];
    }
    if b == 0 || num_slices == 0 {
        return 0.0;
    }

    let dq = SIGREG_Q_NODES[1];
    let inv_b = (b as f32).recip();
    let inv_m = (num_slices as f32).recip();
    let mut total_loss = 0.0_f32;

    for _ in 0..num_slices {
        // Sample unit vector u ~ Uniform(S^{d-1}) via Box-Muller standard normals.
        let mut u = [0.0_f32; LATENT_DIM];
        let mut norm_sq = 0.0_f32;
        for pair in 0..(LATENT_DIM / 2) {
            let u1 = rng.gen::<f32>().clamp(1e-7, 1.0);
            let u2 = rng.gen::<f32>();
            let r = (-2.0 * u1.ln()).sqrt();
            let (sn, cs) = (2.0 * std::f32::consts::PI * u2).sin_cos();
            let g0 = r * cs;
            let g1 = r * sn;
            u[2 * pair] = g0;
            u[2 * pair + 1] = g1;
            norm_sq += g0 * g0 + g1 * g1;
        }
        let inv_norm = norm_sq.sqrt().max(1e-8).recip();
        for val in &mut u {
            *val *= inv_norm;
        }

        // Project batch onto u (4-way unrolled dot product) and seed recurrence at k = 1.
        for i in 0..b {
            let z = &embeddings[i];
            let mut dot0 = 0.0_f32;
            let mut dot1 = 0.0_f32;
            let mut dot2 = 0.0_f32;
            let mut dot3 = 0.0_f32;
            for d in (0..LATENT_DIM).step_by(4) {
                dot0 += u[d] * z[d];
                dot1 += u[d + 1] * z[d + 1];
                dot2 += u[d + 2] * z[d + 2];
                dot3 += u[d + 3] * z[d + 3];
            }
            let s = (dot0 + dot1) + (dot2 + dot3);
            proj[i] = s;
            let (sn, cs) = (dq * s).sin_cos();
            sin1[i] = sn;
            cos1[i] = cs;
            sin_k[i] = sn;
            cos_k[i] = cs;
            d_proj[i] = 0.0;
        }

        // k = 0 has q = 0 => cos(0) = 1, sin(0) = 0, target = 1 => identically 0 loss & grad.
        for k in 1..SIGREG_K_NODES {
            let q = SIGREG_Q_NODES[k];
            let wq = SIGREG_W_NODES[k];
            let t0 = SIGREG_TARGET_CF[k];

            let mut c_sum = 0.0_f32;
            let mut s_sum = 0.0_f32;
            for i in 0..b {
                c_sum += cos_k[i];
                s_sum += sin_k[i];
            }
            let c_bar = c_sum * inv_b;
            let s_bar = s_sum * inv_b;
            let diff_c = c_bar - t0;

            total_loss += inv_m * wq * (diff_c * diff_c + s_bar * s_bar);

            let factor = 2.0 * inv_m * inv_b * wq * q;
            let fc = -factor * diff_c;
            let fs = factor * s_bar;

            if k + 1 < SIGREG_K_NODES {
                for i in 0..b {
                    let ck = cos_k[i];
                    let sk = sin_k[i];
                    d_proj[i] += fc * sk + fs * ck;
                    let c1 = cos1[i];
                    let s1 = sin1[i];
                    cos_k[i] = ck * c1 - sk * s1;
                    sin_k[i] = sk * c1 + ck * s1;
                }
            } else {
                for i in 0..b {
                    d_proj[i] += fc * sin_k[i] + fs * cos_k[i];
                }
            }
        }

        for i in 0..b {
            let g_i = d_proj[i];
            let gr = &mut grads[i];
            for d in 0..LATENT_DIM {
                gr[d] += g_i * u[d];
            }
        }
    }

    total_loss
}

/// Computes the Balestriero & LeCun **SIGReg** loss and exact analytical gradients over a
/// batch of 64-d embeddings (`M = num_slices` random unit directions, `K = 17` quadrature nodes
/// over `[0.0, 3.0]`).
pub fn sigreg_loss_and_grad(
    embeddings: &[[f32; LATENT_DIM]],
    rng: &mut ChaCha8Rng,
    num_slices: usize,
) -> (f32, Vec<[f32; LATENT_DIM]>) {
    let b = embeddings.len();
    let mut grads = vec![[0.0_f32; LATENT_DIM]; b];
    if b == 0 || num_slices == 0 {
        return (0.0, grads);
    }
    let mut proj = vec![0.0_f32; b];
    let mut sin1 = vec![0.0_f32; b];
    let mut cos1 = vec![0.0_f32; b];
    let mut sin_k = vec![0.0_f32; b];
    let mut cos_k = vec![0.0_f32; b];
    let mut d_proj = vec![0.0_f32; b];
    let loss = sigreg_loss_and_grad_into(
        embeddings,
        rng,
        num_slices,
        &mut grads,
        &mut proj,
        &mut sin1,
        &mut cos1,
        &mut sin_k,
        &mut cos_k,
        &mut d_proj,
    );
    (loss, grads)
}

// ============================================================================
// Jain-Chlamtac P^2 Running Quantile & Per-Stage Energy Tracker
// ============================================================================

/// Jain & Chlamtac `P^2` five-marker streaming quantile estimator (`O(1)` memory).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct P2Quantile {
    p: f64,
    count: u64,
    init: Vec<f64>,
    q: [f64; 5],
    n: [i64; 5],
    np: [f64; 5],
    dn: [f64; 5],
}

impl P2Quantile {
    /// Creates a streaming estimator targeting quantile `p in (0.0, 1.0)` (e.g. `0.5` for median).
    #[must_use]
    pub fn new(p: f64) -> Self {
        let p = if p.is_finite() {
            p.clamp(0.01, 0.99)
        } else {
            0.5
        };
        Self {
            p,
            count: 0,
            init: Vec::with_capacity(5),
            q: [0.0; 5],
            n: [1, 2, 3, 4, 5],
            np: [1.0, 1.0 + 2.0 * p, 1.0 + 4.0 * p, 3.0 + 2.0 * p, 5.0],
            dn: [0.0, p / 2.0, p, (1.0 + p) / 2.0, 1.0],
        }
    }

    /// Validates all internal marker invariants (fail-closed check for deserialized checkpoints).
    #[must_use]
    pub fn is_valid(&self) -> bool {
        if !self.p.is_finite() || !(0.01..=0.99).contains(&self.p) {
            return false;
        }
        if self.init.len() > 5
            || !self
                .init
                .iter()
                .all(|v| v.is_finite() && v.abs() <= MAX_P2_MARKER_ABS)
        {
            return false;
        }
        if self.count > 0 && self.init.is_empty() {
            return false;
        }
        if self.count >= 5 && self.init.len() < 5 {
            return false;
        }
        if !self
            .q
            .iter()
            .all(|v| v.is_finite() && v.abs() <= MAX_P2_MARKER_ABS)
            || !self
                .np
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0 && *v <= MAX_P2_MARKER_POS as f64)
            || !self
                .dn
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        {
            return false;
        }
        if self.init.len() == 5 {
            for w in self.q.windows(2) {
                if w[0] > w[1] {
                    return false;
                }
            }
        }
        if self.n[0] < 1 || self.n[4] > MAX_P2_MARKER_POS {
            return false;
        }
        for w in self.n.windows(2) {
            if w[0] >= w[1] {
                return false;
            }
        }
        true
    }

    /// Incorporates a single observation.
    pub fn push(&mut self, x: f64) {
        if !x.is_finite() {
            return;
        }
        let x = x.clamp(-MAX_P2_MARKER_ABS, MAX_P2_MARKER_ABS);
        self.count = self.count.saturating_add(1);
        if self.init.len() < 5 {
            self.init.push(x);
            if self.init.len() == 5 {
                self.init.sort_by(f64::total_cmp);
                for i in 0..5 {
                    self.q[i] = self.init[i];
                }
            }
            return;
        }

        let k = if x < self.q[0] {
            self.q[0] = x;
            0
        } else if x < self.q[1] {
            0
        } else if x < self.q[2] {
            1
        } else if x < self.q[3] {
            2
        } else if x <= self.q[4] {
            3
        } else {
            self.q[4] = x;
            3
        };

        for i in (k + 1)..5 {
            self.n[i] = self.n[i].saturating_add(1).min(MAX_P2_MARKER_POS);
        }
        for i in 0..5 {
            self.np[i] = (self.np[i] + self.dn[i]).clamp(0.0, MAX_P2_MARKER_POS as f64);
        }

        for i in 1..4 {
            let d = self.np[i] - self.n[i] as f64;
            let gap_right = i128::from(self.n[i + 1]) - i128::from(self.n[i]);
            let gap_left = i128::from(self.n[i - 1]) - i128::from(self.n[i]);
            if (d >= 1.0 && gap_right > 1) || (d <= -1.0 && gap_left < -1) {
                let d_sign = if d >= 0.0 { 1_i64 } else { -1_i64 };
                let q_para = self.parabolic(i, d_sign as f64);
                if q_para.is_finite() && self.q[i - 1] < q_para && q_para < self.q[i + 1] {
                    self.q[i] = q_para;
                } else {
                    let q_lin = self.linear(i, d_sign);
                    if q_lin.is_finite() {
                        self.q[i] = q_lin;
                    }
                }
                self.n[i] = self.n[i].saturating_add(d_sign).clamp(1, MAX_P2_MARKER_POS);
            }
        }
    }

    fn parabolic(&self, i: usize, d: f64) -> f64 {
        let ni = self.n[i] as f64;
        let nim1 = self.n[i - 1] as f64;
        let nip1 = self.n[i + 1] as f64;
        let denom_r = nip1 - ni;
        let denom_l = ni - nim1;
        let denom_span = nip1 - nim1;
        if denom_r.abs() < 1e-12 || denom_l.abs() < 1e-12 || denom_span.abs() < 1e-12 {
            return self.q[i];
        }
        let term1 = (ni - nim1 + d) * (self.q[i + 1] - self.q[i]) / denom_r;
        let term2 = (nip1 - ni - d) * (self.q[i] - self.q[i - 1]) / denom_l;
        self.q[i] + d / denom_span * (term1 + term2)
    }

    fn linear(&self, i: usize, d: i64) -> f64 {
        let idx = (i as i64 + d).clamp(0, 4) as usize;
        let denom = (i128::from(self.n[idx]) - i128::from(self.n[i])) as f64;
        if denom.abs() < 1e-12 {
            return self.q[i];
        }
        self.q[i] + (d as f64) * (self.q[idx] - self.q[i]) / denom
    }

    /// Returns the current quantile estimate (`0.0` if empty or invalid).
    #[must_use]
    pub fn estimate(&self) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        if self.init.len() < 5 {
            if self.init.is_empty() {
                return 0.0;
            }
            let mut sorted: Vec<f64> = self
                .init
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            if sorted.is_empty() {
                return 0.0;
            }
            sorted.sort_by(f64::total_cmp);
            let p_safe = if self.p.is_finite() {
                self.p.clamp(0.0, 1.0)
            } else {
                0.5
            };
            let idx = (((sorted.len() - 1) as f64 * p_safe).round() as usize).min(sorted.len() - 1);
            return sorted[idx];
        }
        if self.q[2].is_finite() {
            self.q[2]
        } else {
            0.0
        }
    }
}

/// Per-stage robust median & MAD energy tracker enforcing `#14 §7` (`MAD >= 0.05`, `n >= 32`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageEnergyStats {
    n_samples: u64,
    median: P2Quantile,
    mad: P2Quantile,
}

impl Default for StageEnergyStats {
    fn default() -> Self {
        Self::new()
    }
}

impl StageEnergyStats {
    /// Creates an empty per-stage energy tracker.
    #[must_use]
    pub fn new() -> Self {
        Self {
            n_samples: 0,
            median: P2Quantile::new(0.5),
            mad: P2Quantile::new(0.5),
        }
    }

    /// Returns `true` if all underlying quantile marker invariants hold.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.median.is_valid() && self.mad.is_valid()
    }

    /// Records a new prediction energy sample.
    pub fn push(&mut self, energy: f32) {
        if !energy.is_finite() {
            return;
        }
        let e = f64::from(energy.max(0.0));
        self.median.push(e);
        let med = self.median.estimate();
        self.mad.push((e - med).abs());
        self.n_samples = self.n_samples.saturating_add(1);
    }

    /// Number of energy observations recorded for this stage.
    #[must_use]
    pub const fn n_samples(&self) -> u64 {
        self.n_samples
    }

    /// Computes robust MAD z-score in `f64` before clamping to `[-10.0, 10.0]` (`0.0` until
    /// `n_samples >= 32`; MAD floored at `0.05`, immune to `f64->f32` overflow NaN).
    #[must_use]
    pub fn z_score(&self, energy: f32) -> f32 {
        if self.n_samples < MIN_STAGE_SAMPLES_FOR_ZSCORE || !energy.is_finite() {
            return 0.0;
        }
        let med = self.median.estimate();
        let mad_raw = self.mad.estimate();
        if !med.is_finite() || !mad_raw.is_finite() {
            return 0.0;
        }
        let mad = mad_raw.max(f64::from(MAD_FLOOR));
        let z = (f64::from(energy) - med) / (1.4826 * mad);
        if z.is_finite() {
            z.clamp(-10.0, 10.0) as f32
        } else {
            0.0
        }
    }
}

// ============================================================================
// LeJEPA World Model
// ============================================================================

#[derive(Deserialize)]
struct LeJepaConfigRaw {
    seed: u64,
    lr: f32,
    weight_decay: f32,
    lambda_sig: f32,
    sigreg_slices: usize,
    batch_size: usize,
    replay_capacity: usize,
    min_replay_to_train: usize,
}

/// Configuration for [`LeJepaWorldModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "LeJepaConfigRaw")]
pub struct LeJepaConfig {
    /// Deterministic PRNG seed for Xavier init, SIGReg slicing, and batch sampling.
    pub seed: u64,
    /// AdamW learning rate (default `1e-3`).
    pub lr: f32,
    /// AdamW weight decay (default `1e-4`).
    pub weight_decay: f32,
    /// SIGReg regularization weight `lambda_sig` (default `0.25` for smooth cold-start isotropy).
    pub lambda_sig: f32,
    /// Number of random unit slices `M` per SIGReg evaluation (default `32`).
    pub sigreg_slices: usize,
    /// Mini-batch size `B` (default `64`).
    pub batch_size: usize,
    /// Replay ring maximum capacity (default `16,384`).
    pub replay_capacity: usize,
    /// Minimum replay buffer entries required before running `online_step` (default `8`).
    pub min_replay_to_train: usize,
}

impl From<LeJepaConfigRaw> for LeJepaConfig {
    fn from(raw: LeJepaConfigRaw) -> Self {
        Self {
            seed: raw.seed,
            lr: raw.lr,
            weight_decay: raw.weight_decay,
            lambda_sig: raw.lambda_sig,
            sigreg_slices: raw.sigreg_slices,
            batch_size: raw.batch_size,
            replay_capacity: raw.replay_capacity,
            min_replay_to_train: raw.min_replay_to_train,
        }
        .sanitized()
    }
}

impl LeJepaConfig {
    /// Returns a sanitized config with bounded hyperparameters and safe allocation dimensions.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let lr = if self.lr.is_finite() && self.lr > 0.0 {
            self.lr.clamp(1e-6, 0.5)
        } else {
            1e-3
        };
        let weight_decay = if self.weight_decay.is_finite() {
            self.weight_decay.clamp(0.0, 0.5)
        } else {
            1e-4
        };
        let lambda_sig = if self.lambda_sig.is_finite() {
            self.lambda_sig.clamp(0.0, 1.0)
        } else {
            0.25
        };
        let sigreg_slices = self.sigreg_slices.clamp(1, 256);
        let batch_size = self.batch_size.clamp(1, 1024);
        let replay_capacity = self.replay_capacity.clamp(1, 131_072);
        let min_replay_to_train = self.min_replay_to_train.clamp(1, replay_capacity);
        Self {
            seed: self.seed,
            lr,
            weight_decay,
            lambda_sig,
            sigreg_slices,
            batch_size,
            replay_capacity,
            min_replay_to_train,
        }
    }
}

impl Default for LeJepaConfig {
    fn default() -> Self {
        Self {
            seed: 0x510D_E570_0001,
            lr: 1e-3,
            weight_decay: 1e-4,
            lambda_sig: 0.25,
            sigreg_slices: 32,
            batch_size: 64,
            replay_capacity: DEFAULT_REPLAY_CAPACITY,
            min_replay_to_train: 8,
        }
    }
}

/// Pure-safe-Rust Tier-1 LeJEPA + SIGReg world model with Native Laya decision heads.
#[derive(Debug, Clone)]
pub struct LeJepaWorldModel {
    cfg: LeJepaConfig,
    rng: ChaCha8Rng,
    encoder: EncoderNet,
    predictor: PredictorNet,
    masked_predictor: PredictorNet,
    heads: LayaHeadsNet,
    replay_slots: Vec<TransitionRecord>,
    replay_write_pos: usize,
    priority_tree: PriorityFenwick,
    total_transitions_observed: u64,
    stage_stats: [StageEnergyStats; NUM_STAGE_CHOICES],
    train_steps: u64,
    /// Optimizer bias-correction counter (reset to `0` on `load_bytes` to avoid stale-moment overshoot).
    adam_step: u64,
    labeled_steps: u64,
    skipped_non_finite_steps: u64,
    scratch: TrainScratch,
}

impl LeJepaWorldModel {
    /// Initializes a deterministic [`LeJepaWorldModel`] with zero external weights and sanitized config.
    #[must_use]
    pub fn new(cfg: LeJepaConfig) -> Self {
        let cfg = cfg.sanitized();
        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        let encoder = EncoderNet::new(&mut rng);
        let predictor = PredictorNet::new(LATENT_DIM + ACTION_DIM, &mut rng);
        let masked_predictor = PredictorNet::new(LATENT_DIM, &mut rng);
        let heads = LayaHeadsNet::new(&mut rng);
        let replay_cap = cfg.replay_capacity;
        let replay_slots = Vec::with_capacity(replay_cap.min(1024));
        let priority_tree = PriorityFenwick::new(replay_cap);
        let stage_stats = std::array::from_fn(|_| StageEnergyStats::new());
        let scratch = TrainScratch::new(cfg.batch_size);
        Self {
            cfg,
            rng,
            encoder,
            predictor,
            masked_predictor,
            heads,
            replay_slots,
            replay_write_pos: 0,
            priority_tree,
            total_transitions_observed: 0,
            stage_stats,
            train_steps: 0,
            adam_step: 0,
            labeled_steps: 0,
            skipped_non_finite_steps: 0,
            scratch,
        }
    }

    /// Total scalar parameters across encoder, predictor, masked predictor, and Laya heads.
    #[must_use]
    pub fn parameter_count(&self) -> usize {
        self.encoder.param_count()
            + self.predictor.param_count()
            + self.masked_predictor.param_count()
            + self.heads.param_count()
    }

    /// Completed online optimization steps.
    #[must_use]
    pub const fn train_steps(&self) -> u64 {
        self.train_steps
    }

    /// Count of steps skipped by the non-finite gradient/weight guardrail.
    #[must_use]
    pub const fn skipped_non_finite_steps(&self) -> u64 {
        self.skipped_non_finite_steps
    }

    /// Current replay ring occupancy.
    #[must_use]
    pub fn replay_len(&self) -> usize {
        self.replay_slots.len()
    }

    /// Monotonic count of all transitions pushed into the replay ring (unaffected by ring wrap).
    #[must_use]
    pub const fn total_transitions_observed(&self) -> u64 {
        self.total_transitions_observed
    }

    /// Cold-start blend weight `w_jepa = min(1.0, train_steps / 200.0)` (`#8 §3.3`).
    #[must_use]
    pub fn cold_start_weight(&self) -> f32 {
        (self.train_steps as f32 / COLD_START_STEPS).clamp(0.0, 1.0)
    }

    /// Sets per-head temperature scalars (clamped to `[0.25, 5.0]`).
    pub fn set_head_temperatures(&mut self, temps: [f32; 4]) {
        for (slot, val) in self.heads.temperatures.iter_mut().zip(temps.iter()) {
            *slot = sanitize_f32(*val).clamp(0.25, 5.0);
        }
    }

    /// Predicts `z_hat_{t+1}` directly from `(z_t, a_t)` without mutating model state.
    #[must_use]
    pub fn predict_latent(
        &self,
        z_t: &[f32; LATENT_DIM],
        a_t: &ActionVector32,
    ) -> [f32; LATENT_DIM] {
        self.predictor.predict_action_single(z_t, &a_t.0)
    }

    /// Evaluates the 4 Native Laya heads on an arbitrary `(z_t, delta_z, energy)` triplet
    /// (used both by `predict_and_score` and by counterfactual MPC rollouts in `mpc.rs`).
    #[must_use]
    pub fn evaluate_heads(
        &self,
        z_t: &[f32; LATENT_DIM],
        delta_z: &[f32; LATENT_DIM],
        energy: f32,
    ) -> LayaHeadOutputs {
        self.heads.forward_single(z_t, delta_z, energy).0
    }

    /// Batched head evaluation for counterfactual MPC rollouts (avoids per-action GEMV overhead).
    pub(crate) fn evaluate_heads_batch(
        &self,
        inputs: &[f32],
        shared_buf: &mut [f32],
        batch: usize,
        out: &mut Vec<LayaHeadOutputs>,
    ) {
        self.heads
            .forward_batch_into(inputs, shared_buf, batch, out);
    }

    /// Samples a mini-batch of encoded `(z_t, a_t, z_next)` tuples from the replay ring for
    /// bootstrapped MPC ensemble training without cloning full replay state unnecessarily.
    pub(crate) fn sample_encoded_transitions(
        &mut self,
        max_batch: usize,
    ) -> (
        Vec<[f32; LATENT_DIM]>,
        Vec<ActionVector32>,
        Vec<[f32; LATENT_DIM]>,
    ) {
        let n = self.replay_slots.len();
        if n == 0 || max_batch == 0 {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        let k = max_batch.min(n);
        let total = self.priority_tree.total();
        let mut z_ts = Vec::with_capacity(k);
        let mut actions = Vec::with_capacity(k);
        let mut z_nexts = Vec::with_capacity(k);
        for _ in 0..k {
            let idx = if total > 0.0 {
                let target = self.rng.gen::<f64>() * total;
                self.priority_tree.sample_index(target, n)
            } else {
                self.rng.gen_range(0..n)
            };
            let tr = &self.replay_slots[idx];
            if let Some(ref x_next) = tr.x_next {
                z_ts.push(self.encoder.forward_single(&tr.x_t.0));
                actions.push(tr.a_t.clone());
                z_nexts.push(self.encoder.forward_single(&x_next.0));
            }
        }
        (z_ts, actions, z_nexts)
    }

    /// Pure read-only scoring without updating stage energy trackers.
    #[must_use]
    pub fn score_readonly(
        &self,
        x_t: &FeatureVector160,
        a_t: &ActionVector32,
        x_next: &FeatureVector160,
        stage_idx: usize,
    ) -> JepaAssessment {
        let z_t = self.encode(x_t);
        let z_hat = self.predict_latent(&z_t, a_t);
        let z_next = self.encode(x_next);
        let mut state_delta = [0.0_f32; LATENT_DIM];
        let mut dist_sq = 0.0_f32;
        let mut norm_sq = 0.0_f32;
        for d in 0..LATENT_DIM {
            let pred_err = z_next[d] - z_hat[d];
            state_delta[d] = z_next[d] - z_t[d];
            dist_sq += pred_err * pred_err;
            norm_sq += z_next[d] * z_next[d];
        }
        let energy = sanitize_f32(dist_sq.sqrt()).max(0.0);
        let stage = stage_idx.min(NUM_STAGE_CHOICES - 1);
        let z_e = sanitize_f32(self.stage_stats[stage].z_score(energy)).clamp(-10.0, 10.0);
        let r_ood = sanitize_f32(norm_sq / LATENT_DIM as f32).max(0.0);
        let w_jepa = self.cold_start_weight();
        let raw_anom = sigmoid_f32(0.8 * (z_e - 2.2) + 1.2 * (r_ood - 1.5));
        let anomaly_prob = sanitize_f32(raw_anom * w_jepa).clamp(0.0, 1.0);
        // Feed state transition `z_next - z_t` plus prediction surprise `energy` so LayaHeadsNet
        // shares the exact same semantic input distribution as counterfactual MPC (`z_bar - z_t`).
        let head_outputs = self.evaluate_heads(&z_t, &state_delta, energy);

        JepaAssessment {
            z_t,
            z_hat_next: z_hat,
            z_next,
            prediction_energy: energy,
            energy_z_score: z_e,
            ood_norm_ratio: r_ood,
            anomaly_prob,
            cold_start_weight: w_jepa,
            head_outputs,
        }
    }

    fn sample_batch_indices_into(&mut self, batch_size: usize) {
        let n = self.replay_slots.len();
        let k = batch_size.min(n);
        self.scratch.batch_indices.clear();
        let total = self.priority_tree.total();
        for _ in 0..k {
            let chosen = if total > 0.0 {
                let target = self.rng.gen::<f64>() * total;
                self.priority_tree.sample_index(target, n)
            } else {
                self.rng.gen_range(0..n)
            };
            self.scratch.batch_indices.push(chosen);
        }
    }

    fn zero_all_grads(&mut self) {
        self.encoder.zero_grad();
        self.predictor.zero_grad();
        self.masked_predictor.zero_grad();
        self.heads.zero_grad();
    }

    fn reset_all_optimizer_states(&mut self) {
        self.encoder.reset_optimizer_state();
        self.predictor.reset_optimizer_state();
        self.masked_predictor.reset_optimizer_state();
        self.heads.reset_optimizer_state();
    }
}

impl LatentWorldModel for LeJepaWorldModel {
    fn encode(&self, x: &FeatureVector160) -> [f32; LATENT_DIM] {
        self.encoder.forward_single(&x.0)
    }

    fn predict_and_score(
        &mut self,
        x_t: &FeatureVector160,
        a_t: &ActionVector32,
        x_next: &FeatureVector160,
        stage_idx: usize,
    ) -> JepaAssessment {
        let assessment = self.score_readonly(x_t, a_t, x_next, stage_idx);
        let stage = stage_idx.min(NUM_STAGE_CHOICES - 1);
        self.stage_stats[stage].push(assessment.prediction_energy);
        assessment
    }

    fn push_transition(&mut self, tr: TransitionRecord) {
        let cap = self.cfg.replay_capacity.max(1);
        let prio = f64::from(sanitize_f32(tr.priority).max(0.1));
        if self.replay_slots.len() < cap {
            let idx = self.replay_slots.len();
            self.replay_slots.push(tr);
            self.priority_tree.set(idx, prio);
        } else {
            let idx = self.replay_write_pos % cap;
            self.replay_slots[idx] = tr;
            self.priority_tree.set(idx, prio);
            self.replay_write_pos = (idx + 1) % cap;
        }
        self.total_transitions_observed = self.total_transitions_observed.saturating_add(1);
    }

    fn online_step(&mut self) -> Option<TrainMetrics> {
        if self.replay_slots.len() < self.cfg.min_replay_to_train.max(1) {
            return None;
        }

        let batch_size = self.cfg.batch_size.max(1).min(self.replay_slots.len());
        self.scratch.ensure_cap(batch_size);
        self.sample_batch_indices_into(batch_size);

        let b = self.scratch.batch_indices.len();
        let inv_b = (b as f32).recip();
        let lambda_sig = sanitize_f32(self.cfg.lambda_sig).clamp(0.0, 0.9);
        let pred_weight = 1.0 - lambda_sig;

        // Partition indices into normal transitions (`x_next.is_some()`) and Day-1 masked snapshots.
        self.scratch.norm_indices.clear();
        self.scratch.mask_indices.clear();
        for i in 0..b {
            let idx = self.scratch.batch_indices[i];
            if self.replay_slots[idx].x_next.is_some() {
                self.scratch.norm_indices.push(idx);
            } else {
                self.scratch.mask_indices.push(idx);
            }
        }
        let b_norm = self.scratch.norm_indices.len();
        let b_mask = self.scratch.mask_indices.len();

        // Pack contiguous batched inputs into pre-allocated scratch (zero per-step allocations).
        for row in 0..b_norm {
            let tr = &self.replay_slots[self.scratch.norm_indices[row]];
            let off = row * STATE_DIM;
            self.scratch.x_ctx[off..off + STATE_DIM].copy_from_slice(&tr.x_t.0);
            if let Some(ref x_next) = tr.x_next {
                self.scratch.x_tgt[off..off + STATE_DIM].copy_from_slice(&x_next.0);
            }
        }
        for m in 0..b_mask {
            let row = b_norm + m;
            let tr = &self.replay_slots[self.scratch.mask_indices[m]];
            let off = row * STATE_DIM;
            self.scratch.x_tgt[off..off + STATE_DIM].copy_from_slice(&tr.x_t.0);
            let dst = &mut self.scratch.x_ctx[off..off + STATE_DIM];
            dst.copy_from_slice(&tr.x_t.0);
            for val in dst.iter_mut() {
                if self.rng.gen::<f32>() < 0.25 {
                    *val = 0.0;
                }
            }
        }

        self.zero_all_grads();

        // 1. Batched Encoder forward on all `b` context states (cached) and `b` stop-grad targets.
        self.encoder.forward_batch_cached(
            &self.scratch.x_ctx,
            &mut self.scratch.z_ctx,
            &mut self.scratch.enc,
            b,
        );
        self.encoder.forward_batch_no_cache(
            &self.scratch.x_tgt,
            &mut self.scratch.z_tgt,
            &mut self.scratch.enc_tgt_a,
            &mut self.scratch.enc_tgt_b,
            &mut self.scratch.enc_tgt_c,
            b,
        );

        self.scratch.dz_ctx[..b * LATENT_DIM].fill(0.0);
        let mut pred_loss_sum = 0.0_f32;
        let mut head_loss_sum = 0.0_f32;
        let mut labeled_in_batch = 0_u64;
        let has_pred_grad = b_norm > 0;
        let has_masked_grad = b_mask > 0;
        let mse_grad_scale = pred_weight * inv_b * (2.0 / LATENT_DIM as f32);

        // 2. Batched Action-Conditioned Predictor forward + backward on `0..b_norm`.
        if has_pred_grad {
            let pred_in_dim = LATENT_DIM + ACTION_DIM;
            for row in 0..b_norm {
                let tr = &self.replay_slots[self.scratch.norm_indices[row]];
                let p_off = row * pred_in_dim;
                let z_off = row * LATENT_DIM;
                self.scratch.pred_in[p_off..p_off + LATENT_DIM]
                    .copy_from_slice(&self.scratch.z_ctx[z_off..z_off + LATENT_DIM]);
                self.scratch.pred_in[p_off + LATENT_DIM..p_off + pred_in_dim]
                    .copy_from_slice(&tr.a_t.0);
            }

            self.predictor.forward_batch_cached(
                &self.scratch.pred_in,
                &mut self.scratch.z_hat,
                &mut self.scratch.pred,
                b_norm,
            );

            for row in 0..b_norm {
                let z_off = row * LATENT_DIM;
                let mut mse = 0.0_f32;
                for d in 0..LATENT_DIM {
                    let err = self.scratch.z_hat[z_off + d] - self.scratch.z_tgt[z_off + d];
                    mse += err * err;
                    self.scratch.d_zhat[z_off + d] = mse_grad_scale * err;
                }
                pred_loss_sum += mse / LATENT_DIM as f32;

                // RLCD head forward + backward on labeled transitions using in-distribution `z_next - z_t`.
                let tr_idx = self.scratch.norm_indices[row];
                if let Some(ref labels) = self.replay_slots[tr_idx].labels {
                    let mut z_t = [0.0_f32; LATENT_DIM];
                    let mut state_delta = [0.0_f32; LATENT_DIM];
                    for d in 0..LATENT_DIM {
                        let zt = self.scratch.z_ctx[z_off + d];
                        z_t[d] = zt;
                        state_delta[d] = self.scratch.z_tgt[z_off + d] - zt;
                    }
                    let energy = mse.sqrt();
                    let (h_out, h_cache) = self.heads.forward_single(&z_t, &state_delta, energy);
                    let mut d_hin = [0.0_f32; HEAD_IN_DIM];
                    let hl = self
                        .heads
                        .backward_labels_single(&h_out, &h_cache, labels, inv_b, &mut d_hin);
                    head_loss_sum += hl;
                    labeled_in_batch += 1;
                    // Stop-grad into encoder until >= 500 labeled updates (`#8 §3.3`).
                    if self.labeled_steps >= 500 {
                        for (dst, &g) in self.scratch.dz_ctx[z_off..z_off + LATENT_DIM]
                            .iter_mut()
                            .zip(d_hin.iter().take(LATENT_DIM))
                        {
                            *dst += 0.25 * g;
                        }
                    }
                }
            }

            self.predictor.backward_batch(
                &self.scratch.pred_in,
                &self.scratch.d_zhat,
                Some(&mut self.scratch.d_pred_in),
                &mut self.scratch.pred,
                b_norm,
            );

            for row in 0..b_norm {
                let p_off = row * pred_in_dim;
                let z_off = row * LATENT_DIM;
                for d in 0..LATENT_DIM {
                    self.scratch.dz_ctx[z_off + d] += self.scratch.d_pred_in[p_off + d];
                }
            }
        }

        // 3. Batched Day-1 Masked Predictor forward + backward on `b_norm..b` (only if present).
        if has_masked_grad {
            let mask_z_off = b_norm * LATENT_DIM;
            self.masked_predictor.forward_batch_cached(
                &self.scratch.z_ctx[mask_z_off..],
                &mut self.scratch.z_hat,
                &mut self.scratch.mask_pred,
                b_mask,
            );

            for m in 0..b_mask {
                let m_off = m * LATENT_DIM;
                let tgt_off = (b_norm + m) * LATENT_DIM;
                let mut mse = 0.0_f32;
                for d in 0..LATENT_DIM {
                    let err = self.scratch.z_hat[m_off + d] - self.scratch.z_tgt[tgt_off + d];
                    mse += err * err;
                    self.scratch.d_zhat[m_off + d] = mse_grad_scale * err;
                }
                pred_loss_sum += mse / LATENT_DIM as f32;
            }

            self.masked_predictor.backward_batch(
                &self.scratch.z_ctx[mask_z_off..],
                &self.scratch.d_zhat,
                Some(&mut self.scratch.d_mask_in),
                &mut self.scratch.mask_pred,
                b_mask,
            );

            for m in 0..b_mask {
                let m_off = m * LATENT_DIM;
                let z_off = (b_norm + m) * LATENT_DIM;
                for d in 0..LATENT_DIM {
                    self.scratch.dz_ctx[z_off + d] += self.scratch.d_mask_in[m_off + d];
                }
            }
        }

        // 4. SIGReg Epps-Pulley regularizer on all `b` encoder embeddings (angle-addition recurrence).
        for row in 0..b {
            let off = row * LATENT_DIM;
            self.scratch.z_ctx_arr[row].copy_from_slice(&self.scratch.z_ctx[off..off + LATENT_DIM]);
        }
        let sigreg_loss = sigreg_loss_and_grad_into(
            &self.scratch.z_ctx_arr[..b],
            &mut self.rng,
            self.cfg.sigreg_slices,
            &mut self.scratch.sig_grads[..b],
            &mut self.scratch.sig_proj[..b],
            &mut self.scratch.sig_sin1[..b],
            &mut self.scratch.sig_cos1[..b],
            &mut self.scratch.sig_sink[..b],
            &mut self.scratch.sig_cosk[..b],
            &mut self.scratch.sig_dproj[..b],
        );

        for row in 0..b {
            let off = row * LATENT_DIM;
            let sg = &self.scratch.sig_grads[row];
            for (dst, &g) in self.scratch.dz_ctx[off..off + LATENT_DIM]
                .iter_mut()
                .zip(sg.iter())
            {
                *dst += lambda_sig * g;
            }
        }

        // 5. Batched Encoder backward (skips unused `dx` on `fc1`).
        self.encoder.backward_batch(
            &self.scratch.x_ctx,
            &self.scratch.dz_ctx,
            &mut self.scratch.enc,
            b,
        );

        let has_head_grad = labeled_in_batch > 0;
        let pred_loss = pred_loss_sum * inv_b;
        let head_loss = head_loss_sum * inv_b;
        let total_loss = pred_weight * pred_loss + lambda_sig * sigreg_loss + head_loss;

        let all_finite = self.encoder.all_grads_finite()
            && (!has_pred_grad || self.predictor.all_grads_finite())
            && (!has_masked_grad || self.masked_predictor.all_grads_finite())
            && (!has_head_grad || self.heads.all_grads_finite());
        let mut norm_sq = self.encoder.grad_norm_sq();
        if has_pred_grad {
            norm_sq += self.predictor.grad_norm_sq();
        }
        if has_masked_grad {
            norm_sq += self.masked_predictor.grad_norm_sq();
        }
        if has_head_grad {
            norm_sq += self.heads.grad_norm_sq();
        }
        let grad_norm = (norm_sq.sqrt()) as f32;

        if !all_finite || !grad_norm.is_finite() || !total_loss.is_finite() {
            self.zero_all_grads();
            self.skipped_non_finite_steps = self.skipped_non_finite_steps.saturating_add(1);
            return Some(TrainMetrics {
                step: self.train_steps,
                total_loss: 0.0,
                pred_loss: 0.0,
                sigreg_loss: 0.0,
                head_loss: 0.0,
                grad_norm: 0.0,
                skipped_non_finite: true,
            });
        }

        let clip_scale = if grad_norm > GLOBAL_GRAD_CLIP {
            GLOBAL_GRAD_CLIP / grad_norm
        } else {
            1.0
        };
        let next_train_step = self.train_steps.saturating_add(1);
        let next_adam_step = self.adam_step.saturating_add(1);

        // Phase 1: pre-validate every active layer's AdamW update before mutating ANY weight/moment.
        let all_updates_finite = self.encoder.validate_adamw_step(
            clip_scale,
            self.cfg.lr,
            self.cfg.weight_decay,
            next_adam_step,
        ) && (!has_pred_grad
            || self.predictor.validate_adamw_step(
                clip_scale,
                self.cfg.lr,
                self.cfg.weight_decay,
                next_adam_step,
            ))
            && (!has_masked_grad
                || self.masked_predictor.validate_adamw_step(
                    clip_scale,
                    self.cfg.lr,
                    self.cfg.weight_decay,
                    next_adam_step,
                ))
            && (!has_head_grad
                || self.heads.validate_adamw_step(
                    clip_scale,
                    self.cfg.lr,
                    self.cfg.weight_decay,
                    next_adam_step,
                ));

        if !all_updates_finite {
            self.zero_all_grads();
            self.skipped_non_finite_steps = self.skipped_non_finite_steps.saturating_add(1);
            return Some(TrainMetrics {
                step: self.train_steps,
                total_loss,
                pred_loss,
                sigreg_loss,
                head_loss,
                grad_norm,
                skipped_non_finite: true,
            });
        }

        // Phase 2: atomic commit across active layers — every layer is guaranteed finite.
        self.encoder.commit_adamw_step(
            clip_scale,
            self.cfg.lr,
            self.cfg.weight_decay,
            next_adam_step,
        );
        if has_pred_grad {
            self.predictor.commit_adamw_step(
                clip_scale,
                self.cfg.lr,
                self.cfg.weight_decay,
                next_adam_step,
            );
        }
        if has_masked_grad {
            self.masked_predictor.commit_adamw_step(
                clip_scale,
                self.cfg.lr,
                self.cfg.weight_decay,
                next_adam_step,
            );
        }
        if has_head_grad {
            self.heads.commit_adamw_step(
                clip_scale,
                self.cfg.lr,
                self.cfg.weight_decay,
                next_adam_step,
            );
        }

        self.train_steps = next_train_step;
        self.adam_step = next_adam_step;
        self.labeled_steps = self.labeled_steps.saturating_add(labeled_in_batch);

        Some(TrainMetrics {
            step: self.train_steps,
            total_loss,
            pred_loss,
            sigreg_loss,
            head_loss,
            grad_norm,
            skipped_non_finite: false,
        })
    }

    fn save_bytes(&self) -> Vec<u8> {
        let mut weights = Vec::with_capacity(self.parameter_count() + 4);
        self.encoder.write_weights(&mut weights);
        self.predictor.write_weights(&mut weights);
        self.masked_predictor.write_weights(&mut weights);
        self.heads.write_weights(&mut weights);

        let stage_json = serde_json::to_vec(&self.stage_stats).unwrap_or_else(|_| {
            let fresh: [StageEnergyStats; NUM_STAGE_CHOICES] =
                std::array::from_fn(|_| StageEnergyStats::new());
            serde_json::to_vec(&fresh).unwrap_or_default()
        });
        let mut buf = Vec::with_capacity(36 + weights.len() * 4 + stage_json.len() + 4);
        buf.extend_from_slice(CHECKPOINT_MAGIC);
        buf.extend_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
        buf.extend_from_slice(&self.train_steps.to_le_bytes());
        buf.extend_from_slice(&self.labeled_steps.to_le_bytes());
        buf.extend_from_slice(&(weights.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(stage_json.len() as u32).to_le_bytes());
        for w in &weights {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        buf.extend_from_slice(&stage_json);
        let crc = crc32_ieee(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        buf
    }

    fn load_bytes(&mut self, bytes: &[u8]) -> Result<(), AiError> {
        if bytes.len() < 40 {
            return Err(AiError::CorruptCheckpoint(
                "checkpoint shorter than 40-byte header+crc".into(),
            ));
        }
        let payload = &bytes[..bytes.len() - 4];
        let expected_crc = read_u32_le(bytes, bytes.len() - 4)?;
        let actual_crc = crc32_ieee(payload);
        if actual_crc != expected_crc {
            return Err(AiError::CorruptCheckpoint(format!(
                "CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            )));
        }
        if &payload[0..8] != CHECKPOINT_MAGIC {
            return Err(AiError::CorruptCheckpoint(
                "invalid checkpoint magic header".into(),
            ));
        }
        let version = read_u32_le(payload, 8)?;
        if version != CHECKPOINT_VERSION {
            return Err(AiError::CorruptCheckpoint(format!(
                "unsupported checkpoint version {version}"
            )));
        }
        let train_steps = read_u64_le(payload, 12)?;
        let labeled_steps = read_u64_le(payload, 20)?;
        let weight_count = read_u32_le(payload, 28)? as usize;
        let stage_json_len = read_u32_le(payload, 32)? as usize;
        if stage_json_len > MAX_STAGE_JSON_BYTES {
            return Err(AiError::CorruptCheckpoint(format!(
                "stage stats JSON length {stage_json_len} exceeds {MAX_STAGE_JSON_BYTES} byte cap"
            )));
        }

        let expected_weight_count = self.parameter_count() + 4;
        if weight_count != expected_weight_count {
            return Err(AiError::CorruptCheckpoint(format!(
                "weight count mismatch: expected {expected_weight_count}, got {weight_count}"
            )));
        }
        let weight_bytes = weight_count
            .checked_mul(4)
            .ok_or_else(|| AiError::CorruptCheckpoint("weight byte count overflow".into()))?;
        let weights_end = 36_usize
            .checked_add(weight_bytes)
            .ok_or_else(|| AiError::CorruptCheckpoint("weights_end offset overflow".into()))?;
        let total_expected = weights_end
            .checked_add(stage_json_len)
            .ok_or_else(|| AiError::CorruptCheckpoint("checkpoint section size overflow".into()))?;
        if total_expected != payload.len() {
            return Err(AiError::CorruptCheckpoint(
                "checkpoint section length mismatch".into(),
            ));
        }

        let mut weights = Vec::with_capacity(weight_count);
        for chunk in payload[36..weights_end].chunks_exact(4) {
            let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !val.is_finite() || val.abs() > MAX_CHECKPOINT_WEIGHT_ABS {
                return Err(AiError::CorruptCheckpoint(
                    "non-finite or out-of-range float weight inside checkpoint".into(),
                ));
            }
            weights.push(val);
        }

        let stage_stats: [StageEnergyStats; NUM_STAGE_CHOICES] =
            serde_json::from_slice(&payload[weights_end..]).map_err(|e| {
                AiError::CorruptCheckpoint(format!("invalid stage stats json: {e}"))
            })?;
        if !stage_stats.iter().all(StageEnergyStats::is_valid) {
            return Err(AiError::CorruptCheckpoint(
                "corrupt P2Quantile invariants inside stage stats".into(),
            ));
        }

        let mut cursor = 0_usize;
        self.encoder.read_weights(&weights, &mut cursor)?;
        self.predictor.read_weights(&weights, &mut cursor)?;
        self.masked_predictor.read_weights(&weights, &mut cursor)?;
        self.heads.read_weights(&weights, &mut cursor)?;
        // Reset AdamW moments and bias-correction step cleanly so reloaded weights never suffer
        // stale-moment pollution or high-step bias-correction overshoot on the first update.
        self.reset_all_optimizer_states();
        self.zero_all_grads();
        self.adam_step = 0;
        self.stage_stats = stage_stats;
        self.train_steps = train_steps;
        self.labeled_steps = labeled_steps;
        Ok(())
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, AiError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| AiError::CorruptCheckpoint("truncated u32 field in checkpoint".into()))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| AiError::CorruptCheckpoint("invalid u32 slice in checkpoint".into()))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Result<u64, AiError> {
    let slice = bytes
        .get(offset..offset + 8)
        .ok_or_else(|| AiError::CorruptCheckpoint("truncated u64 field in checkpoint".into()))?;
    let arr: [u8; 8] = slice
        .try_into()
        .map_err(|_| AiError::CorruptCheckpoint("invalid u64 slice in checkpoint".into()))?;
    Ok(u64::from_le_bytes(arr))
}

/// Compile-time 256-entry IEEE 802.3 CRC32 (`0xEDB88320`) lookup table.
const CRC32_IEEE_LUT: [u32; 256] = {
    let mut table = [0_u32; 256];
    let mut i = 0_usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0_usize;
        while j < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320_u32 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            j += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// Pure-safe-Rust IEEE 802.3 CRC32 (`0xEDB88320`) used for weight checkpoint integrity.
#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in bytes {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = CRC32_IEEE_LUT[idx] ^ (crc >> 8);
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::{FeatureEncoder, ALL_PROBE_ACTIONS};
    use lodestone_core::ProbeAction;

    fn synthetic_state(seed: u64, shift: f32) -> FeatureVector160 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut arr = [0.0_f32; STATE_DIM];
        for v in &mut arr {
            *v = rng.gen_range(-1.0..1.0) + shift;
        }
        FeatureVector160(arr)
    }

    #[test]
    fn sigreg_analytical_gradient_matches_finite_differences() {
        let mut rng_base = ChaCha8Rng::seed_from_u64(999);
        let mut embs = vec![[0.0_f32; LATENT_DIM]; 8];
        for row in &mut embs {
            for v in row.iter_mut() {
                *v = rng_base.gen_range(-1.5..1.5);
            }
        }
        let mut rng1 = ChaCha8Rng::seed_from_u64(12345);
        let (loss0, grads) = sigreg_loss_and_grad(&embs, &mut rng1, 8);
        assert!(loss0.is_finite() && loss0 >= 0.0);

        let eps = 1e-3_f32;
        for &(i, d) in &[(0, 0), (3, 17), (7, 63)] {
            let mut plus = embs.clone();
            plus[i][d] += eps;
            let mut minus = embs.clone();
            minus[i][d] -= eps;
            let (lp, _) = sigreg_loss_and_grad(&plus, &mut ChaCha8Rng::seed_from_u64(12345), 8);
            let (lm, _) = sigreg_loss_and_grad(&minus, &mut ChaCha8Rng::seed_from_u64(12345), 8);
            let fd = (lp - lm) / (2.0 * eps);
            let ana = grads[i][d];
            assert!(
                (fd - ana).abs() < 2e-3,
                "SIGReg grad mismatch at ({i},{d}): fd={fd}, ana={ana}"
            );
        }
    }

    #[test]
    fn encoder_predictor_and_heads_analytical_gradients_match_finite_differences() {
        let mut rng = ChaCha8Rng::seed_from_u64(2027);
        let mut enc = EncoderNet::new(&mut rng);
        let mut pred = PredictorNet::new(LATENT_DIM + ACTION_DIM, &mut rng);
        let mut heads = LayaHeadsNet::new(&mut rng);
        heads.temperatures = [1.4, 0.8, 1.9, 0.7];

        // 1. EncoderNet (including fc1, ln1, ResBlock, skip, fc_out) batched gradient check
        let batch = 4_usize;
        let mut x = vec![0.0_f32; batch * STATE_DIM];
        for v in &mut x {
            *v = rng.gen_range(-1.2..1.2);
        }
        let mut target = vec![0.0_f32; batch * LATENT_DIM];
        for v in &mut target {
            *v = rng.gen_range(-1.0..1.0);
        }
        let mut sc = EncoderBatchScratch::new(batch);
        let mut z = vec![0.0_f32; batch * LATENT_DIM];
        enc.forward_batch_cached(&x, &mut z, &mut sc, batch);
        let mut dz = vec![0.0_f32; batch * LATENT_DIM];
        for i in 0..batch * LATENT_DIM {
            dz[i] = 2.0 * (z[i] - target[i]) / (batch * LATENT_DIM) as f32;
        }
        enc.zero_grad();
        enc.backward_batch(&x, &dz, &mut sc, batch);

        let eval_enc_loss = |net: &EncoderNet| -> f32 {
            let mut z_tmp = vec![0.0_f32; batch * LATENT_DIM];
            let mut a = vec![0.0_f32; batch * HIDDEN_DIM];
            let mut b_buf = vec![0.0_f32; batch * HIDDEN_DIM];
            let mut c_buf = vec![0.0_f32; batch * HIDDEN_DIM];
            net.forward_batch_no_cache(&x, &mut z_tmp, &mut a, &mut b_buf, &mut c_buf, batch);
            let s: f32 = z_tmp
                .iter()
                .zip(target.iter())
                .map(|(zv, tv)| (zv - tv) * (zv - tv))
                .sum();
            s / (batch * LATENT_DIM) as f32
        };

        let eps = 2e-3_f32;
        // Probe fc1, ln1, res_fc1, res_ln2, fc_out weights/gammas!
        let checks: [(&str, f32, f32); 5] = [
            {
                let ana = enc.fc1.dw[17];
                let orig = enc.fc1.w[17];
                enc.fc1.w[17] = orig + eps;
                let lp = eval_enc_loss(&enc);
                enc.fc1.w[17] = orig - eps;
                let lm = eval_enc_loss(&enc);
                enc.fc1.w[17] = orig;
                ("enc.fc1.w[17]", (lp - lm) / (2.0 * eps), ana)
            },
            {
                let ana = enc.ln1.dgamma[9];
                let orig = enc.ln1.gamma[9];
                enc.ln1.gamma[9] = orig + eps;
                let lp = eval_enc_loss(&enc);
                enc.ln1.gamma[9] = orig - eps;
                let lm = eval_enc_loss(&enc);
                enc.ln1.gamma[9] = orig;
                ("enc.ln1.gamma[9]", (lp - lm) / (2.0 * eps), ana)
            },
            {
                let ana = enc.res_fc1.dw[33];
                let orig = enc.res_fc1.w[33];
                enc.res_fc1.w[33] = orig + eps;
                let lp = eval_enc_loss(&enc);
                enc.res_fc1.w[33] = orig - eps;
                let lm = eval_enc_loss(&enc);
                enc.res_fc1.w[33] = orig;
                ("enc.res_fc1.w[33]", (lp - lm) / (2.0 * eps), ana)
            },
            {
                let ana = enc.res_ln2.dgamma[5];
                let orig = enc.res_ln2.gamma[5];
                enc.res_ln2.gamma[5] = orig + eps;
                let lp = eval_enc_loss(&enc);
                enc.res_ln2.gamma[5] = orig - eps;
                let lm = eval_enc_loss(&enc);
                enc.res_ln2.gamma[5] = orig;
                ("enc.res_ln2.gamma[5]", (lp - lm) / (2.0 * eps), ana)
            },
            {
                let ana = enc.fc_out.dw[11];
                let orig = enc.fc_out.w[11];
                enc.fc_out.w[11] = orig + eps;
                let lp = eval_enc_loss(&enc);
                enc.fc_out.w[11] = orig - eps;
                let lm = eval_enc_loss(&enc);
                enc.fc_out.w[11] = orig;
                ("enc.fc_out.w[11]", (lp - lm) / (2.0 * eps), ana)
            },
        ];
        for (name, fd, ana) in checks {
            assert!(
                (fd - ana).abs() < 3e-3,
                "{name} grad mismatch: fd={fd}, ana={ana}"
            );
        }

        // Verify single-sample forward matches batched forward bit-closely!
        let mut x0 = [0.0_f32; STATE_DIM];
        x0.copy_from_slice(&x[..STATE_DIM]);
        let z0_single = enc.forward_single(&x0);
        for d in 0..LATENT_DIM {
            assert!(
                (z0_single[d] - z[d]).abs() < 1e-5,
                "single vs batch encoder mismatch at d={d}"
            );
        }

        // 2. PredictorNet batched gradient check
        let pin_dim = LATENT_DIM + ACTION_DIM;
        let mut pin = vec![0.0_f32; batch * pin_dim];
        for v in &mut pin {
            *v = rng.gen_range(-1.0..1.0);
        }
        let mut psc = PredictorBatchScratch::new(batch);
        let mut pout = vec![0.0_f32; batch * LATENT_DIM];
        pred.forward_batch_cached(&pin, &mut pout, &mut psc, batch);
        let mut dpout = vec![0.0_f32; batch * LATENT_DIM];
        for i in 0..batch * LATENT_DIM {
            dpout[i] = 2.0 * (pout[i] - target[i]) / (batch * LATENT_DIM) as f32;
        }
        let mut dpin = vec![0.0_f32; batch * pin_dim];
        pred.zero_grad();
        pred.backward_batch(&pin, &dpout, Some(&mut dpin), &mut psc, batch);

        let eval_pred_loss = |pnet: &PredictorNet, inp: &[f32]| -> f32 {
            let mut o = vec![0.0_f32; batch * LATENT_DIM];
            let mut a = vec![0.0_f32; batch * HIDDEN_DIM];
            let mut b_buf = vec![0.0_f32; batch * HIDDEN_DIM];
            pnet.forward_batch_no_cache(inp, &mut o, &mut a, &mut b_buf, batch);
            let s: f32 = o
                .iter()
                .zip(target.iter())
                .map(|(ov, tv)| (ov - tv) * (ov - tv))
                .sum();
            s / (batch * LATENT_DIM) as f32
        };
        let mut pin_p = pin.clone();
        pin_p[3] += eps;
        let mut pin_m = pin.clone();
        pin_m[3] -= eps;
        let fd_pin = (eval_pred_loss(&pred, &pin_p) - eval_pred_loss(&pred, &pin_m)) / (2.0 * eps);
        assert!(
            (fd_pin - dpin[3]).abs() < 3e-3,
            "pred input grad mismatch: fd={fd_pin}, ana={}",
            dpin[3]
        );

        // 3. LayaHeadsNet gradient check across all 4 heads (with non-unit temperatures)
        let z_t = [0.3_f32; LATENT_DIM];
        let dz_h = [-0.2_f32; LATENT_DIM];
        let labels = HeadLabels {
            is_high_value_anomaly: Some(true),
            is_likely_fp_or_waf_noise: Some(false),
            next_stage_choice: Some(5),
            severity_ordinal: Some(3),
        };
        let (ho, hc) = heads.forward_single(&z_t, &dz_h, 0.75);
        let mut d_hin = [0.0_f32; HEAD_IN_DIM];
        heads.zero_grad();
        let _ = heads.backward_labels_single(&ho, &hc, &labels, 1.0, &mut d_hin);

        let eval_head_loss = |hn: &LayaHeadsNet| -> f32 {
            let (o, _) = hn.forward_single(&z_t, &dz_h, 0.75);
            let p0 = o.p_high_value_anomaly.clamp(1e-6, 1.0 - 1e-6);
            let p1 = o.p_likely_fp_or_waf_noise.clamp(1e-6, 1.0 - 1e-6);
            let l0 = -p0.ln() + 0.5 * (p0 - 1.0).powi(2);
            let l1 = -(1.0 - p1).ln() + 0.5 * p1.powi(2);
            let (l2, _) = ce_brier_multiclass_fixed(&o.next_stage_probs, 5, 1.0, 1.0);
            let (l3, _) = ce_brier_multiclass_fixed(&o.severity_probs, 3, 1.0, 1.0);
            l0 + l1 + l2 + l3
        };
        let ana_sh = heads.shared.dw[21];
        let orig_sh = heads.shared.w[21];
        heads.shared.w[21] = orig_sh + eps;
        let lp = eval_head_loss(&heads);
        heads.shared.w[21] = orig_sh - eps;
        let lm = eval_head_loss(&heads);
        heads.shared.w[21] = orig_sh;
        let fd_sh = (lp - lm) / (2.0 * eps);
        assert!(
            (fd_sh - ana_sh).abs() < 4e-3,
            "heads.shared.w[21] grad mismatch: fd={fd_sh}, ana={ana_sh}"
        );
    }

    #[test]
    fn lejepa_training_reduces_prediction_energy_and_keeps_finite_grads() {
        let cfg = LeJepaConfig {
            seed: 42,
            lr: 3e-3,
            batch_size: 16,
            sigreg_slices: 16,
            min_replay_to_train: 8,
            ..LeJepaConfig::default()
        };
        let mut wm = LeJepaWorldModel::new(cfg);
        assert!(wm.parameter_count() > 90_000 && wm.parameter_count() < 120_000);

        let a_http = FeatureEncoder::encode_probe_action(ProbeAction::HttpFingerprint);
        let x0 = synthetic_state(10, 0.0);
        let x1 = synthetic_state(20, 0.5);

        for k in 0..32 {
            let mut x_t = x0.clone();
            let mut x_next = x1.clone();
            x_t.0[0] += (k as f32) * 0.005;
            x_next.0[0] += (k as f32) * 0.005;
            wm.push_transition(TransitionRecord {
                x_t,
                a_t: a_http.clone(),
                x_next: Some(x_next),
                stage_idx: 4,
                priority: 1.0,
                labels: Some(HeadLabels {
                    is_high_value_anomaly: Some(k % 2 == 0),
                    is_likely_fp_or_waf_noise: Some(k % 2 == 1),
                    next_stage_choice: Some(3),
                    severity_ordinal: Some(2),
                }),
            });
        }
        // Also push Day-1 masked snapshots (`x_next: None`)
        wm.push_transition(TransitionRecord {
            x_t: x0.clone(),
            a_t: a_http.clone(),
            x_next: None,
            stage_idx: 0,
            priority: 1.0,
            labels: None,
        });

        let initial_energy = wm.score_readonly(&x0, &a_http, &x1, 4).prediction_energy;
        let mut last_metrics = None;
        for _ in 0..40 {
            let m = wm.online_step().expect("train step");
            assert!(!m.skipped_non_finite);
            assert!(m.total_loss.is_finite());
            assert!(m.grad_norm.is_finite());
            last_metrics = Some(m);
        }
        assert_eq!(last_metrics.expect("metrics").step, 40);
        let final_energy = wm.score_readonly(&x0, &a_http, &x1, 4).prediction_energy;
        assert!(
            final_energy < initial_energy,
            "expected energy drop: initial={initial_energy}, final={final_energy}"
        );
    }

    #[test]
    fn sigreg_prevents_representation_collapse_over_200_online_steps() {
        let cfg = LeJepaConfig {
            seed: 99,
            batch_size: 32,
            sigreg_slices: 16,
            min_replay_to_train: 16,
            ..LeJepaConfig::default()
        };
        let mut wm = LeJepaWorldModel::new(cfg);
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let mut states = Vec::with_capacity(64);
        for _ in 0..64 {
            let mut arr = [0.0_f32; STATE_DIM];
            for (d, slot) in arr.iter_mut().enumerate() {
                *slot = if d < 24 {
                    rng.gen_range(-2.0..2.0)
                } else {
                    rng.gen_range(-0.1..0.1)
                };
            }
            states.push(FeatureVector160(arr));
        }
        for (i, st) in states.iter().enumerate() {
            let action = FeatureEncoder::encode_probe_action(ALL_PROBE_ACTIONS[i % 12]);
            wm.push_transition(TransitionRecord {
                x_t: st.clone(),
                a_t: action,
                x_next: Some(st.clone()), // Adversarial identity transition!
                stage_idx: i % NUM_STAGE_CHOICES,
                priority: 1.0,
                labels: None,
            });
        }
        for _ in 0..200 {
            let m = wm.online_step().expect("step");
            assert!(!m.skipped_non_finite);
        }
        let zs: Vec<[f32; LATENT_DIM]> = states.iter().map(|x| wm.encode(x)).collect();
        let n = zs.len() as f64;
        let mut sq_norm_avg = 0.0_f64;
        let mut mean = [0.0_f64; LATENT_DIM];
        for z in &zs {
            for d in 0..LATENT_DIM {
                mean[d] += f64::from(z[d]) / n;
                sq_norm_avg += (f64::from(z[d]) * f64::from(z[d])) / (LATENT_DIM as f64 * n);
            }
        }
        let mut avg_var = 0.0_f64;
        for d in 0..LATENT_DIM {
            let v: f64 = zs
                .iter()
                .map(|z| (f64::from(z[d]) - mean[d]).powi(2))
                .sum::<f64>()
                / (n - 1.0);
            avg_var += v / LATENT_DIM as f64;
        }
        assert!(
            (0.4..=2.2).contains(&sq_norm_avg),
            "latent norm collapsed or exploded: ||z||^2/d={sq_norm_avg}"
        );
        assert!(
            avg_var > 0.35,
            "representation variance collapsed: avg_var={avg_var}"
        );
    }

    #[test]
    fn day1_masked_snapshots_and_labeled_unfreeze_at_500_work_cleanly() {
        let cfg = LeJepaConfig {
            seed: 17,
            batch_size: 8,
            sigreg_slices: 8,
            min_replay_to_train: 4,
            ..LeJepaConfig::default()
        };
        let mut wm = LeJepaWorldModel::new(cfg);
        let a = FeatureEncoder::encode_probe_action(ProbeAction::PassiveInspect);
        for k in 0..8 {
            wm.push_transition(TransitionRecord {
                x_t: synthetic_state(100 + k, 0.2),
                a_t: a.clone(),
                x_next: None,
                stage_idx: 0,
                priority: 1.5,
                labels: None,
            });
        }
        let m_mask = wm.online_step().expect("masked step");
        assert!(!m_mask.skipped_non_finite);
        assert!(m_mask.pred_loss.is_finite());

        // Exercise labeled_steps >= 500 unfreeze branch into encoder.
        wm.labeled_steps = 500;
        for k in 0..8 {
            wm.push_transition(TransitionRecord {
                x_t: synthetic_state(200 + k, 0.0),
                a_t: a.clone(),
                x_next: Some(synthetic_state(300 + k, 0.4)),
                stage_idx: 3,
                priority: 2.0,
                labels: Some(HeadLabels {
                    is_high_value_anomaly: Some(true),
                    is_likely_fp_or_waf_noise: Some(false),
                    next_stage_choice: Some(2),
                    severity_ordinal: Some(4),
                }),
            });
        }
        let m_lbl = wm.online_step().expect("labeled step");
        assert!(!m_lbl.skipped_non_finite);
        assert!(m_lbl.head_loss > 0.0);
    }

    #[test]
    fn cold_start_ramp_and_stage_sample_floor_enforce_tier0_parity() {
        let mut wm = LeJepaWorldModel::new(LeJepaConfig::default());
        let x0 = synthetic_state(1, 0.0);
        let x1 = synthetic_state(2, 1.0);
        let a = FeatureEncoder::encode_probe_action(ProbeAction::AuthzDiffCheck);

        let a0 = wm.predict_and_score(&x0, &a, &x1, 4);
        assert_eq!(a0.cold_start_weight, 0.0);
        assert_eq!(a0.anomaly_prob, 0.0);
        assert_eq!(a0.energy_z_score, 0.0);

        for _ in 0..30 {
            let a_i = wm.predict_and_score(&x0, &a, &x1, 4);
            assert_eq!(a_i.energy_z_score, 0.0);
        }
        let _ = wm.predict_and_score(&x0, &a, &x1, 4);
        let a33 = wm.predict_and_score(&x0, &a, &synthetic_state(99, 4.0), 4);
        assert!(a33.energy_z_score.is_finite());
    }

    #[test]
    fn p2_quantile_corrupt_json_and_nan_never_panic() {
        let mut q_nan = P2Quantile::new(f64::NAN);
        assert!(q_nan.is_valid());
        q_nan.push(f64::NAN);
        q_nan.push(1.0);
        assert!((q_nan.estimate() - 1.0).abs() < 1e-12);

        // Crafted corrupt P2Quantile JSON with count=1, init=[], p=99.0, equal n=[1,1,1,1,1]
        let corrupt: P2Quantile = serde_json::from_str(
            r#"{"p":99.0,"count":1,"init":[],"q":[0,0,0,0,0],"n":[1,1,1,1,1],"np":[1,2,3,4,5],"dn":[0,0.25,0.5,0.75,1]}"#,
        )
        .expect("deserialize corrupt");
        assert!(!corrupt.is_valid());
        assert_eq!(corrupt.estimate(), 0.0); // never panics!
        assert_eq!(corrupt.parabolic(2, 1.0), 0.0);
        assert_eq!(corrupt.linear(2, 1), 0.0);
    }

    #[test]
    fn crc32_checkpoint_roundtrip_and_full_adversarial_rejection_matrix() {
        let wm = LeJepaWorldModel::new(LeJepaConfig::default());
        let x = synthetic_state(7, 0.0);
        let z_before = wm.encode(&x);
        let bytes = wm.save_bytes();

        let mut wm2 = LeJepaWorldModel::new(LeJepaConfig {
            seed: 99999,
            ..LeJepaConfig::default()
        });
        assert_ne!(wm2.encode(&x), z_before);
        wm2.load_bytes(&bytes).expect("valid checkpoint loads");
        assert_eq!(wm2.encode(&x), z_before);

        // 1. Truncated checkpoint
        assert!(matches!(
            wm2.load_bytes(&bytes[..20]),
            Err(AiError::CorruptCheckpoint(_))
        ));

        // 2. 1-bit flip -> CRC32 failure
        let mut tampered = bytes.clone();
        tampered[42] ^= 0x01;
        assert!(matches!(
            wm2.load_bytes(&tampered),
            Err(AiError::CorruptCheckpoint(_))
        ));

        let payload_len = bytes.len() - 4;
        let resign = |buf: &mut [u8]| {
            let crc = crc32_ieee(&buf[..buf.len() - 4]);
            let end = buf.len() - 4;
            buf[end..].copy_from_slice(&crc.to_le_bytes());
        };

        // 3. Bad magic with valid CRC32
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        resign(&mut bad_magic);
        assert!(matches!(
            wm2.load_bytes(&bad_magic),
            Err(AiError::CorruptCheckpoint(_))
        ));

        // 4. Unsupported version with valid CRC32
        let mut bad_ver = bytes.clone();
        bad_ver[8..12].copy_from_slice(&99_u32.to_le_bytes());
        resign(&mut bad_ver);
        assert!(matches!(
            wm2.load_bytes(&bad_ver),
            Err(AiError::CorruptCheckpoint(_))
        ));

        // 5. NaN weight with valid CRC32
        let mut nan_w = bytes.clone();
        nan_w[36..40].copy_from_slice(&f32::NAN.to_le_bytes());
        resign(&mut nan_w);
        assert!(matches!(
            wm2.load_bytes(&nan_w),
            Err(AiError::CorruptCheckpoint(_))
        ));

        // 6. Corrupt P2Quantile invariants inside stage_stats JSON with valid CRC32 -> REJECTED!
        let weights_end = 36 + (wm.parameter_count() + 4) * 4;
        let bad_stage_json = serde_json::to_vec(&vec![
            serde_json::json!({
                "n_samples": 1,
                "median": {"p":99.0,"count":1,"init":[],"q":[0,0,0,0,0],"n":[1,1,1,1,1],"np":[1,2,3,4,5],"dn":[0,0.25,0.5,0.75,1]},
                "mad": {"p":0.5,"count":0,"init":[],"q":[0,0,0,0,0],"n":[1,2,3,4,5],"np":[1,2,3,4,5],"dn":[0,0.25,0.5,0.75,1]}
            });
            NUM_STAGE_CHOICES
        ])
        .expect("json");
        let mut bad_p2 = Vec::with_capacity(weights_end + bad_stage_json.len() + 4);
        bad_p2.extend_from_slice(&bytes[..32]);
        bad_p2.extend_from_slice(&(bad_stage_json.len() as u32).to_le_bytes());
        bad_p2.extend_from_slice(&bytes[36..weights_end]);
        bad_p2.extend_from_slice(&bad_stage_json);
        let crc_p2 = crc32_ieee(&bad_p2);
        bad_p2.extend_from_slice(&crc_p2.to_le_bytes());
        assert!(matches!(
            wm2.load_bytes(&bad_p2),
            Err(AiError::CorruptCheckpoint(_))
        ));

        // 7. Huge train_steps = u64::MAX - 1 loads safely AND AdamW keeps training without i32 wraparound!
        let mut huge_step = bytes.clone();
        huge_step[12..20].copy_from_slice(&(u64::MAX - 1).to_le_bytes());
        resign(&mut huge_step);
        let _ = payload_len;
        wm2.load_bytes(&huge_step).expect("load huge train_steps");
        let a = FeatureEncoder::encode_probe_action(ProbeAction::HttpFingerprint);
        for _ in 0..8 {
            wm2.push_transition(TransitionRecord {
                x_t: x.clone(),
                a_t: a.clone(),
                x_next: Some(x.clone()),
                stage_idx: 0,
                priority: 1.0,
                labels: None,
            });
        }
        let m = wm2.online_step().expect("step after huge train_steps");
        assert!(!m.skipped_non_finite);
        assert_eq!(wm2.adam_step, 1);
    }

    #[test]
    fn adamw_non_finite_in_late_layer_rolls_back_atomically_with_zero_mutation() {
        let cfg = LeJepaConfig {
            seed: 123,
            batch_size: 8,
            sigreg_slices: 8,
            min_replay_to_train: 8,
            ..LeJepaConfig::default()
        };
        let mut wm = LeJepaWorldModel::new(cfg);
        let a = FeatureEncoder::encode_probe_action(ProbeAction::HttpFingerprint);
        let x0 = synthetic_state(11, 0.0);
        let x1 = synthetic_state(22, 0.5);
        for _ in 0..8 {
            wm.push_transition(TransitionRecord {
                x_t: x0.clone(),
                a_t: a.clone(),
                x_next: Some(x1.clone()),
                stage_idx: 4,
                priority: 1.0,
                labels: Some(HeadLabels {
                    is_high_value_anomaly: Some(true),
                    is_likely_fp_or_waf_noise: Some(false),
                    next_stage_choice: Some(2),
                    severity_ordinal: Some(3),
                }),
            });
        }

        let m1 = wm.online_step().expect("healthy step");
        assert!(!m1.skipped_non_finite);
        assert_eq!(wm.train_steps(), 1);

        // Poison the VERY LAST layer's second moment (`heads.head_severity.vb[0] = f32::MAX`)
        // so forward/backward remain finite while `v * inv_bc2` overflows to Inf in Phase 1.
        wm.heads.head_severity.vb[0] = f32::MAX;
        let checkpoint_before = wm.save_bytes();
        let enc_mw_before = wm.encoder.fc1.mw.clone();
        let pred_mw_before = wm.predictor.fc1.mw.clone();

        let m2 = wm.online_step().expect("aborted step");
        assert!(m2.skipped_non_finite);
        assert_eq!(wm.train_steps(), 1);
        assert_eq!(wm.skipped_non_finite_steps(), 1);
        assert_eq!(wm.save_bytes(), checkpoint_before);
        assert_eq!(wm.encoder.fc1.mw, enc_mw_before);
        assert_eq!(wm.predictor.fc1.mw, pred_mw_before);
    }

    #[test]
    fn fenwick_priority_sampler_handles_ring_wrap_and_high_priority_bias() {
        let cfg = LeJepaConfig {
            seed: 7,
            replay_capacity: 16,
            batch_size: 8,
            min_replay_to_train: 4,
            ..LeJepaConfig::default()
        };
        let mut wm = LeJepaWorldModel::new(cfg);
        let a = FeatureEncoder::encode_probe_action(ProbeAction::HttpFingerprint);
        for i in 0..40_u64 {
            wm.push_transition(TransitionRecord {
                x_t: synthetic_state(i, 0.0),
                a_t: a.clone(),
                x_next: Some(synthetic_state(i + 1, 0.1)),
                stage_idx: 1,
                priority: if i == 39 { 100.0 } else { 0.1 },
                labels: None,
            });
        }
        assert_eq!(wm.replay_len(), 16);
        assert_eq!(wm.total_transitions_observed(), 40);
        let hot_slot = 39 % 16;
        let mut hits = 0_usize;
        for _ in 0..200 {
            wm.sample_batch_indices_into(1);
            if wm.scratch.batch_indices[0] == hot_slot {
                hits += 1;
            }
        }
        assert!(
            hits > 150,
            "high-priority slot expected >150/200, got {hits}"
        );
    }

    #[test]
    fn lejepa_hardening_p2_i64_overflow_f64_zscore_stage_json_cap_and_config_sanitization() {
        // #273 #12: Crafted CRC32-valid checkpoint with i64::MIN / i64::MAX P2Quantile markers rejected!
        let bad_p2 = P2Quantile {
            p: 0.5,
            count: 5,
            init: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            q: [1.0, 2.0, 3.0, 4.0, 5.0],
            n: [i64::MIN, 2, 3, 4, i64::MAX],
            np: [1.0, -10.0, 3.0, 100.0, 5.0],
            dn: [0.0, 0.25, 0.5, 0.75, 1.0],
        };
        assert!(!bad_p2.is_valid());
        // Direct push on extreme markers also uses i128 and never panics!
        let mut p2_extreme = bad_p2;
        p2_extreme.push(2.5);
        assert!(p2_extreme.estimate().is_finite());

        // Non-monotone q or out-of-range markers rejected by is_valid().
        let mut non_mono_q = P2Quantile::new(0.5);
        for v in [1.0, 2.0, 3.0, 4.0, 5.0] {
            non_mono_q.push(v);
        }
        assert!(non_mono_q.is_valid());
        non_mono_q.q[2] = 100.0;
        assert!(!non_mono_q.is_valid());

        // #273 #31: f64->f32 overflow in StageEnergyStats::z_score stays finite in [-10, 10]!
        let mut huge_stage = StageEnergyStats::new();
        huge_stage.n_samples = 64;
        huge_stage.median.count = 64;
        huge_stage.median.init = vec![1e100; 5];
        huge_stage.median.q = [1e100; 5];
        huge_stage.mad.count = 64;
        huge_stage.mad.init = vec![1e100; 5];
        huge_stage.mad.q = [1e100; 5];
        let z = huge_stage.z_score(1.5);
        assert!(z.is_finite() && (-10.0..=10.0).contains(&z));

        // #273 #31: Oversized stage_json_len (> 64 KiB) and out-of-range weight (1e38) rejected even with valid CRC32!
        let wm = LeJepaWorldModel::new(LeJepaConfig::default());
        let valid = wm.save_bytes();
        let weights_end = 36 + (wm.parameter_count() + 4) * 4;
        let oversized_json = vec![b' '; MAX_STAGE_JSON_BYTES + 16];
        let mut oversized_ckpt = Vec::with_capacity(weights_end + oversized_json.len() + 4);
        oversized_ckpt.extend_from_slice(&valid[..32]);
        oversized_ckpt.extend_from_slice(&(oversized_json.len() as u32).to_le_bytes());
        oversized_ckpt.extend_from_slice(&valid[36..weights_end]);
        oversized_ckpt.extend_from_slice(&oversized_json);
        let crc = crc32_ieee(&oversized_ckpt);
        oversized_ckpt.extend_from_slice(&crc.to_le_bytes());
        let mut target = LeJepaWorldModel::new(LeJepaConfig::default());
        assert!(matches!(
            target.load_bytes(&oversized_ckpt),
            Err(AiError::CorruptCheckpoint(_))
        ));

        let mut huge_weight_ckpt = valid.clone();
        huge_weight_ckpt[40..44].copy_from_slice(&1e38_f32.to_le_bytes());
        let end = huge_weight_ckpt.len() - 4;
        let w_crc = crc32_ieee(&huge_weight_ckpt[..end]);
        huge_weight_ckpt[end..].copy_from_slice(&w_crc.to_le_bytes());
        assert!(matches!(
            target.load_bytes(&huge_weight_ckpt),
            Err(AiError::CorruptCheckpoint(_))
        ));

        // #273 #31: Adversarial LeJepaConfig with usize::MAX / NaN sanitizes safely on deser & new().
        let adv_cfg = LeJepaConfig {
            seed: 42,
            lr: f32::NAN,
            weight_decay: f32::INFINITY,
            lambda_sig: -5.0,
            sigreg_slices: usize::MAX,
            batch_size: usize::MAX,
            replay_capacity: usize::MAX,
            min_replay_to_train: usize::MAX,
        };
        let safe_cfg = adv_cfg.clone().sanitized();
        assert!(safe_cfg.lr.is_finite() && safe_cfg.lr > 0.0);
        assert!(safe_cfg.batch_size <= 1024);
        assert!(safe_cfg.replay_capacity <= 131_072);
        let _wm_safe = LeJepaWorldModel::new(adv_cfg);

        // #275 #22: JepaAssessment serde roundtrip with stack-allocated [f32; 64] arrays.
        let assess = wm.score_readonly(
            &synthetic_state(1, 0.0),
            &FeatureEncoder::encode_probe_action(ProbeAction::HttpFingerprint),
            &synthetic_state(2, 0.3),
            0,
        );
        let json = serde_json::to_string(&assess).expect("assess ser");
        let back: JepaAssessment = serde_json::from_str(&json).expect("assess deser");
        assert_eq!(back, assess);

        // #320 #27: Non-finite inputs in EncoderNet::forward_single, sigmoid_f32, softmax_scaled_fixed
        // and evaluate_heads never leak NaN into LayaHeadOutputs!
        assert_eq!(sigmoid_f32(f32::NAN), 0.5);
        assert_eq!(sigmoid_f32(f32::INFINITY), 1.0);
        assert_eq!(sigmoid_f32(f32::NEG_INFINITY), 0.0);
        let sm_nan =
            softmax_scaled_fixed(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0], f32::NAN);
        assert!(sm_nan
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        let nan_state = FeatureVector160([f32::NAN; STATE_DIM]);
        let z_nan = wm.encode(&nan_state);
        assert!(z_nan.iter().all(|v| v.is_finite()));
        let heads_nan = wm.evaluate_heads(
            &[f32::NAN; LATENT_DIM],
            &[f32::INFINITY; LATENT_DIM],
            f32::NAN,
        );
        assert!(heads_nan.p_high_value_anomaly.is_finite());
        assert!(heads_nan.p_likely_fp_or_waf_noise.is_finite());
        assert!(heads_nan.expected_severity.is_finite());
        assert!(heads_nan.next_stage_probs.iter().all(|v| v.is_finite()));
        assert!(heads_nan.severity_probs.iter().all(|v| v.is_finite()));
    }
}
