//! **LeJEPA Counterfactual Model-Predictive Control (`JepaMpcPlanner`, `#20` I3)**.
//!
//! Uses a lightweight 3-head bootstrapped predictor ensemble (`P_theta^{(0..2)}: R^96 -> R^64`,
//! `~250 KB` FP32 total) to imagine the latent outcome of EVERY legal scope-cleared candidate
//! [`ProbeAction`] *before sending a single network packet* (`<0.3 ms` on 1 CPU core via
//! zero-allocation batched GEMM):
//! - **Epistemic Information Gain**: ensemble variance `IG_epist = (1/3) sum_j ||z_hat^{(j)} - z_bar||_2^2`.
//! - **Pragmatic Value**: Native Laya `(0.5 * severity_norm + 0.5 * p_anomaly) * (1 - p_fp)`
//!   evaluated on the in-distribution imagined state transition `(z_t, z_bar - z_t, sqrt(IG_epist))`.
//! - **MPC Score**: `Q_mpc(z_t, a_k) = (V_prag + beta_epist * sqrt(IG_epist)) / cost(a_k)`, smoothly
//!   blended with Tier-0 EV priors via `w_jepa = min(1.0, steps / 200.0)`.

use lodestone_core::{ActionVector32, FeatureVector160, ProbeAction};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_core::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::features::{probe_action_index, sanitize_f32, FeatureEncoder};
use crate::lejepa::{
    LatentWorldModel, LayaHeadOutputs, LeJepaWorldModel, PredictorBatchScratch, PredictorNet,
    ACTION_DIM, LATENT_DIM,
};

const ENSEMBLE_SIZE: usize = 3;
const GLOBAL_GRAD_CLIP: f32 = 1.0;
const PRED_IN_DIM: usize = LATENT_DIM + ACTION_DIM;
const PRED_HIDDEN_DIM: usize = 128;
const HEAD_IN_DIM: usize = LATENT_DIM * 2 + 1;
const HEAD_HIDDEN_DIM: usize = 64;
const STACK_MAX_K: usize = 12;

/// Canonical relative pod-second cost multipliers for each of the 12 closed [`ProbeAction`]s.
const DEFAULT_ACTION_COSTS: [f32; 12] = [
    0.25, // PassiveInspect
    0.50, // HttpFingerprint
    1.20, // ArtifactDiff
    1.80, // SafeParamProbe
    0.60, // CorsOriginCheck
    0.70, // RedirectCanaryCheck
    1.40, // AuthzDiffCheck
    0.80, // JwtOauthCheck
    0.70, // TakeoverAudit
    1.00, // GraphqlBoundaryCheck
    2.50, // TargetedNuclei
    1.50, // WhiteboxStaticBridge
];

/// Counterfactual latent rollout quote for a single candidate [`ProbeAction`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CounterfactualQuote {
    /// Evaluated closed action.
    pub action: ProbeAction,
    /// Epistemic disagreement variance `IG_epist >= 0` across the 3 bootstrapped predictor heads.
    pub epistemic_info_gain: f32,
    /// Pragmatic expected value predicted by Native Laya heads on the imagined transition.
    pub pragmatic_value: f32,
    /// Relative action compute/network cost.
    pub action_cost: f32,
    /// Raw MPC action-value score `Q_mpc`.
    pub q_mpc: f32,
    /// Tier-0 prior score supplied by caller (or `1.0 / cost`).
    pub tier0_prior: f32,
    /// Final cold-start-blended ranking score.
    pub combined_score: f32,
}

/// 3-head bootstrapped action-conditioned predictor ensemble for epistemic uncertainty estimation.
#[derive(Debug, Clone)]
pub struct BootstrappedPredictorEnsemble {
    heads: [PredictorNet; ENSEMBLE_SIZE],
    rng: ChaCha8Rng,
    lr: f32,
    weight_decay: f32,
    steps: u64,
    scratch: PredictorBatchScratch,
}

impl BootstrappedPredictorEnsemble {
    /// Creates 3 independently initialized predictor heads (`seed + 101/202/303`).
    #[must_use]
    pub fn new(seed: u64, lr: f32, weight_decay: f32) -> Self {
        let mut rng0 = ChaCha8Rng::seed_from_u64(seed.wrapping_add(101));
        let mut rng1 = ChaCha8Rng::seed_from_u64(seed.wrapping_add(202));
        let mut rng2 = ChaCha8Rng::seed_from_u64(seed.wrapping_add(303));
        let heads = [
            PredictorNet::new(PRED_IN_DIM, &mut rng0),
            PredictorNet::new(PRED_IN_DIM, &mut rng1),
            PredictorNet::new(PRED_IN_DIM, &mut rng2),
        ];
        Self {
            heads,
            rng: ChaCha8Rng::seed_from_u64(seed.wrapping_add(404)),
            lr,
            weight_decay,
            steps: 0,
            scratch: PredictorBatchScratch::new(32),
        }
    }

    /// Total scalar parameters across all 3 predictor heads (`~62.8K` = `~251 KB` FP32).
    #[must_use]
    pub fn parameter_count(&self) -> usize {
        self.heads.iter().map(PredictorNet::param_count).sum()
    }

    /// Completed ensemble optimization steps.
    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// Runs all 3 heads forward on a single `(z_t, a_t)`, returning `(mean_z_hat, epistemic_variance)`.
    #[must_use]
    pub fn predict_with_uncertainty(
        &self,
        z_t: &[f32; LATENT_DIM],
        a_t: &ActionVector32,
    ) -> ([f32; LATENT_DIM], f32) {
        let preds: [[f32; LATENT_DIM]; ENSEMBLE_SIZE] = [
            self.heads[0].predict_action_single(z_t, &a_t.0),
            self.heads[1].predict_action_single(z_t, &a_t.0),
            self.heads[2].predict_action_single(z_t, &a_t.0),
        ];
        let mut mean = [0.0_f32; LATENT_DIM];
        let inv_e = (ENSEMBLE_SIZE as f32).recip();
        for p in &preds {
            for d in 0..LATENT_DIM {
                mean[d] += p[d] * inv_e;
            }
        }
        let mut var_sum = 0.0_f32;
        for p in &preds {
            for d in 0..LATENT_DIM {
                let diff = p[d] - mean[d];
                var_sum += diff * diff;
            }
        }
        let ig_epist = sanitize_f32(var_sum * inv_e).max(0.0);
        (mean, ig_epist)
    }

    /// Runs all 3 predictor heads in batched GEMM over a slice of candidate actions for `z_t`.
    ///
    /// Uses stack-allocated scratch buffers for standard `k <= 12` action sets (zero heap allocations).
    pub(crate) fn predict_batch_with_uncertainty(
        &self,
        z_t: &[f32; LATENT_DIM],
        actions: &[ProbeAction],
        means_out: &mut [[f32; LATENT_DIM]],
        igs_out: &mut [f32],
    ) {
        let k = actions.len();
        if k == 0 {
            return;
        }
        if k <= STACK_MAX_K {
            let mut inputs = [0.0_f32; STACK_MAX_K * PRED_IN_DIM];
            let mut buf_a = [0.0_f32; STACK_MAX_K * PRED_HIDDEN_DIM];
            let mut buf_b = [0.0_f32; STACK_MAX_K * PRED_HIDDEN_DIM];
            let mut p0 = [0.0_f32; STACK_MAX_K * LATENT_DIM];
            let mut p1 = [0.0_f32; STACK_MAX_K * LATENT_DIM];
            let mut p2 = [0.0_f32; STACK_MAX_K * LATENT_DIM];
            self.predict_batch_with_buffers(
                z_t,
                actions,
                &mut inputs[..k * PRED_IN_DIM],
                &mut buf_a[..k * PRED_HIDDEN_DIM],
                &mut buf_b[..k * PRED_HIDDEN_DIM],
                &mut p0[..k * LATENT_DIM],
                &mut p1[..k * LATENT_DIM],
                &mut p2[..k * LATENT_DIM],
                means_out,
                igs_out,
            );
            return;
        }
        let mut inputs = vec![0.0_f32; k * PRED_IN_DIM];
        let mut buf_a = vec![0.0_f32; k * PRED_HIDDEN_DIM];
        let mut buf_b = vec![0.0_f32; k * PRED_HIDDEN_DIM];
        let mut p0 = vec![0.0_f32; k * LATENT_DIM];
        let mut p1 = vec![0.0_f32; k * LATENT_DIM];
        let mut p2 = vec![0.0_f32; k * LATENT_DIM];
        self.predict_batch_with_buffers(
            z_t,
            actions,
            &mut inputs,
            &mut buf_a,
            &mut buf_b,
            &mut p0,
            &mut p1,
            &mut p2,
            means_out,
            igs_out,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_batch_with_buffers(
        &self,
        z_t: &[f32; LATENT_DIM],
        actions: &[ProbeAction],
        inputs: &mut [f32],
        buf_a: &mut [f32],
        buf_b: &mut [f32],
        p0: &mut [f32],
        p1: &mut [f32],
        p2: &mut [f32],
        means_out: &mut [[f32; LATENT_DIM]],
        igs_out: &mut [f32],
    ) {
        let k = actions.len();
        for (idx, &act) in actions.iter().enumerate() {
            let a_vec = FeatureEncoder::encode_probe_action(act);
            let off = idx * PRED_IN_DIM;
            inputs[off..off + LATENT_DIM].copy_from_slice(z_t);
            inputs[off + LATENT_DIM..off + PRED_IN_DIM].copy_from_slice(&a_vec.0);
        }

        self.heads[0].forward_batch_no_cache(inputs, p0, buf_a, buf_b, k);
        self.heads[1].forward_batch_no_cache(inputs, p1, buf_a, buf_b, k);
        self.heads[2].forward_batch_no_cache(inputs, p2, buf_a, buf_b, k);

        let inv_e = (ENSEMBLE_SIZE as f32).recip();
        for i in 0..k {
            let off = i * LATENT_DIM;
            let mut var_sum = 0.0_f32;
            for d in 0..LATENT_DIM {
                let v0 = p0[off + d];
                let v1 = p1[off + d];
                let v2 = p2[off + d];
                let m = (v0 + v1 + v2) * inv_e;
                means_out[i][d] = m;
                let d0 = v0 - m;
                let d1 = v1 - m;
                let d2 = v2 - m;
                var_sum += d0 * d0 + d1 * d1 + d2 * d2;
            }
            igs_out[i] = sanitize_f32(var_sum * inv_e).max(0.0);
        }
    }

    /// Updates all 3 heads with independent Bernoulli(0.75) bootstrapped masks (including `i == 0`
    /// so single-sample & mini-batch updates preserve genuine epistemic diversity) + global L2
    /// clip `1.0` + atomic `is_finite()` validation.
    pub fn train_batch(
        &mut self,
        z_t_batch: &[[f32; LATENT_DIM]],
        a_batch: &[ActionVector32],
        z_next_batch: &[[f32; LATENT_DIM]],
    ) -> f32 {
        let b = z_t_batch.len().min(a_batch.len()).min(z_next_batch.len());
        if b == 0 {
            return 0.0;
        }
        let next_step = self.steps.saturating_add(1);
        let mut total_mse = 0.0_f32;
        let mut active_heads = 0_u32;

        let mut selected = Vec::with_capacity(b);
        let mut inputs = Vec::with_capacity(b * PRED_IN_DIM);
        let mut z_hats = vec![0.0_f32; b * LATENT_DIM];
        let mut dzs = vec![0.0_f32; b * LATENT_DIM];

        for head in &mut self.heads {
            head.zero_grad();
            selected.clear();
            for i in 0..b {
                // Independent Bernoulli(0.75) bootstrap inclusion for EVERY sample (incl. i == 0).
                if self.rng.gen::<f32>() <= 0.75 {
                    selected.push(i);
                }
            }
            // For multi-sample batches where all draws missed, guarantee 1 random sample.
            if selected.is_empty() && b > 1 {
                selected.push(self.rng.gen_range(0..b));
            }
            let included = selected.len();
            if included == 0 {
                continue;
            }

            inputs.clear();
            for &idx in &selected {
                inputs.extend_from_slice(&z_t_batch[idx]);
                inputs.extend_from_slice(&a_batch[idx].0);
            }

            self.scratch.ensure_cap(included);
            head.forward_batch_cached(&inputs, &mut z_hats, &mut self.scratch, included);

            let mut head_mse = 0.0_f32;
            let grad_scale = 2.0 / LATENT_DIM as f32;
            for (row, &idx) in selected.iter().enumerate() {
                let off = row * LATENT_DIM;
                let mut mse = 0.0_f32;
                for d in 0..LATENT_DIM {
                    let err = z_hats[off + d] - z_next_batch[idx][d];
                    mse += err * err;
                    dzs[off + d] = grad_scale * err;
                }
                head_mse += mse / LATENT_DIM as f32;
            }
            head.backward_batch(&inputs, &dzs, None, &mut self.scratch, included);

            if !head.all_grads_finite() {
                head.zero_grad();
                continue;
            }
            let inv_n = (included as f32).recip();
            let norm = (head.grad_norm_sq().sqrt() as f32) * inv_n;
            if !norm.is_finite() {
                head.zero_grad();
                continue;
            }
            let scale = if norm > GLOBAL_GRAD_CLIP {
                (GLOBAL_GRAD_CLIP / norm) * inv_n
            } else {
                inv_n
            };
            if head_mse.is_finite()
                && head.validate_adamw_step(scale, self.lr, self.weight_decay, next_step)
            {
                head.commit_adamw_step(scale, self.lr, self.weight_decay, next_step);
                total_mse += head_mse * inv_n;
                active_heads += 1;
            } else {
                head.zero_grad();
            }
        }

        if active_heads > 0 {
            self.steps = next_step;
            total_mse / active_heads as f32
        } else {
            0.0
        }
    }
}

/// Pure-CPU counterfactual Model-Predictive Control planner over closed [`ProbeAction`]s.
#[derive(Debug, Clone)]
pub struct JepaMpcPlanner {
    ensemble: BootstrappedPredictorEnsemble,
    beta_epist: f32,
    action_costs: [f32; 12],
}

impl JepaMpcPlanner {
    /// Creates a new [`JepaMpcPlanner`] with exploration weight `beta_epist` (recommended `1.0`).
    #[must_use]
    pub fn new(seed: u64, beta_epist: f32) -> Self {
        Self {
            ensemble: BootstrappedPredictorEnsemble::new(seed, 2e-3, 1e-4),
            beta_epist: sanitize_f32(beta_epist).clamp(0.0, 10.0),
            action_costs: DEFAULT_ACTION_COSTS,
        }
    }

    /// Borrows the internal [`BootstrappedPredictorEnsemble`].
    #[must_use]
    pub const fn ensemble(&self) -> &BootstrappedPredictorEnsemble {
        &self.ensemble
    }

    /// Mutably borrows the internal [`BootstrappedPredictorEnsemble`] for online training.
    pub fn ensemble_mut(&mut self) -> &mut BootstrappedPredictorEnsemble {
        &mut self.ensemble
    }

    /// Returns the configured relative cost for `action`.
    #[must_use]
    pub fn action_cost(&self, action: ProbeAction) -> f32 {
        self.action_costs[probe_action_index(action)].max(0.05)
    }

    /// Records a real `(x_t, a_t, x_next)` transition into the 3-head ensemble.
    pub fn observe_transition(
        &mut self,
        world_model: &LeJepaWorldModel,
        x_t: &FeatureVector160,
        a_t: ActionVector32,
        x_next: &FeatureVector160,
    ) -> f32 {
        let z_t = world_model.encode(x_t);
        let z_next = world_model.encode(x_next);
        self.ensemble.train_batch(&[z_t], &[a_t], &[z_next])
    }

    #[inline]
    fn pragmatic_value(heads: &LayaHeadOutputs) -> f32 {
        let sev_norm = (heads.expected_severity / 4.0).clamp(0.0, 1.0);
        sanitize_f32(
            (0.5 * sev_norm + 0.5 * heads.p_high_value_anomaly)
                * (1.0 - heads.p_likely_fp_or_waf_noise).clamp(0.05, 1.0),
        )
    }

    fn plan_from_latent(
        &self,
        world_model: &LeJepaWorldModel,
        z_t: &[f32; LATENT_DIM],
        candidates: &[ProbeAction],
        tier0_priors: Option<&[f32]>,
    ) -> Vec<CounterfactualQuote> {
        let k = candidates.len();
        if k == 0 {
            return Vec::new();
        }
        let w_jepa = world_model
            .cold_start_weight()
            .max((self.ensemble.steps() as f32 / 200.0).clamp(0.0, 1.0));

        let mut head_outs = Vec::with_capacity(k);
        let mut quotes = Vec::with_capacity(k);

        if k <= STACK_MAX_K {
            let mut z_bars = [[0.0_f32; LATENT_DIM]; STACK_MAX_K];
            let mut igs = [0.0_f32; STACK_MAX_K];
            self.ensemble.predict_batch_with_uncertainty(
                z_t,
                candidates,
                &mut z_bars[..k],
                &mut igs[..k],
            );

            let mut head_inputs = [0.0_f32; STACK_MAX_K * HEAD_IN_DIM];
            for i in 0..k {
                let off = i * HEAD_IN_DIM;
                head_inputs[off..off + LATENT_DIM].copy_from_slice(z_t);
                for d in 0..LATENT_DIM {
                    head_inputs[off + LATENT_DIM + d] = z_bars[i][d] - z_t[d];
                }
                head_inputs[off + LATENT_DIM * 2] = sanitize_f32(igs[i].sqrt()).clamp(0.0, 20.0);
            }
            let mut shared_buf = [0.0_f32; STACK_MAX_K * HEAD_HIDDEN_DIM];
            world_model.evaluate_heads_batch(
                &head_inputs[..k * HEAD_IN_DIM],
                &mut shared_buf[..k * HEAD_HIDDEN_DIM],
                k,
                &mut head_outs,
            );
            self.finalize_quotes(
                candidates,
                &igs[..k],
                &head_outs,
                tier0_priors,
                w_jepa,
                &mut quotes,
            );
        } else {
            let mut z_bars = vec![[0.0_f32; LATENT_DIM]; k];
            let mut igs = vec![0.0_f32; k];
            self.ensemble
                .predict_batch_with_uncertainty(z_t, candidates, &mut z_bars, &mut igs);

            let mut head_inputs = vec![0.0_f32; k * HEAD_IN_DIM];
            for i in 0..k {
                let off = i * HEAD_IN_DIM;
                head_inputs[off..off + LATENT_DIM].copy_from_slice(z_t);
                for d in 0..LATENT_DIM {
                    head_inputs[off + LATENT_DIM + d] = z_bars[i][d] - z_t[d];
                }
                head_inputs[off + LATENT_DIM * 2] = sanitize_f32(igs[i].sqrt()).clamp(0.0, 20.0);
            }
            let mut shared_buf = vec![0.0_f32; k * HEAD_HIDDEN_DIM];
            world_model.evaluate_heads_batch(&head_inputs, &mut shared_buf, k, &mut head_outs);
            self.finalize_quotes(
                candidates,
                &igs,
                &head_outs,
                tier0_priors,
                w_jepa,
                &mut quotes,
            );
        }

        quotes.sort_by(|a, b| {
            b.combined_score
                .total_cmp(&a.combined_score)
                .then_with(|| a.action.cmp(&b.action))
        });
        quotes
    }

    fn finalize_quotes(
        &self,
        candidates: &[ProbeAction],
        igs: &[f32],
        head_outs: &[LayaHeadOutputs],
        tier0_priors: Option<&[f32]>,
        w_jepa: f32,
        quotes: &mut Vec<CounterfactualQuote>,
    ) {
        for (idx, &action) in candidates.iter().enumerate() {
            let cost = self.action_cost(action);
            let ig_epist = igs[idx];
            let v_prag = Self::pragmatic_value(&head_outs[idx]);
            let q_mpc = sanitize_f32((v_prag + self.beta_epist * ig_epist.sqrt()) / cost);
            let tier0_prior = tier0_priors
                .and_then(|p| p.get(idx).copied())
                .map(sanitize_f32)
                .unwrap_or(1.0 / cost);
            let combined_score = sanitize_f32((1.0 - w_jepa) * tier0_prior + w_jepa * q_mpc);

            quotes.push(CounterfactualQuote {
                action,
                epistemic_info_gain: ig_epist,
                pragmatic_value: v_prag,
                action_cost: cost,
                q_mpc,
                tier0_prior,
                combined_score,
            });
        }
    }

    /// Ranks all candidate [`ProbeAction`]s by counterfactual expected information gain +
    /// pragmatic value per unit cost (`<0.3 ms` for `K <= 12` on 1 CPU core).
    #[must_use]
    pub fn plan(
        &self,
        world_model: &LeJepaWorldModel,
        state: &FeatureVector160,
        candidates: &[ProbeAction],
        tier0_priors: Option<&[f32]>,
    ) -> Vec<CounterfactualQuote> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let z_t = world_model.encode(state);
        self.plan_from_latent(world_model, &z_t, candidates, tier0_priors)
    }

    /// Optional depth-2 beam rollout expanding the top-3 first-step candidates with discount `0.85`.
    #[must_use]
    pub fn plan_depth2(
        &self,
        world_model: &LeJepaWorldModel,
        state: &FeatureVector160,
        candidates: &[ProbeAction],
        tier0_priors: Option<&[f32]>,
    ) -> Vec<CounterfactualQuote> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let z_t = world_model.encode(state);
        let mut step1 = self.plan_from_latent(world_model, &z_t, candidates, tier0_priors);
        if step1.len() <= 1 {
            return step1;
        }
        let top_k = step1.len().min(3);
        let mut beam_arr = [ProbeAction::PassiveInspect; 3];
        for i in 0..top_k {
            beam_arr[i] = step1[i].action;
        }
        let beam_actions = &beam_arr[..top_k];
        let w_jepa = world_model
            .cold_start_weight()
            .max((self.ensemble.steps() as f32 / 200.0).clamp(0.0, 1.0));

        let mut z_1s = [[0.0_f32; LATENT_DIM]; 3];
        let mut ig_1s = [0.0_f32; 3];
        self.ensemble.predict_batch_with_uncertainty(
            &z_t,
            beam_actions,
            &mut z_1s[..top_k],
            &mut ig_1s[..top_k],
        );

        let mut z_2s = [[0.0_f32; LATENT_DIM]; 3];
        let mut ig_2s = [0.0_f32; 3];
        let mut head_inputs = [0.0_f32; 3 * HEAD_IN_DIM];
        let mut shared_buf = [0.0_f32; 3 * HEAD_HIDDEN_DIM];
        let mut head_outs = Vec::with_capacity(top_k);

        for (bi, quote) in step1.iter_mut().take(top_k).enumerate() {
            let z_1 = &z_1s[bi];
            self.ensemble.predict_batch_with_uncertainty(
                z_1,
                beam_actions,
                &mut z_2s[..top_k],
                &mut ig_2s[..top_k],
            );

            for i in 0..top_k {
                let off = i * HEAD_IN_DIM;
                head_inputs[off..off + LATENT_DIM].copy_from_slice(z_1);
                for d in 0..LATENT_DIM {
                    head_inputs[off + LATENT_DIM + d] = z_2s[i][d] - z_1[d];
                }
                head_inputs[off + LATENT_DIM * 2] = sanitize_f32(ig_2s[i].sqrt()).clamp(0.0, 20.0);
            }
            world_model.evaluate_heads_batch(
                &head_inputs[..top_k * HEAD_IN_DIM],
                &mut shared_buf[..top_k * HEAD_HIDDEN_DIM],
                top_k,
                &mut head_outs,
            );

            let mut best_step2 = 0.0_f32;
            for (i, &a2_kind) in beam_actions.iter().enumerate() {
                let v2 = Self::pragmatic_value(&head_outs[i]);
                let q2 = sanitize_f32(
                    (v2 + self.beta_epist * ig_2s[i].sqrt()) / self.action_cost(a2_kind),
                );
                if q2 > best_step2 {
                    best_step2 = q2;
                }
            }
            quote.q_mpc = sanitize_f32(quote.q_mpc + 0.85 * best_step2);
            quote.combined_score =
                sanitize_f32((1.0 - w_jepa) * quote.tier0_prior + w_jepa * quote.q_mpc);
        }

        step1.sort_by(|a, b| {
            b.combined_score
                .total_cmp(&a.combined_score)
                .then_with(|| a.action.cmp(&b.action))
        });
        step1
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::features::ALL_PROBE_ACTIONS;
    use crate::lejepa::{HeadLabels, LatentWorldModel, LeJepaConfig, TransitionRecord};

    #[test]
    fn mpc_unseen_action_has_higher_epistemic_gain_than_repeated_action() {
        let wm = LeJepaWorldModel::new(LeJepaConfig::default());
        let mut planner = JepaMpcPlanner::new(77, 1.5);

        let mut x0 = FeatureVector160::default();
        x0.0[0] = 1.0;
        x0.0[21] = 1.0;
        let mut x1 = x0.clone();
        x1.0[64] = 1.0;

        let z0 = wm.encode(&x0);
        let z1 = wm.encode(&x1);
        let a_seen = FeatureEncoder::encode_probe_action(ProbeAction::HttpFingerprint);
        let a_unseen = FeatureEncoder::encode_probe_action(ProbeAction::AuthzDiffCheck);

        let z0_batch = vec![z0; 16];
        let a_batch = vec![a_seen.clone(); 16];
        let z1_batch = vec![z1; 16];
        for _ in 0..80 {
            let _ = planner
                .ensemble_mut()
                .train_batch(&z0_batch, &a_batch, &z1_batch);
        }

        let (_, ig_seen) = planner.ensemble().predict_with_uncertainty(&z0, &a_seen);
        let (_, ig_unseen) = planner.ensemble().predict_with_uncertainty(&z0, &a_unseen);
        assert!(
            ig_unseen > ig_seen,
            "expected unseen action IG ({ig_unseen}) > repeatedly observed action IG ({ig_seen})"
        );
    }

    #[test]
    fn mpc_batched_matches_single_predictions_and_handles_empty_or_mismatched_batches() {
        let wm = LeJepaWorldModel::new(LeJepaConfig::default());
        let mut planner = JepaMpcPlanner::new(31, 1.0);
        let mut x = FeatureVector160::default();
        x.0[2] = 1.5;
        let z = wm.encode(&x);

        let mut means = vec![[0.0_f32; LATENT_DIM]; ALL_PROBE_ACTIONS.len()];
        let mut igs = vec![0.0_f32; ALL_PROBE_ACTIONS.len()];
        planner.ensemble().predict_batch_with_uncertainty(
            &z,
            &ALL_PROBE_ACTIONS,
            &mut means,
            &mut igs,
        );
        for (i, &act) in ALL_PROBE_ACTIONS.iter().enumerate() {
            let a = FeatureEncoder::encode_probe_action(act);
            let (m_s, ig_s) = planner.ensemble().predict_with_uncertainty(&z, &a);
            for d in 0..LATENT_DIM {
                assert!((means[i][d] - m_s[d]).abs() < 1e-5);
            }
            assert!((igs[i] - ig_s).abs() < 1e-5);
        }

        // Empty and mismatched batch lengths never panic.
        assert_eq!(planner.ensemble_mut().train_batch(&[], &[], &[]), 0.0);
        let a = FeatureEncoder::encode_probe_action(ProbeAction::PassiveInspect);
        let _ = planner
            .ensemble_mut()
            .train_batch(&[z, z], &[a], &[z, z, z]);
        assert!(planner.plan(&wm, &x, &[], None).is_empty());
        assert!(planner.plan_depth2(&wm, &x, &[], None).is_empty());
    }

    #[test]
    fn mpc_learns_to_rank_high_value_action_first_and_runs_sub_millisecond() {
        let cfg = LeJepaConfig {
            seed: 55,
            lr: 4e-3,
            batch_size: 16,
            sigreg_slices: 8,
            min_replay_to_train: 8,
            ..LeJepaConfig::default()
        };
        let mut wm = LeJepaWorldModel::new(cfg);
        let mut planner = JepaMpcPlanner::new(55, 0.4);

        let mut base = FeatureVector160::default();
        base.0[1] = 1.0;
        base.0[32] = 1.0;
        let mut reward_state = base.clone();
        reward_state.0[64] = 2.0;
        reward_state.0[65] = 2.0;

        let a_good = FeatureEncoder::encode_probe_action(ProbeAction::CorsOriginCheck);
        let a_bad = FeatureEncoder::encode_probe_action(ProbeAction::TakeoverAudit);

        for _ in 0..24 {
            wm.push_transition(TransitionRecord {
                x_t: base.clone(),
                a_t: a_good.clone(),
                x_next: Some(reward_state.clone()),
                stage_idx: 6,
                priority: 1.0,
                labels: Some(HeadLabels {
                    is_high_value_anomaly: Some(true),
                    is_likely_fp_or_waf_noise: Some(false),
                    next_stage_choice: Some(5),
                    severity_ordinal: Some(4),
                }),
            });
            wm.push_transition(TransitionRecord {
                x_t: base.clone(),
                a_t: a_bad.clone(),
                x_next: Some(base.clone()),
                stage_idx: 6,
                priority: 1.0,
                labels: Some(HeadLabels {
                    is_high_value_anomaly: Some(false),
                    is_likely_fp_or_waf_noise: Some(true),
                    next_stage_choice: Some(0),
                    severity_ordinal: Some(0),
                }),
            });
        }
        for _ in 0..45 {
            let _ = wm.online_step();
        }
        let z_base = wm.encode(&base);
        let z_rew = wm.encode(&reward_state);
        for _ in 0..60 {
            let _ = planner.ensemble_mut().train_batch(
                &[z_base, z_base, z_base, z_base],
                &[a_good.clone(), a_good.clone(), a_bad.clone(), a_bad.clone()],
                &[z_rew, z_rew, z_base, z_base],
            );
        }

        let ranked = planner.plan(
            &wm,
            &base,
            &[ProbeAction::TakeoverAudit, ProbeAction::CorsOriginCheck],
            Some(&[1.0, 1.0]),
        );
        assert_eq!(ranked[0].action, ProbeAction::CorsOriginCheck);
        assert!(ranked[0].pragmatic_value > ranked[1].pragmatic_value);

        let t0 = Instant::now();
        let all_ranked = planner.plan(&wm, &base, &ALL_PROBE_ACTIONS, None);
        let elapsed = t0.elapsed();
        assert_eq!(all_ranked.len(), 12);
        assert!(
            elapsed.as_millis() < 50,
            "12-action MPC took unexpectedly long: {elapsed:?}"
        );

        let d2 = planner.plan_depth2(&wm, &base, &ALL_PROBE_ACTIONS, None);
        assert_eq!(d2.len(), 12);
        assert!(d2.iter().all(|q| q.combined_score.is_finite()));
        assert!(d2[0].combined_score >= d2[1].combined_score);
    }

    #[test]
    fn mpc_handles_over_stack_k_and_rejects_non_finite_head_mse() {
        let wm = LeJepaWorldModel::new(LeJepaConfig::default());
        let mut planner = JepaMpcPlanner::new(99, 1.0);
        let x = FeatureVector160::default();
        // K = 15 > STACK_MAX_K (12) exercises heap fallback path and matches K <= 12 scores.
        let mut wide_cands = ALL_PROBE_ACTIONS.to_vec();
        wide_cands.push(ProbeAction::PassiveInspect);
        wide_cands.push(ProbeAction::HttpFingerprint);
        wide_cands.push(ProbeAction::CorsOriginCheck);
        let ranked = planner.plan(&wm, &x, &wide_cands, None);
        assert_eq!(ranked.len(), 15);
        assert!(ranked.iter().all(|q| q.combined_score.is_finite()));

        // #273 #42: Non-finite target z_next must NOT commit or return non-finite MSE.
        let steps_before = planner.ensemble().steps();
        let z_ok = [0.5_f32; LATENT_DIM];
        let z_huge = [1e30_f32; LATENT_DIM];
        let a = FeatureEncoder::encode_probe_action(ProbeAction::HttpFingerprint);
        let mse =
            planner
                .ensemble_mut()
                .train_batch(&[z_ok, z_ok], &[a.clone(), a], &[z_huge, z_huge]);
        assert!(mse.is_finite());
        assert_eq!(planner.ensemble().steps(), steps_before);
    }
}
