//! Local Jev / Laya `/v1/systemone` Non-Autoregressive Decision Interface (`#7 §2`, `#8 §2`, `#14 §7`).
//!
//! Provides calibrated single-pass `Bool`/`Choice`/`Score` primitives:
//! - [`NativeJepaLayaDecider`][] — Tier-1 pure-safe-Rust decider backed by [`LeJepaWorldModel`] +
//!   [`VennAbersCalibrator`] (always compiled, zero external weights).
//! - [`HttpLayaSystemOneDecider`][] — Optional Tier-1.5 decider talking ONLY to a local loopback
//!   Laya ONNX `/v1/systemone` sidecar (`127.0.0.1`/`localhost`/`::1` pinned via [`FeedHttpClient`],
//!   strictly fail-closed, NEVER calls external SaaS `api.typesafe.ai`).

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use lodestone_core::{
    build_feed_http_client, nonce_fence_untrusted, read_http_body_bounded, ActionVector32, AiError,
    CoreError, Declassified, FeatureVector160, FeedHttpClient, ScopeDenyReason, SinkDecision,
    SinkKind, VennAbersInterval,
};
use parking_lot::RwLock;
use reqwest::{Method, Url};
use serde::{Deserialize, Serialize};

use crate::calibration::VennAbersCalibrator;
use crate::lejepa::{
    LatentWorldModel, LeJepaWorldModel, LATENT_DIM, NUM_STAGE_CHOICES, STAGE_CHOICE_LABELS,
};

/// Normalized Shannon entropy `H_norm = -sum(p_k ln(p_k)) / ln(K) in [0.0, 1.0]`.
///
/// Strictly enforces `#14 §7`:
/// - Returns `0.0` when `probs.len() <= 1`.
/// - Guards `p_k <= 1e-12` (avoids `0 * ln(0)` / `-inf`).
/// - Sanitizes non-finite/negative values and renormalizes safely.
#[must_use]
pub fn normalized_shannon_entropy(probs: &[f64]) -> f64 {
    let k = probs.len();
    if k <= 1 {
        return 0.0;
    }
    let max_val = probs
        .iter()
        .copied()
        .filter(|p| p.is_finite() && *p > 1e-12)
        .fold(0.0_f64, f64::max);
    if !max_val.is_finite() || max_val <= 1e-12 {
        return 1.0;
    }
    let inv_max = max_val.recip();
    let mut sum = 0.0_f64;
    for &p in probs {
        if p.is_finite() && p > 1e-12 {
            sum += p * inv_max;
        }
    }
    if !sum.is_finite() || sum <= 1e-12 {
        return 1.0;
    }
    let inv_sum = sum.recip();
    let mut h = 0.0_f64;
    for &p_raw in probs {
        if p_raw.is_finite() && p_raw > 1e-12 {
            let p = (p_raw * inv_max) * inv_sum;
            if p > 1e-12 && p < 1.0 - 1e-15 {
                h -= p * p.ln();
            }
        }
    }
    let denom = (k as f64).ln();
    if denom <= 1e-12 || !h.is_finite() {
        return 0.0;
    }
    (h / denom).clamp(0.0, 1.0)
}

/// Typed context passed to a [`SystemOneDecider`].
///
/// Any text forwarded to Tier 1.5 MUST be wrapped in [`Declassified<String>`] (compile-time FIDES IFC).
#[derive(Debug, Clone)]
pub struct DecisionContext {
    /// Current 160-d normalized asset state.
    pub state: FeatureVector160,
    /// Optional post-action state (when scoring a completed transition).
    pub next_state: Option<FeatureVector160>,
    /// Optional action taken between `state` and `next_state`.
    pub action: Option<ActionVector32>,
    /// Pipeline stage index (`0..8`).
    pub stage_idx: usize,
    /// Optional deterministically sanitized text for Tier-1.5 semantic Laya evaluation.
    pub declassified_text: Option<Declassified<String>>,
    /// Tier-0 expected value percentile `[0.0, 1.0]`.
    pub ev_percentile: f64,
}

/// Calibrated output of a single System-1 decision primitive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibratedDecision<T> {
    /// Chosen value (`bool`, option index `usize`, or ordinal score `f32`).
    pub value: T,
    /// Full calibrated probability distribution over outcomes.
    pub probabilities: Vec<f64>,
    /// Top-choice calibrated confidence `[0.0, 1.0]`.
    pub confidence: f64,
    /// Normalized Shannon entropy `H_norm in [0.0, 1.0]`.
    pub entropy_norm: f64,
    /// Optional distribution-free Venn-Abers interval (populated for binary heads).
    pub venn_abers: Option<VennAbersInterval>,
    /// True if uncertainty/cold-start suggests escalating or falling back conservatively.
    pub abstain: bool,
    /// Tier that produced this decision (`1` = Native LeJEPA, `15` = Tier 1.5 Laya ONNX).
    pub tier_used: u8,
    /// Elapsed inference latency in microseconds.
    pub latency_us: u64,
}

/// Non-autoregressive System-1 decision trait (`choice` / `score` / `noul`).
#[async_trait]
pub trait SystemOneDecider: Send + Sync {
    /// Binary yes/no (`noul`) decision over a named predicate.
    async fn decide_bool(
        &self,
        ctx: &DecisionContext,
        predicate: &str,
    ) -> Result<CalibratedDecision<bool>, AiError>;

    /// Closed-enum categorical `choice` over `options`.
    async fn decide_choice(
        &self,
        ctx: &DecisionContext,
        options: &[&str],
    ) -> Result<CalibratedDecision<usize>, AiError>;

    /// Ordinal `score` over `0..=max_level`.
    async fn decide_score(
        &self,
        ctx: &DecisionContext,
        max_level: u8,
    ) -> Result<CalibratedDecision<f32>, AiError>;
}

/// Tier-1 pure-safe-Rust decider backed by [`LeJepaWorldModel`] + per-head [`VennAbersCalibrator`].
#[derive(Clone)]
pub struct NativeJepaLayaDecider {
    world_model: Arc<RwLock<LeJepaWorldModel>>,
    anomaly_calibrator: Arc<RwLock<VennAbersCalibrator>>,
    fp_calibrator: Arc<RwLock<VennAbersCalibrator>>,
}

impl std::fmt::Debug for NativeJepaLayaDecider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeJepaLayaDecider")
            .field("train_steps", &self.world_model.read().train_steps())
            .finish()
    }
}

impl NativeJepaLayaDecider {
    /// Creates a [`NativeJepaLayaDecider`] sharing a [`LeJepaWorldModel`] instance.
    #[must_use]
    pub fn new(world_model: Arc<RwLock<LeJepaWorldModel>>) -> Self {
        Self {
            world_model,
            anomaly_calibrator: Arc::new(RwLock::new(VennAbersCalibrator::default())),
            fp_calibrator: Arc::new(RwLock::new(VennAbersCalibrator::default())),
        }
    }

    /// Feeds a labeled outcome back into the binary Venn-Abers calibrators (`"fp"` vs `"anomaly"`).
    pub fn observe_binary_outcome(&self, is_fp_head: bool, raw_logit: f64, outcome: bool) {
        if is_fp_head {
            self.fp_calibrator.write().observe(raw_logit, outcome);
        } else {
            self.anomaly_calibrator.write().observe(raw_logit, outcome);
        }
    }

    fn compute_heads_for_ctx(
        &self,
        ctx: &DecisionContext,
    ) -> (crate::lejepa::LayaHeadOutputs, f32) {
        let wm = self.world_model.read();
        let w_jepa = wm.cold_start_weight();
        if let (Some(ref x_next), Some(ref action)) = (&ctx.next_state, &ctx.action) {
            let assess = wm.score_readonly(&ctx.state, action, x_next, ctx.stage_idx);
            (assess.head_outputs, w_jepa)
        } else {
            let z_t = wm.encode(&ctx.state);
            let zero_delta = [0.0_f32; LATENT_DIM];
            let heads = wm.evaluate_heads(&z_t, &zero_delta, 0.0);
            (heads, w_jepa)
        }
    }
}

#[async_trait]
impl SystemOneDecider for NativeJepaLayaDecider {
    async fn decide_bool(
        &self,
        ctx: &DecisionContext,
        predicate: &str,
    ) -> Result<CalibratedDecision<bool>, AiError> {
        let t0 = Instant::now();
        let (heads, w_jepa) = self.compute_heads_for_ctx(ctx);
        let is_fp = predicate.to_ascii_lowercase().contains("fp")
            || predicate.to_ascii_lowercase().contains("noise")
            || predicate.to_ascii_lowercase().contains("waf");

        let (raw_p, va, cal_len) = if is_fp {
            let logit = f64::from(heads.raw_binary_logits[1]);
            let guard = self.fp_calibrator.read();
            let iv = guard.predict(logit);
            (f64::from(heads.p_likely_fp_or_waf_noise), iv, guard.len())
        } else {
            let logit = f64::from(heads.raw_binary_logits[0]);
            let guard = self.anomaly_calibrator.read();
            let iv = guard.predict(logit);
            (f64::from(heads.p_high_value_anomaly), iv, guard.len())
        };

        // Smoothly transition from raw neural probability to pure distribution-free Venn-Abers
        // `p_cal` as calibration support grows from 4 -> 16 samples (preserving finite-sample
        // calibration once supported rather than capping at a 50/50 blend).
        let va_weight = if cal_len >= 16 {
            1.0
        } else if cal_len >= 4 {
            ((cal_len - 4) as f64) / 12.0
        } else {
            0.0
        };
        let cal_p = (1.0 - va_weight) * raw_p + va_weight * va.p_cal;
        let p_true = (f64::from(w_jepa) * cal_p + f64::from(1.0 - w_jepa) * 0.5).clamp(0.0, 1.0);
        let probs = vec![1.0 - p_true, p_true];
        let h_norm = normalized_shannon_entropy(&probs);
        let value = p_true >= 0.5;
        let confidence = if value { p_true } else { 1.0 - p_true };
        let abstain = VennAbersCalibrator::should_escalate(&va, h_norm) || w_jepa < 0.25;

        Ok(CalibratedDecision {
            value,
            probabilities: probs,
            confidence,
            entropy_norm: h_norm,
            venn_abers: Some(va),
            abstain,
            tier_used: 1,
            latency_us: t0.elapsed().as_micros() as u64,
        })
    }

    async fn decide_choice(
        &self,
        ctx: &DecisionContext,
        options: &[&str],
    ) -> Result<CalibratedDecision<usize>, AiError> {
        if options.is_empty() {
            return Err(AiError::SchemaViolation(
                "decide_choice requires at least one option".into(),
            ));
        }
        let t0 = Instant::now();
        let (heads, w_jepa) = self.compute_heads_for_ctx(ctx);
        let k = options.len();
        let uniform = 1.0 / k as f64;

        let mut probs = Vec::with_capacity(k);
        let mut sum = 0.0_f64;
        for (i, opt) in options.iter().enumerate() {
            let opt_lower = opt.to_ascii_lowercase();
            let head_idx = STAGE_CHOICE_LABELS
                .iter()
                .position(|&lbl| lbl == opt_lower)
                .unwrap_or(i % NUM_STAGE_CHOICES);
            let neural_p = f64::from(heads.next_stage_probs[head_idx]);
            let blended =
                (f64::from(w_jepa) * neural_p + f64::from(1.0 - w_jepa) * uniform).max(1e-9);
            probs.push(blended);
            sum += blended;
        }
        for p in &mut probs {
            *p /= sum.max(1e-12);
        }

        let (best_idx, &best_p) = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((0, &1.0));
        let h_norm = normalized_shannon_entropy(&probs);

        Ok(CalibratedDecision {
            value: best_idx,
            probabilities: probs,
            confidence: best_p,
            entropy_norm: h_norm,
            venn_abers: None,
            abstain: h_norm >= 0.35 || w_jepa < 0.25,
            tier_used: 1,
            latency_us: t0.elapsed().as_micros() as u64,
        })
    }

    async fn decide_score(
        &self,
        ctx: &DecisionContext,
        max_level: u8,
    ) -> Result<CalibratedDecision<f32>, AiError> {
        let t0 = Instant::now();
        let (heads, w_jepa) = self.compute_heads_for_ctx(ctx);
        let max_l = f64::from(max_level.max(1));
        let probs: Vec<f64> = heads
            .severity_probs
            .iter()
            .map(|&p| {
                let pf = if p.is_finite() { f64::from(p) } else { 0.2 };
                (f64::from(w_jepa) * pf + f64::from(1.0 - w_jepa) * 0.2).clamp(0.0, 1.0)
            })
            .collect();
        let expected_0_4: f64 = probs
            .iter()
            .enumerate()
            .map(|(idx, &p)| idx as f64 * p)
            .sum();
        let scaled = if expected_0_4.is_finite() {
            ((expected_0_4 / 4.0) * max_l).clamp(0.0, max_l) as f32
        } else {
            0.0
        };
        let h_norm = normalized_shannon_entropy(&probs);
        let confidence = probs
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0_f64, f64::max)
            .clamp(0.0, 1.0);

        Ok(CalibratedDecision {
            value: scaled,
            probabilities: probs,
            confidence,
            entropy_norm: h_norm,
            venn_abers: None,
            abstain: h_norm >= 0.35 || w_jepa < 0.25,
            tier_used: 1,
            latency_us: t0.elapsed().as_micros() as u64,
        })
    }
}

// ============================================================================
// Tier 1.5 Local Loopback Laya ONNX `/v1/systemone` Client (Fail-Closed)
// ============================================================================

#[derive(Debug, Serialize)]
struct LayaSystemOneRequest {
    primitive: &'static str,
    state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    predicate: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_level: Option<u8>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LayaSystemOneResponse {
    probabilities: Vec<f64>,
    #[serde(default)]
    selected_index: Option<usize>,
    #[serde(default)]
    score: Option<f32>,
    #[serde(default)]
    abstain: bool,
}

/// Tier-1.5 local ONNX Laya `/v1/systemone` client pinned strictly to loopback
/// (`127.0.0.1` / `localhost` / `::1`) via [`FeedHttpClient`].
///
/// Rejects ANY external/remote URL (such as `api.typesafe.ai`) at construction and request time,
/// enforcing `#7 §2` and `#8 §2.1` fail-closed invariants.
#[derive(Debug, Clone)]
pub struct HttpLayaSystemOneDecider {
    endpoint_url: String,
    client: FeedHttpClient,
}

impl HttpLayaSystemOneDecider {
    /// Constructs a loopback-pinned Tier-1.5 Laya client for `base_url` (e.g. `"http://127.0.0.1:8085"`).
    ///
    /// # Errors
    /// Returns [`AiError::BackendUnavailable`] if `base_url` is not a valid loopback HTTP URL
    /// or contains query/fragment/userinfo/control bytes.
    pub fn new(base_url: impl Into<String>, timeout: Duration) -> Result<Self, AiError> {
        let raw = base_url.into();
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.contains('?')
            || trimmed.contains('#')
            || trimmed.bytes().any(|b| b <= 0x20 || b == 0x7f)
        {
            return Err(AiError::BackendUnavailable(
                "Laya base_url must not be empty or contain query, fragment, or control/whitespace bytes"
                    .into(),
            ));
        }
        let parsed = Url::parse(trimmed)
            .map_err(|e| AiError::BackendUnavailable(format!("invalid Laya base_url: {e}")))?;
        if !matches!(parsed.scheme(), "http" | "https")
            || !parsed.username().is_empty()
            || parsed.password().is_some()
            || parsed.query().is_some()
            || parsed.fragment().is_some()
            || parsed.host_str().is_none()
        {
            return Err(AiError::BackendUnavailable(
                "Laya base_url failed scheme/userinfo/query/fragment hygiene validation".into(),
            ));
        }
        let base = trimmed.trim_end_matches('/').to_owned();
        let endpoint_url = if base.ends_with("/v1/systemone") {
            base
        } else {
            format!("{base}/v1/systemone")
        };
        let client = build_feed_http_client(
            ["127.0.0.1", "localhost", "::1"],
            timeout,
            concat!("lodestone-laya/", env!("CARGO_PKG_VERSION")),
            true,
        )
        .map_err(|e| AiError::BackendUnavailable(e.to_string()))?;

        // Fail-closed pre-flight validation at construction time!
        let _ = client
            .request(Method::POST, &endpoint_url)
            .map_err(|e| AiError::BackendUnavailable(format!("Laya endpoint rejected: {e}")))?;

        Ok(Self {
            endpoint_url,
            client,
        })
    }

    async fn call_laya(
        &self,
        req: &LayaSystemOneRequest,
    ) -> Result<LayaSystemOneResponse, AiError> {
        let builder = self
            .client
            .request(Method::POST, &self.endpoint_url)
            .map_err(|e| AiError::BackendUnavailable(e.to_string()))?;
        let resp = builder
            .json(req)
            .send()
            .await
            .map_err(|e| AiError::Transport(format!("Laya loopback request failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(AiError::Transport(format!(
                "Laya sidecar returned HTTP {}",
                resp.status().as_u16()
            )));
        }
        let raw_bytes = read_http_body_bounded(resp, 256 * 1024)
            .await
            .map_err(|e| AiError::SchemaViolation(format!("Laya response body rejected: {e}")))?;
        let body = String::from_utf8(raw_bytes)
            .map_err(|e| AiError::SchemaViolation(format!("Laya response not valid UTF-8: {e}")))?;
        let parsed: LayaSystemOneResponse = serde_json::from_str(&body)
            .map_err(|e| AiError::SchemaViolation(format!("invalid Laya response schema: {e}")))?;
        if parsed.probabilities.is_empty()
            || !parsed
                .probabilities
                .iter()
                .all(|p| p.is_finite() && *p >= 0.0)
        {
            return Err(AiError::SchemaViolation(
                "Laya probabilities empty or non-finite".into(),
            ));
        }
        let sum: f64 = parsed.probabilities.iter().sum();
        if !sum.is_finite() || sum <= 1e-12 {
            return Err(AiError::SchemaViolation(
                "Laya probabilities sum is non-finite or zero".into(),
            ));
        }
        if parsed.score.is_some_and(|s| !s.is_finite()) {
            return Err(AiError::SchemaViolation(
                "Laya score must be finite when present".into(),
            ));
        }
        Ok(parsed)
    }

    fn fenced_state(ctx: &DecisionContext) -> Result<String, AiError> {
        match &ctx.declassified_text {
            Some(decl) => {
                if let SinkDecision::Deny { reason, .. } =
                    decl.label().evaluate_sink(SinkKind::Tier2LlmPrompt)
                {
                    return Err(AiError::Core(CoreError::ScopeDenied(
                        ScopeDenyReason::PolicyDisallowed { detail: reason },
                    )));
                }
                Ok(nonce_fence_untrusted(decl).1)
            }
            None => {
                let ev_pctl = if ctx.ev_percentile.is_finite() {
                    ctx.ev_percentile.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                Ok(format!("stage={} ev_pctl={ev_pctl:.3}", ctx.stage_idx))
            }
        }
    }
}

#[async_trait]
impl SystemOneDecider for HttpLayaSystemOneDecider {
    async fn decide_bool(
        &self,
        ctx: &DecisionContext,
        predicate: &str,
    ) -> Result<CalibratedDecision<bool>, AiError> {
        let t0 = Instant::now();
        let req = LayaSystemOneRequest {
            primitive: "noul",
            state: Self::fenced_state(ctx)?,
            predicate: Some(predicate.to_owned()),
            options: None,
            max_level: None,
        };
        let resp = self.call_laya(&req).await?;
        if resp.probabilities.len() != 2 {
            return Err(AiError::SchemaViolation(
                "Laya noul response must contain exactly 2 probabilities [p_false, p_true]".into(),
            ));
        }
        let sum: f64 = resp.probabilities.iter().sum::<f64>().max(1e-12);
        let p_false = resp.probabilities[0] / sum;
        let p_true = resp.probabilities[1] / sum;
        let probs = vec![p_false, p_true];
        let h_norm = normalized_shannon_entropy(&probs);
        let value = p_true >= 0.5;
        let confidence = if value { p_true } else { p_false };

        Ok(CalibratedDecision {
            value,
            probabilities: probs,
            confidence,
            entropy_norm: h_norm,
            venn_abers: None,
            abstain: resp.abstain || h_norm >= 0.35,
            tier_used: 15,
            latency_us: t0.elapsed().as_micros() as u64,
        })
    }

    async fn decide_choice(
        &self,
        ctx: &DecisionContext,
        options: &[&str],
    ) -> Result<CalibratedDecision<usize>, AiError> {
        if options.is_empty() {
            return Err(AiError::SchemaViolation("empty options list".into()));
        }
        let t0 = Instant::now();
        let req = LayaSystemOneRequest {
            primitive: "choice",
            state: Self::fenced_state(ctx)?,
            predicate: None,
            options: Some(options.iter().map(|s| (*s).to_owned()).collect()),
            max_level: None,
        };
        let resp = self.call_laya(&req).await?;
        if resp.probabilities.len() != options.len() {
            return Err(AiError::SchemaViolation(format!(
                "Laya choice probabilities len {} != options len {}",
                resp.probabilities.len(),
                options.len()
            )));
        }
        let sum: f64 = resp.probabilities.iter().sum::<f64>().max(1e-12);
        let probs: Vec<f64> = resp.probabilities.iter().map(|p| p / sum).collect();
        let best_idx = resp
            .selected_index
            .filter(|&i| i < options.len())
            .unwrap_or_else(|| {
                probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(i, _)| i)
            });
        let h_norm = normalized_shannon_entropy(&probs);

        Ok(CalibratedDecision {
            value: best_idx,
            probabilities: probs.clone(),
            confidence: probs[best_idx],
            entropy_norm: h_norm,
            venn_abers: None,
            abstain: resp.abstain || h_norm >= 0.35,
            tier_used: 15,
            latency_us: t0.elapsed().as_micros() as u64,
        })
    }

    async fn decide_score(
        &self,
        ctx: &DecisionContext,
        max_level: u8,
    ) -> Result<CalibratedDecision<f32>, AiError> {
        let t0 = Instant::now();
        let req = LayaSystemOneRequest {
            primitive: "score",
            state: Self::fenced_state(ctx)?,
            predicate: None,
            options: None,
            max_level: Some(max_level),
        };
        let resp = self.call_laya(&req).await?;
        let sum: f64 = resp.probabilities.iter().sum::<f64>().max(1e-12);
        let probs: Vec<f64> = resp.probabilities.iter().map(|p| p / sum).collect();
        let expected = resp.score.unwrap_or_else(|| {
            probs
                .iter()
                .enumerate()
                .map(|(i, &p)| i as f64 * p)
                .sum::<f64>() as f32
        });
        let h_norm = normalized_shannon_entropy(&probs);
        let confidence = probs.iter().copied().fold(0.0_f64, f64::max);

        Ok(CalibratedDecision {
            value: expected.clamp(0.0, f32::from(max_level.max(1))),
            probabilities: probs,
            confidence,
            entropy_norm: h_norm,
            venn_abers: None,
            abstain: resp.abstain || h_norm >= 0.35,
            tier_used: 15,
            latency_us: t0.elapsed().as_micros() as u64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lejepa::LeJepaConfig;

    #[test]
    fn normalized_shannon_entropy_handles_all_edge_cases() {
        // K <= 1 -> 0.0 (never NaN / div-by-zero)
        assert_eq!(normalized_shannon_entropy(&[]), 0.0);
        assert_eq!(normalized_shannon_entropy(&[1.0]), 0.0);

        // Zero / sub-1e-12 entries -> 0.0 entropy for one-hot
        assert_eq!(normalized_shannon_entropy(&[1.0, 0.0, 1e-15]), 0.0);

        // Uniform distribution -> 1.0
        let h_unif = normalized_shannon_entropy(&[0.25, 0.25, 0.25, 0.25]);
        assert!((h_unif - 1.0).abs() < 1e-9);

        // NaN / negative entries never produce NaN
        let h_bad = normalized_shannon_entropy(&[f64::NAN, -1.0, 0.5, 0.5]);
        assert!(h_bad.is_finite() && (0.0..=1.0).contains(&h_bad));
    }

    proptest::proptest! {
        #[test]
        fn normalized_shannon_entropy_always_in_unit_interval(
            probs in proptest::collection::vec(-10.0_f64..10.0_f64, 0..16)
        ) {
            let h = normalized_shannon_entropy(&probs);
            proptest::prop_assert!(h.is_finite());
            proptest::prop_assert!((0.0..=1.0).contains(&h));
        }
    }

    #[test]
    fn laya_http_client_rejects_external_saas_and_imds_urls() {
        assert!(
            HttpLayaSystemOneDecider::new("https://api.typesafe.ai", Duration::from_secs(2))
                .is_err()
        );
        assert!(
            HttpLayaSystemOneDecider::new("http://169.254.169.254", Duration::from_secs(2))
                .is_err()
        );
        assert!(
            HttpLayaSystemOneDecider::new("http://127.0.0.1:8085", Duration::from_secs(2)).is_ok()
        );
    }

    #[tokio::test]
    async fn native_jepa_laya_decider_runs_zero_weight_primitives() {
        let wm = Arc::new(RwLock::new(LeJepaWorldModel::new(LeJepaConfig::default())));
        let decider = NativeJepaLayaDecider::new(wm);
        let ctx = DecisionContext {
            state: FeatureVector160::default(),
            next_state: None,
            action: None,
            stage_idx: 4,
            declassified_text: None,
            ev_percentile: 0.5,
        };
        let b = decider
            .decide_bool(&ctx, "is_high_value_anomaly")
            .await
            .expect("bool");
        assert!(b.entropy_norm.is_finite());
        assert!(b.abstain); // cold-start < 200 steps

        let c = decider
            .decide_choice(&ctx, &["skip", "crawl_js", "api_inspect"])
            .await
            .expect("choice");
        assert!(c.value < 3);

        let s = decider.decide_score(&ctx, 4).await.expect("score");
        assert!((0.0..=4.0).contains(&s.value));

        // #320 #27: Non-finite FeatureVector160 inputs never leak NaN into decide_bool/choice/score!
        let nan_ctx = DecisionContext {
            state: FeatureVector160([f32::NAN; 160]),
            next_state: Some(FeatureVector160([f32::INFINITY; 160])),
            action: Some(ActionVector32([f32::NEG_INFINITY; 32])),
            stage_idx: 4,
            declassified_text: None,
            ev_percentile: f64::NAN,
        };
        let b_nan = decider
            .decide_bool(&nan_ctx, "is_high_value_anomaly")
            .await
            .expect("nan bool");
        assert!(b_nan.confidence.is_finite() && b_nan.entropy_norm.is_finite());
        let c_nan = decider
            .decide_choice(&nan_ctx, &["skip", "crawl_js"])
            .await
            .expect("nan choice");
        assert!(c_nan.confidence.is_finite() && c_nan.entropy_norm.is_finite());
        let s_nan = decider.decide_score(&nan_ctx, 4).await.expect("nan score");
        assert!(s_nan.value.is_finite() && (0.0..=4.0).contains(&s_nan.value));
        assert!(s_nan.confidence.is_finite() && s_nan.entropy_norm.is_finite());
    }

    #[tokio::test]
    async fn http_laya_decider_talks_to_local_loopback_axum_sidecar() {
        use axum::{routing::post, Json, Router};
        use tokio::net::TcpListener;

        let app = Router::new().route(
            "/v1/systemone",
            post(|| async {
                Json(serde_json::json!({
                    "probabilities": [0.1, 0.9],
                    "selected_index": 1,
                    "abstain": false
                }))
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let decider = HttpLayaSystemOneDecider::new(
            format!("http://127.0.0.1:{}", addr.port()),
            Duration::from_secs(3),
        )
        .expect("loopback laya client");
        let ctx = DecisionContext {
            state: FeatureVector160::default(),
            next_state: None,
            action: None,
            stage_idx: 5,
            declassified_text: None,
            ev_percentile: 0.9,
        };
        let res = decider
            .decide_bool(&ctx, "is_high_value_anomaly")
            .await
            .expect("laya response");
        assert!(res.value);
        assert_eq!(res.tier_used, 15);
        assert!((res.confidence - 0.9).abs() < 1e-6);

        server.abort();
    }

    #[tokio::test]
    async fn http_laya_decider_choice_score_and_error_paths() {
        use axum::{http::StatusCode, routing::post, Json, Router};
        use tokio::net::TcpListener;

        let app = Router::new()
            .route(
                "/choice/v1/systemone",
                post(|| async {
                    Json(serde_json::json!({
                        "probabilities": [0.1, 0.7, 0.2],
                        "selected_index": 1,
                        "abstain": false
                    }))
                }),
            )
            .route(
                "/score/v1/systemone",
                post(|| async {
                    Json(serde_json::json!({
                        "probabilities": [0.05, 0.15, 0.30, 0.40, 0.10],
                        "abstain": false
                    }))
                }),
            )
            .route(
                "/err500/v1/systemone",
                post(|| async { StatusCode::INTERNAL_SERVER_ERROR }),
            )
            .route(
                "/huge/v1/systemone",
                post(|| async { "x".repeat(300 * 1024) }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let ctx = DecisionContext {
            state: FeatureVector160::default(),
            next_state: None,
            action: None,
            stage_idx: 3,
            declassified_text: None,
            ev_percentile: 0.7,
        };

        let c_dec = HttpLayaSystemOneDecider::new(
            format!("http://127.0.0.1:{}/choice", addr.port()),
            Duration::from_secs(3),
        )
        .expect("choice client");
        let ch = c_dec
            .decide_choice(&ctx, &["skip", "crawl_js", "api_inspect"])
            .await
            .expect("choice");
        assert_eq!(ch.value, 1);
        assert!(c_dec.decide_choice(&ctx, &[]).await.is_err());

        let s_dec = HttpLayaSystemOneDecider::new(
            format!("http://127.0.0.1:{}/score", addr.port()),
            Duration::from_secs(3),
        )
        .expect("score client");
        let sc = s_dec.decide_score(&ctx, 4).await.expect("score");
        assert!((0.0..=4.0).contains(&sc.value));

        let err_dec = HttpLayaSystemOneDecider::new(
            format!("http://127.0.0.1:{}/err500", addr.port()),
            Duration::from_secs(3),
        )
        .expect("err client");
        assert!(matches!(
            err_dec.decide_bool(&ctx, "anom").await,
            Err(AiError::Transport(_))
        ));

        let huge_dec = HttpLayaSystemOneDecider::new(
            format!("http://127.0.0.1:{}/huge", addr.port()),
            Duration::from_secs(3),
        )
        .expect("huge client");
        assert!(matches!(
            huge_dec.decide_bool(&ctx, "anom").await,
            Err(AiError::SchemaViolation(_))
        ));

        server.abort();
    }

    #[tokio::test]
    async fn system_one_hardening_overflow_fides_url_query_and_degenerate_probs() {
        use axum::{routing::post, Json, Router};
        use lodestone_core::{Confidentiality, Untrusted};
        use tokio::net::TcpListener;

        // #273 #33: normalized_shannon_entropy must NOT overflow [1e308, 1e308] to 0.0!
        let h_huge = normalized_shannon_entropy(&[1e308, 1e308]);
        assert!((h_huge - 1.0).abs() < 1e-9, "got {h_huge}");
        let h_all_zero = normalized_shannon_entropy(&[0.0, 0.0, 0.0]);
        assert!((h_all_zero - 1.0).abs() < 1e-9);

        // #273 #33: HttpLayaSystemOneDecider rejects query/fragment/userinfo URLs.
        assert!(HttpLayaSystemOneDecider::new(
            "http://127.0.0.1:8085?foo=bar",
            Duration::from_secs(2)
        )
        .is_err());
        assert!(HttpLayaSystemOneDecider::new(
            "http://127.0.0.1:8085#frag",
            Duration::from_secs(2)
        )
        .is_err());
        assert!(HttpLayaSystemOneDecider::new(
            "http://user:pass@127.0.0.1:8085",
            Duration::from_secs(2)
        )
        .is_err());

        // #273 #10: FIDES Confidentiality::Restricted fails closed in HttpLayaSystemOneDecider::fenced_state!
        let restricted = Untrusted::with_confidentiality(
            "restricted secret".to_owned(),
            Confidentiality::Restricted,
            "http:vault",
            1_700_000_000,
        )
        .declassify_with(|s| s);
        let ctx_restricted = DecisionContext {
            state: FeatureVector160::default(),
            next_state: None,
            action: None,
            stage_idx: 2,
            declassified_text: Some(restricted),
            ev_percentile: f64::NAN,
        };
        let laya = HttpLayaSystemOneDecider::new("http://127.0.0.1:8085", Duration::from_secs(2))
            .expect("valid loopback url");
        assert!(matches!(
            laya.decide_bool(&ctx_restricted, "is_anom").await,
            Err(AiError::Core(_))
        ));
        assert!(matches!(
            laya.decide_choice(&ctx_restricted, &["a", "b"]).await,
            Err(AiError::Core(_))
        ));
        assert!(matches!(
            laya.decide_score(&ctx_restricted, 4).await,
            Err(AiError::Core(_))
        ));

        // #273 #33: HttpLayaSystemOneDecider rejects [0.0, 0.0] and [1e308, 1e308] overflow responses.
        let app = Router::new()
            .route(
                "/zeros/v1/systemone",
                post(|| async { Json(serde_json::json!({ "probabilities": [0.0, 0.0] })) }),
            )
            .route(
                "/overflow/v1/systemone",
                post(|| async { Json(serde_json::json!({ "probabilities": [1e308, 1e308] })) }),
            )
            .route(
                "/wronglen/v1/systemone",
                post(|| async { Json(serde_json::json!({ "probabilities": [0.2, 0.3, 0.5] })) }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let ok_text =
            Untrusted::new("safe body".to_owned(), "http:ok", 1_700_000_000).declassify_with(|s| s);
        let ctx_ok = DecisionContext {
            state: FeatureVector160::default(),
            next_state: None,
            action: None,
            stage_idx: 2,
            declassified_text: Some(ok_text),
            ev_percentile: 0.5,
        };
        let z_dec = HttpLayaSystemOneDecider::new(
            format!("http://127.0.0.1:{}/zeros", addr.port()),
            Duration::from_secs(2),
        )
        .expect("zeros");
        assert!(matches!(
            z_dec.decide_bool(&ctx_ok, "anom").await,
            Err(AiError::SchemaViolation(_))
        ));

        let o_dec = HttpLayaSystemOneDecider::new(
            format!("http://127.0.0.1:{}/overflow", addr.port()),
            Duration::from_secs(2),
        )
        .expect("overflow");
        assert!(matches!(
            o_dec.decide_bool(&ctx_ok, "anom").await,
            Err(AiError::SchemaViolation(_))
        ));

        let w_dec = HttpLayaSystemOneDecider::new(
            format!("http://127.0.0.1:{}/wronglen", addr.port()),
            Duration::from_secs(2),
        )
        .expect("wronglen");
        assert!(matches!(
            w_dec.decide_bool(&ctx_ok, "anom").await,
            Err(AiError::SchemaViolation(_))
        ));
        assert!(matches!(
            w_dec.decide_choice(&ctx_ok, &["a", "b"]).await,
            Err(AiError::SchemaViolation(_))
        ));

        server.abort();
    }
}
