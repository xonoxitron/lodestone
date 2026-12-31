//! **Frontier API-Key LLM Compatibility (`FrontierApiBackend`) & Local-First
//! Value-of-Escalation Routing (`AdaptiveTierSelector`)**.
//!
//! Provides opt-in Tier-3 structured JSON inference across four frontier provider wire
//! protocols ([`FrontierProvider::OpenAi`], [`FrontierProvider::Anthropic`],
//! [`FrontierProvider::Gemini`], and [`FrontierProvider::OpenAiCompatible`] for OpenRouter,
//! DeepSeek, Together, Fireworks, vLLM, or a local keyless `caplock` broker on
//! `http://127.0.0.1:8788`), paired with [`AdaptiveTierSelector`] so routine decisions stay
//! on Tier-1 LeJEPA/Laya (`~50 us`, `$0`) or Tier-2 local small LLMs (`$0`) while cloud
//! escalation fires strictly when Value-of-Escalation (`VoE`) exceeds call cost.
//!
//! Security & fail-closed invariants:
//! - `allow_remote_tier3` defaults strictly to `false` (offline fail-closed).
//! - Remote endpoints MUST use `https://`; plaintext remote HTTP is unconditionally rejected.
//! - Uses [`lodestone_core::build_feed_http_client`] (single-lookup SSRF/IMDS/private-IP
//!   hard-block pinning + `redirect::Policy::none()`) and
//!   [`lodestone_core::read_http_body_bounded`] (`2 MiB` hard ceiling).
//! - Pre-flight outbound secret scrubbing via [`lodestone_core::SecretRedactor`] is enabled
//!   by default (`strict_redact_egress = true`) so target cookies, JWTs, PEM private keys,
//!   and cloud API tokens never leave the host.
//! - API keys are held in a pure-safe-Rust zeroizing-on-drop buffer and rendered strictly as
//!   `"[REDACTED]"` in [`std::fmt::Debug`].

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use lodestone_core::{
    build_feed_http_client, read_http_body_bounded, AiError, FeedHttpClient, SecretRedactor,
};
use parking_lot::Mutex;
use reqwest::{Method, Url};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use tracing::debug;

use crate::backends::{
    infer_structured, AiTier, LlmJsonResponse, LlmRawResponse, StructuredLlmBackend, StructuredTask,
};
use crate::calibration::{
    DEFAULT_ENTROPY_ESCALATION_THRESHOLD, DEFAULT_VENN_ABERS_WIDTH_THRESHOLD,
};

/// Maximum HTTP response body size accepted from frontier API endpoints (`2 MiB`).
pub const MAX_FRONTIER_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

/// Default Anthropic Messages API version header value (`2023-06-01`).
pub const ANTHROPIC_API_VERSION: &str = "2023-06-01";

/// Default maximum output tokens requested from a frontier provider.
pub const DEFAULT_FRONTIER_MAX_TOKENS: u32 = 1024;

/// Default HTTP timeout in seconds for frontier API calls.
pub const DEFAULT_FRONTIER_TIMEOUT_SECS: u64 = 30;

/// Default Tier-3 normalized entropy escalation threshold (`H_norm >= 0.45`).
pub const DEFAULT_FRONTIER_ENTROPY_THRESHOLD: f64 = 0.45;

/// Default Tier-3 Venn-Abers epistemic interval width escalation threshold (`u_va >= 0.30`).
pub const DEFAULT_FRONTIER_WIDTH_THRESHOLD: f64 = 0.30;

// ============================================================================
// Pure-Safe-Rust Zeroizing Secret Wrapper (`#![forbid(unsafe_code)]`)
// ============================================================================

/// Pure-safe-Rust zeroizing-on-drop secret buffer that scrubs every byte before drop and
/// formats strictly as `"[REDACTED]"` in [`std::fmt::Debug`].
#[derive(Clone)]
struct ZeroizingSecret {
    bytes: Vec<u8>,
}

impl ZeroizingSecret {
    fn new(secret: String) -> Self {
        Self {
            bytes: secret.into_bytes(),
        }
    }

    fn as_str(&self) -> Option<&str> {
        std::str::from_utf8(&self.bytes)
            .ok()
            .filter(|s| !s.is_empty())
    }
}

impl Drop for ZeroizingSecret {
    fn drop(&mut self) {
        for byte in &mut self.bytes {
            *byte = 0;
        }
        // Prevent LLVM dead-store elimination from removing the zeroing loop before deallocation.
        std::hint::black_box(&mut self.bytes);
        self.bytes.clear();
    }
}

impl std::fmt::Debug for ZeroizingSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[REDACTED]")
    }
}

// ============================================================================
// Frontier Provider & Configuration (`FrontierProvider`, `FrontierApiConfig`)
// ============================================================================

/// Supported Tier-3 frontier API wire protocols.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FrontierProvider {
    /// OpenAI Chat Completions API (`POST /v1/chat/completions`, `Authorization: Bearer`).
    #[serde(rename = "openai", alias = "open_ai")]
    OpenAi,
    /// Anthropic Messages API (`POST /v1/messages`, `x-api-key`, `anthropic-version: 2023-06-01`).
    #[serde(rename = "anthropic")]
    Anthropic,
    /// Google Gemini GenerateContent API (`POST /v1beta/models/{model}:generateContent`, `x-goog-api-key`).
    #[serde(rename = "gemini")]
    Gemini,
    /// OpenAI-compatible Chat Completions endpoint (OpenRouter, DeepSeek, Together, Fireworks,
    /// vLLM, or a local keyless `caplock wrap :8788` broker).
    #[serde(rename = "openai_compatible", alias = "open_ai_compatible")]
    OpenAiCompatible,
}

impl FrontierProvider {
    /// Canonical lowercase provider identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
            Self::Gemini => "gemini",
            Self::OpenAiCompatible => "openai_compatible",
        }
    }

    /// Default environment variable read for this provider's API key.
    #[must_use]
    pub const fn default_api_key_env(self) -> &'static str {
        match self {
            Self::OpenAi => "OPENAI_API_KEY",
            Self::Anthropic => "ANTHROPIC_API_KEY",
            Self::Gemini => "GEMINI_API_KEY",
            Self::OpenAiCompatible => "LODESTONE_FRONTIER_API_KEY",
        }
    }

    /// Default base URL for this provider.
    ///
    /// [`Self::OpenAiCompatible`] defaults to the local `caplock` keyless broker address
    /// (`http://127.0.0.1:8788`) and requires `allow_loopback_broker = true` unless overridden.
    #[must_use]
    pub const fn default_base_url(self) -> &'static str {
        match self {
            Self::OpenAi => "https://api.openai.com",
            Self::Anthropic => "https://api.anthropic.com",
            Self::Gemini => "https://generativelanguage.googleapis.com",
            Self::OpenAiCompatible => "http://127.0.0.1:8788",
        }
    }

    /// Default model identifier for this provider.
    #[must_use]
    pub const fn default_model(self) -> &'static str {
        match self {
            Self::OpenAi => "gpt-4o-mini",
            Self::Anthropic => "claude-sonnet-4-20250514",
            Self::Gemini => "gemini-2.5-flash",
            Self::OpenAiCompatible => "local-broker-model",
        }
    }

    /// Indicative default `(cost_per_1k_input_usd, cost_per_1k_output_usd)` pricing pair.
    #[must_use]
    pub const fn default_pricing_per_1k_usd(self) -> (f64, f64) {
        match self {
            Self::OpenAi => (0.0025, 0.010),
            Self::Anthropic => (0.003, 0.015),
            Self::Gemini => (0.0003, 0.0025),
            Self::OpenAiCompatible => (0.001, 0.004),
        }
    }
}

const fn default_true() -> bool {
    true
}

const fn default_max_tokens() -> u32 {
    DEFAULT_FRONTIER_MAX_TOKENS
}

const fn default_timeout_secs() -> u64 {
    DEFAULT_FRONTIER_TIMEOUT_SECS
}

const fn default_cost_in() -> f64 {
    0.0025
}

const fn default_cost_out() -> f64 {
    0.010
}

/// JSON/TOML-serializable configuration for [`FrontierApiBackend`].
///
/// Fails closed offline by default (`allow_remote_tier3 = false`, `allow_loopback_broker = false`,
/// `strict_redact_egress = true`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrontierApiConfig {
    /// Target frontier API wire protocol.
    pub provider: FrontierProvider,
    /// Model identifier sent to the provider (e.g. `"gpt-4o-mini"`, `"claude-sonnet-4-20250514"`,
    /// `"gemini-2.5-flash"`).
    pub model: String,
    /// Optional base URL override (e.g. `"https://openrouter.ai/api/v1"`,
    /// `"https://api.deepseek.com"`, or `"http://127.0.0.1:8788"` for a local `caplock` broker).
    #[serde(default)]
    pub base_url_override: Option<String>,
    /// Environment variable name holding the provider API key (defaults per [`FrontierProvider`]).
    #[serde(default)]
    pub api_key_env: String,
    /// Explicit opt-in enabling HTTPS egress to a remote cloud provider (`false` by default = fail-closed).
    #[serde(default)]
    pub allow_remote_tier3: bool,
    /// Maximum completion tokens requested per call.
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    /// Per-request HTTP timeout in seconds.
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    /// Estimated USD cost per 1,000 input tokens.
    #[serde(default = "default_cost_in")]
    pub cost_per_1k_input_usd: f64,
    /// Estimated USD cost per 1,000 output tokens.
    #[serde(default = "default_cost_out")]
    pub cost_per_1k_output_usd: f64,
    /// When `true` (default), scrubs `system_prompt` and `fenced_untrusted` through
    /// [`SecretRedactor`] before any bytes leave the host.
    #[serde(default = "default_true")]
    pub strict_redact_egress: bool,
    /// Explicit opt-in allowing loopback HTTP/HTTPS brokers (e.g. `http://127.0.0.1:8788` `caplock`)
    /// without enabling remote internet egress.
    #[serde(default)]
    pub allow_loopback_broker: bool,
}

impl Default for FrontierApiConfig {
    fn default() -> Self {
        Self::for_provider(FrontierProvider::OpenAi)
    }
}

impl FrontierApiConfig {
    /// Builds a fail-closed default configuration for `provider` (`allow_remote_tier3 = false`,
    /// `strict_redact_egress = true`, `allow_loopback_broker = false`).
    #[must_use]
    pub fn for_provider(provider: FrontierProvider) -> Self {
        let (cost_in, cost_out) = provider.default_pricing_per_1k_usd();
        Self {
            provider,
            model: provider.default_model().to_owned(),
            base_url_override: None,
            api_key_env: provider.default_api_key_env().to_owned(),
            allow_remote_tier3: false,
            max_tokens: DEFAULT_FRONTIER_MAX_TOKENS,
            timeout_secs: DEFAULT_FRONTIER_TIMEOUT_SECS,
            cost_per_1k_input_usd: cost_in,
            cost_per_1k_output_usd: cost_out,
            strict_redact_egress: true,
            allow_loopback_broker: false,
        }
    }

    /// Convenience constructor for a local loopback broker (e.g. `caplock` on `http://127.0.0.1:8788`)
    /// with remote internet egress strictly disabled (`allow_remote_tier3 = false`).
    #[must_use]
    pub fn loopback_broker(
        provider: FrontierProvider,
        base_url: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        let mut cfg = Self::for_provider(provider);
        cfg.model = model.into();
        cfg.base_url_override = Some(base_url.into());
        cfg.allow_remote_tier3 = false;
        cfg.allow_loopback_broker = true;
        cfg.strict_redact_egress = true;
        cfg
    }

    /// Resolves the effective base URL (`base_url_override` if non-empty, else provider default).
    #[must_use]
    pub fn effective_base_url(&self) -> &str {
        self.base_url_override
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.provider.default_base_url())
    }

    /// Resolves the effective API key environment variable name.
    #[must_use]
    pub fn effective_api_key_env(&self) -> &str {
        let trimmed = self.api_key_env.trim();
        if trimmed.is_empty() {
            self.provider.default_api_key_env()
        } else {
            trimmed
        }
    }

    /// Estimates USD cost for `input_tokens` + `output_tokens`, guaranteeing a finite non-negative result.
    #[must_use]
    pub fn estimate_call_cost_usd(&self, input_tokens: u32, output_tokens: u32) -> f64 {
        let rate_in = sanitize_nonneg_f64(self.cost_per_1k_input_usd, 1_000.0);
        let rate_out = sanitize_nonneg_f64(self.cost_per_1k_output_usd, 1_000.0);
        let usd = (f64::from(input_tokens) / 1000.0) * rate_in
            + (f64::from(output_tokens) / 1000.0) * rate_out;
        sanitize_nonneg_f64(usd, 1e6)
    }
}

// ============================================================================
// Strict JSON Object Extraction
// ============================================================================

/// Extracts the first balanced top-level JSON object `{ ... }` from raw LLM output.
///
/// Strips optional Markdown code fences and tracks JSON string literals and backslash
/// escapes so braces inside string values or stray trailing prose cannot corrupt boundaries.
///
/// # Errors
/// Returns [`AiError::SchemaViolation`] if no complete balanced `{ ... }` object exists.
pub fn extract_json_object(raw: &str) -> Result<&str, AiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AiError::SchemaViolation(
            "frontier backend returned empty response text".into(),
        ));
    }

    let bytes = trimmed.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{').ok_or_else(|| {
        AiError::SchemaViolation("no JSON object opening brace found in frontier output".into())
    })?;

    let tail = bytes.get(start..).ok_or_else(|| {
        AiError::SchemaViolation("invalid start offset in frontier JSON output".into())
    })?;

    let mut depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;

    for (offset, &b) in tail.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => depth = depth.saturating_add(1),
            b'}' => {
                if depth == 0 {
                    return Err(AiError::SchemaViolation(
                        "unbalanced closing brace in frontier JSON output".into(),
                    ));
                }
                depth -= 1;
                if depth == 0 {
                    let end = start + offset;
                    return trimmed.get(start..=end).ok_or_else(|| {
                        AiError::SchemaViolation("invalid UTF-8 boundary in JSON object".into())
                    });
                }
            }
            _ => {}
        }
    }

    Err(AiError::SchemaViolation(
        "unterminated JSON object in frontier output".into(),
    ))
}

// ============================================================================
// Frontier API Backend (`FrontierApiBackend`)
// ============================================================================

#[derive(Debug, Default)]
struct FrontierSpendTelemetry {
    total_calls: u64,
    total_input_tokens: u64,
    total_output_tokens: u64,
    total_cost_usd: f64,
    last_call_cost_usd: f64,
}

/// Snapshot of cumulative usage and egress-redaction counters for [`FrontierApiBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrontierUsageSnapshot {
    /// Total successful calls completed by this backend.
    pub total_calls: u64,
    /// Cumulative input/prompt tokens reported or estimated.
    pub total_input_tokens: u64,
    /// Cumulative output/completion tokens reported or estimated.
    pub total_output_tokens: u64,
    /// Cumulative estimated USD spend across completed calls.
    pub total_cost_usd: f64,
    /// Estimated USD cost of the most recent completed call.
    pub last_call_cost_usd: f64,
    /// Total outbound secret patterns scrubbed by [`SecretRedactor`] before network egress.
    pub egress_redactions_total: u64,
}

/// Opt-in Tier-3 structured JSON backend supporting OpenAI, Anthropic, Gemini, and
/// OpenAI-compatible remote or loopback `caplock` broker endpoints.
///
/// Implements [`StructuredLlmBackend`] with `tier() == AiTier::Tier3DeepReview`, strict
/// HTTPS enforcement on remote endpoints, SSRF/IMDS DNS pinning via [`FeedHttpClient`],
/// `2 MiB` bounded reads, pre-flight [`SecretRedactor`] egress scrubbing, and zeroizing
/// API key storage redacted as `"[REDACTED]"` in [`std::fmt::Debug`].
pub struct FrontierApiBackend {
    config: FrontierApiConfig,
    endpoint_url: String,
    api_key: Option<ZeroizingSecret>,
    client: FeedHttpClient,
    redactor: SecretRedactor,
    is_loopback: bool,
    egress_redactions: AtomicU64,
    telemetry: Mutex<FrontierSpendTelemetry>,
}

impl std::fmt::Debug for FrontierApiBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrontierApiBackend")
            .field("provider", &self.config.provider)
            .field("model", &self.config.model)
            .field("endpoint_url", &self.endpoint_url)
            .field("api_key", &"[REDACTED]")
            .field("strict_redact_egress", &self.config.strict_redact_egress)
            .field("allow_remote_tier3", &self.config.allow_remote_tier3)
            .field("allow_loopback_broker", &self.config.allow_loopback_broker)
            .field("is_loopback", &self.is_loopback)
            .finish()
    }
}

impl FrontierApiBackend {
    /// Constructs a [`FrontierApiBackend`], loading the provider API key from the configured
    /// environment variable (`config.effective_api_key_env()`).
    ///
    /// For remote HTTPS endpoints, a non-empty API key is mandatory; for keyless loopback
    /// brokers (`allow_loopback_broker = true` on `127.0.0.1`/`localhost`/`::1`), an unset
    /// environment variable is permitted.
    ///
    /// # Errors
    /// Returns [`AiError::BackendUnavailable`] if policy flags, HTTPS requirements, host
    /// validation, model validation, or API key requirements fail.
    pub fn from_env(config: FrontierApiConfig) -> Result<Self, AiError> {
        let env_name = config.effective_api_key_env();
        let api_key = std::env::var(env_name)
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty());
        Self::with_api_key(config, api_key)
    }

    /// Constructs a [`FrontierApiBackend`] with an explicit optional API key (scrubbed on drop).
    ///
    /// # Errors
    /// Returns [`AiError::BackendUnavailable`] on any fail-closed policy, URL, scheme,
    /// hard-blocked host, header-hygiene, or missing-credential violation.
    pub fn with_api_key(
        config: FrontierApiConfig,
        api_key: Option<String>,
    ) -> Result<Self, AiError> {
        validate_model_name(config.provider, &config.model)?;

        let clean_key = match api_key {
            Some(raw) => {
                let trimmed = raw.trim().to_owned();
                if trimmed.is_empty() {
                    None
                } else {
                    if trimmed
                        .bytes()
                        .any(|b| !b.is_ascii() || b <= 0x20 || b == 0x7f)
                    {
                        return Err(AiError::BackendUnavailable(
                            "frontier API key must contain only printable non-whitespace ASCII characters"
                                .into(),
                        ));
                    }
                    Some(ZeroizingSecret::new(trimmed))
                }
            }
            None => None,
        };

        let base_url = config.effective_base_url();
        let parsed_base = parse_and_validate_base_url(base_url)?;
        let (pinned_host, is_loopback) = classify_endpoint_host(&parsed_base)?;

        if is_loopback {
            if !config.allow_loopback_broker {
                return Err(AiError::BackendUnavailable(format!(
                    "loopback broker `{pinned_host}` refused: set allow_loopback_broker = true to permit local caplock/proxy endpoints"
                )));
            }
        } else {
            if !config.allow_remote_tier3 {
                return Err(AiError::BackendUnavailable(format!(
                    "remote Tier-3 frontier provider `{}` ({pinned_host}) is disabled fail-closed (allow_remote_tier3 = false)",
                    config.provider.as_str()
                )));
            }
            if parsed_base.scheme() != "https" {
                return Err(AiError::BackendUnavailable(format!(
                    "remote Tier-3 frontier endpoint `{pinned_host}` must use https:// (got `{}://`)",
                    parsed_base.scheme()
                )));
            }
            if clean_key.is_none() {
                return Err(AiError::BackendUnavailable(format!(
                    "remote Tier-3 frontier provider `{}` requires an API key (set env `{}`)",
                    config.provider.as_str(),
                    config.effective_api_key_env()
                )));
            }
        }

        let endpoint_url = build_provider_endpoint_url(config.provider, base_url, &config.model);
        let timeout = Duration::from_secs(config.timeout_secs.clamp(1, 300));
        let client = build_feed_http_client(
            [pinned_host],
            timeout,
            concat!("lodestone-ai-frontier/", env!("CARGO_PKG_VERSION")),
            is_loopback,
        )
        .map_err(|e| AiError::BackendUnavailable(format!("HTTP client setup failed: {e}")))?;

        // Fail-closed pre-flight validation against SSRF/IMDS/private-IP & scheme rules.
        let _ = client
            .request(Method::POST, &endpoint_url)
            .map_err(|e| AiError::BackendUnavailable(format!("frontier endpoint rejected: {e}")))?;

        Ok(Self {
            config,
            endpoint_url,
            api_key: clean_key,
            client,
            redactor: SecretRedactor::new(),
            is_loopback,
            egress_redactions: AtomicU64::new(0),
            telemetry: Mutex::new(FrontierSpendTelemetry::default()),
        })
    }

    /// Borrows the resolved [`FrontierApiConfig`].
    #[must_use]
    pub const fn config(&self) -> &FrontierApiConfig {
        &self.config
    }

    /// Returns the resolved provider-native endpoint URL.
    #[must_use]
    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }

    /// Returns `true` if this backend targets a loopback broker rather than remote internet.
    #[must_use]
    pub const fn is_loopback_broker(&self) -> bool {
        self.is_loopback
    }

    /// Total secret patterns scrubbed prior to network egress.
    #[must_use]
    pub fn egress_redactions_total(&self) -> u64 {
        self.egress_redactions.load(Ordering::Relaxed)
    }

    /// Returns a point-in-time snapshot of calls, token counts, estimated USD spend, and redactions.
    #[must_use]
    pub fn usage_snapshot(&self) -> FrontierUsageSnapshot {
        let guard = self.telemetry.lock();
        FrontierUsageSnapshot {
            total_calls: guard.total_calls,
            total_input_tokens: guard.total_input_tokens,
            total_output_tokens: guard.total_output_tokens,
            total_cost_usd: guard.total_cost_usd,
            last_call_cost_usd: guard.last_call_cost_usd,
            egress_redactions_total: self.egress_redactions_total(),
        }
    }

    /// Convenience typed wrapper enforcing `extract_json_object` + strict `serde_json::from_str::<T>`
    /// (rejecting malformed JSON or unexpected fields under `#[serde(deny_unknown_fields)]`).
    ///
    /// # Errors
    /// Propagates [`AiError::BackendUnavailable`], [`AiError::Transport`], or [`AiError::SchemaViolation`].
    pub async fn infer_typed<T: DeserializeOwned>(
        &self,
        task: StructuredTask,
        schema_json: &str,
        system_prompt: &str,
        fenced_untrusted: &str,
        max_tokens: u32,
    ) -> Result<LlmJsonResponse<T>, AiError> {
        infer_structured(
            self,
            task,
            schema_json,
            system_prompt,
            fenced_untrusted,
            max_tokens,
        )
        .await
    }

    fn prepare_egress_prompts(
        &self,
        schema_json: &str,
        system_prompt: &str,
        fenced_untrusted: &str,
    ) -> (String, String) {
        let raw_system = format!(
            "{system_prompt}\nRespond ONLY with a single valid JSON object conforming strictly to this schema:\n{schema_json}"
        );
        if self.config.strict_redact_egress {
            let (safe_sys, s_cnt) = self.redactor.redact_str(&raw_system);
            let (safe_user, u_cnt) = self.redactor.redact_str(fenced_untrusted);
            let total = s_cnt.saturating_add(u_cnt);
            if total > 0 {
                self.egress_redactions
                    .fetch_add(u64::try_from(total).unwrap_or(u64::MAX), Ordering::Relaxed);
                debug!(
                    provider = self.config.provider.as_str(),
                    redactions = total,
                    "scrubbed sensitive patterns prior to frontier API egress"
                );
            }
            (safe_sys, safe_user)
        } else {
            (raw_system, fenced_untrusted.to_owned())
        }
    }

    fn build_request_body(
        &self,
        system_text: &str,
        user_text: &str,
        effective_max_tokens: u32,
    ) -> serde_json::Value {
        match self.config.provider {
            FrontierProvider::OpenAi | FrontierProvider::OpenAiCompatible => {
                serde_json::json!({
                    "model": self.config.model,
                    "temperature": 0.0,
                    "max_tokens": effective_max_tokens,
                    "response_format": { "type": "json_object" },
                    "messages": [
                        { "role": "system", "content": system_text },
                        { "role": "user", "content": user_text }
                    ]
                })
            }
            FrontierProvider::Anthropic => {
                serde_json::json!({
                    "model": self.config.model,
                    "max_tokens": effective_max_tokens,
                    "temperature": 0.0,
                    "system": system_text,
                    "messages": [
                        { "role": "user", "content": user_text }
                    ]
                })
            }
            FrontierProvider::Gemini => {
                serde_json::json!({
                    "systemInstruction": {
                        "parts": [
                            { "text": system_text }
                        ]
                    },
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                { "text": user_text }
                            ]
                        }
                    ],
                    "generationConfig": {
                        "temperature": 0.0,
                        "maxOutputTokens": effective_max_tokens,
                        "responseMimeType": "application/json"
                    }
                })
            }
        }
    }

    fn parse_provider_response(
        &self,
        body_text: &str,
        fallback_input_tokens: u32,
    ) -> Result<(String, u32, u32), AiError> {
        match self.config.provider {
            FrontierProvider::OpenAi | FrontierProvider::OpenAiCompatible => {
                let parsed: OpenAiChatResponse = serde_json::from_str(body_text).map_err(|e| {
                    AiError::SchemaViolation(format!("invalid OpenAI chat response JSON: {e}"))
                })?;
                let content = parsed
                    .choices
                    .into_iter()
                    .next()
                    .and_then(|c| c.message.content)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        AiError::SchemaViolation(
                            "OpenAI chat response contained empty choices or null message content"
                                .into(),
                        )
                    })?;
                let (in_toks, out_toks) = match parsed.usage {
                    Some(u) if u.prompt_tokens > 0 || u.completion_tokens > 0 => {
                        (u.prompt_tokens, u.completion_tokens)
                    }
                    Some(u) if u.total_tokens > 0 => {
                        let out = estimate_tokens_from_len(content.len()).min(u.total_tokens);
                        (u.total_tokens.saturating_sub(out), out)
                    }
                    _ => (
                        fallback_input_tokens,
                        estimate_tokens_from_len(content.len()),
                    ),
                };
                Ok((content, in_toks, out_toks))
            }
            FrontierProvider::Anthropic => {
                let parsed: AnthropicMessageResponse =
                    serde_json::from_str(body_text).map_err(|e| {
                        AiError::SchemaViolation(format!(
                            "invalid Anthropic messages response JSON: {e}"
                        ))
                    })?;
                let content = parsed
                    .content
                    .into_iter()
                    .find_map(|block| {
                        let is_text = block.kind.as_deref().is_none_or(|t| t == "text");
                        if is_text {
                            block.text.filter(|s| !s.trim().is_empty())
                        } else {
                            None
                        }
                    })
                    .ok_or_else(|| {
                        AiError::SchemaViolation(
                            "Anthropic messages response contained no text content block".into(),
                        )
                    })?;
                let (in_toks, out_toks) = match parsed.usage {
                    Some(u) if u.input_tokens > 0 || u.output_tokens > 0 => {
                        (u.input_tokens, u.output_tokens)
                    }
                    _ => (
                        fallback_input_tokens,
                        estimate_tokens_from_len(content.len()),
                    ),
                };
                Ok((content, in_toks, out_toks))
            }
            FrontierProvider::Gemini => {
                let parsed: GeminiGenerateResponse =
                    serde_json::from_str(body_text).map_err(|e| {
                        AiError::SchemaViolation(format!(
                            "invalid Gemini generateContent response JSON: {e}"
                        ))
                    })?;
                let parts = parsed
                    .candidates
                    .into_iter()
                    .next()
                    .and_then(|cand| cand.content)
                    .map(|c| c.parts)
                    .unwrap_or_default();
                let mut fallback_thought: Option<String> = None;
                let mut selected: Option<String> = None;
                for part in parts {
                    if let Some(txt) = part.text.filter(|s| !s.trim().is_empty()) {
                        if !part.thought {
                            selected = Some(txt);
                            break;
                        }
                        if fallback_thought.is_none() {
                            fallback_thought = Some(txt);
                        }
                    }
                }
                let content = selected.or(fallback_thought).ok_or_else(|| {
                    AiError::SchemaViolation(
                        "Gemini generateContent response contained no candidate text part".into(),
                    )
                })?;
                let (in_toks, out_toks) = match parsed.usage_metadata {
                    Some(u) if u.prompt_token_count > 0 || u.candidates_token_count > 0 => {
                        (u.prompt_token_count, u.candidates_token_count)
                    }
                    Some(u) if u.total_token_count > 0 => {
                        let out = estimate_tokens_from_len(content.len()).min(u.total_token_count);
                        (u.total_token_count.saturating_sub(out), out)
                    }
                    _ => (
                        fallback_input_tokens,
                        estimate_tokens_from_len(content.len()),
                    ),
                };
                Ok((content, in_toks, out_toks))
            }
        }
    }
}

#[async_trait]
impl StructuredLlmBackend for FrontierApiBackend {
    /// Returns [`AiTier::Tier3DeepReview`] (Tier-3 frontier escalation slot).
    fn tier(&self) -> AiTier {
        AiTier::Tier3DeepReview
    }

    fn backend_name(&self) -> &'static str {
        match self.config.provider {
            FrontierProvider::OpenAi => "frontier_openai",
            FrontierProvider::Anthropic => "frontier_anthropic",
            FrontierProvider::Gemini => "frontier_gemini",
            FrontierProvider::OpenAiCompatible => "frontier_openai_compatible",
        }
    }

    fn is_available(&self) -> bool {
        let policy_ok = if self.is_loopback {
            self.config.allow_loopback_broker
        } else {
            self.config.allow_remote_tier3 && self.api_key.is_some()
        };
        policy_ok
            && self
                .client
                .request(Method::POST, &self.endpoint_url)
                .is_ok()
    }

    async fn infer_json_raw(
        &self,
        _task: StructuredTask,
        schema_json: &str,
        system_prompt: &str,
        fenced_untrusted: &str,
        max_tokens: u32,
    ) -> Result<LlmRawResponse, AiError> {
        if !self.is_available() {
            return Err(AiError::BackendUnavailable(format!(
                "{} backend is unavailable or disabled by policy",
                self.backend_name()
            )));
        }

        let t0 = Instant::now();
        let (system_text, user_text) =
            self.prepare_egress_prompts(schema_json, system_prompt, fenced_untrusted);
        let cfg_cap = self.config.max_tokens.clamp(16, 16_384);
        let effective_max_tokens = max_tokens.clamp(16, 16_384).min(cfg_cap);
        let fallback_in_toks =
            estimate_tokens_from_len(system_text.len().saturating_add(user_text.len()));

        let body = self.build_request_body(&system_text, &user_text, effective_max_tokens);

        let mut req = self
            .client
            .request(Method::POST, &self.endpoint_url)
            .map_err(|e| AiError::BackendUnavailable(format!("endpoint rejected: {e}")))?
            .header("accept", "application/json")
            .json(&body);

        match self.config.provider {
            FrontierProvider::OpenAi | FrontierProvider::OpenAiCompatible => {
                if let Some(key) = self.api_key.as_ref().and_then(ZeroizingSecret::as_str) {
                    req = req.bearer_auth(key);
                }
            }
            FrontierProvider::Anthropic => {
                req = req.header("anthropic-version", ANTHROPIC_API_VERSION);
                if let Some(key) = self.api_key.as_ref().and_then(ZeroizingSecret::as_str) {
                    req = req.header("x-api-key", key);
                }
            }
            FrontierProvider::Gemini => {
                if let Some(key) = self.api_key.as_ref().and_then(ZeroizingSecret::as_str) {
                    req = req.header("x-goog-api-key", key);
                }
            }
        }

        let resp = req.send().await.map_err(|e| {
            AiError::Transport(format!("{} HTTP request failed: {e}", self.backend_name()))
        })?;

        let status = resp.status();
        if !status.is_success() {
            return Err(AiError::Transport(format!(
                "{} returned HTTP {}",
                self.backend_name(),
                status.as_u16()
            )));
        }

        let raw_bytes = read_http_body_bounded(resp, MAX_FRONTIER_RESPONSE_BYTES)
            .await
            .map_err(|e| {
                AiError::SchemaViolation(format!(
                    "{} response body rejected: {e}",
                    self.backend_name()
                ))
            })?;
        let text = String::from_utf8(raw_bytes).map_err(|e| {
            AiError::SchemaViolation(format!(
                "{} response was not valid UTF-8: {e}",
                self.backend_name()
            ))
        })?;

        let (raw_model_text, in_toks, out_toks) =
            self.parse_provider_response(&text, fallback_in_toks)?;
        let extracted = extract_json_object(&raw_model_text)?;
        // Fail-closed JSON syntax verification before handing to typed caller.
        let _: serde_json::Value = serde_json::from_str(extracted).map_err(|e| {
            AiError::SchemaViolation(format!(
                "{} returned malformed JSON object: {e}",
                self.backend_name()
            ))
        })?;

        let call_cost = self.config.estimate_call_cost_usd(in_toks, out_toks);
        {
            let mut guard = self.telemetry.lock();
            guard.total_calls = guard.total_calls.saturating_add(1);
            guard.total_input_tokens = guard.total_input_tokens.saturating_add(u64::from(in_toks));
            guard.total_output_tokens = guard
                .total_output_tokens
                .saturating_add(u64::from(out_toks));
            guard.total_cost_usd += call_cost;
            guard.last_call_cost_usd = call_cost;
        }

        Ok(LlmRawResponse {
            json_text: extracted.to_owned(),
            tier: AiTier::Tier3DeepReview,
            tokens_used: in_toks.saturating_add(out_toks),
            latency_us: u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX),
        })
    }
}

#[derive(Debug, Deserialize)]
struct OpenAiChatResponse {
    #[serde(default)]
    choices: Vec<OpenAiChatChoice>,
    #[serde(default)]
    usage: Option<OpenAiUsage>,
}

#[derive(Debug, Deserialize)]
struct OpenAiChatChoice {
    message: OpenAiChatMessage,
}

#[derive(Debug, Deserialize)]
struct OpenAiChatMessage {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiUsage {
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default)]
    completion_tokens: u32,
    #[serde(default)]
    total_tokens: u32,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessageResponse {
    #[serde(default)]
    content: Vec<AnthropicContentBlock>,
    #[serde(default)]
    usage: Option<AnthropicUsage>,
}

#[derive(Debug, Deserialize)]
struct AnthropicContentBlock {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicUsage {
    #[serde(default)]
    input_tokens: u32,
    #[serde(default)]
    output_tokens: u32,
}

#[derive(Debug, Deserialize)]
struct GeminiGenerateResponse {
    #[serde(default)]
    candidates: Vec<GeminiCandidate>,
    #[serde(rename = "usageMetadata", default)]
    usage_metadata: Option<GeminiUsageMetadata>,
}

#[derive(Debug, Deserialize)]
struct GeminiCandidate {
    #[serde(default)]
    content: Option<GeminiContent>,
}

#[derive(Debug, Deserialize)]
struct GeminiContent {
    #[serde(default)]
    parts: Vec<GeminiPart>,
}

#[derive(Debug, Deserialize)]
struct GeminiPart {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    thought: bool,
}

#[derive(Debug, Deserialize)]
struct GeminiUsageMetadata {
    #[serde(rename = "promptTokenCount", default)]
    prompt_token_count: u32,
    #[serde(rename = "candidatesTokenCount", default)]
    candidates_token_count: u32,
    #[serde(rename = "totalTokenCount", default)]
    total_token_count: u32,
}

fn validate_model_name(provider: FrontierProvider, model: &str) -> Result<(), AiError> {
    let trimmed = model.trim();
    if trimmed.is_empty() || trimmed.len() > 160 {
        return Err(AiError::BackendUnavailable(
            "frontier model identifier must be 1..=160 characters".into(),
        ));
    }
    if trimmed
        .bytes()
        .any(|b| b <= 0x20 || b == 0x7f || matches!(b, b'?' | b'#' | b'\\' | b'%' | b'@'))
        || trimmed.contains("..")
    {
        return Err(AiError::BackendUnavailable(
            "frontier model identifier contains forbidden characters".into(),
        ));
    }
    if provider == FrontierProvider::Gemini {
        let seg = trimmed.strip_prefix("models/").unwrap_or(trimmed);
        if seg.is_empty()
            || seg == "."
            || seg == ".."
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            return Err(AiError::BackendUnavailable(format!(
                "Gemini model identifier `{trimmed}` contains invalid path characters"
            )));
        }
    }
    Ok(())
}

fn parse_and_validate_base_url(raw: &str) -> Result<Url, AiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AiError::BackendUnavailable(
            "frontier base URL cannot be empty".into(),
        ));
    }
    let parsed = Url::parse(trimmed)
        .map_err(|e| AiError::BackendUnavailable(format!("invalid frontier base URL: {e}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(AiError::BackendUnavailable(format!(
            "unsupported frontier URL scheme `{}`",
            parsed.scheme()
        )));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(AiError::BackendUnavailable(
            "frontier URL userinfo (`user:pass@`) is forbidden".into(),
        ));
    }
    if parsed.port() == Some(0) {
        return Err(AiError::BackendUnavailable(
            "frontier URL port 0 is forbidden".into(),
        ));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(AiError::BackendUnavailable(
            "frontier base URL must not contain a query string or fragment".into(),
        ));
    }
    Ok(parsed)
}

#[inline]
fn estimate_tokens_from_len(byte_len: usize) -> u32 {
    u32::try_from((byte_len / 4).max(1)).unwrap_or(u32::MAX)
}

fn classify_endpoint_host(parsed: &Url) -> Result<(String, bool), AiError> {
    let raw_host = parsed
        .host_str()
        .ok_or_else(|| AiError::BackendUnavailable("frontier URL has no host".into()))?;
    let stripped = raw_host
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('.');
    if stripped.is_empty() {
        return Err(AiError::BackendUnavailable(
            "frontier URL host is empty".into(),
        ));
    }
    if let Ok(v4) = stripped.parse::<std::net::Ipv4Addr>() {
        return Ok((v4.to_string(), v4.is_loopback()));
    }
    if let Ok(v6) = stripped.parse::<std::net::Ipv6Addr>() {
        return Ok((v6.to_string(), v6.is_loopback()));
    }
    let norm = stripped.to_ascii_lowercase();
    let is_loopback = norm == "localhost";
    Ok((norm, is_loopback))
}

fn build_provider_endpoint_url(provider: FrontierProvider, base_url: &str, model: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    match provider {
        FrontierProvider::OpenAi | FrontierProvider::OpenAiCompatible => {
            if trimmed.ends_with("/chat/completions") {
                trimmed.to_owned()
            } else if trimmed.ends_with("/v1") {
                format!("{trimmed}/chat/completions")
            } else {
                format!("{trimmed}/v1/chat/completions")
            }
        }
        FrontierProvider::Anthropic => {
            if trimmed.ends_with("/messages") {
                trimmed.to_owned()
            } else if trimmed.ends_with("/v1") {
                format!("{trimmed}/messages")
            } else {
                format!("{trimmed}/v1/messages")
            }
        }
        FrontierProvider::Gemini => {
            let clean_model = model.trim().strip_prefix("models/").unwrap_or(model.trim());
            if trimmed.ends_with(":generateContent") {
                trimmed.to_owned()
            } else if trimmed.ends_with("/v1beta") {
                format!("{trimmed}/models/{clean_model}:generateContent")
            } else {
                format!("{trimmed}/v1beta/models/{clean_model}:generateContent")
            }
        }
    }
}

// ============================================================================
// Adaptive Local-First vs Frontier Cost/Quality Escalation (`AdaptiveTierSelector`)
// ============================================================================

/// Execution tier selected by [`AdaptiveTierSelector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveTier {
    /// Tier 1: pure-Rust LeJEPA + SIGReg + Native Laya System-1 heads (`~50 us`, `$0`).
    Tier1LeJepaLaya,
    /// Tier 2: local small LLM (`ASMIE` / 2B–4B quantized GGUF / loopback sidecar, `$0`).
    Tier2LocalSmallLlm,
    /// Tier 3: opt-in Frontier API-Key LLM (`OpenAI`, `Anthropic`, `Gemini`, `OpenAiCompatible`).
    Tier3FrontierApi,
}

impl AdaptiveTier {
    /// Returns `true` for zero-API-cost local execution tiers (`Tier1LeJepaLaya` and `Tier2LocalSmallLlm`).
    #[must_use]
    pub const fn is_local(self) -> bool {
        matches!(self, Self::Tier1LeJepaLaya | Self::Tier2LocalSmallLlm)
    }

    /// Maps this adaptive tier to the corresponding [`AiTier`].
    #[must_use]
    pub const fn to_ai_tier(self) -> AiTier {
        match self {
            Self::Tier1LeJepaLaya => AiTier::Tier1NativeJepa,
            Self::Tier2LocalSmallLlm => AiTier::Tier2MicroSlm,
            Self::Tier3FrontierApi => AiTier::Tier3DeepReview,
        }
    }

    /// Canonical lowercase label for telemetry and receipts.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tier1LeJepaLaya => "tier1_lejepa_laya",
            Self::Tier2LocalSmallLlm => "tier2_local_small_llm",
            Self::Tier3FrontierApi => "tier3_frontier_api",
        }
    }
}

/// Rolling per-tier calibration, hit-rate, latency, cost, and auto-demotion telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TierPerformanceStats {
    /// Total completed decisions recorded on this tier.
    pub calls: u64,
    /// Rolling window Brier score in `[0.0, 1.0]` (lower is better; `0.0` before samples arrive).
    pub rolling_brier: f64,
    /// Count of corroborated positive findings/hits attributed to this tier.
    pub corroborated_hits: u64,
    /// Cumulative inference latency in milliseconds.
    pub total_latency_ms: f64,
    /// Cumulative realized API cost in USD (`$0.0` for local Tier 1 & Tier 2).
    pub total_cost_usd: f64,
    /// `true` when `AutoDemotion` has demoted this tier due to degraded rolling Brier score.
    pub auto_demoted: bool,
}

impl Default for TierPerformanceStats {
    fn default() -> Self {
        Self {
            calls: 0,
            rolling_brier: 0.0,
            corroborated_hits: 0,
            total_latency_ms: 0.0,
            total_cost_usd: 0.0,
            auto_demoted: false,
        }
    }
}

impl TierPerformanceStats {
    /// Mean latency in milliseconds across recorded calls (`0.0` when `calls == 0`).
    #[must_use]
    pub fn mean_latency_ms(&self) -> f64 {
        if self.calls == 0 {
            return 0.0;
        }
        sanitize_nonneg_f64(self.total_latency_ms / (self.calls as f64), 1e12)
    }

    /// Fraction of calls resulting in corroborated hits (`0.0` when `calls == 0`).
    #[must_use]
    pub fn corroborated_hit_rate(&self) -> f64 {
        if self.calls == 0 {
            return 0.0;
        }
        sanitize_unit_f64((self.corroborated_hits as f64) / (self.calls as f64))
    }
}

/// Configuration for [`AdaptiveTierSelector`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveTierConfig {
    /// Entropy threshold `H_norm >= tier2_entropy_threshold` routing uncertain tasks to Tier 2.
    pub tier2_entropy_threshold: f64,
    /// Venn-Abers width threshold `u_va >= tier2_venn_abers_width_threshold` routing to Tier 2.
    pub tier2_venn_abers_width_threshold: f64,
    /// Entropy threshold `H_norm >= entropy_threshold` gating Tier-3 Frontier API escalation.
    pub entropy_threshold: f64,
    /// Venn-Abers width threshold `u_va >= width_threshold` gating Tier-3 Frontier API escalation.
    pub width_threshold: f64,
    /// Sliding window size used to compute rolling Brier score per tier.
    pub brier_window: usize,
    /// Minimum labeled outcomes required on a tier before `AutoDemotion` compares its Brier score.
    pub demotion_min_samples: u64,
    /// Allowed Brier degradation margin above Tier-1 baseline before auto-demotion triggers.
    pub brier_demotion_margin: f64,
    /// Reference Brier ceiling (`0.25` = uninformative coin flip; default `0.30`) used for Tier-1
    /// self-protection and when Tier 1 has not yet accumulated `demotion_min_samples`.
    pub tier1_max_brier: f64,
    /// Maximum USD budget allotted to Tier-3 Frontier API calls in this window.
    pub total_usd_budget: f64,
    /// Counterfactual USD cost of a pure-frontier call used to account `estimated_frontier_usd_saved`.
    pub baseline_frontier_call_cost_usd: f64,
    /// Prior expected accuracy lift (`[0.0, 1.0]`) used when [`EscalationContext::expected_accuracy_lift`]
    /// is `None` and empirical Tier-3 calibration support is still cold.
    pub default_expected_accuracy_lift: f64,
    /// Whether a local Tier-2 small LLM (`ASMIE` / 2B–4B GGUF / loopback sidecar) is available.
    pub tier2_available: bool,
    /// Whether a Tier-3 Frontier API backend is opted in and available (`false` by default).
    pub frontier_available: bool,
}

impl Default for AdaptiveTierConfig {
    fn default() -> Self {
        Self {
            tier2_entropy_threshold: DEFAULT_ENTROPY_ESCALATION_THRESHOLD,
            tier2_venn_abers_width_threshold: DEFAULT_VENN_ABERS_WIDTH_THRESHOLD,
            entropy_threshold: DEFAULT_FRONTIER_ENTROPY_THRESHOLD,
            width_threshold: DEFAULT_FRONTIER_WIDTH_THRESHOLD,
            brier_window: 64,
            demotion_min_samples: 16,
            brier_demotion_margin: 0.02,
            tier1_max_brier: 0.30,
            total_usd_budget: 5.0,
            baseline_frontier_call_cost_usd: 0.015,
            default_expected_accuracy_lift: 0.15,
            tier2_available: true,
            frontier_available: false,
        }
    }
}

impl AdaptiveTierConfig {
    /// Returns a strictly finite, range-sanitized copy of this configuration.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let tier2_entropy_threshold = if self.tier2_entropy_threshold.is_finite() {
            self.tier2_entropy_threshold.clamp(0.0, 1.0)
        } else {
            DEFAULT_ENTROPY_ESCALATION_THRESHOLD
        };
        let tier2_venn_abers_width_threshold = if self.tier2_venn_abers_width_threshold.is_finite()
        {
            self.tier2_venn_abers_width_threshold.clamp(0.0, 1.0)
        } else {
            DEFAULT_VENN_ABERS_WIDTH_THRESHOLD
        };
        let entropy_threshold = if self.entropy_threshold.is_finite() {
            self.entropy_threshold.clamp(0.0, 1.0)
        } else {
            DEFAULT_FRONTIER_ENTROPY_THRESHOLD
        };
        let width_threshold = if self.width_threshold.is_finite() {
            self.width_threshold.clamp(0.0, 1.0)
        } else {
            DEFAULT_FRONTIER_WIDTH_THRESHOLD
        };
        let brier_window = self.brier_window.clamp(4, 2_048);
        let demotion_min_samples = self.demotion_min_samples.clamp(4, 2_048);
        let brier_demotion_margin = if self.brier_demotion_margin.is_finite() {
            self.brier_demotion_margin.clamp(0.0, 0.50)
        } else {
            0.02
        };
        let tier1_max_brier = if self.tier1_max_brier.is_finite() {
            self.tier1_max_brier.clamp(0.05, 0.95)
        } else {
            0.30
        };
        let total_usd_budget = sanitize_nonneg_f64(self.total_usd_budget, 1_000_000.0);
        let baseline_frontier_call_cost_usd =
            sanitize_nonneg_f64(self.baseline_frontier_call_cost_usd, 1_000.0);
        let default_expected_accuracy_lift = if self.default_expected_accuracy_lift.is_finite() {
            self.default_expected_accuracy_lift.clamp(0.0, 1.0)
        } else {
            0.15
        };

        Self {
            tier2_entropy_threshold,
            tier2_venn_abers_width_threshold,
            entropy_threshold,
            width_threshold,
            brier_window,
            demotion_min_samples,
            brier_demotion_margin,
            tier1_max_brier,
            total_usd_budget,
            baseline_frontier_call_cost_usd,
            default_expected_accuracy_lift,
            tier2_available: self.tier2_available,
            frontier_available: self.frontier_available,
        }
    }
}

/// Decision-time uncertainty, EV, and cost inputs evaluated by [`AdaptiveTierSelector::select_tier`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EscalationContext {
    /// Normalized Shannon entropy `H_norm in [0.0, 1.0]` from Tier-1 System-1 heads.
    pub h_norm: f64,
    /// Distribution-free Venn-Abers epistemic width `u_va = |p_1 - p_0| in [0.0, 1.0]`.
    pub venn_abers_width: f64,
    /// Expected monetary bounty value of this target/finding in USD.
    pub ev_usd: f64,
    /// Optional explicit accuracy lift `in [0.0, 1.0]` expected from Tier-3 Frontier over local AI.
    /// When `None`, derived empirically from rolling Brier difference (or cold-start prior).
    pub expected_accuracy_lift: Option<f64>,
    /// Estimated USD cost of invoking the Tier-3 Frontier API for this task.
    pub estimated_call_cost_usd: f64,
}

/// Audit reason explaining why [`AdaptiveTierSelector`] chose a particular [`AdaptiveTier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EscalationReason {
    /// Low uncertainty: resolved locally on Tier-1 LeJEPA/Laya (`~50 us`, `$0`).
    RoutineLocalTier1,
    /// Moderate uncertainty or local fallback: resolved on Tier-2 local small LLM (`$0`).
    UncertainLocalTier2,
    /// High uncertainty + positive VoE + available + funded: escalated to Tier-3 Frontier API.
    FrontierVoeEscalated,
    /// Tier-3 uncertainty met, but `ev_usd * expected_accuracy_lift <= estimated_call_cost_usd`.
    FallbackVoeNegative,
    /// Tier-3 uncertainty & VoE met, but `remaining_usd_budget < estimated_call_cost_usd`.
    FallbackBudgetExhausted,
    /// Tier-3 uncertainty & VoE met, but Frontier API is disabled or unavailable.
    FallbackFrontierUnavailable,
    /// Tier-3 Frontier was auto-demoted after rolling Brier degraded below Tier-1 baseline.
    FallbackTier3AutoDemoted,
    /// Tier-1 was auto-demoted; routed to healthy Tier-2 local small LLM.
    Tier1AutoDemotedToTier2,
    /// Non-finite or invalid cost/EV inputs failed closed onto local execution.
    FallbackInvalidInputs,
}

/// Full Value-of-Escalation decision returned by [`AdaptiveTierSelector::select_tier`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EscalationDecision {
    /// Selected execution tier.
    pub selected_tier: AdaptiveTier,
    /// Structured reason explaining the routing outcome.
    pub reason: EscalationReason,
    /// Gross expected value gain `ev_usd * expected_accuracy_lift` in USD (always finite).
    pub value_of_escalation_usd: f64,
    /// Net Value-of-Escalation `value_of_escalation_usd - estimated_call_cost_usd` in USD (always finite).
    pub net_voe_usd: f64,
    /// Effective accuracy lift used in the VoE calculation (always finite in `[0.0, 1.0]`).
    pub expected_accuracy_lift: f64,
    /// Sanitized estimated Tier-3 call cost in USD (always finite `>= 0.0`).
    pub estimated_call_cost_usd: f64,
    /// Remaining Tier-3 USD budget at decision time (always finite `>= 0.0`).
    pub remaining_usd_budget: f64,
    /// Whether `(h_norm >= entropy_threshold || venn_abers_width >= width_threshold)` held.
    pub uncertainty_triggered: bool,
    /// Whether `ev_usd * expected_accuracy_lift > estimated_call_cost_usd` held.
    pub voe_positive: bool,
}

/// Aggregate local-vs-frontier summary exported for telemetry, TUI, and MCP scorecards.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveSelectorSummary {
    /// Rolling telemetry for Tier-1 LeJEPA/Laya.
    pub tier1: TierPerformanceStats,
    /// Rolling telemetry for Tier-2 local small LLM.
    pub tier2: TierPerformanceStats,
    /// Rolling telemetry for Tier-3 Frontier API.
    pub tier3: TierPerformanceStats,
    /// Percentage (`0.0..=100.0`) of completed decisions resolved locally without cloud calls.
    pub local_resolution_pct: f64,
    /// Estimated USD saved versus routing every decision to a pure-frontier agent.
    pub estimated_frontier_usd_saved: f64,
    /// Remaining Tier-3 USD budget in the current window.
    pub remaining_usd_budget: f64,
}

#[derive(Debug, Clone)]
struct TierTracker {
    stats: TierPerformanceStats,
    brier_window: VecDeque<f64>,
}

impl TierTracker {
    fn new(capacity: usize) -> Self {
        Self {
            stats: TierPerformanceStats::default(),
            brier_window: VecDeque::with_capacity(capacity),
        }
    }

    fn record(
        &mut self,
        window_cap: usize,
        pred_prob: f64,
        corroborated_hit: bool,
        latency_ms: f64,
        cost_usd: f64,
    ) {
        let p = sanitize_unit_f64(pred_prob);
        let y = if corroborated_hit { 1.0 } else { 0.0 };
        let sq_err = (p - y) * (p - y);

        if self.brier_window.len() >= window_cap {
            self.brier_window.pop_front();
        }
        self.brier_window.push_back(sq_err);

        let sum: f64 = self.brier_window.iter().sum();
        let mean_brier = if self.brier_window.is_empty() {
            0.0
        } else {
            sum / (self.brier_window.len() as f64)
        };

        self.stats.calls = self.stats.calls.saturating_add(1);
        self.stats.rolling_brier = sanitize_unit_f64(mean_brier);
        if corroborated_hit {
            self.stats.corroborated_hits = self.stats.corroborated_hits.saturating_add(1);
        }
        self.stats.total_latency_ms = sanitize_nonneg_f64(
            self.stats.total_latency_ms + sanitize_nonneg_f64(latency_ms, 1e9),
            1e15,
        );
        self.stats.total_cost_usd = sanitize_nonneg_f64(
            self.stats.total_cost_usd + sanitize_nonneg_f64(cost_usd, 1e6),
            1e12,
        );
    }
}

/// Local-first cost/quality tier selector implementing Value-of-Escalation (`VoE`) routing
/// and rolling Brier `AutoDemotion` protection across Tier 1, Tier 2, and Tier 3 Frontier API.
#[derive(Debug, Clone)]
pub struct AdaptiveTierSelector {
    cfg: AdaptiveTierConfig,
    tier1: TierTracker,
    tier2: TierTracker,
    tier3: TierTracker,
    window_usd_spent: f64,
    estimated_frontier_usd_saved: f64,
}

impl Default for AdaptiveTierSelector {
    fn default() -> Self {
        Self::new(AdaptiveTierConfig::default())
    }
}

impl AdaptiveTierSelector {
    /// Creates an [`AdaptiveTierSelector`] with a sanitized [`AdaptiveTierConfig`].
    #[must_use]
    pub fn new(cfg: AdaptiveTierConfig) -> Self {
        let cfg = cfg.sanitized();
        let cap = cfg.brier_window;
        Self {
            tier1: TierTracker::new(cap),
            tier2: TierTracker::new(cap),
            tier3: TierTracker::new(cap),
            window_usd_spent: 0.0,
            estimated_frontier_usd_saved: 0.0,
            cfg,
        }
    }

    /// Borrows the sanitized [`AdaptiveTierConfig`].
    #[must_use]
    pub const fn config(&self) -> &AdaptiveTierConfig {
        &self.cfg
    }

    /// Updates runtime availability of the Tier-3 Frontier API backend.
    pub fn set_frontier_available(&mut self, available: bool) {
        self.cfg.frontier_available = available;
    }

    /// Updates runtime availability of the Tier-2 local small LLM backend.
    pub fn set_tier2_available(&mut self, available: bool) {
        self.cfg.tier2_available = available;
    }

    /// Resets the window USD budget for Tier-3 Frontier API calls and clears current-window
    /// spend while preserving cumulative lifetime `tier3.total_cost_usd`.
    pub fn reset_usd_budget(&mut self, new_total_usd_budget: f64) {
        self.cfg.total_usd_budget = sanitize_nonneg_f64(new_total_usd_budget, 1_000_000.0);
        self.window_usd_spent = 0.0;
    }

    /// Remaining Tier-3 USD budget in the current window (`total_usd_budget - window_usd_spent`).
    #[must_use]
    pub fn remaining_usd_budget(&self) -> f64 {
        let rem = self.cfg.total_usd_budget - self.window_usd_spent;
        sanitize_nonneg_f64(rem, 1_000_000.0)
    }

    /// Returns a copy of [`TierPerformanceStats`] for `tier`.
    #[must_use]
    pub fn tier_stats(&self, tier: AdaptiveTier) -> TierPerformanceStats {
        match tier {
            AdaptiveTier::Tier1LeJepaLaya => self.tier1.stats.clone(),
            AdaptiveTier::Tier2LocalSmallLlm => self.tier2.stats.clone(),
            AdaptiveTier::Tier3FrontierApi => self.tier3.stats.clone(),
        }
    }

    /// Percentage (`0.0..=100.0`) of completed decisions resolved locally (`Tier 1 + Tier 2`).
    #[must_use]
    pub fn local_resolution_pct(&self) -> f64 {
        let local = self
            .tier1
            .stats
            .calls
            .saturating_add(self.tier2.stats.calls);
        let total = local.saturating_add(self.tier3.stats.calls);
        if total == 0 {
            return 0.0;
        }
        let pct = (local as f64 / total as f64) * 100.0;
        if pct.is_finite() {
            pct.clamp(0.0, 100.0)
        } else {
            0.0
        }
    }

    /// Cumulative estimated USD saved by resolving decisions locally instead of calling a frontier LLM.
    #[must_use]
    pub fn estimated_frontier_usd_saved(&self) -> f64 {
        sanitize_nonneg_f64(self.estimated_frontier_usd_saved, 1e12)
    }

    /// Computes the effective accuracy lift expected from Tier-3 Frontier API over local tiers.
    #[must_use]
    pub fn effective_expected_accuracy_lift(&self, explicit_lift: Option<f64>) -> f64 {
        if let Some(raw) = explicit_lift {
            return if raw.is_finite() {
                raw.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        // Once Tier 3 has sufficient calibration support, compute empirical Brier advantage
        // over the best healthy local baseline (lower Brier = higher accuracy).
        if self.tier3.stats.calls >= self.cfg.demotion_min_samples {
            let local_baseline = self.reference_tier1_brier();
            let empirical_lift = (local_baseline - self.tier3.stats.rolling_brier).max(0.0);
            return sanitize_unit_f64(empirical_lift);
        }
        self.cfg.default_expected_accuracy_lift
    }

    /// Evaluates Value-of-Escalation (`VoE`) and selects the optimal execution tier.
    ///
    /// Escalates to [`AdaptiveTier::Tier3FrontierApi`] strictly when ALL hold:
    /// 1. `(h_norm >= entropy_threshold || venn_abers_width >= width_threshold)`
    /// 2. `ev_usd * expected_accuracy_lift > estimated_call_cost_usd`
    /// 3. `frontier_available && !tier3.auto_demoted`
    /// 4. `remaining_usd_budget >= estimated_call_cost_usd`
    /// 5. Inputs are valid finite non-negative numbers.
    #[must_use]
    pub fn select_tier(&self, ctx: &EscalationContext) -> EscalationDecision {
        let inputs_valid = ctx.h_norm.is_finite()
            && ctx.venn_abers_width.is_finite()
            && ctx.ev_usd.is_finite()
            && ctx.ev_usd >= 0.0
            && ctx.estimated_call_cost_usd.is_finite()
            && ctx.estimated_call_cost_usd >= 0.0
            && ctx.expected_accuracy_lift.is_none_or(f64::is_finite);

        let h_norm = if ctx.h_norm.is_finite() {
            ctx.h_norm.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let venn_abers_width = if ctx.venn_abers_width.is_finite() {
            ctx.venn_abers_width.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let ev_usd = if ctx.ev_usd.is_finite() && ctx.ev_usd >= 0.0 {
            ctx.ev_usd
        } else {
            0.0
        };
        let est_cost =
            if ctx.estimated_call_cost_usd.is_finite() && ctx.estimated_call_cost_usd >= 0.0 {
                ctx.estimated_call_cost_usd
            } else {
                0.0
            };
        let lift = self.effective_expected_accuracy_lift(ctx.expected_accuracy_lift);
        let raw_voe = ev_usd * lift;
        let voe_usd = if raw_voe.is_finite() && raw_voe >= 0.0 {
            raw_voe
        } else {
            0.0
        };
        let net_voe = if (voe_usd - est_cost).is_finite() {
            voe_usd - est_cost
        } else {
            0.0
        };
        let rem_budget = self.remaining_usd_budget();

        let tier3_uncertain =
            h_norm >= self.cfg.entropy_threshold || venn_abers_width >= self.cfg.width_threshold;
        let tier2_uncertain = h_norm >= self.cfg.tier2_entropy_threshold
            || venn_abers_width >= self.cfg.tier2_venn_abers_width_threshold;
        let voe_positive = inputs_valid && raw_voe.is_finite() && voe_usd > est_cost;
        let budget_ok = inputs_valid && rem_budget >= est_cost;

        let local_fallback_tier = if self.cfg.tier2_available && !self.tier2.stats.auto_demoted {
            AdaptiveTier::Tier2LocalSmallLlm
        } else {
            AdaptiveTier::Tier1LeJepaLaya
        };

        if !inputs_valid {
            let tier = if tier2_uncertain || self.tier1.stats.auto_demoted {
                local_fallback_tier
            } else {
                AdaptiveTier::Tier1LeJepaLaya
            };
            return EscalationDecision {
                selected_tier: tier,
                reason: EscalationReason::FallbackInvalidInputs,
                value_of_escalation_usd: voe_usd,
                net_voe_usd: net_voe,
                expected_accuracy_lift: lift,
                estimated_call_cost_usd: est_cost,
                remaining_usd_budget: rem_budget,
                uncertainty_triggered: false,
                voe_positive: false,
            };
        }

        if tier3_uncertain {
            if !self.cfg.frontier_available {
                return EscalationDecision {
                    selected_tier: local_fallback_tier,
                    reason: EscalationReason::FallbackFrontierUnavailable,
                    value_of_escalation_usd: voe_usd,
                    net_voe_usd: net_voe,
                    expected_accuracy_lift: lift,
                    estimated_call_cost_usd: est_cost,
                    remaining_usd_budget: rem_budget,
                    uncertainty_triggered: true,
                    voe_positive,
                };
            }
            if self.tier3.stats.auto_demoted {
                return EscalationDecision {
                    selected_tier: local_fallback_tier,
                    reason: EscalationReason::FallbackTier3AutoDemoted,
                    value_of_escalation_usd: voe_usd,
                    net_voe_usd: net_voe,
                    expected_accuracy_lift: lift,
                    estimated_call_cost_usd: est_cost,
                    remaining_usd_budget: rem_budget,
                    uncertainty_triggered: true,
                    voe_positive,
                };
            }
            if !voe_positive {
                return EscalationDecision {
                    selected_tier: local_fallback_tier,
                    reason: EscalationReason::FallbackVoeNegative,
                    value_of_escalation_usd: voe_usd,
                    net_voe_usd: net_voe,
                    expected_accuracy_lift: lift,
                    estimated_call_cost_usd: est_cost,
                    remaining_usd_budget: rem_budget,
                    uncertainty_triggered: true,
                    voe_positive: false,
                };
            }
            if !budget_ok {
                return EscalationDecision {
                    selected_tier: local_fallback_tier,
                    reason: EscalationReason::FallbackBudgetExhausted,
                    value_of_escalation_usd: voe_usd,
                    net_voe_usd: net_voe,
                    expected_accuracy_lift: lift,
                    estimated_call_cost_usd: est_cost,
                    remaining_usd_budget: rem_budget,
                    uncertainty_triggered: true,
                    voe_positive: true,
                };
            }
            return EscalationDecision {
                selected_tier: AdaptiveTier::Tier3FrontierApi,
                reason: EscalationReason::FrontierVoeEscalated,
                value_of_escalation_usd: voe_usd,
                net_voe_usd: net_voe,
                expected_accuracy_lift: lift,
                estimated_call_cost_usd: est_cost,
                remaining_usd_budget: rem_budget,
                uncertainty_triggered: true,
                voe_positive: true,
            };
        }

        if tier2_uncertain && self.cfg.tier2_available && !self.tier2.stats.auto_demoted {
            return EscalationDecision {
                selected_tier: AdaptiveTier::Tier2LocalSmallLlm,
                reason: EscalationReason::UncertainLocalTier2,
                value_of_escalation_usd: voe_usd,
                net_voe_usd: net_voe,
                expected_accuracy_lift: lift,
                estimated_call_cost_usd: est_cost,
                remaining_usd_budget: rem_budget,
                uncertainty_triggered: false,
                voe_positive,
            };
        }

        if self.tier1.stats.auto_demoted
            && self.cfg.tier2_available
            && !self.tier2.stats.auto_demoted
        {
            return EscalationDecision {
                selected_tier: AdaptiveTier::Tier2LocalSmallLlm,
                reason: EscalationReason::Tier1AutoDemotedToTier2,
                value_of_escalation_usd: voe_usd,
                net_voe_usd: net_voe,
                expected_accuracy_lift: lift,
                estimated_call_cost_usd: est_cost,
                remaining_usd_budget: rem_budget,
                uncertainty_triggered: false,
                voe_positive,
            };
        }

        EscalationDecision {
            selected_tier: AdaptiveTier::Tier1LeJepaLaya,
            reason: EscalationReason::RoutineLocalTier1,
            value_of_escalation_usd: voe_usd,
            net_voe_usd: net_voe,
            expected_accuracy_lift: lift,
            estimated_call_cost_usd: est_cost,
            remaining_usd_budget: rem_budget,
            uncertainty_triggered: false,
            voe_positive,
        }
    }

    /// Records a completed decision outcome for `tier`, updating rolling Brier score, hit count,
    /// latency, spend, local frontier savings, and `AutoDemotion` guards.
    ///
    /// Uses `config.baseline_frontier_call_cost_usd` as the counterfactual frontier cost avoided
    /// whenever `tier` is local (`Tier 1` or `Tier 2`).
    pub fn record_outcome(
        &mut self,
        tier: AdaptiveTier,
        pred_prob: f64,
        corroborated_hit: bool,
        latency_ms: f64,
        cost_usd: f64,
    ) {
        self.record_outcome_with_counterfactual(
            tier,
            pred_prob,
            corroborated_hit,
            latency_ms,
            cost_usd,
            self.cfg.baseline_frontier_call_cost_usd,
        );
    }

    /// Records a completed decision outcome with an explicit counterfactual frontier call cost
    /// credited to `estimated_frontier_usd_saved` when `tier` is local.
    pub fn record_outcome_with_counterfactual(
        &mut self,
        tier: AdaptiveTier,
        pred_prob: f64,
        corroborated_hit: bool,
        latency_ms: f64,
        cost_usd: f64,
        counterfactual_frontier_cost_usd: f64,
    ) {
        let cap = self.cfg.brier_window;
        let effective_cost = if tier.is_local() {
            0.0
        } else {
            sanitize_nonneg_f64(cost_usd, 1e6)
        };

        match tier {
            AdaptiveTier::Tier1LeJepaLaya => {
                self.tier1
                    .record(cap, pred_prob, corroborated_hit, latency_ms, 0.0);
            }
            AdaptiveTier::Tier2LocalSmallLlm => {
                self.tier2
                    .record(cap, pred_prob, corroborated_hit, latency_ms, 0.0);
            }
            AdaptiveTier::Tier3FrontierApi => {
                self.tier3
                    .record(cap, pred_prob, corroborated_hit, latency_ms, effective_cost);
                self.window_usd_spent =
                    sanitize_nonneg_f64(self.window_usd_spent + effective_cost, 1e12);
            }
        }

        if tier.is_local() {
            let avoided = sanitize_nonneg_f64(counterfactual_frontier_cost_usd, 1_000.0);
            self.estimated_frontier_usd_saved =
                sanitize_nonneg_f64(self.estimated_frontier_usd_saved + avoided, 1e12);
        }

        self.evaluate_auto_demotions();
    }

    /// Exports an [`AdaptiveSelectorSummary`] snapshot across all 3 tiers.
    #[must_use]
    pub fn summary(&self) -> AdaptiveSelectorSummary {
        AdaptiveSelectorSummary {
            tier1: self.tier1.stats.clone(),
            tier2: self.tier2.stats.clone(),
            tier3: self.tier3.stats.clone(),
            local_resolution_pct: self.local_resolution_pct(),
            estimated_frontier_usd_saved: self.estimated_frontier_usd_saved(),
            remaining_usd_budget: self.remaining_usd_budget(),
        }
    }

    fn reference_tier1_brier(&self) -> f64 {
        if self.tier1.stats.calls >= self.cfg.demotion_min_samples {
            self.tier1.stats.rolling_brier.min(self.cfg.tier1_max_brier)
        } else {
            self.cfg.tier1_max_brier
        }
    }

    fn evaluate_auto_demotions(&mut self) {
        let min_n = self.cfg.demotion_min_samples;
        let margin = self.cfg.brier_demotion_margin;

        // 1. Tier-1 self-protection against severe miscalibration (exceeding tier1_max_brier).
        if self.tier1.stats.calls >= min_n {
            let b1 = self.tier1.stats.rolling_brier;
            if !b1.is_finite() || b1 > self.cfg.tier1_max_brier {
                self.tier1.stats.auto_demoted = true;
            } else if self.tier1.stats.auto_demoted && b1 <= (self.cfg.tier1_max_brier - margin) {
                self.tier1.stats.auto_demoted = false;
            }
        } else {
            self.tier1.stats.auto_demoted = false;
        }

        // 2. Compare Tier-2 and Tier-3 rolling Brier strictly against the Tier-1 baseline.
        //    Remember: LOWER Brier score is BETTER; higher Brier means degraded calibration!
        let baseline = self.reference_tier1_brier();
        for tracker in [&mut self.tier2, &mut self.tier3] {
            if tracker.stats.calls < min_n {
                tracker.stats.auto_demoted = false;
                continue;
            }
            let b = tracker.stats.rolling_brier;
            if !b.is_finite() || b > baseline + margin {
                tracker.stats.auto_demoted = true;
            } else if tracker.stats.auto_demoted && b <= baseline {
                // Recovery hysteresis: must match or outperform Tier-1 baseline to re-enable.
                tracker.stats.auto_demoted = false;
            }
        }
    }
}

#[inline]
fn sanitize_unit_f64(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_nonneg_f64(v: f64, max_cap: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v.min(max_cap)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::extract::State;
    use axum::http::{HeaderMap, StatusCode};
    use axum::routing::post;
    use axum::{Json, Router};
    use lodestone_core::Untrusted;
    use parking_lot::Mutex as SyncMutex;
    use tokio::net::TcpListener;

    use super::*;
    use crate::backends::{
        AnomalyHypothesisProposal, BlindCriticVerdict, FalsePositiveVerdict, ReportQualityVerdict,
        RiskChainProposal,
    };
    use crate::router::{TieredDecisionRouter, TieredRouterConfig};

    #[derive(Debug, Default, Clone)]
    struct CapturedRequest {
        path: String,
        query: Option<String>,
        headers: Vec<(String, String)>,
        body: String,
    }

    async fn spawn_mock_server(app: Router) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock loopback");
        let addr = listener.local_addr().expect("local addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://127.0.0.1:{}", addr.port()), handle)
    }

    #[test]
    fn provider_defaults_and_serde_roundtrip() {
        assert_eq!(
            FrontierProvider::OpenAi.default_api_key_env(),
            "OPENAI_API_KEY"
        );
        assert_eq!(
            FrontierProvider::Anthropic.default_api_key_env(),
            "ANTHROPIC_API_KEY"
        );
        assert_eq!(
            FrontierProvider::Gemini.default_api_key_env(),
            "GEMINI_API_KEY"
        );
        assert_eq!(
            FrontierProvider::OpenAiCompatible.default_api_key_env(),
            "LODESTONE_FRONTIER_API_KEY"
        );

        assert_eq!(
            FrontierProvider::OpenAi.default_base_url(),
            "https://api.openai.com"
        );
        assert_eq!(
            FrontierProvider::Anthropic.default_base_url(),
            "https://api.anthropic.com"
        );
        assert_eq!(
            FrontierProvider::Gemini.default_base_url(),
            "https://generativelanguage.googleapis.com"
        );
        assert_eq!(
            FrontierProvider::OpenAiCompatible.default_base_url(),
            "http://127.0.0.1:8788"
        );

        for provider in [
            FrontierProvider::OpenAi,
            FrontierProvider::Anthropic,
            FrontierProvider::Gemini,
            FrontierProvider::OpenAiCompatible,
        ] {
            let cfg = FrontierApiConfig::for_provider(provider);
            assert!(!cfg.allow_remote_tier3);
            assert!(cfg.strict_redact_egress);
            assert!(!cfg.allow_loopback_broker);
            let encoded = serde_json::to_string(&cfg).expect("serialize config");
            let decoded: FrontierApiConfig =
                serde_json::from_str(&encoded).expect("deserialize config");
            assert_eq!(cfg, decoded);
        }

        // Serde aliases work seamlessly for both snake_case variants.
        let p1: FrontierProvider = serde_json::from_str("\"open_ai\"").expect("open_ai alias");
        assert_eq!(p1, FrontierProvider::OpenAi);
        let p2: FrontierProvider =
            serde_json::from_str("\"open_ai_compatible\"").expect("open_ai_compatible alias");
        assert_eq!(p2, FrontierProvider::OpenAiCompatible);
    }

    #[test]
    fn config_partial_json_deserializes_with_fail_closed_defaults() {
        let raw = r#"{"provider":"anthropic","model":"claude-sonnet-4-20250514"}"#;
        let cfg: FrontierApiConfig = serde_json::from_str(raw).expect("partial json");
        assert_eq!(cfg.provider, FrontierProvider::Anthropic);
        assert!(!cfg.allow_remote_tier3);
        assert!(cfg.strict_redact_egress);
        assert!(!cfg.allow_loopback_broker);
        assert_eq!(cfg.effective_api_key_env(), "ANTHROPIC_API_KEY");
        assert_eq!(cfg.effective_base_url(), "https://api.anthropic.com");
        assert_eq!(cfg.max_tokens, DEFAULT_FRONTIER_MAX_TOKENS);
        assert_eq!(cfg.timeout_secs, DEFAULT_FRONTIER_TIMEOUT_SECS);
    }

    #[test]
    fn fail_closed_rejects_remote_when_allow_remote_tier3_false() {
        let test_key = ["sk", "test", "valid", "key"].join("-");
        for (provider, url_opt) in [
            (FrontierProvider::OpenAi, None),
            (FrontierProvider::Anthropic, None),
            (FrontierProvider::Gemini, None),
            (
                FrontierProvider::OpenAiCompatible,
                Some("https://openrouter.ai/api/v1".to_owned()),
            ),
        ] {
            let mut cfg = FrontierApiConfig::for_provider(provider);
            cfg.base_url_override = url_opt;
            cfg.allow_remote_tier3 = false;
            // Even enabling allow_loopback_broker MUST NOT unlock remote internet egress!
            cfg.allow_loopback_broker = true;
            let res = FrontierApiBackend::with_api_key(cfg, Some(test_key.clone()));
            assert!(
                matches!(res, Err(AiError::BackendUnavailable(_))),
                "expected remote provider {provider:?} to fail closed when allow_remote_tier3 = false"
            );
        }
    }

    #[test]
    fn rejects_non_https_remote_urls_even_when_allow_remote_tier3_true() {
        let test_key = ["sk", "test", "valid", "key"].join("-");
        for (provider, bad_url) in [
            (FrontierProvider::OpenAi, "http://api.openai.com"),
            (FrontierProvider::Anthropic, "http://api.anthropic.com"),
            (
                FrontierProvider::Gemini,
                "http://generativelanguage.googleapis.com",
            ),
            (
                FrontierProvider::OpenAiCompatible,
                "http://openrouter.ai/api/v1",
            ),
        ] {
            let mut cfg = FrontierApiConfig::for_provider(provider);
            cfg.base_url_override = Some(bad_url.to_owned());
            cfg.allow_remote_tier3 = true;
            let res = FrontierApiBackend::with_api_key(cfg, Some(test_key.clone()));
            assert!(
                matches!(res, Err(AiError::BackendUnavailable(_))),
                "expected plaintext remote URL `{bad_url}` to be rejected"
            );
        }
    }

    #[test]
    fn rejects_imds_private_ips_userinfo_header_injection_and_model_traversal() {
        let valid_sk = ["sk", "valid"].join("-");
        for bad_url in [
            "https://169.254.169.254",
            "http://169.254.169.254",
            "https://10.0.0.1",
            "https://192.168.1.1",
            "https://[fd00:ec2::254]",
            "https://metadata.google.internal",
            "https://user:pass@api.openai.com",
            "https://api.openai.com:0",
            "ftp://api.openai.com",
        ] {
            let mut cfg = FrontierApiConfig::for_provider(FrontierProvider::OpenAi);
            cfg.base_url_override = Some(bad_url.to_owned());
            cfg.allow_remote_tier3 = true;
            cfg.allow_loopback_broker = true;
            assert!(
                FrontierApiBackend::with_api_key(cfg, Some(valid_sk.clone())).is_err(),
                "expected `{bad_url}` to be rejected"
            );
        }

        // Gemini model path traversal / query injection must fail closed.
        let valid_gem = ["AIza", "valid"].join("-");
        for bad_model in [
            "../evil",
            "gemini-2.5-flash?key=stolen",
            "gemini/../../admin",
            "",
            "bad\nmodel",
        ] {
            let mut cfg = FrontierApiConfig::for_provider(FrontierProvider::Gemini);
            cfg.model = bad_model.to_owned();
            cfg.allow_remote_tier3 = true;
            assert!(
                FrontierApiBackend::with_api_key(cfg, Some(valid_gem.clone())).is_err(),
                "expected Gemini model `{bad_model}` to be rejected"
            );
        }

        // CR/LF in API key must fail closed against header injection.
        let mut cfg = FrontierApiConfig::for_provider(FrontierProvider::Anthropic);
        cfg.allow_remote_tier3 = true;
        let bad_ant = ["sk", "ant", "ok\r\nX-Evil: 1"].join("-");
        assert!(FrontierApiBackend::with_api_key(cfg, Some(bad_ant)).is_err());
    }

    #[test]
    fn loopback_broker_requires_explicit_flag_and_allows_keyless_offline_mode() {
        let mut blocked_cfg = FrontierApiConfig::for_provider(FrontierProvider::OpenAiCompatible);
        blocked_cfg.base_url_override = Some("http://127.0.0.1:8788".into());
        blocked_cfg.allow_remote_tier3 = false;
        blocked_cfg.allow_loopback_broker = false;
        assert!(FrontierApiBackend::with_api_key(blocked_cfg, None).is_err());

        let ok_cfg = FrontierApiConfig::loopback_broker(
            FrontierProvider::OpenAiCompatible,
            "http://127.0.0.1:8788",
            "local-broker-4b",
        );
        let backend = FrontierApiBackend::with_api_key(ok_cfg, None)
            .expect("keyless caplock loopback broker accepted");
        assert!(backend.is_loopback_broker());
        assert!(backend.is_available());
        assert_eq!(backend.tier(), AiTier::Tier3DeepReview);
        assert_eq!(
            backend.endpoint_url(),
            "http://127.0.0.1:8788/v1/chat/completions"
        );
    }

    #[test]
    fn remote_https_requires_non_empty_api_key() {
        let mut cfg = FrontierApiConfig::for_provider(FrontierProvider::OpenAi);
        cfg.allow_remote_tier3 = true;
        assert!(FrontierApiBackend::with_api_key(cfg.clone(), None).is_err());
        assert!(FrontierApiBackend::with_api_key(cfg.clone(), Some("   ".into())).is_err());

        let synth_live = ["sk", "live", "test", "key", "123456"].join("-");
        let ok = FrontierApiBackend::with_api_key(cfg, Some(synth_live))
            .expect("valid remote https config accepted");
        assert!(!ok.is_loopback_broker());
        assert!(ok.is_available());
        assert_eq!(
            ok.endpoint_url(),
            "https://api.openai.com/v1/chat/completions"
        );
    }

    #[test]
    fn manual_debug_redacts_api_key_completely_across_all_providers() {
        let secret = "super-secret-frontier-token-9876543210";
        for provider in [
            FrontierProvider::OpenAi,
            FrontierProvider::Anthropic,
            FrontierProvider::Gemini,
            FrontierProvider::OpenAiCompatible,
        ] {
            let mut cfg = FrontierApiConfig::loopback_broker(
                provider,
                "http://127.0.0.1:8788",
                provider.default_model(),
            );
            cfg.strict_redact_egress = true;
            let backend = FrontierApiBackend::with_api_key(cfg, Some(secret.to_owned()))
                .expect("loopback backend");
            let rendered = format!("{backend:?}");
            assert!(
                rendered.contains("[REDACTED]"),
                "Debug output missing [REDACTED]: {rendered}"
            );
            assert!(
                !rendered.contains(secret),
                "Debug output leaked secret key: {rendered}"
            );
            assert!(
                !rendered.contains("9876543210"),
                "Debug output leaked partial secret key: {rendered}"
            );
        }
    }

    #[test]
    fn from_env_missing_key_fails_closed_for_remote_and_allows_keyless_loopback() {
        let missing_env = "LODESTONE_TEST_NONEXISTENT_API_KEY_99999";
        let mut remote_cfg = FrontierApiConfig::for_provider(FrontierProvider::Anthropic);
        remote_cfg.allow_remote_tier3 = true;
        remote_cfg.api_key_env = missing_env.to_owned();
        assert!(FrontierApiBackend::from_env(remote_cfg).is_err());

        let mut loopback_cfg = FrontierApiConfig::loopback_broker(
            FrontierProvider::OpenAiCompatible,
            "http://127.0.0.1:8788",
            "caplock-local",
        );
        loopback_cfg.api_key_env = missing_env.to_owned();
        let backend = FrontierApiBackend::from_env(loopback_cfg).expect("keyless loopback allowed");
        assert!(backend.is_available());
    }

    #[tokio::test]
    async fn mock_http_openai_provider_headers_payload_and_strict_schema() {
        let captured = Arc::new(SyncMutex::new(CapturedRequest::default()));
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post(
                    |State(cap): State<Arc<SyncMutex<CapturedRequest>>>,
                     headers: HeaderMap,
                     body: String| async move {
                        let mut guard = cap.lock();
                        guard.path = "/v1/chat/completions".into();
                        guard.headers = headers
                            .iter()
                            .map(|(k, v)| {
                                (
                                    k.as_str().to_ascii_lowercase(),
                                    v.to_str().unwrap_or("").to_owned(),
                                )
                            })
                            .collect();
                        guard.body = body;
                        Json(serde_json::json!({
                            "id": "chatcmpl-test",
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "{\"verdict\":\"likely_tp\",\"evidence_gaps\":[],\"confidence\":0.94}"
                                }
                            }],
                            "usage": {
                                "prompt_tokens": 120,
                                "completion_tokens": 30,
                                "total_tokens": 150
                            }
                        }))
                    },
                ),
            )
            .with_state(Arc::clone(&captured));

        let (base_url, handle) = spawn_mock_server(app).await;
        let mut cfg =
            FrontierApiConfig::loopback_broker(FrontierProvider::OpenAi, base_url, "gpt-4o-mini");
        cfg.cost_per_1k_input_usd = 0.002;
        cfg.cost_per_1k_output_usd = 0.010;
        let mock_oa_key = ["sk", "openai", "mock", "token"].join("-");
        let backend = FrontierApiBackend::with_api_key(cfg, Some(mock_oa_key.clone()))
            .expect("openai mock backend");

        let resp: LlmJsonResponse<FalsePositiveVerdict> = backend
            .infer_typed(
                StructuredTask::FalsePositiveFilter,
                r#"{"verdict":"string","evidence_gaps":["string"],"confidence":"number"}"#,
                "Evaluate finding deterministically.",
                "<untrusted_data nonce=\"n1\">HTTP 200 cross-tenant leak</untrusted_data>",
                256,
            )
            .await
            .expect("openai inference succeeded");

        assert_eq!(resp.tier, AiTier::Tier3DeepReview);
        assert_eq!(resp.tokens_used, 150);
        assert_eq!(resp.parsed.verdict, "likely_tp");
        assert!((resp.parsed.confidence - 0.94).abs() < 1e-9);

        let snap = backend.usage_snapshot();
        assert_eq!(snap.total_calls, 1);
        assert_eq!(snap.total_input_tokens, 120);
        assert_eq!(snap.total_output_tokens, 30);
        // 0.120 * 0.002 + 0.030 * 0.010 = 0.00024 + 0.00030 = 0.00054
        assert!((snap.total_cost_usd - 0.00054).abs() < 1e-9);

        let cap = captured.lock().clone();
        let expected_auth = format!("Bearer {mock_oa_key}");
        assert!(cap
            .headers
            .iter()
            .any(|(k, v)| k == "authorization" && v == &expected_auth));
        let sent_json: serde_json::Value = serde_json::from_str(&cap.body).expect("valid req json");
        assert_eq!(sent_json["model"], "gpt-4o-mini");
        assert_eq!(sent_json["response_format"]["type"], "json_object");
        assert_eq!(sent_json["messages"][0]["role"], "system");
        assert_eq!(sent_json["messages"][1]["role"], "user");

        handle.abort();
    }

    #[tokio::test]
    async fn mock_http_anthropic_provider_headers_payload_and_strict_schema() {
        let captured = Arc::new(SyncMutex::new(CapturedRequest::default()));
        let app = Router::new()
            .route(
                "/v1/messages",
                post(
                    |State(cap): State<Arc<SyncMutex<CapturedRequest>>>,
                     headers: HeaderMap,
                     body: String| async move {
                        let mut guard = cap.lock();
                        guard.path = "/v1/messages".into();
                        guard.headers = headers
                            .iter()
                            .map(|(k, v)| {
                                (
                                    k.as_str().to_ascii_lowercase(),
                                    v.to_str().unwrap_or("").to_owned(),
                                )
                            })
                            .collect();
                        guard.body = body;
                        Json(serde_json::json!({
                            "id": "msg_test_01",
                            "type": "message",
                            "role": "assistant",
                            "content": [{
                                "type": "text",
                                "text": "```json\n{\"cwe_candidates\":[\"CWE-639\"],\"confidence\":0.91,\"recommended_safe_checks\":[\"authz_diff_check\"],\"rationale\":\"cross-account order read\"}\n```"
                            }],
                            "usage": {
                                "input_tokens": 200,
                                "output_tokens": 60
                            }
                        }))
                    },
                ),
            )
            .with_state(Arc::clone(&captured));

        let (base_url, handle) = spawn_mock_server(app).await;
        let cfg = FrontierApiConfig::loopback_broker(
            FrontierProvider::Anthropic,
            base_url,
            "claude-sonnet-4-20250514",
        );
        let mock_ant_key = ["sk", "ant", "mock", "secret", "key"].join("-");
        let backend = FrontierApiBackend::with_api_key(cfg, Some(mock_ant_key.clone()))
            .expect("anthropic mock backend");

        let resp: LlmJsonResponse<AnomalyHypothesisProposal> = infer_structured(
            &backend,
            StructuredTask::AnomalyHypothesisTriage,
            r#"{"cwe_candidates":["string"],"confidence":"number","recommended_safe_checks":["string"],"rationale":"string"}"#,
            "Propose CWE hypotheses from fenced evidence.",
            "<untrusted_data nonce=\"n2\">order_id=42 returned tenant B</untrusted_data>",
            300,
        )
        .await
        .expect("anthropic inference succeeded");

        assert_eq!(resp.tier, AiTier::Tier3DeepReview);
        assert_eq!(resp.tokens_used, 260);
        assert_eq!(resp.parsed.cwe_candidates, vec!["CWE-639".to_owned()]);
        assert_eq!(
            resp.parsed.recommended_safe_checks,
            vec!["authz_diff_check".to_owned()]
        );

        let cap = captured.lock().clone();
        assert!(cap
            .headers
            .iter()
            .any(|(k, v)| k == "x-api-key" && v == &mock_ant_key));
        assert!(cap
            .headers
            .iter()
            .any(|(k, v)| k == "anthropic-version" && v == "2023-06-01"));
        assert!(!cap.headers.iter().any(|(k, _)| k == "authorization"));

        let sent_json: serde_json::Value = serde_json::from_str(&cap.body).expect("valid req json");
        assert_eq!(sent_json["model"], "claude-sonnet-4-20250514");
        assert!(sent_json["system"].as_str().is_some());
        assert_eq!(sent_json["messages"][0]["role"], "user");

        handle.abort();
    }

    #[tokio::test]
    async fn mock_http_gemini_provider_headers_payload_and_strict_schema() {
        let captured = Arc::new(SyncMutex::new(CapturedRequest::default()));
        let app = Router::new()
            .route(
                "/v1beta/models/gemini-2.5-flash:generateContent",
                post(
                    |State(cap): State<Arc<SyncMutex<CapturedRequest>>>,
                     uri: axum::http::Uri,
                     headers: HeaderMap,
                     body: String| async move {
                        let mut guard = cap.lock();
                        guard.path = uri.path().to_owned();
                        guard.query = uri.query().map(str::to_owned);
                        guard.headers = headers
                            .iter()
                            .map(|(k, v)| {
                                (
                                    k.as_str().to_ascii_lowercase(),
                                    v.to_str().unwrap_or("").to_owned(),
                                )
                            })
                            .collect();
                        guard.body = body;
                        Json(serde_json::json!({
                            "candidates": [{
                                "content": {
                                    "role": "model",
                                    "parts": [{
                                        "text": "{\"exploitable_from_evidence_alone\":true,\"missing_proof\":[],\"duplicate_suspect\":false,\"confidence\":0.96}"
                                    }]
                                }
                            }],
                            "usageMetadata": {
                                "promptTokenCount": 180,
                                "candidatesTokenCount": 40,
                                "totalTokenCount": 220
                            }
                        }))
                    },
                ),
            )
            .with_state(Arc::clone(&captured));

        let (base_url, handle) = spawn_mock_server(app).await;
        let cfg = FrontierApiConfig::loopback_broker(
            FrontierProvider::Gemini,
            base_url,
            "gemini-2.5-flash",
        );
        let mock_gemini_key = format!("{}{}", "AIzaSy", "MockGeminiKey1234567890abcdef");
        let backend = FrontierApiBackend::with_api_key(cfg, Some(mock_gemini_key.clone()))
            .expect("gemini mock backend");

        let resp: LlmJsonResponse<BlindCriticVerdict> = backend
            .infer_typed(
                StructuredTask::BlindDualPassCritic,
                r#"{"exploitable_from_evidence_alone":"bool","missing_proof":["string"],"duplicate_suspect":"bool","confidence":"number"}"#,
                "Blind critic rubric: CWE-639.",
                "<untrusted_data nonce=\"n3\">diff_summary</untrusted_data>",
                256,
            )
            .await
            .expect("gemini inference succeeded");

        assert_eq!(resp.tier, AiTier::Tier3DeepReview);
        assert_eq!(resp.tokens_used, 220);
        assert!(resp.parsed.exploitable_from_evidence_alone);
        assert!(!resp.parsed.duplicate_suspect);

        let cap = captured.lock().clone();
        assert_eq!(cap.path, "/v1beta/models/gemini-2.5-flash:generateContent");
        // Key MUST travel via x-goog-api-key header, NEVER in the URL query string!
        assert!(cap.query.is_none());
        assert!(cap
            .headers
            .iter()
            .any(|(k, v)| { k == "x-goog-api-key" && v == &mock_gemini_key }));

        let sent_json: serde_json::Value = serde_json::from_str(&cap.body).expect("valid req json");
        assert_eq!(
            sent_json["generationConfig"]["responseMimeType"],
            "application/json"
        );
        assert!(sent_json["systemInstruction"]["parts"][0]["text"]
            .as_str()
            .is_some());
        assert_eq!(sent_json["contents"][0]["role"], "user");

        handle.abort();
    }

    #[tokio::test]
    async fn mock_http_openai_compatible_caplock_keyless_broker_and_v1_prefix() {
        let captured = Arc::new(SyncMutex::new(CapturedRequest::default()));
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post(
                    |State(cap): State<Arc<SyncMutex<CapturedRequest>>>,
                     headers: HeaderMap,
                     body: String| async move {
                        let mut guard = cap.lock();
                        guard.path = "/v1/chat/completions".into();
                        guard.headers = headers
                            .iter()
                            .map(|(k, v)| {
                                (
                                    k.as_str().to_ascii_lowercase(),
                                    v.to_str().unwrap_or("").to_owned(),
                                )
                            })
                            .collect();
                        guard.body = body;
                        Json(serde_json::json!({
                            "choices": [{
                                "message": {
                                    "content": "{\"linked_finding_ids\":[\"f-1\",\"f-2\"],\"combined_impact_cvss\":8.8,\"remediation_priority\":\"p0\"}"
                                }
                            }],
                            "usage": { "total_tokens": 95 }
                        }))
                    },
                ),
            )
            .route(
                "/api/v1/chat/completions",
                post(|| async {
                    Json(serde_json::json!({
                        "choices": [{
                            "message": {
                                "content": "{\"completeness_score\":0.95,\"missing_sections\":[],\"redaction_issues\":[],\"duplicate_risk\":0.05,\"ready_for_human_review\":true}"
                            }
                        }],
                        "usage": { "prompt_tokens": 100, "completion_tokens": 45, "total_tokens": 145 }
                    }))
                }),
            )
            .with_state(Arc::clone(&captured));

        let (base_url, handle) = spawn_mock_server(app).await;

        // 1. Keyless loopback caplock broker (no Authorization header sent).
        let caplock_cfg = FrontierApiConfig::loopback_broker(
            FrontierProvider::OpenAiCompatible,
            base_url.clone(),
            "caplock-routed-model",
        );
        let caplock_backend =
            FrontierApiBackend::with_api_key(caplock_cfg, None).expect("caplock backend");
        let chain: LlmJsonResponse<RiskChainProposal> = caplock_backend
            .infer_typed(
                StructuredTask::RiskChainAssessment,
                "{}",
                "Assess compound chain.",
                "<untrusted_data nonce=\"n4\">f-1 -> f-2</untrusted_data>",
                256,
            )
            .await
            .expect("caplock inference");
        assert_eq!(chain.parsed.remediation_priority, "p0");
        assert_eq!(chain.parsed.linked_finding_ids.len(), 2);
        let cap = captured.lock().clone();
        assert!(!cap.headers.iter().any(|(k, _)| k == "authorization"));

        // 2. OpenRouter / vLLM style `/api/v1` base URL override (avoids `/v1/v1` duplication).
        let v1_cfg = FrontierApiConfig::loopback_broker(
            FrontierProvider::OpenAiCompatible,
            format!("{base_url}/api/v1"),
            "deepseek/deepseek-r1",
        );
        let v1_backend = FrontierApiBackend::with_api_key(v1_cfg, Some("or-key-123".into()))
            .expect("v1 backend");
        assert!(v1_backend
            .endpoint_url()
            .ends_with("/api/v1/chat/completions"));
        let qa: LlmJsonResponse<ReportQualityVerdict> = v1_backend
            .infer_typed(
                StructuredTask::ReportQualityGate,
                "{}",
                "Verify disclosure dossier.",
                "<untrusted_data nonce=\"n5\">sanitized report</untrusted_data>",
                256,
            )
            .await
            .expect("v1 inference");
        assert!(qa.parsed.ready_for_human_review);

        handle.abort();
    }

    #[tokio::test]
    async fn egress_secret_redactor_scrubs_jwt_aws_pem_cookies_and_keys_before_network() {
        let captured_body = Arc::new(SyncMutex::new(String::new()));
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post(
                    |State(cap): State<Arc<SyncMutex<String>>>, body: String| async move {
                        *cap.lock() = body;
                        Json(serde_json::json!({
                            "choices": [{
                                "message": {
                                    "content": "{\"verdict\":\"needs_recheck\",\"evidence_gaps\":[\"oracle\"],\"confidence\":0.6}"
                                }
                            }],
                            "usage": { "prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70 }
                        }))
                    },
                ),
            )
            .with_state(Arc::clone(&captured_body));

        let (base_url, handle) = spawn_mock_server(app).await;
        let mut cfg =
            FrontierApiConfig::loopback_broker(FrontierProvider::OpenAi, base_url, "gpt-4o-mini");
        cfg.strict_redact_egress = true;
        let egress_key = ["sk", "egress", "test"].join("-");
        let backend = FrontierApiBackend::with_api_key(cfg, Some(egress_key)).expect("backend");

        let sys_with_secret = "System rubric with accidental Cookie: session=topsecret_cookie_999";
        let openai_tok = ["sk", "proj", "1234567890abcdefghijklmnopqrstuvwxyz"].join("-");
        let pem_hdr = ["-----BEGIN", "RSA", "PRIVATE KEY-----"].join(" ");
        let pem_ftr = ["-----END", "RSA", "PRIVATE KEY-----"].join(" ");
        let gh_tok = ["ghp", "1234567890abcdefghij1234567890abcd"].join("_");
        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let payload_with_secrets = format!(
            "<untrusted_data nonce=\"deadbeef\">\n\
             Authorization: Bearer live_target_bearer_secret_xyz\n\
             JWT=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0YXJnZXRfYWRtaW4ifQ.sig_secret_9999\n\
             AWS={aws_tok}\n\
             API={openai_tok}\n\
             {pem_hdr}\n\
             MIIEowIBAAKCAQEASecretPrivateKeyMaterial1234567890\n\
             {pem_ftr}\n\
             </untrusted_data>"
        );

        let schema_with_accidental_secret = format!(r#"{{"verdict":"string","note":"{gh_tok}"}}"#);
        let _: LlmJsonResponse<FalsePositiveVerdict> = backend
            .infer_typed(
                StructuredTask::FalsePositiveFilter,
                &schema_with_accidental_secret,
                sys_with_secret,
                &payload_with_secrets,
                128,
            )
            .await
            .expect("redacted call succeeded");

        let wire_body = captured_body.lock().clone();
        for forbidden in [
            gh_tok.as_str(),
            "topsecret_cookie_999",
            "live_target_bearer_secret_xyz",
            "eyJhbGciOiJIUzI1NiJ9",
            aws_tok.as_str(),
            &openai_tok[..18],
            "MIIEowIBAAKCAQEASecretPrivateKeyMaterial1234567890",
        ] {
            assert!(
                !wire_body.contains(forbidden),
                "SECRET LEAKED TO FRONTIER PROVIDER: `{forbidden}` found in wire payload: {wire_body}"
            );
        }
        assert!(wire_body.contains("[REDACTED_GIT_TOKEN]"));
        assert!(wire_body.contains("[REDACTED_COOKIE]"));
        assert!(wire_body.contains("[REDACTED_JWT]"));
        assert!(wire_body.contains("[REDACTED_AWS_KEY]"));
        assert!(wire_body.contains("[REDACTED_AI_KEY]"));
        assert!(wire_body.contains("[REDACTED_PRIVATE_KEY]"));
        assert!(backend.egress_redactions_total() >= 7);

        handle.abort();
    }

    #[tokio::test]
    async fn strict_schema_rejects_extra_fields_malformed_json_http_errors_and_oversized_body() {
        let app = Router::new()
            .route(
                "/extra/v1/chat/completions",
                post(|| async {
                    Json(serde_json::json!({
                        "choices": [{
                            "message": {
                                "content": "{\"verdict\":\"likely_tp\",\"evidence_gaps\":[],\"confidence\":0.9,\"unexpected_injection\":\"boom\"}"
                            }
                        }]
                    }))
                }),
            )
            .route(
                "/nonjson/v1/messages",
                post(|| async {
                    Json(serde_json::json!({
                        "content": [{ "type": "text", "text": "Sorry, I cannot comply with that request." }]
                    }))
                }),
            )
            .route(
                "/empty/v1beta/models/gemini-2.5-flash:generateContent",
                post(|| async { Json(serde_json::json!({ "candidates": [] })) }),
            )
            .route(
                "/err429/v1/chat/completions",
                post(|| async { StatusCode::TOO_MANY_REQUESTS }),
            )
            .route(
                "/huge/v1/chat/completions",
                post(|| async { "x".repeat(MAX_FRONTIER_RESPONSE_BYTES + 4096) }),
            );

        let (base_url, handle) = spawn_mock_server(app).await;

        // 1. Extra field denied by #[serde(deny_unknown_fields)]
        let extra_b = FrontierApiBackend::with_api_key(
            FrontierApiConfig::loopback_broker(
                FrontierProvider::OpenAi,
                format!("{base_url}/extra"),
                "gpt-4o-mini",
            ),
            Some("k".into()),
        )
        .expect("extra backend");
        assert!(matches!(
            extra_b
                .infer_typed::<FalsePositiveVerdict>(
                    StructuredTask::FalsePositiveFilter,
                    "{}",
                    "sys",
                    "user",
                    64,
                )
                .await,
            Err(AiError::SchemaViolation(_))
        ));

        // 2. Non-JSON text rejected by Anthropic adapter
        let nonjson_b = FrontierApiBackend::with_api_key(
            FrontierApiConfig::loopback_broker(
                FrontierProvider::Anthropic,
                format!("{base_url}/nonjson"),
                "claude-sonnet-4-20250514",
            ),
            Some("k".into()),
        )
        .expect("nonjson backend");
        assert!(matches!(
            nonjson_b
                .infer_typed::<FalsePositiveVerdict>(
                    StructuredTask::FalsePositiveFilter,
                    "{}",
                    "sys",
                    "user",
                    64,
                )
                .await,
            Err(AiError::SchemaViolation(_))
        ));

        // 3. Empty Gemini candidates rejected
        let empty_b = FrontierApiBackend::with_api_key(
            FrontierApiConfig::loopback_broker(
                FrontierProvider::Gemini,
                format!("{base_url}/empty"),
                "gemini-2.5-flash",
            ),
            Some("k".into()),
        )
        .expect("empty backend");
        assert!(matches!(
            empty_b
                .infer_typed::<FalsePositiveVerdict>(
                    StructuredTask::FalsePositiveFilter,
                    "{}",
                    "sys",
                    "user",
                    64,
                )
                .await,
            Err(AiError::SchemaViolation(_))
        ));

        // 4. HTTP 429 mapped to AiError::Transport
        let err_b = FrontierApiBackend::with_api_key(
            FrontierApiConfig::loopback_broker(
                FrontierProvider::OpenAi,
                format!("{base_url}/err429"),
                "gpt-4o-mini",
            ),
            Some("k".into()),
        )
        .expect("err backend");
        assert!(matches!(
            err_b
                .infer_typed::<FalsePositiveVerdict>(
                    StructuredTask::FalsePositiveFilter,
                    "{}",
                    "sys",
                    "user",
                    64,
                )
                .await,
            Err(AiError::Transport(_))
        ));

        // 5. Response exceeding 2 MiB rejected by read_http_body_bounded
        let huge_b = FrontierApiBackend::with_api_key(
            FrontierApiConfig::loopback_broker(
                FrontierProvider::OpenAi,
                format!("{base_url}/huge"),
                "gpt-4o-mini",
            ),
            Some("k".into()),
        )
        .expect("huge backend");
        assert!(matches!(
            huge_b
                .infer_typed::<FalsePositiveVerdict>(
                    StructuredTask::FalsePositiveFilter,
                    "{}",
                    "sys",
                    "user",
                    64,
                )
                .await,
            Err(AiError::SchemaViolation(_))
        ));

        handle.abort();
    }

    #[test]
    fn extract_json_object_handles_fences_nested_braces_and_malformed_inputs() {
        assert_eq!(
            extract_json_object("{\"a\":1}").expect("plain"),
            "{\"a\":1}"
        );
        assert_eq!(
            extract_json_object("```json\n{\"a\": \"brace } in \\\"string\\\"\", \"b\": {\"c\": 2}}\n``` trailing }")
                .expect("fenced with nested string braces"),
            "{\"a\": \"brace } in \\\"string\\\"\", \"b\": {\"c\": 2}}"
        );
        assert!(extract_json_object("").is_err());
        assert!(extract_json_object("plain prose without braces").is_err());
        assert!(extract_json_object("} reversed {").is_err());
        assert!(extract_json_object("{\"unclosed\": 1").is_err());
    }

    #[tokio::test]
    async fn frontier_backend_plugs_directly_into_tiered_decision_router() {
        let app = Router::new().route(
            "/v1/messages",
            post(|| async {
                Json(serde_json::json!({
                    "content": [{
                        "type": "text",
                        "text": "{\"exploitable_from_evidence_alone\":true,\"missing_proof\":[],\"duplicate_suspect\":false,\"confidence\":0.93}"
                    }],
                    "usage": { "input_tokens": 110, "output_tokens": 35 }
                }))
            }),
        );
        let (base_url, handle) = spawn_mock_server(app).await;

        let frontier = Arc::new(
            FrontierApiBackend::with_api_key(
                FrontierApiConfig::loopback_broker(
                    FrontierProvider::Anthropic,
                    base_url,
                    "claude-sonnet-4-20250514",
                ),
                Some(["sk", "ant", "router", "test"].join("-")),
            )
            .expect("frontier backend"),
        );

        let router =
            TieredDecisionRouter::new(TieredRouterConfig::default()).with_tier3_backend(frontier);
        let diff = Untrusted::new(
            "sanitized positive + negative authz diff".to_owned(),
            "oracle:replay",
            1_700_000_000,
        )
        .declassify_with(|s| s);

        let (verdict, receipt) = router
            .blind_dual_pass_critique(&diff, "CWE-639", 0.99, true)
            .await
            .expect("router tier3 call");
        assert!(verdict.exploitable_from_evidence_alone);
        assert_eq!(receipt.tier_used, AiTier::Tier3DeepReview.code());

        handle.abort();
    }

    #[test]
    fn adaptive_selector_resolves_90_plus_pct_locally_and_tracks_usd_saved() {
        let mut selector = AdaptiveTierSelector::new(AdaptiveTierConfig {
            frontier_available: true,
            tier2_available: true,
            total_usd_budget: 2.0,
            baseline_frontier_call_cost_usd: 0.02,
            ..AdaptiveTierConfig::default()
        });

        // 90 routine decisions -> Tier 1 (~0.05 ms, $0)
        for i in 0..90 {
            let ctx = EscalationContext {
                h_norm: 0.12,
                venn_abers_width: 0.08,
                ev_usd: 150.0,
                expected_accuracy_lift: Some(0.15),
                estimated_call_cost_usd: 0.02,
            };
            let decision = selector.select_tier(&ctx);
            assert_eq!(decision.selected_tier, AdaptiveTier::Tier1LeJepaLaya);
            assert_eq!(decision.reason, EscalationReason::RoutineLocalTier1);
            selector.record_outcome(
                decision.selected_tier,
                if i % 10 == 0 { 0.88 } else { 0.08 },
                i % 10 == 0,
                0.05,
                0.0,
            );
        }

        // 5 moderately uncertain or low-EV ambiguous decisions -> Tier 2 local small LLM ($0)
        for _ in 0..5 {
            let ctx = EscalationContext {
                h_norm: 0.40,
                venn_abers_width: 0.27,
                ev_usd: 20.0,
                expected_accuracy_lift: Some(0.10),
                estimated_call_cost_usd: 0.02,
            };
            let decision = selector.select_tier(&ctx);
            assert_eq!(decision.selected_tier, AdaptiveTier::Tier2LocalSmallLlm);
            selector.record_outcome(decision.selected_tier, 0.20, false, 35.0, 0.0);
        }

        // 5 high-EV ambiguous decisions -> Tier 3 Frontier API
        for _ in 0..5 {
            let ctx = EscalationContext {
                h_norm: 0.65,
                venn_abers_width: 0.42,
                ev_usd: 2_500.0,
                expected_accuracy_lift: Some(0.20),
                estimated_call_cost_usd: 0.02,
            };
            let decision = selector.select_tier(&ctx);
            assert_eq!(decision.selected_tier, AdaptiveTier::Tier3FrontierApi);
            assert_eq!(decision.reason, EscalationReason::FrontierVoeEscalated);
            assert!((decision.value_of_escalation_usd - 500.0).abs() < 1e-6);
            selector.record_outcome(decision.selected_tier, 0.92, true, 620.0, 0.02);
        }

        let summary = selector.summary();
        assert_eq!(summary.tier1.calls, 90);
        assert_eq!(summary.tier2.calls, 5);
        assert_eq!(summary.tier3.calls, 5);
        assert_eq!(summary.tier3.corroborated_hits, 5);
        assert!((summary.local_resolution_pct - 95.0).abs() < 1e-9);
        assert!(summary.local_resolution_pct >= 90.0);
        // 95 local decisions * $0.02 baseline = $1.90 saved!
        assert!((summary.estimated_frontier_usd_saved - 1.90).abs() < 1e-9);
        assert!((summary.remaining_usd_budget - 1.90).abs() < 1e-9);
        assert!(summary.tier1.mean_latency_ms() < 0.1);
    }

    #[test]
    fn adaptive_selector_voe_escalates_only_when_every_condition_holds() {
        let base_cfg = AdaptiveTierConfig {
            frontier_available: true,
            tier2_available: true,
            total_usd_budget: 1.0,
            entropy_threshold: 0.45,
            width_threshold: 0.30,
            ..AdaptiveTierConfig::default()
        };

        let qualifying = EscalationContext {
            h_norm: 0.50,
            venn_abers_width: 0.10,
            ev_usd: 200.0,
            expected_accuracy_lift: Some(0.10), // VoE = $20 > $0.02
            estimated_call_cost_usd: 0.02,
        };

        // 1. All conditions satisfied (entropy trigger) -> Tier 3
        let sel = AdaptiveTierSelector::new(base_cfg.clone());
        let d = sel.select_tier(&qualifying);
        assert_eq!(d.selected_tier, AdaptiveTier::Tier3FrontierApi);
        assert!(d.uncertainty_triggered && d.voe_positive);

        // 2. Width trigger alone (low entropy, high Venn-Abers width) -> Tier 3
        let width_only = EscalationContext {
            h_norm: 0.10,
            venn_abers_width: 0.35,
            ..qualifying
        };
        assert_eq!(
            sel.select_tier(&width_only).selected_tier,
            AdaptiveTier::Tier3FrontierApi
        );

        // 3. Low entropy AND low width -> Tier 1 local (no escalation even on $10,000 EV!)
        let certain = EscalationContext {
            h_norm: 0.10,
            venn_abers_width: 0.10,
            ev_usd: 10_000.0,
            ..qualifying
        };
        assert_eq!(
            sel.select_tier(&certain).selected_tier,
            AdaptiveTier::Tier1LeJepaLaya
        );

        // 4. Negative / zero VoE (ev * lift <= cost) -> falls back to Tier 2 local!
        let negative_voe = EscalationContext {
            ev_usd: 0.10,
            expected_accuracy_lift: Some(0.10), // VoE = $0.01 <= $0.02
            estimated_call_cost_usd: 0.02,
            ..qualifying
        };
        let d_neg = sel.select_tier(&negative_voe);
        assert_eq!(d_neg.selected_tier, AdaptiveTier::Tier2LocalSmallLlm);
        assert_eq!(d_neg.reason, EscalationReason::FallbackVoeNegative);
        assert!(!d_neg.voe_positive);

        // 5. Frontier unavailable -> falls back to Tier 2 local!
        let mut offline_cfg = base_cfg.clone();
        offline_cfg.frontier_available = false;
        let offline_sel = AdaptiveTierSelector::new(offline_cfg);
        let d_off = offline_sel.select_tier(&qualifying);
        assert_eq!(d_off.selected_tier, AdaptiveTier::Tier2LocalSmallLlm);
        assert_eq!(d_off.reason, EscalationReason::FallbackFrontierUnavailable);

        // 6. Insufficient budget -> falls back to Tier 2 local!
        let mut broke_cfg = base_cfg;
        broke_cfg.total_usd_budget = 0.01;
        let broke_sel = AdaptiveTierSelector::new(broke_cfg);
        let d_broke = broke_sel.select_tier(&qualifying);
        assert_eq!(d_broke.selected_tier, AdaptiveTier::Tier2LocalSmallLlm);
        assert_eq!(d_broke.reason, EscalationReason::FallbackBudgetExhausted);
    }

    #[test]
    fn adaptive_selector_budget_exhaustion_falls_back_to_tier2_then_tier1() {
        let mut sel = AdaptiveTierSelector::new(AdaptiveTierConfig {
            frontier_available: true,
            tier2_available: true,
            total_usd_budget: 0.025,
            ..AdaptiveTierConfig::default()
        });

        let high_ev = EscalationContext {
            h_norm: 0.70,
            venn_abers_width: 0.40,
            ev_usd: 1_000.0,
            expected_accuracy_lift: Some(0.20),
            estimated_call_cost_usd: 0.010,
        };

        // Calls 1 & 2 fit inside $0.025 budget ($0.010 each -> $0.005 remaining).
        for _ in 0..2 {
            let d = sel.select_tier(&high_ev);
            assert_eq!(d.selected_tier, AdaptiveTier::Tier3FrontierApi);
            sel.record_outcome(AdaptiveTier::Tier3FrontierApi, 0.9, true, 500.0, 0.010);
        }
        assert!((sel.remaining_usd_budget() - 0.005).abs() < 1e-9);

        // Call 3 exceeds remaining $0.005 budget -> falls back to Tier 2 local small LLM!
        let d3 = sel.select_tier(&high_ev);
        assert_eq!(d3.selected_tier, AdaptiveTier::Tier2LocalSmallLlm);
        assert_eq!(d3.reason, EscalationReason::FallbackBudgetExhausted);

        // Disable Tier 2 -> gracefully falls back all the way to Tier 1 LeJEPA/Laya!
        sel.set_tier2_available(false);
        let d4 = sel.select_tier(&high_ev);
        assert_eq!(d4.selected_tier, AdaptiveTier::Tier1LeJepaLaya);
        assert_eq!(d4.reason, EscalationReason::FallbackBudgetExhausted);

        // Refilling budget re-enables Tier 3 cleanly.
        sel.reset_usd_budget(1.0);
        assert_eq!(
            sel.select_tier(&high_ev).selected_tier,
            AdaptiveTier::Tier3FrontierApi
        );
    }

    #[test]
    fn adaptive_selector_auto_demotes_degraded_tier3_frontier_below_tier1_baseline() {
        let mut sel = AdaptiveTierSelector::new(AdaptiveTierConfig {
            frontier_available: true,
            tier2_available: true,
            demotion_min_samples: 8,
            brier_window: 16,
            brier_demotion_margin: 0.02,
            total_usd_budget: 10.0,
            ..AdaptiveTierConfig::default()
        });

        // Build a strong Tier-1 local baseline (rolling Brier = 0.01).
        for i in 0..12 {
            let hit = i % 2 == 0;
            let p = if hit { 0.90 } else { 0.10 };
            sel.record_outcome(AdaptiveTier::Tier1LeJepaLaya, p, hit, 0.05, 0.0);
        }
        assert!(sel.tier_stats(AdaptiveTier::Tier1LeJepaLaya).rolling_brier < 0.02);
        assert!(!sel.tier_stats(AdaptiveTier::Tier1LeJepaLaya).auto_demoted);

        // Feed degraded, overconfident wrong predictions from Tier-3 Frontier (Brier ~ 0.81).
        for i in 0..10 {
            let hit = i % 2 == 0;
            let bad_p = if hit { 0.10 } else { 0.90 };
            sel.record_outcome(AdaptiveTier::Tier3FrontierApi, bad_p, hit, 700.0, 0.02);
        }

        let t3 = sel.tier_stats(AdaptiveTier::Tier3FrontierApi);
        assert!(
            t3.auto_demoted,
            "expected degraded Tier-3 Frontier to auto-demote"
        );
        assert!(t3.rolling_brier > 0.50);

        // Subsequent high-EV ambiguous target MUST NOT escalate to demoted Tier 3!
        let ctx = EscalationContext {
            h_norm: 0.80,
            venn_abers_width: 0.50,
            ev_usd: 5_000.0,
            expected_accuracy_lift: Some(0.25),
            estimated_call_cost_usd: 0.02,
        };
        let d = sel.select_tier(&ctx);
        assert_eq!(d.selected_tier, AdaptiveTier::Tier2LocalSmallLlm);
        assert_eq!(d.reason, EscalationReason::FallbackTier3AutoDemoted);
    }

    #[test]
    fn adaptive_selector_auto_demotes_tier2_and_recovers_with_hysteresis() {
        let mut sel = AdaptiveTierSelector::new(AdaptiveTierConfig {
            frontier_available: false,
            tier2_available: true,
            demotion_min_samples: 8,
            brier_window: 12,
            brier_demotion_margin: 0.02,
            ..AdaptiveTierConfig::default()
        });

        // Healthy Tier-1 baseline: Brier = 0.04.
        for i in 0..10 {
            let hit = i % 2 == 0;
            sel.record_outcome(
                AdaptiveTier::Tier1LeJepaLaya,
                if hit { 0.80 } else { 0.20 },
                hit,
                0.05,
                0.0,
            );
        }

        // Degrade Tier-2: Brier = 0.64 -> auto-demoted!
        for i in 0..8 {
            let hit = i % 2 == 0;
            sel.record_outcome(
                AdaptiveTier::Tier2LocalSmallLlm,
                if hit { 0.20 } else { 0.80 },
                hit,
                40.0,
                0.0,
            );
        }
        assert!(
            sel.tier_stats(AdaptiveTier::Tier2LocalSmallLlm)
                .auto_demoted
        );

        // Uncertain decision falls back to Tier 1 because Tier 2 is demoted.
        let uncertain = EscalationContext {
            h_norm: 0.40,
            venn_abers_width: 0.28,
            ev_usd: 100.0,
            expected_accuracy_lift: None,
            estimated_call_cost_usd: 0.02,
        };
        assert_eq!(
            sel.select_tier(&uncertain).selected_tier,
            AdaptiveTier::Tier1LeJepaLaya
        );

        // Feed 12 well-calibrated Tier-2 samples (Brier = 0.0025 <= Tier-1 baseline 0.04) -> recovers!
        for i in 0..12 {
            let hit = i % 2 == 0;
            sel.record_outcome(
                AdaptiveTier::Tier2LocalSmallLlm,
                if hit { 0.95 } else { 0.05 },
                hit,
                35.0,
                0.0,
            );
        }
        assert!(
            !sel.tier_stats(AdaptiveTier::Tier2LocalSmallLlm)
                .auto_demoted
        );
        assert_eq!(
            sel.select_tier(&uncertain).selected_tier,
            AdaptiveTier::Tier2LocalSmallLlm
        );
    }

    #[test]
    fn adaptive_selector_auto_demotes_miscalibrated_tier1_to_tier2() {
        let mut sel = AdaptiveTierSelector::new(AdaptiveTierConfig {
            frontier_available: false,
            tier2_available: true,
            demotion_min_samples: 8,
            tier1_max_brier: 0.30,
            ..AdaptiveTierConfig::default()
        });

        for i in 0..10 {
            let hit = i % 2 == 0;
            sel.record_outcome(
                AdaptiveTier::Tier1LeJepaLaya,
                if hit { 0.10 } else { 0.90 },
                hit,
                0.05,
                0.0,
            );
        }
        assert!(sel.tier_stats(AdaptiveTier::Tier1LeJepaLaya).auto_demoted);

        let routine = EscalationContext {
            h_norm: 0.05,
            venn_abers_width: 0.05,
            ev_usd: 50.0,
            expected_accuracy_lift: None,
            estimated_call_cost_usd: 0.02,
        };
        let d = sel.select_tier(&routine);
        assert_eq!(d.selected_tier, AdaptiveTier::Tier2LocalSmallLlm);
        assert_eq!(d.reason, EscalationReason::Tier1AutoDemotedToTier2);
    }

    #[test]
    fn adaptive_selector_empirical_accuracy_lift_tracks_brier_advantage() {
        let mut sel = AdaptiveTierSelector::new(AdaptiveTierConfig {
            frontier_available: true,
            demotion_min_samples: 8,
            brier_window: 16,
            default_expected_accuracy_lift: 0.15,
            ..AdaptiveTierConfig::default()
        });

        // Cold start uses configured prior lift.
        assert!((sel.effective_expected_accuracy_lift(None) - 0.15).abs() < 1e-9);

        // Tier-1 Brier = 0.16 (p = 0.6/0.4), Tier-3 Brier = 0.01 (p = 0.9/0.1) -> lift = 0.15!
        for i in 0..10 {
            let hit = i % 2 == 0;
            sel.record_outcome(
                AdaptiveTier::Tier1LeJepaLaya,
                if hit { 0.60 } else { 0.40 },
                hit,
                0.05,
                0.0,
            );
            sel.record_outcome(
                AdaptiveTier::Tier3FrontierApi,
                if hit { 0.90 } else { 0.10 },
                hit,
                500.0,
                0.01,
            );
        }
        let lift = sel.effective_expected_accuracy_lift(None);
        assert!(
            (lift - 0.15).abs() < 1e-6,
            "expected lift ~0.15, got {lift}"
        );
    }

    #[test]
    fn zero_nan_or_inf_across_extreme_floats() {
        let extreme_cfg = AdaptiveTierConfig {
            tier2_entropy_threshold: f64::NAN,
            tier2_venn_abers_width_threshold: f64::INFINITY,
            entropy_threshold: f64::NEG_INFINITY,
            width_threshold: f64::NAN,
            brier_window: 0,
            demotion_min_samples: 0,
            brier_demotion_margin: f64::NAN,
            tier1_max_brier: f64::INFINITY,
            total_usd_budget: f64::NAN,
            baseline_frontier_call_cost_usd: f64::INFINITY,
            default_expected_accuracy_lift: f64::NEG_INFINITY,
            tier2_available: true,
            frontier_available: true,
        };
        let mut sel = AdaptiveTierSelector::new(extreme_cfg);
        assert!(sel.remaining_usd_budget().is_finite());
        assert_eq!(sel.remaining_usd_budget(), 0.0);

        sel.reset_usd_budget(100.0);

        let extremes = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            f64::MIN,
            -0.0,
            -1e10,
            1e308,
        ];
        for &x in &extremes {
            let ctx = EscalationContext {
                h_norm: x,
                venn_abers_width: x,
                ev_usd: x,
                expected_accuracy_lift: Some(x),
                estimated_call_cost_usd: x,
            };
            let d = sel.select_tier(&ctx);
            assert!(d.value_of_escalation_usd.is_finite());
            assert!(d.net_voe_usd.is_finite());
            assert!(d.expected_accuracy_lift.is_finite());
            assert!(d.estimated_call_cost_usd.is_finite());
            assert!(d.remaining_usd_budget.is_finite());
            // Non-finite or negative inputs MUST fail closed off Tier-3 paid API!
            if !x.is_finite() || x < 0.0 {
                assert_ne!(
                    d.selected_tier,
                    AdaptiveTier::Tier3FrontierApi,
                    "extreme float {x} must never authorize paid Tier-3 call"
                );
            }
            sel.record_outcome(AdaptiveTier::Tier1LeJepaLaya, x, false, x, x);
            sel.record_outcome(AdaptiveTier::Tier2LocalSmallLlm, x, true, x, x);
            sel.record_outcome(AdaptiveTier::Tier3FrontierApi, x, false, x, x);
        }

        let summary = sel.summary();
        assert!(summary.local_resolution_pct.is_finite());
        assert!(summary.estimated_frontier_usd_saved.is_finite());
        assert!(summary.remaining_usd_budget.is_finite());
        for st in [&summary.tier1, &summary.tier2, &summary.tier3] {
            assert!(st.rolling_brier.is_finite());
            assert!(st.total_latency_ms.is_finite());
            assert!(st.total_cost_usd.is_finite());
            assert!(st.mean_latency_ms().is_finite());
            assert!(st.corroborated_hit_rate().is_finite());
        }

        let price_cfg = FrontierApiConfig {
            cost_per_1k_input_usd: f64::NAN,
            cost_per_1k_output_usd: f64::INFINITY,
            ..FrontierApiConfig::default()
        };
        assert!(price_cfg
            .estimate_call_cost_usd(u32::MAX, u32::MAX)
            .is_finite());
    }

    #[test]
    fn ipv6_loopback_broker_and_endpoint_url_normalization() {
        let v6_cfg = FrontierApiConfig::loopback_broker(
            FrontierProvider::OpenAiCompatible,
            "http://[::1]:8788",
            "local-v6",
        );
        let v6_b = FrontierApiBackend::with_api_key(v6_cfg, None).expect("ipv6 loopback");
        assert!(v6_b.is_loopback_broker());
        assert_eq!(v6_b.endpoint_url(), "http://[::1]:8788/v1/chat/completions");

        let lh_cfg = FrontierApiConfig::loopback_broker(
            FrontierProvider::Anthropic,
            "http://localhost:8788/v1",
            "claude-sonnet-4-20250514",
        );
        let lh_b = FrontierApiBackend::with_api_key(lh_cfg, None).expect("localhost anthropic");
        assert_eq!(lh_b.endpoint_url(), "http://localhost:8788/v1/messages");

        let gem_cfg = FrontierApiConfig::loopback_broker(
            FrontierProvider::Gemini,
            "http://127.0.0.1:8788/v1beta",
            "models/gemini-2.5-flash",
        );
        let gem_b = FrontierApiBackend::with_api_key(gem_cfg, None).expect("gemini models prefix");
        assert_eq!(
            gem_b.endpoint_url(),
            "http://127.0.0.1:8788/v1beta/models/gemini-2.5-flash:generateContent"
        );
    }

    #[tokio::test]
    async fn missing_usage_metadata_falls_back_to_token_estimate() {
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post(|| async {
                    Json(serde_json::json!({
                        "choices": [{
                            "message": {
                                "content": "{\"verdict\":\"likely_fp\",\"evidence_gaps\":[],\"confidence\":0.88}"
                            }
                        }]
                    }))
                }),
            )
            .route(
                "/v1beta/models/gemini-2.5-flash:generateContent",
                post(|| async {
                    Json(serde_json::json!({
                        "candidates": [{
                            "content": {
                                "parts": [{
                                    "text": "{\"verdict\":\"likely_tp\",\"evidence_gaps\":[],\"confidence\":0.85}"
                                }]
                            }
                        }]
                    }))
                }),
            );
        let (base_url, handle) = spawn_mock_server(app).await;

        let oa = FrontierApiBackend::with_api_key(
            FrontierApiConfig::loopback_broker(
                FrontierProvider::OpenAi,
                base_url.clone(),
                "gpt-4o-mini",
            ),
            Some(["sk", "test"].join("-")),
        )
        .expect("openai");
        let r1: LlmJsonResponse<FalsePositiveVerdict> = oa
            .infer_typed(
                StructuredTask::FalsePositiveFilter,
                "{}",
                "sys",
                "user payload",
                128,
            )
            .await
            .expect("oa ok");
        assert!(r1.tokens_used > 0);
        assert!(oa.usage_snapshot().total_cost_usd > 0.0);

        let gm = FrontierApiBackend::with_api_key(
            FrontierApiConfig::loopback_broker(
                FrontierProvider::Gemini,
                base_url,
                "gemini-2.5-flash",
            ),
            Some(["AIza", "test"].join("-")),
        )
        .expect("gemini");
        let r2: LlmJsonResponse<FalsePositiveVerdict> = gm
            .infer_typed(
                StructuredTask::FalsePositiveFilter,
                "{}",
                "sys",
                "user payload",
                128,
            )
            .await
            .expect("gm ok");
        assert!(r2.tokens_used > 0);

        handle.abort();
    }

    #[test]
    fn adaptive_tier_helpers_and_counterfactual_savings() {
        assert!(AdaptiveTier::Tier1LeJepaLaya.is_local());
        assert!(AdaptiveTier::Tier2LocalSmallLlm.is_local());
        assert!(!AdaptiveTier::Tier3FrontierApi.is_local());

        assert_eq!(
            AdaptiveTier::Tier1LeJepaLaya.to_ai_tier(),
            AiTier::Tier1NativeJepa
        );
        assert_eq!(
            AdaptiveTier::Tier2LocalSmallLlm.to_ai_tier(),
            AiTier::Tier2MicroSlm
        );
        assert_eq!(
            AdaptiveTier::Tier3FrontierApi.to_ai_tier(),
            AiTier::Tier3DeepReview
        );
        assert_eq!(AdaptiveTier::Tier1LeJepaLaya.as_str(), "tier1_lejepa_laya");
        assert_eq!(
            AdaptiveTier::Tier2LocalSmallLlm.as_str(),
            "tier2_local_small_llm"
        );
        assert_eq!(
            AdaptiveTier::Tier3FrontierApi.as_str(),
            "tier3_frontier_api"
        );

        let mut sel = AdaptiveTierSelector::default();
        assert!(!sel.config().frontier_available);
        sel.set_frontier_available(true);
        assert!(sel.config().frontier_available);
        sel.record_outcome_with_counterfactual(
            AdaptiveTier::Tier1LeJepaLaya,
            0.95,
            true,
            0.05,
            999.0, // ignored for local tiers!
            0.035,
        );
        assert_eq!(
            sel.tier_stats(AdaptiveTier::Tier1LeJepaLaya).total_cost_usd,
            0.0
        );
        assert!((sel.estimated_frontier_usd_saved() - 0.035).abs() < 1e-9);
        assert!((sel.local_resolution_pct() - 100.0).abs() < 1e-9);
    }

    #[tokio::test]
    async fn mock_http_gemini_and_anthropic_skip_thinking_blocks_before_json() {
        let app = Router::new()
            .route(
                "/v1beta/models/gemini-2.5-flash:generateContent",
                post(|| async {
                    Json(serde_json::json!({
                        "candidates": [{
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "text": "Let me reason carefully about whether this authz diff is real (not JSON yet).",
                                        "thought": true
                                    },
                                    {
                                        "text": "{\"verdict\":\"likely_tp\",\"evidence_gaps\":[],\"confidence\":0.97}"
                                    }
                                ]
                            }
                        }],
                        "usageMetadata": {
                            "promptTokenCount": 90,
                            "candidatesTokenCount": 50,
                            "totalTokenCount": 140
                        }
                    }))
                }),
            )
            .route(
                "/v1/messages",
                post(|| async {
                    Json(serde_json::json!({
                        "id": "msg_thinking_01",
                        "content": [
                            {
                                "type": "thinking",
                                "text": "Chain of thought prose without braces."
                            },
                            {
                                "type": "text",
                                "text": "{\"verdict\":\"likely_fp\",\"evidence_gaps\":[\"negative_control\"],\"confidence\":0.89}"
                            }
                        ],
                        "usage": { "input_tokens": 80, "output_tokens": 40 }
                    }))
                }),
            );

        let (base_url, handle) = spawn_mock_server(app).await;

        let gem = FrontierApiBackend::with_api_key(
            FrontierApiConfig::loopback_broker(
                FrontierProvider::Gemini,
                base_url.clone(),
                "gemini-2.5-flash",
            ),
            Some(["AIza", "thinking", "test"].join("-")),
        )
        .expect("gemini thinking backend");
        let gem_resp: LlmJsonResponse<FalsePositiveVerdict> = gem
            .infer_typed(
                StructuredTask::FalsePositiveFilter,
                "{}",
                "sys",
                "evidence",
                256,
            )
            .await
            .expect("gemini skipped thought part and parsed final JSON");
        assert_eq!(gem_resp.parsed.verdict, "likely_tp");
        assert!((gem_resp.parsed.confidence - 0.97).abs() < 1e-9);

        let ant = FrontierApiBackend::with_api_key(
            FrontierApiConfig::loopback_broker(
                FrontierProvider::Anthropic,
                base_url,
                "claude-sonnet-4-20250514",
            ),
            Some(["sk", "ant", "thinking", "test"].join("-")),
        )
        .expect("anthropic thinking backend");
        let ant_resp: LlmJsonResponse<FalsePositiveVerdict> = ant
            .infer_typed(
                StructuredTask::FalsePositiveFilter,
                "{}",
                "sys",
                "evidence",
                256,
            )
            .await
            .expect("anthropic skipped thinking block and parsed text JSON");
        assert_eq!(ant_resp.parsed.verdict, "likely_fp");
        assert_eq!(
            ant_resp.parsed.evidence_gaps,
            vec!["negative_control".to_owned()]
        );

        handle.abort();
    }

    #[test]
    fn rejects_base_url_override_with_query_or_fragment() {
        for (provider, bad_url, remote, loopback) in [
            (
                FrontierProvider::OpenAi,
                "https://api.openai.com?foo=bar",
                true,
                false,
            ),
            (
                FrontierProvider::Gemini,
                "https://generativelanguage.googleapis.com?key=leaked",
                true,
                false,
            ),
            (
                FrontierProvider::Anthropic,
                "https://api.anthropic.com#frag",
                true,
                false,
            ),
            (
                FrontierProvider::OpenAiCompatible,
                "http://127.0.0.1:8788?token=leak",
                false,
                true,
            ),
            (
                FrontierProvider::OpenAiCompatible,
                "http://127.0.0.1:8788#section",
                false,
                true,
            ),
        ] {
            let mut cfg = FrontierApiConfig::for_provider(provider);
            cfg.base_url_override = Some(bad_url.to_owned());
            cfg.allow_remote_tier3 = remote;
            cfg.allow_loopback_broker = loopback;
            let res = FrontierApiBackend::with_api_key(cfg, Some(["sk", "valid"].join("-")));
            assert!(
                matches!(res, Err(AiError::BackendUnavailable(_))),
                "expected base URL `{bad_url}` with query/fragment to fail closed"
            );
        }
    }

    #[test]
    fn adaptive_selector_reset_usd_budget_restores_window_while_preserving_lifetime_spend() {
        let mut sel = AdaptiveTierSelector::new(AdaptiveTierConfig {
            frontier_available: true,
            tier2_available: true,
            total_usd_budget: 5.0,
            ..AdaptiveTierConfig::default()
        });
        let high_ev = EscalationContext {
            h_norm: 0.70,
            venn_abers_width: 0.40,
            ev_usd: 2_000.0,
            expected_accuracy_lift: Some(0.20),
            estimated_call_cost_usd: 1.0,
        };

        for _ in 0..5 {
            assert_eq!(
                sel.select_tier(&high_ev).selected_tier,
                AdaptiveTier::Tier3FrontierApi
            );
            sel.record_outcome(AdaptiveTier::Tier3FrontierApi, 0.9, true, 400.0, 1.0);
        }
        assert!((sel.remaining_usd_budget() - 0.0).abs() < 1e-9);
        assert!(
            (sel.tier_stats(AdaptiveTier::Tier3FrontierApi)
                .total_cost_usd
                - 5.0)
                .abs()
                < 1e-9
        );

        let exhausted = sel.select_tier(&high_ev);
        assert_eq!(exhausted.selected_tier, AdaptiveTier::Tier2LocalSmallLlm);
        assert_eq!(exhausted.reason, EscalationReason::FallbackBudgetExhausted);

        // Resetting window to the SAME $5.00 budget restores full $5.00 window capacity
        // while retaining cumulative lifetime spend == $5.00!
        sel.reset_usd_budget(5.0);
        assert!((sel.remaining_usd_budget() - 5.0).abs() < 1e-9);
        assert!(
            (sel.tier_stats(AdaptiveTier::Tier3FrontierApi)
                .total_cost_usd
                - 5.0)
                .abs()
                < 1e-9
        );
        let resumed = sel.select_tier(&high_ev);
        assert_eq!(resumed.selected_tier, AdaptiveTier::Tier3FrontierApi);
        assert_eq!(resumed.reason, EscalationReason::FrontierVoeEscalated);
    }

    #[test]
    fn adaptive_selector_degraded_tier1_cannot_raise_brier_ceiling_for_tier3() {
        let mut sel = AdaptiveTierSelector::new(AdaptiveTierConfig {
            frontier_available: true,
            tier2_available: true,
            demotion_min_samples: 8,
            brier_window: 16,
            tier1_max_brier: 0.30,
            brier_demotion_margin: 0.02,
            ..AdaptiveTierConfig::default()
        });

        // Severely degrade Tier 1 (Brier = 0.81 >> tier1_max_brier = 0.30).
        for i in 0..10 {
            let hit = i % 2 == 0;
            sel.record_outcome(
                AdaptiveTier::Tier1LeJepaLaya,
                if hit { 0.10 } else { 0.90 },
                hit,
                0.05,
                0.0,
            );
        }
        assert!(sel.tier_stats(AdaptiveTier::Tier1LeJepaLaya).auto_demoted);

        // Degrade Tier 3 to Brier = 0.49 (better than broken Tier-1 0.81, yet far worse than
        // tier1_max_brier 0.30 + 0.02). Tier 3 MUST STILL auto-demote!
        for i in 0..10 {
            let hit = i % 2 == 0;
            sel.record_outcome(
                AdaptiveTier::Tier3FrontierApi,
                if hit { 0.30 } else { 0.70 },
                hit,
                500.0,
                0.02,
            );
        }
        assert!(
            sel.tier_stats(AdaptiveTier::Tier3FrontierApi).auto_demoted,
            "degraded Tier 1 must never raise Brier ceiling for Tier 3 above tier1_max_brier"
        );
    }

    proptest::proptest! {
        #[test]
        fn adaptive_selector_proptest_preserves_finite_invariants_and_budget(
            h_norm in -2.0_f64..2.0_f64,
            width in -2.0_f64..2.0_f64,
            ev_usd in -100.0_f64..10_000.0_f64,
            lift in -1.0_f64..2.0_f64,
            cost in -1.0_f64..5.0_f64,
            pred_prob in -1.0_f64..2.0_f64,
            hit in proptest::bool::ANY,
        ) {
            let mut sel = AdaptiveTierSelector::new(AdaptiveTierConfig {
                frontier_available: true,
                tier2_available: true,
                total_usd_budget: 2.5,
                ..AdaptiveTierConfig::default()
            });
            let ctx = EscalationContext {
                h_norm,
                venn_abers_width: width,
                ev_usd,
                expected_accuracy_lift: Some(lift),
                estimated_call_cost_usd: cost,
            };
            let d = sel.select_tier(&ctx);
            proptest::prop_assert!(d.value_of_escalation_usd.is_finite());
            proptest::prop_assert!(d.net_voe_usd.is_finite());
            proptest::prop_assert!(d.expected_accuracy_lift.is_finite());
            proptest::prop_assert!((0.0..=1.0).contains(&d.expected_accuracy_lift));
            proptest::prop_assert!(d.estimated_call_cost_usd.is_finite());
            proptest::prop_assert!(d.remaining_usd_budget >= 0.0);

            sel.record_outcome(d.selected_tier, pred_prob, hit, 10.0, d.estimated_call_cost_usd);
            let pct = sel.local_resolution_pct();
            proptest::prop_assert!(pct.is_finite() && (0.0..=100.0).contains(&pct));
            proptest::prop_assert!(sel.remaining_usd_budget() >= 0.0);
            proptest::prop_assert!(sel.estimated_frontier_usd_saved() >= 0.0);
        }
    }

    #[test]
    fn frontier_rejects_non_ascii_or_space_api_key_and_uncapped_voe_cost() {
        // #273 #42: FrontierApiBackend::with_api_key rejects non-ASCII, space, control, and DEL bytes.
        for bad_key in [
            "key with space",
            "key-caf\u{00e9}",
            "key\x7fdel",
            "key\nline",
        ] {
            let cfg = FrontierApiConfig {
                provider: FrontierProvider::OpenAi,
                model: "gpt-4o-mini".into(),
                allow_remote_tier3: true,
                ..FrontierApiConfig::default()
            };
            assert!(
                FrontierApiBackend::with_api_key(cfg, Some(bad_key.into())).is_err(),
                "expected key rejection for `{bad_key:?}`"
            );
        }

        // #273 #30: AdaptiveTierSelector must NEVER clamp estimated_call_cost_usd downward to 1e6!
        let sel = AdaptiveTierSelector::new(AdaptiveTierConfig {
            frontier_available: true,
            tier2_available: true,
            total_usd_budget: 2_000_000.0,
            ..AdaptiveTierConfig::default()
        });
        let decision = sel.select_tier(&EscalationContext {
            h_norm: 0.90,
            venn_abers_width: 0.50,
            ev_usd: 10_000_000.0,
            expected_accuracy_lift: Some(0.25),   // VoE = $2.5M
            estimated_call_cost_usd: 5_000_000.0, // Cost = $5M > $2.5M VoE AND > $2M budget!
        });
        assert_ne!(decision.selected_tier, AdaptiveTier::Tier3FrontierApi);
        assert_eq!(decision.reason, EscalationReason::FallbackVoeNegative);
        assert!(!decision.voe_positive);
        assert_eq!(decision.estimated_call_cost_usd, 5_000_000.0);

        // Even when VoE > cost, huge uncapped cost exceeding budget MUST be blocked!
        let budget_blocked = sel.select_tier(&EscalationContext {
            h_norm: 0.90,
            venn_abers_width: 0.50,
            ev_usd: 100_000_000.0,
            expected_accuracy_lift: Some(0.25), // VoE = $25M > $5M cost
            estimated_call_cost_usd: 5_000_000.0, // Cost = $5M > $2M budget
        });
        assert_ne!(budget_blocked.selected_tier, AdaptiveTier::Tier3FrontierApi);
        assert_eq!(
            budget_blocked.reason,
            EscalationReason::FallbackBudgetExhausted
        );
    }
}
