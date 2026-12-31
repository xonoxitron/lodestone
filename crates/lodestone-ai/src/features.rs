//! Deterministic feature encoding (`FeatureVector160` + `ActionVector32`) for the Tier-1
//! LeJEPA latent world model and counterfactual MPC planner (`#8 §3.1`).
//!
//! - Online Welford running mean/variance normalization clipped to `[-5.0, +5.0]`.
//! - Double-hashed FNV-1a signed feature hashing (Weinberger trick, zero vocabulary table).
//! - Guaranteed finite outputs (all NaN/Inf inputs sanitized to `0.0`).

use std::sync::OnceLock;

use lodestone_core::{
    ActionVector32, AssetObservables, FeatureVector160, ProbeAction, ProgramMetrics,
};
use serde::{Deserialize, Serialize};

/// Maximum permitted dimension for [`WelfordNormalizer`] (prevents OOB & OOM on deserialization).
pub const MAX_WELFORD_DIM: usize = 4_096;
/// Maximum finite magnitude permitted for running `mean` so `delta * delta2` never overflows `f64::MAX`.
const MAX_WELFORD_MEAN_ABS: f64 = 1e100;
/// Maximum finite `m2` sum of squared deviations permitted on deserialization and updates.
const MAX_WELFORD_M2: f64 = 1e200;

#[derive(Deserialize)]
struct WelfordNormalizerRaw {
    dim: usize,
    count: u64,
    #[serde(default)]
    dim_counts: Vec<u64>,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

/// Online Welford running mean/variance normalizer over `N` scalar channels.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "WelfordNormalizerRaw")]
pub struct WelfordNormalizer {
    dim: usize,
    count: u64,
    #[serde(default)]
    dim_counts: Vec<u64>,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl TryFrom<WelfordNormalizerRaw> for WelfordNormalizer {
    type Error = String;

    fn try_from(raw: WelfordNormalizerRaw) -> Result<Self, Self::Error> {
        if raw.dim > MAX_WELFORD_DIM {
            return Err(format!(
                "WelfordNormalizer dim {} exceeds max {}",
                raw.dim, MAX_WELFORD_DIM
            ));
        }
        if raw.mean.len() != raw.dim || raw.m2.len() != raw.dim {
            return Err(format!(
                "WelfordNormalizer vector length mismatch: dim={}, mean.len()={}, m2.len()={}",
                raw.dim,
                raw.mean.len(),
                raw.m2.len()
            ));
        }
        if !raw
            .mean
            .iter()
            .all(|v| v.is_finite() && v.abs() <= MAX_WELFORD_MEAN_ABS)
            || !raw
                .m2
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0 && *v <= MAX_WELFORD_M2)
        {
            return Err(
                "WelfordNormalizer contains non-finite/out-of-range mean or negative/non-finite m2"
                    .into(),
            );
        }
        let dim_counts = if raw.dim_counts.is_empty() {
            vec![raw.count; raw.dim]
        } else if raw.dim_counts.len() == raw.dim {
            raw.dim_counts
        } else {
            return Err(format!(
                "WelfordNormalizer dim_counts length {} != dim {}",
                raw.dim_counts.len(),
                raw.dim
            ));
        };
        Ok(Self {
            dim: raw.dim,
            count: raw.count,
            dim_counts,
            mean: raw.mean,
            m2: raw.m2,
        })
    }
}

impl WelfordNormalizer {
    /// Creates a new normalizer for `dim` continuous features (capped at [`MAX_WELFORD_DIM`]).
    #[must_use]
    pub fn new(dim: usize) -> Self {
        let dim = dim.min(MAX_WELFORD_DIM);
        Self {
            dim,
            count: 0,
            dim_counts: vec![0; dim],
            mean: vec![0.0; dim],
            m2: vec![0.0; dim],
        }
    }

    /// Number of observations incorporated so far.
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Updates running statistics with `raw` and writes clipped z-scores into `out`.
    pub(crate) fn update_and_normalize_into(&mut self, raw: &[f32], out: &mut [f32]) {
        let len = self
            .dim
            .min(raw.len())
            .min(self.mean.len())
            .min(self.m2.len());
        if self.dim_counts.len() != self.dim {
            self.dim_counts = vec![self.count; self.dim];
        }
        self.count = self.count.saturating_add(1);
        for (i, &r) in raw.iter().enumerate().take(len) {
            self.dim_counts[i] = self.dim_counts[i].saturating_add(1);
            let n = self.dim_counts[i] as f64;
            let x = sanitize_f32(r) as f64;
            let delta = x - self.mean[i];
            let next_mean = self.mean[i] + delta / n;
            if next_mean.is_finite() {
                self.mean[i] = next_mean.clamp(-MAX_WELFORD_MEAN_ABS, MAX_WELFORD_MEAN_ABS);
            }
            let delta2 = x - self.mean[i];
            let next_m2 = self.m2[i] + delta * delta2;
            if next_m2.is_finite() && next_m2 >= 0.0 {
                self.m2[i] = next_m2.min(MAX_WELFORD_M2);
            }
        }
        self.normalize_into(raw, out);
    }

    /// Updates running statistics with `raw` and returns clipped z-scores in `[-5.0, +5.0]`.
    pub fn update_and_normalize(&mut self, raw: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.dim];
        self.update_and_normalize_into(raw, &mut out);
        out
    }

    /// Normalizes `raw` without mutating running statistics, writing clipped z-scores into `out`.
    pub(crate) fn normalize_into(&self, raw: &[f32], out: &mut [f32]) {
        let len = self
            .dim
            .min(raw.len())
            .min(out.len())
            .min(self.mean.len())
            .min(self.m2.len());
        for (i, &r) in raw.iter().enumerate().take(len) {
            let x = sanitize_f32(r) as f64;
            let c = self.dim_counts.get(i).copied().unwrap_or(self.count);
            let val = if c < 2 {
                x
            } else {
                let var = (self.m2[i] / (c - 1) as f64).max(0.0);
                let std = var.sqrt().max(1e-4);
                (x - self.mean[i]) / std
            };
            out[i] = sanitize_f32(val as f32).clamp(-5.0, 5.0);
        }
    }

    /// Normalizes `raw` without mutating running statistics, clipped to `[-5.0, +5.0]`.
    #[must_use]
    pub fn normalize(&self, raw: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.dim];
        self.normalize_into(raw, &mut out);
        out
    }
}

/// Deterministic 64-bit FNV-1a hash with an explicit seed basis for double hashing.
#[must_use]
pub fn fnv1a_64_seeded(bytes: &[u8], seed: u64) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = seed;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[inline]
fn fnv1a_64_ascii_lower_seeded(bytes: &[u8], seed: u64) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = seed;
    for &b in bytes {
        hash ^= u64::from(b.to_ascii_lowercase());
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Zero-allocation signed feature hashing into an existing output slice `out`.
pub(crate) fn signed_feature_hash_into(tokens: &[String], out: &mut [f32]) {
    const SEED_BUCKET: u64 = 0xcbf2_9ce4_8422_2325;
    const SEED_SIGN: u64 = 0x9e37_79b9_7f4a_7c15;
    let dim = out.len();
    out.fill(0.0);
    if dim == 0 {
        return;
    }
    for tok in tokens {
        let cleaned = tok.trim();
        if cleaned.is_empty() {
            continue;
        }
        let bytes = cleaned.as_bytes();
        let bucket = (fnv1a_64_ascii_lower_seeded(bytes, SEED_BUCKET) as usize) % dim;
        let sign_hash = fnv1a_64_ascii_lower_seeded(bytes, SEED_SIGN);
        let sign = if (sign_hash & 1) == 0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        out[bucket] += sign;
    }
    let norm_sq: f32 = out.iter().map(|v| v * v).sum();
    if norm_sq > 1e-12 {
        let inv_norm = norm_sq.sqrt().recip();
        for v in out.iter_mut() {
            *v = sanitize_f32(*v * inv_norm).clamp(-5.0, 5.0);
        }
    }
}

/// Double-hashed FNV-1a signed feature hashing (Weinberger trick) with L2 normalization.
#[must_use]
pub fn signed_feature_hash(tokens: &[String], dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; dim];
    signed_feature_hash_into(tokens, &mut out);
    out
}

/// Structured asset, network, HTTP, delta, and token observation mapped to [`FeatureVector160`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StateObservation {
    // --- Block A: Network / TLS / HTTP structure (32 dims) ---
    /// TCP port class index (`0..8`: 80, 443, 8080/8443, 22, mail/ftp, db/cache, api/rpc, other).
    pub port_class: u8,
    /// TLS certificate age in days.
    pub tls_cert_age_days: f32,
    /// Number of SAN entries on the certificate.
    pub tls_san_count: u32,
    /// True if certificate is self-signed.
    pub tls_self_signed: bool,
    /// True if certificate covers a wildcard SAN.
    pub tls_wildcard: bool,
    /// Normalized issuer entropy `[0.0, 1.0]`.
    pub tls_issuer_entropy: f32,
    /// True if TLS certificate fingerprint changed since last snapshot.
    pub tls_cert_changed: bool,
    /// True if origin is not fronted by a known CDN.
    pub is_non_cdn: bool,
    /// Normalized ASN class feature `[0.0, 1.0]`.
    pub asn_class_norm: f32,
    /// Length of DNS CNAME chain.
    pub cname_depth: u8,
    /// True if AAAA records exist.
    pub has_ipv6: bool,
    /// Number of subdomain labels beyond eTLD+1.
    pub subdomain_depth: u8,
    /// Exponential decay freshness for newly resolved hosts `[0.0, 1.0]`.
    pub new_host_decay: f32,
    /// HTTP status code (`0` if non-HTTP).
    pub http_status: u16,
    /// HTTP response body length in bytes.
    pub http_body_len: u64,
    /// HTTP response latency in milliseconds.
    pub http_latency_ms: f32,
    /// Redirect hop count.
    pub http_redirects: u8,
    /// Fraction of recommended security headers present `[0.0, 1.0]`.
    pub sec_header_density: f32,
    /// Fraction of cookie hardening flags (`Secure`, `HttpOnly`, `SameSite`) present `[0.0, 1.0]`.
    pub cookie_flag_density: f32,

    // --- Block B: Surface & stack prior (32 dims) ---
    /// 12 surface flags: `[api, graphql, openapi, auth, oauth_sso, upload, webhook, admin_debug, metrics_actuator, staging_dev, websocket, custom_app]`.
    pub surface_flags: [bool; 12],
    /// Highest EPSS score across detected tech CVEs `[0.0, 1.0]`.
    pub max_epss: f32,
    /// True if any detected tech matches a CISA KEV CVE.
    pub has_kev: bool,
    /// Total matched CVE count for detected stack.
    pub cve_count: u32,
    /// Per-CWE-family prior densities (8 canonical OWASP/CWE buckets).
    pub cwe_family_densities: [f32; 8],
    /// Normalized technology stack cluster index.
    pub stack_cluster_norm: f32,
    /// Program expected severity-weighted payout in USD.
    pub expected_payout_usd: f32,
    /// Program crowding metric.
    pub program_crowding: f32,
    /// EWMA HTTP 429/WAF block rate `[0.0, 1.0]`.
    pub waf_ewma: f32,
    /// Historical valid hit rate on this program/host `[0.0, 1.0]`.
    pub hit_rate: f32,
    /// Historical false-positive rate `[0.0, 1.0]`.
    pub fp_rate: f32,
    /// Hours since last scan.
    pub hours_since_scan: f32,
    /// Freshness delta multiplier `M_delta`.
    pub delta_score: f32,
    /// True if private invite-only program.
    pub is_private: bool,

    // --- Block C: Explicit temporal delta `x_t - x_{t-1}` (32 dims) ---
    /// True if HTTP status flipped (e.g. 403 -> 200).
    pub status_flipped: bool,
    /// Absolute difference in `ln(1 + body_len)`.
    pub abs_delta_ln_len: f32,
    /// Header set Jaccard distance `[0.0, 1.0]`.
    pub header_jaccard_dist: f32,
    /// True if TLS fingerprint changed.
    pub tls_fp_changed: bool,
    /// True if JS bundle hash changed.
    pub js_hash_changed: bool,
    /// Newly added routes delta count.
    pub delta_routes: i32,
    /// Newly added parameters delta count.
    pub delta_params: i32,
    /// Normalized title SimHash Hamming distance `[0.0, 1.0]`.
    pub title_simhash_dist: f32,
    /// Normalized body SimHash Hamming distance `[0.0, 1.0]`.
    pub body_simhash_dist: f32,
    /// Stack technology set Jaccard distance `[0.0, 1.0]`.
    pub stack_jaccard_dist: f32,
    /// Hours elapsed since previous snapshot.
    pub dt_hours: f32,
    /// Symbolic delta event tags (e.g. `"new_route_added"`, `"auth_scheme_removed"`).
    pub diff_event_tags: Vec<String>,

    // --- Block D: Feature-hashed tokens/n-grams (64 dims) ---
    /// URL path and parameter tokens (hashed into 24 dims).
    pub url_tokens: Vec<String>,
    /// Response header / server / CORS tokens (hashed into 16 dims).
    pub header_tokens: Vec<String>,
    /// HTML title / error / JS-route tokens (hashed into 24 dims).
    pub content_tokens: Vec<String>,
}

impl StateObservation {
    /// Builds a baseline [`StateObservation`] directly from `lodestone-core` DTOs.
    #[must_use]
    pub fn from_observables(asset: &AssetObservables, program: Option<&ProgramMetrics>) -> Self {
        let mut obs = Self {
            is_non_cdn: asset.is_non_cdn_origin,
            surface_flags: [
                asset.has_api_or_graphql,
                asset.has_api_or_graphql,
                asset.has_api_or_graphql,
                asset.has_auth_or_sso,
                asset.has_auth_or_sso,
                asset.has_upload_or_webhook,
                asset.has_upload_or_webhook,
                asset.is_admin_or_staging,
                false,
                asset.is_admin_or_staging,
                false,
                asset.is_custom_app,
            ],
            max_epss: asset.max_tech_epss as f32,
            has_kev: asset.has_kev_tech,
            waf_ewma: asset.ewma_block_rate as f32,
            hours_since_scan: asset.hours_since_last_scan as f32,
            url_tokens: tokenize_ascii(&asset.asset_id),
            content_tokens: asset.technologies.clone(),
            ..Self::default()
        };
        if let Some(p) = program {
            obs.is_private = p.is_private;
            let total_reports =
                (u64::from(p.resolved_count) + u64::from(p.na_informative_count)).max(1) as f32;
            obs.hit_rate = p.resolved_count as f32 / total_reports;
            obs.fp_rate = p.na_informative_count as f32 / total_reports;
            obs.program_crowding =
                (p.resolved_count as f32 / p.in_scope_asset_count.max(1) as f32).ln_1p();
            let max_bounty = p
                .payout_table
                .critical
                .or(p.payout_table.high)
                .or(p.payout_table.medium)
                .or(p.payout_table.low)
                .map(|(_, hi)| hi as f32)
                .unwrap_or(if p.offers_bounty { 650.0 } else { 50.0 });
            obs.expected_payout_usd = max_bounty;
        }
        obs
    }
}

/// Structured action descriptor mapped to [`ActionVector32`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionDescriptor {
    /// Closed probe action kind (`0..12` one-hot).
    pub action: ProbeAction,
    /// Normalized request rate fraction `[0.0, 1.0]`.
    pub rate_norm: f32,
    /// Normalized crawl/probe depth `[0.0, 1.0]`.
    pub depth_norm: f32,
    /// Normalized HTTP method code (`0.0`=passive, `0.25`=GET, `0.5`=HEAD, `0.75`=OPTIONS, `1.0`=POST/other).
    pub method_code: f32,
    /// True if action sends active target traffic.
    pub is_active: bool,
    /// Template/specialist tags hashed into dims `16..32`.
    pub tags: Vec<String>,
}

impl ActionDescriptor {
    /// Creates a canonical default descriptor for a closed [`ProbeAction`].
    #[must_use]
    pub fn from_probe_action(action: ProbeAction) -> Self {
        let (rate_norm, depth_norm, method_code, is_active, tag) = match action {
            ProbeAction::PassiveInspect => (0.0, 0.1, 0.0, false, "passive"),
            ProbeAction::HttpFingerprint => (0.3, 0.2, 0.25, true, "http_fp"),
            ProbeAction::ArtifactDiff => (0.4, 0.5, 0.25, true, "artifact_diff"),
            ProbeAction::SafeParamProbe => (0.5, 0.6, 0.25, true, "param_probe"),
            ProbeAction::CorsOriginCheck => (0.2, 0.3, 0.25, true, "cors"),
            ProbeAction::RedirectCanaryCheck => (0.2, 0.3, 0.25, true, "redirect_canary"),
            ProbeAction::AuthzDiffCheck => (0.3, 0.5, 0.25, true, "authz_diff"),
            ProbeAction::JwtOauthCheck => (0.2, 0.4, 0.25, true, "jwt_oauth"),
            ProbeAction::TakeoverAudit => (0.2, 0.3, 0.25, true, "takeover"),
            ProbeAction::GraphqlBoundaryCheck => (0.3, 0.4, 1.0, true, "graphql"),
            ProbeAction::TargetedNuclei => (0.7, 0.7, 0.25, true, "nuclei_targeted"),
            ProbeAction::WhiteboxStaticBridge => (0.0, 0.8, 0.0, false, "whitebox_sast"),
        };
        Self {
            action,
            rate_norm,
            depth_norm,
            method_code,
            is_active,
            tags: vec![tag.into()],
        }
    }
}

/// Maps [`ProbeAction`] to its fixed `0..12` index.
#[must_use]
pub const fn probe_action_index(action: ProbeAction) -> usize {
    match action {
        ProbeAction::PassiveInspect => 0,
        ProbeAction::HttpFingerprint => 1,
        ProbeAction::ArtifactDiff => 2,
        ProbeAction::SafeParamProbe => 3,
        ProbeAction::CorsOriginCheck => 4,
        ProbeAction::RedirectCanaryCheck => 5,
        ProbeAction::AuthzDiffCheck => 6,
        ProbeAction::JwtOauthCheck => 7,
        ProbeAction::TakeoverAudit => 8,
        ProbeAction::GraphqlBoundaryCheck => 9,
        ProbeAction::TargetedNuclei => 10,
        ProbeAction::WhiteboxStaticBridge => 11,
    }
}

/// All 12 closed [`ProbeAction`] variants in canonical index order.
pub const ALL_PROBE_ACTIONS: [ProbeAction; 12] = [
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

/// Stateful deterministic encoder translating [`StateObservation`] -> [`FeatureVector160`]
/// and [`ActionDescriptor`] -> [`ActionVector32`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureEncoder {
    /// Online Welford normalizer over continuous scalar dimensions (Blocks A/B/C).
    normalizer: WelfordNormalizer,
}

impl Default for FeatureEncoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Indices within `0..96` that represent unbounded continuous quantities normalized via Welford.
const CONTINUOUS_INDICES: [usize; 16] =
    [8, 9, 16, 18, 27, 28, 29, 46, 56, 57, 61, 62, 65, 69, 70, 74];

impl FeatureEncoder {
    /// Creates a fresh [`FeatureEncoder`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            normalizer: WelfordNormalizer::new(CONTINUOUS_INDICES.len()),
        }
    }

    /// Borrows the internal [`WelfordNormalizer`].
    #[must_use]
    pub const fn normalizer(&self) -> &WelfordNormalizer {
        &self.normalizer
    }

    /// Encodes `obs` into [`FeatureVector160`], updating online Welford normalization stats.
    pub fn encode_state_mut(&mut self, obs: &StateObservation) -> FeatureVector160 {
        let mut raw = build_raw_state_vector(obs);
        let mut cont = [0.0_f32; 16];
        let mut normed = [0.0_f32; 16];
        for (slot, &idx) in cont.iter_mut().zip(CONTINUOUS_INDICES.iter()) {
            *slot = raw[idx];
        }
        self.normalizer
            .update_and_normalize_into(&cont, &mut normed);
        for (&idx, &val) in CONTINUOUS_INDICES.iter().zip(normed.iter()) {
            raw[idx] = val;
        }
        finalize_160(raw)
    }

    /// Encodes `obs` into [`FeatureVector160`] without mutating Welford stats.
    #[must_use]
    pub fn encode_state(&self, obs: &StateObservation) -> FeatureVector160 {
        let mut raw = build_raw_state_vector(obs);
        let mut cont = [0.0_f32; 16];
        let mut normed = [0.0_f32; 16];
        for (slot, &idx) in cont.iter_mut().zip(CONTINUOUS_INDICES.iter()) {
            *slot = raw[idx];
        }
        self.normalizer.normalize_into(&cont, &mut normed);
        for (&idx, &val) in CONTINUOUS_INDICES.iter().zip(normed.iter()) {
            raw[idx] = val;
        }
        finalize_160(raw)
    }

    /// Encodes an [`ActionDescriptor`] into [`ActionVector32`].
    #[must_use]
    pub fn encode_action(desc: &ActionDescriptor) -> ActionVector32 {
        let mut out = [0.0_f32; 32];
        out[probe_action_index(desc.action)] = 1.0;
        out[12] = sanitize_f32(desc.rate_norm).clamp(0.0, 1.0);
        out[13] = sanitize_f32(desc.depth_norm).clamp(0.0, 1.0);
        out[14] = sanitize_f32(desc.method_code).clamp(0.0, 1.0);
        out[15] = if desc.is_active { 1.0 } else { 0.0 };
        signed_feature_hash_into(&desc.tags, &mut out[16..32]);
        ActionVector32(out)
    }

    /// Zero-allocation cached encoder for a closed [`ProbeAction`] with canonical parameters.
    #[must_use]
    pub fn encode_probe_action(action: ProbeAction) -> ActionVector32 {
        static PROBE_ACTION_LUT: OnceLock<[ActionVector32; 12]> = OnceLock::new();
        let lut = PROBE_ACTION_LUT.get_or_init(|| {
            std::array::from_fn(|idx| {
                Self::encode_action(&ActionDescriptor::from_probe_action(ALL_PROBE_ACTIONS[idx]))
            })
        });
        lut[probe_action_index(action)].clone()
    }
}

fn build_raw_state_vector(obs: &StateObservation) -> [f32; 160] {
    let mut v = [0.0_f32; 160];

    // --- Block A (0..32) ---
    let port_idx = (obs.port_class as usize).min(7);
    v[port_idx] = 1.0;
    v[8] = (obs.tls_cert_age_days.max(0.0)).ln_1p();
    v[9] = (obs.tls_san_count as f32).ln_1p();
    v[10] = bool_f32(obs.tls_self_signed);
    v[11] = bool_f32(obs.tls_wildcard);
    v[12] = sanitize_f32(obs.tls_issuer_entropy).clamp(0.0, 1.0);
    v[13] = bool_f32(obs.tls_cert_changed);

    v[14] = bool_f32(obs.is_non_cdn);
    v[15] = sanitize_f32(obs.asn_class_norm).clamp(0.0, 1.0);
    v[16] = f32::from(obs.cname_depth);
    v[17] = bool_f32(obs.has_ipv6);
    v[18] = f32::from(obs.subdomain_depth);
    v[19] = sanitize_f32(obs.new_host_decay).clamp(0.0, 1.0);

    // HTTP status 7-way one-hot (20..27)
    if let Some(s_idx) = status_class_index(obs.http_status) {
        v[20 + s_idx] = 1.0;
    }
    v[27] = (obs.http_body_len as f32).ln_1p();
    v[28] = (obs.http_latency_ms.max(0.0)).ln_1p();
    v[29] = f32::from(obs.http_redirects);
    v[30] = sanitize_f32(obs.sec_header_density).clamp(0.0, 1.0);
    v[31] = sanitize_f32(obs.cookie_flag_density).clamp(0.0, 1.0);

    // --- Block B (32..64) ---
    for (i, &flag) in obs.surface_flags.iter().enumerate() {
        v[32 + i] = bool_f32(flag);
    }
    v[44] = sanitize_f32(obs.max_epss).clamp(0.0, 1.0);
    v[45] = bool_f32(obs.has_kev);
    v[46] = (obs.cve_count as f32).ln_1p();
    for (i, &d) in obs.cwe_family_densities.iter().enumerate() {
        v[47 + i] = sanitize_f32(d).clamp(0.0, 5.0);
    }
    v[55] = sanitize_f32(obs.stack_cluster_norm).clamp(0.0, 1.0);

    v[56] = (obs.expected_payout_usd.max(0.0)).ln_1p();
    v[57] = sanitize_f32(obs.program_crowding).clamp(-5.0, 5.0);
    v[58] = sanitize_f32(obs.waf_ewma).clamp(0.0, 1.0);
    v[59] = sanitize_f32(obs.hit_rate).clamp(0.0, 1.0);
    v[60] = sanitize_f32(obs.fp_rate).clamp(0.0, 1.0);
    v[61] = (obs.hours_since_scan.max(0.0)).ln_1p();
    v[62] = sanitize_f32(obs.delta_score).clamp(0.0, 10.0);
    v[63] = bool_f32(obs.is_private);

    // --- Block C (64..96) ---
    v[64] = bool_f32(obs.status_flipped);
    v[65] = sanitize_f32(obs.abs_delta_ln_len).abs();
    v[66] = sanitize_f32(obs.header_jaccard_dist).clamp(0.0, 1.0);
    v[67] = bool_f32(obs.tls_fp_changed);
    v[68] = bool_f32(obs.js_hash_changed);
    v[69] = (obs.delta_routes as f32).signum() * (obs.delta_routes.unsigned_abs() as f32).ln_1p();
    v[70] = (obs.delta_params as f32).signum() * (obs.delta_params.unsigned_abs() as f32).ln_1p();
    v[71] = sanitize_f32(obs.title_simhash_dist).clamp(0.0, 1.0);
    v[72] = sanitize_f32(obs.body_simhash_dist).clamp(0.0, 1.0);
    v[73] = sanitize_f32(obs.stack_jaccard_dist).clamp(0.0, 1.0);
    v[74] = (obs.dt_hours.max(0.0)).ln_1p();
    signed_feature_hash_into(&obs.diff_event_tags, &mut v[75..96]);

    // --- Block D (96..160) ---
    signed_feature_hash_into(&obs.url_tokens, &mut v[96..120]);
    signed_feature_hash_into(&obs.header_tokens, &mut v[120..136]);
    signed_feature_hash_into(&obs.content_tokens, &mut v[136..160]);

    v
}

fn finalize_160(mut raw: [f32; 160]) -> FeatureVector160 {
    for x in &mut raw {
        *x = sanitize_f32(*x).clamp(-5.0, 5.0);
    }
    FeatureVector160(raw)
}

fn status_class_index(status: u16) -> Option<usize> {
    match status {
        0 => None,
        100..=199 => Some(0),
        200..=299 => Some(1),
        300..=399 => Some(2),
        401 | 403 => Some(3),
        404 => Some(4),
        429 => Some(5),
        400..=599 => Some(6),
        _ => Some(6),
    }
}

#[inline]
const fn bool_f32(b: bool) -> f32 {
    if b {
        1.0
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn sanitize_f32(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

/// Splits an arbitrary URL, header, or text snippet into lowercase ASCII identifier tokens.
#[must_use]
pub fn tokenize_ascii(input: &str) -> Vec<String> {
    input
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
        .filter(|tok| tok.len() >= 2 && tok.len() <= 48)
        .take(256)
        .map(|t| t.to_ascii_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn encoder_produces_deterministic_bounded_160d_and_32d_vectors() {
        let mut enc = FeatureEncoder::new();
        let obs = StateObservation {
            port_class: 1,
            http_status: 200,
            http_body_len: 4096,
            http_latency_ms: 42.0,
            surface_flags: [
                true, true, false, true, false, false, false, true, false, true, false, true,
            ],
            max_epss: 0.72,
            has_kev: true,
            cve_count: 3,
            expected_payout_usd: 2500.0,
            diff_event_tags: vec!["new_route_added".into(), "js_bundle_changed".into()],
            url_tokens: vec!["api".into(), "v2".into(), "admin".into(), "export".into()],
            header_tokens: vec!["nginx".into(), "acao_star".into()],
            content_tokens: vec!["graphql".into(), "mutation".into()],
            ..StateObservation::default()
        };

        let f1 = enc.encode_state(&obs);
        let f2 = enc.encode_state(&obs);
        assert_eq!(f1, f2);
        assert!(f1
            .0
            .iter()
            .all(|v| v.is_finite() && *v >= -5.0 && *v <= 5.0));

        // Update Welford with multiple observations and verify clipping.
        let mut extreme = obs.clone();
        extreme.http_body_len = u64::MAX / 2;
        extreme.http_latency_ms = f32::INFINITY;
        extreme.max_epss = f32::NAN;
        let _ = enc.encode_state_mut(&obs);
        let f_ext = enc.encode_state_mut(&extreme);
        assert!(f_ext
            .0
            .iter()
            .all(|v| v.is_finite() && *v >= -5.0 && *v <= 5.0));

        for action in ALL_PROBE_ACTIONS {
            let av = FeatureEncoder::encode_probe_action(action);
            assert!(av.0.iter().all(|v| v.is_finite()));
            assert_eq!(av.0[probe_action_index(action)], 1.0);
        }
    }

    #[test]
    fn signed_feature_hash_is_unit_norm_and_deterministic() {
        let toks = vec!["admin".into(), "orders".into(), "id".into()];
        let h1 = signed_feature_hash(&toks, 24);
        let h2 = signed_feature_hash(&toks, 24);
        assert_eq!(h1, h2);
        let norm: f32 = h1.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        assert!(signed_feature_hash(&toks, 0).is_empty());
        assert_eq!(signed_feature_hash(&["  ".into()], 8), vec![0.0; 8]);
    }

    #[test]
    fn welford_short_slice_does_not_corrupt_untouched_dimensions_and_observables_encode() {
        let mut w = WelfordNormalizer::new(4);
        let _ = w.update_and_normalize(&[1.0, 2.0, 3.0, 4.0]);
        let _ = w.update_and_normalize(&[3.0, 4.0, 5.0, 6.0]);
        let before = w.normalize(&[1.0, 2.0, 3.0, 4.0]);
        // Update only dim 0 with 10 short slices -> dim 2/3 variance must stay untouched!
        for k in 0..10 {
            let _ = w.update_and_normalize(&[k as f32]);
        }
        let after = w.normalize(&[1.0, 2.0, 3.0, 4.0]);
        assert!((before[2] - after[2]).abs() < 1e-6);
        assert!((before[3] - after[3]).abs() < 1e-6);

        let asset = AssetObservables {
            asset_id: "api.example.com/v2/users".into(),
            has_api_or_graphql: true,
            technologies: vec!["graphql".into(), "nextjs".into()],
            ..AssetObservables::default()
        };
        let prog = ProgramMetrics {
            program_id: "h1:test".into(),
            offers_bounty: true,
            resolved_count: 10,
            na_informative_count: 2,
            in_scope_asset_count: 5,
            ..ProgramMetrics::default()
        };
        let obs = StateObservation::from_observables(&asset, Some(&prog));
        let enc = FeatureEncoder::new();
        let fv = enc.encode_state(&obs);
        assert!(fv
            .0
            .iter()
            .all(|v| v.is_finite() && (-5.0..=5.0).contains(v)));

        // Overflow safety: `resolved_count == u32::MAX` + `na_informative_count > 0` must never
        // panic in debug or wrap in release!
        let max_prog = ProgramMetrics {
            program_id: "h1:huge".into(),
            offers_bounty: true,
            resolved_count: u32::MAX,
            na_informative_count: 1,
            in_scope_asset_count: 10,
            ..ProgramMetrics::default()
        };
        let obs_max = StateObservation::from_observables(&asset, Some(&max_prog));
        assert!(obs_max.hit_rate.is_finite() && (0.0..=1.0).contains(&obs_max.hit_rate));
        assert!(obs_max.fp_rate.is_finite() && (0.0..=1.0).contains(&obs_max.fp_rate));
    }

    proptest! {
        #[test]
        fn welford_normalizer_never_emits_nan_or_out_of_range(
            vals in prop::collection::vec(-1e12_f32..1e12_f32, 4..32)
        ) {
            let mut w = WelfordNormalizer::new(4);
            for chunk in vals.chunks_exact(4) {
                let out = w.update_and_normalize(chunk);
                for v in out {
                    prop_assert!(v.is_finite());
                    prop_assert!((-5.0..=5.0).contains(&v));
                }
            }
        }
    }

    #[test]
    fn welford_deserialization_rejects_mismatched_dims_oversized_and_non_finite() {
        // #273 #32: dim > mean.len() must be rejected on deserialize (never OOB panic).
        let oob = r#"{"dim":8,"count":2,"mean":[0.0,0.0],"m2":[0.0,0.0]}"#;
        assert!(serde_json::from_str::<WelfordNormalizer>(oob).is_err());

        // dim > MAX_WELFORD_DIM rejected.
        let huge = format!(
            "{{\"dim\":{},\"count\":0,\"mean\":[],\"m2\":[]}}",
            MAX_WELFORD_DIM + 1
        );
        assert!(serde_json::from_str::<WelfordNormalizer>(&huge).is_err());

        // Negative m2 rejected.
        let neg_m2 = r#"{"dim":2,"count":2,"mean":[0.0,0.0],"m2":[0.0,-1.0]}"#;
        assert!(serde_json::from_str::<WelfordNormalizer>(neg_m2).is_err());

        // Mismatched dim_counts rejected.
        let bad_dc = r#"{"dim":2,"count":2,"dim_counts":[1],"mean":[0.0,0.0],"m2":[0.0,0.0]}"#;
        assert!(serde_json::from_str::<WelfordNormalizer>(bad_dc).is_err());

        // #320 #41: Extreme mean=1e308 must be rejected on deserialization so m2 can never overflow to +Inf!
        let huge_mean = r#"{"dim":2,"count":2,"mean":[1e308,0.0],"m2":[0.0,0.0]}"#;
        assert!(serde_json::from_str::<WelfordNormalizer>(huge_mean).is_err());
        let huge_m2 = r#"{"dim":2,"count":2,"mean":[0.0,0.0],"m2":[1e308,0.0]}"#;
        assert!(serde_json::from_str::<WelfordNormalizer>(huge_m2).is_err());

        // Valid legacy snapshot without dim_counts deserializes cleanly and backfills dim_counts.
        let ok_legacy = r#"{"dim":2,"count":3,"mean":[1.0,2.0],"m2":[0.5,0.5]}"#;
        let norm: WelfordNormalizer = serde_json::from_str(ok_legacy).expect("valid legacy");
        assert_eq!(norm.count(), 3);
        let z = norm.normalize(&[1.0, 2.0]);
        assert_eq!(z, vec![0.0, 0.0]);
    }
}
