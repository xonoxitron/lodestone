//! **Passive Security-Posture Lattice & Behavioral Distribution Drift Engine**
//! (`lodestone-runner::posture_drift`).
//!
//! Strictly passive/offline time-series security-posture regression analysis over captured
//! HTTP/TLS/API metadata — zero active probing, zero host/IaC compliance overlap, zero raw
//! cookie value storage, `#![forbid(unsafe_code)]`, and `< 15 us/snapshot` CPU-only execution.
//!
//! ### Mathematical Foundations
//! 1. **6-Axis Monotone Security-Posture Partial-Order Lattice `(L, <=)`**:
//!    Each axis is a finite product partial order (reflexive, antisymmetric, transitive) equipped
//!    with a strictly order-preserving scalar score `strength_score() in [0.0, 1.0]`:
//!    - **Axis 1 — CSP Directive Lattice** ([`CspPosture`]): `'unsafe-inline'`, `'unsafe-eval'`,
//!      wildcard `*`/`http:`/`https:`, `data:`, `'strict-dynamic'`/nonce/hash, `frame-ancestors`,
//!      and `object-src 'none'`.
//!    - **Axis 2 — CORS Policy Lattice** ([`CorsPosture`]): origin tier, explicit origin-set
//!      reverse inclusion (`prev <= curr` iff `curr.allowed_origins ⊆ prev.allowed_origins`),
//!      credential exposure (`ACAC: true` + wildcard/reflection/null), and `Vary: Origin`.
//!    - **Axis 3 — Cookie Attribute Lattice** ([`CookiePosture`]): **strictly cookie names and
//!      security flags ONLY — NEVER raw cookie values** (scrubbed via [`SecretRedactor`]):
//!      `HttpOnly`, `Secure`, `SameSite` (`Strict > Lax > None/Missing`), and host-only vs
//!      wildcard `Domain=.example.com`.
//!    - **Axis 4 — Transport & Framing Lattice** ([`TransportFramingPosture`]): HSTS strength &
//!      capped `max-age`, `X-Frame-Options`, `COOP`, `COEP`, `CORP`, `X-Content-Type-Options`,
//!      and TLS version/cipher tier.
//!    - **Axis 5 — API/Debug Exposure Lattice** ([`ApiExposurePosture`]): OpenAPI auth-scheme
//!      count, debug/internal headers, passive stack-trace markers, verbose server tech headers,
//!      and MIME safety tier (`application/json` vs `text/html` / `image/svg+xml`).
//!    - **Axis 6 — Cache-Boundary Lattice** ([`CacheBoundaryPosture`]): `Cache-Control`
//!      isolation (`private, no-store` -> `public`) and `Vary` protection on dynamic/auth endpoints.
//! 2. **Behavioral Distribution Divergence**:
//!    - Symmetric bounded **Jensen-Shannon Divergence** `JSD(P || Q) in [0, ln 2]` over status
//!      code and MIME histograms.
//!    - Closed-form 16-bin 1D **Wasserstein-1 Earth Mover's Distance** `W_1(F_P, F_Q) in [0, 1]`
//!      over log2-spaced response-size CDFs.
//!    - Exact medoid [`tag_skeleton_simhash64`] Hamming shift (`0..=64`).
//! 3. **Slow-Drift Sequential Change-Point Detection**:
//!    - Online **Page-Hinkley** detector ([`PageHinkleyDetector`]) over posture weakness
//!      `x_t = 1 - composite_posture_score_t`, catching gradual multi-deploy "boiling-frog"
//!      posture erosion that never crosses single-step thresholds.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use lodestone_core::{
    blake3_hex, hamming_distance, tag_skeleton_simhash64, DeltaEvent, DeltaEventKind,
    FindingSeverity, ProbeAction, SecretRedactor,
};
use serde::{Deserialize, Serialize};
use url::Url;

/// Number of log2-spaced response-size histogram bins for closed-form 1D Wasserstein-1 EMD.
pub const RESPONSE_SIZE_BIN_COUNT: usize = 16;

/// Natural logarithm of 2 (`ln 2`), exact upper bound of Jensen-Shannon Divergence.
pub const JSD_UPPER_BOUND_LN2: f64 = std::f64::consts::LN_2;

/// Maximum number of distinct cookies tracked per origin snapshot (prevents unbounded memory).
pub const MAX_TRACKED_COOKIES: usize = 64;

/// Maximum number of distinct status or MIME histogram keys tracked per distribution.
pub const MAX_TRACKED_HISTOGRAM_BUCKETS: usize = 64;

/// Maximum number of historical snapshots retained per `(program_id, origin_key)`.
pub const MAX_POSTURE_HISTORY_PER_ORIGIN: usize = 64;

/// Maximum number of distinct `(program_id, origin_key)` pairs tracked inside [`PostureDriftEngine`].
pub const MAX_TRACKED_ORIGINS: usize = 4096;

/// Maximum HSTS `max-age` seconds distinguished by the lattice (`2 years` = HSTS preload standard).
pub const MAX_LATTICE_HSTS_SECS: u64 = 63_072_000;

/// Maximum OpenAPI auth-scheme count distinguished by the lattice.
pub const MAX_LATTICE_AUTH_SCHEMES: u16 = 32;

/// Maximum explicit CORS origins retained per snapshot.
const MAX_TRACKED_CORS_ORIGINS: usize = 32;

/// Maximum byte length of a sanitized cookie name or origin token stored in posture metadata.
const MAX_SANITIZED_TOKEN_CHARS: usize = 128;

/// Log2-spaced byte upper bounds defining the 16 response-size CDF bins.
const SIZE_BIN_UPPER_BOUNDS: [u64; RESPONSE_SIZE_BIN_COUNT - 1] = [
    128, 256, 512, 1_024, 2_048, 4_096, 8_192, 16_384, 32_768, 65_536, 131_072, 262_144, 524_288,
    1_048_576, 4_194_304,
];

/// Partial-order relation between a `current` posture state and a `previous` baseline state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LatticeOrder {
    /// `curr > prev`: strictly stronger (or tighter) on at least one dimension and weaker on none.
    Stronger,
    /// `curr == prev`: equivalent security posture across every lattice coordinate.
    Equal,
    /// `curr < prev`: strictly weaker (relaxed) on at least one dimension and stronger on none.
    Weaker,
    /// `curr` strengthened at least one coordinate while relaxing at least one other coordinate.
    Incomparable,
}

impl LatticeOrder {
    /// Combines two component-wise lattice orders under the mathematical product partial order.
    #[must_use]
    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Equal, x) | (x, Self::Equal) => x,
            (Self::Stronger, Self::Stronger) => Self::Stronger,
            (Self::Weaker, Self::Weaker) => Self::Weaker,
            _ => Self::Incomparable,
        }
    }

    /// Returns `true` iff `self` represents a non-regression (`curr >= prev`).
    #[must_use]
    pub const fn is_at_least_as_strong(self) -> bool {
        matches!(self, Self::Stronger | Self::Equal)
    }

    /// Compares two totally ordered coordinates (`curr` relative to `prev`).
    #[must_use]
    pub fn from_ord<T: Ord>(curr: &T, prev: &T) -> Self {
        match curr.cmp(prev) {
            std::cmp::Ordering::Greater => Self::Stronger,
            std::cmp::Ordering::Equal => Self::Equal,
            std::cmp::Ordering::Less => Self::Weaker,
        }
    }
}

/// Identifies which of the 6 security-posture lattice axes emitted a regression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostureAxis {
    /// Axis 1: Content-Security-Policy directive lattice.
    Csp,
    /// Axis 2: Cross-Origin Resource Sharing policy lattice.
    Cors,
    /// Axis 3: Cookie security-flag attribute lattice (names/flags only, never values).
    Cookies,
    /// Axis 4: Transport (HSTS/TLS) and framing/isolation (XFO/COOP/COEP/CORP/nosniff) lattice.
    TransportFraming,
    /// Axis 5: API auth-scheme, debug-header, stack-trace, and MIME exposure lattice.
    ApiExposure,
    /// Axis 6: HTTP cache isolation (`Cache-Control` / `Vary`) lattice.
    CacheBoundary,
}

impl PostureAxis {
    /// Canonical lowercase axis identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Csp => "csp",
            Self::Cors => "cors",
            Self::Cookies => "cookies",
            Self::TransportFraming => "transport_framing",
            Self::ApiExposure => "api_exposure",
            Self::CacheBoundary => "cache_boundary",
        }
    }
}

// ============================================================================
// AXIS 1: CSP DIRECTIVE LATTICE
// ============================================================================

/// Axis 1: Content-Security-Policy directive partial-order lattice.
///
/// Normalized invariant: whenever `enforcing_present == false`, all derived CSP protection
/// booleans are normalized to `false` so absent CSP is the unique bottom element `⊥`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CspPosture {
    /// `true` when a non-empty enforcing `Content-Security-Policy` header is present.
    pub enforcing_present: bool,
    /// `true` when enforcing CSP omits `'unsafe-inline'` in effective `script-src`/`default-src`.
    pub no_unsafe_inline_script: bool,
    /// `true` when enforcing CSP omits `'unsafe-eval'` in effective `script-src`/`default-src`.
    pub no_unsafe_eval_script: bool,
    /// `true` when enforcing CSP omits wildcard (`*`, `http:`, `https:`) script sources.
    pub no_wildcard_script: bool,
    /// `true` when enforcing CSP omits `data:` script sources.
    pub no_data_uri_script: bool,
    /// `true` when enforcing CSP uses `'strict-dynamic'`, `'nonce-...'`, or `'sha256/384/512-...'`.
    pub has_strict_dynamic_or_nonce: bool,
    /// `true` when enforcing CSP declares restrictive `frame-ancestors` (not `*`).
    pub has_frame_ancestors_guard: bool,
    /// `true` when enforcing CSP declares `object-src 'none'` (or inherits `default-src 'none'`).
    pub has_object_src_none: bool,
}

impl CspPosture {
    /// Enforces the bottom-element normalization invariant (`!enforcing_present => all false`).
    #[must_use]
    pub const fn normalized(self) -> Self {
        if !self.enforcing_present {
            Self {
                enforcing_present: false,
                no_unsafe_inline_script: false,
                no_unsafe_eval_script: false,
                no_wildcard_script: false,
                no_data_uri_script: false,
                has_strict_dynamic_or_nonce: false,
                has_frame_ancestors_guard: false,
                has_object_src_none: false,
            }
        } else {
            self
        }
    }

    /// Parses one or more enforcing `Content-Security-Policy` header values into [`CspPosture`].
    ///
    /// Splits comma-coalesced headers per W3C CSP3 §3.1 / RFC 9110 §5.3 and merges multiple
    /// enforcing policies via intersection (browsers enforce every policy simultaneously).
    #[must_use]
    pub fn from_headers(csp_headers: &[&str]) -> Self {
        let non_empty: Vec<&str> = csp_headers
            .iter()
            .flat_map(|hdr| hdr.split(','))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if non_empty.is_empty() {
            return Self::default();
        }

        let mut merged = Self {
            enforcing_present: true,
            no_unsafe_inline_script: false,
            no_unsafe_eval_script: false,
            no_wildcard_script: false,
            no_data_uri_script: false,
            has_strict_dynamic_or_nonce: false,
            has_frame_ancestors_guard: false,
            has_object_src_none: false,
        };

        for raw_policy in non_empty {
            let p = parse_single_csp(raw_policy);
            // Multiple enforcing CSP headers intersect (any single policy blocking an unsafe
            // capability blocks it overall).
            merged.no_unsafe_inline_script |= p.no_unsafe_inline_script;
            merged.no_unsafe_eval_script |= p.no_unsafe_eval_script;
            merged.no_wildcard_script |= p.no_wildcard_script;
            merged.no_data_uri_script |= p.no_data_uri_script;
            merged.has_strict_dynamic_or_nonce |= p.has_strict_dynamic_or_nonce;
            merged.has_frame_ancestors_guard |= p.has_frame_ancestors_guard;
            merged.has_object_src_none |= p.has_object_src_none;
        }
        merged.normalized()
    }

    /// Compares `self` (current) against `prev` (baseline) in the CSP directive product lattice.
    #[must_use]
    pub fn lattice_cmp(&self, prev: &Self) -> LatticeOrder {
        let c = self.clone().normalized();
        let p = prev.clone().normalized();
        LatticeOrder::from_ord(&c.enforcing_present, &p.enforcing_present)
            .combine(LatticeOrder::from_ord(
                &c.no_unsafe_inline_script,
                &p.no_unsafe_inline_script,
            ))
            .combine(LatticeOrder::from_ord(
                &c.no_unsafe_eval_script,
                &p.no_unsafe_eval_script,
            ))
            .combine(LatticeOrder::from_ord(
                &c.no_wildcard_script,
                &p.no_wildcard_script,
            ))
            .combine(LatticeOrder::from_ord(
                &c.no_data_uri_script,
                &p.no_data_uri_script,
            ))
            .combine(LatticeOrder::from_ord(
                &c.has_strict_dynamic_or_nonce,
                &p.has_strict_dynamic_or_nonce,
            ))
            .combine(LatticeOrder::from_ord(
                &c.has_frame_ancestors_guard,
                &p.has_frame_ancestors_guard,
            ))
            .combine(LatticeOrder::from_ord(
                &c.has_object_src_none,
                &p.has_object_src_none,
            ))
    }

    /// Strictly order-preserving scalar posture score in `[0.0, 1.0]`.
    #[must_use]
    pub fn strength_score(&self) -> f64 {
        let c = self.clone().normalized();
        let mut s = 0.0_f64;
        if c.enforcing_present {
            s += 0.16;
        }
        if c.no_unsafe_inline_script {
            s += 0.18;
        }
        if c.no_unsafe_eval_script {
            s += 0.14;
        }
        if c.no_wildcard_script {
            s += 0.14;
        }
        if c.no_data_uri_script {
            s += 0.10;
        }
        if c.has_strict_dynamic_or_nonce {
            s += 0.10;
        }
        if c.has_frame_ancestors_guard {
            s += 0.10;
        }
        if c.has_object_src_none {
            s += 0.08;
        }
        s.clamp(0.0, 1.0)
    }

    /// Emits exact regression records for every CSP coordinate relaxed from `prev` to `self`.
    #[must_use]
    pub fn regressions_from(&self, prev: &Self) -> Vec<PostureRegression> {
        let c = self.clone().normalized();
        let p = prev.clone().normalized();
        let mut out = Vec::new();
        if p.enforcing_present && !c.enforcing_present {
            out.push(PostureRegression {
                axis: PostureAxis::Csp,
                code: "CSP_HEADER_REMOVED".to_owned(),
                severity: FindingSeverity::High,
                summary: "Enforcing Content-Security-Policy header was removed".to_owned(),
                previous_state: "enforcing CSP present".to_owned(),
                current_state: "enforcing CSP absent".to_owned(),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
            return out;
        }
        if p.no_unsafe_inline_script && !c.no_unsafe_inline_script {
            out.push(PostureRegression {
                axis: PostureAxis::Csp,
                code: "CSP_UNSAFE_INLINE_ADDED".to_owned(),
                severity: FindingSeverity::High,
                summary: "CSP script-src/default-src relaxed to permit 'unsafe-inline'".to_owned(),
                previous_state: "no 'unsafe-inline'".to_owned(),
                current_state: "'unsafe-inline' permitted".to_owned(),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if p.no_unsafe_eval_script && !c.no_unsafe_eval_script {
            out.push(PostureRegression {
                axis: PostureAxis::Csp,
                code: "CSP_UNSAFE_EVAL_ADDED".to_owned(),
                severity: FindingSeverity::Medium,
                summary: "CSP script-src/default-src relaxed to permit 'unsafe-eval'".to_owned(),
                previous_state: "no 'unsafe-eval'".to_owned(),
                current_state: "'unsafe-eval' permitted".to_owned(),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if p.no_wildcard_script && !c.no_wildcard_script {
            out.push(PostureRegression {
                axis: PostureAxis::Csp,
                code: "CSP_WILDCARD_SCRIPT_ADDED".to_owned(),
                severity: FindingSeverity::High,
                summary: "CSP script-src/default-src widened with wildcard script source"
                    .to_owned(),
                previous_state: "bounded script-src".to_owned(),
                current_state: "wildcard script-src".to_owned(),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if p.no_data_uri_script && !c.no_data_uri_script {
            out.push(PostureRegression {
                axis: PostureAxis::Csp,
                code: "CSP_DATA_URI_SCRIPT_ADDED".to_owned(),
                severity: FindingSeverity::High,
                summary: "CSP script-src/default-src relaxed to permit data: URIs".to_owned(),
                previous_state: "data: script blocked".to_owned(),
                current_state: "data: script permitted".to_owned(),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if p.has_strict_dynamic_or_nonce && !c.has_strict_dynamic_or_nonce {
            out.push(PostureRegression {
                axis: PostureAxis::Csp,
                code: "CSP_STRICT_DYNAMIC_OR_NONCE_DROPPED".to_owned(),
                severity: FindingSeverity::Medium,
                summary: "CSP dropped 'strict-dynamic' / nonce / script-hash enforcement"
                    .to_owned(),
                previous_state: "strict-dynamic/nonce/hash active".to_owned(),
                current_state: "strict-dynamic/nonce/hash absent".to_owned(),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if p.has_frame_ancestors_guard && !c.has_frame_ancestors_guard {
            out.push(PostureRegression {
                axis: PostureAxis::Csp,
                code: "CSP_FRAME_ANCESTORS_WEAKENED".to_owned(),
                severity: FindingSeverity::Medium,
                summary: "CSP frame-ancestors clickjacking guard was removed or wildcarded"
                    .to_owned(),
                previous_state: "restricted frame-ancestors".to_owned(),
                current_state: "unrestricted frame-ancestors".to_owned(),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if p.has_object_src_none && !c.has_object_src_none {
            out.push(PostureRegression {
                axis: PostureAxis::Csp,
                code: "CSP_OBJECT_SRC_NONE_DROPPED".to_owned(),
                severity: FindingSeverity::Low,
                summary: "CSP dropped object-src 'none' plugin restriction".to_owned(),
                previous_state: "object-src 'none'".to_owned(),
                current_state: "object-src unrestricted".to_owned(),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        out
    }
}

fn is_csp_wildcard_source(token: &str) -> bool {
    if matches!(token, "*" | "http:" | "https:" | "ws:" | "wss:")
        || token.starts_with("*:")
        || token.starts_with("*/")
    {
        return true;
    }
    let rest = token
        .strip_prefix("http://")
        .or_else(|| token.strip_prefix("https://"))
        .or_else(|| token.strip_prefix("ws://"))
        .or_else(|| token.strip_prefix("wss://"))
        .or_else(|| token.strip_prefix("*://"))
        .or_else(|| token.strip_prefix("//"));
    rest.is_some_and(|after_scheme| {
        let host = after_scheme.split(['/', ':']).next().unwrap_or("");
        host == "*"
    })
}

fn eval_csp_script_tokens(tokens: &[String]) -> (bool, bool, bool, bool) {
    let blocks_all_scripts =
        tokens.is_empty() || (tokens.len() == 1 && tokens.first().is_some_and(|t| t == "'none'"));
    let has_valid_nonce_or_hash = tokens.iter().any(|t| is_valid_csp_nonce_or_hash(t));
    let has_unsafe_inline =
        tokens.iter().any(|t| t == "'unsafe-inline'") && !has_valid_nonce_or_hash;
    let has_wildcard = tokens.iter().any(|t| is_csp_wildcard_source(t));
    let has_data = tokens.iter().any(|t| t == "data:");
    (
        !has_unsafe_inline,
        !has_wildcard,
        !has_data,
        blocks_all_scripts || has_valid_nonce_or_hash,
    )
}

fn parse_single_csp(raw: &str) -> CspPosture {
    let mut directives: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for segment in raw.split(';') {
        let mut parts = segment.split_whitespace();
        let Some(name_raw) = parts.next() else {
            continue;
        };
        let name = name_raw.to_ascii_lowercase();
        let tokens: Vec<String> = parts.map(|t| t.to_ascii_lowercase()).collect();
        // Per W3C CSP3 §2.2.1, duplicate directives are ignored (first wins).
        directives.entry(name).or_insert(tokens);
    }

    let eff_script: Option<&[String]> = directives
        .get("script-src")
        .or_else(|| directives.get("default-src"))
        .map(Vec::as_slice);
    // Per W3C CSP3 §6.1.1, `script-src-elem` and `script-src-attr` override `script-src`
    // for `<script>` elements and inline event handler attributes respectively.
    let eff_script_elem: Option<&[String]> = directives
        .get("script-src-elem")
        .map(Vec::as_slice)
        .or(eff_script);
    let eff_script_attr: Option<&[String]> = directives
        .get("script-src-attr")
        .map(Vec::as_slice)
        .or(eff_script);

    let no_unsafe_eval_script =
        eff_script.is_some_and(|tokens| !tokens.iter().any(|t| t == "'unsafe-eval'"));

    let (
        no_unsafe_inline_script,
        no_wildcard_script,
        no_data_uri_script,
        has_strict_dynamic_or_nonce,
    ) = match (eff_script_elem, eff_script_attr) {
        (Some(elem_toks), Some(attr_toks)) => {
            let (e_inline, e_wild, e_data, e_strict) = eval_csp_script_tokens(elem_toks);
            let (a_inline, a_wild, a_data, a_strict) = eval_csp_script_tokens(attr_toks);
            (
                e_inline && a_inline,
                e_wild && a_wild,
                e_data && a_data,
                e_strict && a_strict,
            )
        }
        _ => (false, false, false, false),
    };

    let has_frame_ancestors_guard = directives
        .get("frame-ancestors")
        .is_some_and(|toks| !toks.is_empty() && !toks.iter().any(|t| is_csp_wildcard_source(t)));

    let eff_object = directives
        .get("object-src")
        .or_else(|| directives.get("default-src"));
    let has_object_src_none = eff_object
        .is_some_and(|toks| toks.len() == 1 && toks.first().is_some_and(|t| t == "'none'"));

    CspPosture {
        enforcing_present: true,
        no_unsafe_inline_script,
        no_unsafe_eval_script,
        no_wildcard_script,
        no_data_uri_script,
        has_strict_dynamic_or_nonce,
        has_frame_ancestors_guard,
        has_object_src_none,
    }
}

/// Validates W3C CSP3 §2.2.2 `'strict-dynamic'`, `'nonce-<base64>'`, and `'sha(256|384|512)-<base64>'`
/// source expressions strictly (requiring a closing single quote and a non-empty base64 payload
/// containing at least one non-padding character).
fn is_valid_csp_nonce_or_hash(token: &str) -> bool {
    if token == "'strict-dynamic'" {
        return true;
    }
    let Some(inner) = token.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) else {
        return false;
    };
    let payload = inner
        .strip_prefix("nonce-")
        .or_else(|| inner.strip_prefix("sha256-"))
        .or_else(|| inner.strip_prefix("sha384-"))
        .or_else(|| inner.strip_prefix("sha512-"));
    let Some(b64) = payload else {
        return false;
    };
    !b64.is_empty()
        && b64
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'-' | b'_' | b'='))
        && b64.bytes().any(|b| b != b'=')
}

// ============================================================================
// AXIS 2: CORS POLICY LATTICE
// ============================================================================

/// Ordered CORS origin exposure tier (`NoneOrSameOrigin` strongest > `ArbitraryReflection` weakest).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CorsOriginTier {
    /// Dynamic arbitrary origin reflection or `null` reflection detected.
    ArbitraryReflection = 0,
    /// Public wildcard `Access-Control-Allow-Origin: *`.
    WildcardStar = 1,
    /// Explicit pinned origin(s) in `Access-Control-Allow-Origin`.
    PinnedOrigin = 2,
    /// No `Access-Control-Allow-Origin` header (strict browser same-origin policy).
    #[default]
    NoneOrSameOrigin = 3,
}

/// Axis 2: Cross-Origin Resource Sharing policy partial-order lattice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorsPosture {
    /// Exposure tier of `Access-Control-Allow-Origin`.
    pub origin_tier: CorsOriginTier,
    /// `true` when credentials are NOT exposed alongside wildcard, arbitrary reflection, or `null`.
    pub no_credentials_exposure: bool,
    /// `true` when `Vary: Origin` is present (or unnecessary because ACAO is absent / static `*` without credentials).
    pub vary_origin_guard: bool,
    /// Canonicalized pinned origins (populated strictly when `origin_tier == PinnedOrigin`).
    pub allowed_origins: BTreeSet<String>,
}

impl Default for CorsPosture {
    fn default() -> Self {
        Self {
            origin_tier: CorsOriginTier::NoneOrSameOrigin,
            no_credentials_exposure: true,
            vary_origin_guard: true,
            allowed_origins: BTreeSet::new(),
        }
    }
}

impl CorsPosture {
    /// Enforces canonical normalization (`allowed_origins` empty unless `PinnedOrigin`).
    #[must_use]
    pub fn normalized(mut self) -> Self {
        if self.origin_tier != CorsOriginTier::PinnedOrigin {
            self.allowed_origins.clear();
        } else if self.allowed_origins.len() > MAX_TRACKED_CORS_ORIGINS {
            self.allowed_origins = self
                .allowed_origins
                .into_iter()
                .take(MAX_TRACKED_CORS_ORIGINS)
                .collect();
        }
        self
    }

    /// Parses passive CORS headers into a canonical [`CorsPosture`].
    #[must_use]
    pub fn from_headers(
        acao_values: &[&str],
        acac_true: bool,
        vary_has_origin: bool,
        origin_reflected: bool,
    ) -> Self {
        let cleaned: Vec<String> = acao_values
            .iter()
            .copied()
            .flat_map(|v| v.split(','))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(sanitize_short_token)
            .filter(|s| !s.is_empty())
            .collect();

        if cleaned.is_empty() {
            return Self::default();
        }

        let has_star = cleaned.iter().any(|v| v == "*");
        let has_null = cleaned.iter().any(|v| v.eq_ignore_ascii_case("null"));

        let origin_tier = if origin_reflected || has_null {
            CorsOriginTier::ArbitraryReflection
        } else if has_star {
            CorsOriginTier::WildcardStar
        } else {
            CorsOriginTier::PinnedOrigin
        };

        let no_credentials_exposure = !(acac_true
            && matches!(
                origin_tier,
                CorsOriginTier::WildcardStar | CorsOriginTier::ArbitraryReflection
            ));

        let vary_origin_guard = match origin_tier {
            CorsOriginTier::NoneOrSameOrigin => true,
            CorsOriginTier::WildcardStar => !acac_true || vary_has_origin,
            CorsOriginTier::PinnedOrigin | CorsOriginTier::ArbitraryReflection => vary_has_origin,
        };

        let mut allowed_origins = BTreeSet::new();
        if origin_tier == CorsOriginTier::PinnedOrigin {
            for val in cleaned.into_iter().take(MAX_TRACKED_CORS_ORIGINS) {
                allowed_origins.insert(val.to_ascii_lowercase());
            }
        }

        Self {
            origin_tier,
            no_credentials_exposure,
            vary_origin_guard,
            allowed_origins,
        }
        .normalized()
    }

    /// Compares `self` (current) against `prev` (baseline) in the CORS partial-order lattice.
    #[must_use]
    pub fn lattice_cmp(&self, prev: &Self) -> LatticeOrder {
        let c = self.clone().normalized();
        let p = prev.clone().normalized();
        let tier_ord = LatticeOrder::from_ord(&c.origin_tier, &p.origin_tier);
        let cred_ord =
            LatticeOrder::from_ord(&c.no_credentials_exposure, &p.no_credentials_exposure);
        let vary_ord = LatticeOrder::from_ord(&c.vary_origin_guard, &p.vary_origin_guard);

        // Reverse inclusion on explicit origin sets when both are PinnedOrigin:
        // fewer allowed origins (subset) is strictly stronger!
        let origins_ord = if c.origin_tier == CorsOriginTier::PinnedOrigin
            && p.origin_tier == CorsOriginTier::PinnedOrigin
        {
            if c.allowed_origins == p.allowed_origins {
                LatticeOrder::Equal
            } else if c.allowed_origins.is_subset(&p.allowed_origins) {
                LatticeOrder::Stronger
            } else if p.allowed_origins.is_subset(&c.allowed_origins) {
                LatticeOrder::Weaker
            } else {
                LatticeOrder::Incomparable
            }
        } else {
            LatticeOrder::Equal
        };

        tier_ord
            .combine(cred_ord)
            .combine(vary_ord)
            .combine(origins_ord)
    }

    /// Strictly order-preserving scalar posture score in `[0.0, 1.0]`.
    #[must_use]
    pub fn strength_score(&self) -> f64 {
        let c = self.clone().normalized();
        let tier_s = match c.origin_tier {
            CorsOriginTier::NoneOrSameOrigin => 0.55,
            CorsOriginTier::PinnedOrigin => {
                // Strictly decreases as `allowed_origins.len()` grows (in (0.35, 0.50]).
                let compactness = 1.0 / (1.0 + c.allowed_origins.len() as f64);
                0.35 + 0.15 * compactness
            }
            CorsOriginTier::WildcardStar => 0.20,
            CorsOriginTier::ArbitraryReflection => 0.0,
        };
        let cred_s = if c.no_credentials_exposure { 0.30 } else { 0.0 };
        let vary_s = if c.vary_origin_guard { 0.15 } else { 0.0 };
        (tier_s + cred_s + vary_s).clamp(0.0, 1.0)
    }

    /// Emits exact regression records for every CORS coordinate relaxed from `prev` to `self`.
    #[must_use]
    pub fn regressions_from(&self, prev: &Self) -> Vec<PostureRegression> {
        let c = self.clone().normalized();
        let p = prev.clone().normalized();
        let mut out = Vec::new();

        if p.no_credentials_exposure && !c.no_credentials_exposure {
            out.push(PostureRegression {
                axis: PostureAxis::Cors,
                code: "CORS_CREDENTIALS_EXPOSURE".to_owned(),
                severity: FindingSeverity::High,
                summary:
                    "CORS Access-Control-Allow-Credentials: true paired with wildcard/reflected/null origin"
                        .to_owned(),
                previous_state: "credentials isolated".to_owned(),
                current_state: format!("{:?} + ACAC:true", c.origin_tier),
                recommended_probe: ProbeAction::CorsOriginCheck,
            });
        }

        if c.origin_tier < p.origin_tier {
            let sev = if c.origin_tier == CorsOriginTier::ArbitraryReflection {
                FindingSeverity::High
            } else {
                FindingSeverity::Medium
            };
            out.push(PostureRegression {
                axis: PostureAxis::Cors,
                code: "CORS_ORIGIN_POLICY_WIDENED".to_owned(),
                severity: sev,
                summary: format!(
                    "CORS origin policy relaxed from {:?} to {:?}",
                    p.origin_tier, c.origin_tier
                ),
                previous_state: format!("{:?}", p.origin_tier),
                current_state: format!("{:?}", c.origin_tier),
                recommended_probe: ProbeAction::CorsOriginCheck,
            });
        } else if c.origin_tier == CorsOriginTier::PinnedOrigin
            && p.origin_tier == CorsOriginTier::PinnedOrigin
            && !c.allowed_origins.is_subset(&p.allowed_origins)
        {
            let added_count = c.allowed_origins.difference(&p.allowed_origins).count();
            out.push(PostureRegression {
                axis: PostureAxis::Cors,
                code: "CORS_ORIGIN_SET_WIDENED".to_owned(),
                severity: FindingSeverity::Low,
                summary: format!(
                    "CORS explicit allowed origin set gained {added_count} new origin(s)"
                ),
                previous_state: format!("{} origins", p.allowed_origins.len()),
                current_state: format!("{} origins", c.allowed_origins.len()),
                recommended_probe: ProbeAction::CorsOriginCheck,
            });
        }

        if p.vary_origin_guard && !c.vary_origin_guard {
            out.push(PostureRegression {
                axis: PostureAxis::Cors,
                code: "CORS_VARY_ORIGIN_DROPPED".to_owned(),
                severity: FindingSeverity::Medium,
                summary: "Vary: Origin header dropped on dynamic/pinned CORS response".to_owned(),
                previous_state: "Vary: Origin present".to_owned(),
                current_state: "Vary: Origin missing".to_owned(),
                recommended_probe: ProbeAction::CorsOriginCheck,
            });
        }

        out
    }
}

// ============================================================================
// AXIS 3: COOKIE ATTRIBUTE LATTICE (STRICTLY NAMES & FLAGS — NEVER VALUES!)
// ============================================================================

/// Ordered `SameSite` cookie attribute strength (`Strict > Lax > NoneOrMissing`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum SameSiteLevel {
    /// `SameSite=None` or omitted `SameSite` attribute.
    #[default]
    NoneOrMissing = 0,
    /// `SameSite=Lax`.
    Lax = 1,
    /// `SameSite=Strict`.
    Strict = 2,
}

/// Security-flag projection for one cookie name (**strictly zero cookie value bytes stored**).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CookieSecurityFlags {
    /// `true` when `HttpOnly` attribute is set.
    pub http_only: bool,
    /// `true` when `Secure` attribute is set.
    pub secure: bool,
    /// Parsed `SameSite` attribute strength.
    pub same_site: SameSiteLevel,
    /// `true` when cookie is host-only (no explicit `Domain=` widening across subdomains).
    pub host_only_scope: bool,
}

impl CookieSecurityFlags {
    /// Compares `self` (current) against `prev` (baseline) in the cookie flag product lattice.
    #[must_use]
    pub fn lattice_cmp(&self, prev: &Self) -> LatticeOrder {
        LatticeOrder::from_ord(&self.http_only, &prev.http_only)
            .combine(LatticeOrder::from_ord(&self.secure, &prev.secure))
            .combine(LatticeOrder::from_ord(&self.same_site, &prev.same_site))
            .combine(LatticeOrder::from_ord(
                &self.host_only_scope,
                &prev.host_only_scope,
            ))
    }

    /// Strictly order-preserving scalar strength score in `[0.0, 1.0]`.
    #[must_use]
    pub fn strength_score(&self) -> f64 {
        let mut s = 0.0_f64;
        if self.http_only {
            s += 0.30;
        }
        if self.secure {
            s += 0.30;
        }
        s += match self.same_site {
            SameSiteLevel::Strict => 0.25,
            SameSiteLevel::Lax => 0.14,
            SameSiteLevel::NoneOrMissing => 0.0,
        };
        if self.host_only_scope {
            s += 0.15;
        }
        s.clamp(0.0, 1.0)
    }
}

/// Axis 3: Cookie security-attribute partial-order lattice.
///
/// Security guarantee: stores ONLY sanitized cookie names and boolean/enum attribute flags.
/// Raw cookie values are discarded at the very first `=` delimiter during parsing and NEVER
/// enter this structure.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CookiePosture {
    /// Map of redacted cookie name -> security attribute flags (bounded to [`MAX_TRACKED_COOKIES`]).
    pub cookies: BTreeMap<String, CookieSecurityFlags>,
}

impl CookiePosture {
    /// Parses `Set-Cookie` header values while immediately discarding every cookie value byte
    /// and scrubbing cookie names through [`SecretRedactor`].
    #[must_use]
    pub fn from_set_cookie_headers(set_cookie_headers: &[&str]) -> Self {
        let redactor = SecretRedactor::new();
        let mut cookies = BTreeMap::new();

        for raw in set_cookie_headers {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }

            let mut parts = trimmed.split(';');
            let Some(name_value_pair) = parts.next() else {
                continue;
            };
            // Discard EVERYTHING after the first `=` immediately so raw cookie values NEVER
            // touch any retained string or struct field!
            let raw_name = match name_value_pair.split_once('=') {
                Some((name, _discarded_value)) => name.trim(),
                None => continue,
            };
            if raw_name.is_empty() {
                continue;
            }
            let scrubbed_raw = if raw_name.contains('_') {
                raw_name
                    .split('_')
                    .map(|part| redactor.scrub(part))
                    .collect::<Vec<_>>()
                    .join("_")
            } else {
                redactor.scrub(raw_name)
            };
            let scrubbed_name = sanitize_short_token(&redactor.scrub(&scrubbed_raw));
            if scrubbed_name.is_empty() {
                continue;
            }
            // Enforce cardinality bound ONLY for brand-new cookie keys so later flag updates
            // to already-tracked cookies are never skipped.
            if !cookies.contains_key(&scrubbed_name) && cookies.len() >= MAX_TRACKED_COOKIES {
                continue;
            }

            let mut flags = CookieSecurityFlags {
                http_only: false,
                secure: false,
                same_site: SameSiteLevel::NoneOrMissing,
                host_only_scope: true,
            };

            for attr in parts {
                let a = attr.trim();
                if a.is_empty() {
                    continue;
                }
                if a.eq_ignore_ascii_case("httponly") {
                    flags.http_only = true;
                } else if a.eq_ignore_ascii_case("secure") {
                    flags.secure = true;
                } else if let Some((k, v)) = a.split_once('=') {
                    let key = k.trim();
                    let val = v.trim();
                    if key.eq_ignore_ascii_case("samesite") {
                        flags.same_site = if val.eq_ignore_ascii_case("strict") {
                            SameSiteLevel::Strict
                        } else if val.eq_ignore_ascii_case("lax") {
                            SameSiteLevel::Lax
                        } else {
                            SameSiteLevel::NoneOrMissing
                        };
                    } else if key.eq_ignore_ascii_case("domain") && !val.is_empty() {
                        // Any explicit `Domain=` attribute (e.g. `Domain=.example.com` or
                        // `Domain=example.com`) widens RFC 6265 scope to subdomains!
                        flags.host_only_scope = false;
                    }
                }
            }

            cookies.insert(scrubbed_name, flags);
        }

        Self { cookies }
    }

    /// Compares `self` (current) against `prev` (baseline) in a strictly transitive partial order.
    ///
    /// Two `CookiePosture` states are comparable iff they track the same cookie keyset; on equal
    /// keysets, comparison is the exact coordinate-wise product over every cookie's flags.
    #[must_use]
    pub fn lattice_cmp(&self, prev: &Self) -> LatticeOrder {
        if self.cookies.len() != prev.cookies.len() {
            return LatticeOrder::Incomparable;
        }
        let mut ord = LatticeOrder::Equal;
        for (name, p_flags) in &prev.cookies {
            let Some(c_flags) = self.cookies.get(name) else {
                return LatticeOrder::Incomparable;
            };
            ord = ord.combine(c_flags.lattice_cmp(p_flags));
        }
        ord
    }

    /// Strictly order-preserving scalar posture score in `[0.0, 1.0]` on comparable cookie sets.
    #[must_use]
    pub fn strength_score(&self) -> f64 {
        if self.cookies.is_empty() {
            return 1.0;
        }
        let sum: f64 = self
            .cookies
            .values()
            .map(CookieSecurityFlags::strength_score)
            .sum();
        (sum / self.cookies.len() as f64).clamp(0.0, 1.0)
    }

    /// Emits exact regression records for every shared cookie whose security flags weakened.
    #[must_use]
    pub fn regressions_from(&self, prev: &Self) -> Vec<PostureRegression> {
        let mut out = Vec::new();
        for (name, p_flags) in &prev.cookies {
            let Some(c_flags) = self.cookies.get(name) else {
                continue;
            };
            let is_session = is_session_like_cookie_name(name);
            let high_or_med = if is_session {
                FindingSeverity::High
            } else {
                FindingSeverity::Medium
            };

            if p_flags.http_only && !c_flags.http_only {
                out.push(PostureRegression {
                    axis: PostureAxis::Cookies,
                    code: "COOKIE_HTTPONLY_DROPPED".to_owned(),
                    severity: high_or_med,
                    summary: format!("Cookie `{name}` dropped HttpOnly attribute"),
                    previous_state: "HttpOnly=true".to_owned(),
                    current_state: "HttpOnly=false".to_owned(),
                    recommended_probe: ProbeAction::HttpFingerprint,
                });
            }
            if p_flags.secure && !c_flags.secure {
                out.push(PostureRegression {
                    axis: PostureAxis::Cookies,
                    code: "COOKIE_SECURE_DROPPED".to_owned(),
                    severity: high_or_med,
                    summary: format!("Cookie `{name}` dropped Secure attribute"),
                    previous_state: "Secure=true".to_owned(),
                    current_state: "Secure=false".to_owned(),
                    recommended_probe: ProbeAction::HttpFingerprint,
                });
            }
            if c_flags.same_site < p_flags.same_site {
                let sev = if is_session && c_flags.same_site == SameSiteLevel::NoneOrMissing {
                    FindingSeverity::High
                } else {
                    FindingSeverity::Medium
                };
                out.push(PostureRegression {
                    axis: PostureAxis::Cookies,
                    code: "COOKIE_SAMESITE_DOWNGRADED".to_owned(),
                    severity: sev,
                    summary: format!(
                        "Cookie `{name}` downgraded SameSite from {:?} to {:?}",
                        p_flags.same_site, c_flags.same_site
                    ),
                    previous_state: format!("SameSite={:?}", p_flags.same_site),
                    current_state: format!("SameSite={:?}", c_flags.same_site),
                    recommended_probe: ProbeAction::HttpFingerprint,
                });
            }
            if p_flags.host_only_scope && !c_flags.host_only_scope {
                out.push(PostureRegression {
                    axis: PostureAxis::Cookies,
                    code: "COOKIE_DOMAIN_WILDCARDED".to_owned(),
                    severity: FindingSeverity::Medium,
                    summary: format!(
                        "Cookie `{name}` widened from host-only scope to explicit Domain attribute"
                    ),
                    previous_state: "host-only".to_owned(),
                    current_state: "explicit Domain attribute".to_owned(),
                    recommended_probe: ProbeAction::HttpFingerprint,
                });
            }
        }

        // Also detect brand-new weak session-like cookies introduced since `prev`.
        for (name, c_flags) in &self.cookies {
            if prev.cookies.contains_key(name) || !is_session_like_cookie_name(name) {
                continue;
            }
            if !c_flags.http_only {
                out.push(PostureRegression {
                    axis: PostureAxis::Cookies,
                    code: "COOKIE_NEW_SESSION_MISSING_HTTPONLY".to_owned(),
                    severity: FindingSeverity::High,
                    summary: format!(
                        "New session-like cookie `{name}` introduced without HttpOnly attribute"
                    ),
                    previous_state: "cookie absent".to_owned(),
                    current_state: "HttpOnly=false".to_owned(),
                    recommended_probe: ProbeAction::HttpFingerprint,
                });
            }
            if !c_flags.secure {
                out.push(PostureRegression {
                    axis: PostureAxis::Cookies,
                    code: "COOKIE_NEW_SESSION_MISSING_SECURE".to_owned(),
                    severity: FindingSeverity::High,
                    summary: format!(
                        "New session-like cookie `{name}` introduced without Secure attribute"
                    ),
                    previous_state: "cookie absent".to_owned(),
                    current_state: "Secure=false".to_owned(),
                    recommended_probe: ProbeAction::HttpFingerprint,
                });
            }
            if c_flags.same_site == SameSiteLevel::NoneOrMissing {
                out.push(PostureRegression {
                    axis: PostureAxis::Cookies,
                    code: "COOKIE_NEW_SESSION_WEAK_SAMESITE".to_owned(),
                    severity: FindingSeverity::High,
                    summary: format!(
                        "New session-like cookie `{name}` introduced with SameSite=NoneOrMissing"
                    ),
                    previous_state: "cookie absent".to_owned(),
                    current_state: "SameSite=NoneOrMissing".to_owned(),
                    recommended_probe: ProbeAction::HttpFingerprint,
                });
            }
            if !c_flags.host_only_scope {
                out.push(PostureRegression {
                    axis: PostureAxis::Cookies,
                    code: "COOKIE_NEW_SESSION_DOMAIN_WILDCARDED".to_owned(),
                    severity: FindingSeverity::Medium,
                    summary: format!(
                        "New session-like cookie `{name}` introduced with explicit Domain attribute"
                    ),
                    previous_state: "cookie absent".to_owned(),
                    current_state: "explicit Domain attribute".to_owned(),
                    recommended_probe: ProbeAction::HttpFingerprint,
                });
            }
        }
        out
    }
}

fn is_session_like_cookie_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        "session",
        "sess",
        "sid",
        "auth",
        "token",
        "jwt",
        "sso",
        "csrf",
        "xsrf",
        "id_token",
        "__host-",
        "__secure-",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

// ============================================================================
// AXIS 4: TRANSPORT & FRAMING LATTICE
// ============================================================================

/// Ordered `Strict-Transport-Security` tier.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum HstsStrength {
    /// Missing or `max-age=0`.
    #[default]
    Missing = 0,
    /// `0 < max-age < 180 days`.
    Short = 1,
    /// `max-age >= 180 days` without `includeSubDomains`.
    Long = 2,
    /// `max-age >= 180 days` with `includeSubDomains`.
    LongWithSubdomains = 3,
    /// `max-age >= 1 year` with `includeSubDomains` and `preload`.
    PreloadSubdomains = 4,
}

/// Ordered `X-Frame-Options` tier.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum XfoStrength {
    /// Absent or invalid/deprecated `ALLOW-FROM`.
    #[default]
    MissingOrWeak = 0,
    /// `SAMEORIGIN`.
    SameOrigin = 1,
    /// `DENY`.
    Deny = 2,
}

/// Ordered `Cross-Origin-Opener-Policy` tier.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CoopStrength {
    /// Absent or `unsafe-none`.
    #[default]
    UnsafeNoneOrMissing = 0,
    /// `same-origin-allow-popups`.
    SameOriginAllowPopups = 1,
    /// `same-origin`.
    SameOrigin = 2,
}

/// Ordered `Cross-Origin-Embedder-Policy` tier.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CoepStrength {
    /// Absent or `unsafe-none`.
    #[default]
    UnsafeNoneOrMissing = 0,
    /// `credentialless`.
    Credentialless = 1,
    /// `require-corp`.
    RequireCorp = 2,
}

/// Ordered `Cross-Origin-Resource-Policy` tier.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CorpStrength {
    /// Absent.
    #[default]
    Missing = 0,
    /// `cross-origin`.
    CrossOrigin = 1,
    /// `same-site`.
    SameSite = 2,
    /// `same-origin`.
    SameOrigin = 3,
}

/// Ordered captured TLS version / cipher tier.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum TlsVersionTier {
    /// Plaintext HTTP or unverified transport.
    #[default]
    PlaintextOrUnknown = 0,
    /// Deprecated TLS 1.0 or TLS 1.1.
    LegacyTls10Or11 = 1,
    /// TLS 1.2 with weak/legacy cipher suite (CBC/RSA-kex/3DES/RC4).
    Tls12WeakCipher = 2,
    /// TLS 1.2 with AEAD + forward secrecy (ECDHE + AES-GCM/ChaCha20).
    Tls12Strong = 3,
    /// TLS 1.3.
    Tls13 = 4,
}

impl TlsVersionTier {
    /// Parses a passive TLS version and optional cipher suite label into [`TlsVersionTier`].
    #[must_use]
    pub fn from_metadata(tls_version: Option<&str>, cipher_suite: Option<&str>) -> Self {
        let Some(ver) = tls_version.map(|s| s.trim().to_ascii_lowercase()) else {
            return Self::PlaintextOrUnknown;
        };
        if ver.contains("1.3") || ver == "tls13" || ver == "tlsv1.3" {
            return Self::Tls13;
        }
        if ver.contains("1.2") || ver == "tls12" || ver == "tlsv1.2" {
            if let Some(cs) = cipher_suite.map(|s| s.trim().to_ascii_uppercase()) {
                let weak = cs.contains("CBC")
                    || cs.contains("3DES")
                    || cs.contains("RC4")
                    || cs.contains("NULL")
                    || cs.contains("EXPORT")
                    || cs.contains("DES")
                    || (cs.starts_with("TLS_RSA_") && !cs.contains("ECDHE"));
                if weak {
                    return Self::Tls12WeakCipher;
                }
            }
            return Self::Tls12Strong;
        }
        if ver.contains("1.1") || ver.contains("1.0") || ver.contains("ssl") {
            return Self::LegacyTls10Or11;
        }
        Self::PlaintextOrUnknown
    }
}

/// Axis 4: Transport (HSTS/TLS) and framing/cross-origin isolation partial-order lattice.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TransportFramingPosture {
    /// Parsed HSTS protection tier.
    pub hsts_tier: HstsStrength,
    /// HSTS `max-age` clamped to `0..=MAX_LATTICE_HSTS_SECS`.
    pub hsts_max_age_secs: u64,
    /// `X-Frame-Options` tier.
    pub xfo_tier: XfoStrength,
    /// `Cross-Origin-Opener-Policy` tier.
    pub coop_tier: CoopStrength,
    /// `Cross-Origin-Embedder-Policy` tier.
    pub coep_tier: CoepStrength,
    /// `Cross-Origin-Resource-Policy` tier.
    pub corp_tier: CorpStrength,
    /// `true` when `X-Content-Type-Options: nosniff` is present.
    pub nosniff: bool,
    /// Captured TLS version / cipher strength tier.
    pub tls_version: TlsVersionTier,
}

impl TransportFramingPosture {
    /// Normalizes `hsts_max_age_secs` to `[0, MAX_LATTICE_HSTS_SECS]` and ensures consistency
    /// with `hsts_tier == Missing => hsts_max_age_secs == 0`.
    #[must_use]
    pub fn normalized(mut self) -> Self {
        if self.hsts_tier == HstsStrength::Missing {
            self.hsts_max_age_secs = 0;
        } else {
            self.hsts_max_age_secs = self.hsts_max_age_secs.min(MAX_LATTICE_HSTS_SECS);
        }
        self
    }

    /// Compares `self` (current) against `prev` (baseline) in the transport/framing product lattice.
    #[must_use]
    pub fn lattice_cmp(&self, prev: &Self) -> LatticeOrder {
        let c = self.clone().normalized();
        let p = prev.clone().normalized();
        LatticeOrder::from_ord(&c.hsts_tier, &p.hsts_tier)
            .combine(LatticeOrder::from_ord(
                &c.hsts_max_age_secs,
                &p.hsts_max_age_secs,
            ))
            .combine(LatticeOrder::from_ord(&c.xfo_tier, &p.xfo_tier))
            .combine(LatticeOrder::from_ord(&c.coop_tier, &p.coop_tier))
            .combine(LatticeOrder::from_ord(&c.coep_tier, &p.coep_tier))
            .combine(LatticeOrder::from_ord(&c.corp_tier, &p.corp_tier))
            .combine(LatticeOrder::from_ord(&c.nosniff, &p.nosniff))
            .combine(LatticeOrder::from_ord(&c.tls_version, &p.tls_version))
    }

    /// Strictly order-preserving scalar posture score in `[0.0, 1.0]`.
    #[must_use]
    pub fn strength_score(&self) -> f64 {
        let c = self.clone().normalized();
        let hsts_tier_s = (c.hsts_tier as u8 as f64 / 4.0) * 0.18;
        let hsts_age_s = (c.hsts_max_age_secs as f64 / MAX_LATTICE_HSTS_SECS as f64) * 0.06;
        let xfo_s = (c.xfo_tier as u8 as f64 / 2.0) * 0.12;
        let coop_s = (c.coop_tier as u8 as f64 / 2.0) * 0.10;
        let coep_s = (c.coep_tier as u8 as f64 / 2.0) * 0.10;
        let corp_s = (c.corp_tier as u8 as f64 / 3.0) * 0.10;
        let nosniff_s = if c.nosniff { 0.10 } else { 0.0 };
        let tls_s = (c.tls_version as u8 as f64 / 4.0) * 0.24;
        (hsts_tier_s + hsts_age_s + xfo_s + coop_s + coep_s + corp_s + nosniff_s + tls_s)
            .clamp(0.0, 1.0)
    }

    /// Emits exact regression records for every transport/framing coordinate relaxed from `prev` to `self`.
    #[must_use]
    pub fn regressions_from(&self, prev: &Self) -> Vec<PostureRegression> {
        let c = self.clone().normalized();
        let p = prev.clone().normalized();
        let mut out = Vec::new();

        if c.hsts_tier < p.hsts_tier || c.hsts_max_age_secs < p.hsts_max_age_secs {
            let sev = if c.hsts_tier == HstsStrength::Missing {
                FindingSeverity::High
            } else {
                FindingSeverity::Medium
            };
            out.push(PostureRegression {
                axis: PostureAxis::TransportFraming,
                code: "HSTS_WEAKENED_OR_DROPPED".to_owned(),
                severity: sev,
                summary: format!(
                    "HSTS relaxed from {:?} (max-age={}) to {:?} (max-age={})",
                    p.hsts_tier, p.hsts_max_age_secs, c.hsts_tier, c.hsts_max_age_secs
                ),
                previous_state: format!("{:?} ({}s)", p.hsts_tier, p.hsts_max_age_secs),
                current_state: format!("{:?} ({}s)", c.hsts_tier, c.hsts_max_age_secs),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if c.xfo_tier < p.xfo_tier {
            out.push(PostureRegression {
                axis: PostureAxis::TransportFraming,
                code: "XFO_WEAKENED_OR_DROPPED".to_owned(),
                severity: FindingSeverity::Medium,
                summary: format!(
                    "X-Frame-Options weakened from {:?} to {:?}",
                    p.xfo_tier, c.xfo_tier
                ),
                previous_state: format!("{:?}", p.xfo_tier),
                current_state: format!("{:?}", c.xfo_tier),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if c.coop_tier < p.coop_tier {
            out.push(PostureRegression {
                axis: PostureAxis::TransportFraming,
                code: "COOP_WEAKENED".to_owned(),
                severity: FindingSeverity::Low,
                summary: format!(
                    "Cross-Origin-Opener-Policy weakened from {:?} to {:?}",
                    p.coop_tier, c.coop_tier
                ),
                previous_state: format!("{:?}", p.coop_tier),
                current_state: format!("{:?}", c.coop_tier),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if c.coep_tier < p.coep_tier {
            out.push(PostureRegression {
                axis: PostureAxis::TransportFraming,
                code: "COEP_WEAKENED".to_owned(),
                severity: FindingSeverity::Low,
                summary: format!(
                    "Cross-Origin-Embedder-Policy weakened from {:?} to {:?}",
                    p.coep_tier, c.coep_tier
                ),
                previous_state: format!("{:?}", p.coep_tier),
                current_state: format!("{:?}", c.coep_tier),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if c.corp_tier < p.corp_tier {
            out.push(PostureRegression {
                axis: PostureAxis::TransportFraming,
                code: "CORP_WEAKENED".to_owned(),
                severity: FindingSeverity::Low,
                summary: format!(
                    "Cross-Origin-Resource-Policy weakened from {:?} to {:?}",
                    p.corp_tier, c.corp_tier
                ),
                previous_state: format!("{:?}", p.corp_tier),
                current_state: format!("{:?}", c.corp_tier),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if p.nosniff && !c.nosniff {
            out.push(PostureRegression {
                axis: PostureAxis::TransportFraming,
                code: "NOSNIFF_DROPPED".to_owned(),
                severity: FindingSeverity::Low,
                summary: "X-Content-Type-Options: nosniff header was dropped".to_owned(),
                previous_state: "nosniff".to_owned(),
                current_state: "missing".to_owned(),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if c.tls_version < p.tls_version {
            let sev = if c.tls_version <= TlsVersionTier::LegacyTls10Or11 {
                FindingSeverity::High
            } else {
                FindingSeverity::Medium
            };
            out.push(PostureRegression {
                axis: PostureAxis::TransportFraming,
                code: "TLS_VERSION_OR_CIPHER_DOWNGRADED".to_owned(),
                severity: sev,
                summary: format!(
                    "Transport TLS security downgraded from {:?} to {:?}",
                    p.tls_version, c.tls_version
                ),
                previous_state: format!("{:?}", p.tls_version),
                current_state: format!("{:?}", c.tls_version),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }

        out
    }
}

fn parse_hsts(raw: &str) -> (HstsStrength, u64) {
    let mut max_age: Option<u64> = None;
    let mut include_subdomains = false;
    let mut preload = false;
    let mut seen_directives: BTreeSet<String> = BTreeSet::new();

    for part in raw.split(';') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((k, v)) = p.split_once('=') {
            let name = k.trim().to_ascii_lowercase();
            // RFC 6797 §6.1: directive names MUST NOT appear more than once.
            if name.is_empty() || !seen_directives.insert(name.clone()) {
                return (HstsStrength::Missing, 0);
            }
            if name == "max-age" {
                let Some(parsed) = parse_delta_seconds_saturated(v) else {
                    return (HstsStrength::Missing, 0);
                };
                max_age = Some(parsed.min(MAX_LATTICE_HSTS_SECS));
            } else if name == "includesubdomains" || name == "preload" {
                // RFC 6797 §6.1.2: includeSubDomains (and preload) take no value.
                return (HstsStrength::Missing, 0);
            }
        } else {
            let name = p.to_ascii_lowercase();
            if !seen_directives.insert(name.clone()) {
                return (HstsStrength::Missing, 0);
            }
            if name == "max-age" {
                // RFC 6797 §6.1.1: max-age requires a delta-seconds value.
                return (HstsStrength::Missing, 0);
            } else if name == "includesubdomains" {
                include_subdomains = true;
            } else if name == "preload" {
                preload = true;
            }
        }
    }

    let Some(max_age) = max_age else {
        return (HstsStrength::Missing, 0);
    };
    let tier = if max_age == 0 {
        HstsStrength::Missing
    } else if max_age >= 31_536_000 && include_subdomains && preload {
        HstsStrength::PreloadSubdomains
    } else if max_age >= 15_552_000 && include_subdomains {
        HstsStrength::LongWithSubdomains
    } else if max_age >= 15_552_000 {
        HstsStrength::Long
    } else {
        HstsStrength::Short
    };
    (tier, max_age)
}

fn parse_xfo_headers(values: &[&str]) -> XfoStrength {
    let mut observed: Option<XfoStrength> = None;
    for raw in values {
        for part in raw.split(',') {
            let token = part.trim();
            let parsed = if token.eq_ignore_ascii_case("DENY") {
                XfoStrength::Deny
            } else if token.eq_ignore_ascii_case("SAMEORIGIN") {
                XfoStrength::SameOrigin
            } else {
                // Conflicting, empty, or invalid XFO token invalidates the framing policy.
                return XfoStrength::MissingOrWeak;
            };
            match observed {
                None => observed = Some(parsed),
                Some(prev) if prev == parsed => {}
                Some(_) => return XfoStrength::MissingOrWeak,
            }
        }
    }
    observed.unwrap_or(XfoStrength::MissingOrWeak)
}

fn parse_xcto_nosniff(values: &[&str]) -> bool {
    let mut saw_any = false;
    for raw in values {
        for part in raw.split(',') {
            let token = part.trim();
            if !token.eq_ignore_ascii_case("nosniff") {
                return false;
            }
            saw_any = true;
        }
    }
    saw_any
}

fn strip_sf_parameters(raw: &str) -> &str {
    raw.split(';').next().unwrap_or("").trim()
}

// ============================================================================
// AXIS 5: API / DEBUG EXPOSURE LATTICE
// ============================================================================

/// Ordered response MIME safety tier (structured data APIs strongest > sniffable/missing weakest).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum MimeSafetyTier {
    /// Missing `Content-Type` (browser MIME sniffing risk).
    #[default]
    MissingOrSniffable = 0,
    /// Active browser-executed document (`text/html`, `image/svg+xml`, `application/xhtml+xml`).
    ActiveDocumentHtmlSvg = 1,
    /// Neutral text, binary, font, media, or non-active assets.
    NeutralBinaryOrText = 2,
    /// Strict structured API payload (`application/json`, `application/problem+json`, `application/grpc`).
    StrictDataApi = 3,
}

impl MimeSafetyTier {
    /// Classifies a normalized lowercase `Content-Type` media type (`type/subtype`).
    #[must_use]
    pub fn from_media_type(media_type: Option<&str>) -> Self {
        let Some(mt) = media_type.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::MissingOrSniffable;
        };
        if mt == "application/json"
            || mt == "application/problem+json"
            || mt == "application/vnd.api+json"
            || mt == "application/graphql-response+json"
            || mt == "application/grpc"
            || mt.ends_with("+json")
        {
            Self::StrictDataApi
        } else if mt == "text/html"
            || mt == "image/svg+xml"
            || mt == "application/xhtml+xml"
            || mt == "text/xml"
            || mt == "application/xml"
        {
            Self::ActiveDocumentHtmlSvg
        } else {
            Self::NeutralBinaryOrText
        }
    }
}

/// Axis 5: API auth-scheme, debug-header, stack-trace, and MIME exposure partial-order lattice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiExposurePosture {
    /// Count of OpenAPI/GraphQL security schemes declared (`0..=MAX_LATTICE_AUTH_SCHEMES`).
    pub openapi_auth_scheme_count: u16,
    /// `true` when no debug/profiling/internal routing headers were observed.
    pub no_debug_headers: bool,
    /// `true` when passive response snippet contained no server stack-trace leakage markers.
    pub no_stack_trace_leak: bool,
    /// `true` when verbose technology headers (`X-Powered-By`, `X-AspNet-Version`, etc.) are absent.
    pub no_server_tech_disclosure: bool,
    /// Response `Content-Type` MIME safety tier.
    pub mime_safety: MimeSafetyTier,
}

impl Default for ApiExposurePosture {
    fn default() -> Self {
        Self {
            openapi_auth_scheme_count: 0,
            no_debug_headers: true,
            no_stack_trace_leak: true,
            no_server_tech_disclosure: true,
            mime_safety: MimeSafetyTier::NeutralBinaryOrText,
        }
    }
}

impl ApiExposurePosture {
    /// Clamps `openapi_auth_scheme_count` to `0..=MAX_LATTICE_AUTH_SCHEMES`.
    #[must_use]
    pub const fn normalized(mut self) -> Self {
        if self.openapi_auth_scheme_count > MAX_LATTICE_AUTH_SCHEMES {
            self.openapi_auth_scheme_count = MAX_LATTICE_AUTH_SCHEMES;
        }
        self
    }

    /// Compares `self` (current) against `prev` (baseline) in the API/debug exposure lattice.
    #[must_use]
    pub fn lattice_cmp(&self, prev: &Self) -> LatticeOrder {
        let c = self.clone().normalized();
        let p = prev.clone().normalized();
        LatticeOrder::from_ord(&c.openapi_auth_scheme_count, &p.openapi_auth_scheme_count)
            .combine(LatticeOrder::from_ord(
                &c.no_debug_headers,
                &p.no_debug_headers,
            ))
            .combine(LatticeOrder::from_ord(
                &c.no_stack_trace_leak,
                &p.no_stack_trace_leak,
            ))
            .combine(LatticeOrder::from_ord(
                &c.no_server_tech_disclosure,
                &p.no_server_tech_disclosure,
            ))
            .combine(LatticeOrder::from_ord(&c.mime_safety, &p.mime_safety))
    }

    /// Strictly order-preserving scalar posture score in `[0.0, 1.0]`.
    #[must_use]
    pub fn strength_score(&self) -> f64 {
        let c = self.clone().normalized();
        let auth_s =
            (f64::from(c.openapi_auth_scheme_count) / f64::from(MAX_LATTICE_AUTH_SCHEMES)) * 0.25;
        let debug_s = if c.no_debug_headers { 0.20 } else { 0.0 };
        let trace_s = if c.no_stack_trace_leak { 0.25 } else { 0.0 };
        let tech_s = if c.no_server_tech_disclosure {
            0.10
        } else {
            0.0
        };
        let mime_s = (c.mime_safety as u8 as f64 / 3.0) * 0.20;
        (auth_s + debug_s + trace_s + tech_s + mime_s).clamp(0.0, 1.0)
    }

    /// Emits exact regression records for every API/debug exposure coordinate relaxed from `prev` to `self`.
    #[must_use]
    pub fn regressions_from(&self, prev: &Self) -> Vec<PostureRegression> {
        let c = self.clone().normalized();
        let p = prev.clone().normalized();
        let mut out = Vec::new();

        if c.openapi_auth_scheme_count < p.openapi_auth_scheme_count {
            out.push(PostureRegression {
                axis: PostureAxis::ApiExposure,
                code: "OPENAPI_AUTH_SCHEMES_DROPPED".to_owned(),
                severity: FindingSeverity::High,
                summary: format!(
                    "OpenAPI/GraphQL declared auth scheme count dropped from {} to {}",
                    p.openapi_auth_scheme_count, c.openapi_auth_scheme_count
                ),
                previous_state: format!("{} auth schemes", p.openapi_auth_scheme_count),
                current_state: format!("{} auth schemes", c.openapi_auth_scheme_count),
                recommended_probe: ProbeAction::ArtifactDiff,
            });
        }
        if p.no_debug_headers && !c.no_debug_headers {
            out.push(PostureRegression {
                axis: PostureAxis::ApiExposure,
                code: "DEBUG_HEADERS_EXPOSED".to_owned(),
                severity: FindingSeverity::Medium,
                summary: "Debug, profiler, or internal routing response headers newly appeared"
                    .to_owned(),
                previous_state: "no debug headers".to_owned(),
                current_state: "debug headers present".to_owned(),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if p.no_stack_trace_leak && !c.no_stack_trace_leak {
            out.push(PostureRegression {
                axis: PostureAxis::ApiExposure,
                code: "STACK_TRACE_EXPOSED".to_owned(),
                severity: FindingSeverity::High,
                summary: "Server exception/stack-trace markers newly observed in passive response"
                    .to_owned(),
                previous_state: "no stack trace".to_owned(),
                current_state: "stack trace marker observed".to_owned(),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if p.no_server_tech_disclosure && !c.no_server_tech_disclosure {
            out.push(PostureRegression {
                axis: PostureAxis::ApiExposure,
                code: "SERVER_TECH_HEADER_EXPOSED".to_owned(),
                severity: FindingSeverity::Low,
                summary: "Verbose framework/runtime disclosure headers (X-Powered-By/X-AspNet) newly appeared".to_owned(),
                previous_state: "server tech headers suppressed".to_owned(),
                current_state: "server tech headers exposed".to_owned(),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }
        if c.mime_safety < p.mime_safety {
            let sev = if p.mime_safety == MimeSafetyTier::StrictDataApi
                && c.mime_safety <= MimeSafetyTier::ActiveDocumentHtmlSvg
            {
                FindingSeverity::Medium
            } else {
                FindingSeverity::Low
            };
            out.push(PostureRegression {
                axis: PostureAxis::ApiExposure,
                code: "MIME_SAFETY_DOWNGRADED".to_owned(),
                severity: sev,
                summary: format!(
                    "Response MIME safety tier shifted from {:?} to {:?}",
                    p.mime_safety, c.mime_safety
                ),
                previous_state: format!("{:?}", p.mime_safety),
                current_state: format!("{:?}", c.mime_safety),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }

        out
    }
}

fn contains_stack_trace_marker(body: &str) -> bool {
    // Pure linear ASCII/UTF-8 substring checks (no backtracking regexes).
    const MARKERS: &[&str] = &[
        "Traceback (most recent call last):",
        "Exception in thread ",
        "NullPointerException",
        "System.NullReferenceException",
        "Fatal error: Uncaught ",
        "Stack trace:\n#0 ",
        "at org.springframework.",
        "at javax.servlet.",
        "Werkzeug Debugger",
        "ActionController::RoutingError",
    ];
    let sample = truncate_utf8(body, 16_384);
    MARKERS.iter().any(|m| sample.contains(m))
}

// ============================================================================
// AXIS 6: CACHE-BOUNDARY LATTICE
// ============================================================================

/// Ordered HTTP cache isolation tier (`NoStorePrivate` strongest > `ExplicitPublic` weakest).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CacheIsolationTier {
    /// Explicitly shared/publicly cacheable (`public` or `s-maxage > 0` without `private`/`no-store`).
    ExplicitPublic = 0,
    /// No `Cache-Control` isolation directive (implicit CDN/browser heuristic caching).
    #[default]
    ImplicitDefault = 1,
    /// Revalidation required (`no-cache`, `max-age=0`, or `must-revalidate`).
    NoCacheRevalidate = 2,
    /// User-scoped `private` cache only.
    Private = 3,
    /// Strict non-caching (`no-store`).
    NoStorePrivate = 4,
}

/// Axis 6: HTTP cache-boundary partial-order lattice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheBoundaryPosture {
    /// Cache isolation strength derived from `Cache-Control` / `Pragma`.
    pub cache_isolation: CacheIsolationTier,
    /// `true` when `Vary` includes auth/cookie/origin keys OR response is `Private`/`NoStorePrivate`.
    pub vary_auth_cookie_guard: bool,
    /// Metadata hint indicating whether this endpoint carries auth/session-sensitive data.
    #[serde(default)]
    pub is_auth_bearing: bool,
}

impl Default for CacheBoundaryPosture {
    fn default() -> Self {
        Self {
            cache_isolation: CacheIsolationTier::ImplicitDefault,
            vary_auth_cookie_guard: true,
            is_auth_bearing: false,
        }
    }
}

impl CacheBoundaryPosture {
    /// Parses `Cache-Control`, `Pragma`, and `Vary` headers into [`CacheBoundaryPosture`].
    #[must_use]
    pub fn from_headers(
        cache_control_values: &[&str],
        pragma_no_cache: bool,
        vary_tokens_lower: &BTreeSet<String>,
        is_auth_bearing: bool,
    ) -> Self {
        let mut has_no_store = false;
        let mut has_private = false;
        let mut has_no_cache = pragma_no_cache;
        let mut has_public = false;
        let mut has_positive_s_maxage = false;
        let mut has_zero_max_age = false;

        for raw in cache_control_values {
            for dir in raw.split(',') {
                let d = dir.trim().to_ascii_lowercase();
                if d == "no-store" {
                    has_no_store = true;
                } else if d == "private" {
                    has_private = true;
                } else if d == "no-cache" || d == "must-revalidate" {
                    has_no_cache = true;
                } else if d == "public" {
                    has_public = true;
                } else if let Some(val) = d.strip_prefix("s-maxage=") {
                    if parse_delta_seconds_saturated(val).is_some_and(|n| n > 0) {
                        has_positive_s_maxage = true;
                    }
                } else if let Some(val) = d.strip_prefix("max-age=") {
                    if parse_delta_seconds_saturated(val).is_some_and(|n| n == 0) {
                        has_zero_max_age = true;
                    }
                }
            }
        }

        let cache_isolation = if has_no_store {
            CacheIsolationTier::NoStorePrivate
        } else if has_private {
            CacheIsolationTier::Private
        } else if has_public || has_positive_s_maxage {
            CacheIsolationTier::ExplicitPublic
        } else if has_no_cache || has_zero_max_age {
            CacheIsolationTier::NoCacheRevalidate
        } else {
            CacheIsolationTier::ImplicitDefault
        };

        let has_vary_key = vary_tokens_lower.contains("authorization")
            || vary_tokens_lower.contains("cookie")
            || vary_tokens_lower.contains("origin")
            || vary_tokens_lower.contains("*");
        let vary_auth_cookie_guard =
            cache_isolation >= CacheIsolationTier::Private || has_vary_key || !is_auth_bearing;

        Self {
            cache_isolation,
            vary_auth_cookie_guard,
            is_auth_bearing,
        }
    }

    /// Compares `self` (current) against `prev` (baseline) in the cache-boundary product lattice.
    #[must_use]
    pub fn lattice_cmp(&self, prev: &Self) -> LatticeOrder {
        LatticeOrder::from_ord(&self.cache_isolation, &prev.cache_isolation).combine(
            LatticeOrder::from_ord(&self.vary_auth_cookie_guard, &prev.vary_auth_cookie_guard),
        )
    }

    /// Strictly order-preserving scalar posture score in `[0.0, 1.0]`.
    #[must_use]
    pub fn strength_score(&self) -> f64 {
        let iso_s = (self.cache_isolation as u8 as f64 / 4.0) * 0.75;
        let vary_s = if self.vary_auth_cookie_guard {
            0.25
        } else {
            0.0
        };
        (iso_s + vary_s).clamp(0.0, 1.0)
    }

    /// Emits exact regression records for every cache-boundary coordinate relaxed from `prev` to `self`.
    #[must_use]
    pub fn regressions_from(&self, prev: &Self) -> Vec<PostureRegression> {
        let mut out = Vec::new();
        let auth_sensitive = self.is_auth_bearing || prev.is_auth_bearing;

        if self.cache_isolation < prev.cache_isolation {
            let sev =
                if auth_sensitive && self.cache_isolation == CacheIsolationTier::ExplicitPublic {
                    FindingSeverity::High
                } else if self.cache_isolation == CacheIsolationTier::ExplicitPublic
                    || prev.cache_isolation == CacheIsolationTier::NoStorePrivate
                {
                    FindingSeverity::Medium
                } else {
                    FindingSeverity::Low
                };
            out.push(PostureRegression {
                axis: PostureAxis::CacheBoundary,
                code: "CACHE_BOUNDARY_RELAXED".to_owned(),
                severity: sev,
                summary: format!(
                    "Cache isolation weakened from {:?} to {:?}{}",
                    prev.cache_isolation,
                    self.cache_isolation,
                    if auth_sensitive {
                        " on auth-bearing endpoint"
                    } else {
                        ""
                    }
                ),
                previous_state: format!("{:?}", prev.cache_isolation),
                current_state: format!("{:?}", self.cache_isolation),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }

        if prev.vary_auth_cookie_guard && !self.vary_auth_cookie_guard {
            out.push(PostureRegression {
                axis: PostureAxis::CacheBoundary,
                code: "CACHE_VARY_HEADER_STRIPPED".to_owned(),
                severity: if auth_sensitive {
                    FindingSeverity::High
                } else {
                    FindingSeverity::Medium
                },
                summary: "Vary auth/cookie/origin cache partitioning header was stripped"
                    .to_owned(),
                previous_state: "Vary guard active".to_owned(),
                current_state: "Vary guard absent".to_owned(),
                recommended_probe: ProbeAction::HttpFingerprint,
            });
        }

        out
    }
}

// ============================================================================
// BEHAVIORAL DISTRIBUTION DIVERGENCE (JSD, 16-BIN WASSERSTEIN-1, MEDOID SIMHASH)
// ============================================================================

/// Maps a response byte length to its deterministic 16-bin log2 histogram bucket (`0..16`).
#[must_use]
pub fn size_to_bin_index(bytes: u64) -> usize {
    for (idx, &upper) in SIZE_BIN_UPPER_BOUNDS.iter().enumerate() {
        if bytes <= upper {
            return idx;
        }
    }
    RESPONSE_SIZE_BIN_COUNT - 1
}

/// Computes the symmetric bounded **Jensen-Shannon Divergence** `JSD(P || Q) in [0, ln 2]`
/// between two discrete count histograms (using natural logarithm).
///
/// Properties:
/// - `JSD(P, P) == 0.0`
/// - `JSD(P, Q) == JSD(Q, P)`
/// - `0.0 <= JSD(P, Q) <= ln 2`
/// - Returns `0.0` if either histogram is empty or has zero total mass.
#[must_use]
pub fn jensen_shannon_divergence<K: Ord>(
    p_counts: &BTreeMap<K, u64>,
    q_counts: &BTreeMap<K, u64>,
) -> f64 {
    let p_total: u128 = p_counts.values().map(|&c| u128::from(c)).sum();
    let q_total: u128 = q_counts.values().map(|&c| u128::from(c)).sum();
    if p_total == 0 || q_total == 0 {
        return 0.0;
    }
    let p_den = p_total as f64;
    let q_den = q_total as f64;

    let mut sum = 0.0_f64;
    let mut p_iter = p_counts.iter().peekable();
    let mut q_iter = q_counts.iter().peekable();

    while p_iter.peek().is_some() || q_iter.peek().is_some() {
        let (p_val, q_val) = match (p_iter.peek(), q_iter.peek()) {
            (Some(&(pk, &pc)), Some(&(qk, &qc))) => match pk.cmp(qk) {
                std::cmp::Ordering::Less => {
                    p_iter.next();
                    (pc as f64 / p_den, 0.0)
                }
                std::cmp::Ordering::Greater => {
                    q_iter.next();
                    (0.0, qc as f64 / q_den)
                }
                std::cmp::Ordering::Equal => {
                    p_iter.next();
                    q_iter.next();
                    (pc as f64 / p_den, qc as f64 / q_den)
                }
            },
            (Some(&(_, &pc)), None) => {
                p_iter.next();
                (pc as f64 / p_den, 0.0)
            }
            (None, Some(&(_, &qc))) => {
                q_iter.next();
                (0.0, qc as f64 / q_den)
            }
            (None, None) => break,
        };

        let m = 0.5 * (p_val + q_val);
        if m > 0.0 {
            if p_val > 0.0 {
                sum += 0.5 * p_val * (p_val / m).ln();
            }
            if q_val > 0.0 {
                sum += 0.5 * q_val * (q_val / m).ln();
            }
        }
    }

    if sum.is_finite() {
        sum.clamp(0.0, JSD_UPPER_BOUND_LN2)
    } else {
        0.0
    }
}

/// Computes the exact closed-form 16-bin 1D **Wasserstein-1 Earth Mover's Distance**
/// `W_1(F_P, F_Q) in [0.0, 1.0]` over normalized empirical CDFs of response-size bins.
///
/// Properties:
/// - `W_1(P, P) == 0.0`
/// - `W_1(P, Q) == W_1(Q, P)`
/// - `0.0 <= W_1(P, Q) <= 1.0`
/// - Triangle inequality: `W_1(P, R) <= W_1(P, Q) + W_1(Q, R)`
/// - Returns `0.0` if either histogram has zero total mass.
#[must_use]
pub fn wasserstein_1_bins(
    p_bins: &[u64; RESPONSE_SIZE_BIN_COUNT],
    q_bins: &[u64; RESPONSE_SIZE_BIN_COUNT],
) -> f64 {
    let p_total: u128 = p_bins.iter().map(|&c| u128::from(c)).sum();
    let q_total: u128 = q_bins.iter().map(|&c| u128::from(c)).sum();
    if p_total == 0 || q_total == 0 {
        return 0.0;
    }
    let p_den = p_total as f64;
    let q_den = q_total as f64;

    let mut cdf_p = 0.0_f64;
    let mut cdf_q = 0.0_f64;
    let mut l1_sum = 0.0_f64;
    for i in 0..(RESPONSE_SIZE_BIN_COUNT - 1) {
        cdf_p += p_bins[i] as f64 / p_den;
        cdf_q += q_bins[i] as f64 / q_den;
        l1_sum += (cdf_p - cdf_q).abs();
    }

    let emd = l1_sum / (RESPONSE_SIZE_BIN_COUNT - 1) as f64;
    if emd.is_finite() {
        emd.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Computes the exact Hamming-distance medoid over a slice of 64-bit `tag_skeleton_simhash64`
/// fingerprints (`argmin_{h_i} sum_j Hamming(h_i, h_j)`), with deterministic smallest-hash tie-break.
#[must_use]
pub fn simhash_medoid(samples: &[u64]) -> Option<u64> {
    if samples.is_empty() {
        return None;
    }
    let bounded = &samples[..samples.len().min(MAX_POSTURE_HISTORY_PER_ORIGIN)];
    let mut best_hash = bounded[0];
    let mut best_dist = u64::MAX;

    for &cand in bounded {
        let total: u64 = bounded
            .iter()
            .map(|&other| u64::from(hamming_distance(cand, other)))
            .sum();
        if total < best_dist || (total == best_dist && cand < best_hash) {
            best_dist = total;
            best_hash = cand;
        }
    }
    Some(best_hash)
}

/// Compact behavioral response distribution captured over one window for an origin.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ResponseDistribution {
    /// HTTP status code frequency histogram (bounded to [`MAX_TRACKED_HISTOGRAM_BUCKETS`]).
    pub status_histogram: BTreeMap<u16, u64>,
    /// Normalized lowercase MIME type histogram (bounded to [`MAX_TRACKED_HISTOGRAM_BUCKETS`]).
    pub mime_histogram: BTreeMap<String, u64>,
    /// 16-bin log2 response byte-size histogram.
    pub size_bins: [u64; RESPONSE_SIZE_BIN_COUNT],
    /// Medoid [`tag_skeleton_simhash64`] across responses with captured bodies.
    pub simhash_medoid: Option<u64>,
    /// Total response observations summarized by this distribution.
    pub sample_count: u64,
}

impl ResponseDistribution {
    /// Records one passive HTTP response observation into the distribution histograms.
    pub fn observe(&mut self, status_code: u16, media_type: Option<&str>, body_len_bytes: u64) {
        self.sample_count = self.sample_count.saturating_add(1);
        if self.status_histogram.contains_key(&status_code)
            || self.status_histogram.len() < MAX_TRACKED_HISTOGRAM_BUCKETS
        {
            let entry = self.status_histogram.entry(status_code).or_insert(0);
            *entry = entry.saturating_add(1);
        }
        let mime_key = media_type
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| "missing".to_owned(), sanitize_short_token);
        if self.mime_histogram.contains_key(&mime_key)
            || self.mime_histogram.len() < MAX_TRACKED_HISTOGRAM_BUCKETS
        {
            let entry = self.mime_histogram.entry(mime_key).or_insert(0);
            *entry = entry.saturating_add(1);
        }
        let bin = size_to_bin_index(body_len_bytes);
        self.size_bins[bin] = self.size_bins[bin].saturating_add(1);
    }
}

/// Pairwise behavioral distribution divergence metrics between two snapshots.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct DistributionDriftMetrics {
    /// Symmetric Jensen-Shannon Divergence `JSD(P || Q) in [0, ln 2]` on HTTP status codes.
    pub status_jsd: f64,
    /// Symmetric Jensen-Shannon Divergence `JSD(P || Q) in [0, ln 2]` on normalized MIME types.
    pub mime_jsd: f64,
    /// Closed-form 16-bin 1D Wasserstein-1 EMD `W_1(F_P, F_Q) in [0, 1]` on response sizes.
    pub size_wasserstein_1: f64,
    /// Hamming distance (`0..=64`) between previous and current SimHash medoids (when both present).
    pub simhash_medoid_hamming: Option<u32>,
    /// `true` iff any distribution metric exceeded configured drift thresholds.
    pub distribution_drift_detected: bool,
}

// ============================================================================
// PAGE-HINKLEY SEQUENTIAL CHANGE-POINT DETECTOR ("BOILING-FROG" EROSION)
// ============================================================================

/// Configuration for the online Page-Hinkley change-point detector.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PageHinkleyConfig {
    /// Allowable small-noise drift tolerance `delta >= 0.0` (default `0.015`).
    pub delta: f64,
    /// Cumulative change-point threshold `lambda > 0.0` (default `0.25`).
    pub lambda: f64,
    /// Minimum observations required before declaring a boiling-frog change-point (default `5`).
    pub min_observations: u64,
}

impl Default for PageHinkleyConfig {
    fn default() -> Self {
        Self {
            delta: 0.015,
            lambda: 0.25,
            min_observations: 5,
        }
    }
}

impl PageHinkleyConfig {
    /// Returns a strictly finite, bounded copy of this configuration.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            delta: if self.delta.is_finite() {
                self.delta.clamp(0.0, 0.5)
            } else {
                0.015
            },
            lambda: if self.lambda.is_finite() && self.lambda > 0.0 {
                self.lambda.clamp(1e-4, 100.0)
            } else {
                0.25
            },
            min_observations: self.min_observations.clamp(2, 10_000),
        }
    }
}

/// Online Page-Hinkley sequential change-point detector tracking upward shifts in posture
/// weakness `x_t = 1.0 - composite_posture_score_t in [0.0, 1.0]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PageHinkleyDetector {
    cfg: PageHinkleyConfig,
    observations: u64,
    running_mean: f64,
    cumulative_sum: f64,
    min_cumulative_sum: f64,
    baseline_posture_score: Option<f64>,
    last_posture_score: f64,
}

impl Default for PageHinkleyDetector {
    fn default() -> Self {
        Self::new(PageHinkleyConfig::default())
    }
}

impl PageHinkleyDetector {
    /// Initializes a fresh Page-Hinkley detector with sanitized thresholds.
    #[must_use]
    pub fn new(cfg: PageHinkleyConfig) -> Self {
        Self {
            cfg: cfg.sanitized(),
            observations: 0,
            running_mean: 0.0,
            cumulative_sum: 0.0,
            min_cumulative_sum: 0.0,
            baseline_posture_score: None,
            last_posture_score: 1.0,
        }
    }

    /// Updates the detector with a new `composite_posture_score in [0.0, 1.0]` and returns
    /// `true` iff a statistically significant gradual upward shift in weakness ("boiling-frog"
    /// posture erosion) is detected (`PH_t = m_t - M_t > lambda`).
    pub fn update_posture_score(&mut self, composite_posture_score: f64) -> bool {
        let score = sanitize_unit_f64(composite_posture_score);
        let weakness = (1.0 - score).clamp(0.0, 1.0);

        if self.baseline_posture_score.is_none() {
            self.baseline_posture_score = Some(score);
        }
        self.last_posture_score = score;
        self.observations = self.observations.saturating_add(1);

        let n = self.observations as f64;
        self.running_mean += (weakness - self.running_mean) / n;
        if !self.running_mean.is_finite() {
            self.running_mean = weakness;
        }

        self.cumulative_sum += weakness - self.running_mean - self.cfg.delta;
        if !self.cumulative_sum.is_finite() {
            self.cumulative_sum = 0.0;
        }
        if self.cumulative_sum <= self.min_cumulative_sum {
            self.min_cumulative_sum = self.cumulative_sum;
            // Track the pre-drift regime peak posture score at the Page-Hinkley trough `s*`
            // so hardening followed by subsequent erosion accurately reports the pre-erosion baseline.
            let mean_score = (1.0 - self.running_mean).clamp(0.0, 1.0);
            self.baseline_posture_score = Some(score.max(mean_score));
        }

        self.observations >= self.cfg.min_observations && self.ph_statistic() > self.cfg.lambda
    }

    /// Current Page-Hinkley test statistic `PH_t = m_t - min_{s<=t} m_s >= 0.0`.
    #[must_use]
    pub fn ph_statistic(&self) -> f64 {
        let diff = self.cumulative_sum - self.min_cumulative_sum;
        if diff.is_finite() && diff > 0.0 {
            diff
        } else {
            0.0
        }
    }

    /// Total posture observations processed by this detector.
    #[must_use]
    pub const fn observations(&self) -> u64 {
        self.observations
    }

    /// Initial baseline posture score recorded on the first observation.
    #[must_use]
    pub const fn baseline_posture_score(&self) -> Option<f64> {
        self.baseline_posture_score
    }

    /// Configured threshold `lambda`.
    #[must_use]
    pub const fn threshold_lambda(&self) -> f64 {
        self.cfg.lambda
    }

    /// Resets the cumulative sum and baseline after an operator acknowledges a change-point.
    pub fn reset_baseline(&mut self, new_baseline_score: f64) {
        let score = sanitize_unit_f64(new_baseline_score);
        self.observations = 1;
        self.running_mean = (1.0 - score).clamp(0.0, 1.0);
        self.cumulative_sum = 0.0;
        self.min_cumulative_sum = 0.0;
        self.baseline_posture_score = Some(score);
        self.last_posture_score = score;
    }
}

// ============================================================================
// STRUCTURED INPUT / OUTPUT DTOs & UNIFIED POSTURE DRIFT ENGINE
// ============================================================================

/// Passive HTTP/TLS/API metadata input captured from an authorized origin response.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RawCaptureInput {
    /// Owning canonical program identifier (e.g. `"hackerone:acme"`).
    pub program_id: String,
    /// Captured URL or origin (`https://api.acme.example/v1/users`).
    pub origin_url: String,
    /// UNIX capture timestamp in seconds.
    pub captured_at_unix: i64,
    /// HTTP response status code (e.g. `200`, `401`, `403`, `500`).
    pub status_code: u16,
    /// Raw captured response headers `(name, value)` — cookie values are discarded on ingest.
    #[serde(default)]
    pub headers: Vec<(String, String)>,
    /// Optional response body snippet used ONLY for `tag_skeleton_simhash64` and passive
    /// stack-trace marker checks (never stored verbatim).
    #[serde(default)]
    pub body_snippet: Option<String>,
    /// Optional total response body byte length (falls back to `body_snippet.len()`).
    #[serde(default)]
    pub body_len_bytes: Option<u64>,
    /// Optional captured TLS version label (e.g. `"TLSv1.3"`, `"TLSv1.2"`, `"TLSv1.0"`).
    #[serde(default)]
    pub tls_version: Option<String>,
    /// Optional captured TLS cipher suite name.
    #[serde(default)]
    pub tls_cipher_suite: Option<String>,
    /// Optional OpenAPI/GraphQL security scheme count from passive spec metadata.
    #[serde(default)]
    pub openapi_auth_scheme_count: Option<u16>,
    /// `true` when passive capture metadata indicates arbitrary `Origin` reflection.
    #[serde(default)]
    pub origin_reflected: bool,
    /// `true` when endpoint is known to be auth/session-bearing or dynamic.
    #[serde(default)]
    pub is_auth_bearing: bool,
}

/// Complete 6-axis security posture and behavioral distribution snapshot for one origin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostureSnapshot {
    /// Deterministic BLAKE3 snapshot identifier.
    pub snapshot_id: String,
    /// Owning canonical program identifier.
    pub program_id: String,
    /// Canonical normalized origin key (`scheme://host[:port]`).
    pub origin_key: String,
    /// UNIX timestamp (seconds) when this snapshot was captured.
    pub captured_at_unix: i64,
    /// Axis 1: Content-Security-Policy directive lattice state.
    pub csp: CspPosture,
    /// Axis 2: Cross-Origin Resource Sharing policy lattice state.
    pub cors: CorsPosture,
    /// Axis 3: Cookie security-flag lattice state (names & flags ONLY, zero values).
    pub cookies: CookiePosture,
    /// Axis 4: Transport (HSTS/TLS) and framing/cross-origin isolation lattice state.
    pub transport_framing: TransportFramingPosture,
    /// Axis 5: API auth-scheme, debug-header, stack-trace, and MIME exposure lattice state.
    pub api_exposure: ApiExposurePosture,
    /// Axis 6: HTTP cache-boundary isolation lattice state.
    pub cache_boundary: CacheBoundaryPosture,
    /// Response behavioral distribution (status, MIME, 16-bin size CDF, medoid SimHash).
    pub distribution: ResponseDistribution,
    /// Strictly monotone weighted composite posture score across all 6 axes in `[0.0, 1.0]`.
    pub composite_posture_score: f64,
}

impl PostureSnapshot {
    /// Computes the weighted monotone composite posture score across all 6 lattice axes.
    #[must_use]
    pub fn compute_composite_score(
        csp: &CspPosture,
        cors: &CorsPosture,
        cookies: &CookiePosture,
        transport_framing: &TransportFramingPosture,
        api_exposure: &ApiExposurePosture,
        cache_boundary: &CacheBoundaryPosture,
    ) -> f64 {
        let score = 0.20 * csp.strength_score()
            + 0.18 * cors.strength_score()
            + 0.18 * cookies.strength_score()
            + 0.18 * transport_framing.strength_score()
            + 0.14 * api_exposure.strength_score()
            + 0.12 * cache_boundary.strength_score();
        sanitize_unit_f64(score)
    }

    /// Compares `self` (current) against `prev` (baseline) in the 6-axis product lattice.
    #[must_use]
    pub fn lattice_cmp(&self, prev: &Self) -> LatticeOrder {
        self.csp
            .lattice_cmp(&prev.csp)
            .combine(self.cors.lattice_cmp(&prev.cors))
            .combine(self.cookies.lattice_cmp(&prev.cookies))
            .combine(self.transport_framing.lattice_cmp(&prev.transport_framing))
            .combine(self.api_exposure.lattice_cmp(&prev.api_exposure))
            .combine(self.cache_boundary.lattice_cmp(&prev.cache_boundary))
    }

    /// Recomputes and refreshes `composite_posture_score` and `snapshot_id` after field edits.
    #[must_use]
    pub fn recompute_score_and_id(mut self) -> Self {
        self.csp = self.csp.normalized();
        self.cors = self.cors.normalized();
        self.transport_framing = self.transport_framing.normalized();
        self.api_exposure = self.api_exposure.normalized();
        self.composite_posture_score = Self::compute_composite_score(
            &self.csp,
            &self.cors,
            &self.cookies,
            &self.transport_framing,
            &self.api_exposure,
            &self.cache_boundary,
        );
        self.snapshot_id = compute_snapshot_id(
            &self.program_id,
            &self.origin_key,
            self.captured_at_unix,
            self.composite_posture_score,
            self.distribution.sample_count,
        );
        self
    }

    /// Builds a [`PostureSnapshot`] from a single passive [`RawCaptureInput`].
    #[must_use]
    pub fn from_capture(input: &RawCaptureInput) -> Self {
        Self::from_captures(
            &input.program_id,
            &input.origin_url,
            input.captured_at_unix,
            std::slice::from_ref(input),
        )
    }

    /// Builds a [`PostureSnapshot`] aggregating one or more passive captures for an origin.
    ///
    /// Security headers and lattice axes reflect the latest capture in `captures` (while cookies
    /// merge across captures so all observed cookie names are tracked), and `distribution`
    /// aggregates status, MIME, 16-bin size histograms, and exact medoid `tag_skeleton_simhash64`.
    #[must_use]
    pub fn from_captures(
        program_id: &str,
        origin_url: &str,
        captured_at_unix: i64,
        captures: &[RawCaptureInput],
    ) -> Self {
        let origin_key = canonicalize_origin_key(origin_url);
        let mut distribution = ResponseDistribution::default();
        let mut simhashes: Vec<u64> = Vec::new();

        let mut all_set_cookies: Vec<&str> = Vec::new();
        let mut latest_csp: Vec<&str> = Vec::new();
        let mut latest_acao: Vec<&str> = Vec::new();
        let mut latest_acac_true = false;
        let mut latest_vary: BTreeSet<String> = BTreeSet::new();
        let mut latest_hsts: Option<&str> = None;
        let mut latest_xfo_values: Vec<&str> = Vec::new();
        let mut latest_coop: Option<&str> = None;
        let mut latest_coep: Option<&str> = None;
        let mut latest_corp: Option<&str> = None;
        let mut latest_xcto_values: Vec<&str> = Vec::new();
        let mut latest_cache_controls: Vec<&str> = Vec::new();
        let mut latest_pragma_no_cache = false;
        let mut latest_content_type: Option<String> = None;
        let mut any_debug_headers = false;
        let mut any_server_tech = false;
        let mut any_stack_trace = false;
        let mut latest_tls_tier = TlsVersionTier::PlaintextOrUnknown;
        let mut latest_openapi_schemes: u16 = 0;
        let mut latest_origin_reflected = false;
        let mut any_auth_bearing = false;

        let last_idx = captures.len().saturating_sub(1);
        for (idx, cap) in captures.iter().enumerate() {
            let is_latest = idx == last_idx;
            let mut cap_media_type: Option<String> = None;

            for (raw_name, raw_val) in &cap.headers {
                let name = raw_name.trim();
                let val = raw_val.trim();

                if name.eq_ignore_ascii_case("set-cookie") {
                    all_set_cookies.push(val);
                    continue;
                }
                if name.eq_ignore_ascii_case("content-type") {
                    let mt = parse_media_type(val);
                    if cap_media_type.is_none() {
                        cap_media_type = mt.clone();
                    }
                    if is_latest {
                        latest_content_type = mt;
                    }
                }
                if is_debug_or_internal_header(name) {
                    any_debug_headers = true;
                }
                if is_server_tech_header(name, val) {
                    any_server_tech = true;
                }

                if !is_latest {
                    continue;
                }
                if name.eq_ignore_ascii_case("content-security-policy") {
                    latest_csp.push(val);
                } else if name.eq_ignore_ascii_case("access-control-allow-origin") {
                    latest_acao.push(val);
                } else if name.eq_ignore_ascii_case("access-control-allow-credentials")
                    && val.eq_ignore_ascii_case("true")
                {
                    latest_acac_true = true;
                } else if name.eq_ignore_ascii_case("vary") {
                    for tok in val.split(',') {
                        let t = tok.trim().to_ascii_lowercase();
                        if !t.is_empty() {
                            latest_vary.insert(t);
                        }
                    }
                } else if name.eq_ignore_ascii_case("strict-transport-security") {
                    // RFC 6797 §8.1: UA MUST process only the first STS header field.
                    if latest_hsts.is_none() {
                        latest_hsts = Some(val);
                    }
                } else if name.eq_ignore_ascii_case("x-frame-options") {
                    latest_xfo_values.push(val);
                } else if name.eq_ignore_ascii_case("cross-origin-opener-policy") {
                    latest_coop = Some(val);
                } else if name.eq_ignore_ascii_case("cross-origin-embedder-policy") {
                    latest_coep = Some(val);
                } else if name.eq_ignore_ascii_case("cross-origin-resource-policy") {
                    latest_corp = Some(val);
                } else if name.eq_ignore_ascii_case("x-content-type-options") {
                    latest_xcto_values.push(val);
                } else if name.eq_ignore_ascii_case("cache-control") {
                    latest_cache_controls.push(val);
                } else if name.eq_ignore_ascii_case("pragma")
                    && val.to_ascii_lowercase().contains("no-cache")
                {
                    latest_pragma_no_cache = true;
                }
            }

            if let Some(body) = cap.body_snippet.as_deref() {
                if contains_stack_trace_marker(body) {
                    any_stack_trace = true;
                }
                if simhashes.len() < MAX_POSTURE_HISTORY_PER_ORIGIN {
                    simhashes.push(tag_skeleton_simhash64(body));
                }
            }

            let body_len = cap
                .body_len_bytes
                .unwrap_or_else(|| cap.body_snippet.as_ref().map_or(0, |b| b.len() as u64));
            distribution.observe(cap.status_code, cap_media_type.as_deref(), body_len);

            if cap.is_auth_bearing {
                any_auth_bearing = true;
            }
            if is_latest {
                latest_tls_tier = TlsVersionTier::from_metadata(
                    cap.tls_version.as_deref(),
                    cap.tls_cipher_suite.as_deref(),
                );
                latest_openapi_schemes = cap
                    .openapi_auth_scheme_count
                    .unwrap_or(0)
                    .min(MAX_LATTICE_AUTH_SCHEMES);
                latest_origin_reflected = cap.origin_reflected;
            }
        }

        distribution.simhash_medoid = simhash_medoid(&simhashes);

        let csp = CspPosture::from_headers(&latest_csp);
        let cors = CorsPosture::from_headers(
            &latest_acao,
            latest_acac_true,
            latest_vary.contains("origin") || latest_vary.contains("*"),
            latest_origin_reflected,
        );
        let cookies = CookiePosture::from_set_cookie_headers(&all_set_cookies);

        // RFC 6797 §8.1: ignore Strict-Transport-Security over non-secure HTTP origins.
        let (hsts_tier, hsts_max_age_secs) = if origin_key.starts_with("http://") {
            (HstsStrength::Missing, 0)
        } else {
            latest_hsts.map_or((HstsStrength::Missing, 0), parse_hsts)
        };
        let xfo_tier = parse_xfo_headers(&latest_xfo_values);
        let latest_nosniff = parse_xcto_nosniff(&latest_xcto_values);
        let coop_tier = match latest_coop.map(|v| strip_sf_parameters(v).to_ascii_lowercase()) {
            Some(v) if v == "same-origin" => CoopStrength::SameOrigin,
            Some(v) if v == "same-origin-allow-popups" => CoopStrength::SameOriginAllowPopups,
            _ => CoopStrength::UnsafeNoneOrMissing,
        };
        let coep_tier = match latest_coep.map(|v| strip_sf_parameters(v).to_ascii_lowercase()) {
            Some(v) if v == "require-corp" => CoepStrength::RequireCorp,
            Some(v) if v == "credentialless" => CoepStrength::Credentialless,
            _ => CoepStrength::UnsafeNoneOrMissing,
        };
        let corp_tier = match latest_corp.map(|v| strip_sf_parameters(v).to_ascii_lowercase()) {
            Some(v) if v == "same-origin" => CorpStrength::SameOrigin,
            Some(v) if v == "same-site" => CorpStrength::SameSite,
            Some(v) if v == "cross-origin" => CorpStrength::CrossOrigin,
            _ => CorpStrength::Missing,
        };
        let transport_framing = TransportFramingPosture {
            hsts_tier,
            hsts_max_age_secs,
            xfo_tier,
            coop_tier,
            coep_tier,
            corp_tier,
            nosniff: latest_nosniff,
            tls_version: latest_tls_tier,
        }
        .normalized();

        let api_exposure = ApiExposurePosture {
            openapi_auth_scheme_count: latest_openapi_schemes,
            no_debug_headers: !any_debug_headers,
            no_stack_trace_leak: !any_stack_trace,
            no_server_tech_disclosure: !any_server_tech,
            mime_safety: MimeSafetyTier::from_media_type(latest_content_type.as_deref()),
        }
        .normalized();

        let cache_boundary = CacheBoundaryPosture::from_headers(
            &latest_cache_controls,
            latest_pragma_no_cache,
            &latest_vary,
            any_auth_bearing,
        );

        let composite_posture_score = Self::compute_composite_score(
            &csp,
            &cors,
            &cookies,
            &transport_framing,
            &api_exposure,
            &cache_boundary,
        );
        let snapshot_id = compute_snapshot_id(
            program_id,
            &origin_key,
            captured_at_unix,
            composite_posture_score,
            distribution.sample_count,
        );

        Self {
            snapshot_id,
            program_id: program_id.trim().to_owned(),
            origin_key,
            captured_at_unix,
            csp,
            cors,
            cookies,
            transport_framing,
            api_exposure,
            cache_boundary,
            distribution,
            composite_posture_score,
        }
    }
}

/// One proven security-posture relaxation detected along a lattice coordinate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostureRegression {
    /// Security-posture lattice axis (`1..=6`).
    pub axis: PostureAxis,
    /// Stable machine-readable regression code (e.g. `"CSP_UNSAFE_INLINE_ADDED"`).
    pub code: String,
    /// Severity tier of this regression.
    pub severity: FindingSeverity,
    /// Human-readable redacted explanation.
    pub summary: String,
    /// Previous baseline lattice state description.
    pub previous_state: String,
    /// New regressed lattice state description.
    pub current_state: String,
    /// Recommended follow-up [`ProbeAction`].
    pub recommended_probe: ProbeAction,
}

/// Alert emitted when [`PageHinkleyDetector`] detects gradual multi-deploy posture erosion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoilingFrogAlert {
    /// Owning program identifier.
    pub program_id: String,
    /// Canonical origin key (`scheme://host[:port]`).
    pub origin_key: String,
    /// Current Page-Hinkley statistic `PH_t > threshold_lambda`.
    pub ph_statistic: f64,
    /// Configured detection threshold `lambda`.
    pub threshold_lambda: f64,
    /// Total observations accumulated since baseline.
    pub observations: u64,
    /// Initial baseline composite posture score in `[0.0, 1.0]`.
    pub baseline_posture_score: f64,
    /// Current composite posture score in `[0.0, 1.0]`.
    pub current_posture_score: f64,
    /// Net cumulative erosion `max(0.0, baseline_posture_score - current_posture_score)`.
    pub cumulative_erosion: f64,
    /// Alert severity tier.
    pub severity: FindingSeverity,
    /// Human-readable summary of gradual erosion.
    pub summary: String,
}

/// Full regression and behavioral drift report produced by [`PostureDriftEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostureRegressionReport {
    /// Owning program identifier.
    pub program_id: String,
    /// Canonical origin key (`scheme://host[:port]`).
    pub origin_key: String,
    /// Previous baseline snapshot ID (`None` on cold-start first observation).
    pub previous_snapshot_id: Option<String>,
    /// Current snapshot ID.
    pub current_snapshot_id: String,
    /// UNIX capture timestamp (seconds).
    pub captured_at_unix: i64,
    /// Overall 6-axis partial-order relation of `current` vs `previous`.
    pub lattice_order: LatticeOrder,
    /// Baseline composite posture score (`== current_posture_score` on first snapshot).
    pub previous_posture_score: f64,
    /// Current composite posture score in `[0.0, 1.0]`.
    pub current_posture_score: f64,
    /// Ordered list of proven per-coordinate security regressions.
    pub regressions: Vec<PostureRegression>,
    /// Behavioral response distribution divergence metrics (`JSD`, `W_1`, SimHash Hamming).
    pub distribution_drift: DistributionDriftMetrics,
    /// Optional Page-Hinkley slow-drift "boiling-frog" erosion alert.
    pub boiling_frog_alert: Option<BoilingFrogAlert>,
    /// Deduplicated, priority-ordered [`ProbeAction`] recommendations.
    pub recommended_probes: Vec<ProbeAction>,
    /// Fast-track [`DeltaEvent`]s ready for `CausalDeltaRouter` ingestion.
    pub delta_events: Vec<DeltaEvent>,
}

impl PostureRegressionReport {
    /// Returns `true` if any lattice regression, distribution drift, or boiling-frog alert fired.
    #[must_use]
    pub fn has_signal(&self) -> bool {
        !self.regressions.is_empty()
            || self.distribution_drift.distribution_drift_detected
            || self.boiling_frog_alert.is_some()
    }
}

/// Configuration thresholds for [`PostureDriftEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PostureDriftConfig {
    /// Threshold on HTTP status Jensen-Shannon Divergence `JSD in [0, ln 2]` (default `0.15`).
    pub status_jsd_threshold: f64,
    /// Threshold on MIME Jensen-Shannon Divergence `JSD in [0, ln 2]` (default `0.15`).
    pub mime_jsd_threshold: f64,
    /// Threshold on 16-bin 1D Wasserstein-1 EMD `W_1 in [0, 1]` (default `0.18`).
    pub size_wasserstein_threshold: f64,
    /// Threshold on SimHash medoid Hamming distance `0..=64` (default `12`).
    pub simhash_hamming_threshold: u32,
    /// Online Page-Hinkley slow-drift configuration.
    pub page_hinkley: PageHinkleyConfig,
}

impl Default for PostureDriftConfig {
    fn default() -> Self {
        Self {
            status_jsd_threshold: 0.15,
            mime_jsd_threshold: 0.15,
            size_wasserstein_threshold: 0.18,
            simhash_hamming_threshold: 12,
            page_hinkley: PageHinkleyConfig::default(),
        }
    }
}

impl PostureDriftConfig {
    /// Returns a strictly finite, bounded copy of this configuration.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            status_jsd_threshold: if self.status_jsd_threshold.is_finite() {
                self.status_jsd_threshold.clamp(0.01, JSD_UPPER_BOUND_LN2)
            } else {
                0.15
            },
            mime_jsd_threshold: if self.mime_jsd_threshold.is_finite() {
                self.mime_jsd_threshold.clamp(0.01, JSD_UPPER_BOUND_LN2)
            } else {
                0.15
            },
            size_wasserstein_threshold: if self.size_wasserstein_threshold.is_finite() {
                self.size_wasserstein_threshold.clamp(0.01, 1.0)
            } else {
                0.18
            },
            simhash_hamming_threshold: self.simhash_hamming_threshold.clamp(1, 64),
            page_hinkley: self.page_hinkley.sanitized(),
        }
    }
}

/// Compact summary exported to `ControlPlaneSnapshot`, CLI `lodestone drift`, MCP, TUI & Web UI.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PostureDriftSummary {
    /// Total tracked `(program_id, origin_key)` origins.
    pub tracked_origins: usize,
    /// Total snapshots ingested across all origins.
    pub total_snapshots_ingested: u64,
    /// Total individual lattice regressions observed.
    pub total_regressions_detected: u64,
    /// Total distribution drift events detected.
    pub total_distribution_drifts: u64,
    /// Total Page-Hinkley boiling-frog alerts fired.
    pub total_boiling_frog_alerts: u64,
    /// Most recent regression/drift reports (bounded to `<= 25`).
    pub recent_reports: Vec<PostureRegressionReport>,
}

#[derive(Debug, Clone)]
struct OriginPostureSeries {
    latest: Option<PostureSnapshot>,
    detector: PageHinkleyDetector,
}

/// Stateful, bounded passive security-posture regression & behavioral drift engine.
#[derive(Debug, Clone)]
pub struct PostureDriftEngine {
    cfg: PostureDriftConfig,
    series: BTreeMap<(String, String), OriginPostureSeries>,
    origin_order: VecDeque<(String, String)>,
    recent_reports: VecDeque<PostureRegressionReport>,
    total_snapshots_ingested: u64,
    total_regressions_detected: u64,
    total_distribution_drifts: u64,
    total_boiling_frog_alerts: u64,
}

impl Default for PostureDriftEngine {
    fn default() -> Self {
        Self::new(PostureDriftConfig::default())
    }
}

impl PostureDriftEngine {
    /// Creates a new [`PostureDriftEngine`] with sanitized thresholds.
    #[must_use]
    pub fn new(config: PostureDriftConfig) -> Self {
        Self {
            cfg: config.sanitized(),
            series: BTreeMap::new(),
            origin_order: VecDeque::new(),
            recent_reports: VecDeque::new(),
            total_snapshots_ingested: 0,
            total_regressions_detected: 0,
            total_distribution_drifts: 0,
            total_boiling_frog_alerts: 0,
        }
    }

    /// Borrows the sanitized [`PostureDriftConfig`].
    #[must_use]
    pub const fn config(&self) -> &PostureDriftConfig {
        &self.cfg
    }

    /// Parses and ingests a single passive [`RawCaptureInput`].
    pub fn ingest_capture(&mut self, input: &RawCaptureInput) -> PostureRegressionReport {
        let snapshot = PostureSnapshot::from_capture(input);
        self.ingest_snapshot(snapshot)
    }

    /// Ingests a canonical [`PostureSnapshot`], comparing it against the previous baseline for
    /// `(program_id, origin_key)` and updating the per-origin Page-Hinkley slow-drift detector.
    pub fn ingest_snapshot(&mut self, snapshot: PostureSnapshot) -> PostureRegressionReport {
        let normalized = snapshot.recompute_score_and_id();
        self.total_snapshots_ingested = self.total_snapshots_ingested.saturating_add(1);

        let key = (normalized.program_id.clone(), normalized.origin_key.clone());
        if !self.series.contains_key(&key) {
            while self.series.len() >= MAX_TRACKED_ORIGINS {
                if let Some(evicted) = self.origin_order.pop_front() {
                    self.series.remove(&evicted);
                } else {
                    break;
                }
            }
            self.origin_order.push_back(key.clone());
        }

        let cfg_ph = self.cfg.page_hinkley;
        let mut report = if let Some(prev) = self.series.get(&key).and_then(|s| s.latest.as_ref()) {
            self.compare_snapshots(prev, &normalized)
        } else {
            PostureRegressionReport {
                program_id: normalized.program_id.clone(),
                origin_key: normalized.origin_key.clone(),
                previous_snapshot_id: None,
                current_snapshot_id: normalized.snapshot_id.clone(),
                captured_at_unix: normalized.captured_at_unix,
                lattice_order: LatticeOrder::Equal,
                previous_posture_score: normalized.composite_posture_score,
                current_posture_score: normalized.composite_posture_score,
                regressions: Vec::new(),
                distribution_drift: DistributionDriftMetrics::default(),
                boiling_frog_alert: None,
                recommended_probes: Vec::new(),
                delta_events: Vec::new(),
            }
        };

        let entry = self
            .series
            .entry(key)
            .or_insert_with(|| OriginPostureSeries {
                latest: None,
                detector: PageHinkleyDetector::new(cfg_ph),
            });
        entry.latest = Some(normalized.clone());

        let triggered_ph = entry
            .detector
            .update_posture_score(normalized.composite_posture_score);
        if triggered_ph {
            let baseline = entry
                .detector
                .baseline_posture_score()
                .unwrap_or(normalized.composite_posture_score);
            let erosion = (baseline - normalized.composite_posture_score).max(0.0);
            let ph_stat = entry.detector.ph_statistic();
            let threshold_lambda = entry.detector.threshold_lambda();
            let obs_count = entry.detector.observations();
            // Reset detector baseline after change-point so recovery or steady state cannot
            // emit phantom or duplicate alerts on subsequent polls.
            entry
                .detector
                .reset_baseline(normalized.composite_posture_score);
            if erosion > 0.0 {
                let alert = BoilingFrogAlert {
                    program_id: normalized.program_id.clone(),
                    origin_key: normalized.origin_key.clone(),
                    ph_statistic: ph_stat,
                    threshold_lambda,
                    observations: obs_count,
                    baseline_posture_score: baseline,
                    current_posture_score: normalized.composite_posture_score,
                    cumulative_erosion: erosion,
                    severity: if erosion >= 0.25 {
                        FindingSeverity::High
                    } else {
                        FindingSeverity::Medium
                    },
                    summary: format!(
                        "Gradual multi-deploy posture erosion detected on {} (score {:.2} -> {:.2}, PH={:.3} > {:.3})",
                        normalized.origin_key,
                        baseline,
                        normalized.composite_posture_score,
                        ph_stat,
                        threshold_lambda
                    ),
                };
                report.boiling_frog_alert = Some(alert);
                if !report
                    .recommended_probes
                    .contains(&ProbeAction::HttpFingerprint)
                {
                    report.recommended_probes.push(ProbeAction::HttpFingerprint);
                }
                report.delta_events.push(DeltaEvent {
                    event_id: format!(
                        "evt_{}",
                        &blake3_hex(
                            format!(
                                "posture_boiling_frog:{}:{}:{}",
                                normalized.program_id,
                                normalized.origin_key,
                                normalized.snapshot_id
                            )
                            .as_bytes()
                        )[..24]
                    ),
                    program_id: normalized.program_id.clone(),
                    kind: DeltaEventKind::TlsOrHttpFpChanged,
                    canonical_key: normalized.origin_key.clone(),
                    detail_json: serde_json::json!({
                        "source": "posture_drift_page_hinkley",
                        "ph_statistic": ph_stat,
                        "baseline_score": baseline,
                        "current_score": normalized.composite_posture_score,
                    })
                    .to_string(),
                    detected_at_unix: normalized.captured_at_unix,
                });
                self.total_boiling_frog_alerts = self.total_boiling_frog_alerts.saturating_add(1);
            }
        }

        if !report.regressions.is_empty() {
            self.total_regressions_detected = self
                .total_regressions_detected
                .saturating_add(report.regressions.len() as u64);
        }
        if report.distribution_drift.distribution_drift_detected {
            self.total_distribution_drifts = self.total_distribution_drifts.saturating_add(1);
        }

        if report.has_signal() {
            if self.recent_reports.len() >= 64 {
                self.recent_reports.pop_front();
            }
            self.recent_reports.push_back(report.clone());
        }

        report
    }

    /// Pure stateless comparison of `curr` against `prev` across all 6 lattice axes and
    /// behavioral response distributions.
    #[must_use]
    pub fn compare_snapshots(
        &self,
        prev: &PostureSnapshot,
        curr: &PostureSnapshot,
    ) -> PostureRegressionReport {
        let lattice_order = curr.lattice_cmp(prev);

        let mut regressions = Vec::new();
        regressions.extend(curr.csp.regressions_from(&prev.csp));
        regressions.extend(curr.cors.regressions_from(&prev.cors));
        regressions.extend(curr.cookies.regressions_from(&prev.cookies));
        regressions.extend(
            curr.transport_framing
                .regressions_from(&prev.transport_framing),
        );
        regressions.extend(curr.api_exposure.regressions_from(&prev.api_exposure));
        regressions.extend(curr.cache_boundary.regressions_from(&prev.cache_boundary));

        // Sort highest severity first, then axis and code deterministically.
        regressions.sort_by(|a, b| {
            b.severity
                .cmp(&a.severity)
                .then_with(|| a.axis.cmp(&b.axis))
                .then_with(|| a.code.cmp(&b.code))
        });

        let status_jsd = jensen_shannon_divergence(
            &prev.distribution.status_histogram,
            &curr.distribution.status_histogram,
        );
        let mime_jsd = jensen_shannon_divergence(
            &prev.distribution.mime_histogram,
            &curr.distribution.mime_histogram,
        );
        let size_wasserstein_1 =
            wasserstein_1_bins(&prev.distribution.size_bins, &curr.distribution.size_bins);
        let simhash_medoid_hamming = match (
            prev.distribution.simhash_medoid,
            curr.distribution.simhash_medoid,
        ) {
            (Some(a), Some(b)) => Some(hamming_distance(a, b)),
            _ => None,
        };

        let distribution_drift_detected = status_jsd >= self.cfg.status_jsd_threshold
            || mime_jsd >= self.cfg.mime_jsd_threshold
            || size_wasserstein_1 >= self.cfg.size_wasserstein_threshold
            || simhash_medoid_hamming.is_some_and(|d| d >= self.cfg.simhash_hamming_threshold);

        let distribution_drift = DistributionDriftMetrics {
            status_jsd,
            mime_jsd,
            size_wasserstein_1,
            simhash_medoid_hamming,
            distribution_drift_detected,
        };

        let mut recommended_probes = Vec::new();
        for reg in &regressions {
            if !recommended_probes.contains(&reg.recommended_probe) {
                recommended_probes.push(reg.recommended_probe);
            }
        }
        if distribution_drift_detected
            && !recommended_probes.contains(&ProbeAction::HttpFingerprint)
        {
            recommended_probes.push(ProbeAction::HttpFingerprint);
        }

        let mut delta_events = Vec::new();
        if !regressions.is_empty() {
            let has_auth_drop = regressions
                .iter()
                .any(|r| r.code == "OPENAPI_AUTH_SCHEMES_DROPPED");
            let kind = if has_auth_drop {
                DeltaEventKind::AuthSchemeRemoved
            } else {
                DeltaEventKind::TlsOrHttpFpChanged
            };
            let codes: Vec<&str> = regressions.iter().map(|r| r.code.as_str()).collect();
            delta_events.push(DeltaEvent {
                event_id: format!(
                    "evt_{}",
                    &blake3_hex(
                        format!(
                            "posture_reg:{}:{}:{}:{}",
                            curr.program_id, curr.origin_key, prev.snapshot_id, curr.snapshot_id
                        )
                        .as_bytes()
                    )[..24]
                ),
                program_id: curr.program_id.clone(),
                kind,
                canonical_key: curr.origin_key.clone(),
                detail_json: serde_json::json!({
                    "source": "posture_drift_lattice",
                    "lattice_order": lattice_order,
                    "regression_count": regressions.len(),
                    "codes": codes,
                    "previous_score": prev.composite_posture_score,
                    "current_score": curr.composite_posture_score,
                })
                .to_string(),
                detected_at_unix: curr.captured_at_unix,
            });
        } else if distribution_drift_detected {
            let kind = if status_jsd >= self.cfg.status_jsd_threshold {
                DeltaEventKind::StatusFlipOrPortOpened
            } else {
                DeltaEventKind::TlsOrHttpFpChanged
            };
            delta_events.push(DeltaEvent {
                event_id: format!(
                    "evt_{}",
                    &blake3_hex(
                        format!(
                            "posture_dist:{}:{}:{}:{}",
                            curr.program_id, curr.origin_key, prev.snapshot_id, curr.snapshot_id
                        )
                        .as_bytes()
                    )[..24]
                ),
                program_id: curr.program_id.clone(),
                kind,
                canonical_key: curr.origin_key.clone(),
                detail_json: serde_json::json!({
                    "source": "posture_drift_distribution",
                    "status_jsd": status_jsd,
                    "mime_jsd": mime_jsd,
                    "size_wasserstein_1": size_wasserstein_1,
                    "simhash_medoid_hamming": simhash_medoid_hamming,
                })
                .to_string(),
                detected_at_unix: curr.captured_at_unix,
            });
        }

        PostureRegressionReport {
            program_id: curr.program_id.clone(),
            origin_key: curr.origin_key.clone(),
            previous_snapshot_id: Some(prev.snapshot_id.clone()),
            current_snapshot_id: curr.snapshot_id.clone(),
            captured_at_unix: curr.captured_at_unix,
            lattice_order,
            previous_posture_score: prev.composite_posture_score,
            current_posture_score: curr.composite_posture_score,
            regressions,
            distribution_drift,
            boiling_frog_alert: None,
            recommended_probes,
            delta_events,
        }
    }

    /// Returns the most recent [`PostureSnapshot`] recorded for `(program_id, origin_key)`.
    #[must_use]
    pub fn latest_snapshot(&self, program_id: &str, origin_url: &str) -> Option<&PostureSnapshot> {
        let origin_key = canonicalize_origin_key(origin_url);
        self.series
            .get(&(program_id.trim().to_owned(), origin_key))
            .and_then(|s| s.latest.as_ref())
    }

    /// Returns recent signal-bearing [`PostureRegressionReport`]s (newest first), optionally
    /// filtered by `program_id`.
    #[must_use]
    pub fn recent_reports(
        &self,
        program_id: Option<&str>,
        limit: usize,
    ) -> Vec<PostureRegressionReport> {
        self.recent_reports
            .iter()
            .rev()
            .filter(|r| program_id.is_none_or(|pid| r.program_id == pid))
            .take(limit)
            .cloned()
            .collect()
    }

    /// Exports a compact [`PostureDriftSummary`] ready for control-plane views, CLI, and MCP.
    #[must_use]
    pub fn summary(&self) -> PostureDriftSummary {
        PostureDriftSummary {
            tracked_origins: self.series.len(),
            total_snapshots_ingested: self.total_snapshots_ingested,
            total_regressions_detected: self.total_regressions_detected,
            total_distribution_drifts: self.total_distribution_drifts,
            total_boiling_frog_alerts: self.total_boiling_frog_alerts,
            recent_reports: self.recent_reports(None, 25),
        }
    }
}

// ============================================================================
// INTERNAL SANITIZATION & PARSING HELPERS
// ============================================================================

/// Parses RFC 9111 §1.2.2 non-negative ASCII delta-seconds, saturating `u64` positive overflow
/// to `u64::MAX` instead of failing open as missing/zero.
fn parse_delta_seconds_saturated(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    let digits = if let Some(inner) = trimmed.strip_prefix('"') {
        inner.strip_suffix('"')?
    } else if trimmed.ends_with('"') {
        return None;
    } else {
        trimmed
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(digits.parse::<u64>().unwrap_or(u64::MAX))
}

fn canonicalize_origin_key(origin_url: &str) -> String {
    let trimmed = origin_url.trim();
    if let Ok(parsed) = Url::parse(trimmed) {
        let scheme = parsed.scheme().to_ascii_lowercase();
        if let Some(host) = parsed.host_str() {
            let host_norm = host.trim_end_matches('.').to_ascii_lowercase();
            return match parsed.port() {
                Some(port) => format!("{scheme}://{host_norm}:{port}"),
                None => format!("{scheme}://{host_norm}"),
            };
        }
    }
    // Schemeless/hostless fallback: strip query/fragment and any `userinfo@` authority prefix,
    // scrub via `SecretRedactor` BEFORE lowercasing (preserving case-sensitive AWS/GCP/token
    // patterns), then normalize.
    let without_qf = trimmed.split(['?', '#']).next().unwrap_or("");
    let without_userinfo = match without_qf.split_once('/') {
        Some((authority, rest)) => {
            let clean_auth = authority.rsplit('@').next().unwrap_or(authority);
            format!("{clean_auth}/{rest}")
        }
        None => without_qf
            .rsplit('@')
            .next()
            .unwrap_or(without_qf)
            .to_owned(),
    };
    let scrubbed = SecretRedactor::new().scrub(&without_userinfo);
    sanitize_short_token(&scrubbed.to_ascii_lowercase())
}

fn parse_media_type(content_type: &str) -> Option<String> {
    let main = content_type.split(';').next()?.trim().to_ascii_lowercase();
    if main.is_empty() {
        None
    } else {
        Some(sanitize_short_token(&main))
    }
}

fn is_debug_or_internal_header(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("x-debug")
        || lower.starts_with("x-internal-")
        || matches!(
            lower.as_str(),
            "x-stack-trace"
                | "x-error-detail"
                | "x-exception"
                | "x-backend-server"
                | "x-upstream-host"
                | "x-symfony-profiler"
                | "x-clockwork-id"
                | "x-miniprofiler-ids"
        )
}

fn is_server_tech_header(name: &str, val: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "x-powered-by" | "x-aspnet-version" | "x-aspnetmvc-version" | "x-generator"
    ) {
        return !val.is_empty();
    }
    if lower == "server" {
        // Flag verbose versioned Server banners (e.g. `Apache/2.4.57 (Ubuntu)` or `nginx/1.18.0`),
        // not generic opaque CDN tokens like `cloudflare`.
        return val.contains('/') && val.bytes().any(|b| b.is_ascii_digit());
    }
    false
}

fn sanitize_unit_f64(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn sanitize_short_token(raw: &str) -> String {
    raw.chars()
        .filter(|c| !c.is_control())
        .take(MAX_SANITIZED_TOKEN_CHARS)
        .collect::<String>()
        .trim()
        .to_owned()
}

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn compute_snapshot_id(
    program_id: &str,
    origin_key: &str,
    captured_at_unix: i64,
    score: f64,
    samples: u64,
) -> String {
    let material = format!(
        "posture_snap:{}:{}:{}:{:.6}:{}",
        program_id.trim(),
        origin_key,
        captured_at_unix,
        score,
        samples
    );
    format!("psnap_{}", &blake3_hex(material.as_bytes())[..20])
}

// ============================================================================
// UNIT & PROPERTY-BASED ALGEBRAIC PROOFS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn strong_capture() -> RawCaptureInput {
        RawCaptureInput {
            program_id: "hackerone:acme".to_owned(),
            origin_url: "https://api.acme.example/v1/orders".to_owned(),
            captured_at_unix: 1_750_000_000,
            status_code: 200,
            headers: vec![
                (
                    "Content-Security-Policy".to_owned(),
                    "default-src 'none'; script-src 'strict-dynamic' 'nonce-abc123'; frame-ancestors 'none'; object-src 'none'".to_owned(),
                ),
                (
                    "Strict-Transport-Security".to_owned(),
                    "max-age=63072000; includeSubDomains; preload".to_owned(),
                ),
                ("X-Frame-Options".to_owned(), "DENY".to_owned()),
                ("Cross-Origin-Opener-Policy".to_owned(), "same-origin".to_owned()),
                ("Cross-Origin-Embedder-Policy".to_owned(), "require-corp".to_owned()),
                ("Cross-Origin-Resource-Policy".to_owned(), "same-origin".to_owned()),
                ("X-Content-Type-Options".to_owned(), "nosniff".to_owned()),
                ("Content-Type".to_owned(), "application/json; charset=utf-8".to_owned()),
                ("Cache-Control".to_owned(), "private, no-store".to_owned()),
                ("Vary".to_owned(), "Authorization, Origin".to_owned()),
                (
                    "Set-Cookie".to_owned(),
                    "session_id=SUPER_LIVE_SECRET_TOKEN_999999; HttpOnly; Secure; SameSite=Strict"
                        .to_owned(),
                ),
            ],
            body_snippet: Some(r#"{"orders":[{"id":1}]}"#.to_owned()),
            body_len_bytes: Some(512),
            tls_version: Some("TLSv1.3".to_owned()),
            tls_cipher_suite: Some("TLS_AES_256_GCM_SHA384".to_owned()),
            openapi_auth_scheme_count: Some(2),
            origin_reflected: false,
            is_auth_bearing: true,
        }
    }

    #[test]
    fn cookie_parser_never_retains_raw_cookie_values_and_scrubs_names() {
        let secret_val =
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.LIVE_SIG_XYZ";
        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let aws_in_name = format!("sess_{aws_tok}");
        let stripe_val = ["sk", "live", "51AbCdEfGhIjKlMnOpQrStUv"].join("_");
        let raw_headers = [
            format!("session_id={secret_val}; HttpOnly; Secure; SameSite=Strict"),
            format!("{aws_in_name}={stripe_val}; Domain=.acme.example"),
        ];
        let refs: Vec<&str> = raw_headers.iter().map(String::as_str).collect();
        let posture = CookiePosture::from_set_cookie_headers(&refs);

        let serialized = serde_json::to_string(&posture).expect("serialize cookies");
        assert!(!serialized.contains("LIVE_SIG_XYZ"));
        assert!(!serialized.contains("eyJhbGci"));
        assert!(!serialized.contains("sk_live_"));
        assert!(!serialized.contains(&aws_tok));

        let sess = posture
            .cookies
            .get("session_id")
            .expect("session_id tracked");
        assert!(sess.http_only);
        assert!(sess.secure);
        assert_eq!(sess.same_site, SameSiteLevel::Strict);
        assert!(sess.host_only_scope);

        // Domain=.acme.example marks host_only_scope = false.
        let widened = posture
            .cookies
            .iter()
            .find(|(k, _)| k.starts_with("sess_"))
            .expect("second cookie tracked")
            .1;
        assert!(!widened.host_only_scope);
        assert!(!widened.http_only);
        assert!(!widened.secure);
        assert_eq!(widened.same_site, SameSiteLevel::NoneOrMissing);
    }

    #[test]
    fn all_six_axes_detect_regressions_and_emit_delta_events_and_passive_probes() {
        let mut engine = PostureDriftEngine::default();
        let base_cap = strong_capture();
        let first = engine.ingest_capture(&base_cap);
        assert!(!first.has_signal());
        assert_eq!(first.lattice_order, LatticeOrder::Equal);
        assert!(first.current_posture_score > 0.80);

        // Relax ALL 6 axes simultaneously on the next deployment!
        let mut regressed = RawCaptureInput {
            program_id: "hackerone:acme".to_owned(),
            origin_url: "https://api.acme.example/v1/orders".to_owned(),
            captured_at_unix: 1_750_003_600,
            status_code: 500,
            headers: vec![
                (
                    "Content-Security-Policy".to_owned(),
                    "default-src * data: 'unsafe-inline' 'unsafe-eval'".to_owned(),
                ),
                (
                    "Access-Control-Allow-Origin".to_owned(),
                    "https://evil.example".to_owned(),
                ),
                (
                    "Access-Control-Allow-Credentials".to_owned(),
                    "true".to_owned(),
                ),
                (
                    "Strict-Transport-Security".to_owned(),
                    "max-age=3600".to_owned(),
                ),
                ("Content-Type".to_owned(), "text/html".to_owned()),
                (
                    "Cache-Control".to_owned(),
                    "public, s-maxage=600".to_owned(),
                ),
                ("X-Debug-Token".to_owned(), "dbg-123".to_owned()),
                ("X-Powered-By".to_owned(), "Express/4.18".to_owned()),
                (
                    "Set-Cookie".to_owned(),
                    "session_id=ANOTHER_SECRET_VALUE; Domain=.acme.example; SameSite=None"
                        .to_owned(),
                ),
            ],
            body_snippet: Some(
                "<html><body>Traceback (most recent call last):\nFile app.py</body></html>"
                    .to_owned(),
            ),
            body_len_bytes: Some(200_000),
            tls_version: Some("TLSv1.2".to_owned()),
            tls_cipher_suite: Some("TLS_RSA_WITH_AES_128_CBC_SHA".to_owned()),
            openapi_auth_scheme_count: Some(0),
            origin_reflected: true,
            is_auth_bearing: true,
        };
        let rep = engine.ingest_capture(&regressed);
        assert_eq!(rep.lattice_order, LatticeOrder::Weaker);
        assert!(rep.current_posture_score < rep.previous_posture_score);

        // Verify ALL 6 axes fired regressions!
        let axes: BTreeSet<PostureAxis> = rep.regressions.iter().map(|r| r.axis).collect();
        assert_eq!(axes.len(), 6, "expected all 6 axes to fire, got {axes:?}");
        assert!(rep
            .regressions
            .iter()
            .any(|r| r.code == "CSP_UNSAFE_INLINE_ADDED"));
        assert!(rep
            .regressions
            .iter()
            .any(|r| r.code == "CORS_CREDENTIALS_EXPOSURE"));
        assert!(rep
            .regressions
            .iter()
            .any(|r| r.code == "COOKIE_HTTPONLY_DROPPED"));
        assert!(rep
            .regressions
            .iter()
            .any(|r| r.code == "HSTS_WEAKENED_OR_DROPPED"));
        assert!(rep
            .regressions
            .iter()
            .any(|r| r.code == "OPENAPI_AUTH_SCHEMES_DROPPED"));
        assert!(rep
            .regressions
            .iter()
            .any(|r| r.code == "STACK_TRACE_EXPOSED"));
        assert!(rep
            .regressions
            .iter()
            .any(|r| r.code == "CACHE_BOUNDARY_RELAXED"));

        // Verify distribution drift metrics fired!
        assert!(rep.distribution_drift.distribution_drift_detected);
        assert!(rep.distribution_drift.status_jsd > 0.6);
        assert!(rep.distribution_drift.mime_jsd > 0.6);
        assert!(rep.distribution_drift.size_wasserstein_1 > 0.3);

        // Verify fast-track DeltaEvent & passive ProbeAction recommendations & zero secret leaks!
        assert!(!rep.delta_events.is_empty());
        assert_eq!(rep.delta_events[0].kind, DeltaEventKind::AuthSchemeRemoved);
        assert!(rep
            .recommended_probes
            .contains(&ProbeAction::CorsOriginCheck));
        assert!(rep.recommended_probes.contains(&ProbeAction::ArtifactDiff));
        let json = serde_json::to_string(&rep).expect("serialize report");
        assert!(!json.contains("ANOTHER_SECRET_VALUE"));
        assert!(!json.contains("SUPER_LIVE_SECRET_TOKEN"));

        // Strengthening back to strong_capture() MUST yield Stronger & ZERO regressions!
        regressed.captured_at_unix = 1_750_007_200;
        let mut recovered = strong_capture();
        recovered.captured_at_unix = 1_750_007_200;
        let rep_stronger = engine.ingest_capture(&recovered);
        assert_eq!(rep_stronger.lattice_order, LatticeOrder::Stronger);
        assert!(
            rep_stronger.regressions.is_empty(),
            "strengthening must emit 0 regressions, got {:?}",
            rep_stronger.regressions
        );
        assert!(rep_stronger.current_posture_score > rep_stronger.previous_posture_score);
    }

    #[test]
    fn page_hinkley_catches_gradual_boiling_frog_erosion_and_stays_quiet_on_stationary() {
        // Stationary sequence with tiny benign jitter around 0.85 -> 0 false alarms over 40 deploys!
        let mut quiet = PageHinkleyDetector::new(PageHinkleyConfig {
            delta: 0.015,
            lambda: 0.25,
            min_observations: 5,
        });
        for i in 0..40 {
            let jitter = if i % 2 == 0 { 0.005 } else { -0.005 };
            assert!(
                !quiet.update_posture_score(0.85 + jitter),
                "stationary series triggered false alarm at step {i} (PH={})",
                quiet.ph_statistic()
            );
        }

        // Gradual multi-deploy boiling-frog erosion (-0.05 per deploy across 10 deploys) -> alerts!
        let mut engine = PostureDriftEngine::new(PostureDriftConfig {
            page_hinkley: PageHinkleyConfig {
                delta: 0.01,
                lambda: 0.20,
                min_observations: 5,
            },
            ..PostureDriftConfig::default()
        });
        let base = PostureSnapshot::from_capture(&strong_capture());
        let mut fired_step = None;
        for step in 0..12 {
            let mut snap = base.clone();
            snap.captured_at_unix += step * 3600;
            // Progressively strip one small protection per deploy.
            if step >= 2 {
                snap.csp.has_object_src_none = false;
            }
            if step >= 3 {
                snap.csp.has_frame_ancestors_guard = false;
            }
            if step >= 4 {
                snap.transport_framing.coop_tier = CoopStrength::UnsafeNoneOrMissing;
            }
            if step >= 5 {
                snap.transport_framing.coep_tier = CoepStrength::UnsafeNoneOrMissing;
            }
            if step >= 6 {
                snap.transport_framing.corp_tier = CorpStrength::Missing;
            }
            if step >= 7 {
                snap.transport_framing.nosniff = false;
            }
            if step >= 8 {
                snap.transport_framing.xfo_tier = XfoStrength::MissingOrWeak;
            }
            if step >= 9 {
                snap.csp.has_strict_dynamic_or_nonce = false;
            }
            let rep = engine.ingest_snapshot(snap);
            if let Some(alert) = rep.boiling_frog_alert.as_ref() {
                if fired_step.is_none() {
                    fired_step = Some(step);
                    assert!(alert.ph_statistic > alert.threshold_lambda);
                    assert!(alert.cumulative_erosion > 0.05);
                }
            }
        }
        assert!(
            fired_step.is_some(),
            "Page-Hinkley must detect gradual multi-deploy posture erosion"
        );
        assert!(engine.summary().total_boiling_frog_alerts >= 1);
    }

    #[test]
    fn empty_and_nan_inf_inputs_stay_finite_and_safe() {
        let cfg = PostureDriftConfig {
            status_jsd_threshold: f64::NAN,
            mime_jsd_threshold: f64::INFINITY,
            size_wasserstein_threshold: -1.0,
            simhash_hamming_threshold: 0,
            page_hinkley: PageHinkleyConfig {
                delta: f64::NAN,
                lambda: f64::NEG_INFINITY,
                min_observations: 0,
            },
        };
        let mut engine = PostureDriftEngine::new(cfg);
        assert!(engine.config().status_jsd_threshold.is_finite());
        assert!(engine.config().page_hinkley.lambda > 0.0);

        let empty_snap = PostureSnapshot::from_captures("p", "not a url", 0, &[]);
        assert!(empty_snap.composite_posture_score.is_finite());
        assert_eq!(empty_snap.distribution.simhash_medoid, None);
        let rep = engine.ingest_snapshot(empty_snap);
        assert!(!rep.has_signal());

        let mut ph = PageHinkleyDetector::default();
        assert!(!ph.update_posture_score(f64::NAN));
        assert!(!ph.update_posture_score(f64::INFINITY));
        assert!(!ph.update_posture_score(f64::NEG_INFINITY));
        assert!(ph.ph_statistic().is_finite());

        assert_eq!(
            jensen_shannon_divergence::<u16>(&BTreeMap::new(), &BTreeMap::new()),
            0.0
        );
        assert_eq!(wasserstein_1_bins(&[0; 16], &[0; 16]), 0.0);
        assert_eq!(simhash_medoid(&[]), None);
    }

    #[test]
    fn individual_axes_cover_csp3_cors_cookies_tls_cache_simhash_and_bounded_state() {
        // 1. CSP3: `'nonce-...'` + `'unsafe-inline'` keeps `no_unsafe_inline_script == true`
        //    (browsers ignore `'unsafe-inline'` when nonce/hash is present), while dropping the
        //    nonce exposes `'unsafe-inline'` and fires BOTH regressions!
        let csp_nonce = CspPosture::from_headers(&[
            "default-src 'self'; script-src 'nonce-xyz' 'unsafe-inline'; object-src 'none'; frame-ancestors 'self'",
        ]);
        assert!(csp_nonce.no_unsafe_inline_script);
        assert!(csp_nonce.has_strict_dynamic_or_nonce);
        let csp_dropped_nonce = CspPosture::from_headers(&[
            "default-src 'self'; script-src 'unsafe-inline'; object-src 'none'; frame-ancestors 'self'",
        ]);
        assert!(!csp_dropped_nonce.no_unsafe_inline_script);
        assert_eq!(
            csp_dropped_nonce.lattice_cmp(&csp_nonce),
            LatticeOrder::Weaker
        );
        let csp_regs = csp_dropped_nonce.regressions_from(&csp_nonce);
        assert!(csp_regs.iter().any(|r| r.code == "CSP_UNSAFE_INLINE_ADDED"));
        assert!(csp_regs
            .iter()
            .any(|r| r.code == "CSP_STRICT_DYNAMIC_OR_NONCE_DROPPED"));

        // 2. CORS pinned origin-set widening + Vary: Origin drop + `null` + ACAC:true.
        let cors_tight = CorsPosture::from_headers(&["https://a.example"], false, true, false);
        let cors_wider = CorsPosture::from_headers(
            &["https://a.example", "https://b.example"],
            false,
            false,
            false,
        );
        assert_eq!(cors_wider.lattice_cmp(&cors_tight), LatticeOrder::Weaker);
        assert!(cors_wider.strength_score() < cors_tight.strength_score());
        let cors_regs = cors_wider.regressions_from(&cors_tight);
        assert!(cors_regs
            .iter()
            .any(|r| r.code == "CORS_ORIGIN_SET_WIDENED"));
        assert!(cors_regs
            .iter()
            .any(|r| r.code == "CORS_VARY_ORIGIN_DROPPED"));

        let cors_null = CorsPosture::from_headers(&["null"], true, true, false);
        assert_eq!(cors_null.origin_tier, CorsOriginTier::ArbitraryReflection);
        assert!(!cors_null.no_credentials_exposure);

        // 3. Server header nuance: opaque CDN token `cloudflare` is clean, versioned `nginx/1.18.0` is tech disclosure.
        assert!(!is_server_tech_header("Server", "cloudflare"));
        assert!(is_server_tech_header("Server", "nginx/1.18.0"));
        assert!(is_server_tech_header("X-Powered-By", "PHP/8.2"));

        // 4. Multi-capture batch aggregation + SimHash medoid determinism + size bin edges.
        assert_eq!(size_to_bin_index(0), 0);
        assert_eq!(size_to_bin_index(128), 0);
        assert_eq!(size_to_bin_index(129), 1);
        assert_eq!(size_to_bin_index(u64::MAX), RESPONSE_SIZE_BIN_COUNT - 1);

        // `0x1` has total Hamming distance `1 + 63 = 64` vs `0x0`'s `1 + 64 = 65` -> exact medoid is `0x1`.
        let med = simhash_medoid(&[
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0001,
            0xFFFF_FFFF_FFFF_FFFF,
        ]);
        assert_eq!(med, Some(0x0000_0000_0000_0001));
        // Deterministic smallest-hash tie-break when two hashes have identical total distance.
        assert_eq!(
            simhash_medoid(&[0x0000_0000_0000_000F, 0x0000_0000_0000_0000]),
            Some(0x0000_0000_0000_0000)
        );

        let mut c1 = strong_capture();
        let mut c2 = strong_capture();
        c2.status_code = 404;
        c2.body_len_bytes = Some(8_192);
        c2.body_snippet = Some("<div><p>not found</p></div>".to_owned());
        let batch_snap = PostureSnapshot::from_captures(
            "hackerone:acme",
            "https://api.acme.example/v1/orders",
            1_750_000_100,
            &[c1.clone(), c2],
        );
        assert_eq!(batch_snap.distribution.sample_count, 2);
        assert_eq!(batch_snap.distribution.status_histogram.get(&200), Some(&1));
        assert_eq!(batch_snap.distribution.status_histogram.get(&404), Some(&1));
        assert!(batch_snap.distribution.simhash_medoid.is_some());

        // 5. UTF-8 multi-byte safety in stack-trace truncation & cache Vary stripping.
        let multibyte = "€".repeat(10_000);
        assert!(!contains_stack_trace_marker(&multibyte));

        let mut vary_with = BTreeSet::new();
        vary_with.insert("authorization".to_owned());
        let cache_prev = CacheBoundaryPosture::from_headers(&["no-cache"], false, &vary_with, true);
        let cache_curr =
            CacheBoundaryPosture::from_headers(&["no-cache"], false, &BTreeSet::new(), true);
        assert_eq!(cache_curr.lattice_cmp(&cache_prev), LatticeOrder::Weaker);
        assert!(cache_curr
            .regressions_from(&cache_prev)
            .iter()
            .any(|r| r.code == "CACHE_VARY_HEADER_STRIPPED"));

        // 6. Engine queries & Page-Hinkley reset_baseline.
        let mut engine = PostureDriftEngine::default();
        c1.origin_url = "https://API.ACME.EXAMPLE.:443/path?x=1".to_owned();
        let _ = engine.ingest_capture(&c1);
        assert!(engine
            .latest_snapshot("hackerone:acme", "https://api.acme.example/other")
            .is_some());

        let mut ph = PageHinkleyDetector::default();
        for _ in 0..8 {
            ph.update_posture_score(0.2);
        }
        ph.reset_baseline(0.8);
        assert_eq!(ph.observations(), 1);
        assert_eq!(ph.ph_statistic(), 0.0);
        assert_eq!(ph.baseline_posture_score(), Some(0.8));
    }

    #[test]
    fn bounce211_regressions_page_hinkley_csp3_origin_redaction_rfc9111_and_bounded_eviction() {
        // 1a. Page-Hinkley post-recovery MUST emit ZERO phantom alerts after rollback to 1.0!
        let mut engine = PostureDriftEngine::new(PostureDriftConfig {
            page_hinkley: PageHinkleyConfig {
                delta: 0.015,
                lambda: 0.25,
                min_observations: 5,
            },
            ..PostureDriftConfig::default()
        });
        let strong = PostureSnapshot::from_capture(&strong_capture());
        let mut weak = strong.clone();
        weak.csp = CspPosture::default();
        weak.cors.origin_tier = CorsOriginTier::ArbitraryReflection;
        weak.cors.no_credentials_exposure = false;
        weak.cors.vary_origin_guard = false;
        weak.cookies
            .cookies
            .insert("session_id".to_owned(), CookieSecurityFlags::default());
        weak.transport_framing = TransportFramingPosture::default();
        weak.api_exposure.no_stack_trace_leak = false;
        weak.api_exposure.no_debug_headers = false;
        weak.api_exposure.no_server_tech_disclosure = false;
        weak.api_exposure.mime_safety = MimeSafetyTier::MissingOrSniffable;
        weak.api_exposure.openapi_auth_scheme_count = 0;
        weak.cache_boundary.cache_isolation = CacheIsolationTier::ExplicitPublic;
        weak.cache_boundary.vary_auth_cookie_guard = false;
        weak = weak.recompute_score_and_id();
        assert!(weak.composite_posture_score < 0.15);

        // 4x strong, then 2x weak -> triggers alert on t=6 and resets baseline!
        for t in 0..4 {
            let mut s = strong.clone();
            s.captured_at_unix += t * 60;
            assert!(engine.ingest_snapshot(s).boiling_frog_alert.is_none());
        }
        let mut fired_on_drop = false;
        for t in 4..6 {
            let mut s = weak.clone();
            s.captured_at_unix += t * 60;
            if let Some(alert) = engine.ingest_snapshot(s).boiling_frog_alert {
                assert!(alert.cumulative_erosion > 0.5);
                fired_on_drop = true;
            }
        }
        assert!(fired_on_drop, "expected Page-Hinkley alarm during drop");

        // Full recovery to strong -> ZERO phantom alerts across 6 consecutive deploys!
        for t in 6..12 {
            let mut s = strong.clone();
            s.captured_at_unix += t * 60;
            let rep = engine.ingest_snapshot(s);
            assert!(
                rep.boiling_frog_alert.is_none(),
                "phantom BoilingFrogAlert emitted on recovered deploy t={t}: {:?}",
                rep.boiling_frog_alert
            );
        }

        // 1b. Hardening (`0.35 -> 0.90 x10`) followed by erosion (`0.50`) must report pre-erosion
        //     regime baseline (~0.90), NOT frozen t=1 baseline (0.35)!
        let mut ph_engine = PostureDriftEngine::new(PostureDriftConfig {
            page_hinkley: PageHinkleyConfig {
                delta: 0.01,
                lambda: 0.20,
                min_observations: 4,
            },
            ..PostureDriftConfig::default()
        });
        let mut mid = strong.clone();
        mid.csp = CspPosture::default();
        mid.transport_framing.hsts_tier = HstsStrength::Missing;
        mid.transport_framing.hsts_max_age_secs = 0;
        mid.cache_boundary.cache_isolation = CacheIsolationTier::ExplicitPublic;
        mid = mid.recompute_score_and_id();
        assert!(mid.composite_posture_score < strong.composite_posture_score - 0.25);

        let _ = ph_engine.ingest_snapshot(weak.clone());
        for t in 1..=10 {
            let mut s = strong.clone();
            s.captured_at_unix += t * 60;
            assert!(ph_engine.ingest_snapshot(s).boiling_frog_alert.is_none());
        }
        let mut erosion_alert = None;
        for t in 11..20 {
            let mut s = mid.clone();
            s.captured_at_unix += t * 60;
            if let Some(a) = ph_engine.ingest_snapshot(s).boiling_frog_alert {
                erosion_alert = Some(a);
                break;
            }
        }
        let alert = erosion_alert.expect("expected erosion alert after hardening regime");
        assert!(
            alert.baseline_posture_score > strong.composite_posture_score - 0.05,
            "baseline stayed frozen at weak t=1 score: {alert:?}"
        );
        assert!(alert.cumulative_erosion >= 0.25);
        assert_eq!(alert.severity, FindingSeverity::High);

        // 2a. CSP3 empty/malformed/unclosed `'nonce-'` / `'sha256-'` MUST NOT suppress `'unsafe-inline'`.
        let valid_csp = CspPosture::from_headers(&[
            "default-src 'none'; script-src 'nonce-abc123' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'",
        ]);
        assert!(valid_csp.no_unsafe_inline_script);
        assert!(valid_csp.has_strict_dynamic_or_nonce);

        for broken in [
            "default-src 'none'; script-src 'nonce-' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'",
            "default-src 'none'; script-src 'nonce-===' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'",
            "default-src 'none'; script-src 'nonce-abc123 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'",
            "default-src 'none'; script-src 'sha256-' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'",
            "default-src 'none'; script-src 'sha256-!@#' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'",
        ] {
            let parsed = CspPosture::from_headers(&[broken]);
            assert!(!parsed.has_strict_dynamic_or_nonce, "broken token accepted: {broken}");
            assert!(!parsed.no_unsafe_inline_script, "unsafe-inline bypassed: {broken}");
            assert_eq!(parsed.lattice_cmp(&valid_csp), LatticeOrder::Weaker);
            assert!(parsed
                .regressions_from(&valid_csp)
                .iter()
                .any(|r| r.code == "CSP_UNSAFE_INLINE_ADDED"));
        }

        // 2b. Tightening `script-src 'strict-dynamic' 'nonce-abc'` -> `script-src 'none'` emits 0 regressions.
        let strict_nonce = CspPosture::from_headers(&[
            "default-src 'none'; script-src 'strict-dynamic' 'nonce-abc123'; frame-ancestors 'none'; object-src 'none'",
        ]);
        let script_none = CspPosture::from_headers(&[
            "default-src 'none'; script-src 'none'; frame-ancestors 'none'; object-src 'none'",
        ]);
        assert!(script_none.has_strict_dynamic_or_nonce);
        assert!(script_none
            .lattice_cmp(&strict_nonce)
            .is_at_least_as_strong());
        assert!(script_none.regressions_from(&strict_nonce).is_empty());

        // 2c. Comma-coalesced CSP headers per W3C CSP3 §3.1 / RFC 9110 §5.3.
        let coalesced = CspPosture::from_headers(&[
            "default-src 'self', script-src 'nonce-abc123'; object-src 'none'; frame-ancestors 'none'",
        ]);
        assert!(coalesced.no_unsafe_inline_script);
        assert!(coalesced.has_strict_dynamic_or_nonce);
        assert!(coalesced.has_object_src_none);
        assert!(coalesced.has_frame_ancestors_guard);

        // 3. Schemeless/hostless URL fallback redaction in `canonicalize_origin_key`.
        let gh_tok = ["ghp", "123456789012345678901234"].join("_");
        let stripe_tok = ["sk", "live", "51AbCdEfGhIjKlMnOpQrStUv"].join("_");
        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let aws_tok_lower = aws_tok.to_ascii_lowercase();
        let k1 = canonicalize_origin_key(&format!("api.acme.example/v1?key={aws_tok}#frag"));
        let k2 = canonicalize_origin_key(&format!("user:{gh_tok}@api.acme.example/v1"));
        let k3 = canonicalize_origin_key(&format!("data:text/plain,{stripe_tok}"));
        let stripe_lower_prefix = stripe_tok[..16].to_ascii_lowercase();
        for (k, secret) in [
            (&k1, aws_tok_lower.as_str()),
            (&k2, gh_tok.as_str()),
            (&k3, stripe_lower_prefix.as_str()),
        ] {
            assert!(
                !k.to_ascii_lowercase().contains(secret),
                "secret `{secret}` leaked into canonical origin key: {k}"
            );
        }
        assert_eq!(k1, "api.acme.example/v1");
        assert_eq!(k2, "api.acme.example/v1");

        // 4. RFC 9111 §1.2.2 delta-seconds saturation on `u64`-overflowing HSTS & Cache-Control.
        let (hsts_tier, hsts_age) =
            parse_hsts("max-age=99999999999999999999999; includeSubDomains; preload");
        assert_eq!(hsts_tier, HstsStrength::PreloadSubdomains);
        assert_eq!(hsts_age, MAX_LATTICE_HSTS_SECS);

        let cache_overflow = CacheBoundaryPosture::from_headers(
            &["s-maxage=99999999999999999999999"],
            false,
            &BTreeSet::new(),
            true,
        );
        assert_eq!(
            cache_overflow.cache_isolation,
            CacheIsolationTier::ExplicitPublic
        );

        // 5. O(1) latest-snapshot retention per origin & bounded tracked origins eviction.
        let mut hist_engine = PostureDriftEngine::default();
        for t in 0..(MAX_POSTURE_HISTORY_PER_ORIGIN + 10) {
            let mut s = strong.clone();
            s.captured_at_unix += t as i64;
            let _ = hist_engine.ingest_snapshot(s);
        }
        let key = (
            "hackerone:acme".to_owned(),
            "https://api.acme.example".to_owned(),
        );
        assert_eq!(
            hist_engine
                .series
                .get(&key)
                .and_then(|s| s.latest.as_ref())
                .map(|s| s.captured_at_unix),
            Some(strong.captured_at_unix + (MAX_POSTURE_HISTORY_PER_ORIGIN + 9) as i64)
        );

        let mut evict_engine = PostureDriftEngine::default();
        for i in 0..(MAX_TRACKED_ORIGINS + 5) {
            let mut s = strong.clone();
            s.origin_key = format!("https://host-{i}.acme.example");
            let _ = evict_engine.ingest_snapshot(s);
        }
        assert_eq!(evict_engine.summary().tracked_origins, MAX_TRACKED_ORIGINS);
        assert!(evict_engine
            .latest_snapshot("hackerone:acme", "https://host-0.acme.example")
            .is_none());
        assert!(evict_engine
            .latest_snapshot(
                "hackerone:acme",
                &format!("https://host-{}.acme.example", MAX_TRACKED_ORIGINS + 4)
            )
            .is_some());
    }

    // ---- Proptest generators & algebraic axiom proofs ----

    fn arb_csp() -> impl Strategy<Value = CspPosture> {
        (
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
        )
            .prop_map(|(a, b, c, d, e, f, g, h)| {
                CspPosture {
                    enforcing_present: a,
                    no_unsafe_inline_script: b,
                    no_unsafe_eval_script: c,
                    no_wildcard_script: d,
                    no_data_uri_script: e,
                    has_strict_dynamic_or_nonce: f,
                    has_frame_ancestors_guard: g,
                    has_object_src_none: h,
                }
                .normalized()
            })
    }

    fn arb_cors() -> impl Strategy<Value = CorsPosture> {
        (
            0_u8..4,
            any::<bool>(),
            any::<bool>(),
            prop::collection::btree_set(
                prop::sample::select(vec![
                    "https://a.example".to_owned(),
                    "https://b.example".to_owned(),
                    "https://c.example".to_owned(),
                ]),
                0..=3,
            ),
        )
            .prop_map(|(tier_idx, no_cred, vary, origins)| {
                let origin_tier = match tier_idx {
                    0 => CorsOriginTier::ArbitraryReflection,
                    1 => CorsOriginTier::WildcardStar,
                    2 => CorsOriginTier::PinnedOrigin,
                    _ => CorsOriginTier::NoneOrSameOrigin,
                };
                CorsPosture {
                    origin_tier,
                    no_credentials_exposure: no_cred,
                    vary_origin_guard: vary,
                    allowed_origins: origins,
                }
                .normalized()
            })
    }

    fn arb_cookie_flags() -> impl Strategy<Value = CookieSecurityFlags> {
        (any::<bool>(), any::<bool>(), 0_u8..3, any::<bool>()).prop_map(
            |(http_only, secure, ss, host_only_scope)| CookieSecurityFlags {
                http_only,
                secure,
                same_site: match ss {
                    0 => SameSiteLevel::NoneOrMissing,
                    1 => SameSiteLevel::Lax,
                    _ => SameSiteLevel::Strict,
                },
                host_only_scope,
            },
        )
    }

    fn arb_transport() -> impl Strategy<Value = TransportFramingPosture> {
        (
            0_u8..5,
            0_u64..=MAX_LATTICE_HSTS_SECS,
            0_u8..3,
            0_u8..3,
            0_u8..3,
            0_u8..4,
            any::<bool>(),
            0_u8..5,
        )
            .prop_map(|(ht, age, xfo, coop, coep, corp, nosniff, tls)| {
                TransportFramingPosture {
                    hsts_tier: match ht {
                        0 => HstsStrength::Missing,
                        1 => HstsStrength::Short,
                        2 => HstsStrength::Long,
                        3 => HstsStrength::LongWithSubdomains,
                        _ => HstsStrength::PreloadSubdomains,
                    },
                    hsts_max_age_secs: age,
                    xfo_tier: match xfo {
                        0 => XfoStrength::MissingOrWeak,
                        1 => XfoStrength::SameOrigin,
                        _ => XfoStrength::Deny,
                    },
                    coop_tier: match coop {
                        0 => CoopStrength::UnsafeNoneOrMissing,
                        1 => CoopStrength::SameOriginAllowPopups,
                        _ => CoopStrength::SameOrigin,
                    },
                    coep_tier: match coep {
                        0 => CoepStrength::UnsafeNoneOrMissing,
                        1 => CoepStrength::Credentialless,
                        _ => CoepStrength::RequireCorp,
                    },
                    corp_tier: match corp {
                        0 => CorpStrength::Missing,
                        1 => CorpStrength::CrossOrigin,
                        2 => CorpStrength::SameSite,
                        _ => CorpStrength::SameOrigin,
                    },
                    nosniff,
                    tls_version: match tls {
                        0 => TlsVersionTier::PlaintextOrUnknown,
                        1 => TlsVersionTier::LegacyTls10Or11,
                        2 => TlsVersionTier::Tls12WeakCipher,
                        3 => TlsVersionTier::Tls12Strong,
                        _ => TlsVersionTier::Tls13,
                    },
                }
                .normalized()
            })
    }

    fn arb_api_exposure() -> impl Strategy<Value = ApiExposurePosture> {
        (
            0_u16..=8,
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
            0_u8..4,
        )
            .prop_map(
                |(schemes, no_dbg, no_trace, no_tech, mime)| ApiExposurePosture {
                    openapi_auth_scheme_count: schemes,
                    no_debug_headers: no_dbg,
                    no_stack_trace_leak: no_trace,
                    no_server_tech_disclosure: no_tech,
                    mime_safety: match mime {
                        0 => MimeSafetyTier::MissingOrSniffable,
                        1 => MimeSafetyTier::ActiveDocumentHtmlSvg,
                        2 => MimeSafetyTier::NeutralBinaryOrText,
                        _ => MimeSafetyTier::StrictDataApi,
                    },
                },
            )
    }

    fn arb_cache() -> impl Strategy<Value = CacheBoundaryPosture> {
        (0_u8..5, any::<bool>(), any::<bool>()).prop_map(|(iso, vary, auth)| CacheBoundaryPosture {
            cache_isolation: match iso {
                0 => CacheIsolationTier::ExplicitPublic,
                1 => CacheIsolationTier::ImplicitDefault,
                2 => CacheIsolationTier::NoCacheRevalidate,
                3 => CacheIsolationTier::Private,
                _ => CacheIsolationTier::NoStorePrivate,
            },
            vary_auth_cookie_guard: vary,
            is_auth_bearing: auth,
        })
    }

    fn arb_snapshot() -> impl Strategy<Value = PostureSnapshot> {
        (
            arb_csp(),
            arb_cors(),
            arb_cookie_flags(),
            arb_transport(),
            arb_api_exposure(),
            arb_cache(),
        )
            .prop_map(|(csp, cors, ck, tf, api, cache)| {
                let mut cookies = BTreeMap::new();
                cookies.insert("sid".to_owned(), ck);
                PostureSnapshot {
                    snapshot_id: String::new(),
                    program_id: "hackerone:prop".to_owned(),
                    origin_key: "https://prop.example".to_owned(),
                    captured_at_unix: 1_750_000_000,
                    csp,
                    cors,
                    cookies: CookiePosture { cookies },
                    transport_framing: tf,
                    api_exposure: api,
                    cache_boundary: cache,
                    distribution: ResponseDistribution::default(),
                    composite_posture_score: 0.0,
                }
                .recompute_score_and_id()
            })
    }

    proptest! {
        #[test]
        fn prop_posture_lattice_is_reflexive_antisymmetric_and_monotone_in_regressions(
            a in arb_snapshot(),
            b in arb_snapshot(),
        ) {
            let engine = PostureDriftEngine::default();

            // 1. Reflexivity: `a == a` -> Equal, 0 regressions!
            prop_assert_eq!(a.lattice_cmp(&a), LatticeOrder::Equal);
            let self_rep = engine.compare_snapshots(&a, &a);
            prop_assert!(self_rep.regressions.is_empty());

            // 2. Antisymmetry: `cmp(b, a)` is the exact dual of `cmp(a, b)`!
            let ba = b.lattice_cmp(&a);
            let ab = a.lattice_cmp(&b);
            match ba {
                LatticeOrder::Stronger => prop_assert_eq!(ab, LatticeOrder::Weaker),
                LatticeOrder::Weaker => prop_assert_eq!(ab, LatticeOrder::Stronger),
                LatticeOrder::Equal => prop_assert_eq!(ab, LatticeOrder::Equal),
                LatticeOrder::Incomparable => prop_assert_eq!(ab, LatticeOrder::Incomparable),
            }

            // 3. Monotonicity of regressions & composite posture score:
            //    - If `b >= a` (Stronger or Equal), ZERO regressions may fire and score(b) >= score(a).
            //    - If `b < a` (Weaker), AT LEAST ONE regression MUST fire and score(b) < score(a).
            let rep = engine.compare_snapshots(&a, &b);
            prop_assert!(rep.current_posture_score.is_finite());
            prop_assert!((0.0..=1.0).contains(&rep.current_posture_score));
            match ba {
                LatticeOrder::Stronger => {
                    prop_assert!(rep.regressions.is_empty(), "stronger posture fired regressions: {:?}", rep.regressions);
                    prop_assert!(b.composite_posture_score > a.composite_posture_score - 1e-12);
                }
                LatticeOrder::Equal => {
                    prop_assert!(rep.regressions.is_empty());
                    prop_assert!((b.composite_posture_score - a.composite_posture_score).abs() < 1e-12);
                }
                LatticeOrder::Weaker => {
                    prop_assert!(!rep.regressions.is_empty(), "weaker posture fired 0 regressions");
                    prop_assert!(b.composite_posture_score < a.composite_posture_score + 1e-12);
                }
                LatticeOrder::Incomparable => {}
            }
        }

        #[test]
        fn prop_posture_lattice_is_transitive(
            a in arb_snapshot(),
            b in arb_snapshot(),
            c in arb_snapshot(),
        ) {
            // If a <= b and b <= c, then a <= c.
            if b.lattice_cmp(&a).is_at_least_as_strong()
                && c.lattice_cmp(&b).is_at_least_as_strong()
            {
                prop_assert!(c.lattice_cmp(&a).is_at_least_as_strong());
            }
        }

        #[test]
        fn prop_jsd_is_symmetric_zero_on_identical_and_bounded_in_zero_ln2(
            p_vec in prop::collection::vec((200_u16..510, 0_u64..1000), 0..20),
            q_vec in prop::collection::vec((200_u16..510, 0_u64..1000), 0..20),
        ) {
            let mut p = BTreeMap::new();
            for (k, v) in p_vec {
                *p.entry(k).or_insert(0) += v;
            }
            let mut q = BTreeMap::new();
            for (k, v) in q_vec {
                *q.entry(k).or_insert(0) += v;
            }

            let d_pq = jensen_shannon_divergence(&p, &q);
            let d_qp = jensen_shannon_divergence(&q, &p);
            let d_pp = jensen_shannon_divergence(&p, &p);

            prop_assert!(d_pq.is_finite());
            prop_assert!((0.0..=JSD_UPPER_BOUND_LN2 + 1e-12).contains(&d_pq));
            prop_assert!((d_pq - d_qp).abs() < 1e-12);
            prop_assert!(d_pp.abs() < 1e-12);
        }

        #[test]
        fn prop_wasserstein_1_is_metric_bounded_symmetric_and_satisfies_triangle_inequality(
            p in prop::array::uniform16(0_u64..500),
            q in prop::array::uniform16(0_u64..500),
            r in prop::array::uniform16(0_u64..500),
        ) {
            let d_pq = wasserstein_1_bins(&p, &q);
            let d_qp = wasserstein_1_bins(&q, &p);
            let d_pp = wasserstein_1_bins(&p, &p);

            prop_assert!(d_pq.is_finite());
            prop_assert!((0.0..=1.0).contains(&d_pq));
            prop_assert!((d_pq - d_qp).abs() < 1e-12);
            prop_assert!(d_pp.abs() < 1e-12);

            let has_mass = |b: &[u64; 16]| b.iter().any(|&x| x > 0);
            if has_mass(&p) && has_mass(&q) && has_mass(&r) {
                let d_qr = wasserstein_1_bins(&q, &r);
                let d_pr = wasserstein_1_bins(&p, &r);
                prop_assert!(
                    d_pr <= d_pq + d_qr + 1e-12,
                    "triangle inequality violated: {d_pr} > {d_pq} + {d_qr}"
                );
            }
        }

        #[test]
        fn prop_cookie_values_never_leak_into_posture_snapshot_or_reports(
            secret in "[A-Za-z0-9_-]{12,48}",
        ) {
            let mut cap = strong_capture();
            cap.headers.push((
                "Set-Cookie".to_owned(),
                format!("auth_cookie={secret}; HttpOnly; Secure; SameSite=Strict"),
            ));
            let snap = PostureSnapshot::from_capture(&cap);
            let snap_json = serde_json::to_string(&snap).expect("serialize snap");
            prop_assert!(!snap_json.contains(&secret));

            let mut engine = PostureDriftEngine::default();
            let _ = engine.ingest_snapshot(snap);
            let mut cap2 = strong_capture();
            cap2.captured_at_unix += 60;
            cap2.headers.push((
                "Set-Cookie".to_owned(),
                format!("auth_cookie={secret}; Domain=.acme.example"),
            ));
            let rep = engine.ingest_capture(&cap2);
            let rep_json = serde_json::to_string(&rep).expect("serialize report");
            prop_assert!(!rep_json.contains(&secret));
            prop_assert!(rep.regressions.iter().any(|r| r.code == "COOKIE_HTTPONLY_DROPPED"));
        }
    }

    #[test]
    fn rfc_compliance_fixes_for_csp3_hsts_coop_coep_xfo_xcto_cors_and_cookies() {
        // 1. CSP3 script-src-elem / script-src-attr override & wildcard scheme forms.
        let csp_bypass = CspPosture::from_headers(&[
            "script-src 'none'; script-src-elem 'unsafe-inline' * data:; frame-ancestors https://*",
        ]);
        assert!(!csp_bypass.no_unsafe_inline_script);
        assert!(!csp_bypass.no_wildcard_script);
        assert!(!csp_bypass.no_data_uri_script);
        assert!(!csp_bypass.has_strict_dynamic_or_nonce);
        assert!(!csp_bypass.has_frame_ancestors_guard);

        for wild in [
            "script-src https://*",
            "script-src http://*",
            "script-src //*",
            "script-src *:*",
            "script-src https://*:443/app",
        ] {
            let p = CspPosture::from_headers(&[wild]);
            assert!(!p.no_wildcard_script, "wildcard missed for `{wild}`");
        }
        // Scoped subdomain wildcard is NOT a universal wildcard.
        let scoped = CspPosture::from_headers(&["script-src https://*.cdn.example"]);
        assert!(scoped.no_wildcard_script);

        // 2. HSTS RFC 6797: first-wins, ignore over http://, reject duplicates & unbalanced quotes.
        assert_eq!(
            parse_hsts("max-age=0; max-age=31536000"),
            (HstsStrength::Missing, 0)
        );
        assert_eq!(parse_hsts("max-age=\"31536000"), (HstsStrength::Missing, 0));
        assert_eq!(
            parse_hsts("max-age=31536000; includeSubDomains; includeSubDomains"),
            (HstsStrength::Missing, 0)
        );
        assert_eq!(
            parse_hsts("max-age=\"31536000\"; includeSubDomains; preload"),
            (HstsStrength::PreloadSubdomains, 31_536_000)
        );

        let mut cap_http = strong_capture();
        cap_http.origin_url = "http://api.acme.example/v1".to_owned();
        let snap_http = PostureSnapshot::from_capture(&cap_http);
        assert_eq!(snap_http.transport_framing.hsts_tier, HstsStrength::Missing);
        assert_eq!(snap_http.transport_framing.hsts_max_age_secs, 0);

        let mut cap_dup_hsts = strong_capture();
        cap_dup_hsts
            .headers
            .retain(|(k, _)| !k.eq_ignore_ascii_case("strict-transport-security"));
        cap_dup_hsts.headers.push((
            "Strict-Transport-Security".to_owned(),
            "max-age=0".to_owned(),
        ));
        cap_dup_hsts.headers.push((
            "Strict-Transport-Security".to_owned(),
            "max-age=31536000; includeSubDomains; preload".to_owned(),
        ));
        let snap_dup_hsts = PostureSnapshot::from_capture(&cap_dup_hsts);
        assert_eq!(
            snap_dup_hsts.transport_framing.hsts_tier,
            HstsStrength::Missing
        );

        // 3. COOP/COEP RFC 8941 `; report-to="..."` parameters accepted cleanly.
        let mut cap_sf = strong_capture();
        cap_sf.headers.retain(|(k, _)| {
            !k.eq_ignore_ascii_case("cross-origin-opener-policy")
                && !k.eq_ignore_ascii_case("cross-origin-embedder-policy")
                && !k.eq_ignore_ascii_case("x-frame-options")
                && !k.eq_ignore_ascii_case("x-content-type-options")
        });
        cap_sf.headers.push((
            "Cross-Origin-Opener-Policy".to_owned(),
            "same-origin; report-to=\"coop-endpoint\"".to_owned(),
        ));
        cap_sf.headers.push((
            "Cross-Origin-Embedder-Policy".to_owned(),
            "require-corp; report-to=\"coep-endpoint\"".to_owned(),
        ));
        cap_sf
            .headers
            .push(("X-Frame-Options".to_owned(), "DENY, DENY".to_owned()));
        cap_sf.headers.push((
            "X-Content-Type-Options".to_owned(),
            "nosniff, nosniff".to_owned(),
        ));
        let snap_sf = PostureSnapshot::from_capture(&cap_sf);
        assert_eq!(
            snap_sf.transport_framing.coop_tier,
            CoopStrength::SameOrigin
        );
        assert_eq!(
            snap_sf.transport_framing.coep_tier,
            CoepStrength::RequireCorp
        );
        assert_eq!(snap_sf.transport_framing.xfo_tier, XfoStrength::Deny);
        assert!(snap_sf.transport_framing.nosniff);

        // 4. Conflicting XFO/XCTO headers fail closed.
        let mut cap_conflict = strong_capture();
        cap_conflict.headers.retain(|(k, _)| {
            !k.eq_ignore_ascii_case("x-frame-options")
                && !k.eq_ignore_ascii_case("x-content-type-options")
        });
        cap_conflict
            .headers
            .push(("X-Frame-Options".to_owned(), "ALLOWALL".to_owned()));
        cap_conflict
            .headers
            .push(("X-Frame-Options".to_owned(), "DENY".to_owned()));
        cap_conflict.headers.push((
            "X-Content-Type-Options".to_owned(),
            "invalid, nosniff".to_owned(),
        ));
        let snap_conflict = PostureSnapshot::from_capture(&cap_conflict);
        assert_eq!(
            snap_conflict.transport_framing.xfo_tier,
            XfoStrength::MissingOrWeak
        );
        assert!(!snap_conflict.transport_framing.nosniff);

        // 5. CORS comma-split ACAO + Vary: Origin not falsely flagged on WildcardStar + ACAC.
        let cors_coalesced =
            CorsPosture::from_headers(&["https://app.example, *"], true, true, false);
        assert_eq!(cors_coalesced.origin_tier, CorsOriginTier::WildcardStar);
        assert!(!cors_coalesced.no_credentials_exposure);
        assert!(cors_coalesced.vary_origin_guard);
        let cors_base = CorsPosture::default();
        let cors_regs = cors_coalesced.regressions_from(&cors_base);
        assert!(cors_regs
            .iter()
            .any(|r| r.code == "CORS_CREDENTIALS_EXPOSURE"));
        assert!(!cors_regs
            .iter()
            .any(|r| r.code == "CORS_VARY_ORIGIN_DROPPED"));

        // 6. Cookies: already-tracked cookie updates past MAX_TRACKED_COOKIES + brand-new weak session cookie.
        let mut set_cookies = vec!["session_id=v1; HttpOnly; Secure; SameSite=Strict".to_owned()];
        for i in 0..MAX_TRACKED_COOKIES {
            set_cookies.push(format!("filler_{i}=ok; HttpOnly; Secure; SameSite=Strict"));
        }
        // 66th header downgrades already-tracked `session_id`.
        set_cookies.push("session_id=v2; Path=/".to_owned());
        let refs: Vec<&str> = set_cookies.iter().map(String::as_str).collect();
        let parsed_cookies = CookiePosture::from_set_cookie_headers(&refs);
        assert_eq!(parsed_cookies.cookies.len(), MAX_TRACKED_COOKIES);
        let sess = parsed_cookies
            .cookies
            .get("session_id")
            .expect("session_id tracked");
        assert!(!sess.http_only);
        assert!(!sess.secure);

        let empty_cookies = CookiePosture::default();
        let new_weak =
            CookiePosture::from_set_cookie_headers(&["session_id=abc; Domain=.acme.example"]);
        let new_regs = new_weak.regressions_from(&empty_cookies);
        assert!(new_regs
            .iter()
            .any(|r| r.code == "COOKIE_NEW_SESSION_MISSING_HTTPONLY"));
        assert!(new_regs
            .iter()
            .any(|r| r.code == "COOKIE_NEW_SESSION_MISSING_SECURE"));
        assert!(new_regs
            .iter()
            .any(|r| r.code == "COOKIE_NEW_SESSION_WEAK_SAMESITE"));
        assert!(new_regs
            .iter()
            .any(|r| r.code == "COOKIE_NEW_SESSION_DOMAIN_WILDCARDED"));
    }

    #[test]
    fn posture_drift_covers_axis_as_str_defaults_tls_weak_ciphers_mime_cache_and_api_regressions() {
        // 1. All 6 PostureAxis::as_str variants.
        for (axis, expected) in [
            (PostureAxis::Csp, "csp"),
            (PostureAxis::Cors, "cors"),
            (PostureAxis::Cookies, "cookies"),
            (PostureAxis::TransportFraming, "transport_framing"),
            (PostureAxis::ApiExposure, "api_exposure"),
            (PostureAxis::CacheBoundary, "cache_boundary"),
        ] {
            assert_eq!(axis.as_str(), expected);
        }

        // 2. Default impls for ApiExposurePosture & CacheBoundaryPosture.
        let api_def = ApiExposurePosture::default();
        assert!(api_def.no_debug_headers && api_def.no_stack_trace_leak);
        let cache_def = CacheBoundaryPosture::default();
        assert_eq!(
            cache_def.cache_isolation,
            CacheIsolationTier::ImplicitDefault
        );

        // 3. TlsVersionTier::from_metadata across TLS 1.3, TLS 1.2 strong/weak ciphers, TLS 1.0/1.1/SSL, unknown.
        assert_eq!(
            TlsVersionTier::from_metadata(None, None),
            TlsVersionTier::PlaintextOrUnknown
        );
        assert_eq!(
            TlsVersionTier::from_metadata(Some("tls13"), None),
            TlsVersionTier::Tls13
        );
        assert_eq!(
            TlsVersionTier::from_metadata(
                Some("TLSv1.2"),
                Some("TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384")
            ),
            TlsVersionTier::Tls12Strong
        );
        for weak_cs in [
            "TLS_RSA_WITH_3DES_EDE_CBC_SHA",
            "TLS_RSA_WITH_RC4_128_SHA",
            "TLS_RSA_WITH_NULL_SHA256",
            "TLS_RSA_EXPORT_WITH_DES40_CBC_SHA",
            "TLS_RSA_WITH_AES_128_GCM_SHA256",
        ] {
            assert_eq!(
                TlsVersionTier::from_metadata(Some("TLSv1.2"), Some(weak_cs)),
                TlsVersionTier::Tls12WeakCipher
            );
        }
        assert_eq!(
            TlsVersionTier::from_metadata(Some("TLSv1.0"), None),
            TlsVersionTier::LegacyTls10Or11
        );
        assert_eq!(
            TlsVersionTier::from_metadata(Some("SSLv3"), None),
            TlsVersionTier::LegacyTls10Or11
        );
        assert_eq!(
            TlsVersionTier::from_metadata(Some("mystery"), None),
            TlsVersionTier::PlaintextOrUnknown
        );

        // 4. MimeSafetyTier::from_media_type active document & strict API variants.
        for ct in [
            "image/svg+xml",
            "application/xhtml+xml",
            "text/xml",
            "application/xml",
        ] {
            assert_eq!(
                MimeSafetyTier::from_media_type(Some(ct)),
                MimeSafetyTier::ActiveDocumentHtmlSvg
            );
        }
        assert_eq!(
            MimeSafetyTier::from_media_type(Some("application/problem+json")),
            MimeSafetyTier::StrictDataApi
        );

        // 5. CacheBoundaryPosture::from_headers with max-age=0 & s-maxage=60.
        let empty_vary = BTreeSet::new();
        let c_zero = CacheBoundaryPosture::from_headers(&["max-age=0"], false, &empty_vary, false);
        assert_eq!(
            c_zero.cache_isolation,
            CacheIsolationTier::NoCacheRevalidate
        );
        let c_smax =
            CacheBoundaryPosture::from_headers(&["s-maxage=60"], false, &empty_vary, false);
        assert_eq!(c_smax.cache_isolation, CacheIsolationTier::ExplicitPublic);

        // 6. CorsPosture::normalized() caps pinned origins at MAX_TRACKED_CORS_ORIGINS.
        let mut many_origins = BTreeSet::new();
        for i in 0..(MAX_TRACKED_CORS_ORIGINS + 4) {
            many_origins.insert(format!("https://o{i}.acme.example"));
        }
        let cors = CorsPosture {
            origin_tier: CorsOriginTier::PinnedOrigin,
            allowed_origins: many_origins,
            ..CorsPosture::default()
        }
        .normalized();
        assert_eq!(cors.allowed_origins.len(), MAX_TRACKED_CORS_ORIGINS);

        // 7. ApiExposurePosture::regressions_from emits all 5 codes & contains_stack_trace_marker.
        let prev_api = ApiExposurePosture {
            openapi_auth_scheme_count: 2,
            no_debug_headers: true,
            no_stack_trace_leak: true,
            no_server_tech_disclosure: true,
            mime_safety: MimeSafetyTier::StrictDataApi,
        };
        let curr_api = ApiExposurePosture {
            openapi_auth_scheme_count: 0,
            no_debug_headers: false,
            no_stack_trace_leak: false,
            no_server_tech_disclosure: false,
            mime_safety: MimeSafetyTier::ActiveDocumentHtmlSvg,
        };
        let api_regs = curr_api.regressions_from(&prev_api);
        assert_eq!(api_regs.len(), 5);
        assert!(contains_stack_trace_marker(
            "Traceback (most recent call last):\n  File x.py"
        ));
        assert!(!contains_stack_trace_marker("normal json response"));
    }
}
