//! Smart Target Auth Footprint Classifier ([`TargetFootprintClassifier`]) and
//! Parallel Batch-Processing Lane Partitioner ([`BatchLanePartitioner`]).
//!
//! Passive/analytical and offline classifier: inspects already-captured
//! HTTP status codes, headers, TLS metadata, OpenAPI/GraphQL observations, HTML snippets,
//! and [`ProgramPolicy`] rules so LODESTONE can:
//! - immediately dispatch unauthenticated actionable endpoints (including the public
//!   fast-slice of [`AuthSurfaceKind::OptionalAuthHybrid`] targets) without waiting for login,
//! - immediately dispatch already-credentialed targets using provisioned [`AuthProfile`]s
//!   (flagging `dual_role_ready` when `>= 2` profiles are available for multi-tenant BOLA/IDOR),
//! - queue self-service vs program-provisioned/SSO/KYC/mTLS test-account onboarding items
//!   ranked deterministically by unlocked expected value (`estimated_auth_ev_uplift_usd DESC`),
//! - partition parallel batch workers cleanly within [`PodProfile`] concurrency caps and
//!   [`ShardConfig`] ownership boundaries without wasting pod cycles on `401`/`302 /login` walls.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use lodestone_core::{
    AssetObservables, AuthProfile, PodProfile, ProgramPolicy, SecretRedactor, ShardConfig,
};
use regex::Regex;
use serde::{Deserialize, Serialize};

/// Estimated unauthenticated probes avoided per auth-gated endpoint when diverted away
/// from unauthenticated workers (baseline + crawl + param + specialist bounce savings).
pub const PROBES_PER_AUTH_GATED_ENDPOINT: u64 = 12;

/// Minimum estimated wasted probes avoided for a fully auth-walled host when diverted
/// directly to a test-account onboarding queue instead of probing unauthenticated.
pub const MIN_PROBES_PER_AUTH_WALL_HOST: u64 = 20;

/// Upper bound applied when sanitizing expected-value USD inputs to prevent floating-point
/// overflow across large batch aggregations.
pub const MAX_REASONABLE_EV_USD: f64 = 1.0e12;

const MAX_HEADER_VALUE_BYTES: usize = 4096;
const MAX_SNIPPET_BYTES: usize = 16_384;
const MAX_POLICY_RULE_BYTES: usize = 256;
const MAX_OBSERVATIONS_PER_VEC: usize = 2048;

/// Offline bundle of passively captured HTTP, TLS, OpenAPI, GraphQL, HTML, and policy
/// observations for a single authorized target asset.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TargetFootprintInput {
    /// Canonical owning program identifier (e.g. `"hackerone:acme"`).
    pub program_id: String,
    /// Canonical asset hostname or identifier used for [`ShardConfig`] ownership.
    pub asset_canonical: String,
    /// Canonical base origin URL (e.g. `"https://app.acme.example"`).
    pub base_url: String,
    /// Observed HTTP response status codes from passive/baseline captures.
    pub observed_statuses: Vec<u16>,
    /// Observed HTTP response `(header_name, header_value)` pairs (`WWW-Authenticate`,
    /// `Set-Cookie`, `Location`, `Server`, `X-Powered-By`, CORS, Zero-Trust headers).
    pub response_headers: Vec<(String, String)>,
    /// Observed URL paths discovered passively or via initial crawl/manifests.
    pub observed_paths: Vec<String>,
    /// Observed HTML `<title>` strings and bounded page snippets.
    pub html_titles_and_snippets: Vec<String>,
    /// Security scheme identifiers extracted from OpenAPI/Swagger documents.
    pub openapi_security_schemes: Vec<String>,
    /// Paths declared as allowing anonymous access in OpenAPI/Swagger documents.
    pub openapi_anonymous_paths: Vec<String>,
    /// Paths declared as requiring authentication in OpenAPI/Swagger documents.
    pub openapi_authenticated_paths: Vec<String>,
    /// Error messages or extensions observed from GraphQL responses.
    pub graphql_errors: Vec<String>,
    /// `true` if TLS handshake telemetry indicated a client certificate (mTLS) requirement.
    pub tls_requires_client_cert: bool,
    /// Optional compliance and test-account policy for the owning program.
    pub program_policy: Option<ProgramPolicy>,
    /// Number of usable authorized [`AuthProfile`] sessions already provisioned for this target.
    pub available_auth_profiles: u8,
    /// Tier-0 / prior expected value estimate in USD for this target asset.
    pub base_ev_usd: f64,
}

impl TargetFootprintInput {
    /// Counts usable non-anonymous [`AuthProfile`] entries (distinct non-empty roles with at
    /// least one non-empty header value) without reading or retaining secret material.
    #[must_use]
    pub fn count_usable_auth_profiles(profiles: &[AuthProfile]) -> u8 {
        let mut distinct_roles = BTreeSet::new();
        for profile in profiles {
            let role = profile.role_name.trim().to_ascii_lowercase();
            if role.is_empty() || role == "unauth" || role == "anonymous" {
                continue;
            }
            let has_header = profile
                .headers
                .iter()
                .any(|(k, v)| !k.trim().is_empty() && !v.trim().is_empty());
            if has_header {
                distinct_roles.insert(role);
            }
        }
        u8::try_from(distinct_roles.len()).unwrap_or(u8::MAX)
    }

    /// Populates `available_auth_profiles` directly from authorized [`AuthProfile`] sessions.
    #[must_use]
    pub fn with_auth_profiles(mut self, profiles: &[AuthProfile]) -> Self {
        self.available_auth_profiles = Self::count_usable_auth_profiles(profiles);
        self
    }

    /// Seeds a [`TargetFootprintInput`] from an existing [`AssetObservables`] snapshot.
    #[must_use]
    pub fn from_asset_observables(
        program_id: impl Into<String>,
        base_url: impl Into<String>,
        observables: &AssetObservables,
        base_ev_usd: f64,
    ) -> Self {
        let mut input = Self {
            program_id: program_id.into(),
            asset_canonical: observables.asset_id.clone(),
            base_url: base_url.into(),
            base_ev_usd: sanitize_ev_usd(base_ev_usd),
            ..Self::default()
        };
        input.apply_asset_observables(observables);
        input
    }

    /// Enriches this input with non-destructive hints from an [`AssetObservables`] snapshot.
    pub fn apply_asset_observables(&mut self, observables: &AssetObservables) {
        if self.asset_canonical.trim().is_empty() && !observables.asset_id.trim().is_empty() {
            self.asset_canonical = observables.asset_id.clone();
        }
        if observables.is_admin_or_staging
            && !self
                .observed_paths
                .iter()
                .any(|p| p.to_ascii_lowercase().contains("/admin"))
        {
            self.observed_paths.push("/admin".to_owned());
        }
        if observables.has_strict_waf {
            self.html_titles_and_snippets
                .push("Checking your browser".to_owned());
        }
        if observables.has_auth_or_sso && self.observed_paths.is_empty() {
            self.observed_paths.push("/login".to_owned());
        }
        if observables.has_api_or_graphql && self.observed_paths.is_empty() {
            self.observed_paths.push("/api".to_owned());
        }
    }
}

/// High-level authentication and access-surface classification for a target asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthSurfaceKind {
    /// Target exposes unauthenticated public endpoints with no meaningful auth wall.
    UnauthenticatedPublic,
    /// Target exposes both unauthenticated actionable endpoints and authenticated surface.
    OptionalAuthHybrid,
    /// Target is primarily auth-gated, but self-service researcher signup is available.
    SelfServiceRegistration,
    /// Target delegates authentication to federated OAuth2 / OIDC / SAML2 / enterprise SSO.
    OAuthSsoFederated,
    /// Target requires an API key, bearer token, or HTTP Basic credential.
    ApiKeyOrBearerToken,
    /// Target requires program-provisioned test accounts or zero-trust access approval.
    ProvisionedTestAccountRequired,
    /// Target requires TLS client certificates (mTLS) or hardware-backed authentication.
    MtlsOrHardwareGated,
    /// Target requires identity verification (KYC), bank linkage, or paid billing.
    KycOrPaidGated,
}

/// Individual authentication, authorization, or anti-bot mechanisms detected passively.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectedAuthMechanism {
    /// Browser or application session cookie (`Set-Cookie` session/auth identifiers).
    SessionCookie,
    /// JWT or OAuth bearer authentication (`WWW-Authenticate: Bearer`, OpenAPI bearer).
    JwtBearer,
    /// OAuth 2.0 or OpenID Connect authorization flow.
    OAuth2Oidc,
    /// SAML 2.0 enterprise identity federation.
    Saml2,
    /// HTTP Basic authentication (`WWW-Authenticate: Basic`, OpenAPI basic).
    BasicAuth,
    /// Static or tenant API key header (`X-API-Key`, OpenAPI `apiKey`).
    ApiKeyHeader,
    /// GraphQL authentication or authorization error / directive.
    GraphQlAuthDirective,
    /// Mutual TLS client certificate requirement.
    ClientCertMtls,
    /// Cross-Site Request Forgery token protection (`X-CSRF-Token`, `XSRF-TOKEN`, `_csrf`).
    CsrfTokenProtected,
    /// Multi-tenant or object-scoped identifiers warranting dual-account BOLA/IDOR checks.
    MultiTenantOrgId,
    /// Zero-trust access proxy gate (Cloudflare Access, Okta Access Gateway, Google IAP).
    ZeroTrustAccessGate,
    /// CAPTCHA or interactive anti-bot challenge (reCAPTCHA, hCaptcha, Turnstile, DataDome).
    CaptchaOrBotChallenge,
}

/// Execution lane determining how [`BatchLanePartitioner`] dispatches a target asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchExecutionLane {
    /// Actionable unauthenticated endpoints runnable immediately with zero credentials.
    ImmediateUnauth,
    /// Authenticated endpoints runnable immediately with already-provisioned [`AuthProfile`]s.
    ImmediateCredentialed,
    /// Auth-gated surface queued for researcher self-service test account creation.
    SelfServiceAccountQueue,
    /// Auth-gated surface queued awaiting program-provisioned credentials, SSO, KYC, or mTLS.
    ProvisionedAccountWaitQueue,
}

/// Structured test-account onboarding and endpoint-split assessment for a target asset.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TestAccountRequirement {
    /// Number of test accounts needed (`0` = unauth only, `1` = single auth account,
    /// `2` = dual-account BOLA/IDOR/multi-tenant `AuthResponseDiffer` coverage).
    pub accounts_needed: u8,
    /// `true` if open self-service registration appears available and permitted.
    pub self_signup_detected: bool,
    /// Deduplicated, secret-redacted signup URL or path hints discovered passively.
    pub signup_url_hints: Vec<String>,
    /// Deduplicated, secret-redacted login or IdP entry endpoints discovered passively.
    pub login_endpoints: Vec<String>,
    /// Extracted researcher email/test-account rule (e.g. `"+wearehackerone.com"`,
    /// `"+bugcrowdninja.com"`, `"+intigriti.me"`, `"+yeswehack"`, or policy text).
    pub program_email_rule: Option<String>,
    /// Endpoints that can be analyzed immediately without credentials.
    pub unauth_actionable_endpoints: Vec<String>,
    /// Endpoints gated behind authentication (skipped by unauth workers to avoid wasted cycles).
    pub auth_gated_endpoints: Vec<String>,
    /// Estimated incremental expected value (USD) unlocked by provisioning needed auth accounts.
    pub estimated_auth_ev_uplift_usd: f64,
    /// Human-readable explainable rationale lines supporting the classification.
    pub rationale: Vec<String>,
}

/// Complete passive authentication footprint classification for a single target asset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetFootprint {
    /// Canonical owning program identifier.
    pub program_id: String,
    /// Canonical asset identifier (used for [`ShardConfig`] consistent hashing).
    pub asset_canonical: String,
    /// Primary auth/access surface classification.
    pub surface_kind: AuthSurfaceKind,
    /// Deterministic set of passively detected authentication & access mechanisms.
    pub mechanisms: BTreeSet<DetectedAuthMechanism>,
    /// Test account requirement, endpoint split, email rule, and EV uplift estimate.
    pub account_req: TestAccountRequirement,
    /// Primary batch execution lane for this target.
    pub primary_lane: BatchExecutionLane,
    /// `true` when this target has unauthenticated endpoints runnable immediately (includes
    /// both [`AuthSurfaceKind::UnauthenticatedPublic`] and [`AuthSurfaceKind::OptionalAuthHybrid`]).
    pub has_unauth_fast_slice: bool,
    /// Classification confidence score strictly bounded in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Number of usable [`AuthProfile`] sessions currently provisioned for this target.
    #[serde(default)]
    pub available_auth_profiles: u8,
    /// Sanitized non-negative base expected value (USD) carried from [`TargetFootprintInput`].
    #[serde(default)]
    pub base_ev_usd: f64,
}

impl TargetFootprint {
    /// Projects passive auth/WAF/API/admin signals back onto an [`AssetObservables`] record
    /// for downstream valuation scoring.
    pub fn apply_to_observables(&self, observables: &mut AssetObservables) {
        if self.surface_kind != AuthSurfaceKind::UnauthenticatedPublic
            || !self.mechanisms.is_empty()
        {
            observables.has_auth_or_sso = true;
        }
        if self
            .mechanisms
            .contains(&DetectedAuthMechanism::CaptchaOrBotChallenge)
            || self
                .mechanisms
                .contains(&DetectedAuthMechanism::ZeroTrustAccessGate)
        {
            observables.has_strict_waf = true;
        }
        if self
            .mechanisms
            .contains(&DetectedAuthMechanism::GraphQlAuthDirective)
            || self
                .mechanisms
                .contains(&DetectedAuthMechanism::ApiKeyHeader)
            || self.mechanisms.contains(&DetectedAuthMechanism::JwtBearer)
        {
            observables.has_api_or_graphql = true;
        }
        if self
            .mechanisms
            .contains(&DetectedAuthMechanism::MultiTenantOrgId)
            && self
                .account_req
                .auth_gated_endpoints
                .iter()
                .any(|p| p.to_ascii_lowercase().contains("/admin"))
        {
            observables.is_admin_or_staging = true;
        }
    }
}

/// Passive, offline analyzer classifying target authentication footprints from captured
/// HTTP, TLS, OpenAPI, GraphQL, HTML, and [`ProgramPolicy`] observations.
#[derive(Debug, Clone, Default)]
pub struct TargetFootprintClassifier {
    redactor: SecretRedactor,
}

impl TargetFootprintClassifier {
    /// Creates a new [`TargetFootprintClassifier`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            redactor: SecretRedactor::new(),
        }
    }

    /// Classifies a single [`TargetFootprintInput`] into a deterministic [`TargetFootprint`].
    #[must_use]
    pub fn classify(&self, input: &TargetFootprintInput) -> TargetFootprint {
        let base_ev_usd = sanitize_ev_usd(input.base_ev_usd);
        let mut mechanisms = BTreeSet::new();
        let mut signup_hints = BTreeSet::new();
        let mut login_endpoints = BTreeSet::new();
        let mut rationale = Vec::new();

        // Status code summary.
        let mut has_2xx = false;
        let mut has_3xx = false;
        let mut has_401 = false;
        let mut has_403 = false;
        let mut has_407 = false;
        let mut has_mtls_status = false;
        for &status in input
            .observed_statuses
            .iter()
            .take(MAX_OBSERVATIONS_PER_VEC)
        {
            if (200..300).contains(&status) {
                has_2xx = true;
            } else if (300..400).contains(&status) {
                has_3xx = true;
            } else if status == 401 {
                has_401 = true;
            } else if status == 403 {
                has_403 = true;
            } else if status == 407 {
                has_407 = true;
            } else if status == 495 || status == 496 {
                has_mtls_status = true;
            }
        }

        // TLS mTLS telemetry.
        if input.tls_requires_client_cert || has_mtls_status {
            mechanisms.insert(DetectedAuthMechanism::ClientCertMtls);
            rationale.push("TLS client certificate (mTLS) requirement detected".to_owned());
        }

        let mut has_www_authenticate = false;
        let mut has_login_redirect = false;
        let mut is_kyc_or_paid = false;
        let mut signup_text_detected = false;
        let mut signup_explicitly_blocked = false;
        let mut policy_requires_provisioned = false;
        let mut policy_encourages_self_signup = false;

        // 1. Inspect HTTP response headers.
        for (raw_name, raw_value) in input.response_headers.iter().take(MAX_OBSERVATIONS_PER_VEC) {
            let name_lower = raw_name.trim().to_ascii_lowercase();
            let val_bounded = cap_str_bytes(raw_value.trim(), MAX_HEADER_VALUE_BYTES);
            let val_lower = val_bounded.to_ascii_lowercase();

            if name_lower == "www-authenticate" {
                has_www_authenticate = true;
                if www_authenticate_has_scheme(&val_lower, "bearer") {
                    mechanisms.insert(DetectedAuthMechanism::JwtBearer);
                }
                if www_authenticate_has_scheme(&val_lower, "basic") {
                    mechanisms.insert(DetectedAuthMechanism::BasicAuth);
                }
                if val_lower.contains("oauth") || val_lower.contains("oidc") {
                    mechanisms.insert(DetectedAuthMechanism::OAuth2Oidc);
                }
                if val_lower.contains("mtls") || val_lower.contains("client_cert") {
                    mechanisms.insert(DetectedAuthMechanism::ClientCertMtls);
                }
            } else if name_lower == "set-cookie" {
                analyze_set_cookie(&val_lower, &mut mechanisms);
            } else if name_lower == "location" {
                let scrubbed_loc = self.scrub_endpoint_hint(val_bounded);
                if contains_zero_trust_marker(&val_lower) {
                    mechanisms.insert(DetectedAuthMechanism::ZeroTrustAccessGate);
                    if !scrubbed_loc.is_empty() {
                        login_endpoints.insert(scrubbed_loc.clone());
                    }
                    if has_3xx {
                        has_login_redirect = true;
                    }
                }
                if contains_saml_marker(&val_lower) {
                    mechanisms.insert(DetectedAuthMechanism::Saml2);
                    if !scrubbed_loc.is_empty() {
                        login_endpoints.insert(scrubbed_loc.clone());
                    }
                    if has_3xx {
                        has_login_redirect = true;
                    }
                }
                if contains_oauth_oidc_marker(&val_lower) {
                    mechanisms.insert(DetectedAuthMechanism::OAuth2Oidc);
                    if !scrubbed_loc.is_empty() {
                        login_endpoints.insert(scrubbed_loc.clone());
                    }
                    if has_3xx {
                        has_login_redirect = true;
                    }
                }
                if is_login_path(&val_lower) {
                    if !scrubbed_loc.is_empty() {
                        login_endpoints.insert(scrubbed_loc.clone());
                    }
                    if has_3xx {
                        has_login_redirect = true;
                    }
                }
                if is_signup_path(&val_lower) && !scrubbed_loc.is_empty() {
                    signup_hints.insert(scrubbed_loc);
                }
            } else if name_lower == "access-control-allow-headers" {
                if val_lower.contains("x-api-key")
                    || val_lower.contains("api-key")
                    || val_lower.contains("x-subscription-key")
                    || val_lower.contains("ocp-apim-subscription-key")
                {
                    mechanisms.insert(DetectedAuthMechanism::ApiKeyHeader);
                }
                if val_lower.contains("x-csrf-token") || val_lower.contains("x-xsrf-token") {
                    mechanisms.insert(DetectedAuthMechanism::CsrfTokenProtected);
                }
                if val_lower.contains("x-tenant-id")
                    || val_lower.contains("x-org-id")
                    || val_lower.contains("x-organization-id")
                    || val_lower.contains("x-workspace-id")
                {
                    mechanisms.insert(DetectedAuthMechanism::MultiTenantOrgId);
                }
                if val_lower.contains("authorization") && (has_401 || has_403) {
                    mechanisms.insert(DetectedAuthMechanism::JwtBearer);
                }
            }

            // Header-name / vendor-specific Zero-Trust, CSRF, API-key, or Bot-challenge markers.
            if name_lower.starts_with("cf-access-")
                || name_lower.starts_with("x-goog-iap-")
                || name_lower.starts_with("x-amzn-oidc-")
                || name_lower.starts_with("x-pomerium-")
                || contains_zero_trust_marker(&val_lower)
            {
                mechanisms.insert(DetectedAuthMechanism::ZeroTrustAccessGate);
            }
            if name_lower.contains("csrf") || name_lower.contains("xsrf") {
                mechanisms.insert(DetectedAuthMechanism::CsrfTokenProtected);
            }
            if name_lower == "x-api-key"
                || name_lower == "ocp-apim-subscription-key"
                || name_lower == "x-subscription-key"
            {
                mechanisms.insert(DetectedAuthMechanism::ApiKeyHeader);
            }
            if name_lower == "x-tenant-id"
                || name_lower == "x-org-id"
                || name_lower == "x-organization-id"
                || name_lower == "x-workspace-id"
            {
                mechanisms.insert(DetectedAuthMechanism::MultiTenantOrgId);
            }
            if (name_lower == "cf-mitigated" && val_lower.contains("challenge"))
                || name_lower == "x-datadome"
                || (name_lower == "x-amzn-waf-action"
                    && (val_lower.contains("captcha") || val_lower.contains("challenge")))
            {
                mechanisms.insert(DetectedAuthMechanism::CaptchaOrBotChallenge);
            }
        }

        // 2. Inspect OpenAPI security schemes.
        for scheme in input
            .openapi_security_schemes
            .iter()
            .take(MAX_OBSERVATIONS_PER_VEC)
        {
            let s_lower = scheme.trim().to_ascii_lowercase();
            if s_lower.is_empty() {
                continue;
            }
            if s_lower.contains("mtls")
                || s_lower.contains("mutualtls")
                || s_lower.contains("clientcert")
                || s_lower.contains("client_cert")
                || s_lower.contains("x509")
            {
                mechanisms.insert(DetectedAuthMechanism::ClientCertMtls);
            }
            if s_lower.contains("bearer") || s_lower.contains("jwt") {
                mechanisms.insert(DetectedAuthMechanism::JwtBearer);
            }
            if s_lower.contains("oauth") || s_lower.contains("openid") || s_lower.contains("oidc") {
                mechanisms.insert(DetectedAuthMechanism::OAuth2Oidc);
            }
            if s_lower.contains("saml") {
                mechanisms.insert(DetectedAuthMechanism::Saml2);
            }
            if s_lower.contains("basic") {
                mechanisms.insert(DetectedAuthMechanism::BasicAuth);
            }
            if s_lower.contains("apikey")
                || s_lower.contains("api_key")
                || s_lower.contains("api-key")
                || s_lower.contains("x-api-key")
            {
                mechanisms.insert(DetectedAuthMechanism::ApiKeyHeader);
            }
            if s_lower.contains("cookie") || s_lower.contains("session") {
                mechanisms.insert(DetectedAuthMechanism::SessionCookie);
            }
        }

        // 3. Inspect GraphQL errors.
        let mut has_graphql_auth_error = false;
        for err in input.graphql_errors.iter().take(MAX_OBSERVATIONS_PER_VEC) {
            let e_lower = cap_str_bytes(err.trim(), MAX_HEADER_VALUE_BYTES).to_ascii_lowercase();
            if e_lower.is_empty() {
                continue;
            }
            if contains_graphql_auth_error(&e_lower) {
                has_graphql_auth_error = true;
                mechanisms.insert(DetectedAuthMechanism::GraphQlAuthDirective);
            }
            if e_lower.contains("jwt") || e_lower.contains("bearer") {
                mechanisms.insert(DetectedAuthMechanism::JwtBearer);
            }
            if e_lower.contains("api key")
                || e_lower.contains("api_key")
                || e_lower.contains("x-api-key")
            {
                mechanisms.insert(DetectedAuthMechanism::ApiKeyHeader);
            }
        }

        // 4. Inspect HTML titles and snippets.
        for snippet in input
            .html_titles_and_snippets
            .iter()
            .take(MAX_OBSERVATIONS_PER_VEC)
        {
            let bounded = cap_str_bytes(snippet.trim(), MAX_SNIPPET_BYTES);
            let s_lower = bounded.to_ascii_lowercase();
            if s_lower.is_empty() {
                continue;
            }
            if contains_mtls_marker(&s_lower) {
                mechanisms.insert(DetectedAuthMechanism::ClientCertMtls);
            }
            if contains_zero_trust_marker(&s_lower) {
                mechanisms.insert(DetectedAuthMechanism::ZeroTrustAccessGate);
            }
            if contains_saml_marker(&s_lower) {
                mechanisms.insert(DetectedAuthMechanism::Saml2);
            }
            if contains_oauth_oidc_marker(&s_lower) {
                mechanisms.insert(DetectedAuthMechanism::OAuth2Oidc);
            }
            if contains_csrf_snippet_marker(&s_lower) {
                mechanisms.insert(DetectedAuthMechanism::CsrfTokenProtected);
            }
            if contains_captcha_marker(&s_lower) {
                mechanisms.insert(DetectedAuthMechanism::CaptchaOrBotChallenge);
            }
            if contains_api_key_snippet_marker(&s_lower) {
                mechanisms.insert(DetectedAuthMechanism::ApiKeyHeader);
            }
            if contains_bearer_snippet_marker(&s_lower) {
                mechanisms.insert(DetectedAuthMechanism::JwtBearer);
            }
            if contains_kyc_or_paid_marker(&s_lower) {
                is_kyc_or_paid = true;
            }
            if contains_signup_blocked_marker(&s_lower) {
                signup_explicitly_blocked = true;
            } else if contains_signup_text_marker(&s_lower) {
                signup_text_detected = true;
            }
            // Extract href/action login & signup hints from HTML snippets.
            extract_html_auth_links(
                bounded,
                &self.redactor,
                &mut signup_hints,
                &mut login_endpoints,
            );
        }

        // 5. Inspect ProgramPolicy (test_account_policy, email rules, provisioned requirements).
        let program_email_rule = extract_program_email_rule(
            input.program_policy.as_ref(),
            &input.html_titles_and_snippets,
            &self.redactor,
        );
        if let Some(policy) = &input.program_policy {
            if let Some(note) = &policy.test_account_policy {
                let note_lower =
                    cap_str_bytes(note.trim(), MAX_HEADER_VALUE_BYTES).to_ascii_lowercase();
                if contains_kyc_or_paid_marker(&note_lower) {
                    is_kyc_or_paid = true;
                }
                if contains_provisioned_policy_marker(&note_lower) {
                    policy_requires_provisioned = true;
                    signup_explicitly_blocked = true;
                }
                if contains_self_signup_policy_marker(&note_lower) {
                    policy_encourages_self_signup = true;
                }
            }
        }

        // 6. Inspect base_url and all path lists for multi-tenant, login, signup, OAuth/SAML.
        if is_multi_tenant_or_object_scoped_path(&input.base_url) {
            mechanisms.insert(DetectedAuthMechanism::MultiTenantOrgId);
        }
        for path in input
            .observed_paths
            .iter()
            .chain(input.openapi_anonymous_paths.iter())
            .chain(input.openapi_authenticated_paths.iter())
            .take(MAX_OBSERVATIONS_PER_VEC.saturating_mul(3))
        {
            let trimmed = path.trim();
            if trimmed.is_empty() {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            let scrubbed = self.scrub_endpoint_hint(trimmed);
            if is_multi_tenant_or_object_scoped_path(&lower) {
                mechanisms.insert(DetectedAuthMechanism::MultiTenantOrgId);
            }
            if contains_saml_marker(&lower) {
                mechanisms.insert(DetectedAuthMechanism::Saml2);
            }
            if contains_oauth_oidc_marker(&lower) {
                mechanisms.insert(DetectedAuthMechanism::OAuth2Oidc);
            }
            if is_login_path(&lower) && !scrubbed.is_empty() {
                login_endpoints.insert(scrubbed.clone());
            }
            if is_signup_path(&lower) && !scrubbed.is_empty() {
                signup_hints.insert(scrubbed);
            }
        }

        let is_mtls = mechanisms.contains(&DetectedAuthMechanism::ClientCertMtls);
        let is_zero_trust = mechanisms.contains(&DetectedAuthMechanism::ZeroTrustAccessGate);
        let is_host_tls_or_edge_locked = input.tls_requires_client_cert
            || has_mtls_status
            || (is_zero_trust && !has_2xx)
            || (is_zero_trust && has_login_redirect);

        // Determine whether self-signup is genuinely actionable.
        let self_signup_detected = !signup_explicitly_blocked
            && !is_mtls
            && !is_zero_trust
            && !is_kyc_or_paid
            && !policy_requires_provisioned
            && (!signup_hints.is_empty() || signup_text_detected || policy_encourages_self_signup);

        // 7. Split endpoints cleanly into `unauth_actionable_endpoints` vs `auth_gated_endpoints`.
        let has_auth_wall_signal = has_401
            || has_407
            || has_login_redirect
            || has_graphql_auth_error
            || !input.openapi_authenticated_paths.is_empty()
            || is_mtls
            || is_zero_trust
            || is_kyc_or_paid
            || has_www_authenticate
            || policy_requires_provisioned
            || (has_403
                && (!mechanisms.is_empty()
                    || !login_endpoints.is_empty()
                    || !input.openapi_security_schemes.is_empty()))
            || (!input.openapi_security_schemes.is_empty()
                && input.openapi_anonymous_paths.is_empty());

        let mut unauth_endpoints = BTreeSet::new();
        let mut auth_endpoints = BTreeSet::new();

        // Explicit OpenAPI authenticated paths are always auth-gated.
        for path in input
            .openapi_authenticated_paths
            .iter()
            .take(MAX_OBSERVATIONS_PER_VEC)
        {
            let scrubbed = self.scrub_endpoint_hint(path);
            if !scrubbed.is_empty() {
                auth_endpoints.insert(scrubbed);
            }
        }

        // Explicit OpenAPI anonymous paths are unauth-actionable unless TLS/ZeroTrust blocks host.
        if !is_host_tls_or_edge_locked {
            for path in input
                .openapi_anonymous_paths
                .iter()
                .take(MAX_OBSERVATIONS_PER_VEC)
            {
                let scrubbed = self.scrub_endpoint_hint(path);
                if !scrubbed.is_empty() && !auth_endpoints.contains(&scrubbed) {
                    unauth_endpoints.insert(scrubbed);
                }
            }
        }

        // Partition observed paths conservatively.
        let gate_blocks_generic_root =
            is_host_tls_or_edge_locked || is_kyc_or_paid || is_zero_trust;
        for path in input.observed_paths.iter().take(MAX_OBSERVATIONS_PER_VEC) {
            let scrubbed = self.scrub_endpoint_hint(path);
            if scrubbed.is_empty()
                || auth_endpoints.contains(&scrubbed)
                || unauth_endpoints.contains(&scrubbed)
            {
                continue;
            }
            let lower = scrubbed.to_ascii_lowercase();

            // Login/signup/SSO plumbing endpoints live in `login_endpoints` / `signup_url_hints`,
            // not as business unauth or auth-gated API surface.
            if is_login_path(&lower) || is_signup_path(&lower) {
                continue;
            }

            if is_host_tls_or_edge_locked {
                auth_endpoints.insert(scrubbed);
                continue;
            }

            if is_explicitly_public_path(&lower)
                && (!is_kyc_or_paid || !input.openapi_anonymous_paths.is_empty())
            {
                unauth_endpoints.insert(scrubbed);
            } else if (lower.contains("graphql") && has_graphql_auth_error)
                || (is_likely_auth_gated_path(&lower) && has_auth_wall_signal)
            {
                auth_endpoints.insert(scrubbed);
            } else if !has_auth_wall_signal {
                unauth_endpoints.insert(scrubbed);
            } else if has_2xx && !gate_blocks_generic_root && !is_likely_auth_gated_path(&lower) {
                // On a hybrid target with 2xx responses, non-sensitive paths without tenant/admin
                // segments are treated as unauth-actionable unless only 401/403 was seen.
                if is_root_path(&lower) && (has_login_redirect || !login_endpoints.is_empty()) {
                    // Landing page of a gated app is not treated as an unauth API fast-slice
                    // when no other public route was observed.
                    continue;
                }
                unauth_endpoints.insert(scrubbed);
            } else {
                auth_endpoints.insert(scrubbed);
            }
        }

        // Fallbacks when path lists are sparse.
        let base_path = extract_base_url_path(&input.base_url);
        if !has_auth_wall_signal && unauth_endpoints.is_empty() && !is_host_tls_or_edge_locked {
            unauth_endpoints.insert(base_path.clone());
        }
        if has_auth_wall_signal && auth_endpoints.is_empty() {
            auth_endpoints.insert(base_path);
        }

        let has_unauth_surface = !unauth_endpoints.is_empty() && !is_host_tls_or_edge_locked;
        let has_auth_surface = !auth_endpoints.is_empty() || has_auth_wall_signal;

        // 8. Determine `AuthSurfaceKind` with crisp precedence.
        let surface_kind = if is_mtls && (input.tls_requires_client_cert || !has_unauth_surface) {
            AuthSurfaceKind::MtlsOrHardwareGated
        } else if is_kyc_or_paid && !has_unauth_surface {
            AuthSurfaceKind::KycOrPaidGated
        } else if is_zero_trust && !has_unauth_surface {
            AuthSurfaceKind::ProvisionedTestAccountRequired
        } else if has_unauth_surface && has_auth_surface {
            AuthSurfaceKind::OptionalAuthHybrid
        } else if !has_auth_surface {
            AuthSurfaceKind::UnauthenticatedPublic
        } else if is_mtls {
            AuthSurfaceKind::MtlsOrHardwareGated
        } else if is_kyc_or_paid {
            AuthSurfaceKind::KycOrPaidGated
        } else if is_zero_trust || policy_requires_provisioned {
            AuthSurfaceKind::ProvisionedTestAccountRequired
        } else if self_signup_detected {
            AuthSurfaceKind::SelfServiceRegistration
        } else if mechanisms.contains(&DetectedAuthMechanism::Saml2)
            || mechanisms.contains(&DetectedAuthMechanism::OAuth2Oidc)
        {
            AuthSurfaceKind::OAuthSsoFederated
        } else if mechanisms.contains(&DetectedAuthMechanism::JwtBearer)
            || mechanisms.contains(&DetectedAuthMechanism::ApiKeyHeader)
            || mechanisms.contains(&DetectedAuthMechanism::BasicAuth)
        {
            AuthSurfaceKind::ApiKeyOrBearerToken
        } else {
            AuthSurfaceKind::ProvisionedTestAccountRequired
        };

        // 9. Determine accounts needed (0, 1, or 2 for multi-tenant/BOLA/IDOR AuthResponseDiffer).
        let accounts_needed: u8 = if surface_kind == AuthSurfaceKind::UnauthenticatedPublic {
            0
        } else if mechanisms.contains(&DetectedAuthMechanism::MultiTenantOrgId) {
            2
        } else {
            1
        };

        let has_unauth_fast_slice = matches!(
            surface_kind,
            AuthSurfaceKind::UnauthenticatedPublic | AuthSurfaceKind::OptionalAuthHybrid
        ) && !unauth_endpoints.is_empty();

        // 10. Determine primary execution lane.
        let primary_lane = if accounts_needed == 0 {
            BatchExecutionLane::ImmediateUnauth
        } else if input.available_auth_profiles >= 1 {
            BatchExecutionLane::ImmediateCredentialed
        } else if has_unauth_fast_slice {
            BatchExecutionLane::ImmediateUnauth
        } else if self_signup_detected {
            BatchExecutionLane::SelfServiceAccountQueue
        } else {
            BatchExecutionLane::ProvisionedAccountWaitQueue
        };

        // 11. Estimate EV uplift unlocked by provisioning needed test accounts.
        let estimated_auth_ev_uplift_usd = compute_auth_ev_uplift(
            base_ev_usd,
            surface_kind,
            accounts_needed,
            self_signup_detected,
            auth_endpoints.len(),
            &mechanisms,
        );

        // 12. Compute bounded classification confidence in [0.0, 1.0].
        let confidence = compute_confidence(
            input,
            &mechanisms,
            has_www_authenticate,
            has_mtls_status,
            is_kyc_or_paid,
        );

        // 13. Build explainable rationale lines.
        build_rationale(
            &mut rationale,
            surface_kind,
            accounts_needed,
            self_signup_detected,
            has_unauth_fast_slice,
            input.available_auth_profiles,
            &mechanisms,
            program_email_rule.as_deref(),
            unauth_endpoints.len(),
            auth_endpoints.len(),
            policy_requires_provisioned,
            is_kyc_or_paid,
        );

        TargetFootprint {
            program_id: input.program_id.trim().to_owned(),
            asset_canonical: input.asset_canonical.trim().to_owned(),
            surface_kind,
            mechanisms,
            account_req: TestAccountRequirement {
                accounts_needed,
                self_signup_detected,
                signup_url_hints: signup_hints.into_iter().collect(),
                login_endpoints: login_endpoints.into_iter().collect(),
                program_email_rule,
                unauth_actionable_endpoints: unauth_endpoints.into_iter().collect(),
                auth_gated_endpoints: auth_endpoints.into_iter().collect(),
                estimated_auth_ev_uplift_usd,
                rationale,
            },
            primary_lane,
            has_unauth_fast_slice,
            confidence,
            available_auth_profiles: input.available_auth_profiles,
            base_ev_usd,
        }
    }

    /// Classifies an arbitrary slice of [`TargetFootprintInput`] items deterministically.
    #[must_use]
    pub fn classify_batch(&self, inputs: &[TargetFootprintInput]) -> Vec<TargetFootprint> {
        inputs.iter().map(|item| self.classify(item)).collect()
    }

    fn scrub_endpoint_hint(&self, raw: &str) -> String {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return String::new();
        }
        let bounded = cap_str_bytes(trimmed, MAX_HEADER_VALUE_BYTES);
        self.redactor.scrub(bounded)
    }
}

/// Actionable test-account onboarding item emitted for self-service or provisioned queues.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TestAccountActionItem {
    /// Owning program identifier.
    pub program_id: String,
    /// Canonical asset identifier.
    pub asset_canonical: String,
    /// Queue lane (`SelfServiceAccountQueue` or `ProvisionedAccountWaitQueue`).
    pub lane: BatchExecutionLane,
    /// Number of additional test accounts needed (`1` or `2`).
    pub accounts_needed: u8,
    /// `true` when open self-service registration was detected.
    pub self_signup_detected: bool,
    /// Secret-redacted signup URL/path hints.
    pub signup_url_hints: Vec<String>,
    /// Extracted program email or test-account policy rule.
    pub program_email_rule: Option<String>,
    /// Passively detected authentication mechanisms on this target.
    pub mechanisms: BTreeSet<DetectedAuthMechanism>,
    /// Estimated incremental expected value (USD) unlocked once provisioned.
    pub estimated_auth_ev_uplift_usd: f64,
    /// Explainable rationale supporting this onboarding item.
    pub rationale: Vec<String>,
}

/// Runnable slice of a target assigned to either the immediate unauthenticated or
/// immediate credentialed execution lane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchTargetSlice {
    /// Owning program identifier.
    pub program_id: String,
    /// Canonical asset identifier.
    pub asset_canonical: String,
    /// Assigned execution lane (`ImmediateUnauth` or `ImmediateCredentialed`).
    pub lane: BatchExecutionLane,
    /// Classified auth surface kind of the underlying target.
    pub surface_kind: AuthSurfaceKind,
    /// Actionable endpoints assigned to this lane's workers.
    pub endpoints: Vec<String>,
    /// Total test accounts needed for full auth coverage (`0`, `1`, or `2`).
    pub accounts_needed: u8,
    /// Provisioned [`AuthProfile`] count currently available for this target.
    pub available_auth_profiles: u8,
    /// `true` iff `available_auth_profiles >= 2 && accounts_needed >= 2` on the credentialed lane.
    pub dual_role_ready: bool,
    /// Expected value (USD) attributable to running this slice, used for priority ordering.
    pub expected_ev_usd: f64,
    /// Classifier confidence in `[0.0, 1.0]`.
    pub confidence: f64,
}

/// Worker concurrency split across the two runnable lanes within the [`PodProfile`] cap.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchWorkerAllocation {
    /// Total allocated workers (`unauth_workers + credentialed_workers`, `<= pod cap`).
    pub total_workers: usize,
    /// Workers dedicated to [`BatchExecutionLane::ImmediateUnauth`].
    pub unauth_workers: usize,
    /// Workers dedicated to [`BatchExecutionLane::ImmediateCredentialed`].
    pub credentialed_workers: usize,
}

/// Deterministic shard-scoped batch execution and account-onboarding plan produced by
/// [`BatchLanePartitioner`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchPartitionPlan {
    /// Hardware pod profile whose concurrency ceiling was enforced.
    pub pod_profile: PodProfile,
    /// Fleet shard configuration used to filter owned assets.
    pub shard: ShardConfig,
    /// Total footprints inspected in the input batch.
    pub targets_seen: usize,
    /// Footprints owned by `shard` via Jump Consistent Hashing.
    pub targets_owned_by_shard: usize,
    /// Footprints skipped because another shard owns them (or `shard` is invalid).
    pub targets_skipped_other_shards: usize,
    /// Immediately runnable unauthenticated target slices (includes pure-unauth targets AND
    /// the public fast-slice of [`AuthSurfaceKind::OptionalAuthHybrid`] targets).
    pub immediate_unauth: Vec<BatchTargetSlice>,
    /// Immediately runnable credentialed target slices (`available_auth_profiles >= 1`).
    pub immediate_credentialed: Vec<BatchTargetSlice>,
    /// Self-service account creation queue sorted by `estimated_auth_ev_uplift_usd DESC`.
    pub self_service_account_queue: Vec<TestAccountActionItem>,
    /// Provisioned/SSO/KYC/mTLS wait queue sorted by `estimated_auth_ev_uplift_usd DESC`.
    pub provisioned_account_wait_queue: Vec<TestAccountActionItem>,
    /// Conservation-checked worker split across `immediate_unauth` and `immediate_credentialed`.
    pub worker_allocation: BatchWorkerAllocation,
    /// Estimated wasted `401`/`302 /login` auth-wall probes avoided by lane partitioning.
    pub wasted_auth_wall_probes_avoided: u64,
    /// Total incremental expected value (USD) unlocked if all queued test accounts are provisioned.
    pub total_unlocked_ev_if_provisioned_usd: f64,
}

/// Parallel batch-processing lane partitioner respecting [`PodProfile`] concurrency caps
/// and [`ShardConfig`] Jump Consistent Hashing ownership.
#[derive(Debug, Clone, Copy, Default)]
pub struct BatchLanePartitioner {
    max_workers_override: Option<usize>,
}

impl BatchLanePartitioner {
    /// Creates a new [`BatchLanePartitioner`] using the full [`PodProfile`] worker budget.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_workers_override: None,
        }
    }

    /// Creates a [`BatchLanePartitioner`] with an additional soft worker cap (always clamped
    /// to never exceed `pod_profile.budget().max_external_procs`).
    #[must_use]
    pub const fn with_max_workers_cap(max_workers_cap: usize) -> Self {
        Self {
            max_workers_override: Some(max_workers_cap),
        }
    }

    /// Partitions a batch of [`TargetFootprint`] items into shard-owned runnable lanes and
    /// EV-prioritized test-account onboarding queues.
    #[must_use]
    pub fn partition(
        &self,
        footprints: &[TargetFootprint],
        pod_profile: PodProfile,
        shard: ShardConfig,
    ) -> BatchPartitionPlan {
        let mut immediate_unauth = Vec::new();
        let mut immediate_credentialed = Vec::new();
        let mut self_service_account_queue = Vec::new();
        let mut provisioned_account_wait_queue = Vec::new();

        let mut targets_owned_by_shard = 0_usize;
        let mut targets_skipped_other_shards = 0_usize;
        let mut wasted_auth_wall_probes_avoided = 0_u64;

        for fp in footprints {
            if !shard.owns_asset(&fp.program_id, &fp.asset_canonical) {
                targets_skipped_other_shards = targets_skipped_other_shards.saturating_add(1);
                continue;
            }
            targets_owned_by_shard = targets_owned_by_shard.saturating_add(1);

            let base_ev = sanitize_ev_usd(fp.base_ev_usd);
            let full_uplift = sanitize_ev_usd(fp.account_req.estimated_auth_ev_uplift_usd);
            let confidence = sanitize_unit_f64(fp.confidence);

            // 1. Immediate unauthenticated slice (pure-unauth AND OptionalAuthHybrid unauth slice).
            if fp.has_unauth_fast_slice && !fp.account_req.unauth_actionable_endpoints.is_empty() {
                let unauth_ev = if fp.surface_kind == AuthSurfaceKind::OptionalAuthHybrid {
                    sanitize_ev_usd(base_ev * 0.50)
                } else {
                    base_ev
                };
                immediate_unauth.push(BatchTargetSlice {
                    program_id: fp.program_id.clone(),
                    asset_canonical: fp.asset_canonical.clone(),
                    lane: BatchExecutionLane::ImmediateUnauth,
                    surface_kind: fp.surface_kind,
                    endpoints: fp.account_req.unauth_actionable_endpoints.clone(),
                    accounts_needed: fp.account_req.accounts_needed,
                    available_auth_profiles: fp.available_auth_profiles,
                    dual_role_ready: false,
                    expected_ev_usd: unauth_ev,
                    confidence,
                });
            }

            // 2. Immediate credentialed slice (`available_auth_profiles >= 1` on auth-bearing targets).
            if fp.available_auth_profiles >= 1 && fp.account_req.accounts_needed >= 1 {
                let dual_role_ready =
                    fp.available_auth_profiles >= 2 && fp.account_req.accounts_needed >= 2;
                let cred_endpoints = if !fp.account_req.auth_gated_endpoints.is_empty() {
                    fp.account_req.auth_gated_endpoints.clone()
                } else {
                    vec!["/".to_owned()]
                };
                let cred_ev = if dual_role_ready || fp.account_req.accounts_needed <= 1 {
                    sanitize_ev_usd(base_ev + full_uplift)
                } else {
                    sanitize_ev_usd(base_ev + full_uplift * 0.55)
                };
                immediate_credentialed.push(BatchTargetSlice {
                    program_id: fp.program_id.clone(),
                    asset_canonical: fp.asset_canonical.clone(),
                    lane: BatchExecutionLane::ImmediateCredentialed,
                    surface_kind: fp.surface_kind,
                    endpoints: cred_endpoints,
                    accounts_needed: fp.account_req.accounts_needed,
                    available_auth_profiles: fp.available_auth_profiles,
                    dual_role_ready,
                    expected_ev_usd: cred_ev,
                    confidence,
                });
            }

            // 3. Account onboarding queues whenever `available_auth_profiles < accounts_needed`.
            let missing_accounts = fp
                .account_req
                .accounts_needed
                .saturating_sub(fp.available_auth_profiles);
            if missing_accounts > 0 {
                // Count wasted unauthenticated auth-wall probes avoided when zero creds exist.
                if fp.available_auth_profiles == 0 {
                    let gated_count = fp.account_req.auth_gated_endpoints.len().max(1) as u64;
                    let endpoint_savings =
                        gated_count.saturating_mul(PROBES_PER_AUTH_GATED_ENDPOINT);
                    let avoided = if fp.has_unauth_fast_slice {
                        endpoint_savings
                    } else {
                        endpoint_savings.max(MIN_PROBES_PER_AUTH_WALL_HOST)
                    };
                    wasted_auth_wall_probes_avoided =
                        wasted_auth_wall_probes_avoided.saturating_add(avoided);
                }

                let (action_uplift, mut action_rationale) = if fp.available_auth_profiles >= 1 {
                    let mut r = fp.account_req.rationale.clone();
                    r.push(
                        "1 of 2 accounts available; 1 additional peer account unlocks dual-role BOLA/IDOR AuthResponseDiffer"
                            .to_owned(),
                    );
                    (sanitize_ev_usd(full_uplift * 0.45), r)
                } else {
                    (full_uplift, fp.account_req.rationale.clone())
                };

                let queue_lane = if fp.account_req.self_signup_detected {
                    BatchExecutionLane::SelfServiceAccountQueue
                } else {
                    BatchExecutionLane::ProvisionedAccountWaitQueue
                };

                if action_rationale.is_empty() {
                    action_rationale.push(format!(
                        "requires {missing_accounts} test account(s) for authenticated analysis"
                    ));
                }

                let action = TestAccountActionItem {
                    program_id: fp.program_id.clone(),
                    asset_canonical: fp.asset_canonical.clone(),
                    lane: queue_lane,
                    accounts_needed: missing_accounts,
                    self_signup_detected: fp.account_req.self_signup_detected,
                    signup_url_hints: fp.account_req.signup_url_hints.clone(),
                    program_email_rule: fp.account_req.program_email_rule.clone(),
                    mechanisms: fp.mechanisms.clone(),
                    estimated_auth_ev_uplift_usd: action_uplift,
                    rationale: action_rationale,
                };

                if queue_lane == BatchExecutionLane::SelfServiceAccountQueue {
                    self_service_account_queue.push(action);
                } else {
                    provisioned_account_wait_queue.push(action);
                }
            }
        }

        // Deterministic ordering: EV DESC, then program_id ASC, then asset_canonical ASC.
        sort_slices_desc(&mut immediate_unauth);
        sort_slices_desc(&mut immediate_credentialed);
        sort_action_items_desc(&mut self_service_account_queue);
        sort_action_items_desc(&mut provisioned_account_wait_queue);

        let total_unlocked_ev_if_provisioned_usd = sanitize_ev_sum(
            self_service_account_queue
                .iter()
                .chain(provisioned_account_wait_queue.iter())
                .map(|item| item.estimated_auth_ev_uplift_usd),
        );

        let pod_cap = pod_profile.budget().max_external_procs;
        let effective_cap = match self.max_workers_override {
            Some(cap) => cap.min(pod_cap),
            None => pod_cap,
        };
        let worker_allocation =
            allocate_workers(effective_cap, &immediate_unauth, &immediate_credentialed);

        BatchPartitionPlan {
            pod_profile,
            shard,
            targets_seen: footprints.len(),
            targets_owned_by_shard,
            targets_skipped_other_shards,
            immediate_unauth,
            immediate_credentialed,
            self_service_account_queue,
            provisioned_account_wait_queue,
            worker_allocation,
            wasted_auth_wall_probes_avoided,
            total_unlocked_ev_if_provisioned_usd,
        }
    }

    /// Convenience pipeline classifying raw [`TargetFootprintInput`] items and immediately
    /// partitioning them for `pod_profile` and `shard`.
    #[must_use]
    pub fn classify_and_partition(
        &self,
        classifier: &TargetFootprintClassifier,
        inputs: &[TargetFootprintInput],
        pod_profile: PodProfile,
        shard: ShardConfig,
    ) -> BatchPartitionPlan {
        let footprints = classifier.classify_batch(inputs);
        self.partition(&footprints, pod_profile, shard)
    }
}

// ---------------------------------------------------------------------------
// Internal deterministic scoring, allocation, and passive signal helpers
// ---------------------------------------------------------------------------

fn sanitize_ev_usd(value: f64) -> f64 {
    if !value.is_finite() || value <= 0.0 {
        0.0
    } else {
        value.min(MAX_REASONABLE_EV_USD)
    }
}

fn sanitize_unit_f64(value: f64) -> f64 {
    if !value.is_finite() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

fn sanitize_ev_sum<I>(iter: I) -> f64
where
    I: IntoIterator<Item = f64>,
{
    let mut sum = 0.0_f64;
    for v in iter {
        let clean = sanitize_ev_usd(v);
        let next = sum + clean;
        if next.is_finite() {
            sum = next;
        }
    }
    if sum.is_finite() && sum >= 0.0 {
        sum
    } else {
        0.0
    }
}

fn cap_str_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn sort_slices_desc(slices: &mut [BatchTargetSlice]) {
    slices.sort_by(|a, b| {
        b.expected_ev_usd
            .total_cmp(&a.expected_ev_usd)
            .then_with(|| a.program_id.cmp(&b.program_id))
            .then_with(|| a.asset_canonical.cmp(&b.asset_canonical))
    });
}

fn sort_action_items_desc(items: &mut [TestAccountActionItem]) {
    items.sort_by(|a, b| {
        b.estimated_auth_ev_uplift_usd
            .total_cmp(&a.estimated_auth_ev_uplift_usd)
            .then_with(|| a.program_id.cmp(&b.program_id))
            .then_with(|| a.asset_canonical.cmp(&b.asset_canonical))
    });
}

fn allocate_workers(
    effective_cap: usize,
    immediate_unauth: &[BatchTargetSlice],
    immediate_credentialed: &[BatchTargetSlice],
) -> BatchWorkerAllocation {
    let u_cnt = immediate_unauth.len();
    let c_cnt = immediate_credentialed.len();

    if effective_cap == 0 || (u_cnt == 0 && c_cnt == 0) {
        return BatchWorkerAllocation {
            total_workers: 0,
            unauth_workers: 0,
            credentialed_workers: 0,
        };
    }

    if u_cnt == 0 {
        let cred = effective_cap.min(c_cnt);
        return BatchWorkerAllocation {
            total_workers: cred,
            unauth_workers: 0,
            credentialed_workers: cred,
        };
    }

    if c_cnt == 0 {
        let unauth = effective_cap.min(u_cnt);
        return BatchWorkerAllocation {
            total_workers: unauth,
            unauth_workers: unauth,
            credentialed_workers: 0,
        };
    }

    let total_workers = effective_cap.min(u_cnt.saturating_add(c_cnt));
    let u_ev = sanitize_ev_sum(immediate_unauth.iter().map(|s| s.expected_ev_usd));
    let c_ev = sanitize_ev_sum(immediate_credentialed.iter().map(|s| s.expected_ev_usd));

    if total_workers == 1 {
        return if c_ev > u_ev {
            BatchWorkerAllocation {
                total_workers: 1,
                unauth_workers: 0,
                credentialed_workers: 1,
            }
        } else {
            BatchWorkerAllocation {
                total_workers: 1,
                unauth_workers: 1,
                credentialed_workers: 0,
            }
        };
    }

    // Reserve 1 worker per active lane so neither runnable lane starves.
    let rem = total_workers - 2;
    let u_rem_cap = u_cnt - 1;
    let c_rem_cap = c_cnt - 1;

    let (u_weight, c_weight) = if u_ev + c_ev > 0.0 {
        (u_ev, c_ev)
    } else {
        (u_cnt as f64, c_cnt as f64)
    };
    let denom = u_weight + c_weight;
    let u_share = if denom > 0.0 && denom.is_finite() {
        (u_weight / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };

    let raw_u_extra = ((rem as f64) * u_share).round();
    let desired_u_extra = if raw_u_extra.is_finite() && raw_u_extra >= 0.0 {
        raw_u_extra.min(rem as f64) as usize
    } else {
        rem / 2
    };

    let hi = u_rem_cap.min(rem);
    let lo = rem.saturating_sub(c_rem_cap).min(hi);
    let u_extra = desired_u_extra.clamp(lo, hi);
    let c_extra = rem - u_extra;

    BatchWorkerAllocation {
        total_workers,
        unauth_workers: 1 + u_extra,
        credentialed_workers: 1 + c_extra,
    }
}

fn compute_auth_ev_uplift(
    base_ev_usd: f64,
    surface_kind: AuthSurfaceKind,
    accounts_needed: u8,
    self_signup_detected: bool,
    auth_gated_count: usize,
    mechanisms: &BTreeSet<DetectedAuthMechanism>,
) -> f64 {
    let base = sanitize_ev_usd(base_ev_usd);
    if accounts_needed == 0 || base == 0.0 {
        return 0.0;
    }

    let role_mult = if accounts_needed >= 2 { 1.35 } else { 0.75 };
    let endpoint_bonus = 0.05 * (auth_gated_count.min(10) as f64);
    let mut mech_bonus = 0.0_f64;
    if mechanisms.contains(&DetectedAuthMechanism::GraphQlAuthDirective) {
        mech_bonus += 0.20;
    }
    if mechanisms.contains(&DetectedAuthMechanism::JwtBearer)
        || mechanisms.contains(&DetectedAuthMechanism::OAuth2Oidc)
    {
        mech_bonus += 0.15;
    }

    let hybrid_factor = if surface_kind == AuthSurfaceKind::OptionalAuthHybrid {
        0.85
    } else {
        1.0
    };

    let friction_factor = match surface_kind {
        AuthSurfaceKind::UnauthenticatedPublic => 0.0,
        AuthSurfaceKind::SelfServiceRegistration => 1.0,
        AuthSurfaceKind::OptionalAuthHybrid => {
            if self_signup_detected {
                1.0
            } else {
                0.88
            }
        }
        AuthSurfaceKind::OAuthSsoFederated | AuthSurfaceKind::ApiKeyOrBearerToken => 0.90,
        AuthSurfaceKind::ProvisionedTestAccountRequired => 0.85,
        AuthSurfaceKind::KycOrPaidGated => 0.65,
        AuthSurfaceKind::MtlsOrHardwareGated => 0.60,
    };

    let uplift = base * (role_mult + endpoint_bonus + mech_bonus) * hybrid_factor * friction_factor;
    if uplift.is_finite() && uplift >= 0.0 {
        uplift
    } else {
        0.0
    }
}

fn compute_confidence(
    input: &TargetFootprintInput,
    mechanisms: &BTreeSet<DetectedAuthMechanism>,
    has_www_authenticate: bool,
    has_mtls_status: bool,
    is_kyc_or_paid: bool,
) -> f64 {
    let mut conf = 0.35_f64;

    if !input.observed_statuses.is_empty() {
        conf += 0.14;
    }
    if !input.response_headers.is_empty() {
        conf += 0.12;
    }
    let has_openapi = !input.openapi_security_schemes.is_empty()
        || !input.openapi_anonymous_paths.is_empty()
        || !input.openapi_authenticated_paths.is_empty();
    if has_openapi {
        conf += 0.16;
    }
    if !input.observed_paths.is_empty() {
        conf += 0.08;
    }
    if !input.html_titles_and_snippets.is_empty() {
        conf += 0.08;
    }
    if !input.graphql_errors.is_empty() {
        conf += 0.08;
    }
    if input.program_policy.is_some() {
        conf += 0.05;
    }
    if !mechanisms.is_empty() {
        conf += 0.06;
    }
    if has_www_authenticate {
        conf += 0.08;
    }
    if is_kyc_or_paid {
        conf += 0.08;
    }
    if input.tls_requires_client_cert || has_mtls_status {
        conf = conf.max(0.92);
    }
    if mechanisms.contains(&DetectedAuthMechanism::ZeroTrustAccessGate) {
        conf = conf.max(0.88);
    }
    if mechanisms.contains(&DetectedAuthMechanism::CaptchaOrBotChallenge) && !has_openapi {
        conf -= 0.12;
    }

    sanitize_unit_f64(conf)
}

#[allow(clippy::too_many_arguments)]
fn build_rationale(
    rationale: &mut Vec<String>,
    surface_kind: AuthSurfaceKind,
    accounts_needed: u8,
    self_signup_detected: bool,
    has_unauth_fast_slice: bool,
    available_auth_profiles: u8,
    mechanisms: &BTreeSet<DetectedAuthMechanism>,
    email_rule: Option<&str>,
    unauth_count: usize,
    auth_count: usize,
    policy_requires_provisioned: bool,
    is_kyc_or_paid: bool,
) {
    rationale.push(format!(
        "classified as {surface_kind:?} (unauth_endpoints={unauth_count}, auth_gated_endpoints={auth_count}, accounts_needed={accounts_needed})"
    ));
    if has_unauth_fast_slice {
        rationale.push(format!(
            "unauthenticated fast-slice enabled for {unauth_count} actionable endpoint(s)"
        ));
    }
    if available_auth_profiles >= 1 && accounts_needed >= 1 {
        if available_auth_profiles >= 2 && accounts_needed >= 2 {
            rationale.push(format!(
                "{available_auth_profiles} authorized profiles available; dual-role BOLA/IDOR ready"
            ));
        } else {
            rationale.push(format!(
                "{available_auth_profiles} authorized profile(s) available for immediate credentialed lane"
            ));
        }
    }
    if mechanisms.contains(&DetectedAuthMechanism::MultiTenantOrgId) {
        rationale.push(
            "multi-tenant/object-scoped routes detected; 2 accounts recommended for AuthResponseDiffer BOLA/IDOR checks"
                .to_owned(),
        );
    }
    if mechanisms.contains(&DetectedAuthMechanism::ZeroTrustAccessGate) {
        rationale.push(
            "zero-trust edge access gate detected; requires authorized access provisioning"
                .to_owned(),
        );
    }
    if mechanisms.contains(&DetectedAuthMechanism::CaptchaOrBotChallenge) {
        rationale.push(
            "anti-bot/CAPTCHA challenge observed; interactive or policy-approved session required"
                .to_owned(),
        );
    }
    if is_kyc_or_paid {
        rationale.push(
            "KYC identity verification or paid billing gate detected; manual/program onboarding required"
                .to_owned(),
        );
    }
    if policy_requires_provisioned {
        rationale.push("program policy specifies provisioned/requested test accounts".to_owned());
    }
    if self_signup_detected {
        rationale.push(
            "self-service registration detected for researcher test account creation".to_owned(),
        );
    }
    if let Some(rule) = email_rule {
        rationale.push(format!("program test-account email rule: {rule}"));
    }
}

/// Checks whether a `WWW-Authenticate` header value advertises `scheme` as an auth scheme
/// token (outside quoted parameter values like `realm="basic-app"`).
fn www_authenticate_has_scheme(val_lower: &str, scheme: &str) -> bool {
    let bytes = val_lower.as_bytes();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut segment_start = 0_usize;

    for (idx, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        if b == b'\\' && in_quotes {
            escaped = true;
            continue;
        }
        if b == b'"' {
            in_quotes = !in_quotes;
            continue;
        }
        if !in_quotes && b == b',' {
            if segment_starts_with_scheme(&val_lower[segment_start..idx], scheme) {
                return true;
            }
            segment_start = idx + 1;
        }
    }
    segment_starts_with_scheme(&val_lower[segment_start..], scheme)
}

fn segment_starts_with_scheme(segment: &str, scheme: &str) -> bool {
    let trimmed = segment.trim();
    if trimmed == scheme {
        return true;
    }
    if let Some(rest) = trimmed.strip_prefix(scheme) {
        return rest
            .as_bytes()
            .first()
            .is_some_and(|b| b.is_ascii_whitespace());
    }
    false
}

fn analyze_set_cookie(val_lower: &str, mechanisms: &mut BTreeSet<DetectedAuthMechanism>) {
    let cookie_name = val_lower.split('=').next().unwrap_or_default().trim();
    if cookie_name.is_empty() {
        return;
    }

    if cookie_name == "cf_authorization"
        || cookie_name.starts_with("cf_app_session")
        || cookie_name == "gcp_iap_uid"
        || cookie_name.starts_with("_pomerium")
    {
        mechanisms.insert(DetectedAuthMechanism::ZeroTrustAccessGate);
        mechanisms.insert(DetectedAuthMechanism::SessionCookie);
    }

    if cookie_name.contains("csrf")
        || cookie_name.contains("xsrf")
        || cookie_name == "__requestverificationtoken"
    {
        mechanisms.insert(DetectedAuthMechanism::CsrfTokenProtected);
        return;
    }

    const SESSION_COOKIE_PATTERNS: &[&str] = &[
        "session",
        "sess",
        "jsessionid",
        "phpsessid",
        "aspsessionid",
        "connect.sid",
        "next-auth",
        "auth_token",
        "auth_session",
        "auth0",
        "okta",
        "remember_me",
        "wordpress_logged_in",
        "kc_restart",
        "rack.session",
        "laravel_session",
        "_gitlab_session",
        "sid",
    ];
    const BENIGN_COOKIE_NAMES: &[&str] = &[
        "_ga",
        "_gid",
        "_gat",
        "_fbp",
        "lang",
        "locale",
        "theme",
        "consent",
        "cookieconsent",
        "tz",
        "timezone",
        "currency",
        "ab_test",
    ];

    if BENIGN_COOKIE_NAMES
        .iter()
        .any(|b| cookie_name == *b || cookie_name.starts_with(&format!("{b}_")))
    {
        return;
    }

    let name_matches_session = SESSION_COOKIE_PATTERNS.iter().any(|pat| {
        if *pat == "sid" {
            cookie_name == "sid"
                || cookie_name.ends_with("_sid")
                || cookie_name.ends_with(".sid")
                || cookie_name.ends_with("-sid")
        } else {
            cookie_name.contains(pat)
        }
    });

    let is_httponly_auth_hint = val_lower.contains("httponly")
        && (cookie_name.contains("auth")
            || cookie_name.contains("token")
            || cookie_name.contains("login")
            || cookie_name.contains("jwt")
            || cookie_name.contains("user")
            || cookie_name.contains("acct"));

    if name_matches_session || is_httponly_auth_hint {
        mechanisms.insert(DetectedAuthMechanism::SessionCookie);
    }
}

fn contains_mtls_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "client certificate required",
        "ssl certificate required",
        "no required ssl certificate was sent",
        "client cert required",
        "mutual tls",
        "mtls required",
        "smart card required",
        "piv/cac",
        "hardware security key required",
        "yubikey required",
        "bad ssl certificate",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn contains_zero_trust_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "cloudflareaccess.com",
        "cloudflare access",
        "cf_authorization",
        "cf-access-",
        "sign in with cloudflare",
        "okta access gateway",
        "access.okta.com",
        "identity-aware proxy",
        "iap.googleapis.com",
        "x-goog-iap-",
        "gcp_iap_uid",
        "beyondcorp",
        "pomerium",
        "vouch-proxy",
        "oauth2-proxy",
        "twingate",
        "zscaler private access",
        "zero trust access",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn contains_saml_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "samlrequest",
        "samlresponse",
        "urn:oasis:names:tc:saml",
        "/saml/",
        "/saml2/",
        "/sso/saml",
        "acs/saml",
        "adfs/ls",
        "shibboleth",
        "pingfederate",
        "okta.com/app/",
        "saml 2.0",
        "saml2",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn contains_oauth_oidc_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "/.well-known/openid-configuration",
        "/.well-known/oauth-authorization-server",
        "/oauth/",
        "/oauth2/",
        "response_type=code",
        "response_type=token",
        "openid connect",
        "auth0.com",
        "okta.com/oauth2",
        "login.microsoftonline.com",
        "accounts.google.com/o/oauth2",
        "amazoncognito.com",
        "keycloak",
        "sign in with sso",
        "continue with sso",
        "single sign-on",
        "sign in with okta",
        "sign in with google",
        "sign in with github",
        "oidc",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn contains_csrf_snippet_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "csrfmiddlewaretoken",
        "csrf-token",
        "xsrf-token",
        "x-csrf-token",
        "x-xsrf-token",
        "authenticity_token",
        "__requestverificationtoken",
        "name=\"_csrf\"",
        "name='_csrf'",
        "anti-forgery",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn contains_captcha_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "just a moment...",
        "checking your browser",
        "challenges.cloudflare.com",
        "cf-turnstile",
        "turnstile",
        "g-recaptcha",
        "recaptcha",
        "hcaptcha",
        "arkoselabs",
        "funcaptcha",
        "datadome",
        "perimeterx",
        "px-captcha",
        "geetest",
        "verify you are human",
        "attention required! | cloudflare",
        "aws-waf-captcha",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn contains_api_key_snippet_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "x-api-key",
        "missing api key",
        "invalid api key",
        "api key required",
        "api_key required",
        "ocp-apim-subscription-key",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn contains_bearer_snippet_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "missing bearer",
        "bearer token",
        "invalid jwt",
        "jwt expired",
        "jwt malformed",
        "authorization header required",
        "missing authorization header",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn contains_graphql_auth_error(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "unauthenticated",
        "unauthorized",
        "forbidden",
        "not authorized",
        "authentication required",
        "login required",
        "must be logged in",
        "access denied",
        "permission denied",
        "requires authentication",
        "invalid token",
        "auth_error",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn contains_kyc_or_paid_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "kyc",
        "know your customer",
        "identity verification",
        "verify your identity",
        "government id",
        "government-issued id",
        "photo id required",
        "passport number",
        "passport or driver",
        "driver's license",
        "national id",
        "ssn required",
        "social security number",
        "onfido",
        "jumio",
        "veriff",
        "sumsub",
        "persona verification",
        "plaid link",
        "connect your bank",
        "bank account verification",
        "accredited investor",
        "credit card required",
        "paid subscription required",
        "paid account required",
        "subscription required to access",
        "no free tier",
        "purchase a license",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn contains_signup_blocked_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "invite only",
        "invite-only",
        "invitation only",
        "invitation-only",
        "no self-registration",
        "no self-signup",
        "self-registration is disabled",
        "sign up is disabled",
        "signup is disabled",
        "registration is disabled",
        "registration closed",
        "contact sales",
        "request a demo",
        "request access",
        "employees only",
        "internal use only",
        "authorized personnel only",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn contains_signup_text_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "create account",
        "create an account",
        "create free account",
        "sign up",
        "signup",
        "register now",
        "register a new account",
        "get started free",
        "start free trial",
        "open registration",
        "don't have an account",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn contains_provisioned_policy_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "request credentials",
        "request test account",
        "request a test account",
        "provided by program",
        "credentials will be provided",
        "test accounts are provided",
        "provisioned",
        "contact triage",
        "submit a ticket",
        "manual approval",
        "sandbox credentials",
        "request access",
        "no self-registration",
        "no self-signup",
        "invite only",
        "invite-only",
        "invitation only",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn contains_self_signup_policy_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        "+wearehackerone.com",
        "@wearehackerone.com",
        "+bugcrowdninja.com",
        "@bugcrowdninja.com",
        "+intigriti.me",
        "@intigriti.me",
        "+yeswehack",
        "@yeswehack",
        "create your own",
        "self-register",
        "self-signup",
        "sign up using",
        "register using",
        "register your own",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

fn path_segments(raw_url_or_path: &str) -> Vec<String> {
    let trimmed = raw_url_or_path.trim();
    let without_scheme = if let Some(pos) = trimmed.find("://") {
        let after = &trimmed[pos + 3..];
        match after.find('/') {
            Some(slash) => &after[slash..],
            None => "/",
        }
    } else {
        trimmed
    };
    let path_only = without_scheme.split(['?', '#']).next().unwrap_or_default();
    path_only
        .split('/')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

fn is_root_path(raw: &str) -> bool {
    path_segments(raw).is_empty()
}

fn is_login_path(raw: &str) -> bool {
    let segs = path_segments(raw);
    if segs.is_empty() {
        return false;
    }
    const LOGIN_SEGS: &[&str] = &[
        "login",
        "signin",
        "sign-in",
        "sign_in",
        "log-in",
        "log_in",
        "sso",
        "saml",
        "saml2",
        "authorize",
        "logout",
        "signout",
    ];
    if segs.iter().any(|s| LOGIN_SEGS.contains(&s.as_str())) {
        return true;
    }
    segs.windows(2)
        .any(|w| (w[0] == "session" && w[1] == "new") || (w[0] == "cdn-cgi" && w[1] == "access"))
}

fn is_signup_path(raw: &str) -> bool {
    let segs = path_segments(raw);
    if segs.is_empty() {
        return false;
    }
    const SIGNUP_SEGS: &[&str] = &[
        "signup",
        "sign-up",
        "sign_up",
        "register",
        "registration",
        "create-account",
        "create_account",
        "join",
        "free-trial",
        "try-free",
    ];
    segs.iter().any(|s| SIGNUP_SEGS.contains(&s.as_str()))
}

fn is_explicitly_public_path(raw: &str) -> bool {
    let segs = path_segments(raw);
    if segs.is_empty() {
        return false;
    }
    const PUBLIC_SEGS: &[&str] = &[
        "status",
        "health",
        "healthz",
        "ready",
        "readyz",
        "livez",
        "ping",
        "version",
        "docs",
        "swagger",
        "openapi",
        "openapi.json",
        "swagger.json",
        "api-docs",
        "robots.txt",
        "sitemap.xml",
        "security.txt",
        "public",
        "static",
        "assets",
        "pricing",
        "about",
        "blog",
        "catalog",
        "products",
        "search",
        "feed",
        "rss",
        "jwks.json",
        "openid-configuration",
    ];
    if segs[0] == ".well-known" {
        return true;
    }
    // Only treat as public if no multi-tenant/admin/private segment is also present.
    if is_multi_tenant_or_object_scoped_path(raw)
        || segs.iter().any(|s| {
            matches!(
                s.as_str(),
                "private" | "internal" | "billing" | "secret" | "secrets"
            )
        })
    {
        return false;
    }
    segs.iter().any(|s| PUBLIC_SEGS.contains(&s.as_str()))
}

fn is_likely_auth_gated_path(raw: &str) -> bool {
    if is_multi_tenant_or_object_scoped_path(raw) {
        return true;
    }
    let segs = path_segments(raw);
    const GATED_SEGS: &[&str] = &[
        "private",
        "internal",
        "billing",
        "dashboard",
        "settings",
        "profile",
        "me",
        "account",
        "accounts",
        "invoices",
        "orders",
        "secrets",
        "tokens",
        "keys",
        "audit",
        "console",
        "manage",
        "export",
        "webhooks",
    ];
    segs.iter().any(|s| GATED_SEGS.contains(&s.as_str()))
}

/// Detects multi-tenant, object-scoped, or privileged role paths warranting dual-account
/// `AuthResponseDiffer` BOLA/IDOR checks (e.g. `/orgs/{id}`, `/users/{id}`, `/tenants/`,
/// `/projects/{id}`, `/admin`).
fn is_multi_tenant_or_object_scoped_path(raw: &str) -> bool {
    let segs = path_segments(raw);
    if segs.is_empty() {
        return false;
    }

    // Standalone multi-tenant or privileged-role segments.
    const STANDALONE_MULTI_TENANT: &[&str] = &[
        "tenants",
        "tenant",
        "admin",
        "admins",
        "organizations",
        "workspaces",
        "rbac",
        "impersonate",
    ];
    if segs
        .iter()
        .any(|s| STANDALONE_MULTI_TENANT.contains(&s.as_str()))
    {
        return true;
    }

    // Collection segments that indicate object/tenant scoping when followed by an identifier
    // or sub-resource (e.g. `/orgs/{id}`, `/orgs/123/billing`, `/users/{id}`, `/projects/{id}`).
    const SCOPED_COLLECTIONS: &[&str] = &[
        "orgs",
        "org",
        "organization",
        "workspace",
        "users",
        "user",
        "members",
        "member",
        "projects",
        "project",
        "teams",
        "team",
        "groups",
        "group",
        "accounts",
        "account",
        "invoices",
        "orders",
        "customers",
        "subscriptions",
        "documents",
        "tickets",
        "patients",
    ];

    for (idx, seg) in segs.iter().enumerate() {
        if SCOPED_COLLECTIONS.contains(&seg.as_str()) {
            if let Some(next) = segs.get(idx + 1) {
                if !is_login_path(next) && !is_signup_path(next) {
                    return true;
                }
            }
        }
        // Explicit path template parameters like `{orgId}`, `{tenant_id}`, `{userId}`, `{projectId}`.
        let is_param_seg = (seg.starts_with('{') && seg.ends_with('}'))
            || seg.starts_with(':')
            || (seg.starts_with('<') && seg.ends_with('>'));
        if is_param_seg
            && (seg.contains("org")
                || seg.contains("tenant")
                || seg.contains("user")
                || seg.contains("project")
                || seg.contains("account")
                || seg.contains("workspace")
                || seg.contains("team"))
        {
            return true;
        }
    }

    false
}

fn extract_base_url_path(base_url: &str) -> String {
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        return "/".to_owned();
    }
    if let Some(pos) = trimmed.find("://") {
        let after = &trimmed[pos + 3..];
        if let Some(slash) = after.find('/') {
            let path = after[slash..].split(['?', '#']).next().unwrap_or("/");
            if !path.is_empty() {
                return path.to_owned();
            }
        }
    }
    "/".to_owned()
}

fn email_rule_regex() -> &'static Option<Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)([+@](?:wearehackerone\.com|bugcrowdninja\.com|intigriti\.me|yeswehack(?:\.ninja|\.com)?|synack\.com|huntr\.dev))",
        )
        .ok()
    })
}

fn href_attr_regex() -> &'static Option<Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"(?i)\b(?:href|action)\s*=\s*["']([^"'<>\s]{1,512})["']"#).ok())
}

fn extract_html_auth_links(
    snippet: &str,
    redactor: &SecretRedactor,
    signup_hints: &mut BTreeSet<String>,
    login_endpoints: &mut BTreeSet<String>,
) {
    let Some(re) = href_attr_regex().as_ref() else {
        return;
    };
    for caps in re.captures_iter(snippet).take(64) {
        if let Some(m) = caps.get(1) {
            let raw = m.as_str().trim();
            let lower = raw.to_ascii_lowercase();
            if is_signup_path(&lower) {
                let scrubbed = redactor.scrub(raw);
                if !scrubbed.is_empty() {
                    signup_hints.insert(scrubbed);
                }
            } else if is_login_path(&lower)
                || contains_zero_trust_marker(&lower)
                || contains_saml_marker(&lower)
                || contains_oauth_oidc_marker(&lower)
            {
                let scrubbed = redactor.scrub(raw);
                if !scrubbed.is_empty() {
                    login_endpoints.insert(scrubbed);
                }
            }
        }
    }
}

fn extract_program_email_rule(
    policy: Option<&ProgramPolicy>,
    snippets: &[String],
    redactor: &SecretRedactor,
) -> Option<String> {
    let re = email_rule_regex().as_ref();

    if let Some(pol) = policy {
        if let Some(raw_note) = &pol.test_account_policy {
            let trimmed = raw_note.trim();
            if !trimmed.is_empty() {
                if let Some(rx) = re {
                    if let Some(m) = rx.find(trimmed) {
                        return Some(m.as_str().to_ascii_lowercase());
                    }
                }
                let bounded = cap_str_bytes(trimmed, MAX_POLICY_RULE_BYTES);
                return Some(redactor.scrub(bounded));
            }
        }
    }

    if let Some(rx) = re {
        for snippet in snippets.iter().take(MAX_OBSERVATIONS_PER_VEC) {
            let bounded = cap_str_bytes(snippet, MAX_SNIPPET_BYTES);
            if let Some(m) = rx.find(bounded) {
                return Some(m.as_str().to_ascii_lowercase());
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use lodestone_core::{AutomationPolicy, SafeHarborTier};
    use proptest::prelude::*;
    use zeroize::Zeroizing;

    use super::*;

    fn make_policy(test_account_policy: Option<&str>) -> ProgramPolicy {
        ProgramPolicy {
            safe_harbor: SafeHarborTier::Full,
            automation_mode: AutomationPolicy::ActiveAllowed,
            max_rps: 5.0,
            max_concurrency: 4,
            required_headers: BTreeMap::new(),
            prohibited_classes: vec!["dos".into()],
            test_account_policy: test_account_policy.map(str::to_owned),
            source_policy_url: None,
            ..ProgramPolicy::default()
        }
    }

    fn make_auth_profile(role: &str, token: &str) -> AuthProfile {
        let mut headers = BTreeMap::new();
        headers.insert(
            "Authorization".to_owned(),
            Zeroizing::new(format!("Bearer {token}")),
        );
        AuthProfile {
            role_name: role.to_owned(),
            headers,
            owner_canaries: vec![format!("{role}@canary.test")],
        }
    }

    #[test]
    fn public_openapi_unauth_target_classifies_immediate_unauth_zero_accounts() {
        let classifier = TargetFootprintClassifier::new();
        let input = TargetFootprintInput {
            program_id: "hackerone:public-docs".into(),
            asset_canonical: "api.public.example".into(),
            base_url: "https://api.public.example".into(),
            observed_statuses: vec![200, 200],
            response_headers: vec![
                ("Server".into(), "nginx".into()),
                ("Content-Type".into(), "application/json".into()),
            ],
            observed_paths: vec!["/v1/status".into(), "/v1/catalog".into()],
            html_titles_and_snippets: vec!["Public OpenAPI Catalog".into()],
            openapi_security_schemes: vec![],
            openapi_anonymous_paths: vec!["/v1/status".into(), "/v1/catalog".into()],
            openapi_authenticated_paths: vec![],
            graphql_errors: vec![],
            tls_requires_client_cert: false,
            program_policy: Some(make_policy(None)),
            available_auth_profiles: 0,
            base_ev_usd: 450.0,
        };

        let fp = classifier.classify(&input);
        assert_eq!(fp.surface_kind, AuthSurfaceKind::UnauthenticatedPublic);
        assert_eq!(fp.primary_lane, BatchExecutionLane::ImmediateUnauth);
        assert_eq!(fp.account_req.accounts_needed, 0);
        assert!(fp.has_unauth_fast_slice);
        assert!(fp.mechanisms.is_empty());
        assert_eq!(fp.account_req.estimated_auth_ev_uplift_usd, 0.0);
        assert!(fp.account_req.auth_gated_endpoints.is_empty());
        assert_eq!(fp.account_req.unauth_actionable_endpoints.len(), 2);
        assert!((0.0..=1.0).contains(&fp.confidence));

        let plan = BatchLanePartitioner::new().partition(
            &[fp],
            PodProfile::Standard4Gb,
            ShardConfig::default(),
        );
        assert_eq!(plan.immediate_unauth.len(), 1);
        assert!(plan.immediate_credentialed.is_empty());
        assert!(plan.self_service_account_queue.is_empty());
        assert!(plan.provisioned_account_wait_queue.is_empty());
        assert_eq!(plan.wasted_auth_wall_probes_avoided, 0);
        assert_eq!(plan.total_unlocked_ev_if_provisioned_usd, 0.0);
        assert_eq!(plan.worker_allocation.unauth_workers, 1);
        assert_eq!(plan.worker_allocation.credentialed_workers, 0);
    }

    #[test]
    fn hybrid_saas_target_splits_unauth_and_queues_dual_account_self_service_with_email_rule() {
        let classifier = TargetFootprintClassifier::new();
        let input = TargetFootprintInput {
            program_id: "hackerone:acme-saas".into(),
            asset_canonical: "app.acme-saas.example".into(),
            base_url: "https://app.acme-saas.example".into(),
            observed_statuses: vec![200, 401],
            response_headers: vec![
                ("WWW-Authenticate".into(), "Bearer realm=\"acme\"".into()),
                (
                    "Set-Cookie".into(),
                    "acme_session=opaque; HttpOnly; Secure".into(),
                ),
            ],
            observed_paths: vec![
                "/status".into(),
                "/api/orgs/123/billing".into(),
                "/signup".into(),
                "/login".into(),
            ],
            html_titles_and_snippets: vec![
                "<title>Acme SaaS</title><a href=\"/signup\">Create account</a>".into(),
            ],
            openapi_security_schemes: vec!["bearerAuth".into()],
            openapi_anonymous_paths: vec!["/status".into()],
            openapi_authenticated_paths: vec!["/api/orgs/123/billing".into()],
            graphql_errors: vec![],
            tls_requires_client_cert: false,
            program_policy: Some(make_policy(Some(
                "Self-register researcher test accounts using <handle>+wearehackerone.com",
            ))),
            available_auth_profiles: 0,
            base_ev_usd: 1_200.0,
        };

        let fp = classifier.classify(&input);
        assert_eq!(fp.surface_kind, AuthSurfaceKind::OptionalAuthHybrid);
        assert!(fp.has_unauth_fast_slice);
        assert_eq!(fp.primary_lane, BatchExecutionLane::ImmediateUnauth);
        assert!(fp
            .mechanisms
            .contains(&DetectedAuthMechanism::MultiTenantOrgId));
        assert!(fp.mechanisms.contains(&DetectedAuthMechanism::JwtBearer));
        assert!(fp
            .mechanisms
            .contains(&DetectedAuthMechanism::SessionCookie));
        assert_eq!(fp.account_req.accounts_needed, 2);
        assert!(fp.account_req.self_signup_detected);
        assert_eq!(
            fp.account_req.program_email_rule.as_deref(),
            Some("+wearehackerone.com")
        );
        assert_eq!(
            fp.account_req.unauth_actionable_endpoints,
            vec!["/status".to_owned()]
        );
        assert_eq!(
            fp.account_req.auth_gated_endpoints,
            vec!["/api/orgs/123/billing".to_owned()]
        );
        assert!(fp
            .account_req
            .signup_url_hints
            .contains(&"/signup".to_owned()));
        assert!(fp
            .account_req
            .login_endpoints
            .contains(&"/login".to_owned()));
        assert!(fp.account_req.estimated_auth_ev_uplift_usd > 0.0);

        let plan = BatchLanePartitioner::new().partition(
            &[fp],
            PodProfile::Standard4Gb,
            ShardConfig::default(),
        );
        assert_eq!(plan.immediate_unauth.len(), 1);
        assert_eq!(plan.immediate_unauth[0].endpoints, vec!["/status"]);
        assert!(plan.immediate_credentialed.is_empty());
        assert_eq!(plan.self_service_account_queue.len(), 1);
        assert!(plan.provisioned_account_wait_queue.is_empty());

        let action = &plan.self_service_account_queue[0];
        assert_eq!(action.lane, BatchExecutionLane::SelfServiceAccountQueue);
        assert_eq!(action.accounts_needed, 2);
        assert!(action.self_signup_detected);
        assert_eq!(
            action.program_email_rule.as_deref(),
            Some("+wearehackerone.com")
        );
        assert!(action
            .mechanisms
            .contains(&DetectedAuthMechanism::MultiTenantOrgId));
        assert!(plan.wasted_auth_wall_probes_avoided >= PROBES_PER_AUTH_GATED_ENDPOINT);
        assert!(plan.total_unlocked_ev_if_provisioned_usd > 0.0);
    }

    #[test]
    fn enterprise_okta_saml_and_cloudflare_access_routes_to_provisioned_wait_queue() {
        let classifier = TargetFootprintClassifier::new();
        let input = TargetFootprintInput {
            program_id: "bugcrowd:enterprise-corp".into(),
            asset_canonical: "portal.enterprise.example".into(),
            base_url: "https://portal.enterprise.example".into(),
            observed_statuses: vec![302],
            response_headers: vec![
                (
                    "Location".into(),
                    "https://corp.cloudflareaccess.com/cdn-cgi/access/login/portal.enterprise.example"
                        .into(),
                ),
                (
                    "Set-Cookie".into(),
                    "CF_Authorization=eyJhbGciOiJSUzI1NiJ9.payload.sig; HttpOnly".into(),
                ),
            ],
            observed_paths: vec!["/sso/saml".into(), "/admin".into()],
            html_titles_and_snippets: vec![
                "<title>Sign in with Cloudflare Access - Okta SAML 2.0</title>".into(),
            ],
            openapi_security_schemes: vec![],
            openapi_anonymous_paths: vec![],
            openapi_authenticated_paths: vec![],
            graphql_errors: vec![],
            tls_requires_client_cert: false,
            program_policy: Some(make_policy(Some("Request test account via program triage"))),
            available_auth_profiles: 0,
            base_ev_usd: 3_000.0,
        };

        let fp = classifier.classify(&input);
        assert_eq!(
            fp.surface_kind,
            AuthSurfaceKind::ProvisionedTestAccountRequired
        );
        assert_eq!(
            fp.primary_lane,
            BatchExecutionLane::ProvisionedAccountWaitQueue
        );
        assert!(!fp.has_unauth_fast_slice);
        assert!(!fp.account_req.self_signup_detected);
        assert!(fp
            .mechanisms
            .contains(&DetectedAuthMechanism::ZeroTrustAccessGate));
        assert!(fp.mechanisms.contains(&DetectedAuthMechanism::Saml2));
        assert!(fp
            .mechanisms
            .contains(&DetectedAuthMechanism::SessionCookie));
        assert!(fp
            .mechanisms
            .contains(&DetectedAuthMechanism::MultiTenantOrgId));
        assert_eq!(fp.account_req.accounts_needed, 2);
        assert!(fp.confidence >= 0.88);

        let plan = BatchLanePartitioner::new().partition(
            &[fp],
            PodProfile::Standard4Gb,
            ShardConfig::default(),
        );
        assert!(plan.immediate_unauth.is_empty());
        assert!(plan.immediate_credentialed.is_empty());
        assert!(plan.self_service_account_queue.is_empty());
        assert_eq!(plan.provisioned_account_wait_queue.len(), 1);
        assert!(plan.wasted_auth_wall_probes_avoided >= MIN_PROBES_PER_AUTH_WALL_HOST);
    }

    #[test]
    fn mtls_client_cert_classifies_mtls_gated_with_high_confidence_and_no_unauth_slice() {
        let classifier = TargetFootprintClassifier::new();
        let tls_input = TargetFootprintInput {
            program_id: "hackerone:bank-mtls".into(),
            asset_canonical: "mtls.bank.example".into(),
            base_url: "https://mtls.bank.example/v1/transfers".into(),
            observed_statuses: vec![496],
            response_headers: vec![("Server".into(), "nginx".into())],
            observed_paths: vec!["/v1/transfers".into()],
            html_titles_and_snippets: vec!["400 No required SSL certificate was sent".into()],
            openapi_security_schemes: vec!["mutualTLS".into()],
            openapi_anonymous_paths: vec!["/status".into()],
            openapi_authenticated_paths: vec!["/v1/transfers".into()],
            graphql_errors: vec![],
            tls_requires_client_cert: true,
            program_policy: None,
            available_auth_profiles: 0,
            base_ev_usd: 5_000.0,
        };

        let fp = classifier.classify(&tls_input);
        assert_eq!(fp.surface_kind, AuthSurfaceKind::MtlsOrHardwareGated);
        assert_eq!(
            fp.primary_lane,
            BatchExecutionLane::ProvisionedAccountWaitQueue
        );
        assert!(!fp.has_unauth_fast_slice);
        assert!(!fp.account_req.self_signup_detected);
        assert!(fp
            .mechanisms
            .contains(&DetectedAuthMechanism::ClientCertMtls));
        assert!(fp.confidence >= 0.92);
    }

    #[test]
    fn kyc_and_paid_fintech_gate_classifies_kyc_or_paid_gated() {
        let classifier = TargetFootprintClassifier::new();
        let input = TargetFootprintInput {
            program_id: "intigriti:neobank".into(),
            asset_canonical: "banking.neobank.example".into(),
            base_url: "https://banking.neobank.example".into(),
            observed_statuses: vec![200, 401],
            response_headers: vec![("WWW-Authenticate".into(), "Bearer".into())],
            observed_paths: vec!["/api/accounts/42".into(), "/signup".into()],
            html_titles_and_snippets: vec![
                "Verify your identity (KYC) with a government-issued ID via Onfido and connect your bank via Plaid Link"
                    .into(),
            ],
            openapi_security_schemes: vec!["bearerAuth".into()],
            openapi_anonymous_paths: vec![],
            openapi_authenticated_paths: vec!["/api/accounts/{id}".into()],
            graphql_errors: vec![],
            tls_requires_client_cert: false,
            program_policy: Some(make_policy(Some(
                "KYC verification required for live accounts; contact triage for sandbox",
            ))),
            available_auth_profiles: 0,
            base_ev_usd: 4_000.0,
        };

        let fp = classifier.classify(&input);
        assert_eq!(fp.surface_kind, AuthSurfaceKind::KycOrPaidGated);
        assert_eq!(
            fp.primary_lane,
            BatchExecutionLane::ProvisionedAccountWaitQueue
        );
        assert!(!fp.has_unauth_fast_slice);
        assert!(!fp.account_req.self_signup_detected);
        assert_eq!(fp.account_req.accounts_needed, 2);
    }

    #[test]
    fn already_credentialed_dual_account_target_routes_to_immediate_credentialed_dual_role_ready() {
        let classifier = TargetFootprintClassifier::new();
        let profiles = vec![
            make_auth_profile("user_a", "tok_owner_secret_1"),
            make_auth_profile("user_b", "tok_peer_secret_2"),
        ];
        let input = TargetFootprintInput {
            program_id: "hackerone:crm".into(),
            asset_canonical: "api.crm.example".into(),
            base_url: "https://api.crm.example".into(),
            observed_statuses: vec![401],
            response_headers: vec![("WWW-Authenticate".into(), "Bearer".into())],
            observed_paths: vec!["/v1/orgs/{id}/contacts".into()],
            html_titles_and_snippets: vec![],
            openapi_security_schemes: vec!["bearerAuth".into()],
            openapi_anonymous_paths: vec![],
            openapi_authenticated_paths: vec!["/v1/orgs/{id}/contacts".into()],
            graphql_errors: vec![],
            tls_requires_client_cert: false,
            program_policy: None,
            available_auth_profiles: 0,
            base_ev_usd: 2_500.0,
        }
        .with_auth_profiles(&profiles);

        assert_eq!(input.available_auth_profiles, 2);
        let fp = classifier.classify(&input);
        assert_eq!(fp.primary_lane, BatchExecutionLane::ImmediateCredentialed);
        assert_eq!(fp.account_req.accounts_needed, 2);

        let plan = BatchLanePartitioner::new().partition(
            &[fp],
            PodProfile::Standard4Gb,
            ShardConfig::default(),
        );
        assert!(plan.immediate_unauth.is_empty());
        assert_eq!(plan.immediate_credentialed.len(), 1);
        assert!(plan.immediate_credentialed[0].dual_role_ready);
        assert_eq!(plan.immediate_credentialed[0].available_auth_profiles, 2);
        assert!(plan.self_service_account_queue.is_empty());
        assert!(plan.provisioned_account_wait_queue.is_empty());
        assert_eq!(plan.wasted_auth_wall_probes_avoided, 0);

        // Secrets from AuthProfile never appear anywhere in serialized output.
        let json = serde_json::to_string(&plan).expect("serialize plan");
        assert!(!json.contains("tok_owner_secret_1"));
        assert!(!json.contains("tok_peer_secret_2"));
    }

    #[test]
    fn single_credential_on_multi_tenant_target_runs_immediate_and_queues_second_account() {
        let classifier = TargetFootprintClassifier::new();
        let input = TargetFootprintInput {
            program_id: "hackerone:collab".into(),
            asset_canonical: "api.collab.example".into(),
            base_url: "https://api.collab.example".into(),
            observed_statuses: vec![401],
            response_headers: vec![("WWW-Authenticate".into(), "Bearer".into())],
            observed_paths: vec!["/v1/projects/{id}/files".into(), "/signup".into()],
            html_titles_and_snippets: vec!["Create account".into()],
            openapi_security_schemes: vec!["bearerAuth".into()],
            openapi_anonymous_paths: vec![],
            openapi_authenticated_paths: vec!["/v1/projects/{id}/files".into()],
            graphql_errors: vec![],
            tls_requires_client_cert: false,
            program_policy: Some(make_policy(Some("+wearehackerone.com"))),
            available_auth_profiles: 1,
            base_ev_usd: 2_000.0,
        };

        let fp = classifier.classify(&input);
        assert_eq!(fp.primary_lane, BatchExecutionLane::ImmediateCredentialed);
        assert_eq!(fp.account_req.accounts_needed, 2);

        let plan = BatchLanePartitioner::new().partition(
            &[fp],
            PodProfile::Standard4Gb,
            ShardConfig::default(),
        );
        assert_eq!(plan.immediate_credentialed.len(), 1);
        assert!(!plan.immediate_credentialed[0].dual_role_ready);
        assert_eq!(plan.self_service_account_queue.len(), 1);
        assert_eq!(plan.self_service_account_queue[0].accounts_needed, 1);
        assert!(plan.self_service_account_queue[0].estimated_auth_ev_uplift_usd > 0.0);
        // Zero unauth wall probes wasted because 1 credential already exists.
        assert_eq!(plan.wasted_auth_wall_probes_avoided, 0);
    }

    #[test]
    fn oauth_sso_federated_without_self_signup_routes_to_provisioned_wait_queue() {
        let classifier = TargetFootprintClassifier::new();
        let input = TargetFootprintInput {
            program_id: "bugcrowd:idp".into(),
            asset_canonical: "sso.corp.example".into(),
            base_url: "https://sso.corp.example".into(),
            observed_statuses: vec![302],
            response_headers: vec![(
                "Location".into(),
                "https://login.microsoftonline.com/tenant/oauth2/v2.0/authorize?response_type=code&client_id=abc"
                    .into(),
            )],
            observed_paths: vec!["/dashboard".into()],
            html_titles_and_snippets: vec!["Single Sign-On".into()],
            openapi_security_schemes: vec!["openIdConnect".into()],
            openapi_anonymous_paths: vec![],
            openapi_authenticated_paths: vec!["/dashboard".into()],
            graphql_errors: vec![],
            tls_requires_client_cert: false,
            program_policy: None,
            available_auth_profiles: 0,
            base_ev_usd: 1_500.0,
        };

        let fp = classifier.classify(&input);
        assert_eq!(fp.surface_kind, AuthSurfaceKind::OAuthSsoFederated);
        assert_eq!(
            fp.primary_lane,
            BatchExecutionLane::ProvisionedAccountWaitQueue
        );
        assert!(fp.mechanisms.contains(&DetectedAuthMechanism::OAuth2Oidc));
        assert_eq!(fp.account_req.accounts_needed, 1);
        assert!(!fp.account_req.self_signup_detected);
    }

    #[test]
    fn api_key_and_basic_auth_headers_classify_api_key_or_bearer_token_without_realm_false_positive(
    ) {
        let classifier = TargetFootprintClassifier::new();

        // 1. Bearer realm="basic-app" must NOT falsely trigger BasicAuth.
        let bearer_only = TargetFootprintInput {
            program_id: "h1:api".into(),
            asset_canonical: "api.bearer.example".into(),
            base_url: "https://api.bearer.example".into(),
            observed_statuses: vec![401],
            response_headers: vec![(
                "WWW-Authenticate".into(),
                "Bearer realm=\"basic-app\", error=\"invalid_token\"".into(),
            )],
            observed_paths: vec!["/v1/secrets".into()],
            html_titles_and_snippets: vec![],
            openapi_security_schemes: vec![],
            openapi_anonymous_paths: vec![],
            openapi_authenticated_paths: vec!["/v1/secrets".into()],
            graphql_errors: vec![],
            tls_requires_client_cert: false,
            program_policy: None,
            available_auth_profiles: 0,
            base_ev_usd: 900.0,
        };
        let fp1 = classifier.classify(&bearer_only);
        assert_eq!(fp1.surface_kind, AuthSurfaceKind::ApiKeyOrBearerToken);
        assert!(fp1.mechanisms.contains(&DetectedAuthMechanism::JwtBearer));
        assert!(!fp1.mechanisms.contains(&DetectedAuthMechanism::BasicAuth));

        // 2. Explicit Basic + X-API-Key CORS header detects both.
        let api_basic = TargetFootprintInput {
            program_id: "h1:api2".into(),
            asset_canonical: "gateway.acme.example".into(),
            base_url: "https://gateway.acme.example".into(),
            observed_statuses: vec![401],
            response_headers: vec![
                ("WWW-Authenticate".into(), "Basic realm=\"Gateway\"".into()),
                (
                    "Access-Control-Allow-Headers".into(),
                    "Content-Type, X-API-Key".into(),
                ),
            ],
            observed_paths: vec!["/v2/export".into()],
            html_titles_and_snippets: vec![],
            openapi_security_schemes: vec!["apiKey".into()],
            openapi_anonymous_paths: vec![],
            openapi_authenticated_paths: vec!["/v2/export".into()],
            graphql_errors: vec![],
            tls_requires_client_cert: false,
            program_policy: None,
            available_auth_profiles: 0,
            base_ev_usd: 800.0,
        };
        let fp2 = classifier.classify(&api_basic);
        assert_eq!(fp2.surface_kind, AuthSurfaceKind::ApiKeyOrBearerToken);
        assert!(fp2.mechanisms.contains(&DetectedAuthMechanism::BasicAuth));
        assert!(fp2
            .mechanisms
            .contains(&DetectedAuthMechanism::ApiKeyHeader));
    }

    #[test]
    fn self_service_pure_auth_target_routes_to_self_service_account_queue() {
        let classifier = TargetFootprintClassifier::new();
        let input = TargetFootprintInput {
            program_id: "yeswehack:app".into(),
            asset_canonical: "console.app.example".into(),
            base_url: "https://console.app.example".into(),
            observed_statuses: vec![401],
            response_headers: vec![("WWW-Authenticate".into(), "Bearer".into())],
            observed_paths: vec!["/register".into(), "/api/v1/settings".into()],
            html_titles_and_snippets: vec!["Register now for free".into()],
            openapi_security_schemes: vec!["bearerAuth".into()],
            openapi_anonymous_paths: vec![],
            openapi_authenticated_paths: vec!["/api/v1/settings".into()],
            graphql_errors: vec![],
            tls_requires_client_cert: false,
            program_policy: Some(make_policy(Some("Use researcher+yeswehack@example.com"))),
            available_auth_profiles: 0,
            base_ev_usd: 1_100.0,
        };

        let fp = classifier.classify(&input);
        assert_eq!(fp.surface_kind, AuthSurfaceKind::SelfServiceRegistration);
        assert_eq!(fp.primary_lane, BatchExecutionLane::SelfServiceAccountQueue);
        assert!(!fp.has_unauth_fast_slice);
        assert!(fp.account_req.self_signup_detected);
        assert_eq!(fp.account_req.accounts_needed, 1);
        assert_eq!(
            fp.account_req.program_email_rule.as_deref(),
            Some("+yeswehack")
        );
    }

    #[test]
    fn graphql_auth_directive_and_jwt_errors_detected() {
        let classifier = TargetFootprintClassifier::new();
        let input = TargetFootprintInput {
            program_id: "h1:gql".into(),
            asset_canonical: "gql.acme.example".into(),
            base_url: "https://gql.acme.example".into(),
            observed_statuses: vec![200],
            response_headers: vec![],
            observed_paths: vec!["/graphql".into()],
            html_titles_and_snippets: vec![],
            openapi_security_schemes: vec![],
            openapi_anonymous_paths: vec![],
            openapi_authenticated_paths: vec![],
            graphql_errors: vec!["UNAUTHENTICATED: Missing bearer JWT token".into()],
            tls_requires_client_cert: false,
            program_policy: None,
            available_auth_profiles: 0,
            base_ev_usd: 1_800.0,
        };

        let fp = classifier.classify(&input);
        assert!(fp
            .mechanisms
            .contains(&DetectedAuthMechanism::GraphQlAuthDirective));
        assert!(fp.mechanisms.contains(&DetectedAuthMechanism::JwtBearer));
        assert_eq!(
            fp.account_req.auth_gated_endpoints,
            vec!["/graphql".to_owned()]
        );
        assert_eq!(fp.surface_kind, AuthSurfaceKind::ApiKeyOrBearerToken);
    }

    #[test]
    fn csrf_protection_and_session_cookie_vs_benign_analytics_cookie() {
        let classifier = TargetFootprintClassifier::new();

        // Benign cookies alone must NOT mark a public site as session-authenticated.
        let benign = TargetFootprintInput {
            program_id: "h1:blog".into(),
            asset_canonical: "blog.acme.example".into(),
            base_url: "https://blog.acme.example".into(),
            observed_statuses: vec![200],
            response_headers: vec![
                ("Set-Cookie".into(), "_ga=GA1.2.12345; Path=/".into()),
                ("Set-Cookie".into(), "theme=dark; Path=/".into()),
            ],
            observed_paths: vec!["/blog".into()],
            ..TargetFootprintInput::default()
        };
        let fp_benign = classifier.classify(&benign);
        assert_eq!(
            fp_benign.surface_kind,
            AuthSurfaceKind::UnauthenticatedPublic
        );
        assert!(!fp_benign
            .mechanisms
            .contains(&DetectedAuthMechanism::SessionCookie));

        // Real session + XSRF cookies + CSRF hidden field are detected cleanly.
        let protected = TargetFootprintInput {
            program_id: "h1:django".into(),
            asset_canonical: "portal.django.example".into(),
            base_url: "https://portal.django.example".into(),
            observed_statuses: vec![401],
            response_headers: vec![
                (
                    "Set-Cookie".into(),
                    "JSESSIONID=deadbeef; HttpOnly; Secure".into(),
                ),
                ("Set-Cookie".into(), "XSRF-TOKEN=abc123; Path=/".into()),
            ],
            observed_paths: vec!["/settings".into()],
            html_titles_and_snippets: vec![
                "<input type=\"hidden\" name=\"csrfmiddlewaretoken\" value=\"xyz\"/>".into(),
            ],
            ..TargetFootprintInput::default()
        };
        let fp_prot = classifier.classify(&protected);
        assert!(fp_prot
            .mechanisms
            .contains(&DetectedAuthMechanism::SessionCookie));
        assert!(fp_prot
            .mechanisms
            .contains(&DetectedAuthMechanism::CsrfTokenProtected));
    }

    #[test]
    fn captcha_and_bot_challenge_detected_and_reduces_confidence() {
        let classifier = TargetFootprintClassifier::new();
        let base_input = TargetFootprintInput {
            program_id: "h1:waf".into(),
            asset_canonical: "app.waf.example".into(),
            base_url: "https://app.waf.example".into(),
            observed_statuses: vec![403],
            response_headers: vec![("Server".into(), "cloudflare".into())],
            observed_paths: vec!["/login".into()],
            html_titles_and_snippets: vec!["<title>Sign in</title>".into()],
            ..TargetFootprintInput::default()
        };
        let mut challenged = base_input.clone();
        challenged
            .response_headers
            .push(("cf-mitigated".into(), "challenge".into()));
        challenged
            .html_titles_and_snippets
            .push("<title>Just a moment...</title><div class=\"cf-turnstile\"></div>".into());

        let fp_clean = classifier.classify(&base_input);
        let fp_chal = classifier.classify(&challenged);
        assert!(fp_chal
            .mechanisms
            .contains(&DetectedAuthMechanism::CaptchaOrBotChallenge));
        assert!(fp_chal.confidence <= fp_clean.confidence);
    }

    #[test]
    fn zero_trust_google_iap_and_okta_access_gateway_detected() {
        let classifier = TargetFootprintClassifier::new();
        let iap = TargetFootprintInput {
            program_id: "h1:gcp".into(),
            asset_canonical: "internal.gcp.example".into(),
            base_url: "https://internal.gcp.example".into(),
            observed_statuses: vec![302],
            response_headers: vec![
                ("x-goog-iap-generated-response".into(), "true".into()),
                ("Set-Cookie".into(), "GCP_IAP_UID=123; HttpOnly".into()),
            ],
            ..TargetFootprintInput::default()
        };
        let fp_iap = classifier.classify(&iap);
        assert!(fp_iap
            .mechanisms
            .contains(&DetectedAuthMechanism::ZeroTrustAccessGate));
        assert_eq!(
            fp_iap.surface_kind,
            AuthSurfaceKind::ProvisionedTestAccountRequired
        );

        let okta_gw = TargetFootprintInput {
            program_id: "h1:okta".into(),
            asset_canonical: "oag.corp.example".into(),
            base_url: "https://oag.corp.example".into(),
            observed_statuses: vec![302],
            response_headers: vec![(
                "Location".into(),
                "https://access.okta.com/login/default".into(),
            )],
            html_titles_and_snippets: vec!["Okta Access Gateway".into()],
            ..TargetFootprintInput::default()
        };
        let fp_oag = classifier.classify(&okta_gw);
        assert!(fp_oag
            .mechanisms
            .contains(&DetectedAuthMechanism::ZeroTrustAccessGate));
        assert_eq!(
            fp_oag.surface_kind,
            AuthSurfaceKind::ProvisionedTestAccountRequired
        );
    }

    #[test]
    fn email_rule_extraction_supports_all_major_bounty_platforms_and_custom_policy_text() {
        let classifier = TargetFootprintClassifier::new();

        for (policy_text, expected) in [
            (
                "Register with your <user>+wearehackerone.com email",
                "+wearehackerone.com",
            ),
            (
                "Use handle+bugcrowdninja.com when testing",
                "+bugcrowdninja.com",
            ),
            ("Sign up using name+intigriti.me", "+intigriti.me"),
            ("Use alias+yeswehack.ninja for accounts", "+yeswehack.ninja"),
            (
                "Request sandbox accounts via security@acme.example",
                "Request sandbox accounts via security@acme.example",
            ),
        ] {
            let input = TargetFootprintInput {
                program_id: "test:prog".into(),
                asset_canonical: "app.test.example".into(),
                base_url: "https://app.test.example".into(),
                observed_statuses: vec![401],
                program_policy: Some(make_policy(Some(policy_text))),
                ..TargetFootprintInput::default()
            };
            let fp = classifier.classify(&input);
            assert_eq!(fp.account_req.program_email_rule.as_deref(), Some(expected));
        }

        // Fallback extraction from HTML snippet when policy is None.
        let snippet_input = TargetFootprintInput {
            program_id: "bugcrowd:snip".into(),
            asset_canonical: "app.snip.example".into(),
            base_url: "https://app.snip.example".into(),
            observed_statuses: vec![401],
            html_titles_and_snippets: vec!["Researchers: use +bugcrowdninja.com".into()],
            ..TargetFootprintInput::default()
        };
        let fp_snip = classifier.classify(&snippet_input);
        assert_eq!(
            fp_snip.account_req.program_email_rule.as_deref(),
            Some("+bugcrowdninja.com")
        );
    }

    #[test]
    fn signup_disabled_or_invite_only_suppresses_self_signup_false_positives() {
        let classifier = TargetFootprintClassifier::new();
        let input = TargetFootprintInput {
            program_id: "h1:invite".into(),
            asset_canonical: "beta.invite.example".into(),
            base_url: "https://beta.invite.example".into(),
            observed_statuses: vec![401],
            observed_paths: vec!["/signup".into(), "/api/private/data".into()],
            html_titles_and_snippets: vec![
                "Sign up is disabled. This workspace is invite-only.".into()
            ],
            ..TargetFootprintInput::default()
        };

        let fp = classifier.classify(&input);
        assert!(!fp.account_req.self_signup_detected);
        assert_eq!(
            fp.surface_kind,
            AuthSurfaceKind::ProvisionedTestAccountRequired
        );
        assert_eq!(
            fp.primary_lane,
            BatchExecutionLane::ProvisionedAccountWaitQueue
        );
    }

    #[test]
    fn multi_tenant_path_detection_handles_all_patterns_without_substring_false_positives() {
        assert!(is_multi_tenant_or_object_scoped_path("/api/orgs/{id}"));
        assert!(is_multi_tenant_or_object_scoped_path(
            "/api/orgs/123/billing"
        ));
        assert!(is_multi_tenant_or_object_scoped_path("/v1/users/{id}"));
        assert!(is_multi_tenant_or_object_scoped_path("/v1/tenants/"));
        assert!(is_multi_tenant_or_object_scoped_path("/projects/{id}/keys"));
        assert!(is_multi_tenant_or_object_scoped_path("/admin"));
        assert!(is_multi_tenant_or_object_scoped_path("/api/v2/admin/audit"));

        assert!(!is_multi_tenant_or_object_scoped_path("/status"));
        assert!(!is_multi_tenant_or_object_scoped_path("/public/organizing"));
        assert!(!is_multi_tenant_or_object_scoped_path(
            "/docs/administrator-guide"
        ));
        assert!(!is_multi_tenant_or_object_scoped_path("/users/login"));
        assert!(!is_multi_tenant_or_object_scoped_path("/users/signup"));
    }

    #[test]
    fn secret_redaction_scrubs_credentials_from_urls_headers_and_hints() {
        let classifier = TargetFootprintClassifier::new();
        let gh_tok = ["ghp", "1234567890abcdef1234567890abcdef1234"].join("_");
        let input = TargetFootprintInput {
            program_id: "h1:redact".into(),
            asset_canonical: "app.redact.example".into(),
            base_url: "https://app.redact.example".into(),
            observed_statuses: vec![302, 401],
            response_headers: vec![(
                "Location".into(),
                format!(
                    "https://admin:TopSecretPass99@app.redact.example/login?access_token={gh_tok}"
                ),
            )],
            observed_paths: vec!["/api/orgs/123/billing".into()],
            ..TargetFootprintInput::default()
        };

        let fp = classifier.classify(&input);
        let serialized = serde_json::to_string(&fp).expect("serialize");
        assert!(!serialized.contains("TopSecretPass99"));
        assert!(!serialized.contains(&gh_tok));
    }

    #[test]
    fn auth_profile_and_asset_observables_composition_helpers() {
        // Count usable profiles ignores unauth/anonymous and headerless profiles.
        let unauth_profile = make_auth_profile("unauth", "ignored");
        let empty_profile = AuthProfile {
            role_name: "user_empty".into(),
            headers: BTreeMap::new(),
            owner_canaries: vec![],
        };
        let valid_a = make_auth_profile("user_a", "secret_a");
        let valid_a_dup = make_auth_profile("USER_A", "secret_a2");
        let valid_b = make_auth_profile("user_b", "secret_b");
        assert_eq!(
            TargetFootprintInput::count_usable_auth_profiles(&[
                unauth_profile,
                empty_profile,
                valid_a,
                valid_a_dup,
                valid_b,
            ]),
            2
        );

        let mut obs = AssetObservables {
            asset_id: "admin.acme.example".into(),
            is_admin_or_staging: true,
            has_api_or_graphql: true,
            has_auth_or_sso: false,
            has_strict_waf: true,
            ..AssetObservables::default()
        };
        let mut input = TargetFootprintInput::from_asset_observables(
            "h1:acme",
            "https://admin.acme.example",
            &obs,
            1_500.0,
        );
        input.observed_statuses = vec![401];
        input
            .response_headers
            .push(("WWW-Authenticate".into(), "Bearer".into()));

        let fp = TargetFootprintClassifier::new().classify(&input);
        assert!(fp
            .mechanisms
            .contains(&DetectedAuthMechanism::MultiTenantOrgId));
        assert!(fp
            .mechanisms
            .contains(&DetectedAuthMechanism::CaptchaOrBotChallenge));
        fp.apply_to_observables(&mut obs);
        assert!(obs.has_auth_or_sso);
        assert!(obs.has_strict_waf);
        assert!(obs.has_api_or_graphql);
        assert!(obs.is_admin_or_staging);
    }

    #[test]
    fn worker_allocation_across_all_pod_profiles_and_starvation_prevention() {
        let classifier = TargetFootprintClassifier::new();
        let unauth_fp = classifier.classify(&TargetFootprintInput {
            program_id: "h1:p".into(),
            asset_canonical: "pub.example".into(),
            base_url: "https://pub.example".into(),
            observed_statuses: vec![200],
            openapi_anonymous_paths: vec!["/status".into()],
            base_ev_usd: 500.0,
            ..TargetFootprintInput::default()
        });
        let cred_fp1 = classifier.classify(&TargetFootprintInput {
            program_id: "h1:p".into(),
            asset_canonical: "auth1.example".into(),
            base_url: "https://auth1.example".into(),
            observed_statuses: vec![401],
            openapi_authenticated_paths: vec!["/v1/orgs/{id}".into()],
            available_auth_profiles: 2,
            base_ev_usd: 1_500.0,
            ..TargetFootprintInput::default()
        });
        let cred_fp2 = classifier.classify(&TargetFootprintInput {
            program_id: "h1:p".into(),
            asset_canonical: "auth2.example".into(),
            base_url: "https://auth2.example".into(),
            observed_statuses: vec![401],
            openapi_authenticated_paths: vec!["/v1/users/{id}".into()],
            available_auth_profiles: 2,
            base_ev_usd: 1_200.0,
            ..TargetFootprintInput::default()
        });

        let batch = vec![unauth_fp, cred_fp1, cred_fp2];
        let partitioner = BatchLanePartitioner::new();

        // Small2Gb: 1 worker -> goes to higher-EV credentialed lane.
        let p_small = partitioner.partition(&batch, PodProfile::Small2Gb, ShardConfig::default());
        assert_eq!(p_small.worker_allocation.total_workers, 1);
        assert_eq!(p_small.worker_allocation.credentialed_workers, 1);
        assert_eq!(p_small.worker_allocation.unauth_workers, 0);

        // Standard4Gb: 2 workers -> 1 unauth + 1 credentialed (zero starvation!).
        let p_std = partitioner.partition(&batch, PodProfile::Standard4Gb, ShardConfig::default());
        assert_eq!(p_std.worker_allocation.total_workers, 2);
        assert_eq!(p_std.worker_allocation.unauth_workers, 1);
        assert_eq!(p_std.worker_allocation.credentialed_workers, 1);

        // Performance8Gb: 3 workers -> 1 unauth + 2 credentialed (exact conservation).
        let p_perf =
            partitioner.partition(&batch, PodProfile::Performance8Gb, ShardConfig::default());
        assert_eq!(p_perf.worker_allocation.total_workers, 3);
        assert_eq!(p_perf.worker_allocation.unauth_workers, 1);
        assert_eq!(p_perf.worker_allocation.credentialed_workers, 2);

        // Soft cap cannot exceed PodProfile budget and can throttle downward.
        let capped = BatchLanePartitioner::with_max_workers_cap(1).partition(
            &batch,
            PodProfile::Performance8Gb,
            ShardConfig::default(),
        );
        assert_eq!(capped.worker_allocation.total_workers, 1);

        let over_cap = BatchLanePartitioner::with_max_workers_cap(99).partition(
            &batch,
            PodProfile::Standard4Gb,
            ShardConfig::default(),
        );
        assert_eq!(
            over_cap.worker_allocation.total_workers,
            PodProfile::Standard4Gb.budget().max_external_procs
        );
    }

    #[test]
    fn invalid_shard_config_fails_closed_with_empty_plan_and_zero_workers() {
        let classifier = TargetFootprintClassifier::new();
        let fp = classifier.classify(&TargetFootprintInput {
            program_id: "h1:p".into(),
            asset_canonical: "pub.example".into(),
            base_url: "https://pub.example".into(),
            observed_statuses: vec![200],
            base_ev_usd: 100.0,
            ..TargetFootprintInput::default()
        });

        let invalid_shard = ShardConfig { index: 2, total: 2 };
        let plan =
            BatchLanePartitioner::new().partition(&[fp], PodProfile::Standard4Gb, invalid_shard);
        assert_eq!(plan.targets_seen, 1);
        assert_eq!(plan.targets_owned_by_shard, 0);
        assert_eq!(plan.targets_skipped_other_shards, 1);
        assert!(plan.immediate_unauth.is_empty());
        assert!(plan.immediate_credentialed.is_empty());
        assert_eq!(plan.worker_allocation.total_workers, 0);
    }

    #[test]
    fn hybrid_already_credentialed_target_populates_both_runnable_lanes_without_requeuing() {
        let classifier = TargetFootprintClassifier::new();
        let input = TargetFootprintInput {
            program_id: "h1:hybrid-cred".into(),
            asset_canonical: "app.hybrid-cred.example".into(),
            base_url: "https://app.hybrid-cred.example".into(),
            observed_statuses: vec![200, 401],
            response_headers: vec![("WWW-Authenticate".into(), "Bearer".into())],
            observed_paths: vec!["/status".into(), "/api/orgs/10/billing".into()],
            openapi_anonymous_paths: vec!["/status".into()],
            openapi_authenticated_paths: vec!["/api/orgs/10/billing".into()],
            available_auth_profiles: 2,
            base_ev_usd: 1_400.0,
            ..TargetFootprintInput::default()
        };

        let plan = BatchLanePartitioner::new().classify_and_partition(
            &classifier,
            &[input],
            PodProfile::Standard4Gb,
            ShardConfig::default(),
        );
        assert_eq!(plan.immediate_unauth.len(), 1);
        assert_eq!(plan.immediate_unauth[0].endpoints, vec!["/status"]);
        assert_eq!(plan.immediate_credentialed.len(), 1);
        assert_eq!(
            plan.immediate_credentialed[0].endpoints,
            vec!["/api/orgs/10/billing"]
        );
        assert!(plan.immediate_credentialed[0].dual_role_ready);
        assert!(plan.self_service_account_queue.is_empty());
        assert!(plan.provisioned_account_wait_queue.is_empty());
        assert_eq!(plan.wasted_auth_wall_probes_avoided, 0);
    }

    #[test]
    fn serde_roundtrip_for_footprint_and_batch_partition_plan() {
        let classifier = TargetFootprintClassifier::new();
        let input = TargetFootprintInput {
            program_id: "h1:serde".into(),
            asset_canonical: "app.serde.example".into(),
            base_url: "https://app.serde.example".into(),
            observed_statuses: vec![200, 401],
            response_headers: vec![("WWW-Authenticate".into(), "Bearer".into())],
            observed_paths: vec!["/health".into(), "/api/users/{id}".into(), "/signup".into()],
            openapi_anonymous_paths: vec!["/health".into()],
            openapi_authenticated_paths: vec!["/api/users/{id}".into()],
            base_ev_usd: 750.0,
            ..TargetFootprintInput::default()
        };
        let fp = classifier.classify(&input);
        let fp_json = serde_json::to_string(&fp).expect("serialize footprint");
        let fp_back: TargetFootprint = serde_json::from_str(&fp_json).expect("deserialize fp");
        assert_eq!(fp, fp_back);

        let plan = BatchLanePartitioner::new().partition(
            &[fp],
            PodProfile::Performance8Gb,
            ShardConfig::default(),
        );
        let plan_json = serde_json::to_string(&plan).expect("serialize plan");
        let plan_back: BatchPartitionPlan =
            serde_json::from_str(&plan_json).expect("deserialize plan");
        assert_eq!(plan, plan_back);
    }

    #[test]
    fn non_finite_and_negative_ev_inputs_sanitized_cleanly() {
        let classifier = TargetFootprintClassifier::new();
        for bad_ev in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -500.0, f64::MAX] {
            let input = TargetFootprintInput {
                program_id: "h1:ev".into(),
                asset_canonical: "app.ev.example".into(),
                base_url: "https://app.ev.example".into(),
                observed_statuses: vec![401],
                openapi_authenticated_paths: vec!["/api/orgs/{id}".into()],
                base_ev_usd: bad_ev,
                ..TargetFootprintInput::default()
            };
            let fp = classifier.classify(&input);
            assert!(fp.base_ev_usd.is_finite() && fp.base_ev_usd >= 0.0);
            assert!(
                fp.account_req.estimated_auth_ev_uplift_usd.is_finite()
                    && fp.account_req.estimated_auth_ev_uplift_usd >= 0.0
            );
            assert!(fp.confidence.is_finite() && (0.0..=1.0).contains(&fp.confidence));
        }
    }

    #[test]
    fn deterministic_tie_break_ordering_on_equal_ev_queues() {
        let classifier = TargetFootprintClassifier::new();
        let make_item = |prog: &str, asset: &str| TargetFootprintInput {
            program_id: prog.into(),
            asset_canonical: asset.into(),
            base_url: format!("https://{asset}"),
            observed_statuses: vec![401],
            observed_paths: vec!["/signup".into(), "/api/v1/settings".into()],
            openapi_authenticated_paths: vec!["/api/v1/settings".into()],
            base_ev_usd: 1_000.0,
            ..TargetFootprintInput::default()
        };

        let inputs = vec![
            make_item("h1:zeta", "b.example"),
            make_item("h1:alpha", "z.example"),
            make_item("h1:alpha", "a.example"),
        ];
        let plan = BatchLanePartitioner::new().classify_and_partition(
            &classifier,
            &inputs,
            PodProfile::Standard4Gb,
            ShardConfig::default(),
        );
        let keys: Vec<(&str, &str)> = plan
            .self_service_account_queue
            .iter()
            .map(|i| (i.program_id.as_str(), i.asset_canonical.as_str()))
            .collect();
        assert_eq!(
            keys,
            vec![
                ("h1:alpha", "a.example"),
                ("h1:alpha", "z.example"),
                ("h1:zeta", "b.example"),
            ]
        );
    }

    #[test]
    fn html_href_extraction_discovers_signup_and_login_hints_safely() {
        let classifier = TargetFootprintClassifier::new();
        let input = TargetFootprintInput {
            program_id: "h1:html".into(),
            asset_canonical: "portal.html.example".into(),
            base_url: "https://portal.html.example".into(),
            observed_statuses: vec![401],
            html_titles_and_snippets: vec![
                "<form action='/auth/login'><a href=\"/auth/register\">Sign up</a></form>".into(),
            ],
            ..TargetFootprintInput::default()
        };
        let fp = classifier.classify(&input);
        assert!(fp.account_req.self_signup_detected);
        assert!(fp
            .account_req
            .signup_url_hints
            .contains(&"/auth/register".to_owned()));
        assert!(fp
            .account_req
            .login_endpoints
            .contains(&"/auth/login".to_owned()));
    }

    #[test]
    fn login_redirect_landing_page_does_not_falsely_classify_as_hybrid_unauth() {
        let classifier = TargetFootprintClassifier::new();
        let input = TargetFootprintInput {
            program_id: "h1:wall".into(),
            asset_canonical: "wall.acme.example".into(),
            base_url: "https://wall.acme.example".into(),
            observed_statuses: vec![302, 200],
            response_headers: vec![("Location".into(), "/login".into())],
            observed_paths: vec!["/".into(), "/login".into()],
            html_titles_and_snippets: vec!["<title>Sign In</title>".into()],
            base_ev_usd: 900.0,
            ..TargetFootprintInput::default()
        };
        let fp = classifier.classify(&input);
        assert!(!fp.has_unauth_fast_slice);
        assert_eq!(
            fp.surface_kind,
            AuthSurfaceKind::ProvisionedTestAccountRequired
        );
        assert_eq!(
            fp.primary_lane,
            BatchExecutionLane::ProvisionedAccountWaitQueue
        );
        assert!(fp.account_req.unauth_actionable_endpoints.is_empty());
        assert_eq!(fp.account_req.auth_gated_endpoints, vec!["/".to_owned()]);
    }

    #[test]
    fn all_wait_queue_batch_allocates_zero_workers_and_maximizes_avoided_probes() {
        let classifier = TargetFootprintClassifier::new();
        let inputs = vec![
            TargetFootprintInput {
                program_id: "h1:mtls".into(),
                asset_canonical: "a.mtls.example".into(),
                base_url: "https://a.mtls.example".into(),
                observed_statuses: vec![496],
                tls_requires_client_cert: true,
                base_ev_usd: 2_000.0,
                ..TargetFootprintInput::default()
            },
            TargetFootprintInput {
                program_id: "h1:self".into(),
                asset_canonical: "b.self.example".into(),
                base_url: "https://b.self.example".into(),
                observed_statuses: vec![401],
                observed_paths: vec!["/signup".into(), "/api/orgs/{id}/settings".into()],
                openapi_authenticated_paths: vec!["/api/orgs/{id}/settings".into()],
                base_ev_usd: 1_500.0,
                ..TargetFootprintInput::default()
            },
        ];
        let plan = BatchLanePartitioner::new().classify_and_partition(
            &classifier,
            &inputs,
            PodProfile::Performance8Gb,
            ShardConfig::default(),
        );
        assert!(plan.immediate_unauth.is_empty());
        assert!(plan.immediate_credentialed.is_empty());
        assert_eq!(plan.worker_allocation.total_workers, 0);
        assert_eq!(plan.worker_allocation.unauth_workers, 0);
        assert_eq!(plan.worker_allocation.credentialed_workers, 0);
        assert_eq!(plan.self_service_account_queue.len(), 1);
        assert_eq!(plan.provisioned_account_wait_queue.len(), 1);
        assert!(plan.wasted_auth_wall_probes_avoided >= 2 * MIN_PROBES_PER_AUTH_WALL_HOST);
        assert!(plan.total_unlocked_ev_if_provisioned_usd > 0.0);
    }

    #[test]
    fn fifty_target_heterogeneous_batch_partition_across_two_shards_zero_starvation_and_exact_conservation(
    ) {
        let classifier = TargetFootprintClassifier::new();
        let mut inputs = Vec::with_capacity(50);

        for i in 0..50_usize {
            let asset = format!("target-{i:02}.batch.example");
            let base_url = format!("https://{asset}");
            let ev = 250.0 + ((i * 73) % 2_000) as f64;
            let input = match i % 5 {
                // 0: Pure unauthenticated public API
                0 => TargetFootprintInput {
                    program_id: "h1:batch-pub".into(),
                    asset_canonical: asset,
                    base_url,
                    observed_statuses: vec![200],
                    openapi_anonymous_paths: vec!["/status".into(), "/v1/catalog".into()],
                    base_ev_usd: ev,
                    ..TargetFootprintInput::default()
                },
                // 1: OptionalAuthHybrid with self-signup + multi-tenant orgs
                1 => TargetFootprintInput {
                    program_id: "h1:batch-hybrid".into(),
                    asset_canonical: asset,
                    base_url,
                    observed_statuses: vec![200, 401],
                    response_headers: vec![("WWW-Authenticate".into(), "Bearer".into())],
                    observed_paths: vec![
                        "/status".into(),
                        "/api/orgs/{id}/billing".into(),
                        "/signup".into(),
                    ],
                    openapi_anonymous_paths: vec!["/status".into()],
                    openapi_authenticated_paths: vec!["/api/orgs/{id}/billing".into()],
                    program_policy: Some(make_policy(Some("+wearehackerone.com"))),
                    base_ev_usd: ev,
                    ..TargetFootprintInput::default()
                },
                // 2: Already credentialed dual-account target
                2 => TargetFootprintInput {
                    program_id: "h1:batch-cred".into(),
                    asset_canonical: asset,
                    base_url,
                    observed_statuses: vec![401],
                    response_headers: vec![("WWW-Authenticate".into(), "Bearer".into())],
                    observed_paths: vec!["/api/projects/{id}/secrets".into()],
                    openapi_authenticated_paths: vec!["/api/projects/{id}/secrets".into()],
                    available_auth_profiles: 2,
                    base_ev_usd: ev,
                    ..TargetFootprintInput::default()
                },
                // 3: Enterprise Cloudflare Access + Okta SAML (provisioned wait queue)
                3 => TargetFootprintInput {
                    program_id: "bugcrowd:batch-ent".into(),
                    asset_canonical: asset,
                    base_url,
                    observed_statuses: vec![302],
                    response_headers: vec![
                        (
                            "Location".into(),
                            "https://corp.cloudflareaccess.com/cdn-cgi/access/login".into(),
                        ),
                        ("Set-Cookie".into(), "CF_Authorization=abc; HttpOnly".into()),
                    ],
                    observed_paths: vec!["/sso/saml".into(), "/tenants/".into()],
                    base_ev_usd: ev,
                    ..TargetFootprintInput::default()
                },
                // 4: Pure self-service auth target (no unauth slice)
                _ => TargetFootprintInput {
                    program_id: "intigriti:batch-self".into(),
                    asset_canonical: asset,
                    base_url,
                    observed_statuses: vec![401],
                    response_headers: vec![("WWW-Authenticate".into(), "Bearer".into())],
                    observed_paths: vec!["/register".into(), "/api/users/{id}/profile".into()],
                    openapi_authenticated_paths: vec!["/api/users/{id}/profile".into()],
                    program_policy: Some(make_policy(Some("+intigriti.me"))),
                    base_ev_usd: ev,
                    ..TargetFootprintInput::default()
                },
            };
            inputs.push(input);
        }

        let footprints = classifier.classify_batch(&inputs);
        assert_eq!(footprints.len(), 50);

        let shard0 = ShardConfig::new(0, 2).expect("shard 0/2");
        let shard1 = ShardConfig::new(1, 2).expect("shard 1/2");
        let partitioner = BatchLanePartitioner::new();
        let pod = PodProfile::Performance8Gb;
        let pod_cap = pod.budget().max_external_procs;

        let plan0 = partitioner.partition(&footprints, pod, shard0);
        let plan1 = partitioner.partition(&footprints, pod, shard1);

        // Exact disjoint ownership partition across both shards.
        assert_eq!(plan0.targets_seen, 50);
        assert_eq!(plan1.targets_seen, 50);
        assert_eq!(
            plan0.targets_owned_by_shard + plan1.targets_owned_by_shard,
            50
        );
        assert_eq!(
            plan0.targets_skipped_other_shards,
            plan1.targets_owned_by_shard
        );
        assert_eq!(
            plan1.targets_skipped_other_shards,
            plan0.targets_owned_by_shard
        );
        assert!(plan0.targets_owned_by_shard > 0 && plan1.targets_owned_by_shard > 0);

        // Verify zero starvation, exact worker budget conservation, monotonic EV ordering,
        // and exact unlocked EV accounting on BOTH shards.
        for plan in [&plan0, &plan1] {
            let alloc = plan.worker_allocation;
            assert_eq!(
                alloc.unauth_workers + alloc.credentialed_workers,
                alloc.total_workers
            );
            assert!(alloc.total_workers <= pod_cap);
            if !plan.immediate_unauth.is_empty() && !plan.immediate_credentialed.is_empty() {
                assert!(alloc.unauth_workers >= 1, "unauth lane starved!");
                assert!(
                    alloc.credentialed_workers >= 1,
                    "credentialed lane starved!"
                );
                assert_eq!(alloc.total_workers, pod_cap);
            }

            // Monotonic DESC EV ordering on all queues and runnable lanes.
            for w in plan.self_service_account_queue.windows(2) {
                assert!(w[0].estimated_auth_ev_uplift_usd >= w[1].estimated_auth_ev_uplift_usd);
            }
            for w in plan.provisioned_account_wait_queue.windows(2) {
                assert!(w[0].estimated_auth_ev_uplift_usd >= w[1].estimated_auth_ev_uplift_usd);
            }
            for w in plan.immediate_unauth.windows(2) {
                assert!(w[0].expected_ev_usd >= w[1].expected_ev_usd);
            }
            for w in plan.immediate_credentialed.windows(2) {
                assert!(w[0].expected_ev_usd >= w[1].expected_ev_usd);
            }

            // Exact EV sum check & positive auth-wall savings.
            let expected_unlocked: f64 = plan
                .self_service_account_queue
                .iter()
                .chain(plan.provisioned_account_wait_queue.iter())
                .map(|i| i.estimated_auth_ev_uplift_usd)
                .sum();
            assert!((plan.total_unlocked_ev_if_provisioned_usd - expected_unlocked).abs() < 1e-6);
            assert!(plan.total_unlocked_ev_if_provisioned_usd.is_finite());
            assert!(plan.wasted_auth_wall_probes_avoided > 0);
        }

        // Combined across both shards, all 10 dual-account credentialed targets are dual_role_ready.
        let total_dual_ready = plan0
            .immediate_credentialed
            .iter()
            .chain(plan1.immediate_credentialed.iter())
            .filter(|s| s.dual_role_ready)
            .count();
        assert_eq!(total_dual_ready, 10);

        // Combined across both shards, all 20 unauth/hybrid targets appear in immediate_unauth.
        let total_unauth_slices = plan0.immediate_unauth.len() + plan1.immediate_unauth.len();
        assert_eq!(total_unauth_slices, 20);

        // Re-running is 100% deterministic.
        assert_eq!(plan0, partitioner.partition(&footprints, pod, shard0));
        assert_eq!(plan1, partitioner.partition(&footprints, pod, shard1));
    }

    fn arb_status() -> impl Strategy<Value = u16> {
        prop_oneof![
            Just(200_u16),
            Just(204_u16),
            Just(302_u16),
            Just(401_u16),
            Just(403_u16),
            Just(404_u16),
            Just(429_u16),
            Just(495_u16),
            Just(496_u16),
            Just(500_u16),
        ]
    }

    fn arb_header() -> impl Strategy<Value = (String, String)> {
        prop_oneof![
            Just(("WWW-Authenticate".into(), "Bearer realm=\"api\"".into())),
            Just(("WWW-Authenticate".into(), "Basic realm=\"admin\"".into())),
            Just(("Set-Cookie".into(), "session_id=abc; HttpOnly".into())),
            Just(("Set-Cookie".into(), "CF_Authorization=xyz; HttpOnly".into())),
            Just(("Set-Cookie".into(), "XSRF-TOKEN=123".into())),
            Just(("Location".into(), "https://idp.example/saml2/sso".into())),
            Just(("Location".into(), "/login".into())),
            Just(("Access-Control-Allow-Headers".into(), "X-API-Key".into())),
            Just(("cf-mitigated".into(), "challenge".into())),
            Just(("Server".into(), "nginx".into())),
        ]
    }

    fn arb_path() -> impl Strategy<Value = String> {
        prop_oneof![
            Just("/status".into()),
            Just("/health".into()),
            Just("/signup".into()),
            Just("/login".into()),
            Just("/api/orgs/123/billing".into()),
            Just("/api/users/{id}".into()),
            Just("/tenants/".into()),
            Just("/projects/{id}".into()),
            Just("/admin".into()),
            Just("/graphql".into()),
            Just("/v1/public/catalog".into()),
        ]
    }

    fn arb_ev() -> impl Strategy<Value = f64> {
        prop_oneof![
            0.0_f64..100_000.0_f64,
            Just(0.0_f64),
            Just(-100.0_f64),
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
            Just(f64::MAX),
        ]
    }

    fn arb_input() -> impl Strategy<Value = TargetFootprintInput> {
        (
            "[a-z]{2,8}:[a-z0-9-]{2,8}",
            "[a-z0-9-]{2,10}\\.example\\.test",
            prop::collection::vec(arb_status(), 0..5),
            prop::collection::vec(arb_header(), 0..4),
            prop::collection::vec(arb_path(), 0..5),
            prop::collection::vec(
                prop_oneof![
                    Just("Create account".into()),
                    Just("Sign up is disabled".into()),
                    Just("Verify your identity (KYC)".into()),
                    Just("Just a moment...".into()),
                    Just("Public API docs".into()),
                ],
                0..3,
            ),
            prop::collection::vec(arb_path(), 0..3),
            prop::collection::vec(arb_path(), 0..3),
            any::<bool>(),
            0_u8..4_u8,
            arb_ev(),
        )
            .prop_map(
                |(
                    program_id,
                    asset_canonical,
                    observed_statuses,
                    response_headers,
                    observed_paths,
                    html_titles_and_snippets,
                    openapi_anonymous_paths,
                    openapi_authenticated_paths,
                    tls_requires_client_cert,
                    available_auth_profiles,
                    base_ev_usd,
                )| TargetFootprintInput {
                    program_id,
                    base_url: format!("https://{asset_canonical}"),
                    asset_canonical,
                    observed_statuses,
                    response_headers,
                    observed_paths,
                    html_titles_and_snippets,
                    openapi_security_schemes: Vec::new(),
                    openapi_anonymous_paths,
                    openapi_authenticated_paths,
                    graphql_errors: Vec::new(),
                    tls_requires_client_cert,
                    program_policy: None,
                    available_auth_profiles,
                    base_ev_usd,
                },
            )
    }

    proptest! {
        #[test]
        fn prop_classify_confidence_and_ev_always_finite_and_bounded(input in arb_input()) {
            let classifier = TargetFootprintClassifier::new();
            let fp = classifier.classify(&input);

            prop_assert!(fp.confidence.is_finite());
            prop_assert!((0.0..=1.0).contains(&fp.confidence));
            prop_assert!(fp.base_ev_usd.is_finite() && fp.base_ev_usd >= 0.0);
            prop_assert!(fp.account_req.estimated_auth_ev_uplift_usd.is_finite());
            prop_assert!(fp.account_req.estimated_auth_ev_uplift_usd >= 0.0);
            prop_assert!(fp.account_req.accounts_needed <= 2);

            if fp.surface_kind == AuthSurfaceKind::UnauthenticatedPublic {
                prop_assert_eq!(fp.account_req.accounts_needed, 0);
                prop_assert_eq!(fp.account_req.estimated_auth_ev_uplift_usd, 0.0);
            }
        }

        #[test]
        fn prop_batch_partition_across_shards_conserves_targets_workers_and_finite_ev(
            inputs in prop::collection::vec(arb_input(), 0..32),
            shard_total in 1_u32..5_u32,
            pod_idx in 0_usize..3_usize,
        ) {
            let pod = match pod_idx {
                0 => PodProfile::Small2Gb,
                1 => PodProfile::Standard4Gb,
                _ => PodProfile::Performance8Gb,
            };
            let pod_cap = pod.budget().max_external_procs;
            let classifier = TargetFootprintClassifier::new();
            let footprints = classifier.classify_batch(&inputs);
            let partitioner = BatchLanePartitioner::new();

            let mut total_owned = 0_usize;
            for idx in 0..shard_total {
                let shard = ShardConfig::new(idx, shard_total).expect("valid shard");
                let plan = partitioner.partition(&footprints, pod, shard);

                total_owned += plan.targets_owned_by_shard;
                prop_assert_eq!(
                    plan.targets_owned_by_shard + plan.targets_skipped_other_shards,
                    footprints.len()
                );

                // Worker conservation & pod ceiling & non-starvation.
                let a = plan.worker_allocation;
                prop_assert_eq!(a.unauth_workers + a.credentialed_workers, a.total_workers);
                prop_assert!(a.total_workers <= pod_cap);
                prop_assert!(a.unauth_workers <= plan.immediate_unauth.len());
                prop_assert!(a.credentialed_workers <= plan.immediate_credentialed.len());
                if pod_cap >= 2
                    && !plan.immediate_unauth.is_empty()
                    && !plan.immediate_credentialed.is_empty()
                {
                    prop_assert!(a.unauth_workers >= 1);
                    prop_assert!(a.credentialed_workers >= 1);
                }

                // Zero NaN/Inf on all float fields.
                prop_assert!(plan.total_unlocked_ev_if_provisioned_usd.is_finite());
                prop_assert!(plan.total_unlocked_ev_if_provisioned_usd >= 0.0);
                for s in plan
                    .immediate_unauth
                    .iter()
                    .chain(plan.immediate_credentialed.iter())
                {
                    prop_assert!(s.expected_ev_usd.is_finite() && s.expected_ev_usd >= 0.0);
                    prop_assert!(s.confidence.is_finite() && (0.0..=1.0).contains(&s.confidence));
                }
                for q in plan
                    .self_service_account_queue
                    .iter()
                    .chain(plan.provisioned_account_wait_queue.iter())
                {
                    prop_assert!(
                        q.estimated_auth_ev_uplift_usd.is_finite()
                            && q.estimated_auth_ev_uplift_usd >= 0.0
                    );
                }

                // Monotonic DESC EV ordering on queues.
                for w in plan.self_service_account_queue.windows(2) {
                    prop_assert!(
                        w[0].estimated_auth_ev_uplift_usd >= w[1].estimated_auth_ev_uplift_usd
                    );
                }
                for w in plan.provisioned_account_wait_queue.windows(2) {
                    prop_assert!(
                        w[0].estimated_auth_ev_uplift_usd >= w[1].estimated_auth_ev_uplift_usd
                    );
                }
            }

            prop_assert_eq!(total_owned, footprints.len());
        }

        #[test]
        fn prop_worker_allocation_direct_bounds(
            cap in 0_usize..16_usize,
            u_cnt in 0_usize..40_usize,
            c_cnt in 0_usize..40_usize,
            u_ev_scale in 0.0_f64..1_000.0_f64,
            c_ev_scale in 0.0_f64..1_000.0_f64,
        ) {
            let make_slice = |i: usize, lane: BatchExecutionLane, ev: f64| BatchTargetSlice {
                program_id: "p".into(),
                asset_canonical: format!("a{i}.test"),
                lane,
                surface_kind: AuthSurfaceKind::OptionalAuthHybrid,
                endpoints: vec!["/".into()],
                accounts_needed: 1,
                available_auth_profiles: 1,
                dual_role_ready: false,
                expected_ev_usd: ev,
                confidence: 0.8,
            };
            let unauth: Vec<_> = (0..u_cnt)
                .map(|i| make_slice(i, BatchExecutionLane::ImmediateUnauth, u_ev_scale))
                .collect();
            let cred: Vec<_> = (0..c_cnt)
                .map(|i| make_slice(i, BatchExecutionLane::ImmediateCredentialed, c_ev_scale))
                .collect();

            let alloc = allocate_workers(cap, &unauth, &cred);
            prop_assert_eq!(alloc.unauth_workers + alloc.credentialed_workers, alloc.total_workers);
            prop_assert_eq!(alloc.total_workers, cap.min(u_cnt + c_cnt));
            prop_assert!(alloc.unauth_workers <= u_cnt);
            prop_assert!(alloc.credentialed_workers <= c_cnt);
            if cap >= 2 && u_cnt > 0 && c_cnt > 0 {
                prop_assert!(alloc.unauth_workers >= 1);
                prop_assert!(alloc.credentialed_workers >= 1);
            }
        }
    }

    #[test]
    fn target_footprint_input_deserializes_minimal_json_via_serde_default() {
        let minimal: TargetFootprintInput = serde_json::from_str(
            r#"{"program_id":"h1:acme","asset_canonical":"api.acme.test","base_url":"https://api.acme.test","observed_statuses":[200]}"#,
        )
        .expect("minimal JSON must deserialize with #[serde(default)]");
        assert_eq!(minimal.program_id, "h1:acme");
        assert_eq!(minimal.observed_statuses, vec![200]);
        assert!(minimal.openapi_security_schemes.is_empty());
        assert!(minimal.graphql_errors.is_empty());
        assert!(!minimal.tls_requires_client_cert);
        assert!(minimal.program_policy.is_none());
        assert_eq!(minimal.available_auth_profiles, 0);

        let empty: TargetFootprintInput = serde_json::from_str("{}").expect("empty object");
        assert_eq!(empty, TargetFootprintInput::default());
    }

    #[test]
    fn footprint_covers_cors_headers_tenant_paths_html_links_utf8_cap_and_empty_rationale() {
        let classifier = TargetFootprintClassifier::new();
        let input = TargetFootprintInput {
            program_id: "h1:acme".into(),
            asset_canonical: "api.acme.test".into(),
            base_url: "https://api.acme.test/orgs/{orgId}/members".into(),
            observed_statuses: vec![401],
            response_headers: vec![
                (
                    "access-control-allow-headers".into(),
                    "api-key, x-subscription-key, x-csrf-token, x-tenant-id, authorization".into(),
                ),
                ("x-api-key".into(), "required".into()),
                ("x-tenant-id".into(), "acme".into()),
                ("x-csrf-token".into(), "1".into()),
            ],
            observed_paths: vec![
                "/api/v1/items/{orgId}/members".into(),
                "/api/v1/items/:userId/profile".into(),
                "/api/v1/items/<tenant_id>/settings".into(),
            ],
            html_titles_and_snippets: vec![
                r#"<a href="/saml/sso/login">SSO</a><a href="/cdn-cgi/access/login">CF</a>"#.into(),
            ],
            available_auth_profiles: 0,
            ..TargetFootprintInput::default()
        };
        let fp = classifier.classify(&input);
        assert!(fp.mechanisms.contains(&DetectedAuthMechanism::ApiKeyHeader));
        assert!(fp
            .mechanisms
            .contains(&DetectedAuthMechanism::MultiTenantOrgId));
        assert!(fp
            .mechanisms
            .contains(&DetectedAuthMechanism::CsrfTokenProtected));
        assert!(fp.mechanisms.contains(&DetectedAuthMechanism::JwtBearer));

        // Exercise apply_to_observables across all mechanism flags.
        let mut obs = AssetObservables::default();
        fp.apply_to_observables(&mut obs);
        assert!(obs.has_auth_or_sso);

        // Exercise empty-rationale fallback in BatchLanePartitioner when a manually built footprint has empty rationale.
        let mut fp_no_rat = fp;
        fp_no_rat.account_req.rationale.clear();
        fp_no_rat.account_req.accounts_needed = 2;
        fp_no_rat.available_auth_profiles = 0;
        let plan = BatchLanePartitioner::new().partition(
            &[fp_no_rat],
            PodProfile::Standard4Gb,
            ShardConfig::new(0, 1).expect("shard"),
        );
        assert!(plan.provisioned_account_wait_queue.iter().any(|a| a
            .rationale
            .iter()
            .any(|r| r.contains("requires 2 test account"))));

        // Exercise cap_str_bytes on multi-byte UTF-8 boundary.
        let utf8 = "日本語テスト文字列";
        let capped = cap_str_bytes(utf8, 7);
        assert!(capped.len() <= 7 && utf8.starts_with(capped));
    }
}
