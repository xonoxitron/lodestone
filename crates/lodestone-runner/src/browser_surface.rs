//! Read-Only SPA & Offline HAR 1.2 Surface Ingestion ([`BrowserSurfaceSnapshot`],
//! [`parse_har_1_2_surface`], [`ingest_browser_surface_snapshots`], and optional
//! proxy-pinned [`BrowserRenderStage`] for `blood-browser`).
//!
//! Security & operational invariants:
//! - `#![forbid(unsafe_code)]`, pure safe Rust, zero new external crates.
//! - **Strictly value-free** forms ([`BrowserFormSummary`]) and cookies
//!   ([`BrowserCookieFlags`]): raw `<input value="...">` and `Set-Cookie` / `Cookie`
//!   values are discarded at parse time and NEVER persisted.
//! - Every URL passes fail-closed through [`ScopeEvaluator`] + [`SecretRedactor`] +
//!   query/fragment secret scrubbing before entering snapshots, graph edges, or deltas.
//! - Live `blood-browser` execution is strictly opt-in behind
//!   `ActiveScanPolicy.authorized_active == true`, [`lodestone_core::ProgramPolicy`] automation checks,
//!   loopback [`crate::proxy::ScopeEgressProxy`] (`--proxy`, mitigating custom TLS stacks),
//!   `--block-private-networks`, exact per-target `--allow-origin`, `--process-per-page`,
//!   and `--block-request` rules blocking `POST`, `PUT`, `PATCH`, `DELETE`, and `websocket`.
//! - Offline HAR 1.2 JSON ingestion works with zero network traffic even when `blood-browser`
//!   is not installed.

use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use async_trait::async_trait;
use lodestone_core::{
    blake3_hex, is_hard_blocked_hostname, is_hard_blocked_ip, now_unix_secs, AdapterStatus,
    AssetObservables, CommandExecutor, DeltaEvent, DeltaEventKind, ExcavatedArtifact, GraphEdge,
    GraphNode, ScopeAction, ScopeCandidate, ScopeDecision, ScopeDenyReason, ScopeEvaluator,
    SecretRedactor, Stage, StageAdapter, StageContext, StageError, StageInput, StageOutput,
    StageStats, Trusted,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;
use url::{Host, Url};
use zeroize::Zeroizing;

use crate::excavator::PassiveExcavator;
use crate::footprint::TargetFootprintInput;
use crate::posture_drift::{
    CookieSecurityFlags, RawCaptureInput, SameSiteLevel, MAX_TRACKED_COOKIES,
};
use crate::stages::{
    build_proxy_env, cached_telemetry_redactor, classify_url_signals,
    enforce_active_automation_policy, normalize_valid_fqdn, parse_bounded_u16,
    scrub_url_query_secrets, upsert_graph_node, validate_active_url_target,
    validate_loopback_proxy_url, validate_telemetry_url, ActiveScanPolicy,
};
use crate::subprocess::{build_budgeted_command_spec, BinaryRegistry};

/// Hard byte ceiling on offline HAR 1.2 JSON inputs (`16 MiB`).
pub const MAX_HAR_INPUT_BYTES: usize = 16 * 1024 * 1024;

/// Hard entry count ceiling processed from a single HAR 1.2 document (`2,048` entries).
pub const MAX_HAR_ENTRIES: usize = 2_048;

const MAX_HTML_SCAN_BYTES: usize = 512 * 1024;
const MAX_TITLE_CHARS: usize = 256;
const MAX_HEADER_VALUE_CHARS: usize = 2_048;
const MAX_FORMS_PER_SNAPSHOT: usize = 128;
const MAX_INPUT_NAMES_PER_FORM: usize = 64;
const MAX_LINKS_PER_SNAPSHOT: usize = 512;
const MAX_SCRIPTS_PER_SNAPSHOT: usize = 256;
const MAX_XHR_PER_SNAPSHOT: usize = 512;
const MAX_HEADERS_PER_SNAPSHOT: usize = 128;

/// Read-only `--block-request` rules passed to `blood-browser` to guarantee zero HTTP state
/// mutation and zero WebSocket egress during SPA hydration.
const READ_ONLY_BLOCK_REQUEST_RULES: &[&str] = &[
    "*,POST,*",
    "*,PUT,*",
    "*,PATCH,*",
    "*,DELETE,*",
    "*,*,websocket",
];

/// Strictly **value-free** structural summary of a discovered HTML form.
///
/// Never stores `<input value="...">` or submitted form data.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BrowserFormSummary {
    /// Canonical, secret-scrubbed form action URL or path.
    pub action: String,
    /// Uppercase HTTP form method (e.g. `"GET"`, `"POST"`).
    pub method: String,
    /// Deduplicated sanitized field `name` identifiers (strictly value-free).
    pub input_names: Vec<String>,
    /// `true` when the form contains a password input (`type="password"` or password field name).
    pub has_password_field: bool,
    /// `true` when the form contains a CSRF/anti-forgery hidden token input name.
    pub has_csrf_field: bool,
}

/// Strictly **value-free** security-attribute summary of an HTTP/browser cookie.
///
/// Cookie value bytes are discarded immediately during parsing and never stored.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BrowserCookieFlags {
    /// Sanitized cookie name (scrubbed through [`SecretRedactor`], never includes value).
    pub name: String,
    /// Optional `Domain` attribute scope (`None` for host-only cookies).
    pub domain: Option<String>,
    /// Optional `Path` attribute scope.
    pub path: Option<String>,
    /// `true` when `HttpOnly` is set.
    pub http_only: bool,
    /// `true` when `Secure` is set.
    pub secure: bool,
    /// Normalized `SameSite` attribute (`"Strict"`, `"Lax"`, `"None"`, or `None`).
    pub same_site: Option<String>,
}

impl BrowserCookieFlags {
    /// Projects this value-free cookie summary into [`CookieSecurityFlags`] for
    /// [`crate::posture_drift::PostureDriftEngine`].
    #[must_use]
    pub fn to_cookie_security_flags(&self, origin_host: Option<&str>) -> CookieSecurityFlags {
        let same_site = match self
            .same_site
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("strict") => SameSiteLevel::Strict,
            Some("lax") => SameSiteLevel::Lax,
            _ => SameSiteLevel::NoneOrMissing,
        };
        let host_only_scope = match (&self.domain, origin_host) {
            (None, _) => true,
            (Some(dom), _) if dom.trim().is_empty() => true,
            (Some(dom), Some(host)) => {
                let d = dom.trim().to_ascii_lowercase();
                !d.starts_with('.') && d == host.trim().to_ascii_lowercase()
            }
            (Some(dom), None) => !dom.trim().starts_with('.'),
        };
        CookieSecurityFlags {
            http_only: self.http_only,
            secure: self.secure,
            same_site,
            host_only_scope,
        }
    }

    /// Formats a strictly value-free synthetic `Set-Cookie` header value
    /// (`<name>=[REDACTED]; ...`) suitable for feeding [`RawCaptureInput`] and
    /// [`TargetFootprintInput`] without retaining any cookie bytes.
    #[must_use]
    pub fn to_synthetic_set_cookie_header(&self) -> String {
        let mut out = format!("{}=[REDACTED]", self.name);
        if let Some(domain) = &self.domain {
            if !domain.trim().is_empty() {
                out.push_str("; Domain=");
                out.push_str(domain.trim());
            }
        }
        if let Some(path) = &self.path {
            if !path.trim().is_empty() {
                out.push_str("; Path=");
                out.push_str(path.trim());
            }
        }
        if self.http_only {
            out.push_str("; HttpOnly");
        }
        if self.secure {
            out.push_str("; Secure");
        }
        if let Some(ss) = &self.same_site {
            if !ss.trim().is_empty() {
                out.push_str("; SameSite=");
                out.push_str(ss.trim());
            }
        }
        out
    }
}

/// Scope-validated, secret-scrubbed XHR/Fetch/API request observed during SPA hydration or HAR replay.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BrowserXhrEndpoint {
    /// Uppercase HTTP request method (e.g. `"GET"`, `"POST"`).
    pub method: String,
    /// Scope-validated, query/fragment-scrubbed endpoint URL.
    pub url: String,
    /// Observed HTTP response status code (`0` if unknown).
    pub status_code: u16,
    /// Normalized response MIME media type (if present).
    pub content_type: Option<String>,
}

/// Read-only, scope-gated, secret-scrubbed SPA / HAR 1.2 browser surface snapshot for one origin.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BrowserSurfaceSnapshot {
    /// Canonical origin URL (`scheme://host[:port]`).
    pub origin_url: String,
    /// Final resolved in-scope URL after redirects / hydration.
    pub final_url: String,
    /// Primary HTTP response status code.
    pub status_code: u16,
    /// Secret-scrubbed document `<title>`, if present.
    pub title: Option<String>,
    /// Scope-validated, secret-scrubbed discovered hyperlinks.
    pub links: Vec<String>,
    /// Strictly value-free structural HTML forms discovered on the page.
    pub forms: Vec<BrowserFormSummary>,
    /// Strictly value-free cookie names and security flags.
    pub cookies: Vec<BrowserCookieFlags>,
    /// Scope-validated, secret-scrubbed XHR/Fetch API endpoints.
    pub xhr_endpoints: Vec<BrowserXhrEndpoint>,
    /// Lowercased, secret-scrubbed non-credential response headers (`Authorization`, `Cookie`,
    /// `Set-Cookie`, and API key headers are stripped).
    pub response_headers: BTreeMap<String, String>,
    /// Scope-validated, secret-scrubbed script asset URLs.
    pub scripts: Vec<String>,
}

impl BrowserSurfaceSnapshot {
    /// Converts this post-JS SPA / HAR snapshot into a [`TargetFootprintInput`] ready for
    /// [`crate::footprint::TargetFootprintClassifier`], surfacing hydrated login/auth forms,
    /// CSRF tokens, OAuth redirects, XHR paths, and value-free session cookie signals.
    #[must_use]
    pub fn to_footprint_input(&self) -> TargetFootprintInput {
        self.to_footprint_input_for_program("", 0.0)
    }

    /// Converts this snapshot into a [`TargetFootprintInput`] populated with `program_id` and
    /// `base_ev_usd` prior for [`crate::footprint::TargetFootprintClassifier`].
    #[must_use]
    pub fn to_footprint_input_for_program(
        &self,
        program_id: &str,
        base_ev_usd: f64,
    ) -> TargetFootprintInput {
        let asset_canonical = extract_url_host(&self.origin_url)
            .or_else(|| extract_url_host(&self.final_url))
            .unwrap_or_else(|| self.origin_url.clone());

        let mut statuses = Vec::new();
        if self.status_code > 0 {
            statuses.push(self.status_code);
        }
        for xhr in &self.xhr_endpoints {
            if xhr.status_code > 0 && !statuses.contains(&xhr.status_code) {
                statuses.push(xhr.status_code);
            }
        }

        let mut headers: Vec<(String, String)> = self
            .response_headers
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        for cookie in &self.cookies {
            headers.push((
                "set-cookie".to_owned(),
                cookie.to_synthetic_set_cookie_header(),
            ));
        }
        if !self.final_url.is_empty()
            && self.final_url != self.origin_url
            && !self.response_headers.contains_key("location")
        {
            headers.push(("location".to_owned(), self.final_url.clone()));
        }

        let mut path_set = BTreeSet::new();
        for candidate in [&self.origin_url, &self.final_url]
            .into_iter()
            .chain(self.links.iter())
            .chain(self.xhr_endpoints.iter().map(|x| &x.url))
        {
            if let Some(path) = extract_url_path(candidate) {
                path_set.insert(path);
            }
        }
        for form in &self.forms {
            if let Some(path) = extract_url_path(&form.action) {
                path_set.insert(path);
            } else if !form.action.trim().is_empty() {
                path_set.insert(form.action.trim().to_owned());
            }
            if form.has_password_field {
                path_set.insert("/login".to_owned());
            }
        }

        let mut snippets = Vec::new();
        if let Some(title) = &self.title {
            if !title.trim().is_empty() {
                snippets.push(title.clone());
            }
        }
        for form in &self.forms {
            let mut marker = format!(
                "<form action=\"{}\" method=\"{}\">",
                form.action, form.method
            );
            if form.has_password_field {
                marker.push_str("<input type=\"password\" name=\"password\">");
            }
            if form.has_csrf_field {
                marker.push_str("<input type=\"hidden\" name=\"csrf_token\">");
            }
            for name in &form.input_names {
                marker.push_str("<input name=\"");
                marker.push_str(name);
                marker.push_str("\">");
            }
            marker.push_str("</form>");
            snippets.push(marker);
        }
        for link in &self.links {
            if link.to_ascii_lowercase().contains("login")
                || link.to_ascii_lowercase().contains("signup")
                || link.to_ascii_lowercase().contains("register")
                || link.to_ascii_lowercase().contains("oauth")
                || link.to_ascii_lowercase().contains("saml")
            {
                snippets.push(format!("<a href=\"{link}\">link</a>"));
            }
        }

        TargetFootprintInput {
            program_id: program_id.to_owned(),
            asset_canonical,
            base_url: self.origin_url.clone(),
            observed_statuses: statuses,
            response_headers: headers,
            observed_paths: path_set.into_iter().collect(),
            html_titles_and_snippets: snippets,
            base_ev_usd,
            ..TargetFootprintInput::default()
        }
    }

    /// Projects this snapshot into `(headers, cookie_flags)` ready to feed
    /// [`crate::posture_drift::PostureDriftEngine`].
    ///
    /// Returned `headers` include all scrubbed non-credential response headers plus value-free
    /// synthetic `set-cookie` entries (`<name>=[REDACTED]; ...`) so posture drift analysis sees
    /// every post-JS security header and cookie flag with zero raw cookie bytes.
    #[must_use]
    pub fn to_posture_headers_and_cookies(
        &self,
    ) -> (Vec<(String, String)>, BTreeMap<String, CookieSecurityFlags>) {
        let origin_host = extract_url_host(&self.origin_url);
        let mut headers: Vec<(String, String)> = self
            .response_headers
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut cookie_flags = BTreeMap::new();
        for cookie in self.cookies.iter().take(MAX_TRACKED_COOKIES) {
            if cookie.name.trim().is_empty() {
                continue;
            }
            headers.push((
                "set-cookie".to_owned(),
                cookie.to_synthetic_set_cookie_header(),
            ));
            cookie_flags.insert(
                cookie.name.clone(),
                cookie.to_cookie_security_flags(origin_host.as_deref()),
            );
        }
        (headers, cookie_flags)
    }

    /// Convenience conversion building a [`RawCaptureInput`] for direct ingestion by
    /// [`crate::posture_drift::PostureDriftEngine::ingest_capture`].
    #[must_use]
    pub fn to_raw_capture_input(&self, program_id: &str, captured_at_unix: i64) -> RawCaptureInput {
        let (headers, _) = self.to_posture_headers_and_cookies();
        let is_auth_bearing = !self.cookies.is_empty()
            || self.forms.iter().any(|f| f.has_password_field)
            || self.status_code == 401
            || self.status_code == 403;
        RawCaptureInput {
            program_id: program_id.to_owned(),
            origin_url: self.origin_url.clone(),
            captured_at_unix,
            status_code: self.status_code,
            headers,
            body_snippet: self.title.clone(),
            body_len_bytes: None,
            tls_version: None,
            tls_cipher_suite: None,
            openapi_auth_scheme_count: None,
            origin_reflected: false,
            is_auth_bearing,
        }
    }
}

/// Normalized observables, OAM-Lite graph deltas, excavated artifacts, and route deltas
/// produced by [`ingest_browser_surface_snapshots`].
#[derive(Debug, Clone, Default)]
pub struct BrowserSurfaceIngestBatch {
    /// Per-URL [`AssetObservables`] enriched with post-JS auth/API/form signals.
    pub observables: Vec<AssetObservables>,
    /// OAM-Lite attack-surface graph nodes (`fqdn`/`ip`/`url`).
    pub graph_nodes: Vec<GraphNode>,
    /// Directed OAM-Lite graph edges (`SERVES`, `LINKS_TO`, `CALLS_API`, `LOADS_SCRIPT`).
    pub graph_edges: Vec<GraphEdge>,
    /// Secret-redacted cloud references, masked credential candidates, and distance-1 affiliates.
    pub excavated: Vec<ExcavatedArtifact>,
    /// Deduplicated `NewRouteAdded` deltas for newly observed SPA/HAR routes.
    pub deltas: Vec<DeltaEvent>,
    /// Count of snapshots or nested URLs rejected by fail-closed scope evaluation.
    pub dropped_out_of_scope: u64,
}

impl BrowserSurfaceIngestBatch {
    fn extend(&mut self, other: Self) {
        self.observables.extend(other.observables);
        self.graph_nodes.extend(other.graph_nodes);
        self.graph_edges.extend(other.graph_edges);
        self.excavated.extend(other.excavated);
        self.deltas.extend(other.deltas);
        self.dropped_out_of_scope += other.dropped_out_of_scope;
    }
}

struct HtmlSurfaceRegexes {
    title: Option<Regex>,
    anchor_href: Option<Regex>,
    script_src: Option<Regex>,
    form_block: Option<Regex>,
    form_open_tag: Option<Regex>,
    field_tag: Option<Regex>,
    attr_action: Option<Regex>,
    attr_method: Option<Regex>,
    attr_name: Option<Regex>,
    attr_type: Option<Regex>,
}

fn html_surface_regexes() -> &'static HtmlSurfaceRegexes {
    static RE: OnceLock<HtmlSurfaceRegexes> = OnceLock::new();
    RE.get_or_init(|| HtmlSurfaceRegexes {
        title: Regex::new(r"(?is)<title\b[^>]*>([^<]{1,512})</title>").ok(),
        anchor_href: Regex::new(r#"(?is)<a\b[^>]{0,1024}\bhref\s*=\s*(?:"([^"]{1,2048})"|'([^']{1,2048})'|([^\s"'<>`]{1,2048}))"#).ok(),
        script_src: Regex::new(r#"(?is)<script\b[^>]{0,1024}\bsrc\s*=\s*(?:"([^"]{1,2048})"|'([^']{1,2048})'|([^\s"'<>`]{1,2048}))"#).ok(),
        form_block: Regex::new(r"(?is)<form\b[^>]{0,1024}>.*?</form>").ok(),
        form_open_tag: Regex::new(r"(?is)<form\b([^>]{0,1024})>").ok(),
        field_tag: Regex::new(r"(?is)<(?:input|select|textarea)\b([^>]{0,1024})>").ok(),
        attr_action: Regex::new(r#"(?is)\baction\s*=\s*(?:"([^"]{0,2048})"|'([^']{0,2048})'|([^\s"'<>`]{1,2048}))"#).ok(),
        attr_method: Regex::new(r#"(?is)\bmethod\s*=\s*(?:"([^"]{1,32})"|'([^']{1,32})'|([A-Za-z]{1,32}))"#).ok(),
        attr_name: Regex::new(r#"(?is)\bname\s*=\s*(?:"([^"]{1,128})"|'([^']{1,128})'|([^\s"'<>`]{1,128}))"#).ok(),
        attr_type: Regex::new(r#"(?is)\btype\s*=\s*(?:"([^"]{1,64})"|'([^']{1,64})'|([A-Za-z0-9_-]{1,64}))"#).ok(),
    })
}

fn first_capture_group<'a>(caps: &regex::Captures<'a>) -> Option<&'a str> {
    caps.get(1)
        .or_else(|| caps.get(2))
        .or_else(|| caps.get(3))
        .map(|m| m.as_str())
}

fn cap_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn is_sensitive_header_name(lower_name: &str) -> bool {
    matches!(
        lower_name,
        "authorization"
            | "proxy-authorization"
            | "cookie"
            | "set-cookie"
            | "x-api-key"
            | "x-auth-token"
            | "x-access-token"
            | "x-csrf-token"
            | "x-xsrf-token"
            | "x-session-token"
            | "x-amz-security-token"
            | "private-token"
    )
}

fn is_csrf_field_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower.contains("csrf")
        || lower.contains("xsrf")
        || lower == "_token"
        || lower.contains("authenticity_token")
        || lower.contains("requestverificationtoken")
        || lower.contains("anti_forgery")
        || lower.contains("antiforgery")
}

fn is_password_field_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower == "pass"
        || lower == "pwd"
        || lower.contains("password")
        || lower.contains("passwd")
        || lower.contains("passphrase")
}

fn sanitize_token(raw: &str, redactor: &SecretRedactor, max_chars: usize) -> String {
    let scrubbed = redactor.scrub(raw.trim());
    scrubbed
        .chars()
        .filter(|c| !c.is_control())
        .take(max_chars)
        .collect()
}

fn normalize_same_site(raw: &str) -> Option<String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "strict" => Some("Strict".to_owned()),
        "lax" => Some("Lax".to_owned()),
        "none" => Some("None".to_owned()),
        _ => None,
    }
}

/// Parses a raw `Set-Cookie` header value into a strictly **value-free** [`BrowserCookieFlags`],
/// discarding every byte after the first `=` in the `name=value` pair immediately.
fn parse_set_cookie_flags(
    raw_header: &str,
    redactor: &SecretRedactor,
) -> Option<BrowserCookieFlags> {
    let trimmed = raw_header.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut parts = trimmed.split(';');
    let first = parts.next()?.trim();
    let raw_name = first.split_once('=').map_or(first, |(n, _)| n).trim();
    let name = sanitize_token(raw_name, redactor, 128);
    if name.is_empty() {
        return None;
    }

    let mut flags = BrowserCookieFlags {
        name,
        ..BrowserCookieFlags::default()
    };
    for attr in parts {
        let attr = attr.trim();
        if attr.is_empty() {
            continue;
        }
        if let Some((k, v)) = attr.split_once('=') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "domain" if !val.is_empty() => {
                    flags.domain = Some(sanitize_token(val, redactor, 128));
                }
                "path" if !val.is_empty() => {
                    flags.path = Some(sanitize_token(val, redactor, 256));
                }
                "samesite" => {
                    flags.same_site = normalize_same_site(val);
                }
                _ => {}
            }
        } else {
            let flag = attr.to_ascii_lowercase();
            if flag == "httponly" {
                flags.http_only = true;
            } else if flag == "secure" {
                flags.secure = true;
            }
        }
    }
    Some(flags)
}

fn canonical_origin_from_url(raw_url: &str) -> Option<String> {
    let parsed = Url::parse(raw_url).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    let host_str = match parsed.host()? {
        Host::Domain(d) => d.trim_end_matches('.').to_ascii_lowercase(),
        Host::Ipv4(v4) => v4.to_string(),
        Host::Ipv6(v6) => format!("[{v6}]"),
    };
    let port_suffix = match (parsed.scheme(), parsed.port()) {
        ("http", Some(80)) | ("https", Some(443)) | (_, None) => String::new(),
        (_, Some(p)) => format!(":{p}"),
    };
    Some(format!("{}://{host_str}{port_suffix}", parsed.scheme()))
}

fn extract_url_host(raw_url: &str) -> Option<String> {
    let parsed = Url::parse(raw_url).ok()?;
    match parsed.host()? {
        Host::Domain(d) => Some(d.trim_end_matches('.').to_ascii_lowercase()),
        Host::Ipv4(v4) => Some(v4.to_string()),
        Host::Ipv6(v6) => Some(v6.to_string()),
    }
}

fn extract_url_path(raw_url: &str) -> Option<String> {
    let parsed = Url::parse(raw_url).ok()?;
    let path = parsed.path();
    if path.is_empty() {
        Some("/".to_owned())
    } else {
        Some(path.to_owned())
    }
}

fn resolve_relative_url(base_url: &str, candidate: &str) -> Option<String> {
    let trimmed = candidate.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('#')
        || trimmed.to_ascii_lowercase().starts_with("javascript:")
        || trimmed.to_ascii_lowercase().starts_with("data:")
        || trimmed.to_ascii_lowercase().starts_with("mailto:")
    {
        return None;
    }
    let base = Url::parse(base_url).ok()?;
    let joined = base.join(trimmed).ok()?;
    if !matches!(joined.scheme(), "http" | "https") {
        return None;
    }
    Some(joined.as_str().to_owned())
}

fn normalize_mime_type(raw: &str) -> Option<String> {
    let base = raw
        .split(';')
        .next()
        .unwrap_or(raw)
        .trim()
        .to_ascii_lowercase();
    if base.is_empty() {
        None
    } else {
        Some(cap_chars(&base, 128))
    }
}

fn is_script_url(url: &str) -> bool {
    if let Ok(parsed) = Url::parse(url) {
        let lower = parsed.path().to_ascii_lowercase();
        return lower.ends_with(".js") || lower.ends_with(".mjs");
    }
    false
}

fn is_api_like_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    lower.contains("/api/")
        || lower.ends_with("/api")
        || lower.contains("/graphql")
        || lower.contains("/v1/")
        || lower.contains("/v2/")
        || lower.contains("/v3/")
        || lower.contains("/rpc")
        || lower.contains("/oauth")
}

/// Mutable accumulator aggregating one or more HAR 1.2 entries per canonical origin.
struct OriginAccumulator {
    origin_url: String,
    final_url: String,
    status_code: u16,
    title: Option<String>,
    links: BTreeSet<String>,
    forms: Vec<BrowserFormSummary>,
    form_keys: BTreeSet<(String, String, Vec<String>)>,
    cookies: BTreeMap<(String, Option<String>, Option<String>), BrowserCookieFlags>,
    xhr_endpoints: BTreeMap<(String, String), BrowserXhrEndpoint>,
    response_headers: BTreeMap<String, String>,
    scripts: BTreeSet<String>,
}

impl OriginAccumulator {
    fn new(origin_url: String, final_url: String, status_code: u16) -> Self {
        Self {
            origin_url,
            final_url,
            status_code,
            title: None,
            links: BTreeSet::new(),
            forms: Vec::new(),
            form_keys: BTreeSet::new(),
            cookies: BTreeMap::new(),
            xhr_endpoints: BTreeMap::new(),
            response_headers: BTreeMap::new(),
            scripts: BTreeSet::new(),
        }
    }

    fn insert_cookie(&mut self, cookie: BrowserCookieFlags) {
        if self.cookies.len() >= MAX_TRACKED_COOKIES {
            return;
        }
        let key = (
            cookie.name.clone(),
            cookie.domain.clone(),
            cookie.path.clone(),
        );
        self.cookies
            .entry(key)
            .and_modify(|existing| {
                existing.http_only |= cookie.http_only;
                existing.secure |= cookie.secure;
                if existing.same_site.is_none() {
                    existing.same_site = cookie.same_site.clone();
                }
            })
            .or_insert(cookie);
    }

    fn insert_form(&mut self, form: BrowserFormSummary) {
        if self.forms.len() >= MAX_FORMS_PER_SNAPSHOT {
            return;
        }
        let key = (
            form.action.clone(),
            form.method.clone(),
            form.input_names.clone(),
        );
        if self.form_keys.insert(key) {
            self.forms.push(form);
        }
    }

    fn into_snapshot(self) -> BrowserSurfaceSnapshot {
        BrowserSurfaceSnapshot {
            origin_url: self.origin_url,
            final_url: self.final_url,
            status_code: self.status_code,
            title: self.title,
            links: self
                .links
                .into_iter()
                .take(MAX_LINKS_PER_SNAPSHOT)
                .collect(),
            forms: self.forms,
            cookies: self.cookies.into_values().collect(),
            xhr_endpoints: self
                .xhr_endpoints
                .into_values()
                .take(MAX_XHR_PER_SNAPSHOT)
                .collect(),
            response_headers: self.response_headers,
            scripts: self
                .scripts
                .into_iter()
                .take(MAX_SCRIPTS_PER_SNAPSHOT)
                .collect(),
        }
    }
}

fn scan_html_into_accumulator(
    html: &str,
    entry_url: &str,
    scope: &dyn ScopeEvaluator,
    redactor: &SecretRedactor,
    acc: &mut OriginAccumulator,
) {
    let bounded_end = floor_char_boundary(html, MAX_HTML_SCAN_BYTES);
    let slice = &html[..bounded_end];
    let re = html_surface_regexes();

    if acc.title.is_none() {
        if let Some(title_re) = &re.title {
            if let Some(caps) = title_re.captures(slice) {
                if let Some(raw_title) = caps.get(1) {
                    let clean = sanitize_token(raw_title.as_str(), redactor, MAX_TITLE_CHARS);
                    if !clean.is_empty() {
                        acc.title = Some(clean);
                    }
                }
            }
        }
    }

    if let Some(href_re) = &re.anchor_href {
        for caps in href_re.captures_iter(slice) {
            if acc.links.len() >= MAX_LINKS_PER_SNAPSHOT {
                break;
            }
            if let Some(raw_href) = first_capture_group(&caps) {
                if let Some(abs) = resolve_relative_url(entry_url, raw_href) {
                    if let Some((scrubbed, _)) = validate_telemetry_url(&abs, scope) {
                        acc.links.insert(scrubbed);
                    }
                }
            }
        }
    }

    if let Some(script_re) = &re.script_src {
        for caps in script_re.captures_iter(slice) {
            if acc.scripts.len() >= MAX_SCRIPTS_PER_SNAPSHOT {
                break;
            }
            if let Some(raw_src) = first_capture_group(&caps) {
                if let Some(abs) = resolve_relative_url(entry_url, raw_src) {
                    if let Some((scrubbed, _)) = validate_telemetry_url(&abs, scope) {
                        acc.scripts.insert(scrubbed);
                    }
                }
            }
        }
    }

    if let Some(form_re) = &re.form_block {
        for m in form_re.find_iter(slice) {
            if acc.forms.len() >= MAX_FORMS_PER_SNAPSHOT {
                break;
            }
            let block = m.as_str();
            let open_attrs = re
                .form_open_tag
                .as_ref()
                .and_then(|r| r.captures(block))
                .and_then(|c| c.get(1))
                .map(|m| m.as_str())
                .unwrap_or("");

            let raw_action = re
                .attr_action
                .as_ref()
                .and_then(|r| r.captures(open_attrs))
                .and_then(|c| first_capture_group(&c))
                .map(str::trim)
                .unwrap_or("");
            let action = if raw_action.is_empty() {
                extract_url_path(entry_url).unwrap_or_else(|| "/".to_owned())
            } else if let Some(abs) = resolve_relative_url(entry_url, raw_action) {
                scrub_url_query_secrets(&abs, redactor)
            } else {
                sanitize_token(raw_action, redactor, 256)
            };

            let method = re
                .attr_method
                .as_ref()
                .and_then(|r| r.captures(open_attrs))
                .and_then(|c| first_capture_group(&c))
                .map(|m| m.trim().to_ascii_uppercase())
                .filter(|m| !m.is_empty())
                .unwrap_or_else(|| "GET".to_owned());

            let mut input_names_set = BTreeSet::new();
            let mut has_password_field = false;
            let mut has_csrf_field = false;

            if let Some(field_re) = &re.field_tag {
                for fcaps in field_re.captures_iter(block) {
                    let fattrs = fcaps.get(1).map(|m| m.as_str()).unwrap_or("");
                    let field_type = re
                        .attr_type
                        .as_ref()
                        .and_then(|r| r.captures(fattrs))
                        .and_then(|c| first_capture_group(&c))
                        .map(|t| t.trim().to_ascii_lowercase());
                    if field_type.as_deref() == Some("password") {
                        has_password_field = true;
                    }
                    if let Some(raw_name) = re
                        .attr_name
                        .as_ref()
                        .and_then(|r| r.captures(fattrs))
                        .and_then(|c| first_capture_group(&c))
                    {
                        let clean_name = sanitize_token(raw_name, redactor, 128);
                        if !clean_name.is_empty() {
                            if is_password_field_name(&clean_name) {
                                has_password_field = true;
                            }
                            if is_csrf_field_name(&clean_name) {
                                has_csrf_field = true;
                            }
                            if input_names_set.len() < MAX_INPUT_NAMES_PER_FORM {
                                input_names_set.insert(clean_name);
                            }
                        }
                    }
                }
            }

            acc.insert_form(BrowserFormSummary {
                action,
                method,
                input_names: input_names_set.into_iter().collect(),
                has_password_field,
                has_csrf_field,
            });
        }
    }
}

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Result of parsing an offline **HAR 1.2** archive via [`parse_har_1_2_surface_with_stats`],
/// pairing the retained scope-validated snapshots with the exact count of entries dropped
/// fail-closed due to out-of-scope, excluded, or hard-blocked/private IP checks.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HarParseResult {
    /// Scope-validated, secret-scrubbed, strictly value-free snapshots grouped by canonical origin.
    pub snapshots: Vec<BrowserSurfaceSnapshot>,
    /// Exact count of HAR entries rejected fail-closed by scope or private/hard-blocked IP checks.
    pub dropped_out_of_scope: usize,
}

/// Parses an offline **HAR 1.2** JSON archive into scope-gated, secret-scrubbed, strictly
/// value-free [`BrowserSurfaceSnapshot`] records grouped deterministically by canonical origin.
///
/// Convenience wrapper around [`parse_har_1_2_surface_with_stats`] returning only the retained
/// snapshots.
///
/// # Errors
/// Returns [`StageError::ExecutionFailed`] if `har_json` is empty, exceeds
/// [`MAX_HAR_INPUT_BYTES`], is invalid UTF-8/JSON, or lacks the HAR 1.2 `log.entries` array.
pub fn parse_har_1_2_surface(
    har_json: &[u8],
    scope: &dyn ScopeEvaluator,
) -> Result<Vec<BrowserSurfaceSnapshot>, StageError> {
    Ok(parse_har_1_2_surface_with_stats(har_json, scope)?.snapshots)
}

/// Parses an offline **HAR 1.2** JSON archive into a [`HarParseResult`] containing both the
/// retained scope-gated snapshots and the exact count of dropped out-of-scope / excluded /
/// private-IP / IMDS HAR entries.
///
/// Enforces hard caps ([`MAX_HAR_INPUT_BYTES`] = `16 MiB`, [`MAX_HAR_ENTRIES`] = `2,048`),
/// drops every out-of-scope / excluded / private-IP entry fail-closed via `scope`, strips all
/// cookie values, auth headers, form values, and query/fragment secrets, and extracts value-free
/// cookie flags, XHR API endpoints, scripts, response headers, and HTML form skeletons.
///
/// # Errors
/// Returns [`StageError::ExecutionFailed`] if `har_json` is empty, exceeds
/// [`MAX_HAR_INPUT_BYTES`], is invalid UTF-8/JSON, or lacks the HAR 1.2 `log.entries` array.
pub fn parse_har_1_2_surface_with_stats(
    har_json: &[u8],
    scope: &dyn ScopeEvaluator,
) -> Result<HarParseResult, StageError> {
    if har_json.is_empty() {
        return Err(StageError::ExecutionFailed(
            "HAR 1.2 input is empty".to_owned(),
        ));
    }
    if har_json.len() > MAX_HAR_INPUT_BYTES {
        return Err(StageError::ExecutionFailed(format!(
            "HAR 1.2 input ({} bytes) exceeds hard {} byte cap",
            har_json.len(),
            MAX_HAR_INPUT_BYTES
        )));
    }
    let root: Value = serde_json::from_slice(har_json)
        .map_err(|err| StageError::ExecutionFailed(format!("invalid HAR 1.2 JSON: {err}")))?;
    let Some(entries) = root
        .get("log")
        .and_then(|l| l.get("entries"))
        .and_then(Value::as_array)
    else {
        return Err(StageError::ExecutionFailed(
            "HAR 1.2 document missing required `log.entries` array".to_owned(),
        ));
    };

    let redactor = cached_telemetry_redactor();
    let allow_loopback = scope.allow_loopback_sim();
    let mut by_origin: BTreeMap<String, OriginAccumulator> = BTreeMap::new();
    let mut dropped_out_of_scope: usize = 0;

    for entry in entries.iter().take(MAX_HAR_ENTRIES) {
        if let Some(raw_ip) = entry.get("serverIPAddress").and_then(Value::as_str) {
            let trimmed_ip = raw_ip.trim().trim_start_matches('[').trim_end_matches(']');
            if !trimmed_ip.is_empty() {
                if let Ok(ip) = trimmed_ip.parse::<IpAddr>() {
                    if is_hard_blocked_ip(ip, allow_loopback).is_some()
                        || !scope.evaluate_ip(ip, ScopeAction::Passive).is_allowed()
                    {
                        dropped_out_of_scope = dropped_out_of_scope.saturating_add(1);
                        continue;
                    }
                }
            }
        }

        let Some(request) = entry.get("request") else {
            continue;
        };
        let Some(raw_url) = request.get("url").and_then(Value::as_str) else {
            continue;
        };
        let Some((scrubbed_url, _host)) = validate_telemetry_url(raw_url, scope) else {
            dropped_out_of_scope = dropped_out_of_scope.saturating_add(1);
            continue;
        };
        let Some(origin_url) = canonical_origin_from_url(&scrubbed_url) else {
            dropped_out_of_scope = dropped_out_of_scope.saturating_add(1);
            continue;
        };

        let method = request
            .get("method")
            .and_then(Value::as_str)
            .map(|m| m.trim().to_ascii_uppercase())
            .filter(|m| !m.is_empty())
            .unwrap_or_else(|| "GET".to_owned());

        let response = entry.get("response");
        let status_code = response
            .and_then(|r| r.get("status"))
            .and_then(|s| parse_bounded_u16(s, 100, 599))
            .unwrap_or(0);

        let content_mime = response
            .and_then(|r| r.get("content"))
            .and_then(|c| c.get("mimeType"))
            .and_then(Value::as_str)
            .and_then(normalize_mime_type);
        let resource_type = entry
            .get("_resourceType")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase());

        let is_html = content_mime
            .as_deref()
            .is_some_and(|m| m.contains("text/html") || m.contains("application/xhtml"));
        let is_script = resource_type.as_deref() == Some("script")
            || content_mime
                .as_deref()
                .is_some_and(|m| m.contains("javascript") || m.contains("ecmascript"))
            || is_script_url(&scrubbed_url);
        let is_xhr = matches!(resource_type.as_deref(), Some("xhr" | "fetch"))
            || content_mime.as_deref().is_some_and(|m| {
                m.contains("application/json")
                    || m.contains("+json")
                    || m.contains("graphql")
                    || m.contains("application/xml")
            })
            || method != "GET"
            || is_api_like_url(&scrubbed_url);

        let acc = by_origin.entry(origin_url.clone()).or_insert_with(|| {
            OriginAccumulator::new(origin_url, scrubbed_url.clone(), status_code)
        });

        // Update primary document status / final_url when encountering an HTML document response.
        if is_html || acc.status_code == 0 {
            if status_code > 0 {
                acc.status_code = status_code;
            }
            if is_html {
                acc.final_url = scrubbed_url.clone();
            }
        }

        if is_script {
            if acc.scripts.len() < MAX_SCRIPTS_PER_SNAPSHOT {
                acc.scripts.insert(scrubbed_url.clone());
            }
        } else if is_xhr {
            if acc.xhr_endpoints.len() < MAX_XHR_PER_SNAPSHOT {
                acc.xhr_endpoints
                    .entry((method.clone(), scrubbed_url.clone()))
                    .or_insert_with(|| BrowserXhrEndpoint {
                        method: method.clone(),
                        url: scrubbed_url.clone(),
                        status_code,
                        content_type: content_mime.clone(),
                    });
            }
        } else if acc.links.len() < MAX_LINKS_PER_SNAPSHOT && scrubbed_url != acc.origin_url {
            acc.links.insert(scrubbed_url.clone());
        }

        if let Some(resp) = response {
            // 1. Value-free structured `response.cookies[]` (NEVER read `value`).
            if let Some(cookies_arr) = resp.get("cookies").and_then(Value::as_array) {
                for c in cookies_arr {
                    let Some(raw_name) = c.get("name").and_then(Value::as_str) else {
                        continue;
                    };
                    let name = sanitize_token(raw_name, redactor, 128);
                    if name.is_empty() {
                        continue;
                    }
                    let domain = c
                        .get("domain")
                        .and_then(Value::as_str)
                        .map(|d| sanitize_token(d, redactor, 128))
                        .filter(|d| !d.is_empty());
                    let path = c
                        .get("path")
                        .and_then(Value::as_str)
                        .map(|p| sanitize_token(p, redactor, 256))
                        .filter(|p| !p.is_empty());
                    let http_only = c.get("httpOnly").and_then(Value::as_bool).unwrap_or(false);
                    let secure = c.get("secure").and_then(Value::as_bool).unwrap_or(false);
                    let same_site = c
                        .get("sameSite")
                        .and_then(Value::as_str)
                        .and_then(normalize_same_site);
                    acc.insert_cookie(BrowserCookieFlags {
                        name,
                        domain,
                        path,
                        http_only,
                        secure,
                        same_site,
                    });
                }
            }

            // 2. Scrubbed `response.headers[]` (`Set-Cookie` parsed value-free; secret headers dropped).
            if let Some(headers_arr) = resp.get("headers").and_then(Value::as_array) {
                for hdr in headers_arr {
                    let Some(raw_name) = hdr.get("name").and_then(Value::as_str) else {
                        continue;
                    };
                    let raw_val = hdr.get("value").and_then(Value::as_str).unwrap_or("");
                    let lower_name = raw_name.trim().to_ascii_lowercase();
                    if lower_name.is_empty() || lower_name.starts_with(':') {
                        continue;
                    }
                    if lower_name == "set-cookie" {
                        if let Some(flags) = parse_set_cookie_flags(raw_val, redactor) {
                            acc.insert_cookie(flags);
                        }
                        continue;
                    }
                    if is_sensitive_header_name(&lower_name) {
                        continue;
                    }
                    if acc.response_headers.len() >= MAX_HEADERS_PER_SNAPSHOT
                        && !acc.response_headers.contains_key(&lower_name)
                    {
                        continue;
                    }
                    let clean_val = if lower_name == "location" {
                        let resolved = resolve_relative_url(&scrubbed_url, raw_val)
                            .unwrap_or_else(|| raw_val.trim().to_owned());
                        let scrubbed_loc = scrub_url_query_secrets(&resolved, redactor);
                        if let Some((in_scope_loc, _)) =
                            validate_telemetry_url(&scrubbed_loc, scope)
                        {
                            if acc.links.len() < MAX_LINKS_PER_SNAPSHOT {
                                acc.links.insert(in_scope_loc.clone());
                            }
                            acc.final_url = in_scope_loc;
                        }
                        cap_chars(&scrubbed_loc, MAX_HEADER_VALUE_CHARS)
                    } else {
                        sanitize_token(raw_val, redactor, MAX_HEADER_VALUE_CHARS)
                    };
                    if !clean_val.is_empty() {
                        // Prefer document/HTML headers over subresource headers for primary posture.
                        if is_html || !acc.response_headers.contains_key(&lower_name) {
                            acc.response_headers.insert(lower_name, clean_val);
                        }
                    }
                }
            }

            // 3. `response.redirectURL` (HAR 1.2 optional redirect target).
            if let Some(raw_redir) = resp
                .get("redirectURL")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let resolved = resolve_relative_url(&scrubbed_url, raw_redir)
                    .unwrap_or_else(|| raw_redir.to_owned());
                let scrubbed_redir = scrub_url_query_secrets(&resolved, redactor);
                if let Some((in_scope_redir, _)) = validate_telemetry_url(&scrubbed_redir, scope) {
                    if acc.links.len() < MAX_LINKS_PER_SNAPSHOT {
                        acc.links.insert(in_scope_redir.clone());
                    }
                    acc.final_url = in_scope_redir;
                }
                acc.response_headers
                    .entry("location".to_owned())
                    .or_insert_with(|| cap_chars(&scrubbed_redir, MAX_HEADER_VALUE_CHARS));
            }

            // 4. HTML `<title>`, `<a href>`, `<script src>`, and strictly value-free `<form>` skeletons.
            if is_html {
                if let Some(content) = resp.get("content") {
                    let is_base64 = content
                        .get("encoding")
                        .and_then(Value::as_str)
                        .is_some_and(|e| e.eq_ignore_ascii_case("base64"));
                    if !is_base64 {
                        if let Some(html_text) = content.get("text").and_then(Value::as_str) {
                            scan_html_into_accumulator(
                                html_text,
                                &scrubbed_url,
                                scope,
                                redactor,
                                acc,
                            );
                        }
                    }
                }
            }
        }
    }

    Ok(HarParseResult {
        snapshots: by_origin
            .into_values()
            .map(OriginAccumulator::into_snapshot)
            .collect(),
        dropped_out_of_scope,
    })
}

/// Normalizes a slice of [`BrowserSurfaceSnapshot`] records into scope-gated
/// [`AssetObservables`], OAM-Lite [`GraphNode`]/[`GraphEdge`] (`SERVES`, `LINKS_TO`,
/// `CALLS_API`, `LOADS_SCRIPT`), secret-redacted [`ExcavatedArtifact`]s, and
/// [`DeltaEventKind::NewRouteAdded`] events.
#[must_use]
pub fn ingest_browser_surface_snapshots(
    snapshots: &[BrowserSurfaceSnapshot],
    scope: &dyn ScopeEvaluator,
    program_id: &str,
) -> BrowserSurfaceIngestBatch {
    let redactor = cached_telemetry_redactor();
    let excavator = PassiveExcavator::new();
    let now = now_unix_secs();

    let mut batch = BrowserSurfaceIngestBatch::default();
    let mut observables: BTreeMap<String, AssetObservables> = BTreeMap::new();
    let mut nodes: BTreeMap<String, GraphNode> = BTreeMap::new();
    let mut edges: BTreeSet<(String, String, String, u32)> = BTreeSet::new();
    let mut seen_delta_urls: BTreeSet<String> = BTreeSet::new();
    let mut seen_affiliates: BTreeSet<String> = BTreeSet::new();

    for snap in snapshots {
        let primary_candidate = if snap.final_url.trim().is_empty() {
            snap.origin_url.as_str()
        } else {
            snap.final_url.as_str()
        };
        let Some((norm_origin, origin_host)) = validate_telemetry_url(&snap.origin_url, scope)
            .or_else(|| validate_telemetry_url(primary_candidate, scope))
        else {
            batch.dropped_out_of_scope += 1;
            continue;
        };
        let (norm_final, _final_host) = validate_telemetry_url(primary_candidate, scope)
            .unwrap_or_else(|| (norm_origin.clone(), origin_host.clone()));

        let host_kind = if origin_host.parse::<IpAddr>().is_ok() {
            "ip"
        } else {
            "fqdn"
        };
        let host_node_id =
            upsert_graph_node(&mut nodes, program_id, host_kind, &origin_host, 0, 0, "{}");
        let origin_node_id = upsert_graph_node(
            &mut nodes,
            program_id,
            "url",
            &norm_final,
            0,
            1,
            &serde_json::json!({
                "status_code": snap.status_code,
                "forms_count": snap.forms.len(),
                "cookies_count": snap.cookies.len(),
                "xhr_count": snap.xhr_endpoints.len(),
            })
            .to_string(),
        );
        edges.insert((
            host_node_id.clone(),
            origin_node_id.clone(),
            "SERVES".to_owned(),
            100,
        ));

        let origin_obs =
            observables
                .entry(norm_final.clone())
                .or_insert_with(|| AssetObservables {
                    asset_id: norm_final.clone(),
                    ..AssetObservables::default()
                });
        classify_url_signals(&norm_final, origin_obs);
        if snap.forms.iter().any(|f| f.has_password_field) {
            origin_obs.has_auth_or_sso = true;
        }
        if !snap.xhr_endpoints.is_empty() {
            origin_obs.has_api_or_graphql = true;
        }

        // Record route delta once per unique scrubbed URL.
        record_route_delta(
            &mut batch.deltas,
            &mut seen_delta_urls,
            program_id,
            &norm_final,
            "page",
            now,
            redactor,
        );

        // 1. Links (`LINKS_TO`)
        for raw_link in &snap.links {
            if let Some((norm_link, _)) = validate_telemetry_url(raw_link, scope) {
                let obs =
                    observables
                        .entry(norm_link.clone())
                        .or_insert_with(|| AssetObservables {
                            asset_id: norm_link.clone(),
                            ..AssetObservables::default()
                        });
                classify_url_signals(&norm_link, obs);
                let link_node_id =
                    upsert_graph_node(&mut nodes, program_id, "url", &norm_link, 0, 2, "{}");
                if link_node_id != origin_node_id {
                    edges.insert((
                        origin_node_id.clone(),
                        link_node_id,
                        "LINKS_TO".to_owned(),
                        80,
                    ));
                }
                record_route_delta(
                    &mut batch.deltas,
                    &mut seen_delta_urls,
                    program_id,
                    &norm_link,
                    "link",
                    now,
                    redactor,
                );
            } else {
                maybe_record_affiliate_or_drop(
                    raw_link,
                    &norm_final,
                    scope,
                    &mut seen_affiliates,
                    &mut batch,
                );
            }
        }

        // 2. XHR / Fetch API endpoints (`CALLS_API`)
        for xhr in &snap.xhr_endpoints {
            if let Some((norm_xhr, _)) = validate_telemetry_url(&xhr.url, scope) {
                let obs = observables
                    .entry(norm_xhr.clone())
                    .or_insert_with(|| AssetObservables {
                        asset_id: norm_xhr.clone(),
                        ..AssetObservables::default()
                    });
                classify_url_signals(&norm_xhr, obs);
                obs.has_api_or_graphql = true;
                let xhr_node_id = upsert_graph_node(
                    &mut nodes,
                    program_id,
                    "url",
                    &norm_xhr,
                    0,
                    2,
                    &serde_json::json!({
                        "method": xhr.method,
                        "status_code": xhr.status_code,
                        "content_type": xhr.content_type,
                    })
                    .to_string(),
                );
                if xhr_node_id != origin_node_id {
                    edges.insert((
                        origin_node_id.clone(),
                        xhr_node_id,
                        "CALLS_API".to_owned(),
                        110,
                    ));
                }
                record_route_delta(
                    &mut batch.deltas,
                    &mut seen_delta_urls,
                    program_id,
                    &norm_xhr,
                    "xhr",
                    now,
                    redactor,
                );
            } else {
                maybe_record_affiliate_or_drop(
                    &xhr.url,
                    &norm_final,
                    scope,
                    &mut seen_affiliates,
                    &mut batch,
                );
            }
        }

        // 3. Scripts (`LOADS_SCRIPT`)
        for raw_script in &snap.scripts {
            if let Some((norm_script, _)) = validate_telemetry_url(raw_script, scope) {
                let obs =
                    observables
                        .entry(norm_script.clone())
                        .or_insert_with(|| AssetObservables {
                            asset_id: norm_script.clone(),
                            ..AssetObservables::default()
                        });
                classify_url_signals(&norm_script, obs);
                let script_node_id =
                    upsert_graph_node(&mut nodes, program_id, "url", &norm_script, 0, 2, "{}");
                if script_node_id != origin_node_id {
                    edges.insert((
                        origin_node_id.clone(),
                        script_node_id,
                        "LOADS_SCRIPT".to_owned(),
                        90,
                    ));
                }
                record_route_delta(
                    &mut batch.deltas,
                    &mut seen_delta_urls,
                    program_id,
                    &norm_script,
                    "script",
                    now,
                    redactor,
                );
            } else {
                maybe_record_affiliate_or_drop(
                    raw_script,
                    &norm_final,
                    scope,
                    &mut seen_affiliates,
                    &mut batch,
                );
            }
        }

        // 4. Excavate cloud storage references / masked secret hygiene artifacts from safe metadata.
        let mut excavate_buf = String::new();
        if let Some(title) = &snap.title {
            excavate_buf.push_str(title);
            excavate_buf.push('\n');
        }
        for (k, v) in &snap.response_headers {
            excavate_buf.push_str(k);
            excavate_buf.push_str(": ");
            excavate_buf.push_str(v);
            excavate_buf.push('\n');
        }
        for url_str in snap
            .links
            .iter()
            .chain(snap.scripts.iter())
            .chain(snap.xhr_endpoints.iter().map(|x| &x.url))
        {
            excavate_buf.push_str(url_str);
            excavate_buf.push('\n');
        }
        if !excavate_buf.is_empty() {
            for artifact in excavator.excavate(&norm_final, &excavate_buf) {
                // Avoid duplicate affiliate host emissions for hosts already in-scope or excluded.
                match &artifact {
                    ExcavatedArtifact::AffiliateHost { host, .. } => {
                        if let Some(norm_host) = normalize_valid_fqdn(host) {
                            if !is_hard_blocked_hostname(&norm_host, scope.allow_loopback_sim())
                                && matches!(
                                    scope.evaluate(
                                        &ScopeCandidate::Host {
                                            host: norm_host.clone(),
                                        },
                                        ScopeAction::Passive,
                                    ),
                                    ScopeDecision::Deny {
                                        reason: ScopeDenyReason::NotInScope,
                                    }
                                )
                                && seen_affiliates.insert(norm_host)
                            {
                                batch.excavated.push(artifact);
                            }
                        }
                    }
                    _ => batch.excavated.push(artifact),
                }
            }
        }
    }

    batch.observables = observables.into_values().collect();
    batch.graph_nodes = nodes.into_values().collect();
    batch.graph_edges = edges
        .into_iter()
        .map(|(src, dst, rel, weight)| GraphEdge {
            src_node_id: src,
            dst_node_id: dst,
            relation: rel,
            weight_millis: weight,
        })
        .collect();
    batch
}

fn record_route_delta(
    deltas: &mut Vec<DeltaEvent>,
    seen_delta_urls: &mut BTreeSet<String>,
    program_id: &str,
    route_url: &str,
    source_kind: &str,
    now: i64,
    redactor: &SecretRedactor,
) {
    let safe_route = scrub_url_query_secrets(route_url, redactor);
    if seen_delta_urls.insert(safe_route.clone()) {
        deltas.push(DeltaEvent {
            event_id: blake3_hex(
                format!("{program_id}|new_route_added|browser_surface|{safe_route}").as_bytes(),
            ),
            program_id: program_id.to_owned(),
            kind: DeltaEventKind::NewRouteAdded,
            canonical_key: safe_route,
            detail_json: serde_json::json!({
                "source": "browser_surface",
                "kind": source_kind,
            })
            .to_string(),
            detected_at_unix: now,
        });
    }
}

fn maybe_record_affiliate_or_drop(
    raw_url: &str,
    source_url: &str,
    scope: &dyn ScopeEvaluator,
    seen_affiliates: &mut BTreeSet<String>,
    batch: &mut BrowserSurfaceIngestBatch,
) {
    batch.dropped_out_of_scope += 1;
    let Ok(parsed) = Url::parse(raw_url.trim()) else {
        return;
    };
    let Some(Host::Domain(domain)) = parsed.host() else {
        return;
    };
    let Some(norm_host) = normalize_valid_fqdn(domain) else {
        return;
    };
    if is_hard_blocked_hostname(&norm_host, scope.allow_loopback_sim()) {
        return;
    }
    if matches!(
        scope.evaluate(
            &ScopeCandidate::Host {
                host: norm_host.clone(),
            },
            ScopeAction::Passive,
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::NotInScope,
        }
    ) && seen_affiliates.insert(norm_host.clone())
    {
        batch.excavated.push(ExcavatedArtifact::AffiliateHost {
            host: norm_host,
            source_url: source_url.to_owned(),
        });
    }
}

/// Deserializes and fail-closed sanitizes a JSON payload emitted by `blood-browser` (either a
/// HAR 1.2 document or a `BrowserSurfaceSnapshot`-compatible JSON object), stripping all cookie
/// values, form input values, credential headers, and out-of-scope URLs.
fn parse_and_sanitize_browser_output(
    stdout_lines: &[String],
    fallback_target_url: &str,
    scope: &dyn ScopeEvaluator,
) -> Result<Vec<BrowserSurfaceSnapshot>, StageError> {
    let joined = stdout_lines.join("\n");
    let trimmed = joined.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    // 1. HAR 1.2 JSON emitted directly on stdout.
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        if val
            .get("log")
            .and_then(|l| l.get("entries"))
            .and_then(Value::as_array)
            .is_some()
        {
            return parse_har_1_2_surface(trimmed.as_bytes(), scope);
        }
        if let Some(snap) = sanitize_raw_browser_value(&val, fallback_target_url, scope) {
            return Ok(vec![snap]);
        }
        return Ok(Vec::new());
    }

    // 2. Fallback: newline-delimited JSON objects on stdout.
    let mut out = Vec::new();
    for line in stdout_lines {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(t) {
            if let Some(snap) = sanitize_raw_browser_value(&val, fallback_target_url, scope) {
                out.push(snap);
            }
        }
    }
    Ok(out)
}

fn sanitize_raw_browser_value(
    val: &Value,
    fallback_target_url: &str,
    scope: &dyn ScopeEvaluator,
) -> Option<BrowserSurfaceSnapshot> {
    let redactor = cached_telemetry_redactor();
    let raw_origin = val
        .get("origin_url")
        .or_else(|| val.get("url"))
        .and_then(Value::as_str)
        .unwrap_or(fallback_target_url);
    let (scrubbed_origin_or_url, _) = validate_telemetry_url(raw_origin, scope)?;
    let origin_url = canonical_origin_from_url(&scrubbed_origin_or_url)?;

    let raw_final = val
        .get("final_url")
        .or_else(|| val.get("url"))
        .and_then(Value::as_str)
        .unwrap_or(&scrubbed_origin_or_url);
    let final_url = validate_telemetry_url(raw_final, scope)
        .map(|(u, _)| u)
        .unwrap_or_else(|| scrubbed_origin_or_url.clone());

    let status_code = val
        .get("status_code")
        .or_else(|| val.get("status"))
        .and_then(|s| parse_bounded_u16(s, 100, 599))
        .unwrap_or(200);

    let mut acc = OriginAccumulator::new(origin_url, final_url.clone(), status_code);
    acc.title = val
        .get("title")
        .and_then(Value::as_str)
        .map(|t| sanitize_token(t, redactor, MAX_TITLE_CHARS))
        .filter(|t| !t.is_empty());

    // Links
    if let Some(links) = val.get("links").and_then(Value::as_array) {
        for raw in links.iter().filter_map(Value::as_str) {
            if acc.links.len() >= MAX_LINKS_PER_SNAPSHOT {
                break;
            }
            let resolved =
                resolve_relative_url(&final_url, raw).unwrap_or_else(|| raw.trim().to_owned());
            if let Some((scrubbed, _)) = validate_telemetry_url(&resolved, scope) {
                acc.links.insert(scrubbed);
            }
        }
    }

    // Scripts
    if let Some(scripts) = val.get("scripts").and_then(Value::as_array) {
        for raw in scripts.iter().filter_map(Value::as_str) {
            if acc.scripts.len() >= MAX_SCRIPTS_PER_SNAPSHOT {
                break;
            }
            let resolved =
                resolve_relative_url(&final_url, raw).unwrap_or_else(|| raw.trim().to_owned());
            if let Some((scrubbed, _)) = validate_telemetry_url(&resolved, scope) {
                acc.scripts.insert(scrubbed);
            }
        }
    }

    // Strictly value-free forms (`forms[]`, supporting both `input_names` and `inputs[{name,type}]`)
    if let Some(forms) = val.get("forms").and_then(Value::as_array) {
        for f in forms {
            let raw_action = f.get("action").and_then(Value::as_str).unwrap_or("");
            let action = if raw_action.trim().is_empty() {
                extract_url_path(&final_url).unwrap_or_else(|| "/".to_owned())
            } else if let Some(abs) = resolve_relative_url(&final_url, raw_action) {
                scrub_url_query_secrets(&abs, redactor)
            } else {
                sanitize_token(raw_action, redactor, 256)
            };
            let method = f
                .get("method")
                .and_then(Value::as_str)
                .map(|m| m.trim().to_ascii_uppercase())
                .filter(|m| !m.is_empty())
                .unwrap_or_else(|| "GET".to_owned());
            let mut input_names = BTreeSet::new();
            let mut has_password_field = f
                .get("has_password_field")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let mut has_csrf_field = f
                .get("has_csrf_field")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            if let Some(names) = f.get("input_names").and_then(Value::as_array) {
                for n in names.iter().filter_map(Value::as_str) {
                    let clean = sanitize_token(n, redactor, 128);
                    if !clean.is_empty() {
                        has_password_field |= is_password_field_name(&clean);
                        has_csrf_field |= is_csrf_field_name(&clean);
                        if input_names.len() < MAX_INPUT_NAMES_PER_FORM {
                            input_names.insert(clean);
                        }
                    }
                }
            }
            if let Some(inputs) = f.get("inputs").and_then(Value::as_array) {
                for inp in inputs {
                    // Explicitly ignore any `value` field!
                    if inp
                        .get("type")
                        .and_then(Value::as_str)
                        .is_some_and(|t| t.eq_ignore_ascii_case("password"))
                    {
                        has_password_field = true;
                    }
                    if let Some(raw_name) = inp.get("name").and_then(Value::as_str) {
                        let clean = sanitize_token(raw_name, redactor, 128);
                        if !clean.is_empty() {
                            has_password_field |= is_password_field_name(&clean);
                            has_csrf_field |= is_csrf_field_name(&clean);
                            if input_names.len() < MAX_INPUT_NAMES_PER_FORM {
                                input_names.insert(clean);
                            }
                        }
                    }
                }
            }

            acc.insert_form(BrowserFormSummary {
                action,
                method,
                input_names: input_names.into_iter().collect(),
                has_password_field,
                has_csrf_field,
            });
        }
    }

    // Strictly value-free cookies (`cookies[]`, NEVER reading `value`)
    if let Some(cookies) = val.get("cookies").and_then(Value::as_array) {
        for c in cookies {
            let Some(raw_name) = c.get("name").and_then(Value::as_str) else {
                continue;
            };
            let name = sanitize_token(raw_name, redactor, 128);
            if name.is_empty() {
                continue;
            }
            let domain = c
                .get("domain")
                .and_then(Value::as_str)
                .map(|d| sanitize_token(d, redactor, 128))
                .filter(|d| !d.is_empty());
            let path = c
                .get("path")
                .and_then(Value::as_str)
                .map(|p| sanitize_token(p, redactor, 256))
                .filter(|p| !p.is_empty());
            let http_only = c
                .get("http_only")
                .or_else(|| c.get("httpOnly"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let secure = c.get("secure").and_then(Value::as_bool).unwrap_or(false);
            let same_site = c
                .get("same_site")
                .or_else(|| c.get("sameSite"))
                .and_then(Value::as_str)
                .and_then(normalize_same_site);
            acc.insert_cookie(BrowserCookieFlags {
                name,
                domain,
                path,
                http_only,
                secure,
                same_site,
            });
        }
    }

    // XHR / Fetch API endpoints (`xhr_endpoints` or `xhr`)
    if let Some(xhrs) = val
        .get("xhr_endpoints")
        .or_else(|| val.get("xhr"))
        .and_then(Value::as_array)
    {
        for x in xhrs {
            if acc.xhr_endpoints.len() >= MAX_XHR_PER_SNAPSHOT {
                break;
            }
            let Some(raw_url) = x.get("url").and_then(Value::as_str) else {
                continue;
            };
            let resolved = resolve_relative_url(&final_url, raw_url)
                .unwrap_or_else(|| raw_url.trim().to_owned());
            let Some((scrubbed_url, _)) = validate_telemetry_url(&resolved, scope) else {
                continue;
            };
            let method = x
                .get("method")
                .and_then(Value::as_str)
                .map(|m| m.trim().to_ascii_uppercase())
                .filter(|m| !m.is_empty())
                .unwrap_or_else(|| "GET".to_owned());
            let xhr_status = x
                .get("status_code")
                .or_else(|| x.get("status"))
                .and_then(|s| parse_bounded_u16(s, 100, 599))
                .unwrap_or(0);
            let content_type = x
                .get("content_type")
                .or_else(|| x.get("contentType"))
                .and_then(Value::as_str)
                .and_then(normalize_mime_type);
            acc.xhr_endpoints
                .entry((method.clone(), scrubbed_url.clone()))
                .or_insert(BrowserXhrEndpoint {
                    method,
                    url: scrubbed_url,
                    status_code: xhr_status,
                    content_type,
                });
        }
    }

    // Response headers (`response_headers` or `headers` map — secret headers stripped; Set-Cookie parsed value-free)
    if let Some(hdrs) = val
        .get("response_headers")
        .or_else(|| val.get("headers"))
        .and_then(Value::as_object)
    {
        for (raw_k, raw_v) in hdrs {
            let Some(val_str) = raw_v.as_str() else {
                continue;
            };
            let lower = raw_k.trim().to_ascii_lowercase();
            if lower.is_empty() || lower.starts_with(':') {
                continue;
            }
            if lower == "set-cookie" {
                if let Some(flags) = parse_set_cookie_flags(val_str, redactor) {
                    acc.insert_cookie(flags);
                }
                continue;
            }
            if is_sensitive_header_name(&lower) {
                continue;
            }
            if acc.response_headers.len() >= MAX_HEADERS_PER_SNAPSHOT {
                break;
            }
            let clean_val = if lower == "location" {
                cap_chars(
                    &scrub_url_query_secrets(val_str, redactor),
                    MAX_HEADER_VALUE_CHARS,
                )
            } else {
                sanitize_token(val_str, redactor, MAX_HEADER_VALUE_CHARS)
            };
            if !clean_val.is_empty() {
                acc.response_headers.insert(lower, clean_val);
            }
        }
    }

    // Optional rendered HTML document fallback extraction
    if let Some(html) = val.get("html").and_then(Value::as_str) {
        scan_html_into_accumulator(html, &final_url, scope, redactor, &mut acc);
    }

    Some(acc.into_snapshot())
}

fn looks_like_har_payload(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.starts_with('{') && trimmed.contains("\"log\"") && trimmed.contains("\"entries\"")
}

/// Optional read-only SPA rendering & offline HAR 1.2 surface ingestion stage (`blood-browser`).
///
/// Supports two execution modes:
/// 1. **Offline HAR 1.2 ingestion**: Any [`StageInput`] carrying a HAR 1.2 JSON document in
///    `metadata_json` is parsed purely offline via [`parse_har_1_2_surface`] (zero network, works
///    even when `blood-browser` is absent or `authorized_active == false`).
/// 2. **Live read-only `blood-browser` SPA hydration**: Strictly gated behind
///    `ActiveScanPolicy.authorized_active == true`, [`lodestone_core::ProgramPolicy`] automation checks, and a
///    loopback [`crate::proxy::ScopeEgressProxy`] (`--proxy`). Enforces `--block-private-networks`,
///    per-target `--allow-origin`, `--process-per-page`, and `--block-request` rules blocking
///    `POST`/`PUT`/`PATCH`/`DELETE`/`websocket`.
pub struct BrowserRenderStage {
    executor: Arc<dyn CommandExecutor>,
    registry: BinaryRegistry,
    scan_policy: ActiveScanPolicy,
    proxy_url_override: Option<Zeroizing<String>>,
    timeout_secs: u64,
}

impl std::fmt::Debug for BrowserRenderStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BrowserRenderStage")
            .field("authorized_active", &self.scan_policy.authorized_active)
            .field("has_proxy_override", &self.proxy_url_override.is_some())
            .field("timeout_secs", &self.timeout_secs)
            .finish()
    }
}

impl BrowserRenderStage {
    /// Creates a new [`BrowserRenderStage`] governed by `scan_policy`.
    #[must_use]
    pub fn new(
        executor: Arc<dyn CommandExecutor>,
        registry: BinaryRegistry,
        scan_policy: ActiveScanPolicy,
    ) -> Self {
        Self {
            executor,
            registry,
            scan_policy,
            proxy_url_override: None,
            timeout_secs: 60,
        }
    }

    /// Sets an explicit loopback `ScopeEgressProxy` URL override.
    #[must_use]
    pub fn with_proxy_url(mut self, proxy_url: impl Into<String>) -> Self {
        self.proxy_url_override = Some(Zeroizing::new(proxy_url.into()));
        self
    }

    /// Overrides the per-page wall-clock timeout in seconds.
    #[must_use]
    pub const fn with_timeout_secs(mut self, secs: u64) -> Self {
        self.timeout_secs = secs;
        self
    }

    /// Borrows the active authorization policy governing live `blood-browser` execution.
    #[must_use]
    pub const fn scan_policy(&self) -> &ActiveScanPolicy {
        &self.scan_policy
    }

    /// Executes offline HAR 1.2 ingestion and/or live read-only `blood-browser` SPA hydration,
    /// returning the aggregated [`BrowserSurfaceIngestBatch`], sanitized
    /// [`BrowserSurfaceSnapshot`]s, and [`StageStats`].
    ///
    /// # Errors
    /// Fails closed when live URL rendering is requested while `authorized_active == false`,
    /// automation policy is passive/manual-only, proxy URL is missing/non-loopback, `blood-browser`
    /// binary is unavailable, HAR 1.2 input exceeds caps/is malformed, or subprocess execution fails.
    pub async fn render_batch(
        &self,
        ctx: &StageContext,
        inputs: &[StageInput],
    ) -> Result<
        (
            BrowserSurfaceIngestBatch,
            Vec<BrowserSurfaceSnapshot>,
            StageStats,
        ),
        StageError,
    > {
        let started = Instant::now();
        let mut stats = StageStats::default();
        let mut combined_batch = BrowserSurfaceIngestBatch::default();
        let mut all_snapshots = Vec::new();

        if inputs.is_empty() {
            stats.elapsed_ms = started.elapsed().as_millis() as u64;
            return Ok((combined_batch, all_snapshots, stats));
        }

        let mut har_inputs: Vec<(&str, &str)> = Vec::new();
        let mut live_inputs: Vec<&StageInput> = Vec::new();
        for item in inputs {
            if let Some(meta) = item.metadata_json.as_deref() {
                if looks_like_har_payload(meta) {
                    har_inputs.push((item.program_id.as_str(), meta));
                    continue;
                }
            }
            live_inputs.push(item);
        }

        // 1. Offline HAR 1.2 ingestion (zero network, works even without `blood-browser`).
        for (program_id, raw_har) in har_inputs {
            if ctx.cancel.is_cancelled() {
                break;
            }
            stats.inputs_processed += 1;
            let parsed = parse_har_1_2_surface_with_stats(raw_har.as_bytes(), ctx.scope.as_ref())?;
            let mut batch =
                ingest_browser_surface_snapshots(&parsed.snapshots, ctx.scope.as_ref(), program_id);
            batch.dropped_out_of_scope = batch
                .dropped_out_of_scope
                .saturating_add(parsed.dropped_out_of_scope as u64);
            stats.inputs_skipped += batch.dropped_out_of_scope;
            combined_batch.extend(batch);
            all_snapshots.extend(parsed.snapshots);
        }

        // 2. Live read-only `blood-browser` SPA hydration (strictly gated & proxy-pinned).
        if !live_inputs.is_empty() && !ctx.cancel.is_cancelled() {
            if !self.scan_policy.authorized_active {
                return Err(StageError::ScopeDenied(ScopeDenyReason::PolicyDisallowed {
                    detail: "BrowserRenderStage refused: ActiveScanPolicy.authorized_active is false (offline HAR 1.2 ingestion remains available via metadata_json)".into(),
                }));
            }
            enforce_active_automation_policy(ctx.policy.as_ref(), "BrowserRenderStage")?;
            let proxy_url = validate_loopback_proxy_url(
                self.scan_policy
                    .proxy_url
                    .as_deref()
                    .or(self.proxy_url_override.as_deref().map(String::as_str))
                    .or(ctx.proxy_url.as_deref()),
            )?;

            let mut by_program: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
            for item in live_inputs {
                if let Some(valid_url) =
                    validate_active_url_target(&item.canonical_target, ctx.scope.as_ref())
                {
                    by_program
                        .entry(item.program_id.as_str())
                        .or_default()
                        .insert(valid_url);
                } else {
                    stats.inputs_skipped += 1;
                }
            }

            if !by_program.is_empty() {
                let Some(browser_bin) = self.registry.resolve_optional("blood-browser") else {
                    return Err(StageError::BinaryUnavailable("blood-browser".into()));
                };
                let redactor = SecretRedactor::new();

                for (program_id, url_set) in by_program {
                    for target_url in url_set {
                        if ctx.cancel.is_cancelled() {
                            break;
                        }
                        let Some(canonical_origin) = canonical_origin_from_url(&target_url) else {
                            stats.inputs_skipped += 1;
                            continue;
                        };
                        stats.inputs_processed += 1;

                        let mut args = vec![
                            "render".to_owned(),
                            "--json".to_owned(),
                            "--proxy".to_owned(),
                            proxy_url.as_str().to_owned(),
                            "--block-private-networks".to_owned(),
                            "--allow-origin".to_owned(),
                            canonical_origin,
                        ];
                        for rule in READ_ONLY_BLOCK_REQUEST_RULES {
                            args.push("--block-request".to_owned());
                            args.push((*rule).to_owned());
                        }
                        args.push("--process-per-page".to_owned());
                        args.push("--".to_owned());
                        args.push(target_url.clone());

                        // `CommandSpec::Debug` scrubs credentials in `args` via `SecretRedactor`
                        // and masks `env` values, while `CommandSpec::Drop` zeroizes both!
                        let spec = build_budgeted_command_spec(
                            browser_bin.path.clone(),
                            args,
                            build_proxy_env(proxy_url.as_str()),
                            self.timeout_secs.max(1),
                            ctx.pod_budget,
                        );
                        let res = self
                            .executor
                            .run(Trusted::new(spec), ctx.cancel.clone())
                            .await?;
                        if res.exit_code != Some(0) {
                            let clean_err = redactor.scrub(&res.stderr_tail);
                            return Err(StageError::ExecutionFailed(format!(
                                "blood-browser exited with status {:?}: {clean_err}",
                                res.exit_code
                            )));
                        }
                        stats.parse_drop_count += res.dropped_lines;
                        let snapshots = parse_and_sanitize_browser_output(
                            &res.stdout_lines,
                            &target_url,
                            ctx.scope.as_ref(),
                        )?;
                        let batch = ingest_browser_surface_snapshots(
                            &snapshots,
                            ctx.scope.as_ref(),
                            program_id,
                        );
                        stats.inputs_skipped += batch.dropped_out_of_scope;
                        combined_batch.extend(batch);
                        all_snapshots.extend(snapshots);
                    }
                }
            }
        }

        stats.elapsed_ms = started.elapsed().as_millis() as u64;
        Ok((combined_batch, all_snapshots, stats))
    }
}

#[async_trait]
impl StageAdapter for BrowserRenderStage {
    fn id(&self) -> &'static str {
        "browser_render"
    }

    fn stage(&self) -> Stage {
        Stage::CrawlAndArtifactDiff
    }

    fn binary_name(&self) -> Option<&'static str> {
        Some("blood-browser")
    }

    async fn health_check(&self) -> AdapterStatus {
        if !self.scan_policy.authorized_active {
            return AdapterStatus::DegradedNative {
                reason: "ActiveScanPolicy.authorized_active is false; live blood-browser rendering disabled (offline HAR 1.2 ingestion remains available)".into(),
            };
        }
        match self.registry.resolve_optional("blood-browser") {
            Some(info) => AdapterStatus::Ready {
                location: info.path.display().to_string(),
                version: info.version,
            },
            None => AdapterStatus::DegradedNative {
                reason: "optional blood-browser binary not installed; offline HAR 1.2 ingestion remains available".into(),
            },
        }
    }

    async fn execute(
        &self,
        ctx: &StageContext,
        inputs: &[StageInput],
        tx: mpsc::Sender<StageOutput>,
    ) -> Result<StageStats, StageError> {
        let (batch, _snapshots, mut stats) = self.render_batch(ctx, inputs).await?;
        for artifact in batch.excavated {
            let sent = tokio::select! {
                () = ctx.cancel.cancelled() => false,
                res = tx.send(StageOutput::Excavated(artifact)) => res.is_ok(),
            };
            if !sent {
                break;
            }
            stats.outputs_emitted += 1;
        }
        for delta in batch.deltas {
            let sent = tokio::select! {
                () = ctx.cancel.cancelled() => false,
                res = tx.send(StageOutput::Delta(delta)) => res.is_ok(),
            };
            if !sent {
                break;
            }
            stats.outputs_emitted += 1;
        }
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use lodestone_core::{AutomationPolicy, CommandResult, CommandSpec, PodProfile, ProgramPolicy};
    use tokio_util::sync::CancellationToken;

    use crate::footprint::{AuthSurfaceKind, DetectedAuthMechanism, TargetFootprintClassifier};
    use crate::posture_drift::{PostureDriftConfig, PostureDriftEngine};
    use crate::subprocess::{
        TokioCommandExecutor, KNOWN_PASSIVE_BINARIES, OPTIONAL_BROWSER_BINARIES,
    };

    struct TestAcmeScope {
        excluded_hosts: Vec<String>,
    }

    impl ScopeEvaluator for TestAcmeScope {
        fn evaluate(&self, candidate: &ScopeCandidate, _action: ScopeAction) -> ScopeDecision {
            let host = match candidate {
                ScopeCandidate::Host { host } => host.as_str(),
                ScopeCandidate::Url { url } => match Url::parse(url) {
                    Ok(u) => match u.host_str() {
                        Some(h) => {
                            if self.excluded_hosts.iter().any(|e| e == h) {
                                return ScopeDecision::Deny {
                                    reason: ScopeDenyReason::ExplicitlyExcluded {
                                        rule_id: "exc".into(),
                                    },
                                };
                            }
                            if h == "acme.example" || h.ends_with(".acme.example") {
                                return ScopeDecision::Allow {
                                    program_id: "h1:acme".into(),
                                    rule_id: "inc".into(),
                                    eligible_for_bounty: true,
                                };
                            }
                            return ScopeDecision::Deny {
                                reason: ScopeDenyReason::NotInScope,
                            };
                        }
                        None => {
                            return ScopeDecision::Deny {
                                reason: ScopeDenyReason::MalformedCandidate {
                                    detail: "no host".into(),
                                },
                            };
                        }
                    },
                    Err(_) => {
                        return ScopeDecision::Deny {
                            reason: ScopeDenyReason::MalformedCandidate {
                                detail: "bad url".into(),
                            },
                        };
                    }
                },
                ScopeCandidate::Ip { .. } | ScopeCandidate::SourceRepo { .. } => {
                    return ScopeDecision::Deny {
                        reason: ScopeDenyReason::NotInScope,
                    };
                }
            };
            if self.excluded_hosts.iter().any(|e| e == host) {
                return ScopeDecision::Deny {
                    reason: ScopeDenyReason::ExplicitlyExcluded {
                        rule_id: "exc".into(),
                    },
                };
            }
            if host == "acme.example" || host.ends_with(".acme.example") {
                ScopeDecision::Allow {
                    program_id: "h1:acme".into(),
                    rule_id: "inc".into(),
                    eligible_for_bounty: true,
                }
            } else {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                }
            }
        }

        fn evaluate_ip(&self, ip: IpAddr, _action: ScopeAction) -> ScopeDecision {
            if is_hard_blocked_ip(ip, false).is_some() {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::HardBlockedInfra {
                        category: "private".into(),
                        value: ip.to_string(),
                    },
                }
            } else {
                ScopeDecision::Allow {
                    program_id: "h1:acme".into(),
                    rule_id: "pub-ip".into(),
                    eligible_for_bounty: true,
                }
            }
        }

        fn evaluate_cname_chain(&self, _: &[String], _: ScopeAction) -> ScopeDecision {
            ScopeDecision::Allow {
                program_id: "h1:acme".into(),
                rule_id: "cname".into(),
                eligible_for_bounty: true,
            }
        }
    }

    fn make_ctx(
        scratch: &std::path::Path,
        scope: Arc<dyn ScopeEvaluator>,
        proxy_url: Option<String>,
        automation_mode: AutomationPolicy,
    ) -> StageContext {
        StageContext {
            policy: Trusted::new(ProgramPolicy {
                automation_mode,
                max_rps: 5.0,
                max_concurrency: 2,
                ..ProgramPolicy::default()
            }),
            scope,
            pod_budget: PodProfile::Small2Gb.budget(),
            cancel: CancellationToken::new(),
            proxy_url,
            scratch_dir: scratch.to_path_buf(),
        }
    }

    fn authorized_policy() -> ActiveScanPolicy {
        let mut p = ActiveScanPolicy::default();
        p.authorized_active = true;
        p
    }

    #[cfg(unix)]
    fn write_exec_stub(dir: &std::path::Path, name: &str, body: &str) {
        use std::os::unix::fs::PermissionsExt;
        let p = dir.join(name);
        std::fs::write(&p, body).expect("write stub");
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    }

    #[test]
    fn binary_registry_optional_blood_browser_preserves_core_inventory_count() {
        let dir = tempfile::tempdir().expect("dir");
        #[cfg(unix)]
        write_exec_stub(
            dir.path(),
            "blood-browser",
            "#!/bin/sh\necho blood-browser 0.1.0\n",
        );
        #[cfg(not(unix))]
        std::fs::write(dir.path().join("blood-browser"), "stub").expect("write");

        let reg = BinaryRegistry::discover_in_dirs(
            vec![dir.path().to_path_buf()],
            KNOWN_PASSIVE_BINARIES,
        );
        assert_eq!(OPTIONAL_BROWSER_BINARIES, &["blood-browser"]);
        assert!(
            reg.all().is_empty(),
            "blood-browser must NOT inflate core recon discovered map"
        );
        let found = reg
            .resolve_optional("blood-browser")
            .expect("resolve optional blood-browser");
        assert_eq!(found.name, "blood-browser");
        assert!(matches!(
            reg.optional_adapter_status("blood-browser"),
            AdapterStatus::Ready { .. }
        ));
        assert!(matches!(
            reg.optional_adapter_status("nonexistent-browser"),
            AdapterStatus::DegradedNative { .. }
        ));
    }

    #[test]
    fn parse_har_1_2_strips_secrets_drops_oos_feeds_footprint_and_posture_drift() {
        let scope = TestAcmeScope {
            excluded_hosts: vec!["excluded.acme.example".into()],
        };
        let cookie_secret = "SUPER_SECRET_SESSION_COOKIE_VAL_998877";
        let bearer_secret = "live_bearer_secret_token_554433";
        let form_pwd_secret = "MyPlaintextFormPassword!42";
        let query_secret = "secret_oauth_code_112233";
        let aws_cand = ["AKIA", "IOSFODNN7EXAMPLE"].concat();

        let har = serde_json::json!({
            "log": {
                "version": "1.2",
                "entries": [
                    {
                        "serverIPAddress": "93.184.216.34",
                        "_resourceType": "document",
                        "request": {
                            "method": "GET",
                            "url": format!("https://app.acme.example/portal?access_token={query_secret}#id_token=frag_jwt_secret"),
                            "cookies": [{ "name": "sid", "value": cookie_secret }]
                        },
                        "response": {
                            "status": 200,
                            "headers": [
                                { "name": "Content-Security-Policy", "value": "default-src 'self'; object-src 'none'; frame-ancestors 'none'" },
                                { "name": "Strict-Transport-Security", "value": "max-age=31536000; includeSubDomains" },
                                { "name": "X-Frame-Options", "value": "DENY" },
                                { "name": "X-Content-Type-Options", "value": "nosniff" },
                                { "name": "Authorization", "value": format!("Bearer {bearer_secret}") },
                                { "name": "Set-Cookie", "value": format!("session_id={cookie_secret}; HttpOnly; Secure; SameSite=Strict; Path=/") },
                                { "name": "X-Debug-Bucket", "value": "https://acme-public-assets.s3.amazonaws.com/logo.png" },
                                { "name": "X-Leak-Test", "value": format!("key={aws_cand}") }
                            ],
                            "cookies": [
                                {
                                    "name": "csrf_cookie",
                                    "value": "RAW_CSRF_VALUE_MUST_NOT_PERSIST",
                                    "path": "/",
                                    "httpOnly": false,
                                    "secure": true,
                                    "sameSite": "Lax"
                                }
                            ],
                            "content": {
                                "mimeType": "text/html; charset=utf-8",
                                "text": format!(
                                    "<html><head><title>Acme SSO Sign In</title>\
                                     <script src=\"/static/app.bundle.js?api_key=js_secret_key\"></script>\
                                     </head><body>\
                                     <a href=\"/dashboard?token=link_secret_tok\">Dashboard</a>\
                                     <a href=\"https://excluded.acme.example/admin\">Excluded</a>\
                                     <a href=\"https://partner.other.test/docs\">Partner</a>\
                                     <form action=\"/auth/login?secret=form_act_secret\" method=\"post\">\
                                     <input type=\"email\" name=\"email\" value=\"alice@acme.example\">\
                                     <input type=\"password\" name=\"password\" value=\"{form_pwd_secret}\">\
                                     <input type=\"hidden\" name=\"csrf_token\" value=\"CSRF_HIDDEN_VAL_999\">\
                                     </form></body></html>"
                                )
                            }
                        }
                    },
                    {
                        "serverIPAddress": "93.184.216.34",
                        "_resourceType": "xhr",
                        "request": {
                            "method": "GET",
                            "url": "https://app.acme.example/api/v2/me?api_key=xhr_secret_key_777"
                        },
                        "response": {
                            "status": 401,
                            "headers": [
                                { "name": "WWW-Authenticate", "value": "Bearer realm=\"acme\"" }
                            ],
                            "content": { "mimeType": "application/json", "text": "{\"error\":\"unauthorized\"}" }
                        }
                    },
                    {
                        "serverIPAddress": "93.184.216.34",
                        "request": {
                            "method": "GET",
                            "url": "https://app.acme.example/oauth/start"
                        },
                        "response": {
                            "status": 302,
                            "redirectURL": "https://accounts.google.com/o/oauth2/v2/auth?client_id=acme&state=st123",
                            "headers": [
                                { "name": "Location", "value": "https://accounts.google.com/o/oauth2/v2/auth?client_id=acme&access_token=oauth_redir_secret" }
                            ],
                            "content": { "mimeType": "text/html", "text": "" }
                        }
                    },
                    {
                        "serverIPAddress": "93.184.216.34",
                        "request": { "method": "GET", "url": "https://excluded.acme.example/secret" },
                        "response": { "status": 200, "headers": [], "content": { "mimeType": "text/html", "text": "nope" } }
                    },
                    {
                        "serverIPAddress": "93.184.216.34",
                        "request": { "method": "GET", "url": "https://evil.other.example/steal" },
                        "response": { "status": 200, "headers": [], "content": { "mimeType": "text/html", "text": "nope" } }
                    },
                    {
                        "serverIPAddress": "169.254.169.254",
                        "request": { "method": "GET", "url": "https://imds.acme.example/latest/meta-data" },
                        "response": { "status": 200, "headers": [], "content": { "mimeType": "text/plain", "text": "blocked" } }
                    }
                ]
            }
        });

        let har_bytes = serde_json::to_vec(&har).expect("serialize har");
        let snapshots = parse_har_1_2_surface(&har_bytes, &scope).expect("parse HAR 1.2");
        assert_eq!(snapshots.len(), 1, "only in-scope public origin survives");
        let snap = &snapshots[0];
        assert_eq!(snap.origin_url, "https://app.acme.example");
        assert_eq!(snap.title.as_deref(), Some("Acme SSO Sign In"));

        // Verify ZERO raw secrets, cookie values, form values, or excluded URLs survive serialization!
        let snap_json = serde_json::to_string(snap).expect("ser snap");
        for forbidden in [
            cookie_secret,
            bearer_secret,
            form_pwd_secret,
            query_secret,
            "frag_jwt_secret",
            "RAW_CSRF_VALUE_MUST_NOT_PERSIST",
            "CSRF_HIDDEN_VAL_999",
            "alice@acme.example",
            "js_secret_key",
            "link_secret_tok",
            "form_act_secret",
            "xhr_secret_key_777",
            "oauth_redir_secret",
            aws_cand.as_str(),
            "excluded.acme.example",
            "evil.other.example",
            "imds.acme.example",
        ] {
            assert!(
                !snap_json.contains(forbidden),
                "secret/OOS value `{forbidden}` leaked into BrowserSurfaceSnapshot: {snap_json}"
            );
        }

        // Verify value-free form skeleton extraction.
        assert_eq!(snap.forms.len(), 1);
        assert_eq!(snap.forms[0].method, "POST");
        assert!(snap.forms[0].has_password_field);
        assert!(snap.forms[0].has_csrf_field);
        assert!(snap.forms[0].input_names.contains(&"email".to_owned()));
        assert!(snap.forms[0].input_names.contains(&"password".to_owned()));
        assert!(snap.forms[0].input_names.contains(&"csrf_token".to_owned()));

        // Verify value-free cookies extraction.
        assert_eq!(snap.cookies.len(), 2);
        let sid = snap
            .cookies
            .iter()
            .find(|c| c.name == "session_id")
            .expect("session_id cookie");
        assert!(sid.http_only && sid.secure);
        assert_eq!(sid.same_site.as_deref(), Some("Strict"));

        // Verify scripts & XHR endpoints extracted & scrubbed.
        assert!(snap
            .scripts
            .iter()
            .any(|s| s.starts_with("https://app.acme.example/static/app.bundle.js")));
        assert!(snap
            .xhr_endpoints
            .iter()
            .any(
                |x| x.url.starts_with("https://app.acme.example/api/v2/me") && x.status_code == 401
            ));

        // 1. Feed snapshot -> TargetFootprintClassifier (detects post-JS auth/CSRF/OAuth/cookie surface!)
        let fp_input = snap.to_footprint_input_for_program("h1:acme", 2500.0);
        let fp = TargetFootprintClassifier::new().classify(&fp_input);
        assert!(
            fp.mechanisms
                .contains(&DetectedAuthMechanism::CsrfTokenProtected),
            "expected CsrfTokenProtected in {:?}",
            fp.mechanisms
        );
        assert!(
            fp.mechanisms.contains(&DetectedAuthMechanism::OAuth2Oidc),
            "expected OAuth2Oidc in {:?}",
            fp.mechanisms
        );
        assert!(
            fp.mechanisms
                .contains(&DetectedAuthMechanism::SessionCookie),
            "expected SessionCookie in {:?}",
            fp.mechanisms
        );
        assert_ne!(fp.surface_kind, AuthSurfaceKind::UnauthenticatedPublic);

        // 2. Feed snapshot -> PostureDriftEngine (headers + value-free cookie security flags!)
        let (posture_headers, cookie_map) = snap.to_posture_headers_and_cookies();
        assert!(posture_headers
            .iter()
            .any(|(k, _)| k == "content-security-policy"));
        assert!(posture_headers
            .iter()
            .any(|(k, v)| k == "set-cookie" && v.contains("[REDACTED]")));
        let sid_flags = cookie_map.get("session_id").expect("session_id flags");
        assert!(sid_flags.http_only && sid_flags.secure && sid_flags.host_only_scope);
        assert_eq!(sid_flags.same_site, SameSiteLevel::Strict);

        let mut engine = PostureDriftEngine::new(PostureDriftConfig::default());
        let cap1 = snap.to_raw_capture_input("h1:acme", 1_700_000_000);
        let rep1 = engine.ingest_capture(&cap1);
        assert!(rep1.regressions.is_empty());

        // Simulate a posture regression where HttpOnly/Secure/CSP are dropped in a follow-up snapshot.
        let mut weakened = snap.clone();
        weakened.response_headers.remove("content-security-policy");
        for c in &mut weakened.cookies {
            c.http_only = false;
            c.secure = false;
            c.same_site = Some("None".to_owned());
        }
        let rep2 = engine.ingest_capture(&weakened.to_raw_capture_input("h1:acme", 1_700_003_600));
        assert!(
            !rep2.regressions.is_empty(),
            "expected posture drift regressions on dropped CSP & cookie flags"
        );

        // 3. Feed snapshots -> ingest_browser_surface_snapshots (graph edges, observables, excavated, deltas!)
        let batch = ingest_browser_surface_snapshots(&snapshots, &scope, "h1:acme");
        assert!(!batch.observables.is_empty());
        assert!(batch.graph_edges.iter().any(|e| e.relation == "SERVES"));
        assert!(batch.graph_edges.iter().any(|e| e.relation == "LINKS_TO"));
        assert!(batch.graph_edges.iter().any(|e| e.relation == "CALLS_API"));
        assert!(batch
            .graph_edges
            .iter()
            .any(|e| e.relation == "LOADS_SCRIPT"));
        assert!(batch
            .deltas
            .iter()
            .all(|d| d.kind == DeltaEventKind::NewRouteAdded
                && !d.canonical_key.contains(query_secret)));
        assert!(batch.excavated.iter().any(|a| matches!(
            a,
            ExcavatedArtifact::CloudStorageRef { provider, .. } if provider == "aws_s3"
        )));
    }

    #[test]
    fn parse_har_1_2_enforces_size_cap_entry_cap_and_malformed_rejection() {
        let scope = TestAcmeScope {
            excluded_hosts: Vec::new(),
        };
        assert!(parse_har_1_2_surface(b"", &scope).is_err());
        assert!(parse_har_1_2_surface(b"{not-json", &scope).is_err());
        assert!(parse_har_1_2_surface(b"{\"log\":{}}", &scope).is_err());

        let oversized = vec![b' '; MAX_HAR_INPUT_BYTES + 1];
        assert!(parse_har_1_2_surface(&oversized, &scope).is_err());
    }

    #[test]
    fn parse_har_1_2_surface_with_stats_counts_exact_oos_excluded_and_imds_drops() {
        let scope = TestAcmeScope {
            excluded_hosts: vec!["admin-excluded.acme.example".into()],
        };
        let har = serde_json::json!({
            "log": {
                "version": "1.2",
                "entries": [
                    {
                        "serverIPAddress": "93.184.216.34",
                        "request": { "method": "GET", "url": "https://app.acme.example/home" },
                        "response": {
                            "status": 200,
                            "headers": [],
                            "content": { "mimeType": "text/html", "text": "<title>Home</title>" }
                        }
                    },
                    {
                        "serverIPAddress": "93.184.216.34",
                        "request": { "method": "GET", "url": "https://api.acme.example/v1/health" },
                        "response": {
                            "status": 200,
                            "headers": [],
                            "content": { "mimeType": "application/json", "text": "{\"ok\":true}" }
                        }
                    },
                    {
                        "serverIPAddress": "93.184.216.34",
                        "request": { "method": "GET", "url": "https://evil-oos.other.example/steal" },
                        "response": { "status": 200, "headers": [], "content": { "mimeType": "text/html", "text": "oos" } }
                    },
                    {
                        "serverIPAddress": "93.184.216.34",
                        "request": { "method": "GET", "url": "https://admin-excluded.acme.example/panel" },
                        "response": { "status": 200, "headers": [], "content": { "mimeType": "text/html", "text": "excluded" } }
                    },
                    {
                        "serverIPAddress": "169.254.169.254",
                        "request": { "method": "GET", "url": "https://imds.acme.example/latest/meta-data/" },
                        "response": { "status": 200, "headers": [], "content": { "mimeType": "text/plain", "text": "imds" } }
                    }
                ]
            }
        });
        let raw = serde_json::to_vec(&har).expect("serialize har");
        let parsed = parse_har_1_2_surface_with_stats(&raw, &scope).expect("parse with stats");
        assert_eq!(
            parsed.snapshots.len(),
            2,
            "2 distinct in-scope origins retained"
        );
        assert_eq!(
            parsed.dropped_out_of_scope, 3,
            "OOS + excluded + IMDS entries must be counted exactly"
        );
        // Backwards-compatible wrapper must return identical snapshots.
        let legacy = parse_har_1_2_surface(&raw, &scope).expect("legacy parse");
        assert_eq!(legacy, parsed.snapshots);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn browser_render_stage_stub_enforces_readonly_flags_proxy_redaction_and_fail_closed_gates(
    ) {
        struct InspectingBrowserExec {
            recorded_specs: parking_lot::Mutex<Vec<CommandSpec>>,
            debug_renders: parking_lot::Mutex<Vec<String>>,
            stdout_lines: Vec<String>,
        }

        #[async_trait]
        impl CommandExecutor for InspectingBrowserExec {
            async fn run(
                &self,
                spec: Trusted<CommandSpec>,
                _cancel: CancellationToken,
            ) -> Result<CommandResult, StageError> {
                let s = spec.into_inner();
                self.debug_renders.lock().push(format!("{s:?}"));
                self.recorded_specs.lock().push(s);
                Ok(CommandResult {
                    exit_code: Some(0),
                    stdout_lines: self.stdout_lines.clone(),
                    stderr_tail: String::new(),
                    dropped_lines: 0,
                    elapsed_ms: 5,
                })
            }
        }

        let bin_dir = tempfile::tempdir().expect("bin_dir");
        let scratch = tempfile::tempdir().expect("scratch");
        write_exec_stub(
            bin_dir.path(),
            "blood-browser",
            r#"#!/bin/sh
printf '{"origin_url":"https://spa.acme.example","final_url":"https://spa.acme.example/app?token=live_tok_999","status_code":200,"title":"Acme SPA","links":["/settings","https://excluded.acme.example/nope","https://affiliate.other.test/info"],"scripts":["/assets/main.js"],"xhr_endpoints":[{"method":"GET","url":"/api/v1/profile?api_key=xhr_k","status_code":200,"content_type":"application/json"}],"forms":[{"action":"/auth/signin","method":"POST","inputs":[{"name":"username","value":"bob"},{"name":"password","type":"password","value":"hunter2"},{"name":"_token","type":"hidden","value":"csrf_secret"}]}],"cookies":[{"name":"app_sess","value":"RAW_LIVE_COOKIE_VAL","httpOnly":true,"secure":true,"sameSite":"Lax"}],"response_headers":{"content-security-policy":"default-src '\''self'\''","authorization":"Bearer SECRET_LIVE_HDR","set-cookie":"extra=RAW_EXTRA_COOKIE; HttpOnly; Secure"}}\n'
"#,
        );

        let reg = BinaryRegistry::discover_in_dirs(
            vec![bin_dir.path().to_path_buf()],
            KNOWN_PASSIVE_BINARIES,
        );
        let empty_reg = BinaryRegistry::discover_in_dirs(
            vec![scratch.path().to_path_buf()],
            KNOWN_PASSIVE_BINARIES,
        );
        let scope: Arc<dyn ScopeEvaluator> = Arc::new(TestAcmeScope {
            excluded_hosts: vec!["excluded.acme.example".into()],
        });
        let proxy_tok = "tok_blood_proxy_secret_4455";
        let proxy_url = format!("http://lodestone:{proxy_tok}@127.0.0.1:43299");
        let ctx = make_ctx(
            scratch.path(),
            scope.clone(),
            Some(proxy_url.clone()),
            AutomationPolicy::ActiveAllowed,
        );
        let live_inputs = vec![
            StageInput {
                program_id: "h1:acme".into(),
                canonical_target: "https://spa.acme.example/app".into(),
                hop_depth: 0,
                metadata_json: None,
            },
            StageInput {
                program_id: "h1:acme".into(),
                canonical_target: "https://excluded.acme.example/admin".into(),
                hop_depth: 0,
                metadata_json: None,
            },
            StageInput {
                program_id: "h1:acme".into(),
                canonical_target: "https://127.0.0.1/internal".into(),
                hop_depth: 0,
                metadata_json: None,
            },
        ];

        // 1. Fail-closed when authorized_active == false!
        let unauth_exec = Arc::new(InspectingBrowserExec {
            recorded_specs: parking_lot::Mutex::new(Vec::new()),
            debug_renders: parking_lot::Mutex::new(Vec::new()),
            stdout_lines: Vec::new(),
        });
        let unauth_stage = BrowserRenderStage::new(
            unauth_exec.clone(),
            reg.clone(),
            ActiveScanPolicy::default(),
        );
        assert!(matches!(
            unauth_stage.health_check().await,
            AdapterStatus::DegradedNative { .. }
        ));
        assert!(matches!(
            unauth_stage.render_batch(&ctx, &live_inputs).await,
            Err(StageError::ScopeDenied(
                ScopeDenyReason::PolicyDisallowed { .. }
            ))
        ));
        assert!(unauth_exec.recorded_specs.lock().is_empty());

        // 2. Fail-closed on PassiveOnly automation policy, missing proxy, and missing binary!
        let passive_ctx = make_ctx(
            scratch.path(),
            scope.clone(),
            Some(proxy_url.clone()),
            AutomationPolicy::PassiveOnly,
        );
        let auth_stage_unavail =
            BrowserRenderStage::new(unauth_exec.clone(), empty_reg, authorized_policy());
        assert!(matches!(
            auth_stage_unavail
                .render_batch(&passive_ctx, &live_inputs)
                .await,
            Err(StageError::ScopeDenied(
                ScopeDenyReason::PolicyDisallowed { .. }
            ))
        ));
        let no_proxy_ctx = make_ctx(
            scratch.path(),
            scope.clone(),
            None,
            AutomationPolicy::ActiveAllowed,
        );
        assert!(matches!(
            auth_stage_unavail
                .render_batch(&no_proxy_ctx, &live_inputs)
                .await,
            Err(StageError::ScopeDenied(
                ScopeDenyReason::PolicyDisallowed { .. }
            ))
        ));
        assert!(matches!(
            auth_stage_unavail.render_batch(&ctx, &live_inputs).await,
            Err(StageError::BinaryUnavailable(ref b)) if b == "blood-browser"
        ));

        // 3. Offline HAR 1.2 ingestion STILL SUCCEEDS even when `authorized_active == false`,
        //    `AutomationPolicy::PassiveOnly`, no proxy, and `blood-browser` is NOT installed!
        let offline_har = serde_json::json!({
            "log": {
                "version": "1.2",
                "entries": [{
                    "request": { "method": "GET", "url": "https://offline.acme.example/home" },
                    "response": {
                        "status": 200,
                        "headers": [{ "name": "Set-Cookie", "value": "sid=OFFLINE_SECRET; HttpOnly; Secure" }],
                        "content": { "mimeType": "text/html", "text": "<title>Offline HAR</title><a href=\"/api/docs\">Docs</a>" }
                    }
                }]
            }
        })
        .to_string();
        let har_only_inputs = vec![StageInput {
            program_id: "h1:acme".into(),
            canonical_target: "https://offline.acme.example/home".into(),
            hop_depth: 0,
            metadata_json: Some(offline_har),
        }];
        let offline_stage = BrowserRenderStage::new(
            unauth_exec.clone(),
            BinaryRegistry::discover_in_dirs(
                vec![scratch.path().to_path_buf()],
                KNOWN_PASSIVE_BINARIES,
            ),
            ActiveScanPolicy::default(),
        );
        let (har_batch, har_snaps, har_stats) = offline_stage
            .render_batch(
                &make_ctx(scratch.path(), scope, None, AutomationPolicy::PassiveOnly),
                &har_only_inputs,
            )
            .await
            .expect("offline HAR succeeds without blood-browser or active auth");
        assert_eq!(har_snaps.len(), 1);
        assert_eq!(har_snaps[0].title.as_deref(), Some("Offline HAR"));
        assert!(!serde_json::to_string(&har_snaps[0])
            .expect("ser")
            .contains("OFFLINE_SECRET"));
        assert!(har_batch
            .graph_edges
            .iter()
            .any(|e| e.relation == "LINKS_TO"));
        assert_eq!(har_stats.inputs_processed, 1);

        // 4. Inspect exact CLI flags + CommandSpec::Debug token redaction via mock executor.
        let inspect_exec = Arc::new(InspectingBrowserExec {
            recorded_specs: parking_lot::Mutex::new(Vec::new()),
            debug_renders: parking_lot::Mutex::new(Vec::new()),
            stdout_lines: Vec::new(),
        });
        let inspect_stage =
            BrowserRenderStage::new(inspect_exec.clone(), reg.clone(), authorized_policy())
                .with_timeout_secs(30);
        assert_eq!(inspect_stage.id(), "browser_render");
        assert_eq!(inspect_stage.stage(), Stage::CrawlAndArtifactDiff);
        assert_eq!(inspect_stage.binary_name(), Some("blood-browser"));
        assert!(inspect_stage.scan_policy().authorized_active);
        assert!(matches!(
            inspect_stage.health_check().await,
            AdapterStatus::Ready { .. }
        ));
        let (_, _, inspect_stats) = inspect_stage
            .render_batch(&ctx, &live_inputs)
            .await
            .expect("inspect render");
        assert_eq!(inspect_stats.inputs_processed, 1);
        assert_eq!(inspect_stats.inputs_skipped, 2, "OOS & loopback dropped");

        let specs = inspect_exec.recorded_specs.lock().clone();
        assert_eq!(specs.len(), 1);
        let args = &specs[0].args;
        assert!(args
            .windows(2)
            .any(|w| w == ["--proxy", &format!("{proxy_url}/")]));
        assert!(args.iter().any(|a| a == "--block-private-networks"));
        assert!(args
            .windows(2)
            .any(|w| w == ["--allow-origin", "https://spa.acme.example"]));
        for rule in READ_ONLY_BLOCK_REQUEST_RULES {
            assert!(
                args.windows(2).any(|w| w == ["--block-request", *rule]),
                "missing --block-request {rule} in {args:?}"
            );
        }
        assert!(args.iter().any(|a| a == "--process-per-page"));
        assert_eq!(
            specs[0].env.get("HTTPS_PROXY").map(String::as_str),
            Some(format!("{proxy_url}/").as_str())
        );
        // Verify CommandSpec::Debug NEVER leaks the proxy token!
        let dbg = inspect_exec.debug_renders.lock()[0].clone();
        assert!(
            !dbg.contains(proxy_tok),
            "CommandSpec::Debug leaked proxy token: {dbg}"
        );

        // 5. Real live stub `blood-browser` execution through TokioCommandExecutor -> verify sanitization,
        //    value-free cookies/forms, secret stripping, and StageAdapter::execute outputs!
        let tokio_exec = Arc::new(TokioCommandExecutor::new(PodProfile::Small2Gb.budget()));
        let live_stage = BrowserRenderStage::new(tokio_exec, reg, authorized_policy());
        let (live_batch, live_snaps, _live_stats) = live_stage
            .render_batch(&ctx, &live_inputs)
            .await
            .expect("live stub render");
        assert_eq!(live_snaps.len(), 1);
        let snap_json = serde_json::to_string(&live_snaps[0]).expect("ser live snap");
        for forbidden in [
            "live_tok_999",
            "xhr_k",
            "hunter2",
            "csrf_secret",
            "RAW_LIVE_COOKIE_VAL",
            "RAW_EXTRA_COOKIE",
            "SECRET_LIVE_HDR",
            "excluded.acme.example",
        ] {
            assert!(
                !snap_json.contains(forbidden),
                "secret/OOS `{forbidden}` leaked from blood-browser stub: {snap_json}"
            );
        }
        assert_eq!(live_snaps[0].forms.len(), 1);
        assert!(live_snaps[0].forms[0].has_password_field);
        assert!(live_snaps[0].forms[0].has_csrf_field);
        assert_eq!(live_snaps[0].cookies.len(), 2);
        assert!(live_batch
            .graph_edges
            .iter()
            .any(|e| e.relation == "CALLS_API"));
        assert!(live_batch
            .graph_edges
            .iter()
            .any(|e| e.relation == "LOADS_SCRIPT"));
        assert!(live_batch
            .graph_edges
            .iter()
            .any(|e| e.relation == "LINKS_TO"));

        let (tx, mut rx) = mpsc::channel(32);
        let exec_stats = live_stage
            .execute(&ctx, &live_inputs, tx)
            .await
            .expect("execute");
        assert!(exec_stats.outputs_emitted >= 3);
        let mut saw_delta = false;
        while let Ok(out) = rx.try_recv() {
            if let StageOutput::Delta(d) = out {
                assert_eq!(d.kind, DeltaEventKind::NewRouteAdded);
                assert!(!d.canonical_key.contains("live_tok_999"));
                saw_delta = true;
            }
        }
        assert!(
            saw_delta,
            "expected NewRouteAdded delta from BrowserRenderStage::execute"
        );
    }
}
