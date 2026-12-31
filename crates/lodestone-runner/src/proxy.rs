//! Pure-Safe-Rust In-Process RFC 9110 HTTP + `CONNECT` Scope-Enforcing Egress Compliance Proxy.
//!
//! Security invariants enforced on every connection:
//! - Listens exclusively on `127.0.0.1:0` (ephemeral loopback port).
//! - Requires per-run 256-bit OS CSPRNG `Proxy-Authorization: Basic <base64("lodestone:<tok>")>`
//!   verified in constant time via [`subtle::ConstantTimeEq`].
//! - **ALWAYS strips every `Proxy-Authorization` and `Proxy-Connection` header** before
//!   forwarding plain-HTTP requests upstream, and redacts credentials from all logs and audit
//!   events via [`SecretRedactor`].
//! - Evaluates [`ScopeEvaluator::evaluate`] before any DNS resolution.
//! - Performs **single-lookup DNS resolution** and validates **100% of returned RRs** against
//!   unconditional hard-blocks ([`validate_resolved_rrset`]) AND per-IP [`ScopeEvaluator::evaluate_ip`]
//!   (blocking DNS rebinding, mixed public+private RRsets, IMDS, RFC1918, NAT64, 6to4, Teredo).
//! - Enforces dual-level GCRA rate limits and respectful per-host backoff ([`EgressRateController`]).
//! - Dials the exact validated pinned [`SocketAddr`] directly (`TcpStream::connect(pinned)`),
//!   eliminating TOCTOU DNS rebinding.

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::fmt::Write as _;
use std::net::{IpAddr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine;
use lodestone_core::{
    blake3_bytes, is_hard_blocked_hostname, is_hard_blocked_ip, nonce_fence_untrusted,
    now_unix_secs, validate_resolved_rrset, AssetKind, ProgramPolicy, ProgramRecord, ScopeAction,
    ScopeCandidate, ScopeDecision, ScopeDenyReason, ScopeEvaluator, SecretRedactor, Untrusted,
};
use parking_lot::Mutex;
use subtle::{Choice, ConstantTimeEq};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;
use url::{Host, Url};
use zeroize::Zeroizing;

use crate::gcra::{EgressRateController, RateLimitDecision};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HEADER_COUNT: usize = 128;
const MAX_FORWARD_BODY_BYTES: usize = 4 * 1024 * 1024;
const MAX_AUDIT_EVENTS: usize = 1024;
const DEFAULT_MAX_CONCURRENT_CONNECTIONS: usize = 256;
/// Hard ceiling on concurrently spawned `503 Service Unavailable` reject writers so a
/// connection storm can never cause unbounded task allocation.
const MAX_CONCURRENT_OVERLOAD_REJECTS: usize = 32;
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(15);
const BODY_READ_TIMEOUT: Duration = Duration::from_secs(15);
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const UPSTREAM_READ_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
const UPSTREAM_READ_TOTAL_TIMEOUT: Duration = Duration::from_secs(120);
const CONNECT_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
const CONNECT_MAX_DURATION: Duration = Duration::from_secs(300);
const ERROR_WRITE_TIMEOUT: Duration = Duration::from_secs(5);

/// Default allowlist of destination ports permitted for HTTP `CONNECT` tunnels.
pub const DEFAULT_CONNECT_ALLOWED_PORTS: &[u16] = &[443, 8443];

/// Pluggable DNS resolver interface used by [`ScopeEgressProxy`] for single-lookup resolution.
#[async_trait]
pub trait ProxyDnsResolver: Send + Sync {
    /// Performs a single DNS lookup for `(host, port)` and returns all resolved IP addresses.
    async fn resolve(&self, host: &str, port: u16) -> std::io::Result<Vec<IpAddr>>;

    /// Performs a single DNS lookup returning `(resolved_ips, cname_chain)` so CNAME-chain
    /// exclusions are enforced fail-closed before dialing.
    async fn resolve_with_cnames(
        &self,
        host: &str,
        port: u16,
    ) -> std::io::Result<(Vec<IpAddr>, Vec<String>)> {
        let ips = self.resolve(host, port).await?;
        Ok((ips, Vec::new()))
    }
}

/// Default system DNS resolver backed by `tokio::net::lookup_host`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemDnsResolver;

#[async_trait]
impl ProxyDnsResolver for SystemDnsResolver {
    async fn resolve(&self, host: &str, port: u16) -> std::io::Result<Vec<IpAddr>> {
        let addrs = tokio::net::lookup_host((host, port)).await?;
        Ok(addrs.map(|addr| addr.ip()).collect())
    }
}

/// Audited egress proxy decision category (never contains proxy credentials).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProxyAuditDecision {
    /// Request or `CONNECT` tunnel admitted and dialed to a pinned IP.
    Allowed,
    /// Rejected with HTTP `407` due to missing or invalid `Proxy-Authorization`.
    DeniedAuth,
    /// Rejected with HTTP `400` due to malformed HTTP/authority syntax.
    DeniedMalformed,
    /// Rejected with HTTP `403` by [`ScopeEvaluator`] or hard-blocked hostname/IP rules.
    DeniedScope,
    /// Rejected with HTTP `403` because DNS resolution failed closed (empty, mixed RRset,
    /// hard-blocked IP, or excluded CIDR).
    DeniedDns,
    /// Throttled with HTTP `429` by dual-level GCRA or adaptive backoff.
    RateLimited,
    /// Upstream connect or I/O error (`502 Bad Gateway`).
    UpstreamError,
}

/// Redacted audit record emitted for every connection handled by [`ScopeEgressProxy`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProxyAuditEvent {
    /// UNIX timestamp (seconds).
    pub timestamp_unix: i64,
    /// HTTP method (`CONNECT`, `GET`, etc.).
    pub method: String,
    /// Secret-redacted request target.
    pub target: String,
    /// Enforced decision.
    pub decision: ProxyAuditDecision,
    /// Pinned upstream socket address if dialed.
    pub pinned_addr: Option<SocketAddr>,
    /// Secret-redacted human-readable reason.
    pub detail: String,
}

/// Configuration for [`ScopeEgressProxy`].
pub struct ProxyConfig {
    /// Owning program identifier (for GCRA bucket attribution).
    pub program_id: String,
    /// Scope action class enforced for outbound connections.
    pub action: ScopeAction,
    /// Program policy supplying CRLF-free `required_headers` injected on plain-HTTP forwarding.
    pub policy: ProgramPolicy,
    /// Authoritative fail-closed scope evaluator.
    pub scope: Arc<dyn ScopeEvaluator>,
    /// Dual-level GCRA + adaptive backoff controller.
    pub rate_controller: Arc<EgressRateController>,
    /// Single-lookup DNS resolver (defaults to [`SystemDnsResolver`]).
    pub dns_resolver: Arc<dyn ProxyDnsResolver>,
    /// Explicit local loopback simulation toggle (MUST stay `false` in production).
    pub allow_loopback_sim: bool,
}

impl std::fmt::Debug for ProxyConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProxyConfig")
            .field("program_id", &self.program_id)
            .field("action", &self.action)
            .field("allow_loopback_sim", &self.allow_loopback_sim)
            .finish()
    }
}

/// Additional security, `CONNECT` policy, concurrency, and timeout options for
/// [`ScopeEgressProxy::start_with_options`].
#[derive(Debug, Clone)]
pub struct ProxyRuntimeOptions {
    /// Explicit destination ports permitted for HTTP `CONNECT` tunnels (defaults to `[443, 8443]`).
    pub allowed_connect_ports: BTreeSet<u16>,
    /// Hosts with path-specific `UrlPrefix` exclusions (`(canonical_host, optional_port)`):
    /// `CONNECT` tunnels cannot inspect encrypted paths and MUST fail closed (`403`).
    pub path_excluded_connect_targets: Vec<(String, Option<u16>)>,
    /// Hosts authorized solely by path-restricted `UrlPrefix` rules (`path_prefix != "/"`):
    /// `CONNECT` tunnels MUST fail closed (`403`).
    pub path_restricted_only_hosts: BTreeSet<String>,
    /// Maximum number of concurrent client connections handled by the proxy (`256` default).
    pub max_concurrent_connections: usize,
    /// Total wall-clock deadline to receive a complete HTTP request header block (`15s` default).
    pub header_read_timeout: Duration,
    /// Total wall-clock deadline to receive a plain-HTTP request body (`15s` default).
    pub body_read_timeout: Duration,
    /// Per-read idle timeout while streaming an upstream plain-HTTP response (`30s` default).
    pub upstream_read_timeout: Duration,
    /// Total wall-clock ceiling while streaming an upstream plain-HTTP response (`120s` default).
    pub upstream_total_timeout: Duration,
    /// Idle timeout for `CONNECT` tunnels (`60s` default).
    pub connect_idle_timeout: Duration,
    /// Hard maximum lifetime for `CONNECT` tunnels (`300s` default).
    pub connect_max_duration: Duration,
}

impl Default for ProxyRuntimeOptions {
    fn default() -> Self {
        Self {
            allowed_connect_ports: DEFAULT_CONNECT_ALLOWED_PORTS.iter().copied().collect(),
            path_excluded_connect_targets: Vec::new(),
            path_restricted_only_hosts: BTreeSet::new(),
            max_concurrent_connections: DEFAULT_MAX_CONCURRENT_CONNECTIONS,
            header_read_timeout: HEADER_READ_TIMEOUT,
            body_read_timeout: BODY_READ_TIMEOUT,
            upstream_read_timeout: UPSTREAM_READ_IDLE_TIMEOUT,
            upstream_total_timeout: UPSTREAM_READ_TOTAL_TIMEOUT,
            connect_idle_timeout: CONNECT_IDLE_TIMEOUT,
            connect_max_duration: CONNECT_MAX_DURATION,
        }
    }
}

impl ProxyRuntimeOptions {
    /// Replaces the `CONNECT` port allowlist with `ports` (ignoring port `0`).
    #[must_use]
    pub fn with_allowed_connect_ports<I: IntoIterator<Item = u16>>(mut self, ports: I) -> Self {
        self.allowed_connect_ports = ports.into_iter().filter(|&p| p != 0).collect();
        self
    }

    /// Extends the `CONNECT` port allowlist with additional non-zero ports (e.g. scoped `UrlPrefix`
    /// ports or ephemeral loopback test ports).
    #[must_use]
    pub fn with_extra_connect_ports<I: IntoIterator<Item = u16>>(mut self, ports: I) -> Self {
        for p in ports {
            if p != 0 {
                self.allowed_connect_ports.insert(p);
            }
        }
        self
    }

    /// Marks `host` (on `port`, or all ports when `None`) as having path-specific exclusions so
    /// opaque `CONNECT` tunnels fail closed with `403`.
    #[must_use]
    pub fn with_path_excluded_host(mut self, host: impl Into<String>, port: Option<u16>) -> Self {
        let norm = canonicalize_proxy_host(&host.into());
        if !norm.is_empty() {
            self.path_excluded_connect_targets.push((norm, port));
        }
        self
    }

    /// Marks `host` as authorized solely by a path-restricted `UrlPrefix` (`path_prefix != "/"`),
    /// causing opaque `CONNECT` tunnels to fail closed with `403`.
    #[must_use]
    pub fn with_path_restricted_host(mut self, host: impl Into<String>) -> Self {
        let norm = canonicalize_proxy_host(&host.into());
        if !norm.is_empty() {
            self.path_restricted_only_hosts.insert(norm);
        }
        self
    }

    /// Derives `CONNECT` port allowlists, path-restricted include guards, and path-specific
    /// exclusion guards directly from [`ProgramRecord`] scope rules.
    ///
    /// Security invariant: `excludes` (including path-specific `UrlPrefix` and wildcard-URL
    /// `UnsupportedManual` exclusions such as `https://*.example.com/admin`) are collected
    /// across **ALL** programs — including inactive programs — matching `CompiledScopeAst`.
    #[must_use]
    pub fn with_programs(mut self, programs: &[ProgramRecord]) -> Self {
        let mut whole_host_includes: BTreeSet<String> = BTreeSet::new();
        let mut path_restricted_candidates: BTreeSet<String> = BTreeSet::new();

        for prog in programs {
            // Collect exclusions globally across BOTH active and inactive programs.
            for exc in &prog.excludes {
                match &exc.kind {
                    AssetKind::UrlPrefix {
                        host,
                        port,
                        path_prefix,
                        ..
                    } => {
                        let norm_host = canonicalize_proxy_host(host);
                        let norm_path = normalize_rule_path_prefix(path_prefix);
                        if !norm_host.is_empty() && norm_path != "/" {
                            self.path_excluded_connect_targets.push((norm_host, *port));
                        }
                    }
                    AssetKind::UnsupportedManual { .. } => {
                        if let Some((pattern, port, norm_path)) =
                            parse_wildcard_url_exclusion(&exc.raw_identifier)
                                .or_else(|| parse_wildcard_url_exclusion(&exc.canonical))
                        {
                            if norm_path != "/" {
                                self.path_excluded_connect_targets.push((pattern, port));
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !prog.active {
                continue;
            }
            for inc in &prog.includes {
                if !inc.eligible_for_submission {
                    continue;
                }
                match &inc.kind {
                    AssetKind::ApexDomain { domain } => {
                        whole_host_includes.insert(canonicalize_proxy_host(domain));
                    }
                    AssetKind::WildcardDomain {
                        base_domain,
                        include_apex,
                    } => {
                        let base = canonicalize_proxy_host(base_domain);
                        if *include_apex {
                            whole_host_includes.insert(base.clone());
                        }
                        whole_host_includes.insert(format!("*.{base}"));
                    }
                    AssetKind::UrlPrefix {
                        scheme,
                        host,
                        port,
                        path_prefix,
                    } => {
                        let norm_host = canonicalize_proxy_host(host);
                        let norm_path = normalize_rule_path_prefix(path_prefix);
                        if norm_path == "/" {
                            whole_host_includes.insert(norm_host);
                            let scheme_allows_tls = scheme
                                .as_deref()
                                .is_none_or(|s| s.eq_ignore_ascii_case("https"));
                            if scheme_allows_tls {
                                let p = port.unwrap_or(443);
                                if p != 0 {
                                    self.allowed_connect_ports.insert(p);
                                }
                            }
                        } else if !norm_host.is_empty() {
                            path_restricted_candidates.insert(norm_host);
                        }
                    }
                    _ => {}
                }
            }
        }

        for host in path_restricted_candidates {
            let covered_by_whole_host = whole_host_includes.contains(&host)
                || whole_host_includes.iter().any(|pat| {
                    pat.strip_prefix("*.")
                        .is_some_and(|base| host.ends_with(&format!(".{base}")))
                });
            if !covered_by_whole_host {
                self.path_restricted_only_hosts.insert(host);
            }
        }
        self
    }

    /// Overrides the concurrent connection semaphore limit.
    #[must_use]
    pub fn with_max_concurrent_connections(mut self, limit: usize) -> Self {
        self.max_concurrent_connections = limit.max(1);
        self
    }

    /// Overrides the total request header read deadline.
    #[must_use]
    pub fn with_header_read_timeout(mut self, timeout: Duration) -> Self {
        self.header_read_timeout = timeout.max(Duration::from_millis(50));
        self
    }

    /// Overrides the total request body read deadline.
    #[must_use]
    pub fn with_body_read_timeout(mut self, timeout: Duration) -> Self {
        self.body_read_timeout = timeout.max(Duration::from_millis(50));
        self
    }

    /// Overrides the upstream plain-HTTP response idle and total timeouts.
    #[must_use]
    pub fn with_upstream_timeouts(mut self, idle: Duration, total: Duration) -> Self {
        self.upstream_read_timeout = idle.max(Duration::from_millis(50));
        self.upstream_total_timeout = total.max(self.upstream_read_timeout);
        self
    }

    /// Overrides the `CONNECT` tunnel idle and maximum lifetime timeouts.
    #[must_use]
    pub fn with_connect_timeouts(mut self, idle: Duration, max_total: Duration) -> Self {
        self.connect_idle_timeout = idle.max(Duration::from_millis(50));
        self.connect_max_duration = max_total.max(self.connect_idle_timeout);
        self
    }
}

struct ProxyState {
    program_id: String,
    action: ScopeAction,
    required_headers: Vec<(String, String)>,
    scope: Arc<dyn ScopeEvaluator>,
    rate_controller: Arc<EgressRateController>,
    dns_resolver: Arc<dyn ProxyDnsResolver>,
    allow_loopback_sim: bool,
    options: ProxyRuntimeOptions,
    conn_slots: Arc<Semaphore>,
    reject_slots: Arc<Semaphore>,
    token: Zeroizing<String>,
    expected_b64: Zeroizing<String>,
    expected_auth_header: Zeroizing<String>,
    audit_log: Mutex<VecDeque<ProxyAuditEvent>>,
    cancel: CancellationToken,
}

impl ProxyState {
    fn effective_loopback(&self) -> bool {
        self.allow_loopback_sim || self.scope.allow_loopback_sim()
    }

    /// Verifies RFC 9110 §11.1 `Proxy-Authorization` with case-insensitive `Basic` scheme
    /// and constant-time comparison of the base64 credentials token.
    fn verify_proxy_authorization(&self, candidate: &str) -> bool {
        let trimmed = candidate.trim();
        let Some((scheme, rest)) = split_auth_scheme_and_token(trimmed) else {
            return false;
        };
        if !scheme.eq_ignore_ascii_case("basic") {
            return false;
        }
        constant_time_auth_eq(rest, self.expected_b64.as_str())
    }

    fn redact_text(&self, raw: &str) -> String {
        let mut s = raw.replace(self.token.as_str(), "[REDACTED_PROXY_TOKEN]");
        s = s.replace(
            self.expected_auth_header.as_str(),
            "Basic [REDACTED_PROXY_AUTH]",
        );
        s = s.replace(self.expected_b64.as_str(), "[REDACTED_PROXY_B64]");
        SecretRedactor::new().scrub(&s)
    }

    fn record_audit(
        &self,
        method: &str,
        target: &str,
        decision: ProxyAuditDecision,
        pinned_addr: Option<SocketAddr>,
        detail: &str,
    ) {
        let mut log = self.audit_log.lock();
        if log.len() >= MAX_AUDIT_EVENTS {
            log.pop_front();
        }
        log.push_back(ProxyAuditEvent {
            timestamp_unix: now_unix_secs(),
            method: self.redact_text(method),
            target: self.redact_text(target),
            decision,
            pinned_addr,
            detail: self.redact_text(detail),
        });
    }

    fn connect_blocked_by_path_rules(&self, host: &str, port: u16) -> Option<&'static str> {
        let norm_host = canonicalize_proxy_host(host);
        if self.options.path_restricted_only_hosts.contains(&norm_host) {
            return Some(
                "CONNECT denied: target host is authorized solely by a path-restricted UrlPrefix",
            );
        }
        for (ex_host, ex_port) in &self.options.path_excluded_connect_targets {
            if host_matches_connect_pattern(ex_host, &norm_host)
                && ex_port.is_none_or(|p| p == port)
            {
                return Some(
                    "CONNECT denied: target host has path-specific exclusions that cannot be enforced inside an encrypted tunnel",
                );
            }
        }
        None
    }
}

fn host_matches_connect_pattern(pattern: &str, host: &str) -> bool {
    if !pattern.contains('*') {
        return pattern == host;
    }
    if let Some(base) = pattern.strip_prefix("*.") {
        if !base.contains('*') {
            return host.len() > base.len() + 1
                && host.ends_with(base)
                && host.as_bytes()[host.len() - base.len() - 1] == b'.';
        }
    }
    wildcard_glob_match(pattern.as_bytes(), host.as_bytes())
}

fn wildcard_glob_match(pat: &[u8], text: &[u8]) -> bool {
    let (mut pi, mut ti) = (0_usize, 0_usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0_usize;
    while ti < text.len() {
        if pi < pat.len() && pat[pi] == text[ti] {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

fn parse_strict_port(port_str: &str) -> Option<u16> {
    if port_str.is_empty() || port_str.len() > 5 || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let port = port_str.parse::<u16>().ok()?;
    (port != 0).then_some(port)
}

fn normalize_host_idna_strict(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('.');
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(ip) = trimmed.parse::<IpAddr>() {
        return Some(ip.to_string());
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.is_ascii() && !lower.split('.').any(|label| label.starts_with("xn--")) {
        return Some(lower);
    }
    let ascii = idna::domain_to_ascii_strict(&lower).ok()?;
    let clean = ascii.trim_end_matches('.').to_ascii_lowercase();
    (!clean.is_empty()).then_some(clean)
}

fn parse_wildcard_url_exclusion(raw: &str) -> Option<(String, Option<u16>, String)> {
    let trimmed = raw.trim();
    let after_scheme = if let Some(rest) = trimmed.get(..8) {
        if rest.eq_ignore_ascii_case("https://") {
            &trimmed[8..]
        } else if trimmed
            .get(..7)
            .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
        {
            &trimmed[7..]
        } else {
            return None;
        }
    } else {
        return None;
    };
    let pre_qf = after_scheme
        .split(['?', '#'])
        .next()
        .unwrap_or(after_scheme);
    let (authority, raw_path) = match pre_qf.find('/') {
        Some(idx) => (&pre_qf[..idx], &pre_qf[idx..]),
        None => (pre_qf, "/"),
    };
    if authority.is_empty()
        || authority.contains('@')
        || authority.bytes().any(|b| b <= 0x20 || b == 0x7f)
    {
        return None;
    }
    let (host_part, port) = if let Some((h, p_str)) = authority.rsplit_once(':') {
        let p = parse_strict_port(p_str)?;
        (h, Some(p))
    } else {
        (authority, None)
    };
    if !host_part.contains('*') {
        return None;
    }
    let norm_pattern = if let Some(base) = host_part.strip_prefix("*.") {
        let norm_base = canonicalize_proxy_host(base);
        if norm_base.is_empty() {
            return None;
        }
        format!("*.{norm_base}")
    } else {
        host_part.trim_end_matches('.').to_ascii_lowercase()
    };
    Some((norm_pattern, port, normalize_rule_path_prefix(raw_path)))
}

fn split_auth_scheme_and_token(trimmed: &str) -> Option<(&str, &str)> {
    let idx = trimmed.find([' ', '\t'])?;
    let scheme = &trimmed[..idx];
    let rest = trimmed[idx..].trim_start_matches([' ', '\t']);
    if scheme.is_empty() || rest.is_empty() {
        return None;
    }
    Some((scheme, rest))
}

fn canonicalize_proxy_host(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    if let Ok(v6) = stripped.parse::<Ipv6Addr>() {
        return v6.to_string();
    }
    normalize_host_idna_strict(stripped)
        .unwrap_or_else(|| stripped.trim_end_matches('.').to_ascii_lowercase())
}

fn normalize_rule_path_prefix(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "/" {
        "/".to_owned()
    } else if trimmed.starts_with('/') {
        trimmed.trim_end_matches('/').to_owned()
    } else {
        format!("/{}", trimmed.trim_end_matches('/'))
    }
}

/// Running in-process RFC 9110 HTTP + `CONNECT` scope-enforcing egress compliance proxy.
pub struct ScopeEgressProxy {
    local_addr: SocketAddr,
    state: Arc<ProxyState>,
    server_task: tokio::task::JoinHandle<()>,
}

impl std::fmt::Debug for ScopeEgressProxy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScopeEgressProxy")
            .field("local_addr", &self.local_addr)
            .field("redacted_url", &self.redacted_proxy_url())
            .finish()
    }
}

impl ScopeEgressProxy {
    /// Spawns the in-process compliance proxy on an ephemeral `127.0.0.1:0` loopback port
    /// with default hardened [`ProxyRuntimeOptions`] and a fresh per-run 256-bit OS CSPRNG
    /// `Proxy-Authorization` credential.
    ///
    /// # Errors
    /// Returns an I/O error if binding `127.0.0.1:0` fails.
    pub async fn start(config: ProxyConfig, cancel: CancellationToken) -> std::io::Result<Self> {
        Self::start_with_options(config, ProxyRuntimeOptions::default(), cancel).await
    }

    /// Spawns the in-process compliance proxy with explicit [`ProxyRuntimeOptions`] (custom
    /// `CONNECT` port allowlists, path-exclusion guards, concurrency caps, and timeouts).
    ///
    /// # Errors
    /// Returns an I/O error if binding `127.0.0.1:0` fails.
    pub async fn start_with_options(
        config: ProxyConfig,
        options: ProxyRuntimeOptions,
        cancel: CancellationToken,
    ) -> std::io::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let local_addr = listener.local_addr()?;

        let token = generate_csprng_token();
        let raw_basic = Zeroizing::new(format!("lodestone:{}", token.as_str()));
        let expected_b64 = Zeroizing::new(BASE64_STANDARD.encode(raw_basic.as_bytes()));
        let expected_auth_header = Zeroizing::new(format!("Basic {}", expected_b64.as_str()));

        let required_headers = sanitize_required_headers(&config.policy.required_headers);
        let max_conns = options.max_concurrent_connections.max(1);

        let state = Arc::new(ProxyState {
            program_id: config.program_id,
            action: config.action,
            required_headers,
            scope: config.scope,
            rate_controller: config.rate_controller,
            dns_resolver: config.dns_resolver,
            allow_loopback_sim: config.allow_loopback_sim,
            options,
            conn_slots: Arc::new(Semaphore::new(max_conns)),
            reject_slots: Arc::new(Semaphore::new(MAX_CONCURRENT_OVERLOAD_REJECTS)),
            token,
            expected_b64,
            expected_auth_header,
            audit_log: Mutex::new(VecDeque::new()),
            cancel: cancel.clone(),
        });

        let accept_state = Arc::clone(&state);
        let server_task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    () = accept_state.cancel.cancelled() => break,
                    accepted = listener.accept() => {
                        match accepted {
                            Ok((mut stream, _peer)) => {
                                match Arc::clone(&accept_state.conn_slots).try_acquire_owned() {
                                    Ok(permit) => {
                                        let conn_state = Arc::clone(&accept_state);
                                        tokio::spawn(async move {
                                            let _permit = permit;
                                            handle_client_connection(stream, conn_state).await;
                                        });
                                    }
                                    Err(_) => {
                                        accept_state.record_audit(
                                            "CONN",
                                            "",
                                            ProxyAuditDecision::RateLimited,
                                            None,
                                            "proxy max concurrent connections reached",
                                        );
                                        if let Ok(reject_permit) =
                                            Arc::clone(&accept_state.reject_slots).try_acquire_owned()
                                        {
                                            let reject_state = Arc::clone(&accept_state);
                                            tokio::spawn(async move {
                                                let _reject_permit = reject_permit;
                                                write_error_response(
                                                    &mut stream,
                                                    &reject_state,
                                                    503,
                                                    "Service Unavailable",
                                                    &[("Retry-After", "1".into())],
                                                    "proxy concurrency limit reached",
                                                )
                                                .await;
                                            });
                                        } else {
                                            // Overload cap reached: immediately drop the socket
                                            // without spawning additional rejection tasks.
                                            drop(stream);
                                        }
                                    }
                                }
                            }
                            Err(_) => break,
                        }
                    }
                }
            }
        });

        Ok(Self {
            local_addr,
            state,
            server_task,
        })
    }

    /// Returns the bound ephemeral `127.0.0.1:<port>` socket address.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns the authenticated proxy URL wrapped in [`Zeroizing`] for subprocess env injection.
    #[must_use]
    pub fn proxy_url(&self) -> Zeroizing<String> {
        Zeroizing::new(format!(
            "http://lodestone:{}@{}",
            self.state.token.as_str(),
            self.local_addr
        ))
    }

    /// Returns the expected `Proxy-Authorization` header value wrapped in [`Zeroizing`].
    #[must_use]
    pub fn proxy_authorization_header(&self) -> Zeroizing<String> {
        self.state.expected_auth_header.clone()
    }

    /// Returns a log-safe proxy URL with the CSPRNG token redacted.
    #[must_use]
    pub fn redacted_proxy_url(&self) -> String {
        format!("http://lodestone:[REDACTED]@{}", self.local_addr)
    }

    /// Returns a snapshot of all secret-redacted proxy audit events.
    #[must_use]
    pub fn audit_events(&self) -> Vec<ProxyAuditEvent> {
        self.state.audit_log.lock().iter().cloned().collect()
    }

    /// Gracefully stops the proxy listener and aborts its accept loop.
    pub async fn shutdown(self) {
        self.state.cancel.cancel();
        let _ = self.server_task.await;
    }
}

/// Generates a 256-bit CSPRNG hex token directly into [`Zeroizing`] buffers without
/// leaving unzeroized intermediate copies on the heap.
fn generate_csprng_token() -> Zeroizing<String> {
    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let mut raw = Zeroizing::new([0_u8; 32]);
            if f.read_exact(&mut *raw).is_ok() {
                return Zeroizing::new(hex::encode(*raw));
            }
        }
    }
    let raw = Untrusted::new(String::new(), "proxy_token_csprng", now_unix_secs());
    let decl = raw.declassify_with(|s| s);
    let (p1, f1) = nonce_fence_untrusted(&decl);
    let p1 = Zeroizing::new(p1);
    let _f1 = Zeroizing::new(f1);
    let (p2, f2) = nonce_fence_untrusted(&decl);
    let p2 = Zeroizing::new(p2);
    let _f2 = Zeroizing::new(f2);
    Zeroizing::new(format!("{}{}", p1.as_str(), p2.as_str()))
}

/// Constant-time credential verifier using [`subtle::ConstantTimeEq`].
///
/// Compares fixed-length 32-byte BLAKE3 digests in constant time to avoid length oracles,
/// combined with exact byte-level constant-time equality when lengths match.
#[must_use]
pub fn constant_time_auth_eq(candidate: &str, expected: &str) -> bool {
    let cand_digest = blake3_bytes(candidate.as_bytes());
    let exp_digest = blake3_bytes(expected.as_bytes());
    let digest_eq = cand_digest.ct_eq(&exp_digest);
    let same_len = Choice::from(u8::from(candidate.len() == expected.len()));
    let bytes_eq = if candidate.len() == expected.len() {
        candidate.as_bytes().ct_eq(expected.as_bytes())
    } else {
        Choice::from(0)
    };
    bool::from(digest_eq & same_len & bytes_eq)
}

/// RFC 9110 §5.6.2 HTTP `tchar` token byte predicate.
const fn is_http_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

/// RFC 9110 §5.5 HTTP field value byte predicate (HTAB or visible ASCII + SP; no CTLs).
const fn is_valid_header_value_byte(b: u8) -> bool {
    matches!(b, b'\t' | 0x20..=0x7e)
}

fn sanitize_required_headers(headers: &BTreeMap<String, String>) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (k, v) in headers {
        let valid_name = !k.is_empty()
            && k.bytes().all(is_http_tchar)
            && !k.eq_ignore_ascii_case("proxy-authorization")
            && !k.eq_ignore_ascii_case("host")
            && !k.eq_ignore_ascii_case("content-length")
            && !k.eq_ignore_ascii_case("transfer-encoding");
        let valid_val = v.bytes().all(is_valid_header_value_byte);
        if valid_name && valid_val {
            out.push((k.clone(), v.clone()));
        }
    }
    out
}

#[derive(Debug)]
struct ParsedProxyRequest {
    method: String,
    target: String,
    headers: Vec<(String, String)>,
    body_prefix: Vec<u8>,
}

async fn read_proxy_request_head(
    stream: &mut TcpStream,
    header_read_timeout: Duration,
) -> Result<ParsedProxyRequest, (u16, &'static str)> {
    let deadline = tokio::time::Instant::now() + header_read_timeout;
    let mut buf = Vec::with_capacity(2048);
    let mut temp = [0_u8; 2048];
    let header_end = loop {
        if let Some(pos) = find_header_terminator(&buf) {
            if pos > MAX_HEADER_BYTES {
                return Err((431, "Request Header Fields Too Large"));
            }
            break pos;
        }
        if buf.len() >= MAX_HEADER_BYTES {
            return Err((431, "Request Header Fields Too Large"));
        }
        let read_res = tokio::time::timeout_at(deadline, stream.read(&mut temp)).await;
        match read_res {
            Ok(Ok(0)) => return Err((400, "Unexpected EOF before HTTP headers completed")),
            Ok(Ok(n)) => {
                buf.extend_from_slice(&temp[..n]);
                if buf.len() > MAX_HEADER_BYTES + 4096 {
                    return Err((431, "Request Header Fields Too Large"));
                }
            }
            Ok(Err(_)) | Err(_) => return Err((408, "Request Timeout")),
        }
    };

    let head_bytes = &buf[..header_end];
    let body_prefix = buf[header_end + 4..].to_vec();
    let head_str = std::str::from_utf8(head_bytes).map_err(|_| (400, "Non-UTF8 HTTP header"))?;
    let mut lines = head_str.split("\r\n");
    let request_line = lines.next().ok_or((400, "Empty HTTP request"))?;
    if request_line.contains('\r') || request_line.contains('\n') {
        return Err((400, "Bare CR/LF smuggling in request line rejected"));
    }

    // Strict RFC 9112 §3 single-SP split: rejects tabs, vertical tabs, form feeds, extra spaces.
    let mut parts = request_line.split(' ');
    let method = parts.next().ok_or((400, "Missing HTTP method"))?;
    let target = parts.next().ok_or((400, "Missing request target"))?;
    let version = parts.next().ok_or((400, "Missing HTTP version"))?;
    if parts.next().is_some()
        || method.is_empty()
        || method.len() > 32
        || !method.bytes().all(is_http_tchar)
        || target.is_empty()
        || target.bytes().any(|b| b <= 0x20 || b == 0x7f)
        || !matches!(version, "HTTP/1.1" | "HTTP/1.0")
    {
        return Err((400, "Malformed HTTP request line"));
    }

    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if line.contains('\n') || line.contains('\r') {
            return Err((400, "Bare CR/LF smuggling rejected"));
        }
        // RFC 9112 §5.2 strictly forbids obs-fold (leading SP or HTAB).
        if line.starts_with(' ') || line.starts_with('\t') {
            return Err((400, "RFC 9112 obs-fold header continuation rejected"));
        }
        let (raw_name, raw_val) = line.split_once(':').ok_or((400, "Malformed header line"))?;
        // Validate raw field-name WITHOUT trimming so space-before-colon (`X-Foo : bar`) fails closed.
        if raw_name.is_empty() || !raw_name.bytes().all(is_http_tchar) {
            return Err((400, "Invalid header name"));
        }
        let trimmed_val = raw_val.trim_matches(|c| c == ' ' || c == '\t');
        if !trimmed_val.bytes().all(is_valid_header_value_byte) {
            return Err((400, "Invalid control byte in header value"));
        }
        if headers.len() >= MAX_HEADER_COUNT {
            return Err((431, "Too Many Request Header Fields"));
        }
        headers.push((raw_name.to_owned(), trimmed_val.to_owned()));
    }

    Ok(ParsedProxyRequest {
        method: method.to_owned(),
        target: target.to_owned(),
        headers,
        body_prefix,
    })
}

fn find_header_terminator(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

async fn write_all_bounded<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    buf: &[u8],
    deadline: tokio::time::Instant,
    cancel: &CancellationToken,
) -> bool {
    tokio::select! {
        () = cancel.cancelled() => false,
        res = tokio::time::timeout_at(deadline, writer.write_all(buf)) => {
            matches!(res, Ok(Ok(())))
        }
    }
}

async fn shutdown_bounded<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    deadline: tokio::time::Instant,
    cancel: &CancellationToken,
) {
    tokio::select! {
        () = cancel.cancelled() => {}
        _ = tokio::time::timeout_at(deadline, writer.shutdown()) => {}
    }
}

async fn write_error_response(
    stream: &mut TcpStream,
    state: &ProxyState,
    status: u16,
    reason: &str,
    extra_headers: &[(&str, String)],
    body: &str,
) {
    let mut resp = String::with_capacity(192 + body.len());
    let _ = write!(resp, "HTTP/1.1 {status} {reason}\r\n");
    for (k, v) in extra_headers {
        resp.push_str(k);
        resp.push_str(": ");
        resp.push_str(v);
        resp.push_str("\r\n");
    }
    let _ = write!(
        resp,
        "Content-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let write_timeout = state.options.upstream_read_timeout.min(ERROR_WRITE_TIMEOUT);
    let deadline = tokio::time::Instant::now() + write_timeout;
    let _ = write_all_bounded(stream, resp.as_bytes(), deadline, &state.cancel).await;
    shutdown_bounded(stream, deadline, &state.cancel).await;
}

async fn handle_client_connection(mut client: TcpStream, state: Arc<ProxyState>) {
    let req = match read_proxy_request_head(&mut client, state.options.header_read_timeout).await {
        Ok(req) => req,
        Err((status, msg)) => {
            state.record_audit(
                "INVALID",
                "",
                ProxyAuditDecision::DeniedMalformed,
                None,
                msg,
            );
            write_error_response(&mut client, &state, status, msg, &[], msg).await;
            return;
        }
    };

    // Mandatory Proxy-Authorization check (strictly one header, constant-time verified).
    let auth_headers: Vec<&str> = req
        .headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("proxy-authorization"))
        .map(|(_, v)| v.as_str())
        .collect();

    if auth_headers.len() != 1 || !state.verify_proxy_authorization(auth_headers[0]) {
        state.record_audit(
            &req.method,
            &req.target,
            ProxyAuditDecision::DeniedAuth,
            None,
            "missing or invalid Proxy-Authorization credential",
        );
        write_error_response(
            &mut client,
            &state,
            407,
            "Proxy Authentication Required",
            &[("Proxy-Authenticate", "Basic realm=\"lodestone\"".into())],
            "proxy authentication required",
        )
        .await;
        return;
    }

    if req.method.eq_ignore_ascii_case("CONNECT") {
        handle_connect_tunnel(client, req, state).await;
    } else {
        handle_plain_http_forward(client, req, state).await;
    }
}

fn parse_connect_authority(authority: &str) -> Result<(String, u16), &'static str> {
    if authority.is_empty()
        || authority.bytes().any(|b| {
            b <= 0x20 || b == 0x7f || matches!(b, b'@' | b'/' | b'?' | b'#' | b'\\' | b'%')
        })
    {
        return Err("malformed CONNECT authority");
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let (ip_str, port_part) = rest
            .split_once("]:")
            .ok_or("malformed IPv6 CONNECT authority")?;
        let port = parse_strict_port(port_part).ok_or("invalid CONNECT port")?;
        let v6 = ip_str
            .parse::<Ipv6Addr>()
            .map_err(|_| "invalid IPv6 CONNECT address")?;
        return Ok((v6.to_string(), port));
    }
    let (host, port_str) = authority
        .rsplit_once(':')
        .ok_or("CONNECT authority missing :port")?;
    let port = parse_strict_port(port_str).ok_or("invalid CONNECT port")?;
    if host.is_empty() || host.contains(':') {
        return Err("invalid CONNECT host or port");
    }
    let norm_host =
        normalize_host_idna_strict(host).ok_or("invalid IDN or malformed CONNECT host")?;
    Ok((norm_host, port))
}

struct ProxyReject {
    decision: ProxyAuditDecision,
    status: u16,
    detail: String,
    retry_after_secs: Option<u64>,
}

/// Evaluates host/IP scope, performs a single DNS lookup, validates 100% of returned RRs against
/// unconditional hard-blocks + per-IP scope rules, and returns a pinned [`SocketAddr`].
async fn resolve_and_pin_target(
    state: &ProxyState,
    host: &str,
    port: u16,
    full_url_for_scope: Option<&str>,
) -> Result<SocketAddr, ProxyReject> {
    let allow_loopback = state.effective_loopback();

    // 1. Pre-DNS literal IP vs hostname hard-block + scope evaluation.
    let literal_ip = host.parse::<IpAddr>().ok();
    if let Some(ip) = literal_ip {
        if let Some(cat) = is_hard_blocked_ip(ip, allow_loopback) {
            return Err(ProxyReject {
                decision: ProxyAuditDecision::DeniedScope,
                status: 403,
                detail: format!("hard-blocked literal IP {ip} ({cat})"),
                retry_after_secs: None,
            });
        }
        if let ScopeDecision::Deny { reason } = state.scope.evaluate_ip(ip, state.action) {
            return Err(ProxyReject {
                decision: ProxyAuditDecision::DeniedScope,
                status: 403,
                detail: reason.to_string(),
                retry_after_secs: None,
            });
        }
        if let Some(url_str) = full_url_for_scope {
            if let ScopeDecision::Deny { reason } = state.scope.evaluate(
                &ScopeCandidate::Url {
                    url: url_str.to_owned(),
                },
                state.action,
            ) {
                return Err(ProxyReject {
                    decision: ProxyAuditDecision::DeniedScope,
                    status: 403,
                    detail: reason.to_string(),
                    retry_after_secs: None,
                });
            }
        } else {
            match state
                .scope
                .evaluate(&ScopeCandidate::Ip { ip }, state.action)
            {
                ScopeDecision::Allow { .. } => {}
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                } => {
                    if let ScopeDecision::Deny { reason } = state.scope.evaluate(
                        &ScopeCandidate::Host {
                            host: host.to_owned(),
                        },
                        state.action,
                    ) {
                        return Err(ProxyReject {
                            decision: ProxyAuditDecision::DeniedScope,
                            status: 403,
                            detail: reason.to_string(),
                            retry_after_secs: None,
                        });
                    }
                }
                ScopeDecision::Deny { reason } => {
                    return Err(ProxyReject {
                        decision: ProxyAuditDecision::DeniedScope,
                        status: 403,
                        detail: reason.to_string(),
                        retry_after_secs: None,
                    });
                }
            }
        }
    } else {
        if is_hard_blocked_hostname(host, allow_loopback) {
            return Err(ProxyReject {
                decision: ProxyAuditDecision::DeniedScope,
                status: 403,
                detail: format!("hard-blocked metadata/loopback hostname `{host}`"),
                retry_after_secs: None,
            });
        }
        if let Some(url_str) = full_url_for_scope {
            // For plain HTTP URLs, evaluate ScopeCandidate::Url authoritatively so UrlPrefix rules
            // work accurately without falsely requiring whole-host inclusion.
            if let ScopeDecision::Deny { reason } = state.scope.evaluate(
                &ScopeCandidate::Url {
                    url: url_str.to_owned(),
                },
                state.action,
            ) {
                return Err(ProxyReject {
                    decision: ProxyAuditDecision::DeniedScope,
                    status: 403,
                    detail: reason.to_string(),
                    retry_after_secs: None,
                });
            }
        } else if let ScopeDecision::Deny { reason } = state.scope.evaluate(
            &ScopeCandidate::Host {
                host: host.to_owned(),
            },
            state.action,
        ) {
            return Err(ProxyReject {
                decision: ProxyAuditDecision::DeniedScope,
                status: 403,
                detail: reason.to_string(),
                retry_after_secs: None,
            });
        }
    }

    // 2. Enforce dual-level GCRA rate limit + adaptive backoff before any DNS/TCP egress.
    if let RateLimitDecision::Denied { retry_after, tier } =
        state.rate_controller.check(&state.program_id, host)
    {
        let secs = retry_after.as_secs().max(1);
        return Err(ProxyReject {
            decision: ProxyAuditDecision::RateLimited,
            status: 429,
            detail: format!("rate limited by {tier:?}; retry after {secs}s"),
            retry_after_secs: Some(secs),
        });
    }

    // 3. Single-lookup DNS resolution + CNAME-chain exclusion gate + 100%-RRset validation.
    let (resolved_ips, cnames) = if let Some(ip) = literal_ip {
        (vec![ip], Vec::new())
    } else {
        state
            .dns_resolver
            .resolve_with_cnames(host, port)
            .await
            .map_err(|e| ProxyReject {
                decision: ProxyAuditDecision::DeniedDns,
                status: 403,
                detail: format!("DNS resolution failed closed for `{host}`: {e}"),
                retry_after_secs: None,
            })?
    };

    if !cnames.is_empty() {
        let mut norm_cnames = Vec::with_capacity(cnames.len());
        for raw_cname in &cnames {
            let hop = canonicalize_proxy_host(raw_cname);
            if hop.is_empty() || is_hard_blocked_hostname(&hop, allow_loopback) {
                return Err(ProxyReject {
                    decision: ProxyAuditDecision::DeniedDns,
                    status: 403,
                    detail: format!("CNAME hop `{raw_cname}` is malformed or hard-blocked"),
                    retry_after_secs: None,
                });
            }
            if let ScopeDecision::Deny { reason } = state
                .scope
                .evaluate(&ScopeCandidate::Host { host: hop.clone() }, state.action)
            {
                match reason {
                    ScopeDenyReason::ExplicitlyExcluded { .. }
                    | ScopeDenyReason::HardBlockedInfra { .. }
                    | ScopeDenyReason::PolicyDisallowed { .. } => {
                        return Err(ProxyReject {
                            decision: ProxyAuditDecision::DeniedDns,
                            status: 403,
                            detail: format!("CNAME hop `{hop}` denied by scope: {reason}"),
                            retry_after_secs: None,
                        });
                    }
                    ScopeDenyReason::NotInScope
                    | ScopeDenyReason::MalformedCandidate { .. }
                    | ScopeDenyReason::MixedPrivateResolution { .. }
                    | ScopeDenyReason::FeedHostNotAllowed { .. } => {}
                }
            }
            norm_cnames.push(hop);
        }
        if let ScopeDecision::Deny { reason } =
            state.scope.evaluate_cname_chain(&norm_cnames, state.action)
        {
            return Err(ProxyReject {
                decision: ProxyAuditDecision::DeniedDns,
                status: 403,
                detail: format!("CNAME chain denied by scope: {reason}"),
                retry_after_secs: None,
            });
        }
    }

    validate_resolved_rrset(&resolved_ips, allow_loopback).map_err(|reason| ProxyReject {
        decision: ProxyAuditDecision::DeniedDns,
        status: 403,
        detail: reason.to_string(),
        retry_after_secs: None,
    })?;

    for &ip in &resolved_ips {
        if let ScopeDecision::Deny { reason } = state.scope.evaluate_ip(ip, state.action) {
            return Err(ProxyReject {
                decision: ProxyAuditDecision::DeniedDns,
                status: 403,
                detail: format!("resolved IP {ip} denied by scope: {reason}"),
                retry_after_secs: None,
            });
        }
    }

    // 4. Pin the exact validated SocketAddr so dialing never performs a second DNS lookup.
    Ok(SocketAddr::new(resolved_ips[0], port))
}

async fn handle_connect_tunnel(
    mut client: TcpStream,
    req: ParsedProxyRequest,
    state: Arc<ProxyState>,
) {
    let (host, port) = match parse_connect_authority(&req.target) {
        Ok(parsed) => parsed,
        Err(msg) => {
            state.record_audit(
                "CONNECT",
                &req.target,
                ProxyAuditDecision::DeniedMalformed,
                None,
                msg,
            );
            write_error_response(&mut client, &state, 400, "Bad Request", &[], msg).await;
            return;
        }
    };

    // RFC 9110 §9.3.6: CONNECT must carry no message framing headers (TE/CL) and must carry
    // strictly one Host header matching the target authority.
    let has_te_or_cl = req.headers.iter().any(|(k, _)| {
        k.eq_ignore_ascii_case("transfer-encoding") || k.eq_ignore_ascii_case("content-length")
    });
    if has_te_or_cl {
        state.record_audit(
            "CONNECT",
            &req.target,
            ProxyAuditDecision::DeniedMalformed,
            None,
            "Transfer-Encoding and Content-Length are forbidden on CONNECT",
        );
        write_error_response(
            &mut client,
            &state,
            400,
            "Bad Request",
            &[],
            "Transfer-Encoding and Content-Length rejected on CONNECT",
        )
        .await;
        return;
    }

    let host_headers: Vec<&str> = req
        .headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("host"))
        .map(|(_, v)| v.as_str())
        .collect();
    if host_headers.len() != 1 {
        state.record_audit(
            "CONNECT",
            &req.target,
            ProxyAuditDecision::DeniedMalformed,
            None,
            "CONNECT requires strictly one Host header",
        );
        write_error_response(
            &mut client,
            &state,
            400,
            "Bad Request",
            &[],
            "CONNECT requires strictly one Host header",
        )
        .await;
        return;
    }
    let Some((normalized_client_host, client_port)) = parse_host_header(host_headers[0]) else {
        state.record_audit(
            "CONNECT",
            &req.target,
            ProxyAuditDecision::DeniedMalformed,
            None,
            "invalid Host header on CONNECT",
        );
        write_error_response(
            &mut client,
            &state,
            400,
            "Bad Request",
            &[],
            "invalid Host header",
        )
        .await;
        return;
    };
    let port_matches = match client_port {
        Some(p) => p == port,
        None => port == 443,
    };
    if normalized_client_host != host || !port_matches {
        state.record_audit(
            "CONNECT",
            &req.target,
            ProxyAuditDecision::DeniedMalformed,
            None,
            "CONNECT Host header does not match request-target authority",
        );
        write_error_response(
            &mut client,
            &state,
            400,
            "Bad Request",
            &[],
            "Host header mismatch",
        )
        .await;
        return;
    }

    // Restrict CONNECT ports strictly to the configured allowlist (default: 443, 8443).
    if !state.options.allowed_connect_ports.contains(&port) {
        let detail = format!("CONNECT port {port} is not in the allowed CONNECT port allowlist");
        state.record_audit(
            "CONNECT",
            &req.target,
            ProxyAuditDecision::DeniedScope,
            None,
            &detail,
        );
        write_error_response(&mut client, &state, 403, "Forbidden", &[], &detail).await;
        return;
    }

    // Fail closed if host has path-specific exclusions or is authorized solely by a path-restricted UrlPrefix.
    if let Some(reason) = state.connect_blocked_by_path_rules(&host, port) {
        state.record_audit(
            "CONNECT",
            &req.target,
            ProxyAuditDecision::DeniedScope,
            None,
            reason,
        );
        write_error_response(&mut client, &state, 403, "Forbidden", &[], reason).await;
        return;
    }

    // Authoritative CONNECT scope gate: routes through `ScopeEvaluator::evaluate_connect_target`
    // so wildcard-URL exclusions, path-specific exclusions, IDN homographs, and inactive-program
    // exclusions are enforced fail-closed directly by the scope AST.
    if let ScopeDecision::Deny { reason } =
        state
            .scope
            .evaluate_connect_target(&host, port, state.action)
    {
        let detail = format!("CONNECT target denied by scope evaluator: {reason}");
        state.record_audit(
            "CONNECT",
            &req.target,
            ProxyAuditDecision::DeniedScope,
            None,
            &detail,
        );
        write_error_response(
            &mut client,
            &state,
            403,
            "Forbidden",
            &[],
            &state.redact_text(&detail),
        )
        .await;
        return;
    }

    // Also evaluate CONNECT against root HTTPS URL `https://{host}:{port}/` inside
    // `resolve_and_pin_target` so custom evaluators without a custom `evaluate_connect_target`
    // override still enforce port-pinned and path-restricted UrlPrefix rules fail-closed.
    let url_host = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.clone()
    };
    let connect_root_url = format!("https://{url_host}:{port}/");

    let pinned = match resolve_and_pin_target(&state, &host, port, Some(&connect_root_url)).await {
        Ok(addr) => addr,
        Err(reject) => {
            state.record_audit(
                "CONNECT",
                &req.target,
                reject.decision,
                None,
                &reject.detail,
            );
            let extra = reject
                .retry_after_secs
                .map(|s| vec![("Retry-After", s.to_string())])
                .unwrap_or_default();
            let reason = status_reason(reject.status);
            write_error_response(
                &mut client,
                &state,
                reject.status,
                reason,
                &extra,
                &state.redact_text(&reject.detail),
            )
            .await;
            return;
        }
    };

    let mut upstream =
        match tokio::time::timeout(UPSTREAM_CONNECT_TIMEOUT, TcpStream::connect(pinned)).await {
            Ok(Ok(stream)) => stream,
            Ok(Err(e)) => {
                let detail = format!("upstream connect failed: {e}");
                state.record_audit(
                    "CONNECT",
                    &req.target,
                    ProxyAuditDecision::UpstreamError,
                    Some(pinned),
                    &detail,
                );
                write_error_response(
                    &mut client,
                    &state,
                    502,
                    "Bad Gateway",
                    &[],
                    "upstream connect failed",
                )
                .await;
                return;
            }
            Err(_) => {
                state.record_audit(
                    "CONNECT",
                    &req.target,
                    ProxyAuditDecision::UpstreamError,
                    Some(pinned),
                    "upstream connect timed out",
                );
                write_error_response(
                    &mut client,
                    &state,
                    504,
                    "Gateway Timeout",
                    &[],
                    "upstream connect timed out",
                )
                .await;
                return;
            }
        };

    state.record_audit(
        "CONNECT",
        &req.target,
        ProxyAuditDecision::Allowed,
        Some(pinned),
        "tunnel established to pinned address",
    );

    let connect_write_deadline = tokio::time::Instant::now()
        + state
            .options
            .connect_idle_timeout
            .min(state.options.connect_max_duration);
    if !write_all_bounded(
        &mut client,
        b"HTTP/1.1 200 Connection Established\r\n\r\n",
        connect_write_deadline,
        &state.cancel,
    )
    .await
    {
        return;
    }

    if !req.body_prefix.is_empty()
        && !write_all_bounded(
            &mut upstream,
            &req.body_prefix,
            connect_write_deadline,
            &state.cancel,
        )
        .await
    {
        return;
    }

    copy_tunnel_bounded(
        client,
        upstream,
        state.options.connect_idle_timeout,
        state.options.connect_max_duration,
        &state.cancel,
    )
    .await;
}

async fn copy_tunnel_bounded(
    client: TcpStream,
    upstream: TcpStream,
    idle_timeout: Duration,
    max_duration: Duration,
    cancel: &CancellationToken,
) {
    let max_deadline = tokio::time::Instant::now() + max_duration;
    let (mut cr, mut cw) = client.into_split();
    let (mut ur, mut uw) = upstream.into_split();

    let c_to_u = copy_half_with_idle(&mut cr, &mut uw, idle_timeout, max_deadline, cancel);
    let u_to_c = copy_half_with_idle(&mut ur, &mut cw, idle_timeout, max_deadline, cancel);

    tokio::select! {
        () = cancel.cancelled() => {}
        () = tokio::time::sleep_until(max_deadline) => {}
        _ = async {
            let _ = tokio::join!(c_to_u, u_to_c);
        } => {}
    }
}

async fn copy_half_with_idle(
    reader: &mut tokio::net::tcp::OwnedReadHalf,
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    idle_timeout: Duration,
    max_deadline: tokio::time::Instant,
    cancel: &CancellationToken,
) {
    let mut buf = [0_u8; 8192];
    loop {
        let now = tokio::time::Instant::now();
        if now >= max_deadline {
            break;
        }
        let step_deadline = (now + idle_timeout).min(max_deadline);
        let read_res = tokio::select! {
            () = cancel.cancelled() => break,
            res = tokio::time::timeout_at(step_deadline, reader.read(&mut buf)) => res,
        };
        match read_res {
            Ok(Ok(0)) => {
                shutdown_bounded(writer, step_deadline, cancel).await;
                break;
            }
            Ok(Ok(n)) => {
                if !write_all_bounded(writer, &buf[..n], step_deadline, cancel).await {
                    break;
                }
            }
            Ok(Err(_)) | Err(_) => break,
        }
    }
}

fn check_raw_plain_http_url_hygiene(raw_url: &str) -> Result<(), &'static str> {
    if raw_url.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err("URL contains control bytes or whitespace");
    }
    let pre_query = raw_url.split(['?', '#']).next().unwrap_or(raw_url);
    if pre_query.contains('\\') {
        return Err("URL contains raw backslash");
    }
    let Some((scheme_part, after_scheme)) = pre_query.split_once("://") else {
        return Err("plain proxy forwarding requires http:// absolute-form URL");
    };
    if !scheme_part.eq_ignore_ascii_case("http") {
        return Err("plain proxy forwarding requires http:// scheme");
    }
    let (authority, raw_path) = match after_scheme.find('/') {
        Some(idx) => (&after_scheme[..idx], &after_scheme[idx..]),
        None => (after_scheme, ""),
    };
    if authority.is_empty() || authority.contains('@') || authority.contains('%') {
        return Err("URL authority contains forbidden userinfo or percent-encoding");
    }
    if !raw_path.is_empty() && has_path_evasion_sequence(raw_path) {
        return Err("URL path contains encoded traversal, slash, NUL, or double-slash evasion");
    }
    Ok(())
}

fn has_path_evasion_sequence(path: &str) -> bool {
    if path.contains("//") {
        return true;
    }
    let bytes = path.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let h1 = bytes[i + 1].to_ascii_lowercase();
            let h2 = bytes[i + 2].to_ascii_lowercase();
            if matches!(
                (h1, h2),
                (b'2', b'f') | (b'5', b'c') | (b'0', b'0') | (b'2', b'e')
            ) {
                return true;
            }
        }
    }
    for seg in path.split('/') {
        let base = seg.split(';').next().unwrap_or(seg);
        if base == "." || base == ".." {
            return true;
        }
    }
    false
}

/// Computes a normalized equivalent path for scope-exclusion cross-checking:
/// decodes ASCII percent-encodings, strips `;...` matrix parameters per segment,
/// collapses duplicate slashes, and folds ASCII case to lowercase.
fn canonicalize_path_for_scope_check(raw_path: &str) -> String {
    let bytes = raw_path.as_bytes();
    let mut decoded = String::with_capacity(raw_path.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2])) {
                let b = (hi << 4) | lo;
                if (0x20..=0x7e).contains(&b) {
                    decoded.push(b as char);
                    i += 3;
                    continue;
                }
            }
        }
        if let Some(ch) = raw_path[i..].chars().next() {
            decoded.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    let mut out = String::with_capacity(decoded.len().max(1));
    for seg in decoded.split('/') {
        if seg.is_empty() {
            continue;
        }
        let clean_seg = seg.split(';').next().unwrap_or("");
        if clean_seg.is_empty() {
            continue;
        }
        out.push('/');
        out.push_str(&clean_seg.to_ascii_lowercase());
    }
    if out.is_empty() {
        out.push('/');
    }
    out
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

async fn handle_plain_http_forward(
    mut client: TcpStream,
    req: ParsedProxyRequest,
    state: Arc<ProxyState>,
) {
    if let Err(reason) = check_raw_plain_http_url_hygiene(&req.target) {
        state.record_audit(
            &req.method,
            &req.target,
            ProxyAuditDecision::DeniedMalformed,
            None,
            reason,
        );
        write_error_response(&mut client, &state, 400, "Bad Request", &[], reason).await;
        return;
    }

    let parsed_url = match Url::parse(&req.target) {
        Ok(u) if u.scheme() == "http" && u.username().is_empty() && u.password().is_none() => u,
        _ => {
            state.record_audit(
                &req.method,
                &req.target,
                ProxyAuditDecision::DeniedMalformed,
                None,
                "plain proxy forwarding requires valid http:// absolute-form URL without userinfo",
            );
            write_error_response(
                &mut client,
                &state,
                400,
                "Bad Request",
                &[],
                "invalid proxy request URL",
            )
            .await;
            return;
        }
    };

    if parsed_url.port() == Some(0) || parsed_url.path().contains("//") {
        state.record_audit(
            &req.method,
            &req.target,
            ProxyAuditDecision::DeniedMalformed,
            None,
            "plain proxy forwarding forbids port 0 and double-slash origin paths",
        );
        write_error_response(
            &mut client,
            &state,
            400,
            "Bad Request",
            &[],
            "invalid port or origin path",
        )
        .await;
        return;
    }

    let host = match parsed_url.host() {
        Some(Host::Domain(d)) => d.trim_end_matches('.').to_ascii_lowercase(),
        Some(Host::Ipv4(v4)) => v4.to_string(),
        Some(Host::Ipv6(v6)) => v6.to_string(),
        None => {
            write_error_response(&mut client, &state, 400, "Bad Request", &[], "missing host")
                .await;
            return;
        }
    };
    let port = parsed_url.port().unwrap_or(80);

    // Reject multiple Host headers or Host-header / absolute-URL authority mismatch smuggling.
    let host_headers: Vec<&str> = req
        .headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("host"))
        .map(|(_, v)| v.as_str())
        .collect();
    if host_headers.len() > 1 {
        state.record_audit(
            &req.method,
            &req.target,
            ProxyAuditDecision::DeniedMalformed,
            None,
            "duplicate Host headers rejected",
        );
        write_error_response(
            &mut client,
            &state,
            400,
            "Bad Request",
            &[],
            "duplicate Host headers",
        )
        .await;
        return;
    }
    if let Some(&client_host_val) = host_headers.first() {
        let Some((normalized_client_host, client_port)) = parse_host_header(client_host_val) else {
            write_error_response(
                &mut client,
                &state,
                400,
                "Bad Request",
                &[],
                "invalid Host header",
            )
            .await;
            return;
        };
        if normalized_client_host != host || client_port.is_some_and(|p| p != port) {
            state.record_audit(
                &req.method,
                &req.target,
                ProxyAuditDecision::DeniedMalformed,
                None,
                "Host header does not match request-target authority",
            );
            write_error_response(
                &mut client,
                &state,
                400,
                "Bad Request",
                &[],
                "Host header mismatch",
            )
            .await;
            return;
        }
    }

    // Reject conflicting Content-Length / Transfer-Encoding smuggling.
    let content_lengths: Vec<&str> = req
        .headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .map(|(_, v)| v.as_str())
        .collect();
    let has_te = req
        .headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("transfer-encoding"));
    if has_te || content_lengths.len() > 1 {
        write_error_response(
            &mut client,
            &state,
            400,
            "Bad Request",
            &[],
            "Transfer-Encoding and duplicate Content-Length rejected",
        )
        .await;
        return;
    }

    let has_content_length = !content_lengths.is_empty();
    let expected_body_len: usize = match content_lengths.first() {
        Some(val) => {
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                state.record_audit(
                    &req.method,
                    &req.target,
                    ProxyAuditDecision::DeniedMalformed,
                    None,
                    "non-digit Content-Length rejected",
                );
                write_error_response(
                    &mut client,
                    &state,
                    400,
                    "Bad Request",
                    &[],
                    "invalid Content-Length",
                )
                .await;
                return;
            }
            match val.parse::<usize>() {
                Ok(n) if n <= MAX_FORWARD_BODY_BYTES => n,
                _ => {
                    write_error_response(
                        &mut client,
                        &state,
                        413,
                        "Payload Too Large",
                        &[],
                        "invalid or oversized Content-Length",
                    )
                    .await;
                    return;
                }
            }
        }
        None => 0,
    };

    // Defense-in-depth URL-prefix exclusion bypass prevention:
    // Also evaluate canonicalized (percent-decoded, matrix-param-stripped, case-folded) path
    // AND scheme-agnostic https:// exclusion parity before dialing.
    let host_for_hdr = format_host_for_header(&parsed_url);
    let canonical_path = canonicalize_path_for_scope_check(parsed_url.path());
    if canonical_path != parsed_url.path() {
        let canonical_url = if port == 80 {
            format!("http://{host_for_hdr}{canonical_path}")
        } else {
            format!("http://{host_for_hdr}:{port}{canonical_path}")
        };
        if let ScopeDecision::Deny { reason } = state
            .scope
            .evaluate(&ScopeCandidate::Url { url: canonical_url }, state.action)
        {
            let detail = format!("canonicalized path denied by scope: {reason}");
            state.record_audit(
                &req.method,
                &req.target,
                ProxyAuditDecision::DeniedScope,
                None,
                &detail,
            );
            write_error_response(
                &mut client,
                &state,
                403,
                "Forbidden",
                &[],
                &state.redact_text(&detail),
            )
            .await;
            return;
        }
    }
    // Check scheme-agnostic exclusion (e.g. `exclude: https://api.example.com/admin` MUST block
    // plaintext downgrade `http://api.example.com/admin`).
    let https_equiv_url = if port == 80 || port == 443 {
        format!("https://{host_for_hdr}{canonical_path}")
    } else {
        format!("https://{host_for_hdr}:{port}{canonical_path}")
    };
    if let ScopeDecision::Deny {
        reason: reason @ ScopeDenyReason::ExplicitlyExcluded { .. },
    } = state.scope.evaluate(
        &ScopeCandidate::Url {
            url: https_equiv_url,
        },
        state.action,
    ) {
        let detail = format!("protocol-downgrade exclusion blocked: {reason}");
        state.record_audit(
            &req.method,
            &req.target,
            ProxyAuditDecision::DeniedScope,
            None,
            &detail,
        );
        write_error_response(
            &mut client,
            &state,
            403,
            "Forbidden",
            &[],
            &state.redact_text(&detail),
        )
        .await;
        return;
    }

    let pinned = match resolve_and_pin_target(&state, &host, port, Some(parsed_url.as_str())).await
    {
        Ok(addr) => addr,
        Err(reject) => {
            state.record_audit(
                &req.method,
                &req.target,
                reject.decision,
                None,
                &reject.detail,
            );
            let extra = reject
                .retry_after_secs
                .map(|s| vec![("Retry-After", s.to_string())])
                .unwrap_or_default();
            write_error_response(
                &mut client,
                &state,
                reject.status,
                status_reason(reject.status),
                &extra,
                &state.redact_text(&reject.detail),
            )
            .await;
            return;
        }
    };

    // Read full bounded request body under a SINGLE total deadline (anti-slowloris) using a
    // stack-allocated 8 KiB buffer to eliminate per-iteration heap churn.
    let mut body = req.body_prefix;
    if body.len() > expected_body_len {
        body.truncate(expected_body_len);
    }
    let body_deadline = tokio::time::Instant::now() + state.options.body_read_timeout;
    let mut chunk = [0_u8; 8192];
    while body.len() < expected_body_len {
        let to_read = (expected_body_len - body.len()).min(chunk.len());
        match tokio::time::timeout_at(body_deadline, client.read(&mut chunk[..to_read])).await {
            Ok(Ok(0)) | Ok(Err(_)) => {
                write_error_response(
                    &mut client,
                    &state,
                    400,
                    "Bad Request",
                    &[],
                    "incomplete body",
                )
                .await;
                return;
            }
            Err(_) => {
                write_error_response(
                    &mut client,
                    &state,
                    408,
                    "Request Timeout",
                    &[],
                    "body read timeout",
                )
                .await;
                return;
            }
            Ok(Ok(n)) => body.extend_from_slice(&chunk[..n]),
        }
    }

    // Collect hop-by-hop header names declared via Connection header in O(1)-lookup HashSet.
    let mut connection_tokens: HashSet<String> = HashSet::new();
    for (k, v) in &req.headers {
        if k.eq_ignore_ascii_case("connection") {
            for tok in v.split(',') {
                let t = tok.trim().to_ascii_lowercase();
                if !t.is_empty() {
                    connection_tokens.insert(t);
                }
            }
        }
    }

    // Build canonical origin-form HTTP/1.1 request in a single pre-sized buffer (zero
    // per-header `format!` heap allocations), ALWAYS stripping Proxy-Authorization & hop-by-hop headers.
    let mut upstream_req = String::with_capacity(256 + req.headers.len() * 48);
    upstream_req.push_str(&req.method);
    upstream_req.push(' ');
    upstream_req.push_str(parsed_url.path());
    if let Some(q) = parsed_url.query() {
        upstream_req.push('?');
        upstream_req.push_str(q);
    }
    upstream_req.push_str(" HTTP/1.1\r\nHost: ");
    upstream_req.push_str(&host_for_hdr);
    if port != 80 {
        let _ = write!(upstream_req, ":{port}");
    }
    upstream_req.push_str("\r\n");

    let mut injected_keys_lower: HashSet<String> = HashSet::new();
    for (k, v) in &state.required_headers {
        upstream_req.push_str(k);
        upstream_req.push_str(": ");
        upstream_req.push_str(v);
        upstream_req.push_str("\r\n");
        injected_keys_lower.insert(k.to_ascii_lowercase());
    }

    for (k, v) in &req.headers {
        let lower = k.to_ascii_lowercase();
        if is_stripped_proxy_header(&lower)
            || lower == "host"
            || lower == "content-length"
            || connection_tokens.contains(&lower)
            || injected_keys_lower.contains(&lower)
        {
            continue;
        }
        upstream_req.push_str(k);
        upstream_req.push_str(": ");
        upstream_req.push_str(v);
        upstream_req.push_str("\r\n");
    }
    // Always emit canonical Content-Length when a body or explicit Content-Length was present,
    // so `Connection: content-length` can never cause request-framing desync upstream.
    if has_content_length || !body.is_empty() {
        let _ = write!(upstream_req, "Content-Length: {}\r\n", body.len());
    }
    upstream_req.push_str("Connection: close\r\n\r\n");

    let mut upstream =
        match tokio::time::timeout(UPSTREAM_CONNECT_TIMEOUT, TcpStream::connect(pinned)).await {
            Ok(Ok(stream)) => stream,
            Ok(Err(e)) => {
                state.record_audit(
                    &req.method,
                    &req.target,
                    ProxyAuditDecision::UpstreamError,
                    Some(pinned),
                    &format!("upstream connect failed: {e}"),
                );
                write_error_response(
                    &mut client,
                    &state,
                    502,
                    "Bad Gateway",
                    &[],
                    "upstream connect failed",
                )
                .await;
                return;
            }
            Err(_) => {
                state.record_audit(
                    &req.method,
                    &req.target,
                    ProxyAuditDecision::UpstreamError,
                    Some(pinned),
                    "upstream connect timed out",
                );
                write_error_response(
                    &mut client,
                    &state,
                    504,
                    "Gateway Timeout",
                    &[],
                    "upstream connect timed out",
                )
                .await;
                return;
            }
        };

    let req_write_deadline = tokio::time::Instant::now()
        + state
            .options
            .upstream_read_timeout
            .min(state.options.upstream_total_timeout);
    if !write_all_bounded(
        &mut upstream,
        upstream_req.as_bytes(),
        req_write_deadline,
        &state.cancel,
    )
    .await
        || (!body.is_empty()
            && !write_all_bounded(&mut upstream, &body, req_write_deadline, &state.cancel).await)
    {
        state.record_audit(
            &req.method,
            &req.target,
            ProxyAuditDecision::UpstreamError,
            Some(pinned),
            "failed writing request to upstream",
        );
        write_error_response(
            &mut client,
            &state,
            502,
            "Bad Gateway",
            &[],
            "upstream write failed",
        )
        .await;
        return;
    }

    state.record_audit(
        &req.method,
        &req.target,
        ProxyAuditDecision::Allowed,
        Some(pinned),
        "forwarded plain HTTP request to pinned address (Proxy-Authorization stripped)",
    );

    // Peek upstream response head to feed respectful adaptive backoff on 429/503 + Retry-After,
    // then stream the full upstream response transparently under idle + total timeouts.
    let mut resp_head_buf = Vec::with_capacity(2048);
    let mut tmp = [0_u8; 4096];
    let mut parsed_status = false;
    let mut sent_any_bytes = false;
    let total_deadline = tokio::time::Instant::now() + state.options.upstream_total_timeout;
    loop {
        let now = tokio::time::Instant::now();
        if now >= total_deadline {
            if !sent_any_bytes {
                write_error_response(
                    &mut client,
                    &state,
                    504,
                    "Gateway Timeout",
                    &[],
                    "upstream response timed out",
                )
                .await;
            }
            break;
        }
        let step_deadline = (now + state.options.upstream_read_timeout).min(total_deadline);
        tokio::select! {
            () = state.cancel.cancelled() => break,
            read_res = tokio::time::timeout_at(step_deadline, upstream.read(&mut tmp)) => {
                match read_res {
                    Ok(Ok(0)) => break,
                    Ok(Ok(n)) => {
                        if !parsed_status && resp_head_buf.len() < 8192 {
                            resp_head_buf.extend_from_slice(&tmp[..n]);
                            if let Some(end) = find_header_terminator(&resp_head_buf) {
                                observe_upstream_backoff(
                                    &state,
                                    &host,
                                    &resp_head_buf[..end],
                                );
                                parsed_status = true;
                            }
                        }
                        if !write_all_bounded(
                            &mut client,
                            &tmp[..n],
                            step_deadline,
                            &state.cancel,
                        )
                        .await
                        {
                            break;
                        }
                        sent_any_bytes = true;
                    }
                    Ok(Err(_)) => break,
                    Err(_) => {
                        state.record_audit(
                            &req.method,
                            &req.target,
                            ProxyAuditDecision::UpstreamError,
                            Some(pinned),
                            "upstream response read timed out",
                        );
                        if !sent_any_bytes {
                            write_error_response(
                                &mut client,
                                &state,
                                504,
                                "Gateway Timeout",
                                &[],
                                "upstream response timed out",
                            )
                            .await;
                        }
                        break;
                    }
                }
            }
        }
    }
    let shutdown_deadline =
        tokio::time::Instant::now() + state.options.upstream_read_timeout.min(ERROR_WRITE_TIMEOUT);
    shutdown_bounded(&mut client, shutdown_deadline, &state.cancel).await;
}

fn observe_upstream_backoff(state: &ProxyState, host: &str, head_bytes: &[u8]) {
    let Ok(head_str) = std::str::from_utf8(head_bytes) else {
        return;
    };
    let mut lines = head_str.split("\r\n");
    let Some(status_line) = lines.next() else {
        return;
    };
    let status_code = status_line
        .split_ascii_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok());
    let Some(code) = status_code else {
        return;
    };
    let mut retry_after: Option<&str> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("retry-after") {
                retry_after = Some(v.trim());
                break;
            }
        }
    }
    let _ = state
        .rate_controller
        .backoff
        .record_response(host, code, retry_after);
}

fn is_stripped_proxy_header(lower_name: &str) -> bool {
    matches!(
        lower_name,
        "proxy-authorization"
            | "proxy-authenticate"
            | "proxy-connection"
            | "connection"
            | "keep-alive"
            | "te"
            | "trailer"
            | "upgrade"
    )
}

fn format_host_for_header(url: &Url) -> String {
    match url.host() {
        Some(Host::Ipv6(v6)) => format!("[{v6}]"),
        Some(Host::Ipv4(v4)) => v4.to_string(),
        Some(Host::Domain(d)) => d.trim_end_matches('.').to_ascii_lowercase(),
        None => String::new(),
    }
}

fn parse_host_header(host_header: &str) -> Option<(String, Option<u16>)> {
    let trimmed = host_header.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix('[') {
        let (ip_part, tail) = rest.split_once(']')?;
        let v6 = ip_part.parse::<Ipv6Addr>().ok()?;
        let canonical = v6.to_string();
        if tail.is_empty() {
            return Some((canonical, None));
        }
        let port = parse_strict_port(tail.strip_prefix(':')?)?;
        return Some((canonical, Some(port)));
    }
    if let Some((h, port_str)) = trimmed.rsplit_once(':') {
        let port = parse_strict_port(port_str)?;
        if h.is_empty() || h.contains(':') {
            return None;
        }
        let norm = normalize_host_idna_strict(h)?;
        return Some((norm, Some(port)));
    }
    let norm = normalize_host_idna_strict(trimmed)?;
    Some((norm, None))
}

const fn status_reason(status: u16) -> &'static str {
    match status {
        400 => "Bad Request",
        403 => "Forbidden",
        407 => "Proxy Authentication Required",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Error",
    }
}

#[cfg(test)]
mod tests {
    use std::net::Ipv4Addr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::gcra::{BackoffConfig, BackoffController, DualGcraLimiter, GcraQuota};

    struct TestScope {
        allowed_hosts: Vec<String>,
        excluded_ips: Vec<IpAddr>,
        allow_loopback: bool,
    }

    impl ScopeEvaluator for TestScope {
        fn evaluate(&self, candidate: &ScopeCandidate, _action: ScopeAction) -> ScopeDecision {
            let host = match candidate {
                ScopeCandidate::Host { host } => host.clone(),
                ScopeCandidate::Url { url } => Url::parse(url)
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_owned))
                    .unwrap_or_default(),
                ScopeCandidate::Ip { ip } => ip.to_string(),
                ScopeCandidate::SourceRepo { .. } => String::new(),
            };
            if self.allowed_hosts.iter().any(|h| h == &host) {
                ScopeDecision::Allow {
                    program_id: "h1:demo".into(),
                    rule_id: "r1".into(),
                    eligible_for_bounty: true,
                }
            } else {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                }
            }
        }

        fn evaluate_ip(&self, ip: IpAddr, _action: ScopeAction) -> ScopeDecision {
            if self.excluded_ips.contains(&ip) {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::ExplicitlyExcluded {
                        rule_id: "ex-ip".into(),
                    },
                }
            } else {
                ScopeDecision::Allow {
                    program_id: "h1:demo".into(),
                    rule_id: "r1".into(),
                    eligible_for_bounty: true,
                }
            }
        }

        fn evaluate_cname_chain(&self, _cnames: &[String], _action: ScopeAction) -> ScopeDecision {
            ScopeDecision::Allow {
                program_id: "h1:demo".into(),
                rule_id: "r1".into(),
                eligible_for_bounty: true,
            }
        }

        fn allow_loopback_sim(&self) -> bool {
            self.allow_loopback
        }
    }

    /// Mock resolver that simulates DNS rebinding / mixed RRsets and counts lookups to prove
    /// single-lookup pinned dialing.
    struct SequenceDnsResolver {
        responses: Mutex<Vec<Vec<IpAddr>>>,
        lookup_count: AtomicUsize,
    }

    impl SequenceDnsResolver {
        fn new(responses: Vec<Vec<IpAddr>>) -> Self {
            Self {
                responses: Mutex::new(responses),
                lookup_count: AtomicUsize::new(0),
            }
        }

        fn lookups(&self) -> usize {
            self.lookup_count.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl ProxyDnsResolver for SequenceDnsResolver {
        async fn resolve(&self, _host: &str, _port: u16) -> std::io::Result<Vec<IpAddr>> {
            self.lookup_count.fetch_add(1, Ordering::SeqCst);
            let mut guard = self.responses.lock();
            if guard.is_empty() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "no mock DNS response",
                ));
            }
            Ok(guard.remove(0))
        }
    }

    async fn send_raw_http(addr: SocketAddr, request: &str) -> String {
        let mut sock = TcpStream::connect(addr).await.expect("connect proxy");
        sock.write_all(request.as_bytes()).await.expect("write");
        let mut out = Vec::new();
        let _ = sock.read_to_end(&mut out).await;
        String::from_utf8_lossy(&out).into_owned()
    }

    #[tokio::test]
    async fn proxy_enforces_auth_strips_proxy_authorization_and_blocks_dns_rebinding() {
        // 1. Start a live local echo/capture upstream server to verify Proxy-Authorization stripping
        //    AND live CONNECT tunneling over pinned SocketAddr.
        let upstream_listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind upstream");
        let upstream_port = upstream_listener.local_addr().expect("addr").port();
        let captured_upstream_req = Arc::new(Mutex::new(String::new()));
        let captured_clone = Arc::clone(&captured_upstream_req);

        let upstream_task = tokio::spawn(async move {
            // Connection 1: plain HTTP forwarded request
            if let Ok((mut sock, _)) = upstream_listener.accept().await {
                let mut buf = [0_u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                *captured_clone.lock() = String::from_utf8_lossy(&buf[..n]).into_owned();
                let _ = sock
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello")
                    .await;
            }
            // Connection 2: CONNECT tunneled stream
            if let Ok((mut sock, _)) = upstream_listener.accept().await {
                let mut buf = [0_u8; 64];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let _ = sock.write_all(&buf[..n]).await;
            }
        });

        // Resolver sequence:
        // Lookup 1 (plain HTTP): returns 127.0.0.1 (allowed in sim mode) -> succeeds & strips auth!
        // Lookup 2 (CONNECT rebinding attack #1): mixed RRset [127.0.0.1, 169.254.169.254] -> BLOCKED 403!
        // Lookup 3 (CONNECT rebinding attack #2): RFC1918 10.0.0.1 -> BLOCKED 403!
        // Lookup 4 (CONNECT legitimate): returns 127.0.0.1 (single lookup, pinned dial) -> 200 tunnel!
        let resolver = Arc::new(SequenceDnsResolver::new(vec![
            vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
            vec![
                IpAddr::V4(Ipv4Addr::LOCALHOST),
                IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)),
            ],
            vec![IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1))],
            vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
        ]));

        let mut policy = ProgramPolicy::default();
        policy
            .required_headers
            .insert("X-Researcher-Id".into(), "lodestone-audit".into());

        let scope = Arc::new(TestScope {
            allowed_hosts: vec![
                "target.example.test".into(),
                "body-timeout.example.test".into(),
            ],
            excluded_ips: Vec::new(),
            allow_loopback: true,
        });

        let rate_controller = Arc::new(EgressRateController::new(
            DualGcraLimiter::new(GcraQuota::new(50.0, 20), GcraQuota::new(50.0, 20), None),
            BackoffController::new(BackoffConfig::default()),
        ));

        let cancel = CancellationToken::new();
        let proxy = ScopeEgressProxy::start_with_options(
            ProxyConfig {
                program_id: "h1:demo".into(),
                action: ScopeAction::ActiveSafe,
                policy,
                scope,
                rate_controller,
                dns_resolver: resolver.clone(),
                allow_loopback_sim: true,
            },
            ProxyRuntimeOptions::default().with_extra_connect_ports([upstream_port]),
            cancel.clone(),
        )
        .await
        .expect("start proxy");

        let auth = proxy.proxy_authorization_header();

        // A. Missing or wrong Proxy-Authorization => 407 Proxy Authentication Required.
        let unauth_resp = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://target.example.test:{upstream_port}/v1 HTTP/1.1\r\n\
                 Host: target.example.test:{upstream_port}\r\n\r\n"
            ),
        )
        .await;
        assert!(unauth_resp.starts_with("HTTP/1.1 407"));
        assert_eq!(resolver.lookups(), 0);

        let bad_auth_resp = send_raw_http(
            proxy.local_addr(),
            &format!(
                "CONNECT target.example.test:{upstream_port} HTTP/1.1\r\n\
                 Host: target.example.test:{upstream_port}\r\n\
                 Proxy-Authorization: Basic d3Jvbmc6d3Jvbmc=\r\n\r\n"
            ),
        )
        .await;
        assert!(bad_auth_resp.starts_with("HTTP/1.1 407"));
        assert_eq!(resolver.lookups(), 0);

        // B. Out-of-scope host => 403 Forbidden before DNS lookup!
        let oos_resp = send_raw_http(
            proxy.local_addr(),
            &format!(
                "CONNECT evil.outofscope.test:443 HTTP/1.1\r\n\
                 Host: evil.outofscope.test:443\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(oos_resp.starts_with("HTTP/1.1 403"));
        assert_eq!(resolver.lookups(), 0);

        // C. Valid plain HTTP forwarding => Proxy-Authorization MUST be stripped upstream!
        let plain_resp = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://target.example.test:{upstream_port}/hello?x=1 HTTP/1.1\r\n\
                 Host: target.example.test:{upstream_port}\r\n\
                 Proxy-Authorization: {}\r\n\
                 Proxy-Connection: keep-alive\r\n\
                 X-Custom: ok\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(plain_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(plain_resp.ends_with("hello"));
        assert_eq!(resolver.lookups(), 1);

        let seen_upstream = captured_upstream_req.lock().clone();
        assert!(seen_upstream.starts_with("GET /hello?x=1 HTTP/1.1\r\n"));
        assert!(
            !seen_upstream
                .to_ascii_lowercase()
                .contains("proxy-authorization"),
            "Proxy-Authorization leaked upstream: {seen_upstream}"
        );
        assert!(
            !seen_upstream.contains(auth.as_str()),
            "raw proxy credential leaked upstream"
        );
        assert!(seen_upstream.contains("X-Researcher-Id: lodestone-audit\r\n"));
        assert!(seen_upstream.contains("X-Custom: ok\r\n"));

        // D. Live CONNECT DNS-rebinding mixed RRset (contains 169.254.169.254) => 403 Forbidden!
        let rebind_mixed = send_raw_http(
            proxy.local_addr(),
            &format!(
                "CONNECT target.example.test:{upstream_port} HTTP/1.1\r\n\
                 Host: target.example.test:{upstream_port}\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(rebind_mixed.starts_with("HTTP/1.1 403"));
        assert_eq!(resolver.lookups(), 2);

        // E. Live CONNECT DNS-rebinding to RFC 1918 10.0.0.1 => 403 Forbidden!
        let rebind_private = send_raw_http(
            proxy.local_addr(),
            &format!(
                "CONNECT target.example.test:{upstream_port} HTTP/1.1\r\n\
                 Host: target.example.test:{upstream_port}\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(rebind_private.starts_with("HTTP/1.1 403"));
        assert_eq!(resolver.lookups(), 3);

        // F. Legitimate CONNECT tunnel => single lookup (4 total), pinned dial, echoes payload.
        let mut tunnel = TcpStream::connect(proxy.local_addr())
            .await
            .expect("connect tunnel");
        let connect_req = format!(
            "CONNECT target.example.test:{upstream_port} HTTP/1.1\r\n\
             Host: target.example.test:{upstream_port}\r\n\
             Proxy-Authorization: {}\r\n\r\n",
            auth.as_str()
        );
        tunnel
            .write_all(connect_req.as_bytes())
            .await
            .expect("send connect");
        let mut resp_buf = [0_u8; 64];
        let n = tunnel.read(&mut resp_buf).await.expect("read 200");
        let status_head = std::str::from_utf8(&resp_buf[..n]).expect("utf8");
        assert!(status_head.starts_with("HTTP/1.1 200 Connection Established"));
        assert_eq!(resolver.lookups(), 4);

        tunnel
            .write_all(b"PING-TUNNEL")
            .await
            .expect("send tunnel bytes");
        let mut echo_buf = [0_u8; 32];
        let en = tunnel.read(&mut echo_buf).await.expect("read echo");
        assert_eq!(&echo_buf[..en], b"PING-TUNNEL");
        drop(tunnel);

        // G. Verify audit events NEVER contain the proxy token or raw Basic header.
        let raw_token_url = proxy.proxy_url();
        let events = proxy.audit_events();
        assert!(events.len() >= 6);
        for ev in &events {
            assert!(!ev.target.contains(auth.as_str()));
            assert!(!ev.detail.contains(auth.as_str()));
            assert!(!ev.detail.contains(raw_token_url.as_str()));
        }

        proxy.shutdown().await;
        upstream_task.await.expect("upstream task");
    }

    #[tokio::test]
    async fn proxy_enforces_gcra_429_retry_after_and_rejects_host_smuggling() {
        let resolver = Arc::new(SequenceDnsResolver::new(vec![
            vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
            vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
        ]));
        let scope = Arc::new(TestScope {
            allowed_hosts: vec![
                "target.example.test".into(),
                "body-timeout.example.test".into(),
            ],
            excluded_ips: Vec::new(),
            allow_loopback: true,
        });
        // Strict 0.2 RPS (5s spacing, burst 1) so the 2nd immediate request gets 429 + Retry-After >= 4.
        let rate_controller = Arc::new(EgressRateController::new(
            DualGcraLimiter::new(GcraQuota::new(0.2, 1), GcraQuota::new(0.2, 1), None),
            BackoffController::new(BackoffConfig::default()),
        ));

        let upstream = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = upstream.local_addr().expect("addr").port();
        let upstream_task = tokio::spawn(async move {
            if let Ok((mut sock, _)) = upstream.accept().await {
                let mut buf = [0_u8; 1024];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                    .await;
            }
        });

        let proxy = ScopeEgressProxy::start(
            ProxyConfig {
                program_id: "h1:demo".into(),
                action: ScopeAction::ActiveSafe,
                policy: ProgramPolicy::default(),
                scope,
                rate_controller,
                dns_resolver: resolver,
                allow_loopback_sim: true,
            },
            CancellationToken::new(),
        )
        .await
        .expect("start proxy");
        let auth = proxy.proxy_authorization_header();

        // Duplicate Host headers rejected with 400.
        let smuggle = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://target.example.test:{port}/ok HTTP/1.1\r\n\
                 Host: target.example.test:{port}\r\n\
                 Host: evil.example.test\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(smuggle.starts_with("HTTP/1.1 400"));

        // Request 1 succeeds (200 OK).
        let ok_resp = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://target.example.test:{port}/ok HTTP/1.1\r\n\
                 Host: target.example.test:{port}\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(ok_resp.starts_with("HTTP/1.1 200 OK"));

        // Request 2 immediately hits GCRA => 429 with non-1 Retry-After header.
        let throttled = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://target.example.test:{port}/ok HTTP/1.1\r\n\
                 Host: target.example.test:{port}\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(throttled.starts_with("HTTP/1.1 429"));
        assert!(
            throttled.contains("Retry-After: 4") || throttled.contains("Retry-After: 5"),
            "expected multi-second Retry-After header, got: {throttled}"
        );

        proxy.shutdown().await;
        upstream_task.await.expect("upstream");
    }

    #[tokio::test]
    async fn proxy_rejects_signed_content_length_and_prevents_connection_cl_stripping() {
        let upstream = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = upstream.local_addr().expect("addr").port();
        let captured = Arc::new(Mutex::new(String::new()));
        let captured_clone = Arc::clone(&captured);
        let upstream_task = tokio::spawn(async move {
            if let Ok((mut sock, _)) = upstream.accept().await {
                let mut buf = [0_u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                *captured_clone.lock() = String::from_utf8_lossy(&buf[..n]).into_owned();
                let _ = sock
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                    .await;
            }
        });

        let resolver = Arc::new(SequenceDnsResolver::new(vec![vec![IpAddr::V4(
            Ipv4Addr::LOCALHOST,
        )]]));
        let scope = Arc::new(TestScope {
            allowed_hosts: vec![
                "target.example.test".into(),
                "body-timeout.example.test".into(),
            ],
            excluded_ips: Vec::new(),
            allow_loopback: true,
        });
        let rate_controller = Arc::new(EgressRateController::new(
            DualGcraLimiter::new(GcraQuota::new(50.0, 20), GcraQuota::new(50.0, 20), None),
            BackoffController::new(BackoffConfig::default()),
        ));

        let proxy = ScopeEgressProxy::start(
            ProxyConfig {
                program_id: "h1:demo".into(),
                action: ScopeAction::ActiveSafe,
                policy: ProgramPolicy::default(),
                scope,
                rate_controller,
                dns_resolver: resolver,
                allow_loopback_sim: true,
            },
            CancellationToken::new(),
        )
        .await
        .expect("start proxy");
        let auth = proxy.proxy_authorization_header();

        // 1. Signed `Content-Length: +5` MUST be rejected with 400 Bad Request.
        let bad_cl = send_raw_http(
            proxy.local_addr(),
            &format!(
                "POST http://target.example.test:{port}/submit HTTP/1.1\r\n\
                 Host: target.example.test:{port}\r\n\
                 Proxy-Authorization: {}\r\n\
                 Content-Length: +5\r\n\r\nhello",
                auth.as_str()
            ),
        )
        .await;
        assert!(bad_cl.starts_with("HTTP/1.1 400"));

        // 2. `Connection: content-length` with a body MUST still preserve canonical `Content-Length: 11`
        //    upstream (preventing HTTP framing desync) while stripping Proxy-Authorization.
        let ok_post = send_raw_http(
            proxy.local_addr(),
            &format!(
                "POST http://target.example.test:{port}/submit HTTP/1.1\r\n\
                 Host: target.example.test:{port}\r\n\
                 Proxy-Authorization: {}\r\n\
                 Connection: content-length\r\n\
                 Content-Length: 11\r\n\r\nhello-world",
                auth.as_str()
            ),
        )
        .await;
        assert!(ok_post.starts_with("HTTP/1.1 200 OK"));

        let seen = captured.lock().clone();
        assert!(
            seen.contains("Content-Length: 11\r\n"),
            "canonical Content-Length missing upstream: {seen}"
        );
        assert!(seen.ends_with("hello-world"));
        assert!(!seen.to_ascii_lowercase().contains("proxy-authorization"));

        proxy.shutdown().await;
        upstream_task.await.expect("upstream");
    }

    struct UrlRuleScope {
        allow_root_ports: Vec<(String, u16)>,
        excluded_url_prefixes: Vec<String>,
        excluded_cnames: Vec<String>,
        allow_loopback: bool,
    }

    impl ScopeEvaluator for UrlRuleScope {
        fn evaluate(&self, candidate: &ScopeCandidate, _action: ScopeAction) -> ScopeDecision {
            match candidate {
                ScopeCandidate::Url { url } => {
                    for ex in &self.excluded_url_prefixes {
                        if url.starts_with(ex) {
                            return ScopeDecision::Deny {
                                reason: ScopeDenyReason::ExplicitlyExcluded {
                                    rule_id: "ex-url".into(),
                                },
                            };
                        }
                    }
                    let Ok(parsed) = Url::parse(url) else {
                        return ScopeDecision::Deny {
                            reason: ScopeDenyReason::NotInScope,
                        };
                    };
                    let host = match parsed.host() {
                        Some(Host::Domain(d)) => d.trim_end_matches('.').to_ascii_lowercase(),
                        Some(Host::Ipv4(v4)) => v4.to_string(),
                        Some(Host::Ipv6(v6)) => v6.to_string(),
                        None => {
                            return ScopeDecision::Deny {
                                reason: ScopeDenyReason::NotInScope,
                            }
                        }
                    };
                    let port = parsed.port_or_known_default().unwrap_or(0);
                    if self
                        .allow_root_ports
                        .iter()
                        .any(|(h, p)| h == &host && *p == port)
                    {
                        ScopeDecision::Allow {
                            program_id: "h1:demo".into(),
                            rule_id: "inc-url".into(),
                            eligible_for_bounty: true,
                        }
                    } else {
                        ScopeDecision::Deny {
                            reason: ScopeDenyReason::NotInScope,
                        }
                    }
                }
                ScopeCandidate::Host { host } => {
                    if self.allow_root_ports.iter().any(|(h, _)| h == host) {
                        ScopeDecision::Allow {
                            program_id: "h1:demo".into(),
                            rule_id: "inc-host".into(),
                            eligible_for_bounty: true,
                        }
                    } else {
                        ScopeDecision::Deny {
                            reason: ScopeDenyReason::NotInScope,
                        }
                    }
                }
                ScopeCandidate::Ip { ip } => {
                    let s = ip.to_string();
                    if self.allow_root_ports.iter().any(|(h, _)| h == &s) {
                        ScopeDecision::Allow {
                            program_id: "h1:demo".into(),
                            rule_id: "inc-ip".into(),
                            eligible_for_bounty: true,
                        }
                    } else {
                        ScopeDecision::Deny {
                            reason: ScopeDenyReason::NotInScope,
                        }
                    }
                }
                ScopeCandidate::SourceRepo { .. } => ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                },
            }
        }

        fn evaluate_ip(&self, _ip: IpAddr, _action: ScopeAction) -> ScopeDecision {
            ScopeDecision::Allow {
                program_id: "h1:demo".into(),
                rule_id: "inc-ip".into(),
                eligible_for_bounty: true,
            }
        }

        fn evaluate_cname_chain(&self, cnames: &[String], _action: ScopeAction) -> ScopeDecision {
            for hop in cnames {
                if self.excluded_cnames.iter().any(|e| e == hop) {
                    return ScopeDecision::Deny {
                        reason: ScopeDenyReason::ExplicitlyExcluded {
                            rule_id: "ex-cname".into(),
                        },
                    };
                }
            }
            ScopeDecision::Allow {
                program_id: "h1:demo".into(),
                rule_id: "inc-cname".into(),
                eligible_for_bounty: true,
            }
        }

        fn allow_loopback_sim(&self) -> bool {
            self.allow_loopback
        }
    }

    struct CnameMockResolver {
        ips: Vec<IpAddr>,
        cnames: Vec<String>,
    }

    #[async_trait]
    impl ProxyDnsResolver for CnameMockResolver {
        async fn resolve(&self, _host: &str, _port: u16) -> std::io::Result<Vec<IpAddr>> {
            Ok(self.ips.clone())
        }

        async fn resolve_with_cnames(
            &self,
            _host: &str,
            _port: u16,
        ) -> std::io::Result<(Vec<IpAddr>, Vec<String>)> {
            Ok((self.ips.clone(), self.cnames.clone()))
        }
    }

    #[tokio::test]
    async fn proxy_connect_blocks_arbitrary_ports_path_restricted_prefixes_and_path_exclusions() {
        // Program strictly scoped to `https://api.example.test:8443/v2` + whole-host `admin-ex.example.test`
        // with path-specific exclusion `https://admin-ex.example.test/admin`.
        let program = ProgramRecord {
            program_id: "h1:strict".into(),
            platform: lodestone_core::Platform::HackerOne,
            name: "Strict".into(),
            url: "https://hackerone.com/strict".into(),
            active: true,
            offers_bounty: true,
            managed: true,
            policy: ProgramPolicy::default(),
            payout_table: lodestone_core::PayoutTable::default(),
            includes: vec![
                lodestone_core::ScopeRule {
                    rule_id: "inc-v2".into(),
                    raw_identifier: "https://api.example.test:8443/v2".into(),
                    kind: AssetKind::UrlPrefix {
                        scheme: Some("https".into()),
                        host: "api.example.test".into(),
                        port: Some(8443),
                        path_prefix: "/v2".into(),
                    },
                    canonical: "https://api.example.test:8443/v2".into(),
                    is_exclusion: false,
                    eligible_for_bounty: true,
                    eligible_for_submission: true,
                    max_severity: None,
                    instruction: None,
                },
                lodestone_core::ScopeRule {
                    rule_id: "inc-admin-ex".into(),
                    raw_identifier: "admin-ex.example.test".into(),
                    kind: AssetKind::ApexDomain {
                        domain: "admin-ex.example.test".into(),
                    },
                    canonical: "admin-ex.example.test".into(),
                    is_exclusion: false,
                    eligible_for_bounty: true,
                    eligible_for_submission: true,
                    max_severity: None,
                    instruction: None,
                },
            ],
            excludes: vec![lodestone_core::ScopeRule {
                rule_id: "ex-admin-path".into(),
                raw_identifier: "https://admin-ex.example.test/admin".into(),
                kind: AssetKind::UrlPrefix {
                    scheme: Some("https".into()),
                    host: "admin-ex.example.test".into(),
                    port: None,
                    path_prefix: "/admin".into(),
                },
                canonical: "https://admin-ex.example.test/admin".into(),
                is_exclusion: true,
                eligible_for_bounty: false,
                eligible_for_submission: false,
                max_severity: None,
                instruction: None,
            }],
            scope_blake3: "0".repeat(64),
            policy_blake3: "0".repeat(64),
            fetched_at_unix: 100,
        };

        let scope = Arc::new(UrlRuleScope {
            allow_root_ports: vec![
                ("api.example.test".into(), 8443),
                ("admin-ex.example.test".into(), 443),
                ("open.example.test".into(), 443),
            ],
            excluded_url_prefixes: Vec::new(),
            excluded_cnames: Vec::new(),
            allow_loopback: false,
        });
        let resolver = Arc::new(SequenceDnsResolver::new(vec![vec![IpAddr::V4(
            Ipv4Addr::new(93, 184, 216, 34),
        )]]));
        let rate_controller = Arc::new(EgressRateController::new(
            DualGcraLimiter::new(GcraQuota::new(50.0, 20), GcraQuota::new(50.0, 20), None),
            BackoffController::new(BackoffConfig::default()),
        ));

        let proxy = ScopeEgressProxy::start_with_options(
            ProxyConfig {
                program_id: "h1:strict".into(),
                action: ScopeAction::ActiveSafe,
                policy: ProgramPolicy::default(),
                scope,
                rate_controller,
                dns_resolver: resolver.clone(),
                allow_loopback_sim: false,
            },
            ProxyRuntimeOptions::default().with_programs(&[program]),
            CancellationToken::new(),
        )
        .await
        .expect("start");
        let auth = proxy.proxy_authorization_header();

        // 1. CONNECT to non-allowlisted SSH port :22 => 403 Forbidden.
        let ssh_resp = send_raw_http(
            proxy.local_addr(),
            &format!(
                "CONNECT open.example.test:22 HTTP/1.1\r\n\
                 Host: open.example.test:22\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(ssh_resp.starts_with("HTTP/1.1 403"), "got: {ssh_resp}");

        // 2. CONNECT api.example.test:443 under :8443/v2-only scope => 403 Forbidden.
        let wrong_port = send_raw_http(
            proxy.local_addr(),
            &format!(
                "CONNECT api.example.test:443 HTTP/1.1\r\n\
                 Host: api.example.test:443\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(wrong_port.starts_with("HTTP/1.1 403"), "got: {wrong_port}");

        // 3. CONNECT api.example.test:8443 under path-restricted /v2-only scope => 403 Forbidden.
        let path_only = send_raw_http(
            proxy.local_addr(),
            &format!(
                "CONNECT api.example.test:8443 HTTP/1.1\r\n\
                 Host: api.example.test:8443\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(path_only.starts_with("HTTP/1.1 403"), "got: {path_only}");

        // 4. CONNECT admin-ex.example.test:443 with exclude: /admin => 403 Forbidden.
        let path_excl = send_raw_http(
            proxy.local_addr(),
            &format!(
                "CONNECT admin-ex.example.test:443 HTTP/1.1\r\n\
                 Host: admin-ex.example.test:443\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(path_excl.starts_with("HTTP/1.1 403"), "got: {path_excl}");

        // 5. CONNECT literal private/loopback IPv4 & IPv6 => 403 Forbidden.
        for lit in [
            "127.0.0.1:443",
            "10.0.0.1:443",
            "[::1]:443",
            "[fe80::1]:443",
        ] {
            let r = send_raw_http(
                proxy.local_addr(),
                &format!(
                    "CONNECT {lit} HTTP/1.1\r\n\
                     Host: {lit}\r\n\
                     Proxy-Authorization: {}\r\n\r\n",
                    auth.as_str()
                ),
            )
            .await;
            assert!(r.starts_with("HTTP/1.1 403"), "literal {lit} got: {r}");
        }

        // 6. CONNECT missing Host, mismatched Host, Transfer-Encoding, or Content-Length => 400.
        for bad_connect in [
            format!(
                "CONNECT open.example.test:443 HTTP/1.1\r\nProxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
            format!(
                "CONNECT open.example.test:443 HTTP/1.1\r\nHost: evil.example.test:443\r\nProxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
            format!(
                "CONNECT open.example.test:443 HTTP/1.1\r\nHost: open.example.test:443\r\nTransfer-Encoding: chunked\r\nProxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
            format!(
                "CONNECT open.example.test:443 HTTP/1.1\r\nHost: open.example.test:443\r\nContent-Length: 0\r\nProxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        ] {
            let r = send_raw_http(proxy.local_addr(), &bad_connect).await;
            assert!(r.starts_with("HTTP/1.1 400"), "got: {r}");
        }

        assert_eq!(resolver.lookups(), 0);
        proxy.shutdown().await;
    }

    #[tokio::test]
    async fn proxy_rejects_smuggling_url_bypass_oversized_headers_and_cname_exclusions() {
        let scope = Arc::new(UrlRuleScope {
            allow_root_ports: vec![("target.example.test".into(), 80)],
            excluded_url_prefixes: vec![
                "http://target.example.test/v2/admin".into(),
                "https://target.example.test/secret".into(),
            ],
            excluded_cnames: vec!["excluded.vendor.test".into()],
            allow_loopback: true,
        });
        let resolver = Arc::new(CnameMockResolver {
            ips: vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
            cnames: vec!["promo.target.test".into(), "excluded.vendor.test".into()],
        });
        let rate_controller = Arc::new(EgressRateController::new(
            DualGcraLimiter::new(GcraQuota::new(200.0, 200), GcraQuota::new(200.0, 200), None),
            BackoffController::new(BackoffConfig::default()),
        ));

        let proxy = ScopeEgressProxy::start(
            ProxyConfig {
                program_id: "h1:demo".into(),
                action: ScopeAction::ActiveSafe,
                policy: ProgramPolicy::default(),
                scope,
                rate_controller,
                dns_resolver: resolver,
                allow_loopback_sim: true,
            },
            CancellationToken::new(),
        )
        .await
        .expect("start");
        let auth = proxy.proxy_authorization_header();

        // A. HTTP smuggling / RFC 9112 parser violations => 400 Bad Request.
        let smuggling_cases = [
            // Bare LF in request line
            format!("GET http://target.example.test/ok\n HTTP/1.1\r\nHost: target.example.test\r\nProxy-Authorization: {}\r\n\r\n", auth.as_str()),
            // Tab separator in request line
            format!("GET\thttp://target.example.test/ok HTTP/1.1\r\nHost: target.example.test\r\nProxy-Authorization: {}\r\n\r\n", auth.as_str()),
            // Invalid vertical tab in method
            format!("GET\x0b http://target.example.test/ok HTTP/1.1\r\nHost: target.example.test\r\nProxy-Authorization: {}\r\n\r\n", auth.as_str()),
            // RFC 9112 obs-fold header continuation
            format!("GET http://target.example.test/ok HTTP/1.1\r\nHost: target.example.test\r\n obs-fold: 1\r\nProxy-Authorization: {}\r\n\r\n", auth.as_str()),
            // Space before colon in header name
            format!("GET http://target.example.test/ok HTTP/1.1\r\nHost: target.example.test\r\nX-Foo : bar\r\nProxy-Authorization: {}\r\n\r\n", auth.as_str()),
            // Control byte in header value
            format!("GET http://target.example.test/ok HTTP/1.1\r\nHost: target.example.test\r\nX-Bad: a\x0bb\r\nProxy-Authorization: {}\r\n\r\n", auth.as_str()),
            // Port 0
            format!("GET http://target.example.test:0/ok HTTP/1.1\r\nHost: target.example.test:0\r\nProxy-Authorization: {}\r\n\r\n", auth.as_str()),
            // TE + CL smuggling
            format!("POST http://target.example.test/ok HTTP/1.1\r\nHost: target.example.test\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\nProxy-Authorization: {}\r\n\r\n", auth.as_str()),
        ];
        for req in &smuggling_cases {
            let r = send_raw_http(proxy.local_addr(), req).await;
            assert!(r.starts_with("HTTP/1.1 400"), "smuggling case got: {r}");
        }

        // B. URL-prefix exclusion bypasses => 400 (raw path evasion) or 403 (canonical/scheme exclusion).
        let evasion_urls = [
            ("http://target.example.test/v2//admin", "HTTP/1.1 400"),
            ("http://target.example.test/v2/%2e%2e/admin", "HTTP/1.1 400"),
            ("http://target.example.test/v2/%2e/admin", "HTTP/1.1 400"),
            ("http://target.example.test/v2%2fadmin", "HTTP/1.1 400"),
            ("http://target.example.test\\v2", "HTTP/1.1 400"),
            ("http://target.example.test/v2/admin;x=1", "HTTP/1.1 403"),
            ("http://target.example.test/v2/%61dmin", "HTTP/1.1 403"),
            ("http://target.example.test/v2/ADMIN", "HTTP/1.1 403"),
            ("http://target.example.test/secret", "HTTP/1.1 403"),
        ];
        for (url, expected_prefix) in evasion_urls {
            let req = format!(
                "GET {url} HTTP/1.1\r\nHost: target.example.test\r\nProxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            );
            let r = send_raw_http(proxy.local_addr(), &req).await;
            assert!(
                r.starts_with(expected_prefix),
                "url `{url}` expected {expected_prefix}, got: {r}"
            );
        }

        // C. >MAX_HEADER_BYTES => 431; >MAX_HEADER_COUNT (128) => 431.
        let big_hdr = format!(
            "GET http://target.example.test/ok HTTP/1.1\r\nHost: target.example.test\r\nX-Big: {}\r\nProxy-Authorization: {}\r\n\r\n",
            "A".repeat(MAX_HEADER_BYTES + 256),
            auth.as_str()
        );
        let r_big = send_raw_http(proxy.local_addr(), &big_hdr).await;
        assert!(r_big.starts_with("HTTP/1.1 431"), "got: {r_big}");

        let mut many_hdrs = String::from(
            "GET http://target.example.test/ok HTTP/1.1\r\nHost: target.example.test\r\n",
        );
        for i in 0..135 {
            many_hdrs.push_str(&format!("X-H-{i}: 1\r\n"));
        }
        many_hdrs.push_str(&format!("Proxy-Authorization: {}\r\n\r\n", auth.as_str()));
        let r_many = send_raw_http(proxy.local_addr(), &many_hdrs).await;
        assert!(r_many.starts_with("HTTP/1.1 431"), "got: {r_many}");

        // D. CNAME chain pointing to `excluded.vendor.test` MUST be denied with 403 DeniedDns!
        let r_cname = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://target.example.test/allowed HTTP/1.1\r\n\
                 Host: target.example.test\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(r_cname.starts_with("HTTP/1.1 403"), "got: {r_cname}");
        assert!(proxy
            .audit_events()
            .iter()
            .any(|e| e.decision == ProxyAuditDecision::DeniedDns && e.detail.contains("CNAME")));

        proxy.shutdown().await;
    }

    #[tokio::test]
    async fn proxy_supports_lowercase_basic_auth_ipv6_canonical_host_timeouts_concurrency_and_ring_wrap(
    ) {
        // Bind IPv6 loopback upstream if available, otherwise test parse_host_header directly + IPv4 upstream.
        let upstream = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = upstream.local_addr().expect("addr").port();
        let upstream_task = tokio::spawn(async move {
            // Conn 1: normal quick 200 OK
            if let Ok((mut sock, _)) = upstream.accept().await {
                let mut buf = [0_u8; 2048];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                    .await;
            }
            // Conn 2: stalled upstream (never writes response) to verify upstream timeout -> 504
            if let Ok((mut sock, _)) = upstream.accept().await {
                let mut buf = [0_u8; 1024];
                let _ = sock.read(&mut buf).await;
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
        });

        let scope = Arc::new(TestScope {
            allowed_hosts: vec!["target.example.test".into(), "::1".into()],
            excluded_ips: Vec::new(),
            allow_loopback: true,
        });
        let resolver = Arc::new(SequenceDnsResolver::new(vec![
            vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
            vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
        ]));
        let rate_controller = Arc::new(EgressRateController::new(
            DualGcraLimiter::new(GcraQuota::new(200.0, 200), GcraQuota::new(200.0, 200), None),
            BackoffController::new(BackoffConfig::default()),
        ));

        let proxy = ScopeEgressProxy::start_with_options(
            ProxyConfig {
                program_id: "h1:demo".into(),
                action: ScopeAction::ActiveSafe,
                policy: ProgramPolicy::default(),
                scope,
                rate_controller,
                dns_resolver: resolver,
                allow_loopback_sim: true,
            },
            ProxyRuntimeOptions::default()
                .with_max_concurrent_connections(2)
                .with_header_read_timeout(Duration::from_millis(200))
                .with_upstream_timeouts(Duration::from_millis(200), Duration::from_millis(400)),
            CancellationToken::new(),
        )
        .await
        .expect("start");

        // 1. Verify redacted_proxy_url & constant_time_auth_eq.
        let redacted = proxy.redacted_proxy_url();
        assert!(redacted.contains("lodestone:[REDACTED]@"));
        assert!(!redacted.contains(proxy.proxy_authorization_header().as_str()));
        assert!(constant_time_auth_eq("same-secret", "same-secret"));
        assert!(!constant_time_auth_eq("same-secret", "diff-secret"));
        assert!(!constant_time_auth_eq("short", "much-longer-secret"));

        // 2. Canonical IPv6 parsing in parse_host_header & parse_connect_authority.
        assert_eq!(
            parse_host_header("[0000:0000:0000:0000:0000:0000:0000:0001]:8443"),
            Some(("::1".into(), Some(8443)))
        );
        assert_eq!(
            parse_host_header("[2001:0db8:0000:0000::0001]"),
            Some(("2001:db8::1".into(), None))
        );
        assert_eq!(
            parse_connect_authority("[2001:0db8:0:0::1]:443"),
            Ok(("2001:db8::1".into(), 443))
        );

        // 3. RFC 9110 lowercase `basic <b64>` scheme succeeds!
        let auth_hdr = proxy.proxy_authorization_header();
        let lowercase_auth = auth_hdr.as_str().replacen("Basic ", "basic ", 1);
        let ok_resp = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://target.example.test:{port}/ok HTTP/1.1\r\n\
                 Host: target.example.test:{port}\r\n\
                 Proxy-Authorization: {lowercase_auth}\r\n\r\n"
            ),
        )
        .await;
        assert!(ok_resp.starts_with("HTTP/1.1 200 OK"), "got: {ok_resp}");

        // 4. Slowloris drip-read exceeds total header_read_timeout (200ms) => 408 Request Timeout.
        let mut slow_sock = TcpStream::connect(proxy.local_addr())
            .await
            .expect("connect");
        slow_sock.write_all(b"GET http://").await.expect("write");
        tokio::time::sleep(Duration::from_millis(80)).await;
        let _ = slow_sock.write_all(b"target.example.test/").await;
        let mut slow_out = Vec::new();
        let _ = slow_sock.read_to_end(&mut slow_out).await;
        let slow_resp = String::from_utf8_lossy(&slow_out);
        assert!(
            slow_resp.starts_with("HTTP/1.1 408"),
            "slowloris got: {slow_resp}"
        );

        // 5. Stalled upstream times out cleanly => 504 Gateway Timeout.
        let stalled_resp = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://target.example.test:{port}/stall HTTP/1.1\r\n\
                 Host: target.example.test:{port}\r\n\
                 Proxy-Authorization: {lowercase_auth}\r\n\r\n"
            ),
        )
        .await;
        assert!(
            stalled_resp.starts_with("HTTP/1.1 504"),
            "stalled upstream got: {stalled_resp}"
        );

        // 6. Concurrency cap saturation => 503 Service Unavailable.
        let hold1 = TcpStream::connect(proxy.local_addr()).await.expect("h1");
        let hold2 = TcpStream::connect(proxy.local_addr()).await.expect("h2");
        tokio::time::sleep(Duration::from_millis(30)).await;
        let overflow = send_raw_http(proxy.local_addr(), "GET http://x/ HTTP/1.1\r\n\r\n").await;
        assert!(
            overflow.starts_with("HTTP/1.1 503"),
            "concurrency cap got: {overflow}"
        );
        drop(hold1);
        drop(hold2);

        // 7. Audit ring VecDeque wraps cleanly at MAX_AUDIT_EVENTS (1024).
        for i in 0..(MAX_AUDIT_EVENTS + 50) {
            proxy.state.record_audit(
                "GET",
                &format!("http://ring-{i}.test/"),
                ProxyAuditDecision::DeniedScope,
                None,
                "ring test",
            );
        }
        let events = proxy.audit_events();
        assert_eq!(events.len(), MAX_AUDIT_EVENTS);
        assert_eq!(
            events.last().map(|e| e.target.as_str()),
            Some(format!("http://ring-{}.test/", MAX_AUDIT_EVENTS + 49).as_str())
        );

        proxy.shutdown().await;
        upstream_task.await.expect("upstream");
    }

    #[tokio::test]
    async fn proxy_connect_allows_custom_root_url_prefix_port_and_enforces_idle_timeout() {
        let upstream = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = upstream.local_addr().expect("addr").port();
        let upstream_task = tokio::spawn(async move {
            if let Ok((_sock, _)) = upstream.accept().await {
                // Keep socket open silently so CONNECT idle timeout must tear down the tunnel.
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
        });

        let program = ProgramRecord {
            program_id: "h1:rootport".into(),
            platform: lodestone_core::Platform::HackerOne,
            name: "RootPort".into(),
            url: "https://hackerone.com/rootport".into(),
            active: true,
            offers_bounty: true,
            managed: false,
            policy: ProgramPolicy::default(),
            payout_table: lodestone_core::PayoutTable::default(),
            includes: vec![lodestone_core::ScopeRule {
                rule_id: "inc-root-custom-port".into(),
                raw_identifier: format!("https://target.example.test:{port}/"),
                kind: AssetKind::UrlPrefix {
                    scheme: Some("https".into()),
                    host: "target.example.test".into(),
                    port: Some(port),
                    path_prefix: "/".into(),
                },
                canonical: format!("https://target.example.test:{port}/"),
                is_exclusion: false,
                eligible_for_bounty: true,
                eligible_for_submission: true,
                max_severity: None,
                instruction: None,
            }],
            excludes: Vec::new(),
            scope_blake3: "0".repeat(64),
            policy_blake3: "0".repeat(64),
            fetched_at_unix: 100,
        };

        let scope = Arc::new(TestScope {
            allowed_hosts: vec![
                "target.example.test".into(),
                "body-timeout.example.test".into(),
            ],
            excluded_ips: Vec::new(),
            allow_loopback: true,
        });
        let resolver = Arc::new(SequenceDnsResolver::new(vec![vec![IpAddr::V4(
            Ipv4Addr::LOCALHOST,
        )]]));
        let rate_controller = Arc::new(EgressRateController::new(
            DualGcraLimiter::new(GcraQuota::new(50.0, 20), GcraQuota::new(50.0, 20), None),
            BackoffController::new(BackoffConfig::default()),
        ));

        let opts = ProxyRuntimeOptions::default()
            .with_programs(&[program])
            .with_connect_timeouts(Duration::from_millis(150), Duration::from_millis(300));
        assert!(opts.allowed_connect_ports.contains(&port));

        let proxy = ScopeEgressProxy::start_with_options(
            ProxyConfig {
                program_id: "h1:rootport".into(),
                action: ScopeAction::ActiveSafe,
                policy: ProgramPolicy::default(),
                scope,
                rate_controller,
                dns_resolver: resolver,
                allow_loopback_sim: true,
            },
            opts,
            CancellationToken::new(),
        )
        .await
        .expect("start");
        let auth = proxy.proxy_authorization_header();

        let mut sock = TcpStream::connect(proxy.local_addr())
            .await
            .expect("connect");
        sock.write_all(
            format!(
                "CONNECT target.example.test:{port} HTTP/1.1\r\n\
                 Host: target.example.test:{port}\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            )
            .as_bytes(),
        )
        .await
        .expect("write");
        let mut head = [0_u8; 64];
        let n = sock.read(&mut head).await.expect("read 200");
        assert!(std::str::from_utf8(&head[..n])
            .expect("utf8")
            .starts_with("HTTP/1.1 200 Connection Established"));

        // Tunnel should close within ~300ms due to connect_idle_timeout / connect_max_duration.
        let mut rest = Vec::new();
        let closed = tokio::time::timeout(Duration::from_secs(1), sock.read_to_end(&mut rest))
            .await
            .expect("connect idle timeout closed tunnel");
        assert!(closed.is_ok());

        proxy.shutdown().await;
        upstream_task.await.expect("upstream");
    }

    #[tokio::test]
    async fn proxy_observes_upstream_429_retry_after_and_enforces_body_read_deadline() {
        let upstream = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = upstream.local_addr().expect("addr").port();
        let upstream_task = tokio::spawn(async move {
            if let Ok((mut sock, _)) = upstream.accept().await {
                let mut buf = [0_u8; 1024];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 5\r\nContent-Length: 4\r\n\r\nslow",
                    )
                    .await;
            }
        });

        let scope = Arc::new(TestScope {
            allowed_hosts: vec![
                "target.example.test".into(),
                "body-timeout.example.test".into(),
            ],
            excluded_ips: Vec::new(),
            allow_loopback: true,
        });
        let resolver = Arc::new(SequenceDnsResolver::new(vec![
            vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
            vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
        ]));
        let rate_controller = Arc::new(EgressRateController::new(
            DualGcraLimiter::new(GcraQuota::new(50.0, 20), GcraQuota::new(50.0, 20), None),
            BackoffController::new(BackoffConfig {
                fixed_jitter_factor: Some(1.0),
                ..BackoffConfig::default()
            }),
        ));

        let proxy = ScopeEgressProxy::start_with_options(
            ProxyConfig {
                program_id: "h1:demo".into(),
                action: ScopeAction::ActiveSafe,
                policy: ProgramPolicy::default(),
                scope,
                rate_controller,
                dns_resolver: resolver.clone(),
                allow_loopback_sim: true,
            },
            ProxyRuntimeOptions::default().with_body_read_timeout(Duration::from_millis(150)),
            CancellationToken::new(),
        )
        .await
        .expect("start");
        let auth = proxy.proxy_authorization_header();

        // 1. First request hits upstream 429 + Retry-After: 5 => feeds BackoffController.
        let r1 = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://target.example.test:{port}/api HTTP/1.1\r\n\
                 Host: target.example.test:{port}\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(r1.starts_with("HTTP/1.1 429"));
        assert_eq!(resolver.lookups(), 1);

        // 2. Immediate second request is locally rejected with 429 BEFORE any DNS lookup!
        let r2 = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://target.example.test:{port}/api HTTP/1.1\r\n\
                 Host: target.example.test:{port}\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(r2.starts_with("HTTP/1.1 429"));
        assert_eq!(resolver.lookups(), 1);

        // 3. Stalled request body on a fresh allowed host exceeds body_read_timeout => strictly 408.
        let mut slow_body = TcpStream::connect(proxy.local_addr())
            .await
            .expect("connect");
        slow_body
            .write_all(
                format!(
                    "POST http://body-timeout.example.test:{port}/upload HTTP/1.1\r\n\
                     Host: body-timeout.example.test:{port}\r\n\
                     Content-Length: 100\r\n\
                     Proxy-Authorization: {}\r\n\r\npart",
                    auth.as_str()
                )
                .as_bytes(),
            )
            .await
            .expect("write");
        let mut out = Vec::new();
        let _ = slow_body.read_to_end(&mut out).await;
        let body_resp = String::from_utf8_lossy(&out);
        assert!(
            body_resp.starts_with("HTTP/1.1 408"),
            "expected strict 408 body read timeout, got: {body_resp}"
        );
        assert_eq!(resolver.lookups(), 2);

        proxy.shutdown().await;
        upstream_task.await.expect("upstream");
    }

    #[tokio::test]
    async fn proxy_bounded_writes_abort_stalled_zero_window_client_and_release_conn_slot() {
        // 1. Direct verification of write_all_bounded cancellation & deadline on stalled writer.
        let (mut tx_side, _rx_unread) = tokio::io::duplex(64);
        let cancel = CancellationToken::new();
        let big = vec![0x55_u8; 4096];
        let short_deadline = tokio::time::Instant::now() + Duration::from_millis(60);
        let ok_timeout = write_all_bounded(&mut tx_side, &big, short_deadline, &cancel).await;
        assert!(!ok_timeout, "stalled write must time out cleanly");

        let (mut tx_side2, _rx_unread2) = tokio::io::duplex(64);
        let cancel2 = CancellationToken::new();
        let cancel2_trigger = cancel2.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(40)).await;
            cancel2_trigger.cancel();
        });
        let long_deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        let start_cancel = std::time::Instant::now();
        let ok_cancel = write_all_bounded(&mut tx_side2, &big, long_deadline, &cancel2).await;
        assert!(!ok_cancel, "stalled write must abort on cancel");
        assert!(
            start_cancel.elapsed() < Duration::from_secs(2),
            "cancel must interrupt blocked write promptly"
        );

        // 2. End-to-end stalled TCP client: single conn_slot MUST be freed after step_deadline
        //    so a subsequent healthy request succeeds instead of stalling forever with 503.
        let upstream = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = upstream.local_addr().expect("addr").port();
        let upstream_task = tokio::spawn(async move {
            // Connection 1: stream a massive response until the proxy closes on write timeout.
            if let Ok((mut sock, _)) = upstream.accept().await {
                let mut req_buf = [0_u8; 1024];
                let _ = sock.read(&mut req_buf).await;
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    32 * 1024 * 1024
                );
                if sock.write_all(head.as_bytes()).await.is_ok() {
                    let chunk = vec![b'X'; 64 * 1024];
                    for _ in 0..512 {
                        if sock.write_all(&chunk).await.is_err() {
                            break;
                        }
                    }
                }
            }
            // Connection 2: fast healthy 200 OK proving conn_slot was released.
            if let Ok((mut sock, _)) = upstream.accept().await {
                let mut req_buf = [0_u8; 1024];
                let _ = sock.read(&mut req_buf).await;
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                    )
                    .await;
            }
        });

        let scope = Arc::new(TestScope {
            allowed_hosts: vec!["stalled.example.test".into()],
            excluded_ips: Vec::new(),
            allow_loopback: true,
        });
        let resolver = Arc::new(SequenceDnsResolver::new(vec![
            vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
            vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
        ]));
        let rate_controller = Arc::new(EgressRateController::new(
            DualGcraLimiter::new(GcraQuota::new(50.0, 20), GcraQuota::new(50.0, 20), None),
            BackoffController::new(BackoffConfig::default()),
        ));

        let proxy = ScopeEgressProxy::start_with_options(
            ProxyConfig {
                program_id: "h1:stall".into(),
                action: ScopeAction::ActiveSafe,
                policy: ProgramPolicy::default(),
                scope,
                rate_controller,
                dns_resolver: resolver,
                allow_loopback_sim: true,
            },
            ProxyRuntimeOptions::default()
                .with_max_concurrent_connections(1)
                .with_upstream_timeouts(Duration::from_millis(150), Duration::from_millis(300)),
            CancellationToken::new(),
        )
        .await
        .expect("start proxy");
        let auth = proxy.proxy_authorization_header();

        // Open client 1, send valid request, then intentionally NEVER read to trigger TCP backpressure.
        let mut stalled_client = TcpStream::connect(proxy.local_addr())
            .await
            .expect("connect stalled");
        stalled_client
            .write_all(
                format!(
                    "GET http://stalled.example.test:{port}/huge HTTP/1.1\r\n\
                     Host: stalled.example.test:{port}\r\n\
                     Proxy-Authorization: {}\r\n\r\n",
                    auth.as_str()
                )
                .as_bytes(),
            )
            .await
            .expect("write stalled req");

        // Wait past upstream_total_timeout (300ms) while keeping stalled_client open & unread.
        tokio::time::sleep(Duration::from_millis(550)).await;

        // The single conn_slot MUST have been released cleanly so client 2 receives 200 OK!
        let healthy = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://stalled.example.test:{port}/ok HTTP/1.1\r\n\
                 Host: stalled.example.test:{port}\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(
            healthy.starts_with("HTTP/1.1 200 OK") && healthy.ends_with("ok"),
            "expected healthy 200 OK after stalled client release, got: {healthy}"
        );

        drop(stalled_client);
        proxy.shutdown().await;
        let _ = tokio::time::timeout(Duration::from_secs(2), upstream_task).await;
    }

    struct ConnectGateScope {
        denied_connect_hosts: Vec<String>,
        excluded_ips: Vec<IpAddr>,
        allow_loopback: bool,
    }

    impl ScopeEvaluator for ConnectGateScope {
        fn evaluate(&self, candidate: &ScopeCandidate, _action: ScopeAction) -> ScopeDecision {
            let host = match candidate {
                ScopeCandidate::Host { host } => host.clone(),
                ScopeCandidate::Url { url } => Url::parse(url)
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_owned))
                    .unwrap_or_default(),
                ScopeCandidate::Ip { ip } => ip.to_string(),
                ScopeCandidate::SourceRepo { .. } => String::new(),
            };
            if host.ends_with(".example") || host == "127.0.0.1" {
                ScopeDecision::Allow {
                    program_id: "h1:connect".into(),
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
            if self.excluded_ips.contains(&ip) {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::ExplicitlyExcluded {
                        rule_id: "ex-ip".into(),
                    },
                }
            } else {
                ScopeDecision::Allow {
                    program_id: "h1:connect".into(),
                    rule_id: "inc-ip".into(),
                    eligible_for_bounty: true,
                }
            }
        }

        fn evaluate_cname_chain(&self, cnames: &[String], _action: ScopeAction) -> ScopeDecision {
            if cnames.iter().any(|c| c.contains("forbidden-cname")) {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::ExplicitlyExcluded {
                        rule_id: "ex-cname".into(),
                    },
                }
            } else {
                ScopeDecision::Allow {
                    program_id: "h1:connect".into(),
                    rule_id: "inc-cname".into(),
                    eligible_for_bounty: true,
                }
            }
        }

        fn evaluate_connect_target(
            &self,
            host: &str,
            _port: u16,
            _action: ScopeAction,
        ) -> ScopeDecision {
            if self.denied_connect_hosts.iter().any(|h| h == host) {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::ExplicitlyExcluded {
                        rule_id: "ex-connect-wildcard-path".into(),
                    },
                }
            } else {
                ScopeDecision::Allow {
                    program_id: "h1:connect".into(),
                    rule_id: "inc-connect".into(),
                    eligible_for_bounty: true,
                }
            }
        }

        fn allow_loopback_sim(&self) -> bool {
            self.allow_loopback
        }
    }

    type MockDnsOutcome = std::io::Result<(Vec<IpAddr>, Vec<String>)>;

    struct ErrorAndCnameDnsResolver {
        mode: Mutex<VecDeque<MockDnsOutcome>>,
    }

    #[async_trait]
    impl ProxyDnsResolver for ErrorAndCnameDnsResolver {
        async fn resolve(&self, _host: &str, _port: u16) -> std::io::Result<Vec<IpAddr>> {
            Ok(Vec::new())
        }

        async fn resolve_with_cnames(
            &self,
            _host: &str,
            _port: u16,
        ) -> std::io::Result<(Vec<IpAddr>, Vec<String>)> {
            self.mode
                .lock()
                .pop_front()
                .unwrap_or_else(|| Err(std::io::Error::other("mock dns failure")))
        }
    }

    #[test]
    fn proxy_parses_strict_ports_idna_hosts_and_with_programs_inactive_wildcard_exclusions() {
        use lodestone_core::{Platform, ScopeRule};

        // 1. Strict ASCII-digit port parsing rejects signed `+443`, `-443`, `0`, overflow.
        assert!(parse_connect_authority("api.example:+443").is_err());
        assert!(parse_connect_authority("api.example:-443").is_err());
        assert!(parse_connect_authority("api.example:0").is_err());
        assert!(parse_connect_authority("[::1]:+443").is_err());
        assert!(parse_connect_authority("[::1]:0").is_err());
        assert!(parse_host_header("api.example:+443").is_none());
        assert!(parse_host_header("[::1]:+443").is_none());
        assert!(parse_host_header("[::1]:0").is_none());
        assert_eq!(
            parse_host_header("[::1]:8443"),
            Some(("::1".into(), Some(8443)))
        );
        assert_eq!(parse_host_header("[::1]"), Some(("::1".into(), None)));

        // 2. IDNA strict normalization maps Unicode host to punycode and rejects invalid IDN.
        assert_eq!(
            parse_connect_authority("münchen.de:443").expect("idna connect"),
            ("xn--mnchen-3ya.de".into(), 443)
        );
        assert_eq!(
            parse_host_header("münchen.de:443"),
            Some(("xn--mnchen-3ya.de".into(), Some(443)))
        );
        assert!(parse_connect_authority("bad\u{200d}homograph.example:443").is_err());
        assert!(parse_connect_authority("xn--invalid---.example:443").is_err());
        assert_eq!(canonicalize_proxy_host("münchen.de"), "xn--mnchen-3ya.de");

        // 3. ProxyRuntimeOptions builder methods + with_programs (inactive + wildcard-URL + IDN).
        let direct_opts = ProxyRuntimeOptions::default()
            .with_allowed_connect_ports([443, 0, 9443])
            .with_path_excluded_host("münchen.de", Some(443))
            .with_path_restricted_host("tenant.example");
        assert!(direct_opts.allowed_connect_ports.contains(&9443));
        assert!(!direct_opts.allowed_connect_ports.contains(&0));
        assert!(direct_opts
            .path_excluded_connect_targets
            .iter()
            .any(|(h, p)| h == "xn--mnchen-3ya.de" && *p == Some(443)));
        assert!(direct_opts
            .path_restricted_only_hosts
            .contains("tenant.example"));

        let active_prog = ProgramRecord {
            program_id: "h1:active".into(),
            platform: Platform::HackerOne,
            name: "Active".into(),
            url: "https://hackerone.com/active".into(),
            active: true,
            offers_bounty: true,
            managed: true,
            policy: ProgramPolicy::default(),
            payout_table: lodestone_core::PayoutTable::default(),
            includes: vec![
                ScopeRule {
                    rule_id: "inc-wild".into(),
                    raw_identifier: "*.acme.example".into(),
                    kind: AssetKind::WildcardDomain {
                        base_domain: "acme.example".into(),
                        include_apex: true,
                    },
                    canonical: "*.acme.example".into(),
                    is_exclusion: false,
                    eligible_for_bounty: true,
                    eligible_for_submission: true,
                    max_severity: None,
                    instruction: None,
                },
                ScopeRule {
                    rule_id: "inc-apex".into(),
                    raw_identifier: "apex.example".into(),
                    kind: AssetKind::ApexDomain {
                        domain: "apex.example".into(),
                    },
                    canonical: "apex.example".into(),
                    is_exclusion: false,
                    eligible_for_bounty: true,
                    eligible_for_submission: true,
                    max_severity: None,
                    instruction: None,
                },
            ],
            excludes: vec![ScopeRule {
                rule_id: "ex-wild-url".into(),
                raw_identifier: "https://*.acme.example/admin".into(),
                kind: AssetKind::UnsupportedManual {
                    raw_type: "URL".into(),
                },
                canonical: "https://*.acme.example/admin".into(),
                is_exclusion: true,
                eligible_for_bounty: false,
                eligible_for_submission: false,
                max_severity: None,
                instruction: None,
            }],
            scope_blake3: "0".repeat(64),
            policy_blake3: "0".repeat(64),
            fetched_at_unix: 1,
        };
        let inactive_prog = ProgramRecord {
            program_id: "h1:inactive".into(),
            platform: Platform::HackerOne,
            name: "Inactive".into(),
            url: "https://hackerone.com/inactive".into(),
            active: false,
            offers_bounty: false,
            managed: false,
            policy: ProgramPolicy::default(),
            payout_table: lodestone_core::PayoutTable::default(),
            includes: Vec::new(),
            excludes: vec![
                ScopeRule {
                    rule_id: "ex-inactive-path".into(),
                    raw_identifier: "https://münchen.de/secret".into(),
                    kind: AssetKind::UrlPrefix {
                        scheme: Some("https".into()),
                        host: "münchen.de".into(),
                        port: None,
                        path_prefix: "/secret".into(),
                    },
                    canonical: "https://xn--mnchen-3ya.de/secret".into(),
                    is_exclusion: true,
                    eligible_for_bounty: false,
                    eligible_for_submission: false,
                    max_severity: None,
                    instruction: None,
                },
                ScopeRule {
                    rule_id: "ex-glob-url".into(),
                    raw_identifier: "http://staging-*.acme.example:8443/internal".into(),
                    kind: AssetKind::UnsupportedManual {
                        raw_type: "URL".into(),
                    },
                    canonical: "http://staging-*.acme.example:8443/internal".into(),
                    is_exclusion: true,
                    eligible_for_bounty: false,
                    eligible_for_submission: false,
                    max_severity: None,
                    instruction: None,
                },
            ],
            scope_blake3: "0".repeat(64),
            policy_blake3: "0".repeat(64),
            fetched_at_unix: 1,
        };
        let opts = ProxyRuntimeOptions::default().with_programs(&[active_prog, inactive_prog]);
        assert!(opts
            .path_excluded_connect_targets
            .iter()
            .any(|(h, p)| h == "*.acme.example" && p.is_none()));
        assert!(opts
            .path_excluded_connect_targets
            .iter()
            .any(|(h, p)| h == "xn--mnchen-3ya.de" && p.is_none()));
        assert!(opts
            .path_excluded_connect_targets
            .iter()
            .any(|(h, p)| h == "staging-*.acme.example" && *p == Some(8443)));

        assert!(host_matches_connect_pattern(
            "*.acme.example",
            "api.acme.example"
        ));
        assert!(!host_matches_connect_pattern(
            "*.acme.example",
            "acme.example"
        ));
        assert!(host_matches_connect_pattern(
            "staging-*.acme.example",
            "staging-eu.acme.example"
        ));
        assert!(!host_matches_connect_pattern(
            "staging-*.acme.example",
            "prod-eu.acme.example"
        ));

        for code in [400, 403, 407, 408, 413, 429, 431, 502, 503, 504, 599] {
            assert!(!status_reason(code).is_empty());
        }
    }

    #[tokio::test]
    async fn proxy_connect_uses_evaluate_connect_target_and_covers_dns_timeout_and_upstream_errors()
    {
        // 1. Bind & drop an ephemeral listener to obtain a reliably closed port for 502 Bad Gateway.
        let closed_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let closed_port = closed_listener.local_addr().expect("addr").port();
        drop(closed_listener);

        // 2. Bind a slow-drip upstream that accepts and stalls to trigger 504 Gateway Timeout.
        let slow_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let slow_port = slow_listener.local_addr().expect("addr").port();
        let slow_server = tokio::spawn(async move {
            if let Ok((mut sock, _)) = slow_listener.accept().await {
                let mut req = [0_u8; 512];
                let _ = sock.read(&mut req).await;
                tokio::time::sleep(Duration::from_millis(600)).await;
            }
        });

        let scope = Arc::new(ConnectGateScope {
            denied_connect_hosts: vec![
                "blocked-connect.example".into(),
                "xn--mnchen-3ya.de".into(),
            ],
            excluded_ips: vec![IpAddr::V4(Ipv4Addr::new(198, 51, 100, 55))],
            allow_loopback: true,
        });
        let resolver = Arc::new(ErrorAndCnameDnsResolver {
            mode: Mutex::new(VecDeque::from([
                // Req 1: DNS resolver I/O error -> 403 DeniedDns
                Err(std::io::Error::other("nxdomain")),
                // Req 2: empty RRset -> 403 DeniedDns
                Ok((Vec::new(), Vec::new())),
                // Req 3: CNAME chain denied by evaluate_cname_chain -> 403 DeniedDns
                Ok((
                    vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
                    vec!["forbidden-cname.cdn.net".into()],
                )),
                // Req 4: hard-blocked CNAME hop -> 403 DeniedDns
                Ok((
                    vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
                    vec!["metadata.google.internal".into()],
                )),
                // Req 5: excluded resolved IP -> 403 DeniedDns
                Ok((
                    vec![IpAddr::V4(Ipv4Addr::new(198, 51, 100, 55))],
                    Vec::new(),
                )),
                // Req 6: CONNECT to closed port -> 502 Bad Gateway
                Ok((vec![IpAddr::V4(Ipv4Addr::LOCALHOST)], Vec::new())),
                // Req 7: plain HTTP to closed port -> 502 Bad Gateway
                Ok((vec![IpAddr::V4(Ipv4Addr::LOCALHOST)], Vec::new())),
                // Req 8: plain HTTP to slow-drip upstream -> 504 Gateway Timeout
                Ok((vec![IpAddr::V4(Ipv4Addr::LOCALHOST)], Vec::new())),
            ])),
        });
        let rate_controller = Arc::new(EgressRateController::new(
            DualGcraLimiter::new(GcraQuota::new(100.0, 50), GcraQuota::new(100.0, 50), None),
            BackoffController::new(BackoffConfig::default()),
        ));

        let cfg = ProxyConfig {
            program_id: "h1:connect".into(),
            action: ScopeAction::ActiveSafe,
            policy: ProgramPolicy::default(),
            scope,
            rate_controller,
            dns_resolver: resolver,
            allow_loopback_sim: true,
        };
        assert!(format!("{cfg:?}").contains("ProxyConfig"));

        let proxy = ScopeEgressProxy::start_with_options(
            cfg,
            ProxyRuntimeOptions::default()
                .with_extra_connect_ports([closed_port])
                .with_header_read_timeout(Duration::from_millis(120))
                .with_upstream_timeouts(Duration::from_millis(120), Duration::from_millis(250)),
            CancellationToken::new(),
        )
        .await
        .expect("start proxy");
        assert!(format!("{proxy:?}").contains("ScopeEgressProxy"));
        assert!(proxy.proxy_url().as_str().contains("http://lodestone:"));
        let auth = proxy.proxy_authorization_header();

        // A. CONNECT denied via `evaluate_connect_target` (even with default empty ProxyRuntimeOptions).
        let r_connect_deny = send_raw_http(
            proxy.local_addr(),
            &format!(
                "CONNECT blocked-connect.example:443 HTTP/1.1\r\n\
                 Host: blocked-connect.example:443\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(
            r_connect_deny.starts_with("HTTP/1.1 403 Forbidden"),
            "evaluate_connect_target must deny CONNECT: {r_connect_deny}"
        );

        // B. CONNECT with Unicode IDN target + punycode Host normalized and denied via evaluate_connect_target.
        let r_idn = send_raw_http(
            proxy.local_addr(),
            &format!(
                "CONNECT münchen.de:443 HTTP/1.1\r\n\
                 Host: xn--mnchen-3ya.de:443\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(
            r_idn.starts_with("HTTP/1.1 403 Forbidden"),
            "IDN CONNECT must normalize to punycode and fail closed: {r_idn}"
        );

        // C. Signed `+443` port in CONNECT rejected as 400 Bad Request.
        let r_plus = send_raw_http(
            proxy.local_addr(),
            &format!(
                "CONNECT ok.example:+443 HTTP/1.1\r\n\
                 Host: ok.example:443\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(r_plus.starts_with("HTTP/1.1 400 Bad Request"));

        // D. CONNECT malformed cases: TE header, missing Host, Host mismatch.
        for bad_connect in [
            format!(
                "CONNECT ok.example:443 HTTP/1.1\r\nHost: ok.example:443\r\nTransfer-Encoding: chunked\r\nProxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
            format!(
                "CONNECT ok.example:443 HTTP/1.1\r\nProxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
            format!(
                "CONNECT ok.example:443 HTTP/1.1\r\nHost: other.example:443\r\nProxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        ] {
            let resp = send_raw_http(proxy.local_addr(), &bad_connect).await;
            assert!(resp.starts_with("HTTP/1.1 400 Bad Request"), "got: {resp}");
        }

        // E. 5 DNS failure modes -> all strictly 403 DeniedDns.
        for i in 1..=5 {
            let resp = send_raw_http(
                proxy.local_addr(),
                &format!(
                    "GET http://dns{i}.example/test HTTP/1.1\r\n\
                     Host: dns{i}.example\r\n\
                     Proxy-Authorization: {}\r\n\r\n",
                    auth.as_str()
                ),
            )
            .await;
            assert!(
                resp.starts_with("HTTP/1.1 403 Forbidden"),
                "DNS case {i} must return 403: {resp}"
            );
        }

        // F. CONNECT to closed port -> 502 Bad Gateway.
        let r_502_conn = send_raw_http(
            proxy.local_addr(),
            &format!(
                "CONNECT closed.example:{closed_port} HTTP/1.1\r\n\
                 Host: closed.example:{closed_port}\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(
            r_502_conn.starts_with("HTTP/1.1 502 Bad Gateway"),
            "got: {r_502_conn}"
        );

        // G. Plain HTTP to closed port -> 502 Bad Gateway.
        let r_502_http = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://closed.example:{closed_port}/path HTTP/1.1\r\n\
                 Host: closed.example:{closed_port}\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(
            r_502_http.starts_with("HTTP/1.1 502 Bad Gateway"),
            "got: {r_502_http}"
        );

        // H. Plain HTTP to slow-drip upstream -> 504 Gateway Timeout.
        let r_504 = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://slow.example:{slow_port}/drip HTTP/1.1\r\n\
                 Host: slow.example:{slow_port}\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(
            r_504.starts_with("HTTP/1.1 504 Gateway Timeout"),
            "got: {r_504}"
        );

        // I. Hard-blocked literal IP & excluded literal IP on plain HTTP -> 403.
        let r_imds = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://169.254.169.254/latest HTTP/1.1\r\n\
                 Host: 169.254.169.254\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(r_imds.starts_with("HTTP/1.1 403 Forbidden"));

        let r_ex_ip = send_raw_http(
            proxy.local_addr(),
            &format!(
                "GET http://198.51.100.55/x HTTP/1.1\r\n\
                 Host: 198.51.100.55\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth.as_str()
            ),
        )
        .await;
        assert!(r_ex_ip.starts_with("HTTP/1.1 403 Forbidden"));

        // J. Stalled request headers -> 408 Request Timeout.
        let mut slow_hdr = TcpStream::connect(proxy.local_addr())
            .await
            .expect("connect");
        slow_hdr
            .write_all(b"GET http://a.example/ HTTP/1.1\r\n")
            .await
            .expect("write");
        let mut hdr_out = Vec::new();
        let _ = slow_hdr.read_to_end(&mut hdr_out).await;
        assert!(String::from_utf8_lossy(&hdr_out).starts_with("HTTP/1.1 408"));

        // Verify DeniedDns & UpstreamError events were recorded in audit log.
        let events = proxy.audit_events();
        assert!(events
            .iter()
            .any(|e| e.decision == ProxyAuditDecision::DeniedDns));
        assert!(events
            .iter()
            .any(|e| e.decision == ProxyAuditDecision::UpstreamError));

        proxy.shutdown().await;
        let _ = tokio::time::timeout(Duration::from_secs(2), slow_server).await;
    }

    #[tokio::test]
    async fn proxy_covers_plain_http_smuggling_body_timeouts_resolve_pin_branches_and_helpers() {
        // Scope denying `oos.example`, denying IP `93.184.216.99` on URL/Host, allowing `ok.example`
        // except excluding `https://ok.example/admin` and `http://ok.example/secret`.
        struct RichProxyScope;
        impl ScopeEvaluator for RichProxyScope {
            fn evaluate(&self, candidate: &ScopeCandidate, _action: ScopeAction) -> ScopeDecision {
                match candidate {
                    ScopeCandidate::Url { url } if url.contains("/admin") => ScopeDecision::Deny {
                        reason: ScopeDenyReason::ExplicitlyExcluded {
                            rule_id: "ex-admin".into(),
                        },
                    },
                    ScopeCandidate::Url { url } if url.contains("/secret") => ScopeDecision::Deny {
                        reason: ScopeDenyReason::ExplicitlyExcluded {
                            rule_id: "ex-secret".into(),
                        },
                    },
                    ScopeCandidate::Url { url }
                        if url.contains("93.184.216.99") || url.contains("oos.example") =>
                    {
                        ScopeDecision::Deny {
                            reason: ScopeDenyReason::NotInScope,
                        }
                    }
                    ScopeCandidate::Ip { ip }
                        if *ip == IpAddr::V4(Ipv4Addr::new(93, 184, 216, 99)) =>
                    {
                        ScopeDecision::Deny {
                            reason: ScopeDenyReason::NotInScope,
                        }
                    }
                    ScopeCandidate::Ip { ip }
                        if *ip == IpAddr::V4(Ipv4Addr::new(93, 184, 216, 88)) =>
                    {
                        ScopeDecision::Deny {
                            reason: ScopeDenyReason::ExplicitlyExcluded {
                                rule_id: "ex-ip88".into(),
                            },
                        }
                    }
                    ScopeCandidate::Host { host } if host == "excluded-cname.example" => {
                        ScopeDecision::Deny {
                            reason: ScopeDenyReason::ExplicitlyExcluded {
                                rule_id: "ex-cname".into(),
                            },
                        }
                    }
                    ScopeCandidate::Host { host }
                        if host == "oos.example" || host == "93.184.216.99" =>
                    {
                        ScopeDecision::Deny {
                            reason: ScopeDenyReason::NotInScope,
                        }
                    }
                    _ => ScopeDecision::Allow {
                        program_id: "h1:rich".into(),
                        rule_id: "ok".into(),
                        eligible_for_bounty: true,
                    },
                }
            }
            fn evaluate_ip(&self, ip: IpAddr, _action: ScopeAction) -> ScopeDecision {
                if ip == IpAddr::V4(Ipv4Addr::new(198, 51, 100, 99)) {
                    ScopeDecision::Deny {
                        reason: ScopeDenyReason::ExplicitlyExcluded {
                            rule_id: "ex-ip".into(),
                        },
                    }
                } else {
                    ScopeDecision::Allow {
                        program_id: "h1:rich".into(),
                        rule_id: "ok".into(),
                        eligible_for_bounty: true,
                    }
                }
            }
            fn evaluate_cname_chain(&self, _: &[String], _: ScopeAction) -> ScopeDecision {
                ScopeDecision::Allow {
                    program_id: "h1:rich".into(),
                    rule_id: "ok".into(),
                    eligible_for_bounty: true,
                }
            }
            fn allow_loopback_sim(&self) -> bool {
                true
            }
        }

        // Spin up a local echo server so allowed plain-HTTP requests with bodies succeed.
        let echo_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind echo");
        let echo_port = echo_listener.local_addr().expect("echo addr").port();
        let echo_task = tokio::spawn(async move {
            while let Ok((mut s, _)) = echo_listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = [0_u8; 4096];
                    let _ = s.read(&mut buf).await;
                    let _ = s
                        .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                        .await;
                });
            }
        });

        let scope: Arc<dyn ScopeEvaluator> = Arc::new(RichProxyScope);
        let resolver: Arc<dyn ProxyDnsResolver> = Arc::new(SequenceDnsResolver::new(vec![
            vec![
                IpAddr::V4(Ipv4Addr::LOCALHOST)
            ];
            16
        ]));
        let rate_controller = Arc::new(EgressRateController::new(
            DualGcraLimiter::new(GcraQuota::new(200.0, 100), GcraQuota::new(200.0, 100), None),
            BackoffController::new(BackoffConfig::default()),
        ));
        let cfg = ProxyConfig {
            program_id: "h1:rich".into(),
            action: ScopeAction::ActiveSafe,
            policy: ProgramPolicy::default(),
            scope: scope.clone(),
            rate_controller: rate_controller.clone(),
            dns_resolver: resolver.clone(),
            allow_loopback_sim: true,
        };
        let opts = ProxyRuntimeOptions::default()
            .with_extra_connect_ports([echo_port])
            .with_body_read_timeout(Duration::from_millis(120))
            .with_connect_timeouts(Duration::from_millis(120), Duration::from_millis(250));
        let proxy = ScopeEgressProxy::start_with_options(cfg, opts, CancellationToken::new())
            .await
            .expect("start rich proxy");
        let auth = proxy.proxy_authorization_header();

        // 1. Direct `resolve_and_pin_target` branch coverage (IP URL deny, IP None NotInScope->Host deny,
        //    IP None Explicit deny, hostname hard-blocked, hostname None deny).
        let state = proxy.state.clone();
        assert_eq!(
            resolve_and_pin_target(&state, "93.184.216.99", 80, Some("http://93.184.216.99/a"))
                .await
                .unwrap_err()
                .status,
            403
        );
        assert_eq!(
            resolve_and_pin_target(&state, "93.184.216.99", 80, None)
                .await
                .unwrap_err()
                .status,
            403
        );
        assert_eq!(
            resolve_and_pin_target(&state, "93.184.216.88", 80, None)
                .await
                .unwrap_err()
                .status,
            403
        );
        assert_eq!(
            resolve_and_pin_target(&state, "metadata.google.internal", 80, None)
                .await
                .unwrap_err()
                .status,
            403
        );
        assert_eq!(
            resolve_and_pin_target(&state, "oos.example", 80, None)
                .await
                .unwrap_err()
                .status,
            403
        );
        assert_eq!(
            resolve_and_pin_target(&state, "oos.example", 80, Some("http://oos.example/p"))
                .await
                .unwrap_err()
                .status,
            403
        );
        // CNAME hop explicitly excluded via ScopeEvaluator::evaluate(Host) -> 403 DeniedDns.
        struct ExcludedCnameDns;
        #[async_trait]
        impl ProxyDnsResolver for ExcludedCnameDns {
            async fn resolve(&self, _host: &str, _port: u16) -> std::io::Result<Vec<IpAddr>> {
                Ok(vec![IpAddr::V4(Ipv4Addr::LOCALHOST)])
            }
            async fn resolve_with_cnames(
                &self,
                _host: &str,
                _port: u16,
            ) -> std::io::Result<(Vec<IpAddr>, Vec<String>)> {
                Ok((
                    vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
                    vec!["excluded-cname.example".into()],
                ))
            }
        }
        let cname_proxy = ScopeEgressProxy::start(
            ProxyConfig {
                program_id: "h1:cname".into(),
                action: ScopeAction::ActiveSafe,
                policy: ProgramPolicy::default(),
                scope: scope.clone(),
                rate_controller: rate_controller.clone(),
                dns_resolver: Arc::new(ExcludedCnameDns),
                allow_loopback_sim: true,
            },
            CancellationToken::new(),
        )
        .await
        .expect("start cname proxy");
        assert_eq!(
            resolve_and_pin_target(
                &cname_proxy.state,
                "ok.example",
                80,
                Some("http://ok.example/")
            )
            .await
            .unwrap_err()
            .decision,
            ProxyAuditDecision::DeniedDns
        );
        cname_proxy.shutdown().await;

        // 2. Plain HTTP hygiene, smuggling, oversized CL, canonicalized path & downgrade exclusions.
        let cases: &[(&str, &str)] = &[
            // Unparseable Host header (`[invalid`) on CONNECT -> hits `parse_host_header == None` arm
            (
                "CONNECT ok.example:443 HTTP/1.1\r\nHost: [invalid\r\nProxy-Authorization: AUTH\r\n\r\n",
                "HTTP/1.1 400",
            ),
            // Target passing raw hygiene check then failing `Url::parse` (invalid port 99999)
            (
                "GET http://ok.example:99999/a HTTP/1.1\r\nHost: ok.example\r\nProxy-Authorization: AUTH\r\n\r\n",
                "HTTP/1.1 400",
            ),
            // Plain HTTP port 0 / double slash / userinfo / backslash
            (
                "GET http://ok.example:0/a HTTP/1.1\r\nHost: ok.example:0\r\nProxy-Authorization: AUTH\r\n\r\n",
                "HTTP/1.1 400",
            ),
            (
                "GET http://ok.example//a HTTP/1.1\r\nHost: ok.example\r\nProxy-Authorization: AUTH\r\n\r\n",
                "HTTP/1.1 400",
            ),
            (
                "GET http://user:pass@ok.example/a HTTP/1.1\r\nHost: ok.example\r\nProxy-Authorization: AUTH\r\n\r\n",
                "HTTP/1.1 400",
            ),
            (
                "GET http://ok.example\\a HTTP/1.1\r\nHost: ok.example\r\nProxy-Authorization: AUTH\r\n\r\n",
                "HTTP/1.1 400",
            ),
            // Duplicate Host headers, unparseable Host header (`[invalid`), & Host mismatch
            (
                "GET http://ok.example/a HTTP/1.1\r\nHost: ok.example\r\nHost: ok.example\r\nProxy-Authorization: AUTH\r\n\r\n",
                "HTTP/1.1 400",
            ),
            (
                "GET http://ok.example/a HTTP/1.1\r\nHost: [invalid\r\nProxy-Authorization: AUTH\r\n\r\n",
                "HTTP/1.1 400",
            ),
            (
                "GET http://ok.example/a HTTP/1.1\r\nHost: other.example\r\nProxy-Authorization: AUTH\r\n\r\n",
                "HTTP/1.1 400",
            ),
            // Transfer-Encoding / non-digit CL / oversized CL
            (
                "POST http://ok.example/a HTTP/1.1\r\nHost: ok.example\r\nTransfer-Encoding: chunked\r\nProxy-Authorization: AUTH\r\n\r\n",
                "HTTP/1.1 400",
            ),
            (
                "POST http://ok.example/a HTTP/1.1\r\nHost: ok.example\r\nContent-Length: abc\r\nProxy-Authorization: AUTH\r\n\r\n",
                "HTTP/1.1 400",
            ),
            (
                "POST http://ok.example/a HTTP/1.1\r\nHost: ok.example\r\nContent-Length: 99999999\r\nProxy-Authorization: AUTH\r\n\r\n",
                "HTTP/1.1 413",
            ),
            // Canonicalized path (matrix param / uppercase / percent-encoded) exclusion -> 403
            (
                "GET http://ok.example/SeCrEt;v=1 HTTP/1.1\r\nHost: ok.example\r\nProxy-Authorization: AUTH\r\n\r\n",
                "HTTP/1.1 403",
            ),
            // Protocol-downgrade exclusion (`exclude https://ok.example/admin` blocks `http://ok.example/admin`) -> 403
            (
                "GET http://ok.example/admin HTTP/1.1\r\nHost: ok.example\r\nProxy-Authorization: AUTH\r\n\r\n",
                "HTTP/1.1 403",
            ),
        ];
        for (raw_tpl, expected_prefix) in cases {
            let req = raw_tpl.replace("AUTH", auth.as_str());
            let resp = send_raw_http(proxy.local_addr(), &req).await;
            assert!(
                resp.starts_with(expected_prefix),
                "req={raw_tpl:?} expected `{expected_prefix}`, got `{resp}`"
            );
        }

        // 3. Stalled request body triggers 408 Request Timeout.
        let mut slow_body = TcpStream::connect(proxy.local_addr())
            .await
            .expect("connect slow body");
        slow_body
            .write_all(
                format!(
                    "POST http://ok.example:{echo_port}/upload HTTP/1.1\r\n\
                     Host: ok.example:{echo_port}\r\n\
                     Content-Length: 100\r\n\
                     Proxy-Authorization: {}\r\n\r\npartial",
                    auth.as_str()
                )
                .as_bytes(),
            )
            .await
            .expect("write partial body");
        let mut body_timeout_resp = Vec::new();
        let _ = slow_body.read_to_end(&mut body_timeout_resp).await;
        assert!(
            String::from_utf8_lossy(&body_timeout_resp).starts_with("HTTP/1.1 408"),
            "expected 408 on slow body, got {}",
            String::from_utf8_lossy(&body_timeout_resp)
        );

        // 4. Premature EOF during body triggers 400 Bad Request.
        let mut eof_body = TcpStream::connect(proxy.local_addr())
            .await
            .expect("connect eof body");
        eof_body
            .write_all(
                format!(
                    "POST http://ok.example:{echo_port}/upload HTTP/1.1\r\n\
                     Host: ok.example:{echo_port}\r\n\
                     Content-Length: 50\r\n\
                     Proxy-Authorization: {}\r\n\r\nhi",
                    auth.as_str()
                )
                .as_bytes(),
            )
            .await
            .expect("write eof body");
        let _ = eof_body.shutdown().await;
        let mut eof_resp = Vec::new();
        let _ = eof_body.read_to_end(&mut eof_resp).await;
        assert!(String::from_utf8_lossy(&eof_resp).starts_with("HTTP/1.1 400"));

        // 5. CONNECT pipelined body_prefix forwarded upstream cleanly.
        let mut conn_pipe = TcpStream::connect(proxy.local_addr())
            .await
            .expect("connect pipelined");
        conn_pipe
            .write_all(
                format!(
                    "CONNECT ok.example:{echo_port} HTTP/1.1\r\n\
                     Host: ok.example:{echo_port}\r\n\
                     Proxy-Authorization: {}\r\n\r\nGET / HTTP/1.1\r\nHost: ok.example\r\n\r\n",
                    auth.as_str()
                )
                .as_bytes(),
            )
            .await
            .expect("write pipelined connect");
        let mut pipe_resp = Vec::new();
        let _ = tokio::time::timeout(
            Duration::from_millis(400),
            conn_pipe.read_to_end(&mut pipe_resp),
        )
        .await;
        assert!(
            String::from_utf8_lossy(&pipe_resp).starts_with("HTTP/1.1 200 Connection Established")
        );

        // 6. Upstream total_timeout exceeded across slow chunks triggers 504 before sent_any_bytes,
        //    and upstream immediate drop on large POST triggers upstream write error 502.
        let slow_tot_listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind slow tot");
        let slow_tot_port = slow_tot_listener
            .local_addr()
            .expect("slow tot addr")
            .port();
        let slow_tot_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = slow_tot_listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = [0_u8; 1024];
                    let _ = sock.read(&mut buf).await;
                    tokio::time::sleep(Duration::from_millis(250)).await;
                });
            }
        });
        let drop_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind drop");
        let drop_port = drop_listener.local_addr().expect("drop addr").port();
        let drop_task = tokio::spawn(async move {
            while let Ok((sock, _)) = drop_listener.accept().await {
                drop(sock);
            }
        });
        let cfg_zero_tot = ProxyConfig {
            program_id: "h1:zero".into(),
            action: ScopeAction::ActiveSafe,
            policy: ProgramPolicy::default(),
            scope: scope.clone(),
            rate_controller: rate_controller.clone(),
            dns_resolver: resolver.clone(),
            allow_loopback_sim: true,
        };
        let zero_opts = ProxyRuntimeOptions {
            upstream_read_timeout: Duration::from_millis(80),
            upstream_total_timeout: Duration::ZERO,
            ..ProxyRuntimeOptions::default()
        };
        let proxy_zero =
            ScopeEgressProxy::start_with_options(cfg_zero_tot, zero_opts, CancellationToken::new())
                .await
                .expect("start zero proxy");
        let auth_zero = proxy_zero.proxy_authorization_header();
        let r_zero = send_raw_http(
            proxy_zero.local_addr(),
            &format!(
                "GET http://ok.example:{slow_tot_port}/zero HTTP/1.1\r\n\
                 Host: ok.example:{slow_tot_port}\r\n\
                 Proxy-Authorization: {}\r\n\r\n",
                auth_zero.as_str()
            ),
        )
        .await;
        assert!(
            r_zero.starts_with("HTTP/1.1 504"),
            "expected 504 on upstream total timeout, got: {r_zero}"
        );
        // Large POST to immediate-RST upstream triggers upstream write failure 502.
        let big_body = "X".repeat(256 * 1024);
        let r_rst = send_raw_http(
            proxy.local_addr(),
            &format!(
                "POST http://ok.example:{drop_port}/rst HTTP/1.1\r\n\
                 Host: ok.example:{drop_port}\r\n\
                 Content-Length: {}\r\n\
                 Proxy-Authorization: {}\r\n\r\n{big_body}",
                big_body.len(),
                auth.as_str()
            ),
        )
        .await;
        assert!(r_rst.starts_with("HTTP/1.1 502") || r_rst.is_empty());
        proxy_zero.shutdown().await;
        slow_tot_task.abort();
        drop_task.abort();

        // 7. Helper coverage: `parse_host_header` IPv6, `format_host_for_header`, `status_reason`, `ProxyRuntimeOptions`.
        assert_eq!(
            parse_host_header("[::1]:8443"),
            Some(("::1".into(), Some(8443)))
        );
        assert_eq!(parse_host_header("[::1]"), Some(("::1".into(), None)));
        assert_eq!(parse_host_header(""), None);
        assert_eq!(
            format_host_for_header(&Url::parse("http://[::1]:8080/x").expect("v6")),
            "[::1]"
        );
        assert_eq!(
            format_host_for_header(&Url::parse("http://93.184.216.34/x").expect("v4")),
            "93.184.216.34"
        );
        for code in [400, 403, 407, 408, 413, 429, 431, 502, 503, 504, 599] {
            assert!(!status_reason(code).is_empty());
        }
        let custom_opts = ProxyRuntimeOptions::default()
            .with_allowed_connect_ports([443, 0])
            .with_path_excluded_host("Ex.Example", Some(443))
            .with_path_restricted_host("OnlyPath.Example");
        assert!(custom_opts.allowed_connect_ports.contains(&443));
        assert!(!custom_opts.allowed_connect_ports.contains(&0));

        proxy.shutdown().await;
        echo_task.abort();
    }
}
