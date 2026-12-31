//! Unconditional SSRF/IMDS/private-network IPv4 & IPv6 hard-blocks, 100%-RRset DNS
//! validation, [`ScopeEvaluator`] trait, [`HardBlockOnlyResolver`] (for public feeds),
//! [`PinnedScopeResolver`] (for all target-touching HTTP clients), and bounded HTTP body reading.
//!
//! Closes TOCTOU DNS rebinding, ambiguous IP literal tricks, path-traversal parser differentials,
//! and 3xx redirect escapes:
//! - Both resolvers perform a single DNS lookup and validate 100% of returned IPs before
//!   returning pinned [`SocketAddr`]s to `reqwest`.
//! - Both HTTP builders set `reqwest::redirect::Policy::none()`.
//! - `allow_loopback_sim` defaults strictly to `false` and must only be enabled for
//!   explicit local digital-twin tests or offline demos.

use std::collections::BTreeSet;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::redirect::Policy as RedirectPolicy;
use reqwest::{Method, RequestBuilder};
use serde::{Deserialize, Serialize};
use url::{Host, Url};

use crate::error::{CoreError, ScopeDenyReason};

/// Action class checked against [`ScopeEvaluator`] and program `AutomationPolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScopeAction {
    /// Passive discovery (CT logs, Chaos, DNS passive feeds, archive URLs).
    Passive,
    /// Active non-destructive probing (DNS resolution, HTTP/TLS fingerprinting, crawl, safe templates).
    ActiveSafe,
    /// Authorized opt-in read-only multi-role auth differential check.
    AuthorizedAuthDiff,
    /// Local shallow clone + static analysis of an in-scope `SourceRepo`.
    WhiteboxRepo,
}

impl ScopeAction {
    /// Returns `true` if this action sends active network traffic to target infrastructure.
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::ActiveSafe | Self::AuthorizedAuthDiff)
    }
}

/// Candidate target submitted to [`ScopeEvaluator::evaluate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScopeCandidate {
    /// Hostname / FQDN (e.g. `"api.example.com"`).
    Host {
        /// Domain or hostname string.
        host: String,
    },
    /// Full HTTP/HTTPS URL (host + optional port + path).
    Url {
        /// URL string.
        url: String,
    },
    /// Resolved IPv4 or IPv6 literal.
    Ip {
        /// IP address.
        ip: IpAddr,
    },
    /// Source code repository (`repo:host/org/repo` or URL).
    SourceRepo {
        /// Repository identifier.
        repo: String,
    },
}

/// Fail-closed verdict returned by [`ScopeEvaluator`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum ScopeDecision {
    /// Authorized under the matched include rule.
    Allow {
        /// Owning program ID.
        program_id: String,
        /// Matched canonical rule ID.
        rule_id: String,
        /// True if the matched rule is eligible for monetary bounty.
        eligible_for_bounty: bool,
    },
    /// Denied with explicit fail-closed reason.
    Deny {
        /// Structured denial reason.
        reason: ScopeDenyReason,
    },
}

impl ScopeDecision {
    /// Returns `true` iff this decision is [`ScopeDecision::Allow`].
    #[must_use]
    pub const fn is_allowed(&self) -> bool {
        matches!(self, Self::Allow { .. })
    }
}

/// Authoritative fail-closed scope evaluation trait implemented by `lodestone-scope::CompiledScopeAst`.
pub trait ScopeEvaluator: Send + Sync {
    /// Evaluates a candidate host, URL, IP, or source repo for the requested [`ScopeAction`].
    fn evaluate(&self, candidate: &ScopeCandidate, action: ScopeAction) -> ScopeDecision;

    /// Evaluates a resolved IP address against unconditional hard-blocks and program CIDR exclusions.
    fn evaluate_ip(&self, ip: IpAddr, action: ScopeAction) -> ScopeDecision;

    /// Evaluates every CNAME hop in a DNS RRset against hard-blocked metadata hostnames and
    /// program exclusions (per `#14 §5`).
    fn evaluate_cname_chain(&self, cnames: &[String], action: ScopeAction) -> ScopeDecision;

    /// Evaluates a proxy `CONNECT` tunnel destination `(host, port)` fail-closed.
    ///
    /// Defaults to evaluating the host or IP literal via [`Self::evaluate`]. Implementations
    /// tracking URL-path restrictions or wildcard URL exclusions (such as
    /// `lodestone_scope::CompiledScopeAst`) override this to enforce full host/port/path safety.
    fn evaluate_connect_target(&self, host: &str, port: u16, action: ScopeAction) -> ScopeDecision {
        let _ = port;
        let trimmed = host
            .trim()
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(host.trim());
        let candidate = if let Ok(ip) = trimmed.parse::<IpAddr>() {
            ScopeCandidate::Ip { ip }
        } else {
            ScopeCandidate::Host {
                host: host.to_string(),
            }
        };
        self.evaluate(&candidate, action)
    }

    /// Returns whether local loopback simulation is explicitly enabled (always `false` in production).
    fn allow_loopback_sim(&self) -> bool {
        false
    }
}

/// Checks if an IPv4 address belongs to any unconditional hard-blocked infrastructure range.
///
/// Covers (`#14 §5`):
/// - `0.0.0.0/8` (unspecified)
/// - `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16` (RFC 1918 private)
/// - `100.64.0.0/10` (CGNAT) and `100.100.100.200/32` (Alibaba Cloud IMDS)
/// - `127.0.0.0/8` (loopback, permitted ONLY when `allow_loopback_sim == true`)
/// - `169.254.0.0/16` (link-local & AWS/GCP/Azure/ECS IMDS `169.254.169.254`, `169.254.170.2`)
/// - `192.0.0.0/24` (IETF protocol assignments)
/// - `192.88.99.0/24` (deprecated 6to4 relay anycast, RFC 7526)
/// - `198.18.0.0/15` (benchmarking)
/// - `224.0.0.0/4` (multicast)
/// - `240.0.0.0/4` (reserved & limited broadcast `255.255.255.255`)
#[must_use]
pub const fn is_hard_blocked_ipv4(ip: Ipv4Addr, allow_loopback_sim: bool) -> Option<&'static str> {
    let o = ip.octets();
    if o[0] == 127 {
        if allow_loopback_sim {
            return None;
        }
        return Some("loopback_v4");
    }
    if o[0] == 0 {
        return Some("unspecified_v4");
    }
    if o[0] == 10 {
        return Some("rfc1918_10");
    }
    if o[0] == 100 && o[1] == 100 && o[2] == 100 && o[3] == 200 {
        return Some("cloud_imds_alibaba");
    }
    if o[0] == 100 && (o[1] & 0b1100_0000) == 64 {
        return Some("cgnat");
    }
    if o[0] == 169 && o[1] == 254 {
        return Some("link_local_or_imds_v4");
    }
    if o[0] == 172 && matches!(o[1], 16..=31) {
        return Some("rfc1918_172");
    }
    if o[0] == 192 && o[1] == 0 && o[2] == 0 {
        return Some("ietf_protocol_v4");
    }
    if o[0] == 192 && o[1] == 88 && o[2] == 99 {
        return Some("6to4_relay_anycast_v4");
    }
    if o[0] == 192 && o[1] == 168 {
        return Some("rfc1918_192");
    }
    if o[0] == 198 && (o[1] == 18 || o[1] == 19) {
        return Some("benchmark_v4");
    }
    if matches!(o[0], 224..=239) {
        return Some("multicast_v4");
    }
    if o[0] >= 240 {
        return Some("reserved_or_broadcast_v4");
    }
    None
}

/// Checks if an IPv6 address belongs to any unconditional hard-blocked infrastructure range.
///
/// Covers (`#14 §5`):
/// - `::/128` (unspecified)
/// - `::1/128` (loopback, permitted ONLY when `allow_loopback_sim == true`)
/// - `::ffff:0:0/96` (IPv4-mapped IPv6 — unconditionally blocked unless loopback sim)
/// - `::ffff:0:0:0/96` (RFC 2765 / RFC 8215 SIIT IPv4-translated — unconditionally blocked)
/// - `::/96` (deprecated IPv4-compatible `::0.0.0.0/96` — unconditionally blocked)
/// - `64:ff9b::/96` (RFC 6052 well-known NAT64 — unconditionally blocked)
/// - `64:ff9b:1::/48` (RFC 8215 local-use NAT64 — unconditionally blocked)
/// - `100::/64` (discard-only)
/// - `2001::/32` (Teredo tunneling — unconditionally blocked)
/// - `2001:2::/48` (RFC 5180 benchmarking — unconditionally blocked)
/// - `2001:10::/28`, `2001:20::/28` (ORCHID / ORCHIDv2 — unconditionally blocked)
/// - `2002::/16` (6to4 tunneling — unconditionally blocked)
/// - `fd00:ec2::254/128` (AWS IPv6 IMDS) & `fc00::/7` (ULA)
/// - `fe80::/10` (link-local) & `fec0::/10` (deprecated RFC 3879 site-local)
/// - `ff00::/8` (multicast)
#[must_use]
pub const fn is_hard_blocked_ipv6(ip: Ipv6Addr, allow_loopback_sim: bool) -> Option<&'static str> {
    let s = ip.segments();

    // ::1 loopback
    if s[0] == 0
        && s[1] == 0
        && s[2] == 0
        && s[3] == 0
        && s[4] == 0
        && s[5] == 0
        && s[6] == 0
        && s[7] == 1
    {
        if allow_loopback_sim {
            return None;
        }
        return Some("loopback_v6");
    }

    // :: unspecified
    if s[0] == 0
        && s[1] == 0
        && s[2] == 0
        && s[3] == 0
        && s[4] == 0
        && s[5] == 0
        && s[6] == 0
        && s[7] == 0
    {
        return Some("unspecified_v6");
    }

    // ::ffff:0:0/96 IPv4-mapped IPv6
    if s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0xffff {
        let embedded = Ipv4Addr::new(
            (s[6] >> 8) as u8,
            (s[6] & 0xff) as u8,
            (s[7] >> 8) as u8,
            (s[7] & 0xff) as u8,
        );
        if allow_loopback_sim && embedded.octets()[0] == 127 {
            return None;
        }
        return Some("ipv4_mapped_v6");
    }

    // ::ffff:0:0:0/96 IPv4-translated SIIT (RFC 2765)
    if s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0xffff && s[5] == 0 {
        return Some("ipv4_translated_v6");
    }

    // ::/96 deprecated IPv4-compatible (::0.0.0.0/96)
    if s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0 {
        return Some("ipv4_compatible_v6");
    }

    // 64:ff9b::/96 RFC 6052 NAT64
    if s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0 {
        return Some("nat64_rfc6052");
    }

    // 64:ff9b:1::/48 RFC 8215 local-use NAT64
    if s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0x0001 {
        return Some("nat64_rfc8215");
    }

    // 100::/64 discard prefix
    if s[0] == 0x0100 && s[1] == 0 && s[2] == 0 && s[3] == 0 {
        return Some("discard_v6");
    }

    // 2001::/32 Teredo
    if s[0] == 0x2001 && s[1] == 0x0000 {
        return Some("teredo_v6");
    }

    // 2001:2::/48 Benchmarking (RFC 5180)
    if s[0] == 0x2001 && s[1] == 0x0002 && s[2] == 0x0000 {
        return Some("benchmark_v6");
    }

    // 2001:10::/28 ORCHID (RFC 4843)
    if s[0] == 0x2001 && (s[1] & 0xfff0) == 0x0010 {
        return Some("orchid_v6");
    }

    // 2001:20::/28 ORCHIDv2 (RFC 7343)
    if s[0] == 0x2001 && (s[1] & 0xfff0) == 0x0020 {
        return Some("orchid_v2_v6");
    }

    // 2002::/16 6to4
    if s[0] == 0x2002 {
        return Some("6to4_v6");
    }

    // fd00:ec2::254 AWS IPv6 IMDS (explicit tag before general ULA)
    if s[0] == 0xfd00
        && s[1] == 0x0ec2
        && s[2] == 0
        && s[3] == 0
        && s[4] == 0
        && s[5] == 0
        && s[6] == 0
        && s[7] == 0x0254
    {
        return Some("cloud_imds_aws_v6");
    }

    // fc00::/7 Unique Local Address (ULA)
    if (s[0] & 0xfe00) == 0xfc00 {
        return Some("ula_v6");
    }

    // fe80::/10 Link-local
    if (s[0] & 0xffc0) == 0xfe80 {
        return Some("link_local_v6");
    }

    // fec0::/10 Deprecated site-local (RFC 3879)
    if (s[0] & 0xffc0) == 0xfec0 {
        return Some("site_local_v6");
    }

    // ff00::/8 Multicast
    if (s[0] & 0xff00) == 0xff00 {
        return Some("multicast_v6");
    }

    None
}

/// Checks any [`IpAddr`] against all unconditional IPv4 & IPv6 hard-blocks.
#[must_use]
pub const fn is_hard_blocked_ip(ip: IpAddr, allow_loopback_sim: bool) -> Option<&'static str> {
    match ip {
        IpAddr::V4(v4) => is_hard_blocked_ipv4(v4, allow_loopback_sim),
        IpAddr::V6(v6) => is_hard_blocked_ipv6(v6, allow_loopback_sim),
    }
}

/// Parses POSIX `inet_aton` / WHATWG URL 1-to-4 part decimal, octal (`0...`), or hex (`0x...`)
/// IPv4 literals (e.g. `2130706433`, `0x7f000001`, `0177.0.0.1`, `169.254.43518`).
///
/// Returns `None` for normal DNS hostnames containing non-numeric labels.
#[must_use]
pub fn parse_ambiguous_ipv4_literal(raw: &str) -> Option<Ipv4Addr> {
    let trimmed = raw.trim().trim_end_matches('.');
    if trimmed.is_empty() {
        return None;
    }
    let mut parts = [0_u64; 4];
    let mut count = 0_usize;
    for seg in trimmed.split('.') {
        if count >= 4 || seg.is_empty() {
            return None;
        }
        let val = parse_ipv4_part(seg)?;
        parts[count] = val;
        count += 1;
    }
    if count == 0 {
        return None;
    }
    for &p in &parts[..count - 1] {
        if p > 0xff {
            return None;
        }
    }
    let last = parts[count - 1];
    let addr_u32: u32 = match count {
        1 => u32::try_from(last).ok()?,
        2 => {
            if last > 0x00ff_ffff {
                return None;
            }
            ((parts[0] as u32) << 24) | (last as u32)
        }
        3 => {
            if last > 0xffff {
                return None;
            }
            ((parts[0] as u32) << 24) | ((parts[1] as u32) << 16) | (last as u32)
        }
        4 => {
            if last > 0xff {
                return None;
            }
            ((parts[0] as u32) << 24)
                | ((parts[1] as u32) << 16)
                | ((parts[2] as u32) << 8)
                | (last as u32)
        }
        _ => return None,
    };
    Some(Ipv4Addr::from(addr_u32))
}

fn parse_ipv4_part(seg: &str) -> Option<u64> {
    let bytes = seg.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    if bytes.len() >= 2 && bytes[0] == b'0' && matches!(bytes[1], b'x' | b'X') {
        let hex_part = &seg[2..];
        if hex_part.is_empty() || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u64::from_str_radix(hex_part, 16).ok()
    } else if bytes.len() >= 2 && bytes[0] == b'0' {
        if !bytes.iter().all(|b| matches!(b, b'0'..=b'7')) {
            return None;
        }
        u64::from_str_radix(seg, 8).ok()
    } else {
        if !bytes.iter().all(u8::is_ascii_digit) {
            return None;
        }
        seg.parse::<u64>().ok()
    }
}

/// Returns `true` if `hostname` matches a hard-blocked cloud metadata hostname, loopback alias,
/// IDNA-obfuscated metadata/IP literal, IPv6 zone-ID host, or hard-blocked IPv4/IPv6 literal
/// (including decimal/octal/hex IPv4 encodings).
#[must_use]
pub fn is_hard_blocked_hostname(hostname: &str, allow_loopback_sim: bool) -> bool {
    let trimmed = hostname.trim();
    if trimmed.is_empty() {
        return true;
    }
    // Reject control bytes, whitespace, slashes, backslashes, userinfo `@`, zone-ID `%`,
    // or URL query/fragment delimiters `?` / `#`.
    if trimmed
        .bytes()
        .any(|b| b <= 0x20 || b == 0x7f || matches!(b, b'%' | b'@' | b'/' | b'\\' | b'?' | b'#'))
    {
        return true;
    }

    // Strip optional IPv6 brackets `[...]` before IDNA/IP checks.
    if trimmed.starts_with('[') || trimmed.ends_with(']') {
        let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
            return true;
        };
        if let Ok(v6) = inner.parse::<Ipv6Addr>() {
            return is_hard_blocked_ipv6(v6, allow_loopback_sim).is_some();
        }
        return true;
    }

    // Bare IPv6 literal (e.g. `::1`, `fd00:ec2::254`).
    if trimmed.contains(':') {
        if let Ok(v6) = trimmed.parse::<Ipv6Addr>() {
            return is_hard_blocked_ipv6(v6, allow_loopback_sim).is_some();
        }
        return true;
    }

    // Normalize non-ASCII Unicode/IDNA (defeats fullwidth digits, ideographic full stop U+3002,
    // and UTS#46 homoglyph tricks like `ｌｏｃａｌｈｏｓｔ` or `169。254。169。254`).
    let ascii = if trimmed.is_ascii() {
        trimmed.to_ascii_lowercase()
    } else {
        match idna::domain_to_ascii(trimmed) {
            Ok(a) => a.to_ascii_lowercase(),
            Err(_) => return true,
        }
    };

    let norm = ascii.trim_end_matches('.');
    if norm.is_empty() {
        return true;
    }

    // Detect dotted-quad, decimal, octal, and hex IPv4 literals.
    if let Some(v4) = parse_ambiguous_ipv4_literal(norm) {
        return is_hard_blocked_ipv4(v4, allow_loopback_sim).is_some();
    }

    if norm == "localhost"
        || norm.ends_with(".localhost")
        || norm == "localhost.localdomain"
        || norm.ends_with(".localhost.localdomain")
        || norm == "ip6-localhost"
        || norm == "ip6-loopback"
    {
        return !allow_loopback_sim;
    }

    matches!(
        norm,
        "metadata"
            | "metadata.google.internal"
            | "metadata.goog"
            | "metadata.azure.internal"
            | "metadata.tencentyun.com"
            | "metadata.packet.net"
            | "metadata.platformequinix.com"
            | "metadata.nic.internal"
            | "instance-data"
            | "instance-data.ec2.internal"
            | "169.254.169.254"
            | "169.254.170.2"
            | "100.100.100.200"
    ) || norm.ends_with(".metadata.google.internal")
        || norm.ends_with(".metadata.goog")
        || norm.ends_with(".instance-data.ec2.internal")
        || (norm.ends_with(".internal")
            && (norm.starts_with("metadata.") || norm.starts_with("instance-data.")))
}

/// Validates an entire DNS RRset (`a[]` + `aaaa[]`): fails closed if empty or if ANY IP
/// in a mixed RRset is hard-blocked (`#12 §3.1`, `#14 §5`).
///
/// # Errors
/// Returns [`ScopeDenyReason::MixedPrivateResolution`] on empty or tainted RRsets.
pub fn validate_resolved_rrset(
    ips: &[IpAddr],
    allow_loopback_sim: bool,
) -> Result<(), ScopeDenyReason> {
    if ips.is_empty() {
        return Err(ScopeDenyReason::MixedPrivateResolution {
            detail: "DNS resolution returned zero IP addresses".into(),
        });
    }
    for &ip in ips {
        if let Some(cat) = is_hard_blocked_ip(ip, allow_loopback_sim) {
            return Err(ScopeDenyReason::MixedPrivateResolution {
                detail: format!("RRset contains hard-blocked IP {ip} ({cat})"),
            });
        }
    }
    Ok(())
}

/// Single-lookup DNS resolver for public scope-feed connectors (`HardBlockOnlyResolver`).
///
/// Enforces:
/// 1. Exact host membership in `allowed_feed_hosts` (if non-empty).
/// 2. Unconditional hard-blocked hostname check.
/// 3. Single DNS resolution + 100%-RRset hard-blocked IP verification.
#[derive(Debug, Clone)]
pub struct HardBlockOnlyResolver {
    allowed_feed_hosts: BTreeSet<String>,
    allow_loopback_sim: bool,
}

impl HardBlockOnlyResolver {
    /// Creates a new [`HardBlockOnlyResolver`] pinned to `allowed_feed_hosts`.
    #[must_use]
    pub fn new<I, S>(allowed_feed_hosts: I, allow_loopback_sim: bool) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let set = allowed_feed_hosts
            .into_iter()
            .map(|h| h.into().trim().trim_end_matches('.').to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect();
        Self {
            allowed_feed_hosts: set,
            allow_loopback_sim,
        }
    }
}

impl Resolve for HardBlockOnlyResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name
            .as_str()
            .trim()
            .trim_end_matches('.')
            .to_ascii_lowercase();
        let allowed = self.allowed_feed_hosts.clone();
        let allow_loopback = self.allow_loopback_sim;

        Box::pin(async move {
            if !allowed.is_empty() && !allowed.contains(&host) {
                return Err(Box::new(ScopeDenyReason::FeedHostNotAllowed { host })
                    as Box<dyn std::error::Error + Send + Sync>);
            }
            if is_hard_blocked_hostname(&host, allow_loopback) {
                return Err(Box::new(ScopeDenyReason::HardBlockedInfra {
                    category: "blocked_hostname".into(),
                    value: host,
                })
                    as Box<dyn std::error::Error + Send + Sync>);
            }

            let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0))
                .await
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?
                .collect();
            let ips: Vec<IpAddr> = addrs.iter().map(SocketAddr::ip).collect();
            validate_resolved_rrset(&ips, allow_loopback)
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;

            let iter: Addrs = Box::new(addrs.into_iter());
            Ok(iter)
        })
    }
}

/// Single-lookup DNS resolver for ALL target-touching HTTP clients (`PinnedScopeResolver`).
///
/// Enforces:
/// 1. `ScopeEvaluator::evaluate(Host, action)` pre-DNS check.
/// 2. Unconditional hard-blocked hostname check.
/// 3. Single DNS lookup + 100%-RRset hard-blocked IP check + per-IP `ScopeEvaluator::evaluate_ip`.
/// 4. Returns pinned [`SocketAddr`]s directly to `reqwest` so a second DNS lookup never occurs.
pub struct PinnedScopeResolver {
    scope: Arc<dyn ScopeEvaluator>,
    action: ScopeAction,
    allow_loopback_sim: bool,
}

impl std::fmt::Debug for PinnedScopeResolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedScopeResolver")
            .field("action", &self.action)
            .field("allow_loopback_sim", &self.allow_loopback_sim)
            .finish()
    }
}

impl PinnedScopeResolver {
    /// Creates a new [`PinnedScopeResolver`] wrapping an authoritative [`ScopeEvaluator`].
    #[must_use]
    pub fn new(
        scope: Arc<dyn ScopeEvaluator>,
        action: ScopeAction,
        allow_loopback_sim: bool,
    ) -> Self {
        Self {
            scope,
            action,
            allow_loopback_sim,
        }
    }
}

impl Resolve for PinnedScopeResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name
            .as_str()
            .trim()
            .trim_end_matches('.')
            .to_ascii_lowercase();
        let scope = Arc::clone(&self.scope);
        let action = self.action;
        let allow_loopback = self.allow_loopback_sim || scope.allow_loopback_sim();

        Box::pin(async move {
            if is_hard_blocked_hostname(&host, allow_loopback) {
                return Err(Box::new(ScopeDenyReason::HardBlockedInfra {
                    category: "blocked_hostname".into(),
                    value: host,
                })
                    as Box<dyn std::error::Error + Send + Sync>);
            }

            if let ScopeDecision::Deny { reason } =
                scope.evaluate(&ScopeCandidate::Host { host: host.clone() }, action)
            {
                return Err(Box::new(reason) as Box<dyn std::error::Error + Send + Sync>);
            }

            let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0))
                .await
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?
                .collect();
            let ips: Vec<IpAddr> = addrs.iter().map(SocketAddr::ip).collect();
            validate_resolved_rrset(&ips, allow_loopback)
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;

            for ip in ips {
                if let ScopeDecision::Deny { reason } = scope.evaluate_ip(ip, action) {
                    return Err(Box::new(reason) as Box<dyn std::error::Error + Send + Sync>);
                }
            }

            let iter: Addrs = Box::new(addrs.into_iter());
            Ok(iter)
        })
    }
}

fn contains_encoded_path_evasion(path: &str) -> bool {
    if path.starts_with("//") {
        return true;
    }
    let bytes = path.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let h1 = bytes[i + 1].to_ascii_lowercase();
            let h2 = bytes[i + 2].to_ascii_lowercase();
            if matches!((h1, h2), (b'2', b'f') | (b'5', b'c') | (b'0', b'0')) {
                return true;
            }
        }
    }
    // Check each `/`-delimited path segment after decoding `%2e`/`%2E` -> `.` so
    // `/v2/%2e%2e/admin`, `/v2/.%2e/admin`, and `/v2/%2e/admin` cannot evade UrlPrefix rules.
    for seg in path.split('/') {
        if seg.is_empty() || !seg.contains('%') {
            continue;
        }
        let mut decoded = String::with_capacity(seg.len());
        let sb = seg.as_bytes();
        let mut idx = 0;
        while idx < sb.len() {
            if sb[idx] == b'%'
                && idx + 2 < sb.len()
                && sb[idx + 1] == b'2'
                && sb[idx + 2].eq_ignore_ascii_case(&b'e')
            {
                decoded.push('.');
                idx += 3;
            } else {
                decoded.push(sb[idx] as char);
                idx += 1;
            }
        }
        if decoded == "." || decoded == ".." {
            return true;
        }
    }
    false
}

fn parse_and_check_url_hygiene(raw_url: &str) -> Result<Url, ScopeDenyReason> {
    if raw_url.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: "URL contains control bytes or raw whitespace".into(),
        });
    }
    let pre_query = raw_url.split(['?', '#']).next().unwrap_or(raw_url);
    if pre_query.contains('\\') {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: "URL authority or path contains raw backslash `\\`".into(),
        });
    }
    let Some((raw_scheme, after_scheme)) = pre_query.split_once("://") else {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!("URL `{raw_url}` must contain strict `scheme://authority` separator"),
        });
    };
    if !raw_scheme.eq_ignore_ascii_case("http") && !raw_scheme.eq_ignore_ascii_case("https") {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!("unsupported URL scheme `{raw_scheme}`"),
        });
    }
    let (authority, raw_path) = match after_scheme.find('/') {
        Some(idx) => (&after_scheme[..idx], &after_scheme[idx..]),
        None => (after_scheme, ""),
    };
    if authority.is_empty() {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!("URL `{raw_url}` has empty authority (missing host or triple-slash)"),
        });
    }
    if authority.contains('@') {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: "URL userinfo (`@`) is forbidden".into(),
        });
    }
    if authority.contains('%') {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: "URL authority contains percent-encoding or IPv6 zone-ID".into(),
        });
    }
    // Check raw path BEFORE `Url::parse` normalizes `%2e%2e` so reverse-proxy
    // parser differentials are blocked fail-closed.
    if !raw_path.is_empty() && contains_encoded_path_evasion(raw_path) {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!(
                "raw URL path `{raw_path}` contains encoded traversal, slash, NUL, or double-slash evasion"
            ),
        });
    }

    let parsed = Url::parse(raw_url).map_err(|e| ScopeDenyReason::MalformedCandidate {
        detail: format!("invalid URL `{raw_url}`: {e}"),
    })?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!("unsupported URL scheme `{}`", parsed.scheme()),
        });
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: "URL userinfo (`user:pass@`) is forbidden".into(),
        });
    }
    if parsed.port() == Some(0) {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: "URL port 0 is forbidden".into(),
        });
    }
    if parsed.host().is_none() {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: "URL has no host".into(),
        });
    }
    if parsed.host_str().is_some_and(|h| h.contains('%')) {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: "URL host contains percent-encoding or zone-ID".into(),
        });
    }
    if contains_encoded_path_evasion(parsed.path()) {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!(
                "URL path `{}` contains encoded traversal, slash, NUL, or double-slash evasion",
                parsed.path()
            ),
        });
    }
    Ok(parsed)
}

/// Pre-flight URL validation for public scope/CT feeds (`FeedHttpClient`).
///
/// Closes the `reqwest`/`hyper` literal-IP `Resolve` bypass by validating literal IPv4/IPv6
/// URLs against [`is_hard_blocked_ip`], checking blocked metadata hostnames, rejecting
/// non-HTTP(S) schemes, userinfo, backslashes, port `0`, encoded path evasions, and plaintext
/// HTTP downgrade (unless `allow_loopback_sim` is `true`), and enforcing the pinned
/// `allowed_feed_hosts` set before any socket connection is attempted.
///
/// # Errors
/// Returns [`ScopeDenyReason`] on any malformed, hard-blocked, or non-allowlisted URL.
pub fn validate_feed_url(
    raw_url: &str,
    allowed_feed_hosts: &BTreeSet<String>,
    allow_loopback_sim: bool,
) -> Result<Url, ScopeDenyReason> {
    let parsed = parse_and_check_url_hygiene(raw_url)?;
    match parsed.host() {
        Some(Host::Ipv4(v4)) => {
            let ip = IpAddr::V4(v4);
            if let Some(cat) = is_hard_blocked_ip(ip, allow_loopback_sim) {
                return Err(ScopeDenyReason::HardBlockedInfra {
                    category: cat.into(),
                    value: ip.to_string(),
                });
            }
            let host_str = v4.to_string();
            if !allowed_feed_hosts.is_empty() && !allowed_feed_hosts.contains(&host_str) {
                return Err(ScopeDenyReason::FeedHostNotAllowed { host: host_str });
            }
        }
        Some(Host::Ipv6(v6)) => {
            let ip = IpAddr::V6(v6);
            if let Some(cat) = is_hard_blocked_ip(ip, allow_loopback_sim) {
                return Err(ScopeDenyReason::HardBlockedInfra {
                    category: cat.into(),
                    value: ip.to_string(),
                });
            }
            let host_str = v6.to_string();
            if !allowed_feed_hosts.is_empty() && !allowed_feed_hosts.contains(&host_str) {
                return Err(ScopeDenyReason::FeedHostNotAllowed { host: host_str });
            }
        }
        Some(Host::Domain(domain)) => {
            let norm = domain.trim().trim_end_matches('.').to_ascii_lowercase();
            if is_hard_blocked_hostname(&norm, allow_loopback_sim) {
                return Err(ScopeDenyReason::HardBlockedInfra {
                    category: "blocked_hostname".into(),
                    value: norm,
                });
            }
            if !allowed_feed_hosts.is_empty() && !allowed_feed_hosts.contains(&norm) {
                return Err(ScopeDenyReason::FeedHostNotAllowed { host: norm });
            }
        }
        None => {
            return Err(ScopeDenyReason::MalformedCandidate {
                detail: "URL has no host".into(),
            });
        }
    }
    if !allow_loopback_sim && parsed.scheme() != "https" {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!(
                "feed URL must use https unless allow_loopback_sim is enabled (got `{}`)",
                parsed.scheme()
            ),
        });
    }
    Ok(parsed)
}

/// Pre-flight URL validation for ALL target-touching HTTP probes & replay oracles (`ScopedHttpClient`).
///
/// Closes both the `reqwest` literal-IP `Resolve` bypass AND `UrlPrefix` path enforcement:
/// - Rejects control bytes, whitespace, backslashes, non-HTTP(S) schemes, port `0`,
///   `user:pass@` userinfo, and encoded path-traversal/slash/NUL evasions.
/// - Validates literal IPv4/IPv6 URLs against [`is_hard_blocked_ip`] AND `scope.evaluate_ip`.
/// - Validates domain URLs against [`is_hard_blocked_hostname`].
/// - Evaluates the full URL via `scope.evaluate(&ScopeCandidate::Url { .. }, action)` so
///   `UrlPrefix` path restrictions and program exclusions are enforced before any connection.
///
/// # Errors
/// Returns [`ScopeDenyReason`] on any scope, exclusion, or hard-block failure.
pub fn validate_scoped_url(
    raw_url: &str,
    scope: &dyn ScopeEvaluator,
    action: ScopeAction,
    allow_loopback_sim: bool,
) -> Result<Url, ScopeDenyReason> {
    let effective_loopback = allow_loopback_sim || scope.allow_loopback_sim();
    let parsed = parse_and_check_url_hygiene(raw_url)?;
    match parsed.host() {
        Some(Host::Ipv4(v4)) => {
            let ip = IpAddr::V4(v4);
            if let Some(cat) = is_hard_blocked_ip(ip, effective_loopback) {
                return Err(ScopeDenyReason::HardBlockedInfra {
                    category: cat.into(),
                    value: ip.to_string(),
                });
            }
            if let ScopeDecision::Deny { reason } = scope.evaluate_ip(ip, action) {
                return Err(reason);
            }
        }
        Some(Host::Ipv6(v6)) => {
            let ip = IpAddr::V6(v6);
            if let Some(cat) = is_hard_blocked_ip(ip, effective_loopback) {
                return Err(ScopeDenyReason::HardBlockedInfra {
                    category: cat.into(),
                    value: ip.to_string(),
                });
            }
            if let ScopeDecision::Deny { reason } = scope.evaluate_ip(ip, action) {
                return Err(reason);
            }
        }
        Some(Host::Domain(domain)) => {
            let norm = domain.trim().trim_end_matches('.').to_ascii_lowercase();
            if is_hard_blocked_hostname(&norm, effective_loopback) {
                return Err(ScopeDenyReason::HardBlockedInfra {
                    category: "blocked_hostname".into(),
                    value: norm,
                });
            }
        }
        None => {
            return Err(ScopeDenyReason::MalformedCandidate {
                detail: "URL has no host".into(),
            });
        }
    }

    if let ScopeDecision::Deny { reason } = scope.evaluate(
        &ScopeCandidate::Url {
            url: parsed.as_str().to_owned(),
        },
        action,
    ) {
        return Err(reason);
    }

    Ok(parsed)
}

/// Streams an HTTP response body into memory while enforcing a hard byte ceiling `max_bytes`.
///
/// Checks `Content-Length` upfront when advertised and streams chunk-by-chunk via
/// [`reqwest::Response::chunk`], failing closed with [`CoreError::Http`] the instant
/// cumulative bytes would exceed `max_bytes` (preventing unbounded `resp.bytes()` / `resp.json()`
/// OOM exhaustion on 2–4 GB pods).
///
/// # Errors
/// Returns [`CoreError::Http`] on transport failure or when the response exceeds `max_bytes`.
pub async fn read_http_body_bounded(
    mut response: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, CoreError> {
    if let Some(content_len) = response.content_length() {
        if content_len > max_bytes as u64 {
            return Err(CoreError::Http(format!(
                "HTTP response Content-Length ({content_len} bytes) exceeds cap ({max_bytes} bytes)"
            )));
        }
    }
    let hint = response
        .content_length()
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0)
        .min(max_bytes)
        .min(64 * 1024);
    let mut buf = Vec::with_capacity(hint);
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| CoreError::Http(e.to_string()))?
    {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(CoreError::Http(format!(
                "HTTP response body exceeded max_bytes cap ({max_bytes} bytes)"
            )));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

/// Hardened HTTP client wrapper for public scope & CT feeds.
///
/// Enforces BOTH pre-flight [`validate_feed_url`] (closing `reqwest`'s literal-IP `Resolve`
/// bypass) AND single-lookup [`HardBlockOnlyResolver`] with `redirect::Policy::none()`.
#[derive(Debug, Clone)]
pub struct FeedHttpClient {
    inner: reqwest::Client,
    allowed_feed_hosts: BTreeSet<String>,
    allow_loopback_sim: bool,
}

impl FeedHttpClient {
    /// Builds a [`FeedHttpClient`] restricted to `allowed_feed_hosts`.
    ///
    /// # Errors
    /// Returns [`CoreError::Http`] if the underlying `reqwest::Client` cannot be constructed.
    pub fn new<I, S>(
        allowed_feed_hosts: I,
        timeout: Duration,
        user_agent: &str,
        allow_loopback_sim: bool,
    ) -> Result<Self, CoreError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let allowed_set: BTreeSet<String> = allowed_feed_hosts
            .into_iter()
            .map(|h| h.into().trim().trim_end_matches('.').to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect();
        let resolver = Arc::new(HardBlockOnlyResolver::new(
            allowed_set.iter().cloned(),
            allow_loopback_sim,
        ));
        let inner = reqwest::Client::builder()
            .dns_resolver(resolver)
            .redirect(RedirectPolicy::none())
            .timeout(timeout)
            .connect_timeout(timeout.min(Duration::from_secs(10)))
            .user_agent(user_agent)
            .no_proxy()
            .build()
            .map_err(|e| CoreError::Http(e.to_string()))?;
        Ok(Self {
            inner,
            allowed_feed_hosts: allowed_set,
            allow_loopback_sim,
        })
    }

    /// Validates `url` pre-flight and prepares an HTTP `GET` request.
    ///
    /// # Errors
    /// Returns [`CoreError::ScopeDenied`] if `url` violates hard-blocks or the feed allowlist.
    pub fn get(&self, url: &str) -> Result<RequestBuilder, CoreError> {
        self.request(Method::GET, url)
    }

    /// Validates `url` pre-flight and prepares an HTTP `HEAD` request.
    ///
    /// # Errors
    /// Returns [`CoreError::ScopeDenied`] if `url` violates hard-blocks or the feed allowlist.
    pub fn head(&self, url: &str) -> Result<RequestBuilder, CoreError> {
        self.request(Method::HEAD, url)
    }

    /// Validates `url` pre-flight and prepares an HTTP request with the given [`Method`].
    ///
    /// # Errors
    /// Returns [`CoreError::ScopeDenied`] if `url` violates hard-blocks or the feed allowlist.
    pub fn request(&self, method: Method, url: &str) -> Result<RequestBuilder, CoreError> {
        let validated = validate_feed_url(url, &self.allowed_feed_hosts, self.allow_loopback_sim)?;
        Ok(self.inner.request(method, validated))
    }
}

/// Hardened HTTP client wrapper for ALL target-touching HTTP probes, artifact fetchers, and
/// verification replay oracles.
///
/// Enforces BOTH pre-flight [`validate_scoped_url`] (closing `reqwest`'s literal-IP bypass
/// and enforcing `UrlPrefix` paths) AND single-lookup [`PinnedScopeResolver`] with
/// `redirect::Policy::none()`.
#[derive(Clone)]
pub struct ScopedHttpClient {
    inner: reqwest::Client,
    scope: Arc<dyn ScopeEvaluator>,
    action: ScopeAction,
    allow_loopback_sim: bool,
}

impl std::fmt::Debug for ScopedHttpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScopedHttpClient")
            .field("action", &self.action)
            .field("allow_loopback_sim", &self.allow_loopback_sim)
            .finish()
    }
}

impl ScopedHttpClient {
    /// Builds a [`ScopedHttpClient`] bound to an authoritative [`ScopeEvaluator`].
    ///
    /// # Errors
    /// Returns [`CoreError::Http`] if the underlying `reqwest::Client` cannot be constructed.
    pub fn new(
        scope: Arc<dyn ScopeEvaluator>,
        action: ScopeAction,
        timeout: Duration,
        user_agent: &str,
        allow_loopback_sim: bool,
    ) -> Result<Self, CoreError> {
        let resolver = Arc::new(PinnedScopeResolver::new(
            Arc::clone(&scope),
            action,
            allow_loopback_sim,
        ));
        let inner = reqwest::Client::builder()
            .dns_resolver(resolver)
            .redirect(RedirectPolicy::none())
            .timeout(timeout)
            .connect_timeout(timeout.min(Duration::from_secs(10)))
            .user_agent(user_agent)
            .no_proxy()
            .build()
            .map_err(|e| CoreError::Http(e.to_string()))?;
        Ok(Self {
            inner,
            scope,
            action,
            allow_loopback_sim,
        })
    }

    /// Validates `url` pre-flight against [`ScopeEvaluator`] + hard-blocks and prepares a `GET`.
    ///
    /// # Errors
    /// Returns [`CoreError::ScopeDenied`] if `url` is out-of-scope, excluded, or hard-blocked.
    pub fn get(&self, url: &str) -> Result<RequestBuilder, CoreError> {
        self.request(Method::GET, url)
    }

    /// Validates `url` pre-flight against [`ScopeEvaluator`] + hard-blocks and prepares a `HEAD`.
    ///
    /// # Errors
    /// Returns [`CoreError::ScopeDenied`] if `url` is out-of-scope, excluded, or hard-blocked.
    pub fn head(&self, url: &str) -> Result<RequestBuilder, CoreError> {
        self.request(Method::HEAD, url)
    }

    /// Validates `url` pre-flight against [`ScopeEvaluator`] + hard-blocks and prepares a request.
    ///
    /// # Errors
    /// Returns [`CoreError::ScopeDenied`] if `url` is out-of-scope, excluded, or hard-blocked.
    pub fn request(&self, method: Method, url: &str) -> Result<RequestBuilder, CoreError> {
        let validated = validate_scoped_url(
            url,
            self.scope.as_ref(),
            self.action,
            self.allow_loopback_sim,
        )?;
        Ok(self.inner.request(method, validated))
    }
}

/// Builds a hardened [`FeedHttpClient`] for public scope/CT feeds with pre-flight URL
/// validation, [`HardBlockOnlyResolver`], and `redirect::Policy::none()`.
///
/// # Errors
/// Returns [`CoreError::Http`] if client construction fails.
pub fn build_feed_http_client<I, S>(
    allowed_feed_hosts: I,
    timeout: Duration,
    user_agent: &str,
    allow_loopback_sim: bool,
) -> Result<FeedHttpClient, CoreError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    FeedHttpClient::new(allowed_feed_hosts, timeout, user_agent, allow_loopback_sim)
}

/// Builds a hardened [`ScopedHttpClient`] for ALL target-touching HTTP probes & replay oracles
/// with pre-flight [`validate_scoped_url`], [`PinnedScopeResolver`], and `redirect::Policy::none()`.
///
/// # Errors
/// Returns [`CoreError::Http`] if client construction fails.
pub fn build_scoped_http_client(
    scope: Arc<dyn ScopeEvaluator>,
    action: ScopeAction,
    timeout: Duration,
    user_agent: &str,
    allow_loopback_sim: bool,
) -> Result<ScopedHttpClient, CoreError> {
    ScopedHttpClient::new(scope, action, timeout, user_agent, allow_loopback_sim)
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::*;

    #[test]
    fn hard_blocked_ipv4_and_ipv6_exhaustive_coverage() {
        let blocked_cases = [
            "0.0.0.1",
            "10.0.0.1",
            "100.64.0.1",
            "100.100.100.200",
            "127.0.0.1",
            "169.254.169.254",
            "169.254.170.2",
            "172.16.0.1",
            "172.31.255.254",
            "192.0.0.1",
            "192.88.99.1",
            "192.168.1.1",
            "198.18.0.1",
            "198.19.255.255",
            "224.0.0.1",
            "240.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "::ffff:169.254.169.254",
            "::ffff:93.184.216.34",
            "::ffff:0:169.254.169.254",
            "::169.254.169.254",
            "64:ff9b::169.254.169.254",
            "64:ff9b:1::1",
            "100::1",
            "2001::1",
            "2001:2::1",
            "2001:10::1",
            "2001:20::1",
            "2002:c0a8:0101::1",
            "fc00::1",
            "fd00:ec2::254",
            "fe80::1",
            "fec0::1",
            "ff02::1",
        ];
        for raw in blocked_cases {
            let ip = IpAddr::from_str(raw).expect("valid ip");
            assert!(
                is_hard_blocked_ip(ip, false).is_some(),
                "expected {raw} to be hard-blocked"
            );
        }

        // Loopback allowed ONLY when allow_loopback_sim == true.
        assert!(is_hard_blocked_ip(IpAddr::V4(Ipv4Addr::LOCALHOST), true).is_none());
        assert!(is_hard_blocked_ip(IpAddr::V6(Ipv6Addr::LOCALHOST), true).is_none());
        // IMDS still blocked even when allow_loopback_sim == true.
        assert!(is_hard_blocked_ip(IpAddr::from_str("169.254.169.254").unwrap(), true).is_some());

        // Public routable IPs are allowed.
        for pub_ip in [
            "93.184.216.34",
            "1.1.1.1",
            "2606:2800:220:1:248:1893:25c8:1946",
        ] {
            let ip = IpAddr::from_str(pub_ip).expect("pub ip");
            assert!(
                is_hard_blocked_ip(ip, false).is_none(),
                "public IP {pub_ip} should not be hard-blocked"
            );
        }
    }

    #[test]
    fn ambiguous_ipv4_literals_ipv6_zone_ids_and_idna_obfuscation_blocked() {
        // Decimal, hex, octal, and shorthand IPv4 literals.
        assert_eq!(
            parse_ambiguous_ipv4_literal("2130706433"),
            Some(Ipv4Addr::new(127, 0, 0, 1))
        );
        assert_eq!(
            parse_ambiguous_ipv4_literal("0x7f000001"),
            Some(Ipv4Addr::new(127, 0, 0, 1))
        );
        assert_eq!(
            parse_ambiguous_ipv4_literal("0177.0.0.1"),
            Some(Ipv4Addr::new(127, 0, 0, 1))
        );
        assert_eq!(
            parse_ambiguous_ipv4_literal("169.254.43518"),
            Some(Ipv4Addr::new(169, 254, 169, 254))
        );
        assert_eq!(
            parse_ambiguous_ipv4_literal("0xa9.0xfe.0xa9.0xfe"),
            Some(Ipv4Addr::new(169, 254, 169, 254))
        );
        assert_eq!(parse_ambiguous_ipv4_literal("api.example.com"), None);

        for blocked in [
            "2130706433",
            "0x7f000001",
            "0177.0.0.1",
            "0177.1",
            "2852039166",
            "0xa9fea9fe",
            "169.254.43518",
            "[::1]",
            "[fd00:ec2::254]",
            "[::ffff:169.254.169.254]",
            "fe80::1%eth0",
            "[fe80::1%25eth0]",
            "localhost.localdomain",
            "ip6-loopback",
            "ｌｏｃａｌｈｏｓｔ",
            "169。254。169。254",
            "metadata.packet.net",
        ] {
            assert!(
                is_hard_blocked_hostname(blocked, false),
                "expected `{blocked}` to be hard-blocked"
            );
        }

        // Loopback literals allowed only when allow_loopback_sim == true.
        assert!(!is_hard_blocked_hostname("127.0.0.1", true));
        assert!(!is_hard_blocked_hostname("[::1]", true));
        assert!(!is_hard_blocked_hostname("localhost.localdomain", true));
        assert!(is_hard_blocked_hostname("2852039166", true));
    }

    #[test]
    fn url_hygiene_rejects_traversal_backslash_port_zero_userinfo_and_feed_downgrade() {
        let allowed = BTreeSet::from(["chaos-data.projectdiscovery.io".to_owned()]);

        // Plaintext HTTP feed downgrade blocked when allow_loopback_sim == false.
        assert!(matches!(
            validate_feed_url(
                "http://chaos-data.projectdiscovery.io/index.json",
                &allowed,
                false
            ),
            Err(ScopeDenyReason::MalformedCandidate { .. })
        ));
        // HTTPS feed passes.
        assert!(validate_feed_url(
            "https://chaos-data.projectdiscovery.io/index.json",
            &allowed,
            false
        )
        .is_ok());

        // Encoded path traversal, slash, backslash, NUL, port 0, empty userinfo, double-slash.
        for bad in [
            "https://chaos-data.projectdiscovery.io/v2/%2e%2e/admin",
            "https://chaos-data.projectdiscovery.io/v2/.%2E/admin",
            "https://chaos-data.projectdiscovery.io/v2%2f..%2fadmin",
            "https://chaos-data.projectdiscovery.io/v2/%5c../admin",
            "https://chaos-data.projectdiscovery.io/v2/%00/admin",
            "https://chaos-data.projectdiscovery.io//evil.com",
            "https://chaos-data.projectdiscovery.io\\@169.254.169.254/",
            "https://@chaos-data.projectdiscovery.io/index.json",
            "https://chaos-data.projectdiscovery.io:0/index.json",
            "https://chaos-data.projectdiscovery.io/index.json ",
            "https://[fe80::1%25eth0]/",
        ] {
            assert!(
                validate_feed_url(bad, &allowed, false).is_err(),
                "expected `{bad}` to be rejected"
            );
        }

        // Legitimate query string containing encoded slashes or URLs is still allowed.
        assert!(validate_feed_url(
            "https://chaos-data.projectdiscovery.io/index.json?next=https%3A%2F%2Fexample.com",
            &allowed,
            false
        )
        .is_ok());

        // Decimal/hex IMDS URLs are caught by url::Url -> Host::Ipv4 -> HardBlockedInfra.
        assert!(matches!(
            validate_feed_url("http://2852039166/latest/meta-data/", &allowed, false),
            Err(ScopeDenyReason::HardBlockedInfra { .. })
        ));
        assert!(matches!(
            validate_feed_url("http://0xa9fea9fe/latest/meta-data/", &allowed, false),
            Err(ScopeDenyReason::HardBlockedInfra { .. })
        ));
    }

    #[test]
    fn mixed_rrset_and_metadata_hostnames_fail_closed() {
        let mixed = [
            IpAddr::from_str("93.184.216.34").unwrap(),
            IpAddr::from_str("10.0.0.5").unwrap(),
        ];
        assert!(matches!(
            validate_resolved_rrset(&mixed, false),
            Err(ScopeDenyReason::MixedPrivateResolution { .. })
        ));
        assert!(validate_resolved_rrset(&[], false).is_err());

        assert!(is_hard_blocked_hostname("metadata.google.internal", false));
        assert!(is_hard_blocked_hostname(
            "sub.metadata.google.internal",
            false
        ));
        assert!(is_hard_blocked_hostname("foo.metadata.goog", false));
        assert!(is_hard_blocked_hostname("metadata.goog.", false));
        assert!(is_hard_blocked_hostname(
            "instance-data.ec2.internal",
            false
        ));
        assert!(is_hard_blocked_hostname("localhost", false));
        assert!(!is_hard_blocked_hostname("localhost", true));
        assert!(!is_hard_blocked_hostname("api.example.com", false));
    }

    struct DenyAllScope;
    impl ScopeEvaluator for DenyAllScope {
        fn evaluate(&self, _candidate: &ScopeCandidate, _action: ScopeAction) -> ScopeDecision {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::NotInScope,
            }
        }
        fn evaluate_ip(&self, _ip: IpAddr, _action: ScopeAction) -> ScopeDecision {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::NotInScope,
            }
        }
        fn evaluate_cname_chain(&self, _cnames: &[String], _action: ScopeAction) -> ScopeDecision {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::NotInScope,
            }
        }
    }

    struct LoopbackPathScope {
        allowed_prefix: String,
    }
    impl ScopeEvaluator for LoopbackPathScope {
        fn evaluate(&self, candidate: &ScopeCandidate, _action: ScopeAction) -> ScopeDecision {
            match candidate {
                ScopeCandidate::Url { url } if url.contains(&self.allowed_prefix) => {
                    ScopeDecision::Allow {
                        program_id: "sim:local".into(),
                        rule_id: "r1".into(),
                        eligible_for_bounty: true,
                    }
                }
                ScopeCandidate::Host { host } if host == "127.0.0.1" || host == "localhost" => {
                    ScopeDecision::Allow {
                        program_id: "sim:local".into(),
                        rule_id: "r1".into(),
                        eligible_for_bounty: true,
                    }
                }
                _ => ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                },
            }
        }
        fn evaluate_ip(&self, ip: IpAddr, _action: ScopeAction) -> ScopeDecision {
            if ip.is_loopback() {
                ScopeDecision::Allow {
                    program_id: "sim:local".into(),
                    rule_id: "r1".into(),
                    eligible_for_bounty: true,
                }
            } else {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                }
            }
        }
        fn evaluate_cname_chain(&self, _cnames: &[String], _action: ScopeAction) -> ScopeDecision {
            ScopeDecision::Allow {
                program_id: "sim:local".into(),
                rule_id: "r1".into(),
                eligible_for_bounty: true,
            }
        }
        fn allow_loopback_sim(&self) -> bool {
            true
        }
    }

    #[tokio::test]
    async fn literal_ip_ssrf_and_live_loopback_blocked_unless_sim_enabled() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            for _ in 0..3 {
                if let Ok((mut sock, _)) = listener.accept().await {
                    let mut buf = [0_u8; 512];
                    let _ = sock.read(&mut buf).await;
                    let _ = sock
                        .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n0123456789")
                        .await;
                }
            }
        });

        let live_url = format!("http://127.0.0.1:{}/allowed/path", addr.port());
        let disallowed_path_url = format!("http://127.0.0.1:{}/forbidden", addr.port());

        // 1. Default FeedHttpClient blocks literal loopback & IMDS with HardBlockedInfra
        //    BEFORE ever touching the live listening socket.
        let feed_client = build_feed_http_client(
            ["chaos-data.projectdiscovery.io"],
            Duration::from_secs(5),
            "lodestone-test/0.1",
            false,
        )
        .expect("feed client");
        assert!(matches!(
            feed_client.get(&live_url),
            Err(CoreError::ScopeDenied(
                ScopeDenyReason::HardBlockedInfra { .. }
            ))
        ));
        assert!(matches!(
            feed_client.get("http://169.254.169.254/latest/meta-data/"),
            Err(CoreError::ScopeDenied(
                ScopeDenyReason::HardBlockedInfra { .. }
            ))
        ));

        // 2. Default ScopedHttpClient blocks literal loopback & IMDS with HardBlockedInfra.
        let deny_client = build_scoped_http_client(
            Arc::new(DenyAllScope),
            ScopeAction::ActiveSafe,
            Duration::from_secs(5),
            "lodestone-test/0.1",
            false,
        )
        .expect("scoped client");
        assert!(matches!(
            deny_client.get(&live_url),
            Err(CoreError::ScopeDenied(
                ScopeDenyReason::HardBlockedInfra { .. }
            ))
        ));
        assert!(matches!(
            deny_client.get("http://169.254.169.254/latest/meta-data/"),
            Err(CoreError::ScopeDenied(
                ScopeDenyReason::HardBlockedInfra { .. }
            ))
        ));
        assert!(matches!(
            deny_client.get("https://not-in-scope.example.invalid/"),
            Err(CoreError::ScopeDenied(ScopeDenyReason::NotInScope))
        ));

        // 3. Explicit allow_loopback_sim = true permits the live loopback listener for both
        //    clients while ScopedHttpClient still enforces UrlPrefix path boundaries.
        let sim_feed = build_feed_http_client(
            ["127.0.0.1"],
            Duration::from_secs(5),
            "lodestone-test/0.1",
            true,
        )
        .expect("sim feed");
        let resp1 = sim_feed
            .get(&live_url)
            .expect("allowed sim feed")
            .send()
            .await
            .expect("http ok");
        assert_eq!(resp1.status().as_u16(), 200);
        let body1 = read_http_body_bounded(resp1, 64).await.expect("within cap");
        assert_eq!(body1, b"0123456789");

        // 4. read_http_body_bounded rejects bodies exceeding max_bytes.
        let resp_too_big = sim_feed
            .get(&live_url)
            .expect("allowed sim feed")
            .send()
            .await
            .expect("http ok");
        assert!(read_http_body_bounded(resp_too_big, 4).await.is_err());

        let sim_scoped = build_scoped_http_client(
            Arc::new(LoopbackPathScope {
                allowed_prefix: "/allowed".into(),
            }),
            ScopeAction::ActiveSafe,
            Duration::from_secs(5),
            "lodestone-test/0.1",
            true,
        )
        .expect("sim scoped");
        assert!(matches!(
            sim_scoped.get(&disallowed_path_url),
            Err(CoreError::ScopeDenied(ScopeDenyReason::NotInScope))
        ));
        let resp2 = sim_scoped
            .get(&live_url)
            .expect("allowed sim scoped")
            .send()
            .await
            .expect("http ok");
        assert_eq!(resp2.status().as_u16(), 200);

        server.await.expect("server done");
    }

    #[test]
    fn hard_blocked_hostname_rejects_query_and_fragment_smuggling() {
        assert!(is_hard_blocked_hostname("169.254.169.254?x=1", false));
        assert!(is_hard_blocked_hostname("169.254.169.254#frag", false));
        assert!(is_hard_blocked_hostname("example.com?foo=bar", false));
        assert!(is_hard_blocked_hostname("example.com#section", false));
        assert!(!is_hard_blocked_hostname("api.example.com", false));
    }

    #[test]
    fn whatwg_missing_slash_and_triple_slash_urls_rejected_fail_closed() {
        let allowed = BTreeSet::from(["chaos-data.projectdiscovery.io".to_owned()]);
        for bad in [
            "https:chaos-data.projectdiscovery.io/v2/%2e%2e/index.json",
            "https:/chaos-data.projectdiscovery.io/index.json",
            "https:@chaos-data.projectdiscovery.io/index.json",
            "https:///@chaos-data.projectdiscovery.io/index.json",
            "https:///chaos-data.projectdiscovery.io/index.json",
            "ftp://chaos-data.projectdiscovery.io/index.json",
        ] {
            assert!(
                matches!(
                    validate_feed_url(bad, &allowed, false),
                    Err(ScopeDenyReason::MalformedCandidate { .. })
                ),
                "expected MalformedCandidate for `{bad}`"
            );
            assert!(
                matches!(
                    validate_scoped_url(bad, &DenyAllScope, ScopeAction::ActiveSafe, false),
                    Err(ScopeDenyReason::MalformedCandidate { .. })
                ),
                "expected MalformedCandidate for scoped `{bad}`"
            );
        }
    }

    struct DenyIpAfterHostAllowScope;
    impl ScopeEvaluator for DenyIpAfterHostAllowScope {
        fn evaluate(&self, candidate: &ScopeCandidate, _action: ScopeAction) -> ScopeDecision {
            match candidate {
                ScopeCandidate::Host { host } if host == "localhost" => ScopeDecision::Allow {
                    program_id: "sim:ipdeny".into(),
                    rule_id: "h1".into(),
                    eligible_for_bounty: true,
                },
                _ => ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                },
            }
        }
        fn evaluate_ip(&self, _ip: IpAddr, _action: ScopeAction) -> ScopeDecision {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::ExplicitlyExcluded {
                    rule_id: "excl_ip".into(),
                },
            }
        }
        fn evaluate_cname_chain(&self, _cnames: &[String], _action: ScopeAction) -> ScopeDecision {
            ScopeDecision::Allow {
                program_id: "sim:ipdeny".into(),
                rule_id: "c1".into(),
                eligible_for_bounty: true,
            }
        }
        fn allow_loopback_sim(&self) -> bool {
            true
        }
    }

    struct AllowPublicV6Scope;
    impl ScopeEvaluator for AllowPublicV6Scope {
        fn evaluate(&self, candidate: &ScopeCandidate, _action: ScopeAction) -> ScopeDecision {
            match candidate {
                ScopeCandidate::Url { .. } | ScopeCandidate::Ip { .. } => ScopeDecision::Allow {
                    program_id: "prog:v6".into(),
                    rule_id: "r_v6".into(),
                    eligible_for_bounty: true,
                },
                _ => ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                },
            }
        }
        fn evaluate_ip(&self, ip: IpAddr, _action: ScopeAction) -> ScopeDecision {
            if ip.is_ipv6() {
                ScopeDecision::Allow {
                    program_id: "prog:v6".into(),
                    rule_id: "r_v6".into(),
                    eligible_for_bounty: true,
                }
            } else {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                }
            }
        }
        fn evaluate_cname_chain(&self, _cnames: &[String], _action: ScopeAction) -> ScopeDecision {
            ScopeDecision::Allow {
                program_id: "prog:v6".into(),
                rule_id: "r_v6".into(),
                eligible_for_bounty: true,
            }
        }
    }

    #[tokio::test]
    async fn resolvers_direct_and_live_localhost_ipv6_head_and_chunked_cap_coverage() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // 1. Direct HardBlockOnlyResolver::resolve coverage.
        let feed_resolver = HardBlockOnlyResolver::new(["allowed.example"], false);
        assert!(feed_resolver
            .resolve(Name::from_str("not-allowed.example").expect("name"))
            .await
            .is_err());

        let meta_feed_resolver =
            HardBlockOnlyResolver::new(["metadata.google.internal", "localhost"], false);
        assert!(meta_feed_resolver
            .resolve(Name::from_str("metadata.google.internal").expect("name"))
            .await
            .is_err());
        assert!(meta_feed_resolver
            .resolve(Name::from_str("localhost").expect("name"))
            .await
            .is_err());

        let sim_feed_resolver = HardBlockOnlyResolver::new(["localhost"], true);
        let addrs: Vec<SocketAddr> = sim_feed_resolver
            .resolve(Name::from_str("localhost").expect("name"))
            .await
            .expect("localhost sim resolve")
            .collect();
        assert!(!addrs.is_empty());
        assert!(addrs.iter().all(|a| a.ip().is_loopback()));

        // 2. Direct PinnedScopeResolver::resolve coverage.
        let deny_resolver =
            PinnedScopeResolver::new(Arc::new(DenyAllScope), ScopeAction::ActiveSafe, false);
        assert!(format!("{deny_resolver:?}").contains("PinnedScopeResolver"));
        assert!(deny_resolver
            .resolve(Name::from_str("metadata.google.internal").expect("name"))
            .await
            .is_err());
        assert!(deny_resolver
            .resolve(Name::from_str("denied.example").expect("name"))
            .await
            .is_err());

        let sim_scope: Arc<dyn ScopeEvaluator> = Arc::new(LoopbackPathScope {
            allowed_prefix: "/allowed".into(),
        });
        let sim_resolver =
            PinnedScopeResolver::new(Arc::clone(&sim_scope), ScopeAction::ActiveSafe, true);
        let pinned_addrs: Vec<SocketAddr> = sim_resolver
            .resolve(Name::from_str("localhost").expect("name"))
            .await
            .expect("localhost pinned resolve")
            .collect();
        assert!(!pinned_addrs.is_empty());

        let ip_deny_resolver = PinnedScopeResolver::new(
            Arc::new(DenyIpAfterHostAllowScope),
            ScopeAction::ActiveSafe,
            true,
        );
        assert!(ip_deny_resolver
            .resolve(Name::from_str("localhost").expect("name"))
            .await
            .is_err());

        // 3. Live `http://localhost:<port>` exercises `reqwest` -> `Resolve::resolve` end-to-end,
        //    plus `head()` and chunked-transfer body overflow (without Content-Length).
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let srv = tokio::spawn(async move {
            for i in 0..3_usize {
                if let Ok((mut sock, _)) = listener.accept().await {
                    let mut buf = [0_u8; 512];
                    let _ = sock.read(&mut buf).await;
                    if i < 2 {
                        let _ = sock
                            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
                            .await;
                    } else {
                        let _ = sock
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nA\r\n0123456789\r\n0\r\n\r\n",
                            )
                            .await;
                    }
                }
            }
        });

        let sim_feed = build_feed_http_client(
            ["localhost", "127.0.0.1"],
            Duration::from_secs(5),
            "lodestone-test/0.1",
            true,
        )
        .expect("feed client");
        let head_url = format!("http://localhost:{}/allowed/check", addr.port());
        let r1 = sim_feed
            .head(&head_url)
            .expect("head")
            .send()
            .await
            .expect("ok");
        assert_eq!(r1.status().as_u16(), 200);

        let sim_scoped = build_scoped_http_client(
            sim_scope,
            ScopeAction::ActiveSafe,
            Duration::from_secs(5),
            "lodestone-test/0.1",
            true,
        )
        .expect("scoped client");
        assert!(format!("{sim_scoped:?}").contains("ScopedHttpClient"));
        let r2 = sim_scoped
            .head(&head_url)
            .expect("scoped head")
            .send()
            .await
            .expect("ok");
        assert_eq!(r2.status().as_u16(), 200);

        // Chunked response with no Content-Length exceeding max_bytes fails closed in stream loop.
        let r3 = sim_feed
            .get(&format!("http://127.0.0.1:{}/allowed/chunked", addr.port()))
            .expect("get chunked")
            .send()
            .await
            .expect("ok");
        assert!(read_http_body_bounded(r3, 4).await.is_err());
        let _ = srv.await;

        // 4. IPv6 URL validation branches for both feed and scoped validators + trait helpers.
        let pub_v6 = "2606:2800:220:1:248:1893:25c8:1946";
        let v6_url = format!("https://[{pub_v6}]/ok");
        let allowed_v6 = BTreeSet::from([pub_v6.to_owned()]);
        assert!(validate_feed_url(&v6_url, &allowed_v6, false).is_ok());
        assert!(matches!(
            validate_feed_url(
                &v6_url,
                &BTreeSet::from(["other.example".to_owned()]),
                false
            ),
            Err(ScopeDenyReason::FeedHostNotAllowed { .. })
        ));
        assert!(matches!(
            validate_feed_url("https://[::1]/", &allowed_v6, false),
            Err(ScopeDenyReason::HardBlockedInfra { .. })
        ));

        assert!(
            validate_scoped_url(&v6_url, &AllowPublicV6Scope, ScopeAction::ActiveSafe, false)
                .is_ok()
        );
        assert!(matches!(
            validate_scoped_url(&v6_url, &DenyAllScope, ScopeAction::ActiveSafe, false),
            Err(ScopeDenyReason::NotInScope)
        ));
        assert!(matches!(
            validate_scoped_url(
                "https://[::1]/",
                &DenyAllScope,
                ScopeAction::ActiveSafe,
                false
            ),
            Err(ScopeDenyReason::HardBlockedInfra { .. })
        ));
        assert!(matches!(
            validate_scoped_url(
                "https://metadata.google.internal/",
                &DenyAllScope,
                ScopeAction::ActiveSafe,
                false
            ),
            Err(ScopeDenyReason::HardBlockedInfra { .. })
        ));

        // 5. Trait defaults & small helpers.
        assert!(ScopeAction::ActiveSafe.is_active());
        assert!(ScopeAction::AuthorizedAuthDiff.is_active());
        assert!(!ScopeAction::Passive.is_active());
        assert!(!ScopeAction::WhiteboxRepo.is_active());
        assert!(!DenyAllScope.allow_loopback_sim());
        assert!(!DenyAllScope
            .evaluate_connect_target("api.example.com", 443, ScopeAction::ActiveSafe)
            .is_allowed());
        assert!(AllowPublicV6Scope
            .evaluate_connect_target(&format!("[{pub_v6}]"), 443, ScopeAction::ActiveSafe)
            .is_allowed());

        // 6. Ambiguous IPv4 edge error paths.
        for non_ip in [
            "",
            "1.2.3.4.5",
            "1..2",
            "256.1.1.1",
            "1.16777216",
            "1.2.65536",
            "1.2.3.256",
            "0x",
            "0xZZ",
            "099.1.1.1",
        ] {
            assert_eq!(parse_ambiguous_ipv4_literal(non_ip), None);
        }
        assert_eq!(
            parse_ambiguous_ipv4_literal("10.1.258"),
            Some(Ipv4Addr::new(10, 1, 1, 2))
        );
    }
}
