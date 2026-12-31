//! Deterministic asset canonicalization, PSL wildcard hardening, policy text extraction,
//! and high-speed fail-closed [`CompiledScopeAst`] implementing [`lodestone_core::ScopeEvaluator`].
//!
//! Internally compiles global `O(1)` exact-host & host-keyed `UrlPrefix` hash maps, an arena
//! reversed-label wildcard suffix trie (`O(labels)`, zero-alloc lookup), and binary IPv4/IPv6
//! radix tries (`O(32)` / `O(128)`) so 10,000+-rule catalogs evaluate in microseconds.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::{Arc, OnceLock};

use ipnet::IpNet;
use lodestone_core::{
    blake3_hex, is_hard_blocked_hostname, is_hard_blocked_ip, parse_ambiguous_ipv4_literal,
    AssetKind, AutomationPolicy, ProgramPolicy, ProgramRecord, SafeHarborTier, ScopeAction,
    ScopeCandidate, ScopeDecision, ScopeDenyReason, ScopeEvaluator, ScopeRule,
};
use psl::Psl;
use regex::Regex;
use url::{Host, Url};

/// Maximum auto-expanded IPv4 prefix width for ASN expansion (`<= /16`, i.e. prefix length `>= 16`).
pub const MAX_ASN_EXPAND_V4_MIN_PREFIX: u8 = 16;

/// Maximum auto-expanded IPv6 prefix width for ASN expansion (`<= /48`, i.e. prefix length `>= 48`).
pub const MAX_ASN_EXPAND_V6_MIN_PREFIX: u8 = 48;

/// Conservative default upper ceiling on extracted `max_rps` from policy prose.
pub const MAX_EXTRACTED_RPS_CEILING: f64 = 50.0;

/// Conservative lower floor on extracted `max_rps`.
pub const MIN_EXTRACTED_RPS_FLOOR: f64 = 0.1;

/// Validates that `s` contains no NUL bytes, ASCII control bytes, or whitespace.
fn reject_control_and_whitespace(s: &str) -> Result<(), ScopeDenyReason> {
    for b in s.bytes() {
        if b == 0 {
            return Err(ScopeDenyReason::MalformedCandidate {
                detail: "contains NUL byte".into(),
            });
        }
        if b < 0x20 || b == 0x7f {
            return Err(ScopeDenyReason::MalformedCandidate {
                detail: "contains ASCII control character".into(),
            });
        }
        if b.is_ascii_whitespace() {
            return Err(ScopeDenyReason::MalformedCandidate {
                detail: "contains whitespace".into(),
            });
        }
    }
    if !s.is_ascii() && s.chars().any(char::is_whitespace) {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: "contains Unicode whitespace".into(),
        });
    }
    Ok(())
}

/// Validates RFC 1035/1123 host label characters (lowercase ASCII letters, digits, internal `-` or `_`).
fn is_valid_dns_label(label: &str) -> bool {
    let bytes = label.as_bytes();
    if bytes.is_empty() || bytes.len() > 63 {
        return false;
    }
    let first = bytes[0];
    let last = bytes[bytes.len() - 1];
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return false;
    }
    if !(last.is_ascii_lowercase() || last.is_ascii_digit()) {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
}

/// Returns `true` if a lowercase ASCII label passes fast-path IDNA safety (no `xn--`, no `--`
/// at positions 2..4 which IDNA strict checks, no `_`, and valid RFC 1035/1123 label chars).
fn is_fast_path_ascii_label(bytes: &[u8]) -> bool {
    if bytes.is_empty() || bytes.len() > 63 {
        return false;
    }
    let first = bytes[0];
    let last = bytes[bytes.len() - 1];
    if !(first.is_ascii_alphabetic() || first.is_ascii_digit()) {
        return false;
    }
    if !(last.is_ascii_alphabetic() || last.is_ascii_digit()) {
        return false;
    }
    if bytes.len() >= 4 && bytes[2] == b'-' && bytes[3] == b'-' {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_alphabetic() || b.is_ascii_digit() || b == b'-')
}

/// Returns `true` if a label is already canonical lowercase ASCII safe for the zero-alloc
/// IDNA fast path (no uppercase, no `xn--`, no `--` at positions 2..4, no `_`).
#[inline]
fn is_fast_path_lowercase_ascii_label(bytes: &[u8]) -> bool {
    if bytes.is_empty() || bytes.len() > 63 {
        return false;
    }
    let first = bytes[0];
    let last = bytes[bytes.len() - 1];
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return false;
    }
    if !(last.is_ascii_lowercase() || last.is_ascii_digit()) {
        return false;
    }
    if bytes.len() >= 4 && bytes[2] == b'-' && bytes[3] == b'-' {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Zero-allocation fast-path domain canonicalizer returning `Cow::Borrowed(raw)` whenever
/// `raw` is already a canonical lowercase ASCII FQDN without a trailing dot.
///
/// # Errors
/// Returns [`ScopeDenyReason::MalformedCandidate`] on any violation.
pub fn canonicalize_domain_cow(raw: &str) -> Result<Cow<'_, str>, ScopeDenyReason> {
    reject_control_and_whitespace(raw)?;
    if raw.is_empty() {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: "empty domain".into(),
        });
    }
    let trimmed = raw;

    if trimmed.contains('%') {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: "IPv6 zone identifier `%` is forbidden".into(),
        });
    }
    if trimmed.contains('*') {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: "wildcard `*` is not valid in a concrete hostname".into(),
        });
    }
    if trimmed.contains('@')
        || trimmed.contains('\\')
        || trimmed.contains('/')
        || trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.contains(':')
    {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!("forbidden URL/host delimiter in `{trimmed}`"),
        });
    }

    let stripped = trimmed.strip_suffix('.').unwrap_or(trimmed);
    if stripped.is_empty() || stripped.ends_with('.') || stripped.starts_with('.') {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!("invalid leading/double trailing dot in `{trimmed}`"),
        });
    }

    if stripped.parse::<IpAddr>().is_ok() {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!("expected hostname, got IP address `{trimmed}`"),
        });
    }

    // Zero-alloc ASCII lowercase fast-path (skips both IDNA and String allocation).
    let lower: Cow<'_, str> = if stripped.is_ascii() && stripped.len() <= 253 {
        if stripped
            .split('.')
            .all(|lbl| is_fast_path_lowercase_ascii_label(lbl.as_bytes()))
        {
            Cow::Borrowed(stripped)
        } else if stripped
            .split('.')
            .all(|lbl| is_fast_path_ascii_label(lbl.as_bytes()))
        {
            Cow::Owned(stripped.to_ascii_lowercase())
        } else {
            let ascii = idna::domain_to_ascii_strict(stripped).map_err(|e| {
                ScopeDenyReason::MalformedCandidate {
                    detail: format!("IDNA canonicalization failed for `{trimmed}`: {e}"),
                }
            })?;
            let low = ascii.to_ascii_lowercase();
            if low.is_empty() || low.len() > 253 {
                return Err(ScopeDenyReason::MalformedCandidate {
                    detail: format!("domain length out of bounds (1..=253): `{trimmed}`"),
                });
            }
            if low.split('.').any(|l| !is_valid_dns_label(l)) {
                return Err(ScopeDenyReason::MalformedCandidate {
                    detail: format!("invalid DNS label in `{trimmed}`"),
                });
            }
            Cow::Owned(low)
        }
    } else {
        let ascii = idna::domain_to_ascii_strict(stripped).map_err(|e| {
            ScopeDenyReason::MalformedCandidate {
                detail: format!("IDNA canonicalization failed for `{trimmed}`: {e}"),
            }
        })?;
        let low = ascii.to_ascii_lowercase();
        if low.is_empty() || low.len() > 253 {
            return Err(ScopeDenyReason::MalformedCandidate {
                detail: format!("domain length out of bounds (1..=253): `{trimmed}`"),
            });
        }
        if low.split('.').any(|l| !is_valid_dns_label(l)) {
            return Err(ScopeDenyReason::MalformedCandidate {
                detail: format!("invalid DNS label in `{trimmed}`"),
            });
        }
        Cow::Owned(low)
    };

    if lower.bytes().all(|b| b.is_ascii_digit() || b == b'.')
        || parse_ambiguous_ipv4_literal(&lower).is_some()
    {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!("ambiguous numeric/hex IPv4 host `{trimmed}`"),
        });
    }

    Ok(lower)
}

/// Canonicalizes a bare DNS domain/FQDN using strict IDNA/UTS-46 ASCII punycode conversion
/// (with a zero-IDNA-overhead fast path for clean ASCII hostnames).
///
/// Enforces:
/// - Rejects empty input, NUL/control bytes, whitespace, wildcards (`*`), userinfo (`@`),
///   backslashes (`\`), slashes (`/`), query/fragment (`?`/`#`), colons (`:`), and IPv6 zones (`%`).
/// - Strips trailing root dot `.` (rejects bare `"."`).
/// - Converts internationalized labels via strict IDNA to lowercase ASCII `<= 253` bytes.
/// - Rejects literal IPs and ambiguous decimal/octal/hex IPv4 literals (`0x7f000001`,
///   `0x7f.0.0.1`, `0177.0.0.1`, `2130706433`, `999.999.999.999`).
///
/// # Errors
/// Returns [`ScopeDenyReason::MalformedCandidate`] on any violation.
pub fn canonicalize_domain(raw: &str) -> Result<String, ScopeDenyReason> {
    canonicalize_domain_cow(raw).map(Cow::into_owned)
}

/// Shared multi-tenant cloud/SaaS root domains that are NOT themselves a single PSL entry
/// (even though their sub-zones like `s3.amazonaws.com` are) and MUST NEVER be authorized
/// as bare wildcards (e.g. `*.amazonaws.com`, `*.cloudfront.net`, `*.windows.net`).
const SHARED_MULTI_TENANT_ROOTS: &[&str] = &[
    "amazonaws.com",
    "cloudfront.net",
    "googleapis.com",
    "appspot.com",
    "firebaseapp.com",
    "web.app",
    "azurewebsites.net",
    "cloudapp.net",
    "windows.net",
    "herokuapp.com",
    "netlify.app",
    "vercel.app",
    "pages.dev",
    "workers.dev",
    "github.io",
    "gitlab.io",
    "bitbucket.io",
    "fastly.net",
    "akamaiedge.net",
    "myshopify.com",
];

/// Returns `true` if `canonical_domain` is a bare Public Suffix (ICANN or Private, such as
/// `co.uk`, `com`, `s3.amazonaws.com`, `github.io`, `azurewebsites.net`), a shared multi-tenant
/// cloud root (`amazonaws.com`, `cloudfront.net`, etc.), or lacks a registrable label beneath
/// a public suffix.
///
/// Wildcards over bare public suffixes or shared multi-tenant cloud roots (e.g. `*.co.uk`,
/// `*.amazonaws.com`, `*.github.io`) MUST be rejected as [`AssetKind::UnsupportedManual`] to
/// prevent authorizing unrelated multi-tenant infrastructure.
#[must_use]
pub fn is_public_suffix_only(canonical_domain: &str) -> bool {
    if SHARED_MULTI_TENANT_ROOTS.contains(&canonical_domain) {
        return true;
    }
    let bytes = canonical_domain.as_bytes();
    if psl::List.domain(bytes).is_none() {
        return true;
    }
    if let Some(suffix) = psl::List.suffix(bytes) {
        if suffix.as_bytes() == bytes {
            return true;
        }
    }
    // Single-label hosts cannot be public-internet registrable wildcard bases.
    !canonical_domain.contains('.')
}

#[inline]
fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decodes percent-encoded printable non-delimiter ASCII bytes (`%2e` -> `.`, `%61` -> `a`,
/// `%20` -> ` `, etc.) inside a single path segment while preserving `/` and `\` as untouched
/// (raw `%2f`/`%5c`/`%00` are rejected upfront by [`contains_forbidden_path_encoding`]).
fn decode_safe_segment_percent(seg: &str) -> String {
    if !seg.contains('%') {
        return seg.to_owned();
    }
    let bytes = seg.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (
                decode_hex_nibble(bytes[i + 1]),
                decode_hex_nibble(bytes[i + 2]),
            ) {
                let decoded = (hi << 4) | lo;
                if (0x20..=0x7E).contains(&decoded) && decoded != b'/' && decoded != b'\\' {
                    out.push(decoded as char);
                    i += 3;
                    continue;
                }
            }
        }
        // Safe copy of current UTF-8 character.
        if let Some(ch) = seg[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Returns `true` if `path` contains percent-encoded path separator or NUL evasion sequences
/// (`%2f`, `%5c`, `%00`, case-insensitive).
fn contains_forbidden_path_encoding(path: &str) -> bool {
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
    false
}

/// Zero-allocation fast-path URL path normalizer returning `Cow::Borrowed` when `path` is
/// already normalized (leading `/`, no `//`, `%`, `;`, `\`, `/.`).
#[must_use]
pub fn normalize_url_path_cow(path: &str) -> Cow<'_, str> {
    if path.is_empty() || path == "/" {
        return Cow::Borrowed("/");
    }

    // Fast path: already normalized single-slash ASCII path without `.`, `;`, `%`, `\`, `//`.
    let bytes = path.as_bytes();
    if bytes[0] == b'/'
        && !path.contains("//")
        && !path.contains('%')
        && !path.contains(';')
        && !path.contains('\\')
        && !path.contains("/.")
    {
        let trimmed = path.trim_end_matches('/');
        return if trimmed.is_empty() {
            Cow::Borrowed("/")
        } else {
            Cow::Borrowed(trimmed)
        };
    }

    let mut stack: Vec<String> = Vec::new();
    for raw_seg in path.split(['/', '\\']) {
        if raw_seg.is_empty() {
            continue;
        }
        // Strip `;matrix=params` before dot-segment resolution so `/v2/admin;jsessionid=1`
        // normalizes to `/v2/admin` and `/v2/..;x=1/admin` resolves `..`.
        let no_matrix = raw_seg.split(';').next().unwrap_or("");
        let decoded = decode_safe_segment_percent(no_matrix);
        // Strip matrix params again in case `%3b` decoded to `;`.
        let clean = decoded.split(';').next().unwrap_or("");
        if clean.is_empty() || clean == "." {
            continue;
        }
        if clean == ".." {
            stack.pop();
            continue;
        }
        stack.push(clean.to_owned());
    }

    if stack.is_empty() {
        return Cow::Borrowed("/");
    }
    let total_len: usize = stack.iter().map(|s| s.len() + 1).sum();
    let mut out = String::with_capacity(total_len);
    for seg in stack {
        out.push('/');
        out.push_str(&seg);
    }
    Cow::Owned(out)
}

/// Normalizes an HTTP/HTTPS URL path into a canonical prefix:
/// - Ensures leading `/` and strips trailing `/` (except root `"/"`).
/// - Collapses consecutive slashes (`//` -> `/`).
/// - Strips RFC 3986 / Servlet `;param=val` matrix parameters per segment.
/// - Percent-decodes safe ASCII bytes (including `%2e` -> `.` and `%61` -> `a`).
/// - Resolves `.` and `..` dot segments deterministically.
#[must_use]
pub fn normalize_url_path(path: &str) -> String {
    normalize_url_path_cow(path).into_owned()
}

/// Zero-allocation strict path-segment prefix matcher operating on already-normalized paths
/// (produced by [`normalize_url_path`]).
///
/// When `case_insensitive` is `true` (used for fail-closed URL exclusions), matches ASCII
/// case-insensitively so `/v2/ADMIN` cannot bypass `exclude: /v2/admin`.
#[must_use]
pub fn url_path_matches_prefix_norm(
    norm_cand: &str,
    norm_pref: &str,
    case_insensitive: bool,
) -> bool {
    if norm_pref == "/" {
        return true;
    }
    let cb = norm_cand.as_bytes();
    let pb = norm_pref.as_bytes();
    if cb.len() < pb.len() {
        return false;
    }
    let prefix_eq = if case_insensitive {
        cb[..pb.len()].eq_ignore_ascii_case(pb)
    } else {
        &cb[..pb.len()] == pb
    };
    if !prefix_eq {
        return false;
    }
    cb.len() == pb.len() || cb[pb.len()] == b'/'
}

/// Checks whether `candidate_path` falls under `prefix` on a strict path-segment boundary.
///
/// Examples:
/// - `prefix = "/"` matches any path starting with `"/"`.
/// - `prefix = "/v2"` matches `"/v2"`, `"/v2/"`, and `"/v2/users"`,
///   and strictly **does NOT** match `"/v20"` or `"/v2-beta"`.
#[must_use]
pub fn url_path_matches_prefix(candidate_path: &str, prefix: &str) -> bool {
    let norm_cand = normalize_url_path(candidate_path);
    let norm_pref = normalize_url_path(prefix);
    url_path_matches_prefix_norm(&norm_cand, &norm_pref, false)
}

/// Linear-time two-pointer ASCII glob matcher supporting `*` wildcards (used for safe
/// host-glob exclusions like `staging-*.example.com`).
fn glob_matches_ascii(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0_usize, 0_usize);
    let mut star_pi: Option<usize> = None;
    let mut match_ti = 0_usize;

    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            match_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            match_ti += 1;
            ti = match_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

/// Parses and canonicalizes a `SourceRepo` identifier (`repo:host/org/repo` or HTTPS git URL).
///
/// # Errors
/// Returns [`ScopeDenyReason::MalformedCandidate`] on wildcards, traversal, or malformed paths.
pub fn canonicalize_source_repo(raw: &str) -> Result<(String, String, String), ScopeDenyReason> {
    reject_control_and_whitespace(raw)?;
    let trimmed = raw;
    if trimmed.contains('*')
        || trimmed.contains('\\')
        || trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.contains('@')
    {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!("forbidden character in source repo `{trimmed}`"),
        });
    }

    let body = if let Some(rest) = trimmed
        .strip_prefix("repo:")
        .or_else(|| trimmed.strip_prefix("REPO:"))
    {
        rest
    } else if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
        let parsed = Url::parse(trimmed).map_err(|e| ScopeDenyReason::MalformedCandidate {
            detail: format!("invalid repo URL `{trimmed}`: {e}"),
        })?;
        let host = parsed
            .host_str()
            .ok_or_else(|| ScopeDenyReason::MalformedCandidate {
                detail: "repo URL missing host".into(),
            })?;
        let host_canon = canonicalize_domain(host)?;
        let path = parsed.path().trim_matches('/');
        let path = path.strip_suffix(".git").unwrap_or(path);
        let segs: Vec<&str> = path.split('/').collect();
        if segs.len() < 2 || segs.iter().any(|s| s.is_empty() || *s == "." || *s == "..") {
            return Err(ScopeDenyReason::MalformedCandidate {
                detail: format!("repo URL must include host/org/repo: `{trimmed}`"),
            });
        }
        validate_repo_segment(segs[0])?;
        validate_repo_segment(segs[1])?;
        return Ok((host_canon, segs[0].to_owned(), segs[1].to_owned()));
    } else {
        trimmed
    };

    let body = body.strip_suffix(".git").unwrap_or(body);
    let parts: Vec<&str> = body.split('/').collect();
    if parts.len() != 3
        || parts
            .iter()
            .any(|s| s.is_empty() || *s == "." || *s == "..")
    {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!("source repo expects host/org/repo: `{trimmed}`"),
        });
    }
    let host = canonicalize_domain(parts[0])?;
    validate_repo_segment(parts[1])?;
    validate_repo_segment(parts[2])?;
    Ok((host, parts[1].to_owned(), parts[2].to_owned()))
}

fn validate_repo_segment(seg: &str) -> Result<(), ScopeDenyReason> {
    if seg.is_empty()
        || seg.len() > 128
        || !seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!("invalid repository path segment `{seg}`"),
        });
    }
    Ok(())
}

/// Known public Git forge hosts recognized for 2-segment organization and 3-segment
/// repository canonicalization (`github.com`, `gitlab.com`, `bitbucket.org`).
const PUBLIC_GIT_FORGE_HOSTS: &[&str] = &["github.com", "gitlab.com", "bitbucket.org"];

/// Public blockchain explorer root domains that represent smart-contract references rather
/// than scannable target web origins (`#383 #4`).
const BLOCK_EXPLORER_ROOTS: &[&str] = &[
    "etherscan.io",
    "bscscan.com",
    "polygonscan.com",
    "arbiscan.io",
    "basescan.org",
    "snowtrace.io",
    "solscan.io",
    "ftmscan.com",
    "celoscan.io",
    "gnosisscan.io",
];

fn normalize_public_git_forge_host(raw_host: &str) -> Option<&'static str> {
    let canon = canonicalize_domain_cow(raw_host).ok()?;
    let stripped = canon.strip_prefix("www.").unwrap_or(canon.as_ref());
    PUBLIC_GIT_FORGE_HOSTS
        .iter()
        .copied()
        .find(|&forge| forge == stripped)
}

/// Parses and canonicalizes a 2-segment public Git forge organization reference
/// (`github.com/<org>`, `gitlab.com/<org>`, `bitbucket.org/<org>`, with optional `https://`,
/// `http://`, `www.`, `repo:`, trailing `/`, or trailing `/*`).
///
/// # Errors
/// Returns [`ScopeDenyReason::MalformedCandidate`] if `raw` is not a valid 2-segment public
/// Git forge organization identifier.
pub fn canonicalize_source_repo_org(raw: &str) -> Result<(String, String), ScopeDenyReason> {
    reject_control_and_whitespace(raw)?;
    let trimmed = raw;
    if trimmed.contains('\\')
        || trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.contains('@')
    {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!("forbidden character in source repo org `{trimmed}`"),
        });
    }

    let (host_str, path_str) = if let Some(rest) = trimmed
        .strip_prefix("repo:")
        .or_else(|| trimmed.strip_prefix("REPO:"))
    {
        let (h, p) = rest
            .split_once('/')
            .ok_or_else(|| ScopeDenyReason::MalformedCandidate {
                detail: format!("source repo org expects host/org: `{trimmed}`"),
            })?;
        (h.to_owned(), p.to_owned())
    } else if trimmed.starts_with("https://")
        || trimmed.starts_with("http://")
        || trimmed.starts_with("HTTPS://")
        || trimmed.starts_with("HTTP://")
    {
        let parsed = Url::parse(trimmed).map_err(|e| ScopeDenyReason::MalformedCandidate {
            detail: format!("invalid repo org URL `{trimmed}`: {e}"),
        })?;
        let host = parsed
            .host_str()
            .ok_or_else(|| ScopeDenyReason::MalformedCandidate {
                detail: "repo org URL missing host".into(),
            })?;
        (host.to_owned(), parsed.path().to_owned())
    } else {
        let (h, p) =
            trimmed
                .split_once('/')
                .ok_or_else(|| ScopeDenyReason::MalformedCandidate {
                    detail: format!("source repo org expects host/org: `{trimmed}`"),
                })?;
        (h.to_owned(), p.to_owned())
    };

    let forge = normalize_public_git_forge_host(&host_str).ok_or_else(|| {
        ScopeDenyReason::MalformedCandidate {
            detail: format!("host `{host_str}` is not a recognized public Git forge"),
        }
    })?;

    let trimmed_path = path_str.trim_matches('/');
    let trimmed_path = trimmed_path.strip_suffix("/*").unwrap_or(trimmed_path);
    if trimmed_path.contains('*') {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!("wildcard not permitted in org segment `{trimmed}`"),
        });
    }
    let segs: Vec<&str> = trimmed_path.split('/').collect();
    if segs.len() != 1 || segs[0].is_empty() || segs[0] == "." || segs[0] == ".." {
        return Err(ScopeDenyReason::MalformedCandidate {
            detail: format!("source repo org expects single org segment: `{trimmed}`"),
        });
    }
    validate_repo_segment(segs[0])?;
    Ok((forge.to_owned(), segs[0].to_owned()))
}

fn is_block_explorer_host(canonical_host: &str) -> bool {
    BLOCK_EXPLORER_ROOTS.iter().any(|&root| {
        canonical_host == root
            || (canonical_host.len() > root.len()
                && canonical_host.ends_with(root)
                && canonical_host.as_bytes()[canonical_host.len() - root.len() - 1] == b'.')
    })
}

fn parse_url_for_host_classification(trimmed: &str) -> Option<Url> {
    if trimmed.contains("://") {
        let parsed = Url::parse(trimmed).ok()?;
        if matches!(parsed.scheme(), "http" | "https") {
            return Some(parsed);
        }
        return None;
    }
    if trimmed.contains('/') && !trimmed.starts_with('/') {
        let synthetic = format!("https://{trimmed}");
        return Url::parse(&synthetic).ok();
    }
    None
}

fn parse_third_party_app_store(trimmed: &str, hint_lower: &str) -> Option<(AssetKind, String)> {
    let parsed = parse_url_for_host_classification(trimmed)?;
    let raw_host = parsed.host_str()?;
    let host = canonicalize_domain_cow(raw_host).ok()?;

    if matches!(host.as_ref(), "play.google.com" | "market.android.com") {
        let path_low = parsed.path().to_ascii_lowercase();
        let is_details_path = path_low.contains("/store/apps/details") || path_low == "/details";
        if is_details_path {
            for (k, v) in parsed.query_pairs() {
                if k == "id" {
                    let pkg = v.trim();
                    if is_valid_mobile_id(pkg) {
                        return Some((
                            AssetKind::MobileAppId {
                                store: "android".into(),
                                app_id: pkg.to_owned(),
                            },
                            format!("android:{pkg}"),
                        ));
                    }
                }
            }
        }
        let label = if hint_lower.is_empty() {
            "google_play_app"
        } else {
            hint_lower
        };
        return Some(unsupported(trimmed, label));
    }

    if matches!(host.as_ref(), "apps.apple.com" | "itunes.apple.com") {
        let segs: Vec<&str> = parsed.path().split('/').filter(|s| !s.is_empty()).collect();
        let is_developer = segs.iter().any(|s| s.eq_ignore_ascii_case("developer"));
        if !is_developer {
            for seg in segs.iter().rev() {
                let digits = seg.strip_prefix("id").or_else(|| seg.strip_prefix("ID"));
                if let Some(d) = digits {
                    if !d.is_empty() && d.len() <= 32 && d.bytes().all(|b| b.is_ascii_digit()) {
                        let app_id = format!("id{d}");
                        return Some((
                            AssetKind::MobileAppId {
                                store: "ios".into(),
                                app_id: app_id.clone(),
                            },
                            format!("ios:{app_id}"),
                        ));
                    }
                }
            }
        }
        let label = if hint_lower.is_empty() {
            "apple_store_app"
        } else {
            hint_lower
        };
        return Some(unsupported(trimmed, label));
    }

    // Browser extension stores (`chromewebstore.google.com`, `chrome.google.com/webstore/...`,
    // `addons.mozilla.org`, `microsoftedge.microsoft.com/addons/...`) are third-party stores,
    // NEVER active web targets (`#423` P2 #2).
    let is_browser_ext_store = matches!(
        host.as_ref(),
        "chromewebstore.google.com" | "addons.mozilla.org"
    ) || (host.as_ref() == "chrome.google.com"
        && parsed.path().to_ascii_lowercase().starts_with("/webstore"))
        || (host.as_ref() == "microsoftedge.microsoft.com"
            && parsed.path().to_ascii_lowercase().starts_with("/addons"));
    if is_browser_ext_store {
        let label = if hint_lower.is_empty() {
            "browser_extension_store"
        } else {
            hint_lower
        };
        return Some(unsupported(trimmed, label));
    }

    None
}

fn parse_block_explorer_url(trimmed: &str, hint_lower: &str) -> Option<(AssetKind, String)> {
    let parsed = parse_url_for_host_classification(trimmed)?;
    let raw_host = parsed.host_str()?;
    let host = canonicalize_domain_cow(raw_host).ok()?;
    if is_block_explorer_host(host.as_ref()) {
        let label = if hint_lower.is_empty() {
            "smart_contract_explorer"
        } else {
            hint_lower
        };
        return Some(unsupported(trimmed, label));
    }
    None
}

fn parse_public_git_forge_url(trimmed: &str) -> Option<(AssetKind, String)> {
    let parsed = parse_url_for_host_classification(trimmed)?;
    let raw_host = parsed.host_str()?;
    let forge = normalize_public_git_forge_host(raw_host)?;
    let path_trimmed = parsed.path().trim_matches('/');
    if path_trimmed.is_empty() {
        return None;
    }
    if let Ok((_, org, repo)) = canonicalize_source_repo(trimmed) {
        let canon = format!("repo:{forge}/{org}/{repo}");
        return Some((
            AssetKind::SourceRepo {
                host: forge.to_owned(),
                org,
                repo,
            },
            canon,
        ));
    }
    if let Ok((host, org)) = canonicalize_source_repo_org(trimmed) {
        let canon = format!("repo:{host}/{org}/*");
        return Some((
            AssetKind::SourceRepo {
                host,
                org,
                repo: "*".to_owned(),
            },
            canon,
        ));
    }
    None
}

/// Computes the deterministic 16-hex `rule_id` for a canonicalized rule.
#[must_use]
pub fn compute_rule_id(kind: &AssetKind, canonical: &str, is_exclusion: bool) -> String {
    let kind_tag = match kind {
        AssetKind::ApexDomain { .. } => "apex_domain",
        AssetKind::WildcardDomain { .. } => "wildcard_domain",
        AssetKind::UrlPrefix { .. } => "url_prefix",
        AssetKind::IpAddr { .. } => "ip_addr",
        AssetKind::Cidr { .. } => "cidr",
        AssetKind::Asn { .. } => "asn",
        AssetKind::MobileAppId { .. } => "mobile_app_id",
        AssetKind::SourceRepo { .. } => "source_repo",
        AssetKind::UnsupportedManual { .. } => "unsupported_manual",
    };
    let payload = format!("{kind_tag}|{canonical}|{is_exclusion}");
    blake3_hex(payload.as_bytes())[..16].to_owned()
}

/// Parses a raw platform scope identifier into a deterministic canonical [`ScopeRule`].
///
/// Any malformed input, control/NUL/userinfo/backslash/IPv6-zone byte, multi/mid-label
/// wildcard (`*.*.example.com`, `api-*.example.com`), or bare Public Suffix wildcard
/// (`*.co.uk`, `*.amazonaws.com`, `*.github.io`) fails closed to [`AssetKind::UnsupportedManual`].
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn canonicalize_scope_identifier(
    raw: &str,
    hint_type: Option<&str>,
    is_exclusion: bool,
    include_apex_for_wildcards: bool,
    eligible_for_bounty: bool,
    eligible_for_submission: bool,
    max_severity: Option<String>,
    instruction: Option<String>,
) -> ScopeRule {
    if raw.bytes().any(|b| b < 0x20 || b == 0x7f) {
        let kind = AssetKind::UnsupportedManual {
            raw_type: hint_type.unwrap_or("malformed").to_ascii_lowercase(),
        };
        let canonical = "unsupported:control_bytes".to_owned();
        let rule_id = compute_rule_id(&kind, &canonical, is_exclusion);
        return ScopeRule {
            rule_id,
            raw_identifier: raw.to_owned(),
            kind,
            canonical,
            is_exclusion,
            eligible_for_bounty,
            eligible_for_submission,
            max_severity,
            instruction,
        };
    }
    let trimmed = raw.trim();
    let hint_lower = hint_type.unwrap_or("").trim().to_ascii_lowercase();

    let (kind, canonical) = parse_asset_kind(trimmed, &hint_lower, include_apex_for_wildcards);
    let rule_id = compute_rule_id(&kind, &canonical, is_exclusion);

    ScopeRule {
        rule_id,
        raw_identifier: raw.to_owned(),
        kind,
        canonical,
        is_exclusion,
        eligible_for_bounty,
        eligible_for_submission,
        max_severity,
        instruction,
    }
}

fn unsupported(raw: &str, hint_lower: &str) -> (AssetKind, String) {
    let label = if hint_lower.is_empty() {
        "unsupported".to_owned()
    } else {
        hint_lower.to_owned()
    };
    (
        AssetKind::UnsupportedManual { raw_type: label },
        format!("unsupported:{raw}"),
    )
}

fn parse_asset_kind(
    trimmed: &str,
    hint_lower: &str,
    include_apex_for_wildcards: bool,
) -> (AssetKind, String) {
    if trimmed.is_empty() || reject_control_and_whitespace(trimmed).is_err() {
        return unsupported(trimmed, hint_lower);
    }
    if trimmed.contains('\\') || trimmed.contains('@') {
        return unsupported(trimmed, hint_lower);
    }
    // Reject `%` globally for non-URL identifiers (blocks IPv6 zone-IDs); URL paths may carry
    // safe percent-encoding such as `%20` while authority `%` and path `%2f`/`%5c`/`%00` are
    // strictly rejected inside `parse_url_prefix`.
    if trimmed.contains('%') && !trimmed.contains("://") && !trimmed.contains('/') {
        return unsupported(trimmed, hint_lower);
    }

    // 1. Mobile app IDs (explicit prefix or platform hint).
    if let Some(pkg) = trimmed.strip_prefix("android:") {
        if is_valid_mobile_id(pkg) {
            return (
                AssetKind::MobileAppId {
                    store: "android".into(),
                    app_id: pkg.to_owned(),
                },
                format!("android:{pkg}"),
            );
        }
        return unsupported(trimmed, hint_lower);
    }
    if let Some(bundle) = trimmed.strip_prefix("ios:") {
        if is_valid_mobile_id(bundle) {
            return (
                AssetKind::MobileAppId {
                    store: "ios".into(),
                    app_id: bundle.to_owned(),
                },
                format!("ios:{bundle}"),
            );
        }
        return unsupported(trimmed, hint_lower);
    }
    if matches!(
        hint_lower,
        "google_play_app_id" | "android" | "apple_store_app_id" | "ios" | "mobile" | "mobile_app"
    ) && !trimmed.contains("://")
    {
        let store = if hint_lower.contains("apple") || hint_lower == "ios" {
            "ios"
        } else {
            "android"
        };
        if is_valid_mobile_id(trimmed) {
            return (
                AssetKind::MobileAppId {
                    store: store.into(),
                    app_id: trimmed.to_owned(),
                },
                format!("{store}:{trimmed}"),
            );
        }
        return unsupported(trimmed, hint_lower);
    }

    // 1b. Third-party mobile App Store URLs (Google Play & Apple App Store) BEFORE UrlPrefix!
    if let Some(app_asset) = parse_third_party_app_store(trimmed, hint_lower) {
        return app_asset;
    }

    // 2. Source repositories (`repo:` prefix, source-code hint, or explicit public Git forge URL).
    let is_repo_hint = matches!(
        hint_lower,
        "source_code" | "source_repo" | "open-source" | "github" | "git" | "smart_contract_repo"
    );
    if trimmed.starts_with("repo:") || trimmed.starts_with("REPO:") || is_repo_hint {
        if let Ok((host, org, repo)) = canonicalize_source_repo(trimmed) {
            let canon = format!("repo:{host}/{org}/{repo}");
            return (AssetKind::SourceRepo { host, org, repo }, canon);
        }
        if let Ok((host, org)) = canonicalize_source_repo_org(trimmed) {
            let canon = format!("repo:{host}/{org}/*");
            return (
                AssetKind::SourceRepo {
                    host,
                    org,
                    repo: "*".to_owned(),
                },
                canon,
            );
        }
        if is_repo_hint {
            return unsupported(trimmed, hint_lower);
        }
    }
    if let Some(repo_asset) = parse_public_git_forge_url(trimmed) {
        return repo_asset;
    }

    // 2b. Public blockchain explorers (smart-contract references, NEVER active web UrlPrefix!).
    if let Some(explorer_asset) = parse_block_explorer_url(trimmed, hint_lower) {
        return explorer_asset;
    }

    // 3. ASNs (`AS13335` or `asn` hint).
    if let Some(num_str) = trimmed
        .strip_prefix("AS")
        .or_else(|| trimmed.strip_prefix("as"))
    {
        if !num_str.is_empty() && num_str.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(asn) = num_str.parse::<u32>() {
                if asn > 0 {
                    return (AssetKind::Asn { asn }, format!("AS{asn}"));
                }
            }
        }
    }
    if hint_lower == "asn" {
        if let Ok(asn) = trimmed.parse::<u32>() {
            if asn > 0 {
                return (AssetKind::Asn { asn }, format!("AS{asn}"));
            }
        }
        return unsupported(trimmed, hint_lower);
    }

    // 4. Full HTTP/HTTPS URLs (`UrlPrefix`) — including `https://*.example.com` rejected/handled safely.
    if trimmed.contains("://") {
        if trimmed.contains('*') {
            return parse_wildcard_url_or_unsupported(
                trimmed,
                hint_lower,
                include_apex_for_wildcards,
            );
        }
        return parse_url_prefix(trimmed, hint_lower);
    }

    // 5. Wildcard domains (`*.example.com`). Reject multi/mid-label wildcards and PSL suffixes!
    if trimmed.contains('*') {
        if let Some(base_raw) = trimmed.strip_prefix("*.") {
            if base_raw.contains('*') || base_raw.contains('/') || base_raw.contains(':') {
                return unsupported(trimmed, hint_lower);
            }
            if let Ok(base_domain) = canonicalize_domain(base_raw) {
                if is_public_suffix_only(&base_domain) {
                    return unsupported(trimmed, hint_lower);
                }
                let canon = format!("*.{base_domain}");
                return (
                    AssetKind::WildcardDomain {
                        base_domain,
                        include_apex: include_apex_for_wildcards,
                    },
                    canon,
                );
            }
        }
        return unsupported(trimmed, hint_lower);
    }

    // 6. CIDR networks (`203.0.113.0/24`, `2001:db8::/32`).
    if trimmed.contains('/') {
        if let Ok(net) = trimmed.parse::<IpNet>() {
            let masked = net.trunc();
            let canon = masked.to_string();
            return (
                AssetKind::Cidr {
                    network: canon.clone(),
                },
                canon,
            );
        }
        // Could be a schemeless host/path like `api.example.com/v2`
        if let Some((host_part, path_part)) = trimmed.split_once('/') {
            if host_part.contains('%') {
                return unsupported(trimmed, hint_lower);
            }
            let synthetic = format!("https://{host_part}/{path_part}");
            let (kind, _) = parse_url_prefix(&synthetic, hint_lower);
            if let AssetKind::UrlPrefix {
                host,
                port,
                path_prefix,
                ..
            } = kind
            {
                let canon = format_url_prefix_canonical(None, &host, port, &path_prefix);
                return (
                    AssetKind::UrlPrefix {
                        scheme: None,
                        host,
                        port,
                        path_prefix,
                    },
                    canon,
                );
            }
        }
        return unsupported(trimmed, hint_lower);
    }

    // 7. Literal IPv4 / IPv6 (with optional brackets `[2001:db8::1]`).
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    if let Ok(ip) = unbracketed.parse::<IpAddr>() {
        return (AssetKind::IpAddr { ip }, ip.to_string());
    }

    // 8. Bare domain / FQDN (`ApexDomain`), guarded against bare public suffixes.
    if let Ok(domain) = canonicalize_domain(trimmed) {
        if is_public_suffix_only(&domain) {
            return unsupported(trimmed, hint_lower);
        }
        return (
            AssetKind::ApexDomain {
                domain: domain.clone(),
            },
            domain,
        );
    }

    unsupported(trimmed, hint_lower)
}

fn is_valid_mobile_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 200
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn parse_wildcard_url_or_unsupported(
    trimmed: &str,
    hint_lower: &str,
    include_apex_for_wildcards: bool,
) -> (AssetKind, String) {
    let rest = if let Some(r) = trimmed
        .strip_prefix("https://*.")
        .or_else(|| trimmed.strip_prefix("http://*."))
    {
        r
    } else {
        return unsupported(trimmed, hint_lower);
    };
    let (host_part, path_part) = match rest.split_once('/') {
        Some((h, p)) => (h, p),
        None => (rest, ""),
    };
    if !path_part.is_empty() || host_part.contains('*') || host_part.contains(':') {
        return unsupported(trimmed, hint_lower);
    }
    if let Ok(base_domain) = canonicalize_domain(host_part) {
        if !is_public_suffix_only(&base_domain) {
            let canon = format!("*.{base_domain}");
            return (
                AssetKind::WildcardDomain {
                    base_domain,
                    include_apex: include_apex_for_wildcards,
                },
                canon,
            );
        }
    }
    unsupported(trimmed, hint_lower)
}

fn parse_url_prefix(raw_url: &str, hint_lower: &str) -> (AssetKind, String) {
    let pre_query = raw_url.split(['?', '#']).next().unwrap_or(raw_url);
    let Some((raw_scheme, after_scheme)) = pre_query.split_once("://") else {
        return unsupported(raw_url, hint_lower);
    };
    if !raw_scheme.eq_ignore_ascii_case("http") && !raw_scheme.eq_ignore_ascii_case("https") {
        return unsupported(raw_url, hint_lower);
    }
    let (authority, raw_path) = match after_scheme.find('/') {
        Some(idx) => (&after_scheme[..idx], &after_scheme[idx..]),
        None => (after_scheme, ""),
    };
    if authority.is_empty() || authority.contains('%') || authority.contains('@') {
        return unsupported(raw_url, hint_lower);
    }
    if contains_forbidden_path_encoding(raw_path) {
        return unsupported(raw_url, hint_lower);
    }

    let Ok(parsed) = Url::parse(raw_url) else {
        return unsupported(raw_url, hint_lower);
    };
    let scheme = parsed.scheme().to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return unsupported(raw_url, hint_lower);
    }
    if !parsed.username().is_empty() || parsed.password().is_some() || parsed.port() == Some(0) {
        return unsupported(raw_url, hint_lower);
    }
    if contains_forbidden_path_encoding(parsed.path()) {
        return unsupported(raw_url, hint_lower);
    }
    let host_canon = match parsed.host() {
        Some(Host::Domain(d)) => match canonicalize_domain(d) {
            Ok(c) if !is_public_suffix_only(&c) => c,
            _ => return unsupported(raw_url, hint_lower),
        },
        Some(Host::Ipv4(v4)) => v4.to_string(),
        Some(Host::Ipv6(v6)) => v6.to_string(),
        None => return unsupported(raw_url, hint_lower),
    };
    // `url::Url::port()` already elides default ports (80 for http, 443 for https).
    let port = parsed.port();
    let path_prefix = normalize_url_path(parsed.path());
    let canon = format_url_prefix_canonical(Some(&scheme), &host_canon, port, &path_prefix);

    (
        AssetKind::UrlPrefix {
            scheme: Some(scheme),
            host: host_canon,
            port,
            path_prefix,
        },
        canon,
    )
}

fn format_url_prefix_canonical(
    scheme: Option<&str>,
    host: &str,
    port: Option<u16>,
    path_prefix: &str,
) -> String {
    let display_host = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    let port_suffix = port.map(|p| format!(":{p}")).unwrap_or_default();
    let path_suffix = if path_prefix == "/" {
        String::new()
    } else {
        path_prefix.to_owned()
    };
    match scheme {
        Some(s) => format!("{s}://{display_host}{port_suffix}{path_suffix}"),
        None => format!("{display_host}{port_suffix}{path_suffix}"),
    }
}

/// Returns `true` if two [`IpNet`] prefixes share the same IP family and overlap in any address.
#[must_use]
pub fn ipnets_overlap(a: IpNet, b: IpNet) -> bool {
    match (a, b) {
        (IpNet::V4(av4), IpNet::V4(bv4)) => {
            av4.contains(&bv4.network()) || bv4.contains(&av4.network())
        }
        (IpNet::V6(av6), IpNet::V6(bv6)) => {
            av6.contains(&bv6.network()) || bv6.contains(&av6.network())
        }
        _ => false,
    }
}

/// Checks whether `net` overlaps ANY unconditional hard-blocked IPv4 or IPv6 infrastructure
/// CIDR (matching `lodestone_core::net_guard`, including wider ranges like `168.0.0.0/7` or
/// `0.0.0.0/0` whose endpoints are public while enclosing RFC1918/IMDS/loopback space).
#[must_use]
pub fn cidr_overlaps_hard_blocked(net: IpNet, allow_loopback_sim: bool) -> Option<&'static str> {
    static HARD_V4: OnceLock<Vec<(IpNet, &'static str)>> = OnceLock::new();
    static HARD_V6: OnceLock<Vec<(IpNet, &'static str)>> = OnceLock::new();

    let net = net.trunc();
    match net {
        IpNet::V4(_) => {
            let blocks = HARD_V4.get_or_init(|| {
                [
                    ("0.0.0.0/8", "unspecified_v4"),
                    ("10.0.0.0/8", "rfc1918_10"),
                    ("100.64.0.0/10", "cgnat"),
                    ("100.100.100.200/32", "cloud_imds_alibaba"),
                    ("127.0.0.0/8", "loopback_v4"),
                    ("169.254.0.0/16", "link_local_or_imds_v4"),
                    ("172.16.0.0/12", "rfc1918_172"),
                    ("192.0.0.0/24", "ietf_protocol_v4"),
                    ("192.88.99.0/24", "6to4_relay_anycast_v4"),
                    ("192.168.0.0/16", "rfc1918_192"),
                    ("198.18.0.0/15", "benchmark_v4"),
                    ("224.0.0.0/4", "multicast_v4"),
                    ("240.0.0.0/4", "reserved_or_broadcast_v4"),
                ]
                .into_iter()
                .filter_map(|(cidr, cat)| cidr.parse::<IpNet>().ok().map(|parsed| (parsed, cat)))
                .collect()
            });
            for &(blocked, cat) in blocks {
                if allow_loopback_sim && cat == "loopback_v4" {
                    continue;
                }
                if ipnets_overlap(net, blocked) {
                    return Some(cat);
                }
            }
            None
        }
        IpNet::V6(_) => {
            let blocks = HARD_V6.get_or_init(|| {
                [
                    ("::/128", "unspecified_v6"),
                    ("::1/128", "loopback_v6"),
                    ("::ffff:0:0/96", "ipv4_mapped_v6"),
                    ("::ffff:0:0:0/96", "ipv4_translated_v6"),
                    ("::/96", "ipv4_compatible_v6"),
                    ("64:ff9b::/96", "nat64_rfc6052"),
                    ("64:ff9b:1::/48", "nat64_rfc8215"),
                    ("100::/64", "discard_v6"),
                    ("2001::/32", "teredo_v6"),
                    ("2001:2::/48", "benchmark_v6"),
                    ("2001:10::/28", "orchid_v6"),
                    ("2001:20::/28", "orchid_v2_v6"),
                    ("2002::/16", "6to4_v6"),
                    ("fd00:ec2::254/128", "cloud_imds_aws_v6"),
                    ("fc00::/7", "ula_v6"),
                    ("fe80::/10", "link_local_v6"),
                    ("fec0::/10", "site_local_v6"),
                    ("ff00::/8", "multicast_v6"),
                ]
                .into_iter()
                .filter_map(|(cidr, cat)| cidr.parse::<IpNet>().ok().map(|parsed| (parsed, cat)))
                .collect()
            });
            for &(blocked, cat) in blocks {
                if allow_loopback_sim && cat == "loopback_v6" {
                    continue;
                }
                if ipnets_overlap(net, blocked) {
                    return Some(cat);
                }
            }
            None
        }
    }
}

/// Validates a set of CIDR prefixes expanded from an authorized ASN rule.
///
/// Enforces:
/// - Small-pod prefix width ceiling (`>= /16` for IPv4, `>= /48` for IPv6).
/// - Bidirectional overlap check rejecting ANY prefix overlapping hard-blocked ranges
///   (RFC1918, IMDS, loopback, CGNAT, NAT64, 6to4, Teredo, etc., including interior ranges).
/// - Bidirectional overlap check rejecting ANY prefix overlapping an interior or enclosing
///   program exclusion IP or CIDR.
///
/// Returns `(accepted_cidrs, rejected_reasons)`.
#[must_use]
pub fn validate_asn_cidr_expansion(
    cidrs: &[IpNet],
    scope: &CompiledScopeAst,
    action: ScopeAction,
) -> (Vec<IpNet>, Vec<(IpNet, String)>) {
    let mut accepted = Vec::new();
    let mut rejected = Vec::new();

    for &raw_net in cidrs {
        let net = raw_net.trunc();
        match net {
            IpNet::V4(v4) if v4.prefix_len() < MAX_ASN_EXPAND_V4_MIN_PREFIX => {
                rejected.push((
                    net,
                    format!(
                        "IPv4 prefix /{} exceeds small-pod ASN expansion ceiling (/{})",
                        v4.prefix_len(),
                        MAX_ASN_EXPAND_V4_MIN_PREFIX
                    ),
                ));
                continue;
            }
            IpNet::V6(v6) if v6.prefix_len() < MAX_ASN_EXPAND_V6_MIN_PREFIX => {
                rejected.push((
                    net,
                    format!(
                        "IPv6 prefix /{} exceeds small-pod ASN expansion ceiling (/{})",
                        v6.prefix_len(),
                        MAX_ASN_EXPAND_V6_MIN_PREFIX
                    ),
                ));
                continue;
            }
            _ => {}
        }

        if let Some(cat) = cidr_overlaps_hard_blocked(net, scope.allow_loopback_sim) {
            rejected.push((net, format!("overlaps hard-blocked range ({cat})")));
            continue;
        }

        if let Some(rule_id) = scope.find_overlapping_cidr_exclusion(net) {
            rejected.push((net, format!("overlaps excluded IP/CIDR rule `{rule_id}`")));
            continue;
        }

        if let ScopeDecision::Deny { reason } = scope.evaluate_ip(net.network(), action) {
            rejected.push((net, reason.to_string()));
            continue;
        }

        accepted.push(net);
    }

    (accepted, rejected)
}

#[derive(Debug, Clone)]
struct RuleMeta {
    program_idx: usize,
    rule_id: Box<str>,
    eligible_for_bounty: bool,
    eligible_for_submission: bool,
}

#[derive(Debug, Clone)]
struct UrlPrefixMeta {
    meta: RuleMeta,
    scheme: Option<Box<str>>,
    port: Option<u16>,
    path_prefix: Box<str>,
}

#[derive(Debug, Clone)]
struct WildcardUrlExclusion {
    rule_id: Box<str>,
    port: Option<u16>,
    path_prefix: Box<str>,
}

#[derive(Debug, Clone)]
struct HostGlobExclusion {
    rule_id: Box<str>,
    pattern_lower: Box<str>,
}

/// Extracts the longest rightmost wildcard-free DNS suffix of a host glob pattern
/// (e.g. `"staging-*.example.com"` -> `Some("example.com")`, `"staging-*"` -> `None`).
fn host_glob_fixed_label_suffix(pattern_lower: &str) -> Option<&str> {
    let mut suffix_start: Option<usize> = None;
    let mut pos = pattern_lower.len();
    for label in pattern_lower.rsplit('.') {
        let label_start = pos.saturating_sub(label.len());
        if label.is_empty() || label.contains('*') || label.contains('?') {
            break;
        }
        suffix_start = Some(label_start);
        pos = label_start.saturating_sub(1);
    }
    suffix_start.map(|idx| &pattern_lower[idx..])
}

#[derive(Debug, Clone, Default)]
struct WildcardTrieNode<T> {
    children: HashMap<Box<str>, usize>,
    entries: Vec<T>,
    subtree_has_entry: bool,
    child_has_entry: bool,
}

/// Flat arena reversed-label suffix trie for `*.base_domain` rules (`O(labels)` zero-alloc lookup).
#[derive(Debug, Clone)]
struct WildcardTrie<T> {
    nodes: Vec<WildcardTrieNode<T>>,
}

impl<T> Default for WildcardTrie<T> {
    fn default() -> Self {
        Self {
            nodes: vec![WildcardTrieNode {
                children: HashMap::new(),
                entries: Vec::new(),
                subtree_has_entry: false,
                child_has_entry: false,
            }],
        }
    }
}

impl<T> WildcardTrie<T> {
    fn insert(&mut self, base_domain: &str, entry: T) {
        let mut cur = 0_usize;
        self.nodes[cur].subtree_has_entry = true;
        for label in base_domain.rsplit('.') {
            self.nodes[cur].child_has_entry = true;
            if let Some(&next) = self.nodes[cur].children.get(label) {
                cur = next;
            } else {
                let next_idx = self.nodes.len();
                self.nodes.push(WildcardTrieNode {
                    children: HashMap::new(),
                    entries: Vec::new(),
                    subtree_has_entry: false,
                    child_has_entry: false,
                });
                self.nodes[cur].children.insert(label.into(), next_idx);
                cur = next_idx;
            }
            self.nodes[cur].subtree_has_entry = true;
        }
        self.nodes[cur].entries.push(entry);
    }

    /// Visits all wildcard entries whose `base_domain` is a strict suffix of `canonical_host`
    /// (i.e. `canonical_host` ends with `.{base_domain}`).
    fn visit_strict_suffixes<F>(&self, canonical_host: &str, mut f: F)
    where
        F: FnMut(&T) -> bool,
    {
        let mut cur = 0_usize;
        let mut iter = canonical_host.rsplit('.').peekable();
        while let Some(label) = iter.next() {
            // Stop before consuming the leftmost label so `base_domain` itself is not matched
            // as a strict subdomain (apex matching is indexed in `exact_hosts` when `include_apex`).
            if iter.peek().is_none() {
                break;
            }
            let Some(&next) = self.nodes[cur].children.get(label) else {
                break;
            };
            cur = next;
            for entry in &self.nodes[cur].entries {
                if !f(entry) {
                    return;
                }
            }
        }
    }

    /// Visits all entries whose key equals `canonical_host` OR is a strict domain suffix of
    /// `canonical_host` (`O(labels)`, zero allocations).
    fn visit_suffixes_inclusive<F>(&self, canonical_host: &str, mut f: F)
    where
        F: FnMut(&T) -> bool,
    {
        let mut cur = 0_usize;
        for label in canonical_host.rsplit('.') {
            let Some(&next) = self.nodes[cur].children.get(label) else {
                break;
            };
            cur = next;
            for entry in &self.nodes[cur].entries {
                if !f(entry) {
                    return;
                }
            }
        }
    }

    /// Returns `true` iff any inserted key equals `base_domain` or is a strict descendant
    /// (`*.base_domain`) in strictly `O(labels)` time.
    fn has_exact_or_descendant(&self, base_domain: &str) -> bool {
        let mut cur = 0_usize;
        for label in base_domain.rsplit('.') {
            let Some(&next) = self.nodes[cur].children.get(label) else {
                return false;
            };
            cur = next;
        }
        self.nodes[cur].subtree_has_entry
    }

    /// Returns `true` if ANY wildcard entry in this trie overlaps `base_domain` or any
    /// subdomain `*.base_domain` (i.e., an ancestor wildcard `*.parent`, exact `*.base_domain`,
    /// or descendant wildcard `*.sub.base_domain`) in strictly `O(labels)` time.
    fn has_any_overlap_with(&self, base_domain: &str) -> bool {
        let mut cur = 0_usize;
        for label in base_domain.rsplit('.') {
            let Some(node) = self.nodes.get(cur) else {
                return false;
            };
            if !node.entries.is_empty() {
                return true;
            }
            let Some(&next) = node.children.get(label) else {
                return false;
            };
            cur = next;
        }
        self.nodes.get(cur).is_some_and(|n| n.subtree_has_entry)
    }

    /// Returns `true` if any entry stored along ancestors of `base_domain` (or at `base_domain`)
    /// satisfies `predicate`, OR if any strict descendant beneath `base_domain` exists (`O(labels)`).
    fn has_glob_overlap_with<F>(&self, base_domain: &str, mut predicate: F) -> bool
    where
        F: FnMut(&T) -> bool,
    {
        let mut cur = 0_usize;
        for label in base_domain.rsplit('.') {
            let Some(node) = self.nodes.get(cur) else {
                return false;
            };
            if node.entries.iter().any(&mut predicate) {
                return true;
            }
            let Some(&next) = node.children.get(label) else {
                return false;
            };
            cur = next;
        }
        if let Some(node) = self.nodes.get(cur) {
            if node.child_has_entry || node.entries.iter().any(&mut predicate) {
                return true;
            }
        }
        false
    }
}

/// Sound (zero-false-negative) necessary check for whether a host glob pattern (using `*`/`?`)
/// can possibly match `base` or any subdomain ending in `dot_base` (`".{base}"`).
fn host_glob_can_overlap_domain(pattern_lower: &str, base: &str, dot_base: &str) -> bool {
    let p = pattern_lower.trim().trim_end_matches('.');
    if p.is_empty() {
        return false;
    }
    let Some(last_wild) = p.rfind(['*', '?']) else {
        return p == base || p.ends_with(dot_base);
    };
    let tail = &p[last_wild + 1..];
    if tail.is_empty() {
        // Pattern ends in a wildcard (e.g. `staging-*` or `*.internal.*`): fail closed.
        return true;
    }
    tail.ends_with(dot_base) || dot_base.ends_with(tail) || base.ends_with(tail)
}

#[derive(Debug, Clone)]
struct RadixNode<T> {
    children: [Option<usize>; 2],
    entries: Vec<T>,
    subtree_has_entry: bool,
}

impl<T> Default for RadixNode<T> {
    fn default() -> Self {
        Self {
            children: [None, None],
            entries: Vec::new(),
            subtree_has_entry: false,
        }
    }
}

/// Binary radix trie for IPv4/IPv6 addresses and CIDRs (`O(32)` / `O(128)` zero-alloc lookup).
#[derive(Debug, Clone)]
struct BitRadixTrie<T> {
    nodes: Vec<RadixNode<T>>,
}

impl<T> Default for BitRadixTrie<T> {
    fn default() -> Self {
        Self {
            nodes: vec![RadixNode::default()],
        }
    }
}

impl<T> BitRadixTrie<T> {
    fn insert_bits(&mut self, bits: u128, bit_width: u8, prefix_len: u8, entry: T) {
        let mut cur = 0_usize;
        self.nodes[cur].subtree_has_entry = true;
        let capped = prefix_len.min(bit_width);
        for depth in 0..capped {
            let shift = bit_width - 1 - depth;
            let bit = ((bits >> shift) & 1) as usize;
            let next = if let Some(idx) = self.nodes[cur].children[bit] {
                idx
            } else {
                let idx = self.nodes.len();
                self.nodes.push(RadixNode::default());
                self.nodes[cur].children[bit] = Some(idx);
                idx
            };
            cur = next;
            self.nodes[cur].subtree_has_entry = true;
        }
        self.nodes[cur].entries.push(entry);
    }

    fn visit_matching_bits<F>(&self, bits: u128, bit_width: u8, mut f: F)
    where
        F: FnMut(&T) -> bool,
    {
        let mut cur = 0_usize;
        for entry in &self.nodes[cur].entries {
            if !f(entry) {
                return;
            }
        }
        for depth in 0..bit_width {
            let shift = bit_width - 1 - depth;
            let bit = ((bits >> shift) & 1) as usize;
            let Some(next) = self.nodes[cur].children[bit] else {
                break;
            };
            cur = next;
            for entry in &self.nodes[cur].entries {
                if !f(entry) {
                    return;
                }
            }
        }
    }

    /// Finds any entry stored along the path to `prefix` (enclosing supernet) OR anywhere inside
    /// `prefix`'s subtree (interior subnet / excluded host IP).
    fn find_overlapping_bits(&self, bits: u128, bit_width: u8, prefix_len: u8) -> Option<&T> {
        let mut cur = 0_usize;
        if let Some(first) = self.nodes[cur].entries.first() {
            return Some(first);
        }
        let capped = prefix_len.min(bit_width);
        for depth in 0..capped {
            let shift = bit_width - 1 - depth;
            let bit = ((bits >> shift) & 1) as usize;
            let next = self.nodes[cur].children[bit]?;
            cur = next;
            if let Some(first) = self.nodes[cur].entries.first() {
                return Some(first);
            }
        }
        if !self.nodes[cur].subtree_has_entry {
            return None;
        }
        // DFS inside subtree to find the first interior entry (iterative, bounded by trie nodes).
        let mut stack = vec![cur];
        while let Some(node_idx) = stack.pop() {
            if let Some(first) = self.nodes[node_idx].entries.first() {
                return Some(first);
            }
            if let Some(right) = self.nodes[node_idx].children[1] {
                if self.nodes[right].subtree_has_entry {
                    stack.push(right);
                }
            }
            if let Some(left) = self.nodes[node_idx].children[0] {
                if self.nodes[left].subtree_has_entry {
                    stack.push(left);
                }
            }
        }
        None
    }
}

#[inline]
fn ipv4_to_u128(ip: Ipv4Addr) -> u128 {
    u128::from(u32::from(ip))
}

#[inline]
fn ipv6_to_u128(ip: Ipv6Addr) -> u128 {
    u128::from(ip)
}

fn default_port_for_scheme(scheme: &str) -> Option<u16> {
    match scheme {
        "http" => Some(80),
        "https" => Some(443),
        _ => None,
    }
}

#[derive(Debug, Clone)]
struct CompiledProgramMeta {
    program_id: Box<str>,
    active: bool,
    automation_mode: AutomationPolicy,
    has_domain_or_url_includes: bool,
    has_asn_includes: bool,
    has_any_includes: bool,
    unparseable_network_exclusion_rule_id: Option<Box<str>>,
}

impl CompiledProgramMeta {
    fn action_permitted(&self, action: ScopeAction) -> Result<(), String> {
        if !self.active {
            return Err(format!("program `{}` is inactive", self.program_id));
        }
        match self.automation_mode {
            AutomationPolicy::ActiveAllowed => Ok(()),
            AutomationPolicy::PassiveOnly => {
                if action.is_active() {
                    Err(format!(
                        "program `{}` is PassiveOnly (automated active scanning forbidden)",
                        self.program_id
                    ))
                } else {
                    Ok(())
                }
            }
            AutomationPolicy::ManualOnly => {
                if matches!(action, ScopeAction::Passive) {
                    Ok(())
                } else {
                    Err(format!(
                        "program `{}` is ManualOnly (autonomous active/whitebox execution forbidden)",
                        self.program_id
                    ))
                }
            }
        }
    }
}

/// Attempts to parse an exclusion that degraded to `AssetKind::UnsupportedManual` (such as
/// `https://*.example.com/admin`, `*.amazonaws.com`, or `staging-*.example.com`) into a
/// fail-closed exclusion matcher.
enum ParsedFallbackExclusion {
    WildcardDomain(String),
    WildcardUrl {
        base_domain: String,
        port: Option<u16>,
        path_prefix: String,
    },
    HostGlob(String),
    SourceRepo {
        host: String,
        org: String,
        repo: String,
    },
    SourceRepoOrg {
        host: String,
        org: String,
    },
    UnparseableNetwork,
    NonNetworkProse,
}

fn parse_fallback_exclusion(raw: &str) -> ParsedFallbackExclusion {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return ParsedFallbackExclusion::NonNetworkProse;
    }

    // 0. Source code repository / Git forge org exclusions (e.g. `github.com/sendgrid`,
    //    `https://github.com/supabase-community/`, `https://gitlab.com/org/repo`) and
    //    third-party mobile store / block explorer URLs are non-network exclusions and
    //    MUST NOT poison network evaluation as `UnparseableNetwork` (`#383 #1`, `#383 #4`).
    if let Ok((host, org, repo)) = canonicalize_source_repo(trimmed) {
        return ParsedFallbackExclusion::SourceRepo { host, org, repo };
    }
    if let Ok((host, org)) = canonicalize_source_repo_org(trimmed) {
        return ParsedFallbackExclusion::SourceRepoOrg { host, org };
    }
    if parse_third_party_app_store(trimmed, "").is_some()
        || parse_block_explorer_url(trimmed, "").is_some()
    {
        return ParsedFallbackExclusion::NonNetworkProse;
    }

    // 1. Wildcard URL exclusion (`https://*.example.com/admin`, `http://*.example.com:8443/v1`).
    if let Some(rest) = trimmed
        .strip_prefix("https://*.")
        .or_else(|| trimmed.strip_prefix("http://*."))
        .or_else(|| trimmed.strip_prefix("HTTPS://*."))
        .or_else(|| trimmed.strip_prefix("HTTP://*."))
    {
        let pre_query = rest.split(['?', '#']).next().unwrap_or(rest);
        let (host_port, raw_path) = match pre_query.find('/') {
            Some(idx) => (&pre_query[..idx], &pre_query[idx..]),
            None => (pre_query, "/"),
        };
        let (host_raw, port) = match host_port.rsplit_once(':') {
            Some((h, p_str)) if !p_str.is_empty() && p_str.bytes().all(|b| b.is_ascii_digit()) => {
                match p_str.parse::<u16>() {
                    Ok(p) if p > 0 => (h, Some(p)),
                    _ => return ParsedFallbackExclusion::UnparseableNetwork,
                }
            }
            _ => (host_port, None),
        };
        if let Ok(base_domain) = canonicalize_domain(host_raw) {
            return ParsedFallbackExclusion::WildcardUrl {
                base_domain,
                port,
                path_prefix: normalize_url_path(raw_path),
            };
        }
        return ParsedFallbackExclusion::UnparseableNetwork;
    }

    // 2. Wildcard over shared cloud/PSL root (`*.amazonaws.com`, `*.github.io`, `*.co.uk`).
    if let Some(base_raw) = trimmed.strip_prefix("*.") {
        if !base_raw.contains('*') && !base_raw.contains('/') && !base_raw.contains(':') {
            if let Ok(base_domain) = canonicalize_domain(base_raw) {
                return ParsedFallbackExclusion::WildcardDomain(base_domain);
            }
        }
    }

    // 3. Host-glob exclusion (`staging-*.example.com`, `*-dev.example.com`).
    if trimmed.contains('*')
        && !trimmed.contains("://")
        && !trimmed.contains('/')
        && !trimmed.contains('\\')
        && !trimmed.bytes().any(|b| b <= 0x20 || b == 0x7f)
    {
        let lower = trimmed.trim_end_matches('.').to_ascii_lowercase();
        let valid_chars = lower.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'_' | b'*')
        });
        if valid_chars && lower.contains('.') {
            return ParsedFallbackExclusion::HostGlob(lower);
        }
        return ParsedFallbackExclusion::UnparseableNetwork;
    }

    // 4. Plain multi-word human prose (e.g. "Social engineering", "Physical security testing",
    //    "E-mail server configuration (DKIM/SPF/DMARC)") without URL (`://`) or wildcard (`*`)
    //    syntax does not represent a network asset pattern (`#423` P2 #1).
    let has_whitespace = trimmed.contains(' ');
    let looks_like_network = trimmed.contains("://")
        || trimmed.contains('*')
        || (!has_whitespace
            && (trimmed.contains('/') || trimmed.contains('.') || trimmed.contains(':')));
    if looks_like_network {
        ParsedFallbackExclusion::UnparseableNetwork
    } else {
        ParsedFallbackExclusion::NonNetworkProse
    }
}

/// Returns `true` ONLY for concrete, parseable network exclusion rules (`ApexDomain`,
/// `WildcardDomain`, `UrlPrefix`, `IpAddr`, valid `Cidr`, and parseable fallback
/// `WildcardDomain` / `WildcardUrl` / `HostGlob` exclusions).
///
/// Always returns `false` for non-exclusions (`!rule.is_exclusion`), `SourceRepo`,
/// `MobileAppId`, `Asn`, unparseable CIDRs, and `UnsupportedManual` rules that degrade to
/// `UnparseableNetwork` / `NonNetworkProse` / `SourceRepo*` — preventing cross-program
/// exclusion merging from poisoning unrelated programs (`#383 #1`).
#[must_use]
pub fn is_concrete_network_exclusion(rule: &ScopeRule) -> bool {
    if !rule.is_exclusion {
        return false;
    }
    match &rule.kind {
        AssetKind::ApexDomain { .. }
        | AssetKind::WildcardDomain { .. }
        | AssetKind::UrlPrefix { .. }
        | AssetKind::IpAddr { .. } => true,
        AssetKind::Cidr { network } => network.parse::<IpNet>().is_ok(),
        AssetKind::UnsupportedManual { .. } => matches!(
            parse_fallback_exclusion(&rule.raw_identifier),
            ParsedFallbackExclusion::WildcardDomain(_)
                | ParsedFallbackExclusion::WildcardUrl { .. }
                | ParsedFallbackExclusion::HostGlob(_)
        ),
        AssetKind::Asn { .. } | AssetKind::MobileAppId { .. } | AssetKind::SourceRepo { .. } => {
            false
        }
    }
}

type MobileKey = (Box<str>, Box<str>);
type RepoKey = (Box<str>, Box<str>, Box<str>);
type RepoOrgKey = (Box<str>, Box<str>);

/// Compiled concrete network exclusion lookup structure reused both inside each
/// [`CompiledScopeAst`] and as a zero-copy `Arc`-shared [`SharedExclusions`] overlay.
#[derive(Debug, Clone, Default)]
struct ExclusionIndex {
    exact_hosts: HashMap<Box<str>, Box<str>>,
    wildcards: WildcardTrie<Box<str>>,
    fallback_wildcards: WildcardTrie<Box<str>>,
    fallback_wildcard_bases: BTreeSet<Box<str>>,
    url_by_host: HashMap<Box<str>, Vec<UrlPrefixMeta>>,
    /// Reversed-label index over `exact_hosts` and `url_by_host` keys for `O(L)`
    /// `wildcard_has_overlapping_exclusion` checks.
    exact_and_url_hosts_trie: WildcardTrie<()>,
    /// Reversed-label trie for `https://*.base/path` wildcard-URL exclusions (`O(L)` lookup).
    wildcard_urls_trie: WildcardTrie<WildcardUrlExclusion>,
    /// Reversed-label trie for suffix-anchored host globs (`staging-*.example.com`, `O(L)` lookup).
    host_globs_trie: WildcardTrie<HostGlobExclusion>,
    /// Fallback list for trailing-wildcard host globs lacking any fixed rightmost label.
    host_globs_unanchored: Vec<HostGlobExclusion>,
    v4: BitRadixTrie<Box<str>>,
    v6: BitRadixTrie<Box<str>>,
    rule_count: usize,
}

impl ExclusionIndex {
    /// Inserts a concrete network exclusion rule into this index. Returns `true` if indexed.
    fn insert_concrete_network_rule(&mut self, rule: &ScopeRule, prog_idx: usize) -> bool {
        let rid: Box<str> = rule.rule_id.as_str().into();
        match &rule.kind {
            AssetKind::ApexDomain { domain } => {
                let d_low = domain.to_ascii_lowercase();
                self.exact_and_url_hosts_trie.insert(&d_low, ());
                let d: Box<str> = d_low.into();
                self.exact_hosts.entry(d).or_insert(rid);
                self.rule_count += 1;
                true
            }
            AssetKind::WildcardDomain {
                base_domain,
                include_apex,
            } => {
                let base = base_domain.to_ascii_lowercase();
                if *include_apex {
                    self.exact_and_url_hosts_trie.insert(&base, ());
                    self.exact_hosts
                        .entry(base.as_str().into())
                        .or_insert_with(|| rid.clone());
                }
                self.wildcards.insert(&base, rid);
                self.rule_count += 1;
                true
            }
            AssetKind::UrlPrefix {
                scheme,
                host,
                port,
                path_prefix,
            } => {
                let h_low = host.to_ascii_lowercase();
                self.exact_and_url_hosts_trie.insert(&h_low, ());
                let h: Box<str> = h_low.into();
                let norm_p: Box<str> = normalize_url_path(path_prefix).into();
                self.url_by_host.entry(h).or_default().push(UrlPrefixMeta {
                    meta: RuleMeta {
                        program_idx: prog_idx,
                        rule_id: rid,
                        eligible_for_bounty: false,
                        eligible_for_submission: false,
                    },
                    scheme: scheme.as_ref().map(|s| s.to_ascii_lowercase().into()),
                    port: *port,
                    path_prefix: norm_p,
                });
                self.rule_count += 1;
                true
            }
            AssetKind::IpAddr { ip } => {
                match *ip {
                    IpAddr::V4(v4) => self.v4.insert_bits(ipv4_to_u128(v4), 32, 32, rid),
                    IpAddr::V6(v6) => self.v6.insert_bits(ipv6_to_u128(v6), 128, 128, rid),
                }
                self.rule_count += 1;
                true
            }
            AssetKind::Cidr { network } => {
                if let Ok(net) = network.parse::<IpNet>() {
                    match net.trunc() {
                        IpNet::V4(v4) => self.v4.insert_bits(
                            ipv4_to_u128(v4.network()),
                            32,
                            v4.prefix_len(),
                            rid,
                        ),
                        IpNet::V6(v6) => self.v6.insert_bits(
                            ipv6_to_u128(v6.network()),
                            128,
                            v6.prefix_len(),
                            rid,
                        ),
                    }
                    self.rule_count += 1;
                    true
                } else {
                    false
                }
            }
            AssetKind::UnsupportedManual { .. } => {
                match parse_fallback_exclusion(&rule.raw_identifier) {
                    ParsedFallbackExclusion::WildcardDomain(base) => {
                        self.exact_and_url_hosts_trie.insert(&base, ());
                        self.exact_hosts
                            .entry(base.as_str().into())
                            .or_insert_with(|| rid.clone());
                        self.fallback_wildcards.insert(&base, rid.clone());
                        self.fallback_wildcard_bases.insert(base.as_str().into());
                        self.wildcards.insert(&base, rid);
                        self.rule_count += 1;
                        true
                    }
                    ParsedFallbackExclusion::WildcardUrl {
                        base_domain,
                        port,
                        path_prefix,
                    } => {
                        self.wildcard_urls_trie.insert(
                            &base_domain,
                            WildcardUrlExclusion {
                                rule_id: rid,
                                port,
                                path_prefix: path_prefix.into(),
                            },
                        );
                        self.rule_count += 1;
                        true
                    }
                    ParsedFallbackExclusion::HostGlob(pattern_lower) => {
                        let glob = HostGlobExclusion {
                            rule_id: rid,
                            pattern_lower: pattern_lower.as_str().into(),
                        };
                        if let Some(fixed_suffix) = host_glob_fixed_label_suffix(&pattern_lower) {
                            self.host_globs_trie.insert(fixed_suffix, glob);
                        } else {
                            self.host_globs_unanchored.push(glob);
                        }
                        self.rule_count += 1;
                        true
                    }
                    ParsedFallbackExclusion::SourceRepo { .. }
                    | ParsedFallbackExclusion::SourceRepoOrg { .. }
                    | ParsedFallbackExclusion::UnparseableNetwork
                    | ParsedFallbackExclusion::NonNetworkProse => false,
                }
            }
            AssetKind::Asn { .. }
            | AssetKind::MobileAppId { .. }
            | AssetKind::SourceRepo { .. } => false,
        }
    }

    fn find_excluding_cidr_or_ip(&self, ip: IpAddr) -> Option<String> {
        let mut found: Option<String> = None;
        match ip {
            IpAddr::V4(v4) => {
                self.v4.visit_matching_bits(ipv4_to_u128(v4), 32, |rid| {
                    found = Some(rid.to_string());
                    false
                });
            }
            IpAddr::V6(v6) => {
                self.v6.visit_matching_bits(ipv6_to_u128(v6), 128, |rid| {
                    found = Some(rid.to_string());
                    false
                });
            }
        }
        found
    }

    fn find_overlapping_cidr_exclusion(&self, net: IpNet) -> Option<String> {
        match net.trunc() {
            IpNet::V4(v4) => self
                .v4
                .find_overlapping_bits(ipv4_to_u128(v4.network()), 32, v4.prefix_len())
                .map(ToString::to_string),
            IpNet::V6(v6) => self
                .v6
                .find_overlapping_bits(ipv6_to_u128(v6.network()), 128, v6.prefix_len())
                .map(ToString::to_string),
        }
    }

    fn host_has_path_specific_exclusion(
        &self,
        canonical: &str,
        port: Option<u16>,
    ) -> Option<String> {
        if let Some(urls) = self.url_by_host.get(canonical) {
            for u in urls {
                if u.path_prefix.as_ref() != "/" && exclusion_port_matches(u.port, port) {
                    return Some(u.meta.rule_id.to_string());
                }
            }
        }
        let mut found: Option<String> = None;
        self.wildcard_urls_trie
            .visit_suffixes_inclusive(canonical, |wu| {
                if wu.path_prefix.as_ref() != "/" && exclusion_port_matches(wu.port, port) {
                    found = Some(wu.rule_id.to_string());
                    return false;
                }
                true
            });
        found
    }

    fn wildcard_has_overlapping_exclusion(&self, base: &str, dot_base: &str) -> bool {
        if self.exact_and_url_hosts_trie.has_exact_or_descendant(base) {
            return true;
        }
        if self.wildcards.has_any_overlap_with(base) {
            return true;
        }
        if self.wildcard_urls_trie.has_any_overlap_with(base) {
            return true;
        }
        if self.host_globs_trie.has_glob_overlap_with(base, |g| {
            host_glob_can_overlap_domain(&g.pattern_lower, base, dot_base)
        }) {
            return true;
        }
        self.host_globs_unanchored
            .iter()
            .any(|g| host_glob_can_overlap_domain(&g.pattern_lower, base, dot_base))
    }

    fn wildcard_has_unrepresentable_lazarus_exclusion(&self, base: &str, dot_base: &str) -> bool {
        if self.fallback_wildcards.has_any_overlap_with(base) {
            return true;
        }
        if self.wildcard_urls_trie.has_any_overlap_with(base) {
            return true;
        }
        if self.host_globs_trie.has_glob_overlap_with(base, |g| {
            host_glob_can_overlap_domain(&g.pattern_lower, base, dot_base)
        }) {
            return true;
        }
        self.host_globs_unanchored
            .iter()
            .any(|g| host_glob_can_overlap_domain(&g.pattern_lower, base, dot_base))
    }

    fn find_connect_ip_url_exclusion(&self, ip_str: &str, port: u16) -> Option<String> {
        if let Some(urls) = self.url_by_host.get(ip_str) {
            for u in urls {
                if exclusion_port_matches(u.port, Some(port)) {
                    return Some(u.meta.rule_id.to_string());
                }
            }
        }
        None
    }

    fn prefix_has_overlapping_path_exclusion(
        &self,
        canonical: &str,
        port: Option<u16>,
        norm_inc: &str,
    ) -> Option<String> {
        if let Some(urls) = self.url_by_host.get(canonical) {
            for u in urls {
                if exclusion_port_matches(u.port, port)
                    && (url_path_matches_prefix_norm(&u.path_prefix, norm_inc, true)
                        || url_path_matches_prefix_norm(norm_inc, &u.path_prefix, true))
                {
                    return Some(u.meta.rule_id.to_string());
                }
            }
        }
        let mut found: Option<String> = None;
        self.wildcard_urls_trie
            .visit_suffixes_inclusive(canonical, |wu| {
                if exclusion_port_matches(wu.port, port)
                    && (url_path_matches_prefix_norm(&wu.path_prefix, norm_inc, true)
                        || url_path_matches_prefix_norm(norm_inc, &wu.path_prefix, true))
                {
                    found = Some(wu.rule_id.to_string());
                    return false;
                }
                true
            });
        found
    }

    fn find_host_glob_exclusion(&self, canonical_host: &str) -> Option<String> {
        let mut glob_rid: Option<String> = None;
        self.host_globs_trie
            .visit_suffixes_inclusive(canonical_host, |glob| {
                if glob_matches_ascii(&glob.pattern_lower, canonical_host) {
                    glob_rid = Some(glob.rule_id.to_string());
                    return false;
                }
                true
            });
        if glob_rid.is_some() {
            return glob_rid;
        }
        for glob in &self.host_globs_unanchored {
            if glob_matches_ascii(&glob.pattern_lower, canonical_host) {
                return Some(glob.rule_id.to_string());
            }
        }
        None
    }

    fn find_host_exclusion(&self, canonical_host: &str) -> Option<String> {
        if let Some(rid) = self.exact_hosts.get(canonical_host) {
            return Some(rid.to_string());
        }
        let mut wild_rid: Option<String> = None;
        self.wildcards.visit_strict_suffixes(canonical_host, |rid| {
            wild_rid = Some(rid.to_string());
            false
        });
        if wild_rid.is_some() {
            return wild_rid;
        }
        if let Some(urls) = self.url_by_host.get(canonical_host) {
            for u in urls {
                if u.path_prefix.as_ref() == "/" {
                    return Some(u.meta.rule_id.to_string());
                }
            }
        }
        let mut wurl_rid: Option<String> = None;
        self.wildcard_urls_trie
            .visit_suffixes_inclusive(canonical_host, |wu| {
                if wu.path_prefix.as_ref() == "/" {
                    wurl_rid = Some(wu.rule_id.to_string());
                    return false;
                }
                true
            });
        if wurl_rid.is_some() {
            return wurl_rid;
        }
        self.find_host_glob_exclusion(canonical_host)
    }

    fn find_url_host_or_path_exclusion(
        &self,
        canonical_host: &str,
        host_ip: Option<IpAddr>,
        effective_port: Option<u16>,
        norm_path: &str,
    ) -> Option<String> {
        if let Some(ip) = host_ip {
            if let Some(rule_id) = self.find_excluding_cidr_or_ip(ip) {
                return Some(rule_id);
            }
        } else {
            if let Some(rid) = self.exact_hosts.get(canonical_host) {
                return Some(rid.to_string());
            }
            let mut wild_rid: Option<String> = None;
            self.wildcards.visit_strict_suffixes(canonical_host, |rid| {
                wild_rid = Some(rid.to_string());
                false
            });
            if wild_rid.is_some() {
                return wild_rid;
            }
            if let Some(rule_id) = self.find_host_glob_exclusion(canonical_host) {
                return Some(rule_id);
            }
        }

        if let Some(urls) = self.url_by_host.get(canonical_host) {
            for u in urls {
                if exclusion_url_matches(u, effective_port, norm_path) {
                    return Some(u.meta.rule_id.to_string());
                }
            }
        }
        let mut wurl_deny: Option<String> = None;
        self.wildcard_urls_trie
            .visit_suffixes_inclusive(canonical_host, |wu| {
                if exclusion_port_matches(wu.port, effective_port)
                    && url_path_matches_prefix_norm(norm_path, &wu.path_prefix, true)
                {
                    wurl_deny = Some(wu.rule_id.to_string());
                    return false;
                }
                true
            });
        wurl_deny
    }
}

/// Pre-compiled, immutable global concrete-network exclusion overlay shared via `Arc`
/// across per-program [`CompiledScopeAst`] instances in `O(1)` memory per program (`#383 #1`).
///
/// Only rules passing [`is_concrete_network_exclusion`] are indexed so unparseable or
/// non-network rules (`SourceRepo`, `MobileAppId`, `UnsupportedManual` prose) in one program
/// can NEVER poison unrelated programs.
#[derive(Debug, Clone, Default)]
pub struct SharedExclusions(ExclusionIndex);

impl SharedExclusions {
    /// Compiles a shared exclusion overlay from a slice of [`ScopeRule`]s, indexing ONLY
    /// concrete network exclusions ([`is_concrete_network_exclusion`]).
    #[must_use]
    pub fn from_rules(rules: &[ScopeRule]) -> Arc<Self> {
        let mut idx = ExclusionIndex::default();
        for rule in rules {
            if is_concrete_network_exclusion(rule) {
                idx.insert_concrete_network_rule(rule, 0);
            }
        }
        Arc::new(Self(idx))
    }

    /// Compiles a shared exclusion overlay across all `excludes` of `programs`, indexing ONLY
    /// concrete network exclusions ([`is_concrete_network_exclusion`]).
    #[must_use]
    pub fn from_programs(programs: &[ProgramRecord]) -> Arc<Self> {
        let mut idx = ExclusionIndex::default();
        for record in programs {
            for rule in &record.excludes {
                if is_concrete_network_exclusion(rule) {
                    idx.insert_concrete_network_rule(rule, 0);
                }
            }
        }
        Arc::new(Self(idx))
    }

    /// Returns the number of concrete network exclusion rules indexed in this shared overlay.
    #[must_use]
    pub const fn rule_count(&self) -> usize {
        self.0.rule_count
    }

    /// Returns `true` if no concrete network exclusions are indexed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.rule_count == 0
    }
}

#[inline]
const fn scope_action_slot(action: ScopeAction) -> usize {
    match action {
        ScopeAction::Passive => 0,
        ScopeAction::ActiveSafe => 1,
        ScopeAction::AuthorizedAuthDiff => 2,
        ScopeAction::WhiteboxRepo => 3,
    }
}

fn compute_post_dns_ip_decision(
    programs: &[CompiledProgramMeta],
    action: ScopeAction,
) -> ScopeDecision {
    let mut policy_denial: Option<String> = None;
    for prog in programs {
        let has_non_ip_scope = prog.has_domain_or_url_includes || prog.has_asn_includes;
        if has_non_ip_scope {
            if let Some(bad_exc) = &prog.unparseable_network_exclusion_rule_id {
                return ScopeDecision::Deny {
                    reason: ScopeDenyReason::ExplicitlyExcluded {
                        rule_id: bad_exc.to_string(),
                    },
                };
            }
            match prog.action_permitted(action) {
                Ok(()) => {
                    return ScopeDecision::Allow {
                        program_id: prog.program_id.to_string(),
                        rule_id: "post_dns_ip_cleared".into(),
                        eligible_for_bounty: true,
                    };
                }
                Err(detail) => {
                    policy_denial.get_or_insert(detail);
                }
            }
        }
    }

    if let Some(detail) = policy_denial {
        ScopeDecision::Deny {
            reason: ScopeDenyReason::PolicyDisallowed { detail },
        }
    } else {
        ScopeDecision::Deny {
            reason: ScopeDenyReason::NotInScope,
        }
    }
}

/// Authoritative, fail-closed compiled scope AST enforcing:
/// `MalformedCheck -> HardBlockInfra -> Program Exclusions -> Program Policy -> Includes -> Deny`.
#[derive(Debug, Clone)]
pub struct CompiledScopeAst {
    programs: Vec<CompiledProgramMeta>,
    // Own program exclusion indexes (ALWAYS evaluated before includes).
    exclusions: ExclusionIndex,
    // Optional zero-copy shared global concrete-network exclusion overlay (`#383 #1`).
    shared_exclusions: Option<Arc<SharedExclusions>>,
    exclude_asns: HashSet<u32>,
    exclude_mobile: HashSet<MobileKey>,
    exclude_repos: HashMap<RepoKey, Box<str>>,
    exclude_repo_orgs: HashMap<RepoOrgKey, Box<str>>,
    // Global include indexes.
    include_exact_hosts: HashMap<Box<str>, Vec<RuleMeta>>,
    include_wildcards: WildcardTrie<RuleMeta>,
    include_url_by_host: HashMap<Box<str>, Vec<UrlPrefixMeta>>,
    include_v4: BitRadixTrie<RuleMeta>,
    include_v6: BitRadixTrie<RuleMeta>,
    include_asns: HashMap<u32, Vec<RuleMeta>>,
    include_mobile: HashMap<MobileKey, Vec<RuleMeta>>,
    include_repos: HashMap<RepoKey, Vec<RuleMeta>>,
    has_any_unparseable_network_excl: bool,
    post_dns_ip_decisions: [ScopeDecision; 4],
    bounty_only: bool,
    allow_loopback_sim: bool,
}

impl CompiledScopeAst {
    /// Compiles a fail-closed scope AST for a single [`ProgramRecord`].
    #[must_use]
    pub fn from_program(program: &ProgramRecord) -> Self {
        Self::from_programs(std::slice::from_ref(program))
    }

    /// Compiles a fail-closed scope AST for a single [`ProgramRecord`] overlaid with a
    /// pre-compiled, `Arc`-shared [`SharedExclusions`] index in `O(program_rules)` time and
    /// memory (avoiding cloning thousands of global exclusions per program, `#383 #1`).
    #[must_use]
    pub fn from_program_with_shared_exclusions(
        program: &ProgramRecord,
        shared_exclusions: Arc<SharedExclusions>,
    ) -> Self {
        Self::from_program(program).with_shared_exclusions(shared_exclusions)
    }

    /// Attaches a pre-compiled [`SharedExclusions`] global overlay to this AST.
    #[must_use]
    pub fn with_shared_exclusions(mut self, shared_exclusions: Arc<SharedExclusions>) -> Self {
        self.shared_exclusions = if shared_exclusions.is_empty() {
            None
        } else {
            Some(shared_exclusions)
        };
        self
    }

    /// Compiles a fail-closed scope AST across multiple [`ProgramRecord`]s with `O(1)` /
    /// `O(labels)` / `O(32|128)` compiled lookup indexes.
    ///
    /// Out-of-scope exclusions across ALL compiled programs are evaluated before any include
    /// rule so an excluded asset in one program is never accidentally targeted via another.
    #[must_use]
    pub fn from_programs(programs: &[ProgramRecord]) -> Self {
        let deny_not_in_scope = ScopeDecision::Deny {
            reason: ScopeDenyReason::NotInScope,
        };
        let mut ast = Self {
            programs: Vec::with_capacity(programs.len()),
            exclusions: ExclusionIndex::default(),
            shared_exclusions: None,
            exclude_asns: HashSet::new(),
            exclude_mobile: HashSet::new(),
            exclude_repos: HashMap::new(),
            exclude_repo_orgs: HashMap::new(),
            include_exact_hosts: HashMap::new(),
            include_wildcards: WildcardTrie::default(),
            include_url_by_host: HashMap::new(),
            include_v4: BitRadixTrie::default(),
            include_v6: BitRadixTrie::default(),
            include_asns: HashMap::new(),
            include_mobile: HashMap::new(),
            include_repos: HashMap::new(),
            has_any_unparseable_network_excl: false,
            post_dns_ip_decisions: [
                deny_not_in_scope.clone(),
                deny_not_in_scope.clone(),
                deny_not_in_scope.clone(),
                deny_not_in_scope,
            ],
            bounty_only: false,
            allow_loopback_sim: false,
        };

        for (prog_idx, record) in programs.iter().enumerate() {
            let mut has_domain_or_url_includes = false;
            let mut has_asn_includes = false;
            let mut unparseable_network_exclusion_rule_id: Option<Box<str>> = None;

            for rule in &record.excludes {
                let rid: Box<str> = rule.rule_id.as_str().into();
                match &rule.kind {
                    AssetKind::ApexDomain { .. }
                    | AssetKind::WildcardDomain { .. }
                    | AssetKind::UrlPrefix { .. }
                    | AssetKind::IpAddr { .. } => {
                        ast.exclusions.insert_concrete_network_rule(rule, prog_idx);
                    }
                    AssetKind::Cidr { .. } => {
                        if !ast.exclusions.insert_concrete_network_rule(rule, prog_idx) {
                            unparseable_network_exclusion_rule_id.get_or_insert(rid);
                        }
                    }
                    AssetKind::Asn { asn } => {
                        ast.exclude_asns.insert(*asn);
                    }
                    AssetKind::MobileAppId { store, app_id } => {
                        ast.exclude_mobile
                            .insert((store.to_ascii_lowercase().into(), app_id.as_str().into()));
                    }
                    AssetKind::SourceRepo { host, org, repo } => {
                        let host_low: Box<str> = host.to_ascii_lowercase().into();
                        if repo == "*" {
                            ast.exclude_repo_orgs
                                .entry((host_low.clone(), org.to_ascii_lowercase().into()))
                                .or_insert_with(|| rid.clone());
                        }
                        ast.exclude_repos
                            .entry((host_low, org.as_str().into(), repo.as_str().into()))
                            .or_insert(rid);
                    }
                    AssetKind::UnsupportedManual { .. } => {
                        match parse_fallback_exclusion(&rule.raw_identifier) {
                            ParsedFallbackExclusion::WildcardDomain(_)
                            | ParsedFallbackExclusion::WildcardUrl { .. }
                            | ParsedFallbackExclusion::HostGlob(_) => {
                                ast.exclusions.insert_concrete_network_rule(rule, prog_idx);
                            }
                            ParsedFallbackExclusion::SourceRepo { host, org, repo } => {
                                ast.exclude_repos
                                    .entry((
                                        host.to_ascii_lowercase().into(),
                                        org.into(),
                                        repo.into(),
                                    ))
                                    .or_insert(rid);
                            }
                            ParsedFallbackExclusion::SourceRepoOrg { host, org } => {
                                ast.exclude_repo_orgs
                                    .entry((
                                        host.to_ascii_lowercase().into(),
                                        org.to_ascii_lowercase().into(),
                                    ))
                                    .or_insert(rid);
                            }
                            ParsedFallbackExclusion::UnparseableNetwork => {
                                unparseable_network_exclusion_rule_id.get_or_insert(rid);
                            }
                            ParsedFallbackExclusion::NonNetworkProse => {}
                        }
                    }
                }
            }

            for rule in &record.includes {
                let meta = RuleMeta {
                    program_idx: prog_idx,
                    rule_id: rule.rule_id.as_str().into(),
                    eligible_for_bounty: rule.eligible_for_bounty,
                    eligible_for_submission: rule.eligible_for_submission,
                };
                match &rule.kind {
                    AssetKind::ApexDomain { domain } => {
                        if rule.eligible_for_submission {
                            has_domain_or_url_includes = true;
                        }
                        let d: Box<str> = domain.to_ascii_lowercase().into();
                        ast.include_exact_hosts.entry(d).or_default().push(meta);
                    }
                    AssetKind::WildcardDomain {
                        base_domain,
                        include_apex,
                    } => {
                        if rule.eligible_for_submission {
                            has_domain_or_url_includes = true;
                        }
                        let base = base_domain.to_ascii_lowercase();
                        if *include_apex {
                            ast.include_exact_hosts
                                .entry(base.as_str().into())
                                .or_default()
                                .push(meta.clone());
                        }
                        ast.include_wildcards.insert(&base, meta);
                    }
                    AssetKind::UrlPrefix {
                        scheme,
                        host,
                        port,
                        path_prefix,
                    } => {
                        if rule.eligible_for_submission {
                            has_domain_or_url_includes = true;
                        }
                        let h: Box<str> = host.to_ascii_lowercase().into();
                        let norm_p: Box<str> = normalize_url_path(path_prefix).into();
                        ast.include_url_by_host
                            .entry(h)
                            .or_default()
                            .push(UrlPrefixMeta {
                                meta,
                                scheme: scheme.as_ref().map(|s| s.to_ascii_lowercase().into()),
                                port: *port,
                                path_prefix: norm_p,
                            });
                    }
                    AssetKind::IpAddr { ip } => match *ip {
                        IpAddr::V4(v4) => {
                            ast.include_v4.insert_bits(ipv4_to_u128(v4), 32, 32, meta)
                        }
                        IpAddr::V6(v6) => {
                            ast.include_v6.insert_bits(ipv6_to_u128(v6), 128, 128, meta)
                        }
                    },
                    AssetKind::Cidr { network } => {
                        if let Ok(net) = network.parse::<IpNet>() {
                            match net.trunc() {
                                IpNet::V4(v4) => ast.include_v4.insert_bits(
                                    ipv4_to_u128(v4.network()),
                                    32,
                                    v4.prefix_len(),
                                    meta,
                                ),
                                IpNet::V6(v6) => ast.include_v6.insert_bits(
                                    ipv6_to_u128(v6.network()),
                                    128,
                                    v6.prefix_len(),
                                    meta,
                                ),
                            }
                        }
                    }
                    AssetKind::Asn { asn } => {
                        if rule.eligible_for_submission {
                            has_asn_includes = true;
                        }
                        ast.include_asns.entry(*asn).or_default().push(meta);
                    }
                    AssetKind::MobileAppId { store, app_id } => {
                        ast.include_mobile
                            .entry((store.to_ascii_lowercase().into(), app_id.as_str().into()))
                            .or_default()
                            .push(meta);
                    }
                    AssetKind::SourceRepo { host, org, repo } => {
                        ast.include_repos
                            .entry((
                                host.to_ascii_lowercase().into(),
                                org.as_str().into(),
                                repo.as_str().into(),
                            ))
                            .or_default()
                            .push(meta);
                    }
                    AssetKind::UnsupportedManual { .. } => {}
                }
            }

            if unparseable_network_exclusion_rule_id.is_some() {
                ast.has_any_unparseable_network_excl = true;
            }
            ast.programs.push(CompiledProgramMeta {
                program_id: record.program_id.as_str().into(),
                active: record.active,
                automation_mode: record.policy.automation_mode,
                has_domain_or_url_includes,
                has_asn_includes,
                has_any_includes: !record.includes.is_empty(),
                unparseable_network_exclusion_rule_id,
            });
        }

        ast.post_dns_ip_decisions = [
            compute_post_dns_ip_decision(&ast.programs, ScopeAction::Passive),
            compute_post_dns_ip_decision(&ast.programs, ScopeAction::ActiveSafe),
            compute_post_dns_ip_decision(&ast.programs, ScopeAction::AuthorizedAuthDiff),
            compute_post_dns_ip_decision(&ast.programs, ScopeAction::WhiteboxRepo),
        ];

        ast
    }

    /// Restricts evaluation to only `eligible_for_bounty == true` include rules when enabled.
    #[must_use]
    pub const fn with_bounty_only(mut self, bounty_only: bool) -> Self {
        self.bounty_only = bounty_only;
        self
    }

    /// Enables loopback simulation (`127.0.0.0/8`, `::1`, `localhost`) for explicit offline
    /// digital-twin tests ONLY. Always `false` in production.
    #[must_use]
    pub const fn with_allow_loopback_sim(mut self, allow_loopback_sim: bool) -> Self {
        self.allow_loopback_sim = allow_loopback_sim;
        self
    }

    /// Returns the number of compiled programs inside this AST.
    #[must_use]
    pub fn program_count(&self) -> usize {
        self.programs.len()
    }

    /// Returns `true` if `asn` is authorized by an active include rule and not excluded.
    #[must_use]
    pub fn contains_asn(&self, asn: u32) -> bool {
        if self.exclude_asns.contains(&asn) {
            return false;
        }
        self.include_asns.get(&asn).is_some_and(|rules| {
            rules
                .iter()
                .any(|m| self.programs[m.program_idx].active && self.meta_eligible(m))
        })
    }

    /// Returns `true` if `(store, app_id)` is authorized by an active include rule and not excluded.
    #[must_use]
    pub fn contains_mobile_app(&self, store: &str, app_id: &str) -> bool {
        let key: (Box<str>, Box<str>) = (store.trim().to_ascii_lowercase().into(), app_id.into());
        if self.exclude_mobile.contains(&key) {
            return false;
        }
        self.include_mobile.get(&key).is_some_and(|rules| {
            rules
                .iter()
                .any(|m| self.programs[m.program_idx].active && self.meta_eligible(m))
        })
    }

    /// Checks whether `ip` matches any program exclusion `IpAddr` or `Cidr` rule.
    #[must_use]
    pub fn find_excluding_cidr_or_ip(&self, ip: IpAddr) -> Option<String> {
        self.exclusions.find_excluding_cidr_or_ip(ip).or_else(|| {
            self.shared_exclusions
                .as_ref()
                .and_then(|s| s.0.find_excluding_cidr_or_ip(ip))
        })
    }

    /// Checks whether `net` overlaps ANY program exclusion `IpAddr` (interior excluded host IP)
    /// or `Cidr` (interior excluded subnet OR enclosing excluded supernet).
    #[must_use]
    pub fn find_overlapping_cidr_exclusion(&self, net: IpNet) -> Option<String> {
        self.exclusions
            .find_overlapping_cidr_exclusion(net)
            .or_else(|| {
                self.shared_exclusions
                    .as_ref()
                    .and_then(|s| s.0.find_overlapping_cidr_exclusion(net))
            })
    }

    /// Returns `Some(rule_id)` if `raw_host` has any path-specific URL exclusion (`path_prefix != "/"`)
    /// matching `port` (or any port when `port` is `None`), including wildcard-URL exclusions.
    ///
    /// Used by `lodestone-runner`'s `CONNECT` proxy and sibling policy exporters (`caplock`,
    /// `L.A.Z.A.R.U.S.`) so opaque TLS tunnels and host-only allowlists fail closed when a host
    /// carries unenforceable path-level exclusions.
    #[must_use]
    pub fn host_has_path_specific_exclusion(
        &self,
        raw_host: &str,
        port: Option<u16>,
    ) -> Option<String> {
        let canonical = self.canonicalize_host_or_ip_cow(raw_host)?;
        self.exclusions
            .host_has_path_specific_exclusion(canonical.as_ref(), port)
            .or_else(|| {
                self.shared_exclusions.as_ref().and_then(|s| {
                    s.0.host_has_path_specific_exclusion(canonical.as_ref(), port)
                })
            })
    }

    /// Returns `true` if ANY compiled program contains an unparseable network/CIDR/IP exclusion
    /// rule, requiring fail-closed exporters to withhold all positive scope entries.
    #[must_use]
    pub const fn has_unparseable_network_exclusion(&self) -> bool {
        self.has_any_unparseable_network_excl
    }

    /// Returns `true` if `base_domain` or ANY subdomain `*.base_domain` overlaps an exclusion
    /// that coarse allowlists lacking negation syntax (e.g. `caplock.toml`) cannot enforce.
    ///
    /// Evaluates in `O(labels)` via reversed-label suffix tries across `exclude_exact_hosts`,
    /// `exclude_wildcards`, `exclude_url_by_host`, `exclude_wildcard_urls_trie`, and
    /// `exclude_host_globs_trie`.
    #[must_use]
    pub fn wildcard_has_overlapping_exclusion(&self, base_domain: &str) -> bool {
        if self.has_unparseable_network_exclusion() {
            return true;
        }
        let Ok(base) = canonicalize_domain_cow(base_domain) else {
            return true;
        };
        let dot_base = format!(".{base}");
        self.exclusions
            .wildcard_has_overlapping_exclusion(base.as_ref(), &dot_base)
            || self.shared_exclusions.as_ref().is_some_and(|s| {
                s.0.wildcard_has_overlapping_exclusion(base.as_ref(), &dot_base)
            })
    }

    /// Iterates deterministically over canonical base domains extracted from fallback
    /// `UnsupportedManual` wildcard exclusions (e.g. PSL/multi-tenant `*.github.io`), enabling
    /// downstream policy exporters (`L.A.Z.A.R.U.S.` `allow.txt`) to emit explicit `!*.{base}`
    /// and `!{base}` negations.
    pub fn fallback_wildcard_exclusions(&self) -> impl Iterator<Item = &str> {
        let own = self
            .exclusions
            .fallback_wildcard_bases
            .iter()
            .map(Box::as_ref);
        let shared = self
            .shared_exclusions
            .iter()
            .flat_map(|s| s.0.fallback_wildcard_bases.iter().map(Box::as_ref));
        own.chain(shared)
    }

    /// Returns `true` if `base_domain` or ANY subdomain `*.base_domain` overlaps a fallback or
    /// wildcard-URL exclusion that `L.A.Z.A.R.U.S.` `allow.txt` cannot reliably express via raw
    /// `AssetKind` exclusions (`unparseable_network_exclusion_rule_id`, `exclude_fallback_wildcards`,
    /// `exclude_host_globs`, `exclude_wildcard_urls`).
    #[must_use]
    pub fn wildcard_has_unrepresentable_lazarus_exclusion(&self, base_domain: &str) -> bool {
        if self.has_unparseable_network_exclusion() {
            return true;
        }
        let Ok(base) = canonicalize_domain_cow(base_domain) else {
            return true;
        };
        let dot_base = format!(".{base}");
        self.exclusions
            .wildcard_has_unrepresentable_lazarus_exclusion(base.as_ref(), &dot_base)
            || self.shared_exclusions.as_ref().is_some_and(|s| {
                s.0.wildcard_has_unrepresentable_lazarus_exclusion(base.as_ref(), &dot_base)
            })
    }

    /// Returns `true` if `raw_host` has path-restricted `UrlPrefix` include rules (`path_prefix != "/"`)
    /// on `port` (or any port if `None`) and NO host-wide (`ApexDomain`/`WildcardDomain`/root
    /// `UrlPrefix`) include covering that host/port.
    #[must_use]
    pub fn is_host_only_path_restricted(&self, raw_host: &str, port: Option<u16>) -> bool {
        let Some(canonical) = self.canonicalize_host_or_ip_cow(raw_host) else {
            return false;
        };
        if self.has_host_wide_include(canonical.as_ref(), port) {
            return false;
        }
        self.include_url_by_host
            .get(canonical.as_ref())
            .is_some_and(|urls| {
                urls.iter().any(|u| {
                    self.meta_eligible(&u.meta)
                        && u.path_prefix.as_ref() != "/"
                        && include_url_port_matches(u, port)
                })
            })
    }

    /// Evaluates a `CONNECT host:port` tunnel target against full port/path-exclusion and
    /// path-restriction invariants (`#96 #2`, `#273 #2`).
    ///
    /// Denies `CONNECT` when:
    /// - `port == 0` or host is malformed / hard-blocked / excluded;
    /// - the host/IP carries ANY root or path-specific URL exclusion (including wildcard-URL
    ///   exclusions across active and inactive programs) matching `port`;
    /// - the host is authorized SOLELY via a path-restricted `UrlPrefix` (`path_prefix != "/"`)
    ///   or a `UrlPrefix` pinned to a different port.
    #[must_use]
    pub fn evaluate_connect_target(
        &self,
        raw_host: &str,
        port: u16,
        action: ScopeAction,
    ) -> ScopeDecision {
        if port == 0 {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::MalformedCandidate {
                    detail: "CONNECT port 0 is forbidden".into(),
                },
            };
        }
        if let Err(reason) = reject_control_and_whitespace(raw_host) {
            return ScopeDecision::Deny { reason };
        }
        if raw_host.contains('%') {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::MalformedCandidate {
                    detail: "IPv6 zone identifier `%` is forbidden".into(),
                },
            };
        }

        let unbracketed = raw_host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(raw_host);
        if let Ok(ip) = unbracketed.parse::<IpAddr>() {
            let ip_str = ip.to_string();
            if let Some(cat) = is_hard_blocked_ip(ip, self.allow_loopback_sim) {
                return ScopeDecision::Deny {
                    reason: ScopeDenyReason::HardBlockedInfra {
                        category: cat.into(),
                        value: ip_str,
                    },
                };
            }
            if let Some(rule_id) = self.find_excluding_cidr_or_ip(ip) {
                return ScopeDecision::Deny {
                    reason: ScopeDenyReason::ExplicitlyExcluded { rule_id },
                };
            }
            if let Some(rule_id) = self
                .exclusions
                .find_connect_ip_url_exclusion(&ip_str, port)
                .or_else(|| {
                    self.shared_exclusions
                        .as_ref()
                        .and_then(|s| s.0.find_connect_ip_url_exclusion(&ip_str, port))
                })
            {
                return ScopeDecision::Deny {
                    reason: ScopeDenyReason::ExplicitlyExcluded { rule_id },
                };
            }
            // Check direct IP/CIDR include or root UrlPrefix include on matching port.
            let direct = self.evaluate_direct_ip(ip, action);
            if direct.is_allowed() {
                return direct;
            }
            return self.evaluate_connect_url_prefix_includes(&ip_str, port, action, direct);
        }

        let canonical = match canonicalize_domain_cow(raw_host) {
            Ok(c) => c,
            Err(reason) => return ScopeDecision::Deny { reason },
        };
        if is_hard_blocked_hostname(canonical.as_ref(), self.allow_loopback_sim) {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::HardBlockedInfra {
                    category: "blocked_hostname".into(),
                    value: canonical.into_owned(),
                },
            };
        }
        if let Some(rule_id) = self.find_host_exclusion(canonical.as_ref()) {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::ExplicitlyExcluded { rule_id },
            };
        }
        // Fail closed on any path-specific exclusion for this host/port (CONNECT cannot see paths).
        if let Some(rule_id) = self.host_has_path_specific_exclusion(canonical.as_ref(), Some(port))
        {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::ExplicitlyExcluded { rule_id },
            };
        }

        // Check host-wide includes (`ApexDomain`, `WildcardDomain`) first.
        let mut policy_denial: Option<String> = None;
        if let Some(rules) = self.include_exact_hosts.get(canonical.as_ref()) {
            if let Some(dec) = self.try_allow_rules(rules, action, &mut policy_denial) {
                return dec;
            }
        }
        let mut wild_decision: Option<ScopeDecision> = None;
        self.include_wildcards
            .visit_strict_suffixes(canonical.as_ref(), |meta| {
                if let Some(dec) = self.try_allow_rule(meta, action, &mut policy_denial) {
                    wild_decision = Some(dec);
                    return false;
                }
                true
            });
        if let Some(dec) = wild_decision {
            return dec;
        }

        // Check `UrlPrefix` includes strictly requiring root `/` AND matching port!
        let fallback = if let Some(detail) = policy_denial {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::PolicyDisallowed { detail },
            }
        } else {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::NotInScope,
            }
        };
        self.evaluate_connect_url_prefix_includes(canonical.as_ref(), port, action, fallback)
    }

    fn evaluate_connect_url_prefix_includes(
        &self,
        canonical_host: &str,
        port: u16,
        action: ScopeAction,
        fallback: ScopeDecision,
    ) -> ScopeDecision {
        let mut policy_denial: Option<String> = None;
        let mut saw_path_restricted = false;
        if let Some(urls) = self.include_url_by_host.get(canonical_host) {
            for u in urls {
                if !self.meta_eligible(&u.meta) {
                    continue;
                }
                if !include_url_port_matches(u, Some(port)) {
                    continue;
                }
                if u.path_prefix.as_ref() != "/" {
                    saw_path_restricted = true;
                    continue;
                }
                if let Some(dec) = self.try_allow_rule(&u.meta, action, &mut policy_denial) {
                    return dec;
                }
            }
        }
        if let Some(detail) = policy_denial {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::PolicyDisallowed { detail },
            };
        }
        if saw_path_restricted {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::PolicyDisallowed {
                    detail: format!(
                        "CONNECT tunnel to `{canonical_host}:{port}` denied: host is only authorized via path-restricted UrlPrefix"
                    ),
                },
            };
        }
        fallback
    }

    /// Returns `true` if `canonical_host` (domain or IP string) has any path-specific exclusion
    /// falling under `url_path_prefix` (for sibling exporters deciding whether a `UrlPrefix`
    /// include can safely be exported to a coarse prefix allowlist like `caplock`).
    #[must_use]
    pub fn prefix_has_overlapping_path_exclusion(
        &self,
        raw_host: &str,
        port: Option<u16>,
        include_path_prefix: &str,
    ) -> Option<String> {
        let canonical = self.canonicalize_host_or_ip_cow(raw_host)?;
        let norm_inc = normalize_url_path_cow(include_path_prefix);
        self.exclusions
            .prefix_has_overlapping_path_exclusion(canonical.as_ref(), port, norm_inc.as_ref())
            .or_else(|| {
                self.shared_exclusions.as_ref().and_then(|s| {
                    s.0.prefix_has_overlapping_path_exclusion(
                        canonical.as_ref(),
                        port,
                        norm_inc.as_ref(),
                    )
                })
            })
    }

    fn canonicalize_host_or_ip_cow<'a>(&self, raw_host: &'a str) -> Option<Cow<'a, str>> {
        let trimmed = raw_host.trim();
        let unbracketed = trimmed
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(trimmed);
        if let Ok(ip) = unbracketed.parse::<IpAddr>() {
            return Some(Cow::Owned(ip.to_string()));
        }
        canonicalize_domain_cow(unbracketed).ok()
    }

    fn has_host_wide_include(&self, canonical_host: &str, port: Option<u16>) -> bool {
        if self
            .include_exact_hosts
            .get(canonical_host)
            .is_some_and(|rs| rs.iter().any(|m| self.meta_eligible(m)))
        {
            return true;
        }
        let mut found_wild = false;
        self.include_wildcards
            .visit_strict_suffixes(canonical_host, |m| {
                if self.meta_eligible(m) {
                    found_wild = true;
                    return false;
                }
                true
            });
        if found_wild {
            return true;
        }
        self.include_url_by_host
            .get(canonical_host)
            .is_some_and(|urls| {
                urls.iter().any(|u| {
                    self.meta_eligible(&u.meta)
                        && u.path_prefix.as_ref() == "/"
                        && include_url_port_matches(u, port)
                })
            })
    }

    fn meta_eligible(&self, meta: &RuleMeta) -> bool {
        if !meta.eligible_for_submission {
            return false;
        }
        if self.bounty_only && !meta.eligible_for_bounty {
            return false;
        }
        true
    }

    fn try_allow_rule(
        &self,
        meta: &RuleMeta,
        action: ScopeAction,
        policy_denial: &mut Option<String>,
    ) -> Option<ScopeDecision> {
        if !self.meta_eligible(meta) {
            return None;
        }
        let prog = &self.programs[meta.program_idx];
        if let Some(bad_exc) = &prog.unparseable_network_exclusion_rule_id {
            return Some(ScopeDecision::Deny {
                reason: ScopeDenyReason::ExplicitlyExcluded {
                    rule_id: bad_exc.to_string(),
                },
            });
        }
        match prog.action_permitted(action) {
            Ok(()) => Some(ScopeDecision::Allow {
                program_id: prog.program_id.to_string(),
                rule_id: meta.rule_id.to_string(),
                eligible_for_bounty: meta.eligible_for_bounty,
            }),
            Err(detail) => {
                policy_denial.get_or_insert(detail);
                None
            }
        }
    }

    fn try_allow_rules(
        &self,
        rules: &[RuleMeta],
        action: ScopeAction,
        policy_denial: &mut Option<String>,
    ) -> Option<ScopeDecision> {
        for meta in rules {
            if let Some(dec) = self.try_allow_rule(meta, action, policy_denial) {
                return Some(dec);
            }
        }
        None
    }

    /// Evaluates host-level exclusions across exact hosts, wildcard trie, root-wide `UrlPrefix`
    /// exclusions, wildcard-URL trie, and suffix-indexed host-glob exclusions (`O(labels)`).
    fn find_host_exclusion(&self, canonical_host: &str) -> Option<String> {
        self.exclusions
            .find_host_exclusion(canonical_host)
            .or_else(|| {
                self.shared_exclusions
                    .as_ref()
                    .and_then(|s| s.0.find_host_exclusion(canonical_host))
            })
    }

    fn evaluate_host(&self, raw_host: &str, action: ScopeAction) -> ScopeDecision {
        if let Err(reason) = reject_control_and_whitespace(raw_host) {
            return ScopeDecision::Deny { reason };
        }
        let trimmed = raw_host;
        if trimmed.contains('%') {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::MalformedCandidate {
                    detail: "IPv6 zone identifier `%` is forbidden".into(),
                },
            };
        }

        // Literal IP candidate passed as Host (including bracketed IPv6).
        let unbracketed = trimmed
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(trimmed);
        if let Ok(ip) = unbracketed.parse::<IpAddr>() {
            return self.evaluate_direct_ip(ip, action);
        }

        let canonical = match canonicalize_domain_cow(trimmed) {
            Ok(c) => c,
            Err(reason) => return ScopeDecision::Deny { reason },
        };

        // Step 2: Unconditional hard-blocked metadata/loopback hostnames.
        if is_hard_blocked_hostname(canonical.as_ref(), self.allow_loopback_sim) {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::HardBlockedInfra {
                    category: "blocked_hostname".into(),
                    value: canonical.into_owned(),
                },
            };
        }

        // Step 3: Program exclusions ALWAYS win before includes.
        if let Some(rule_id) = self.find_host_exclusion(canonical.as_ref()) {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::ExplicitlyExcluded { rule_id },
            };
        }

        // Step 4: Positive includes + program activity/automation policy.
        let mut policy_denial: Option<String> = None;
        if let Some(rules) = self.include_exact_hosts.get(canonical.as_ref()) {
            if let Some(dec) = self.try_allow_rules(rules, action, &mut policy_denial) {
                return dec;
            }
        }
        let mut wild_decision: Option<ScopeDecision> = None;
        self.include_wildcards
            .visit_strict_suffixes(canonical.as_ref(), |meta| {
                if let Some(dec) = self.try_allow_rule(meta, action, &mut policy_denial) {
                    wild_decision = Some(dec);
                    return false;
                }
                true
            });
        if let Some(dec) = wild_decision {
            return dec;
        }
        let mut saw_path_restricted_active = false;
        if let Some(urls) = self.include_url_by_host.get(canonical.as_ref()) {
            for u in urls {
                if u.path_prefix.as_ref() != "/" && action.is_active() {
                    if self.meta_eligible(&u.meta) {
                        saw_path_restricted_active = true;
                    }
                    continue;
                }
                if let Some(dec) = self.try_allow_rule(&u.meta, action, &mut policy_denial) {
                    return dec;
                }
            }
        }
        if saw_path_restricted_active && policy_denial.is_none() {
            policy_denial = Some(format!(
                "host `{canonical}` is only authorized via path-restricted UrlPrefix; active host-level action denied (evaluate full URL instead)"
            ));
        }

        if let Some(detail) = policy_denial {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::PolicyDisallowed { detail },
            }
        } else {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::NotInScope,
            }
        }
    }

    fn evaluate_url(&self, raw_url: &str, action: ScopeAction) -> ScopeDecision {
        if let Err(reason) = reject_control_and_whitespace(raw_url) {
            return ScopeDecision::Deny { reason };
        }
        let trimmed = raw_url;
        let pre_query = trimmed.split(['?', '#']).next().unwrap_or(trimmed);
        if pre_query.contains('\\') {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::MalformedCandidate {
                    detail: "URL contains backslash `\\`".into(),
                },
            };
        }
        let Some((raw_scheme, after_scheme)) = pre_query.split_once("://") else {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::MalformedCandidate {
                    detail: format!(
                        "URL `{trimmed}` must contain strict `scheme://authority` separator"
                    ),
                },
            };
        };
        if !raw_scheme.eq_ignore_ascii_case("http") && !raw_scheme.eq_ignore_ascii_case("https") {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::MalformedCandidate {
                    detail: format!("unsupported URL scheme `{raw_scheme}`"),
                },
            };
        }
        let (authority, raw_path) = match after_scheme.find('/') {
            Some(idx) => (&after_scheme[..idx], &after_scheme[idx..]),
            None => (after_scheme, ""),
        };
        if authority.is_empty() {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::MalformedCandidate {
                    detail: format!(
                        "URL `{trimmed}` has empty authority (missing host or triple-slash)"
                    ),
                },
            };
        }
        if authority.contains('@') {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::MalformedCandidate {
                    detail: "URL userinfo (`@`) is forbidden".into(),
                },
            };
        }
        if authority.contains('%') {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::MalformedCandidate {
                    detail: "URL authority contains percent-encoding or IPv6 zone-ID".into(),
                },
            };
        }
        if contains_forbidden_path_encoding(raw_path) {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::MalformedCandidate {
                    detail: format!(
                        "URL path `{raw_path}` contains forbidden encoded slash/backslash/NUL"
                    ),
                },
            };
        }

        let parsed = match Url::parse(trimmed) {
            Ok(u) => u,
            Err(e) => {
                return ScopeDecision::Deny {
                    reason: ScopeDenyReason::MalformedCandidate {
                        detail: format!("invalid URL `{trimmed}`: {e}"),
                    },
                };
            }
        };
        let scheme = parsed.scheme();
        if scheme != "http" && scheme != "https" {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::MalformedCandidate {
                    detail: format!("unsupported URL scheme `{scheme}`"),
                },
            };
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::MalformedCandidate {
                    detail: "URL userinfo (`user:pass@`) is forbidden".into(),
                },
            };
        }
        if parsed.port() == Some(0) {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::MalformedCandidate {
                    detail: "URL port 0 is forbidden".into(),
                },
            };
        }
        if parsed.path() != raw_path && contains_forbidden_path_encoding(parsed.path()) {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::MalformedCandidate {
                    detail: "URL path contains forbidden encoded slash/backslash/NUL".into(),
                },
            };
        }

        let (canonical_host, host_ip): (Cow<'_, str>, Option<IpAddr>) = match parsed.host() {
            Some(Host::Domain(d)) => {
                if d.contains('%') {
                    return ScopeDecision::Deny {
                        reason: ScopeDenyReason::MalformedCandidate {
                            detail: "IPv6 zone identifier `%` is forbidden".into(),
                        },
                    };
                }
                match canonicalize_domain_cow(d) {
                    Ok(c) => {
                        if is_hard_blocked_hostname(c.as_ref(), self.allow_loopback_sim) {
                            return ScopeDecision::Deny {
                                reason: ScopeDenyReason::HardBlockedInfra {
                                    category: "blocked_hostname".into(),
                                    value: c.into_owned(),
                                },
                            };
                        }
                        (c, None)
                    }
                    Err(reason) => return ScopeDecision::Deny { reason },
                }
            }
            Some(Host::Ipv4(v4)) => {
                let ip = IpAddr::V4(v4);
                if let Some(cat) = is_hard_blocked_ip(ip, self.allow_loopback_sim) {
                    return ScopeDecision::Deny {
                        reason: ScopeDenyReason::HardBlockedInfra {
                            category: cat.into(),
                            value: ip.to_string(),
                        },
                    };
                }
                (Cow::Owned(ip.to_string()), Some(ip))
            }
            Some(Host::Ipv6(v6)) => {
                let ip = IpAddr::V6(v6);
                if let Some(cat) = is_hard_blocked_ip(ip, self.allow_loopback_sim) {
                    return ScopeDecision::Deny {
                        reason: ScopeDenyReason::HardBlockedInfra {
                            category: cat.into(),
                            value: ip.to_string(),
                        },
                    };
                }
                (Cow::Owned(ip.to_string()), Some(ip))
            }
            None => {
                return ScopeDecision::Deny {
                    reason: ScopeDenyReason::MalformedCandidate {
                        detail: "URL has no host".into(),
                    },
                };
            }
        };

        let effective_port = parsed.port_or_known_default();
        let norm_path = normalize_url_path_cow(parsed.path());

        // Step 3: Exclusions ALWAYS win (case-insensitive & scheme-agnostic across all ports
        // when port-unspecified so protocol downgrade or `/ADMIN` casing never bypasses exclusions).
        if let Some(rule_id) = self
            .exclusions
            .find_url_host_or_path_exclusion(
                canonical_host.as_ref(),
                host_ip,
                effective_port,
                norm_path.as_ref(),
            )
            .or_else(|| {
                self.shared_exclusions.as_ref().and_then(|s| {
                    s.0.find_url_host_or_path_exclusion(
                        canonical_host.as_ref(),
                        host_ip,
                        effective_port,
                        norm_path.as_ref(),
                    )
                })
            })
        {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::ExplicitlyExcluded { rule_id },
            };
        }

        // Step 4: Positive includes + policy checks (includes remain strict on scheme/port/case).
        let mut policy_denial: Option<String> = None;
        if let Some(ip) = host_ip {
            let mut ip_decision: Option<ScopeDecision> = None;
            match ip {
                IpAddr::V4(v4) => {
                    self.include_v4
                        .visit_matching_bits(ipv4_to_u128(v4), 32, |meta| {
                            if let Some(dec) = self.try_allow_rule(meta, action, &mut policy_denial)
                            {
                                ip_decision = Some(dec);
                                return false;
                            }
                            true
                        });
                }
                IpAddr::V6(v6) => {
                    self.include_v6
                        .visit_matching_bits(ipv6_to_u128(v6), 128, |meta| {
                            if let Some(dec) = self.try_allow_rule(meta, action, &mut policy_denial)
                            {
                                ip_decision = Some(dec);
                                return false;
                            }
                            true
                        });
                }
            }
            if let Some(dec) = ip_decision {
                return dec;
            }
        } else {
            if let Some(rules) = self.include_exact_hosts.get(canonical_host.as_ref()) {
                if let Some(dec) = self.try_allow_rules(rules, action, &mut policy_denial) {
                    return dec;
                }
            }
            let mut wild_decision: Option<ScopeDecision> = None;
            self.include_wildcards
                .visit_strict_suffixes(canonical_host.as_ref(), |meta| {
                    if let Some(dec) = self.try_allow_rule(meta, action, &mut policy_denial) {
                        wild_decision = Some(dec);
                        return false;
                    }
                    true
                });
            if let Some(dec) = wild_decision {
                return dec;
            }
        }

        if let Some(urls) = self.include_url_by_host.get(canonical_host.as_ref()) {
            for u in urls {
                if include_url_matches(u, scheme, effective_port, norm_path.as_ref()) {
                    if let Some(dec) = self.try_allow_rule(&u.meta, action, &mut policy_denial) {
                        return dec;
                    }
                }
            }
        }

        if let Some(detail) = policy_denial {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::PolicyDisallowed { detail },
            }
        } else {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::NotInScope,
            }
        }
    }

    /// Strict direct-target IP evaluation (`ScopeCandidate::Ip`): requires explicit `IpAddr`/`Cidr`
    /// include authorization after hard-block + exclusion checks.
    fn evaluate_direct_ip(&self, ip: IpAddr, action: ScopeAction) -> ScopeDecision {
        if let Some(cat) = is_hard_blocked_ip(ip, self.allow_loopback_sim) {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::HardBlockedInfra {
                    category: cat.into(),
                    value: ip.to_string(),
                },
            };
        }
        if let Some(rule_id) = self.find_excluding_cidr_or_ip(ip) {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::ExplicitlyExcluded { rule_id },
            };
        }

        let mut policy_denial: Option<String> = None;
        let mut allowed: Option<ScopeDecision> = None;
        match ip {
            IpAddr::V4(v4) => {
                self.include_v4
                    .visit_matching_bits(ipv4_to_u128(v4), 32, |meta| {
                        if let Some(dec) = self.try_allow_rule(meta, action, &mut policy_denial) {
                            allowed = Some(dec);
                            return false;
                        }
                        true
                    });
            }
            IpAddr::V6(v6) => {
                self.include_v6
                    .visit_matching_bits(ipv6_to_u128(v6), 128, |meta| {
                        if let Some(dec) = self.try_allow_rule(meta, action, &mut policy_denial) {
                            allowed = Some(dec);
                            return false;
                        }
                        true
                    });
            }
        }
        if let Some(dec) = allowed {
            return dec;
        }

        if let Some(detail) = policy_denial {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::PolicyDisallowed { detail },
            }
        } else {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::NotInScope,
            }
        }
    }

    fn evaluate_source_repo(&self, raw_repo: &str, action: ScopeAction) -> ScopeDecision {
        let (host, org, repo) = match canonicalize_source_repo(raw_repo) {
            Ok(parts) => parts,
            Err(reason) => return ScopeDecision::Deny { reason },
        };
        if is_hard_blocked_hostname(&host, self.allow_loopback_sim) {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::HardBlockedInfra {
                    category: "blocked_hostname".into(),
                    value: host,
                },
            };
        }

        let org_key: RepoOrgKey = (
            host.to_ascii_lowercase().into(),
            org.to_ascii_lowercase().into(),
        );
        if let Some(rid) = self.exclude_repo_orgs.get(&org_key) {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::ExplicitlyExcluded {
                    rule_id: rid.to_string(),
                },
            };
        }

        let key: (Box<str>, Box<str>, Box<str>) = (host.into(), org.into(), repo.into());
        if let Some(rid) = self.exclude_repos.get(&key) {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::ExplicitlyExcluded {
                    rule_id: rid.to_string(),
                },
            };
        }

        let mut policy_denial: Option<String> = None;
        if let Some(rules) = self.include_repos.get(&key) {
            if let Some(dec) = self.try_allow_rules(rules, action, &mut policy_denial) {
                return dec;
            }
        }

        if let Some(detail) = policy_denial {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::PolicyDisallowed { detail },
            }
        } else {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::NotInScope,
            }
        }
    }
}

fn exclusion_port_matches(rule_port: Option<u16>, candidate_port: Option<u16>) -> bool {
    match (rule_port, candidate_port) {
        (Some(rp), Some(cp)) => rp == cp,
        // Port-unspecified URL exclusions fail closed across ALL ports so non-default ports
        // (e.g. `:8443`, `:8080`) and protocol downgrades never bypass an exclusion.
        (None, _) | (_, None) => true,
    }
}

fn exclusion_url_matches(
    rule: &UrlPrefixMeta,
    effective_port: Option<u16>,
    norm_path: &str,
) -> bool {
    if !exclusion_port_matches(rule.port, effective_port) {
        return false;
    }
    url_path_matches_prefix_norm(norm_path, &rule.path_prefix, true)
}

fn include_url_port_matches(rule: &UrlPrefixMeta, candidate_port: Option<u16>) -> bool {
    match candidate_port {
        None => true,
        Some(cp) => {
            let expected = rule
                .port
                .or_else(|| default_port_for_scheme(rule.scheme.as_deref().unwrap_or("https")));
            match expected {
                Some(ep) => ep == cp,
                None => cp == 80 || cp == 443,
            }
        }
    }
}

fn include_url_matches(
    rule: &UrlPrefixMeta,
    scheme: &str,
    effective_port: Option<u16>,
    norm_path: &str,
) -> bool {
    if let Some(rs) = &rule.scheme {
        if rs.as_ref() != scheme {
            return false;
        }
    }
    let expected_port = rule
        .port
        .or_else(|| default_port_for_scheme(rule.scheme.as_deref().unwrap_or(scheme)));
    if expected_port != effective_port {
        return false;
    }
    url_path_matches_prefix_norm(norm_path, &rule.path_prefix, false)
}

impl ScopeEvaluator for CompiledScopeAst {
    fn evaluate(&self, candidate: &ScopeCandidate, action: ScopeAction) -> ScopeDecision {
        match candidate {
            ScopeCandidate::Host { host } => self.evaluate_host(host, action),
            ScopeCandidate::Url { url } => self.evaluate_url(url, action),
            ScopeCandidate::Ip { ip } => self.evaluate_direct_ip(*ip, action),
            ScopeCandidate::SourceRepo { repo } => self.evaluate_source_repo(repo, action),
        }
    }

    /// Post-DNS IP gate invoked by [`lodestone_core::PinnedScopeResolver`] and Stage 2 DNS filtering.
    ///
    /// - Always enforces unconditional hard-blocks (`RFC1918`, IMDS, loopback, NAT64, 6to4, Teredo).
    /// - Always enforces program `IpAddr` and `Cidr` exclusions.
    /// - If a program explicitly owns `ip` via an `IpAddr`/`Cidr` include and denies `action`
    ///   (e.g. `PassiveOnly`), returns `PolicyDisallowed` immediately without falling through to
    ///   another program's domain fallback (`#96 #16`).
    /// - Otherwise, if an active permitted program authorizes domain/URL/ASN assets (where the
    ///   hostname was already validated by `evaluate(Host)`), permits public non-excluded IPs.
    /// - Fails closed (`Deny(NotInScope)`) if no active permitted program exists.
    fn evaluate_ip(&self, ip: IpAddr, action: ScopeAction) -> ScopeDecision {
        if let Some(cat) = is_hard_blocked_ip(ip, self.allow_loopback_sim) {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::HardBlockedInfra {
                    category: cat.into(),
                    value: ip.to_string(),
                },
            };
        }
        if let Some(rule_id) = self.find_excluding_cidr_or_ip(ip) {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::ExplicitlyExcluded { rule_id },
            };
        }

        // 1. Explicit IP/CIDR include match takes precedence (including explicit PolicyDisallowed!).
        let mut explicit_policy_denial: Option<String> = None;
        let mut explicit_allow: Option<ScopeDecision> = None;
        match ip {
            IpAddr::V4(v4) => {
                self.include_v4
                    .visit_matching_bits(ipv4_to_u128(v4), 32, |meta| {
                        if let Some(dec) =
                            self.try_allow_rule(meta, action, &mut explicit_policy_denial)
                        {
                            explicit_allow = Some(dec);
                            return false;
                        }
                        true
                    });
            }
            IpAddr::V6(v6) => {
                self.include_v6
                    .visit_matching_bits(ipv6_to_u128(v6), 128, |meta| {
                        if let Some(dec) =
                            self.try_allow_rule(meta, action, &mut explicit_policy_denial)
                        {
                            explicit_allow = Some(dec);
                            return false;
                        }
                        true
                    });
            }
        }
        if let Some(dec) = explicit_allow {
            return dec;
        }
        if let Some(detail) = explicit_policy_denial {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::PolicyDisallowed { detail },
            };
        }

        // 2. For domain/URL/ASN-authorized active programs, allow non-blocked, non-excluded
        //    resolved IPs in O(1) via precomputed per-action decision table.
        self.post_dns_ip_decisions[scope_action_slot(action)].clone()
    }

    /// Evaluates every CNAME hop in a DNS resolution chain against hard-blocked metadata
    /// hostnames and ALL program domain/wildcard/glob exclusions (`#14 §5`).
    fn evaluate_cname_chain(&self, cnames: &[String], action: ScopeAction) -> ScopeDecision {
        // Require at least one active permitted program (fail closed on empty AST).
        let active_prog = self.programs.iter().find(|p| {
            p.action_permitted(action).is_ok()
                && p.has_any_includes
                && p.unparseable_network_exclusion_rule_id.is_none()
        });
        let Some(prog) = active_prog else {
            return ScopeDecision::Deny {
                reason: ScopeDenyReason::NotInScope,
            };
        };

        for hop in cnames {
            let canonical = match canonicalize_domain_cow(hop) {
                Ok(c) => c,
                Err(reason) => return ScopeDecision::Deny { reason },
            };
            if is_hard_blocked_hostname(canonical.as_ref(), self.allow_loopback_sim) {
                return ScopeDecision::Deny {
                    reason: ScopeDenyReason::HardBlockedInfra {
                        category: "blocked_cname_hostname".into(),
                        value: canonical.into_owned(),
                    },
                };
            }
            if let Some(rule_id) = self.find_host_exclusion(canonical.as_ref()) {
                return ScopeDecision::Deny {
                    reason: ScopeDenyReason::ExplicitlyExcluded { rule_id },
                };
            }
        }

        ScopeDecision::Allow {
            program_id: prog.program_id.to_string(),
            rule_id: "cname_chain_cleared".into(),
            eligible_for_bounty: true,
        }
    }

    fn evaluate_connect_target(&self, host: &str, port: u16, action: ScopeAction) -> ScopeDecision {
        CompiledScopeAst::evaluate_connect_target(self, host, port, action)
    }

    fn allow_loopback_sim(&self) -> bool {
        self.allow_loopback_sim
    }
}

fn rps_regex() -> Option<&'static Regex> {
    static RPS_RE: OnceLock<Option<Regex>> = OnceLock::new();
    RPS_RE
        .get_or_init(|| {
            Regex::new(
                r"(?i)\b(\d+(?:\.\d+)?)\s*(?:req(?:uests?)?|rps)\s*(?:/|per)\s*(sec(?:ond)?s?|min(?:ute)?s?)\b",
            )
            .ok()
        })
        .as_ref()
}

fn header_regex() -> Option<&'static Regex> {
    static HDR_RE: OnceLock<Option<Regex>> = OnceLock::new();
    HDR_RE
        .get_or_init(|| {
            Regex::new(
                r"(?im)\b(X-HackerOne-Research|X-Bug-Bounty|X-Intigriti-Username|X-YesWeHack|User-Agent)\s*:\s*([^\r\n`]{1,128})",
            )
            .ok()
        })
        .as_ref()
}

/// Deterministic Tier-0 policy extractor for program brief / policy markdown prose.
///
/// Extracts conservative `max_rps`, CRLF-free custom researcher headers, automated-scanner
/// prohibition (`PassiveOnly`), strict manual-only testing mandates (`ManualOnly`),
/// safe-harbor tier, and prohibited testing classes.
#[must_use]
pub fn extract_policy_from_text(prose: &str, base: ProgramPolicy) -> ProgramPolicy {
    let mut policy = base;
    let lower = prose.to_ascii_lowercase();

    // 1. Safe-harbor classification.
    if lower.contains("gold standard safe harbor")
        || lower.contains("full safe harbor")
        || lower.contains("disclose.io safe harbor")
    {
        policy.safe_harbor = SafeHarborTier::Full;
    } else if lower.contains("safe harbor") && policy.safe_harbor == SafeHarborTier::Unknown {
        policy.safe_harbor = SafeHarborTier::Partial;
    }

    // 2. Manual-only & automated-scanner ban detection (`ManualOnly` is stricter than `PassiveOnly`).
    if lower.contains("manual testing only")
        || lower.contains("strictly manual testing")
        || lower.contains("manual-only testing")
    {
        policy.automation_mode = AutomationPolicy::ManualOnly;
        if !policy
            .prohibited_classes
            .iter()
            .any(|c| c == "automated_scanners")
        {
            policy.prohibited_classes.push("automated_scanners".into());
        }
    } else if lower.contains("no automated scanners")
        || lower.contains("do not use automated scanning")
        || lower.contains("automated scanning is prohibited")
        || lower.contains("automated scanners are not allowed")
    {
        if policy.automation_mode != AutomationPolicy::ManualOnly {
            policy.automation_mode = AutomationPolicy::PassiveOnly;
        }
        if !policy
            .prohibited_classes
            .iter()
            .any(|c| c == "automated_scanners")
        {
            policy.prohibited_classes.push("automated_scanners".into());
        }
    }

    // 3. Rate limit extraction (always take the stricter min of existing vs extracted).
    if let Some(rps_re) = rps_regex() {
        for cap in rps_re.captures_iter(prose) {
            if let (Some(num_m), Some(unit_m)) = (cap.get(1), cap.get(2)) {
                if let Ok(val) = num_m.as_str().parse::<f64>() {
                    if val.is_finite() && val > 0.0 {
                        let rps = if unit_m.as_str().to_ascii_lowercase().starts_with("min") {
                            val / 60.0
                        } else {
                            val
                        };
                        let bounded = rps.clamp(MIN_EXTRACTED_RPS_FLOOR, MAX_EXTRACTED_RPS_CEILING);
                        if !policy.max_rps.is_finite() || bounded < policy.max_rps {
                            policy.max_rps = bounded;
                        }
                    }
                }
            }
        }
    }

    // 4. Required researcher identification headers (validated strictly CRLF-free).
    if let Some(hdr_re) = header_regex() {
        let mut headers: BTreeMap<String, String> = policy.required_headers;
        for cap in hdr_re.captures_iter(prose) {
            if let (Some(k), Some(v)) = (cap.get(1), cap.get(2)) {
                let val = v.as_str().trim().trim_matches('"').trim_matches('\'');
                if !val.is_empty() && !val.bytes().any(|b| b < 0x20 || b == 0x7f) {
                    headers.insert(k.as_str().to_owned(), val.to_owned());
                }
            }
        }
        policy.required_headers = headers;
    }

    // 5. Additional prohibited classes.
    for (needle, class_label) in [
        ("denial of service", "dos"),
        ("ddos", "dos"),
        ("social engineering", "social_engineering"),
        ("phishing", "social_engineering"),
        ("brute force", "bruteforce"),
        ("bruteforce", "bruteforce"),
        ("credential stuffing", "credential_stuffing"),
        ("physical testing", "physical"),
    ] {
        if lower.contains(needle) && !policy.prohibited_classes.iter().any(|c| c == class_label) {
            policy.prohibited_classes.push(class_label.to_owned());
        }
    }
    policy.prohibited_classes.sort();
    policy.prohibited_classes.dedup();

    policy
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn host_glob_fixed_suffix_and_cow_fast_paths() {
        assert_eq!(
            host_glob_fixed_label_suffix("staging-*.example.com"),
            Some("example.com")
        );
        assert_eq!(
            host_glob_fixed_label_suffix("*-dev.a.b.co.uk"),
            Some("a.b.co.uk")
        );
        assert_eq!(
            host_glob_fixed_label_suffix("staging-*example.com"),
            Some("com")
        );
        assert_eq!(host_glob_fixed_label_suffix("staging-*"), None);
        assert_eq!(host_glob_fixed_label_suffix("*.internal.*"), None);

        // Zero-alloc Cow fast-paths on canonical lowercase ASCII inputs.
        assert!(matches!(
            canonicalize_domain_cow("api.example.com").expect("canon"),
            Cow::Borrowed("api.example.com")
        ));
        assert!(matches!(
            canonicalize_domain_cow("API.EXAMPLE.COM").expect("canon"),
            Cow::Owned(ref s) if s == "api.example.com"
        ));
        assert!(matches!(
            normalize_url_path_cow("/v2/items"),
            Cow::Borrowed("/v2/items")
        ));
        assert!(matches!(
            normalize_url_path_cow("/v2/a/../items"),
            Cow::Owned(ref s) if s == "/v2/items"
        ));
    }

    #[test]
    fn browser_extension_stores_and_slash_prose_exclusions_handled_cleanly() {
        use lodestone_core::{PayoutTable, Platform};

        // 1. Browser extension store URLs MUST NEVER parse as UrlPrefix or be allowed as web targets.
        let ext_urls = [
            "https://chromewebstore.google.com/detail/acme-ext/abcdefghijklmnopabcdefghijklmnop",
            "https://chrome.google.com/webstore/detail/acme-ext/abcdefghijklmnopabcdefghijklmnop",
            "https://addons.mozilla.org/en-US/firefox/addon/acme-ext/",
            "https://microsoftedge.microsoft.com/addons/detail/acme-ext/abcdefghijklmnop",
            "chromewebstore.google.com/detail/acme/id123",
        ];
        let mut includes = Vec::new();
        for url in ext_urls {
            let rule =
                canonicalize_scope_identifier(url, None, false, false, true, true, None, None);
            assert!(
                matches!(rule.kind, AssetKind::UnsupportedManual { .. }),
                "browser extension store `{url}` must be UnsupportedManual, got {:?}",
                rule.kind
            );
            includes.push(rule);
        }
        includes.push(canonicalize_scope_identifier(
            "api.outscale.example",
            None,
            false,
            false,
            true,
            true,
            None,
            None,
        ));

        // 2. Multi-word human prose containing `/` (e.g. `yeswehack:outscale`'s
        //    `E-mail server configuration (DKIM/SPF/DMARC)`) MUST NOT set UnparseableNetwork!
        let prose_excl = canonicalize_scope_identifier(
            "E-mail server configuration (DKIM/SPF/DMARC)",
            None,
            true,
            false,
            false,
            false,
            None,
            None,
        );
        assert!(!is_concrete_network_exclusion(&prose_excl));

        let prog = ProgramRecord {
            program_id: "yeswehack:outscale".into(),
            platform: Platform::YesWeHack,
            name: "Outscale".into(),
            url: "https://yeswehack.com/programs/outscale".into(),
            active: true,
            offers_bounty: true,
            managed: false,
            policy: ProgramPolicy::default(),
            payout_table: PayoutTable::default(),
            includes,
            excludes: vec![prose_excl],
            scope_blake3: String::new(),
            policy_blake3: String::new(),
            fetched_at_unix: 1_767_000_000,
        };
        let ast = CompiledScopeAst::from_program(&prog);
        assert!(
            !ast.has_unparseable_network_exclusion(),
            "prose exclusion with `/` must not trigger UnparseableNetwork"
        );
        assert!(ast
            .evaluate(
                &ScopeCandidate::Host {
                    host: "api.outscale.example".into()
                },
                ScopeAction::ActiveSafe
            )
            .is_allowed());
        for url in [
            "https://chromewebstore.google.com/detail/acme-ext/abcdefghijklmnopabcdefghijklmnop",
            "https://addons.mozilla.org/en-US/firefox/addon/acme-ext/",
        ] {
            assert!(
                !ast.evaluate(
                    &ScopeCandidate::Url { url: url.into() },
                    ScopeAction::ActiveSafe
                )
                .is_allowed(),
                "extension store URL `{url}` must never be allowed as active web target"
            );
        }

        // 3. Space-containing URL/wildcard patterns MUST still fail closed as UnparseableNetwork!
        assert!(matches!(
            parse_fallback_exclusion("https://bad host.example/admin"),
            ParsedFallbackExclusion::UnparseableNetwork
        ));
        assert!(matches!(
            parse_fallback_exclusion("staging-*.example.com (excluded)"),
            ParsedFallbackExclusion::UnparseableNetwork
        ));
        assert!(matches!(
            parse_fallback_exclusion("not-a-valid-cidr/999"),
            ParsedFallbackExclusion::UnparseableNetwork
        ));
    }
}
