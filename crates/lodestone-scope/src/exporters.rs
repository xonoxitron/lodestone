//! Sibling policy compilers for `caplock.toml` (`caplock v0.5.0`) and `L.A.Z.A.R.U.S.`
//! `scope/allow.txt` + HMAC-SHA256 `allow.sig` (`harness/scope.py`).
//!
//! Enforces ALL live-verified `#14 §2` safety invariants:
//! - **CAPLOCK apex-isolation & exclusion guard**: Because `caplock` `host_matches_allow_domains`
//!   matches bare `example.com` as BOTH `example.com` AND `*.example.com`, bare `ApexDomain`
//!   entries are NEVER emitted into `[egress].allow_domains` when `strict_apex_isolation` is
//!   enabled or when any exclusion falls under `*.apex` — exact-host URLs are placed in
//!   `[upstreams].forward_allowlist` instead. Similarly, `*.base` is NEVER placed in
//!   `[egress].allow_domains` if `include_apex == false` or any exclusion overlaps `base`/`*.base`.
//! - **CAPLOCK fractional RPS clamp**: `[velocity].agent_max_requests_per_sec` is clamped to
//!   `(max_rps.floor() as u64).max(1)` (`caplock policy validate` rejects `0`).
//! - **L.A.Z.A.R.U.S. wildcard apex negation**: Emits `!{base_domain}` alongside `*.{base_domain}`
//!   whenever `WildcardDomain { include_apex: false }` and no explicit include covers the apex.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hmac::{Hmac, Mac};
use ipnet::IpNet;
use lodestone_core::{
    blake3_hex, format_unix_rfc3339, is_hard_blocked_hostname, is_hard_blocked_ip, AssetKind,
    PodBudget, ProgramRecord, ScopeAction, ScopeCandidate, ScopeEvaluator,
};
use serde::Serialize;
use sha2::Sha256;

use crate::ast::{cidr_overlaps_hard_blocked, CompiledScopeAst};
use crate::error::ScopeGovError;

type HmacSha256 = Hmac<Sha256>;

/// Configuration options for [`export_caplock_toml`].
#[derive(Debug, Clone)]
pub struct CaplockExportOptions {
    /// SPIFFE identity recorded in `[proxy].proxy_spiffe_id`.
    pub proxy_spiffe_id: String,
    /// Numeric tenant ID in `[proxy].tenant_id`.
    pub tenant_id: u64,
    /// When `true` (default), bare `ApexDomain` rules are placed in `[upstreams].forward_allowlist`
    /// rather than `[egress].allow_domains` so `caplock` cannot implicitly authorize `*.apex`.
    pub strict_apex_isolation: bool,
    /// Optional local MCP upstream base URL (e.g. `"http://127.0.0.1:9001"`).
    pub mcp_upstream: Option<String>,
    /// Optional local LLM upstream base URL (e.g. `"http://127.0.0.1:11434"`).
    pub llm_upstream: Option<String>,
    /// Optional local API upstream base URL.
    pub api_upstream: Option<String>,
    /// Optional read-only MCP route map (e.g. `"mcp://boresight" -> "http://127.0.0.1:8787/api/mcp"`).
    pub mcp_routes: BTreeMap<String, String>,
    /// Additional explicitly allowlisted local/AI hosts (e.g. `"127.0.0.1"` for local LLM broker).
    pub extra_allow_domains: Vec<String>,
}

impl Default for CaplockExportOptions {
    fn default() -> Self {
        Self {
            proxy_spiffe_id: "spiffe://lodestone.local/ns/sec/sa/caplock-proxy".into(),
            tenant_id: 1,
            strict_apex_isolation: true,
            mcp_upstream: None,
            llm_upstream: None,
            api_upstream: None,
            mcp_routes: BTreeMap::new(),
            extra_allow_domains: Vec::new(),
        }
    }
}

/// Output produced by [`export_caplock_toml`].
#[derive(Debug, Clone)]
pub struct CaplockExportArtifact {
    /// Complete rendered `caplock.toml` document (`schema = "caplock.policy/v1"`).
    pub toml_text: String,
    /// Domains / literal public IPs emitted to `[egress].allow_domains`.
    pub allow_domains: Vec<String>,
    /// Exact URLs / prefixes emitted to `[upstreams].forward_allowlist`.
    pub forward_allowlist: Vec<String>,
    /// Clamped integer `[velocity].agent_max_requests_per_sec` (`>= 1`).
    pub agent_max_rps: u64,
    /// Non-fatal compliance warnings (e.g., CIDRs or excluded wildcards deferred to Lodestone proxy).
    pub warnings: Vec<String>,
}

#[derive(Serialize)]
struct CaplockPolicyDoc {
    schema: &'static str,
    proxy: CaplockProxySection,
    egress: CaplockEgressSection,
    upstreams: CaplockUpstreamsSection,
    velocity: CaplockVelocitySection,
}

#[derive(Serialize)]
struct CaplockProxySection {
    mode: &'static str,
    proxy_spiffe_id: String,
    tenant_id: u64,
    kill_prefix_bits: u8,
    canonicalize_llm_tool_ipc: bool,
    fail_closed_on_receipt_error: bool,
}

#[derive(Serialize)]
struct CaplockEgressSection {
    mode: &'static str,
    block_imds_ipv4: Vec<&'static str>,
    block_imds_ipv6: Vec<&'static str>,
    block_private_rfc1918_from_agents: bool,
    allow_domains: Vec<String>,
}

#[derive(Serialize)]
struct CaplockUpstreamsSection {
    #[serde(skip_serializing_if = "Option::is_none")]
    mcp_upstream: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    llm_upstream: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    api_upstream: Option<String>,
    allow_forward_proxy: bool,
    forward_allowlist: Vec<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    mcp_routes: BTreeMap<String, String>,
}

#[derive(Serialize)]
struct CaplockVelocitySection {
    enabled: bool,
    agent_max_requests_per_sec: u64,
    agent_burst_requests: u64,
    tenant_max_requests_per_sec: u64,
    tenant_burst_requests: u64,
}

/// Compiles a [`ProgramRecord`] + optional pre-verified concrete `cleared_fqdns` into a
/// `caplock v0.5.0` declarative policy (`caplock.toml`).
///
/// # Errors
/// Returns [`ScopeGovError::Toml`] if TOML serialization fails.
pub fn export_caplock_toml(
    program: &ProgramRecord,
    cleared_fqdns: &[String],
    pod_budget: PodBudget,
    opts: &CaplockExportOptions,
) -> Result<CaplockExportArtifact, ScopeGovError> {
    let ast = CompiledScopeAst::from_program(program);
    let mut allow_domains: BTreeSet<String> = BTreeSet::new();
    let mut forward_allowlist: BTreeSet<String> = BTreeSet::new();
    let mut warnings: Vec<String> = Vec::new();

    for extra in &opts.extra_allow_domains {
        let t = extra.trim();
        if !t.is_empty() && !t.contains('/') && !t.contains('@') {
            allow_domains.insert(t.to_owned());
        }
    }

    let has_unparseable_excl = ast.has_unparseable_network_exclusion();
    if !program.active {
        warnings.push(format!(
            "program `{}` is inactive; zero positive scope emitted to caplock.toml (fail closed)",
            program.program_id
        ));
    } else if has_unparseable_excl {
        warnings.push(format!(
            "program `{}` contains an unparseable network exclusion; zero positive scope emitted to caplock.toml (fail closed)",
            program.program_id
        ));
    }

    for rule in &program.includes {
        if !program.active || has_unparseable_excl || !rule.eligible_for_submission {
            continue;
        }
        match &rule.kind {
            AssetKind::ApexDomain { domain } => {
                if !ast
                    .evaluate(
                        &ScopeCandidate::Host {
                            host: domain.clone(),
                        },
                        ScopeAction::Passive,
                    )
                    .is_allowed()
                {
                    warnings.push(format!(
                        "apex `{domain}` rejected from caplock export (excluded or hard-blocked)"
                    ));
                    continue;
                }
                if let Some(exc_id) = ast.host_has_path_specific_exclusion(domain, None) {
                    warnings.push(format!(
                        "apex `{domain}` withheld from caplock export (path-specific exclusion `{exc_id}` cannot be represented in coarse allowlists; enforced by Lodestone proxy)"
                    ));
                    continue;
                }
                let has_sub_excl = ast.wildcard_has_overlapping_exclusion(domain);
                if opts.strict_apex_isolation || has_sub_excl {
                    // `#14 §2`: caplock `allow_domains` treats bare `example.com` as `*.example.com`.
                    // Emit exact host URL into `forward_allowlist` (which checks exact `host_str()`).
                    forward_allowlist.insert(format!("https://{domain}"));
                    if has_sub_excl {
                        warnings.push(format!(
                            "apex `{domain}` has overlapping exclusions; routed to exact-host forward_allowlist only"
                        ));
                    }
                } else {
                    allow_domains.insert(domain.clone());
                }
            }
            AssetKind::WildcardDomain {
                base_domain,
                include_apex,
            } => {
                if is_hard_blocked_hostname(base_domain, false) {
                    warnings.push(format!(
                        "wildcard `*.{base_domain}` rejected from caplock export (hard-blocked)"
                    ));
                    continue;
                }
                let has_excl = ast.wildcard_has_overlapping_exclusion(base_domain);
                if *include_apex
                    && !has_excl
                    && ast
                        .evaluate(
                            &ScopeCandidate::Host {
                                host: base_domain.clone(),
                            },
                            ScopeAction::Passive,
                        )
                        .is_allowed()
                {
                    allow_domains.insert(format!("*.{base_domain}"));
                } else {
                    warnings.push(format!(
                        "wildcard `*.{base_domain}` withheld from caplock [egress].allow_domains (include_apex={include_apex}, overlapping_exclusion={has_excl}); using cleared concrete FQDNs"
                    ));
                }
            }
            AssetKind::UrlPrefix {
                scheme,
                host,
                port,
                path_prefix,
            } => {
                let sch = scheme.as_deref().unwrap_or("https");
                let display_host = if host.contains(':') {
                    format!("[{host}]")
                } else {
                    host.clone()
                };
                let port_str = port.map(|p| format!(":{p}")).unwrap_or_default();
                let path_str = if path_prefix == "/" {
                    String::new()
                } else {
                    path_prefix.clone()
                };
                let candidate_url = format!("{sch}://{display_host}{port_str}{path_str}");
                if let Some(exc_id) =
                    ast.prefix_has_overlapping_path_exclusion(host, *port, path_prefix)
                {
                    warnings.push(format!(
                        "URL prefix `{candidate_url}` withheld from caplock forward_allowlist (overlapping path exclusion `{exc_id}`; enforced by Lodestone proxy)"
                    ));
                } else if ast
                    .evaluate(
                        &ScopeCandidate::Url {
                            url: candidate_url.clone(),
                        },
                        ScopeAction::Passive,
                    )
                    .is_allowed()
                {
                    forward_allowlist.insert(candidate_url);
                } else {
                    warnings.push(format!(
                        "URL prefix `{candidate_url}` rejected from caplock forward_allowlist (excluded or hard-blocked)"
                    ));
                }
            }
            AssetKind::IpAddr { ip } => {
                let ip_str = ip.to_string();
                if let Some(exc_id) = ast.host_has_path_specific_exclusion(&ip_str, None) {
                    warnings.push(format!(
                        "IP `{ip}` withheld from caplock allow_domains (path-specific exclusion `{exc_id}`; enforced by Lodestone proxy)"
                    ));
                } else if is_hard_blocked_ip(*ip, false).is_none()
                    && ast
                        .evaluate(&ScopeCandidate::Ip { ip: *ip }, ScopeAction::Passive)
                        .is_allowed()
                {
                    allow_domains.insert(ip_str);
                } else {
                    warnings.push(format!(
                        "IP `{ip}` rejected from caplock allow_domains (hard-blocked or excluded)"
                    ));
                }
            }
            AssetKind::Cidr { network } => {
                warnings.push(format!(
                    "CIDR `{network}` cannot be placed in caplock allow_domains (`/` forbidden); enforced by Lodestone Scope AST + CONNECT proxy"
                ));
            }
            AssetKind::Asn { asn } => {
                warnings.push(format!(
                    "ASN `AS{asn}` enforced via expanded concrete FQDNs/IPs in Lodestone Scope AST"
                ));
            }
            AssetKind::MobileAppId { .. }
            | AssetKind::SourceRepo { .. }
            | AssetKind::UnsupportedManual { .. } => {}
        }
    }

    // Add pre-verified concrete FQDNs (strictly re-validated through CompiledScopeAst!).
    if program.active && !has_unparseable_excl {
        for fqdn in cleared_fqdns {
            let trimmed = fqdn.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(exc_id) = ast.host_has_path_specific_exclusion(trimmed, None) {
                warnings.push(format!(
                    "cleared FQDN `{trimmed}` withheld from caplock export (path-specific exclusion `{exc_id}`; enforced by Lodestone proxy)"
                ));
                continue;
            }
            if ast.is_host_only_path_restricted(trimmed, None) {
                warnings.push(format!(
                    "cleared FQDN `{trimmed}` withheld from caplock export (host is only authorized via path-restricted UrlPrefix; enforced by Lodestone proxy)"
                ));
                continue;
            }
            if ast
                .evaluate(
                    &ScopeCandidate::Host {
                        host: trimmed.to_owned(),
                    },
                    ScopeAction::Passive,
                )
                .is_allowed()
            {
                let unbracketed = trimmed
                    .strip_prefix('[')
                    .and_then(|s| s.strip_suffix(']'))
                    .unwrap_or(trimmed);
                if let Ok(ip) = unbracketed.parse::<std::net::IpAddr>() {
                    let ip_str = ip.to_string();
                    let url_host = match ip {
                        std::net::IpAddr::V4(_) => ip_str,
                        std::net::IpAddr::V6(_) => format!("[{ip_str}]"),
                    };
                    forward_allowlist.insert(format!("https://{url_host}"));
                } else {
                    let has_sub_excl = ast.wildcard_has_overlapping_exclusion(trimmed);
                    if opts.strict_apex_isolation || has_sub_excl {
                        forward_allowlist.insert(format!("https://{trimmed}"));
                    } else {
                        allow_domains.insert(trimmed.to_owned());
                    }
                }
            }
        }
    }

    // `#14 §2`: Clamp fractional/non-finite/zero RPS to `[1, 10_000]` because `caplock policy validate` rejects 0.
    let pod_cap = if pod_budget.pod_max_rps.is_finite() && pod_budget.pod_max_rps > 0.0 {
        pod_budget.pod_max_rps.min(10_000.0)
    } else {
        1.0
    };
    let raw_rps = if program.policy.max_rps.is_finite() && program.policy.max_rps > 0.0 {
        program.policy.max_rps.min(pod_cap).min(10_000.0)
    } else {
        1.0
    };
    let agent_max_rps = (raw_rps.floor() as u64).max(1);
    let agent_burst = ((raw_rps * 2.0).ceil() as u64).max(agent_max_rps.saturating_mul(2).max(2));
    let tenant_max_rps = (pod_cap.floor() as u64).max(1).max(agent_max_rps);
    let tenant_burst = ((pod_cap * 2.0).ceil() as u64)
        .max(tenant_max_rps.saturating_mul(2))
        .max(agent_burst);

    let allow_vec: Vec<String> = allow_domains.into_iter().collect();
    let forward_vec: Vec<String> = forward_allowlist.into_iter().collect();

    let doc = CaplockPolicyDoc {
        schema: "caplock.policy/v1",
        proxy: CaplockProxySection {
            mode: "enforce",
            proxy_spiffe_id: opts.proxy_spiffe_id.clone(),
            tenant_id: opts.tenant_id,
            kill_prefix_bits: 48,
            canonicalize_llm_tool_ipc: true,
            fail_closed_on_receipt_error: true,
        },
        egress: CaplockEgressSection {
            mode: "strict_allowlist",
            block_imds_ipv4: vec!["169.254.169.254/32", "169.254.170.2/32"],
            block_imds_ipv6: vec!["fd00:ec2::254/128"],
            block_private_rfc1918_from_agents: true,
            allow_domains: allow_vec.clone(),
        },
        upstreams: CaplockUpstreamsSection {
            mcp_upstream: opts.mcp_upstream.clone(),
            llm_upstream: opts.llm_upstream.clone(),
            api_upstream: opts.api_upstream.clone(),
            allow_forward_proxy: !forward_vec.is_empty(),
            forward_allowlist: forward_vec.clone(),
            mcp_routes: opts.mcp_routes.clone(),
        },
        velocity: CaplockVelocitySection {
            enabled: true,
            agent_max_requests_per_sec: agent_max_rps,
            agent_burst_requests: agent_burst,
            tenant_max_requests_per_sec: tenant_max_rps,
            tenant_burst_requests: tenant_burst,
        },
    };

    let header = format!(
        "# Generated by LODESTONE (lodestone-scope)\n# program={} scope_blake3={}\n",
        program.program_id, program.scope_blake3
    );
    let body = toml::to_string_pretty(&doc)?;

    Ok(CaplockExportArtifact {
        toml_text: format!("{header}{body}"),
        allow_domains: allow_vec,
        forward_allowlist: forward_vec,
        agent_max_rps,
        warnings,
    })
}

/// Output produced by [`export_lazarus_allow_txt`].
#[derive(Debug, Clone)]
pub struct LazarusExportArtifact {
    /// Complete `scope/allow.txt` file content (including `!entry` exclusions).
    pub allow_txt: String,
    /// Optional 64-hex HMAC-SHA256 signature (`allow.sig`, trailing newline) when `hmac_key` supplied.
    pub allow_sig: Option<String>,
    /// Non-fatal compliance warnings (e.g., path-restricted URLs withheld from bare-host allowlist).
    pub warnings: Vec<String>,
}

/// Computes the exact HMAC-SHA256 signature expected by `L.A.Z.A.R.U.S./harness/scope.py`
/// (`hexdigest + "\n"`).
///
/// # Errors
/// Returns [`ScopeGovError::ExportValidation`] if `hmac_key` is empty.
pub fn compute_lazarus_allow_sig(
    allow_txt_bytes: &[u8],
    hmac_key: &[u8],
) -> Result<String, ScopeGovError> {
    if hmac_key.is_empty() {
        return Err(ScopeGovError::ExportValidation(
            "L.A.Z.A.R.U.S. HMAC signing key must not be empty".into(),
        ));
    }
    let mut mac = HmacSha256::new_from_slice(hmac_key).map_err(|e| {
        ScopeGovError::ExportValidation(format!("invalid HMAC-SHA256 key length: {e}"))
    })?;
    mac.update(allow_txt_bytes);
    let digest = mac.finalize().into_bytes();
    Ok(format!("{}\n", hex::encode(digest)))
}

/// Compiles a [`ProgramRecord`] into a `L.A.Z.A.R.U.S.` `scope/allow.txt` allowlist (with
/// native `!entry` exclusions and optional HMAC-SHA256 `allow.sig`).
///
/// Enforces `#14 §2`: for `WildcardDomain { base_domain, include_apex: false }`, emits
/// `!{base_domain}` unless an explicit positive include authorizes `{base_domain}`.
///
/// # Errors
/// Returns [`ScopeGovError::ExportValidation`] if `hmac_key` is provided as an empty slice.
pub fn export_lazarus_allow_txt(
    program: &ProgramRecord,
    hmac_key: Option<&[u8]>,
    generated_at_unix: i64,
) -> Result<LazarusExportArtifact, ScopeGovError> {
    let mut lines: Vec<String> = Vec::new();
    let mut pos_entries: BTreeSet<String> = BTreeSet::new();
    let mut neg_entries: BTreeSet<String> = BTreeSet::new();
    let mut explicit_apexes: BTreeSet<String> = BTreeSet::new();
    let mut wildcard_exclude_apex_candidates: BTreeSet<String> = BTreeSet::new();
    let mut warnings: Vec<String> = Vec::new();

    lines.push("# LODESTONE compiled scope for L.A.Z.A.R.U.S.".to_owned());
    lines.push(format!(
        "# program={} scope_blake3={} generated_at={}",
        program.program_id,
        program.scope_blake3,
        format_unix_rfc3339(generated_at_unix)
    ));

    let ast = CompiledScopeAst::from_program(program);

    if !program.active {
        warnings.push(format!(
            "program `{}` is inactive; zero positive scope emitted to L.A.Z.A.R.U.S. allow.txt (fail closed)",
            program.program_id
        ));
    }

    // Track explicitly included apexes first so `!{base_domain}` is not emitted if apex IS in-scope.
    for rule in &program.includes {
        if !program.active || !rule.eligible_for_submission {
            continue;
        }
        match &rule.kind {
            AssetKind::ApexDomain { domain } => {
                if ast
                    .evaluate(
                        &ScopeCandidate::Host {
                            host: domain.clone(),
                        },
                        ScopeAction::Passive,
                    )
                    .is_allowed()
                {
                    explicit_apexes.insert(domain.clone());
                }
            }
            AssetKind::WildcardDomain {
                base_domain,
                include_apex: true,
            } => {
                if ast
                    .evaluate(
                        &ScopeCandidate::Host {
                            host: base_domain.clone(),
                        },
                        ScopeAction::Passive,
                    )
                    .is_allowed()
                {
                    explicit_apexes.insert(base_domain.clone());
                }
            }
            AssetKind::UrlPrefix {
                scheme,
                host,
                port,
                path_prefix,
            } if path_prefix == "/" => {
                let candidate_url =
                    format_url_candidate(scheme.as_deref(), host, *port, path_prefix);
                if ast
                    .evaluate(
                        &ScopeCandidate::Url { url: candidate_url },
                        ScopeAction::Passive,
                    )
                    .is_allowed()
                {
                    explicit_apexes.insert(host.clone());
                }
            }
            _ => {}
        }
    }

    let has_unparseable_excl = ast.has_unparseable_network_exclusion();
    if has_unparseable_excl {
        warnings.push(format!(
            "program `{}` contains an unparseable network exclusion; zero positive scope emitted to L.A.Z.A.R.U.S. allow.txt (fail closed)",
            program.program_id
        ));
    }

    for rule in &program.includes {
        if !program.active || has_unparseable_excl || !rule.eligible_for_submission {
            continue;
        }
        match &rule.kind {
            AssetKind::ApexDomain { domain } => {
                if let Some(exc_id) = ast.host_has_path_specific_exclusion(domain, None) {
                    warnings.push(format!(
                        "apex `{domain}` withheld from L.A.Z.A.R.U.S. allow.txt (path-specific exclusion `{exc_id}` enforced by Lodestone proxy)"
                    ));
                } else if ast
                    .evaluate(
                        &ScopeCandidate::Host {
                            host: domain.clone(),
                        },
                        ScopeAction::Passive,
                    )
                    .is_allowed()
                {
                    pos_entries.insert(domain.clone());
                } else {
                    warnings.push(format!(
                        "apex `{domain}` omitted from L.A.Z.A.R.U.S. allow.txt (excluded or hard-blocked)"
                    ));
                }
            }
            AssetKind::WildcardDomain {
                base_domain,
                include_apex,
            } => {
                if is_hard_blocked_hostname(base_domain, false) {
                    warnings.push(format!(
                        "hard-blocked wildcard `*.{base_domain}` omitted from L.A.Z.A.R.U.S. allow.txt"
                    ));
                    continue;
                }
                if ast.wildcard_has_unrepresentable_lazarus_exclusion(base_domain) {
                    warnings.push(format!(
                        "wildcard `*.{base_domain}` withheld from L.A.Z.A.R.U.S. allow.txt (overlapping fallback glob/wildcard-URL/unparseable exclusion enforced by lodestone-scope)"
                    ));
                    continue;
                }
                pos_entries.insert(format!("*.{base_domain}"));
                if !include_apex {
                    wildcard_exclude_apex_candidates.insert(base_domain.clone());
                }
            }
            AssetKind::IpAddr { ip } => {
                let ip_str = ip.to_string();
                if let Some(exc_id) = ast.host_has_path_specific_exclusion(&ip_str, None) {
                    warnings.push(format!(
                        "IP `{ip}` withheld from L.A.Z.A.R.U.S. allow.txt (path-specific exclusion `{exc_id}` enforced by Lodestone proxy)"
                    ));
                } else if is_hard_blocked_ip(*ip, false).is_none()
                    && ast
                        .evaluate(&ScopeCandidate::Ip { ip: *ip }, ScopeAction::Passive)
                        .is_allowed()
                {
                    pos_entries.insert(ip_str);
                } else {
                    warnings.push(format!(
                        "IP `{ip}` omitted from L.A.Z.A.R.U.S. allow.txt (hard-blocked or excluded)"
                    ));
                }
            }
            AssetKind::Cidr { network } => match network.parse::<IpNet>() {
                Ok(net) => {
                    let net = net.trunc();
                    if let Some(cat) = cidr_overlaps_hard_blocked(net, false) {
                        warnings.push(format!(
                            "CIDR `{net}` omitted from L.A.Z.A.R.U.S. allow.txt (overlaps hard-blocked `{cat}`)"
                        ));
                    } else if let Some(rule_id) = ast.find_overlapping_cidr_exclusion(net) {
                        warnings.push(format!(
                            "CIDR `{net}` omitted from L.A.Z.A.R.U.S. allow.txt (overlaps exclusion `{rule_id}`)"
                        ));
                    } else {
                        pos_entries.insert(net.to_string());
                    }
                }
                Err(_) => {
                    warnings.push(format!(
                        "malformed CIDR `{network}` omitted from L.A.Z.A.R.U.S. allow.txt"
                    ));
                }
            },
            AssetKind::SourceRepo { host, org, repo } => {
                let canonical_repo = format!("repo:{host}/{org}/{repo}");
                if ast
                    .evaluate(
                        &ScopeCandidate::SourceRepo {
                            repo: canonical_repo.clone(),
                        },
                        ScopeAction::Passive,
                    )
                    .is_allowed()
                {
                    pos_entries.insert(canonical_repo);
                } else {
                    warnings.push(format!(
                        "repo `{canonical_repo}` omitted from L.A.Z.A.R.U.S. allow.txt (excluded or hard-blocked)"
                    ));
                }
            }
            AssetKind::UrlPrefix {
                scheme,
                host,
                port,
                path_prefix,
            } => {
                let candidate_url =
                    format_url_candidate(scheme.as_deref(), host, *port, path_prefix);
                if !ast
                    .evaluate(
                        &ScopeCandidate::Url {
                            url: candidate_url.clone(),
                        },
                        ScopeAction::Passive,
                    )
                    .is_allowed()
                {
                    warnings.push(format!(
                        "URL `{candidate_url}` omitted from L.A.Z.A.R.U.S. allow.txt (excluded or hard-blocked)"
                    ));
                } else if path_prefix == "/" {
                    if let Some(exc_id) = ast.host_has_path_specific_exclusion(host, *port) {
                        warnings.push(format!(
                            "URL `{candidate_url}` withheld from L.A.Z.A.R.U.S. allow.txt (path-specific exclusion `{exc_id}` enforced by Lodestone proxy)"
                        ));
                    } else {
                        let display = format_lazarus_host_port(host, *port);
                        pos_entries.insert(display);
                    }
                } else {
                    warnings.push(format!(
                        "path-restricted URL `{}` withheld from L.A.Z.A.R.U.S. host allow.txt (enforced by lodestone-scope + caplock)",
                        rule.canonical
                    ));
                    lines.push(format!("# path-restricted: {}", rule.canonical));
                }
            }
            AssetKind::Asn { asn } => {
                warnings.push(format!(
                    "ASN `AS{asn}` requires CIDR expansion before L.A.Z.A.R.U.S. export"
                ));
            }
            AssetKind::MobileAppId { .. } | AssetKind::UnsupportedManual { .. } => {}
        }
    }

    // `#14 §2`: Emit `!{base_domain}` for `WildcardDomain { include_apex: false }` when apex not explicitly included.
    for base in wildcard_exclude_apex_candidates {
        if !explicit_apexes.contains(&base) {
            neg_entries.insert(base);
        }
    }

    // Emit explicit out-of-scope exclusions via native `!entry` syntax.
    for rule in &program.excludes {
        match &rule.kind {
            AssetKind::ApexDomain { domain } => {
                neg_entries.insert(domain.clone());
            }
            AssetKind::WildcardDomain {
                base_domain,
                include_apex,
            } => {
                neg_entries.insert(format!("*.{base_domain}"));
                if *include_apex {
                    neg_entries.insert(base_domain.clone());
                }
            }
            AssetKind::IpAddr { ip } => {
                neg_entries.insert(ip.to_string());
            }
            AssetKind::Cidr { network } => {
                neg_entries.insert(network.clone());
            }
            AssetKind::SourceRepo { host, org, repo } => {
                neg_entries.insert(format!("repo:{host}/{org}/{repo}"));
            }
            AssetKind::UrlPrefix {
                host,
                port,
                path_prefix,
                ..
            } => {
                if path_prefix == "/" {
                    neg_entries.insert(format_lazarus_host_port(host, *port));
                } else {
                    // Fail closed in host-only L.A.Z.A.R.U.S. allow.txt by negating the host
                    // so sibling wildcards cannot reach the excluded path.
                    neg_entries.insert(format_lazarus_host_port(host, *port));
                    warnings.push(format!(
                        "path-specific exclusion `{}` caused host `{host}` to be fail-closed negated in L.A.Z.A.R.U.S. allow.txt (enforced with path granularity by lodestone-scope)",
                        rule.canonical
                    ));
                    lines.push(format!("# path-exclusion: {}", rule.canonical));
                }
            }
            AssetKind::Asn { .. }
            | AssetKind::MobileAppId { .. }
            | AssetKind::UnsupportedManual { .. } => {}
        }
    }

    // Emit explicit `!*.{base}` and `!{base}` negations for fallback PSL/multi-tenant wildcard
    // exclusions compiled from `AssetKind::UnsupportedManual` (e.g. `*.github.io`).
    for base in ast.fallback_wildcard_exclusions() {
        neg_entries.insert(format!("*.{base}"));
        neg_entries.insert(base.to_owned());
    }

    if !pos_entries.is_empty() {
        lines.push(String::new());
        lines.push("# Authorized positive scope".to_owned());
        lines.extend(pos_entries);
    }

    if !neg_entries.is_empty() {
        lines.push(String::new());
        lines.push("# Fail-closed exclusions (evaluated before positive entries)".to_owned());
        for neg in neg_entries {
            lines.push(format!("!{neg}"));
        }
    }

    let mut allow_txt = lines.join("\n");
    allow_txt.push('\n');

    let allow_sig = match hmac_key {
        Some(key) => Some(compute_lazarus_allow_sig(allow_txt.as_bytes(), key)?),
        None => None,
    };

    Ok(LazarusExportArtifact {
        allow_txt,
        allow_sig,
        warnings,
    })
}

fn format_url_candidate(
    scheme: Option<&str>,
    host: &str,
    port: Option<u16>,
    path_prefix: &str,
) -> String {
    let sch = scheme.unwrap_or("https");
    let display_host = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    let port_str = port.map(|p| format!(":{p}")).unwrap_or_default();
    let path_str = if path_prefix == "/" {
        "/".to_owned()
    } else {
        path_prefix.to_owned()
    };
    format!("{sch}://{display_host}{port_str}{path_str}")
}

fn format_lazarus_host_port(host: &str, port: Option<u16>) -> String {
    let is_v6 = host.contains(':');
    match (is_v6, port) {
        (true, Some(p)) => format!("[{host}]:{p}"),
        (true, None) => host.to_owned(),
        (false, Some(p)) => format!("{host}:{p}"),
        (false, None) => host.to_owned(),
    }
}

/// Atomically writes `allow.txt` (and `allow.sig` if signed) into `dir` using write-fsync-rename.
///
/// # Errors
/// Returns [`ScopeGovError::Io`] on filesystem failure.
pub fn write_lazarus_scope_atomic(
    dir: &Path,
    artifact: &LazarusExportArtifact,
) -> Result<(std::path::PathBuf, Option<std::path::PathBuf>), ScopeGovError> {
    fs::create_dir_all(dir)?;
    let allow_path = dir.join("allow.txt");
    write_file_atomic(&allow_path, artifact.allow_txt.as_bytes())?;

    let sig_path = if let Some(sig) = &artifact.allow_sig {
        let p = dir.join("allow.sig");
        write_file_atomic(&p, sig.as_bytes())?;
        Some(p)
    } else {
        None
    };

    Ok((allow_path, sig_path))
}

/// Atomically writes a rendered `caplock.toml` artifact to `path` via write-fsync-rename.
///
/// # Errors
/// Returns [`ScopeGovError::Io`] on filesystem failure.
pub fn write_caplock_toml_atomic(
    path: &Path,
    artifact: &CaplockExportArtifact,
) -> Result<(), ScopeGovError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    write_file_atomic(path, artifact.toml_text.as_bytes())
}

fn write_file_atomic(target: &Path, content: &[u8]) -> Result<(), ScopeGovError> {
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("artifact");

    // Create a non-predictable O_CREAT|O_EXCL temporary file in `parent` (never follows a
    // pre-planted symlink and never collides across concurrent writers), write + fsync, then rename.
    let pid = std::process::id();
    let mut last_err = None;
    for attempt in 0..16_u64 {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0_u128, |d| d.as_nanos());
        let nonce_seed = format!("{pid}:{seq}:{nanos}:{attempt}:{file_name}");
        let nonce = &blake3_hex(nonce_seed.as_bytes())[..16];
        let tmp_path = parent.join(format!(".{file_name}.tmp.{nonce}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(mut f) => {
                let write_res = (|| -> std::io::Result<()> {
                    f.write_all(content)?;
                    f.sync_all()?;
                    drop(f);
                    fs::rename(&tmp_path, target)?;
                    Ok(())
                })();
                if let Err(err) = write_res {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(ScopeGovError::Io(err));
                }
                return Ok(());
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                last_err = Some(err);
                continue;
            }
            Err(err) => return Err(ScopeGovError::Io(err)),
        }
    }

    Err(ScopeGovError::Io(last_err.unwrap_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to allocate unique atomic temp file",
        )
    })))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn format_helpers_cover_ipv6_and_ports() {
        assert_eq!(
            format_url_candidate(Some("https"), "2606:4700::1", Some(8443), "/v2"),
            "https://[2606:4700::1]:8443/v2"
        );
        assert_eq!(
            format_url_candidate(None, "api.example.com", None, "/"),
            "https://api.example.com/"
        );
        assert_eq!(
            format_lazarus_host_port("2606:4700::1", Some(8443)),
            "[2606:4700::1]:8443"
        );
        assert_eq!(
            format_lazarus_host_port("2606:4700::1", None),
            "2606:4700::1"
        );
        assert_eq!(
            format_lazarus_host_port("api.example.com", Some(8080)),
            "api.example.com:8080"
        );
        assert_eq!(
            format_lazarus_host_port("api.example.com", None),
            "api.example.com"
        );
    }
}
