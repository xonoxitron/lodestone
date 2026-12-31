//! Offline/passive DNS record auditor for dangling-service configurations with TXT/CAA
//! ownership verification-lock suppression ([`DanglingRecordAnalyzer`]).
//!
//! Strictly read-only offline analysis over captured DNS records (`CNAME`, `TXT`, `NS`, `CAA`,
//! `A`/`AAAA`) and optional passively captured HTTP response snapshots — sends ZERO active
//! network probes and makes ZERO state modifications.

use std::collections::BTreeSet;
use std::net::IpAddr;

use lodestone_core::{blake3_hex, now_unix_secs, DeltaEvent, DeltaEventKind, TakeoverAuditResult};

/// Captured passive DNS and optional HTTP snapshot for read-only dangling-record analysis.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DnsAuditInput {
    /// Target hostname being audited.
    pub host: String,
    /// Captured CNAME chain hops (ordered from alias to terminal target).
    pub cnames: Vec<String>,
    /// Captured TXT records for `host` (and/or `_verify.<host>`).
    pub txts: Vec<String>,
    /// Captured NS delegation records for `host`.
    pub ns_records: Vec<String>,
    /// Captured CAA records for `host`.
    pub caa_records: Vec<String>,
    /// Resolved public A/AAAA IP addresses (empty if NXDOMAIN/unresolvable).
    pub resolved_ips: Vec<IpAddr>,
    /// True if DNS lookup of the terminal target returned NXDOMAIN or SERVFAIL.
    pub nxdomain_observed: bool,
    /// Optional passively captured HTTP status code for `host`.
    pub captured_http_status: Option<u16>,
    /// Optional passively captured HTTP response body for `host`.
    pub captured_http_body: Option<String>,
}

struct ProviderPattern {
    provider: &'static str,
    cname_suffixes: &'static [&'static str],
    cname_contains_with_suffix: &'static [(&'static str, &'static str)],
    unclaimed_body_markers: &'static [&'static str],
    txt_lock_markers: &'static [&'static str],
}

const PROVIDER_CATALOG: &[ProviderPattern] = &[
    ProviderPattern {
        provider: "github_pages",
        cname_suffixes: &[".github.io", ".githubusercontent.com"],
        cname_contains_with_suffix: &[],
        unclaimed_body_markers: &[
            "there isn't a github pages site here",
            "for root urls (like http://example.com/) you must provide an index.html",
        ],
        txt_lock_markers: &["github-domain-verification", "_github-pages-challenge"],
    },
    ProviderPattern {
        provider: "aws_s3",
        cname_suffixes: &[".s3.amazonaws.com"],
        cname_contains_with_suffix: &[
            (".s3.", ".amazonaws.com"),
            (".s3-", ".amazonaws.com"),
            (".s3-website-", ".amazonaws.com"),
            (".s3-website.", ".amazonaws.com"),
        ],
        unclaimed_body_markers: &["nosuchbucket", "the specified bucket does not exist"],
        txt_lock_markers: &["aws-domain-verification", "amazonses:"],
    },
    ProviderPattern {
        provider: "azure_app_service",
        cname_suffixes: &[
            ".azurewebsites.net",
            ".cloudapp.azure.com",
            ".cloudapp.net",
            ".trafficmanager.net",
            ".blob.core.windows.net",
            ".azureedge.net",
        ],
        cname_contains_with_suffix: &[],
        unclaimed_body_markers: &["404 web site not found", "error 404 - web app not found"],
        txt_lock_markers: &["asuid=", "azure-dns-verification", "ms=ms"],
    },
    ProviderPattern {
        provider: "heroku",
        cname_suffixes: &[".herokudns.com", ".herokuapp.com"],
        cname_contains_with_suffix: &[],
        unclaimed_body_markers: &["no such app", "there's nothing here, yet."],
        txt_lock_markers: &["heroku-domain-verification"],
    },
    ProviderPattern {
        provider: "fastly",
        cname_suffixes: &[".fastly.net", ".fastlylb.net"],
        cname_contains_with_suffix: &[],
        unclaimed_body_markers: &["fastly error: unknown domain"],
        txt_lock_markers: &["fastly-domain-delegation"],
    },
    ProviderPattern {
        provider: "shopify",
        cname_suffixes: &[".myshopify.com", "shops.myshopify.com"],
        cname_contains_with_suffix: &[],
        unclaimed_body_markers: &["sorry, this shop is currently unavailable"],
        txt_lock_markers: &["shopify-verification"],
    },
    ProviderPattern {
        provider: "zendesk",
        cname_suffixes: &[".zendesk.com"],
        cname_contains_with_suffix: &[],
        unclaimed_body_markers: &["help center closed", "this help center no longer exists"],
        txt_lock_markers: &["zendeskverification"],
    },
    ProviderPattern {
        provider: "netlify",
        cname_suffixes: &[".netlify.app", ".netlify.com"],
        cname_contains_with_suffix: &[],
        unclaimed_body_markers: &["not found - request id"],
        txt_lock_markers: &["netlify-verification"],
    },
    ProviderPattern {
        provider: "vercel",
        cname_suffixes: &[".vercel.app", ".vercel-dns.com", "cname.vercel-dns.com"],
        cname_contains_with_suffix: &[],
        unclaimed_body_markers: &["deployment_not_found", "the deployment could not be found"],
        txt_lock_markers: &["vercel-domain-verification", "vc-domain-verify="],
    },
];

const NS_TXT_LOCK_MARKERS: &[&str] = &[
    "aws-domain-verification",
    "azure-dns-verification",
    "cloudflare-verify=",
    "google-cloud-dns-verification=",
    "dnsmadeeasy-verification=",
];

const DANGLING_NS_PROVIDERS: &[(&str, &str)] = &[
    ("awsdns-", "aws_route53"),
    ("azure-dns.", "azure_dns"),
    ("ns.cloudflare.com", "cloudflare_dns"),
    ("googledomains.com", "google_cloud_dns"),
    ("dnsmadeeasy.com", "dnsmadeeasy"),
];

/// Offline read-only dangling DNS record auditor with TXT/CAA verification-lock suppression.
#[derive(Debug, Clone, Default)]
pub struct DanglingRecordAnalyzer;

impl DanglingRecordAnalyzer {
    /// Creates a new [`DanglingRecordAnalyzer`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Analyzes captured DNS records (`CNAME`, `TXT`, `NS`, `CAA`) for dangling-service
    /// misconfigurations.
    ///
    /// Returns `Some(TakeoverAuditResult)` when a known provider CNAME or NS delegation exhibits
    /// a dangling condition, with `protected_by_txt_or_caa = true` suppressing false positives
    /// whenever TXT ownership verification locks or CAA pins are present.
    #[must_use]
    pub fn audit(&self, input: &DnsAuditInput) -> Option<TakeoverAuditResult> {
        let host = normalize_dns(&input.host);
        if host.is_empty() {
            return None;
        }

        // 1. Evaluate ALL non-empty CNAME hops (deduping cycles) so intermediate dangling hops
        //    (e.g. `a.ex -> retired.azurewebsites.net -> waws-prod.vip.azurewebsites.vip`) and
        //    trailing empty strings are never missed.
        let mut seen_hops = BTreeSet::new();
        for raw_cname in &input.cnames {
            let cname_hop = normalize_dns(raw_cname);
            if cname_hop.is_empty() || !seen_hops.insert(cname_hop.clone()) {
                continue;
            }
            if let Some(rule) = match_cname_provider(&cname_hop) {
                let body_signature_hit = matches_unclaimed_body(
                    input.captured_http_body.as_deref(),
                    rule.unclaimed_body_markers,
                );
                let is_dangling_signal =
                    input.nxdomain_observed || input.resolved_ips.is_empty() || body_signature_hit;

                if is_dangling_signal {
                    let protected = has_provider_txt_or_deny_caa_lock(
                        &input.txts,
                        &input.caa_records,
                        rule,
                        body_signature_hit,
                    );
                    let differential_confirmed = !protected && body_signature_hit;
                    let note = if protected {
                        format!(
                            "suppressed: provider TXT ownership lock or deny-all CAA protects `{host}` -> `{cname_hop}` ({})",
                            rule.provider
                        )
                    } else if differential_confirmed {
                        format!(
                            "read-only audit flagged unprotected dangling CNAME `{host}` -> `{cname_hop}` matching `{}` unclaimed-tenant fingerprint",
                            rule.provider
                        )
                    } else {
                        format!(
                            "read-only audit flagged unprotected dangling CNAME `{host}` -> `{cname_hop}` ({}; NXDOMAIN/unresolved)",
                            rule.provider
                        )
                    };

                    return Some(TakeoverAuditResult {
                        host,
                        vector: "dangling_cname".into(),
                        provider: rule.provider.into(),
                        target_record: cname_hop,
                        protected_by_txt_or_caa: protected,
                        differential_confirmed,
                        note,
                    });
                }
            }
        }

        // 2. Evaluate NS delegations when host failed to resolve (NXDOMAIN / empty IPs).
        if input.nxdomain_observed || input.resolved_ips.is_empty() {
            for ns in &input.ns_records {
                let norm_ns = normalize_dns(ns);
                if norm_ns.is_empty() {
                    continue;
                }
                if let Some((_, provider)) = DANGLING_NS_PROVIDERS
                    .iter()
                    .find(|(marker, _)| norm_ns.contains(marker))
                {
                    let protected = has_ns_txt_or_deny_caa_lock(&input.txts, &input.caa_records);
                    let note = if protected {
                        format!(
                            "suppressed: provider DNS verification lock or deny-all CAA present for NS delegation `{host}` -> `{norm_ns}` ({provider})"
                        )
                    } else {
                        format!(
                            "read-only audit flagged unresolved NS delegation `{host}` -> `{norm_ns}` ({provider}) for operator review"
                        )
                    };
                    return Some(TakeoverAuditResult {
                        host,
                        vector: "dangling_ns".into(),
                        provider: (*provider).into(),
                        target_record: norm_ns,
                        protected_by_txt_or_caa: protected,
                        differential_confirmed: false,
                        note,
                    });
                }
            }
        }

        None
    }

    /// Runs [`Self::audit`] and emits a [`DeltaEventKind::DanglingRecordDetected`] event ONLY
    /// when the candidate is NOT suppressed by a TXT or CAA verification lock.
    #[must_use]
    pub fn audit_with_delta(
        &self,
        program_id: &str,
        input: &DnsAuditInput,
    ) -> (Option<TakeoverAuditResult>, Option<DeltaEvent>) {
        let Some(result) = self.audit(input) else {
            return (None, None);
        };
        if result.protected_by_txt_or_caa {
            return (Some(result), None);
        }

        let snapshot_hash = blake3_hex(
            format!(
                "{}|{}|{}",
                result.vector, result.provider, result.target_record
            )
            .as_bytes(),
        );
        let event_id = blake3_hex(
            format!(
                "{program_id}|dangling_record_detected|{}|{snapshot_hash}",
                result.host
            )
            .as_bytes(),
        );
        let detail = serde_json::json!({
            "vector": result.vector,
            "provider": result.provider,
            "target_record": result.target_record,
            "differential_confirmed": result.differential_confirmed,
        });
        let delta = DeltaEvent {
            event_id,
            program_id: program_id.to_owned(),
            kind: DeltaEventKind::DanglingRecordDetected,
            canonical_key: result.host.clone(),
            detail_json: detail.to_string(),
            detected_at_unix: now_unix_secs(),
        };
        (Some(result), Some(delta))
    }
}

fn normalize_dns(name: &str) -> String {
    name.trim().trim_end_matches('.').to_ascii_lowercase()
}

fn match_cname_provider(cname: &str) -> Option<&'static ProviderPattern> {
    PROVIDER_CATALOG.iter().find(|rule| {
        let suffix_hit = rule.cname_suffixes.iter().any(|suffix| {
            if suffix.starts_with('.') {
                cname.ends_with(suffix)
            } else {
                cname == *suffix || cname.ends_with(&format!(".{suffix}"))
            }
        });
        let combo_hit = rule
            .cname_contains_with_suffix
            .iter()
            .any(|(mid, suffix)| cname.contains(mid) && cname.ends_with(suffix));
        suffix_hit || combo_hit
    })
}

fn has_provider_txt_or_deny_caa_lock(
    txts: &[String],
    caas: &[String],
    rule: &ProviderPattern,
    http_body_signature_hit: bool,
) -> bool {
    // Only provider-specific TXT verification records lock ownership on that SaaS provider;
    // unrelated verification TXT records (e.g. google-site-verification=) do NOT protect S3/GitHub.
    let has_provider_txt = txts.iter().any(|txt| {
        let lower = txt.to_ascii_lowercase();
        rule.txt_lock_markers.iter().any(|m| lower.contains(m))
    });
    if has_provider_txt {
        return true;
    }
    // Only strict deny-all CAA (`0 issue ";"`) mitigates TLS issuance, and NEVER suppresses
    // an already-observed HTTP unclaimed-tenant takeover fingerprint.
    !http_body_signature_hit && has_deny_all_caa(caas)
}

fn has_ns_txt_or_deny_caa_lock(txts: &[String], caas: &[String]) -> bool {
    if has_deny_all_caa(caas) {
        return true;
    }
    txts.iter().any(|txt| {
        let lower = txt.to_ascii_lowercase();
        NS_TXT_LOCK_MARKERS.iter().any(|m| lower.contains(m))
    })
}

/// Returns `true` iff CAA records strictly forbid ALL certificate issuance (`0 issue ";"`)
/// without any permissive `issue "<ca>"` record authorizing a CA such as Let's Encrypt.
fn has_deny_all_caa(caas: &[String]) -> bool {
    let mut saw_deny_all = false;
    for caa in caas {
        let parts: Vec<&str> = caa.split_whitespace().collect();
        // Standard CAA presentation format: `<flags> <tag> "<value>"` (e.g. `0 issue ";"`)
        if parts.len() < 3 {
            continue;
        }
        let tag = parts[1].to_ascii_lowercase();
        if tag != "issue" && tag != "issuewild" {
            continue;
        }
        let raw_val = parts[2..].join(" ");
        let unquoted = raw_val.trim().trim_matches('"').trim();
        if unquoted == ";" || unquoted.is_empty() {
            if tag == "issue" {
                saw_deny_all = true;
            }
        } else if tag == "issue" {
            // Any permissive `issue "<ca>"` record allows certificate issuance.
            return false;
        }
    }
    saw_deny_all
}

fn matches_unclaimed_body(body: Option<&str>, markers: &[&str]) -> bool {
    let Some(text) = body else {
        return false;
    };
    let lower = text.to_ascii_lowercase();
    markers.iter().any(|m| lower.contains(m))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dangling_record_analyzer_suppresses_when_txt_or_caa_verification_lock_exists() {
        let analyzer = DanglingRecordAnalyzer::new();

        // Case 1: Unprotected dangling GitHub Pages CNAME with captured unclaimed body.
        let unprotected = DnsAuditInput {
            host: "docs.acme.example".into(),
            cnames: vec!["acme-retired.github.io".into()],
            txts: vec!["v=spf1 -all".into()],
            ns_records: Vec::new(),
            caa_records: Vec::new(),
            resolved_ips: Vec::new(),
            nxdomain_observed: true,
            captured_http_status: Some(404),
            captured_http_body: Some(
                "<html><body>There isn't a GitHub Pages site here.</body></html>".into(),
            ),
        };
        let (res_open, delta_open) = analyzer.audit_with_delta("h1:acme", &unprotected);
        let res_open = res_open.expect("flagged");
        assert_eq!(res_open.provider, "github_pages");
        assert_eq!(res_open.vector, "dangling_cname");
        assert!(!res_open.protected_by_txt_or_caa);
        assert!(res_open.differential_confirmed);
        let delta = delta_open.expect("delta emitted");
        assert_eq!(delta.kind, DeltaEventKind::DanglingRecordDetected);

        // Case 2: Same dangling CNAME, but protected by TXT verification lock -> suppressed!
        let mut protected_txt = unprotected.clone();
        protected_txt
            .txts
            .push("github-domain-verification=9f8e7d6c5b4a".into());
        let (res_locked, delta_locked) = analyzer.audit_with_delta("h1:acme", &protected_txt);
        let res_locked = res_locked.expect("audit record retained for transparency");
        assert!(res_locked.protected_by_txt_or_caa);
        assert!(!res_locked.differential_confirmed);
        assert!(res_locked.note.contains("suppressed"));
        assert!(
            delta_locked.is_none(),
            "TXT verification lock MUST suppress DanglingRecordDetected delta"
        );

        // Case 3: Dangling Azure CNAME protected by Azure `asuid=` TXT lock -> suppressed!
        let azure_locked = DnsAuditInput {
            host: "portal.acme.example".into(),
            cnames: vec!["acme-old-portal.azurewebsites.net".into()],
            txts: vec!["asuid=1234567890abcdef".into()],
            nxdomain_observed: true,
            ..DnsAuditInput::default()
        };
        let (res_az, delta_az) = analyzer.audit_with_delta("h1:acme", &azure_locked);
        assert!(res_az.expect("azure audit").protected_by_txt_or_caa);
        assert!(delta_az.is_none());

        // Case 4: Dangling Route53 NS delegation without TXT/CAA lock -> flagged.
        let dangling_ns = DnsAuditInput {
            host: "legacy.acme.example".into(),
            ns_records: vec!["ns-1024.awsdns-00.org".into()],
            nxdomain_observed: true,
            ..DnsAuditInput::default()
        };
        let (res_ns, delta_ns) = analyzer.audit_with_delta("h1:acme", &dangling_ns);
        let res_ns = res_ns.expect("ns audit");
        assert_eq!(res_ns.vector, "dangling_ns");
        assert_eq!(res_ns.provider, "aws_route53");
        assert!(!res_ns.protected_by_txt_or_caa);
        assert!(delta_ns.is_some());

        // Case 5: Regional S3 website CNAME matches aws_s3, whereas unrelated ELB does NOT false-positive.
        let s3_regional = DnsAuditInput {
            host: "cdn.acme.example".into(),
            cnames: vec!["retired-bucket.s3-website-us-east-1.amazonaws.com".into()],
            nxdomain_observed: true,
            ..DnsAuditInput::default()
        };
        let res_s3 = analyzer.audit(&s3_regional).expect("s3 regional");
        assert_eq!(res_s3.provider, "aws_s3");

        let aws_elb = DnsAuditInput {
            host: "lb.acme.example".into(),
            cnames: vec!["prod-alb-1234.us-east-1.elb.amazonaws.com".into()],
            nxdomain_observed: true,
            ..DnsAuditInput::default()
        };
        assert!(analyzer.audit(&aws_elb).is_none());
    }

    #[test]
    fn dangling_dns_detects_intermediate_multihop_cname_and_ignores_cycles_and_trailing_empty() {
        let analyzer = DanglingRecordAnalyzer::new();

        // Intermediate hop matches Azure App Service even though final hop is internal VIP + trailing "".
        let multihop = DnsAuditInput {
            host: "app.acme.example".into(),
            cnames: vec![
                "retired-app.azurewebsites.net".into(),
                "waws-prod-blu.vip.azurewebsites.vip".into(),
                "".into(),
            ],
            nxdomain_observed: true,
            ..DnsAuditInput::default()
        };
        let res = analyzer
            .audit(&multihop)
            .expect("intermediate hop detected");
        assert_eq!(res.provider, "azure_app_service");
        assert_eq!(res.target_record, "retired-app.azurewebsites.net");
        assert!(!res.protected_by_txt_or_caa);

        // Cyclic CNAME chain terminates cleanly without infinite loop.
        let cyclic = DnsAuditInput {
            host: "loop.acme.example".into(),
            cnames: vec![
                "a.acme.example".into(),
                "b.acme.example".into(),
                "a.acme.example".into(),
                "dead.herokuapp.com".into(),
            ],
            nxdomain_observed: true,
            ..DnsAuditInput::default()
        };
        let res_cyc = analyzer.audit(&cyclic).expect("cyclic chain");
        assert_eq!(res_cyc.provider, "heroku");
    }

    #[test]
    fn dangling_dns_permissive_caa_and_unrelated_txt_never_suppress_takeovers() {
        let analyzer = DanglingRecordAnalyzer::new();

        // 1. Permissive `0 issue "letsencrypt.org"` MUST NOT suppress GitHub Pages / Vercel / Netlify!
        let permissive_caa = DnsAuditInput {
            host: "docs.acme.example".into(),
            cnames: vec!["retired.github.io".into()],
            caa_records: vec![r#"0 issue "letsencrypt.org""#.into()],
            nxdomain_observed: true,
            captured_http_body: Some("There isn't a GitHub Pages site here.".into()),
            ..DnsAuditInput::default()
        };
        let (res_caa, delta_caa) = analyzer.audit_with_delta("h1:acme", &permissive_caa);
        let res_caa = res_caa.expect("flagged");
        assert!(!res_caa.protected_by_txt_or_caa);
        assert!(res_caa.differential_confirmed);
        assert!(delta_caa.is_some());

        // 2. Unrelated `google-site-verification=` and `atlassian-domain-verification=` TXT records
        //    MUST NOT suppress an unprotected GitHub Pages or S3 takeover!
        let unrelated_txt = DnsAuditInput {
            host: "assets.acme.example".into(),
            cnames: vec!["retired-bucket.s3.amazonaws.com".into()],
            txts: vec![
                "google-site-verification=1234567890".into(),
                "atlassian-domain-verification=abcdef".into(),
            ],
            nxdomain_observed: true,
            ..DnsAuditInput::default()
        };
        let (res_txt, delta_txt) = analyzer.audit_with_delta("h1:acme", &unrelated_txt);
        assert!(!res_txt.expect("s3 flagged").protected_by_txt_or_caa);
        assert!(delta_txt.is_some());

        // 3. Strict deny-all CAA `0 issue ";"` mitigates TLS-only NXDOMAIN (no HTTP takeover body),
        //    but does NOT suppress an active confirmed HTTP unclaimed-tenant body, and mixed
        //    `0 issue ";"` + `0 issue "letsencrypt.org"` does NOT suppress!
        let deny_all_nx = DnsAuditInput {
            host: "tls-only.acme.example".into(),
            cnames: vec!["retired.netlify.app".into()],
            caa_records: vec![r#"0 issue ";""#.into()],
            nxdomain_observed: true,
            ..DnsAuditInput::default()
        };
        let (res_deny_nx, delta_deny_nx) = analyzer.audit_with_delta("h1:acme", &deny_all_nx);
        assert!(res_deny_nx.expect("audit").protected_by_txt_or_caa);
        assert!(delta_deny_nx.is_none());

        let mut deny_all_http = deny_all_nx.clone();
        deny_all_http.captured_http_body = Some("Not Found - Request ID: abc".into());
        let (res_deny_http, delta_deny_http) = analyzer.audit_with_delta("h1:acme", &deny_all_http);
        assert!(
            !res_deny_http
                .expect("http takeover")
                .protected_by_txt_or_caa
        );
        assert!(delta_deny_http.is_some());

        let mut mixed_caa = deny_all_nx;
        mixed_caa
            .caa_records
            .push(r#"0 issue "letsencrypt.org""#.into());
        assert!(
            !analyzer
                .audit(&mixed_caa)
                .expect("mixed")
                .protected_by_txt_or_caa
        );

        // 4. Empty host & healthy resolved host return None.
        assert!(analyzer.audit(&DnsAuditInput::default()).is_none());
        let healthy = DnsAuditInput {
            host: "live.acme.example".into(),
            cnames: vec!["active.vercel.app".into()],
            resolved_ips: vec!["93.184.216.34".parse().expect("ip")],
            nxdomain_observed: false,
            ..DnsAuditInput::default()
        };
        assert!(analyzer.audit(&healthy).is_none());
    }

    #[test]
    fn dangling_dns_covers_all_saas_and_ns_providers_and_provider_specific_txt_locks() {
        let analyzer = DanglingRecordAnalyzer::new();
        let cases = [
            (
                "shop.acme.example",
                "old.myshopify.com",
                "shopify",
                "shopify-verification=abc",
            ),
            (
                "help.acme.example",
                "old.zendesk.com",
                "zendesk",
                "zendeskverification=abc",
            ),
            (
                "edge.acme.example",
                "old.fastly.net",
                "fastly",
                "fastly-domain-delegation=abc",
            ),
            (
                "web.acme.example",
                "cname.vercel-dns.com",
                "vercel",
                "vc-domain-verify=abc",
            ),
        ];
        for (host, cname, provider, lock_txt) in cases {
            let open = DnsAuditInput {
                host: host.into(),
                cnames: vec![cname.into()],
                nxdomain_observed: true,
                ..DnsAuditInput::default()
            };
            let (r_open, d_open) = analyzer.audit_with_delta("h1:acme", &open);
            let r_open = r_open.expect("flagged");
            assert_eq!(r_open.provider, provider);
            assert!(!r_open.protected_by_txt_or_caa);
            assert!(d_open.is_some());

            let mut locked = open;
            locked.txts.push(lock_txt.into());
            let (r_locked, d_locked) = analyzer.audit_with_delta("h1:acme", &locked);
            assert!(r_locked.expect("locked").protected_by_txt_or_caa);
            assert!(d_locked.is_none());
        }

        // Cloudflare NS flagged when unprotected, suppressed when provider DNS TXT lock present.
        let cf_ns = DnsAuditInput {
            host: "sub.acme.example".into(),
            ns_records: vec!["lara.ns.cloudflare.com".into()],
            nxdomain_observed: true,
            ..DnsAuditInput::default()
        };
        let (r_cf, d_cf) = analyzer.audit_with_delta("h1:acme", &cf_ns);
        assert_eq!(r_cf.expect("cf").provider, "cloudflare_dns");
        assert!(d_cf.is_some());

        let mut cf_locked = cf_ns;
        cf_locked.txts.push("cloudflare-verify=12345".into());
        let (r_cf_lock, d_cf_lock) = analyzer.audit_with_delta("h1:acme", &cf_locked);
        assert!(r_cf_lock.expect("cf lock").protected_by_txt_or_caa);
        assert!(d_cf_lock.is_none());
    }

    proptest::proptest! {
        #[test]
        fn prop_dangling_record_analyzer_never_panics_and_suppression_blocks_deltas(
            host in "[a-z0-9.-]{0,40}",
            cnames in proptest::collection::vec("[a-z0-9.-]{0,48}", 0..5),
            txts in proptest::collection::vec(".{0,48}", 0..4),
            ns_records in proptest::collection::vec("[a-z0-9.-]{0,48}", 0..3),
            caa_records in proptest::collection::vec(".{0,48}", 0..3),
            nxdomain_observed in proptest::bool::ANY,
            body in proptest::option::of(".{0,96}"),
        ) {
            let analyzer = DanglingRecordAnalyzer::new();
            let input = DnsAuditInput {
                host,
                cnames,
                txts,
                ns_records,
                caa_records,
                resolved_ips: Vec::new(),
                nxdomain_observed,
                captured_http_status: None,
                captured_http_body: body,
            };
            let (res, delta) = analyzer.audit_with_delta("h1:prop", &input);
            match (res, delta) {
                (None, None) => {}
                (Some(r), Some(d)) => {
                    proptest::prop_assert!(!r.protected_by_txt_or_caa);
                    proptest::prop_assert_eq!(d.kind, DeltaEventKind::DanglingRecordDetected);
                    proptest::prop_assert_eq!(d.canonical_key, r.host);
                }
                (Some(r), None) => {
                    proptest::prop_assert!(r.protected_by_txt_or_caa);
                    proptest::prop_assert!(!r.differential_confirmed);
                }
                (None, Some(_)) => {
                    proptest::prop_assert!(false, "delta emitted without audit result");
                }
            }
        }
    }
}
