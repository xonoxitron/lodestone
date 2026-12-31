//! Offline `aho-corasick` prefiltered passive secret-hygiene & cloud-bucket-reference
//! excavator ([`PassiveExcavator`]).
//!
//! Operates strictly offline over already-captured text/HTML/JS/JSON snapshots with zero
//! active network probing. Every detected credential candidate is immediately masked and
//! verified against [`SecretRedactor`] so raw tokens are NEVER stored in emitted
//! [`ExcavatedArtifact`] records.

use std::collections::BTreeSet;
use std::net::IpAddr;
use std::sync::OnceLock;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use lodestone_core::{
    blake3_hex, is_hard_blocked_hostname, is_hard_blocked_ip, is_hard_blocked_ipv4,
    parse_ambiguous_ipv4_literal, ExcavatedArtifact, SecretRedactor,
};
use regex::Regex;
use url::{Host, Url};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
enum PrefilterCategory {
    AwsKey = 0,
    GitToken = 1,
    StripeKey = 2,
    SlackToken = 3,
    GcpKey = 4,
    JwtToken = 5,
    AiKey = 6,
    PrivateKeyPem = 7,
    AwsS3 = 8,
    GcpGcs = 9,
    AzureBlob = 10,
    CloudflareR2 = 11,
    Firebase = 12,
}

const NUM_CATEGORIES: usize = 13;

/// Hard per-page cap on excavated artifacts (secrets, cloud storage refs, and affiliate hosts)
/// to bound memory and downstream storage churn on huge/adversarial snapshots.
pub const MAX_EXCAVATED_ARTIFACTS_PER_PAGE: usize = 1_024;

const PEM_BEGIN_MARKER: &str = "-----BEGIN ";
const PEM_END_MARKER: &str = "-----END ";
const PEM_PRIVATE_KEY_SUFFIX: &str = "PRIVATE KEY";
const PEM_DASHES: &str = "-----";
const MAX_PEM_LABEL_BYTES: usize = 64;
const MAX_PEM_BODY_BYTES: usize = 8_192;
const MAX_PEM_FOOTER_BYTES: usize = PEM_END_MARKER.len() + MAX_PEM_LABEL_BYTES + PEM_DASHES.len();

struct PrefilterIndex {
    /// Case-sensitive Aho-Corasick for secret prefixes (avoids false triggers on lowercase
    /// words like `asia`/`akia`/`eyj` inside minified JS bundles).
    secret_ac: Option<AhoCorasick>,
    secret_categories: Vec<PrefilterCategory>,
    /// Case-insensitive Aho-Corasick for cloud storage endpoints (domains/buckets).
    cloud_ac: Option<AhoCorasick>,
    cloud_categories: Vec<PrefilterCategory>,
    /// Case-insensitive Aho-Corasick for URL schemes in affiliate extraction.
    url_ac: Option<AhoCorasick>,
}

fn prefilter_index() -> &'static PrefilterIndex {
    static INDEX: OnceLock<PrefilterIndex> = OnceLock::new();
    INDEX.get_or_init(|| {
        let secret_entries: &[(&str, PrefilterCategory)] = &[
            ("AKIA", PrefilterCategory::AwsKey),
            ("ASIA", PrefilterCategory::AwsKey),
            ("AGPA", PrefilterCategory::AwsKey),
            ("AIDA", PrefilterCategory::AwsKey),
            ("AROA", PrefilterCategory::AwsKey),
            ("AIPA", PrefilterCategory::AwsKey),
            ("ANPA", PrefilterCategory::AwsKey),
            ("ANVA", PrefilterCategory::AwsKey),
            ("ghp_", PrefilterCategory::GitToken),
            ("gho_", PrefilterCategory::GitToken),
            ("ghu_", PrefilterCategory::GitToken),
            ("ghs_", PrefilterCategory::GitToken),
            ("ghr_", PrefilterCategory::GitToken),
            ("github_pat_", PrefilterCategory::GitToken),
            ("glpat-", PrefilterCategory::GitToken),
            ("sk_live_", PrefilterCategory::StripeKey),
            ("rk_live_", PrefilterCategory::StripeKey),
            ("xoxb-", PrefilterCategory::SlackToken),
            ("xoxa-", PrefilterCategory::SlackToken),
            ("xoxp-", PrefilterCategory::SlackToken),
            ("xoxr-", PrefilterCategory::SlackToken),
            ("xoxs-", PrefilterCategory::SlackToken),
            ("AIza", PrefilterCategory::GcpKey),
            ("eyJ", PrefilterCategory::JwtToken),
            ("sk-", PrefilterCategory::AiKey),
            ("hf_", PrefilterCategory::AiKey),
            ("gsk_", PrefilterCategory::AiKey),
            ("-----BEGIN ", PrefilterCategory::PrivateKeyPem),
        ];
        let cloud_entries: &[(&str, PrefilterCategory)] = &[
            (".s3.amazonaws.com", PrefilterCategory::AwsS3),
            (".s3-", PrefilterCategory::AwsS3),
            ("s3.amazonaws.com/", PrefilterCategory::AwsS3),
            ("s3.", PrefilterCategory::AwsS3),
            ("s3-", PrefilterCategory::AwsS3),
            ("storage.googleapis.com", PrefilterCategory::GcpGcs),
            (".blob.core.windows.net", PrefilterCategory::AzureBlob),
            (".r2.cloudflarestorage.com", PrefilterCategory::CloudflareR2),
            (".r2.dev", PrefilterCategory::CloudflareR2),
            (".firebaseio.com", PrefilterCategory::Firebase),
            (".firebasestorage.app", PrefilterCategory::Firebase),
        ];

        let secret_patterns: Vec<&str> = secret_entries.iter().map(|(p, _)| *p).collect();
        let secret_categories: Vec<PrefilterCategory> =
            secret_entries.iter().map(|(_, c)| *c).collect();
        let secret_ac = AhoCorasickBuilder::new()
            .ascii_case_insensitive(false)
            .build(&secret_patterns)
            .ok();

        let cloud_patterns: Vec<&str> = cloud_entries.iter().map(|(p, _)| *p).collect();
        let cloud_categories: Vec<PrefilterCategory> =
            cloud_entries.iter().map(|(_, c)| *c).collect();
        let cloud_ac = AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(&cloud_patterns)
            .ok();

        let url_ac = AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(["http://", "https://"])
            .ok();

        PrefilterIndex {
            secret_ac,
            secret_categories,
            cloud_ac,
            cloud_categories,
            url_ac,
        }
    })
}

struct CompiledExtractors {
    aws_key: Option<Regex>,
    git_token: Option<Regex>,
    stripe_key: Option<Regex>,
    slack_token: Option<Regex>,
    gcp_key: Option<Regex>,
    jwt_token: Option<Regex>,
    ai_key: Option<Regex>,
    aws_s3: Option<Regex>,
    gcp_gcs: Option<Regex>,
    azure_blob: Option<Regex>,
    cloudflare_r2: Option<Regex>,
    firebase: Option<Regex>,
    url_candidate: Option<Regex>,
}

fn extractors() -> &'static CompiledExtractors {
    static EXT: OnceLock<CompiledExtractors> = OnceLock::new();
    EXT.get_or_init(|| CompiledExtractors {
        aws_key: Regex::new(r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA)[A-Z0-9]{16}\b").ok(),
        git_token: Regex::new(
            r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{22,}\b|\bglpat-[A-Za-z0-9_-]{20,}\b",
        )
        .ok(),
        stripe_key: Regex::new(r"\b(?:sk|rk)_live_[A-Za-z0-9]{16,}\b").ok(),
        slack_token: Regex::new(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b").ok(),
        gcp_key: Regex::new(r"\bAIza[0-9A-Za-z_-]{35}\b").ok(),
        jwt_token: Regex::new(
            r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
        )
        .ok(),
        ai_key: Regex::new(
            r"\bsk-(?:proj-|svcacct-|ant-api\d{2}-)?[A-Za-z0-9_-]{24,}\b|\bhf_[A-Za-z0-9]{24,}\b|\bgsk_[A-Za-z0-9]{24,}\b",
        )
        .ok(),
        aws_s3: Regex::new(
            r"(?i)\b([a-z0-9][a-z0-9.-]{1,61}[a-z0-9]\.s3(?:[.-][a-z0-9-]+)?\.amazonaws\.com|s3(?:[.-][a-z0-9-]+)?\.amazonaws\.com/[a-z0-9][a-z0-9.-]{1,61}[a-z0-9])\b",
        )
        .ok(),
        gcp_gcs: Regex::new(
            r"(?i)\b([a-z0-9][a-z0-9._-]{1,61}[a-z0-9]\.storage\.googleapis\.com|storage\.googleapis\.com/[a-z0-9][a-z0-9._-]{1,61}[a-z0-9])\b",
        )
        .ok(),
        azure_blob: Regex::new(r"(?i)\b([a-z0-9]{3,24}\.blob\.core\.windows\.net)\b").ok(),
        cloudflare_r2: Regex::new(
            r"(?i)\b([a-z0-9][a-z0-9-]{1,61}[a-z0-9]\.(?:r2\.cloudflarestorage\.com|r2\.dev))\b",
        )
        .ok(),
        firebase: Regex::new(
            r"(?i)\b([a-z0-9][a-z0-9-]{1,61}[a-z0-9]\.(?:firebaseio\.com|firebasestorage\.app))\b",
        )
        .ok(),
        url_candidate: Regex::new(r#"(?i)https?://[^\s"'<>()\\]+"#).ok(),
    })
}

fn floor_char_boundary_idx(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Validates `[A-Z0-9 ]*PRIVATE KEY-----` immediately following `-----BEGIN ` or `-----END `.
/// Returns the byte offset immediately after the closing `-----` inside `s`.
fn match_pem_private_key_label_end(s: &str, after_marker: usize) -> Option<usize> {
    let tail = s.get(after_marker..)?;
    let bytes = tail.as_bytes();
    let mut label_len = 0_usize;
    while label_len < bytes.len() && label_len <= MAX_PEM_LABEL_BYTES {
        let b = bytes[label_len];
        if b.is_ascii_uppercase() || b.is_ascii_digit() || b == b' ' {
            label_len += 1;
        } else {
            break;
        }
    }
    if label_len > MAX_PEM_LABEL_BYTES {
        return None;
    }
    let label = tail.get(..label_len)?;
    if !label.ends_with(PEM_PRIVATE_KEY_SUFFIX) {
        return None;
    }
    let after_label = tail.get(label_len..)?;
    if !after_label.starts_with(PEM_DASHES) {
        return None;
    }
    Some(after_marker + label_len + PEM_DASHES.len())
}

/// Strictly `O(N)` non-backtracking PEM private key scanner.
/// Eliminates NFA catastrophic backtracking on adversarial snapshots containing tens of thousands
/// of unclosed `-----BEGIN ... PRIVATE KEY-----` markers.
fn scan_pem_private_keys(slice: &str, max_hits: usize) -> Vec<&str> {
    if max_hits == 0 || !slice.contains(PEM_END_MARKER) {
        return Vec::new();
    }
    let mut hits = Vec::new();
    let mut cursor = 0_usize;

    while cursor < slice.len() && hits.len() < max_hits {
        let Some(rel_begin) = slice.get(cursor..).and_then(|s| s.find(PEM_BEGIN_MARKER)) else {
            break;
        };
        let begin_pos = cursor + rel_begin;
        let after_begin = begin_pos + PEM_BEGIN_MARKER.len();
        let Some(body_start) = match_pem_private_key_label_end(slice, after_begin) else {
            cursor = after_begin;
            continue;
        };

        let window_end = floor_char_boundary_idx(
            slice,
            body_start
                .saturating_add(MAX_PEM_BODY_BYTES)
                .saturating_add(MAX_PEM_FOOTER_BYTES),
        );
        let window = slice.get(body_start..window_end).unwrap_or("");
        let next_begin = window.find(PEM_BEGIN_MARKER).map(|p| body_start + p);
        let search_limit = next_begin.unwrap_or(window_end);

        let mut scan_pos = body_start;
        let mut matched_end: Option<usize> = None;
        while scan_pos < search_limit {
            let Some(rel_end) = slice
                .get(scan_pos..search_limit)
                .and_then(|s| s.find(PEM_END_MARKER))
            else {
                break;
            };
            let end_marker_pos = scan_pos + rel_end;
            let body_len = end_marker_pos.saturating_sub(body_start);
            if body_len > MAX_PEM_BODY_BYTES {
                break;
            }
            if body_len >= 1 {
                let after_end = end_marker_pos + PEM_END_MARKER.len();
                if let Some(full_end) = match_pem_private_key_label_end(slice, after_end) {
                    matched_end = Some(full_end);
                    break;
                }
            }
            scan_pos = end_marker_pos + PEM_END_MARKER.len();
        }

        if let Some(full_end) = matched_end {
            if let Some(pem) = slice.get(begin_pos..full_end) {
                hits.push(pem);
            }
            cursor = full_end;
        } else if let Some(nb) = next_begin {
            cursor = nb;
        } else if window_end >= slice.len() {
            break;
        } else {
            // Retain a small overlap so a `-----BEGIN ` marker straddling `window_end` is never missed.
            cursor = floor_char_boundary_idx(
                slice,
                window_end.saturating_sub(PEM_BEGIN_MARKER.len()),
            )
            .max(body_start);
        }
    }

    hits
}

/// Offline `aho-corasick` prefiltered secret-hygiene and cloud-bucket extractor.
#[derive(Debug, Clone, Default)]
pub struct PassiveExcavator {
    redactor: SecretRedactor,
}

impl PassiveExcavator {
    /// Creates a new [`PassiveExcavator`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            redactor: SecretRedactor::new(),
        }
    }

    /// Scans a captured text/JS/HTML/JSON snapshot strictly offline using split case-sensitive
    /// and case-insensitive `aho-corasick` literal prefilters with first-match offset slicing,
    /// returning deduplicated, strictly redacted [`ExcavatedArtifact`] items.
    #[must_use]
    pub fn excavate(&self, source_url: &str, snapshot: &str) -> Vec<ExcavatedArtifact> {
        let safe_source_url = self.redactor.scrub(source_url);
        self.excavate_with_safe_url(&safe_source_url, snapshot)
    }

    fn excavate_with_safe_url(
        &self,
        safe_source_url: &str,
        snapshot: &str,
    ) -> Vec<ExcavatedArtifact> {
        let idx = prefilter_index();
        let mut first_offsets: [Option<usize>; NUM_CATEGORIES] = [None; NUM_CATEGORIES];

        if let Some(ac) = &idx.secret_ac {
            for mat in ac.find_iter(snapshot) {
                let cat = idx.secret_categories[mat.pattern().as_usize()] as usize;
                if first_offsets[cat].is_none() {
                    first_offsets[cat] = Some(mat.start());
                }
            }
        }
        if let Some(ac) = &idx.cloud_ac {
            for mat in ac.find_iter(snapshot) {
                let cat = idx.cloud_categories[mat.pattern().as_usize()] as usize;
                if first_offsets[cat].is_none() {
                    first_offsets[cat] = Some(mat.start());
                }
            }
        }

        let ex = extractors();
        let mut artifacts = Vec::new();
        let mut seen_secrets = BTreeSet::new();
        let mut seen_buckets = BTreeSet::new();

        let mut collect_secret = |cat: PrefilterCategory, rule_name: &str, re: Option<&Regex>| {
            if artifacts.len() >= MAX_EXCAVATED_ARTIFACTS_PER_PAGE {
                return;
            }
            let (Some(offset), Some(re)) = (first_offsets[cat as usize], re) else {
                return;
            };
            // Secret markers match at the start of the token; step back 1 char so `\b` anchor
            // sees the preceding delimiter cleanly.
            let start = floor_char_boundary_idx(snapshot, offset.saturating_sub(4));
            let slice = &snapshot[start..];
            for mat in re.find_iter(slice) {
                if artifacts.len() >= MAX_EXCAVATED_ARTIFACTS_PER_PAGE {
                    break;
                }
                let raw_tok = mat.as_str();
                let token_blake3 = blake3_hex(raw_tok.as_bytes());
                if !seen_secrets.insert((rule_name.to_owned(), token_blake3.clone())) {
                    continue;
                }
                let masked_preview = self.make_redacted_preview(raw_tok);
                artifacts.push(ExcavatedArtifact::RedactedSecretCandidate {
                    rule_name: rule_name.to_owned(),
                    masked_preview,
                    token_blake3,
                    source_url: safe_source_url.to_owned(),
                });
            }
        };

        collect_secret(
            PrefilterCategory::AwsKey,
            "aws_access_key",
            ex.aws_key.as_ref(),
        );
        collect_secret(
            PrefilterCategory::GitToken,
            "git_token",
            ex.git_token.as_ref(),
        );
        collect_secret(
            PrefilterCategory::StripeKey,
            "stripe_live_key",
            ex.stripe_key.as_ref(),
        );
        collect_secret(
            PrefilterCategory::SlackToken,
            "slack_token",
            ex.slack_token.as_ref(),
        );
        collect_secret(
            PrefilterCategory::GcpKey,
            "gcp_api_key",
            ex.gcp_key.as_ref(),
        );
        collect_secret(
            PrefilterCategory::JwtToken,
            "jwt_token",
            ex.jwt_token.as_ref(),
        );
        collect_secret(
            PrefilterCategory::AiKey,
            "ai_api_key",
            ex.ai_key.as_ref(),
        );

        if artifacts.len() < MAX_EXCAVATED_ARTIFACTS_PER_PAGE {
            if let Some(offset) = first_offsets[PrefilterCategory::PrivateKeyPem as usize] {
                let start = floor_char_boundary_idx(snapshot, offset);
                let remaining = MAX_EXCAVATED_ARTIFACTS_PER_PAGE - artifacts.len();
                for raw_pem in scan_pem_private_keys(&snapshot[start..], remaining) {
                    if artifacts.len() >= MAX_EXCAVATED_ARTIFACTS_PER_PAGE {
                        break;
                    }
                    let token_blake3 = blake3_hex(raw_pem.as_bytes());
                    if !seen_secrets.insert(("private_key_pem".to_owned(), token_blake3.clone())) {
                        continue;
                    }
                    artifacts.push(ExcavatedArtifact::RedactedSecretCandidate {
                        rule_name: "private_key_pem".to_owned(),
                        masked_preview: "[REDACTED_PRIVATE_KEY]".to_owned(),
                        token_blake3,
                        source_url: safe_source_url.to_owned(),
                    });
                }
            }
        }

        let mut collect_bucket = |cat: PrefilterCategory, provider: &str, re: Option<&Regex>| {
            if artifacts.len() >= MAX_EXCAVATED_ARTIFACTS_PER_PAGE {
                return;
            }
            let (Some(offset), Some(re)) = (first_offsets[cat as usize], re) else {
                return;
            };
            // Bucket hostnames can have up to 63 chars before markers like `.s3.amazonaws.com`.
            let start = floor_char_boundary_idx(snapshot, offset.saturating_sub(128));
            let slice = &snapshot[start..];
            for cap in re.captures_iter(slice) {
                if artifacts.len() >= MAX_EXCAVATED_ARTIFACTS_PER_PAGE {
                    break;
                }
                let Some(m) = cap.get(1) else {
                    continue;
                };
                let reference = m.as_str().to_ascii_lowercase();
                if seen_buckets.insert((provider.to_owned(), reference.clone())) {
                    artifacts.push(ExcavatedArtifact::CloudStorageRef {
                        provider: provider.to_owned(),
                        reference,
                        source_url: safe_source_url.to_owned(),
                    });
                }
            }
        };

        collect_bucket(PrefilterCategory::AwsS3, "aws_s3", ex.aws_s3.as_ref());
        collect_bucket(PrefilterCategory::GcpGcs, "gcp_gcs", ex.gcp_gcs.as_ref());
        collect_bucket(
            PrefilterCategory::AzureBlob,
            "azure_blob",
            ex.azure_blob.as_ref(),
        );
        collect_bucket(
            PrefilterCategory::CloudflareR2,
            "cloudflare_r2",
            ex.cloudflare_r2.as_ref(),
        );
        collect_bucket(
            PrefilterCategory::Firebase,
            "firebase",
            ex.firebase.as_ref(),
        );

        artifacts
    }

    /// Runs [`Self::excavate`] and also extracts passive affiliate host references (`scope_distance = 1`),
    /// properly parsing `userinfo@host` URLs and filtering out `primary_host`, literal
    /// private/loopback/IMDS IPs, and hard-blocked infrastructure hostnames.
    #[must_use]
    pub fn excavate_with_affiliates(
        &self,
        source_url: &str,
        primary_host: &str,
        snapshot: &str,
    ) -> Vec<ExcavatedArtifact> {
        let safe_source_url = self.redactor.scrub(source_url);
        let mut artifacts = self.excavate_with_safe_url(&safe_source_url, snapshot);
        if artifacts.len() >= MAX_EXCAVATED_ARTIFACTS_PER_PAGE {
            return artifacts;
        }
        let idx = prefilter_index();
        let Some(first_url_match) = idx.url_ac.as_ref().and_then(|ac| ac.find(snapshot)) else {
            return artifacts;
        };
        let Some(url_re) = extractors().url_candidate.as_ref() else {
            return artifacts;
        };

        let norm_primary = primary_host
            .trim()
            .trim_end_matches('.')
            .to_ascii_lowercase();
        let mut seen_hosts = BTreeSet::new();
        let slice = &snapshot[first_url_match.start()..];

        for mat in url_re.find_iter(slice) {
            if artifacts.len() >= MAX_EXCAVATED_ARTIFACTS_PER_PAGE {
                break;
            }
            let trimmed_url = mat.as_str().trim_end_matches([',', ';', '.', ']', '}']);
            let Ok(parsed) = Url::parse(trimmed_url) else {
                continue;
            };
            let host = match parsed.host() {
                Some(Host::Domain(d)) => {
                    let norm = d.trim_end_matches('.').to_ascii_lowercase();
                    if norm.is_empty() || !norm.contains('.') {
                        continue;
                    }
                    if let Some(v4) = parse_ambiguous_ipv4_literal(&norm) {
                        if is_hard_blocked_ipv4(v4, false).is_some() {
                            continue;
                        }
                    }
                    if is_hard_blocked_hostname(&norm, false) {
                        continue;
                    }
                    norm
                }
                Some(Host::Ipv4(v4)) => {
                    if is_hard_blocked_ip(IpAddr::V4(v4), false).is_some() {
                        continue;
                    }
                    v4.to_string()
                }
                Some(Host::Ipv6(v6)) => {
                    if is_hard_blocked_ip(IpAddr::V6(v6), false).is_some() {
                        continue;
                    }
                    v6.to_string()
                }
                None => continue,
            };

            if host == norm_primary {
                continue;
            }
            if seen_hosts.insert(host.clone()) {
                artifacts.push(ExcavatedArtifact::AffiliateHost {
                    host,
                    source_url: safe_source_url.clone(),
                });
            }
        }
        artifacts
    }

    /// Scrubs all recognized secrets from a raw snapshot using [`SecretRedactor`].
    #[must_use]
    pub fn scrub_snapshot(&self, snapshot: &str) -> (String, usize) {
        self.redactor.redact_str(snapshot)
    }

    fn make_redacted_preview(&self, raw_tok: &str) -> String {
        let char_count = raw_tok.chars().count();
        let preview = if char_count >= 12 {
            let prefix: String = raw_tok.chars().take(4).collect();
            let suffix: String = raw_tok
                .chars()
                .rev()
                .take(4)
                .collect::<Vec<char>>()
                .into_iter()
                .rev()
                .collect();
            format!("{prefix}...{suffix}")
        } else {
            let (scrubbed, count) = self.redactor.redact_str(raw_tok);
            if count > 0 {
                scrubbed
            } else {
                "[REDACTED]".to_owned()
            }
        };
        // Defense-in-depth: ensure the final masked preview never triggers SecretRedactor.
        self.redactor.scrub(&preview)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passive_excavator_prefilters_extracts_and_strictly_redacts_secrets_and_buckets() {
        let aws_secret = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let stripe_secret = ["sk", "live", "51AbCdEfGhIjKlMnOpQrStUv"].join("_");
        let github_secret = ["ghp", "1234567890abcdefghij1234567890abcd"].join("_");
        let jwt_secret = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c";
        let js_bundle = format!(
            r#"
            window.__CONFIG = {{
                awsKey: "{aws_secret}",
                stripe: "{stripe_secret}",
                gh: "{github_secret}",
                token: "{jwt_secret}",
                assetsBucket: "https://acme-prod-assets.s3.amazonaws.com/logo.png",
                backupBlob: "https://acmebackups01.blob.core.windows.net/exports",
                gcsBucket: "https://storage.googleapis.com/acme-public-reports/q4.pdf",
                partnerUrl: "https://status.partner-cdn.example/health"
            }};
            "#
        );

        let excavator = PassiveExcavator::new();
        let found = excavator.excavate_with_affiliates(
            "https://app.acme.test/static/app.js",
            "app.acme.test",
            &js_bundle,
        );

        let serialized = serde_json::to_string(&found).expect("serialize");
        // ZERO raw secret tokens may ever appear in excavated output!
        assert!(!serialized.contains(&aws_secret));
        assert!(!serialized.contains(&stripe_secret));
        assert!(!serialized.contains(&github_secret));
        assert!(!serialized.contains(jwt_secret));

        // Verify expected secret rules & masked previews.
        let aws_hit = found.iter().find_map(|a| match a {
            ExcavatedArtifact::RedactedSecretCandidate {
                rule_name,
                masked_preview,
                token_blake3,
                ..
            } if rule_name == "aws_access_key" => Some((masked_preview, token_blake3)),
            _ => None,
        });
        let (preview, hash) = aws_hit.expect("aws hit");
        assert_eq!(preview, "AKIA...MPLE");
        assert_eq!(hash, &blake3_hex(aws_secret.as_bytes()));

        // Verify cloud buckets extracted.
        assert!(found.iter().any(|a| matches!(
            a,
            ExcavatedArtifact::CloudStorageRef { provider, reference, .. }
            if provider == "aws_s3" && reference == "acme-prod-assets.s3.amazonaws.com"
        )));
        assert!(found.iter().any(|a| matches!(
            a,
            ExcavatedArtifact::CloudStorageRef { provider, reference, .. }
            if provider == "azure_blob" && reference == "acmebackups01.blob.core.windows.net"
        )));
        assert!(found.iter().any(|a| matches!(
            a,
            ExcavatedArtifact::CloudStorageRef { provider, reference, .. }
            if provider == "gcp_gcs" && reference == "storage.googleapis.com/acme-public-reports"
        )));
        assert!(found.iter().any(|a| matches!(
            a,
            ExcavatedArtifact::AffiliateHost { host, .. }
            if host == "status.partner-cdn.example"
        )));

        // Verify clean snapshot yields zero artifacts.
        let clean = excavator.excavate("https://app.acme.test/", "<html><body>Hello</body></html>");
        assert!(clean.is_empty());

        // Verify PEM private key & credential-in-URL are strictly redacted.
        let pem_hdr = ["-----BEGIN", "RSA", "PRIVATE KEY-----"].join(" ");
        let pem_ftr = ["-----END", "RSA", "PRIVATE KEY-----"].join(" ");
        let pem_secret = format!("{pem_hdr}\nMIIEowIBAAKCAQEA1234567890\n{pem_ftr}");
        let pem_hits = excavator.excavate(
            "https://admin:topsecret@app.acme.test/debug.txt",
            &pem_secret,
        );
        assert_eq!(pem_hits.len(), 1);
        let pem_json = serde_json::to_string(&pem_hits).expect("json");
        assert!(!pem_json.contains("MIIEowIBAAKCAQEA"));
        assert!(!pem_json.contains("topsecret"));
        assert!(pem_json.contains("[REDACTED_PRIVATE_KEY]"));
    }

    #[test]
    fn excavator_drops_private_ips_parses_userinfo_affiliates_and_catches_legacy_openai_and_regional_s3(
    ) {
        let legacy_openai = ["sk", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"].join("-");
        let snapshot = format!(
            r#"
            const legacy = "{legacy_openai}";
            const s3a = "https://s3.us-west-2.amazonaws.com/acme-regional-bucket/data.json";
            const s3b = "https://s3-eu-west-1.amazonaws.com/acme-legacy-region/dump.csv";
            const r2 = "https://pub-12345.r2.dev/bundle.js";
            const fb = "https://acme-prod.firebaseio.com/users.json";
            const internal1 = "http://10.0.0.1/admin";
            const internal2 = "http://127.0.0.1:8080/health";
            const internal3 = "http://192.168.1.1/login";
            const imds = "http://169.254.169.254/latest/meta-data/";
            const v6loop = "http://[::1]:8080/internal";
            const decimal_loop = "http://2130706433/secret";
            const cred_url = "https://alice.bob:supersecret@partner.example/api/v1";
            "#
        );

        let ex = PassiveExcavator::new();
        let found =
            ex.excavate_with_affiliates("https://app.acme.test/app.js", "app.acme.test", &snapshot);

        let serialized = serde_json::to_string(&found).expect("serialize");
        assert!(!serialized.contains(&legacy_openai));
        assert!(!serialized.contains("supersecret"));

        // Legacy OpenAI sk-... detected & redacted.
        assert!(found.iter().any(|a| matches!(
            a,
            ExcavatedArtifact::RedactedSecretCandidate { rule_name, .. }
            if rule_name == "ai_api_key"
        )));

        // Both regional path-style S3 formats + R2 + Firebase detected.
        assert!(found.iter().any(|a| matches!(
            a,
            ExcavatedArtifact::CloudStorageRef { provider, reference, .. }
            if provider == "aws_s3" && reference == "s3.us-west-2.amazonaws.com/acme-regional-bucket"
        )));
        assert!(found.iter().any(|a| matches!(
            a,
            ExcavatedArtifact::CloudStorageRef { provider, reference, .. }
            if provider == "aws_s3" && reference == "s3-eu-west-1.amazonaws.com/acme-legacy-region"
        )));
        assert!(found.iter().any(|a| matches!(
            a,
            ExcavatedArtifact::CloudStorageRef { provider, .. } if provider == "cloudflare_r2"
        )));
        assert!(found.iter().any(|a| matches!(
            a,
            ExcavatedArtifact::CloudStorageRef { provider, .. } if provider == "firebase"
        )));

        // Private/loopback/IMDS/decimal IPs MUST NEVER appear as AffiliateHost; userinfo@ must yield real host.
        let affiliates: BTreeSet<&str> = found
            .iter()
            .filter_map(|a| match a {
                ExcavatedArtifact::AffiliateHost { host, .. } => Some(host.as_str()),
                _ => None,
            })
            .collect();
        assert!(affiliates.contains("partner.example"));
        assert!(!affiliates.contains("alice.bob"));
        for forbidden in [
            "10.0.0.1",
            "127.0.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "::1",
            "2130706433",
        ] {
            assert!(
                !affiliates.contains(forbidden),
                "hard-blocked IP `{forbidden}` leaked as affiliate: {affiliates:?}"
            );
        }
    }

    #[test]
    fn excavator_case_sensitive_prefilter_large_utf8_prefix_and_scrub_snapshot() {
        let ex = PassiveExcavator::new();
        // Lowercase noise (`asia`, `akia`, `eyj`) must yield zero findings.
        assert!(ex
            .excavate("https://acme.test/min.js", "var asia=1,akia=2,eyj=3;")
            .is_empty());

        // Large multi-byte UTF-8 prefix before secret verifies char-boundary offset slicing.
        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let mut big = "日本語のコメント ".repeat(4000);
        big.push_str(&format!("const key = '{aws_tok}';"));
        let hits = ex.excavate("https://acme.test/big.js", &big);
        assert_eq!(hits.len(), 1);

        let (scrubbed, count) = ex.scrub_snapshot(&format!("token={aws_tok}"));
        assert!(count >= 1);
        assert!(!scrubbed.contains(&aws_tok));
        assert!(ex.excavate("https://acme.test/", "").is_empty());
    }

    #[test]
    fn excavator_detects_all_secret_families_and_deduplicates_hits() {
        let slack = ["xoxb", "123456789012", "123456789012", "abcdefghijklmnop"].join("-");
        let gcp = format!("{}{}", "AIzaSy", "A1234567890abcdefghij1234567890ab");
        let gl = ["glpat", "abcdef1234567890abcdef"].join("-");
        let gh_pat = ["github", "pat", "11ABCDEF0123456789abcdef"].join("_");
        let stripe_rk = ["rk", "live", "51AbCdEfGhIjKlMnOpQrStUv"].join("_");
        let hf = ["hf", "AbCdEfGhIjKlMnOpQrStUvWxYz1234"].join("_");
        let gsk = ["gsk", "AbCdEfGhIjKlMnOpQrStUvWxYz1234"].join("_");
        let proj = ["sk", "proj", "AbCdEfGhIjKlMnOpQrStUvWxYz123456"].join("-");
        let ant = ["sk", "ant", "api03", "AbCdEfGhIjKlMnOpQrStUvWxYz123456"].join("-");

        let body = format!(
            "{slack} {slack} {gcp} {gl} {gh_pat} {stripe_rk} {hf} {gsk} {proj} {ant} \
             https://app.acme.test/self https://app.acme.test/self https://a.s3.amazonaws.com/x https://a.s3.amazonaws.com/x"
        );
        let ex = PassiveExcavator::new();
        let hits = ex.excavate_with_affiliates("https://app.acme.test/", "app.acme.test", &body);
        let json = serde_json::to_string(&hits).expect("json");
        for secret in [
            &slack, &gcp, &gl, &gh_pat, &stripe_rk, &hf, &gsk, &proj, &ant,
        ] {
            assert!(!json.contains(secret), "raw secret leaked: {secret}");
        }
        // Primary host excluded from affiliates; repeated slack token & S3 bucket deduplicated.
        assert!(!hits.iter().any(|a| matches!(
            a,
            ExcavatedArtifact::AffiliateHost { host, .. } if host == "app.acme.test"
        )));
        let slack_count = hits
            .iter()
            .filter(|a| matches!(a, ExcavatedArtifact::RedactedSecretCandidate { rule_name, .. } if rule_name == "slack_token"))
            .count();
        assert_eq!(slack_count, 1);
    }

    #[test]
    fn excavator_pem_linear_scanner_resists_1mib_unclosed_begin_dos_and_caps_artifacts_per_page() {
        let ex = PassiveExcavator::new();
        let pem_begin = ["-----BEGIN", "RSA", "PRIVATE KEY-----\n"].join(" ");
        let pem_end = ["-----END", "RSA", "PRIVATE KEY-----"].join(" ");

        // Case 1: 1 MiB of unclosed BEGIN markers (no END).
        let unclosed_only = pem_begin.repeat(32_000);
        let t0 = std::time::Instant::now();
        let hits0 = ex.excavate("https://acme.test/dos1.txt", &unclosed_only);
        assert!(hits0.is_empty());
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(2),
            "unclosed PEM scan regressed: {:?}",
            t0.elapsed()
        );

        // Case 2: 1 MiB of unclosed BEGIN markers WITH one valid closed PEM key at the tail.
        let mut with_tail = pem_begin.repeat(30_000);
        with_tail.push_str("MIIEowIBAAKCAQEA9999999999\n");
        with_tail.push_str(&pem_end);
        let t1 = std::time::Instant::now();
        let hits1 = ex.excavate("https://acme.test/dos2.txt", &with_tail);
        assert_eq!(hits1.len(), 1);
        assert!(
            t1.elapsed() < std::time::Duration::from_secs(2),
            "unclosed PEM + tail scan regressed: {:?}",
            t1.elapsed()
        );

        // Case 3: Page with > MAX_EXCAVATED_ARTIFACTS_PER_PAGE distinct affiliates + buckets is capped.
        let mut flood = String::new();
        for i in 0..(MAX_EXCAVATED_ARTIFACTS_PER_PAGE + 300) {
            flood.push_str(&format!("https://host-{i}.partner.example/p "));
        }
        let capped =
            ex.excavate_with_affiliates("https://app.acme.test/", "app.acme.test", &flood);
        assert_eq!(capped.len(), MAX_EXCAVATED_ARTIFACTS_PER_PAGE);
    }

    #[test]
    fn excavator_covers_pem_overlap_window_ambiguous_ip_and_short_token_preview() {
        let ex = PassiveExcavator::new();
        // 1. PEM window advancing past MAX_PEM_BODY_BYTES without END followed by another BEGIN
        //    exercises the overlap-window continuation arm in `scan_pem_private_keys`.
        let pem_begin = ["-----BEGIN", "PRIVATE KEY-----\n"].join(" ");
        let pem_end = ["-----END", "PRIVATE KEY-----"].join(" ");
        let mut long_pem = pem_begin.clone();
        long_pem.push_str(&"A".repeat(MAX_PEM_BODY_BYTES + 2048));
        long_pem.push_str(&pem_begin);
        long_pem.push_str("MIIEowIBAAKCAQEA123456\n");
        long_pem.push_str(&pem_end);
        let hits = scan_pem_private_keys(&long_pem, 10);
        assert_eq!(hits.len(), 1);

        // 2. Mismatched END label (CERTIFICATE) followed by valid PRIVATE KEY END.
        let mixed_end = format!(
            "{pem_begin}BODY\n-----END CERTIFICATE-----\nMORE\n{pem_end}"
        );
        assert_eq!(scan_pem_private_keys(&mixed_end, 10).len(), 1);

        // 3. Hard-blocked hex/octal/shorthand IPv4, public IPv4 & public IPv6 affiliates.
        let snap = "http://0x7f000001/a http://0177.0.0.1/b http://127.1/c http://93.184.216.34/pub http://[2606:4700::1]/v6 http://localhost/l";
        let aff = ex.excavate_with_affiliates("https://app.acme.test/", "app.acme.test", snap);
        let hosts: BTreeSet<&str> = aff
            .iter()
            .filter_map(|a| match a {
                ExcavatedArtifact::AffiliateHost { host, .. } => Some(host.as_str()),
                _ => None,
            })
            .collect();
        assert!(hosts.contains("93.184.216.34"));
        assert!(hosts.contains("2606:4700::1"));
        assert!(!hosts.contains("0x7f000001"));
        assert!(!hosts.contains("0177.0.0.1"));
        assert!(!hosts.contains("127.1"));

        // 4. Short-token redacted preview arm (< 12 chars) returns `[REDACTED]`.
        assert_eq!(ex.make_redacted_preview("short_tok"), "[REDACTED]");
    }

    proptest::proptest! {
        #[test]
        fn prop_passive_excavator_never_panics_and_enforces_page_cap(
            url in ".{0,96}",
            primary in "[a-z0-9.-]{0,32}",
            body in ".{0,512}",
        ) {
            let ex = PassiveExcavator::new();
            let a = ex.excavate(&url, &body);
            let b = ex.excavate_with_affiliates(&url, &primary, &body);
            proptest::prop_assert!(a.len() <= MAX_EXCAVATED_ARTIFACTS_PER_PAGE);
            proptest::prop_assert!(b.len() <= MAX_EXCAVATED_ARTIFACTS_PER_PAGE);
            // Deterministic on identical input.
            proptest::prop_assert_eq!(a, ex.excavate(&url, &body));
        }

        #[test]
        fn prop_pem_scanner_handles_arbitrary_begin_end_interleavings(
            chunks in proptest::collection::vec(0_usize..8_usize, 0..80)
        ) {
            let vocab = [
                ["-----BEGIN", "PRIVATE KEY-----"].join(" "),
                ["-----BEGIN", "RSA", "PRIVATE KEY-----"].join(" "),
                ["-----END", "PRIVATE KEY-----"].join(" "),
                ["-----END", "RSA", "PRIVATE KEY-----"].join(" "),
                ["-----END", "CERTIFICATE-----"].join(" "),
                "\nMIIEowIBAAKCAQEA\n".to_owned(),
                "日本語データ".to_owned(),
                " ".to_owned(),
            ];
            let body: String = chunks.into_iter().map(|i| vocab[i].as_str()).collect();
            let hits = scan_pem_private_keys(&body, MAX_EXCAVATED_ARTIFACTS_PER_PAGE);
            proptest::prop_assert!(hits.len() <= MAX_EXCAVATED_ARTIFACTS_PER_PAGE);
            for h in hits {
                proptest::prop_assert!(h.starts_with(PEM_BEGIN_MARKER));
                proptest::prop_assert!(h.ends_with("PRIVATE KEY-----"));
            }
        }
    }
}
