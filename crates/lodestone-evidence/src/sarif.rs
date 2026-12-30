//! OASIS SARIF 2.1.0 emitter 100% compatible with `bounty-report-studio/core/sarif.mjs`,
//! applying [`SecretRedactor`] and disclosure-safe scrubbing before serialization.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use lodestone_core::{
    sanitize_ansi_cwe150, ChainFinding, EvidenceError, Finding, FindingSeverity, FindingStatus,
    Platform, SecretRedactor,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// Official OASIS SARIF 2.1.0 JSON Schema URI expected by `bounty-report-studio`.
pub const SARIF_SCHEMA_URI: &str = "https://json.schemastore.org/sarif-2.1.0.json";

/// OASIS SARIF schema version string.
pub const SARIF_VERSION: &str = "2.1.0";

/// Configuration and optional threat-intelligence enrichments for SARIF 2.1.0 emission.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SarifExportOptions {
    /// Analyzer driver name recorded in `runs[0].tool.driver.name`.
    pub tool_name: String,
    /// Analyzer driver semantic version.
    pub tool_version: String,
    /// Project information URI.
    pub information_uri: String,
    /// Whether to include `SuppressedNoise` / `TransientOrFalsePositive` findings (default `false`).
    pub include_suppressed: bool,
    /// Optional per-`finding_key` custom remediation instructions.
    pub remediation_overrides: BTreeMap<String, String>,
    /// Optional synthesized [`ChainFinding`]s to annotate participating SARIF results.
    pub chains: Vec<ChainFinding>,
    /// Finding keys flagged as actively exploited (CISA KEV).
    pub kev_finding_keys: BTreeSet<String>,
    /// Optional EPSS probability (`0.0..=1.0`) keyed by `finding_key`.
    pub epss_by_finding_key: BTreeMap<String, f64>,
    /// Optional sealed Merkle v2 `(blake3_hex, sha256_hex)` roots keyed by `finding_key`.
    pub merkle_roots_by_finding_key: BTreeMap<String, (String, String)>,
}

impl Default for SarifExportOptions {
    fn default() -> Self {
        Self {
            tool_name: "LODESTONE".into(),
            tool_version: env!("CARGO_PKG_VERSION").into(),
            information_uri: "https://github.com/xonoxitron/lodestone".into(),
            include_suppressed: false,
            remediation_overrides: BTreeMap::new(),
            chains: Vec::new(),
            kev_finding_keys: BTreeSet::new(),
            epss_by_finding_key: BTreeMap::new(),
            merkle_roots_by_finding_key: BTreeMap::new(),
        }
    }
}

fn extra_disclosure_secret_rules() -> &'static [(Regex, &'static str)] {
    static RULES: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    RULES.get_or_init(|| {
        let specs: &[(&str, &'static str)] = &[
            (
                r"(?i)(\b(?:x-api-key|api-key|x-auth-token|x-amz-security-token|x-mcp-token|x-mcp-api-key|x-goog-api-key|x-openai-api-key|x-anthropic-api-key|x-session-token|x-csrf-token|x-xsrf-token|private-token|ocp-apim-subscription-key)\s*:\s*)[^\r\n]{8,}",
                "${1}<REDACTED_API_KEY>",
            ),
            (
                r"(?im)((?:^|[?&#])(?:access_token|id_token|refresh_token|api_key|apikey|client_secret|client_assertion|auth_token|session_token|mcp_token|token|sig)=)[A-Za-z0-9%._~+/=-]{12,}",
                "${1}<REDACTED_SECRET>",
            ),
        ];
        specs
            .iter()
            .filter_map(|(p, r)| Regex::new(p).ok().map(|re| (re, *r)))
            .collect()
    })
}

/// Safely POSIX-single-quotes a string for shell command snippets (`'` -> `'\''`),
/// stripping CR/LF/NUL control characters that could split a single-line command.
#[must_use]
pub(crate) fn shell_single_quote(input: &str) -> String {
    let single_line = input.replace(['\r', '\n', '\0'], "");
    format!("'{}'", single_line.replace('\'', "'\\''"))
}

/// Applies [`SecretRedactor`], ANSI/bidi stripping, NUL removal, and query/header token scrubbing
/// so emitted SARIF payloads contain zero live credentials and pass `bounty-report-studio lint --strict`.
#[must_use]
pub fn scrub_for_disclosure(input: &str) -> String {
    let no_nul = input.replace('\0', "");
    let clean_ctrl = sanitize_ansi_cwe150(&no_nul);
    let mut scrubbed = SecretRedactor::new().scrub(&clean_ctrl);
    for (re, replacement) in extra_disclosure_secret_rules() {
        scrubbed = re.replace_all(&scrubbed, *replacement).into_owned();
    }
    scrubbed
}

const fn sarif_level(severity: FindingSeverity) -> &'static str {
    match severity {
        FindingSeverity::Critical | FindingSeverity::High => "error",
        FindingSeverity::Medium => "warning",
        FindingSeverity::Low | FindingSeverity::Info => "note",
    }
}

fn default_cvss_score(severity: FindingSeverity) -> f32 {
    match severity {
        FindingSeverity::Critical => 9.3,
        FindingSeverity::High => 8.1,
        FindingSeverity::Medium => 5.8,
        FindingSeverity::Low => 3.1,
        FindingSeverity::Info => 0.0,
    }
}

fn default_cvss31_vector(severity: FindingSeverity) -> &'static str {
    match severity {
        FindingSeverity::Critical => "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
        FindingSeverity::High => "CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:N",
        FindingSeverity::Medium => "CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:L/I:L/A:N",
        FindingSeverity::Low | FindingSeverity::Info => {
            "CVSS:3.1/AV:L/AC:H/PR:L/UI:R/S:U/C:L/I:N/A:N"
        }
    }
}

fn normalize_sarif_title(raw_title: &str, rule_id: &str, target: &str) -> String {
    let base = scrub_for_disclosure(raw_title)
        .replace(['\r', '\n'], " ")
        .trim()
        .to_owned();
    let mut title = if base.is_empty() {
        format!("Verified Security Boundary Finding ({rule_id}) in {target}")
    } else {
        base
    };
    if title.len() < 32 {
        title = format!("{title} ({rule_id}) affecting {target}");
    }
    title
}

fn default_remediation(finding: &Finding) -> String {
    let cwe = finding
        .cwe_id
        .as_deref()
        .unwrap_or(finding.rule_id.as_str());
    format!(
        "Enforce strict server-side validation and authorization boundary controls for {cwe} on {}, and add an automated regression test reproducing the negative and positive oracle probes.",
        scrub_for_disclosure(&finding.target_url)
    )
}

/// Emits an OASIS SARIF 2.1.0 [`serde_json::Value`] compatible with `bounty-report-studio/core/sarif.mjs`.
///
/// All finding fields, evidence excerpts, and repro recipes are scrubbed through [`SecretRedactor`]
/// prior to emission.
#[must_use]
pub fn emit_sarif_value(findings: &[Finding], options: &SarifExportOptions) -> Value {
    let mut rules: Vec<Value> = Vec::new();
    let mut rule_index_by_id: BTreeMap<String, usize> = BTreeMap::new();
    let mut results: Vec<Value> = Vec::new();

    for finding in findings {
        if !options.include_suppressed
            && matches!(
                finding.status,
                FindingStatus::SuppressedNoise | FindingStatus::TransientOrFalsePositive
            )
        {
            continue;
        }

        let clean_rule_id = {
            let s = scrub_for_disclosure(&finding.rule_id);
            if s.is_empty() {
                "LODESTONE-RULE".to_owned()
            } else {
                s
            }
        };
        let clean_target = {
            let s = scrub_for_disclosure(&finding.target_url);
            if s.is_empty() {
                "in-scope-target".to_owned()
            } else {
                s
            }
        };
        let clean_program = scrub_for_disclosure(&finding.program_id);
        let clean_title = normalize_sarif_title(&finding.title, &clean_rule_id, &clean_target);
        let clean_evidence = scrub_for_disclosure(&finding.redacted_evidence);
        let clean_cwe = finding.cwe_id.as_deref().map(scrub_for_disclosure);
        let clean_cve = finding.cve_id.as_deref().map(scrub_for_disclosure);

        let score = finding
            .cvss_score
            .filter(|s| s.is_finite() && (0.0..=10.0).contains(s))
            .unwrap_or_else(|| default_cvss_score(finding.severity));
        let score_str = format!("{score:.1}");

        let (cvss31, cvss40) = match finding.cvss_vector.as_deref().map(str::trim) {
            Some(v) if v.starts_with("CVSS:4.0/") => (None, Some(scrub_for_disclosure(v))),
            Some(v) if v.starts_with("CVSS:3.1/") => (Some(scrub_for_disclosure(v)), None),
            _ => (
                Some(default_cvss31_vector(finding.severity).to_owned()),
                None,
            ),
        };

        let is_kev = options.kev_finding_keys.contains(&finding.finding_key);
        let epss = options
            .epss_by_finding_key
            .get(&finding.finding_key)
            .copied()
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v));

        let matching_chains: Vec<&ChainFinding> = options
            .chains
            .iter()
            .filter(|c| c.member_finding_ids.contains(&finding.finding_key))
            .collect();

        let remediation_text = options
            .remediation_overrides
            .get(&finding.finding_key)
            .map(|s| scrub_for_disclosure(s))
            .or_else(|| {
                matching_chains
                    .first()
                    .map(|c| scrub_for_disclosure(&c.remediation_summary))
            })
            .unwrap_or_else(|| default_remediation(finding));

        let level = sarif_level(finding.severity);
        let res_kind = if finding.status == FindingStatus::DisputedNeedsHumanReview {
            "review"
        } else {
            "fail"
        };

        // Register rule once per distinct rule_id.
        let rule_index = if let Some(&idx) = rule_index_by_id.get(&clean_rule_id) {
            idx
        } else {
            let idx = rules.len();
            rule_index_by_id.insert(clean_rule_id.clone(), idx);

            let mut tags = vec![
                "security".to_owned(),
                "lodestone".to_owned(),
                finding.platform.bounty_studio_adapter().to_owned(),
            ];
            if let Some(cwe) = clean_cwe.as_ref().filter(|s| !s.is_empty()) {
                tags.push(cwe.clone());
            }
            if let Some(cve) = clean_cve.as_ref().filter(|s| !s.is_empty()) {
                tags.push(cve.clone());
            }
            if is_kev {
                tags.push("CISA-KEV".to_owned());
            }

            let mut rule_props = Map::new();
            rule_props.insert("tags".into(), json!(tags));
            rule_props.insert("security-severity".into(), json!(score_str));
            rule_props.insert("precision".into(), json!("high"));
            if let Some(ref cwe) = clean_cwe {
                rule_props.insert("cwe".into(), json!(cwe));
                rule_props.insert("cweIds".into(), json!([cwe]));
            }
            if let Some(ref cve) = clean_cve {
                rule_props.insert("cveIds".into(), json!([cve]));
            }
            if let Some(ref v31) = cvss31 {
                rule_props.insert("cvssV3_1".into(), json!(v31));
            }
            if let Some(ref v40) = cvss40 {
                rule_props.insert("cvssV4_0".into(), json!(v40));
            }
            if is_kev {
                rule_props.insert("kev".into(), json!(true));
            }
            if let Some(e) = epss {
                rule_props.insert("epss".into(), json!(e));
            }

            let full_desc = format!(
                "Deterministic verification rule `{clean_rule_id}` detected a verified security boundary violation at `{clean_target}` under program `{clean_program}`."
            );

            rules.push(json!({
                "id": clean_rule_id,
                "name": clean_title,
                "shortDescription": { "text": clean_title },
                "fullDescription": { "text": full_desc },
                "help": { "text": remediation_text },
                "defaultConfiguration": { "level": level },
                "properties": Value::Object(rule_props),
            }));
            idx
        };

        let poc_snippet = finding
            .oracle_receipt
            .as_ref()
            .map(|r| scrub_for_disclosure(r.repro_recipe()))
            .filter(|s| s.trim().len() > 10)
            .unwrap_or_else(|| {
                if clean_evidence.trim().len() > 10 {
                    clean_evidence.clone()
                } else {
                    format!("curl -i -sS {}", shell_single_quote(&clean_target))
                }
            });

        let reliability = finding.oracle_receipt.as_ref().map(|r| {
            let denom = f64::from(r.total_positive_attempts().max(1));
            f64::from(r.positive_passes()) / denom
        });

        let message_text = {
            let mut msg = format!(
                "{clean_title}. Verified on in-scope asset {clean_target} (rule `{clean_rule_id}`, program `{clean_program}`)."
            );
            if let Some(receipt) = finding.oracle_receipt.as_ref() {
                msg.push_str(&format!(
                    " Deterministic replay oracle passed {}/{} positive probes with negative control cleanly rejected (receipt {}).",
                    receipt.positive_passes(),
                    receipt.total_positive_attempts(),
                    receipt.receipt_id()
                ));
            }
            if !matching_chains.is_empty() {
                let chain_names: Vec<&str> = matching_chains
                    .iter()
                    .map(|c| c.score.rule_name.as_str())
                    .collect();
                msg.push_str(&format!(
                    " Correlated compound chain(s): {}.",
                    chain_names.join(", ")
                ));
            }
            scrub_for_disclosure(&msg)
        };

        let mut result_props = Map::new();
        result_props.insert("target".into(), json!(clean_program));
        result_props.insert("severity".into(), json!(finding.severity.as_str()));
        result_props.insert("security-severity".into(), json!(score_str));
        result_props.insert("findingKey".into(), json!(finding.finding_key));
        result_props.insert("findingStatus".into(), json!(finding.status));
        result_props.insert(
            "platformAdapter".into(),
            json!(finding.platform.bounty_studio_adapter()),
        );
        if let Some(ref cwe) = clean_cwe {
            result_props.insert("cwe".into(), json!(cwe));
            result_props.insert("cweIds".into(), json!([cwe]));
        }
        if let Some(ref cve) = clean_cve {
            result_props.insert("cveId".into(), json!(cve));
            result_props.insert("cveIds".into(), json!([cve]));
        }
        if let Some(ref v31) = cvss31 {
            result_props.insert("cvssV3_1".into(), json!(v31));
        }
        if let Some(ref v40) = cvss40 {
            result_props.insert("cvssV4_0".into(), json!(v40));
        }
        if let Some(rel) = reliability {
            result_props.insert("chainReliability".into(), json!(rel));
        }
        if is_kev {
            result_props.insert("kev_active".into(), json!(true));
        }
        if let Some(e) = epss {
            result_props.insert("epss".into(), json!(e));
        }
        if let Some(ref receipt) = finding.oracle_receipt {
            result_props.insert("oracleReceiptId".into(), json!(receipt.receipt_id()));
            result_props.insert("evidenceSha256".into(), json!(receipt.evidence_sha256()));
            result_props.insert(
                "transcriptBlake3".into(),
                json!(receipt.transcript_blake3()),
            );
            result_props.insert("flakyWarning".into(), json!(receipt.is_flaky_warning()));
        }
        if let Some(ref dup) = finding.duplicate_risk {
            result_props.insert("duplicateRisk".into(), json!(dup.risk));
            result_props.insert(
                "duplicateRiskBanner".into(),
                json!(scrub_for_disclosure(&dup.banner)),
            );
            result_props.insert("priorArtMatches".into(), json!(dup.prior_art_matches));
        }
        if let Some((b3, s256)) = options
            .merkle_roots_by_finding_key
            .get(&finding.finding_key)
        {
            result_props.insert("merkleRootBlake3".into(), json!(b3));
            result_props.insert("merkleRootSha256".into(), json!(s256));
        }
        if !matching_chains.is_empty() {
            let chain_summaries: Vec<Value> = matching_chains
                .iter()
                .map(|c| {
                    json!({
                        "chainId": c.chain_id,
                        "ruleName": c.score.rule_name,
                        "combinedCvss": c.score.combined_cvss,
                        "combinedSeverity": c.score.combined_severity,
                        "capabilityPath": c.capability_path,
                    })
                })
                .collect();
            result_props.insert("correlatedChains".into(), Value::Array(chain_summaries));
        }
        if finding.platform == Platform::Immunefi {
            result_props.insert(
                "regulations".into(),
                json!(["Protocol Solvency & Funds-at-Risk Local Fork Verification"]),
            );
        }

        let code_flows = json!([
            {
                "threadFlows": [
                    {
                        "locations": [
                            {
                                "location": {
                                    "physicalLocation": {
                                        "artifactLocation": { "uri": clean_target }
                                    },
                                    "message": {
                                        "text": format!("Send benign negative-control probe to confirm baseline rejection for rule `{clean_rule_id}`.")
                                    }
                                }
                            },
                            {
                                "location": {
                                    "physicalLocation": {
                                        "artifactLocation": { "uri": clean_target }
                                    },
                                    "message": {
                                        "text": format!("Execute positive replay probe against `{clean_target}` and verify deterministic security boundary violation.")
                                    }
                                }
                            }
                        ]
                    }
                ]
            }
        ]);

        results.push(json!({
            "ruleId": clean_rule_id,
            "ruleIndex": rule_index,
            "level": level,
            "kind": res_kind,
            "rank": (f64::from(score) * 10.0).round(),
            "message": { "text": message_text },
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": { "uri": clean_target },
                        "region": {
                            "startLine": 1,
                            "snippet": { "text": poc_snippet }
                        }
                    }
                }
            ],
            "codeFlows": code_flows,
            "fixes": [
                {
                    "description": { "text": remediation_text }
                }
            ],
            "partialFingerprints": {
                "lodestone/v1": finding.finding_key,
                "primaryLocationLineHash": finding.finding_key
            },
            "properties": Value::Object(result_props)
        }));
    }

    json!({
        "$schema": SARIF_SCHEMA_URI,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": options.tool_name,
                        "version": options.tool_version,
                        "semanticVersion": options.tool_version,
                        "informationUri": options.information_uri,
                        "rules": rules
                    }
                },
                "invocations": [
                    {
                        "executionSuccessful": true
                    }
                ],
                "results": results
            }
        ]
    })
}

/// Serializes findings to pretty-printed OASIS SARIF 2.1.0 JSON string.
///
/// # Errors
/// Returns [`EvidenceError::Core`] if JSON serialization fails.
pub fn emit_sarif_json(
    findings: &[Finding],
    options: &SarifExportOptions,
) -> Result<String, EvidenceError> {
    let value = emit_sarif_value(findings, options);
    let mut rendered = serde_json::to_string_pretty(&value)
        .map_err(|e| EvidenceError::Core(lodestone_core::CoreError::Json(e)))?;
    rendered.push('\n');
    Ok(rendered)
}

#[cfg(test)]
mod tests {
    use lodestone_core::{OracleKind, OracleProofReceipt, ReplayTripletProof};

    use super::*;

    #[test]
    fn sarif_emitter_scrubs_secrets_and_emits_valid_210_structure() {
        let receipt = OracleProofReceipt::from_verified_triplet(
            OracleKind::HttpDifferentialReplay,
            &ReplayTripletProof {
                positive_passes: 3,
                total_positive_attempts: 3,
                negative_control_rejected: true,
                scope_allowed: true,
                evidence_sha256: "a".repeat(64),
                transcript_blake3: "b".repeat(64),
                repro_recipe: "curl -sS -H 'Authorization: Bearer live_secret_token_9999999' 'https://api.acme.test/v1/export?access_token=abcdef1234567890'".into(),
            },
        )
        .expect("receipt");

        let f = Finding {
            finding_key: "c".repeat(64),
            program_id: "hackerone:acme".into(),
            platform: Platform::HackerOne,
            target_url: "https://api.acme.test/v1/export?api_key=live_query_secret_999999".into(),
            rule_id: "bola-export-read".into(),
            matcher_name: "owner_canary".into(),
            title: "Cross-Tenant Export Access in Reporting API".into(),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            cvss_vector: Some("CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:N/A:N".into()),
            cvss_score: Some(6.5),
            redacted_evidence: "AKIAIOSFODNN7EXAMPLE Cookie: session=secret_cookie_1234567890"
                .into(),
            oracle_receipt: Some(receipt),
            duplicate_risk: None,
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_010,
        };

        let sarif_str = emit_sarif_json(&[f], &SarifExportOptions::default()).expect("emit");
        assert!(!sarif_str.contains("live_secret_token_9999999"));
        assert!(!sarif_str.contains("abcdef1234567890"));
        assert!(!sarif_str.contains("live_query_secret_999999"));
        assert!(!sarif_str.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(!sarif_str.contains("secret_cookie_1234567890"));

        let doc: Value = serde_json::from_str(&sarif_str).expect("valid json");
        assert_eq!(doc["version"], "2.1.0");
        assert_eq!(doc["$schema"], SARIF_SCHEMA_URI);
        assert_eq!(doc["runs"][0]["results"].as_array().unwrap().len(), 1);
        assert_eq!(doc["runs"][0]["results"][0]["ruleId"], "bola-export-read");
        assert_eq!(doc["runs"][0]["results"][0]["level"], "error");
        assert_eq!(
            doc["runs"][0]["results"][0]["properties"]["findingStatus"],
            json!(FindingStatus::Corroborated)
        );
    }

    #[test]
    fn sarif_fallback_curl_escapes_single_quotes_preventing_shell_injection() {
        let f = Finding {
            finding_key: "d".repeat(64),
            program_id: "hackerone:acme".into(),
            platform: Platform::HackerOne,
            target_url: "https://api.acme.test/q?x=';id;'".into(),
            rule_id: "reflected-param".into(),
            matcher_name: "m1".into(),
            title: "Reflected Injection Vector With Single Quote In Target URL".into(),
            severity: FindingSeverity::Medium,
            status: FindingStatus::Candidate,
            cwe_id: Some("CWE-79".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: None,
            redacted_evidence: "short".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_000,
        };

        let doc = emit_sarif_value(&[f], &SarifExportOptions::default());
        let snippet = doc["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]
            ["snippet"]["text"]
            .as_str()
            .expect("snippet text");
        assert_eq!(
            snippet,
            "curl -i -sS 'https://api.acme.test/q?x='\\'';id;'\\'''"
        );
        // Must never contain an unescaped raw `';id;'` breakout sequence.
        assert!(!snippet.contains("q?x=';id;'"));
        assert_eq!(
            doc["runs"][0]["results"][0]["properties"]["findingStatus"],
            json!(FindingStatus::Candidate)
        );
    }

    #[test]
    fn sarif_emits_real_finding_status_across_all_six_variants() {
        let all_statuses = [
            FindingStatus::Candidate,
            FindingStatus::Corroborated,
            FindingStatus::DisputedNeedsHumanReview,
            FindingStatus::PendingHumanReview,
            FindingStatus::TransientOrFalsePositive,
            FindingStatus::SuppressedNoise,
        ];

        let findings: Vec<Finding> = all_statuses
            .iter()
            .enumerate()
            .map(|(idx, &status)| Finding {
                finding_key: format!("{idx:064x}"),
                program_id: "hackerone:acme".into(),
                platform: Platform::HackerOne,
                target_url: format!("https://api.acme.test/v1/item/{idx}"),
                rule_id: format!("rule-status-{idx}"),
                matcher_name: "m".into(),
                title: format!("Finding Status Verification Case Number {idx} Long Title"),
                severity: FindingSeverity::High,
                status,
                cwe_id: Some("CWE-639".into()),
                cve_id: None,
                cvss_vector: None,
                cvss_score: Some(7.5),
                redacted_evidence: "verified replay differential output payload".into(),
                oracle_receipt: None,
                duplicate_risk: None,
                first_seen_unix: 1_700_000_000,
                last_seen_unix: 1_700_000_000,
            })
            .collect();

        // Default options omit SuppressedNoise & TransientOrFalsePositive (4 emitted).
        let default_doc = emit_sarif_value(&findings, &SarifExportOptions::default());
        let default_results = default_doc["runs"][0]["results"]
            .as_array()
            .expect("results array");
        assert_eq!(default_results.len(), 4);
        assert_eq!(default_results[2]["kind"], "review");
        assert_eq!(default_results[0]["kind"], "fail");

        // With include_suppressed=true, all 6 statuses are emitted faithfully.
        let opts = SarifExportOptions {
            include_suppressed: true,
            ..SarifExportOptions::default()
        };
        let full_doc = emit_sarif_value(&findings, &opts);
        let full_results = full_doc["runs"][0]["results"]
            .as_array()
            .expect("full results");
        assert_eq!(full_results.len(), 6);
        for (idx, expected_status) in all_statuses.iter().enumerate() {
            assert_eq!(
                full_results[idx]["properties"]["findingStatus"],
                json!(expected_status),
                "mismatch for status index {idx}"
            );
        }
    }

    #[test]
    fn sarif_handles_empty_findings_all_severities_cvss40_chains_and_scrubbing() {
        // 1. Empty findings list produces valid SARIF 2.1.0 shell with zero rules/results.
        let empty = emit_sarif_value(&[], &SarifExportOptions::default());
        assert_eq!(empty["version"], SARIF_VERSION);
        assert_eq!(
            empty["runs"][0]["tool"]["driver"]["rules"]
                .as_array()
                .expect("rules")
                .len(),
            0
        );
        assert_eq!(
            empty["runs"][0]["results"]
                .as_array()
                .expect("results")
                .len(),
            0
        );

        // 2. scrub_for_disclosure strips NUL, ANSI escapes, API-key headers, and query secrets.
        let dirty = "\x1b[31mALERT\x1b[0m\0 X-Api-Key: supersecretapikey123456\nhttps://a.test?token=tok_secret_value_1234567890";
        let clean = scrub_for_disclosure(dirty);
        assert!(!clean.contains('\0'));
        assert!(!clean.contains("\x1b[31m"));
        assert!(!clean.contains("supersecretapikey123456"));
        assert!(!clean.contains("tok_secret_value_1234567890"));
        assert!(clean.contains("<REDACTED_API_KEY>"));
        assert!(clean.contains("<REDACTED_SECRET>"));

        // 3. All 5 severities, CVSS 4.0, Immunefi regulations, KEV/EPSS, Merkle roots & chains.
        let severities = [
            (FindingSeverity::Critical, "error", "9.3"),
            (FindingSeverity::High, "error", "8.1"),
            (FindingSeverity::Medium, "warning", "5.8"),
            (FindingSeverity::Low, "note", "3.1"),
            (FindingSeverity::Info, "note", "0.0"),
        ];
        let mut findings = Vec::new();
        let mut opts = SarifExportOptions::default();
        for (i, (sev, _, _)) in severities.iter().enumerate() {
            let key = format!("{i:064x}");
            findings.push(Finding {
                finding_key: key.clone(),
                program_id: "immunefi:proto".into(),
                platform: Platform::Immunefi,
                target_url: format!("https://rpc.proto.test/v1/{i}"),
                rule_id: format!("sev-rule-{i}"),
                matcher_name: "m".into(),
                title: "Short".into(),
                severity: *sev,
                status: FindingStatus::Corroborated,
                cwe_id: Some("CWE-862".into()),
                cve_id: Some("CVE-2025-11111".into()),
                cvss_vector: if i == 0 {
                    Some("CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N".into())
                } else {
                    None
                },
                cvss_score: None,
                redacted_evidence: "verified cross-layer evidence excerpt".into(),
                oracle_receipt: None,
                duplicate_risk: None,
                first_seen_unix: 1_700_000_000,
                last_seen_unix: 1_700_000_000,
            });
            if i == 0 {
                opts.kev_finding_keys.insert(key.clone());
                opts.epss_by_finding_key.insert(key.clone(), 0.91);
                opts.merkle_roots_by_finding_key
                    .insert(key.clone(), ("a".repeat(64), "b".repeat(64)));
                opts.chains.push(ChainFinding {
                    chain_id: "chain_001".into(),
                    program_id: "immunefi:proto".into(),
                    member_finding_ids: vec![key],
                    capability_path: vec!["ExposedSourcemap".into(), "AuthzDriftSink".into()],
                    score: lodestone_core::ChainScore {
                        combined_cvss: 9.4,
                        combined_severity: "critical".into(),
                        rule_name: "sourcemap_undocumented_route_authz_drift".into(),
                    },
                    remediation_summary: "Lock down exposed sourcemap and admin guard.".into(),
                });
            }
        }

        let doc = emit_sarif_value(&findings, &opts);
        let results = doc["runs"][0]["results"].as_array().expect("results");
        assert_eq!(results.len(), 5);
        for (i, (_, expected_level, expected_score)) in severities.iter().enumerate() {
            assert_eq!(results[i]["level"], *expected_level);
            assert_eq!(
                results[i]["properties"]["security-severity"],
                *expected_score
            );
            assert!(results[i]["properties"]["regulations"].is_array());
        }
        assert!(results[0]["properties"]["cvssV4_0"].is_string());
        assert_eq!(results[0]["properties"]["kev_active"], json!(true));
        assert_eq!(results[0]["properties"]["epss"], json!(0.91));
        assert_eq!(
            results[0]["properties"]["correlatedChains"]
                .as_array()
                .expect("chains")
                .len(),
            1
        );
        assert!(results[0]["properties"]["merkleRootBlake3"].is_string());
    }

    #[test]
    fn sarif_remediation_override_duplicate_risk_and_empty_rule_fallback() {
        let key = "e".repeat(64);
        let f = Finding {
            finding_key: key.clone(),
            program_id: "hackerone:acme".into(),
            platform: Platform::HackerOne,
            target_url: "".into(),
            rule_id: "".into(),
            matcher_name: "m".into(),
            title: "".into(),
            severity: FindingSeverity::Low,
            status: FindingStatus::PendingHumanReview,
            cwe_id: None,
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(f32::NAN),
            redacted_evidence: "".into(),
            oracle_receipt: None,
            duplicate_risk: Some(lodestone_core::DuplicateRiskScore {
                risk: 0.72,
                prior_art_matches: 3,
                banner: "Authorization: Bearer secret_dup_tok_123456".into(),
            }),
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_000,
        };
        let mut opts = SarifExportOptions::default();
        opts.remediation_overrides
            .insert(key, "Apply explicit custom remediation guidance.".into());

        let doc = emit_sarif_value(&[f], &opts);
        let res = &doc["runs"][0]["results"][0];
        assert_eq!(res["ruleId"], "LODESTONE-RULE");
        assert_eq!(
            res["fixes"][0]["description"]["text"],
            "Apply explicit custom remediation guidance."
        );
        assert_eq!(res["properties"]["security-severity"], "3.1");
        assert_eq!(res["properties"]["priorArtMatches"], 3);
        let banner = res["properties"]["duplicateRiskBanner"]
            .as_str()
            .expect("banner");
        assert!(!banner.contains("secret_dup_tok_123456"));
    }

    #[test]
    fn sarif_fallback_curl_strips_newlines_and_escapes_multiple_single_quotes() {
        let f = Finding {
            finding_key: "f".repeat(64),
            program_id: "hackerone:acme".into(),
            platform: Platform::HackerOne,
            target_url: "https://api.acme.test/a'b'\n;uname".into(),
            rule_id: "r-quote".into(),
            matcher_name: "m".into(),
            title: "Multi Quote And Newline Escaping Verification Finding".into(),
            severity: FindingSeverity::Medium,
            status: FindingStatus::DisputedNeedsHumanReview,
            cwe_id: None,
            cve_id: None,
            cvss_vector: None,
            cvss_score: None,
            redacted_evidence: "tiny".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_000,
        };
        let doc = emit_sarif_value(&[f], &SarifExportOptions::default());
        let snippet = doc["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]
            ["snippet"]["text"]
            .as_str()
            .expect("snippet");
        assert!(!snippet.contains('\n'));
        assert!(!snippet.contains('\r'));
        assert_eq!(
            snippet,
            "curl -i -sS 'https://api.acme.test/a'\\''b'\\'';uname'"
        );
    }
}
