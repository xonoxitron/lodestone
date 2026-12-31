//! Offline structural multi-role HTTP response comparator ([`AuthResponseDiffer`]).
//!
//! Compares operator-captured multi-role HTTP response snapshots (`Unauth` vs `RoleA` owner
//! vs `RoleB` peer) completely offline — zero active probing — using [`AuthProfile`] (with
//! [`zeroize::Zeroizing`] header values scrubbed on drop) and [`SecretRedactor`] to flag
//! potential access-control drift ([`AuthDiffVerdict`]) strictly for human review.

use std::collections::{BTreeMap, BTreeSet};

use lodestone_core::{
    hamming_distance, tag_skeleton_simhash64, AuthDiffVerdict, AuthProfile, OriginBaseline,
    SecretRedactor,
};
use serde_json::Value;

use crate::baseline::{BaselineCalibrator, CapturedResponseSnapshot};

/// Operator-captured HTTP response snapshot for a single role on a target endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoleResponseSnapshot {
    /// Logical role identifier (e.g. `"unauth"`, `"user_a"`, `"user_b"`).
    pub role_name: String,
    /// Observed HTTP status code on primary capture.
    pub status_code: u16,
    /// Observed response headers (scrubbed via [`SecretRedactor`] if inspected).
    pub headers: BTreeMap<String, String>,
    /// Observed HTTP response body on primary capture.
    pub body: String,
    /// Optional second replay status code to confirm stability.
    pub replay_status_code: Option<u16>,
    /// Optional second replay body to confirm stability (`hamming <= 3`).
    pub replay_body: Option<String>,
}

/// Multi-role snapshot bundle evaluated offline by [`AuthResponseDiffer`].
#[derive(Debug, Clone)]
pub struct AuthDiffInput {
    /// Canonical endpoint URL (scrubbed of any credentials before verdict emission).
    pub url: String,
    /// Read-only HTTP method (`"GET"`, `"HEAD"`, or `"OPTIONS"`).
    pub method: String,
    /// Authorized owner test-account profile (`Zeroizing` headers + `owner_canaries`).
    pub owner_profile: AuthProfile,
    /// Owner (`RoleA`) baseline captured response snapshot.
    pub owner_snapshot: RoleResponseSnapshot,
    /// Optional peer (`RoleB`) test-account profile.
    pub peer_profile: Option<AuthProfile>,
    /// Optional peer (`RoleB`) captured response snapshot.
    pub peer_snapshot: Option<RoleResponseSnapshot>,
    /// Optional unauthenticated (`Unauth`) captured response snapshot.
    pub unauth_snapshot: Option<RoleResponseSnapshot>,
    /// Optional [`OriginBaseline`] used to suppress SPA/dynamic soft-404 false positives.
    pub origin_baseline: Option<OriginBaseline>,
    /// Optional neural latent leak ratio `R_leak` (`0.0` when neural tier inactive).
    pub latent_leak_ratio: Option<f32>,
}

/// Offline multi-role structural response comparator for access-control drift triage.
#[derive(Debug, Clone, Default)]
pub struct AuthResponseDiffer {
    calibrator: BaselineCalibrator,
    redactor: SecretRedactor,
}

impl AuthResponseDiffer {
    /// Creates a new [`AuthResponseDiffer`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            calibrator: BaselineCalibrator::new(),
            redactor: SecretRedactor::new(),
        }
    }

    /// Compares captured `Unauth` and `RoleB` snapshots against the `RoleA` owner baseline,
    /// returning one [`AuthDiffVerdict`] per evaluated non-owner role.
    #[must_use]
    pub fn compare(&self, input: &AuthDiffInput) -> Vec<AuthDiffVerdict> {
        let safe_url = self.redactor.scrub(&input.url);
        let method = input.method.trim().to_ascii_uppercase();
        let owner_keys = extract_json_key_tree(&input.owner_snapshot.body);
        let owner_simhash = tag_skeleton_simhash64(&input.owner_snapshot.body);
        let latent_leak_ratio = input.latent_leak_ratio.unwrap_or(0.0);

        let mut verdicts = Vec::new();

        if let Some(unauth) = &input.unauth_snapshot {
            verdicts.push(self.evaluate_role_pair(
                &safe_url,
                &method,
                &input.owner_profile,
                &input.owner_snapshot,
                &owner_keys,
                owner_simhash,
                None,
                unauth,
                true,
                input.origin_baseline.as_ref(),
                latent_leak_ratio,
            ));
        }

        if let Some(peer) = &input.peer_snapshot {
            verdicts.push(self.evaluate_role_pair(
                &safe_url,
                &method,
                &input.owner_profile,
                &input.owner_snapshot,
                &owner_keys,
                owner_simhash,
                input.peer_profile.as_ref(),
                peer,
                false,
                input.origin_baseline.as_ref(),
                latent_leak_ratio,
            ));
        }

        verdicts
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_role_pair(
        &self,
        safe_url: &str,
        method: &str,
        owner_profile: &AuthProfile,
        owner_snapshot: &RoleResponseSnapshot,
        owner_keys: &BTreeSet<String>,
        owner_simhash: u64,
        peer_profile: Option<&AuthProfile>,
        candidate: &RoleResponseSnapshot,
        is_unauth: bool,
        baseline: Option<&OriginBaseline>,
        latent_leak_ratio: f32,
    ) -> AuthDiffVerdict {
        // 1. Suppress soft-404 baseline noise first.
        if let Some(base) = baseline {
            let content_type = candidate
                .headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                .map(|(_, v)| v.clone());
            let snap = CapturedResponseSnapshot {
                url: safe_url.to_owned(),
                status_code: candidate.status_code,
                content_type,
                body: candidate.body.clone(),
            };
            if self.calibrator.compare(base, &snap).is_soft_404 {
                return AuthDiffVerdict {
                    url: safe_url.to_owned(),
                    method: method.to_owned(),
                    classification: "soft_404_noise".into(),
                    latent_leak_ratio,
                    json_schema_jaccard: 0.0,
                    owner_canary_leaked: false,
                    double_replay_confirmed: false,
                };
            }
        }

        // 2. If owner itself failed or candidate received explicit denial (401/403/404/302), clean deny.
        let owner_ok = (200..300).contains(&owner_snapshot.status_code);
        let cand_ok = (200..300).contains(&candidate.status_code);
        if !owner_ok || !cand_ok {
            return AuthDiffVerdict {
                url: safe_url.to_owned(),
                method: method.to_owned(),
                classification: "denied_clean".into(),
                latent_leak_ratio,
                json_schema_jaccard: 0.0,
                owner_canary_leaked: false,
                double_replay_confirmed: confirm_replay_stability(candidate, None),
            };
        }

        // 3. Structural JSON key-tree Jaccard similarity.
        let cand_keys = extract_json_key_tree(&candidate.body);
        let json_schema_jaccard = jaccard_similarity(owner_keys, &cand_keys);

        // 4. Owner-canary leakage check:
        //    - Trim BOTH peer and owner canaries consistently.
        //    - Require canary length >= 4 AND actual presence in `owner_snapshot.body`
        //      so short/generic/absent strings never trigger false positives.
        let peer_own_canaries: BTreeSet<String> = peer_profile
            .map(|p| {
                p.owner_canaries
                    .iter()
                    .map(|c| c.trim().to_ascii_lowercase())
                    .filter(|c| !c.is_empty())
                    .collect()
            })
            .unwrap_or_default();

        let owner_lower = owner_snapshot.body.to_ascii_lowercase();
        let cand_lower = candidate.body.to_ascii_lowercase();
        let leaked_canary = owner_profile.owner_canaries.iter().find_map(|c| {
            let norm = c.trim().to_ascii_lowercase();
            if norm.len() >= 4
                && !peer_own_canaries.contains(&norm)
                && owner_lower.contains(&norm)
                && cand_lower.contains(&norm)
            {
                Some(norm)
            } else {
                None
            }
        });
        let owner_canary_leaked = leaked_canary.is_some();

        // 5. Structural body similarity fallback for non-JSON responses.
        let cand_simhash = tag_skeleton_simhash64(&candidate.body);
        let html_structurally_identical =
            !candidate.body.trim().is_empty() && hamming_distance(owner_simhash, cand_simhash) <= 3;

        // 6. Double-replay stability confirmation (structural + visible text + JSON schema).
        let double_replay_confirmed = confirm_replay_stability(candidate, leaked_canary.as_deref());

        // 7. Classify access-control drift conservatively for human review.
        let classification = if is_unauth {
            if owner_canary_leaked
                || (!owner_keys.is_empty() && json_schema_jaccard >= 0.70)
                || (owner_keys.is_empty() && html_structurally_identical)
            {
                "bfla_candidate"
            } else {
                "denied_clean"
            }
        } else if owner_canary_leaked {
            "bola_idor_candidate"
        } else if !candidate.body.trim().is_empty()
            && normalize_ws(&owner_snapshot.body) == normalize_ws(&candidate.body)
            && (owner_keys.is_empty() || json_schema_jaccard >= 0.85)
        {
            // Identical JSON or non-JSON payload returned to RoleB as RoleA on an owner-scoped endpoint.
            "bola_idor_candidate"
        } else {
            "denied_clean"
        };

        AuthDiffVerdict {
            url: safe_url.to_owned(),
            method: method.to_owned(),
            classification: classification.into(),
            latent_leak_ratio,
            json_schema_jaccard,
            owner_canary_leaked,
            double_replay_confirmed,
        }
    }
}

/// Flattens a JSON document into a deterministic set of dotted structural key paths
/// (e.g., `user.email`, `items[].invoice_id`), ignoring dynamic scalar values.
#[must_use]
pub fn extract_json_key_tree(body: &str) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    let Ok(val) = serde_json::from_str::<Value>(body.trim()) else {
        return keys;
    };
    walk_json_keys(&val, "", 0, &mut keys);
    keys
}

fn walk_json_keys(val: &Value, prefix: &str, depth: usize, out: &mut BTreeSet<String>) {
    if depth >= 6 || out.len() >= 512 {
        return;
    }
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                let path = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                out.insert(path.clone());
                walk_json_keys(v, &path, depth + 1, out);
            }
        }
        Value::Array(items) => {
            if let Some(first) = items.first() {
                let arr_prefix = if prefix.is_empty() {
                    "[]".to_owned()
                } else {
                    format!("{prefix}[]")
                };
                walk_json_keys(first, &arr_prefix, depth + 1, out);
            }
        }
        _ => {}
    }
}

fn jaccard_similarity(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f32 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f32;
    let union = a.union(b).count() as f32;
    if union == 0.0 {
        0.0
    } else {
        (inter / union).clamp(0.0, 1.0)
    }
}

fn confirm_replay_stability(snap: &RoleResponseSnapshot, leaked_canary: Option<&str>) -> bool {
    let (Some(r_status), Some(r_body)) = (snap.replay_status_code, snap.replay_body.as_deref())
    else {
        return false;
    };
    if r_status != snap.status_code {
        return false;
    }
    if let Some(canary) = leaked_canary {
        if !r_body
            .to_ascii_lowercase()
            .contains(&canary.to_ascii_lowercase())
        {
            return false;
        }
    }
    if normalize_ws(&snap.body) == normalize_ws(r_body) {
        return true;
    }

    let h1 = tag_skeleton_simhash64(&snap.body);
    let h2 = tag_skeleton_simhash64(r_body);
    if hamming_distance(h1, h2) > 3 {
        return false;
    }

    // If both responses are JSON, require high JSON key-tree stability.
    let k1 = extract_json_key_tree(&snap.body);
    let k2 = extract_json_key_tree(r_body);
    if (!k1.is_empty() || !k2.is_empty()) && jaccard_similarity(&k1, &k2) < 0.90 {
        return false;
    }

    // Verify visible text token similarity (ignoring HTML markup and pure numeric IDs) so
    // `<div>OK</div>` vs `<div>Access Denied</div>` never falsely passes replay stability.
    let t1 = extract_visible_text_tokens(&snap.body);
    let t2 = extract_visible_text_tokens(r_body);
    if (!t1.is_empty() || !t2.is_empty()) && jaccard_similarity(&t1, &t2) < 0.70 {
        return false;
    }

    // Also guard against dramatic length divergence on otherwise tag-identical bodies.
    let max_len = snap.body.len().max(r_body.len());
    let len_tol = ((max_len as f64) * 0.25).max(64.0) as usize;
    snap.body.len().abs_diff(r_body.len()) <= len_tol
}

fn extract_visible_text_tokens(body: &str) -> BTreeSet<String> {
    let mut visible = String::with_capacity(body.len());
    let mut in_tag = false;
    for ch in body.chars() {
        match ch {
            '<' => {
                in_tag = true;
                visible.push(' ');
            }
            '>' => {
                in_tag = false;
                visible.push(' ');
            }
            _ if !in_tag => visible.push(ch),
            _ => {}
        }
    }
    let mut tokens = BTreeSet::new();
    for raw in visible.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let lower = raw.to_ascii_lowercase();
        if lower.is_empty() || lower.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        tokens.insert(lower);
        if tokens.len() >= 512 {
            break;
        }
    }
    tokens
}

fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use zeroize::Zeroizing;

    use super::*;

    fn make_profile(role: &str, token: &str, canaries: &[&str]) -> AuthProfile {
        let mut headers = BTreeMap::new();
        headers.insert(
            "Authorization".into(),
            Zeroizing::new(format!("Bearer {token}")),
        );
        AuthProfile {
            role_name: role.into(),
            headers,
            owner_canaries: canaries.iter().map(|s| (*s).to_owned()).collect(),
        }
    }

    #[test]
    fn auth_response_differ_flags_bola_and_bfla_and_suppresses_denied_and_soft_404() {
        let differ = AuthResponseDiffer::new();
        let owner_profile = make_profile(
            "user_a",
            "secret_owner_token_1234567890",
            &["alice-owner@tenant-a.test", "inv_998877"],
        );
        let peer_profile = make_profile(
            "user_b",
            "secret_peer_token_9876543210",
            &["bob-peer@tenant-b.test"],
        );

        let owner_body =
            r#"{"invoice":{"id":"inv_998877","owner":"alice-owner@tenant-a.test","total":420}}"#;
        let owner_snap = RoleResponseSnapshot {
            role_name: "user_a".into(),
            status_code: 200,
            headers: BTreeMap::from([("content-type".into(), "application/json".into())]),
            body: owner_body.into(),
            replay_status_code: Some(200),
            replay_body: Some(owner_body.into()),
        };

        // Case 1: Unauth properly denied (403), Peer RoleB leaks RoleA's owner canary + identical JSON schema (BOLA).
        let input = AuthDiffInput {
            url: "https://api.acme.test/v1/invoices/inv_998877".into(),
            method: "GET".into(),
            owner_profile: owner_profile.clone(),
            owner_snapshot: owner_snap.clone(),
            peer_profile: Some(peer_profile.clone()),
            peer_snapshot: Some(RoleResponseSnapshot {
                role_name: "user_b".into(),
                status_code: 200,
                headers: BTreeMap::from([("content-type".into(), "application/json".into())]),
                body: owner_body.into(),
                replay_status_code: Some(200),
                replay_body: Some(owner_body.into()),
            }),
            unauth_snapshot: Some(RoleResponseSnapshot {
                role_name: "unauth".into(),
                status_code: 403,
                headers: BTreeMap::new(),
                body: r#"{"error":"forbidden"}"#.into(),
                replay_status_code: Some(403),
                replay_body: Some(r#"{"error":"forbidden"}"#.into()),
            }),
            origin_baseline: None,
            latent_leak_ratio: None,
        };

        let verdicts = differ.compare(&input);
        assert_eq!(verdicts.len(), 2);

        // Unauth verdict: clean denial.
        assert_eq!(verdicts[0].classification, "denied_clean");
        assert!(!verdicts[0].owner_canary_leaked);

        // Peer RoleB verdict: BOLA candidate with confirmed double replay & full schema Jaccard.
        assert_eq!(verdicts[1].classification, "bola_idor_candidate");
        assert!(verdicts[1].owner_canary_leaked);
        assert!(verdicts[1].double_replay_confirmed);
        assert!((verdicts[1].json_schema_jaccard - 1.0).abs() < 1e-5);

        // AuthProfile secrets must never leak into serialized verdicts or debug strings.
        let serialized = serde_json::to_string(&verdicts).expect("json");
        assert!(!serialized.contains("secret_owner_token"));
        assert!(!serialized.contains("secret_peer_token"));

        // Case 2: Unauth receives 200 matching owner schema -> BFLA candidate!
        let bfla_input = AuthDiffInput {
            url: "https://api.acme.test/v1/admin/export".into(),
            method: "GET".into(),
            owner_profile: owner_profile.clone(),
            owner_snapshot: owner_snap.clone(),
            peer_profile: None,
            peer_snapshot: None,
            unauth_snapshot: Some(RoleResponseSnapshot {
                role_name: "unauth".into(),
                status_code: 200,
                headers: BTreeMap::from([("content-type".into(), "application/json".into())]),
                body: r#"{"invoice":{"id":"inv_111111","owner":"other@acme.test","total":10}}"#
                    .into(),
                replay_status_code: Some(200),
                replay_body: Some(
                    r#"{"invoice":{"id":"inv_111111","owner":"other@acme.test","total":10}}"#
                        .into(),
                ),
            }),
            origin_baseline: None,
            latent_leak_ratio: Some(0.0),
        };
        let bfla_verdicts = differ.compare(&bfla_input);
        assert_eq!(bfla_verdicts[0].classification, "bfla_candidate");
        assert!(bfla_verdicts[0].double_replay_confirmed);

        // Case 3: Soft-404 baseline suppresses false-positive 200 responses.
        let soft_html = "<html><body><div class=\"err\">Not found</div></body></html>";
        let base = BaselineCalibrator::new()
            .calibrate(
                "https://app.acme.test:443",
                &[CapturedResponseSnapshot {
                    url: "https://app.acme.test/does-not-exist-123".into(),
                    status_code: 200,
                    content_type: Some("text/html".into()),
                    body: soft_html.into(),
                }],
                100,
            )
            .expect("baseline");
        let soft_input = AuthDiffInput {
            url: "https://app.acme.test/secret-page".into(),
            method: "GET".into(),
            owner_profile,
            owner_snapshot: owner_snap,
            peer_profile: None,
            peer_snapshot: None,
            unauth_snapshot: Some(RoleResponseSnapshot {
                role_name: "unauth".into(),
                status_code: 200,
                headers: BTreeMap::from([("content-type".into(), "text/html".into())]),
                body: soft_html.into(),
                replay_status_code: None,
                replay_body: None,
            }),
            origin_baseline: Some(base),
            latent_leak_ratio: None,
        };
        let soft_verdicts = differ.compare(&soft_input);
        assert_eq!(soft_verdicts[0].classification, "soft_404_noise");
    }

    #[test]
    fn auth_diff_trims_peer_canaries_rejects_short_absent_canaries_and_detects_non_json_bola() {
        let differ = AuthResponseDiffer::new();
        // 1. Whitespace-padded shared peer canary must NOT trigger false-positive BOLA;
        //    short (<4 chars) or absent owner canaries must NOT trigger leakage.
        let owner_profile = make_profile(
            "user_a",
            "tok_a",
            &["shared-org-id", "id", "absent-secret-canary"],
        );
        let peer_profile = make_profile("user_b", "tok_b", &["  shared-org-id  "]);

        let input = AuthDiffInput {
            url: "https://api.acme.test/v1/profile".into(),
            method: "GET".into(),
            owner_profile,
            owner_snapshot: RoleResponseSnapshot {
                role_name: "user_a".into(),
                status_code: 200,
                headers: BTreeMap::new(),
                body: r#"{"org":"shared-org-id","id":"user_a","name":"Alice"}"#.into(),
                replay_status_code: Some(200),
                replay_body: Some(r#"{"org":"shared-org-id","id":"user_a","name":"Alice"}"#.into()),
            },
            peer_profile: Some(peer_profile),
            peer_snapshot: Some(RoleResponseSnapshot {
                role_name: "user_b".into(),
                status_code: 200,
                headers: BTreeMap::new(),
                body: r#"{"org":"shared-org-id","id":"user_b","name":"Bob","note":"absent-secret-canary"}"#.into(),
                replay_status_code: Some(200),
                replay_body: Some(r#"{"org":"shared-org-id","id":"user_b","name":"Bob","note":"absent-secret-canary"}"#.into()),
            }),
            unauth_snapshot: None,
            origin_baseline: None,
            latent_leak_ratio: None,
        };
        let verdicts = differ.compare(&input);
        assert_eq!(verdicts.len(), 1);
        assert!(!verdicts[0].owner_canary_leaked);
        assert_eq!(verdicts[0].classification, "denied_clean");

        // 2. Non-JSON identical-body BOLA (no canaries) for RoleB MUST be flagged!
        let non_json_input = AuthDiffInput {
            url: "https://app.acme.test/export/report.csv".into(),
            method: "GET".into(),
            owner_profile: make_profile("user_a", "tok_a", &[]),
            owner_snapshot: RoleResponseSnapshot {
                role_name: "user_a".into(),
                status_code: 200,
                headers: BTreeMap::new(),
                body:
                    "<html><body><h1>Invoice #9988</h1><p>Confidential Tenant A</p></body></html>"
                        .into(),
                replay_status_code: Some(200),
                replay_body: Some(
                    "<html><body><h1>Invoice #9988</h1><p>Confidential Tenant A</p></body></html>"
                        .into(),
                ),
            },
            peer_profile: Some(make_profile("user_b", "tok_b", &[])),
            peer_snapshot: Some(RoleResponseSnapshot {
                role_name: "user_b".into(),
                status_code: 200,
                headers: BTreeMap::new(),
                body:
                    "<html><body><h1>Invoice #9988</h1><p>Confidential Tenant A</p></body></html>"
                        .into(),
                replay_status_code: Some(200),
                replay_body: Some(
                    "<html><body><h1>Invoice #9988</h1><p>Confidential Tenant A</p></body></html>"
                        .into(),
                ),
            }),
            unauth_snapshot: None,
            origin_baseline: None,
            latent_leak_ratio: None,
        };
        let nj_verdicts = differ.compare(&non_json_input);
        assert_eq!(nj_verdicts[0].classification, "bola_idor_candidate");
        assert!(nj_verdicts[0].double_replay_confirmed);
    }

    #[test]
    fn auth_diff_rejects_html_tag_skeleton_replay_bypass_and_handles_edge_cases() {
        let differ = AuthResponseDiffer::new();
        // Same HTML tag skeleton (`<div>...</div>`) but completely different visible text on replay!
        let unstable = RoleResponseSnapshot {
            role_name: "unauth".into(),
            status_code: 200,
            headers: BTreeMap::new(),
            body: "<div>OK</div>".into(),
            replay_status_code: Some(200),
            replay_body: Some("<div>Access Denied</div>".into()),
        };
        assert!(
            !confirm_replay_stability(&unstable, None),
            "<div>OK</div> vs <div>Access Denied</div> MUST NOT confirm replay stability"
        );

        // Dynamic numeric request ID with identical visible text DOES confirm replay stability.
        let stable_dynamic = RoleResponseSnapshot {
            role_name: "unauth".into(),
            status_code: 200,
            headers: BTreeMap::new(),
            body: "<div><span>Invoice report owner alice</span><span>1001</span></div>".into(),
            replay_status_code: Some(200),
            replay_body: Some(
                "<div><span>Invoice report owner alice</span><span>9999</span></div>".into(),
            ),
        };
        assert!(confirm_replay_stability(&stable_dynamic, None));

        // Owner failure (500) yields clean denial; nested JSON arrays extract key paths safely.
        let owner_err = AuthDiffInput {
            url: "https://api.acme.test/fail".into(),
            method: "GET".into(),
            owner_profile: make_profile("user_a", "tok", &[]),
            owner_snapshot: RoleResponseSnapshot {
                role_name: "user_a".into(),
                status_code: 500,
                headers: BTreeMap::new(),
                body: "err".into(),
                replay_status_code: None,
                replay_body: None,
            },
            peer_profile: None,
            peer_snapshot: None,
            unauth_snapshot: Some(RoleResponseSnapshot {
                role_name: "unauth".into(),
                status_code: 200,
                headers: BTreeMap::new(),
                body: "".into(),
                replay_status_code: None,
                replay_body: None,
            }),
            origin_baseline: None,
            latent_leak_ratio: None,
        };
        assert_eq!(differ.compare(&owner_err)[0].classification, "denied_clean");
        let keys = extract_json_key_tree(r#"{"items":[{"id":1,"meta":{"k":"v"}}]}"#);
        assert!(keys.contains("items[].id"));
        assert!(keys.contains("items[].meta.k"));
    }

    #[test]
    fn auth_diff_html_bfla_replay_status_flip_canary_drop_and_url_redaction() {
        let differ = AuthResponseDiffer::new();
        let owner_profile = make_profile("user_a", "tok_a", &["tenant-alpha-canary"]);
        let html = "<html><body><h1>Admin Console</h1><p>tenant-alpha-canary</p></body></html>";

        // 1. HTML Unauth BFLA with URL credential scrubbing + replay status flip (200 -> 403).
        let input = AuthDiffInput {
            url: "https://admin:supersecret@app.acme.test/console".into(),
            method: " get ".into(),
            owner_profile: owner_profile.clone(),
            owner_snapshot: RoleResponseSnapshot {
                role_name: "user_a".into(),
                status_code: 200,
                headers: BTreeMap::new(),
                body: html.into(),
                replay_status_code: Some(200),
                replay_body: Some(html.into()),
            },
            peer_profile: None,
            peer_snapshot: None,
            unauth_snapshot: Some(RoleResponseSnapshot {
                role_name: "unauth".into(),
                status_code: 200,
                headers: BTreeMap::new(),
                body: html.into(),
                replay_status_code: Some(403),
                replay_body: Some(html.into()),
            }),
            origin_baseline: None,
            latent_leak_ratio: Some(0.42),
        };
        let verdicts = differ.compare(&input);
        assert_eq!(verdicts.len(), 1);
        assert_eq!(verdicts[0].method, "GET");
        assert_eq!(verdicts[0].classification, "bfla_candidate");
        assert!(verdicts[0].owner_canary_leaked);
        assert!(!verdicts[0].double_replay_confirmed);
        assert!(!verdicts[0].url.contains("supersecret"));

        // 2. Canary present on capture 1 but missing on replay 2 -> double_replay_confirmed == false!
        let dropped_canary = RoleResponseSnapshot {
            role_name: "user_b".into(),
            status_code: 200,
            headers: BTreeMap::new(),
            body: html.into(),
            replay_status_code: Some(200),
            replay_body: Some(
                "<html><body><h1>Admin Console</h1><p>other-tenant</p></body></html>".into(),
            ),
        };
        assert!(!confirm_replay_stability(
            &dropped_canary,
            Some("tenant-alpha-canary")
        ));
    }

    proptest::proptest! {
        #[test]
        fn prop_auth_response_differ_invariants_and_zero_secret_leak(
            owner_status in 200_u16..505_u16,
            peer_status in 200_u16..505_u16,
            owner_body in ".{0,128}",
            peer_body in ".{0,128}",
            canary in "[a-z0-9_-]{0,20}",
        ) {
            let differ = AuthResponseDiffer::new();
            let secret_hdr = "bearer_prop_secret_token_999888";
            let owner_profile = make_profile("user_a", secret_hdr, &[&canary]);
            let peer_profile = make_profile("user_b", "peer_prop_secret_777666", &[]);
            let input = AuthDiffInput {
                url: "https://api.acme.test/v1/resource".into(),
                method: "GET".into(),
                owner_profile,
                owner_snapshot: RoleResponseSnapshot {
                    role_name: "user_a".into(),
                    status_code: owner_status,
                    headers: BTreeMap::new(),
                    body: owner_body,
                    replay_status_code: Some(owner_status),
                    replay_body: None,
                },
                peer_profile: Some(peer_profile),
                peer_snapshot: Some(RoleResponseSnapshot {
                    role_name: "user_b".into(),
                    status_code: peer_status,
                    headers: BTreeMap::new(),
                    body: peer_body.clone(),
                    replay_status_code: Some(peer_status),
                    replay_body: Some(peer_body),
                }),
                unauth_snapshot: None,
                origin_baseline: None,
                latent_leak_ratio: None,
            };

            let verdicts = differ.compare(&input);
            proptest::prop_assert_eq!(verdicts.len(), 1);
            let v = &verdicts[0];
            proptest::prop_assert!(v.json_schema_jaccard.is_finite());
            proptest::prop_assert!((0.0..=1.0).contains(&v.json_schema_jaccard));
            if !(200..300).contains(&owner_status) || !(200..300).contains(&peer_status) {
                proptest::prop_assert_eq!(v.classification.as_str(), "denied_clean");
            }
            let rendered = serde_json::to_string(&verdicts).expect("serialize");
            proptest::prop_assert!(!rendered.contains(secret_hdr));
            proptest::prop_assert!(!rendered.contains("peer_prop_secret_777666"));
        }
    }
}
