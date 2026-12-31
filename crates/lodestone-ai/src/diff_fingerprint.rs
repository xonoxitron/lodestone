//! **Latent Differential Behavioral Fingerprinting (`DiffFingerprintEngine`, `#20` I4)**.
//!
//! Exploits SIGReg's isotropic Gaussian metric space (`z ~ N(0, I_64)`) to compare unauth,
//! multi-role, and mutated HTTP responses without extra neural weights:
//! - Measures intrinsic endpoint noise `sigma_base = max(||z_ctrl1 - z_ctrl2||_2, 0.05)` so
//!   dynamic timestamps, request IDs, and CSRF tokens do not cause false positives.
//! - Computes BOLA/IDOR leak similarity ratio `R_leak = ||z_B_on_A - z_deny||_2 / (||z_B_on_A - z_A||_2 + sigma_base)`
//!   paired with linear-time JSON key-path Jaccard overlap `J_schema` and owner-canary detection.
//! - Suppresses SPA catch-all `200 OK` soft-404s via combined latent proximity and 64-bit HTML
//!   tag-skeleton SimHash Hamming distance.

use std::collections::BTreeSet;

use lodestone_core::{
    hamming_distance, tag_skeleton_simhash64, AuthDiffVerdict, FeatureVector160, OriginBaseline,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::features::{tokenize_ascii, FeatureEncoder, StateObservation};
use crate::lejepa::{LatentWorldModel, LeJepaWorldModel, LATENT_DIM};

const SIGMA_BASE_FLOOR: f32 = 0.05;
const MAX_JSON_KEY_DEPTH: usize = 8;
const MAX_JSON_KEYS: usize = 512;
const MAX_JSON_KEY_SEGMENT_BYTES: usize = 64;
const MAX_JSON_KEY_TOTAL_BYTES: usize = 32 * 1024;

/// Normalized HTTP observation snapshot fed into [`DiffFingerprintEngine`].
#[derive(Debug, Clone)]
pub struct HttpResponseSnapshot {
    /// HTTP status code.
    pub status_code: u16,
    /// Optional lowercased content-type header.
    pub content_type: Option<String>,
    /// Raw (or redacted) response body.
    pub body: String,
    /// Encoded 160-d state feature vector.
    pub features: FeatureVector160,
}

impl HttpResponseSnapshot {
    /// Builds a snapshot and automatically encodes its response-behavior [`FeatureVector160`]
    /// via `encoder` (deliberately invariant to request path and dynamic numeric nonces/IDs).
    #[must_use]
    pub fn from_raw(
        encoder: &FeatureEncoder,
        _url: &str,
        status_code: u16,
        content_type: Option<String>,
        headers: &[(String, String)],
        body: impl Into<String>,
        latency_ms: f32,
    ) -> Self {
        let body = body.into();
        let structural_body_tokens: Vec<String> = tokenize_ascii(&body)
            .into_iter()
            .filter(|t| !t.bytes().any(|b| b.is_ascii_digit()))
            .collect();
        let mut obs = StateObservation {
            http_status: status_code,
            http_body_len: body.len() as u64,
            http_latency_ms: latency_ms,
            header_tokens: headers
                .iter()
                .take(32)
                .flat_map(|(k, v)| {
                    tokenize_ascii(&format!("{k} {v}"))
                        .into_iter()
                        .filter(|t| !t.bytes().any(|b| b.is_ascii_digit()))
                })
                .collect(),
            content_tokens: structural_body_tokens,
            ..StateObservation::default()
        };
        if let Some(ref ct) = content_type {
            if ct.contains("json") {
                obs.surface_flags[0] = true;
            }
        }
        let features = encoder.encode_state(&obs);
        Self {
            status_code,
            content_type,
            body,
            features,
        }
    }
}

/// Verdict emitted by [`DiffFingerprintEngine::detect_soft_404`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Soft404Verdict {
    /// True if the probe structurally matches the nonexistent canary / soft-404 baseline.
    pub is_soft_404: bool,
    /// Euclidean distance `||z_probe - z_canary||_2` in LeJEPA space.
    pub latent_distance: f32,
    /// 64-bit tag-skeleton SimHash Hamming distance.
    pub simhash_hamming: u32,
    /// Intrinsic endpoint jitter `sigma_base`.
    pub sigma_base: f32,
}

/// Verdict emitted by [`DiffFingerprintEngine::evaluate_mutation_anomaly`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MutationAnomalyVerdict {
    /// True if normalized latent shift indicates a significant behavioral divergence.
    pub anomalous: bool,
    /// Normalized shift `||z_mut - z_base||_2 / sigma_base`.
    pub normalized_latent_shift: f32,
    /// JSON key-path Jaccard overlap between baseline and mutated responses.
    pub json_schema_jaccard: f32,
    /// SimHash Hamming distance between baseline and mutated bodies.
    pub simhash_hamming: u32,
}

/// Extracts bounded canonical JSON key paths (e.g. `"user.email"`, `"items[].id"`) from `body`.
///
/// Enforces depth, cardinality, per-segment UTF-8 byte cap (`64 B`), and aggregate byte cap
/// (`32 KiB`) to prevent quadratic memory amplification from nested long-key JSON payloads.
#[must_use]
pub fn extract_json_key_paths(body: &str) -> Option<BTreeSet<String>> {
    let val: Value = serde_json::from_str(body).ok()?;
    let mut keys = BTreeSet::new();
    let mut total_bytes = 0_usize;
    collect_keys(&val, "", 0, &mut keys, &mut total_bytes);
    Some(keys)
}

#[inline]
fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn collect_keys(
    val: &Value,
    prefix: &str,
    depth: usize,
    out: &mut BTreeSet<String>,
    total_bytes: &mut usize,
) {
    if depth >= MAX_JSON_KEY_DEPTH
        || out.len() >= MAX_JSON_KEYS
        || *total_bytes >= MAX_JSON_KEY_TOTAL_BYTES
    {
        return;
    }
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                if out.len() >= MAX_JSON_KEYS || *total_bytes >= MAX_JSON_KEY_TOTAL_BYTES {
                    break;
                }
                let seg = truncate_utf8_bytes(k, MAX_JSON_KEY_SEGMENT_BYTES);
                let path = if prefix.is_empty() {
                    seg.to_owned()
                } else {
                    let mut p = String::with_capacity(prefix.len() + 1 + seg.len());
                    p.push_str(prefix);
                    p.push('.');
                    p.push_str(seg);
                    p
                };
                if total_bytes.saturating_add(path.len()) > MAX_JSON_KEY_TOTAL_BYTES {
                    break;
                }
                let should_recurse = matches!(v, Value::Object(_) | Value::Array(_));
                if should_recurse {
                    if out.insert(path.clone()) {
                        *total_bytes = total_bytes.saturating_add(path.len());
                    }
                    collect_keys(v, &path, depth + 1, out, total_bytes);
                } else {
                    let path_len = path.len();
                    if out.insert(path) {
                        *total_bytes = total_bytes.saturating_add(path_len);
                    }
                }
            }
        }
        Value::Array(arr) => {
            if let Some(first) = arr.first() {
                let path = if prefix.is_empty() {
                    "[]".to_owned()
                } else {
                    let mut p = String::with_capacity(prefix.len() + 2);
                    p.push_str(prefix);
                    p.push_str("[]");
                    p
                };
                collect_keys(first, &path, depth + 1, out, total_bytes);
            }
        }
        _ => {}
    }
}

/// Computes Jaccard overlap `|A ∩ B| / |A ∪ B|` between the JSON key-path sets of two bodies.
/// Returns `0.0` if either body is not valid JSON or both are empty.
#[must_use]
pub fn json_schema_jaccard(body_a: &str, body_b: &str) -> f32 {
    let (Some(ka), Some(kb)) = (
        extract_json_key_paths(body_a),
        extract_json_key_paths(body_b),
    ) else {
        return 0.0;
    };
    let union = ka.union(&kb).count();
    if union == 0 {
        return 0.0;
    }
    let inter = ka.intersection(&kb).count();
    inter as f32 / union as f32
}

#[inline]
fn l2_dist(a: &[f32; LATENT_DIM], b: &[f32; LATENT_DIM]) -> f32 {
    let mut sum = 0.0_f32;
    for i in 0..LATENT_DIM {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum.sqrt()
}

/// Stateless latent differential fingerprinting engine backed by [`LeJepaWorldModel`].
#[derive(Debug, Clone)]
pub struct DiffFingerprintEngine {
    /// Minimum leak similarity ratio `R_leak` required for BOLA/IDOR flagging (default `2.5`).
    pub min_leak_ratio: f32,
    /// Minimum JSON schema Jaccard overlap required for BOLA/IDOR flagging (default `0.70`).
    pub min_schema_jaccard: f32,
    /// Minimum normalized latent shift `Delta_z` for mutation anomalies (default `3.5`).
    pub min_mutation_shift: f32,
}

impl Default for DiffFingerprintEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl DiffFingerprintEngine {
    /// Creates a [`DiffFingerprintEngine`] with calibrated default thresholds (`#20` I4).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            min_leak_ratio: 2.5,
            min_schema_jaccard: 0.70,
            min_mutation_shift: 3.5,
        }
    }

    /// Computes intrinsic endpoint jitter `sigma_base = max(||z_ctrl1 - z_ctrl2||_2, 0.05)`.
    #[must_use]
    pub fn measure_jitter(
        &self,
        world_model: &LeJepaWorldModel,
        ctrl1: &HttpResponseSnapshot,
        ctrl2: &HttpResponseSnapshot,
    ) -> f32 {
        let z1 = world_model.encode(&ctrl1.features);
        let z2 = world_model.encode(&ctrl2.features);
        l2_dist(&z1, &z2).max(SIGMA_BASE_FLOOR)
    }

    /// Suppresses SPA catch-all `200 OK` soft-404s by combining LeJEPA latent proximity,
    /// 64-bit tag-skeleton SimHash Hamming distance, and optional [`OriginBaseline`].
    #[must_use]
    pub fn detect_soft_404(
        &self,
        world_model: &LeJepaWorldModel,
        probe: &HttpResponseSnapshot,
        canary: &HttpResponseSnapshot,
        sigma_base: f32,
        origin_baseline: Option<&OriginBaseline>,
    ) -> Soft404Verdict {
        let sigma = if sigma_base.is_finite() {
            sigma_base.clamp(SIGMA_BASE_FLOOR, 100.0)
        } else {
            SIGMA_BASE_FLOOR
        };
        let z_probe = world_model.encode(&probe.features);
        let z_canary = world_model.encode(&canary.features);
        let latent_distance = l2_dist(&z_probe, &z_canary);
        let h_probe = tag_skeleton_simhash64(&probe.body);
        let h_canary = tag_skeleton_simhash64(&canary.body);
        let simhash_hamming = hamming_distance(h_probe, h_canary);

        let baseline_match = origin_baseline.is_some_and(|b| {
            b.matches_soft_404(probe.status_code, probe.body.len() as u64, h_probe, None)
        });
        let status_same = probe.status_code == canary.status_code;
        let latent_and_struct =
            status_same && latent_distance < 1.5 * sigma && simhash_hamming <= 6;

        Soft404Verdict {
            is_soft_404: baseline_match || latent_and_struct,
            latent_distance,
            simhash_hamming,
            sigma_base: sigma,
        }
    }

    /// Evaluates a multi-role authorization differential (User A owner vs User B / Unauth peer)
    /// and emits a canonical [`AuthDiffVerdict`].
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn evaluate_auth_diff(
        &self,
        world_model: &LeJepaWorldModel,
        url: &str,
        method: &str,
        owner_a: &HttpResponseSnapshot,
        peer_b_on_a: &HttpResponseSnapshot,
        peer_b_denied: &HttpResponseSnapshot,
        ctrl_pair: Option<(&HttpResponseSnapshot, &HttpResponseSnapshot)>,
        owner_canaries: &[String],
        double_replay_confirmed: bool,
    ) -> AuthDiffVerdict {
        let sigma_base = ctrl_pair
            .map(|(c1, c2)| self.measure_jitter(world_model, c1, c2))
            .unwrap_or(SIGMA_BASE_FLOOR);

        let z_a = world_model.encode(&owner_a.features);
        let z_b = world_model.encode(&peer_b_on_a.features);
        let z_deny = world_model.encode(&peer_b_denied.features);

        let dist_b_deny = l2_dist(&z_b, &z_deny);
        let dist_b_a = l2_dist(&z_b, &z_a);
        let r_leak = dist_b_deny / (dist_b_a + sigma_base);
        let j_schema = json_schema_jaccard(&owner_a.body, &peer_b_on_a.body);

        let owner_canary_leaked = owner_canaries
            .iter()
            .filter(|c| c.len() >= 4)
            .any(|c| peer_b_on_a.body.contains(c.as_str()));

        let h_b = tag_skeleton_simhash64(&peer_b_on_a.body);
        let h_deny = tag_skeleton_simhash64(&peer_b_denied.body);
        let deny_hamming = hamming_distance(h_b, h_deny);

        let classification = if matches!(peer_b_on_a.status_code, 401 | 403 | 404) {
            "denied_clean"
        } else if peer_b_on_a.status_code == peer_b_denied.status_code
            && deny_hamming <= 3
            && !owner_canary_leaked
            && r_leak < 1.2
        {
            "soft_404_noise"
        } else if (peer_b_on_a.status_code == 200
            && (owner_canary_leaked
                || (r_leak > self.min_leak_ratio && j_schema >= self.min_schema_jaccard)))
            || (owner_a.status_code == 200
                && peer_b_on_a.status_code == 200
                && j_schema >= 0.85
                && r_leak > 1.5
                && dist_b_a < dist_b_deny)
        {
            "bola_idor_candidate"
        } else if peer_b_on_a.status_code == 200
            && peer_b_denied.status_code != 200
            && r_leak > self.min_leak_ratio
        {
            "bfla_candidate"
        } else {
            "denied_clean"
        };

        AuthDiffVerdict {
            url: url.to_owned(),
            method: method.to_owned(),
            classification: classification.to_owned(),
            latent_leak_ratio: r_leak,
            json_schema_jaccard: j_schema,
            owner_canary_leaked,
            double_replay_confirmed,
        }
    }

    /// Evaluates a safe header/method/CORS mutation against a baseline response and jitter pair.
    #[must_use]
    pub fn evaluate_mutation_anomaly(
        &self,
        world_model: &LeJepaWorldModel,
        baseline: &HttpResponseSnapshot,
        mutated: &HttpResponseSnapshot,
        ctrl_pair: (&HttpResponseSnapshot, &HttpResponseSnapshot),
    ) -> MutationAnomalyVerdict {
        let sigma_base = self.measure_jitter(world_model, ctrl_pair.0, ctrl_pair.1);
        let z_base = world_model.encode(&baseline.features);
        let z_mut = world_model.encode(&mutated.features);
        let shift = l2_dist(&z_mut, &z_base) / sigma_base;
        let j_schema = json_schema_jaccard(&baseline.body, &mutated.body);
        let simhash_hamming = hamming_distance(
            tag_skeleton_simhash64(&baseline.body),
            tag_skeleton_simhash64(&mutated.body),
        );
        let anomalous = shift > self.min_mutation_shift
            && (baseline.status_code != mutated.status_code || simhash_hamming > 4);

        MutationAnomalyVerdict {
            anomalous,
            normalized_latent_shift: shift,
            json_schema_jaccard: j_schema,
            simhash_hamming,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lejepa::LeJepaConfig;

    #[test]
    fn diff_fingerprint_detects_bola_and_suppresses_denied_and_spa_soft404() {
        let wm = LeJepaWorldModel::new(LeJepaConfig::default());
        let enc = FeatureEncoder::new();
        let engine = DiffFingerprintEngine::new();

        let owner_body = r#"{"order_id":4891,"owner":"alice+test@acme.invalid","total_cents":9900,"items":[{"sku":"PRO-1"}]}"#;
        let deny_body = r#"{"error":"forbidden","code":"AUTHZ_DENIED"}"#;

        let owner_a = HttpResponseSnapshot::from_raw(
            &enc,
            "https://api.acme.test/v1/orders/4891",
            200,
            Some("application/json".into()),
            &[("content-type".into(), "application/json".into())],
            owner_body,
            25.0,
        );
        let peer_b_leaked = HttpResponseSnapshot::from_raw(
            &enc,
            "https://api.acme.test/v1/orders/4891",
            200,
            Some("application/json".into()),
            &[("content-type".into(), "application/json".into())],
            owner_body,
            26.0,
        );
        let peer_b_denied = HttpResponseSnapshot::from_raw(
            &enc,
            "https://api.acme.test/v1/orders/9999",
            403,
            Some("application/json".into()),
            &[("content-type".into(), "application/json".into())],
            deny_body,
            18.0,
        );

        let verdict_bola = engine.evaluate_auth_diff(
            &wm,
            "https://api.acme.test/v1/orders/4891",
            "GET",
            &owner_a,
            &peer_b_leaked,
            &peer_b_denied,
            None,
            &["alice+test@acme.invalid".into()],
            true,
        );
        assert_eq!(verdict_bola.classification, "bola_idor_candidate");
        assert!(verdict_bola.owner_canary_leaked);
        assert!((verdict_bola.json_schema_jaccard - 1.0).abs() < 1e-6);

        // Properly secured 403 endpoint must classify as denied_clean.
        let verdict_clean = engine.evaluate_auth_diff(
            &wm,
            "https://api.acme.test/v1/orders/4891",
            "GET",
            &owner_a,
            &peer_b_denied,
            &peer_b_denied,
            None,
            &["alice+test@acme.invalid".into()],
            true,
        );
        assert_eq!(verdict_clean.classification, "denied_clean");
        assert!(!verdict_clean.owner_canary_leaked);

        // SPA catch-all 200 OK soft-404 with dynamic request IDs must be suppressed!
        let spa_1 = "<html><head><title>App</title></head><body><div id=\"root\"><p>Not Found</p><span>req-1001</span></div></body></html>";
        let spa_2 = "<html><head><title>App</title></head><body><div id=\"root\"><p>Not Found</p><span>req-9999</span></div></body></html>";
        let canary = HttpResponseSnapshot::from_raw(
            &enc,
            "https://spa.acme.test/nonexistent-canary-xyz",
            200,
            Some("text/html".into()),
            &[],
            spa_1,
            20.0,
        );
        let probe = HttpResponseSnapshot::from_raw(
            &enc,
            "https://spa.acme.test/admin-probe",
            200,
            Some("text/html".into()),
            &[],
            spa_2,
            21.0,
        );
        let s404 = engine.detect_soft_404(&wm, &probe, &canary, 0.25, None);
        assert!(s404.is_soft_404);
        assert_eq!(s404.simhash_hamming, 0);

        // Noisy dynamic-timestamp control pair should NOT trigger a false-positive mutation anomaly.
        let ctrl1 = HttpResponseSnapshot::from_raw(
            &enc,
            "https://api.acme.test/v1/status",
            200,
            Some("application/json".into()),
            &[],
            r#"{"ok":true,"ts":"2026-12-30T10:00:01Z","req":"r-111"}"#,
            20.0,
        );
        let ctrl2 = HttpResponseSnapshot::from_raw(
            &enc,
            "https://api.acme.test/v1/status",
            200,
            Some("application/json".into()),
            &[],
            r#"{"ok":true,"ts":"2026-12-30T10:00:09Z","req":"r-999"}"#,
            22.0,
        );
        let noisy_same = engine.evaluate_mutation_anomaly(&wm, &ctrl1, &ctrl2, (&ctrl1, &ctrl2));
        assert!(!noisy_same.anomalous);

        // Genuine 403 -> 200 privilege bypass mutation triggers anomalous == true.
        let mut_bypass =
            engine.evaluate_mutation_anomaly(&wm, &peer_b_denied, &owner_a, (&ctrl1, &ctrl2));
        assert!(mut_bypass.anomalous);

        // Non-finite +Inf sigma_base must NOT blindly suppress distinct bodies as soft-404.
        let s404_inf = engine.detect_soft_404(&wm, &owner_a, &canary, f32::INFINITY, None);
        assert_eq!(s404_inf.sigma_base, SIGMA_BASE_FLOOR);
        assert!(!s404_inf.is_soft_404);

        // JSON key path extraction & nested array handling.
        let keys = extract_json_key_paths(owner_body).expect("json keys");
        assert!(keys.contains("items[].sku"));
        assert!(extract_json_key_paths("not-json").is_none());
        assert_eq!(json_schema_jaccard("not-json", owner_body), 0.0);
        assert!(engine.measure_jitter(&wm, &ctrl1, &ctrl2) >= SIGMA_BASE_FLOOR);
    }

    #[test]
    fn diff_fingerprint_default_thresholds_and_memory_amplification_cap() {
        // #273 #17: Default must delegate to new() with calibrated non-zero thresholds!
        let def = DiffFingerprintEngine::default();
        let new = DiffFingerprintEngine::new();
        assert_eq!(def.min_leak_ratio, new.min_leak_ratio);
        assert_eq!(def.min_schema_jaccard, new.min_schema_jaccard);
        assert_eq!(def.min_mutation_shift, new.min_mutation_shift);
        assert!(def.min_leak_ratio >= 2.0);
        assert!(def.min_schema_jaccard >= 0.5);
        assert!(def.min_mutation_shift >= 3.0);

        // #273 #32: Nested 140 KiB multi-byte UTF-8 keys + 505 leaf keys stay tightly bounded!
        let big_seg = "é".repeat(50_000); // 100 KiB multi-byte UTF-8 key
        let mut leaves = String::from("{");
        for i in 0..505 {
            if i > 0 {
                leaves.push(',');
            }
            leaves.push_str(&format!("\"leaf_{i}_{big_seg}\":1"));
        }
        leaves.push('}');
        let mut nested = leaves;
        for depth in 0..6 {
            nested = format!("{{\"d{depth}_{big_seg}\":{nested}}}");
        }
        let keys = extract_json_key_paths(&nested).expect("bounded json keys");
        let total_bytes: usize = keys.iter().map(String::len).sum();
        assert!(
            total_bytes <= MAX_JSON_KEY_TOTAL_BYTES,
            "aggregate key bytes {total_bytes} exceeded cap {MAX_JSON_KEY_TOTAL_BYTES}"
        );
        for key in &keys {
            for seg in key.split('.') {
                assert!(
                    seg.len() <= MAX_JSON_KEY_SEGMENT_BYTES,
                    "segment len {} exceeded cap {MAX_JSON_KEY_SEGMENT_BYTES}",
                    seg.len()
                );
            }
        }
    }
}
