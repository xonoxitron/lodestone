//! Offline structural HTTP response fingerprinting and soft-404 baseline comparator
//! ([`BaselineCalibrator`]).
//!
//! Operates strictly offline over captured [`CapturedResponseSnapshot`] records — zero
//! active network probing — combining 64-bit HTML tag-skeleton 3-gram SimHash
//! ([`tag_skeleton_simhash64`], Hamming distance `<= 3`) and sorted top-2-level JSON
//! structural key hashing to build and evaluate [`OriginBaseline`] fingerprints.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use lodestone_core::{hamming_distance, tag_skeleton_simhash64, OriginBaseline};
use serde_json::Value;
use url::Url;

/// Captured HTTP response snapshot supplied offline to [`BaselineCalibrator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedResponseSnapshot {
    /// Captured request URL.
    pub url: String,
    /// Observed HTTP status code.
    pub status_code: u16,
    /// Optional `Content-Type` header value.
    pub content_type: Option<String>,
    /// Captured response body text.
    pub body: String,
}

/// Detailed result of comparing a candidate response snapshot against an [`OriginBaseline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Soft404Verdict {
    /// True if the candidate structurally matches the origin's soft-404 baseline.
    pub is_soft_404: bool,
    /// Hamming distance (`0..=64`) between baseline and candidate SimHashes.
    pub simhash_hamming: u32,
    /// True if both baseline and candidate shared the exact same top-2-level JSON key hash.
    pub json_key_matched: bool,
    /// True if the HTTP status code matched `baseline.status_mode`.
    pub status_matched: bool,
}

/// Offline structural HTTP response fingerprinter and soft-404 comparator.
#[derive(Debug, Clone, Default)]
pub struct BaselineCalibrator;

impl BaselineCalibrator {
    /// Creates a new [`BaselineCalibrator`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Calibrates an [`OriginBaseline`] from one or more captured nonexistent-path response
    /// snapshots for `origin_key`.
    ///
    /// Returns `None` if `snapshots` is empty.
    #[must_use]
    pub fn calibrate(
        &self,
        origin_key: &str,
        snapshots: &[CapturedResponseSnapshot],
        calibrated_at_unix: i64,
    ) -> Option<OriginBaseline> {
        if snapshots.is_empty() {
            return None;
        }

        // 1. Modal status code.
        let mut status_counts: BTreeMap<u16, usize> = BTreeMap::new();
        for snap in snapshots {
            *status_counts.entry(snap.status_code).or_default() += 1;
        }
        let status_mode = status_counts
            .into_iter()
            .max_by_key(|&(_, count)| count)
            .map(|(status, _)| status)
            .unwrap_or(snapshots[0].status_code);

        // 2. Modal normalized content type (lowercased, parameters stripped).
        let mut ct_counts: BTreeMap<String, usize> = BTreeMap::new();
        for snap in snapshots {
            if let Some(ct) = snap
                .content_type
                .as_deref()
                .and_then(normalize_content_type)
            {
                *ct_counts.entry(ct).or_default() += 1;
            }
        }
        let content_type = ct_counts
            .into_iter()
            .max_by_key(|&(_, count)| count)
            .map(|(ct, _)| ct);

        // 3. Detect path reflection across snapshots.
        let reflects_path = snapshots.iter().any(|snap| {
            extract_distinctive_path_token(&snap.url).is_some_and(|tok| snap.body.contains(&tok))
        });

        // 4. Normalize bodies (strip reflected path if needed), compute lengths, SimHashes, JSON key hashes.
        let mut lengths: Vec<u64> = Vec::with_capacity(snapshots.len());
        let mut simhashes: Vec<u64> = Vec::with_capacity(snapshots.len());
        let mut json_hashes: BTreeMap<[u8; 32], usize> = BTreeMap::new();

        for snap in snapshots {
            let norm_body: Cow<'_, str> = if reflects_path {
                strip_reflected_path(&snap.url, &snap.body)
            } else {
                Cow::Borrowed(snap.body.as_str())
            };
            lengths.push(norm_body.len() as u64);
            simhashes.push(tag_skeleton_simhash64(&norm_body));
            if let Some(jh) = json_structural_key_hash(&norm_body) {
                *json_hashes.entry(jh).or_default() += 1;
            }
        }

        let body_len_median = median_u64(&lengths);
        let deviations: Vec<u64> = lengths
            .iter()
            .map(|&len| len.abs_diff(body_len_median))
            .collect();
        let body_len_mad = median_u64(&deviations);

        let tag_simhash = consensus_simhash(&simhashes);
        let json_key_hash = json_hashes
            .into_iter()
            .max_by_key(|&(_, count)| count)
            .filter(|&(_, count)| count * 2 >= snapshots.len())
            .map(|(hash, _)| hash);

        Some(OriginBaseline {
            origin_key: origin_key.to_owned(),
            status_mode,
            content_type,
            body_len_median,
            body_len_mad,
            tag_simhash,
            json_key_hash,
            reflects_path,
            calibrated_at: calibrated_at_unix,
        })
    }

    /// Evaluates whether a captured candidate response structurally matches `baseline`'s
    /// soft-404 fingerprint (SimHash Hamming `<= 3` or matching top-2-level JSON key hash).
    #[must_use]
    pub fn compare(
        &self,
        baseline: &OriginBaseline,
        candidate: &CapturedResponseSnapshot,
    ) -> Soft404Verdict {
        let norm_body: Cow<'_, str> = if baseline.reflects_path {
            strip_reflected_path(&candidate.url, &candidate.body)
        } else {
            Cow::Borrowed(candidate.body.as_str())
        };
        let cand_simhash = tag_skeleton_simhash64(&norm_body);
        let cand_json_hash = json_structural_key_hash(&norm_body);
        let simhash_hamming = hamming_distance(baseline.tag_simhash, cand_simhash);
        let status_matched = candidate.status_code == baseline.status_mode;
        let json_key_matched = match (baseline.json_key_hash, cand_json_hash) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        };
        let is_soft_404 = baseline.matches_soft_404(
            candidate.status_code,
            norm_body.len() as u64,
            cand_simhash,
            cand_json_hash,
        );

        Soft404Verdict {
            is_soft_404,
            simhash_hamming,
            json_key_matched,
            status_matched,
        }
    }
}

/// Computes a deterministic collision-free BLAKE3 digest over the sorted top-2-level JSON
/// structural key paths of `body`, ignoring dynamic scalar values.
///
/// Returns `None` if `body` is not a JSON object or array containing structured keys.
#[must_use]
pub fn json_structural_key_hash(body: &str) -> Option<[u8; 32]> {
    let parsed: Value = serde_json::from_str(body.trim()).ok()?;
    let mut keys: BTreeSet<Vec<String>> = BTreeSet::new();
    let mut path_buf: Vec<String> = Vec::with_capacity(2);
    collect_top2_json_keys(&parsed, &mut path_buf, 0, &mut keys);
    if keys.is_empty() {
        return None;
    }
    // Length-prefix every path and segment so keys containing `.` or `\n` can never collide.
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"lodestone.json_keys/v2\0");
    for path in &keys {
        hasher.update(&(path.len() as u32).to_be_bytes());
        for seg in path {
            hasher.update(&(seg.len() as u32).to_be_bytes());
            hasher.update(seg.as_bytes());
        }
    }
    let digest = hasher.finalize();
    let mut out = [0_u8; 32];
    out.copy_from_slice(digest.as_bytes());
    Some(out)
}

fn collect_top2_json_keys(
    val: &Value,
    path: &mut Vec<String>,
    depth: usize,
    out: &mut BTreeSet<Vec<String>>,
) {
    if depth >= 2 {
        return;
    }
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                path.push(k.clone());
                out.insert(path.clone());
                collect_top2_json_keys(v, path, depth + 1, out);
                path.pop();
            }
        }
        Value::Array(items) => {
            if let Some(first) = items.first() {
                path.push("[]".to_owned());
                // Increment depth on Array so deeply nested `[[[[...]]]]` cannot recurse unboundedly.
                collect_top2_json_keys(first, path, depth + 1, out);
                path.pop();
            }
        }
        _ => {}
    }
}

fn normalize_content_type(raw: &str) -> Option<String> {
    let base = raw.split(';').next()?.trim().to_ascii_lowercase();
    if base.is_empty() {
        None
    } else {
        Some(base)
    }
}

fn extract_distinctive_path_token(raw_url: &str) -> Option<String> {
    let parsed = Url::parse(raw_url).ok()?;
    parsed
        .path_segments()?
        .rfind(|seg| seg.len() >= 6)
        .map(str::to_owned)
}

fn strip_reflected_path<'a>(raw_url: &str, body: &'a str) -> Cow<'a, str> {
    match extract_distinctive_path_token(raw_url) {
        Some(tok) if !tok.is_empty() && body.contains(&tok) => {
            Cow::Owned(body.replace(&tok, "[PATH]"))
        }
        _ => Cow::Borrowed(body),
    }
}

fn median_u64(values: &[u64]) -> u64 {
    if values.is_empty() {
        return 0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] / 2)
            .saturating_add(sorted[mid] / 2)
            .saturating_add((sorted[mid - 1] % 2 + sorted[mid] % 2) / 2)
    }
}

fn consensus_simhash(hashes: &[u64]) -> u64 {
    if hashes.len() == 1 {
        return hashes[0];
    }
    let mut out = 0_u64;
    let threshold = hashes.len().div_ceil(2);
    for bit in 0..64 {
        let ones = hashes.iter().filter(|&&h| (h >> bit) & 1 == 1).count();
        if ones >= threshold {
            out |= 1_u64 << bit;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_calibrator_suppresses_spa_html_and_json_soft_404s_while_passing_real_pages() {
        let calibrator = BaselineCalibrator::new();

        // 1. SPA HTML soft-404 with path reflection & dynamic request IDs.
        let html_probes = vec![
            CapturedResponseSnapshot {
                url: "https://spa.acme.test/nonexistent-probe-alpha123".into(),
                status_code: 200,
                content_type: Some("text/html; charset=utf-8".into()),
                body: "<html><head><title>App</title></head><body><main><div class=\"nf\">\
                       <h1>Missing /nonexistent-probe-alpha123</h1><span>req-1001</span>\
                       </div></main></body></html>"
                    .into(),
            },
            CapturedResponseSnapshot {
                url: "https://spa.acme.test/nonexistent-probe-beta456".into(),
                status_code: 200,
                content_type: Some("text/html; charset=utf-8".into()),
                body: "<html><head><title>App</title></head><body><main><div class=\"nf\">\
                       <h1>Missing /nonexistent-probe-beta456</h1><span>req-2002</span>\
                       </div></main></body></html>"
                    .into(),
            },
        ];

        let baseline = calibrator
            .calibrate("https://spa.acme.test:443", &html_probes, 1_760_000_000)
            .expect("html baseline");
        assert!(baseline.reflects_path);
        assert_eq!(baseline.status_mode, 200);
        assert_eq!(baseline.content_type.as_deref(), Some("text/html"));

        let soft404_candidate = CapturedResponseSnapshot {
            url: "https://spa.acme.test/nonexistent-probe-gamma789".into(),
            status_code: 200,
            content_type: Some("text/html".into()),
            body: "<html><head><title>App</title></head><body><main><div class=\"nf\">\
                   <h1>Missing /nonexistent-probe-gamma789</h1><span>req-9999</span>\
                   </div></main></body></html>"
                .into(),
        };
        let v_soft = calibrator.compare(&baseline, &soft404_candidate);
        assert!(v_soft.is_soft_404);
        assert!(v_soft.simhash_hamming <= 3);

        let real_page = CapturedResponseSnapshot {
            url: "https://spa.acme.test/admin/settings".into(),
            status_code: 200,
            content_type: Some("text/html".into()),
            body: "<html><head><title>Admin</title></head><body><nav><ul><li>Users</li>\
                   <li>Keys</li></ul></nav><form><fieldset><label>Org</label><input/>\
                   <select><option>A</option></select><button>Save</button></fieldset></form>\
                   <table><thead><tr><th>ID</th></tr></thead><tbody><tr><td>1</td></tr></tbody>\
                   </table></body></html>"
                .into(),
        };
        let v_real = calibrator.compare(&baseline, &real_page);
        assert!(!v_real.is_soft_404);
        assert!(v_real.simhash_hamming > 3);

        // 2. JSON API soft-404 with identical top-2-level error schema.
        let json_probes = vec![
            CapturedResponseSnapshot {
                url: "https://api.acme.test/v1/missing-aaa111".into(),
                status_code: 200,
                content_type: Some("application/json".into()),
                body: r#"{"ok":false,"error":{"code":"NOT_FOUND","trace":"tr-1111"}}"#.into(),
            },
            CapturedResponseSnapshot {
                url: "https://api.acme.test/v1/missing-bbb222".into(),
                status_code: 200,
                content_type: Some("application/json".into()),
                body: r#"{"ok":false,"error":{"code":"NOT_FOUND","trace":"tr-2222"}}"#.into(),
            },
        ];
        let json_base = calibrator
            .calibrate("https://api.acme.test:443", &json_probes, 1_760_000_000)
            .expect("json baseline");
        assert!(json_base.json_key_hash.is_some());

        let json_soft = CapturedResponseSnapshot {
            url: "https://api.acme.test/v1/missing-ccc333".into(),
            status_code: 200,
            content_type: Some("application/json".into()),
            body: r#"{"ok":false,"error":{"code":"NOT_FOUND","trace":"tr-9999"}}"#.into(),
        };
        let v_json = calibrator.compare(&json_base, &json_soft);
        assert!(v_json.is_soft_404);
        assert!(v_json.json_key_matched);
    }

    #[test]
    fn baseline_json_mismatch_and_length_tolerance_do_not_fall_through_to_simhash() {
        let calibrator = BaselineCalibrator::new();
        let probes = vec![CapturedResponseSnapshot {
            url: "https://api.acme.test/v1/missing".into(),
            status_code: 200,
            content_type: Some("application/json".into()),
            body: r#"{"error":{"code":"NOT_FOUND","msg":"missing"}}"#.into(),
        }];
        let base = calibrator
            .calibrate("https://api.acme.test:443", &probes, 1_760_000_000)
            .expect("base");

        // 1. Different JSON schema with same HTTP 200 and same empty HTML tag skeleton MUST NOT
        //    fall through to SimHash and falsely suppress a real API response!
        let real_json = CapturedResponseSnapshot {
            url: "https://api.acme.test/v1/users/1".into(),
            status_code: 200,
            content_type: Some("application/json".into()),
            body: r#"{"user":{"id":1,"role":"admin"}}"#.into(),
        };
        let v_real = calibrator.compare(&base, &real_json);
        assert!(!v_real.json_key_matched);
        assert!(!v_real.is_soft_404);

        // 2. Matching JSON schema whose body length vastly exceeds tolerance MUST NOT fall through!
        let huge_same_schema = CapturedResponseSnapshot {
            url: "https://api.acme.test/v1/huge".into(),
            status_code: 200,
            content_type: Some("application/json".into()),
            body: format!(
                r#"{{"error":{{"code":"NOT_FOUND","msg":"{}"}}}}"#,
                "x".repeat(512)
            ),
        };
        let v_huge = calibrator.compare(&base, &huge_same_schema);
        assert!(v_huge.json_key_matched);
        assert!(!v_huge.is_soft_404);
    }

    #[test]
    fn json_structural_key_hash_handles_deep_arrays_avoids_collisions_and_empty_calibrate() {
        let calibrator = BaselineCalibrator::new();
        assert!(calibrator
            .calibrate("https://empty.test:443", &[], 0)
            .is_none());

        // Deep nested arrays stop cleanly at depth == 2 (no stack blowup).
        let deep = format!("{}{{\"k\":1}}{}", "[".repeat(128), "]".repeat(128));
        assert!(json_structural_key_hash(&deep).is_none());
        assert!(json_structural_key_hash(r#"[{"k":1}]"#).is_some());

        // Keys containing `.` or `\n` MUST NOT collide with nested objects or sibling keys!
        let h_dot_flat = json_structural_key_hash(r#"{"a.b":1}"#).expect("dot flat");
        let h_dot_nested = json_structural_key_hash(r#"{"a":{"b":1}}"#).expect("dot nested");
        assert_ne!(h_dot_flat, h_dot_nested);

        let h_nl_flat = json_structural_key_hash(r#"{"a\nb":1}"#).expect("nl flat");
        let h_nl_pair = json_structural_key_hash(r#"{"a":1,"b":1}"#).expect("nl pair");
        assert_ne!(h_nl_flat, h_nl_pair);

        // Non-JSON plain text returns None.
        assert!(json_structural_key_hash("plain text body").is_none());
        assert!(json_structural_key_hash("12345").is_none());
    }

    #[test]
    fn baseline_consensus_simhash_even_median_overflow_safety_and_status_mismatch() {
        // Overflow-safe even median near u64::MAX.
        assert_eq!(median_u64(&[u64::MAX - 2, u64::MAX]), u64::MAX - 1);
        assert_eq!(median_u64(&[]), 0);

        let calibrator = BaselineCalibrator::new();
        let probes = vec![
            CapturedResponseSnapshot {
                url: "https://static.acme.test/nf-1".into(),
                status_code: 404,
                content_type: Some("TEXT/HTML; charset=UTF-8".into()),
                body: "<html><body><p>Not Found</p></body></html>".into(),
            },
            CapturedResponseSnapshot {
                url: "https://static.acme.test/nf-2".into(),
                status_code: 404,
                content_type: Some("text/html".into()),
                body: "<html><body><p>Not Found</p></body></html>".into(),
            },
            CapturedResponseSnapshot {
                url: "https://static.acme.test/nf-3".into(),
                status_code: 200,
                content_type: Some("text/plain".into()),
                body: "<html><body><div>Outlier</div></body></html>".into(),
            },
        ];
        let base = calibrator
            .calibrate("https://static.acme.test:443", &probes, 100)
            .expect("base");
        assert_eq!(base.status_mode, 404);
        assert_eq!(base.content_type.as_deref(), Some("text/html"));
        assert!(!base.reflects_path);

        let status_diff = CapturedResponseSnapshot {
            url: "https://static.acme.test/ok".into(),
            status_code: 200,
            content_type: Some("text/html".into()),
            body: "<html><body><p>Not Found</p></body></html>".into(),
        };
        let verdict = calibrator.compare(&base, &status_diff);
        assert!(!verdict.status_matched);
        assert!(!verdict.is_soft_404);
    }
}
