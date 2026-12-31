//! Structural soft-404 baseline DTOs, multi-role auth profiles, Venn-Abers calibration,
//! Conformal Risk Control metrics, STADS optimal-stopping verdicts, duplicate-risk scoring,
//! chain findings, and fleet delta sync.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use crate::jcs::blake3_prefix_u64;

/// Cached per-origin structural baseline (`24h` TTL) shared across crawl, parameter
/// discovery, multi-role auth auditing, and replay oracles to suppress SPA/dynamic soft-404s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OriginBaseline {
    /// Canonical origin key (`scheme://host:port`).
    pub origin_key: String,
    /// Modal HTTP status code returned for nonexistent paths.
    pub status_mode: u16,
    /// Typical response content type (lowercased, without charset parameters).
    pub content_type: Option<String>,
    /// Median body byte length across calibration probes.
    pub body_len_median: u64,
    /// Median absolute deviation (MAD) of body length across calibration probes.
    pub body_len_mad: u64,
    /// 64-bit HTML tag-skeleton 3-gram SimHash (ignores dynamic text/nonces/CSRF tokens).
    pub tag_simhash: u64,
    /// Optional BLAKE3 digest of sorted top-2-level JSON error keys.
    pub json_key_hash: Option<[u8; 32]>,
    /// True if calibration responses reflect the requested URL path back into the body.
    pub reflects_path: bool,
    /// UNIX timestamp (seconds) when calibrated.
    pub calibrated_at: i64,
}

impl OriginBaseline {
    /// Returns `true` if a candidate response structurally matches this origin's soft-404 baseline.
    ///
    /// When both baseline and candidate carry JSON key-tree hashes, the JSON comparison is
    /// authoritative (a differing JSON schema or out-of-tolerance body length returns `false`
    /// immediately rather than falling through to tag SimHash).
    #[must_use]
    pub fn matches_soft_404(
        &self,
        status: u16,
        body_len: u64,
        candidate_simhash: u64,
        candidate_json_key_hash: Option<[u8; 32]>,
    ) -> bool {
        if status != self.status_mode {
            return false;
        }
        if let (Some(base_j), Some(cand_j)) = (self.json_key_hash, candidate_json_key_hash) {
            if base_j != cand_j {
                return false;
            }
            let tol = ((self.body_len_median as f64) * 0.05)
                .max((self.body_len_mad as f64) * 3.0)
                .max(32.0);
            let tol_u64 = if tol.is_finite() && tol >= 0.0 {
                tol.min(u64::MAX as f64) as u64
            } else {
                u64::MAX
            };
            return body_len.abs_diff(self.body_len_median) <= tol_u64;
        }
        hamming_distance(self.tag_simhash, candidate_simhash) <= 3
    }
}

/// Computes the Hamming distance (`0..=64`) between two 64-bit SimHash fingerprints.
#[must_use]
pub const fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

const FNV1A_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01B3;
const MAX_RING_TOKEN_LEN: usize = 24;

#[inline]
const fn fnv1a_byte(mut h: u64, byte: u8) -> u64 {
    h ^= byte as u64;
    h.wrapping_mul(FNV1A_PRIME)
}

#[inline]
fn fnv1a_slice(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = fnv1a_byte(h, b);
    }
    h
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn simhash_accumulate(accum: &mut [i16; 64], hash: u64) {
    let mut bits = hash;
    for slot in accum.iter_mut() {
        *slot = slot.wrapping_add(((bits & 1) as i16) * 2 - 1);
        bits >>= 1;
    }
}

#[inline]
fn finalize_simhash(accum: &[i16; 64]) -> u64 {
    let mut out = 0_u64;
    for (bit, &val) in accum.iter().enumerate() {
        if val >= 0 {
            out |= 1_u64 << bit;
        }
    }
    out
}

/// Zero-allocation stack-resident 3-token sliding ring for SimHash 3-gram accumulation.
struct ShingleRing {
    buf: [[u8; MAX_RING_TOKEN_LEN]; 3],
    lens: [u8; 3],
    seen: usize,
    accum: [i16; 64],
}

impl ShingleRing {
    const fn new() -> Self {
        Self {
            buf: [[0; MAX_RING_TOKEN_LEN]; 3],
            lens: [0; 3],
            seen: 0,
            accum: [0; 64],
        }
    }

    #[inline]
    fn push(&mut self, token: &[u8]) {
        let len = token.len().min(MAX_RING_TOKEN_LEN);
        if len == 0 {
            return;
        }
        let slot = self.seen % 3;
        self.buf[slot][..len].copy_from_slice(&token[..len]);
        self.lens[slot] = len as u8;
        self.seen += 1;

        if self.seen >= 3 {
            let i0 = self.seen % 3;
            let i1 = (self.seen + 1) % 3;
            let i2 = (self.seen + 2) % 3;
            let mut h = FNV1A_OFFSET;
            h = fnv1a_slice(h, &self.buf[i0][..usize::from(self.lens[i0])]);
            h = fnv1a_byte(h, b'|');
            h = fnv1a_slice(h, &self.buf[i1][..usize::from(self.lens[i1])]);
            h = fnv1a_byte(h, b'|');
            h = fnv1a_slice(h, &self.buf[i2][..usize::from(self.lens[i2])]);
            simhash_accumulate(&mut self.accum, splitmix64(h));
        }
    }

    #[inline]
    fn hash_underfilled(&self) -> u64 {
        let mut h = FNV1A_OFFSET;
        let count = self.seen.min(2);
        for idx in 0..count {
            if idx > 0 {
                h = fnv1a_byte(h, b'|');
            }
            h = fnv1a_slice(h, &self.buf[idx][..usize::from(self.lens[idx])]);
        }
        splitmix64(h)
    }
}

fn find_raw_text_tag_close(bytes: &[u8], from: usize, tag: &[u8]) -> usize {
    let len = bytes.len();
    let mut j = from;
    while j + 2 + tag.len() <= len {
        if bytes[j] == b'<' && bytes[j + 1] == b'/' {
            let mut k = j + 2;
            while k < len && bytes[k].is_ascii_whitespace() {
                k += 1;
            }
            let end = k + tag.len();
            if end <= len && bytes[k..end].eq_ignore_ascii_case(tag) {
                let boundary_ok =
                    end == len || matches!(bytes[end], b'>' | b'/' | b' ' | b'\t' | b'\r' | b'\n');
                if boundary_ok {
                    return j;
                }
            }
        }
        j += 1;
    }
    len
}

fn is_likely_dynamic_nonce_token(tok: &[u8]) -> bool {
    if tok.is_empty() || tok.iter().all(u8::is_ascii_digit) {
        return true;
    }
    // Suppress long pure-hex tokens (request IDs, SHA/UUID fragments, CSRF tokens).
    tok.len() >= 12
        && tok.iter().all(|b| b.is_ascii_hexdigit() || *b == b'-')
        && tok.iter().any(u8::is_ascii_digit)
}

/// Zero-DOM, zero-heap-allocation streaming 64-bit HTML tag-skeleton 3-gram SimHash.
///
/// Extracts lowercase HTML tag tokens (`<div>`, `</div>`, `<input>`, ...) while skipping
/// HTML comments and raw `<script>`/`<style>` interiors (so dynamic text, JS comparisons,
/// nonces, CSRF tokens, and request IDs never perturb the structural fingerprint). Hashes
/// sliding 3-grams through SplitMix64(FNV-1a) into a stack-resident branchless `[i16; 64]`
/// accumulator. Falls back to tokenizing non-numeric ASCII word shapes for plain-text/JSON
/// bodies so every response receives a stable 64-bit structural signature.
#[must_use]
pub fn tag_skeleton_simhash64(body: &str) -> u64 {
    let mut ring = ShingleRing::new();
    let bytes = body.as_bytes();
    let len = bytes.len();
    let mut i = 0_usize;
    let mut tok = [0_u8; MAX_RING_TOKEN_LEN];

    while i < len && ring.seen < 4096 {
        if bytes[i] == b'<' {
            // Skip HTML comments (`<!-- ... -->` or `--!>`).
            if i + 4 <= len && &bytes[i..i + 4] == b"<!--" {
                i += 4;
                let mut closed = false;
                while i + 2 < len {
                    if bytes[i] == b'-' && bytes[i + 1] == b'-' {
                        if bytes[i + 2] == b'>' {
                            i += 3;
                            closed = true;
                            break;
                        }
                        if i + 3 < len && bytes[i + 2] == b'!' && bytes[i + 3] == b'>' {
                            i += 4;
                            closed = true;
                            break;
                        }
                    }
                    i += 1;
                }
                if !closed {
                    i = len;
                }
                continue;
            }

            let mut j = i + 1;
            let mut tlen = 0_usize;
            let mut is_closing = false;
            if j < len && bytes[j] == b'/' {
                tok[0] = b'/';
                tlen = 1;
                is_closing = true;
                j += 1;
            }
            // Only accept tags whose first name byte is an ASCII letter (ignores `<!DOCTYPE>`,
            // `<?xml>`, or stray `<` characters).
            if j < len && bytes[j].is_ascii_alphabetic() {
                while j < len
                    && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'-' || bytes[j] == b':')
                {
                    if tlen < MAX_RING_TOKEN_LEN {
                        tok[tlen] = bytes[j].to_ascii_lowercase();
                        tlen += 1;
                    }
                    j += 1;
                }
                let tag_slice = &tok[..tlen];
                ring.push(tag_slice);

                while j < len && bytes[j] != b'>' {
                    j += 1;
                }
                if j < len {
                    j += 1;
                }

                // Skip raw text inside `<script>...</script>` and `<style>...</style>`.
                if !is_closing && (tag_slice == b"script" || tag_slice == b"style") {
                    j = find_raw_text_tag_close(bytes, j, tag_slice);
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }

    // Fallback for plain-text / JSON bodies with fewer than 3 HTML tags.
    if ring.seen < 3 {
        let mut fallback_count = 0_usize;
        let mut pos = 0_usize;
        while pos < len && fallback_count < 512 {
            while pos < len
                && !bytes[pos].is_ascii_alphanumeric()
                && bytes[pos] != b'_'
                && bytes[pos] != b'-'
            {
                pos += 1;
            }
            let start = pos;
            while pos < len
                && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_' || bytes[pos] == b'-')
            {
                pos += 1;
            }
            if pos > start {
                let raw_tok = &bytes[start..pos];
                if !is_likely_dynamic_nonce_token(raw_tok) {
                    let tlen = raw_tok.len().min(MAX_RING_TOKEN_LEN);
                    for (idx, &b) in raw_tok[..tlen].iter().enumerate() {
                        tok[idx] = b.to_ascii_lowercase();
                    }
                    ring.push(&tok[..tlen]);
                    fallback_count += 1;
                }
            }
        }
        if ring.seen == 0 {
            return blake3_prefix_u64(bytes);
        }
    }

    if ring.seen < 3 {
        return ring.hash_underfilled();
    }
    finalize_simhash(&ring.accum)
}

/// Authorized researcher test-account session profile for opt-in read-only BOLA/IDOR/BFLA
/// differential auditing. Header values are scrubbed on drop via [`Zeroizing`].
#[derive(Clone)]
pub struct AuthProfile {
    /// Human-readable role identifier (e.g. `"unauth"`, `"user_a"`, `"user_b"`, `"low_priv"`).
    pub role_name: String,
    /// HTTP headers injected for this authorized test account (e.g. `Authorization`, `Cookie`).
    pub headers: BTreeMap<String, Zeroizing<String>>,
    /// Benign owner-specific canary strings belonging exclusively to this test account
    /// (e.g. test email or tenant slug) used to detect cross-account leakage.
    pub owner_canaries: Vec<String>,
}

impl std::fmt::Debug for AuthProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthProfile")
            .field("role_name", &self.role_name)
            .field("header_keys", &self.headers.keys().collect::<Vec<_>>())
            .field("owner_canary_count", &self.owner_canaries.len())
            .finish()
    }
}

/// Outcome of a multi-role differential authorization audit on an endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuthDiffVerdict {
    /// Canonical tested URL.
    pub url: String,
    /// HTTP method (`GET`, `HEAD`, or `OPTIONS`).
    pub method: String,
    /// Classification (`"bola_idor_candidate"`, `"bfla_candidate"`, `"denied_clean"`, `"soft_404_noise"`).
    pub classification: String,
    /// Latent leak ratio `R_leak` from SIGReg LeJEPA space (`0.0` if neural model inactive).
    pub latent_leak_ratio: f32,
    /// JSON key-tree Jaccard similarity between owner and peer/unauth responses (`0.0..=1.0`).
    pub json_schema_jaccard: f32,
    /// True if an operator-declared `RoleA` canary string appeared in `RoleB` or `Unauth` response.
    pub owner_canary_leaked: bool,
    /// True if a double-replay confirmed the differential was stable across two calls.
    pub double_replay_confirmed: bool,
}

/// Distribution-free Venn-Abers calibrated probability interval.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VennAbersInterval {
    /// Lower isotonic probability `p_0`.
    pub p0: f64,
    /// Upper isotonic probability `p_1`.
    pub p1: f64,
    /// Minimax calibrated probability `p_1 / (1 - p_0 + p_1)`.
    pub p_cal: f64,
    /// Finite-sample epistemic uncertainty width `|p_1 - p_0|`.
    pub uncertainty_width: f64,
}

impl VennAbersInterval {
    /// Constructs a sanitized, invariant-checked [`VennAbersInterval`] from raw bounds `(p0, p1)`.
    ///
    /// Non-finite inputs fall back to `0.5`, bounds are clamped to `[0.0, 1.0]` and ordered so
    /// `p0 <= p1`, and `p_cal = p1 / (1 - p0 + p1)` is guaranteed finite in `[0.0, 1.0]`.
    #[must_use]
    pub fn from_bounds(p0: f64, p1: f64) -> Self {
        let a = if p0.is_finite() {
            p0.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let b = if p1.is_finite() {
            p1.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let lo = a.min(b);
        let hi = a.max(b);
        let denom = 1.0 - lo + hi;
        let p_cal = if denom > 0.0 && denom.is_finite() {
            (hi / denom).clamp(0.0, 1.0)
        } else {
            0.5
        };
        Self {
            p0: lo,
            p1: hi,
            p_cal,
            uncertainty_width: (hi - lo).abs(),
        }
    }
}

/// Continuous calibration and uplift metrics exposed by `lodestone scorecard`, UI, and MCP.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CalibrationMetrics {
    /// Total labeled calibration outcomes observed.
    pub sample_count: u64,
    /// Current Brier score (`lower is better`).
    pub brier_score: f64,
    /// Brier Skill Score vs Tier-0 baseline (`> 0` means AI beats baseline).
    pub brier_skill_score: f64,
    /// 10-bin Expected Calibration Error (`< 0.05` target).
    pub ece: f64,
    /// Median time-to-first-corroborated-bug in seconds on causal delta fast-track.
    pub median_ttfvb_secs: Option<f64>,
    /// Observed false-positive rejection rate (`0.0..=1.0`).
    pub fp_rejection_rate: f64,
    /// Measured $/pod-hour uplift of AI exploitation slice vs exploration counterfactual.
    pub shadow_uplift_ratio: f64,
    /// Cumulative pod-hours saved by STADS optimal stopping.
    pub pod_hours_saved: f64,
    /// True if `AutoDemotionGuard` has clamped AI weight to safe Tier-0 fallback (`0.25`).
    pub auto_demoted: bool,
    /// Active Conformal Risk Control (CRC) calibrated alert threshold `lambda_hat` (`arXiv:2208.02814`).
    #[serde(default)]
    pub crc_threshold: Option<f64>,
    /// Target finite-sample expected false-alert risk ceiling `alpha` (e.g. `0.05`).
    #[serde(default)]
    pub crc_target_alpha: Option<f64>,
    /// Observed empirical false-alert risk under the active CRC / Conformal PID controller.
    #[serde(default)]
    pub crc_empirical_risk: Option<f64>,
}

/// Decision returned by STADS Good-Turing / Chao1 + Pandora's Box optimal stopping.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum StoppingDecision {
    /// Continue probing; expected Value-of-Information exceeds marginal opportunity cost.
    Continue {
        /// Estimated behavioral coverage `C_hat in (0, 1]`.
        coverage_hat: f64,
        /// Good-Turing smoothed novelty probability `p_new`.
        p_new: f64,
        /// Value-of-Information per pod-second.
        voi_per_pod_sec: f64,
    },
    /// Stop probing this `(asset, stage)` and reallocate pod budget to higher-yield work.
    OptimalStop {
        /// Estimated behavioral coverage at stop time.
        coverage_hat: f64,
        /// Smoothed novelty probability at stop time.
        p_new: f64,
        /// Estimated pod-seconds saved by stopping early.
        saved_pod_secs: f64,
        /// Human-readable stop reason (`"voi_below_shadow_price"` or `"consecutive_zero_novelty"`).
        reason: String,
    },
}

/// Calibrated duplicate-risk assessment surfaced in `bounty-report-studio` dossiers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DuplicateRiskScore {
    /// Probability in `[0.0, 1.0]` that this finding overlaps known/disclosed reports.
    pub risk: f64,
    /// Supporting evidence banner (e.g. matching H1 prior-art handles or local finding keys).
    pub banner: String,
    /// Number of overlapping prior-art references found in `boresight` or local store.
    pub prior_art_matches: u32,
}

/// Score of a multi-step compound vulnerability chain synthesized by `ChainGraph`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChainScore {
    /// Combined estimated CVSS v4.0 base score (`0.0..=10.0`).
    pub combined_cvss: f32,
    /// Combined impact rating (`"low"`, `"medium"`, `"high"`, `"critical"`).
    pub combined_severity: String,
    /// Human-readable rule name that linked the capabilities.
    pub rule_name: String,
}

/// Compound finding synthesized by linking two or more corroborated findings or cross-layer signals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChainFinding {
    /// Deterministic BLAKE3 chain identifier.
    pub chain_id: String,
    /// Program identifier.
    pub program_id: String,
    /// Ordered member finding IDs participating in the chain.
    pub member_finding_ids: Vec<String>,
    /// Ordered capability steps (e.g. `["DanglingCnameTakeover", "WildcardSessionCookie", "SessionHijack"]`).
    pub capability_path: Vec<String>,
    /// Combined impact score.
    pub score: ChainScore,
    /// Concise remediation narrative for `bounty-report-studio`.
    pub remediation_summary: String,
}

/// Cryptographically signed logical delta bundle exchanged between brokerless pod shards.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncDeltaBundle {
    /// Schema identifier (`"lodestone.sync-delta/v1"`).
    pub schema: String,
    /// Originating shard index.
    pub source_shard_index: u32,
    /// Total fleet shards at export time.
    pub source_shard_total: u32,
    /// Logical monotonic cursor start (inclusive).
    pub cursor_from: i64,
    /// Logical monotonic cursor end (inclusive).
    pub cursor_to: i64,
    /// Number of JCS JSONL delta records inside `compressed_jsonl_b64`.
    pub record_count: u64,
    /// RFC 6962 Merkle v2 root (BLAKE3 hex) over canonical JSONL lines.
    pub merkle_root_blake3: String,
    /// RFC 6962 Merkle v2 root (SHA-256 hex) over canonical JSONL lines.
    pub merkle_root_sha256: String,
    /// Base64-encoded gzipped RFC 8785 JCS JSONL records.
    pub compressed_jsonl_b64: String,
    /// Optional 64-byte Ed25519 signature (hex) over canonical bundle header + Merkle roots.
    pub signature_ed25519_hex: Option<String>,
    /// Optional 32-byte Ed25519 verifying public key (hex).
    pub signer_pubkey_hex: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_skeleton_simhash_ignores_dynamic_nonces_scripts_and_timestamps() {
        let page_a = "<html><head><title>Not Found</title><script>if (a < b && c < d) { var n='111'; }</script></head><body>\
                      <!-- comment_one <fake> -->\
                      <div class=\"err\"><p>Request ID: req-11111-aaaa</p>\
                      <input type=\"hidden\" name=\"csrf\" value=\"tok_abc123\"/>\
                      <span>2026-12-30T10:00:01Z</span></div></body></html>";
        let page_b = "<html><head><title>Not Found</title><script>if (x < y) { var z='999'; }</script></head><body>\
                      <!-- comment_two <other><tag> -->\
                      <div class=\"err\"><p>Request ID: req-99999-zzzz</p>\
                      <input type=\"hidden\" name=\"csrf\" value=\"tok_xyz789\"/>\
                      <span>2026-12-30T12:45:59Z</span></div></body></html>";
        let ha = tag_skeleton_simhash64(page_a);
        let hb = tag_skeleton_simhash64(page_b);
        assert_eq!(hamming_distance(ha, hb), 0);

        let baseline = OriginBaseline {
            origin_key: "https://app.example.com:443".into(),
            status_mode: 200,
            content_type: Some("text/html".into()),
            body_len_median: page_a.len() as u64,
            body_len_mad: 4,
            tag_simhash: ha,
            json_key_hash: None,
            reflects_path: false,
            calibrated_at: 1_700_000_000,
        };
        assert!(baseline.matches_soft_404(200, page_b.len() as u64, hb, None));
        assert!(!baseline.matches_soft_404(404, page_b.len() as u64, hb, None));
    }

    #[test]
    fn json_soft_404_mismatch_does_not_fall_through_to_simhash() {
        let baseline = OriginBaseline {
            origin_key: "https://api.example.com:443".into(),
            status_mode: 200,
            content_type: Some("application/json".into()),
            body_len_median: 64,
            body_len_mad: 2,
            tag_simhash: 0x1234_5678_9ABC_DEF0,
            json_key_hash: Some([0x11; 32]),
            reflects_path: false,
            calibrated_at: 1_700_000_000,
        };

        // Matching JSON schema within length tolerance => soft 404.
        assert!(baseline.matches_soft_404(200, 68, 0, Some([0x11; 32])));
        // Different JSON key schema MUST return false even if tag_simhash is identical!
        assert!(!baseline.matches_soft_404(200, 64, baseline.tag_simhash, Some([0x22; 32])));
        // Matching JSON schema but vastly different length MUST return false even if tag_simhash matches!
        assert!(!baseline.matches_soft_404(200, 4096, baseline.tag_simhash, Some([0x11; 32])));
    }

    #[test]
    fn simhash_and_origin_baseline_edge_cases() {
        // Empty, numeric-only, 1-tag, 2-tag, and JSON fallback bodies never panic.
        let h_empty = tag_skeleton_simhash64("");
        assert_eq!(h_empty, tag_skeleton_simhash64(""));
        let _ = tag_skeleton_simhash64("12345 67890");
        let _ = tag_skeleton_simhash64("<div>only one</div>");
        let j1 = r#"{"error":"not_found","request_id":"deadbeef1234567890"}"#;
        let j2 = r#"{"error":"not_found","request_id":"cafebabe9876543210"}"#;
        assert_eq!(
            hamming_distance(tag_skeleton_simhash64(j1), tag_skeleton_simhash64(j2)),
            0
        );

        // Extreme body lengths (0 and u64::MAX) never overflow.
        let zero_base = OriginBaseline {
            origin_key: "https://z.example:443".into(),
            status_mode: 200,
            content_type: None,
            body_len_median: 0,
            body_len_mad: 0,
            tag_simhash: 0,
            json_key_hash: Some([0xAA; 32]),
            reflects_path: false,
            calibrated_at: 0,
        };
        assert!(zero_base.matches_soft_404(200, 32, 0, Some([0xAA; 32])));
        assert!(!zero_base.matches_soft_404(200, u64::MAX, 0, Some([0xAA; 32])));
    }

    #[test]
    fn venn_abers_from_bounds_and_calibration_metrics_crc_serde() {
        let va = VennAbersInterval::from_bounds(0.8, 0.2);
        assert!((va.p0 - 0.2).abs() < 1e-12);
        assert!((va.p1 - 0.8).abs() < 1e-12);
        assert!((va.uncertainty_width - 0.6).abs() < 1e-12);
        assert!((va.p_cal - (0.8 / 1.6)).abs() < 1e-12);

        let va_nan = VennAbersInterval::from_bounds(f64::NAN, f64::INFINITY);
        assert!(va_nan.p_cal.is_finite());
        assert!((va_nan.p_cal - 0.5).abs() < 1e-12);

        // Backwards-compatible deserialization when CRC fields are omitted.
        let legacy_json = r#"{
            "sample_count": 10,
            "brier_score": 0.12,
            "brier_skill_score": 0.25,
            "ece": 0.03,
            "median_ttfvb_secs": 42.0,
            "fp_rejection_rate": 0.04,
            "shadow_uplift_ratio": 1.35,
            "pod_hours_saved": 2.5,
            "auto_demoted": false
        }"#;
        let parsed: CalibrationMetrics =
            serde_json::from_str(legacy_json).expect("legacy metrics json");
        assert_eq!(parsed.crc_threshold, None);
        assert_eq!(parsed.crc_target_alpha, None);
        assert_eq!(parsed.crc_empirical_risk, None);
    }

    #[test]
    fn tag_skeleton_simhash64_handles_unclosed_html_comment_cleanly() {
        let base = tag_skeleton_simhash64("<div><span>ok</span></div>");
        let with_unclosed =
            tag_skeleton_simhash64("<div><span>ok</span></div><!-- unclosed tail <p><b>");
        assert_eq!(base, with_unclosed);
        let short_unclosed = tag_skeleton_simhash64("<div><span>ok</span></div><!--ab");
        let tiny_unclosed = tag_skeleton_simhash64("<div><span>ok</span></div><!--");
        let angle_tail = tag_skeleton_simhash64("<div><span>ok</span></div><!--a<p");
        assert_eq!(base, short_unclosed);
        assert_eq!(base, tiny_unclosed);
        assert_eq!(base, angle_tail);

        // HTML5 `--!>` comment close (`L241-246`) & `<style>` raw text skipping & AuthProfile Debug (`L353-359`).
        let with_html5_comment = tag_skeleton_simhash64(
            "<div><!-- html5 --!><style>.a{color:red}</style><span>ok</span></div>",
        );
        let with_style =
            tag_skeleton_simhash64("<div><style>.b{color:blue}</style><span>ok</span></div>");
        assert_eq!(with_html5_comment, with_style);
        assert_ne!(tag_skeleton_simhash64("plain text fallback"), 0);
        assert_ne!(tag_skeleton_simhash64(""), 0);

        let mut hdrs = BTreeMap::new();
        let secret_val = ["Bearer", "auth_profile_secret_99"].join(" ");
        hdrs.insert(
            "Authorization".to_owned(),
            Zeroizing::new(secret_val.clone()),
        );
        let prof = AuthProfile {
            role_name: "user_a".into(),
            headers: hdrs,
            owner_canaries: vec!["canary-a".into()],
        };
        let dbg = format!("{prof:?}");
        assert!(dbg.contains("AuthProfile"));
        assert!(dbg.contains("Authorization"));
        assert!(dbg.contains("owner_canary_count: 1"));
        assert!(!dbg.contains(&secret_val));
    }
}
