//! RFC 6962 odd-node promotion Merkle v2 (`lodestone.merkle.root/v2\0`) + Ed25519
//! (`ed25519-dalek` `verify_strict`) evidence bundle sealing and standalone offline
//! verification with RFC 8785 JCS canonical hashing and [`SecretRedactor`] scrubbing.

use base64::Engine as _;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use lodestone_core::{
    blake3_hex, merkle_root_v2_blake3, merkle_root_v2_sha256, now_unix_secs, sanitize_ansi_cwe150,
    sha256_hex, to_jcs_bytes, EvidenceArtifactLeaf, EvidenceBundleV1, EvidenceError, Finding,
    SecretRedactor, ShardConfig, SyncDeltaBundle, MERKLE_V2_DOMAIN_PREFIX, SYNC_BUNDLE_SCHEMA,
    SYNC_DELTA_SIG_DOMAIN, SYNC_DELTA_SIG_DOMAIN_STR,
};
use rand_core::OsRng;
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use crate::sarif::scrub_for_disclosure;

/// Schema version tag embedded in every sealed [`EvidenceBundleV1`].
pub const EVIDENCE_BUNDLE_SCHEMA: &str = "lodestone.evidence-bundle/v1";

/// Domain separation label bound into the canonical Ed25519 evidence-bundle sealing payload.
pub const EVIDENCE_SEAL_DOMAIN: &str = "lodestone.evidence-bundle.seal/v1";

/// Unified domain separation label bound into the canonical Ed25519 sync-delta signing payload,
/// matching `lodestone_core::SYNC_DELTA_SIG_DOMAIN_STR` and `lodestone-store/src/sync.rs`.
pub const SYNC_DELTA_SEAL_DOMAIN: &str = SYNC_DELTA_SIG_DOMAIN_STR;

/// Hard pre-decode ceiling on `SyncDeltaBundle::compressed_jsonl_b64` length (96 MiB base64),
/// matching `lodestone-store/src/sync.rs::MAX_SYNC_COMPRESSED_B64_BYTES`.
pub const MAX_SYNC_COMPRESSED_B64_BYTES: usize = 96 * 1024 * 1024;

/// Raw artifact input supplied to [`seal_evidence_bundle`] prior to redaction and hashing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawEvidenceArtifact {
    /// Logical artifact file name (e.g., `"replay_positive_1.txt"`, `"repro_recipe.sh"`).
    pub name: String,
    /// Media/MIME type (e.g., `"text/plain"`, `"application/json"`).
    pub media_type: String,
    /// Raw UTF-8 artifact content (scrubbed by [`SecretRedactor`] before sealing).
    pub content: String,
}

/// Verified cryptographic summary returned by [`verify_evidence_bundle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleVerificationReport {
    /// Authenticated finding deduplication key.
    pub finding_key: String,
    /// Number of verified Merkle leaves.
    pub leaf_count: usize,
    /// Verified RFC 6962 Merkle v2 root (BLAKE3 64-hex).
    pub merkle_root_blake3: String,
    /// Verified RFC 6962 Merkle v2 root (SHA-256 64-hex).
    pub merkle_root_sha256: String,
    /// Verified Ed25519 public key (64-hex).
    pub signer_pubkey_hex: String,
    /// True when strict non-malleable Ed25519 verification (`verify_strict`) succeeded.
    pub verified_ed25519_strict: bool,
    /// True when `expected_pubkey` was explicitly pinned and matched `signer_pubkey_hex`.
    /// When `false`, verification authenticated only against the bundle's embedded public key.
    #[serde(default)]
    pub pinned_pubkey_verified: bool,
}

/// Single step in an RFC 6962 Merkle v2 inclusion proof.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProofStep {
    /// 64-hex BLAKE3 sibling digest.
    pub sibling_hex: String,
    /// `true` if the sibling sits on the left (`0x01 || sibling || current`);
    /// `false` if the sibling sits on the right (`0x01 || current || sibling`).
    pub sibling_is_left: bool,
}

/// Standalone RFC 6962 odd-node promotion Merkle v2 inclusion proof (BLAKE3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleInclusionProof {
    /// Zero-based leaf index.
    pub leaf_index: usize,
    /// Total leaves in the tree (bound into Merkle v2 finalization).
    pub total_leaves: usize,
    /// Sibling hashes from bottom to top.
    pub steps: Vec<MerkleProofStep>,
}

/// Canonical payload serialized via RFC 8785 JCS and signed with Ed25519.
#[derive(Debug, Serialize)]
struct BundleSealPayload<'a> {
    domain: &'static str,
    schema: &'a str,
    program_id: &'a str,
    finding_key: &'a str,
    finding: &'a Finding,
    merkle_root_blake3: &'a str,
    merkle_root_sha256: &'a str,
    leaf_count: usize,
    sealed_at_unix: i64,
}

/// Canonical payload for signing a [`SyncDeltaBundle`], matching `lodestone-store/src/sync.rs`
/// (`SyncSigningPayload`) byte-for-byte.
#[derive(Debug, Serialize)]
struct SyncDeltaSealPayload<'a> {
    domain: &'static str,
    schema: &'a str,
    source_shard_index: u32,
    source_shard_total: u32,
    cursor_from: i64,
    cursor_to: i64,
    record_count: u64,
    merkle_root_blake3: &'a str,
    merkle_root_sha256: &'a str,
    compressed_payload_blake3: &'a str,
}

/// Generates a fresh CSPRNG Ed25519 signing key (`OsRng`).
#[must_use]
pub fn generate_signing_key() -> SigningKey {
    SigningKey::generate(&mut OsRng)
}

/// Constructs an Ed25519 [`SigningKey`] from a 32-byte seed, zeroizing temporary copies on drop.
#[must_use]
pub fn signing_key_from_bytes(secret_bytes: &[u8; 32]) -> SigningKey {
    let seed = Zeroizing::new(*secret_bytes);
    SigningKey::from_bytes(&seed)
}

/// Parses a 64-character hex string into an Ed25519 [`VerifyingKey`].
///
/// # Errors
/// Returns [`EvidenceError::IntegrityFailed`] if the hex length or Edwards point encoding is invalid.
pub fn verifying_key_from_hex(pubkey_hex: &str) -> Result<VerifyingKey, EvidenceError> {
    if pubkey_hex.len() != 64 || !pubkey_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(EvidenceError::IntegrityFailed(
            "Ed25519 public key must be exactly 64 hex characters".into(),
        ));
    }
    let raw = hex::decode(pubkey_hex)
        .map_err(|e| EvidenceError::IntegrityFailed(format!("invalid pubkey hex: {e}")))?;
    let key_bytes: [u8; 32] = raw
        .try_into()
        .map_err(|_| EvidenceError::IntegrityFailed("invalid Ed25519 public key length".into()))?;
    VerifyingKey::from_bytes(&key_bytes)
        .map_err(|e| EvidenceError::IntegrityFailed(format!("invalid Ed25519 public key: {e}")))
}

fn scrub_text(redactor: &SecretRedactor, input: &str) -> (String, usize) {
    let no_nul = input.replace('\0', "");
    let clean_ctrl = sanitize_ansi_cwe150(&no_nul);
    let (after_redactor, mut count) = redactor.redact_str(&clean_ctrl);
    let after_disclosure = scrub_for_disclosure(&after_redactor);
    if after_disclosure != after_redactor {
        count = count.saturating_add(1);
    }
    (after_disclosure, count)
}

/// Produces a secret-redacted copy of `finding`, returning `(redacted_finding, total_redactions)`.
#[must_use]
pub fn redact_finding_for_bundle(finding: &Finding) -> (Finding, usize) {
    let redactor = SecretRedactor::new();
    let mut out = finding.clone();
    let mut total = 0_usize;

    {
        let mut apply = |s: &mut String| {
            let (clean, n) = scrub_text(&redactor, s);
            *s = clean;
            total += n;
        };

        apply(&mut out.finding_key);
        apply(&mut out.program_id);
        apply(&mut out.target_url);
        apply(&mut out.rule_id);
        apply(&mut out.matcher_name);
        apply(&mut out.title);
        apply(&mut out.redacted_evidence);
        if let Some(cwe) = out.cwe_id.as_mut() {
            apply(cwe);
        }
        if let Some(cve) = out.cve_id.as_mut() {
            apply(cve);
        }
        if let Some(cvss) = out.cvss_vector.as_mut() {
            apply(cvss);
        }
        if let Some(dup) = out.duplicate_risk.as_mut() {
            apply(&mut dup.banner);
        }
    }

    if let Some(receipt) = out.oracle_receipt.as_mut() {
        receipt.scrub_repro_recipe_with(|recipe| {
            let (clean, n) = scrub_text(&redactor, recipe);
            total += n;
            clean
        });
    }

    (out, total)
}

fn compute_canonical_leaf_bytes(
    artifacts: &[EvidenceArtifactLeaf],
) -> Result<Vec<Vec<u8>>, EvidenceError> {
    let mut encoded = Vec::with_capacity(artifacts.len());
    for leaf in artifacts {
        encoded.push(to_jcs_bytes(leaf)?);
    }
    Ok(encoded)
}

/// Seals a [`Finding`] and raw artifact blobs into a secret-redacted, RFC 6962 Merkle v2
/// (`lodestone.merkle.root/v2\0`), RFC 8785 JCS, Ed25519-signed [`EvidenceBundleV1`].
///
/// Every artifact and finding field passes through [`SecretRedactor`] before hashing or signing.
///
/// # Errors
/// Returns [`EvidenceError`] if RFC 8785 JCS canonicalization fails.
pub fn seal_evidence_bundle(
    finding: &Finding,
    raw_artifacts: &[RawEvidenceArtifact],
    signing_key: &SigningKey,
) -> Result<EvidenceBundleV1, EvidenceError> {
    let redactor = SecretRedactor::new();
    let (redacted_finding, _) = redact_finding_for_bundle(finding);

    let mut leaves = Vec::with_capacity(raw_artifacts.len());
    for raw in raw_artifacts {
        let (clean_name, _) = scrub_text(&redactor, &raw.name);
        let (clean_media, _) = scrub_text(&redactor, &raw.media_type);
        let (clean_content, _) = scrub_text(&redactor, &raw.content);
        let b3 = blake3_hex(clean_content.as_bytes());
        let s256 = sha256_hex(clean_content.as_bytes());
        leaves.push(EvidenceArtifactLeaf {
            name: clean_name,
            media_type: clean_media,
            content: clean_content,
            blake3_hex: b3,
            sha256_hex: s256,
        });
    }

    let leaf_jcs = compute_canonical_leaf_bytes(&leaves)?;
    let merkle_root_blake3 = hex::encode(merkle_root_v2_blake3(&leaf_jcs));
    let merkle_root_sha256 = hex::encode(merkle_root_v2_sha256(&leaf_jcs));
    let sealed_at_unix = now_unix_secs();

    let seal_payload = BundleSealPayload {
        domain: EVIDENCE_SEAL_DOMAIN,
        schema: EVIDENCE_BUNDLE_SCHEMA,
        program_id: &redacted_finding.program_id,
        finding_key: &redacted_finding.finding_key,
        finding: &redacted_finding,
        merkle_root_blake3: &merkle_root_blake3,
        merkle_root_sha256: &merkle_root_sha256,
        leaf_count: leaves.len(),
        sealed_at_unix,
    };
    let seal_bytes = to_jcs_bytes(&seal_payload)?;
    let signature = signing_key.sign(&seal_bytes);
    let pubkey_hex = hex::encode(signing_key.verifying_key().to_bytes());
    let sig_hex = hex::encode(signature.to_bytes());

    Ok(EvidenceBundleV1 {
        schema: EVIDENCE_BUNDLE_SCHEMA.into(),
        program_id: redacted_finding.program_id.clone(),
        finding_key: redacted_finding.finding_key.clone(),
        finding: redacted_finding,
        artifacts: leaves,
        merkle_root_blake3,
        merkle_root_sha256,
        signature_ed25519_hex: Some(sig_hex),
        signer_pubkey_hex: Some(pubkey_hex),
        sealed_at_unix,
    })
}

/// Performs standalone offline fail-closed verification of a sealed [`EvidenceBundleV1`].
///
/// Verifies:
/// 1. Schema version and metadata cross-field binding (`program_id`, `finding_key`).
/// 2. Per-leaf BLAKE3 and SHA-256 content digests.
/// 3. Both RFC 6962 Merkle v2 (`lodestone.merkle.root/v2\0`) roots (BLAKE3 & SHA-256) over
///    RFC 8785 JCS leaf encodings.
/// 4. Strict non-malleable Ed25519 signature verification (`VerifyingKey::verify_strict`) over
///    the JCS-canonicalized sealing payload binding all finding metadata, timestamp, and roots.
///
/// Any 1-byte modification in any leaf, metadata field, Merkle root, public key, or signature
/// fails closed with [`EvidenceError::IntegrityFailed`].
///
/// # Errors
/// Returns [`EvidenceError::IntegrityFailed`] on any cryptographic or structural mismatch.
pub fn verify_evidence_bundle(
    bundle: &EvidenceBundleV1,
    expected_pubkey: Option<&VerifyingKey>,
) -> Result<BundleVerificationReport, EvidenceError> {
    if bundle.schema != EVIDENCE_BUNDLE_SCHEMA {
        return Err(EvidenceError::IntegrityFailed(format!(
            "unsupported evidence bundle schema `{}` (expected `{EVIDENCE_BUNDLE_SCHEMA}`)",
            bundle.schema
        )));
    }
    if bundle.program_id != bundle.finding.program_id {
        return Err(EvidenceError::IntegrityFailed(
            "bundle program_id does not match embedded finding.program_id".into(),
        ));
    }
    if bundle.finding_key != bundle.finding.finding_key {
        return Err(EvidenceError::IntegrityFailed(
            "bundle finding_key does not match embedded finding.finding_key".into(),
        ));
    }

    for (idx, leaf) in bundle.artifacts.iter().enumerate() {
        let computed_b3 = blake3_hex(leaf.content.as_bytes());
        if leaf.blake3_hex != computed_b3 {
            return Err(EvidenceError::IntegrityFailed(format!(
                "artifact leaf[{idx}] (`{}`) BLAKE3 mismatch: expected {}, computed {computed_b3}",
                leaf.name, leaf.blake3_hex
            )));
        }
        let computed_sha256 = sha256_hex(leaf.content.as_bytes());
        if leaf.sha256_hex != computed_sha256 {
            return Err(EvidenceError::IntegrityFailed(format!(
                "artifact leaf[{idx}] (`{}`) SHA-256 mismatch: expected {}, computed {computed_sha256}",
                leaf.name, leaf.sha256_hex
            )));
        }
    }

    let leaf_jcs = compute_canonical_leaf_bytes(&bundle.artifacts)?;
    let recomputed_b3_root = hex::encode(merkle_root_v2_blake3(&leaf_jcs));
    if bundle.merkle_root_blake3 != recomputed_b3_root {
        return Err(EvidenceError::IntegrityFailed(format!(
            "Merkle v2 BLAKE3 root mismatch: expected {}, computed {recomputed_b3_root}",
            bundle.merkle_root_blake3
        )));
    }
    let recomputed_sha256_root = hex::encode(merkle_root_v2_sha256(&leaf_jcs));
    if bundle.merkle_root_sha256 != recomputed_sha256_root {
        return Err(EvidenceError::IntegrityFailed(format!(
            "Merkle v2 SHA-256 root mismatch: expected {}, computed {recomputed_sha256_root}",
            bundle.merkle_root_sha256
        )));
    }

    let sig_hex = bundle.signature_ed25519_hex.as_deref().ok_or_else(|| {
        EvidenceError::IntegrityFailed("missing Ed25519 signature in evidence bundle".into())
    })?;
    let pubkey_hex = bundle.signer_pubkey_hex.as_deref().ok_or_else(|| {
        EvidenceError::IntegrityFailed(
            "missing Ed25519 signer public key in evidence bundle".into(),
        )
    })?;

    if sig_hex.len() != 128 || !sig_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(EvidenceError::IntegrityFailed(
            "Ed25519 signature must be exactly 128 hex characters".into(),
        ));
    }
    let sig_raw = hex::decode(sig_hex)
        .map_err(|e| EvidenceError::IntegrityFailed(format!("invalid signature hex: {e}")))?;
    let sig_bytes: [u8; 64] = sig_raw
        .try_into()
        .map_err(|_| EvidenceError::IntegrityFailed("invalid Ed25519 signature length".into()))?;
    let signature = Signature::from_bytes(&sig_bytes);

    let embedded_vk = verifying_key_from_hex(pubkey_hex)?;
    if let Some(expected_vk) = expected_pubkey {
        if expected_vk.to_bytes() != embedded_vk.to_bytes() {
            return Err(EvidenceError::IntegrityFailed(
                "embedded signer_pubkey_hex does not match expected VerifyingKey".into(),
            ));
        }
    }

    let seal_payload = BundleSealPayload {
        domain: EVIDENCE_SEAL_DOMAIN,
        schema: &bundle.schema,
        program_id: &bundle.program_id,
        finding_key: &bundle.finding_key,
        finding: &bundle.finding,
        merkle_root_blake3: &bundle.merkle_root_blake3,
        merkle_root_sha256: &bundle.merkle_root_sha256,
        leaf_count: bundle.artifacts.len(),
        sealed_at_unix: bundle.sealed_at_unix,
    };
    let seal_bytes = to_jcs_bytes(&seal_payload)?;

    embedded_vk
        .verify_strict(&seal_bytes, &signature)
        .map_err(|e| {
            EvidenceError::IntegrityFailed(format!(
                "Ed25519 strict signature verification failed: {e}"
            ))
        })?;

    Ok(BundleVerificationReport {
        finding_key: bundle.finding_key.clone(),
        leaf_count: bundle.artifacts.len(),
        merkle_root_blake3: recomputed_b3_root,
        merkle_root_sha256: recomputed_sha256_root,
        signer_pubkey_hex: pubkey_hex.to_ascii_lowercase(),
        verified_ed25519_strict: true,
        pinned_pubkey_verified: expected_pubkey.is_some(),
    })
}

/// Builds a standalone RFC 6962 odd-node promotion Merkle v2 inclusion proof (BLAKE3) for leaf
/// `leaf_index` in `bundle`.
///
/// # Errors
/// Returns [`EvidenceError::IntegrityFailed`] if `leaf_index >= bundle.artifacts.len()`.
pub fn build_inclusion_proof_blake3(
    bundle: &EvidenceBundleV1,
    leaf_index: usize,
) -> Result<MerkleInclusionProof, EvidenceError> {
    if leaf_index >= bundle.artifacts.len() {
        return Err(EvidenceError::IntegrityFailed(format!(
            "leaf_index {leaf_index} out of bounds for {} artifact(s)",
            bundle.artifacts.len()
        )));
    }
    let leaf_jcs = compute_canonical_leaf_bytes(&bundle.artifacts)?;
    let total_leaves = leaf_jcs.len();

    let mut level: Vec<[u8; 32]> = leaf_jcs
        .iter()
        .map(|bytes| {
            let mut h = blake3::Hasher::new();
            h.update(&[0x00]);
            h.update(bytes);
            *h.finalize().as_bytes()
        })
        .collect();

    let mut idx = leaf_index;
    let mut steps = Vec::new();
    while level.len() > 1 {
        if idx.is_multiple_of(2) {
            if idx + 1 < level.len() {
                steps.push(MerkleProofStep {
                    sibling_hex: hex::encode(level[idx + 1]),
                    sibling_is_left: false,
                });
            }
        } else {
            steps.push(MerkleProofStep {
                sibling_hex: hex::encode(level[idx - 1]),
                sibling_is_left: true,
            });
        }

        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut i = 0;
        while i < level.len() {
            if i + 1 < level.len() {
                let mut h = blake3::Hasher::new();
                h.update(&[0x01]);
                h.update(&level[i]);
                h.update(&level[i + 1]);
                next.push(*h.finalize().as_bytes());
            } else {
                next.push(level[i]);
            }
            i += 2;
        }
        level = next;
        idx /= 2;
    }

    Ok(MerkleInclusionProof {
        leaf_index,
        total_leaves,
        steps,
    })
}

/// Verifies a standalone [`MerkleInclusionProof`] for `leaf` against `expected_merkle_root_blake3`.
///
/// # Errors
/// Returns [`EvidenceError::IntegrityFailed`] if any step is malformed or the recomputed
/// Merkle v2 root differs from `expected_merkle_root_blake3`.
pub fn verify_inclusion_proof_blake3(
    leaf: &EvidenceArtifactLeaf,
    proof: &MerkleInclusionProof,
    expected_merkle_root_blake3: &str,
) -> Result<(), EvidenceError> {
    if proof.total_leaves == 0 || proof.leaf_index >= proof.total_leaves {
        return Err(EvidenceError::IntegrityFailed(
            "invalid inclusion proof leaf_index or total_leaves".into(),
        ));
    }

    // Derive exact expected RFC 6962 odd-node promotion sibling directions for (leaf_index, total_leaves).
    let mut expected_dirs = Vec::new();
    let mut idx = proof.leaf_index;
    let mut width = proof.total_leaves;
    while width > 1 {
        if idx.is_multiple_of(2) {
            if idx + 1 < width {
                expected_dirs.push(false);
            }
        } else {
            expected_dirs.push(true);
        }
        idx /= 2;
        width = width.div_ceil(2);
    }

    if proof.steps.len() != expected_dirs.len() {
        return Err(EvidenceError::IntegrityFailed(format!(
            "inclusion proof step count mismatch for leaf_index={} in total_leaves={}: expected {}, got {}",
            proof.leaf_index,
            proof.total_leaves,
            expected_dirs.len(),
            proof.steps.len()
        )));
    }

    let leaf_bytes = to_jcs_bytes(leaf)?;
    let mut current = {
        let mut h = blake3::Hasher::new();
        h.update(&[0x00]);
        h.update(&leaf_bytes);
        *h.finalize().as_bytes()
    };

    for (step_idx, (step, &expected_left)) in proof.steps.iter().zip(&expected_dirs).enumerate() {
        if step.sibling_is_left != expected_left {
            return Err(EvidenceError::IntegrityFailed(format!(
                "inclusion proof step[{step_idx}] direction mismatch for leaf_index={}: expected sibling_is_left={expected_left}, got {}",
                proof.leaf_index, step.sibling_is_left
            )));
        }
        let sib_vec = hex::decode(&step.sibling_hex).map_err(|e| {
            EvidenceError::IntegrityFailed(format!("invalid proof sibling hex: {e}"))
        })?;
        let sib: [u8; 32] = sib_vec.try_into().map_err(|_| {
            EvidenceError::IntegrityFailed("proof sibling digest must be 32 bytes".into())
        })?;
        let mut h = blake3::Hasher::new();
        h.update(&[0x01]);
        if step.sibling_is_left {
            h.update(&sib);
            h.update(&current);
        } else {
            h.update(&current);
            h.update(&sib);
        }
        current = *h.finalize().as_bytes();
    }

    let mut fin = blake3::Hasher::new();
    fin.update(MERKLE_V2_DOMAIN_PREFIX);
    fin.update(&(proof.total_leaves as u64).to_be_bytes());
    fin.update(&current);
    let computed = hex::encode(fin.finalize().as_bytes());
    if computed != expected_merkle_root_blake3 {
        return Err(EvidenceError::IntegrityFailed(format!(
            "inclusion proof root mismatch: expected {expected_merkle_root_blake3}, computed {computed}"
        )));
    }
    Ok(())
}

/// Streams standard padded base64 bytes in 8 KiB quantum-aligned chunks into `blake3::Hasher`
/// using an 8 KiB stack buffer (zero heap decode allocation), preserving 100% validation and
/// digest parity with `base64::engine::general_purpose::STANDARD.decode`.
fn stream_base64_blake3_hex(b64: &[u8]) -> Result<String, EvidenceError> {
    const CHUNK_B64_BYTES: usize = 8192; // Exact multiple of 4 (`2048 * 4`), decodes <= 6144 bytes.
    if !b64.len().is_multiple_of(4) {
        return Err(EvidenceError::IntegrityFailed(
            "malformed base64 in sync delta compressed_jsonl_b64: invalid padded length".into(),
        ));
    }

    let mut hasher = blake3::Hasher::new();
    let mut decode_buf = [0_u8; 8192];
    let total_len = b64.len();
    let mut offset = 0_usize;

    for chunk in b64.chunks(CHUNK_B64_BYTES) {
        offset += chunk.len();
        let is_last = offset == total_len;
        if !is_last && chunk.contains(&b'=') {
            return Err(EvidenceError::IntegrityFailed(
                "malformed base64 in sync delta compressed_jsonl_b64: unexpected padding before end of stream"
                    .into(),
            ));
        }
        let written = base64::engine::general_purpose::STANDARD
            .decode_slice(chunk, &mut decode_buf)
            .map_err(|e| {
                EvidenceError::IntegrityFailed(format!(
                    "malformed base64 in sync delta compressed_jsonl_b64: {e}"
                ))
            })?;
        hasher.update(&decode_buf[..written]);
    }

    Ok(hasher.finalize().to_hex().to_string())
}

fn build_sync_delta_signing_bytes(bundle: &SyncDeltaBundle) -> Result<Vec<u8>, EvidenceError> {
    if bundle.schema != SYNC_BUNDLE_SCHEMA {
        return Err(EvidenceError::IntegrityFailed(format!(
            "unsupported sync delta bundle schema `{}` (expected `{SYNC_BUNDLE_SCHEMA}`)",
            bundle.schema
        )));
    }
    ShardConfig::new(bundle.source_shard_index, bundle.source_shard_total).map_err(|e| {
        EvidenceError::IntegrityFailed(format!("invalid sync delta source shard metadata: {e}"))
    })?;
    if bundle.cursor_from < 0 || bundle.cursor_to < bundle.cursor_from {
        return Err(EvidenceError::IntegrityFailed(format!(
            "invalid sync delta cursor range: cursor_from={}, cursor_to={}",
            bundle.cursor_from, bundle.cursor_to
        )));
    }
    if bundle.compressed_jsonl_b64.len() > MAX_SYNC_COMPRESSED_B64_BYTES {
        return Err(EvidenceError::IntegrityFailed(format!(
            "sync delta compressed_jsonl_b64 exceeds cap ({} > {MAX_SYNC_COMPRESSED_B64_BYTES} bytes)",
            bundle.compressed_jsonl_b64.len()
        )));
    }

    let compressed_payload_blake3 =
        stream_base64_blake3_hex(bundle.compressed_jsonl_b64.as_bytes())?;

    let payload = SyncDeltaSealPayload {
        domain: SYNC_DELTA_SIG_DOMAIN_STR,
        schema: &bundle.schema,
        source_shard_index: bundle.source_shard_index,
        source_shard_total: bundle.source_shard_total,
        cursor_from: bundle.cursor_from,
        cursor_to: bundle.cursor_to,
        record_count: bundle.record_count,
        merkle_root_blake3: &bundle.merkle_root_blake3,
        merkle_root_sha256: &bundle.merkle_root_sha256,
        compressed_payload_blake3: &compressed_payload_blake3,
    };
    let jcs = to_jcs_bytes(&payload)?;
    let mut out = Vec::with_capacity(SYNC_DELTA_SIG_DOMAIN.len() + jcs.len());
    out.extend_from_slice(SYNC_DELTA_SIG_DOMAIN);
    out.extend_from_slice(&jcs);
    Ok(out)
}

/// Signs a [`SyncDeltaBundle`] header and Merkle roots with Ed25519 for brokerless shard sync (`#21` Innovation 10),
/// using the unified [`SYNC_DELTA_SIG_DOMAIN`] (`lodestone.sync-delta.sig/v1\0`) wire format matching
/// `lodestone-store/src/sync.rs`.
///
/// # Errors
/// Returns [`EvidenceError`] if schema/shard/cursor/base64 validation or JCS canonicalization fails.
pub fn sign_sync_delta_bundle(
    bundle: &mut SyncDeltaBundle,
    signing_key: &SigningKey,
) -> Result<(), EvidenceError> {
    let bytes = build_sync_delta_signing_bytes(bundle)?;
    let sig = signing_key.sign(&bytes);
    bundle.signature_ed25519_hex = Some(hex::encode(sig.to_bytes()));
    bundle.signer_pubkey_hex = Some(hex::encode(signing_key.verifying_key().to_bytes()));
    Ok(())
}

/// Verifies a signed [`SyncDeltaBundle`] with strict [`SYNC_BUNDLE_SCHEMA`] validation,
/// unified [`SYNC_DELTA_SIG_DOMAIN`] domain separation, and Ed25519 `verify_strict`
/// matching `lodestone-store/src/sync.rs`.
///
/// # Errors
/// Returns [`EvidenceError::IntegrityFailed`] if schema, metadata, base64, key, or signature verification fails.
pub fn verify_sync_delta_bundle(
    bundle: &SyncDeltaBundle,
    expected_pubkey: Option<&VerifyingKey>,
) -> Result<(), EvidenceError> {
    let bytes = build_sync_delta_signing_bytes(bundle)?;

    let sig_hex = bundle.signature_ed25519_hex.as_deref().ok_or_else(|| {
        EvidenceError::IntegrityFailed("missing Ed25519 signature in sync delta bundle".into())
    })?;
    let pk_hex = bundle.signer_pubkey_hex.as_deref().ok_or_else(|| {
        EvidenceError::IntegrityFailed("missing Ed25519 pubkey in sync delta bundle".into())
    })?;
    let vk = verifying_key_from_hex(pk_hex)?;
    if let Some(exp) = expected_pubkey {
        if exp.to_bytes() != vk.to_bytes() {
            return Err(EvidenceError::IntegrityFailed(
                "sync delta signer pubkey mismatch".into(),
            ));
        }
    }
    if sig_hex.len() != 128 || !sig_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(EvidenceError::IntegrityFailed(
            "sync delta Ed25519 signature must be exactly 128 hex characters".into(),
        ));
    }
    let sig_raw = hex::decode(sig_hex)
        .map_err(|e| EvidenceError::IntegrityFailed(format!("invalid sync signature hex: {e}")))?;
    let sig_arr: [u8; 64] = sig_raw
        .try_into()
        .map_err(|_| EvidenceError::IntegrityFailed("invalid sync signature length".into()))?;
    let sig = Signature::from_bytes(&sig_arr);

    vk.verify_strict(&bytes, &sig).map_err(|e| {
        EvidenceError::IntegrityFailed(format!("sync delta Ed25519 verify_strict failed: {e}"))
    })
}

#[cfg(test)]
mod tests {
    use lodestone_core::{FindingSeverity, FindingStatus, Platform};

    use super::*;

    fn sample_finding_with_secret() -> Finding {
        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        Finding {
            finding_key: "f".repeat(64),
            program_id: "hackerone:acme".into(),
            platform: Platform::HackerOne,
            target_url: "https://api.acme.test/v1/profile".into(),
            rule_id: "bola-profile-read".into(),
            matcher_name: "owner_canary".into(),
            title: "Cross-Account Profile Read via Predictable User ID".into(),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            cvss_vector: Some("CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:N/A:N".into()),
            cvss_score: Some(6.5),
            redacted_evidence: format!(
                "Authorization: Bearer super_secret_token_9999999\n{aws_tok}"
            ),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_100,
        }
    }

    #[test]
    fn seal_redacts_secrets_and_verifies_cleanly_including_inclusion_proofs() {
        let sk = generate_signing_key();
        let vk = sk.verifying_key();
        let finding = sample_finding_with_secret();
        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let artifacts = vec![
            RawEvidenceArtifact {
                name: "positive_1.txt".into(),
                media_type: "text/plain".into(),
                content: "GET /v1/profile\nCookie: session=secret_session_value_123456\n200 OK"
                    .into(),
            },
            RawEvidenceArtifact {
                name: "negative_control.txt".into(),
                media_type: "text/plain".into(),
                content: "GET /v1/profile?id=benign\n403 Forbidden".into(),
            },
            RawEvidenceArtifact {
                name: "repro_recipe.sh".into(),
                media_type: "text/x-shellscript".into(),
                content: "curl -sS https://api.acme.test/v1/profile".into(),
            },
        ];

        let bundle = seal_evidence_bundle(&finding, &artifacts, &sk).expect("seal");
        assert!(!bundle
            .finding
            .redacted_evidence
            .contains("super_secret_token_9999999"));
        assert!(!bundle.finding.redacted_evidence.contains(&aws_tok));
        assert!(!bundle.artifacts[0]
            .content
            .contains("secret_session_value_123456"));

        let report = verify_evidence_bundle(&bundle, Some(&vk)).expect("verify");
        assert!(report.verified_ed25519_strict);
        assert_eq!(report.leaf_count, 3);

        for idx in 0..bundle.artifacts.len() {
            let proof = build_inclusion_proof_blake3(&bundle, idx).expect("proof");
            verify_inclusion_proof_blake3(
                &bundle.artifacts[idx],
                &proof,
                &bundle.merkle_root_blake3,
            )
            .expect("inclusion ok");
        }
    }

    #[test]
    fn one_byte_tamper_in_leaf_metadata_or_signature_fails_verification() {
        let sk = generate_signing_key();
        let vk = sk.verifying_key();
        let finding = sample_finding_with_secret();
        let artifacts = vec![
            RawEvidenceArtifact {
                name: "leaf_a.txt".into(),
                media_type: "text/plain".into(),
                content: "alpha payload".into(),
            },
            RawEvidenceArtifact {
                name: "leaf_b.txt".into(),
                media_type: "text/plain".into(),
                content: "beta payload".into(),
            },
        ];
        let bundle = seal_evidence_bundle(&finding, &artifacts, &sk).expect("seal");
        assert!(verify_evidence_bundle(&bundle, Some(&vk)).is_ok());

        // 1. 1-byte tamper in leaf content
        let mut t_leaf = bundle.clone();
        t_leaf.artifacts[0].content.replace_range(0..1, "A");
        assert!(verify_evidence_bundle(&t_leaf, Some(&vk)).is_err());

        // 2. 1-byte tamper in leaf name (even if content hashes still match)
        let mut t_leaf_name = bundle.clone();
        t_leaf_name.artifacts[0].name = "leaf_z.txt".into();
        assert!(verify_evidence_bundle(&t_leaf_name, Some(&vk)).is_err());

        // 3. 1-byte tamper in finding metadata (title)
        let mut t_meta = bundle.clone();
        t_meta.finding.title.replace_range(0..1, "c");
        assert!(verify_evidence_bundle(&t_meta, Some(&vk)).is_err());

        // 4. 1-byte tamper in sealed_at_unix metadata
        let mut t_ts = bundle.clone();
        t_ts.sealed_at_unix += 1;
        assert!(verify_evidence_bundle(&t_ts, Some(&vk)).is_err());

        // 5. 1-byte tamper in Ed25519 signature (flip 1 hex nibble)
        let mut t_sig = bundle.clone();
        let mut sig_chars: Vec<char> = t_sig
            .signature_ed25519_hex
            .as_ref()
            .expect("sig")
            .chars()
            .collect();
        sig_chars[0] = if sig_chars[0] == 'a' { 'b' } else { 'a' };
        t_sig.signature_ed25519_hex = Some(sig_chars.into_iter().collect());
        assert!(verify_evidence_bundle(&t_sig, Some(&vk)).is_err());

        // 6. Wrong expected verifying key fails
        let other_vk = generate_signing_key().verifying_key();
        assert!(verify_evidence_bundle(&bundle, Some(&other_vk)).is_err());

        // 7. Missing signature fails closed
        let mut unsigned = bundle.clone();
        unsigned.signature_ed25519_hex = None;
        assert!(verify_evidence_bundle(&unsigned, None).is_err());
    }

    #[test]
    fn sync_delta_bundle_sign_verify_and_tamper_detection() {
        let sk = generate_signing_key();
        let vk = sk.verifying_key();
        let mut delta = SyncDeltaBundle {
            schema: "lodestone.sync-delta/v1".into(),
            source_shard_index: 0,
            source_shard_total: 4,
            cursor_from: 100,
            cursor_to: 125,
            record_count: 12,
            merkle_root_blake3: "a".repeat(64),
            merkle_root_sha256: "b".repeat(64),
            compressed_jsonl_b64:
                "H4sIAAAAAAAAA6tWKkktLlGyUlAqS8wpTtVRKi1OLUpVslIyNDJWqAUAk0k0hSIAAAA=".into(),
            signature_ed25519_hex: None,
            signer_pubkey_hex: None,
        };
        assert!(verify_sync_delta_bundle(&delta, Some(&vk)).is_err());
        sign_sync_delta_bundle(&mut delta, &sk).expect("sign sync delta");
        verify_sync_delta_bundle(&delta, Some(&vk)).expect("verify sync delta");

        // 1-byte tamper in compressed payload fails verification.
        let mut tampered_payload = delta.clone();
        tampered_payload
            .compressed_jsonl_b64
            .replace_range(0..1, "I");
        assert!(verify_sync_delta_bundle(&tampered_payload, Some(&vk)).is_err());

        // 1-byte tamper in cursor metadata fails verification.
        let mut tampered_cursor = delta;
        tampered_cursor.cursor_to += 1;
        assert!(verify_sync_delta_bundle(&tampered_cursor, Some(&vk)).is_err());
    }

    #[test]
    fn inclusion_proof_rejects_forged_leaf_index_flipped_direction_and_extra_steps() {
        let sk = generate_signing_key();
        let finding = sample_finding_with_secret();

        // 2-leaf tree [L0, L1]: mutating L1's leaf_index from 1 -> 0 must fail closed!
        let bundle_2 = seal_evidence_bundle(
            &finding,
            &[
                RawEvidenceArtifact {
                    name: "l0.txt".into(),
                    media_type: "text/plain".into(),
                    content: "leaf zero".into(),
                },
                RawEvidenceArtifact {
                    name: "l1.txt".into(),
                    media_type: "text/plain".into(),
                    content: "leaf one".into(),
                },
            ],
            &sk,
        )
        .expect("seal 2-leaf");
        let proof_l1 = build_inclusion_proof_blake3(&bundle_2, 1).expect("proof l1");
        verify_inclusion_proof_blake3(
            &bundle_2.artifacts[1],
            &proof_l1,
            &bundle_2.merkle_root_blake3,
        )
        .expect("valid l1 proof");

        let mut forged_idx = proof_l1.clone();
        forged_idx.leaf_index = 0;
        assert!(verify_inclusion_proof_blake3(
            &bundle_2.artifacts[1],
            &forged_idx,
            &bundle_2.merkle_root_blake3,
        )
        .is_err());

        // Flipped sibling_is_left direction must fail closed.
        let mut flipped_dir = proof_l1.clone();
        flipped_dir.steps[0].sibling_is_left = !flipped_dir.steps[0].sibling_is_left;
        assert!(verify_inclusion_proof_blake3(
            &bundle_2.artifacts[1],
            &flipped_dir,
            &bundle_2.merkle_root_blake3,
        )
        .is_err());

        // Extra step must fail closed.
        let mut extra_step = proof_l1;
        extra_step.steps.push(MerkleProofStep {
            sibling_hex: "0".repeat(64),
            sibling_is_left: false,
        });
        assert!(verify_inclusion_proof_blake3(
            &bundle_2.artifacts[1],
            &extra_step,
            &bundle_2.merkle_root_blake3,
        )
        .is_err());

        // 3-leaf odd-promotion tree: L2 has 1 step, L0 has 2 steps — forging L2 as index 0 fails.
        let bundle_3 = seal_evidence_bundle(
            &finding,
            &[
                RawEvidenceArtifact {
                    name: "a.txt".into(),
                    media_type: "text/plain".into(),
                    content: "alpha".into(),
                },
                RawEvidenceArtifact {
                    name: "b.txt".into(),
                    media_type: "text/plain".into(),
                    content: "beta".into(),
                },
                RawEvidenceArtifact {
                    name: "c.txt".into(),
                    media_type: "text/plain".into(),
                    content: "gamma".into(),
                },
            ],
            &sk,
        )
        .expect("seal 3-leaf");
        let mut forged_l2_as_l0 = build_inclusion_proof_blake3(&bundle_3, 2).expect("proof l2");
        assert_eq!(forged_l2_as_l0.steps.len(), 1);
        forged_l2_as_l0.leaf_index = 0;
        assert!(verify_inclusion_proof_blake3(
            &bundle_3.artifacts[2],
            &forged_l2_as_l0,
            &bundle_3.merkle_root_blake3,
        )
        .is_err());
    }

    #[test]
    fn merkle_trees_and_inclusion_proofs_across_0_1_2_3_4_5_7_leaves_and_domain_separation() {
        let sk = generate_signing_key();
        let vk = sk.verifying_key();
        let finding = sample_finding_with_secret();

        // 0-leaf tree: seals & verifies cleanly; out-of-bounds inclusion proof rejected.
        let bundle_0 = seal_evidence_bundle(&finding, &[], &sk).expect("seal 0-leaf");
        let rep_0 = verify_evidence_bundle(&bundle_0, Some(&vk)).expect("verify 0-leaf");
        assert_eq!(rep_0.leaf_count, 0);
        assert!(rep_0.pinned_pubkey_verified);
        assert_eq!(
            bundle_0.merkle_root_blake3,
            hex::encode(merkle_root_v2_blake3::<&[u8]>(&[]))
        );
        assert!(build_inclusion_proof_blake3(&bundle_0, 0).is_err());

        // Unpinned verification explicitly reports pinned_pubkey_verified = false.
        let rep_unpinned = verify_evidence_bundle(&bundle_0, None).expect("unpinned verify");
        assert!(!rep_unpinned.pinned_pubkey_verified);

        // 1, 2, 3, 4, 5, and 7 leaves: every leaf builds & verifies its own inclusion proof,
        // and rejects any other leaf's artifact content!
        for n in [1_usize, 2, 3, 4, 5, 7] {
            let artifacts: Vec<RawEvidenceArtifact> = (0..n)
                .map(|i| RawEvidenceArtifact {
                    name: format!("artifact_{i}.txt"),
                    media_type: "text/plain".into(),
                    content: format!("deterministic leaf payload #{i} of {n}"),
                })
                .collect();
            let bundle = seal_evidence_bundle(&finding, &artifacts, &sk).expect("seal n-leaf");
            let report = verify_evidence_bundle(&bundle, Some(&vk)).expect("verify n-leaf");
            assert_eq!(report.leaf_count, n);

            for idx in 0..n {
                let proof = build_inclusion_proof_blake3(&bundle, idx).expect("proof");
                verify_inclusion_proof_blake3(
                    &bundle.artifacts[idx],
                    &proof,
                    &bundle.merkle_root_blake3,
                )
                .expect("valid inclusion proof");

                if n > 1 {
                    let other = (idx + 1) % n;
                    assert!(
                        verify_inclusion_proof_blake3(
                            &bundle.artifacts[other],
                            &proof,
                            &bundle.merkle_root_blake3,
                        )
                        .is_err(),
                        "leaf {other} must fail against leaf {idx} proof in {n}-leaf tree"
                    );
                }
            }
        }

        // RFC 6962 0x00 leaf vs 0x01 internal node domain separation:
        // A 1-leaf tree whose leaf bytes equal `0x01 || H(0x00||A) || H(0x00||B)` MUST NOT
        // collide with the 2-leaf tree `[A, B]`!
        let leaf_a = b"alpha_leaf";
        let leaf_b = b"beta_leaf";
        let h_a = {
            let mut h = blake3::Hasher::new();
            h.update(&[0x00]);
            h.update(leaf_a);
            *h.finalize().as_bytes()
        };
        let h_b = {
            let mut h = blake3::Hasher::new();
            h.update(&[0x00]);
            h.update(leaf_b);
            *h.finalize().as_bytes()
        };
        let mut fake_internal = Vec::with_capacity(65);
        fake_internal.push(0x01);
        fake_internal.extend_from_slice(&h_a);
        fake_internal.extend_from_slice(&h_b);

        let root_two_leaves = merkle_root_v2_blake3(&[leaf_a.as_slice(), leaf_b.as_slice()]);
        let root_forged_single = merkle_root_v2_blake3(&[fake_internal.as_slice()]);
        assert_ne!(
            root_two_leaves, root_forged_single,
            "0x00 leaf vs 0x01 node domain separation must prevent second-preimage collision"
        );
    }

    #[test]
    fn key_helpers_and_redact_finding_validate_edge_cases() {
        // Deterministic signing_key_from_bytes roundtrip
        let seed = [0x42_u8; 32];
        let sk1 = signing_key_from_bytes(&seed);
        let sk2 = signing_key_from_bytes(&seed);
        assert_eq!(
            sk1.verifying_key().to_bytes(),
            sk2.verifying_key().to_bytes()
        );
        let pk_hex = hex::encode(sk1.verifying_key().to_bytes());
        let parsed = verifying_key_from_hex(&pk_hex).expect("valid vk hex");
        assert_eq!(parsed.to_bytes(), sk1.verifying_key().to_bytes());

        // Invalid pubkey hex inputs fail closed.
        assert!(verifying_key_from_hex("").is_err());
        assert!(verifying_key_from_hex(&"ab".repeat(31)).is_err());
        assert!(verifying_key_from_hex(&"ab".repeat(33)).is_err());
        assert!(verifying_key_from_hex(&"zz".repeat(32)).is_err());
        // Invalid Edwards curve point (y = 2 has no square root x on Ed25519).
        let mut invalid_point = [0_u8; 32];
        invalid_point[0] = 2;
        assert!(verifying_key_from_hex(&hex::encode(invalid_point)).is_err());

        // redact_finding_for_bundle scrubs secrets & ANSI across all finding fields.
        let mut f = sample_finding_with_secret();
        f.duplicate_risk = Some(lodestone_core::DuplicateRiskScore {
            risk: 0.65,
            prior_art_matches: 1,
            banner: "Authorization: Bearer secret_banner_tok_987654\x1b[31m".into(),
        });
        let (clean, count) = redact_finding_for_bundle(&f);
        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        assert!(count >= 2);
        assert!(!clean
            .redacted_evidence
            .contains("super_secret_token_9999999"));
        assert!(!clean.redacted_evidence.contains(&aws_tok));
        let banner = &clean.duplicate_risk.expect("dup").banner;
        assert!(!banner.contains("secret_banner_tok_987654"));
        assert!(!banner.contains("\x1b[31m"));
    }

    #[test]
    fn sync_delta_bundle_enforces_unified_sig_domain_schema_and_store_wire_parity() {
        let sk = generate_signing_key();
        let vk = sk.verifying_key();
        let mut delta = SyncDeltaBundle {
            schema: SYNC_BUNDLE_SCHEMA.into(),
            source_shard_index: 1,
            source_shard_total: 4,
            cursor_from: 10,
            cursor_to: 42,
            record_count: 3,
            merkle_root_blake3: "1".repeat(64),
            merkle_root_sha256: "2".repeat(64),
            compressed_jsonl_b64: base64::engine::general_purpose::STANDARD
                .encode(b"compressed-payload-bytes"),
            signature_ed25519_hex: None,
            signer_pubkey_hex: None,
        };
        sign_sync_delta_bundle(&mut delta, &sk).expect("sign");
        verify_sync_delta_bundle(&delta, Some(&vk)).expect("verify");

        // Verify 100% byte-for-byte wire parity with `lodestone-store/src/sync.rs`:
        // signed bytes MUST equal `SYNC_DELTA_SIG_DOMAIN || JCS(SyncSigningPayload)`.
        let expected_payload = serde_json::json!({
            "domain": SYNC_DELTA_SIG_DOMAIN_STR,
            "schema": SYNC_BUNDLE_SCHEMA,
            "source_shard_index": 1,
            "source_shard_total": 4,
            "cursor_from": 10,
            "cursor_to": 42,
            "record_count": 3,
            "merkle_root_blake3": "1".repeat(64),
            "merkle_root_sha256": "2".repeat(64),
            "compressed_payload_blake3": blake3_hex(b"compressed-payload-bytes"),
        });
        let jcs = to_jcs_bytes(&expected_payload).expect("jcs");
        let mut expected_wire = Vec::from(SYNC_DELTA_SIG_DOMAIN);
        expected_wire.extend_from_slice(&jcs);
        let sig_bytes: [u8; 64] = hex::decode(delta.signature_ed25519_hex.as_deref().expect("sig"))
            .expect("hex")
            .try_into()
            .expect("64B");
        vk.verify_strict(&expected_wire, &Signature::from_bytes(&sig_bytes))
            .expect("exact store/evidence wire format parity");

        // Schema mismatch fails closed on both sign and verify.
        let mut bad_schema = delta.clone();
        bad_schema.schema = "lodestone.sync-delta/v99".into();
        assert!(verify_sync_delta_bundle(&bad_schema, Some(&vk)).is_err());
        assert!(sign_sync_delta_bundle(&mut bad_schema, &sk).is_err());

        // Invalid shard metadata fails closed.
        let mut bad_shard = delta.clone();
        bad_shard.source_shard_index = 4;
        assert!(verify_sync_delta_bundle(&bad_shard, Some(&vk)).is_err());

        // Inverted or negative cursors fail closed.
        let mut bad_cursor = delta.clone();
        bad_cursor.cursor_to = 5;
        assert!(verify_sync_delta_bundle(&bad_cursor, Some(&vk)).is_err());
        let mut neg_cursor = delta.clone();
        neg_cursor.cursor_from = -1;
        assert!(verify_sync_delta_bundle(&neg_cursor, Some(&vk)).is_err());

        // Invalid base64 fails closed.
        let mut bad_b64 = delta.clone();
        bad_b64.compressed_jsonl_b64 = "!!!not-base64!!!".into();
        assert!(verify_sync_delta_bundle(&bad_b64, Some(&vk)).is_err());

        // Wrong expected pubkey fails closed.
        let other_vk = generate_signing_key().verifying_key();
        assert!(verify_sync_delta_bundle(&delta, Some(&other_vk)).is_err());

        // Missing pubkey / bad signature hex length fail closed.
        let mut missing_pk = delta.clone();
        missing_pk.signer_pubkey_hex = None;
        assert!(verify_sync_delta_bundle(&missing_pk, None).is_err());

        let mut short_sig = delta;
        short_sig.signature_ed25519_hex = Some("ab".repeat(32));
        assert!(verify_sync_delta_bundle(&short_sig, Some(&vk)).is_err());
    }

    #[test]
    fn verify_evidence_bundle_and_inclusion_proof_error_matrix() {
        let sk = generate_signing_key();
        let finding = sample_finding_with_secret();
        let bundle = seal_evidence_bundle(
            &finding,
            &[RawEvidenceArtifact {
                name: "a.txt".into(),
                media_type: "text/plain".into(),
                content: "payload".into(),
            }],
            &sk,
        )
        .expect("seal");

        let mut bad_schema = bundle.clone();
        bad_schema.schema = "lodestone.evidence-bundle/v99".into();
        assert!(verify_evidence_bundle(&bad_schema, None).is_err());

        let mut bad_prog = bundle.clone();
        bad_prog.program_id = "other:prog".into();
        assert!(verify_evidence_bundle(&bad_prog, None).is_err());

        let mut bad_key = bundle.clone();
        bad_key.finding_key = "0".repeat(64);
        assert!(verify_evidence_bundle(&bad_key, None).is_err());

        let mut bad_sig_len = bundle.clone();
        bad_sig_len.signature_ed25519_hex = Some("deadbeef".into());
        assert!(verify_evidence_bundle(&bad_sig_len, None).is_err());

        let mut bad_pk = bundle.clone();
        bad_pk.signer_pubkey_hex = None;
        assert!(verify_evidence_bundle(&bad_pk, None).is_err());

        // Inclusion proof malformed metadata & sibling hex rejections.
        let bad_zero_proof = MerkleInclusionProof {
            leaf_index: 0,
            total_leaves: 0,
            steps: vec![],
        };
        assert!(verify_inclusion_proof_blake3(
            &bundle.artifacts[0],
            &bad_zero_proof,
            &bundle.merkle_root_blake3
        )
        .is_err());

        let bad_sib_proof = MerkleInclusionProof {
            leaf_index: 0,
            total_leaves: 2,
            steps: vec![MerkleProofStep {
                sibling_hex: "not-valid-hex".into(),
                sibling_is_left: false,
            }],
        };
        assert!(verify_inclusion_proof_blake3(
            &bundle.artifacts[0],
            &bad_sib_proof,
            &bundle.merkle_root_blake3
        )
        .is_err());
    }

    proptest::proptest! {
        #[test]
        fn proptest_merkle_v2_inclusion_proof_roundtrip_for_any_tree_size(
            leaf_count in 1_usize..=16,
            seed in proptest::array::uniform32(proptest::prelude::any::<u8>()),
        ) {
            let sk = signing_key_from_bytes(&seed);
            let vk = sk.verifying_key();
            let finding = sample_finding_with_secret();
            let artifacts: Vec<RawEvidenceArtifact> = (0..leaf_count)
                .map(|i| RawEvidenceArtifact {
                    name: format!("leaf_{i}.txt"),
                    media_type: "text/plain".into(),
                    content: format!("content-{i}-{leaf_count}"),
                })
                .collect();
            let bundle = seal_evidence_bundle(&finding, &artifacts, &sk).expect("seal");
            let rep = verify_evidence_bundle(&bundle, Some(&vk)).expect("verify");
            proptest::prop_assert_eq!(rep.leaf_count, leaf_count);
            for idx in 0..leaf_count {
                let proof = build_inclusion_proof_blake3(&bundle, idx).expect("proof");
                proptest::prop_assert!(verify_inclusion_proof_blake3(
                    &bundle.artifacts[idx],
                    &proof,
                    &bundle.merkle_root_blake3,
                ).is_ok());
            }
        }

        #[test]
        fn proptest_stream_base64_blake3_matches_standard_decode_exactly(
            payload in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..=20_000),
        ) {
            let encoded = base64::engine::general_purpose::STANDARD.encode(&payload);
            let streamed = stream_base64_blake3_hex(encoded.as_bytes()).expect("stream decode");
            proptest::prop_assert_eq!(streamed, blake3_hex(&payload));
        }
    }

    #[test]
    fn seal_bundle_scrubs_query_tokens_provider_headers_program_id_and_oracle_receipt() {
        let sk = generate_signing_key();
        let vk = sk.verifying_key();

        let q_tok = ["live", "oauth", "query", "token", "999988887777"].join("_");
        let oai_hdr = ["openai", "header", "live", "secret", "12345678"].join("_");
        let prog_tok = ["prog", "secret", "query", "token", "555544443333"].join("_");
        let receipt_tok = ["receipt", "query", "secret", "111122223333"].join("_");
        let receipt_hdr = ["anthropic", "receipt", "secret", "888877776666"].join("_");
        let art_tok = ["artifact", "query", "secret", "444433332222"].join("_");

        let receipt = lodestone_core::OracleProofReceipt::from_verified_triplet(
            lodestone_core::OracleKind::HttpDifferentialReplay,
            &lodestone_core::ReplayTripletProof {
                positive_passes: 3,
                total_positive_attempts: 3,
                negative_control_rejected: true,
                scope_allowed: true,
                evidence_sha256: "a".repeat(64),
                transcript_blake3: "b".repeat(64),
                repro_recipe: format!(
                    "curl -sS -H 'X-Anthropic-API-Key: {receipt_hdr}' 'https://api.acme.test/v1/item?access_token={receipt_tok}'"
                ),
            },
        )
        .expect("receipt");
        let original_receipt_id = receipt.receipt_id().to_owned();

        let mut f = sample_finding_with_secret();
        f.program_id = format!("hackerone:acme?api_key={prog_tok}");
        f.target_url = format!("https://api.acme.test/v1/profile?access_token={q_tok}");
        f.redacted_evidence = format!("X-OpenAI-API-Key: {oai_hdr}\nbody ok");
        f.oracle_receipt = Some(receipt);

        let artifacts = vec![RawEvidenceArtifact {
            name: "replay.txt".into(),
            media_type: "text/plain".into(),
            content: format!("GET /v1?refresh_token={art_tok}\nX-OpenAI-API-Key: {oai_hdr}"),
        }];

        let bundle = seal_evidence_bundle(&f, &artifacts, &sk).expect("seal");
        let serialized = serde_json::to_string(&bundle).expect("serialize bundle");

        for secret in [
            &q_tok,
            &oai_hdr,
            &prog_tok,
            &receipt_tok,
            &receipt_hdr,
            &art_tok,
        ] {
            assert!(
                !serialized.contains(secret),
                "secret `{secret}` leaked into sealed EvidenceBundleV1: {serialized}"
            );
        }

        // OracleProofReceipt invariants & receipt_id remain valid after repro_recipe scrubbing,
        // and the single-quoted URL inside repro_recipe is not clobbered.
        let sealed_receipt = bundle
            .finding
            .oracle_receipt
            .as_ref()
            .expect("oracle receipt preserved");
        assert_eq!(sealed_receipt.receipt_id(), original_receipt_id);
        sealed_receipt
            .verify_invariants()
            .expect("receipt invariants still valid");
        assert!(sealed_receipt
            .repro_recipe()
            .contains("'https://api.acme.test/v1/item?access_token=<REDACTED_SECRET>'"));

        verify_evidence_bundle(&bundle, Some(&vk)).expect("sealed bundle verifies cleanly");
    }

    #[test]
    fn stream_base64_blake3_matches_standard_decode_across_chunk_boundaries_and_invalid_inputs() {
        // Valid payloads spanning 0 bytes, single-chunk, exact chunk boundaries, and multi-chunk.
        for len in [
            0_usize, 1, 2, 3, 4, 6143, 6144, 6145, 8191, 8192, 8193, 25_000,
        ] {
            let payload: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
                .collect();
            let b64 = base64::engine::general_purpose::STANDARD.encode(&payload);
            let got = stream_base64_blake3_hex(b64.as_bytes()).expect("valid base64");
            assert_eq!(got, blake3_hex(&payload), "digest mismatch at len={len}");
        }

        // Invalid inputs MUST all be rejected identically to STANDARD.decode.
        let mut mid_chunk_pad = "A".repeat(8188);
        mid_chunk_pad.push_str("AA==");
        mid_chunk_pad.push_str("AAAA");

        let invalid_cases: Vec<String> = vec![
            "A".into(),          // len % 4 == 1
            "AA".into(),         // missing == padding
            "AAA".into(),        // missing = padding
            "AB==".into(),       // non-zero trailing padding bits
            "AA==AAAA".into(),   // mid-stream padding in single chunk
            "AAA=AAAA".into(),   // mid-stream single pad in single chunk
            mid_chunk_pad,       // padding at end of non-final 8 KiB chunk
            "AAAA\nAAAA".into(), // whitespace rejected
            "!!!not-base64!!!".into(),
        ];
        for bad in invalid_cases {
            assert!(
                base64::engine::general_purpose::STANDARD
                    .decode(bad.as_bytes())
                    .is_err(),
                "test precondition: STANDARD.decode should reject `{bad}`"
            );
            assert!(
                stream_base64_blake3_hex(bad.as_bytes()).is_err(),
                "stream_base64_blake3_hex must reject invalid base64 `{bad}`"
            );
        }
    }

    #[test]
    fn redact_finding_for_bundle_scrubs_secrets_and_ansi_inside_finding_key() {
        let sk = generate_signing_key();
        let vk = sk.verifying_key();
        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let key_tok = ["live", "finding", "key", "secret", "12345678"].join("_");

        let mut f = sample_finding_with_secret();
        f.finding_key = format!("fk-\x1b[31m{aws_tok}-?access_token={key_tok}");

        let (redacted, hits) = redact_finding_for_bundle(&f);
        assert!(hits >= 1);
        assert!(!redacted.finding_key.contains(&aws_tok));
        assert!(!redacted.finding_key.contains(&key_tok));
        assert!(!redacted.finding_key.contains("\x1b[31m"));

        let bundle = seal_evidence_bundle(&f, &[], &sk).expect("seal");
        assert_eq!(bundle.finding_key, bundle.finding.finding_key);
        assert!(!bundle.finding_key.contains(&aws_tok));
        assert!(!bundle.finding_key.contains(&key_tok));
        assert!(!bundle.finding_key.contains("\x1b[31m"));
        verify_evidence_bundle(&bundle, Some(&vk)).expect("sealed bundle verifies cleanly");
    }
}
