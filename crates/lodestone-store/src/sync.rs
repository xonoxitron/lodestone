//! Signed Logical Merkle CRDT Delta-Snapshot Sync (`#21` Innovation 10).
//!
//! Exports changed logical rows since a `sync_cursor` as `flate2` gzip-compressed RFC 8785 JCS
//! JSONL sealed with RFC 6962 odd-node-promotion Merkle v2 roots (BLAKE3 + SHA-256) and an
//! Ed25519 signature (`ed25519-dalek` strict verification).
//!
//! Imports verify the cryptographic envelope fail-closed before applying all mutations inside a
//! single `BEGIN IMMEDIATE` writer transaction using:
//! - Deterministic LWW-Element CRDT merge (`(updated_at, blake3_tie_break)`),
//! - Monotone-union merge on `findings` (`finding_key`) and `hypothesis_edges`,
//! - State-based per-shard additive sufficient-statistics CRDT merge on `bandit_state`
//!   (`alpha`, `beta`, `pulls`, `reward_sum`, and LinTS `(A, b)` matrices).

use std::io::{Read, Write};

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine as _;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use lodestone_core::{
    blake3_hex, to_jcs_bytes, Finding, GraphEdge, GraphNode, Hypothesis, ProgramRecord,
    ShardConfig, StoreError, SyncDeltaBundle, MERKLE_V2_DOMAIN_PREFIX, SYNC_DELTA_SIG_DOMAIN,
    SYNC_DELTA_SIG_DOMAIN_STR,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::actor::LodestoneStore;
use crate::models::{
    ArtifactSnapshot, AssetRecord, AssetSnapshot, BanditShardContribution, ChaosProgramState,
    HypothesisEdge, JepaCheckpointRecord, LatentPrototype, StackCwePrior, StageWatermark,
};

/// Canonical schema version stamped on every exported [`SyncDeltaBundle`].
pub const SYNC_BUNDLE_SCHEMA: &str = lodestone_core::SYNC_BUNDLE_SCHEMA;

/// Cryptographic domain-separation tag signed by Ed25519 for delta-bundle authentication.
pub const SYNC_SIGNING_DOMAIN: &str = SYNC_DELTA_SIG_DOMAIN_STR;

/// Hard upper bound on uncompressed JSONL payload bytes during delta-bundle import (64 MiB).
pub const MAX_SYNC_UNCOMPRESSED_BYTES: u64 = 64 * 1024 * 1024;

/// Hard pre-decode ceiling on `compressed_jsonl_b64` length (96 MiB base64 ≈ 72 MiB compressed)
/// enforced BEFORE base64 decoding to block memory-amplification attacks on unsigned
/// or bogus-signature bundles.
pub const MAX_SYNC_COMPRESSED_B64_BYTES: usize = 96 * 1024 * 1024;

/// A single logical CRDT row carried inside a signed [`SyncDeltaBundle`] JCS JSONL stream.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "table", content = "record", rename_all = "snake_case")]
pub enum SyncDeltaRecord {
    /// Program scope & policy snapshot (`programs`, LWW by `updated_at`).
    Program {
        /// Program record payload.
        program: ProgramRecord,
        /// Last-write timestamp (UNIX seconds).
        updated_at: i64,
    },
    /// Canonical asset entry (`assets`, LWW + `MIN(first_seen)` / `MAX(last_seen)`).
    Asset(AssetRecord),
    /// Historical stage asset snapshot (`asset_snapshots`, LWW by `updated_at`).
    AssetSnapshot(AssetSnapshot),
    /// Semantic web/API artifact snapshot (`artifact_snapshots`, LWW by `updated_at`).
    ArtifactSnapshot(ArtifactSnapshot),
    /// Stage completion watermark (`stage_watermarks`, LWW by `updated_at`).
    StageWatermark(StageWatermark),
    /// OAM-Lite attack-surface graph node (`graph_nodes`, LWW by `updated_at`).
    GraphNode {
        /// Graph node payload.
        node: GraphNode,
        /// Last-write timestamp (UNIX seconds).
        updated_at: i64,
    },
    /// OAM-Lite attack-surface graph edge (`graph_edges`, LWW by `updated_at`).
    GraphEdge {
        /// Graph edge payload.
        edge: GraphEdge,
        /// Last-write timestamp (UNIX seconds).
        updated_at: i64,
    },
    /// Deduplicated vulnerability finding (`findings`, monotone-union by `finding_key`).
    Finding {
        /// Finding payload.
        finding: Finding,
        /// Last-write timestamp (UNIX seconds).
        updated_at: i64,
    },
    /// Hypothesis attack-graph node (`hypotheses`, LWW by `updated_at_unix`).
    Hypothesis(Hypothesis),
    /// Hypothesis chain edge (`hypothesis_edges`, monotone-union grow-only set).
    HypothesisEdge(HypothesisEdge),
    /// Chaos public dataset incremental state (`chaos_program_state`, LWW by `updated_at`).
    ChaosProgramState(ChaosProgramState),
    /// Cross-program tech-stack CWE prior (`stack_cwe_priors`, LWW by `updated_at`).
    StackCwePrior(StackCwePrior),
    /// LeJEPA latent vulnerability prototype (`latent_prototypes`, LWW by `updated_at`).
    LatentPrototype(LatentPrototype),
    /// Per-shard additive sufficient-statistics contribution (`bandit_shard_stats` -> `bandit_state`).
    BanditShardStats(BanditShardContribution),
    /// LeJEPA model checkpoint (`jepa_checkpoints`, LWW by `updated_at`).
    JepaCheckpoint(JepaCheckpointRecord),
}

/// Summary returned after an atomic CRDT delta-bundle import.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaImportReport {
    /// Logical peer identifier (`"shard:<index>/<total>"`).
    pub peer_id: String,
    /// Total records verified and inspected from the bundle.
    pub records_inspected: u64,
    /// Number of records that created or updated local rows.
    pub records_applied: u64,
    /// Number of records skipped because local state was already identical or newer.
    pub records_skipped: u64,
    /// Number of distinct `bandit_key` entries recomputed via additive shard summation.
    pub bandit_keys_recomputed: u64,
    /// Bundle cursor upper bound recorded in `sync_cursors`.
    pub cursor_to: i64,
    /// Verified BLAKE3 Merkle v2 root hex of the imported bundle.
    pub merkle_root_blake3: String,
}

/// Canonical JCS signing payload authenticated by the Ed25519 signature.
#[derive(Debug, Serialize)]
struct SyncSigningPayload<'a> {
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

/// Signed logical CRDT delta-bundle exporter backed by [`LodestoneStore`].
#[derive(Clone)]
pub struct DeltaBundleExporter {
    store: LodestoneStore,
    shard: ShardConfig,
    signing_key: SigningKey,
}

impl std::fmt::Debug for DeltaBundleExporter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeltaBundleExporter")
            .field("shard", &self.shard)
            .field(
                "signer_pubkey_hex",
                &hex::encode(self.signing_key.verifying_key().to_bytes()),
            )
            .finish()
    }
}

impl DeltaBundleExporter {
    /// Creates a new [`DeltaBundleExporter`] for `shard` signing bundles with `signing_key`.
    #[must_use]
    pub fn new(store: LodestoneStore, shard: ShardConfig, signing_key: SigningKey) -> Self {
        Self {
            store,
            shard,
            signing_key,
        }
    }

    /// Returns the Ed25519 verifying public key paired with this exporter's signing key.
    #[must_use]
    pub fn verifying_key(&self) -> VerifyingKey {
        self.signing_key.verifying_key()
    }

    /// Flushes any pending batched writes and exports all logical CRDT rows changed after
    /// `cursor_from` (`sync_seq > cursor_from`) into a compressed, Merkle-sealed,
    /// Ed25519-signed [`SyncDeltaBundle`].
    ///
    /// # Errors
    /// Returns [`StoreError`] if flushing, querying, canonicalizing, compressing, or cursor
    /// persistence fails.
    pub async fn export_since(&self, cursor_from: i64) -> Result<SyncDeltaBundle, StoreError> {
        let cursor_from = cursor_from.max(0);
        let _ = self.store.flush_batched().await?;
        let (cursor_to, records) = self
            .store
            .read_sync_delta_records_since(cursor_from)
            .await?;

        let record_count = records.len() as u64;
        let mut b3_leaves: Vec<[u8; 32]> = Vec::with_capacity(records.len());
        let mut sha_leaves: Vec<[u8; 32]> = Vec::with_capacity(records.len());
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());

        // Stream JCS lines directly into the gzip encoder and 32-byte Merkle leaf digests,
        // consuming and dropping each `SyncDeltaRecord` as we go so we never materialize full
        // `Vec<String>` + joined `String` copies in memory.
        for (idx, rec) in records.into_iter().enumerate() {
            let line_bytes = to_jcs_bytes(&rec).map_err(StoreError::Core)?;
            if idx > 0 {
                gz.write_all(b"\n").map_err(|e| {
                    StoreError::Serialization(format!("sync gzip write failed: {e}"))
                })?;
            }
            gz.write_all(&line_bytes)
                .map_err(|e| StoreError::Serialization(format!("sync gzip write failed: {e}")))?;
            b3_leaves.push(merkle_leaf_blake3(&line_bytes));
            sha_leaves.push(merkle_leaf_sha256(&line_bytes));
        }

        let merkle_root_blake3 = hex::encode(merkle_root_v2_blake3_from_leaves(
            &mut b3_leaves,
            record_count,
        ));
        drop(b3_leaves);
        let merkle_root_sha256 = hex::encode(merkle_root_v2_sha256_from_leaves(
            &mut sha_leaves,
            record_count,
        ));
        drop(sha_leaves);

        let compressed = gz
            .finish()
            .map_err(|e| StoreError::Serialization(format!("sync gzip finish failed: {e}")))?;

        let compressed_payload_blake3 = blake3_hex(&compressed);
        let compressed_jsonl_b64 = base64_encode(&compressed);
        drop(compressed);
        let effective_cursor_to = cursor_to.max(cursor_from);

        let signing_payload = SyncSigningPayload {
            domain: SYNC_SIGNING_DOMAIN,
            schema: SYNC_BUNDLE_SCHEMA,
            source_shard_index: self.shard.index,
            source_shard_total: self.shard.total,
            cursor_from,
            cursor_to: effective_cursor_to,
            record_count,
            merkle_root_blake3: &merkle_root_blake3,
            merkle_root_sha256: &merkle_root_sha256,
            compressed_payload_blake3: &compressed_payload_blake3,
        };
        let sig_bytes_input = build_sync_signing_bytes(&signing_payload)?;
        let signature = self.signing_key.sign(&sig_bytes_input);
        let signature_ed25519_hex = Some(hex::encode(signature.to_bytes()));
        let signer_pubkey_hex = Some(hex::encode(self.signing_key.verifying_key().to_bytes()));

        Ok(SyncDeltaBundle {
            schema: SYNC_BUNDLE_SCHEMA.to_owned(),
            source_shard_index: self.shard.index,
            source_shard_total: self.shard.total,
            cursor_from,
            cursor_to: effective_cursor_to,
            record_count,
            merkle_root_blake3,
            merkle_root_sha256,
            compressed_jsonl_b64,
            signature_ed25519_hex,
            signer_pubkey_hex,
        })
    }

    /// Exports an incremental signed bundle for `peer_id` starting from the persisted
    /// `sync_cursors.last_exported_seq` and atomically advances `last_exported_seq`.
    ///
    /// # Errors
    /// Returns [`StoreError`] if exporting or advancing the persisted export cursor fails.
    pub async fn export_incremental(&self, peer_id: &str) -> Result<SyncDeltaBundle, StoreError> {
        let cursor_from = self
            .store
            .get_sync_cursor(peer_id)
            .await?
            .map_or(0, |c| c.last_exported_seq);
        let bundle = self.export_since(cursor_from).await?;
        self.store
            .record_export_cursor(peer_id, bundle.cursor_to, &bundle.merkle_root_blake3)
            .await?;
        Ok(bundle)
    }
}

/// Cryptographically verified CRDT delta-bundle importer backed by [`LodestoneStore`].
#[derive(Clone, Debug)]
pub struct DeltaBundleImporter {
    store: LodestoneStore,
    trusted_keys: Vec<VerifyingKey>,
}

impl DeltaBundleImporter {
    /// Creates a new [`DeltaBundleImporter`] that accepts bundles signed strictly by one of
    /// `trusted_keys`.
    #[must_use]
    pub fn new(store: LodestoneStore, trusted_keys: Vec<VerifyingKey>) -> Self {
        Self {
            store,
            trusted_keys,
        }
    }

    /// Verifies a [`SyncDeltaBundle`]'s schema, Ed25519 signature (`verify_strict`), gzip payload
    /// size cap, RFC 6962 Merkle v2 roots (BLAKE3 & SHA-256), and record syntax without mutating
    /// the database.
    ///
    /// Any 1-byte modification anywhere in the header, compressed bytes, decompressed records,
    /// Merkle roots, or signature fails closed with [`StoreError::SyncIntegrity`].
    ///
    /// # Errors
    /// Returns [`StoreError::SyncIntegrity`] on any cryptographic, structural, or cap violation.
    pub fn verify_bundle(
        &self,
        bundle: &SyncDeltaBundle,
    ) -> Result<Vec<SyncDeltaRecord>, StoreError> {
        if bundle.schema != SYNC_BUNDLE_SCHEMA {
            return Err(StoreError::SyncIntegrity(format!(
                "unsupported sync bundle schema `{}` (expected `{SYNC_BUNDLE_SCHEMA}`)",
                bundle.schema
            )));
        }
        ShardConfig::new(bundle.source_shard_index, bundle.source_shard_total).map_err(|e| {
            StoreError::SyncIntegrity(format!("invalid source shard metadata: {e}"))
        })?;

        if bundle.cursor_from < 0 || bundle.cursor_to < bundle.cursor_from {
            return Err(StoreError::SyncIntegrity(format!(
                "invalid cursor range: cursor_from ({}), cursor_to ({})",
                bundle.cursor_from, bundle.cursor_to
            )));
        }

        if bundle.compressed_jsonl_b64.len() > MAX_SYNC_COMPRESSED_B64_BYTES {
            return Err(StoreError::SyncIntegrity(format!(
                "delta bundle compressed_jsonl_b64 exceeds pre-decode cap ({} > {MAX_SYNC_COMPRESSED_B64_BYTES} bytes)",
                bundle.compressed_jsonl_b64.len()
            )));
        }

        let sig_hex = bundle.signature_ed25519_hex.as_deref().ok_or_else(|| {
            StoreError::SyncIntegrity("missing required Ed25519 signature on delta bundle".into())
        })?;
        let pubkey_hex = bundle.signer_pubkey_hex.as_deref().ok_or_else(|| {
            StoreError::SyncIntegrity("missing required signer_pubkey_hex on delta bundle".into())
        })?;

        let pubkey_bytes = hex::decode(pubkey_hex)
            .map_err(|e| StoreError::SyncIntegrity(format!("malformed signer_pubkey_hex: {e}")))?;
        let pubkey_arr: [u8; 32] = pubkey_bytes.try_into().map_err(|_| {
            StoreError::SyncIntegrity("signer_pubkey_hex must decode to exactly 32 bytes".into())
        })?;
        let verifying_key = VerifyingKey::from_bytes(&pubkey_arr).map_err(|e| {
            StoreError::SyncIntegrity(format!("invalid Ed25519 verifying key: {e}"))
        })?;

        if !self
            .trusted_keys
            .iter()
            .any(|k| k.to_bytes() == verifying_key.to_bytes())
        {
            return Err(StoreError::SyncIntegrity(format!(
                "untrusted Ed25519 signer key `{pubkey_hex}`"
            )));
        }

        let sig_bytes = hex::decode(sig_hex).map_err(|e| {
            StoreError::SyncIntegrity(format!("malformed signature_ed25519_hex: {e}"))
        })?;
        let sig_arr: [u8; 64] = sig_bytes.try_into().map_err(|_| {
            StoreError::SyncIntegrity(
                "signature_ed25519_hex must decode to exactly 64 bytes".into(),
            )
        })?;
        let signature = Signature::from_bytes(&sig_arr);

        let compressed = base64_decode(&bundle.compressed_jsonl_b64)?;
        let compressed_payload_blake3 = blake3_hex(&compressed);

        let signing_payload = SyncSigningPayload {
            domain: SYNC_SIGNING_DOMAIN,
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
        let sig_input = build_sync_signing_bytes(&signing_payload)?;
        verifying_key
            .verify_strict(&sig_input, &signature)
            .map_err(|e| StoreError::SyncIntegrity(format!("Ed25519 verify_strict failed: {e}")))?;

        let mut raw = Vec::new();
        {
            let decoder = MultiGzDecoder::new(compressed.as_slice());
            let mut limited = decoder.take(MAX_SYNC_UNCOMPRESSED_BYTES + 1);
            limited.read_to_end(&mut raw).map_err(|e| {
                StoreError::SyncIntegrity(format!("corrupt gzip stream in delta bundle: {e}"))
            })?;
        }
        // Release the compressed buffer immediately after gunzip to halve peak memory.
        drop(compressed);
        if (raw.len() as u64) > MAX_SYNC_UNCOMPRESSED_BYTES {
            return Err(StoreError::SyncIntegrity(format!(
                "delta bundle exceeds max uncompressed cap ({MAX_SYNC_UNCOMPRESSED_BYTES} bytes)"
            )));
        }

        let jsonl = String::from_utf8(raw).map_err(|e| {
            StoreError::SyncIntegrity(format!("delta bundle payload is not valid UTF-8: {e}"))
        })?;

        let max_records = MAX_SYNC_UNCOMPRESSED_BYTES / 16;
        if bundle.record_count > max_records {
            return Err(StoreError::SyncIntegrity(format!(
                "record_count ({}) exceeds maximum possible records ({max_records}) within uncompressed cap",
                bundle.record_count
            )));
        }

        let initial_cap = usize::try_from(bundle.record_count).unwrap_or(0).min(4_096);
        let mut b3_leaves: Vec<[u8; 32]> = Vec::with_capacity(initial_cap);
        let mut sha_leaves: Vec<[u8; 32]> = Vec::with_capacity(initial_cap);
        let mut line_count: u64 = 0;
        if !jsonl.is_empty() {
            for line in jsonl.split('\n') {
                if line.is_empty() {
                    return Err(StoreError::SyncIntegrity(
                        "delta bundle payload contains an empty NDJSON record line".into(),
                    ));
                }
                line_count = line_count.saturating_add(1);
                if line_count > bundle.record_count {
                    return Err(StoreError::SyncIntegrity(format!(
                        "record_count mismatch: header claims {}, payload contains more lines",
                        bundle.record_count
                    )));
                }
                let bytes = line.as_bytes();
                b3_leaves.push(merkle_leaf_blake3(bytes));
                sha_leaves.push(merkle_leaf_sha256(bytes));
            }
        }
        if line_count != bundle.record_count {
            return Err(StoreError::SyncIntegrity(format!(
                "record_count mismatch: header claims {}, payload contains {line_count}",
                bundle.record_count
            )));
        }

        let computed_blake3 = hex::encode(merkle_root_v2_blake3_from_leaves(
            &mut b3_leaves,
            line_count,
        ));
        drop(b3_leaves);
        let computed_sha256 = hex::encode(merkle_root_v2_sha256_from_leaves(
            &mut sha_leaves,
            line_count,
        ));
        drop(sha_leaves);

        if computed_blake3 != bundle.merkle_root_blake3 {
            return Err(StoreError::SyncIntegrity(format!(
                "Merkle v2 BLAKE3 root mismatch: expected `{}`, computed `{computed_blake3}`",
                bundle.merkle_root_blake3
            )));
        }
        if computed_sha256 != bundle.merkle_root_sha256 {
            return Err(StoreError::SyncIntegrity(format!(
                "Merkle v2 SHA-256 root mismatch: expected `{}`, computed `{computed_sha256}`",
                bundle.merkle_root_sha256
            )));
        }

        let mut records = Vec::with_capacity(usize::try_from(line_count).unwrap_or(0));
        if !jsonl.is_empty() {
            for (idx, line) in jsonl.split('\n').enumerate() {
                let rec: SyncDeltaRecord = serde_json::from_str(line).map_err(|e| {
                    StoreError::SyncIntegrity(format!("invalid JSONL record at line {idx}: {e}"))
                })?;
                records.push(rec);
            }
        }

        Ok(records)
    }

    /// Cryptographically verifies `bundle` and atomically imports all CRDT records + advances
    /// `sync_cursors` inside a single `BEGIN IMMEDIATE` transaction via the writer actor.
    ///
    /// # Errors
    /// Returns [`StoreError::SyncIntegrity`] on tamper/verification failure or [`StoreError::Sqlite`]
    /// if the atomic transaction fails.
    pub async fn import_bundle(
        &self,
        bundle: &SyncDeltaBundle,
    ) -> Result<DeltaImportReport, StoreError> {
        let records = self.verify_bundle(bundle)?;
        let peer_id = format!(
            "shard:{}/{}",
            bundle.source_shard_index, bundle.source_shard_total
        );
        self.store
            .apply_verified_sync_bundle(
                peer_id,
                bundle.cursor_to,
                bundle.merkle_root_blake3.clone(),
                records,
            )
            .await
    }
}

fn merkle_leaf_blake3(leaf: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[0x00]);
    hasher.update(leaf);
    *hasher.finalize().as_bytes()
}

fn merkle_leaf_sha256(leaf: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([0x00]);
    hasher.update(leaf);
    let digest = hasher.finalize();
    let mut out = [0_u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Computes the exact RFC 6962 odd-node promotion Merkle v2 BLAKE3 root from pre-hashed
/// `BLAKE3(0x00 || leaf)` digests in place (bit-for-bit identical to
/// `lodestone_core::merkle_root_v2_blake3`).
fn merkle_root_v2_blake3_from_leaves(level: &mut [[u8; 32]], leaf_count: u64) -> [u8; 32] {
    let tree_root = if level.is_empty() {
        [0_u8; 32]
    } else {
        let mut len = level.len();
        while len > 1 {
            let mut write = 0;
            let mut i = 0;
            while i < len {
                if i + 1 < len {
                    let mut hasher = blake3::Hasher::new();
                    hasher.update(&[0x01]);
                    hasher.update(&level[i]);
                    hasher.update(&level[i + 1]);
                    level[write] = *hasher.finalize().as_bytes();
                } else {
                    level[write] = level[i];
                }
                write += 1;
                i += 2;
            }
            len = write;
        }
        level[0]
    };

    let mut fin = blake3::Hasher::new();
    fin.update(MERKLE_V2_DOMAIN_PREFIX);
    fin.update(&leaf_count.to_be_bytes());
    fin.update(&tree_root);
    *fin.finalize().as_bytes()
}

/// Computes the exact RFC 6962 odd-node promotion Merkle v2 SHA-256 root from pre-hashed
/// `SHA256(0x00 || leaf)` digests in place (bit-for-bit identical to
/// `lodestone_core::merkle_root_v2_sha256`).
fn merkle_root_v2_sha256_from_leaves(level: &mut [[u8; 32]], leaf_count: u64) -> [u8; 32] {
    let tree_root = if level.is_empty() {
        [0_u8; 32]
    } else {
        let mut len = level.len();
        while len > 1 {
            let mut write = 0;
            let mut i = 0;
            while i < len {
                if i + 1 < len {
                    let mut hasher = Sha256::new();
                    hasher.update([0x01]);
                    hasher.update(level[i]);
                    hasher.update(level[i + 1]);
                    let digest = hasher.finalize();
                    let mut out = [0_u8; 32];
                    out.copy_from_slice(&digest);
                    level[write] = out;
                } else {
                    level[write] = level[i];
                }
                write += 1;
                i += 2;
            }
            len = write;
        }
        level[0]
    };

    let mut fin = Sha256::new();
    fin.update(MERKLE_V2_DOMAIN_PREFIX);
    fin.update(leaf_count.to_be_bytes());
    fin.update(tree_root);
    let digest = fin.finalize();
    let mut out = [0_u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn build_sync_signing_bytes(payload: &SyncSigningPayload<'_>) -> Result<Vec<u8>, StoreError> {
    let jcs = to_jcs_bytes(payload).map_err(StoreError::Core)?;
    let mut out = Vec::with_capacity(SYNC_DELTA_SIG_DOMAIN.len() + jcs.len());
    out.extend_from_slice(SYNC_DELTA_SIG_DOMAIN);
    out.extend_from_slice(&jcs);
    Ok(out)
}

/// Pure-safe-Rust RFC 4648 standard Base64 encoder (with `=` padding).
#[must_use]
pub(crate) fn base64_encode(input: &[u8]) -> String {
    BASE64_STANDARD.encode(input)
}

/// Pure-safe-Rust strict RFC 4648 standard Base64 decoder (rejects invalid chars, bad padding,
/// and non-canonical trailing bits).
///
/// # Errors
/// Returns [`StoreError::SyncIntegrity`] on malformed base64 input.
pub(crate) fn base64_decode(input: &str) -> Result<Vec<u8>, StoreError> {
    BASE64_STANDARD
        .decode(input.as_bytes())
        .map_err(|e| StoreError::SyncIntegrity(format!("invalid base64 payload: {e}")))
}

#[cfg(test)]
mod base64_tests {
    use lodestone_core::{merkle_root_v2_blake3, merkle_root_v2_sha256};
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn streaming_merkle_leaf_compaction_matches_core_across_sizes_0_to_65() {
        for n in 0..=65_usize {
            let items: Vec<String> = (0..n).map(|i| format!("leaf-record-{i}")).collect();
            let slices: Vec<&[u8]> = items.iter().map(String::as_bytes).collect();
            let expected_b3 = merkle_root_v2_blake3(&slices);
            let expected_sha = merkle_root_v2_sha256(&slices);

            let mut b3_leaves: Vec<[u8; 32]> =
                slices.iter().map(|s| merkle_leaf_blake3(s)).collect();
            let mut sha_leaves: Vec<[u8; 32]> =
                slices.iter().map(|s| merkle_leaf_sha256(s)).collect();
            assert_eq!(
                merkle_root_v2_blake3_from_leaves(&mut b3_leaves, n as u64),
                expected_b3,
                "blake3 mismatch at n={n}"
            );
            assert_eq!(
                merkle_root_v2_sha256_from_leaves(&mut sha_leaves, n as u64),
                expected_sha,
                "sha256 mismatch at n={n}"
            );
        }
    }

    #[test]
    fn rfc4648_vectors_and_strict_rejections() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");

        assert_eq!(base64_decode("Zm9vYmFy").expect("decode"), b"foobar");
        // Non-canonical trailing bit in "Zh==" (bit 0 set) must fail closed.
        assert!(base64_decode("Zh==").is_err());
        assert!(base64_decode("abc").is_err());
        assert!(base64_decode("ab=c").is_err());
    }

    proptest! {
        #[test]
        fn base64_roundtrip(data in prop::collection::vec(any::<u8>(), 0..512)) {
            let encoded = base64_encode(&data);
            let decoded = base64_decode(&encoded).expect("roundtrip");
            prop_assert_eq!(decoded, data);
        }
    }
}

#[cfg(test)]
mod verify_bundle_tests {
    use std::io::Write;

    use ed25519_dalek::{Signer, SigningKey};
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use lodestone_core::{
        merkle_root_v2_blake3, merkle_root_v2_sha256, to_jcs_string, PodProfile, SyncDeltaBundle,
    };
    use tempfile::TempDir;

    use super::*;
    use crate::models::{StackCwePrior, StoreConfig};

    fn test_importer(sk: &SigningKey) -> (TempDir, DeltaBundleImporter) {
        let dir = TempDir::new().expect("tempdir");
        let store = LodestoneStore::open(StoreConfig::new(
            dir.path().join("verify.db"),
            PodProfile::Small2Gb,
        ))
        .expect("open store");
        let imp = DeltaBundleImporter::new(store, vec![sk.verifying_key()]);
        (dir, imp)
    }

    fn sign_custom_bundle(
        sk: &SigningKey,
        compressed: &[u8],
        lines: &[&str],
        cursor_from: i64,
        cursor_to: i64,
        record_count: u64,
        use_domain_prefix: bool,
    ) -> SyncDeltaBundle {
        let leaves: Vec<&[u8]> = lines.iter().map(|s| s.as_bytes()).collect();
        let merkle_b3 = hex::encode(merkle_root_v2_blake3(&leaves));
        let merkle_sha = hex::encode(merkle_root_v2_sha256(&leaves));
        let compressed_b3 = blake3_hex(compressed);
        let payload = SyncSigningPayload {
            domain: SYNC_SIGNING_DOMAIN,
            schema: SYNC_BUNDLE_SCHEMA,
            source_shard_index: 0,
            source_shard_total: 2,
            cursor_from,
            cursor_to,
            record_count,
            merkle_root_blake3: &merkle_b3,
            merkle_root_sha256: &merkle_sha,
            compressed_payload_blake3: &compressed_b3,
        };
        let sig_bytes = if use_domain_prefix {
            build_sync_signing_bytes(&payload).expect("signing bytes")
        } else {
            to_jcs_bytes(&payload).expect("raw jcs bytes")
        };
        let sig = sk.sign(&sig_bytes);
        SyncDeltaBundle {
            schema: SYNC_BUNDLE_SCHEMA.to_owned(),
            source_shard_index: 0,
            source_shard_total: 2,
            cursor_from,
            cursor_to,
            record_count,
            merkle_root_blake3: merkle_b3,
            merkle_root_sha256: merkle_sha,
            compressed_jsonl_b64: base64_encode(compressed),
            signature_ed25519_hex: Some(hex::encode(sig.to_bytes())),
            signer_pubkey_hex: Some(hex::encode(sk.verifying_key().to_bytes())),
        }
    }

    fn gzip_bytes(data: &[u8]) -> Vec<u8> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(data).expect("write gz");
        enc.finish().expect("finish gz")
    }

    fn sample_prior_line(cwe: &str) -> String {
        let rec = SyncDeltaRecord::StackCwePrior(StackCwePrior {
            stack_fingerprint: "nginx-rust".into(),
            cwe_id: cwe.into(),
            alpha: 2.0,
            beta: 1.0,
            sample_count: 3,
            prior_prob: 0.67,
            metadata_json: "{}".into(),
            updated_at: 1_700_000_100,
        });
        to_jcs_string(&rec).expect("jcs")
    }

    #[test]
    fn verify_bundle_enforces_domain_separation_rejecting_raw_jcs_signature() {
        let sk = SigningKey::from_bytes(&[0x55_u8; 32]);
        let (_dir, imp) = test_importer(&sk);
        let line = sample_prior_line("CWE-79");
        let gz = gzip_bytes(line.as_bytes());

        // Raw JCS signature without `SYNC_DELTA_SIG_DOMAIN` MUST be rejected.
        let bad = sign_custom_bundle(&sk, &gz, &[line.as_str()], 0, 1, 1, false);
        let err = imp
            .verify_bundle(&bad)
            .expect_err("raw JCS signature without domain prefix must fail");
        assert!(matches!(err, StoreError::SyncIntegrity(_)));

        // Properly domain-separated signature MUST succeed.
        let good = sign_custom_bundle(&sk, &gz, &[line.as_str()], 0, 1, 1, true);
        let recs = imp.verify_bundle(&good).expect("domain-separated valid");
        assert_eq!(recs.len(), 1);
    }

    #[test]
    fn verify_bundle_supports_multi_member_gzip_stream() {
        let sk = SigningKey::from_bytes(&[0x56_u8; 32]);
        let (_dir, imp) = test_importer(&sk);
        let l1 = sample_prior_line("CWE-79");
        let l2 = sample_prior_line("CWE-89");

        // Concatenate two independent gzip members (member 1 has line1 + '\n', member 2 has line2).
        let mut combined_gz = gzip_bytes(format!("{l1}\n").as_bytes());
        combined_gz.extend_from_slice(&gzip_bytes(l2.as_bytes()));

        let bundle = sign_custom_bundle(
            &sk,
            &combined_gz,
            &[l1.as_str(), l2.as_str()],
            0,
            2,
            2,
            true,
        );
        let recs = imp
            .verify_bundle(&bundle)
            .expect("multi-member gzip must decode all members");
        assert_eq!(recs.len(), 2);
    }

    #[test]
    fn verify_bundle_blocks_pre_decode_b64_cap_and_gzip_bomb() {
        let sk = SigningKey::from_bytes(&[0x57_u8; 32]);
        let (_dir, imp) = test_importer(&sk);

        // 1. Pre-decode base64 cap (> MAX_SYNC_COMPRESSED_B64_BYTES) rejected before decoding.
        let mut huge_b64 = sign_custom_bundle(&sk, &gzip_bytes(b""), &[], 0, 0, 0, true);
        huge_b64.compressed_jsonl_b64 = "A".repeat(MAX_SYNC_COMPRESSED_B64_BYTES + 4);
        let err = imp
            .verify_bundle(&huge_b64)
            .expect_err("oversized base64 must fail pre-decode cap");
        assert!(err.to_string().contains("pre-decode cap"));

        // 2. Signed gzip bomb decompressing past MAX_SYNC_UNCOMPRESSED_BYTES (64 MiB) must fail!
        let mut enc = GzEncoder::new(Vec::new(), Compression::best());
        let chunk = vec![b'0'; 1024 * 1024]; // 1 MiB highly compressible zeros
        for _ in 0..65 {
            enc.write_all(&chunk).expect("write bomb chunk");
        }
        let bomb_gz = enc.finish().expect("finish bomb gz");
        // Verify the compressed bomb itself is tiny (~65 KiB) while expanding to 65 MiB.
        assert!(bomb_gz.len() < 256 * 1024);
        let bomb_bundle = sign_custom_bundle(&sk, &bomb_gz, &[], 0, 1, 1, true);
        let bomb_err = imp
            .verify_bundle(&bomb_bundle)
            .expect_err("gzip bomb exceeding 64 MiB must fail");
        assert!(bomb_err.to_string().contains("max uncompressed cap"));
    }

    #[test]
    fn verify_bundle_rejects_bad_schema_cursors_shards_and_malformed_crypto_headers() {
        let sk = SigningKey::from_bytes(&[0x58_u8; 32]);
        let (_dir, imp) = test_importer(&sk);
        let line = sample_prior_line("CWE-200");
        let gz = gzip_bytes(line.as_bytes());
        let base = sign_custom_bundle(&sk, &gz, &[line.as_str()], 10, 12, 1, true);

        // Bad schema
        let mut b = base.clone();
        b.schema = "lodestone.sync-delta/v99".into();
        assert!(imp.verify_bundle(&b).is_err());

        // Bad shard total == 0
        let mut b = base.clone();
        b.source_shard_total = 0;
        assert!(imp.verify_bundle(&b).is_err());

        // Bad shard index >= total
        let mut b = base.clone();
        b.source_shard_index = 2;
        assert!(imp.verify_bundle(&b).is_err());

        // Negative cursor_from
        let mut b = base.clone();
        b.cursor_from = -1;
        assert!(imp.verify_bundle(&b).is_err());

        // Inverted cursor_to < cursor_from
        let mut b = base.clone();
        b.cursor_to = 5;
        assert!(imp.verify_bundle(&b).is_err());

        // Missing signature / pubkey
        let mut b = base.clone();
        b.signature_ed25519_hex = None;
        assert!(imp.verify_bundle(&b).is_err());

        let mut b = base.clone();
        b.signer_pubkey_hex = None;
        assert!(imp.verify_bundle(&b).is_err());

        // Malformed hex / wrong lengths
        let mut b = base.clone();
        b.signer_pubkey_hex = Some("zzzz".into());
        assert!(imp.verify_bundle(&b).is_err());

        let mut b = base.clone();
        b.signer_pubkey_hex = Some("aa".repeat(16));
        assert!(imp.verify_bundle(&b).is_err());

        let mut b = base.clone();
        b.signature_ed25519_hex = Some("bb".repeat(32));
        assert!(imp.verify_bundle(&b).is_err());
    }

    #[test]
    fn verify_bundle_rejects_corrupt_gzip_invalid_utf8_record_count_and_malformed_jsonl() {
        let sk = SigningKey::from_bytes(&[0x59_u8; 32]);
        let (_dir, imp) = test_importer(&sk);

        // 1. Corrupt gzip (validly signed!)
        let bad_gz = sign_custom_bundle(&sk, b"not-a-gzip-stream", &[], 0, 1, 0, true);
        let err = imp.verify_bundle(&bad_gz).expect_err("corrupt gzip");
        assert!(err.to_string().contains("corrupt gzip"));

        // 2. Valid gzip of invalid UTF-8 (validly signed!)
        let bad_utf8_gz = gzip_bytes(&[0xff, 0xfe, 0xfd]);
        let bad_utf8 = sign_custom_bundle(&sk, &bad_utf8_gz, &[], 0, 1, 1, true);
        let err = imp.verify_bundle(&bad_utf8).expect_err("invalid UTF-8");
        assert!(err.to_string().contains("not valid UTF-8"));

        // 3. Record count mismatch (both header > payload and header < payload early-reject!)
        let line = sample_prior_line("CWE-918");
        let gz = gzip_bytes(line.as_bytes());
        let bad_count = sign_custom_bundle(&sk, &gz, &[line.as_str()], 0, 1, 2, true);
        let err = imp
            .verify_bundle(&bad_count)
            .expect_err("record count mismatch (header > payload)");
        assert!(err.to_string().contains("record_count mismatch"));

        // Payload has 5 non-empty NDJSON lines while header claims 1 -> fails BEFORE hashing excess lines!
        let many_lines = [line.as_str(); 5].join("\n");
        let many_gz = gzip_bytes(many_lines.as_bytes());
        let under_claimed = sign_custom_bundle(&sk, &many_gz, &[line.as_str()], 0, 1, 1, true);
        let err = imp
            .verify_bundle(&under_claimed)
            .expect_err("record count mismatch (header < payload)");
        assert!(err.to_string().contains("record_count mismatch"));

        // Empty NDJSON lines (e.g. newline-flood DoS from compromised signer) fail immediately on line 1.
        let empty_flood = "\n".repeat(99);
        let empty_flood_gz = gzip_bytes(empty_flood.as_bytes());
        let empty_bundle = sign_custom_bundle(&sk, &empty_flood_gz, &[], 0, 1, 100, true);
        let err = imp
            .verify_bundle(&empty_bundle)
            .expect_err("empty NDJSON lines must fail closed");
        assert!(err.to_string().contains("empty NDJSON record line"));

        // Trailing empty line also fails closed.
        let trailing_nl = format!("{line}\n");
        let trailing_gz = gzip_bytes(trailing_nl.as_bytes());
        let trailing_bundle =
            sign_custom_bundle(&sk, &trailing_gz, &[line.as_str(), ""], 0, 1, 2, true);
        let err = imp
            .verify_bundle(&trailing_bundle)
            .expect_err("trailing empty NDJSON line must fail closed");
        assert!(err.to_string().contains("empty NDJSON record line"));

        // Forged record_count > MAX_SYNC_UNCOMPRESSED_BYTES / 16 fails immediately.
        let over_cap = sign_custom_bundle(
            &sk,
            &gz,
            &[line.as_str()],
            0,
            1,
            (MAX_SYNC_UNCOMPRESSED_BYTES / 16) + 1,
            true,
        );
        let err = imp
            .verify_bundle(&over_cap)
            .expect_err("over-cap record_count must fail");
        assert!(err.to_string().contains("exceeds maximum possible records"));

        let huge_claim = sign_custom_bundle(&sk, &gz, &[line.as_str()], 0, 1, u64::MAX, true);
        let err = imp
            .verify_bundle(&huge_claim)
            .expect_err("absurd record_count must fail");
        assert!(err.to_string().contains("exceeds maximum possible records"));

        // 4. Malformed JSONL record (validly signed with matching Merkle root!)
        let bogus_line = r#"{"kind":"unknown_record_type","x":1}"#;
        let bogus_gz = gzip_bytes(bogus_line.as_bytes());
        let bad_jsonl = sign_custom_bundle(&sk, &bogus_gz, &[bogus_line], 0, 1, 1, true);
        let err = imp.verify_bundle(&bad_jsonl).expect_err("malformed JSONL");
        assert!(err.to_string().contains("invalid JSONL record"));

        // 5. SHA-256 Merkle root mismatch (validly signed with mismatched sha256 root)
        let mut bad_sha = sign_custom_bundle(&sk, &gz, &[line.as_str()], 0, 1, 1, true);
        bad_sha.merkle_root_sha256 = "0".repeat(64);
        // Re-sign so signature passes and Merkle check catches it
        let compressed = base64_decode(&bad_sha.compressed_jsonl_b64).expect("b64");
        let comp_b3 = blake3_hex(&compressed);
        let p = SyncSigningPayload {
            domain: SYNC_SIGNING_DOMAIN,
            schema: &bad_sha.schema,
            source_shard_index: bad_sha.source_shard_index,
            source_shard_total: bad_sha.source_shard_total,
            cursor_from: bad_sha.cursor_from,
            cursor_to: bad_sha.cursor_to,
            record_count: bad_sha.record_count,
            merkle_root_blake3: &bad_sha.merkle_root_blake3,
            merkle_root_sha256: &bad_sha.merkle_root_sha256,
            compressed_payload_blake3: &comp_b3,
        };
        let sig = sk.sign(&build_sync_signing_bytes(&p).expect("bytes"));
        bad_sha.signature_ed25519_hex = Some(hex::encode(sig.to_bytes()));
        let err = imp
            .verify_bundle(&bad_sha)
            .expect_err("sha256 merkle mismatch");
        assert!(err.to_string().contains("SHA-256 root mismatch"));
    }
}
