//! `lodestone-core` — Pure-Safe Rust Foundation Kernel for **LODESTONE**.
//!
//! Provides the shared zero-unsafe types, cryptographic primitives, security invariants,
//! and trait boundaries consumed by all sibling workspace crates:
//! - [`error`]: Typed fail-closed error hierarchy across all 9 crates.
//! - [`jcs`]: RFC 8785 JCS (`ryu-js`), BLAKE3/SHA-256, RFC 6962 Merkle v2, and pure-Rust RFC 3339 math.
//! - [`redact`]: Linear-time `O(n)` secret/PII scrubber and CWE-150 ANSI sanitizer.
//! - [`ifc`]: Compile-time FIDES/CaMeL `Trusted<T>`/`Untrusted<T>`/`Declassified<T>`, `CapabilitySinkPolicy`, `TarpitGuard`, and nonce fencing.
//! - [`hypothesis`]: Typed `HypothesisLedger` FSM, Bayesian log-odds, and proof-sealed `OracleProofReceipt`.
//! - [`calibration_dto`]: `OriginBaseline` SimHash, `AuthProfile`, Venn-Abers, CRC metrics, STADS optimal stopping, chains, and delta sync DTOs.
//! - [`net_guard`]: Unconditional IPv4/IPv6/IMDS/NAT64/6to4/Teredo hard-blocks, `HardBlockOnlyResolver`, `PinnedScopeResolver`, and bounded HTTP reads.
//! - [`shard`]: Brokerless Jump Consistent Hashing for horizontal pod-fleet sharding.
//! - [`types`]: Canonical cross-crate DTOs, OWASP OAM graph taxonomy, pod budgets, Chaos schema, and async trait interfaces.

#![forbid(unsafe_code)]

pub mod calibration_dto;
pub mod error;
pub mod gatekeeper;
pub mod hypothesis;
pub mod ifc;
pub mod jcs;
pub mod net_guard;
pub mod redact;
pub mod shard;
pub mod types;

pub use calibration_dto::{
    hamming_distance, tag_skeleton_simhash64, AuthDiffVerdict, AuthProfile, CalibrationMetrics,
    ChainFinding, ChainScore, DuplicateRiskScore, OriginBaseline, StoppingDecision,
    SyncDeltaBundle, VennAbersInterval,
};
pub use error::{
    AiError, BridgeError, CoreError, EvidenceError, ScopeDenyReason, StageError, StoreError,
};
pub use gatekeeper::*;
pub use hypothesis::{
    CausalDeltaDiff, Hypothesis, HypothesisId, HypothesisLedger, HypothesisState, OracleKind,
    OracleProofReceipt, ProbeAction, ProbeObservation, ReplayTripletProof,
    MAX_ORACLE_POSITIVE_ATTEMPTS,
};
pub use ifc::{
    contains_stealth_unicode, declassify_http_response, nonce_fence_untrusted,
    CapabilitySinkPolicy, Confidentiality, DataProvenance, Declassified, FidesLabel, Integrity,
    RawHttpSnippet, SafeHttpSummary, SinkDecision, SinkKind, TarpitGuard, TarpitVerdict, Trusted,
    Untrusted,
};
pub use jcs::{
    blake3_bytes, blake3_hex, blake3_prefix_u64, canonical_finding_key, canonicalize_json_value,
    deterministic_graph_node_id, format_unix_rfc3339, merkle_root_v2_blake3, merkle_root_v2_sha256,
    now_unix_secs, parse_rfc3339_to_unix_nanos, parse_rfc3339_to_unix_secs, sha256_bytes,
    sha256_hex, to_jcs_bytes, to_jcs_string, MAX_JCS_DEPTH, MERKLE_V2_DOMAIN_PREFIX,
    SYNC_BUNDLE_SCHEMA, SYNC_DELTA_SIG_DOMAIN, SYNC_DELTA_SIG_DOMAIN_STR,
};
pub use net_guard::{
    build_feed_http_client, build_scoped_http_client, is_hard_blocked_hostname, is_hard_blocked_ip,
    is_hard_blocked_ipv4, is_hard_blocked_ipv6, parse_ambiguous_ipv4_literal,
    read_http_body_bounded, validate_feed_url, validate_resolved_rrset, validate_scoped_url,
    FeedHttpClient, HardBlockOnlyResolver, PinnedScopeResolver, ScopeAction, ScopeCandidate,
    ScopeDecision, ScopeEvaluator, ScopedHttpClient,
};
pub use redact::{sanitize_ansi_cwe150, SecretRedactor};
pub use shard::{jump_consistent_hash, shard_key_for_asset, ShardConfig};
pub use types::{
    is_valid_oam_relation, ActionVector32, AdapterStatus, ArtifactDiffSummary, AssetKind,
    AssetObservables, AutomationPolicy, BridgeInventoryReport, ChaosIndexEntry, ChaosSyncStats,
    CommandExecutor, CommandResult, CommandSpec, DecisionReceipt, DecisionRouter, DeltaEvent,
    DeltaEventKind, EcosystemBridge, EvidenceArtifactLeaf, EvidenceBundleV1, ExcavatedArtifact,
    FeatureVector160, Finding, FindingOracle, FindingSeverity, FindingStatus, GraphEdge, GraphNode,
    OamEntityKind, OamRelation, PayoutTable, Platform, PodBudget, PodProfile, ProgramMetrics,
    ProgramPolicy, ProgramRecord, SafeHarborTier, ScopeRule, Stage, StageAdapter, StageContext,
    StageInput, StageOutput, StageStats, StateStore, TakeoverAuditResult, TelemetryValue,
    ValuationBreakdown, ValuationScorer, WorkUnit, WorkUnitStatus,
};
