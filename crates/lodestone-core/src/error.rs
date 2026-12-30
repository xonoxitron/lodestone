//! Shared typed error definitions across the LODESTONE workspace.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Fail-closed reason why a candidate target or IP was denied by the scope gate.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Error)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum ScopeDenyReason {
    /// Target identifier could not be parsed or contained forbidden control/whitespace/userinfo bytes.
    #[error("malformed candidate target: {detail}")]
    MalformedCandidate {
        /// Human-readable parse failure explanation.
        detail: String,
    },
    /// Candidate IP or hostname matches an unconditional infrastructure hard-block (RFC1918, IMDS, loopback, etc.).
    #[error("hard-blocked infrastructure target ({category}): {value}")]
    HardBlockedInfra {
        /// Hard-block category (e.g. `rfc1918`, `cloud_imds`, `loopback`, `nat64`).
        category: String,
        /// The blocked IP or hostname string.
        value: String,
    },
    /// DNS resolution returned zero records or a mixed RRset containing at least one blocked IP.
    #[error("mixed or empty DNS resolution failed closed: {detail}")]
    MixedPrivateResolution {
        /// Diagnostic summary of the rejected RRset.
        detail: String,
    },
    /// Candidate matched an explicit program out-of-scope exclusion rule (exclusions always win).
    #[error("explicitly excluded by rule `{rule_id}`")]
    ExplicitlyExcluded {
        /// Canonical rule ID of the matching exclusion.
        rule_id: String,
    },
    /// Program is inactive or its policy forbids the requested action (e.g., `PassiveOnly`).
    #[error("disallowed by program policy: {detail}")]
    PolicyDisallowed {
        /// Specific policy rule that blocked execution.
        detail: String,
    },
    /// Candidate did not match any active authorized in-scope include rule.
    #[error("target not matched by any active in-scope rule")]
    NotInScope,
    /// Feed host was not in the pinned feed allowlist.
    #[error("feed host `{host}` not in pinned allowlist")]
    FeedHostNotAllowed {
        /// Rejected feed hostname.
        host: String,
    },
}

/// Core kernel errors produced by `lodestone-core`.
#[derive(Debug, Error)]
pub enum CoreError {
    /// RFC 8785 JCS canonicalization error (e.g. non-finite IEEE-754 float).
    #[error("JCS canonicalization failed: {0}")]
    Jcs(String),
    /// Invalid RFC 3339 timestamp string.
    #[error("invalid RFC 3339 timestamp: {0}")]
    InvalidTimestamp(String),
    /// Invalid shard configuration (`total == 0` or `index >= total`).
    #[error("invalid shard configuration: index={index}, total={total}")]
    InvalidShardConfig {
        /// Zero-based shard index.
        index: u32,
        /// Total shard count.
        total: u32,
    },
    /// Verification proof receipt failed mandatory invariants.
    #[error("invalid oracle proof receipt: {0}")]
    InvalidOracleProof(String),
    /// Illegal hypothesis state-machine transition.
    #[error("invalid hypothesis transition from {from} to {to}: {detail}")]
    InvalidHypothesisTransition {
        /// Current state label.
        from: &'static str,
        /// Attempted target state label.
        to: &'static str,
        /// Explanation.
        detail: String,
    },
    /// Scope or network guard denied an operation.
    #[error("scope denied: {0}")]
    ScopeDenied(#[from] ScopeDenyReason),
    /// HTTP client construction or network error.
    #[error("HTTP guard error: {0}")]
    Http(String),
    /// JSON serialization/deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Errors emitted by ASM pipeline stage adapters.
#[derive(Debug, Error)]
pub enum StageError {
    /// Scope gate blocked one or more inputs.
    #[error("scope denied: {0}")]
    ScopeDenied(#[from] ScopeDenyReason),
    /// Required binary is missing from the host.
    #[error("binary unavailable: {0}")]
    BinaryUnavailable(String),
    /// Subprocess timed out or was cancelled via `CancellationToken`.
    #[error("stage cancelled or timed out: {0}")]
    CancelledOrTimeout(String),
    /// Subprocess exited with a non-zero status or malformed output.
    #[error("stage execution failed: {0}")]
    ExecutionFailed(String),
    /// Rate limit or WAF challenge backoff paused the host.
    #[error("host paused due to rate-limit/WAF backoff until {resume_at_unix}")]
    BackoffPaused {
        /// UNIX timestamp (seconds) when backoff expires.
        resume_at_unix: i64,
    },
    /// I/O error while reading/writing bounded temp files or pipes.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Underlying core error.
    #[error("core error: {0}")]
    Core(#[from] CoreError),
}

/// Errors emitted by the tiered Micro-AI decision engine (`lodestone-ai`).
#[derive(Debug, Error)]
pub enum AiError {
    /// Requested AI tier or model backend is not available or weights are missing.
    #[error("backend unavailable: {0}")]
    BackendUnavailable(String),
    /// Structured JSON response failed schema validation or contained unknown fields.
    #[error("schema validation failed: {0}")]
    SchemaViolation(String),
    /// AI budget exhausted for the current scheduling window.
    #[error("AI token/compute budget exhausted")]
    BudgetExhausted,
    /// Corrupt or CRC-mismatched model checkpoint.
    #[error("corrupt checkpoint: {0}")]
    CorruptCheckpoint(String),
    /// HTTP or subprocess transport error.
    #[error("inference transport failed: {0}")]
    Transport(String),
    /// Underlying core error.
    #[error("core error: {0}")]
    Core(#[from] CoreError),
}

/// Errors emitted by the SQLite WAL persistence actor (`lodestone-store`).
#[derive(Debug, Error)]
pub enum StoreError {
    /// Database error from SQLite.
    #[error("SQLite error: {0}")]
    Sqlite(String),
    /// Writer actor channel closed unexpectedly.
    #[error("SQLite writer actor shut down")]
    ActorClosed,
    /// Requested record was not found.
    #[error("record not found: {0}")]
    NotFound(String),
    /// Cryptographic integrity or signature verification failure during delta sync.
    #[error("sync integrity failure: {0}")]
    SyncIntegrity(String),
    /// Serialization error.
    #[error("serialization error: {0}")]
    Serialization(String),
    /// Underlying core error.
    #[error("core error: {0}")]
    Core(#[from] CoreError),
}

/// Errors emitted by verification oracles, Merkle sealing, and disclosure packaging.
#[derive(Debug, Error)]
pub enum EvidenceError {
    /// Replay verification failed or negative control matched.
    #[error("verification failed: {0}")]
    VerificationFailed(String),
    /// Merkle root or Ed25519 signature verification failed (fail-closed).
    #[error("cryptographic integrity check failed: {0}")]
    IntegrityFailed(String),
    /// Disclosure packaging tool (`bounty-report-studio`) returned an error.
    #[error("disclosure packaging error: {0}")]
    PackagingFailed(String),
    /// Scope gate blocked a replay oracle probe.
    #[error("scope denied: {0}")]
    ScopeDenied(#[from] ScopeDenyReason),
    /// Underlying core error.
    #[error("core error: {0}")]
    Core(#[from] CoreError),
    /// I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Errors emitted by optional sibling security suite bridges.
#[derive(Debug, Error)]
pub enum BridgeError {
    /// Sibling binary or data file is not installed on this host.
    #[error("sibling tool unavailable: {0}")]
    Unavailable(String),
    /// Input handle or path failed safety validation (e.g., path traversal rejection).
    #[error("invalid bridge input: {0}")]
    InvalidInput(String),
    /// Sibling tool returned a non-zero exit code or unparseable output.
    #[error("bridge invocation failed: {0}")]
    InvocationFailed(String),
    /// Decompression or response size cap exceeded.
    #[error("resource cap exceeded: {0}")]
    CapExceeded(String),
    /// I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Underlying core error.
    #[error("core error: {0}")]
    Core(#[from] CoreError),
}
