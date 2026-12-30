//! Typed fail-closed errors for `lodestone-scope`.

use lodestone_core::CoreError;
use thiserror::Error;

/// Top-level error type for scope ingestion, canonicalization, diffing, Chaos sync, and export.
#[derive(Debug, Error)]
pub enum ScopeGovError {
    /// Failed to parse a scope feed, rule, or configuration payload.
    #[error("scope parse error: {0}")]
    Parse(String),
    /// Core kernel error (JCS, RFC 3339, scope/network guard, JSON).
    #[error("core error: {0}")]
    Core(#[from] CoreError),
    /// HTTP transport or unexpected status error from a public feed connector.
    #[error("feed HTTP error: {0}")]
    Http(String),
    /// Feed response body exceeded the configured pod memory ceiling.
    #[error("feed response size cap exceeded: {actual} bytes > {limit} bytes")]
    ResponseTooLarge {
        /// Bytes observed.
        actual: u64,
        /// Configured cap in bytes.
        limit: u64,
    },
    /// I/O error reading fixtures or writing exported policy artifacts.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// TOML serialization error.
    #[error("TOML serialization error: {0}")]
    Toml(#[from] toml::ser::Error),
    /// Chaos public dataset sync, decompression, or safety-guard failure.
    #[error("Chaos dataset error: {0}")]
    Chaos(#[from] ChaosError),
    /// Exported policy failed semantic or external validator checks.
    #[error("policy export validation error: {0}")]
    ExportValidation(String),
}

/// Fail-closed safety and parsing errors for [`crate::chaos::ChaosPublicDatasetConnector`].
#[derive(Debug, Error)]
pub enum ChaosError {
    /// Archive URL did not match the strict `https://chaos-data.projectdiscovery.io/<slug>.zip` pin.
    #[error("invalid Chaos archive URL rejected (SSRF pin): `{0}`")]
    InvalidArchiveUrl(String),
    /// Compressed archive exceeded `MAX_ZIP_COMPRESSED_BYTES` for the active pod profile.
    #[error("Chaos archive exceeds compressed size cap: {actual} bytes > {limit} bytes")]
    ArchiveTooLarge {
        /// Compressed size in bytes.
        actual: u64,
        /// Allowed ceiling in bytes.
        limit: u64,
    },
    /// Archive tripped a zip-bomb ceiling (entry count, uncompressed byte cap, or compression ratio).
    #[error("Chaos zip-bomb safety ceiling tripped: {reason}")]
    ZipBombRejected {
        /// Specific zip-bomb ceiling violated.
        reason: String,
    },
    /// Archive contained a path-traversal, subdirectory, symlink, or non-`.txt` member name.
    #[error("unsafe Chaos ZIP member rejected: `{0}`")]
    UnsafeMemberName(String),
    /// Underlying PKZIP archive structure was corrupt or unsupported.
    #[error("corrupt Chaos ZIP archive: {0}")]
    ZipParse(String),
    /// HTTP transport or status failure.
    #[error("Chaos HTTP error: {0}")]
    Http(String),
    /// Underlying I/O or decompression error.
    #[error("Chaos I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Core kernel error (e.g. `FeedHttpClient` scope denial or RFC 3339 parse error).
    #[error("Chaos core error: {0}")]
    Core(#[from] CoreError),
}
