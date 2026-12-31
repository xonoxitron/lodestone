//! First-class zero-key ProjectDiscovery Chaos public dataset connector (`#25`, `#26`):
//! - Conditional `ETag`/`Last-Modified` polling of `https://chaos-data.projectdiscovery.io/index.json`
//!   via [`lodestone_core::FeedHttpClient`].
//! - Strict SSRF URL pin (`^https://chaos-data\.projectdiscovery\.io/[A-Za-z0-9._-]+\.zip$`).
//! - Pure-safe-Rust `zip 6.0` + `flate2/rust_backend` in-memory streaming decompression with
//!   hard zip-bomb guards (`MAX_ZIP_COMPRESSED_BYTES`, `MAX_ZIP_ENTRIES = 512`, member allowlist
//!   `^[A-Za-z0-9._-]+\.txt$`, `BufReader` line-by-line streaming with `Read::take()` capping
//!   `32 MiB`/entry, `64 MiB`/total, `100x` compression ratio -> [`ChaosError::ZipBombRejected`],
//!   and bounded non-UTF8 line dropping without 3x RAM expansion).
//! - Zero raw `.zip` file retention on disk.
//! - Zero-allocation dirty-line sanitizer, authoritative [`CompiledScopeAst`] filtering, and
//!   gzip-compressed sorted little-endian `u64` BLAKE3 `seen_hashes_zblob` differ (`64 MiB` cap)
//!   with `O(N + M)` two-pointer merge emitting `ProgramLaunched`, `ChaosSubdomainsChanged`, and
//!   `SubdomainNewlyResolved`.

use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::time::Duration;

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use futures_util::stream::{self, StreamExt};
use lodestone_core::{
    blake3_prefix_u64, build_feed_http_client, parse_rfc3339_to_unix_nanos, ChaosIndexEntry,
    ChaosSyncStats, DeltaEvent, DeltaEventKind, FeedHttpClient, Platform, PodBudget, ProgramRecord,
    ScopeAction, ScopeCandidate, ScopeEvaluator,
};
use reqwest::header::{ETAG, IF_MODIFIED_SINCE, IF_NONE_MATCH, LAST_MODIFIED};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use tracing::warn;
use url::Url;
use zip::ZipArchive;

use crate::ast::{canonicalize_domain, CompiledScopeAst};
use crate::connectors::{
    read_response_bounded, sanitize_conditional_header, DEFAULT_FEED_USER_AGENT,
};
use crate::diff::deterministic_event_id;
use crate::error::{ChaosError, ScopeGovError};

/// Official ProjectDiscovery Chaos public index JSON URL.
pub const CHAOS_INDEX_URL: &str = "https://chaos-data.projectdiscovery.io/index.json";

/// Official pinned Chaos public dataset hostname.
pub const CHAOS_ALLOWED_HOST: &str = "chaos-data.projectdiscovery.io";

/// Maximum `index.json` payload size (`16 MiB`; live index is ~280 KiB).
pub const MAX_CHAOS_INDEX_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum compressed `.zip` size on 2 GB pods (`25 MiB`).
pub const MAX_ZIP_COMPRESSED_BYTES_2GB: u64 = 25 * 1024 * 1024;

/// Maximum compressed `.zip` size on 4–8 GB pods (`50 MiB`).
pub const MAX_ZIP_COMPRESSED_BYTES_4GB: u64 = 50 * 1024 * 1024;

/// Maximum archive entry count per Chaos `.zip` (`512`).
pub const MAX_ZIP_ENTRIES: usize = 512;

/// Maximum uncompressed bytes per single `.txt` member (`32 MiB`).
pub const MAX_ENTRY_UNCOMPRESSED_BYTES: u64 = 32 * 1024 * 1024;

/// Maximum total uncompressed bytes across all members of one `.zip` (`64 MiB`).
pub const MAX_TOTAL_UNCOMPRESSED_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum decompression expansion ratio (`100x`) before aborting as [`ChaosError::ZipBombRejected`].
pub const MAX_COMPRESSION_RATIO: u64 = 100;

/// Maximum decompressed bytes permitted when reading a stored `seen_hashes_zblob`
/// (`64 MiB` = 8M hashes, unified across `lodestone-scope`, `lodestone-store`, and `lodestone-bridges`).
pub const MAX_SEEN_HASHES_DECOMPRESSED_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum per-program `SubdomainNewlyResolved` [`DeltaEvent`]s emitted during a single Chaos
/// sync cycle before emitting a single overflow summary event (prevents ~1 GiB OOM on large zips).
pub const MAX_CHAOS_SUBDOMAIN_EVENTS_PER_PROGRAM: usize = 10_000;

/// Maximum single line length read from a Chaos `.txt` member before dropping as dirty (`4 KiB`).
const MAX_CHAOS_LINE_BYTES: usize = 4096;

/// Hard zip-bomb and decompression bounds enforced on every Chaos archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChaosZipLimits {
    /// Maximum compressed `.zip` payload size in bytes.
    pub max_compressed_bytes: u64,
    /// Maximum number of files inside the archive.
    pub max_entries: usize,
    /// Maximum uncompressed bytes per individual member file.
    pub max_entry_uncompressed_bytes: u64,
    /// Maximum total uncompressed bytes across the entire archive.
    pub max_total_uncompressed_bytes: u64,
    /// Maximum uncompressed-to-compressed expansion ratio.
    pub max_compression_ratio: u64,
}

impl ChaosZipLimits {
    /// Builds archive safety limits calibrated to a [`PodBudget`].
    #[must_use]
    pub const fn for_pod(budget: PodBudget) -> Self {
        Self {
            max_compressed_bytes: budget.max_chaos_zip_bytes,
            max_entries: MAX_ZIP_ENTRIES,
            max_entry_uncompressed_bytes: MAX_ENTRY_UNCOMPRESSED_BYTES,
            max_total_uncompressed_bytes: MAX_TOTAL_UNCOMPRESSED_BYTES,
            max_compression_ratio: MAX_COMPRESSION_RATIO,
        }
    }
}

impl Default for ChaosZipLimits {
    fn default() -> Self {
        Self {
            max_compressed_bytes: MAX_ZIP_COMPRESSED_BYTES_4GB,
            max_entries: MAX_ZIP_ENTRIES,
            max_entry_uncompressed_bytes: MAX_ENTRY_UNCOMPRESSED_BYTES,
            max_total_uncompressed_bytes: MAX_TOTAL_UNCOMPRESSED_BYTES,
            max_compression_ratio: MAX_COMPRESSION_RATIO,
        }
    }
}

/// Persisted watermark and compressed membership digest blob for one Chaos-tracked program
/// (mirrors `lodestone-store`'s `chaos_program_state` table).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChaosProgramWatermark {
    /// Canonical LODESTONE program ID (e.g. `"hackerone:alohi"`).
    pub program_id: String,
    /// Chaos index display name.
    pub chaos_name: String,
    /// Pinned Chaos `.zip` archive URL.
    pub chaos_url: String,
    /// Last observed HTTP `ETag` of the `.zip` archive.
    pub etag: Option<String>,
    /// Last observed HTTP `Last-Modified` of the `.zip` archive.
    pub last_modified: Option<String>,
    /// Last processed `last_updated` RFC 3339 string (or `YYYY-MM-DD` from Boresight seed).
    pub last_updated: String,
    /// Last observed subdomain count.
    pub last_count: u64,
    /// Gzip-compressed sorted little-endian `u64` BLAKE3 prefixes of all seen in-scope FQDNs.
    pub seen_hashes_zblob: Vec<u8>,
}

/// Result of a conditional `index.json` fetch.
#[derive(Debug, Clone)]
pub enum ChaosIndexFetch {
    /// `304 Not Modified`; index unchanged.
    NotModified,
    /// Freshly parsed index with updated conditional HTTP cache headers.
    Updated {
        /// Parsed [`ChaosIndexEntry`] items.
        entries: Vec<ChaosIndexEntry>,
        /// Response `ETag`, if supplied.
        etag: Option<String>,
        /// Response `Last-Modified`, if supplied.
        last_modified: Option<String>,
    },
}

/// Output of streaming, sanitizing, filtering, and diffing a single Chaos `.zip` archive.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChaosZipDiffOutput {
    /// Newly discovered scope-cleared FQDNs (`new_set \ prev_hashes`).
    pub new_subdomains: Vec<String>,
    /// Updated sorted unique `u64` BLAKE3 prefix hashes (`prev_hashes ∪ seen_in_zip`).
    pub updated_hashes: Vec<u64>,
    /// Count of malformed / dirty / non-UTF8 lines safely dropped (e.g. `u003ewww.coinspot.com.au`).
    pub dirty_lines_dropped: u64,
    /// Count of syntactically valid FQDNs rejected by [`CompiledScopeAst`].
    pub out_of_scope_dropped: u64,
    /// Total valid in-scope FQDNs seen in this archive.
    pub total_valid_in_scope: u64,
}

/// Default bounded concurrent `.zip` archive download/diff fan-out during Chaos sync.
pub const DEFAULT_CHAOS_SYNC_CONCURRENCY: usize = 4;

/// Maximum allowed concurrent `.zip` archive streams during a single Chaos sync pass.
pub const MAX_CHAOS_SYNC_CONCURRENCY: usize = 8;

const fn default_chaos_sync_concurrency() -> usize {
    DEFAULT_CHAOS_SYNC_CONCURRENCY
}

/// Optional execution controls for [`ChaosPublicDatasetConnector::sync_tracked_programs_with_config`]
/// (backwards-compatible `Default` preserves unbounded all-program sync with bounded concurrency `4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChaosSyncConfig {
    /// Optional cap on how many changed `.zip` archives are streamed in one sync pass (`None` = unlimited).
    #[serde(default)]
    pub max_archives: Option<usize>,
    /// Optional case-insensitive program filter matching either canonical `program_id`
    /// (e.g. `"hackerone:twilio"`) or its handle slug (e.g. `"twilio"`).
    #[serde(default)]
    pub program_filter: Option<String>,
    /// Bounded archive streaming concurrency (clamped to `1..=8`, default `4`).
    #[serde(default = "default_chaos_sync_concurrency")]
    pub max_concurrency: usize,
}

impl Default for ChaosSyncConfig {
    fn default() -> Self {
        Self {
            max_archives: None,
            program_filter: None,
            max_concurrency: DEFAULT_CHAOS_SYNC_CONCURRENCY,
        }
    }
}

/// Validates that `file` is a single safe `.zip` filename segment (no path separators `/` or `\`,
/// no query/fragment/percent-encoding `?`/`#`/`%`, no leading `.` or exact `.`/`..`, no ASCII or
/// Unicode control/whitespace characters, while permitting real live Chaos archive names
/// containing `&`, `!`, `(`, `)`, non-ASCII UTF-8 letters such as `ö`/`é`, and internal `..`
/// before `.zip` like `abercrombie_&_fitch_management_co..zip`).
fn is_valid_chaos_zip_filename(file: &str) -> bool {
    if file.is_empty() || file.len() > 255 || file.starts_with('.') {
        return false;
    }
    let Some(stem) = file.strip_suffix(".zip") else {
        return false;
    };
    if stem.is_empty() || stem == "." || stem == ".." {
        return false;
    }
    for ch in stem.chars() {
        if ch.is_control() || ch.is_whitespace() {
            return false;
        }
        if ch.is_ascii() {
            let allowed = ch.is_ascii_alphanumeric()
                || matches!(
                    ch,
                    '.' | '_' | '-' | '&' | '!' | '(' | ')' | '+' | '\'' | ','
                );
            if !allowed {
                return false;
            }
        }
    }
    true
}

/// Validates that `url` targets `https://chaos-data.projectdiscovery.io/<single-segment>.zip`.
///
/// Permits valid live Chaos single-segment filenames containing `&`, `!`, `(`, `)`, non-ASCII
/// UTF-8 (e.g. `ö`, `é`), and internal `..` before `.zip` (e.g.
/// `abercrombie_&_fitch_management_co..zip`, `at&t.zip`, `engel_&_völkers.zip`), while strictly
/// rejecting `/` or `\` path separators, exact `.`/`..`/dotfile segments, query/fragment/percent
/// characters (`?`, `#`, `%`), control/whitespace bytes, non-HTTPS schemes, and unpinned hosts.
///
/// # Errors
/// Returns [`ChaosError::InvalidArchiveUrl`] on mismatch.
pub fn validate_chaos_zip_url(url: &str) -> Result<(), ChaosError> {
    const PREFIX: &str = "https://chaos-data.projectdiscovery.io/";
    let Some(file) = url.strip_prefix(PREFIX) else {
        return Err(ChaosError::InvalidArchiveUrl(url.to_owned()));
    };
    if !is_valid_chaos_zip_filename(file) {
        return Err(ChaosError::InvalidArchiveUrl(url.to_owned()));
    }
    Ok(())
}

/// Validates a Chaos `.zip` internal member filename against `^[A-Za-z0-9._-]+\.txt$`,
/// blocking path traversal (`..`), leading `.`, subdirectories (`/` or `\`), and non-`.txt` files.
#[must_use]
pub fn is_safe_chaos_member_name(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".txt") else {
        return false;
    };
    !stem.is_empty()
        && !name.starts_with('.')
        && !name.contains("..")
        && stem
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Computes the compact 8-byte BLAKE3 prefix digest for a canonicalized FQDN.
#[must_use]
pub fn hash_fqdn_u64(canonical_fqdn: &str) -> u64 {
    blake3_prefix_u64(canonical_fqdn.as_bytes())
}

/// Encodes a slice of `u64` FQDN digests into a sorted, deduplicated, gzip-compressed
/// canonical **little-endian** `seen_hashes_zblob` byte vector (pure-safe-Rust `flate2/rust_backend`).
///
/// # Errors
/// Returns [`ChaosError::Io`] on compression failure.
pub fn encode_seen_hashes_zblob(hashes: &[u64]) -> Result<Vec<u8>, ChaosError> {
    if hashes.is_empty() {
        return Ok(Vec::new());
    }
    let already_strictly_sorted = hashes.windows(2).all(|w| w[0] < w[1]);
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    if already_strictly_sorted {
        for &h in hashes {
            encoder.write_all(&h.to_le_bytes())?;
        }
    } else {
        let mut sorted = hashes.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        for h in sorted {
            encoder.write_all(&h.to_le_bytes())?;
        }
    }
    Ok(encoder.finish()?)
}

/// Decodes a gzip-compressed canonical little-endian `seen_hashes_zblob` back into a sorted
/// `Vec<u64>` with a `64 MiB` bounded read ceiling preventing decompression bombs in stored blobs.
///
/// # Errors
/// Returns [`ChaosError::ZipBombRejected`], [`ChaosError::ZipParse`], or [`ChaosError::Io`].
pub fn decode_seen_hashes_zblob(zblob: &[u8]) -> Result<Vec<u64>, ChaosError> {
    if zblob.is_empty() {
        return Ok(Vec::new());
    }
    let decoder = GzDecoder::new(Cursor::new(zblob));
    let mut raw = Vec::new();
    decoder
        .take(MAX_SEEN_HASHES_DECOMPRESSED_BYTES + 1)
        .read_to_end(&mut raw)?;
    if raw.len() as u64 > MAX_SEEN_HASHES_DECOMPRESSED_BYTES {
        return Err(ChaosError::ZipBombRejected {
            reason: format!(
                "seen_hashes_zblob exceeded {MAX_SEEN_HASHES_DECOMPRESSED_BYTES} uncompressed bytes"
            ),
        });
    }
    if raw.len() % 8 != 0 {
        return Err(ChaosError::ZipParse(format!(
            "corrupt seen_hashes_zblob byte length {} (not multiple of 8)",
            raw.len()
        )));
    }
    let mut hashes = Vec::with_capacity(raw.len() / 8);
    for chunk in raw.chunks_exact(8) {
        let arr: [u8; 8] = [
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ];
        hashes.push(u64::from_le_bytes(arr));
    }
    if !hashes.windows(2).all(|w| w[0] < w[1]) {
        hashes.sort_unstable();
        hashes.dedup();
    }
    Ok(hashes)
}

const DIRTY_ESCAPE_TOKENS: [&str; 8] = [
    "u003e", "u003c", "u002f", "u0022", "u0027", "u003d", "u0026", "u0020",
];
const DIRTY_DOT_TOKENS: [&str; 8] = [
    ".u003e", ".u003c", ".u002f", ".u0022", ".u0027", ".u003d", ".u0026", ".u0020",
];

/// Sanitizes and canonicalizes a single raw line extracted from a Chaos `.txt` archive member
/// with zero intermediate `format!` allocations.
///
/// Returns `None` (incrementing `dirty_lines_dropped`) for:
/// - Empty lines, wildcards (`*.foo.com`), control characters, whitespace, or malformed DNS labels.
/// - Live-observed HTML/JSON Unicode-escape scraping artifacts (`u003ewww.coinspot.com.au`,
///   `u003c...`, `u002f...`, `u0022...`, `u0027...`, `\u...`, `<`, `>`, `%`).
/// - Single-label non-FQDN strings.
#[must_use]
pub fn sanitize_chaos_line(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    if trimmed
        .bytes()
        .any(|b| matches!(b, b'*' | b'<' | b'>' | b'\\' | b'%'))
    {
        return None;
    }
    let canon = canonicalize_domain(trimmed).ok()?;
    if !canon.contains('.') {
        return None;
    }
    // `canon` is already lowercase ASCII; reject JSON/HTML escape artifacts with zero allocs.
    if DIRTY_ESCAPE_TOKENS.iter().any(|tok| canon.starts_with(tok))
        || DIRTY_DOT_TOKENS.iter().any(|tok| canon.contains(tok))
    {
        return None;
    }
    Some(canon)
}

/// Builds an initial `seen_hashes_zblob` from a line stream (e.g., `boresight`'s
/// `<BORESIGHT_DATA_DIR>/subdomains/<handle>.txt.gz`), strictly passing every line through
/// [`sanitize_chaos_line`] and `scope`.
///
/// Returns `(seen_hashes_zblob, valid_count, dirty_dropped, oos_dropped)`.
///
/// # Errors
/// Returns [`ChaosError::Io`] on gzip encoding failure.
pub fn seed_seen_hashes_from_lines<'a, I>(
    lines: I,
    scope: &dyn ScopeEvaluator,
) -> Result<(Vec<u8>, u64, u64, u64), ChaosError>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut hashes: Vec<u64> = Vec::new();
    let mut dirty = 0_u64;
    let mut oos = 0_u64;

    for raw in lines {
        let Some(fqdn) = sanitize_chaos_line(raw) else {
            if !raw.trim().is_empty() {
                dirty += 1;
            }
            continue;
        };
        if scope
            .evaluate(
                &ScopeCandidate::Host { host: fqdn.clone() },
                ScopeAction::Passive,
            )
            .is_allowed()
        {
            hashes.push(hash_fqdn_u64(&fqdn));
        } else {
            oos += 1;
        }
    }

    hashes.sort_unstable();
    hashes.dedup();
    let valid_count = hashes.len() as u64;
    let zblob = encode_seen_hashes_zblob(&hashes)?;
    Ok((zblob, valid_count, dirty, oos))
}

/// Linear `O(N + M)` two-pointer union of two sorted deduplicated `u64` slices.
fn merge_sorted_unique_u64(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0_usize, 0_usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    if i < a.len() {
        out.extend_from_slice(&a[i..]);
    }
    if j < b.len() {
        out.extend_from_slice(&b[j..]);
    }
    out
}

/// Reads one `\n`-terminated line from `reader` into `buf` with a hard `MAX_CHAOS_LINE_BYTES`
/// memory cap, draining any excess bytes of an oversized line safely and returning
/// `(bytes_consumed, truncated)`.
fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
) -> std::io::Result<(u64, bool)> {
    buf.clear();
    let mut total_bytes = 0_u64;
    let mut truncated = false;

    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            break;
        }
        let (consume_len, found_nl) = match available.iter().position(|&b| b == b'\n') {
            Some(nl) => (nl + 1, true),
            None => (available.len(), false),
        };
        if !truncated {
            let remaining_cap = MAX_CHAOS_LINE_BYTES.saturating_sub(buf.len());
            if consume_len <= remaining_cap {
                buf.extend_from_slice(&available[..consume_len]);
            } else {
                truncated = true;
                buf.clear();
            }
        }
        reader.consume(consume_len);
        total_bytes = total_bytes.saturating_add(consume_len as u64);
        if found_nl {
            break;
        }
    }

    Ok((total_bytes, truncated))
}

/// Streams, zip-bomb checks, sanitizes, scope-filters, and diffs a Chaos `.zip` archive
/// completely in memory (ZERO raw ZIP retained on disk, bounded line-by-line `BufReader`
/// streaming that drops non-UTF8 lines cleanly without 3x RAM expansion).
///
/// Enforces:
/// - `zip_bytes.len() <= limits.max_compressed_bytes`
/// - `archive.len() <= limits.max_entries` (`512`)
/// - Strict member name allowlist `^[A-Za-z0-9._-]+\.txt$` (blocks `..`, subdirs, symlinks)
/// - `Read::take()` enforcing `limits.max_entry_uncompressed_bytes` (`32 MiB`) and
///   `limits.max_total_uncompressed_bytes` (`64 MiB`)
/// - Compression ratio guard (`<= 100x`)
///
/// # Errors
/// Returns [`ChaosError::ArchiveTooLarge`], [`ChaosError::ZipBombRejected`],
/// [`ChaosError::UnsafeMemberName`], or [`ChaosError::ZipParse`].
pub fn extract_and_diff_chaos_zip(
    zip_bytes: &[u8],
    scope: &dyn ScopeEvaluator,
    prev_hashes_sorted: &[u64],
    limits: &ChaosZipLimits,
) -> Result<ChaosZipDiffOutput, ChaosError> {
    let (diff, _) =
        extract_and_diff_chaos_zip_with_cap(zip_bytes, scope, prev_hashes_sorted, limits, None)?;
    Ok(diff)
}

/// Memory-bounded streaming diff helper returning `(diff, overflow_subdomains_omitted)` when
/// `max_new_subdomains` caps the retained `new_subdomains` string list (while STILL updating
/// 100% of `updated_hashes` and dropping intermediate hash sets early to prevent small-pod OOM).
fn extract_and_diff_chaos_zip_with_cap(
    zip_bytes: &[u8],
    scope: &dyn ScopeEvaluator,
    prev_hashes_sorted: &[u64],
    limits: &ChaosZipLimits,
    max_new_subdomains: Option<usize>,
) -> Result<(ChaosZipDiffOutput, u64), ChaosError> {
    let compressed_len = zip_bytes.len() as u64;
    if compressed_len > limits.max_compressed_bytes {
        return Err(ChaosError::ArchiveTooLarge {
            actual: compressed_len,
            limit: limits.max_compressed_bytes,
        });
    }

    let mut archive =
        ZipArchive::new(Cursor::new(zip_bytes)).map_err(|e| ChaosError::ZipParse(e.to_string()))?;

    if archive.len() > limits.max_entries {
        return Err(ChaosError::ZipBombRejected {
            reason: format!(
                "archive entry count {} exceeds cap {}",
                archive.len(),
                limits.max_entries
            ),
        });
    }

    let archive_ratio_baseline = compressed_len.max(4096);
    let archive_ratio_cap = archive_ratio_baseline.saturating_mul(limits.max_compression_ratio);

    let mut total_uncompressed: u64 = 0;
    let mut new_subdomains: Vec<String> = Vec::new();
    let mut seen_new_hashes: HashSet<u64> = HashSet::new();
    let mut seen_this_zip: Vec<u64> = Vec::new();
    let mut dirty_lines_dropped: u64 = 0;
    let mut out_of_scope_dropped: u64 = 0;
    let mut total_valid_in_scope: u64 = 0;
    let mut line_buf: Vec<u8> = Vec::with_capacity(256);

    for idx in 0..archive.len() {
        let entry = archive
            .by_index(idx)
            .map_err(|e| ChaosError::ZipParse(e.to_string()))?;

        let name = entry.name().to_owned();
        if entry.is_dir() || entry.is_symlink() || !is_safe_chaos_member_name(&name) {
            return Err(ChaosError::UnsafeMemberName(name));
        }

        let declared_uncompressed = entry.size();
        let compressed_member = entry.compressed_size();
        if declared_uncompressed > limits.max_entry_uncompressed_bytes {
            return Err(ChaosError::ZipBombRejected {
                reason: format!(
                    "member `{name}` declared size {declared_uncompressed} > {}",
                    limits.max_entry_uncompressed_bytes
                ),
            });
        }
        let ratio_baseline = compressed_member.max(4096);
        let member_ratio_cap = ratio_baseline.saturating_mul(limits.max_compression_ratio);
        if declared_uncompressed > member_ratio_cap {
            return Err(ChaosError::ZipBombRejected {
                reason: format!(
                    "member `{name}` declared compression ratio exceeds {}x",
                    limits.max_compression_ratio
                ),
            });
        }
        if total_uncompressed.saturating_add(declared_uncompressed) > archive_ratio_cap {
            return Err(ChaosError::ZipBombRejected {
                reason: format!(
                    "archive-wide declared compression ratio exceeds {}x cap ({archive_ratio_cap} bytes)",
                    limits.max_compression_ratio
                ),
            });
        }

        let remaining_total = limits
            .max_total_uncompressed_bytes
            .min(archive_ratio_cap)
            .saturating_sub(total_uncompressed);
        let read_cap = limits
            .max_entry_uncompressed_bytes
            .min(remaining_total)
            .min(member_ratio_cap);

        let mut reader =
            BufReader::with_capacity(16 * 1024, entry.take(read_cap.saturating_add(1)));
        let mut actual_uncompressed: u64 = 0;

        loop {
            let (bytes_read, truncated) = read_bounded_line(&mut reader, &mut line_buf)?;
            if bytes_read == 0 {
                break;
            }
            actual_uncompressed = actual_uncompressed.saturating_add(bytes_read);
            if actual_uncompressed > read_cap {
                return Err(ChaosError::ZipBombRejected {
                    reason: format!(
                        "member `{name}` actual uncompressed stream exceeded cap ({read_cap} bytes)"
                    ),
                });
            }
            if truncated {
                dirty_lines_dropped += 1;
                continue;
            }
            // Drop invalid UTF-8 lines cleanly instead of allocating a 3x `from_utf8_lossy` copy.
            let Ok(raw_line) = std::str::from_utf8(&line_buf) else {
                dirty_lines_dropped += 1;
                continue;
            };
            if raw_line.trim().is_empty() {
                continue;
            }
            let Some(fqdn) = sanitize_chaos_line(raw_line) else {
                dirty_lines_dropped += 1;
                continue;
            };
            let candidate = ScopeCandidate::Host { host: fqdn };
            if !scope
                .evaluate(&candidate, ScopeAction::Passive)
                .is_allowed()
            {
                out_of_scope_dropped += 1;
                continue;
            }
            let ScopeCandidate::Host { host: fqdn } = candidate else {
                continue;
            };
            total_valid_in_scope += 1;
            let h = hash_fqdn_u64(&fqdn);
            seen_this_zip.push(h);
            let under_cap = max_new_subdomains.is_none_or(|cap| new_subdomains.len() < cap);
            if under_cap
                && prev_hashes_sorted.binary_search(&h).is_err()
                && seen_new_hashes.insert(h)
            {
                new_subdomains.push(fqdn);
            }
        }

        total_uncompressed = total_uncompressed.saturating_add(actual_uncompressed);
        if total_uncompressed > archive_ratio_cap {
            return Err(ChaosError::ZipBombRejected {
                reason: format!(
                    "archive-wide compression ratio ({total_uncompressed}/{archive_ratio_baseline}) exceeds {}x",
                    limits.max_compression_ratio
                ),
            });
        }
    }

    // Drop dedup hash set and archive handle BEFORE sorting/merging to minimize peak pod RAM.
    drop(seen_new_hashes);
    drop(line_buf);
    drop(archive);

    seen_this_zip.sort_unstable();
    seen_this_zip.dedup();
    let updated_hashes = merge_sorted_unique_u64(prev_hashes_sorted, &seen_this_zip);
    drop(seen_this_zip);

    let total_new_unique = updated_hashes
        .len()
        .saturating_sub(prev_hashes_sorted.len()) as u64;
    let overflow_count = total_new_unique.saturating_sub(new_subdomains.len() as u64);

    Ok((
        ChaosZipDiffOutput {
            new_subdomains,
            updated_hashes,
            dirty_lines_dropped,
            out_of_scope_dropped,
            total_valid_in_scope,
        },
        overflow_count,
    ))
}

/// Derives canonical LODESTONE `program_id` (`"{platform}:{slug}"`) from a [`ChaosIndexEntry`].
#[must_use]
pub fn canonical_chaos_program_id(entry: &ChaosIndexEntry) -> String {
    let platform = match entry.platform.trim().to_ascii_lowercase().as_str() {
        "hackerone" => Platform::HackerOne,
        "bugcrowd" => Platform::Bugcrowd,
        "intigriti" => Platform::Intigriti,
        "yeswehack" => Platform::YesWeHack,
        "federacy" => Platform::Federacy,
        "immunefi" => Platform::Immunefi,
        "hackenproof" => Platform::HackenProof,
        "bugbountych" => Platform::BugBountyCh,
        _ => Platform::Custom,
    };

    let slug = extract_slug_from_program_url(platform, &entry.program_url)
        .unwrap_or_else(|| slugify_chaos_component(&entry.name));
    format!("{}:{slug}", platform.slug())
}

fn slugify_chaos_component(raw: &str) -> String {
    let mut s = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            s.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !s.is_empty() {
            s.push('-');
            prev_dash = true;
        }
    }
    s.trim_end_matches('-').to_owned()
}

fn extract_slug_from_program_url(platform: Platform, program_url: &str) -> Option<String> {
    let parsed = Url::parse(program_url.trim()).ok()?;
    let segs: Vec<&str> = parsed.path_segments()?.filter(|s| !s.is_empty()).collect();
    if platform == Platform::Intigriti {
        if let ["programs", company, handle, ..] = segs.as_slice() {
            if !handle.eq_ignore_ascii_case("detail") {
                let c = slugify_chaos_component(company);
                let h = slugify_chaos_component(handle);
                if !c.is_empty() && !h.is_empty() {
                    return Some(if c == h { h } else { format!("{c}-{h}") });
                }
            }
        }
    }
    let last = match segs.as_slice() {
        ["programs", slug, ..] | ["engagements", slug, ..] | ["bug-bounty", slug, ..] => *slug,
        [first] => *first,
        [_, second, ..] => *second,
        [] => return None,
    };
    let clean = last.trim().to_ascii_lowercase();
    if clean.is_empty() {
        None
    } else {
        Some(clean)
    }
}

/// Compares two Chaos `last_updated` timestamp strings (RFC 3339 nanos or `YYYY-MM-DD` date prefix
/// from Boresight seeds). Returns `true` if `candidate` is strictly newer than `stored`.
///
/// Date-only `YYYY-MM-DD` stored seeds map to `T00:00:00Z` so same-day Chaos updates after
/// midnight are never silently skipped while exact `YYYY-MM-DDT00:00:00Z` matches stay unchanged.
#[must_use]
pub fn is_chaos_timestamp_newer(candidate: &str, stored: &str) -> bool {
    let stored = stored.trim();
    let candidate = candidate.trim();
    if stored.is_empty() {
        return !candidate.is_empty();
    }
    if candidate.is_empty() {
        return false;
    }
    let cand_ns = parse_rfc3339_to_unix_nanos(candidate).ok().or_else(|| {
        if candidate.len() == 10 {
            parse_rfc3339_to_unix_nanos(&format!("{candidate}T00:00:00Z")).ok()
        } else {
            None
        }
    });
    let stored_ns = parse_rfc3339_to_unix_nanos(stored).ok().or_else(|| {
        if stored.len() == 10 {
            parse_rfc3339_to_unix_nanos(&format!("{stored}T00:00:00Z")).ok()
        } else {
            None
        }
    });
    match (cand_ns, stored_ns) {
        (Some(c), Some(s)) => c > s,
        _ => candidate > stored,
    }
}

/// First-class zero-key connector for `https://chaos-data.projectdiscovery.io/`.
#[derive(Debug, Clone)]
pub struct ChaosPublicDatasetConnector {
    client: FeedHttpClient,
    index_url: String,
    test_zip_prefix: Option<String>,
}

impl ChaosPublicDatasetConnector {
    /// Creates a production connector pinned strictly to `chaos-data.projectdiscovery.io`.
    ///
    /// # Errors
    /// Returns [`ChaosError::Core`] if [`FeedHttpClient`] creation fails.
    pub fn new(timeout: Duration) -> Result<Self, ChaosError> {
        let client = build_feed_http_client(
            [CHAOS_ALLOWED_HOST],
            timeout,
            DEFAULT_FEED_USER_AGENT,
            false,
        )?;
        Ok(Self {
            client,
            index_url: CHAOS_INDEX_URL.to_owned(),
            test_zip_prefix: None,
        })
    }

    /// Creates a connector pointing at a local mock server for deterministic offline tests
    /// (`allow_loopback_sim` must be explicitly `true`).
    ///
    /// # Errors
    /// Returns [`ChaosError::InvalidArchiveUrl`] or [`ChaosError::Core`].
    pub fn with_loopback_test_base(base_url: &str, timeout: Duration) -> Result<Self, ChaosError> {
        let parsed =
            Url::parse(base_url).map_err(|_| ChaosError::InvalidArchiveUrl(base_url.to_owned()))?;
        let host = parsed
            .host_str()
            .ok_or_else(|| ChaosError::InvalidArchiveUrl(base_url.to_owned()))?
            .to_owned();
        let client = build_feed_http_client([host], timeout, DEFAULT_FEED_USER_AGENT, true)?;
        let clean_base = base_url.trim_end_matches('/').to_owned();
        Ok(Self {
            client,
            index_url: format!("{clean_base}/index.json"),
            test_zip_prefix: Some(format!("{clean_base}/")),
        })
    }

    fn validate_archive_url(&self, url: &str) -> Result<(), ChaosError> {
        if let Some(prefix) = &self.test_zip_prefix {
            let Some(file) = url.strip_prefix(prefix.as_str()) else {
                return Err(ChaosError::InvalidArchiveUrl(url.to_owned()));
            };
            if !is_valid_chaos_zip_filename(file) {
                return Err(ChaosError::InvalidArchiveUrl(url.to_owned()));
            }
            return Ok(());
        }
        validate_chaos_zip_url(url)
    }

    /// Fetches `index.json` using sanitized conditional `If-None-Match` (`ETag`) /
    /// `If-Modified-Since` (`Last-Modified`) headers.
    ///
    /// # Errors
    /// Returns [`ChaosError::Http`], [`ChaosError::Core`], or [`ChaosError::ZipParse`].
    pub async fn fetch_index(
        &self,
        etag: Option<&str>,
        last_modified: Option<&str>,
    ) -> Result<ChaosIndexFetch, ChaosError> {
        let mut req = self.client.get(&self.index_url)?;
        if let Some(e) = etag.and_then(sanitize_conditional_header) {
            req = req.header(IF_NONE_MATCH, e);
        }
        if let Some(lm) = last_modified.and_then(sanitize_conditional_header) {
            req = req.header(IF_MODIFIED_SINCE, lm);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| ChaosError::Http(format!("Chaos index GET failed: {e}")))?;

        if resp.status() == StatusCode::NOT_MODIFIED {
            return Ok(ChaosIndexFetch::NotModified);
        }
        if !resp.status().is_success() {
            return Err(ChaosError::Http(format!(
                "Chaos index GET returned HTTP {}",
                resp.status().as_u16()
            )));
        }

        let new_etag = resp
            .headers()
            .get(ETAG)
            .and_then(|v| v.to_str().ok())
            .and_then(sanitize_conditional_header);
        let new_lm = resp
            .headers()
            .get(LAST_MODIFIED)
            .and_then(|v| v.to_str().ok())
            .and_then(sanitize_conditional_header);

        let bytes = read_response_bounded(resp, MAX_CHAOS_INDEX_BYTES)
            .await
            .map_err(map_size_err_to_chaos)?;
        let entries: Vec<ChaosIndexEntry> = serde_json::from_slice(&bytes)
            .map_err(|e| ChaosError::ZipParse(format!("invalid Chaos index.json: {e}")))?;

        Ok(ChaosIndexFetch::Updated {
            entries,
            etag: new_etag,
            last_modified: new_lm,
        })
    }

    /// Synchronizes all tracked authorized programs against `entries`, streaming ONLY changed
    /// `.zip` archives in memory (ZERO raw ZIP retained on disk) and emitting priority
    /// [`DeltaEvent`]s (`ProgramLaunched`, `ChaosSubdomainsChanged`, `SubdomainNewlyResolved`).
    ///
    /// Uses default [`ChaosSyncConfig`] (`max_archives = None`, `program_filter = None`,
    /// bounded concurrency = `4`).
    ///
    /// # Errors
    /// Returns [`ChaosError`] only on unrecoverable local encoding failures.
    pub async fn sync_tracked_programs(
        &self,
        entries: &[ChaosIndexEntry],
        tracked: &BTreeMap<String, (&ProgramRecord, &CompiledScopeAst)>,
        watermarks: &mut BTreeMap<String, ChaosProgramWatermark>,
        pod_budget: PodBudget,
        now_unix: i64,
    ) -> Result<(Vec<DeltaEvent>, ChaosSyncStats), ChaosError> {
        self.sync_tracked_programs_with_config(
            entries,
            tracked,
            watermarks,
            pod_budget,
            now_unix,
            &ChaosSyncConfig::default(),
        )
        .await
    }

    /// Synchronizes tracked authorized programs against `entries` honoring optional
    /// [`ChaosSyncConfig`] bounds (`max_archives`, `program_filter`, and bounded concurrent
    /// archive streaming via `buffer_unordered`, `#383 #7`).
    ///
    /// Per-program HTTP, ZIP-parse, I/O, corrupt-watermark, and zip-bomb errors are strictly
    /// isolated (incrementing `ChaosSyncStats::archives_rejected_safety`) so one corrupt or
    /// unreachable archive never aborts synchronization for remaining programs.
    ///
    /// Persists the actual retained scoped hash count (`diff.updated_hashes.len() as u64`) in
    /// `ChaosProgramWatermark::last_count` (`#383 #10`).
    ///
    /// # Errors
    /// Returns [`ChaosError`] only on unrecoverable local encoding failures.
    pub async fn sync_tracked_programs_with_config(
        &self,
        entries: &[ChaosIndexEntry],
        tracked: &BTreeMap<String, (&ProgramRecord, &CompiledScopeAst)>,
        watermarks: &mut BTreeMap<String, ChaosProgramWatermark>,
        pod_budget: PodBudget,
        now_unix: i64,
        config: &ChaosSyncConfig,
    ) -> Result<(Vec<DeltaEvent>, ChaosSyncStats), ChaosError> {
        struct PendingArchiveTask<'a> {
            order_idx: usize,
            program_id: String,
            entry: &'a ChaosIndexEntry,
            snap_tag: String,
            scope_ast: &'a CompiledScopeAst,
            existing_etag: Option<String>,
            existing_lm: Option<String>,
            existing_zblob: Option<Vec<u8>>,
        }

        struct StreamedArchiveOutcome {
            order_idx: usize,
            program_id: String,
            chaos_name: String,
            chaos_url: String,
            last_updated: String,
            entry_change: i64,
            entry_count: u64,
            snap_tag: String,
            new_etag: Option<String>,
            new_lm: Option<String>,
            new_zblob: Vec<u8>,
            retained_hash_count: u64,
            new_subdomains: Vec<String>,
            dirty_lines_dropped: u64,
            out_of_scope_dropped: u64,
            overflow_count: u64,
        }

        enum ArchiveTaskOutcome {
            NotModified,
            RejectedSafety,
            Streamed(Box<StreamedArchiveOutcome>),
        }

        let limits = ChaosZipLimits::for_pod(pod_budget);
        let mut stats = ChaosSyncStats::default();
        let mut events: Vec<DeltaEvent> = Vec::new();
        let filter_norm = config
            .program_filter
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);

        let mut pending: Vec<PendingArchiveTask<'_>> = Vec::new();
        let mut queued_programs: HashSet<String> = HashSet::new();

        for (order_idx, entry) in entries.iter().enumerate() {
            stats.index_entries_seen += 1;
            let program_id = canonical_chaos_program_id(entry);
            if let Some(ref f) = filter_norm {
                let matches_id = program_id.eq_ignore_ascii_case(f);
                let matches_slug = program_id
                    .split_once(':')
                    .is_some_and(|(_, slug)| slug.eq_ignore_ascii_case(f));
                if !matches_id && !matches_slug {
                    continue;
                }
            }
            let Some((program, scope_ast)) = tracked.get(&program_id) else {
                continue;
            };
            if !program.active {
                continue;
            }

            let existing_wm = watermarks.get(&program_id);
            let already_current = existing_wm.is_some_and(|wm| {
                !is_chaos_timestamp_newer(&entry.last_updated, &wm.last_updated)
                    && entry.change == 0
                    && !entry.is_new
            });
            if already_current {
                stats.programs_skipped_unchanged += 1;
                continue;
            }

            let snap_tag = format!("chaos:{}:{}", entry.last_updated, entry.count);
            if entry.is_new && entry.bounty {
                events.push(DeltaEvent {
                    event_id: deterministic_event_id(
                        &program_id,
                        DeltaEventKind::ProgramLaunched,
                        &program_id,
                        &snap_tag,
                    ),
                    program_id: program_id.clone(),
                    kind: DeltaEventKind::ProgramLaunched,
                    canonical_key: program_id.clone(),
                    detail_json: serde_json::json!({
                        "source": "chaos_public_index",
                        "chaos_name": entry.name,
                        "count": entry.count,
                        "bounty": entry.bounty,
                    })
                    .to_string(),
                    detected_at_unix: now_unix,
                });
            }

            if entry.count == 0 {
                stats.programs_skipped_unchanged += 1;
                continue;
            }

            if self.validate_archive_url(&entry.url).is_err() {
                stats.archives_rejected_safety += 1;
                continue;
            }

            if let Some(cap) = config.max_archives {
                if pending.len() >= cap {
                    continue;
                }
            }
            if !queued_programs.insert(program_id.clone()) {
                continue;
            }

            pending.push(PendingArchiveTask {
                order_idx,
                program_id,
                entry,
                snap_tag,
                scope_ast,
                existing_etag: existing_wm.and_then(|wm| wm.etag.clone()),
                existing_lm: existing_wm.and_then(|wm| wm.last_modified.clone()),
                existing_zblob: existing_wm.map(|wm| wm.seen_hashes_zblob.clone()),
            });
        }

        let concurrency = config.max_concurrency.clamp(1, MAX_CHAOS_SYNC_CONCURRENCY);

        let outcomes: Vec<Result<ArchiveTaskOutcome, ChaosError>> = stream::iter(pending)
            .map(|task| async move {
                let mut req = match self.client.get(&task.entry.url) {
                    Ok(r) => r,
                    Err(err) => {
                        warn!(program_id = %task.program_id, error = %err, "Chaos ZIP request denied pre-flight; isolating program");
                        return Ok(ArchiveTaskOutcome::RejectedSafety);
                    }
                };
                if let Some(e) = task
                    .existing_etag
                    .as_deref()
                    .and_then(sanitize_conditional_header)
                {
                    req = req.header(IF_NONE_MATCH, e);
                }
                if let Some(lm) = task
                    .existing_lm
                    .as_deref()
                    .and_then(sanitize_conditional_header)
                {
                    req = req.header(IF_MODIFIED_SINCE, lm);
                }

                let resp = match req.send().await {
                    Ok(r) => r,
                    Err(err) => {
                        warn!(program_id = %task.program_id, url = %task.entry.url, error = %err, "Chaos ZIP HTTP send failed; isolating program");
                        return Ok(ArchiveTaskOutcome::RejectedSafety);
                    }
                };
                if resp.status() == StatusCode::NOT_MODIFIED {
                    return Ok(ArchiveTaskOutcome::NotModified);
                }
                if !resp.status().is_success() {
                    warn!(
                        program_id = %task.program_id,
                        status = resp.status().as_u16(),
                        "Chaos ZIP HTTP non-success status; isolating program"
                    );
                    return Ok(ArchiveTaskOutcome::RejectedSafety);
                }

                // Capture response cache headers locally; ONLY commit into `watermarks` after
                // bounded read AND archive parse/diff succeed cleanly!
                let new_etag = resp
                    .headers()
                    .get(ETAG)
                    .and_then(|v| v.to_str().ok())
                    .and_then(sanitize_conditional_header);
                let new_lm = resp
                    .headers()
                    .get(LAST_MODIFIED)
                    .and_then(|v| v.to_str().ok())
                    .and_then(sanitize_conditional_header);

                let zip_bytes = match read_response_bounded(resp, limits.max_compressed_bytes).await
                {
                    Ok(b) => b,
                    Err(err) => {
                        warn!(program_id = %task.program_id, error = %err, "Chaos ZIP body read failed/oversized; isolating program without committing ETag");
                        return Ok(ArchiveTaskOutcome::RejectedSafety);
                    }
                };

                let prev_hashes = match task.existing_zblob.as_deref() {
                    Some(zblob) => match decode_seen_hashes_zblob(zblob) {
                        Ok(h) => h,
                        Err(err) => {
                            warn!(program_id = %task.program_id, error = %err, "corrupt stored seen_hashes_zblob; isolating program");
                            return Ok(ArchiveTaskOutcome::RejectedSafety);
                        }
                    },
                    None => Vec::new(),
                };

                let (diff, overflow_count) = match extract_and_diff_chaos_zip_with_cap(
                    &zip_bytes,
                    task.scope_ast,
                    &prev_hashes,
                    &limits,
                    Some(MAX_CHAOS_SUBDOMAIN_EVENTS_PER_PROGRAM),
                ) {
                    Ok(d) => d,
                    Err(err) => {
                        warn!(program_id = %task.program_id, error = %err, "Chaos ZIP parse/safety guard rejected archive; isolating program");
                        return Ok(ArchiveTaskOutcome::RejectedSafety);
                    }
                };
                // Explicitly drop compressed archive & prior hash buffers immediately (zero disk retention).
                drop(zip_bytes);
                drop(prev_hashes);

                // Compress and drop `updated_hashes` BEFORE building DeltaEvents so hash arrays and
                // event payloads never overlap at peak pod RAM.
                let retained_hash_count = diff.updated_hashes.len() as u64;
                let new_zblob = encode_seen_hashes_zblob(&diff.updated_hashes)?;
                let ChaosZipDiffOutput {
                    new_subdomains,
                    updated_hashes,
                    dirty_lines_dropped,
                    out_of_scope_dropped,
                    total_valid_in_scope: _,
                } = diff;
                drop(updated_hashes);

                Ok(ArchiveTaskOutcome::Streamed(Box::new(
                    StreamedArchiveOutcome {
                        order_idx: task.order_idx,
                        program_id: task.program_id,
                        chaos_name: task.entry.name.clone(),
                        chaos_url: task.entry.url.clone(),
                        last_updated: task.entry.last_updated.clone(),
                        entry_change: task.entry.change,
                        entry_count: task.entry.count,
                        snap_tag: task.snap_tag,
                        new_etag,
                        new_lm,
                        new_zblob,
                        retained_hash_count,
                        new_subdomains,
                        dirty_lines_dropped,
                        out_of_scope_dropped,
                        overflow_count,
                    },
                )))
            })
            .buffer_unordered(concurrency)
            .collect()
            .await;

        let mut streamed_results: Vec<Box<StreamedArchiveOutcome>> = Vec::new();
        for res in outcomes {
            match res? {
                ArchiveTaskOutcome::NotModified => {
                    stats.programs_skipped_unchanged += 1;
                }
                ArchiveTaskOutcome::RejectedSafety => {
                    stats.archives_rejected_safety += 1;
                }
                ArchiveTaskOutcome::Streamed(item) => {
                    streamed_results.push(item);
                }
            }
        }
        streamed_results.sort_by_key(|r| r.order_idx);

        for item in streamed_results {
            let StreamedArchiveOutcome {
                order_idx: _,
                program_id,
                chaos_name,
                chaos_url,
                last_updated,
                entry_change,
                entry_count,
                snap_tag,
                new_etag,
                new_lm,
                new_zblob,
                retained_hash_count,
                new_subdomains,
                dirty_lines_dropped,
                out_of_scope_dropped,
                overflow_count,
            } = *item;
            let emitted_count = new_subdomains.len();
            stats.archives_streamed += 1;
            stats.dirty_lines_dropped += dirty_lines_dropped;
            stats.out_of_scope_dropped += out_of_scope_dropped;
            stats.new_subdomains_emitted += emitted_count as u64;

            if entry_change > 0 {
                events.push(DeltaEvent {
                    event_id: deterministic_event_id(
                        &program_id,
                        DeltaEventKind::ChaosSubdomainsChanged,
                        &program_id,
                        &snap_tag,
                    ),
                    program_id: program_id.clone(),
                    kind: DeltaEventKind::ChaosSubdomainsChanged,
                    canonical_key: program_id.clone(),
                    detail_json: serde_json::json!({
                        "delta_count": entry_change,
                        "total_count": entry_count,
                        "last_updated": last_updated,
                    })
                    .to_string(),
                    detected_at_unix: now_unix,
                });
            }

            let subdomain_detail = serde_json::json!({
                "source": "chaos_public_dataset",
                "chaos_name": chaos_name,
            })
            .to_string();
            for fqdn in new_subdomains {
                events.push(DeltaEvent {
                    event_id: deterministic_event_id(
                        &program_id,
                        DeltaEventKind::SubdomainNewlyResolved,
                        &fqdn,
                        &snap_tag,
                    ),
                    program_id: program_id.clone(),
                    kind: DeltaEventKind::SubdomainNewlyResolved,
                    canonical_key: fqdn,
                    detail_json: subdomain_detail.clone(),
                    detected_at_unix: now_unix,
                });
            }

            if overflow_count > 0 {
                let overflow_key = format!("{program_id}:overflow");
                events.push(DeltaEvent {
                    event_id: deterministic_event_id(
                        &program_id,
                        DeltaEventKind::ChaosSubdomainsChanged,
                        &overflow_key,
                        &snap_tag,
                    ),
                    program_id: program_id.clone(),
                    kind: DeltaEventKind::ChaosSubdomainsChanged,
                    canonical_key: overflow_key,
                    detail_json: serde_json::json!({
                        "source": "chaos_public_dataset",
                        "chaos_name": chaos_name,
                        "overflow": true,
                        "emitted_subdomains": emitted_count,
                        "omitted_subdomains": overflow_count,
                        "total_new_subdomains": (emitted_count as u64).saturating_add(overflow_count),
                        "cap": MAX_CHAOS_SUBDOMAIN_EVENTS_PER_PROGRAM,
                    })
                    .to_string(),
                    detected_at_unix: now_unix,
                });
            }

            watermarks.insert(
                program_id.clone(),
                ChaosProgramWatermark {
                    program_id,
                    chaos_name,
                    chaos_url,
                    etag: new_etag,
                    last_modified: new_lm,
                    last_updated,
                    last_count: retained_hash_count,
                    seen_hashes_zblob: new_zblob,
                },
            );
        }

        Ok((events, stats))
    }
}

fn map_size_err_to_chaos(err: ScopeGovError) -> ChaosError {
    match err {
        ScopeGovError::ResponseTooLarge { actual, limit } => {
            ChaosError::ArchiveTooLarge { actual, limit }
        }
        ScopeGovError::Http(s) => ChaosError::Http(s),
        ScopeGovError::Core(c) => ChaosError::Core(c),
        ScopeGovError::Io(io) => ChaosError::Io(io),
        other => ChaosError::Http(other.to_string()),
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use lodestone_core::{CoreError, ScopeDenyReason};

    #[test]
    fn canonical_chaos_program_id_covers_all_platforms_and_url_less_slug_fallback() {
        let cases = [
            ("hackerone", "https://hackerone.com/acme", "hackerone:acme"),
            (
                "bugcrowd",
                "https://bugcrowd.com/engagements/bc-prog",
                "bugcrowd:bc-prog",
            ),
            (
                "intigriti",
                "https://app.intigriti.com/programs/inti-one/detail",
                "intigriti:inti-one",
            ),
            (
                "yeswehack",
                "https://yeswehack.com/programs/ywh-two",
                "yeswehack:ywh-two",
            ),
            (
                "federacy",
                "https://www.federacy.com/fed-three",
                "federacy:fed-three",
            ),
            (
                "immunefi",
                "https://immunefi.com/bug-bounty/imm-four/",
                "immunefi:imm-four",
            ),
            (
                "hackenproof",
                "https://hackenproof.com/org/hp-five",
                "hackenproof:hp-five",
            ),
            (
                "bugbountych",
                "https://bugbounty.ch/programs/ch-six",
                "bugbountych:ch-six",
            ),
            ("other_platform", "", "custom:my-cool-program_1"),
        ];
        for (plat, url, expected) in cases {
            let entry = ChaosIndexEntry {
                name: "  My Cool!! Program_1-- ".into(),
                program_url: url.into(),
                url: "https://chaos-data.projectdiscovery.io/test.zip".into(),
                count: 10,
                change: 0,
                is_new: false,
                platform: plat.into(),
                bounty: true,
                swag: false,
                last_updated: "2026-01-01T00:00:00Z".into(),
            };
            assert_eq!(canonical_chaos_program_id(&entry), expected);
        }

        // Empty path URL falls back to slugified name.
        let root_url_entry = ChaosIndexEntry {
            name: "Fallback Slug".into(),
            program_url: "https://example.com/".into(),
            url: "https://chaos-data.projectdiscovery.io/test.zip".into(),
            count: 1,
            change: 0,
            is_new: false,
            platform: "hackerone".into(),
            bounty: false,
            swag: false,
            last_updated: String::new(),
        };
        assert_eq!(
            canonical_chaos_program_id(&root_url_entry),
            "hackerone:fallback-slug"
        );
    }

    #[test]
    fn map_size_err_and_connector_new_and_limits_default_and_errors() {
        assert!(matches!(
            map_size_err_to_chaos(ScopeGovError::ResponseTooLarge {
                actual: 10,
                limit: 5
            }),
            ChaosError::ArchiveTooLarge {
                actual: 10,
                limit: 5
            }
        ));
        assert!(matches!(
            map_size_err_to_chaos(ScopeGovError::Http("err".into())),
            ChaosError::Http(_)
        ));
        assert!(matches!(
            map_size_err_to_chaos(ScopeGovError::Core(CoreError::ScopeDenied(
                ScopeDenyReason::NotInScope
            ))),
            ChaosError::Core(_)
        ));
        assert!(matches!(
            map_size_err_to_chaos(ScopeGovError::Io(std::io::Error::other("io"))),
            ChaosError::Io(_)
        ));
        assert!(matches!(
            map_size_err_to_chaos(ScopeGovError::Parse("parse".into())),
            ChaosError::Http(_)
        ));

        let prod = ChaosPublicDatasetConnector::new(Duration::from_secs(5)).expect("new");
        assert!(prod
            .validate_archive_url("https://chaos-data.projectdiscovery.io/acme.zip")
            .is_ok());
        assert!(prod
            .validate_archive_url("https://evil.example/acme.zip")
            .is_err());

        let def_limits = ChaosZipLimits::default();
        assert_eq!(
            def_limits.max_compressed_bytes,
            MAX_ZIP_COMPRESSED_BYTES_4GB
        );
        assert!(is_chaos_timestamp_newer("2026-01-02", ""));
        assert!(!is_chaos_timestamp_newer("", "2026-01-02"));
        assert!(is_chaos_timestamp_newer("non-rfc-b", "non-rfc-a"));

        // Error Display coverage for Core and Io variants.
        let c_err = ChaosError::Core(CoreError::Http("x".into()));
        assert!(c_err.to_string().contains("Chaos core error"));
        let io_err = ChaosError::Io(std::io::Error::other("disk"));
        assert!(io_err.to_string().contains("Chaos I/O error"));
    }

    #[test]
    fn decode_seen_hashes_zblob_rejects_64mib_bomb_and_handles_empty_and_unsorted() {
        assert!(encode_seen_hashes_zblob(&[]).expect("empty").is_empty());
        assert!(decode_seen_hashes_zblob(&[]).expect("empty").is_empty());

        // Unsorted + duplicate input sorted and deduplicated on encode.
        let enc = encode_seen_hashes_zblob(&[30, 10, 20, 10]).expect("enc");
        assert_eq!(
            decode_seen_hashes_zblob(&enc).expect("dec"),
            vec![10, 20, 30]
        );

        // Unsorted raw little-endian payload decoded and sorted.
        let mut raw_unsorted = GzEncoder::new(Vec::new(), Compression::fast());
        raw_unsorted.write_all(&50_u64.to_le_bytes()).expect("w");
        raw_unsorted.write_all(&10_u64.to_le_bytes()).expect("w");
        raw_unsorted.write_all(&10_u64.to_le_bytes()).expect("w");
        let z_unsorted = raw_unsorted.finish().expect("fin");
        assert_eq!(
            decode_seen_hashes_zblob(&z_unsorted).expect("dec"),
            vec![10, 50]
        );

        // >64 MiB gzip bomb (all zeros compresses to ~65 KiB, streams fast).
        let mut bomb_enc = GzEncoder::new(Vec::new(), Compression::fast());
        let chunk = vec![0_u8; 1024 * 1024];
        for _ in 0..65 {
            bomb_enc.write_all(&chunk).expect("write bomb");
        }
        let bomb = bomb_enc.finish().expect("finish bomb");
        assert!(matches!(
            decode_seen_hashes_zblob(&bomb),
            Err(ChaosError::ZipBombRejected { .. })
        ));
    }
}
