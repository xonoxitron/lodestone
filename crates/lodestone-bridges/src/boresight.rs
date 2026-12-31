//! `boresight` (`v0.7.0`) offline CTI bridge & zero-bloat 2M Chaos seeder.
//!
//! Verified contracts (`#14 §4`, `#25 §3`, `#26 §3`, `#27` Guardrail #4):
//! - Always sets **BOTH** `BORESIGHT_DATA_DIR` and `BORESIGHT_DB` (plus `BORESIGHT_OFFLINE=1`
//!   and `PYTHONPATH=<root>/boresight/backend`) using pinned `/usr/bin/python3` (3.12).
//! - Opens `BORESIGHT_DB` strictly with `SQLITE_OPEN_READ_ONLY` for `program_assets` queries.
//! - Streams `<BORESIGHT_DATA_DIR>/subdomains/<handle>.txt.gz` directly through pure-Rust
//!   `flate2::read::MultiGzDecoder` (`rust_backend` = `miniz_oxide`) with:
//!   1. Strict handle regex validation `^[A-Za-z0-9._-]+$` (rejecting `..`, `/`, NUL).
//!   2. Canonical directory containment check preventing symlink escape outside `subdomains/`.
//!   3. `Read::take(MAX_ENTRY_UNCOMPRESSED_BYTES + 1)` decompression bomb cap (32 MiB) and
//!      bounded per-line buffering (`MAX_SUBDOMAIN_LINE_BYTES` = 8 KiB).
//!   4. Zero raw `.txt.gz` copies on disk; outputs compact gzipped sorted little-endian `u64`
//!      BLAKE3 hash blobs matching `lodestone-scope` and `lodestone-store`.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use lodestone_core::{
    blake3_prefix_u64, AdapterStatus, BridgeError, EcosystemBridge, ScopeAction, ScopeCandidate,
    ScopeEvaluator,
};
use regex::Regex;
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};

use crate::runner::{
    parse_json_stdout, pinned_python3_path, validate_cli_arg, validate_cli_arg_allow_empty,
    validate_cli_path, BridgeCommandRunner, BridgeInvocation, TokioBridgeRunner,
};

/// Hard cap on uncompressed bytes read from a single `boresight` `.txt.gz` subdomain archive
/// (32 MiB per `#26 §3` and `#27` Guardrail #4).
pub const MAX_ENTRY_UNCOMPRESSED_BYTES: u64 = 32 * 1024 * 1024;

/// Hard cap on uncompressed bytes when decoding a persisted `seen_hashes_zblob` (64 MiB).
pub const MAX_ZBLOB_UNCOMPRESSED_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum length of a single subdomain line read from a `.txt.gz` archive (8 KiB).
const MAX_SUBDOMAIN_LINE_BYTES: usize = 8 * 1024;

/// Maximum number of sample hostnames retained in [`BoresightChaosSeedResult::sample_hosts`].
const MAX_SAMPLE_HOSTS: usize = 32;

fn handle_regex() -> Result<&'static Regex, BridgeError> {
    static RE: OnceLock<Result<Regex, String>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9._-]+$").map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| BridgeError::InvalidInput(format!("handle regex init failed: {e}")))
}

/// Validates a `boresight` / Chaos program handle strictly against `^[A-Za-z0-9._-]+$`
/// while rejecting `"."`, `".."`, any `".."` path-traversal segment, and overlong handles
/// (`#27` Guardrail #4).
///
/// # Errors
/// Returns [`BridgeError::InvalidInput`] if the handle fails validation.
pub fn validate_chaos_handle(handle: &str) -> Result<(), BridgeError> {
    if handle.is_empty() || handle.len() > 128 {
        return Err(BridgeError::InvalidInput(format!(
            "chaos handle length must be 1..=128 bytes (got {})",
            handle.len()
        )));
    }
    if handle == "." || handle == ".." || handle.contains("..") {
        return Err(BridgeError::InvalidInput(format!(
            "chaos handle `{handle}` contains forbidden path traversal token"
        )));
    }
    if !handle_regex()?.is_match(handle) {
        return Err(BridgeError::InvalidInput(format!(
            "chaos handle `{handle}` failed strict regex ^[A-Za-z0-9._-]+$"
        )));
    }
    Ok(())
}

/// Sanitizes a single raw line from a Chaos / Boresight subdomain list into a canonical
/// lowercase ASCII FQDN, rejecting dirty CT/HTML artifacts (e.g. `u003ewww.coinspot.com.au`),
/// wildcards (`*.example.com`), control bytes, and invalid RFC 1035 labels.
#[must_use]
pub fn sanitize_chaos_host_line(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('.');
    if trimmed.is_empty() || trimmed.len() > 253 {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with('#')
        || lower.contains("u003e")
        || lower.contains("u003c")
        || lower.contains('*')
        || lower.contains('/')
        || lower.contains(':')
        || lower.contains('@')
        || lower.contains(' ')
        || lower.contains('\t')
        || lower.contains('\\')
        || !lower.is_ascii()
    {
        return None;
    }
    if !lower.contains('.') {
        return None;
    }
    for label in lower.split('.') {
        if label.is_empty() || label.len() > 63 {
            return None;
        }
        let bytes = label.as_bytes();
        if bytes.first() == Some(&b'-') || bytes.last() == Some(&b'-') {
            return None;
        }
        if !bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-' || *b == b'_')
        {
            return None;
        }
    }
    Some(lower)
}

/// Compresses a set of `u64` BLAKE3 host prefix hashes into a deterministic, sorted,
/// deduplicated gzipped `seen_hashes_zblob` (8-byte little-endian per entry, matching
/// `lodestone-scope` and `lodestone-store`).
///
/// # Errors
/// Returns [`BridgeError::Io`] if gzip compression fails.
pub fn encode_seen_hashes_zblob(hashes: &[u64]) -> Result<Vec<u8>, BridgeError> {
    let mut sorted = hashes.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
    for h in sorted {
        encoder.write_all(&h.to_le_bytes())?;
    }
    encoder.finish().map_err(BridgeError::Io)
}

/// Decompresses a `seen_hashes_zblob` back into sorted little-endian `u64` BLAKE3 host prefix
/// hashes with a strict [`MAX_ZBLOB_UNCOMPRESSED_BYTES`] (`64 MiB`) anti-bomb ceiling.
///
/// # Errors
/// Returns [`BridgeError::CapExceeded`] if the decompressed payload exceeds 64 MiB,
/// [`BridgeError::InvalidInput`] if byte length is not a multiple of 8, or
/// [`BridgeError::Io`] on corrupt gzip streams.
pub fn decode_seen_hashes_zblob(zblob: &[u8]) -> Result<Vec<u64>, BridgeError> {
    if zblob.is_empty() {
        return Ok(Vec::new());
    }
    let decoder = MultiGzDecoder::new(zblob);
    let mut limited = decoder.take(MAX_ZBLOB_UNCOMPRESSED_BYTES.saturating_add(1));
    let mut raw = Vec::new();
    limited.read_to_end(&mut raw)?;
    if (raw.len() as u64) > MAX_ZBLOB_UNCOMPRESSED_BYTES {
        return Err(BridgeError::CapExceeded(format!(
            "seen_hashes_zblob exceeded {MAX_ZBLOB_UNCOMPRESSED_BYTES} byte uncompressed cap"
        )));
    }
    if raw.len() % 8 != 0 {
        return Err(BridgeError::InvalidInput(format!(
            "corrupt seen_hashes_zblob length {} (not divisible by 8)",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(raw.len() / 8);
    for chunk in raw.chunks_exact(8) {
        out.push(u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]));
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Resolves `(data_dir, db_path)` for `boresight`, honoring explicit non-blank environment
/// overrides first, then `<suite_root>/boresight/data`, and falling back to the populated sibling
/// `<suite_root>/../boresight/data` when the in-repo `data/` directory is empty (`#7`, `#14 §4`).
#[must_use]
pub fn resolve_boresight_data_paths(suite_root: &Path) -> (PathBuf, PathBuf) {
    resolve_boresight_data_paths_with(
        suite_root,
        std::env::var_os("BORESIGHT_DATA_DIR"),
        std::env::var_os("BORESIGHT_DB"),
    )
}

fn resolve_sibling_boresight_data_dir(suite_root: &Path) -> PathBuf {
    suite_root
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join("boresight").join("data"))
        .unwrap_or_else(|| suite_root.join("..").join("boresight").join("data"))
}

fn resolve_boresight_data_paths_with(
    suite_root: &Path,
    raw_env_data: Option<std::ffi::OsString>,
    raw_env_db: Option<std::ffi::OsString>,
) -> (PathBuf, PathBuf) {
    let env_data = raw_env_data
        .filter(|v| !v.to_string_lossy().trim().is_empty())
        .map(PathBuf::from);
    let env_db = raw_env_db
        .filter(|v| !v.to_string_lossy().trim().is_empty())
        .map(PathBuf::from);

    if let (Some(d), Some(db)) = (&env_data, &env_db) {
        return (d.clone(), db.clone());
    }

    let local_data = suite_root.join("boresight").join("data");
    let local_db = local_data.join("boresight.db");

    let sibling_data = resolve_sibling_boresight_data_dir(suite_root);
    let sibling_db = sibling_data.join("boresight.db");

    let data_dir = env_data.unwrap_or_else(|| {
        if local_db.is_file() {
            local_data.clone()
        } else if sibling_db.is_file() {
            sibling_data.clone()
        } else {
            local_data.clone()
        }
    });

    let db_path = env_db.unwrap_or_else(|| data_dir.join("boresight.db"));
    (data_dir, db_path)
}

/// Read-only metadata row read from `boresight.db`'s `program_assets` table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoresightProgramAssetSummary {
    /// Program handle (matches `<BORESIGHT_DATA_DIR>/subdomains/<handle>.txt.gz`).
    pub handle: String,
    /// Total Chaos subdomain count recorded in `boresight.db`.
    pub total: u64,
    /// Parsed root domains and counts (`[[root_domain, count], ...]`).
    pub roots: Vec<(String, u64)>,
    /// Upstream asset source string (typically `"chaos"`).
    pub source: String,
    /// Upstream dataset update watermark (e.g. `"2026-12-23"`).
    pub source_updated: Option<String>,
    /// Ingestion timestamp string.
    pub updated_at: String,
}

/// Compact result emitted by [`BoresightChaosSeeder::seed_handle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoresightChaosSeedResult {
    /// Program handle seeded.
    pub handle: String,
    /// Watermark date read from `boresight.db` (`program_assets.source_updated`), if present.
    pub source_updated: Option<String>,
    /// Total raw uncompressed bytes read from the `.txt.gz` stream.
    pub uncompressed_bytes_read: u64,
    /// Total non-empty lines read from the archive.
    pub total_lines_read: u64,
    /// Valid canonical FQDNs accepted (and scope-cleared if an evaluator was provided).
    pub accepted_count: u64,
    /// Dirty / malformed / wildcard lines safely dropped.
    pub dirty_lines_dropped: u64,
    /// Lines dropped by the provided [`ScopeEvaluator`].
    pub out_of_scope_dropped: u64,
    /// Unique `u64` BLAKE3 prefix hashes packed into `seen_hashes_zblob`.
    pub unique_hashes_count: u64,
    /// Gzipped sorted 8-byte little-endian `u64` BLAKE3 prefix hashes ready for
    /// `chaos_program_state`.
    pub seen_hashes_zblob: Vec<u8>,
    /// Up to 32 sample accepted FQDNs for audit diagnostics.
    pub sample_hosts: Vec<String>,
}

/// Zero-bloat read-only seeder bridging local `boresight` (`boresight.db` + `subdomains/*.txt.gz`)
/// into LODESTONE's compressed `chaos_program_state.seen_hashes_zblob` (`#25 §3`, `#26 §3`).
#[derive(Debug, Clone)]
pub struct BoresightChaosSeeder {
    data_dir: PathBuf,
    db_path: PathBuf,
    max_uncompressed_bytes: u64,
}

impl BoresightChaosSeeder {
    /// Creates a new seeder targeting `data_dir` (for `subdomains/<handle>.txt.gz`) and `db_path`
    /// (for read-only `program_assets` lookups), capped at [`MAX_ENTRY_UNCOMPRESSED_BYTES`] (32 MiB).
    #[must_use]
    pub fn new(data_dir: impl Into<PathBuf>, db_path: impl Into<PathBuf>) -> Self {
        Self {
            data_dir: data_dir.into(),
            db_path: db_path.into(),
            max_uncompressed_bytes: MAX_ENTRY_UNCOMPRESSED_BYTES,
        }
    }

    /// Overrides the per-entry uncompressed byte cap (useful for deterministic bomb tests).
    #[must_use]
    pub const fn with_max_uncompressed_bytes(mut self, max_bytes: u64) -> Self {
        self.max_uncompressed_bytes = max_bytes;
        self
    }

    /// Returns the configured `BORESIGHT_DATA_DIR`.
    #[must_use]
    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// Returns the configured `BORESIGHT_DB` path.
    #[must_use]
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    fn open_readonly_db(&self) -> Result<Connection, BridgeError> {
        let conn = Connection::open_with_flags(
            &self.db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(|e| BridgeError::InvocationFailed(format!("open boresight.db readonly: {e}")))?;
        conn.busy_timeout(Duration::from_secs(5)).map_err(|e| {
            BridgeError::InvocationFailed(format!("set boresight.db busy_timeout: {e}"))
        })?;
        Ok(conn)
    }

    /// Opens `BORESIGHT_DB` strictly in `SQLITE_OPEN_READ_ONLY` mode (with a 5-second SQLite
    /// `busy_timeout`) and lists all rows in `program_assets` (`handle`, `total`, `roots`,
    /// `source`, `source_updated`, `updated_at`).
    ///
    /// # Errors
    /// Returns [`BridgeError::Unavailable`] if `db_path` does not exist or
    /// [`BridgeError::InvocationFailed`] on SQLite query errors.
    pub fn list_program_assets(&self) -> Result<Vec<BoresightProgramAssetSummary>, BridgeError> {
        if !self.db_path.is_file() {
            return Err(BridgeError::Unavailable(format!(
                "boresight database not found at {}",
                self.db_path.display()
            )));
        }
        let conn = self.open_readonly_db()?;

        let mut stmt = conn
            .prepare(
                "SELECT handle, total, roots, source, source_updated, updated_at \
                 FROM program_assets ORDER BY handle ASC",
            )
            .map_err(|e| BridgeError::InvocationFailed(format!("prepare program_assets: {e}")))?;

        let rows = stmt
            .query_map([], |row| {
                let handle: String = row.get(0)?;
                let total_i64: i64 = row.get(1)?;
                let roots_json: String = row.get(2)?;
                let source: String = row.get(3)?;
                let source_updated: Option<String> = row.get(4)?;
                let updated_at: String = row.get(5)?;
                Ok((
                    handle,
                    total_i64.max(0) as u64,
                    roots_json,
                    source,
                    source_updated,
                    updated_at,
                ))
            })
            .map_err(|e| BridgeError::InvocationFailed(format!("query program_assets: {e}")))?;

        let mut out = Vec::new();
        for row in rows {
            let (handle, total, roots_json, source, source_updated, updated_at) = row
                .map_err(|e| BridgeError::InvocationFailed(format!("read program_assets: {e}")))?;
            let roots: Vec<(String, u64)> = serde_json::from_str(&roots_json).unwrap_or_default();
            out.push(BoresightProgramAssetSummary {
                handle,
                total,
                roots,
                source,
                source_updated,
                updated_at,
            });
        }
        Ok(out)
    }

    /// Queries the `source_updated` watermark for a single `handle` from `program_assets`
    /// (read-only), returning `Ok(None)` if the DB or row is absent.
    ///
    /// # Errors
    /// Returns [`BridgeError::InvalidInput`] if `handle` fails strict regex validation.
    pub fn lookup_source_updated(&self, handle: &str) -> Result<Option<String>, BridgeError> {
        validate_chaos_handle(handle)?;
        if !self.db_path.is_file() {
            return Ok(None);
        }
        let conn = self.open_readonly_db()?;

        let mut stmt = conn
            .prepare("SELECT source_updated FROM program_assets WHERE handle = ?1")
            .map_err(|e| BridgeError::InvocationFailed(format!("prepare watermark query: {e}")))?;

        let mut rows = stmt
            .query([handle])
            .map_err(|e| BridgeError::InvocationFailed(format!("query watermark: {e}")))?;
        if let Some(row) = rows
            .next()
            .map_err(|e| BridgeError::InvocationFailed(format!("step watermark: {e}")))?
        {
            let val: Option<String> = row
                .get(0)
                .map_err(|e| BridgeError::InvocationFailed(format!("read watermark: {e}")))?;
            Ok(val)
        } else {
            Ok(None)
        }
    }

    /// Streams `<BORESIGHT_DATA_DIR>/subdomains/<handle>.txt.gz` directly via
    /// `flate2::read::MultiGzDecoder` wrapped in `Read::take(max_uncompressed_bytes + 1)` without
    /// copying files on disk, bounding single-line memory to `MAX_SUBDOMAIN_LINE_BYTES` (8 KiB).
    ///
    /// Validates `handle` against `^[A-Za-z0-9._-]+$`, verifies canonical directory containment,
    /// sanitizes dirty lines, optionally filters through `scope` (`ScopeAction::Passive`), and
    /// packs unique `u64` BLAKE3 host hashes into a gzipped sorted little-endian blob.
    ///
    /// # Errors
    /// Returns:
    /// - [`BridgeError::InvalidInput`] on invalid handle, non-regular file, or path-escape symlink.
    /// - [`BridgeError::Unavailable`] if the `.txt.gz` archive does not exist.
    /// - [`BridgeError::CapExceeded`] if decompressed stream exceeds `max_uncompressed_bytes`.
    pub fn seed_handle(
        &self,
        handle: &str,
        scope: Option<&dyn ScopeEvaluator>,
    ) -> Result<BoresightChaosSeedResult, BridgeError> {
        validate_chaos_handle(handle)?;

        let subdomains_dir = self.data_dir.join("subdomains");
        let canonical_dir = std::fs::canonicalize(&subdomains_dir).map_err(|_| {
            BridgeError::Unavailable(format!(
                "boresight subdomains directory not found: {}",
                subdomains_dir.display()
            ))
        })?;

        let raw_gz_path = subdomains_dir.join(format!("{handle}.txt.gz"));
        if !raw_gz_path.exists() {
            return Err(BridgeError::Unavailable(format!(
                "boresight chaos archive not found: {}",
                raw_gz_path.display()
            )));
        }
        let canonical_gz = std::fs::canonicalize(&raw_gz_path)?;
        if !canonical_gz.starts_with(&canonical_dir) {
            return Err(BridgeError::InvalidInput(format!(
                "chaos archive symlink escaped subdomains directory: {}",
                raw_gz_path.display()
            )));
        }
        let gz_meta = std::fs::metadata(&canonical_gz)?;
        if !gz_meta.is_file() {
            return Err(BridgeError::InvalidInput(format!(
                "chaos archive is not a regular file: {}",
                raw_gz_path.display()
            )));
        }

        let file = File::open(&canonical_gz)?;
        let decoder = MultiGzDecoder::new(file);
        let limited = decoder.take(self.max_uncompressed_bytes.saturating_add(1));
        let mut reader = BufReader::new(limited);

        let mut total_bytes: u64 = 0;
        let mut total_lines_read: u64 = 0;
        let mut accepted_count: u64 = 0;
        let mut dirty_lines_dropped: u64 = 0;
        let mut out_of_scope_dropped: u64 = 0;
        let mut hash_set: BTreeSet<u64> = BTreeSet::new();
        let mut sample_hosts: Vec<String> = Vec::new();
        let mut line_buf = Vec::with_capacity(256);

        loop {
            let line_state =
                read_line_bounded(&mut reader, &mut line_buf, MAX_SUBDOMAIN_LINE_BYTES)?;
            let (consumed, oversized) = match line_state {
                BoundedLine::Eof => break,
                BoundedLine::Line(n) => (n, false),
                BoundedLine::Oversized(n) => (n, true),
            };
            total_bytes = total_bytes.saturating_add(consumed as u64);
            if total_bytes > self.max_uncompressed_bytes {
                return Err(BridgeError::CapExceeded(format!(
                    "boresight archive `{handle}.txt.gz` exceeded {} byte uncompressed cap",
                    self.max_uncompressed_bytes
                )));
            }
            if oversized {
                total_lines_read = total_lines_read.saturating_add(1);
                dirty_lines_dropped = dirty_lines_dropped.saturating_add(1);
                continue;
            }
            let Ok(line_str) = std::str::from_utf8(&line_buf) else {
                total_lines_read = total_lines_read.saturating_add(1);
                dirty_lines_dropped = dirty_lines_dropped.saturating_add(1);
                continue;
            };
            if line_str.trim().is_empty() {
                continue;
            }
            total_lines_read = total_lines_read.saturating_add(1);

            let Some(host) = sanitize_chaos_host_line(line_str) else {
                dirty_lines_dropped = dirty_lines_dropped.saturating_add(1);
                continue;
            };

            if let Some(eval) = scope {
                let decision = eval.evaluate(
                    &ScopeCandidate::Host { host: host.clone() },
                    ScopeAction::Passive,
                );
                if !decision.is_allowed() {
                    out_of_scope_dropped = out_of_scope_dropped.saturating_add(1);
                    continue;
                }
            }

            accepted_count = accepted_count.saturating_add(1);
            hash_set.insert(blake3_prefix_u64(host.as_bytes()));
            if sample_hosts.len() < MAX_SAMPLE_HOSTS {
                sample_hosts.push(host);
            }
        }

        let hashes: Vec<u64> = hash_set.into_iter().collect();
        let unique_hashes_count = hashes.len() as u64;
        let seen_hashes_zblob = encode_seen_hashes_zblob(&hashes)?;
        let source_updated = self.lookup_source_updated(handle)?;

        Ok(BoresightChaosSeedResult {
            handle: handle.to_string(),
            source_updated,
            uncompressed_bytes_read: total_bytes,
            total_lines_read,
            accepted_count,
            dirty_lines_dropped,
            out_of_scope_dropped,
            unique_hashes_count,
            seen_hashes_zblob,
            sample_hosts,
        })
    }
}

enum BoundedLine {
    Eof,
    Line(usize),
    Oversized(usize),
}

fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_line_bytes: usize,
) -> Result<BoundedLine, std::io::Error> {
    buf.clear();
    let mut consumed: usize = 0;
    let mut oversized = false;

    loop {
        let available = match reader.fill_buf() {
            Ok(slice) => slice,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if available.is_empty() {
            if consumed == 0 {
                return Ok(BoundedLine::Eof);
            }
            return Ok(if oversized {
                BoundedLine::Oversized(consumed)
            } else {
                BoundedLine::Line(consumed)
            });
        }
        let (take_len, found_nl) = match available.iter().position(|&b| b == b'\n') {
            Some(idx) => (idx + 1, true),
            None => (available.len(), false),
        };
        let chunk = &available[..take_len];
        if !oversized {
            let effective = if found_nl {
                let without_nl = &chunk[..chunk.len().saturating_sub(1)];
                without_nl.strip_suffix(b"\r").unwrap_or(without_nl)
            } else {
                chunk
            };
            if buf.len().saturating_add(effective.len()) > max_line_bytes {
                oversized = true;
                buf.clear();
            } else {
                buf.extend_from_slice(chunk);
            }
        }
        consumed = consumed.saturating_add(take_len);
        reader.consume(take_len);
        if found_nl {
            return Ok(if oversized {
                BoundedLine::Oversized(consumed)
            } else {
                BoundedLine::Line(consumed)
            });
        }
    }
}

/// Offline CTI & SARIF enrichment adapter for `boresight` (`v0.7.0`).
#[derive(Clone)]
pub struct BoresightBridge {
    backend_dir: PathBuf,
    data_dir: PathBuf,
    db_path: PathBuf,
    python_bin: PathBuf,
    runner: Arc<dyn BridgeCommandRunner>,
}

impl std::fmt::Debug for BoresightBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoresightBridge")
            .field("backend_dir", &self.backend_dir)
            .field("data_dir", &self.data_dir)
            .field("db_path", &self.db_path)
            .field("python_bin", &self.python_bin)
            .finish_non_exhaustive()
    }
}

impl BoresightBridge {
    /// Creates a production [`BoresightBridge`] rooted at `suite_root`.
    #[must_use]
    pub fn from_root(suite_root: &Path) -> Self {
        let (data_dir, db_path) = resolve_boresight_data_paths(suite_root);
        Self {
            backend_dir: suite_root.join("boresight").join("backend"),
            data_dir,
            db_path,
            python_bin: pinned_python3_path(),
            runner: TokioBridgeRunner::shared(),
        }
    }

    /// Creates a [`BoresightBridge`] with explicit paths and a custom (or mock) runner.
    #[must_use]
    pub fn with_runner(
        backend_dir: impl Into<PathBuf>,
        data_dir: impl Into<PathBuf>,
        db_path: impl Into<PathBuf>,
        python_bin: impl Into<PathBuf>,
        runner: Arc<dyn BridgeCommandRunner>,
    ) -> Self {
        Self {
            backend_dir: backend_dir.into(),
            data_dir: data_dir.into(),
            db_path: db_path.into(),
            python_bin: python_bin.into(),
            runner,
        }
    }

    /// Returns a [`BoresightChaosSeeder`] configured against the exact same `BORESIGHT_DATA_DIR`
    /// and `BORESIGHT_DB` paths.
    #[must_use]
    pub fn chaos_seeder(&self) -> BoresightChaosSeeder {
        BoresightChaosSeeder::new(&self.data_dir, &self.db_path)
    }

    /// Returns the resolved `BORESIGHT_DATA_DIR`.
    #[must_use]
    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// Returns the resolved `BORESIGHT_DB`.
    #[must_use]
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Builds a CLI invocation setting `BORESIGHT_OFFLINE=1`, `PYTHONPATH`, AND **BOTH**
    /// `BORESIGHT_DATA_DIR` and `BORESIGHT_DB` (`#14 §4`).
    #[must_use]
    pub fn build_cli_invocation(&self, subcommand_args: &[String]) -> BridgeInvocation {
        let mut args = vec!["-m".to_string(), "boresight.cli".to_string()];
        args.extend(subcommand_args.iter().cloned());
        BridgeInvocation::new(&self.python_bin, args)
            .with_env("BORESIGHT_OFFLINE", "1")
            .with_env("BORESIGHT_DATA_DIR", self.data_dir.display().to_string())
            .with_env("BORESIGHT_DB", self.db_path.display().to_string())
            .with_env("PYTHONPATH", self.backend_dir.display().to_string())
    }

    /// Runs `boresight hunt --format json -- <target>` offline to synthesize a target dossier.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if argument validation, execution, or JSON parsing fails.
    pub async fn hunt(
        &self,
        target: &str,
        focus: Option<&str>,
        tech: &[String],
        limit: usize,
    ) -> Result<serde_json::Value, BridgeError> {
        validate_cli_arg("boresight hunt target", target)?;
        let mut args = vec![
            "hunt".to_string(),
            "--limit".to_string(),
            limit.max(1).to_string(),
            "--format".to_string(),
            "json".to_string(),
        ];
        if let Some(f) = focus {
            validate_cli_arg("boresight hunt focus", f)?;
            args.push("--focus".to_string());
            args.push(f.to_string());
        }
        for t in tech {
            validate_cli_arg("boresight hunt tech", t)?;
            args.push("--tech".to_string());
            args.push(t.clone());
        }
        args.push("--".to_string());
        args.push(target.to_string());
        let inv = self.build_cli_invocation(&args);
        let out = self.runner.run(&inv).await?;
        parse_json_stdout(&out, self.tool_id())
    }

    /// Runs `boresight enrich --format <format> --fail-on <fail_on> --output-format json -- <input_path>`
    /// offline with KEV/EPSS/H1 correlation.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if argument validation, execution, or JSON parsing fails.
    pub async fn enrich(
        &self,
        input_path: &Path,
        format: &str,
        fail_on: &str,
    ) -> Result<serde_json::Value, BridgeError> {
        validate_cli_path("boresight enrich input", input_path)?;
        validate_cli_arg("boresight enrich format", format)?;
        validate_cli_arg("boresight enrich fail_on", fail_on)?;
        let args = vec![
            "enrich".to_string(),
            "--format".to_string(),
            format.to_string(),
            "--fail-on".to_string(),
            fail_on.to_string(),
            "--output-format".to_string(),
            "json".to_string(),
            "--".to_string(),
            input_path.display().to_string(),
        ];
        let inv = self.build_cli_invocation(&args);
        let out = self.runner.run(&inv).await?;
        parse_json_stdout(&out, self.tool_id())
    }

    /// Runs `boresight triage` offline against H1 prior-art & duplicate clusters.
    ///
    /// Passes `--no-llm` by default so triage runs deterministically in seconds without loading a
    /// multi-GiB local CPU LLM that would exceed the bridge timeout. Use [`Self::triage_with_llm`]
    /// to explicitly opt in to local LLM synthesis.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if argument validation, execution, or JSON parsing fails.
    pub async fn triage(
        &self,
        title: &str,
        description: &str,
        program: Option<&str>,
        severity: Option<&str>,
    ) -> Result<serde_json::Value, BridgeError> {
        self.triage_with_llm(title, description, program, severity, false)
            .await
    }

    /// Runs `boresight triage` offline with explicit control over `--no-llm` (`use_llm = false`
    /// passes `--no-llm` for fast deterministic scoring; `use_llm = true` omits `--no-llm`).
    ///
    /// # Errors
    /// Returns [`BridgeError`] if argument validation, execution, or JSON parsing fails.
    pub async fn triage_with_llm(
        &self,
        title: &str,
        description: &str,
        program: Option<&str>,
        severity: Option<&str>,
        use_llm: bool,
    ) -> Result<serde_json::Value, BridgeError> {
        validate_cli_arg("boresight triage title", title)?;
        validate_cli_arg_allow_empty("boresight triage description", description)?;
        let mut args = vec![
            "triage".to_string(),
            "--title".to_string(),
            title.to_string(),
            "--desc".to_string(),
            description.to_string(),
            "--readonly".to_string(),
            "--format".to_string(),
            "json".to_string(),
        ];
        if !use_llm {
            args.push("--no-llm".to_string());
        }
        if let Some(p) = program {
            validate_cli_arg("boresight triage program", p)?;
            args.push("--program".to_string());
            args.push(p.to_string());
        }
        if let Some(s) = severity {
            validate_cli_arg("boresight triage severity", s)?;
            args.push("--severity".to_string());
            args.push(s.to_string());
        }
        let inv = self.build_cli_invocation(&args);
        let out = self.runner.run(&inv).await?;
        parse_json_stdout(&out, self.tool_id())
    }

    /// Queries offline stack/CWE/H1 prior-art via `boresight search --scope <scope> --limit <n> --format json -- <query>`.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if argument validation, execution, or JSON parsing fails.
    pub async fn search_prior_art(
        &self,
        query: &str,
        scope: &str,
        limit: usize,
    ) -> Result<serde_json::Value, BridgeError> {
        validate_cli_arg("boresight search query", query)?;
        validate_cli_arg("boresight search scope", scope)?;
        let args = vec![
            "search".to_string(),
            "--scope".to_string(),
            scope.to_string(),
            "--limit".to_string(),
            limit.max(1).to_string(),
            "--format".to_string(),
            "json".to_string(),
            "--".to_string(),
            query.to_string(),
        ];
        let inv = self.build_cli_invocation(&args);
        let out = self.runner.run(&inv).await?;
        parse_json_stdout(&out, self.tool_id())
    }
}

#[async_trait]
impl EcosystemBridge for BoresightBridge {
    fn tool_id(&self) -> &'static str {
        "boresight"
    }

    async fn doctor(&self) -> AdapterStatus {
        if !self.backend_dir.is_dir() {
            return AdapterStatus::Unavailable {
                reason: format!(
                    "boresight backend directory not found at {}",
                    self.backend_dir.display()
                ),
            };
        }
        if !self.db_path.is_file() {
            return AdapterStatus::Unavailable {
                reason: format!("boresight.db not found at {}", self.db_path.display()),
            };
        }
        let args = vec![
            "doctor".to_string(),
            "--fast".to_string(),
            "--json".to_string(),
        ];
        let inv = self.build_cli_invocation(&args);
        match self.runner.run(&inv).await {
            Ok(out) => match parse_json_stdout::<serde_json::Value>(&out, self.tool_id()) {
                Ok(doc) => {
                    let ok = doc.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                    let version = doc
                        .get("version")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned);
                    if ok {
                        AdapterStatus::Ready {
                            location: self.db_path.display().to_string(),
                            version,
                        }
                    } else {
                        AdapterStatus::DegradedNative {
                            reason: format!(
                                "boresight doctor reported ok=false for {}",
                                self.db_path.display()
                            ),
                        }
                    }
                }
                Err(err) => AdapterStatus::DegradedNative {
                    reason: format!("boresight doctor parse failed: {err}"),
                },
            },
            Err(err) => AdapterStatus::Unavailable {
                reason: err.to_string(),
            },
        }
    }

    async fn metadata_json(&self) -> Result<serde_json::Value, BridgeError> {
        Ok(serde_json::json!({
            "tool": self.tool_id(),
            "backend_dir": self.backend_dir.display().to_string(),
            "data_dir": self.data_dir.display().to_string(),
            "db_path": self.db_path.display().to_string(),
            "db_present": self.db_path.is_file(),
            "python_bin": self.python_bin.display().to_string(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use flate2::read::GzDecoder;

    use super::*;

    #[test]
    fn seen_hashes_zblob_exact_little_endian_wire_format_bytes() {
        let zblob = encode_seen_hashes_zblob(&[0x0102_0304_0506_0708]).expect("encode le zblob");
        let mut raw = Vec::new();
        GzDecoder::new(zblob.as_slice())
            .read_to_end(&mut raw)
            .expect("gunzip zblob");
        assert_eq!(raw, [0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01]);
        assert_eq!(
            decode_seen_hashes_zblob(&zblob).expect("decode le zblob"),
            vec![0x0102_0304_0506_0708]
        );
    }

    #[test]
    fn decode_seen_hashes_zblob_rejects_bad_length_and_corrupt_gzip_and_supports_multi_member() {
        assert!(decode_seen_hashes_zblob(&[]).expect("empty").is_empty());

        // Non-multiple of 8 bytes inside valid gzip must return InvalidInput.
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&[1, 2, 3, 4, 5]).expect("write 5 bytes");
        let bad_len_gz = enc.finish().expect("finish");
        assert!(matches!(
            decode_seen_hashes_zblob(&bad_len_gz),
            Err(BridgeError::InvalidInput(_))
        ));

        // Corrupt gzip payload must return Io error.
        assert!(matches!(
            decode_seen_hashes_zblob(b"not-valid-gzip-bytes"),
            Err(BridgeError::Io(_))
        ));

        // Concatenated two-member gzip blob must decode & sort all entries.
        let mut combined = encode_seen_hashes_zblob(&[0x2222]).expect("member 1");
        combined.extend_from_slice(&encode_seen_hashes_zblob(&[0x1111]).expect("member 2"));
        assert_eq!(
            decode_seen_hashes_zblob(&combined).expect("decode multi-member"),
            vec![0x1111, 0x2222]
        );
    }

    #[test]
    fn read_line_bounded_caps_buffer_on_oversized_line_and_reads_subsequent_line() {
        let mut payload = vec![b'a'; 256 * 1024];
        payload.push(b'\n');
        payload.extend_from_slice(b"api.acme.example\n");

        let mut reader = BufReader::new(Cursor::new(payload));
        let mut buf = Vec::with_capacity(256);

        let first =
            read_line_bounded(&mut reader, &mut buf, MAX_SUBDOMAIN_LINE_BYTES).expect("line 1");
        assert!(matches!(first, BoundedLine::Oversized(n) if n == 256 * 1024 + 1));
        assert!(
            buf.capacity() <= MAX_SUBDOMAIN_LINE_BYTES * 2,
            "line_buf capacity grew unboundedly: {}",
            buf.capacity()
        );

        let second =
            read_line_bounded(&mut reader, &mut buf, MAX_SUBDOMAIN_LINE_BYTES).expect("line 2");
        assert!(matches!(second, BoundedLine::Line(17)));
        assert_eq!(buf.as_slice(), b"api.acme.example\n");

        let third =
            read_line_bounded(&mut reader, &mut buf, MAX_SUBDOMAIN_LINE_BYTES).expect("eof");
        assert!(matches!(third, BoundedLine::Eof));
    }

    #[test]
    fn resolve_boresight_data_paths_ignores_blank_env_vars_and_handles_dot_suite_root() {
        // 1. `Path::new(".").parent()` yields `Some("")` in Rust std — sibling path MUST climb
        //    via `..` instead of collapsing back onto `./boresight/data`.
        assert_eq!(
            resolve_sibling_boresight_data_dir(Path::new(".")),
            PathBuf::from("./../boresight/data")
        );
        assert_eq!(
            resolve_sibling_boresight_data_dir(Path::new("lodestone")),
            PathBuf::from("lodestone/../boresight/data")
        );
        assert_eq!(
            resolve_sibling_boresight_data_dir(Path::new("/opt/suite/lodestone")),
            PathBuf::from("/opt/suite/boresight/data")
        );

        // 2. Empty and whitespace-only env vars MUST be ignored so sibling discovery works.
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let suite_child = tmp.path().join("workspace");
        std::fs::create_dir_all(&suite_child).expect("mkdir child");
        let sibling_data = tmp.path().join("boresight").join("data");
        std::fs::create_dir_all(&sibling_data).expect("mkdir sibling");
        let sibling_db = sibling_data.join("boresight.db");
        std::fs::write(&sibling_db, b"stub").expect("write db");

        let (resolved_dir, resolved_db) = resolve_boresight_data_paths_with(
            &suite_child,
            Some(std::ffi::OsString::from("   \t ")),
            Some(std::ffi::OsString::from("")),
        );
        assert_eq!(resolved_dir, sibling_data);
        assert_eq!(resolved_db, sibling_db);
    }

    #[test]
    fn boresight_chaos_seeder_rejects_escape_non_file_gzip_cap_and_dirty_utf8() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let data_dir = tmp.path().join("data");
        let subs_dir = data_dir.join("subdomains");
        std::fs::create_dir_all(&subs_dir).expect("mkdir subs");
        let db_path = data_dir.join("boresight.db");

        let seeder = BoresightChaosSeeder::new(&data_dir, &db_path).with_max_uncompressed_bytes(64);
        assert_eq!(seeder.data_dir(), data_dir.as_path());
        assert_eq!(seeder.db_path(), db_path.as_path());
        assert!(matches!(
            seeder.list_program_assets(),
            Err(BridgeError::Unavailable(_))
        ));

        // 1. Non-regular file (directory named `dirhandle.txt.gz`) -> InvalidInput.
        std::fs::create_dir_all(subs_dir.join("dirhandle.txt.gz")).expect("mkdir fake gz");
        assert!(matches!(
            seeder.seed_handle("dirhandle", None),
            Err(BridgeError::InvalidInput(_))
        ));

        // 2. Symlink escaping subdomains dir -> InvalidInput.
        #[cfg(unix)]
        {
            let outside = tmp.path().join("outside.txt.gz");
            std::fs::write(&outside, b"x").expect("write outside");
            std::os::unix::fs::symlink(&outside, subs_dir.join("escape.txt.gz")).expect("symlink");
            assert!(matches!(
                seeder.seed_handle("escape", None),
                Err(BridgeError::InvalidInput(_))
            ));
        }

        // 3. Uncompressed gzip cap exceeded -> CapExceeded.
        let mut enc_big = GzEncoder::new(Vec::new(), Compression::fast());
        enc_big
            .write_all(
                b"a.acme.example\nb.acme.example\nc.acme.example\nd.acme.example\ne.acme.example\n",
            )
            .expect("write big");
        std::fs::write(
            subs_dir.join("bigcap.txt.gz"),
            enc_big.finish().expect("fin"),
        )
        .expect("write bigcap");
        assert!(matches!(
            seeder.seed_handle("bigcap", None),
            Err(BridgeError::CapExceeded(_))
        ));

        // 4. Invalid UTF-8 & blank lines are safely dropped while valid host is accepted.
        let seeder_ok = BoresightChaosSeeder::new(&data_dir, &db_path);
        let mut enc_dirty = GzEncoder::new(Vec::new(), Compression::fast());
        enc_dirty
            .write_all(b"\n\xff\xfeinvalid\napi.acme.example\nnot a host!\n")
            .expect("write dirty");
        std::fs::write(
            subs_dir.join("dirty.txt.gz"),
            enc_dirty.finish().expect("fin"),
        )
        .expect("write dirty gz");
        let res = seeder_ok.seed_handle("dirty", None).expect("seed dirty");
        assert_eq!(res.accepted_count, 1);
        assert_eq!(res.dirty_lines_dropped, 2);

        // Exercise BoresightBridge Debug impl.
        let bridge = BoresightBridge::from_root(tmp.path());
        assert!(format!("{bridge:?}").contains("BoresightBridge"));
    }
}
