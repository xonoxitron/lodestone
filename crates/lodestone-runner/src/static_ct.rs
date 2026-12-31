//! Passive C2SP Static Certificate Transparency (`Sunlight` / `static-ct-api`) tile parser
//! and suffix-trie scope matcher.
//!
//! Operates strictly passively on public CT log tiles (offline byte buffers or fetched via
//! [`FeedHttpClient`]). Never touches target infrastructure.
//!
//! Critical wire-format dispatch:
//! - `entry_type == 0` (`x509_entry`): parses full DER certificate via
//!   [`x509_parser::certificate::X509Certificate::from_der`].
//! - `entry_type == 1` (`precert_entry`): skips 32-byte `issuer_key_hash` and parses the
//!   embedded `TBSCertificate` via [`x509_parser::certificate::TbsCertificate::from_der`].

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::io::Read;

use flate2::read::MultiGzDecoder;
use lodestone_core::{
    blake3_hex, is_hard_blocked_hostname, now_unix_secs, DeltaEvent, DeltaEventKind,
    FeedHttpClient, ScopeAction, ScopeCandidate, ScopeDecision, ScopeDenyReason, ScopeEvaluator,
    StageError,
};
use x509_parser::certificate::{TbsCertificate, X509Certificate};
use x509_parser::extensions::GeneralName;
use x509_parser::prelude::FromDer;

/// Maximum permitted decompressed size of a single C2SP CT data tile (`32 MiB`) to prevent
/// gzip decompression bombs.
pub const MAX_DECOMPRESSED_TILE_BYTES: usize = 32 * 1024 * 1024;

const MAX_U24_LEN: usize = 0x00FF_FFFF;

/// C2SP Static CT log entry type discriminator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CtEntryType {
    /// Final X.509 certificate (`entry_type == 0`), parsed via [`X509Certificate::from_der`].
    X509Entry,
    /// Pre-certificate (`entry_type == 1`), parsed via [`TbsCertificate::from_der`].
    PrecertEntry,
}

/// Parsed certificate metadata extracted from a single C2SP Static CT `TileLeaf`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCtEntry {
    /// CT log entry timestamp in milliseconds since UNIX epoch.
    pub timestamp_ms: u64,
    /// Discriminated entry type (`x509_entry` vs `precert_entry`).
    pub entry_type: CtEntryType,
    /// Optional 32-byte issuer key hash (present for `precert_entry`).
    pub issuer_key_hash: Option<[u8; 32]>,
    /// Lowercase hex serial number.
    pub serial_hex: String,
    /// Subject Distinguished Name string.
    pub subject: String,
    /// Issuer Distinguished Name string.
    pub issuer: String,
    /// Deduplicated, lowercased DNS names extracted from SAN `DNSName` entries and Subject CN.
    pub dns_names: Vec<String>,
    /// Certificate leaf SHA-256 or BLAKE3 fingerprint (64-hex BLAKE3 over leaf DER).
    pub leaf_blake3: String,
}

/// A scope-matched newly minted certificate observation ready for delta ingestion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CtScopeMatch {
    /// Matched canonical FQDN (wildcard `*.` stripped if present on SAN).
    pub matched_host: String,
    /// True if the matching SAN/CN was a wildcard certificate (`*.domain`).
    pub is_wildcard_san: bool,
    /// Source CT entry metadata.
    pub entry: ParsedCtEntry,
}

/// Result of parsing and scanning a C2SP CT tile.
#[derive(Debug, Clone, Default)]
pub struct CtTileScanReport {
    /// Total CT tile entries decoded successfully.
    pub entries_parsed: u64,
    /// Count of `x509_entry` leaves decoded.
    pub x509_entries: u64,
    /// Count of `precert_entry` leaves decoded.
    pub precert_entries: u64,
    /// Count of malformed or unparseable leaves safely skipped.
    pub parse_drop_count: u64,
    /// Scope-cleared certificate matches.
    pub matches: Vec<CtScopeMatch>,
    /// Emitted [`DeltaEventKind::CertNewlyMinted`] delta events.
    pub deltas: Vec<DeltaEvent>,
}

#[derive(Debug, Default, Clone)]
struct ArenaTrieNode {
    /// Sorted `(lowercase_label, child_node_index)` edges for compact memory and zero-alloc lookup.
    children: Vec<(Box<str>, usize)>,
    match_exact: bool,
    match_subdomains: bool,
}

impl ArenaTrieNode {
    fn find_child_ignore_ascii_case(&self, label: &str) -> Option<usize> {
        self.children
            .binary_search_by(|(stored, _)| cmp_lower_with_raw_ascii(stored, label))
            .ok()
            .map(|pos| self.children[pos].1)
    }

    fn find_child_pos_lower(&self, lower_label: &str) -> Result<usize, usize> {
        self.children
            .binary_search_by(|(stored, _)| stored.as_ref().cmp(lower_label))
    }
}

/// Arena-based reversed-label domain suffix trie for zero-allocation `O(labels)` passive CT
/// SAN pre-filtering (`rsplit('.')`).
#[derive(Debug, Clone)]
pub struct DomainSuffixTrie {
    nodes: Vec<ArenaTrieNode>,
}

impl Default for DomainSuffixTrie {
    fn default() -> Self {
        Self {
            nodes: vec![ArenaTrieNode::default()],
        }
    }
}

impl DomainSuffixTrie {
    /// Creates an empty [`DomainSuffixTrie`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an exact apex domain (`example.com`).
    pub fn insert_apex(&mut self, domain: &str) {
        let Some(trimmed) = validate_and_strip_single_wildcard(domain) else {
            return;
        };
        let node_idx = self.insert_reversed_labels(trimmed);
        self.nodes[node_idx].match_exact = true;
    }

    /// Registers a wildcard base domain (`*.example.com`), optionally matching the bare apex.
    pub fn insert_wildcard(&mut self, base_domain: &str, include_apex: bool) {
        let Some(trimmed) = validate_and_strip_single_wildcard(base_domain) else {
            return;
        };
        let node_idx = self.insert_reversed_labels(trimmed);
        self.nodes[node_idx].match_subdomains = true;
        if include_apex {
            self.nodes[node_idx].match_exact = true;
        }
    }

    /// Returns `true` if `candidate_host` matches any registered apex or wildcard rule using
    /// zero heap allocations (`rsplit('.')`).
    #[must_use]
    pub fn matches(&self, candidate_host: &str) -> bool {
        let raw_trimmed = candidate_host.trim();
        if let Some(base) = raw_trimmed.strip_prefix("*.") {
            return self.matches_wildcard(base);
        }
        let Some(trimmed) = validate_bare_domain_zero_alloc(raw_trimmed) else {
            return false;
        };
        let mut cursor = 0_usize;
        let mut iter = trimmed.rsplit('.').peekable();
        while let Some(label) = iter.next() {
            let Some(next) = self.nodes[cursor].find_child_ignore_ascii_case(label) else {
                return false;
            };
            cursor = next;
            let is_last = iter.peek().is_none();
            if !is_last && self.nodes[cursor].match_subdomains {
                return true;
            }
            if is_last && self.nodes[cursor].match_exact {
                return true;
            }
        }
        false
    }

    /// Returns `true` if a wildcard SAN (`*.base_domain`) overlaps any registered wildcard or
    /// apex rule, even when `include_apex == false` (zero heap allocations).
    #[must_use]
    pub fn matches_wildcard(&self, base_domain: &str) -> bool {
        let Some(trimmed) = validate_bare_domain_zero_alloc(base_domain.trim()) else {
            return false;
        };
        let mut cursor = 0_usize;
        let mut iter = trimmed.rsplit('.').peekable();
        while let Some(label) = iter.next() {
            let Some(next) = self.nodes[cursor].find_child_ignore_ascii_case(label) else {
                return false;
            };
            cursor = next;
            let is_last = iter.peek().is_none();
            if self.nodes[cursor].match_subdomains {
                return true;
            }
            if is_last && self.nodes[cursor].match_exact {
                return true;
            }
        }
        false
    }

    fn insert_reversed_labels(&mut self, validated_domain: &str) -> usize {
        let mut cursor = 0_usize;
        for label in validated_domain.rsplit('.') {
            let lower = label.to_ascii_lowercase();
            match self.nodes[cursor].find_child_pos_lower(&lower) {
                Ok(pos) => {
                    cursor = self.nodes[cursor].children[pos].1;
                }
                Err(insert_pos) => {
                    let new_idx = self.nodes.len();
                    self.nodes.push(ArenaTrieNode::default());
                    self.nodes[cursor]
                        .children
                        .insert(insert_pos, (lower.into_boxed_str(), new_idx));
                    cursor = new_idx;
                }
            }
        }
        cursor
    }
}

fn cmp_lower_with_raw_ascii(stored_lower: &str, raw: &str) -> Ordering {
    let mut a = stored_lower.bytes();
    let mut b = raw.bytes().map(|c| c.to_ascii_lowercase());
    loop {
        match (a.next(), b.next()) {
            (Some(x), Some(y)) => {
                let ord = x.cmp(&y);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
        }
    }
}

/// Validates a domain name allowing at most ONE leading `*.` wildcard (rejecting `*.*` and any
/// embedded `*`) with zero heap allocations.
fn validate_and_strip_single_wildcard(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    let without_wild = trimmed.strip_prefix("*.").unwrap_or(trimmed);
    validate_bare_domain_zero_alloc(without_wild)
}

/// Validates a bare domain (no `*` permitted) with zero heap allocations.
fn validate_bare_domain_zero_alloc(raw: &str) -> Option<&str> {
    let trimmed = raw.trim().trim_end_matches('.');
    if trimmed.is_empty() || trimmed.len() > 253 {
        return None;
    }
    let mut label_count = 0_usize;
    for label in trimmed.split('.') {
        if label.is_empty()
            || label.len() > 63
            || !label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return None;
        }
        label_count += 1;
    }
    if label_count < 2 {
        return None;
    }
    Some(trimmed)
}

/// Passive C2SP Static Certificate Transparency (`Sunlight`) monitor.
#[derive(Debug, Clone)]
pub struct StaticCtMonitor {
    program_id: String,
    suffix_trie: DomainSuffixTrie,
    max_decompressed_bytes: usize,
}

impl StaticCtMonitor {
    /// Creates a new [`StaticCtMonitor`] for `program_id` with a pre-built [`DomainSuffixTrie`].
    #[must_use]
    pub fn new(program_id: impl Into<String>, suffix_trie: DomainSuffixTrie) -> Self {
        Self {
            program_id: program_id.into(),
            suffix_trie,
            max_decompressed_bytes: MAX_DECOMPRESSED_TILE_BYTES,
        }
    }

    /// Overrides the maximum decompressed tile size ceiling (for tight pod memory or tests).
    #[must_use]
    pub fn with_max_decompressed_bytes(mut self, max_bytes: usize) -> Self {
        self.max_decompressed_bytes = max_bytes.max(1024);
        self
    }

    /// Passively fetches a gzipped C2SP Static CT data tile using a hardened [`FeedHttpClient`]
    /// and scans it against both the suffix trie and authoritative [`ScopeEvaluator`].
    ///
    /// # Errors
    /// Returns [`StageError`] if feed URL validation, HTTP transport, or decompression fails.
    pub async fn fetch_and_scan_gzip_tile(
        &self,
        client: &FeedHttpClient,
        tile_url: &str,
        scope: &dyn ScopeEvaluator,
    ) -> Result<CtTileScanReport, StageError> {
        let mut resp = client
            .get(tile_url)?
            .send()
            .await
            .map_err(|e| StageError::ExecutionFailed(format!("CT tile fetch failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(StageError::ExecutionFailed(format!(
                "CT tile returned HTTP {}",
                resp.status().as_u16()
            )));
        }
        let max_compressed = self.max_decompressed_bytes;
        if let Some(cl) = resp.content_length() {
            if cl > max_compressed as u64 {
                return Err(StageError::ExecutionFailed(format!(
                    "CT tile Content-Length {cl} exceeds cap of {max_compressed} bytes"
                )));
            }
        }
        let mut compressed = Vec::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| StageError::ExecutionFailed(format!("CT tile stream read failed: {e}")))?
        {
            if compressed.len().saturating_add(chunk.len()) > max_compressed {
                return Err(StageError::ExecutionFailed(format!(
                    "CT compressed tile stream exceeded cap of {max_compressed} bytes"
                )));
            }
            compressed.extend_from_slice(&chunk);
        }
        self.scan_gzip_tile(&compressed, scope)
    }

    /// Decompresses a gzipped C2SP Static CT data tile (enforcing the decompression bomb cap)
    /// and scans every `TileLeaf` against the suffix trie and [`ScopeEvaluator`].
    ///
    /// # Errors
    /// Returns [`StageError::ExecutionFailed`] if gzip decompression fails or exceeds the cap.
    pub fn scan_gzip_tile(
        &self,
        gzip_bytes: &[u8],
        scope: &dyn ScopeEvaluator,
    ) -> Result<CtTileScanReport, StageError> {
        let raw_tile = decompress_gzip_capped(gzip_bytes, self.max_decompressed_bytes)?;
        Ok(self.scan_raw_tile(&raw_tile, scope))
    }

    /// Scans an uncompressed C2SP Static CT `data` tile byte slice and emits
    /// [`DeltaEventKind::CertNewlyMinted`] events for scope-authorized matches.
    ///
    /// Performs lazy X.509 metadata formatting: subject/issuer DNs, hex serials, and BLAKE3
    /// leaf digests are computed ONLY for certificates that pass both the zero-alloc
    /// [`DomainSuffixTrie`] and authoritative [`ScopeEvaluator`].
    #[must_use]
    pub fn scan_raw_tile(&self, tile_bytes: &[u8], scope: &dyn ScopeEvaluator) -> CtTileScanReport {
        let mut report = CtTileScanReport::default();
        let mut emitted_keys: BTreeSet<(String, String)> = BTreeSet::new();
        let now = now_unix_secs();

        let dropped = visit_c2sp_tile_entries(
            tile_bytes,
            |timestamp_ms, entry_type, issuer_key_hash, tbs, leaf_der| {
                report.entries_parsed += 1;
                match entry_type {
                    CtEntryType::X509Entry => report.x509_entries += 1,
                    CtEntryType::PrecertEntry => report.precert_entries += 1,
                }

                // Step 1: Collect candidate DNS names cheaply without formatting DN/issuer/BLAKE3.
                let mut matched_hosts: Vec<(String, bool)> = Vec::new();
                for_each_tbs_dns_name(tbs, |raw_dns| {
                    let trimmed = raw_dns.trim();
                    let (is_wildcard_san, bare_candidate) = match trimmed.strip_prefix("*.") {
                        Some(rest) => (true, rest),
                        None => (false, trimmed),
                    };
                    // Reject repeated wildcards (`*.*.acme.example`) or invalid domain labels.
                    let Some(valid_bare) = validate_bare_domain_zero_alloc(bare_candidate) else {
                        return;
                    };
                    let trie_hit = if is_wildcard_san {
                        self.suffix_trie.matches_wildcard(valid_bare)
                    } else {
                        self.suffix_trie.matches(valid_bare)
                    };
                    if !trie_hit {
                        return;
                    }
                    let canonical_host = valid_bare.to_ascii_lowercase();
                    if is_hard_blocked_hostname(&canonical_host, false) {
                        return;
                    }
                    if !scope_allows_ct_host(scope, &canonical_host, is_wildcard_san) {
                        return;
                    }
                    matched_hosts.push((canonical_host, is_wildcard_san));
                });

                if matched_hosts.is_empty() {
                    return;
                }

                // Step 2: Lazily format full ParsedCtEntry ONLY on trie + scope matched certs!
                let entry = extract_entry_from_tbs(
                    timestamp_ms,
                    entry_type,
                    issuer_key_hash,
                    tbs,
                    leaf_der,
                );

                for (canonical_host, is_wildcard_san) in matched_hosts {
                    if !emitted_keys.insert((canonical_host.clone(), entry.leaf_blake3.clone())) {
                        continue;
                    }

                    let event_id_material = format!(
                        "{}|cert_newly_minted|{}|{}",
                        self.program_id, canonical_host, entry.leaf_blake3
                    );
                    let detail = serde_json::json!({
                        "entry_type": match entry.entry_type {
                            CtEntryType::X509Entry => "x509_entry",
                            CtEntryType::PrecertEntry => "precert_entry",
                        },
                        "is_wildcard_san": is_wildcard_san,
                        "serial_hex": entry.serial_hex,
                        "issuer": entry.issuer,
                        "timestamp_ms": entry.timestamp_ms,
                    });

                    report.deltas.push(DeltaEvent {
                        event_id: blake3_hex(event_id_material.as_bytes()),
                        program_id: self.program_id.clone(),
                        kind: DeltaEventKind::CertNewlyMinted,
                        canonical_key: canonical_host.clone(),
                        detail_json: detail.to_string(),
                        detected_at_unix: now,
                    });
                    report.matches.push(CtScopeMatch {
                        matched_host: canonical_host,
                        is_wildcard_san,
                        entry: entry.clone(),
                    });
                }
            },
        );
        report.parse_drop_count = dropped;
        report
    }
}

fn scope_allows_ct_host(
    scope: &dyn ScopeEvaluator,
    canonical_host: &str,
    is_wildcard_san: bool,
) -> bool {
    match scope.evaluate(
        &ScopeCandidate::Host {
            host: canonical_host.to_owned(),
        },
        ScopeAction::Passive,
    ) {
        ScopeDecision::Allow { .. } => true,
        ScopeDecision::Deny {
            reason: ScopeDenyReason::NotInScope,
        } if is_wildcard_san => {
            // For `*.acme.example` when scope has `WildcardDomain { include_apex: false }`,
            // evaluate a synthetic single-label subdomain so wildcard SANs are not dropped
            // (while never overriding ExplicitExclusion / HardBlockedInfra / PolicyDisallowed).
            scope
                .evaluate(
                    &ScopeCandidate::Host {
                        host: format!("wildcard-san.{canonical_host}"),
                    },
                    ScopeAction::Passive,
                )
                .is_allowed()
        }
        ScopeDecision::Deny { .. } => false,
    }
}

/// Decompresses single- or multi-member gzip bytes using pure-Rust `flate2/rust_backend`
/// (`MultiGzDecoder`) with a hard decompressed ceiling.
///
/// # Errors
/// Returns [`StageError::ExecutionFailed`] on corrupt gzip or if output exceeds `max_bytes`.
pub fn decompress_gzip_capped(gzip_bytes: &[u8], max_bytes: usize) -> Result<Vec<u8>, StageError> {
    let decoder = MultiGzDecoder::new(gzip_bytes);
    let mut limited = decoder.take((max_bytes as u64).saturating_add(1));
    let mut out = Vec::new();
    limited
        .read_to_end(&mut out)
        .map_err(|e| StageError::ExecutionFailed(format!("gzip tile decode failed: {e}")))?;
    if out.len() > max_bytes {
        return Err(StageError::ExecutionFailed(format!(
            "CT gzip tile exceeded decompressed safety cap of {max_bytes} bytes"
        )));
    }
    Ok(out)
}

/// Parses sequential C2SP Static CT (`Sunlight` `static-ct-api`) `TileLeaf` records from raw
/// uncompressed tile bytes, returning `(parsed_entries, parse_drop_count)`.
///
/// Dispatches `entry_type == 0` (`x509_entry`) to [`X509Certificate::from_der`] and
/// `entry_type == 1` (`precert_entry`) to [`TbsCertificate::from_der`].
#[must_use]
pub fn parse_c2sp_tile_entries(tile_bytes: &[u8]) -> (Vec<ParsedCtEntry>, u64) {
    let mut entries = Vec::new();
    let dropped = visit_c2sp_tile_entries(
        tile_bytes,
        |timestamp_ms, entry_type, issuer_key_hash, tbs, leaf_der| {
            entries.push(extract_entry_from_tbs(
                timestamp_ms,
                entry_type,
                issuer_key_hash,
                tbs,
                leaf_der,
            ));
        },
    );
    (entries, dropped)
}

fn visit_c2sp_tile_entries<F>(tile_bytes: &[u8], mut on_entry: F) -> u64
where
    F: FnMut(u64, CtEntryType, Option<[u8; 32]>, &TbsCertificate<'_>, &[u8]),
{
    let mut cursor: usize = 0;
    let mut dropped: u64 = 0;

    while cursor < tile_bytes.len() {
        let Some(timestamp_ms) = read_u64_be(tile_bytes, &mut cursor) else {
            dropped += 1;
            break;
        };
        let Some(entry_type_raw) = read_u16_be(tile_bytes, &mut cursor) else {
            dropped += 1;
            break;
        };

        match entry_type_raw {
            0 => {
                // x509_entry:
                //   ASN.1Cert certificate (3-byte len + DER)
                //   extensions (2-byte len + bytes)
                //   chain_fingerprints (2-byte len + N*32 bytes)
                let Some(cert_der) = read_vec_u24(tile_bytes, &mut cursor) else {
                    dropped += 1;
                    break;
                };
                if !skip_optional_extensions_and_fingerprints(tile_bytes, &mut cursor, false) {
                    dropped += 1;
                    break;
                }
                match X509Certificate::from_der(cert_der) {
                    Ok((_, cert)) => {
                        on_entry(
                            timestamp_ms,
                            CtEntryType::X509Entry,
                            None,
                            &cert.tbs_certificate,
                            cert_der,
                        );
                    }
                    Err(_) => {
                        dropped += 1;
                    }
                }
            }
            1 => {
                // precert_entry:
                //   opaque issuer_key_hash[32]
                //   opaque tbs_certificate (3-byte len + DER TBSCertificate)
                //   extensions (2-byte len + bytes)
                //   ASN.1Cert pre_certificate (3-byte len + DER)
                //   chain_fingerprints (2-byte len + N*32 bytes)
                let Some(issuer_slice) = read_exact_slice(tile_bytes, &mut cursor, 32) else {
                    dropped += 1;
                    break;
                };
                let mut issuer_key_hash = [0_u8; 32];
                issuer_key_hash.copy_from_slice(issuer_slice);

                let Some(tbs_der) = read_vec_u24(tile_bytes, &mut cursor) else {
                    dropped += 1;
                    break;
                };
                if !skip_optional_extensions_and_fingerprints(tile_bytes, &mut cursor, true) {
                    dropped += 1;
                    break;
                }
                match TbsCertificate::from_der(tbs_der) {
                    Ok((_, tbs)) => {
                        on_entry(
                            timestamp_ms,
                            CtEntryType::PrecertEntry,
                            Some(issuer_key_hash),
                            &tbs,
                            tbs_der,
                        );
                    }
                    Err(_) => {
                        dropped += 1;
                    }
                }
            }
            _ => {
                // Unknown entry type cannot be safely framed further in a packed tile.
                dropped += 1;
                break;
            }
        }
    }

    dropped
}

fn for_each_tbs_dns_name<F>(tbs: &TbsCertificate<'_>, mut cb: F)
where
    F: FnMut(&str),
{
    if let Ok(Some(san)) = tbs.subject_alternative_name() {
        for gn in &san.value.general_names {
            if let GeneralName::DNSName(dns) = gn {
                cb(dns);
            }
        }
    }
    for cn_attr in tbs.subject().iter_common_name() {
        if let Ok(cn) = cn_attr.as_str() {
            let trimmed = cn.trim();
            if trimmed.contains('.') && !trimmed.contains(' ') {
                cb(trimmed);
            }
        }
    }
}

fn skip_optional_extensions_and_fingerprints(
    data: &[u8],
    cursor: &mut usize,
    has_pre_certificate: bool,
) -> bool {
    // extensions: opaque<0..2^16-1>
    if read_vec_u16(data, cursor).is_none() {
        return false;
    }
    if has_pre_certificate {
        // pre_certificate: ASN.1Cert (3-byte length prefix) in C2SP static-ct-api data tiles.
        if read_vec_u24(data, cursor).is_none() {
            return false;
        }
    }
    // chain_fingerprints: 2-byte length prefix + multiple of 32 bytes.
    let Some(fps) = read_vec_u16(data, cursor) else {
        return false;
    };
    fps.len() % 32 == 0
}

fn extract_entry_from_tbs(
    timestamp_ms: u64,
    entry_type: CtEntryType,
    issuer_key_hash: Option<[u8; 32]>,
    tbs: &TbsCertificate<'_>,
    leaf_der: &[u8],
) -> ParsedCtEntry {
    let mut names = BTreeSet::new();
    if let Ok(Some(san)) = tbs.subject_alternative_name() {
        for gn in &san.value.general_names {
            if let GeneralName::DNSName(dns) = gn {
                let norm = dns.trim().trim_end_matches('.').to_ascii_lowercase();
                if !norm.is_empty() {
                    names.insert(norm);
                }
            }
        }
    }
    for cn_attr in tbs.subject().iter_common_name() {
        if let Ok(cn) = cn_attr.as_str() {
            let norm = cn.trim().trim_end_matches('.').to_ascii_lowercase();
            if norm.contains('.') && !norm.contains(' ') {
                names.insert(norm);
            }
        }
    }

    ParsedCtEntry {
        timestamp_ms,
        entry_type,
        issuer_key_hash,
        serial_hex: hex::encode(tbs.raw_serial()),
        subject: tbs.subject().to_string(),
        issuer: tbs.issuer().to_string(),
        dns_names: names.into_iter().collect(),
        leaf_blake3: blake3_hex(leaf_der),
    }
}

/// Checked encoder for a single C2SP Static CT `x509_entry` `TileLeaf`.
///
/// # Errors
/// Returns [`StageError::ExecutionFailed`] if `cert_der` exceeds 24-bit wire length (`16 MiB - 1`),
/// or if `extensions` or `chain_fingerprints` exceed 16-bit wire length (`65535` bytes).
pub fn try_encode_c2sp_x509_tile_leaf(
    timestamp_ms: u64,
    cert_der: &[u8],
    extensions: &[u8],
    chain_fingerprints: &[[u8; 32]],
) -> Result<Vec<u8>, StageError> {
    if cert_der.len() > MAX_U24_LEN {
        return Err(StageError::ExecutionFailed(
            "C2SP x509_entry certificate exceeds 24-bit wire length limit".into(),
        ));
    }
    if extensions.len() > usize::from(u16::MAX) {
        return Err(StageError::ExecutionFailed(
            "C2SP x509_entry extensions exceed 16-bit wire length limit".into(),
        ));
    }
    let fp_byte_len = chain_fingerprints
        .len()
        .checked_mul(32)
        .and_then(|n| u16::try_from(n).ok())
        .ok_or_else(|| {
            StageError::ExecutionFailed(
                "C2SP x509_entry chain_fingerprints exceed 16-bit wire length limit".into(),
            )
        })?;
    let mut out = Vec::with_capacity(
        8 + 2 + 3 + cert_der.len() + 2 + extensions.len() + 2 + usize::from(fp_byte_len),
    );
    out.extend_from_slice(&timestamp_ms.to_be_bytes());
    out.extend_from_slice(&0_u16.to_be_bytes());
    push_u24_vec_bounded(&mut out, cert_der);
    push_u16_vec_bounded(&mut out, extensions);
    out.extend_from_slice(&fp_byte_len.to_be_bytes());
    for fp in chain_fingerprints {
        out.extend_from_slice(fp);
    }
    Ok(out)
}

/// Checked encoder for a single C2SP Static CT `precert_entry` `TileLeaf`.
///
/// # Errors
/// Returns [`StageError::ExecutionFailed`] if `tbs_der` or `pre_certificate_der` exceeds
/// 24-bit wire length, or if `extensions` or `chain_fingerprints` exceed 16-bit wire length.
pub fn try_encode_c2sp_precert_tile_leaf(
    timestamp_ms: u64,
    issuer_key_hash: [u8; 32],
    tbs_der: &[u8],
    extensions: &[u8],
    pre_certificate_der: &[u8],
    chain_fingerprints: &[[u8; 32]],
) -> Result<Vec<u8>, StageError> {
    if tbs_der.len() > MAX_U24_LEN || pre_certificate_der.len() > MAX_U24_LEN {
        return Err(StageError::ExecutionFailed(
            "C2SP precert_entry DER payload exceeds 24-bit wire length limit".into(),
        ));
    }
    if extensions.len() > usize::from(u16::MAX) {
        return Err(StageError::ExecutionFailed(
            "C2SP precert_entry extensions exceed 16-bit wire length limit".into(),
        ));
    }
    let fp_byte_len = chain_fingerprints
        .len()
        .checked_mul(32)
        .and_then(|n| u16::try_from(n).ok())
        .ok_or_else(|| {
            StageError::ExecutionFailed(
                "C2SP precert_entry chain_fingerprints exceed 16-bit wire length limit".into(),
            )
        })?;
    let mut out = Vec::with_capacity(
        8 + 2
            + 32
            + 3
            + tbs_der.len()
            + 2
            + extensions.len()
            + 3
            + pre_certificate_der.len()
            + 2
            + usize::from(fp_byte_len),
    );
    out.extend_from_slice(&timestamp_ms.to_be_bytes());
    out.extend_from_slice(&1_u16.to_be_bytes());
    out.extend_from_slice(&issuer_key_hash);
    push_u24_vec_bounded(&mut out, tbs_der);
    push_u16_vec_bounded(&mut out, extensions);
    push_u24_vec_bounded(&mut out, pre_certificate_der);
    out.extend_from_slice(&fp_byte_len.to_be_bytes());
    for fp in chain_fingerprints {
        out.extend_from_slice(fp);
    }
    Ok(out)
}

/// Encodes a single C2SP Static CT `x509_entry` `TileLeaf` (useful for testing and offline replay).
///
/// For strict overflow rejection, prefer [`try_encode_c2sp_x509_tile_leaf`].
#[must_use]
pub fn encode_c2sp_x509_tile_leaf(
    timestamp_ms: u64,
    cert_der: &[u8],
    extensions: &[u8],
    chain_fingerprints: &[[u8; 32]],
) -> Vec<u8> {
    let cert_capped = &cert_der[..cert_der.len().min(MAX_U24_LEN)];
    let ext_capped = &extensions[..extensions.len().min(usize::from(u16::MAX))];
    let max_fps = usize::from(u16::MAX) / 32;
    let fps_capped = &chain_fingerprints[..chain_fingerprints.len().min(max_fps)];
    try_encode_c2sp_x509_tile_leaf(timestamp_ms, cert_capped, ext_capped, fps_capped)
        .unwrap_or_default()
}

/// Encodes a single C2SP Static CT `precert_entry` `TileLeaf` (useful for testing and offline replay).
///
/// For strict overflow rejection, prefer [`try_encode_c2sp_precert_tile_leaf`].
#[must_use]
pub fn encode_c2sp_precert_tile_leaf(
    timestamp_ms: u64,
    issuer_key_hash: [u8; 32],
    tbs_der: &[u8],
    extensions: &[u8],
    pre_certificate_der: &[u8],
    chain_fingerprints: &[[u8; 32]],
) -> Vec<u8> {
    let tbs_capped = &tbs_der[..tbs_der.len().min(MAX_U24_LEN)];
    let ext_capped = &extensions[..extensions.len().min(usize::from(u16::MAX))];
    let pre_capped = &pre_certificate_der[..pre_certificate_der.len().min(MAX_U24_LEN)];
    let max_fps = usize::from(u16::MAX) / 32;
    let fps_capped = &chain_fingerprints[..chain_fingerprints.len().min(max_fps)];
    try_encode_c2sp_precert_tile_leaf(
        timestamp_ms,
        issuer_key_hash,
        tbs_capped,
        ext_capped,
        pre_capped,
        fps_capped,
    )
    .unwrap_or_default()
}

fn push_u24_vec_bounded(out: &mut Vec<u8>, bytes: &[u8]) {
    let capped = &bytes[..bytes.len().min(MAX_U24_LEN)];
    let len = capped.len();
    out.push(((len >> 16) & 0xff) as u8);
    out.push(((len >> 8) & 0xff) as u8);
    out.push((len & 0xff) as u8);
    out.extend_from_slice(capped);
}

fn push_u16_vec_bounded(out: &mut Vec<u8>, bytes: &[u8]) {
    let capped = &bytes[..bytes.len().min(usize::from(u16::MAX))];
    let len = capped.len() as u16;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(capped);
}

fn read_u64_be(data: &[u8], cursor: &mut usize) -> Option<u64> {
    let slice = read_exact_slice(data, cursor, 8)?;
    let mut arr = [0_u8; 8];
    arr.copy_from_slice(slice);
    Some(u64::from_be_bytes(arr))
}

fn read_u16_be(data: &[u8], cursor: &mut usize) -> Option<u16> {
    let slice = read_exact_slice(data, cursor, 2)?;
    Some(u16::from_be_bytes([slice[0], slice[1]]))
}

fn read_vec_u16<'a>(data: &'a [u8], cursor: &mut usize) -> Option<&'a [u8]> {
    let len = usize::from(read_u16_be(data, cursor)?);
    read_exact_slice(data, cursor, len)
}

fn read_vec_u24<'a>(data: &'a [u8], cursor: &mut usize) -> Option<&'a [u8]> {
    let b = read_exact_slice(data, cursor, 3)?;
    let len = (usize::from(b[0]) << 16) | (usize::from(b[1]) << 8) | usize::from(b[2]);
    read_exact_slice(data, cursor, len)
}

fn read_exact_slice<'a>(data: &'a [u8], cursor: &mut usize, len: usize) -> Option<&'a [u8]> {
    let end = cursor.checked_add(len)?;
    if end > data.len() {
        return None;
    }
    let slice = &data[*cursor..end];
    *cursor = end;
    Some(slice)
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::net::IpAddr;

    use flate2::write::GzEncoder;
    use flate2::Compression;
    use lodestone_core::{ScopeDecision, ScopeDenyReason};

    use super::*;

    fn der_tlv(tag: u8, content: &[u8]) -> Vec<u8> {
        let mut out = vec![tag];
        let len = content.len();
        if len < 0x80 {
            out.push(len as u8);
        } else if len <= 0xff {
            out.push(0x81);
            out.push(len as u8);
        } else {
            out.push(0x82);
            out.push((len >> 8) as u8);
            out.push((len & 0xff) as u8);
        }
        out.extend_from_slice(content);
        out
    }

    fn der_name_cn(cn: &str) -> Vec<u8> {
        // OID 2.5.4.3 (commonName): 06 03 55 04 03
        let oid_cn = der_tlv(0x06, &[0x55, 0x04, 0x03]);
        let val = der_tlv(0x0C, cn.as_bytes());
        let mut atv = Vec::new();
        atv.extend_from_slice(&oid_cn);
        atv.extend_from_slice(&val);
        let rdn = der_tlv(0x31, &der_tlv(0x30, &atv));
        der_tlv(0x30, &rdn)
    }

    fn build_valid_tbs_der(serial: &[u8], cn: &str, sans: &[&str]) -> Vec<u8> {
        let mut tbs = Vec::new();
        // version [0] EXPLICIT INTEGER 2 (v3)
        tbs.extend_from_slice(&der_tlv(0xA0, &der_tlv(0x02, &[0x02])));
        // serialNumber
        tbs.extend_from_slice(&der_tlv(0x02, serial));
        // signature AlgorithmIdentifier (sha256WithRSAEncryption + NULL)
        let sha256_rsa = [
            0x30, 0x0D, 0x06, 0x09, 0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x0B, 0x05,
            0x00,
        ];
        tbs.extend_from_slice(&sha256_rsa);
        // issuer
        tbs.extend_from_slice(&der_name_cn("Lodestone Test CA"));
        // validity
        let mut validity_inner = Vec::new();
        validity_inner.extend_from_slice(&der_tlv(0x17, b"260101000000Z"));
        validity_inner.extend_from_slice(&der_tlv(0x17, b"270101000000Z"));
        tbs.extend_from_slice(&der_tlv(0x30, &validity_inner));
        // subject
        tbs.extend_from_slice(&der_name_cn(cn));
        // subjectPublicKeyInfo (rsaEncryption + dummy bitstring)
        let rsa_alg = [
            0x30, 0x0D, 0x06, 0x09, 0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x01, 0x05,
            0x00,
        ];
        let mut spki_inner = Vec::new();
        spki_inner.extend_from_slice(&rsa_alg);
        spki_inner.extend_from_slice(&der_tlv(0x03, &[0x00, 0x30, 0x03, 0x02, 0x01, 0x01]));
        tbs.extend_from_slice(&der_tlv(0x30, &spki_inner));

        // [3] EXPLICIT Extensions { SAN (2.5.29.17) }
        if !sans.is_empty() {
            let mut gen_names = Vec::new();
            for s in sans {
                // GeneralName::DNSName is [2] IMPLICIT IA5String => tag 0x82
                gen_names.extend_from_slice(&der_tlv(0x82, s.as_bytes()));
            }
            let san_seq = der_tlv(0x30, &gen_names);
            let mut ext_inner = Vec::new();
            // OID 2.5.29.17 => 55 1D 11
            ext_inner.extend_from_slice(&der_tlv(0x06, &[0x55, 0x1D, 0x11]));
            ext_inner.extend_from_slice(&der_tlv(0x04, &san_seq));
            let ext = der_tlv(0x30, &ext_inner);
            let exts = der_tlv(0x30, &ext);
            tbs.extend_from_slice(&der_tlv(0xA3, &exts));
        }

        der_tlv(0x30, &tbs)
    }

    fn wrap_tbs_as_x509_cert_der(tbs_der: &[u8]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(tbs_der);
        let sha256_rsa = [
            0x30, 0x0D, 0x06, 0x09, 0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x0B, 0x05,
            0x00,
        ];
        body.extend_from_slice(&sha256_rsa);
        body.extend_from_slice(&der_tlv(0x03, &[0x00, 0xDE, 0xAD, 0xBE, 0xEF]));
        der_tlv(0x30, &body)
    }

    struct WildcardScope {
        suffix: String,
        excluded: String,
    }

    impl ScopeEvaluator for WildcardScope {
        fn evaluate(&self, candidate: &ScopeCandidate, _action: ScopeAction) -> ScopeDecision {
            let ScopeCandidate::Host { host } = candidate else {
                return ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                };
            };
            if host == &self.excluded {
                return ScopeDecision::Deny {
                    reason: ScopeDenyReason::ExplicitlyExcluded {
                        rule_id: "ex-1".into(),
                    },
                };
            }
            if host == &self.suffix || host.ends_with(&format!(".{}", self.suffix)) {
                ScopeDecision::Allow {
                    program_id: "h1:acme".into(),
                    rule_id: "inc-1".into(),
                    eligible_for_bounty: true,
                }
            } else {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                }
            }
        }
        fn evaluate_ip(&self, _ip: IpAddr, _action: ScopeAction) -> ScopeDecision {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::NotInScope,
            }
        }
        fn evaluate_cname_chain(&self, _cnames: &[String], _action: ScopeAction) -> ScopeDecision {
            ScopeDecision::Allow {
                program_id: "h1:acme".into(),
                rule_id: "inc-1".into(),
                eligible_for_bounty: true,
            }
        }
    }

    #[test]
    fn static_ct_monitor_dispatches_precert_tbs_and_x509_entries_from_gzip_tile() {
        // Entry 1: x509_entry (entry_type == 0) with full X509Certificate DER
        let tbs1 = build_valid_tbs_der(
            &[0x01, 0x02],
            "api.acme.example",
            &["api.acme.example", "other.unrelated.test"],
        );
        let x509_der = wrap_tbs_as_x509_cert_der(&tbs1);

        // Entry 2: precert_entry (entry_type == 1) with raw TBSCertificate DER
        let precert_tbs_der = build_valid_tbs_der(
            &[0x03, 0x04],
            "staging.acme.example",
            &["*.staging.acme.example", "excluded.acme.example"],
        );
        // Confirm raw TBSCertificate is NOT a full X509Certificate (proving dispatch matters!).
        assert!(X509Certificate::from_der(&precert_tbs_der).is_err());
        assert!(TbsCertificate::from_der(&precert_tbs_der).is_ok());

        let mut raw_tile = Vec::new();
        raw_tile.extend_from_slice(&encode_c2sp_x509_tile_leaf(
            1_760_000_000_000,
            &x509_der,
            &[],
            &[[0xAA; 32]],
        ));
        raw_tile.extend_from_slice(&encode_c2sp_precert_tile_leaf(
            1_760_000_001_000,
            [0xBB; 32],
            &precert_tbs_der,
            &[0x00, 0x01],
            &wrap_tbs_as_x509_cert_der(&precert_tbs_der),
            &[[0xCC; 32]],
        ));

        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&raw_tile).expect("gzip write");
        let gzipped_tile = encoder.finish().expect("gzip finish");

        let mut trie = DomainSuffixTrie::new();
        trie.insert_wildcard("acme.example", true);

        let monitor = StaticCtMonitor::new("h1:acme", trie);
        let scope = WildcardScope {
            suffix: "acme.example".into(),
            excluded: "excluded.acme.example".into(),
        };

        let report = monitor.scan_gzip_tile(&gzipped_tile, &scope).expect("scan");
        assert_eq!(report.entries_parsed, 2);
        assert_eq!(report.x509_entries, 1);
        assert_eq!(report.precert_entries, 1);
        assert_eq!(report.parse_drop_count, 0);

        // Matched: api.acme.example (x509) and staging.acme.example (precert).
        // Excluded: excluded.acme.example (blocked by ScopeEvaluator), other.unrelated.test (blocked by trie).
        assert_eq!(report.matches.len(), 2);
        assert_eq!(report.deltas.len(), 2);
        assert!(report
            .deltas
            .iter()
            .all(|d| d.kind == DeltaEventKind::CertNewlyMinted));

        let hosts: BTreeSet<&str> = report
            .matches
            .iter()
            .map(|m| m.matched_host.as_str())
            .collect();
        assert!(hosts.contains("api.acme.example"));
        assert!(hosts.contains("staging.acme.example"));
        assert!(!hosts.contains("excluded.acme.example"));
        assert!(!hosts.contains("other.unrelated.test"));

        let precert_match = report
            .matches
            .iter()
            .find(|m| m.matched_host == "staging.acme.example")
            .expect("precert match");
        assert_eq!(precert_match.entry.entry_type, CtEntryType::PrecertEntry);
        assert_eq!(precert_match.entry.issuer_key_hash, Some([0xBB; 32]));
    }

    #[tokio::test]
    async fn static_ct_rejects_gzip_bomb_and_fetches_via_feed_http_client() {
        // 1. Gzip bomb exceeding small safety cap must fail closed.
        let mut enc = GzEncoder::new(Vec::new(), Compression::best());
        enc.write_all(&vec![0_u8; 64 * 1024]).expect("write");
        let bomb_gz = enc.finish().expect("finish");
        assert!(decompress_gzip_capped(&bomb_gz, 4096).is_err());

        // 2. Live loopback fetch through FeedHttpClient (allow_loopback_sim = true).
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let tbs = build_valid_tbs_der(&[0x09], "ct-live.acme.example", &["ct-live.acme.example"]);
        let leaf = encode_c2sp_precert_tile_leaf(
            1_760_000_005_000,
            [0x11; 32],
            &tbs,
            &[],
            &wrap_tbs_as_x509_cert_der(&tbs),
            &[],
        );
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(&leaf).expect("write");
        let body_gz = gz.finish().expect("finish");

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let body_clone = body_gz.clone();
        let server = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut req_buf = [0_u8; 1024];
                let _ = sock.read(&mut req_buf).await;
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body_clone.len()
                );
                let _ = sock.write_all(head.as_bytes()).await;
                let _ = sock.write_all(&body_clone).await;
            }
        });

        let feed_client = lodestone_core::build_feed_http_client(
            ["127.0.0.1"],
            std::time::Duration::from_secs(5),
            "lodestone-ct-test/0.1",
            true,
        )
        .expect("feed client");
        let mut trie = DomainSuffixTrie::new();
        trie.insert_wildcard("acme.example", false);
        let monitor = StaticCtMonitor::new("h1:acme", trie);
        let scope = WildcardScope {
            suffix: "acme.example".into(),
            excluded: "excluded.acme.example".into(),
        };

        let url = format!("http://127.0.0.1:{port}/tile/data/000");
        let report = monitor
            .fetch_and_scan_gzip_tile(&feed_client, &url, &scope)
            .await
            .expect("fetch and scan");
        assert_eq!(report.precert_entries, 1);
        assert_eq!(report.matches.len(), 1);
        assert_eq!(report.matches[0].matched_host, "ct-live.acme.example");
        server.await.expect("server");

        // 3. Oversized compressed HTTP body MUST be rejected during streaming without unbounded buffering.
        let cap_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let cap_port = cap_listener.local_addr().expect("addr").port();
        let cap_server = tokio::spawn(async move {
            if let Ok((mut sock, _)) = cap_listener.accept().await {
                let mut req_buf = [0_u8; 1024];
                let _ = sock.read(&mut req_buf).await;
                let oversized = vec![b'Z'; 8192];
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    oversized.len()
                );
                let _ = sock.write_all(head.as_bytes()).await;
                let _ = sock.write_all(&oversized).await;
            }
        });
        let tight_monitor = StaticCtMonitor::new("h1:acme", DomainSuffixTrie::new())
            .with_max_decompressed_bytes(2048);
        let cap_url = format!("http://127.0.0.1:{cap_port}/tile/data/oversized");
        let cap_res = tight_monitor
            .fetch_and_scan_gzip_tile(&feed_client, &cap_url, &scope)
            .await;
        assert!(matches!(cap_res, Err(StageError::ExecutionFailed(_))));
        cap_server.await.expect("cap server");

        // 4. Oversized chunked HTTP stream (without Content-Length) MUST also fail closed.
        let chunk_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let chunk_port = chunk_listener.local_addr().expect("addr").port();
        let chunk_server = tokio::spawn(async move {
            if let Ok((mut sock, _)) = chunk_listener.accept().await {
                let mut req_buf = [0_u8; 1024];
                let _ = sock.read(&mut req_buf).await;
                let head =
                    "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                let _ = sock.write_all(head.as_bytes()).await;
                let block = vec![b'Y'; 1500];
                let chunk_hdr = format!("{:x}\r\n", block.len());
                for _ in 0..3 {
                    let _ = sock.write_all(chunk_hdr.as_bytes()).await;
                    let _ = sock.write_all(&block).await;
                    let _ = sock.write_all(b"\r\n").await;
                }
                let _ = sock.write_all(b"0\r\n\r\n").await;
            }
        });
        let chunk_url = format!("http://127.0.0.1:{chunk_port}/tile/data/chunked-oversized");
        let chunk_res = tight_monitor
            .fetch_and_scan_gzip_tile(&feed_client, &chunk_url, &scope)
            .await;
        assert!(matches!(chunk_res, Err(StageError::ExecutionFailed(_))));
        chunk_server.await.expect("chunk server");
    }

    #[test]
    fn domain_suffix_trie_rejects_double_wildcard_and_matches_case_insensitively() {
        let mut trie = DomainSuffixTrie::new();
        trie.insert_wildcard("acme.example", false);
        trie.insert_apex("exact.other.test");
        // Double wildcard on insert must be ignored.
        trie.insert_wildcard("*.*.evil.example", true);

        assert!(trie.matches("API.ACME.EXAMPLE."));
        assert!(trie.matches("sub.api.acme.example"));
        assert!(!trie.matches("acme.example"));
        assert!(trie.matches("*.acme.example"));
        assert!(trie.matches_wildcard("acme.example"));
        assert!(!trie.matches("*.*.acme.example"));
        assert!(!trie.matches("sub.evil.example"));
        assert!(trie.matches("EXACT.OTHER.TEST"));
        assert!(!trie.matches("sub.exact.other.test"));
    }

    #[test]
    fn static_ct_matches_wildcard_san_when_include_apex_false_and_reads_multi_member_gzip() {
        struct SubdomainOnlyScope {
            suffix: String,
            excluded: String,
        }
        impl ScopeEvaluator for SubdomainOnlyScope {
            fn evaluate(&self, candidate: &ScopeCandidate, _action: ScopeAction) -> ScopeDecision {
                let ScopeCandidate::Host { host } = candidate else {
                    return ScopeDecision::Deny {
                        reason: ScopeDenyReason::NotInScope,
                    };
                };
                if host == &self.excluded || host.ends_with(&format!(".{}", self.excluded)) {
                    return ScopeDecision::Deny {
                        reason: ScopeDenyReason::ExplicitlyExcluded {
                            rule_id: "ex".into(),
                        },
                    };
                }
                // Deliberately DOES NOT allow bare apex `acme.example` (`include_apex == false`)!
                if host.ends_with(&format!(".{}", self.suffix)) {
                    ScopeDecision::Allow {
                        program_id: "h1:acme".into(),
                        rule_id: "wild".into(),
                        eligible_for_bounty: true,
                    }
                } else {
                    ScopeDecision::Deny {
                        reason: ScopeDenyReason::NotInScope,
                    }
                }
            }
            fn evaluate_ip(&self, _ip: IpAddr, _action: ScopeAction) -> ScopeDecision {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                }
            }
            fn evaluate_cname_chain(
                &self,
                _cnames: &[String],
                _action: ScopeAction,
            ) -> ScopeDecision {
                ScopeDecision::Allow {
                    program_id: "h1:acme".into(),
                    rule_id: "wild".into(),
                    eligible_for_bounty: true,
                }
            }
        }

        let tbs_wild = build_valid_tbs_der(
            &[0x10],
            "*.acme.example",
            &[
                "*.acme.example",
                "*.*.acme.example",
                "*.excluded.acme.example",
            ],
        );
        let leaf1 = encode_c2sp_x509_tile_leaf(
            1_760_000_010_000,
            &wrap_tbs_as_x509_cert_der(&tbs_wild),
            &[],
            &[],
        );
        let tbs_sub = build_valid_tbs_der(&[0x11], "edge.acme.example", &["edge.acme.example"]);
        let leaf2 = encode_c2sp_precert_tile_leaf(
            1_760_000_011_000,
            [0x22; 32],
            &tbs_sub,
            &[],
            &wrap_tbs_as_x509_cert_der(&tbs_sub),
            &[],
        );

        // Concatenate TWO separate gzip members (RFC 1952 multi-member gzip tile).
        let mut gz1 = GzEncoder::new(Vec::new(), Compression::default());
        gz1.write_all(&leaf1).expect("gz1");
        let mut multi_gz = gz1.finish().expect("finish1");
        let mut gz2 = GzEncoder::new(Vec::new(), Compression::default());
        gz2.write_all(&leaf2).expect("gz2");
        multi_gz.extend_from_slice(&gz2.finish().expect("finish2"));

        let mut trie = DomainSuffixTrie::new();
        trie.insert_wildcard("acme.example", false);
        let monitor = StaticCtMonitor::new("h1:acme", trie);
        let scope = SubdomainOnlyScope {
            suffix: "acme.example".into(),
            excluded: "excluded.acme.example".into(),
        };

        let report = monitor
            .scan_gzip_tile(&multi_gz, &scope)
            .expect("multi-member scan");
        assert_eq!(report.entries_parsed, 2);
        assert_eq!(report.x509_entries, 1);
        assert_eq!(report.precert_entries, 1);
        assert_eq!(report.matches.len(), 2);
        assert!(report
            .matches
            .iter()
            .any(|m| m.matched_host == "acme.example" && m.is_wildcard_san));
        assert!(report
            .matches
            .iter()
            .any(|m| m.matched_host == "edge.acme.example" && !m.is_wildcard_san));
        assert!(!report
            .matches
            .iter()
            .any(|m| m.matched_host.contains("excluded") || m.matched_host.contains('*')));
    }

    #[test]
    fn static_ct_handles_corrupt_tiles_malformed_x509_and_checked_encoder_overflow() {
        // 1. Corrupt gzip stream fails closed.
        assert!(decompress_gzip_capped(b"not-a-gzip-stream", 4096).is_err());

        // 2. Truncated header / unknown entry_type / invalid X.509 DER all drop safely.
        let (e_trunc, d_trunc) = parse_c2sp_tile_entries(&[0_u8; 5]);
        assert!(e_trunc.is_empty());
        assert_eq!(d_trunc, 1);

        let mut bad_type = Vec::new();
        bad_type.extend_from_slice(&1_u64.to_be_bytes());
        bad_type.extend_from_slice(&99_u16.to_be_bytes());
        let (e_unk, d_unk) = parse_c2sp_tile_entries(&bad_type);
        assert!(e_unk.is_empty());
        assert_eq!(d_unk, 1);

        let bad_der_leaf =
            encode_c2sp_x509_tile_leaf(1_760_000_020_000, b"NOT_VALID_DER", &[], &[]);
        let (e_der, d_der) = parse_c2sp_tile_entries(&bad_der_leaf);
        assert!(e_der.is_empty());
        assert_eq!(d_der, 1);

        // 3. Checked C2SP encoders reject wire length overflows instead of silently truncating.
        let huge_ext = vec![0_u8; usize::from(u16::MAX) + 1];
        assert!(try_encode_c2sp_x509_tile_leaf(1, &[], &huge_ext, &[]).is_err());
        assert!(try_encode_c2sp_precert_tile_leaf(1, [0; 32], &[], &huge_ext, &[], &[]).is_err());
        let too_many_fps = vec![[0_u8; 32]; 2049];
        assert!(try_encode_c2sp_x509_tile_leaf(1, &[], &[], &too_many_fps).is_err());
    }

    #[test]
    fn static_ct_skips_hard_blocked_sans_dedups_cn_san_and_drops_misaligned_fingerprints() {
        let tbs = build_valid_tbs_der(
            &[0x42],
            "api.acme.example",
            &[
                "api.acme.example",
                "localhost",
                "169.254.169.254",
                "metadata.google.internal",
            ],
        );
        let leaf = encode_c2sp_x509_tile_leaf(
            1_760_000_030_000,
            &wrap_tbs_as_x509_cert_der(&tbs),
            &[],
            &[],
        );
        let mut trie = DomainSuffixTrie::new();
        trie.insert_wildcard("acme.example", true);
        let monitor = StaticCtMonitor::new("h1:acme", trie);
        let scope = WildcardScope {
            suffix: "acme.example".into(),
            excluded: "excluded.acme.example".into(),
        };

        let report = monitor.scan_raw_tile(&leaf, &scope);
        assert_eq!(report.matches.len(), 1);
        assert_eq!(report.matches[0].matched_host, "api.acme.example");

        // Empty tile returns clean zero counts.
        let empty = monitor.scan_raw_tile(&[], &scope);
        assert_eq!(empty.entries_parsed, 0);
        assert_eq!(empty.parse_drop_count, 0);

        // Misaligned chain_fingerprints length (5 bytes, not multiple of 32) drops cleanly.
        let mut bad_fp = Vec::new();
        bad_fp.extend_from_slice(&1_u64.to_be_bytes());
        bad_fp.extend_from_slice(&0_u16.to_be_bytes());
        push_u24_vec_bounded(&mut bad_fp, &wrap_tbs_as_x509_cert_der(&tbs));
        push_u16_vec_bounded(&mut bad_fp, &[]);
        push_u16_vec_bounded(&mut bad_fp, &[1, 2, 3, 4, 5]);
        let (parsed_bad, dropped_bad) = parse_c2sp_tile_entries(&bad_fp);
        assert!(parsed_bad.is_empty());
        assert_eq!(dropped_bad, 1);

        // Valid parse_c2sp_tile_entries covering BOTH x509_entry (0) and precert_entry (1)
        // via checked encoders (exercising parse_c2sp_tile_entries closure + try_encode_* Ok paths).
        let x509_checked = try_encode_c2sp_x509_tile_leaf(
            1_760_000_040_000,
            &wrap_tbs_as_x509_cert_der(&tbs),
            b"ext",
            &[[0x11_u8; 32]],
        )
        .expect("x509 encode");
        let precert_checked = try_encode_c2sp_precert_tile_leaf(
            1_760_000_041_000,
            [0x22_u8; 32],
            &tbs,
            b"ext",
            &wrap_tbs_as_x509_cert_der(&tbs),
            &[[0x33_u8; 32]],
        )
        .expect("precert encode");
        let mut combined_tile = Vec::new();
        combined_tile.extend_from_slice(&x509_checked);
        combined_tile.extend_from_slice(&precert_checked);
        let (parsed_ok, dropped_ok) = parse_c2sp_tile_entries(&combined_tile);
        assert_eq!(dropped_ok, 0);
        assert_eq!(parsed_ok.len(), 2);
        assert_eq!(parsed_ok[0].entry_type, CtEntryType::X509Entry);
        assert_eq!(parsed_ok[1].entry_type, CtEntryType::PrecertEntry);
        assert_eq!(parsed_ok[1].issuer_key_hash, Some([0x22_u8; 32]));
        assert!(parsed_ok[0]
            .dns_names
            .contains(&"api.acme.example".to_owned()));

        // Checked precert chain_fingerprints overflow + delta conversion + max_decompressed_bytes builder.
        let too_many_fps = vec![[0_u8; 32]; 2049];
        assert!(
            try_encode_c2sp_precert_tile_leaf(1, [0; 32], &[], &[], &[], &too_many_fps).is_err()
        );
        let custom_mon = StaticCtMonitor::new("h1:acme", DomainSuffixTrie::new())
            .with_max_decompressed_bytes(1024);
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        std::io::Write::write_all(&mut gz, &vec![b'A'; 4096]).expect("write bomb");
        let bomb_bytes = gz.finish().expect("finish bomb");
        assert!(custom_mon.scan_gzip_tile(&bomb_bytes, &scope).is_err());
        assert_eq!(report.deltas.len(), 1);
        assert_eq!(report.deltas[0].kind, DeltaEventKind::CertNewlyMinted);

        // DomainSuffixTrie sibling branches & reversed label ordering (`a.b.acme.example` vs `b.acme.example` vs `c.acme.example`).
        let mut multi_trie = DomainSuffixTrie::new();
        multi_trie.insert_apex("z.acme.example");
        multi_trie.insert_apex("a.acme.example");
        multi_trie.insert_apex("m.acme.example");
        multi_trie.insert_apex("sub.a.acme.example");
        assert!(multi_trie.matches("a.acme.example"));
        assert!(multi_trie.matches("sub.a.acme.example"));
        assert!(multi_trie.matches("m.acme.example"));
        assert!(!multi_trie.matches("other.acme.example"));

        // Truncated x509 / precert wire streams & invalid precert TBS DER drop cleanly.
        let mut trunc_x509 = Vec::new();
        trunc_x509.extend_from_slice(&1_u64.to_be_bytes());
        trunc_x509.extend_from_slice(&0_u16.to_be_bytes());
        push_u24_vec_bounded(&mut trunc_x509, b"short");
        // Missing extensions/fingerprints
        assert_eq!(parse_c2sp_tile_entries(&trunc_x509).1, 1);

        let mut trunc_precert = Vec::new();
        trunc_precert.extend_from_slice(&1_u64.to_be_bytes());
        trunc_precert.extend_from_slice(&1_u16.to_be_bytes());
        trunc_precert.extend_from_slice(&[0_u8; 10]); // truncated issuer_key_hash (< 32)
        assert_eq!(parse_c2sp_tile_entries(&trunc_precert).1, 1);

        let mut bad_precert_tbs = Vec::new();
        bad_precert_tbs.extend_from_slice(&1_u64.to_be_bytes());
        bad_precert_tbs.extend_from_slice(&1_u16.to_be_bytes());
        bad_precert_tbs.extend_from_slice(&[0xaa_u8; 32]);
        push_u24_vec_bounded(&mut bad_precert_tbs, b"NOT_VALID_TBS_DER");
        push_u16_vec_bounded(&mut bad_precert_tbs, &[]);
        push_u24_vec_bounded(&mut bad_precert_tbs, b"pre");
        push_u16_vec_bounded(&mut bad_precert_tbs, &[]);
        assert_eq!(parse_c2sp_tile_entries(&bad_precert_tbs).1, 1);

        // 24-bit wire length overflow checks on BOTH x509 and precert checked encoders.
        let over_u24 = vec![0_u8; MAX_U24_LEN + 1];
        assert!(try_encode_c2sp_x509_tile_leaf(1, &over_u24, &[], &[]).is_err());
        assert!(try_encode_c2sp_precert_tile_leaf(1, [0; 32], &over_u24, &[], &[], &[]).is_err());
    }

    proptest::proptest! {
        #[test]
        fn prop_parse_c2sp_tile_and_gzip_never_panic_on_arbitrary_bytes(
            raw in proptest::collection::vec(proptest::num::u8::ANY, 0..256),
        ) {
            let (entries, _drops) = parse_c2sp_tile_entries(&raw);
            proptest::prop_assert!(entries.len() <= raw.len());
            let _ = decompress_gzip_capped(&raw, 4096);
        }

        #[test]
        fn prop_domain_suffix_trie_wildcard_and_apex_soundness(
            label in "[a-z0-9]{1,12}",
            sub in "[a-z0-9]{1,12}",
            include_apex in proptest::bool::ANY,
        ) {
            let domain = format!("{label}.example");
            let child = format!("{sub}.{domain}");
            let mut trie = DomainSuffixTrie::new();
            trie.insert_wildcard(&domain, include_apex);
            proptest::prop_assert!(trie.matches(&child));
            proptest::prop_assert_eq!(trie.matches(&domain), include_apex);
            let unrelated = format!("not-{domain}");
            proptest::prop_assert!(!trie.matches(&unrelated));
        }
    }
}
