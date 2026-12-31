//! Anti-storm finding deduplication (`FindingStormBreaker`), canonical `finding_key`
//! synthesis, per-host and per-(program, rule) volume caps (`#14 §6`), and cross-rescan
//! resolution/reopen lifecycle tracking.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::net::Ipv6Addr;

use lodestone_core::{canonical_finding_key, Finding, FindingStatus};
use reqwest::Url;
use serde::{Deserialize, Serialize};

/// Default maximum unique findings accepted per host before storm suppression (`#14 §6`).
pub const DEFAULT_MAX_FINDINGS_PER_HOST: usize = 50;

/// Default maximum unique findings accepted per `(program_id, rule_id)` before storm suppression (`#14 §6`).
pub const DEFAULT_MAX_FINDINGS_PER_PROGRAM_PER_RULE: usize = 25;

/// Default global cross-host cap on retained deduplication records inside [`FindingStormBreaker`].
pub const DEFAULT_MAX_TOTAL_RECORDS: usize = 50_000;

/// Configuration for [`FindingStormBreaker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StormBreakerConfig {
    /// Hard cap on unique active findings per canonical host (default `50`).
    pub max_findings_per_host: usize,
    /// Hard cap on unique active findings per `(program_id, rule_id)` pair (default `25`).
    pub max_findings_per_program_per_rule: usize,
}

impl Default for StormBreakerConfig {
    fn default() -> Self {
        Self {
            max_findings_per_host: DEFAULT_MAX_FINDINGS_PER_HOST,
            max_findings_per_program_per_rule: DEFAULT_MAX_FINDINGS_PER_PROGRAM_PER_RULE,
        }
    }
}

/// Cross-rescan lifecycle state for a deduplicated finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RescanFindingState {
    /// Finding is currently active and observed in the latest scan.
    Active,
    /// Finding was previously active and did not appear in a subsequent rescan (marked fixed).
    Resolved,
    /// Finding was previously resolved and reappeared in a later rescan (regression).
    Reopened,
    /// Finding was suppressed by a storm-breaker ceiling.
    Suppressed,
}

/// Reason why a new candidate finding was suppressed by [`FindingStormBreaker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cap_kind", rename_all = "snake_case")]
pub enum StormCapReason {
    /// The canonical host reached `max_findings_per_host`.
    HostLimitExceeded {
        /// Canonical host that hit the cap.
        host: String,
        /// Configured host ceiling.
        limit: usize,
    },
    /// The `(program_id, rule_id)` pair reached `max_findings_per_program_per_rule`.
    ProgramRuleLimitExceeded {
        /// Owning program identifier.
        program_id: String,
        /// Rule identifier that triggered the storm cap.
        rule_id: String,
        /// Configured `(program_id, rule_id)` ceiling.
        limit: usize,
    },
}

/// Verdict returned by [`FindingStormBreaker::ingest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum DedupeOutcome {
    /// First time seeing this canonical `finding_key`; accepted under all storm caps.
    AcceptedNew {
        /// Deterministic canonical `finding_key`.
        finding_key: String,
    },
    /// Previously seen active/reopened/suppressed finding collapsed deterministically.
    Duplicate {
        /// Deterministic canonical `finding_key`.
        finding_key: String,
        /// Total times this `finding_key` has been observed.
        seen_count: u64,
        /// True if the original record is currently suppressed as storm noise.
        suppressed: bool,
    },
    /// Previously resolved finding reappeared on a subsequent rescan.
    Reopened {
        /// Deterministic canonical `finding_key`.
        finding_key: String,
        /// Total number of times this finding has reopened after resolution.
        reopen_count: u32,
        /// UNIX timestamp (seconds) when the finding was last marked resolved.
        prior_resolved_unix: i64,
    },
    /// Finding suppressed as honeypot/catch-all storm noise after exceeding hard caps.
    SuppressedStorm {
        /// Deterministic canonical `finding_key`.
        finding_key: String,
        /// Specific ceiling that triggered suppression.
        reason: StormCapReason,
    },
}

/// Persisted/in-memory tracking entry for a single deduplicated finding key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DedupeRecord {
    /// Deterministic canonical `finding_key`.
    pub finding_key: String,
    /// Owning program identifier.
    pub program_id: String,
    /// Canonical host identifier used for per-host storm accounting.
    pub host: String,
    /// Normalized lowercase rule identifier.
    pub rule_id: String,
    /// Latest recorded finding status.
    pub status: FindingStatus,
    /// Cross-rescan active/resolved/reopened/suppressed state.
    pub rescan_state: RescanFindingState,
    /// UNIX timestamp (seconds) first observed.
    pub first_seen_unix: i64,
    /// UNIX timestamp (seconds) most recently observed.
    pub last_seen_unix: i64,
    /// Total observation count across scans.
    pub seen_count: u64,
    /// Number of times this finding transitioned from `Resolved` back to `Reopened`.
    pub reopen_count: u32,
    /// Last UNIX timestamp (seconds) when marked resolved, if any.
    pub last_resolved_unix: Option<i64>,
}

/// Aggregate counters maintained by [`FindingStormBreaker`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StormBreakerStats {
    /// Total brand-new findings accepted.
    pub accepted_new: u64,
    /// Total duplicate observations collapsed.
    pub duplicates_collapsed: u64,
    /// Total previously resolved findings reopened on rescan.
    pub reopened: u64,
    /// Total findings suppressed due to per-host cap (`50`).
    pub suppressed_host_cap: u64,
    /// Total findings suppressed due to per-`(program, rule)` cap (`25`).
    pub suppressed_program_rule_cap: u64,
}

/// Canonicalizes a target URL or asset identifier with query parameters, fragments, and
/// userinfo stripped so query-parameter noise cannot explode finding keys.
#[must_use]
pub fn canonicalize_url_no_query(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Ok(parsed) = Url::parse(trimmed) {
        let scheme = parsed.scheme();
        if matches!(scheme, "http" | "https") {
            let host = parsed
                .host_str()
                .unwrap_or_default()
                .trim_end_matches('.')
                .to_ascii_lowercase();
            let port_suffix = match (scheme, parsed.port()) {
                ("http", Some(80)) | ("https", Some(443)) | (_, None) => String::new(),
                (_, Some(p)) => format!(":{p}"),
            };
            let raw_path = parsed.path();
            let trimmed_path = raw_path.trim_end_matches('/');
            let norm_path = if trimmed_path.is_empty() {
                "/"
            } else {
                trimmed_path
            };
            return format!("{scheme}://{host}{port_suffix}{norm_path}");
        }
    }

    let without_frag = trimmed.split('#').next().unwrap_or(trimmed);
    let without_query = without_frag.split('?').next().unwrap_or(without_frag);
    let norm = without_query.trim().to_ascii_lowercase();
    if norm.len() > 1 {
        let trimmed_path = norm.trim_end_matches('/');
        if trimmed_path.is_empty() {
            "/".to_owned()
        } else {
            trimmed_path.to_owned()
        }
    } else {
        norm
    }
}

fn normalize_host_str(host: &str) -> String {
    let unbracketed = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    if let Ok(v6) = unbracketed.parse::<Ipv6Addr>() {
        return v6.to_string();
    }
    unbracketed.trim_end_matches('.').to_ascii_lowercase()
}

fn strip_http_scheme_ascii_case_insensitive(s: &str) -> Option<&str> {
    for prefix in ["https://", "http://"] {
        if let Some(head) = s.get(..prefix.len()) {
            if head.eq_ignore_ascii_case(prefix) {
                return s.get(prefix.len()..);
            }
        }
    }
    None
}

/// Extracts the canonical host key used for per-host storm accounting.
///
/// IPv6 addresses (whether bracketed in a URL, bracketed with a port, or bare) are normalized
/// to their canonical RFC 5952 lowercase representation without brackets so all representations
/// of the same IPv6 endpoint share a single storm-accounting bucket.
#[must_use]
pub fn canonical_host_key(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Ok(parsed) = Url::parse(trimmed) {
        if let Some(host) = parsed.host_str() {
            return normalize_host_str(host);
        }
    }
    let without_scheme = strip_http_scheme_ascii_case_insensitive(trimmed).unwrap_or(trimmed);
    let authority = without_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(without_scheme);
    let host_only = authority.rsplit_once('@').map_or(authority, |(_, rhs)| rhs);
    if host_only.starts_with('[') {
        let inner = host_only
            .split(']')
            .next()
            .unwrap_or(host_only)
            .trim_start_matches('[');
        normalize_host_str(inner)
    } else if let Ok(v6) = host_only.parse::<Ipv6Addr>() {
        v6.to_string()
    } else {
        let host = host_only.split(':').next().unwrap_or(host_only);
        normalize_host_str(host)
    }
}

/// Computes the deterministic canonical `finding_key`:
/// `BLAKE3("lodestone.finding_key/v1\0" || program_id || "\0" || canonical_url_no_query || "\0" || rule_id || "\0" || matcher_name)`.
#[must_use]
pub fn compute_finding_key(
    program_id: &str,
    target_url: &str,
    rule_id: &str,
    matcher_name: &str,
) -> String {
    let norm_url = canonicalize_url_no_query(target_url);
    canonical_finding_key(program_id, &norm_url, rule_id, matcher_name)
}

/// Convenience helper computing the canonical `finding_key` directly from a [`Finding`].
#[must_use]
pub fn compute_finding_key_for_finding(finding: &Finding) -> String {
    compute_finding_key(
        &finding.program_id,
        &finding.target_url,
        &finding.rule_id,
        &finding.matcher_name,
    )
}

const fn status_rank(status: FindingStatus) -> u8 {
    match status {
        FindingStatus::SuppressedNoise => 0,
        FindingStatus::TransientOrFalsePositive => 1,
        FindingStatus::Candidate => 2,
        FindingStatus::DisputedNeedsHumanReview => 3,
        FindingStatus::Corroborated => 4,
        FindingStatus::PendingHumanReview => 5,
    }
}

#[derive(Debug, Clone)]
struct IndexedDedupeEntry {
    record: DedupeRecord,
    seq: u64,
}

/// Deterministic anti-storm finding deduplicator enforcing per-host (`50`),
/// per-`(program, rule)` (`25`), and global cross-host (`50_000` default) caps alongside
/// cross-rescan resolution/reopen tracking.
#[derive(Debug, Clone)]
pub struct FindingStormBreaker {
    config: StormBreakerConfig,
    max_total_records: usize,
    next_seq: u64,
    records: BTreeMap<String, IndexedDedupeEntry>,
    active_lru: BTreeSet<(u64, String)>,
    inactive_lru: BTreeSet<(u64, String)>,
    host_counts: BTreeMap<String, usize>,
    program_rule_counts: BTreeMap<(String, String), usize>,
    stats: StormBreakerStats,
}

impl Default for FindingStormBreaker {
    fn default() -> Self {
        Self::new()
    }
}

impl FindingStormBreaker {
    /// Creates a new [`FindingStormBreaker`] with default caps (`50` per host, `25` per program/rule,
    /// `50_000` global retained records).
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(StormBreakerConfig::default())
    }

    /// Creates a new [`FindingStormBreaker`] with explicit cap configuration and the default
    /// global cross-host record cap ([`DEFAULT_MAX_TOTAL_RECORDS`]).
    #[must_use]
    pub fn with_config(config: StormBreakerConfig) -> Self {
        Self {
            config,
            max_total_records: DEFAULT_MAX_TOTAL_RECORDS,
            next_seq: 0,
            records: BTreeMap::new(),
            active_lru: BTreeSet::new(),
            inactive_lru: BTreeSet::new(),
            host_counts: BTreeMap::new(),
            program_rule_counts: BTreeMap::new(),
            stats: StormBreakerStats::default(),
        }
    }

    /// Sets the global cross-host retained record cap (clamped to `>= 1`), evicting oldest
    /// resolved/inactive records first and oldest active records if still above the new cap.
    #[must_use]
    pub fn with_max_total_records(mut self, max_total_records: usize) -> Self {
        self.max_total_records = max_total_records.max(1);
        self.evict_excess_to(self.max_total_records);
        self
    }

    /// Returns the active global cross-host retained record ceiling.
    #[must_use]
    pub const fn max_total_records(&self) -> usize {
        self.max_total_records
    }

    /// Returns the active cap configuration.
    #[must_use]
    pub const fn config(&self) -> &StormBreakerConfig {
        &self.config
    }

    /// Returns aggregate deduplication and storm-suppression statistics.
    #[must_use]
    pub const fn stats(&self) -> &StormBreakerStats {
        &self.stats
    }

    /// Looks up a deduplication record by canonical `finding_key`.
    #[must_use]
    pub fn record(&self, finding_key: &str) -> Option<&DedupeRecord> {
        self.records.get(finding_key).map(|e| &e.record)
    }

    /// Returns the total number of retained deduplication records in memory.
    ///
    /// Bounded strictly by both per-host/per-rule storm caps and `max_total_records`; newly
    /// storm-suppressed keys are never inserted into the map so URL-storm honeypots cannot
    /// exhaust pod memory.
    #[must_use]
    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    /// Returns the current number of active findings tracked for `host`.
    #[must_use]
    pub fn active_count_for_host(&self, host: &str) -> usize {
        let key = canonical_host_key(host);
        self.host_counts.get(&key).copied().unwrap_or(0)
    }

    /// Returns the current number of active findings tracked for `(program_id, rule_id)`.
    #[must_use]
    pub fn active_count_for_program_rule(&self, program_id: &str, rule_id: &str) -> usize {
        let key = (
            program_id.trim().to_ascii_lowercase(),
            rule_id.trim().to_ascii_lowercase(),
        );
        self.program_rule_counts.get(&key).copied().unwrap_or(0)
    }

    fn alloc_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        seq
    }

    fn evict_excess_to(&mut self, target_len: usize) {
        while self.records.len() > target_len {
            if let Some((_, key)) = self.inactive_lru.pop_first() {
                let _ = self.records.remove(&key);
            } else if let Some((_, key)) = self.active_lru.pop_first() {
                if let Some(entry) = self.records.remove(&key) {
                    if matches!(
                        entry.record.rescan_state,
                        RescanFindingState::Active | RescanFindingState::Reopened
                    ) {
                        self.decrement_caps(
                            &entry.record.host,
                            &entry.record.program_id,
                            &entry.record.rule_id,
                        );
                    }
                }
            } else {
                break;
            }
        }
    }

    /// Ingests a candidate or verified [`Finding`], writing its canonical `finding_key` back
    /// onto `finding.finding_key`, collapsing duplicates, reopening regressions, and enforcing
    /// both hard storm caps (`max_findings_per_host` and `max_findings_per_program_per_rule`)
    /// plus the global `max_total_records` retention bound.
    pub fn ingest(&mut self, finding: &mut Finding) -> DedupeOutcome {
        let key = compute_finding_key_for_finding(finding);
        finding.finding_key = key.clone();

        let host = canonical_host_key(&finding.target_url);
        let norm_program = finding.program_id.trim().to_ascii_lowercase();
        let norm_rule = finding.rule_id.trim().to_ascii_lowercase();
        let observed_at = finding.last_seen_unix.max(finding.first_seen_unix);

        let existing_state = self
            .records
            .get(&key)
            .map(|e| (e.record.rescan_state, e.seq));

        if let Some((state, old_seq)) = existing_state {
            match state {
                RescanFindingState::Active | RescanFindingState::Reopened => {
                    let new_seq = self.alloc_seq();
                    self.active_lru.remove(&(old_seq, key.clone()));
                    self.active_lru.insert((new_seq, key.clone()));
                    let seen_count = if let Some(entry) = self.records.get_mut(&key) {
                        entry.seq = new_seq;
                        let rec = &mut entry.record;
                        rec.seen_count = rec.seen_count.saturating_add(1);
                        rec.last_seen_unix = rec.last_seen_unix.max(observed_at);
                        if status_rank(finding.status) > status_rank(rec.status) {
                            rec.status = finding.status;
                        }
                        finding.first_seen_unix = rec.first_seen_unix;
                        finding.last_seen_unix = rec.last_seen_unix;
                        rec.seen_count
                    } else {
                        1
                    };
                    self.stats.duplicates_collapsed =
                        self.stats.duplicates_collapsed.saturating_add(1);
                    return DedupeOutcome::Duplicate {
                        finding_key: key,
                        seen_count,
                        suppressed: false,
                    };
                }
                RescanFindingState::Suppressed => {
                    let new_seq = self.alloc_seq();
                    self.inactive_lru.remove(&(old_seq, key.clone()));
                    self.inactive_lru.insert((new_seq, key.clone()));
                    let seen_count = if let Some(entry) = self.records.get_mut(&key) {
                        entry.seq = new_seq;
                        let rec = &mut entry.record;
                        rec.seen_count = rec.seen_count.saturating_add(1);
                        rec.last_seen_unix = rec.last_seen_unix.max(observed_at);
                        finding.status = FindingStatus::SuppressedNoise;
                        finding.first_seen_unix = rec.first_seen_unix;
                        finding.last_seen_unix = rec.last_seen_unix;
                        rec.seen_count
                    } else {
                        1
                    };
                    self.stats.duplicates_collapsed =
                        self.stats.duplicates_collapsed.saturating_add(1);
                    return DedupeOutcome::Duplicate {
                        finding_key: key,
                        seen_count,
                        suppressed: true,
                    };
                }
                RescanFindingState::Resolved => {
                    if let Some(reason) = check_caps(
                        &self.config,
                        &self.host_counts,
                        &self.program_rule_counts,
                        &host,
                        &norm_program,
                        &norm_rule,
                    ) {
                        // Keep `rescan_state == RescanFindingState::Resolved` so the finding is
                        // NOT permanently locked into `Suppressed` once storm counts subside.
                        if let Some(entry) = self.records.get_mut(&key) {
                            let rec = &mut entry.record;
                            rec.seen_count = rec.seen_count.saturating_add(1);
                            rec.last_seen_unix = rec.last_seen_unix.max(observed_at);
                            finding.first_seen_unix = rec.first_seen_unix;
                            finding.last_seen_unix = rec.last_seen_unix;
                        }
                        finding.status = FindingStatus::SuppressedNoise;
                        record_storm_stat(&mut self.stats, &reason);
                        return DedupeOutcome::SuppressedStorm {
                            finding_key: key,
                            reason,
                        };
                    }

                    increment_caps(
                        &mut self.host_counts,
                        &mut self.program_rule_counts,
                        &host,
                        &norm_program,
                        &norm_rule,
                    );
                    let new_seq = self.alloc_seq();
                    self.inactive_lru.remove(&(old_seq, key.clone()));
                    self.active_lru.insert((new_seq, key.clone()));
                    let (reopen_count, prior_resolved_unix) = if let Some(entry) =
                        self.records.get_mut(&key)
                    {
                        entry.seq = new_seq;
                        let rec = &mut entry.record;
                        let prior = rec.last_resolved_unix.unwrap_or(rec.last_seen_unix);
                        rec.rescan_state = RescanFindingState::Reopened;
                        rec.reopen_count = rec.reopen_count.saturating_add(1);
                        rec.seen_count = rec.seen_count.saturating_add(1);
                        rec.last_seen_unix = rec.last_seen_unix.max(observed_at);
                        if status_rank(finding.status) >= status_rank(FindingStatus::Candidate) {
                            rec.status = finding.status;
                        }
                        finding.first_seen_unix = rec.first_seen_unix;
                        finding.last_seen_unix = rec.last_seen_unix;
                        (rec.reopen_count, prior)
                    } else {
                        (1, observed_at)
                    };
                    self.stats.reopened = self.stats.reopened.saturating_add(1);
                    return DedupeOutcome::Reopened {
                        finding_key: key,
                        reopen_count,
                        prior_resolved_unix,
                    };
                }
            }
        }

        // New finding key: enforce per-host and per-(program, rule) storm ceilings.
        // Do NOT insert unbounded newly-suppressed keys into `self.records` so honeypot
        // URL storms cannot exhaust pod RAM (#96 #10).
        if let Some(reason) = check_caps(
            &self.config,
            &self.host_counts,
            &self.program_rule_counts,
            &host,
            &norm_program,
            &norm_rule,
        ) {
            finding.status = FindingStatus::SuppressedNoise;
            record_storm_stat(&mut self.stats, &reason);
            return DedupeOutcome::SuppressedStorm {
                finding_key: key,
                reason,
            };
        }

        // Enforce the global cross-host entry cap cleanly before inserting a new key.
        self.evict_excess_to(self.max_total_records.saturating_sub(1));

        increment_caps(
            &mut self.host_counts,
            &mut self.program_rule_counts,
            &host,
            &norm_program,
            &norm_rule,
        );
        self.stats.accepted_new = self.stats.accepted_new.saturating_add(1);
        let seq = self.alloc_seq();
        self.active_lru.insert((seq, key.clone()));
        if let Entry::Vacant(vac) = self.records.entry(key.clone()) {
            vac.insert(IndexedDedupeEntry {
                record: DedupeRecord {
                    finding_key: key.clone(),
                    program_id: norm_program,
                    host,
                    rule_id: norm_rule,
                    status: finding.status,
                    rescan_state: RescanFindingState::Active,
                    first_seen_unix: finding.first_seen_unix,
                    last_seen_unix: observed_at,
                    seen_count: 1,
                    reopen_count: 0,
                    last_resolved_unix: None,
                },
                seq,
            });
        }
        DedupeOutcome::AcceptedNew { finding_key: key }
    }

    /// Marks an active or reopened finding as `Resolved` (e.g., remediated on a subsequent rescan),
    /// freeing its active storm-cap slot while keeping its history so a regression cleanly reopens.
    pub fn mark_resolved(&mut self, finding_key: &str, resolved_at_unix: i64) -> bool {
        let Some((old_seq, host, prog, rule)) = self.records.get(finding_key).and_then(|entry| {
            if matches!(
                entry.record.rescan_state,
                RescanFindingState::Active | RescanFindingState::Reopened
            ) {
                Some((
                    entry.seq,
                    entry.record.host.clone(),
                    entry.record.program_id.clone(),
                    entry.record.rule_id.clone(),
                ))
            } else {
                None
            }
        }) else {
            return false;
        };

        let new_seq = self.alloc_seq();
        let key_owned = finding_key.to_owned();
        self.active_lru.remove(&(old_seq, key_owned.clone()));
        self.inactive_lru.insert((new_seq, key_owned));

        if let Some(entry) = self.records.get_mut(finding_key) {
            entry.seq = new_seq;
            entry.record.rescan_state = RescanFindingState::Resolved;
            entry.record.last_resolved_unix = Some(resolved_at_unix);
        }
        self.decrement_caps(&host, &prog, &rule);
        true
    }

    /// Reconciles a completed rescan for `program_id`: every currently `Active` or `Reopened`
    /// finding for `program_id` whose key is absent from `observed_keys` transitions to `Resolved`.
    ///
    /// Returns the sorted list of finding keys transitioned to `Resolved`.
    pub fn reconcile_completed_rescan(
        &mut self,
        program_id: &str,
        observed_keys: &BTreeSet<String>,
        resolved_at_unix: i64,
    ) -> Vec<String> {
        let norm_program = program_id.trim().to_ascii_lowercase();
        let to_resolve: Vec<String> = self
            .records
            .values()
            .filter(|entry| {
                entry.record.program_id == norm_program
                    && matches!(
                        entry.record.rescan_state,
                        RescanFindingState::Active | RescanFindingState::Reopened
                    )
                    && !observed_keys.contains(&entry.record.finding_key)
            })
            .map(|entry| entry.record.finding_key.clone())
            .collect();

        for key in &to_resolve {
            let _ = self.mark_resolved(key, resolved_at_unix);
        }
        to_resolve
    }

    fn decrement_caps(&mut self, host: &str, program_id: &str, rule_id: &str) {
        if let Some(c) = self.host_counts.get_mut(host) {
            *c = c.saturating_sub(1);
            if *c == 0 {
                self.host_counts.remove(host);
            }
        }
        let pr_key = (program_id.to_owned(), rule_id.to_owned());
        if let Some(c) = self.program_rule_counts.get_mut(&pr_key) {
            *c = c.saturating_sub(1);
            if *c == 0 {
                self.program_rule_counts.remove(&pr_key);
            }
        }
    }
}

fn check_caps(
    config: &StormBreakerConfig,
    host_counts: &BTreeMap<String, usize>,
    program_rule_counts: &BTreeMap<(String, String), usize>,
    host: &str,
    program_id: &str,
    rule_id: &str,
) -> Option<StormCapReason> {
    let host_count = host_counts.get(host).copied().unwrap_or(0);
    if host_count >= config.max_findings_per_host {
        return Some(StormCapReason::HostLimitExceeded {
            host: host.to_owned(),
            limit: config.max_findings_per_host,
        });
    }
    let pr_count = program_rule_counts
        .get(&(program_id.to_owned(), rule_id.to_owned()))
        .copied()
        .unwrap_or(0);
    if pr_count >= config.max_findings_per_program_per_rule {
        return Some(StormCapReason::ProgramRuleLimitExceeded {
            program_id: program_id.to_owned(),
            rule_id: rule_id.to_owned(),
            limit: config.max_findings_per_program_per_rule,
        });
    }
    None
}

fn increment_caps(
    host_counts: &mut BTreeMap<String, usize>,
    program_rule_counts: &mut BTreeMap<(String, String), usize>,
    host: &str,
    program_id: &str,
    rule_id: &str,
) {
    *host_counts.entry(host.to_owned()).or_insert(0) += 1;
    *program_rule_counts
        .entry((program_id.to_owned(), rule_id.to_owned()))
        .or_insert(0) += 1;
}

fn record_storm_stat(stats: &mut StormBreakerStats, reason: &StormCapReason) {
    match reason {
        StormCapReason::HostLimitExceeded { .. } => {
            stats.suppressed_host_cap = stats.suppressed_host_cap.saturating_add(1);
        }
        StormCapReason::ProgramRuleLimitExceeded { .. } => {
            stats.suppressed_program_rule_cap = stats.suppressed_program_rule_cap.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use lodestone_core::{FindingSeverity, Platform};

    use super::*;

    fn sample_finding(program: &str, url: &str, rule: &str, matcher: &str, ts: i64) -> Finding {
        Finding {
            finding_key: String::new(),
            program_id: program.into(),
            platform: Platform::HackerOne,
            target_url: url.into(),
            rule_id: rule.into(),
            matcher_name: matcher.into(),
            title: "Sample finding title for unit testing dedup".into(),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(7.5),
            redacted_evidence: "evidence".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: ts,
            last_seen_unix: ts,
        }
    }

    #[test]
    fn canonical_finding_key_ignores_query_fragments_default_ports_and_case() {
        let k1 = compute_finding_key(
            "HackerOne:Acme",
            "HTTPS://API.ACME.TEST:443/v1/users/?page=1&ts=999#frag",
            "CWE-639-IDOR",
            "owner_canary",
        );
        let k2 = compute_finding_key(
            "hackerone:acme",
            "https://api.acme.test/v1/users?page=2",
            "cwe-639-idor",
            "OWNER_CANARY",
        );
        assert_eq!(k1, k2);
        assert_eq!(k1.len(), 64);

        let k3 = compute_finding_key(
            "hackerone:acme",
            "https://api.acme.test/v1/orders",
            "cwe-639-idor",
            "owner_canary",
        );
        assert_ne!(k1, k3);
    }

    #[test]
    fn storm_breaker_enforces_50_per_host_and_25_per_program_rule_caps() {
        let mut sb = FindingStormBreaker::new();

        // 1. Per-(program, rule) cap = 25 across 30 distinct hosts.
        for i in 0..30 {
            let mut f = sample_finding(
                "hackerone:acme",
                &format!("https://host-{i}.acme.test/api"),
                "rule-noisy",
                "m1",
                1_700_000_000 + i as i64,
            );
            let outcome = sb.ingest(&mut f);
            if i < 25 {
                assert!(matches!(outcome, DedupeOutcome::AcceptedNew { .. }));
            } else {
                assert!(matches!(
                    outcome,
                    DedupeOutcome::SuppressedStorm {
                        reason: StormCapReason::ProgramRuleLimitExceeded { limit: 25, .. },
                        ..
                    }
                ));
                assert_eq!(f.status, FindingStatus::SuppressedNoise);
            }
        }
        assert_eq!(
            sb.active_count_for_program_rule("hackerone:acme", "rule-noisy"),
            25
        );

        // 2. Per-host cap = 50 using distinct rules (avoiding the 25/rule cap).
        for i in 0..60 {
            let mut f = sample_finding(
                "hackerone:beta",
                &format!("https://storm.beta.test/endpoint/{i}"),
                &format!("rule-{i}"),
                "m1",
                1_700_001_000 + i as i64,
            );
            let outcome = sb.ingest(&mut f);
            if i < 50 {
                assert!(matches!(outcome, DedupeOutcome::AcceptedNew { .. }));
            } else {
                assert!(matches!(
                    outcome,
                    DedupeOutcome::SuppressedStorm {
                        reason: StormCapReason::HostLimitExceeded { limit: 50, .. },
                        ..
                    }
                ));
                assert_eq!(f.status, FindingStatus::SuppressedNoise);
            }
        }
        assert_eq!(sb.active_count_for_host("storm.beta.test"), 50);
        assert_eq!(sb.stats().suppressed_program_rule_cap, 5);
        assert_eq!(sb.stats().suppressed_host_cap, 10);
    }

    #[test]
    fn cross_rescan_dedup_resolve_and_reopen_lifecycle() {
        let mut sb = FindingStormBreaker::new();
        let mut f1 = sample_finding(
            "hackerone:acme",
            "https://api.acme.test/v1/export?run=1",
            "authz-export",
            "leak",
            1_700_000_100,
        );
        let key = match sb.ingest(&mut f1) {
            DedupeOutcome::AcceptedNew { finding_key } => finding_key,
            other => panic!("expected AcceptedNew, got {other:?}"),
        };

        // Re-observing with different query param collapses as duplicate.
        let mut f2 = sample_finding(
            "hackerone:acme",
            "https://api.acme.test/v1/export?run=2",
            "authz-export",
            "leak",
            1_700_000_200,
        );
        assert!(matches!(
            sb.ingest(&mut f2),
            DedupeOutcome::Duplicate {
                seen_count: 2,
                suppressed: false,
                ..
            }
        ));

        // Subsequent completed rescan does not observe this key -> transitions to Resolved.
        let resolved =
            sb.reconcile_completed_rescan("hackerone:acme", &BTreeSet::new(), 1_700_000_500);
        assert_eq!(resolved, vec![key.clone()]);
        assert_eq!(sb.active_count_for_host("api.acme.test"), 0);
        assert_eq!(
            sb.record(&key).expect("rec").rescan_state,
            RescanFindingState::Resolved
        );

        // Regression on later rescan -> cleanly Reopened and re-counted!
        let mut f3 = sample_finding(
            "hackerone:acme",
            "https://api.acme.test/v1/export?run=3",
            "authz-export",
            "leak",
            1_700_000_900,
        );
        assert!(matches!(
            sb.ingest(&mut f3),
            DedupeOutcome::Reopened {
                reopen_count: 1,
                prior_resolved_unix: 1_700_000_500,
                ..
            }
        ));
        assert_eq!(sb.active_count_for_host("api.acme.test"), 1);
        assert_eq!(
            sb.record(&key).expect("rec").rescan_state,
            RescanFindingState::Reopened
        );
    }

    #[test]
    fn canonical_host_key_and_url_normalization_handle_ipv6_and_edge_cases() {
        // All representations of the same IPv6 address must map to one canonical host key.
        assert_eq!(
            canonical_host_key("https://[2001:0db8:0000::1]:8443/v1/export"),
            "2001:db8::1"
        );
        assert_eq!(canonical_host_key("[2001:0DB8::1]:443"), "2001:db8::1");
        assert_eq!(canonical_host_key("2001:0DB8:0:0::1"), "2001:db8::1");
        assert_eq!(canonical_host_key("http://[::1]:8080/health"), "::1");
        assert_eq!(
            canonical_host_key("user:pass@API.ACME.TEST.:8443/x"),
            "api.acme.test"
        );

        // canonicalize_url_no_query preserves non-default ports, strips query/frag/default ports/trailing slash.
        assert_eq!(
            canonicalize_url_no_query("https://api.acme.test:8443/v1/users/?a=1#top"),
            "https://api.acme.test:8443/v1/users"
        );
        assert_eq!(
            canonicalize_url_no_query("http://api.acme.test:80/"),
            "http://api.acme.test/"
        );
        assert_eq!(
            canonicalize_url_no_query("https://[2001:0db8::1]:443/api/v1/?tok=1"),
            "https://[2001:db8::1]/api/v1"
        );
        assert_eq!(
            canonicalize_url_no_query("custom-asset/path/?q=1#frag"),
            "custom-asset/path"
        );
    }

    #[test]
    fn mark_resolved_handles_unknown_double_resolve_reopen_and_capped_reopen() {
        let mut sb = FindingStormBreaker::with_config(StormBreakerConfig {
            max_findings_per_host: 1,
            max_findings_per_program_per_rule: 10,
        });
        assert_eq!(sb.config().max_findings_per_host, 1);

        // Unknown key -> false
        assert!(!sb.mark_resolved("nonexistent_key", 1_700_000_000));

        let mut f1 = sample_finding(
            "hackerone:acme",
            "https://api.acme.test/v1/a",
            "r1",
            "m1",
            1_700_000_100,
        );
        let k1 = match sb.ingest(&mut f1) {
            DedupeOutcome::AcceptedNew { finding_key } => finding_key,
            other => panic!("expected AcceptedNew, got {other:?}"),
        };

        // First mark_resolved succeeds; second call returns false (already resolved).
        assert!(sb.mark_resolved(&k1, 1_700_000_200));
        assert!(!sb.mark_resolved(&k1, 1_700_000_250));
        assert_eq!(sb.active_count_for_host("api.acme.test"), 0);

        // Another finding fills the freed host cap slot (limit=1).
        let mut f2 = sample_finding(
            "hackerone:acme",
            "https://api.acme.test/v1/b",
            "r2",
            "m1",
            1_700_000_300,
        );
        assert!(matches!(
            sb.ingest(&mut f2),
            DedupeOutcome::AcceptedNew { .. }
        ));

        // Trying to reopen k1 while host is at cap -> SuppressedStorm, while keeping k1
        // in `Resolved` state (never permanently locked into `Suppressed`).
        let mut f1_again = sample_finding(
            "hackerone:acme",
            "https://api.acme.test/v1/a",
            "r1",
            "m1",
            1_700_000_400,
        );
        assert!(matches!(
            sb.ingest(&mut f1_again),
            DedupeOutcome::SuppressedStorm {
                reason: StormCapReason::HostLimitExceeded { limit: 1, .. },
                ..
            }
        ));
        assert_eq!(f1_again.status, FindingStatus::SuppressedNoise);
        assert_eq!(
            sb.record(&k1).expect("rec").rescan_state,
            RescanFindingState::Resolved
        );
        // Repeated sighting while still at cap continues to return SuppressedStorm.
        assert!(matches!(
            sb.ingest(&mut f1_again),
            DedupeOutcome::SuppressedStorm {
                reason: StormCapReason::HostLimitExceeded { limit: 1, .. },
                ..
            }
        ));
        // Resolving an already-resolved record returns false.
        assert!(!sb.mark_resolved(&k1, 1_700_000_500));

        // Once the active finding on the host resolves (freeing capacity), k1 cleanly reopens!
        assert!(sb.mark_resolved(&f2.finding_key, 1_700_000_550));
        assert_eq!(sb.active_count_for_host("api.acme.test"), 0);
        let mut f1_reopen = sample_finding(
            "hackerone:acme",
            "https://api.acme.test/v1/a",
            "r1",
            "m1",
            1_700_000_600,
        );
        assert!(matches!(
            sb.ingest(&mut f1_reopen),
            DedupeOutcome::Reopened {
                reopen_count: 1,
                prior_resolved_unix: 1_700_000_200,
                ..
            }
        ));
        assert_eq!(
            sb.record(&k1).expect("rec").rescan_state,
            RescanFindingState::Reopened
        );
    }

    #[test]
    fn canonicalize_url_no_query_normalizes_multi_slash_roots_consistently() {
        assert_eq!(
            canonicalize_url_no_query("https://example.com//"),
            "https://example.com/"
        );
        assert_eq!(
            canonicalize_url_no_query("https://example.com///?a=1#frag"),
            "https://example.com/"
        );
        assert_eq!(
            canonicalize_url_no_query("https://example.com/"),
            "https://example.com/"
        );
        assert_eq!(canonicalize_url_no_query("///"), "/");
        assert_eq!(
            compute_finding_key("h1:acme", "https://example.com//", "r1", "m1"),
            compute_finding_key("h1:acme", "https://example.com/", "r1", "m1"),
        );
    }

    #[test]
    fn storm_breaker_enforces_global_cross_host_cap_preferring_resolved_eviction() {
        let mut sb = FindingStormBreaker::new().with_max_total_records(4);
        assert_eq!(sb.max_total_records(), 4);

        let mut keys = Vec::new();
        for i in 0..4 {
            let mut f = sample_finding(
                "hackerone:acme",
                &format!("https://host-{i}.acme.test/ep"),
                &format!("rule-{i}"),
                "m1",
                1_700_000_000 + i as i64,
            );
            let k = match sb.ingest(&mut f) {
                DedupeOutcome::AcceptedNew { finding_key } => finding_key,
                other => panic!("expected AcceptedNew, got {other:?}"),
            };
            keys.push(k);
        }
        assert_eq!(sb.record_count(), 4);

        // Mark host-2 resolved so eviction should evict the resolved entry before active entries.
        assert!(sb.mark_resolved(&keys[2], 1_700_000_100));
        assert_eq!(sb.active_count_for_host("host-2.acme.test"), 0);

        let mut f4 = sample_finding(
            "hackerone:acme",
            "https://host-4.acme.test/ep",
            "rule-4",
            "m1",
            1_700_000_200,
        );
        assert!(matches!(
            sb.ingest(&mut f4),
            DedupeOutcome::AcceptedNew { .. }
        ));
        assert_eq!(sb.record_count(), 4);
        assert!(
            sb.record(&keys[2]).is_none(),
            "resolved record must evict first"
        );
        assert!(sb.record(&keys[0]).is_some());
        assert!(sb.record(&keys[1]).is_some());
        assert!(sb.record(&keys[3]).is_some());

        // With all 4 active, inserting host-5 evicts oldest active (host-0) and decrements its caps.
        let mut f5 = sample_finding(
            "hackerone:acme",
            "https://host-5.acme.test/ep",
            "rule-5",
            "m1",
            1_700_000_300,
        );
        assert!(matches!(
            sb.ingest(&mut f5),
            DedupeOutcome::AcceptedNew { .. }
        ));
        assert_eq!(sb.record_count(), 4);
        assert!(
            sb.record(&keys[0]).is_none(),
            "oldest active record must evict"
        );
        assert_eq!(sb.active_count_for_host("host-0.acme.test"), 0);
        assert_eq!(
            sb.active_count_for_program_rule("hackerone:acme", "rule-0"),
            0
        );
        assert_eq!(sb.active_count_for_host("host-5.acme.test"), 1);
    }

    #[test]
    fn honeypot_url_storm_does_not_grow_records_beyond_cap() {
        let mut sb = FindingStormBreaker::new();
        for i in 0..10_000 {
            let mut f = sample_finding(
                "hackerone:trap",
                &format!("https://honeypot.trap.test/ep/{i}"),
                &format!("rule-{i}"),
                "m1",
                1_700_000_000 + i as i64,
            );
            let outcome = sb.ingest(&mut f);
            if i < DEFAULT_MAX_FINDINGS_PER_HOST {
                assert!(matches!(outcome, DedupeOutcome::AcceptedNew { .. }));
            } else {
                assert!(matches!(outcome, DedupeOutcome::SuppressedStorm { .. }));
            }
        }
        assert!(
            sb.record_count() <= DEFAULT_MAX_FINDINGS_PER_HOST,
            "storm records must stay bounded <= 50, got {}",
            sb.record_count()
        );
        assert_eq!(sb.active_count_for_host("honeypot.trap.test"), 50);
        assert_eq!(sb.stats().suppressed_host_cap, 9_950);
    }

    #[test]
    fn reconcile_isolates_programs_and_duplicates_promote_status_monotonically() {
        let mut sb = FindingStormBreaker::new();
        let mut f_a = sample_finding(
            "hackerone:alpha",
            "https://api.alpha.test/v1/x",
            "rule-a",
            "m",
            1_700_000_100,
        );
        f_a.status = FindingStatus::Candidate;
        let k_a = match sb.ingest(&mut f_a) {
            DedupeOutcome::AcceptedNew { finding_key } => finding_key,
            other => panic!("unexpected {other:?}"),
        };

        let mut f_b = sample_finding(
            "hackerone:beta",
            "https://api.beta.test/v1/y",
            "rule-b",
            "m",
            1_700_000_100,
        );
        let k_b = match sb.ingest(&mut f_b) {
            DedupeOutcome::AcceptedNew { finding_key } => finding_key,
            other => panic!("unexpected {other:?}"),
        };

        // Higher status upgrades stored record; lower status never downgrades it.
        let mut f_a_corr = f_a.clone();
        f_a_corr.status = FindingStatus::Corroborated;
        f_a_corr.last_seen_unix = 1_700_000_200;
        let _ = sb.ingest(&mut f_a_corr);
        assert_eq!(
            sb.record(&k_a).expect("rec").status,
            FindingStatus::Corroborated
        );

        let mut f_a_cand = f_a;
        f_a_cand.status = FindingStatus::Candidate;
        f_a_cand.last_seen_unix = 1_700_000_300;
        let _ = sb.ingest(&mut f_a_cand);
        assert_eq!(
            sb.record(&k_a).expect("rec").status,
            FindingStatus::Corroborated
        );

        // Reconciling alpha with empty observed set resolves alpha ONLY (beta remains Active).
        let resolved =
            sb.reconcile_completed_rescan("hackerone:alpha", &BTreeSet::new(), 1_700_000_500);
        assert_eq!(resolved, vec![k_a]);
        assert_eq!(
            sb.record(&k_b).expect("beta rec").rescan_state,
            RescanFindingState::Active
        );
    }

    #[test]
    fn uppercase_scheme_fallback_status_ranks_reopen_suppressed_and_shrink_eviction() {
        // #320 #38: ASCII case-insensitive https:// and http:// fallback when Url::parse fails.
        assert_eq!(
            canonical_host_key("HTTPS://api.{env}.test:8443/v1/users"),
            "api.{env}.test"
        );
        assert_eq!(
            canonical_host_key("HTTP://user:pass@API.ACME.TEST:99999/v1"),
            "api.acme.test"
        );
        assert_eq!(
            canonical_host_key("HtTpS://[2001:0DB8::1]:99999/health"),
            "2001:db8::1"
        );
        assert_eq!(canonical_host_key("€€€host.test:8080/x"), "€€€host.test");
        assert_eq!(canonicalize_url_no_query("/"), "/");
        assert_eq!(
            canonicalize_url_no_query("ftp://FILES.ACME.TEST/pub/"),
            "ftp://files.acme.test/pub"
        );

        // Cover all 6 `status_rank` arms monotonically from SuppressedNoise -> PendingHumanReview.
        let mut sb = FindingStormBreaker::default();
        let statuses = [
            FindingStatus::SuppressedNoise,
            FindingStatus::TransientOrFalsePositive,
            FindingStatus::Candidate,
            FindingStatus::DisputedNeedsHumanReview,
            FindingStatus::Corroborated,
            FindingStatus::PendingHumanReview,
        ];
        let mut key = String::new();
        for (i, &st) in statuses.iter().enumerate() {
            let mut f = sample_finding(
                "hackerone:ranks",
                "https://ranks.acme.test/ep",
                "rule-rank",
                "m1",
                1_700_000_000 + i as i64,
            );
            f.status = st;
            let out = sb.ingest(&mut f);
            if i == 0 {
                key = match out {
                    DedupeOutcome::AcceptedNew { finding_key } => finding_key,
                    other => panic!("expected AcceptedNew, got {other:?}"),
                };
            } else {
                assert!(matches!(out, DedupeOutcome::Duplicate { .. }));
            }
            assert_eq!(sb.record(&key).expect("rec").status, st);
        }

        // Resolve and reopen with a low status (below Candidate) -> keeps prior status.
        assert!(sb.mark_resolved(&key, 1_700_000_500));
        let mut f_low_reopen = sample_finding(
            "hackerone:ranks",
            "https://ranks.acme.test/ep",
            "rule-rank",
            "m1",
            1_700_000_600,
        );
        f_low_reopen.status = FindingStatus::TransientOrFalsePositive;
        assert!(matches!(
            sb.ingest(&mut f_low_reopen),
            DedupeOutcome::Reopened {
                reopen_count: 1,
                prior_resolved_unix: 1_700_000_500,
                ..
            }
        ));
        assert_eq!(
            sb.record(&key).expect("rec").status,
            FindingStatus::PendingHumanReview
        );

        // Reconcile when finding is `Reopened` and absent -> resolves cleanly.
        let rec_resolved =
            sb.reconcile_completed_rescan("hackerone:ranks", &BTreeSet::new(), 1_700_000_700);
        assert_eq!(rec_resolved, vec![key.clone()]);

        // Exercise `RescanFindingState::Suppressed` branch in `ingest` (retained legacy state).
        let sup_key = compute_finding_key(
            "hackerone:ranks",
            "https://sup.acme.test/ep",
            "rule-sup",
            "m1",
        );
        let sup_seq = sb.alloc_seq();
        sb.inactive_lru.insert((sup_seq, sup_key.clone()));
        sb.records.insert(
            sup_key.clone(),
            IndexedDedupeEntry {
                record: DedupeRecord {
                    finding_key: sup_key.clone(),
                    program_id: "hackerone:ranks".into(),
                    host: "sup.acme.test".into(),
                    rule_id: "rule-sup".into(),
                    status: FindingStatus::SuppressedNoise,
                    rescan_state: RescanFindingState::Suppressed,
                    first_seen_unix: 1_700_000_000,
                    last_seen_unix: 1_700_000_010,
                    seen_count: 1,
                    reopen_count: 0,
                    last_resolved_unix: None,
                },
                seq: sup_seq,
            },
        );
        let mut f_sup = sample_finding(
            "hackerone:ranks",
            "https://sup.acme.test/ep",
            "rule-sup",
            "m1",
            1_700_000_800,
        );
        assert!(matches!(
            sb.ingest(&mut f_sup),
            DedupeOutcome::Duplicate {
                seen_count: 2,
                suppressed: true,
                ..
            }
        ));
        assert_eq!(f_sup.status, FindingStatus::SuppressedNoise);

        // Global cap shrink via `with_max_total_records` evicts inactive first, then active
        // (decrementing caps both from 2->1 and 1->0 with zero-count map pruning), and clamps 0->1.
        let mut sb2 = FindingStormBreaker::new();
        let mut active_keys = Vec::new();
        for i in 0..3 {
            let mut f = sample_finding(
                "hackerone:cap",
                &format!("https://shared.cap.test/ep/{i}"),
                "shared-rule",
                "m1",
                1_700_001_000 + i as i64,
            );
            let k = match sb2.ingest(&mut f) {
                DedupeOutcome::AcceptedNew { finding_key } => finding_key,
                other => panic!("unexpected {other:?}"),
            };
            active_keys.push(k);
        }
        assert!(sb2.mark_resolved(&active_keys[1], 1_700_001_100));
        assert_eq!(sb2.active_count_for_host("shared.cap.test"), 2);
        let sb2 = sb2.with_max_total_records(1);
        assert_eq!(sb2.record_count(), 1);
        assert!(sb2.record(&active_keys[1]).is_none());
        assert!(sb2.record(&active_keys[0]).is_none());
        assert!(sb2.record(&active_keys[2]).is_some());
        assert_eq!(sb2.active_count_for_host("shared.cap.test"), 1);
        assert_eq!(
            sb2.active_count_for_program_rule("hackerone:cap", "shared-rule"),
            1
        );

        // Clamping 0 -> 1 still keeps 1 record; inserting a new host evicts last shared.cap.test
        // and prunes zero counts cleanly.
        let mut sb3 = sb2.with_max_total_records(0);
        assert_eq!(sb3.max_total_records(), 1);
        let mut f_new = sample_finding(
            "hackerone:cap",
            "https://other.cap.test/ep/0",
            "other-rule",
            "m1",
            1_700_001_500,
        );
        assert!(matches!(
            sb3.ingest(&mut f_new),
            DedupeOutcome::AcceptedNew { .. }
        ));
        assert_eq!(sb3.active_count_for_host("shared.cap.test"), 0);
        assert_eq!(
            sb3.active_count_for_program_rule("hackerone:cap", "shared-rule"),
            0
        );
        assert_eq!(sb3.active_count_for_host("other.cap.test"), 1);
    }

    proptest::proptest! {
        #[test]
        fn proptest_finding_key_is_query_and_fragment_invariant(
            path_seg in "[a-z0-9_-]{1,12}",
            q1 in "[a-z0-9]{1,8}",
            q2 in "[a-z0-9]{1,8}",
        ) {
            let u1 = format!("https://api.acme.test:443/v1/{path_seg}/?tok={q1}#frag1");
            let u2 = format!("HTTPS://API.ACME.TEST/v1/{path_seg}?other={q2}#frag2");
            let k1 = compute_finding_key("HackerOne:Acme", &u1, "Rule-1", "M1");
            let k2 = compute_finding_key("hackerone:acme", &u2, "rule-1", "m1");
            proptest::prop_assert_eq!(&k1, &k2);
            proptest::prop_assert_eq!(k1.len(), 64);
        }
    }
}
