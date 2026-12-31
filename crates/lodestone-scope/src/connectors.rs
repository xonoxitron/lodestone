//! Multi-platform bug bounty scope connectors (`ScopeConnector`), `disclose.io` safe-harbor
//! metadata enrichment, RFC 9116 `security.txt` verification via [`ScopedHttpClient`], and
//! offline [`LocalFixtureConnector`].
//!
//! ALL HTTP traffic uses [`lodestone_core::FeedHttpClient`] (for pinned public feeds) or
//! [`lodestone_core::ScopedHttpClient`] (for target-touching `security.txt` probes) with
//! bounded streaming reads — never raw `reqwest::Client`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use lodestone_core::{
    build_feed_http_client, build_scoped_http_client, now_unix_secs, parse_rfc3339_to_unix_secs,
    FeedHttpClient, PayoutTable, Platform, ProgramPolicy, ProgramRecord, SafeHarborTier,
    ScopeAction, ScopeEvaluator, ScopeRule, ScopedHttpClient,
};
use reqwest::header::{AUTHORIZATION, ETAG, IF_MODIFIED_SINCE, IF_NONE_MATCH, LAST_MODIFIED};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::AsyncReadExt;
use url::Url;

use crate::ast::{canonicalize_scope_identifier, extract_policy_from_text};
use crate::diff::finalize_program_record;
use crate::error::ScopeGovError;

/// Default maximum feed HTTP response body read into memory (`32 MiB`).
pub const MAX_FEED_RESPONSE_BYTES: u64 = 32 * 1024 * 1024;

/// Default maximum `security.txt` body size (`64 KiB`, RFC 9116 files are tiny text documents).
pub const MAX_SECURITY_TXT_BYTES: u64 = 64 * 1024;

/// Default HTTP User-Agent for LODESTONE read-only scope feed connectors.
pub const DEFAULT_FEED_USER_AGENT: &str = concat!(
    "lodestone-scope/",
    env!("CARGO_PKG_VERSION"),
    " (+https://github.com/xonoxitron/lodestone)"
);

/// Conditional HTTP caching state carried across connector polling cycles.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedFetchState {
    /// Per-URL `ETag` values for conditional `If-None-Match` requests.
    pub etags: BTreeMap<String, String>,
    /// Per-URL `Last-Modified` values for conditional `If-Modified-Since` requests.
    pub last_modified: BTreeMap<String, String>,
}

/// Result of a [`ScopeConnector::fetch_programs`] polling cycle.
#[derive(Debug, Clone)]
pub enum FeedFetchResult {
    /// Remote feed returned `304 Not Modified`; zero parsing required.
    NotModified,
    /// Freshly parsed & finalized [`ProgramRecord`] snapshots.
    Updated(Vec<ProgramRecord>),
}

/// Read-only bug bounty scope feed connector interface.
#[async_trait]
pub trait ScopeConnector: Send + Sync {
    /// Stable connector identifier (e.g. `"bounty_targets_data"`, `"hackerone_direct"`).
    fn id(&self) -> &'static str;

    /// Primary platform served (`None` for multi-platform aggregators).
    fn platform(&self) -> Option<Platform>;

    /// Fetches and canonicalizes authorized program scope records using conditional caching.
    async fn fetch_programs(
        &self,
        state: &mut FeedFetchState,
    ) -> Result<FeedFetchResult, ScopeGovError>;
}

/// Sanitizes an HTTP conditional cache header (`ETag` / `Last-Modified`):
/// enforces length `1..=256` and printable ASCII (`0x20..=0x7E`, zero CR/LF/NUL/controls)
/// so corrupt persisted or remote values never inject invalid headers or abort sync.
pub(crate) fn sanitize_conditional_header(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 256 {
        return None;
    }
    if trimmed.bytes().all(|b| (0x20..=0x7E).contains(&b)) {
        Some(trimmed.to_owned())
    } else {
        None
    }
}

/// Reads an HTTP response body via bounded streaming chunks so an oversized payload can
/// never exhaust small-pod RAM.
///
/// # Errors
/// Returns [`ScopeGovError::ResponseTooLarge`] or [`ScopeGovError::Http`].
pub(crate) async fn read_response_bounded(
    resp: reqwest::Response,
    max_bytes: u64,
) -> Result<Vec<u8>, ScopeGovError> {
    if let Some(len) = resp.content_length() {
        if len > max_bytes {
            return Err(ScopeGovError::ResponseTooLarge {
                actual: len,
                limit: max_bytes,
            });
        }
    }
    let cap = resp
        .content_length()
        .map_or(8192, |l| (l as usize).min(max_bytes as usize))
        .min(64 * 1024);
    let mut out = Vec::with_capacity(cap);
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.map_err(|e| ScopeGovError::Http(e.to_string()))?;
        let next_len = (out.len() as u64).saturating_add(bytes.len() as u64);
        if next_len > max_bytes {
            return Err(ScopeGovError::ResponseTooLarge {
                actual: next_len,
                limit: max_bytes,
            });
        }
        out.extend_from_slice(&bytes);
    }
    Ok(out)
}

struct PendingConditionalResponse {
    body: Vec<u8>,
    etag: Option<String>,
    last_modified: Option<String>,
}

fn commit_conditional_headers(
    state: &mut FeedFetchState,
    url: &str,
    etag: Option<String>,
    last_modified: Option<String>,
) {
    if let Some(e) = etag {
        state.etags.insert(url.to_owned(), e);
    }
    if let Some(lm) = last_modified {
        state.last_modified.insert(url.to_owned(), lm);
    }
}

/// Fetches `url` conditionally without mutating `state`; callers MUST invoke
/// [`commit_conditional_headers`] ONLY after both bounded read AND payload parsing succeed
/// so truncated bodies or corrupt JSON never poison future polls with `304 Not Modified`.
async fn conditional_get_bytes(
    client: &FeedHttpClient,
    url: &str,
    auth_header: Option<&str>,
    state: &FeedFetchState,
    max_bytes: u64,
) -> Result<Option<PendingConditionalResponse>, ScopeGovError> {
    let mut req = client.get(url)?;
    if let Some(etag) = state
        .etags
        .get(url)
        .and_then(|v| sanitize_conditional_header(v))
    {
        req = req.header(IF_NONE_MATCH, etag);
    }
    if let Some(lm) = state
        .last_modified
        .get(url)
        .and_then(|v| sanitize_conditional_header(v))
    {
        req = req.header(IF_MODIFIED_SINCE, lm);
    }
    if let Some(auth) = auth_header {
        req = req.header(AUTHORIZATION, auth);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| ScopeGovError::Http(format!("GET `{url}` failed: {e}")))?;

    if resp.status() == StatusCode::NOT_MODIFIED {
        return Ok(None);
    }
    if !resp.status().is_success() {
        return Err(ScopeGovError::Http(format!(
            "GET `{url}` returned HTTP {}",
            resp.status().as_u16()
        )));
    }
    let etag = resp
        .headers()
        .get(ETAG)
        .and_then(|v| v.to_str().ok())
        .and_then(sanitize_conditional_header);
    let last_modified = resp
        .headers()
        .get(LAST_MODIFIED)
        .and_then(|v| v.to_str().ok())
        .and_then(sanitize_conditional_header);
    let body = read_response_bounded(resp, max_bytes).await?;
    Ok(Some(PendingConditionalResponse {
        body,
        etag,
        last_modified,
    }))
}

fn host_from_base_url(base_url: &str) -> Result<String, ScopeGovError> {
    let parsed = Url::parse(base_url).map_err(|e| {
        ScopeGovError::Parse(format!("invalid connector base URL `{base_url}`: {e}"))
    })?;
    parsed
        .host_str()
        .map(str::to_owned)
        .ok_or_else(|| ScopeGovError::Parse(format!("connector base URL `{base_url}` has no host")))
}

fn slugify(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_end_matches('-').to_owned()
}

fn encode_base64_standard(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn parse_platform_str(raw: &str) -> Platform {
    match raw.trim().to_ascii_lowercase().as_str() {
        "hackerone" | "h1" => Platform::HackerOne,
        "bugcrowd" | "bc" => Platform::Bugcrowd,
        "intigriti" => Platform::Intigriti,
        "yeswehack" | "ywh" => Platform::YesWeHack,
        "federacy" => Platform::Federacy,
        "immunefi" => Platform::Immunefi,
        "hackenproof" => Platform::HackenProof,
        "bugbountych" => Platform::BugBountyCh,
        _ => Platform::Custom,
    }
}

/// Zero-key aggregator connector reading `arkadiyt/bounty-targets-data` JSON datasets
/// (4 default platforms: `hackerone`, `bugcrowd`, `intigriti`, `yeswehack`; optional
/// custom-mirror-only `federacy` via [`Self::with_platforms`]) with conditional `ETag` caching.
#[derive(Debug, Clone)]
pub struct BountyTargetsDataConnector {
    client: FeedHttpClient,
    base_url: String,
    platforms: Vec<Platform>,
    max_response_bytes: u64,
}

impl BountyTargetsDataConnector {
    /// Default GitHub Raw base URL for `arkadiyt/bounty-targets-data`.
    pub const DEFAULT_BASE_URL: &'static str =
        "https://raw.githubusercontent.com/arkadiyt/bounty-targets-data/main/data";

    /// Builds a connector pinned to `raw.githubusercontent.com`.
    ///
    /// # Errors
    /// Returns [`ScopeGovError::Core`] if [`FeedHttpClient`] creation fails.
    pub fn new(timeout: Duration) -> Result<Self, ScopeGovError> {
        Self::with_base_url(Self::DEFAULT_BASE_URL, timeout, false)
    }

    /// Builds a connector pointing at a custom `base_url` (e.g., mirror or loopback test server).
    ///
    /// # Errors
    /// Returns [`ScopeGovError::Parse`] or [`ScopeGovError::Core`].
    pub fn with_base_url(
        base_url: &str,
        timeout: Duration,
        allow_loopback_sim: bool,
    ) -> Result<Self, ScopeGovError> {
        let host = host_from_base_url(base_url)?;
        let client =
            build_feed_http_client([host], timeout, DEFAULT_FEED_USER_AGENT, allow_loopback_sim)?;
        Ok(Self {
            client,
            base_url: base_url.trim_end_matches('/').to_owned(),
            platforms: vec![
                Platform::HackerOne,
                Platform::Bugcrowd,
                Platform::Intigriti,
                Platform::YesWeHack,
            ],
            max_response_bytes: MAX_FEED_RESPONSE_BYTES,
        })
    }

    /// Restricts which platform JSON files are fetched by this connector.
    #[must_use]
    pub fn with_platforms(mut self, platforms: Vec<Platform>) -> Self {
        self.platforms = platforms;
        self
    }

    /// Overrides the maximum response byte ceiling per platform JSON file.
    #[must_use]
    pub const fn with_max_response_bytes(mut self, max_bytes: u64) -> Self {
        self.max_response_bytes = max_bytes;
        self
    }

    fn dataset_filename(platform: Platform) -> Option<&'static str> {
        match platform {
            Platform::HackerOne => Some("hackerone_data.json"),
            Platform::Bugcrowd => Some("bugcrowd_data.json"),
            Platform::Intigriti => Some("intigriti_data.json"),
            Platform::YesWeHack => Some("yeswehack_data.json"),
            Platform::Federacy => Some("federacy_data.json"),
            _ => None,
        }
    }
}

#[async_trait]
impl ScopeConnector for BountyTargetsDataConnector {
    fn id(&self) -> &'static str {
        "bounty_targets_data"
    }

    fn platform(&self) -> Option<Platform> {
        None
    }

    async fn fetch_programs(
        &self,
        state: &mut FeedFetchState,
    ) -> Result<FeedFetchResult, ScopeGovError> {
        let mut records = Vec::new();
        let mut any_updated = false;
        let mut any_succeeded = false;
        let mut last_err: Option<ScopeGovError> = None;
        let now = now_unix_secs();

        for &platform in &self.platforms {
            let Some(file) = Self::dataset_filename(platform) else {
                continue;
            };
            let url = format!("{}/{file}", self.base_url);
            match conditional_get_bytes(&self.client, &url, None, state, self.max_response_bytes)
                .await
            {
                Ok(Some(pending)) => {
                    match parse_bounty_targets_platform_json(platform, &pending.body, now) {
                        Ok(parsed) => {
                            commit_conditional_headers(
                                state,
                                &url,
                                pending.etag,
                                pending.last_modified,
                            );
                            any_updated = true;
                            any_succeeded = true;
                            records.extend(parsed);
                        }
                        Err(err) => {
                            tracing::warn!(
                                platform = platform.slug(),
                                url = %url,
                                error = %err,
                                "bounty_targets_data platform JSON parse failed; skipping platform"
                            );
                            last_err = Some(err);
                        }
                    }
                }
                Ok(None) => {
                    any_succeeded = true;
                }
                Err(err) => {
                    tracing::warn!(
                        platform = platform.slug(),
                        url = %url,
                        error = %err,
                        "bounty_targets_data platform feed fetch failed; skipping platform"
                    );
                    last_err = Some(err);
                }
            }
        }

        if any_updated {
            Ok(FeedFetchResult::Updated(records))
        } else if any_succeeded {
            Ok(FeedFetchResult::NotModified)
        } else if let Some(err) = last_err {
            Err(err)
        } else {
            Ok(FeedFetchResult::NotModified)
        }
    }
}

fn parse_bounty_amount_u32(val: &Value) -> Option<u32> {
    if let Some(u) = val.as_u64() {
        return Some(u.min(u64::from(u32::MAX)) as u32);
    }
    if let Some(f) = val.as_f64() {
        if f.is_finite() && f >= 0.0 {
            let floored = f.floor();
            if floored >= f64::from(u32::MAX) {
                return Some(u32::MAX);
            }
            return Some(floored as u32);
        }
        return None;
    }
    if let Some(obj) = val.as_object() {
        return obj.get("value").and_then(parse_bounty_amount_u32);
    }
    None
}

fn parse_non_neg_finite_f64(val: &Value) -> Option<f64> {
    val.as_f64().filter(|v| v.is_finite() && *v >= 0.0)
}

fn combine_intigriti_handle(company_handle: Option<&str>, base_handle: String) -> String {
    match company_handle.map(slugify).filter(|s| !s.is_empty()) {
        Some(company_slug) if company_slug != base_handle => {
            format!("{company_slug}-{base_handle}")
        }
        Some(company_slug) => company_slug,
        None => base_handle,
    }
}

/// Parses a single `arkadiyt/bounty-targets-data` platform JSON array into canonical [`ProgramRecord`]s.
///
/// # Errors
/// Returns [`ScopeGovError::Json`] or [`ScopeGovError::Parse`].
pub fn parse_bounty_targets_platform_json(
    platform: Platform,
    json_bytes: &[u8],
    fetched_at_unix: i64,
) -> Result<Vec<ProgramRecord>, ScopeGovError> {
    let items: Vec<Value> = serde_json::from_slice(json_bytes)?;
    let mut out = Vec::with_capacity(items.len());

    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("unnamed")
            .to_owned();
        let base_handle = obj
            .get("handle")
            .or_else(|| obj.get("slug"))
            .or_else(|| obj.get("id"))
            .and_then(Value::as_str)
            .map(slugify)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| slugify(&name));
        if base_handle.is_empty() {
            continue;
        }
        let handle = if platform == Platform::Intigriti {
            combine_intigriti_handle(
                obj.get("company_handle").and_then(Value::as_str),
                base_handle,
            )
        } else {
            base_handle
        };
        let url = obj
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();

        let max_bounty = obj
            .get("max_payout")
            .and_then(parse_bounty_amount_u32)
            .or_else(|| obj.get("max_bounty").and_then(parse_bounty_amount_u32));
        let min_bounty = obj
            .get("min_bounty")
            .and_then(parse_bounty_amount_u32)
            .unwrap_or(0);
        let offers_bounty = obj
            .get("offers_bounties")
            .and_then(Value::as_bool)
            .or_else(|| obj.get("offers_bounty").and_then(Value::as_bool))
            .or_else(|| max_bounty.map(|v| v > 0))
            .unwrap_or(false);
        let managed = obj
            .get("managed_program")
            .or_else(|| obj.get("managed_by_bugcrowd"))
            .or_else(|| obj.get("managed"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let active = obj
            .get("submission_state")
            .and_then(Value::as_str)
            .is_none_or(|s| s.eq_ignore_ascii_case("open"))
            && obj
                .get("status")
                .and_then(Value::as_str)
                .is_none_or(|s| !s.eq_ignore_ascii_case("closed"))
            && !obj
                .get("disabled")
                .and_then(Value::as_bool)
                .unwrap_or(false);

        let mut policy = ProgramPolicy::default();
        if let Some(sh) = obj.get("safe_harbor").and_then(Value::as_str) {
            policy.safe_harbor = parse_safe_harbor_tier(sh);
        }
        if let Some(hours) = obj
            .get("average_time_to_first_program_response")
            .and_then(parse_non_neg_finite_f64)
        {
            policy.average_time_to_first_response_hours = Some(hours);
        }
        if let Some(hours) = obj
            .get("average_time_to_bounty_awarded")
            .and_then(parse_non_neg_finite_f64)
        {
            policy.average_time_to_bounty_hours = Some(hours);
        }
        if let Some(pct) = obj
            .get("response_efficiency_percentage")
            .and_then(parse_non_neg_finite_f64)
        {
            policy.response_efficiency_percentage = Some(pct.clamp(0.0, 100.0));
        }
        if let Some(brief) = obj
            .get("policy")
            .or_else(|| obj.get("description"))
            .and_then(Value::as_str)
        {
            policy = extract_policy_from_text(brief, policy);
        }
        if !url.is_empty() {
            policy.source_policy_url = Some(url.clone());
        }

        let payout_table = if let Some(max_u) = max_bounty.filter(|&v| v > 0) {
            PayoutTable {
                low: Some((
                    min_bounty.min(max_u),
                    (max_u / 10).max(min_bounty.min(max_u)),
                )),
                medium: Some(((max_u / 10).max(1), (max_u / 4).max(1))),
                high: Some(((max_u / 4).max(1), (max_u / 2).max(1))),
                critical: Some(((max_u / 2).max(1), max_u)),
            }
        } else {
            PayoutTable::default()
        };

        let mut includes = Vec::new();
        let mut excludes = Vec::new();

        if let Some(targets) = obj.get("targets").and_then(Value::as_object) {
            if let Some(arr) = targets.get("in_scope").and_then(Value::as_array) {
                for entry in arr {
                    if let Some(rule) = parse_target_entry_json(entry, false, offers_bounty) {
                        includes.push(rule);
                    }
                }
            }
            if let Some(arr) = targets.get("out_of_scope").and_then(Value::as_array) {
                for entry in arr {
                    if let Some(rule) = parse_target_entry_json(entry, true, false) {
                        excludes.push(rule);
                    }
                }
            }
        }

        let mut record = ProgramRecord {
            program_id: format!("{}:{handle}", platform.slug()),
            platform,
            name,
            url,
            active,
            offers_bounty,
            managed,
            policy,
            payout_table,
            includes,
            excludes,
            scope_blake3: String::new(),
            policy_blake3: String::new(),
            fetched_at_unix,
        };
        finalize_program_record(&mut record)?;
        out.push(record);
    }

    Ok(out)
}

fn parse_target_entry_json(
    entry: &Value,
    is_exclusion: bool,
    default_bounty: bool,
) -> Option<ScopeRule> {
    if let Some(raw_str) = entry.as_str() {
        return Some(canonicalize_scope_identifier(
            raw_str,
            None,
            is_exclusion,
            false,
            !is_exclusion && default_bounty,
            !is_exclusion,
            None,
            None,
        ));
    }
    let obj = entry.as_object()?;
    let raw_id = obj
        .get("asset_identifier")
        .or_else(|| obj.get("target"))
        .or_else(|| obj.get("endpoint"))
        .or_else(|| obj.get("identifier"))
        .and_then(Value::as_str)?;
    let hint = obj
        .get("asset_type")
        .or_else(|| obj.get("type"))
        .and_then(Value::as_str);
    let eligible_bounty = !is_exclusion
        && obj
            .get("eligible_for_bounty")
            .and_then(Value::as_bool)
            .unwrap_or(default_bounty);
    let eligible_submission = !is_exclusion
        && obj
            .get("eligible_for_submission")
            .and_then(Value::as_bool)
            .unwrap_or(true);
    let max_severity = obj
        .get("max_severity")
        .or_else(|| obj.get("impact"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let instruction = obj
        .get("instruction")
        .or_else(|| obj.get("description"))
        .and_then(Value::as_str)
        .map(str::to_owned);

    Some(canonicalize_scope_identifier(
        raw_id,
        hint,
        is_exclusion,
        false,
        eligible_bounty,
        eligible_submission,
        max_severity,
        instruction,
    ))
}

/// Direct HackerOne REST v1 connector (`api.hackerone.com/v1/hackers/programs`).
#[derive(Clone)]
pub struct HackerOneDirectConnector {
    client: FeedHttpClient,
    base_url: String,
    basic_auth_header: Option<String>,
}

impl std::fmt::Debug for HackerOneDirectConnector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HackerOneDirectConnector")
            .field("base_url", &self.base_url)
            .field(
                "basic_auth_header",
                &self.basic_auth_header.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

impl HackerOneDirectConnector {
    /// Official HackerOne Hacker API v1 base URL.
    pub const DEFAULT_BASE_URL: &'static str = "https://api.hackerone.com/v1/hackers";

    /// Creates a connector pinned to `api.hackerone.com` (or custom test `base_url`).
    ///
    /// # Errors
    /// Returns [`ScopeGovError::Parse`] or [`ScopeGovError::Core`].
    pub fn new(
        base_url: Option<&str>,
        api_user: Option<&str>,
        api_token: Option<&str>,
        timeout: Duration,
        allow_loopback_sim: bool,
    ) -> Result<Self, ScopeGovError> {
        let base = base_url
            .unwrap_or(Self::DEFAULT_BASE_URL)
            .trim_end_matches('/')
            .to_owned();
        let host = host_from_base_url(&base)?;
        let client =
            build_feed_http_client([host], timeout, DEFAULT_FEED_USER_AGENT, allow_loopback_sim)?;
        let basic_auth_header = match (api_user, api_token) {
            (Some(u), Some(t)) if !u.is_empty() && !t.is_empty() => {
                let encoded = encode_base64_standard(format!("{u}:{t}").as_bytes());
                Some(format!("Basic {encoded}"))
            }
            _ => None,
        };
        Ok(Self {
            client,
            base_url: base,
            basic_auth_header,
        })
    }
}

#[async_trait]
impl ScopeConnector for HackerOneDirectConnector {
    fn id(&self) -> &'static str {
        "hackerone_direct"
    }

    fn platform(&self) -> Option<Platform> {
        Some(Platform::HackerOne)
    }

    async fn fetch_programs(
        &self,
        state: &mut FeedFetchState,
    ) -> Result<FeedFetchResult, ScopeGovError> {
        let url = format!("{}/programs", self.base_url);
        let Some(pending) = conditional_get_bytes(
            &self.client,
            &url,
            self.basic_auth_header.as_deref(),
            state,
            MAX_FEED_RESPONSE_BYTES,
        )
        .await?
        else {
            return Ok(FeedFetchResult::NotModified);
        };

        let root: Value = serde_json::from_slice(&pending.body)?;
        let data = root.get("data").and_then(Value::as_array).ok_or_else(|| {
            ScopeGovError::Parse("HackerOne response missing `data` array".into())
        })?;
        let now = now_unix_secs();
        let mut records = Vec::with_capacity(data.len());

        for item in data {
            let attrs = item.get("attributes").unwrap_or(item);
            let handle = attrs
                .get("handle")
                .and_then(Value::as_str)
                .map(slugify)
                .unwrap_or_default();
            if handle.is_empty() {
                continue;
            }
            let name = attrs
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or(&handle)
                .to_owned();
            let offers_bounty = attrs
                .get("offers_bounties")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let active = attrs
                .get("submission_state")
                .and_then(Value::as_str)
                .is_none_or(|s| s.eq_ignore_ascii_case("open"));
            let managed = attrs
                .get("triage_active")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let prog_url = format!("https://hackerone.com/{handle}");

            let mut policy = ProgramPolicy {
                source_policy_url: Some(prog_url.clone()),
                ..ProgramPolicy::default()
            };
            if attrs
                .get("gold_standard_safe_harbor")
                .and_then(Value::as_bool)
                == Some(true)
            {
                policy.safe_harbor = SafeHarborTier::Full;
            }
            if let Some(hours) = attrs
                .get("average_time_to_first_program_response")
                .and_then(parse_non_neg_finite_f64)
            {
                policy.average_time_to_first_response_hours = Some(hours);
            }
            if let Some(hours) = attrs
                .get("average_time_to_bounty_awarded")
                .and_then(parse_non_neg_finite_f64)
            {
                policy.average_time_to_bounty_hours = Some(hours);
            }
            if let Some(pct) = attrs
                .get("response_efficiency_percentage")
                .and_then(parse_non_neg_finite_f64)
            {
                policy.response_efficiency_percentage = Some(pct.clamp(0.0, 100.0));
            }
            if let Some(prose) = attrs.get("policy").and_then(Value::as_str) {
                policy = extract_policy_from_text(prose, policy);
            }

            let mut includes = Vec::new();
            let mut excludes = Vec::new();
            let scopes = item
                .pointer("/relationships/structured_scopes/data")
                .or_else(|| attrs.get("structured_scopes"))
                .and_then(Value::as_array);
            if let Some(arr) = scopes {
                for sc in arr {
                    let sa = sc.get("attributes").unwrap_or(sc);
                    let eligible_sub = sa
                        .get("eligible_for_submission")
                        .and_then(Value::as_bool)
                        .unwrap_or(true);
                    if let Some(rule) = parse_target_entry_json(sa, !eligible_sub, offers_bounty) {
                        if rule.is_exclusion {
                            excludes.push(rule);
                        } else {
                            includes.push(rule);
                        }
                    }
                }
            }

            let mut rec = ProgramRecord {
                program_id: format!("hackerone:{handle}"),
                platform: Platform::HackerOne,
                name,
                url: prog_url,
                active,
                offers_bounty,
                managed,
                policy,
                payout_table: PayoutTable::default(),
                includes,
                excludes,
                scope_blake3: String::new(),
                policy_blake3: String::new(),
                fetched_at_unix: now,
            };
            finalize_program_record(&mut rec)?;
            records.push(rec);
        }

        commit_conditional_headers(state, &url, pending.etag, pending.last_modified);
        Ok(FeedFetchResult::Updated(records))
    }
}

/// Direct Bugcrowd public engagements directory connector (`bugcrowd.com/engagements.json`).
#[derive(Debug, Clone)]
pub struct BugcrowdDirectConnector {
    client: FeedHttpClient,
    base_url: String,
}

impl BugcrowdDirectConnector {
    /// Official Bugcrowd base URL.
    pub const DEFAULT_BASE_URL: &'static str = "https://bugcrowd.com";

    /// Creates a Bugcrowd connector pinned to `bugcrowd.com` (or custom test `base_url`).
    ///
    /// # Errors
    /// Returns [`ScopeGovError::Parse`] or [`ScopeGovError::Core`].
    pub fn new(
        base_url: Option<&str>,
        timeout: Duration,
        allow_loopback_sim: bool,
    ) -> Result<Self, ScopeGovError> {
        let base = base_url
            .unwrap_or(Self::DEFAULT_BASE_URL)
            .trim_end_matches('/')
            .to_owned();
        let host = host_from_base_url(&base)?;
        let client =
            build_feed_http_client([host], timeout, DEFAULT_FEED_USER_AGENT, allow_loopback_sim)?;
        Ok(Self {
            client,
            base_url: base,
        })
    }
}

#[async_trait]
impl ScopeConnector for BugcrowdDirectConnector {
    fn id(&self) -> &'static str {
        "bugcrowd_direct"
    }

    fn platform(&self) -> Option<Platform> {
        Some(Platform::Bugcrowd)
    }

    async fn fetch_programs(
        &self,
        state: &mut FeedFetchState,
    ) -> Result<FeedFetchResult, ScopeGovError> {
        let url = format!(
            "{}/engagements.json?category=bug_bounty&page=1",
            self.base_url
        );
        let Some(pending) =
            conditional_get_bytes(&self.client, &url, None, state, MAX_FEED_RESPONSE_BYTES).await?
        else {
            return Ok(FeedFetchResult::NotModified);
        };

        let root: Value = serde_json::from_slice(&pending.body)?;
        let engagements = root
            .get("engagements")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                ScopeGovError::Parse("Bugcrowd response missing `engagements` array".into())
            })?;
        let now = now_unix_secs();
        let mut out = Vec::with_capacity(engagements.len());

        for eng in engagements {
            let name = eng
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("unnamed")
                .to_owned();
            let brief_url = eng
                .get("briefUrl")
                .or_else(|| eng.get("brief_url"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let slug = slugify(
                brief_url
                    .trim_start_matches('/')
                    .trim_start_matches("engagements/"),
            );
            let slug = if slug.is_empty() {
                slugify(&name)
            } else {
                slug
            };
            if slug.is_empty() {
                continue;
            }
            let offers_bounty = eng
                .get("licenseKey")
                .and_then(Value::as_str)
                .is_none_or(|k| !k.eq_ignore_ascii_case("vdp"))
                && eng
                    .get("rewardSummary")
                    .or_else(|| eng.get("offers_bounty"))
                    .is_some();

            let mut includes = Vec::new();
            let mut excludes = Vec::new();
            if let Some(groups) = eng.get("target_groups").and_then(Value::as_array) {
                for g in groups {
                    let in_scope = g.get("in_scope").and_then(Value::as_bool).unwrap_or(true);
                    if let Some(targets) = g.get("targets").and_then(Value::as_array) {
                        for t in targets {
                            if let Some(rule) = parse_target_entry_json(t, !in_scope, offers_bounty)
                            {
                                if in_scope {
                                    includes.push(rule);
                                } else {
                                    excludes.push(rule);
                                }
                            }
                        }
                    }
                }
            }

            let mut policy = ProgramPolicy::default();
            if eng.get("safeHarborStatus").and_then(Value::as_str) == Some("full") {
                policy.safe_harbor = SafeHarborTier::Full;
            }
            let full_url = if brief_url.starts_with("http") {
                brief_url.to_owned()
            } else {
                format!("https://bugcrowd.com/{}", brief_url.trim_start_matches('/'))
            };
            policy.source_policy_url = Some(full_url.clone());

            let mut rec = ProgramRecord {
                program_id: format!("bugcrowd:{slug}"),
                platform: Platform::Bugcrowd,
                name,
                url: full_url,
                active: true,
                offers_bounty,
                managed: eng.get("managed").and_then(Value::as_bool).unwrap_or(true),
                policy,
                payout_table: PayoutTable::default(),
                includes,
                excludes,
                scope_blake3: String::new(),
                policy_blake3: String::new(),
                fetched_at_unix: now,
            };
            finalize_program_record(&mut rec)?;
            out.push(rec);
        }

        commit_conditional_headers(state, &url, pending.etag, pending.last_modified);
        Ok(FeedFetchResult::Updated(out))
    }
}

/// Direct Intigriti Researcher API v1 connector (`api.intigriti.com/external/researcher/v1/programs`).
#[derive(Clone)]
pub struct IntigritiDirectConnector {
    client: FeedHttpClient,
    base_url: String,
    bearer_auth: Option<String>,
}

impl std::fmt::Debug for IntigritiDirectConnector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IntigritiDirectConnector")
            .field("base_url", &self.base_url)
            .field(
                "bearer_auth",
                &self.bearer_auth.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

impl IntigritiDirectConnector {
    /// Official Intigriti Researcher API base URL.
    pub const DEFAULT_BASE_URL: &'static str = "https://api.intigriti.com/external/researcher/v1";

    /// Creates an Intigriti connector pinned to `api.intigriti.com` (or custom test `base_url`).
    ///
    /// # Errors
    /// Returns [`ScopeGovError::Parse`] or [`ScopeGovError::Core`].
    pub fn new(
        base_url: Option<&str>,
        api_token: Option<&str>,
        timeout: Duration,
        allow_loopback_sim: bool,
    ) -> Result<Self, ScopeGovError> {
        let base = base_url
            .unwrap_or(Self::DEFAULT_BASE_URL)
            .trim_end_matches('/')
            .to_owned();
        let host = host_from_base_url(&base)?;
        let client =
            build_feed_http_client([host], timeout, DEFAULT_FEED_USER_AGENT, allow_loopback_sim)?;
        let bearer_auth = api_token
            .filter(|t| !t.is_empty())
            .map(|t| format!("Bearer {t}"));
        Ok(Self {
            client,
            base_url: base,
            bearer_auth,
        })
    }
}

#[async_trait]
impl ScopeConnector for IntigritiDirectConnector {
    fn id(&self) -> &'static str {
        "intigriti_direct"
    }

    fn platform(&self) -> Option<Platform> {
        Some(Platform::Intigriti)
    }

    async fn fetch_programs(
        &self,
        state: &mut FeedFetchState,
    ) -> Result<FeedFetchResult, ScopeGovError> {
        let url = format!("{}/programs", self.base_url);
        let Some(pending) = conditional_get_bytes(
            &self.client,
            &url,
            self.bearer_auth.as_deref(),
            state,
            MAX_FEED_RESPONSE_BYTES,
        )
        .await?
        else {
            return Ok(FeedFetchResult::NotModified);
        };

        let root: Value = serde_json::from_slice(&pending.body)?;
        let items = root
            .get("records")
            .and_then(Value::as_array)
            .or_else(|| root.as_array())
            .ok_or_else(|| {
                ScopeGovError::Parse("Intigriti response missing `records` array".into())
            })?;
        let now = now_unix_secs();
        let mut out = Vec::with_capacity(items.len());

        for item in items {
            let base_handle = item
                .get("handle")
                .or_else(|| item.get("id"))
                .and_then(Value::as_str)
                .map(slugify)
                .unwrap_or_default();
            if base_handle.is_empty() {
                continue;
            }
            let handle = combine_intigriti_handle(
                item.get("companyHandle")
                    .or_else(|| item.get("company_handle"))
                    .and_then(Value::as_str),
                base_handle,
            );
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or(&handle)
                .to_owned();
            let max_bounty = item
                .pointer("/maxBounty/value")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let offers_bounty = max_bounty > 0.0;
            let active = item
                .pointer("/status/value")
                .and_then(Value::as_str)
                .is_none_or(|s| s.eq_ignore_ascii_case("open"));

            let mut includes = Vec::new();
            let mut excludes = Vec::new();
            if let Some(domains) = item.pointer("/domains/content").and_then(Value::as_array) {
                for d in domains {
                    let is_excl = d
                        .pointer("/tier/value")
                        .and_then(Value::as_str)
                        .is_some_and(|t| t.eq_ignore_ascii_case("out of scope"));
                    if let Some(rule) = parse_target_entry_json(d, is_excl, offers_bounty) {
                        if is_excl {
                            excludes.push(rule);
                        } else {
                            includes.push(rule);
                        }
                    }
                }
            }

            let mut policy = ProgramPolicy::default();
            if let Some(rules_text) = item
                .pointer("/rulesOfEngagement/description")
                .and_then(Value::as_str)
            {
                policy = extract_policy_from_text(rules_text, policy);
            }

            let mut rec = ProgramRecord {
                program_id: format!("intigriti:{handle}"),
                platform: Platform::Intigriti,
                name,
                url: item
                    .pointer("/webLinks/detail")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                active,
                offers_bounty,
                managed: true,
                policy,
                payout_table: PayoutTable::default(),
                includes,
                excludes,
                scope_blake3: String::new(),
                policy_blake3: String::new(),
                fetched_at_unix: now,
            };
            finalize_program_record(&mut rec)?;
            out.push(rec);
        }

        commit_conditional_headers(state, &url, pending.etag, pending.last_modified);
        Ok(FeedFetchResult::Updated(out))
    }
}

/// Direct YesWeHack public/private programs API connector (`api.yeswehack.com/programs`).
#[derive(Clone)]
pub struct YesWeHackDirectConnector {
    client: FeedHttpClient,
    base_url: String,
    bearer_auth: Option<String>,
}

impl std::fmt::Debug for YesWeHackDirectConnector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("YesWeHackDirectConnector")
            .field("base_url", &self.base_url)
            .field(
                "bearer_auth",
                &self.bearer_auth.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

impl YesWeHackDirectConnector {
    /// Official YesWeHack API base URL.
    pub const DEFAULT_BASE_URL: &'static str = "https://api.yeswehack.com";

    /// Creates a YesWeHack connector pinned to `api.yeswehack.com` (or custom test `base_url`).
    ///
    /// # Errors
    /// Returns [`ScopeGovError::Parse`] or [`ScopeGovError::Core`].
    pub fn new(
        base_url: Option<&str>,
        api_token: Option<&str>,
        timeout: Duration,
        allow_loopback_sim: bool,
    ) -> Result<Self, ScopeGovError> {
        let base = base_url
            .unwrap_or(Self::DEFAULT_BASE_URL)
            .trim_end_matches('/')
            .to_owned();
        let host = host_from_base_url(&base)?;
        let client =
            build_feed_http_client([host], timeout, DEFAULT_FEED_USER_AGENT, allow_loopback_sim)?;
        let bearer_auth = api_token
            .filter(|t| !t.is_empty())
            .map(|t| format!("Bearer {t}"));
        Ok(Self {
            client,
            base_url: base,
            bearer_auth,
        })
    }
}

#[async_trait]
impl ScopeConnector for YesWeHackDirectConnector {
    fn id(&self) -> &'static str {
        "yeswehack_direct"
    }

    fn platform(&self) -> Option<Platform> {
        Some(Platform::YesWeHack)
    }

    async fn fetch_programs(
        &self,
        state: &mut FeedFetchState,
    ) -> Result<FeedFetchResult, ScopeGovError> {
        let url = format!("{}/programs?page=1", self.base_url);
        let Some(pending) = conditional_get_bytes(
            &self.client,
            &url,
            self.bearer_auth.as_deref(),
            state,
            MAX_FEED_RESPONSE_BYTES,
        )
        .await?
        else {
            return Ok(FeedFetchResult::NotModified);
        };

        let root: Value = serde_json::from_slice(&pending.body)?;
        let items = root
            .get("items")
            .and_then(Value::as_array)
            .or_else(|| root.as_array())
            .ok_or_else(|| {
                ScopeGovError::Parse("YesWeHack response missing `items` array".into())
            })?;
        let now = now_unix_secs();
        let mut out = Vec::with_capacity(items.len());

        for item in items {
            let slug = item
                .get("slug")
                .and_then(Value::as_str)
                .map(slugify)
                .unwrap_or_default();
            if slug.is_empty() {
                continue;
            }
            let name = item
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or(&slug)
                .to_owned();
            let offers_bounty = item.get("bounty").and_then(Value::as_bool).unwrap_or(false);
            let active = !item
                .get("disabled")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let mut includes = Vec::new();
            let mut excludes = Vec::new();
            if let Some(scopes) = item.get("scopes").and_then(Value::as_array) {
                for sc in scopes {
                    if let Some(raw) = sc.get("scope").and_then(Value::as_str) {
                        let hint = sc.get("scope_type").and_then(Value::as_str);
                        includes.push(canonicalize_scope_identifier(
                            raw,
                            hint,
                            false,
                            false,
                            offers_bounty,
                            true,
                            None,
                            None,
                        ));
                    }
                }
            }
            if let Some(oos) = item.get("out_of_scope").and_then(Value::as_array) {
                for ex in oos {
                    if let Some(raw) = ex.as_str() {
                        excludes.push(canonicalize_scope_identifier(
                            raw, None, true, false, false, false, None, None,
                        ));
                    }
                }
            }

            let mut policy = ProgramPolicy::default();
            if let Some(rules) = item.get("rules").and_then(Value::as_str) {
                policy = extract_policy_from_text(rules, policy);
            }

            let mut rec = ProgramRecord {
                program_id: format!("yeswehack:{slug}"),
                platform: Platform::YesWeHack,
                name,
                url: format!("https://yeswehack.com/programs/{slug}"),
                active,
                offers_bounty,
                managed: item
                    .get("managed")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                policy,
                payout_table: PayoutTable::default(),
                includes,
                excludes,
                scope_blake3: String::new(),
                policy_blake3: String::new(),
                fetched_at_unix: now,
            };
            finalize_program_record(&mut rec)?;
            out.push(rec);
        }

        commit_conditional_headers(state, &url, pending.etag, pending.last_modified);
        Ok(FeedFetchResult::Updated(out))
    }
}

/// Direct Immunefi public Web3 bounty JSON connector.
#[derive(Debug, Clone)]
pub struct ImmunefiDirectConnector {
    client: FeedHttpClient,
    index_url: String,
}

impl ImmunefiDirectConnector {
    /// Default public Immunefi JSON index URL.
    pub const DEFAULT_INDEX_URL: &'static str =
        "https://raw.githubusercontent.com/pratraut/immunefi-bounty-targets/main/programs.json";

    /// Creates an Immunefi connector pinned to its index host.
    ///
    /// # Errors
    /// Returns [`ScopeGovError::Parse`] or [`ScopeGovError::Core`].
    pub fn new(
        index_url: Option<&str>,
        timeout: Duration,
        allow_loopback_sim: bool,
    ) -> Result<Self, ScopeGovError> {
        let url = index_url.unwrap_or(Self::DEFAULT_INDEX_URL).to_owned();
        let host = host_from_base_url(&url)?;
        let client =
            build_feed_http_client([host], timeout, DEFAULT_FEED_USER_AGENT, allow_loopback_sim)?;
        Ok(Self {
            client,
            index_url: url,
        })
    }
}

#[async_trait]
impl ScopeConnector for ImmunefiDirectConnector {
    fn id(&self) -> &'static str {
        "immunefi_direct"
    }

    fn platform(&self) -> Option<Platform> {
        Some(Platform::Immunefi)
    }

    async fn fetch_programs(
        &self,
        state: &mut FeedFetchState,
    ) -> Result<FeedFetchResult, ScopeGovError> {
        let Some(pending) = conditional_get_bytes(
            &self.client,
            &self.index_url,
            None,
            state,
            MAX_FEED_RESPONSE_BYTES,
        )
        .await?
        else {
            return Ok(FeedFetchResult::NotModified);
        };

        let items: Vec<Value> = serde_json::from_slice(&pending.body)?;
        let now = now_unix_secs();
        let mut out = Vec::with_capacity(items.len());

        for item in items {
            let slug = item
                .get("id")
                .or_else(|| item.get("slug"))
                .and_then(Value::as_str)
                .map(slugify)
                .unwrap_or_default();
            if slug.is_empty() {
                continue;
            }
            let name = item
                .get("project")
                .or_else(|| item.get("name"))
                .and_then(Value::as_str)
                .unwrap_or(&slug)
                .to_owned();
            let max_bounty = item
                .get("maximum_reward")
                .or_else(|| item.get("maxBounty"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let offers_bounty = max_bounty > 0;

            let mut includes = Vec::new();
            if let Some(assets) = item.get("assets").and_then(Value::as_array) {
                for a in assets {
                    if let Some(raw) = a
                        .get("url")
                        .or_else(|| a.get("target"))
                        .and_then(Value::as_str)
                    {
                        let hint = a.get("type").and_then(Value::as_str);
                        let mapped_hint = if raw.contains("github.com/") {
                            Some("source_code")
                        } else {
                            hint
                        };
                        includes.push(canonicalize_scope_identifier(
                            raw,
                            mapped_hint,
                            false,
                            false,
                            offers_bounty,
                            true,
                            None,
                            None,
                        ));
                    }
                }
            }

            let max_u = max_bounty.min(u64::from(u32::MAX)) as u32;
            let payout_table = if max_u > 0 {
                let low_hi = (max_u / 50).max(1);
                let med_hi = (max_u / 10).max(low_hi);
                let high_hi = (max_u / 2).max(med_hi);
                PayoutTable {
                    low: Some((1_000.min(low_hi), low_hi)),
                    medium: Some((low_hi, med_hi)),
                    high: Some((med_hi, high_hi)),
                    critical: Some((high_hi, max_u.max(high_hi))),
                }
            } else {
                PayoutTable::default()
            };

            let mut rec = ProgramRecord {
                program_id: format!("immunefi:{slug}"),
                platform: Platform::Immunefi,
                name,
                url: format!("https://immunefi.com/bug-bounty/{slug}/"),
                active: true,
                offers_bounty,
                managed: true,
                policy: ProgramPolicy::default(),
                payout_table,
                includes,
                excludes: Vec::new(),
                scope_blake3: String::new(),
                policy_blake3: String::new(),
                fetched_at_unix: now,
            };
            finalize_program_record(&mut rec)?;
            out.push(rec);
        }

        commit_conditional_headers(state, &self.index_url, pending.etag, pending.last_modified);
        Ok(FeedFetchResult::Updated(out))
    }
}

/// Direct HackenProof public catalog connector (`hackenproof.com/programs`).
#[derive(Debug, Clone)]
pub struct HackenProofDirectConnector {
    client: FeedHttpClient,
    catalog_url: String,
}

impl HackenProofDirectConnector {
    /// Default HackenProof public programs endpoint.
    pub const DEFAULT_CATALOG_URL: &'static str = "https://hackenproof.com/api/v1/programs";

    /// Creates a HackenProof connector pinned to its catalog host.
    ///
    /// # Errors
    /// Returns [`ScopeGovError::Parse`] or [`ScopeGovError::Core`].
    pub fn new(
        catalog_url: Option<&str>,
        timeout: Duration,
        allow_loopback_sim: bool,
    ) -> Result<Self, ScopeGovError> {
        let url = catalog_url.unwrap_or(Self::DEFAULT_CATALOG_URL).to_owned();
        let host = host_from_base_url(&url)?;
        let client =
            build_feed_http_client([host], timeout, DEFAULT_FEED_USER_AGENT, allow_loopback_sim)?;
        Ok(Self {
            client,
            catalog_url: url,
        })
    }
}

#[async_trait]
impl ScopeConnector for HackenProofDirectConnector {
    fn id(&self) -> &'static str {
        "hackenproof_direct"
    }

    fn platform(&self) -> Option<Platform> {
        Some(Platform::HackenProof)
    }

    async fn fetch_programs(
        &self,
        state: &mut FeedFetchState,
    ) -> Result<FeedFetchResult, ScopeGovError> {
        let Some(pending) = conditional_get_bytes(
            &self.client,
            &self.catalog_url,
            None,
            state,
            MAX_FEED_RESPONSE_BYTES,
        )
        .await?
        else {
            return Ok(FeedFetchResult::NotModified);
        };

        let root: Value = serde_json::from_slice(&pending.body)?;
        let items = root
            .get("programs")
            .and_then(Value::as_array)
            .or_else(|| root.as_array())
            .ok_or_else(|| {
                ScopeGovError::Parse("HackenProof response missing `programs` array".into())
            })?;
        let now = now_unix_secs();
        let mut out = Vec::with_capacity(items.len());

        for item in items {
            let slug = item
                .get("slug")
                .or_else(|| item.get("id"))
                .and_then(Value::as_str)
                .map(slugify)
                .unwrap_or_default();
            if slug.is_empty() {
                continue;
            }
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or(&slug)
                .to_owned();
            let offers_bounty = item
                .get("offers_bounty")
                .and_then(Value::as_bool)
                .or_else(|| {
                    item.get("max_bounty")
                        .and_then(Value::as_u64)
                        .map(|v| v > 0)
                })
                .unwrap_or(false);

            let mut includes = Vec::new();
            let mut excludes = Vec::new();
            if let Some(scopes) = item.get("scopes").and_then(Value::as_array) {
                for sc in scopes {
                    let out_of_scope = sc
                        .get("out_of_scope")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if let Some(rule) = parse_target_entry_json(sc, out_of_scope, offers_bounty) {
                        if out_of_scope {
                            excludes.push(rule);
                        } else {
                            includes.push(rule);
                        }
                    }
                }
            }

            let mut rec = ProgramRecord {
                program_id: format!("hackenproof:{slug}"),
                platform: Platform::HackenProof,
                name,
                url: item
                    .get("url")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("https://hackenproof.com/programs/{slug}")),
                active: item.get("active").and_then(Value::as_bool).unwrap_or(true),
                offers_bounty,
                managed: true,
                policy: ProgramPolicy::default(),
                payout_table: PayoutTable::default(),
                includes,
                excludes,
                scope_blake3: String::new(),
                policy_blake3: String::new(),
                fetched_at_unix: now,
            };
            finalize_program_record(&mut rec)?;
            out.push(rec);
        }

        commit_conditional_headers(
            state,
            &self.catalog_url,
            pending.etag,
            pending.last_modified,
        );
        Ok(FeedFetchResult::Updated(out))
    }
}

/// Metadata entry parsed from `disclose.io`'s `program-list.json` (`diodb`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscloseIoEntry {
    /// Organization or program display name.
    pub program_name: String,
    /// Disclosure policy URL.
    pub policy_url: Option<String>,
    /// Optional `security.txt` URL.
    pub securitytxt_url: Option<String>,
    /// Contact email address or disclosure link.
    pub contact_email: Option<String>,
    /// PGP key URL or fingerprint.
    pub pgp_key: Option<String>,
    /// Safe harbor tier (`Full`, `Partial`, `None`, `Unknown`).
    pub safe_harbor: SafeHarborTier,
    /// Whether monetary bounty is offered.
    pub offers_bounty: Option<bool>,
    /// Preferred disclosure languages.
    pub preferred_languages: Vec<String>,
}

fn parse_safe_harbor_tier(raw: &str) -> SafeHarborTier {
    match raw.trim().to_ascii_lowercase().as_str() {
        "full" | "gold" | "gold_standard" => SafeHarborTier::Full,
        "partial" => SafeHarborTier::Partial,
        "none" | "no" => SafeHarborTier::None,
        _ => SafeHarborTier::Unknown,
    }
}

/// Connector for `disclose.io` (`diodb/program-list.json`) safe-harbor metadata enrichment.
#[derive(Debug, Clone)]
pub struct DiscloseIoConnector {
    client: FeedHttpClient,
    feed_url: String,
}

impl DiscloseIoConnector {
    /// Official `disclose.io` `diodb` JSON list URL.
    pub const DEFAULT_FEED_URL: &'static str =
        "https://raw.githubusercontent.com/disclose/diodb/master/program-list.json";

    /// Builds a `DiscloseIoConnector` pinned to `raw.githubusercontent.com` (or custom test URL).
    ///
    /// # Errors
    /// Returns [`ScopeGovError::Parse`] or [`ScopeGovError::Core`].
    pub fn new(
        feed_url: Option<&str>,
        timeout: Duration,
        allow_loopback_sim: bool,
    ) -> Result<Self, ScopeGovError> {
        let url = feed_url.unwrap_or(Self::DEFAULT_FEED_URL).to_owned();
        let host = host_from_base_url(&url)?;
        let client =
            build_feed_http_client([host], timeout, DEFAULT_FEED_USER_AGENT, allow_loopback_sim)?;
        Ok(Self {
            client,
            feed_url: url,
        })
    }

    /// Fetches and parses `disclose.io` safe-harbor metadata entries with `ETag` caching.
    ///
    /// # Errors
    /// Returns [`ScopeGovError`] on network, size-cap, or JSON parse failure.
    pub async fn fetch_entries(
        &self,
        state: &mut FeedFetchState,
    ) -> Result<Option<Vec<DiscloseIoEntry>>, ScopeGovError> {
        let Some(pending) = conditional_get_bytes(
            &self.client,
            &self.feed_url,
            None,
            state,
            MAX_FEED_RESPONSE_BYTES,
        )
        .await?
        else {
            return Ok(None);
        };
        let entries = parse_disclose_io_json(&pending.body)?;
        commit_conditional_headers(state, &self.feed_url, pending.etag, pending.last_modified);
        Ok(Some(entries))
    }

    /// Enriches a slice of [`ProgramRecord`]s in-place with matching `disclose.io` safe-harbor
    /// metadata (matching on normalized `policy_url` host/path or program name) and re-hashes `policy_blake3`.
    ///
    /// # Errors
    /// Returns [`ScopeGovError::Core`] if re-finalizing a program record fails.
    pub fn enrich_programs(
        programs: &mut [ProgramRecord],
        entries: &[DiscloseIoEntry],
    ) -> Result<usize, ScopeGovError> {
        let mut by_name: BTreeMap<String, &DiscloseIoEntry> = BTreeMap::new();
        let mut by_url: BTreeMap<String, &DiscloseIoEntry> = BTreeMap::new();
        for e in entries {
            by_name.insert(e.program_name.trim().to_ascii_lowercase(), e);
            if let Some(u) = &e.policy_url {
                by_url.insert(u.trim().trim_end_matches('/').to_ascii_lowercase(), e);
            }
        }

        let mut enriched = 0;
        for prog in programs {
            let key_url = prog.url.trim().trim_end_matches('/').to_ascii_lowercase();
            let key_name = prog.name.trim().to_ascii_lowercase();
            let matched = by_url
                .get(&key_url)
                .or_else(|| by_name.get(&key_name))
                .copied();
            if let Some(meta) = matched {
                if meta.safe_harbor != SafeHarborTier::Unknown {
                    prog.policy.safe_harbor = meta.safe_harbor;
                }
                if prog.policy.source_policy_url.is_none() {
                    prog.policy.source_policy_url = meta.policy_url.clone();
                }
                finalize_program_record(prog)?;
                enriched += 1;
            }
        }
        Ok(enriched)
    }
}

/// Parses raw `disclose.io` `program-list.json` bytes into [`DiscloseIoEntry`] items.
///
/// # Errors
/// Returns [`ScopeGovError::Json`].
pub fn parse_disclose_io_json(json_bytes: &[u8]) -> Result<Vec<DiscloseIoEntry>, ScopeGovError> {
    let items: Vec<Value> = serde_json::from_slice(json_bytes)?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let program_name = obj
            .get("program_name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        if program_name.is_empty() {
            continue;
        }
        let safe_harbor = obj
            .get("safe_harbor")
            .and_then(Value::as_str)
            .map(parse_safe_harbor_tier)
            .unwrap_or(SafeHarborTier::Unknown);
        let offers_bounty = obj.get("offers_bounty").and_then(|v| match v {
            Value::Bool(b) => Some(*b),
            Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                "yes" | "true" => Some(true),
                "no" | "false" => Some(false),
                _ => None,
            },
            _ => None,
        });
        let preferred_languages = obj
            .get("preferred_languages")
            .and_then(Value::as_str)
            .map(|s| {
                s.split(',')
                    .map(|l| l.trim().to_owned())
                    .filter(|l| !l.is_empty())
                    .collect()
            })
            .unwrap_or_default();

        out.push(DiscloseIoEntry {
            program_name,
            policy_url: obj
                .get("policy_url")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            securitytxt_url: obj
                .get("securitytxt_url")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            contact_email: obj
                .get("contact_email")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            pgp_key: obj
                .get("pgp_key")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            safe_harbor,
            offers_bounty,
            preferred_languages,
        });
    }
    Ok(out)
}

#[async_trait]
impl ScopeConnector for DiscloseIoConnector {
    fn id(&self) -> &'static str {
        "disclose_io"
    }

    fn platform(&self) -> Option<Platform> {
        None
    }

    async fn fetch_programs(
        &self,
        state: &mut FeedFetchState,
    ) -> Result<FeedFetchResult, ScopeGovError> {
        let Some(entries) = self.fetch_entries(state).await? else {
            return Ok(FeedFetchResult::NotModified);
        };
        let now = now_unix_secs();
        let mut records = Vec::with_capacity(entries.len());
        for e in entries {
            let slug = slugify(&e.program_name);
            if slug.is_empty() {
                continue;
            }
            let policy = ProgramPolicy {
                safe_harbor: e.safe_harbor,
                source_policy_url: e.policy_url.clone(),
                ..ProgramPolicy::default()
            };
            let mut rec = ProgramRecord {
                program_id: format!("custom:{slug}"),
                platform: Platform::Custom,
                name: e.program_name,
                url: e.policy_url.unwrap_or_default(),
                active: true,
                offers_bounty: e.offers_bounty.unwrap_or(false),
                managed: false,
                policy,
                payout_table: PayoutTable::default(),
                includes: Vec::new(),
                excludes: Vec::new(),
                scope_blake3: String::new(),
                policy_blake3: String::new(),
                fetched_at_unix: now,
            };
            finalize_program_record(&mut rec)?;
            records.push(rec);
        }
        Ok(FeedFetchResult::Updated(records))
    }
}

/// Parsed RFC 9116 `/.well-known/security.txt` disclosure policy document.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecurityTxtDocument {
    /// `Contact:` entries (mailto / https / tel).
    pub contacts: Vec<String>,
    /// `Expires:` RFC 3339 string, if present.
    pub expires_raw: Option<String>,
    /// Parsed `Expires:` UNIX timestamp in seconds.
    pub expires_unix: Option<i64>,
    /// `Policy:` URLs.
    pub policies: Vec<String>,
    /// `Encryption:` PGP key URLs.
    pub encryptions: Vec<String>,
    /// `Canonical:` URLs.
    pub canonicals: Vec<String>,
    /// `Preferred-Languages:` tags.
    pub preferred_languages: Vec<String>,
    /// `Acknowledgments:` URLs.
    pub acknowledgments: Vec<String>,
    /// `Hiring:` URLs.
    pub hiring: Vec<String>,
    /// True if wrapped in a PGP clearsigned armor envelope (`-----BEGIN PGP SIGNED MESSAGE-----`).
    pub pgp_clearsigned: bool,
}

impl SecurityTxtDocument {
    /// Returns `true` if `Expires:` is present and strictly after `now_unix`.
    #[must_use]
    pub fn is_unexpired(&self, now_unix: i64) -> bool {
        self.expires_unix.is_some_and(|exp| exp > now_unix)
    }
}

/// Parses an RFC 9116 `security.txt` document (including PGP clearsigned wrappers).
#[must_use]
pub fn parse_security_txt(raw: &str) -> SecurityTxtDocument {
    let mut doc = SecurityTxtDocument::default();
    let mut in_pgp_sig = false;

    for raw_line in raw.lines() {
        let line = raw_line.trim();
        if line == "-----BEGIN PGP SIGNED MESSAGE-----" {
            doc.pgp_clearsigned = true;
            continue;
        }
        if line == "-----BEGIN PGP SIGNATURE-----" {
            in_pgp_sig = true;
            continue;
        }
        if in_pgp_sig {
            continue;
        }
        if line.is_empty() || line.starts_with('#') || line.starts_with("Hash:") {
            continue;
        }
        let Some((field, val_raw)) = line.split_once(':') else {
            continue;
        };
        let val = val_raw.trim();
        if val.is_empty() {
            continue;
        }
        match field.trim().to_ascii_lowercase().as_str() {
            "contact" => doc.contacts.push(val.to_owned()),
            "expires" => {
                doc.expires_raw = Some(val.to_owned());
                if let Ok(ts) = parse_rfc3339_to_unix_secs(val) {
                    doc.expires_unix = Some(ts);
                }
            }
            "policy" => doc.policies.push(val.to_owned()),
            "encryption" => doc.encryptions.push(val.to_owned()),
            "canonical" => doc.canonicals.push(val.to_owned()),
            "acknowledgments" => doc.acknowledgments.push(val.to_owned()),
            "hiring" => doc.hiring.push(val.to_owned()),
            "preferred-languages" => {
                for lang in val.split(',') {
                    let l = lang.trim();
                    if !l.is_empty() {
                        doc.preferred_languages.push(l.to_owned());
                    }
                }
            }
            _ => {}
        }
    }

    doc
}

/// Target-touching RFC 9116 `/.well-known/security.txt` fetcher backed strictly by
/// [`lodestone_core::ScopedHttpClient`] (`PinnedScopeResolver` + `redirect::Policy::none()`).
#[derive(Debug, Clone)]
pub struct SecurityTxtFetcher {
    client: ScopedHttpClient,
}

impl SecurityTxtFetcher {
    /// Builds a scoped `security.txt` fetcher bound to `scope`.
    ///
    /// # Errors
    /// Returns [`ScopeGovError::Core`] if client construction fails.
    pub fn new(
        scope: Arc<dyn ScopeEvaluator>,
        timeout: Duration,
        allow_loopback_sim: bool,
    ) -> Result<Self, ScopeGovError> {
        let client = build_scoped_http_client(
            scope,
            ScopeAction::Passive,
            timeout,
            DEFAULT_FEED_USER_AGENT,
            allow_loopback_sim,
        )?;
        Ok(Self { client })
    }

    /// Fetches and parses `/.well-known/security.txt` from an in-scope `origin_url`
    /// (e.g. `"https://example.com"`).
    ///
    /// # Errors
    /// Returns [`ScopeGovError::Core`] if `origin_url` violates scope/hard-blocks, or
    /// [`ScopeGovError::Http`] / [`ScopeGovError::ResponseTooLarge`].
    pub async fn fetch_for_origin(
        &self,
        origin_url: &str,
    ) -> Result<Option<SecurityTxtDocument>, ScopeGovError> {
        let url = format!(
            "{}/.well-known/security.txt",
            origin_url.trim_end_matches('/')
        );
        let resp =
            self.client.get(&url)?.send().await.map_err(|e| {
                ScopeGovError::Http(format!("security.txt GET `{url}` failed: {e}"))
            })?;

        if resp.status() == StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !resp.status().is_success() {
            return Err(ScopeGovError::Http(format!(
                "security.txt GET `{url}` returned HTTP {}",
                resp.status().as_u16()
            )));
        }
        let bytes = read_response_bounded(resp, MAX_SECURITY_TXT_BYTES).await?;
        let text = String::from_utf8_lossy(&bytes);
        Ok(Some(parse_security_txt(&text)))
    }
}

/// Offline / air-gapped JSON and TOML fixture connector (`LocalFixtureConnector`) for
/// deterministic testing, local engagements, and `lodestone demo`.
#[derive(Debug, Clone)]
pub struct LocalFixtureConnector {
    source: FixtureSource,
}

#[derive(Debug, Clone)]
enum FixtureSource {
    File(PathBuf),
    Records(Vec<ProgramRecord>),
}

#[derive(Debug, Deserialize)]
struct TomlFixtureEnvelope {
    programs: Vec<ProgramRecord>,
}

fn parse_toml_fixture_bytes(bytes: &[u8]) -> Result<Vec<ProgramRecord>, ScopeGovError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| ScopeGovError::Parse(format!("TOML fixture is not valid UTF-8: {e}")))?;
    if let Ok(mut env) = toml::from_str::<TomlFixtureEnvelope>(text) {
        for rec in &mut env.programs {
            finalize_program_record(rec)?;
        }
        return Ok(env.programs);
    }
    if let Ok(mut single) = toml::from_str::<ProgramRecord>(text) {
        finalize_program_record(&mut single)?;
        return Ok(vec![single]);
    }
    let toml_val: toml::Value = toml::from_str(text)
        .map_err(|e| ScopeGovError::Parse(format!("invalid TOML fixture: {e}")))?;
    let json_val = serde_json::to_value(toml_val)?;
    let arr_val = if let Some(progs) = json_val.get("programs").and_then(Value::as_array) {
        Value::Array(progs.clone())
    } else if json_val.is_object() {
        Value::Array(vec![json_val])
    } else {
        return Err(ScopeGovError::Parse(
            "TOML fixture must be a ProgramRecord table or contain a `[[programs]]` array".into(),
        ));
    };
    let plat = arr_val
        .as_array()
        .and_then(|arr| arr.first())
        .and_then(|v| v.get("platform"))
        .and_then(Value::as_str)
        .map(parse_platform_str)
        .unwrap_or(Platform::Custom);
    let encoded = serde_json::to_vec(&arr_val)?;
    parse_bounty_targets_platform_json(plat, &encoded, now_unix_secs())
}

impl LocalFixtureConnector {
    /// Creates a connector that reads a JSON or TOML fixture of [`ProgramRecord`]s (or
    /// simplified platform scope definitions) from `path`.
    #[must_use]
    pub fn from_file(path: PathBuf) -> Self {
        Self {
            source: FixtureSource::File(path),
        }
    }

    /// Creates an in-memory connector returning `records`.
    #[must_use]
    pub fn from_records(records: Vec<ProgramRecord>) -> Self {
        Self {
            source: FixtureSource::Records(records),
        }
    }
}

#[async_trait]
impl ScopeConnector for LocalFixtureConnector {
    fn id(&self) -> &'static str {
        "local_fixture"
    }

    fn platform(&self) -> Option<Platform> {
        None
    }

    async fn fetch_programs(
        &self,
        _state: &mut FeedFetchState,
    ) -> Result<FeedFetchResult, ScopeGovError> {
        match &self.source {
            FixtureSource::Records(records) => {
                let mut cloned = records.clone();
                for rec in &mut cloned {
                    if rec.scope_blake3.is_empty() || rec.policy_blake3.is_empty() {
                        finalize_program_record(rec)?;
                    }
                }
                Ok(FeedFetchResult::Updated(cloned))
            }
            FixtureSource::File(path) => {
                let file = tokio::fs::File::open(path).await?;
                let mut bytes = Vec::new();
                file.take(MAX_FEED_RESPONSE_BYTES.saturating_add(1))
                    .read_to_end(&mut bytes)
                    .await?;
                if bytes.len() as u64 > MAX_FEED_RESPONSE_BYTES {
                    return Err(ScopeGovError::ResponseTooLarge {
                        actual: bytes.len() as u64,
                        limit: MAX_FEED_RESPONSE_BYTES,
                    });
                }
                let is_toml_ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("toml"));
                if is_toml_ext {
                    let parsed = parse_toml_fixture_bytes(&bytes)?;
                    return Ok(FeedFetchResult::Updated(parsed));
                }
                if let Ok(mut records) = serde_json::from_slice::<Vec<ProgramRecord>>(&bytes) {
                    for rec in &mut records {
                        finalize_program_record(rec)?;
                    }
                    return Ok(FeedFetchResult::Updated(records));
                }
                // Fallback: single ProgramRecord JSON object.
                if let Ok(mut single) = serde_json::from_slice::<ProgramRecord>(&bytes) {
                    finalize_program_record(&mut single)?;
                    return Ok(FeedFetchResult::Updated(vec![single]));
                }
                // Fallback: bounty-targets-data array with `"platform"` hint.
                let items: Vec<Value> = serde_json::from_slice(&bytes)?;
                let plat = items
                    .first()
                    .and_then(|v| v.get("platform"))
                    .and_then(Value::as_str)
                    .map(parse_platform_str)
                    .unwrap_or(Platform::Custom);
                let parsed = parse_bounty_targets_platform_json(plat, &bytes, now_unix_secs())?;
                Ok(FeedFetchResult::Updated(parsed))
            }
        }
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use lodestone_core::CoreError;

    #[test]
    fn parse_platform_str_and_safe_harbor_and_base64_and_error_variants() {
        assert_eq!(parse_platform_str("hackerone"), Platform::HackerOne);
        assert_eq!(parse_platform_str("h1"), Platform::HackerOne);
        assert_eq!(parse_platform_str("bugcrowd"), Platform::Bugcrowd);
        assert_eq!(parse_platform_str("bc"), Platform::Bugcrowd);
        assert_eq!(parse_platform_str("intigriti"), Platform::Intigriti);
        assert_eq!(parse_platform_str("yeswehack"), Platform::YesWeHack);
        assert_eq!(parse_platform_str("ywh"), Platform::YesWeHack);
        assert_eq!(parse_platform_str("federacy"), Platform::Federacy);
        assert_eq!(parse_platform_str("immunefi"), Platform::Immunefi);
        assert_eq!(parse_platform_str("hackenproof"), Platform::HackenProof);
        assert_eq!(parse_platform_str("bugbountych"), Platform::BugBountyCh);
        assert_eq!(parse_platform_str("unknown"), Platform::Custom);

        assert_eq!(parse_safe_harbor_tier("full"), SafeHarborTier::Full);
        assert_eq!(parse_safe_harbor_tier("gold"), SafeHarborTier::Full);
        assert_eq!(parse_safe_harbor_tier("partial"), SafeHarborTier::Partial);
        assert_eq!(parse_safe_harbor_tier("none"), SafeHarborTier::None);
        assert_eq!(parse_safe_harbor_tier("no"), SafeHarborTier::None);
        assert_eq!(parse_safe_harbor_tier("other"), SafeHarborTier::Unknown);

        assert_eq!(encode_base64_standard(b"a"), "YQ==");
        assert_eq!(encode_base64_standard(b"ab"), "YWI=");
        assert_eq!(encode_base64_standard(b"abc"), "YWJj");

        // Production constructors & trait metadata coverage (no network I/O).
        let btd = BountyTargetsDataConnector::new(Duration::from_secs(5))
            .expect("btd")
            .with_platforms(vec![Platform::HackerOne, Platform::Custom])
            .with_max_response_bytes(1024);
        assert_eq!(btd.id(), "bounty_targets_data");
        assert_eq!(btd.platform(), None);

        let h1 = HackerOneDirectConnector::new(
            None,
            Some("u"),
            Some("t"),
            Duration::from_secs(5),
            false,
        )
        .expect("h1");
        assert_eq!(h1.id(), "hackerone_direct");
        assert_eq!(h1.platform(), Some(Platform::HackerOne));
        assert!(format!("{h1:?}").contains("[REDACTED]"));

        let bc = BugcrowdDirectConnector::new(None, Duration::from_secs(5), false).expect("bc");
        assert_eq!(bc.id(), "bugcrowd_direct");
        assert_eq!(bc.platform(), Some(Platform::Bugcrowd));

        let inti = IntigritiDirectConnector::new(None, Some("tok"), Duration::from_secs(5), false)
            .expect("inti");
        assert_eq!(inti.id(), "intigriti_direct");
        assert_eq!(inti.platform(), Some(Platform::Intigriti));
        assert!(format!("{inti:?}").contains("[REDACTED]"));

        let ywh = YesWeHackDirectConnector::new(None, Some("tok"), Duration::from_secs(5), false)
            .expect("ywh");
        assert_eq!(ywh.id(), "yeswehack_direct");
        assert_eq!(ywh.platform(), Some(Platform::YesWeHack));
        assert!(format!("{ywh:?}").contains("[REDACTED]"));

        let imm = ImmunefiDirectConnector::new(None, Duration::from_secs(5), false).expect("imm");
        assert_eq!(imm.id(), "immunefi_direct");
        assert_eq!(imm.platform(), Some(Platform::Immunefi));

        let hp = HackenProofDirectConnector::new(None, Duration::from_secs(5), false).expect("hp");
        assert_eq!(hp.id(), "hackenproof_direct");
        assert_eq!(hp.platform(), Some(Platform::HackenProof));

        let dio = DiscloseIoConnector::new(None, Duration::from_secs(5), false).expect("dio");
        assert_eq!(dio.id(), "disclose_io");
        assert_eq!(dio.platform(), None);

        let loc = LocalFixtureConnector::from_records(Vec::new());
        assert_eq!(loc.id(), "local_fixture");
        assert_eq!(loc.platform(), None);

        // ScopeGovError variants Display coverage.
        let _ = ScopeGovError::Core(CoreError::Http("x".into())).to_string();
        let _ = ScopeGovError::Io(std::io::Error::other("io")).to_string();
        let _ = ScopeGovError::Json(serde_json::from_str::<Value>("{").unwrap_err()).to_string();
        let _ = ScopeGovError::ExportValidation("bad".into()).to_string();
        let _ = ScopeGovError::Chaos(crate::error::ChaosError::Http("c".into())).to_string();
    }
}
