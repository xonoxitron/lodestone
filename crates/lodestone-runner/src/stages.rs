//! Passive Asset Inventory, Post-DNS Fail-Closed Gate, Captured Telemetry Normalizer,
//! and Zero-`serde_yaml` Read-Only Template Metadata Indexer.
//!
//! All stages operate strictly within defensive asset inventory & compliance boundaries:
//! - [`PassiveSubdomainStage`] + [`ChaosCliAdapter`]: passive FQDN discovery (`subfinder` +
//!   env-only `chaos` with zero-key graceful fallback), filtering every output FQDN through
//!   [`ScopeEvaluator`].
//! - [`DnsGateStage`] + [`AsnMapEnricher`]: validates **every `cname[]` hop** and **100% of
//!   `a[]`/`aaaa[]` RRs** against [`ScopeEvaluator`] and unconditional hard-blocks.
//! - [`TelemetryIngestStage`]: passively normalizes captured `tlsx`/`httpx`/`katana`/`nuclei`
//!   JSONL and OASIS SARIF 2.1.0 records into [`AssetObservables`], [`GraphNode`]/[`GraphEdge`]
//!   with `scope_distance`, and secret-redacted [`Finding`] candidates.
//! - [`TemplateMetadataIndex`]: zero-`serde_yaml` read-only YAML template metadata indexer
//!   and catalog differ for operator review.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Read;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use ipnet::IpNet;
use lodestone_core::{
    blake3_hex, canonical_finding_key, deterministic_graph_node_id, is_hard_blocked_hostname,
    is_hard_blocked_ip, now_unix_secs, validate_resolved_rrset, AdapterStatus, AssetObservables,
    CommandExecutor, DeltaEvent, DeltaEventKind, ExcavatedArtifact, Finding, FindingSeverity,
    FindingStatus, GraphEdge, GraphNode, Platform, ScopeAction, ScopeCandidate, ScopeDecision,
    ScopeDenyReason, ScopeEvaluator, SecretRedactor, Stage, StageAdapter, StageContext, StageError,
    StageInput, StageOutput, StageStats, Trusted,
};
use serde_json::Value;
use tokio::sync::mpsc;
use url::Url;
use zeroize::Zeroizing;

use crate::subprocess::{build_budgeted_command_spec, BinaryRegistry};

/// Maximum template YAML file size read by [`TemplateMetadataIndex`] (`512 KiB`).
const MAX_TEMPLATE_FILE_BYTES: u64 = 512 * 1024;

/// Environment-only credential provider for [`ChaosCliAdapter`].
///
/// Reads `PDCP_API_KEY` (preferred) or `CHAOS_KEY` from process environment without ever
/// exposing keys in CLI arguments or logs.
#[derive(Clone)]
pub enum ChaosKeySource {
    /// Read `PDCP_API_KEY` or `CHAOS_KEY` from the host process environment at runtime.
    ProcessEnv,
    /// Explicit test-only override wrapped in [`Zeroizing`] (`None` simulates zero-key mode).
    Fixed(Option<Zeroizing<String>>),
}

impl std::fmt::Debug for ChaosKeySource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ProcessEnv => f.write_str("ChaosKeySource::ProcessEnv"),
            Self::Fixed(Some(_)) => f.write_str("ChaosKeySource::Fixed([REDACTED])"),
            Self::Fixed(None) => f.write_str("ChaosKeySource::Fixed(None)"),
        }
    }
}

impl ChaosKeySource {
    fn resolve_key(&self) -> Option<(String, Zeroizing<String>)> {
        match self {
            Self::ProcessEnv => {
                if let Ok(v) = std::env::var("PDCP_API_KEY") {
                    let trimmed = v.trim();
                    if !trimmed.is_empty() {
                        return Some(("PDCP_API_KEY".into(), Zeroizing::new(trimmed.to_owned())));
                    }
                }
                if let Ok(v) = std::env::var("CHAOS_KEY") {
                    let trimmed = v.trim();
                    if !trimmed.is_empty() {
                        return Some(("CHAOS_KEY".into(), Zeroizing::new(trimmed.to_owned())));
                    }
                }
                None
            }
            Self::Fixed(opt) => opt
                .as_ref()
                .filter(|v| !v.trim().is_empty())
                .map(|v| ("PDCP_API_KEY".into(), Zeroizing::new(v.trim().to_owned()))),
        }
    }
}

/// Passive `chaos` CLI adapter (`chaos -dL <file> -silent -duc`) using env-only
/// `PDCP_API_KEY`/`CHAOS_KEY` injection and graceful zero-key fallback.
pub struct ChaosCliAdapter {
    executor: Arc<dyn CommandExecutor>,
    registry: BinaryRegistry,
    key_source: ChaosKeySource,
    timeout_secs: u64,
}

impl std::fmt::Debug for ChaosCliAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChaosCliAdapter")
            .field("has_key", &self.key_source.resolve_key().is_some())
            .field("timeout_secs", &self.timeout_secs)
            .finish()
    }
}

impl ChaosCliAdapter {
    /// Creates a new [`ChaosCliAdapter`] reading credentials strictly from process environment.
    #[must_use]
    pub fn new(executor: Arc<dyn CommandExecutor>, registry: BinaryRegistry) -> Self {
        Self {
            executor,
            registry,
            key_source: ChaosKeySource::ProcessEnv,
            timeout_secs: 60,
        }
    }

    /// Overrides the credential source (primarily for isolated zero-key / streaming unit tests).
    #[must_use]
    pub fn with_key_source(mut self, source: ChaosKeySource) -> Self {
        self.key_source = source;
        self
    }

    /// Overrides the subprocess wall-clock timeout in seconds.
    #[must_use]
    pub fn with_timeout_secs(mut self, secs: u64) -> Self {
        self.timeout_secs = secs.max(1);
        self
    }

    /// Returns `true` when an environment API key is configured.
    #[must_use]
    pub fn has_api_key(&self) -> bool {
        self.key_source.resolve_key().is_some()
    }
}

#[async_trait]
impl StageAdapter for ChaosCliAdapter {
    fn id(&self) -> &'static str {
        "chaos_cli"
    }

    fn stage(&self) -> Stage {
        Stage::PassiveRecon
    }

    fn binary_name(&self) -> Option<&'static str> {
        Some("chaos")
    }

    async fn health_check(&self) -> AdapterStatus {
        let Some(info) = self.registry.resolve("chaos") else {
            return AdapterStatus::DegradedNative {
                reason: "chaos binary not installed; passive fallback active".into(),
            };
        };
        if !self.has_api_key() {
            return AdapterStatus::DegradedNative {
                reason: "PDCP_API_KEY/CHAOS_KEY not set; zero-key graceful fallback active".into(),
            };
        }
        AdapterStatus::Ready {
            location: info.path.display().to_string(),
            version: info.version,
        }
    }

    async fn execute(
        &self,
        ctx: &StageContext,
        inputs: &[StageInput],
        tx: mpsc::Sender<StageOutput>,
    ) -> Result<StageStats, StageError> {
        let started = Instant::now();
        let mut stats = StageStats::default();

        // Zero-key graceful fallback: never fail the pipeline when key or binary is absent.
        let Some((env_name, api_key)) = self.key_source.resolve_key() else {
            stats.inputs_skipped = inputs.len() as u64;
            stats.elapsed_ms = started.elapsed().as_millis() as u64;
            return Ok(stats);
        };
        let Some(bin) = self.registry.resolve("chaos") else {
            stats.inputs_skipped = inputs.len() as u64;
            stats.elapsed_ms = started.elapsed().as_millis() as u64;
            return Ok(stats);
        };

        let (domains, skipped) = filter_passive_seed_domains(inputs, ctx.scope.as_ref());
        stats.inputs_skipped += skipped;
        stats.inputs_processed = domains.len() as u64;
        if domains.is_empty() {
            stats.elapsed_ms = started.elapsed().as_millis() as u64;
            return Ok(stats);
        }

        let seed_file = write_scoped_temp_list(&ctx.scratch_dir, "chaos_domains", &domains)?;
        let args = vec![
            "-dL".into(),
            seed_file.path().display().to_string(),
            "-silent".into(),
            "-duc".into(),
        ];

        // Inject key EXCLUSIVELY via child process env (never CLI args!).
        let mut env = BTreeMap::new();
        env.insert(env_name, api_key.as_str().to_owned());
        env.insert("PDCP_API_KEY".into(), api_key.as_str().to_owned());

        let spec =
            build_budgeted_command_spec(bin.path, args, env, self.timeout_secs, ctx.pod_budget);
        let result = self
            .executor
            .run(Trusted::new(spec), ctx.cancel.clone())
            .await?;
        if result.exit_code != Some(0) {
            return Err(StageError::ExecutionFailed(format!(
                "chaos exited with status {:?}: {}",
                result.exit_code, result.stderr_tail
            )));
        }
        stats.parse_drop_count += result.dropped_lines;

        let mut seen = BTreeSet::new();
        for raw_line in result.stdout_lines {
            if ctx.cancel.is_cancelled() {
                break;
            }
            let Some(host) = normalize_valid_fqdn(&raw_line) else {
                stats.parse_drop_count += 1;
                continue;
            };
            if is_hard_blocked_hostname(&host, ctx.scope.allow_loopback_sim()) {
                stats.inputs_skipped += 1;
                continue;
            }
            if !ctx
                .scope
                .evaluate(
                    &ScopeCandidate::Host { host: host.clone() },
                    ScopeAction::Passive,
                )
                .is_allowed()
            {
                stats.inputs_skipped += 1;
                continue;
            }
            if seen.insert(host.clone()) {
                let sent = tokio::select! {
                    () = ctx.cancel.cancelled() => false,
                    res = tx.send(StageOutput::DiscoveredHost {
                        host,
                        source: "chaos".into(),
                        hop_depth: 1,
                    }) => res.is_ok(),
                };
                if !sent {
                    break;
                }
                stats.outputs_emitted += 1;
            }
        }

        stats.elapsed_ms = started.elapsed().as_millis() as u64;
        Ok(stats)
    }
}

/// Passive subdomain inventory stage combining `subfinder -dL <file> -oJ -cs -silent -nc -duc`
/// with optional [`ChaosCliAdapter`] enrichment, enforcing [`ScopeEvaluator`] on EVERY output FQDN.
pub struct PassiveSubdomainStage {
    executor: Arc<dyn CommandExecutor>,
    registry: BinaryRegistry,
    chaos: ChaosCliAdapter,
    timeout_secs: u64,
}

impl std::fmt::Debug for PassiveSubdomainStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PassiveSubdomainStage")
            .field("chaos", &self.chaos)
            .field("timeout_secs", &self.timeout_secs)
            .finish()
    }
}

impl PassiveSubdomainStage {
    /// Creates a new [`PassiveSubdomainStage`].
    #[must_use]
    pub fn new(executor: Arc<dyn CommandExecutor>, registry: BinaryRegistry) -> Self {
        let chaos = ChaosCliAdapter::new(Arc::clone(&executor), registry.clone());
        Self {
            executor,
            registry,
            chaos,
            timeout_secs: 120,
        }
    }

    /// Configures the embedded [`ChaosCliAdapter`] (e.g., to inject a test [`ChaosKeySource`]).
    #[must_use]
    pub fn with_chaos_adapter(mut self, chaos: ChaosCliAdapter) -> Self {
        self.chaos = chaos;
        self
    }
}

#[async_trait]
impl StageAdapter for PassiveSubdomainStage {
    fn id(&self) -> &'static str {
        "passive_subdomain"
    }

    fn stage(&self) -> Stage {
        Stage::PassiveRecon
    }

    fn binary_name(&self) -> Option<&'static str> {
        Some("subfinder")
    }

    async fn health_check(&self) -> AdapterStatus {
        match self.registry.resolve("subfinder") {
            Some(info) => AdapterStatus::Ready {
                location: info.path.display().to_string(),
                version: info.version,
            },
            None => self.chaos.health_check().await,
        }
    }

    async fn execute(
        &self,
        ctx: &StageContext,
        inputs: &[StageInput],
        tx: mpsc::Sender<StageOutput>,
    ) -> Result<StageStats, StageError> {
        let started = Instant::now();
        let mut stats = StageStats::default();
        let (domains, skipped) = filter_passive_seed_domains(inputs, ctx.scope.as_ref());
        stats.inputs_skipped += skipped;
        stats.inputs_processed = domains.len() as u64;
        if domains.is_empty() {
            stats.elapsed_ms = started.elapsed().as_millis() as u64;
            return Ok(stats);
        }

        let mut dedup_hosts: BTreeSet<String> = BTreeSet::new();

        // 1. Run `subfinder -dL <file> -oJ -cs -silent -nc -duc` if installed.
        if let Some(subfinder_bin) = self.registry.resolve("subfinder") {
            let seed_file =
                write_scoped_temp_list(&ctx.scratch_dir, "subfinder_domains", &domains)?;
            let args = vec![
                "-dL".into(),
                seed_file.path().display().to_string(),
                "-oJ".into(),
                "-cs".into(),
                "-silent".into(),
                "-nc".into(),
                "-duc".into(),
            ];
            let spec = build_budgeted_command_spec(
                subfinder_bin.path,
                args,
                BTreeMap::new(),
                self.timeout_secs,
                ctx.pod_budget,
            );
            let res = self
                .executor
                .run(Trusted::new(spec), ctx.cancel.clone())
                .await?;
            if res.exit_code != Some(0) {
                return Err(StageError::ExecutionFailed(format!(
                    "subfinder exited with status {:?}: {}",
                    res.exit_code, res.stderr_tail
                )));
            }
            stats.parse_drop_count += res.dropped_lines;

            for line in res.stdout_lines {
                if ctx.cancel.is_cancelled() {
                    break;
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                    stats.parse_drop_count += 1;
                    continue;
                };
                let Some(raw_host) = val.get("host").and_then(Value::as_str) else {
                    stats.parse_drop_count += 1;
                    continue;
                };
                let Some(host) = normalize_valid_fqdn(raw_host) else {
                    stats.parse_drop_count += 1;
                    continue;
                };
                if is_hard_blocked_hostname(&host, ctx.scope.allow_loopback_sim()) {
                    stats.inputs_skipped += 1;
                    continue;
                }
                if !ctx
                    .scope
                    .evaluate(
                        &ScopeCandidate::Host { host: host.clone() },
                        ScopeAction::Passive,
                    )
                    .is_allowed()
                {
                    stats.inputs_skipped += 1;
                    continue;
                }
                let source = val
                    .get("source")
                    .and_then(Value::as_str)
                    .map(|s| format!("subfinder:{s}"))
                    .unwrap_or_else(|| "subfinder".into());

                if dedup_hosts.insert(host.clone()) {
                    let sent = tokio::select! {
                        () = ctx.cancel.cancelled() => false,
                        res = tx.send(StageOutput::DiscoveredHost {
                            host,
                            source,
                            hop_depth: 1,
                        }) => res.is_ok(),
                    };
                    if !sent {
                        break;
                    }
                    stats.outputs_emitted += 1;
                }
            }
        }

        // 2. Run ChaosCliAdapter CONCURRENTLY with draining `chaos_rx` so >256 Chaos subdomains
        //    never deadlock the bounded channel, honoring `ctx.cancel` on both producer and consumer.
        let (chaos_tx, mut chaos_rx) = mpsc::channel(256);
        let chaos_fut = self.chaos.execute(ctx, inputs, chaos_tx);
        let drain_fut = async {
            let mut emitted: u64 = 0;
            loop {
                let maybe_item = tokio::select! {
                    () = ctx.cancel.cancelled() => None,
                    item = chaos_rx.recv() => item,
                };
                let Some(item) = maybe_item else {
                    break;
                };
                if let StageOutput::DiscoveredHost {
                    host,
                    source,
                    hop_depth,
                } = item
                {
                    if dedup_hosts.insert(host.clone()) {
                        let sent = tokio::select! {
                            () = ctx.cancel.cancelled() => false,
                            res = tx.send(StageOutput::DiscoveredHost {
                                host,
                                source,
                                hop_depth,
                            }) => res.is_ok(),
                        };
                        if !sent {
                            break;
                        }
                        emitted += 1;
                    }
                }
            }
            emitted
        };
        let (chaos_res, chaos_emitted) = tokio::join!(chaos_fut, drain_fut);
        let chaos_stats = chaos_res?;
        stats.parse_drop_count += chaos_stats.parse_drop_count;
        stats.outputs_emitted += chaos_emitted;

        stats.elapsed_ms = started.elapsed().as_millis() as u64;
        Ok(stats)
    }
}

/// Enrichment metadata returned by [`AsnMapEnricher`] for a resolved public IP.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsnEnrichment {
    /// Autonomous System Number (numeric, e.g. `13335`).
    pub asn: u32,
    /// Matched IP prefix CIDR string (e.g. `"104.16.0.0/13"`).
    pub cidr: String,
    /// Optional AS organization name.
    pub org: Option<String>,
}

#[derive(Debug, Default, Clone, Copy)]
struct RadixNode {
    children: [Option<usize>; 2],
    record_idx: Option<usize>,
}

#[derive(Debug, Clone)]
struct AsnRecord {
    asn: u32,
    cidr: String,
    org: Option<String>,
}

/// Binary radix-trie prefix-lookup table populated from `asnmap -json` JSONL output for
/// `O(32)`/`O(128)` longest-prefix CIDR/ASN enrichment with zero re-sorting.
#[derive(Debug, Clone)]
pub struct AsnMapEnricher {
    v4_nodes: Vec<RadixNode>,
    v6_nodes: Vec<RadixNode>,
    records: Vec<AsnRecord>,
}

impl Default for AsnMapEnricher {
    fn default() -> Self {
        Self {
            v4_nodes: vec![RadixNode::default()],
            v6_nodes: vec![RadixNode::default()],
            records: Vec::new(),
        }
    }
}

impl AsnMapEnricher {
    /// Creates an empty [`AsnMapEnricher`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a validated CIDR prefix mapped to `asn` and optional `org` in `O(prefix_len)`.
    pub fn insert_cidr(&mut self, cidr: IpNet, asn: u32, org: Option<String>) {
        let rec_idx = self.records.len();
        self.records.push(AsnRecord {
            asn,
            cidr: cidr.to_string(),
            org,
        });
        match cidr {
            IpNet::V4(v4_net) => {
                let bits = u32::from(v4_net.network());
                let prefix_len = usize::from(v4_net.prefix_len()).min(32);
                let mut cur = 0_usize;
                for depth in 0..prefix_len {
                    let bit = ((bits >> (31 - depth)) & 1) as usize;
                    let next = match self.v4_nodes[cur].children[bit] {
                        Some(idx) => idx,
                        None => {
                            let idx = self.v4_nodes.len();
                            self.v4_nodes.push(RadixNode::default());
                            self.v4_nodes[cur].children[bit] = Some(idx);
                            idx
                        }
                    };
                    cur = next;
                }
                self.v4_nodes[cur].record_idx = Some(rec_idx);
            }
            IpNet::V6(v6_net) => {
                let bits = u128::from(v6_net.network());
                let prefix_len = usize::from(v6_net.prefix_len()).min(128);
                let mut cur = 0_usize;
                for depth in 0..prefix_len {
                    let bit = ((bits >> (127 - depth)) & 1) as usize;
                    let next = match self.v6_nodes[cur].children[bit] {
                        Some(idx) => idx,
                        None => {
                            let idx = self.v6_nodes.len();
                            self.v6_nodes.push(RadixNode::default());
                            self.v6_nodes[cur].children[bit] = Some(idx);
                            idx
                        }
                    };
                    cur = next;
                }
                self.v6_nodes[cur].record_idx = Some(rec_idx);
            }
        }
    }

    /// Parses `asnmap -json` JSONL lines and populates an [`AsnMapEnricher`], returning
    /// `(enricher, parse_drop_count)`.
    #[must_use]
    pub fn from_asnmap_jsonl(lines: &[String]) -> (Self, u64) {
        let mut enricher = Self::new();
        let mut dropped = 0_u64;
        for line in lines {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                dropped += 1;
                continue;
            };
            let Some(asn) = parse_asn_field(&val) else {
                dropped += 1;
                continue;
            };
            let org = val
                .get("as_name")
                .or_else(|| val.get("org"))
                .and_then(Value::as_str)
                .map(str::to_owned);

            let mut added_any = false;
            if let Some(ranges) = val.get("as_range").and_then(Value::as_array) {
                for r in ranges.iter().filter_map(Value::as_str) {
                    if let Ok(net) = r.parse::<IpNet>() {
                        enricher.insert_cidr(net, asn, org.clone());
                        added_any = true;
                    }
                }
            }
            if let Some(cidr_str) = val.get("cidr").and_then(Value::as_str) {
                if let Ok(net) = cidr_str.parse::<IpNet>() {
                    enricher.insert_cidr(net, asn, org.clone());
                    added_any = true;
                }
            }
            if !added_any {
                dropped += 1;
            }
        }
        (enricher, dropped)
    }

    /// Looks up the most specific (longest-prefix) CIDR/ASN entry covering `ip` in `O(32)`/`O(128)`.
    #[must_use]
    pub fn lookup(&self, ip: IpAddr) -> Option<AsnEnrichment> {
        let best_idx = match ip {
            IpAddr::V4(v4) => {
                let bits = u32::from(v4);
                let mut cur = 0_usize;
                let mut best = self.v4_nodes.first().and_then(|n| n.record_idx);
                for depth in 0..32 {
                    let bit = ((bits >> (31 - depth)) & 1) as usize;
                    let Some(next) = self.v4_nodes.get(cur).and_then(|n| n.children[bit]) else {
                        break;
                    };
                    cur = next;
                    if let Some(rec) = self.v4_nodes.get(cur).and_then(|n| n.record_idx) {
                        best = Some(rec);
                    }
                }
                best
            }
            IpAddr::V6(v6) => {
                let bits = u128::from(v6);
                let mut cur = 0_usize;
                let mut best = self.v6_nodes.first().and_then(|n| n.record_idx);
                for depth in 0..128 {
                    let bit = ((bits >> (127 - depth)) & 1) as usize;
                    let Some(next) = self.v6_nodes.get(cur).and_then(|n| n.children[bit]) else {
                        break;
                    };
                    cur = next;
                    if let Some(rec) = self.v6_nodes.get(cur).and_then(|n| n.record_idx) {
                        best = Some(rec);
                    }
                }
                best
            }
        };
        let rec = self.records.get(best_idx?)?;
        Some(AsnEnrichment {
            asn: rec.asn,
            cidr: rec.cidr.clone(),
            org: rec.org.clone(),
        })
    }
}

fn parse_asn_field(val: &Value) -> Option<u32> {
    let field = val.get("as_number").or_else(|| val.get("asn"))?;
    if let Some(n) = field.as_u64() {
        return u32::try_from(n).ok();
    }
    let s = field.as_str()?.trim();
    let digits = s
        .strip_prefix("AS")
        .or_else(|| s.strip_prefix("as"))
        .unwrap_or(s);
    digits.parse::<u32>().ok()
}

/// Parsed DNS resolution record (from `dnsx -auto-wildcard -wt 5 -json` or passive capture).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawDnsRecord {
    /// Queried hostname.
    pub host: String,
    /// Raw IPv4 `a[]` strings.
    pub a: Vec<String>,
    /// Raw IPv6 `aaaa[]` strings.
    pub aaaa: Vec<String>,
    /// Ordered `cname[]` chain hops.
    pub cname: Vec<String>,
    /// Optional CDN provider name from `dnsx`/`cdncheck`.
    pub cdn_name: Option<String>,
}

/// Fail-closed Post-DNS Gate stage validating **every `cname[]` hop** and **100% of `a[]`/`aaaa[]`
/// RRs** against [`ScopeEvaluator`], hard-blocked infrastructure CIDRs, and optional [`AsnMapEnricher`].
pub struct DnsGateStage {
    executor: Arc<dyn CommandExecutor>,
    registry: BinaryRegistry,
    asn_enricher: Arc<AsnMapEnricher>,
    timeout_secs: u64,
}

impl std::fmt::Debug for DnsGateStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DnsGateStage")
            .field("timeout_secs", &self.timeout_secs)
            .finish()
    }
}

impl DnsGateStage {
    /// Creates a new [`DnsGateStage`].
    #[must_use]
    pub fn new(executor: Arc<dyn CommandExecutor>, registry: BinaryRegistry) -> Self {
        Self {
            executor,
            registry,
            asn_enricher: Arc::new(AsnMapEnricher::new()),
            timeout_secs: 120,
        }
    }

    /// Attaches an [`AsnMapEnricher`] for CIDR/ASN enrichment of scope-cleared public IPs.
    #[must_use]
    pub fn with_asn_enricher(mut self, enricher: Arc<AsnMapEnricher>) -> Self {
        self.asn_enricher = enricher;
        self
    }

    /// Validates a single [`RawDnsRecord`] fail-closed:
    /// 1. Validates target host against hard-blocked hostnames and [`ScopeEvaluator`].
    /// 2. Validates **EVERY `cname[]` hop** against hard-blocked hostnames,
    ///    [`ScopeEvaluator::evaluate_cname_chain`], and per-hop exclusion rules.
    /// 3. Parses and validates **100% of `a[]` + `aaaa[]` RRs** against [`validate_resolved_rrset`]
    ///    AND per-IP [`ScopeEvaluator::evaluate_ip`].
    /// 4. Enriches the validated public RRset with [`AsnMapEnricher`].
    ///
    /// # Errors
    /// Returns [`ScopeDenyReason`] on any malformed, excluded, CNAME-blocked, empty, or
    /// mixed-private RRset condition.
    pub fn validate_record(
        &self,
        record: &RawDnsRecord,
        scope: &dyn ScopeEvaluator,
    ) -> Result<StageOutput, ScopeDenyReason> {
        let allow_loopback = scope.allow_loopback_sim();
        let Some(host) = normalize_valid_fqdn(&record.host) else {
            return Err(ScopeDenyReason::MalformedCandidate {
                detail: format!("invalid DNS host `{}`", record.host),
            });
        };

        if is_hard_blocked_hostname(&host, allow_loopback) {
            return Err(ScopeDenyReason::HardBlockedInfra {
                category: "blocked_hostname".into(),
                value: host,
            });
        }
        if let ScopeDecision::Deny { reason } = scope.evaluate(
            &ScopeCandidate::Host { host: host.clone() },
            ScopeAction::ActiveSafe,
        ) {
            return Err(reason);
        }

        // Validate EVERY CNAME hop fail-closed.
        let mut norm_cnames = Vec::with_capacity(record.cname.len());
        for raw_cname in &record.cname {
            let Some(hop) = normalize_valid_fqdn(raw_cname) else {
                return Err(ScopeDenyReason::MalformedCandidate {
                    detail: format!("invalid CNAME hop `{raw_cname}`"),
                });
            };
            if is_hard_blocked_hostname(&hop, allow_loopback) {
                return Err(ScopeDenyReason::HardBlockedInfra {
                    category: "blocked_cname_hop".into(),
                    value: hop,
                });
            }
            // Reject any CNAME hop hitting an explicit program exclusion or hard-block rule.
            if let ScopeDecision::Deny { reason } = scope.evaluate(
                &ScopeCandidate::Host { host: hop.clone() },
                ScopeAction::ActiveSafe,
            ) {
                match reason {
                    ScopeDenyReason::ExplicitlyExcluded { .. }
                    | ScopeDenyReason::HardBlockedInfra { .. }
                    | ScopeDenyReason::PolicyDisallowed { .. } => return Err(reason),
                    ScopeDenyReason::NotInScope
                    | ScopeDenyReason::MalformedCandidate { .. }
                    | ScopeDenyReason::MixedPrivateResolution { .. }
                    | ScopeDenyReason::FeedHostNotAllowed { .. } => {}
                }
            }
            norm_cnames.push(hop);
        }

        if !norm_cnames.is_empty() {
            if let ScopeDecision::Deny { reason } =
                scope.evaluate_cname_chain(&norm_cnames, ScopeAction::ActiveSafe)
            {
                return Err(reason);
            }
        }

        // Parse and validate 100% of A and AAAA RRs (fail-closed on any malformed or blocked IP).
        let mut ips: Vec<IpAddr> = Vec::with_capacity(record.a.len() + record.aaaa.len());
        for raw_ip in record.a.iter().chain(record.aaaa.iter()) {
            let ip: IpAddr =
                raw_ip
                    .trim()
                    .parse()
                    .map_err(|_| ScopeDenyReason::MalformedCandidate {
                        detail: format!("invalid IP `{raw_ip}` in DNS RRset for `{host}`"),
                    })?;
            ips.push(ip);
        }

        validate_resolved_rrset(&ips, allow_loopback)?;

        for &ip in &ips {
            if let ScopeDecision::Deny { reason } = scope.evaluate_ip(ip, ScopeAction::ActiveSafe) {
                return Err(reason);
            }
        }

        let asn = ips
            .iter()
            .find_map(|&ip| self.asn_enricher.lookup(ip))
            .map(|e| e.asn);

        Ok(StageOutput::DnsResolution {
            host,
            ips,
            cnames: norm_cnames,
            cdn_name: record.cdn_name.clone(),
            asn,
        })
    }

    /// Parses `dnsx` JSONL lines and gates every record through [`Self::validate_record`].
    ///
    /// Returns `(validated_outputs, dropped_by_gate, parse_drop_count)`.
    #[must_use]
    pub fn gate_dnsx_jsonl(
        &self,
        lines: &[String],
        scope: &dyn ScopeEvaluator,
    ) -> (Vec<StageOutput>, u64, u64) {
        let mut outputs = Vec::new();
        let mut dropped_gate = 0_u64;
        let mut parse_drops = 0_u64;

        for line in lines {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some(record) = parse_dnsx_json_line(trimmed) else {
                parse_drops += 1;
                continue;
            };
            match self.validate_record(&record, scope) {
                Ok(out) => outputs.push(out),
                Err(_) => dropped_gate += 1,
            }
        }

        (outputs, dropped_gate, parse_drops)
    }
}

fn parse_dnsx_json_line(line: &str) -> Option<RawDnsRecord> {
    let val: Value = serde_json::from_str(line).ok()?;
    let host = val.get("host").and_then(Value::as_str)?.to_owned();
    let a = extract_string_array(&val, "a");
    let aaaa = extract_string_array(&val, "aaaa");
    let cname = extract_string_array(&val, "cname");
    let cdn_name = val
        .get("cdn_name")
        .or_else(|| val.get("cdn-name"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    Some(RawDnsRecord {
        host,
        a,
        aaaa,
        cname,
        cdn_name,
    })
}

fn extract_string_array(val: &Value, key: &str) -> Vec<String> {
    val.get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

#[async_trait]
impl StageAdapter for DnsGateStage {
    fn id(&self) -> &'static str {
        "dns_gate"
    }

    fn stage(&self) -> Stage {
        Stage::DnsAndPostGate
    }

    fn binary_name(&self) -> Option<&'static str> {
        Some("dnsx")
    }

    async fn health_check(&self) -> AdapterStatus {
        match self.registry.resolve("dnsx") {
            Some(info) => AdapterStatus::Ready {
                location: info.path.display().to_string(),
                version: info.version,
            },
            None => AdapterStatus::DegradedNative {
                reason: "dnsx not installed; passive JSONL DNS gate ingestion mode available"
                    .into(),
            },
        }
    }

    async fn execute(
        &self,
        ctx: &StageContext,
        inputs: &[StageInput],
        tx: mpsc::Sender<StageOutput>,
    ) -> Result<StageStats, StageError> {
        let started = Instant::now();
        let mut stats = StageStats::default();

        // Separate pre-captured DNS JSONL inputs (metadata_json) from live dnsx host inputs.
        let mut pre_captured_lines = Vec::new();
        let mut hosts_to_resolve = Vec::new();

        for item in inputs {
            if let Some(meta) = &item.metadata_json {
                pre_captured_lines.push(meta.clone());
                stats.inputs_processed += 1;
            } else if let Some(host) = normalize_valid_fqdn(&item.canonical_target) {
                if !is_hard_blocked_hostname(&host, ctx.scope.allow_loopback_sim())
                    && ctx
                        .scope
                        .evaluate(
                            &ScopeCandidate::Host { host: host.clone() },
                            ScopeAction::ActiveSafe,
                        )
                        .is_allowed()
                {
                    hosts_to_resolve.push(host);
                    stats.inputs_processed += 1;
                } else {
                    stats.inputs_skipped += 1;
                }
            } else {
                stats.inputs_skipped += 1;
            }
        }

        if !pre_captured_lines.is_empty() {
            let (validated, dropped_gate, parse_drops) =
                self.gate_dnsx_jsonl(&pre_captured_lines, ctx.scope.as_ref());
            stats.inputs_skipped += dropped_gate;
            stats.parse_drop_count += parse_drops;
            for out in validated {
                if tx.send(out).await.is_err() {
                    break;
                }
                stats.outputs_emitted += 1;
            }
        }

        if !hosts_to_resolve.is_empty() {
            let Some(dnsx_bin) = self.registry.resolve("dnsx") else {
                return Err(StageError::BinaryUnavailable("dnsx".into()));
            };
            let list_file =
                write_scoped_temp_list(&ctx.scratch_dir, "dnsx_hosts", &hosts_to_resolve)?;
            let args = vec![
                "-l".into(),
                list_file.path().display().to_string(),
                "-json".into(),
                "-a".into(),
                "-aaaa".into(),
                "-cname".into(),
                "-resp".into(),
                "-auto-wildcard".into(),
                "-wt".into(),
                "5".into(),
                "-silent".into(),
                "-nc".into(),
                "-duc".into(),
            ];
            let spec = build_budgeted_command_spec(
                dnsx_bin.path,
                args,
                BTreeMap::new(),
                self.timeout_secs,
                ctx.pod_budget,
            );
            let res = self
                .executor
                .run(Trusted::new(spec), ctx.cancel.clone())
                .await?;
            if res.exit_code != Some(0) {
                return Err(StageError::ExecutionFailed(format!(
                    "dnsx exited with status {:?}: {}",
                    res.exit_code, res.stderr_tail
                )));
            }
            stats.parse_drop_count += res.dropped_lines;
            let (validated, dropped_gate, parse_drops) =
                self.gate_dnsx_jsonl(&res.stdout_lines, ctx.scope.as_ref());
            stats.inputs_skipped += dropped_gate;
            stats.parse_drop_count += parse_drops;
            for out in validated {
                let sent = tokio::select! {
                    () = ctx.cancel.cancelled() => false,
                    r = tx.send(out) => r.is_ok(),
                };
                if !sent {
                    break;
                }
                stats.outputs_emitted += 1;
            }
        }

        stats.elapsed_ms = started.elapsed().as_millis() as u64;
        Ok(stats)
    }
}

/// Normalized batch returned by [`TelemetryIngestStage::ingest_records`].
#[derive(Debug, Clone, Default)]
pub struct TelemetryIngestBatch {
    /// Canonical per-asset observable summaries.
    pub observables: Vec<AssetObservables>,
    /// OAM-Lite attack-surface graph nodes (with `scope_distance` and `hop_depth <= 2`).
    pub graph_nodes: Vec<GraphNode>,
    /// Directed OAM-Lite graph edges.
    pub graph_edges: Vec<GraphEdge>,
    /// Live origin outputs (`httpx` / `tlsx`).
    pub live_origins: Vec<StageOutput>,
    /// Normalized candidate findings (strictly [`FindingStatus::Candidate`], secret-redacted).
    pub candidate_findings: Vec<Finding>,
    /// Count of records dropped because target was out-of-scope or excluded.
    pub dropped_out_of_scope: u64,
    /// Count of records dropped because associated IPs contained a private/hard-blocked IP.
    pub dropped_private_ip: u64,
    /// Count of malformed JSON/SARIF lines safely dropped.
    pub parse_drop_count: u64,
}

/// Pure passive telemetry normalizer for captured `tlsx`, `httpx`, `katana`, `nuclei` JSONL
/// and OASIS SARIF 2.1.0 records.
///
/// Enforces fail-closed scope and private-IP dropping on EVERY ingested record and emits
/// canonical [`AssetObservables`], [`GraphNode`]/[`GraphEdge`] with `scope_distance`,
/// [`StageOutput::LiveOrigin`], and [`StageOutput::CandidateFinding`].
#[derive(Debug, Clone, Default)]
pub struct TelemetryIngestStage {
    redactor: SecretRedactor,
}

impl TelemetryIngestStage {
    /// Creates a new [`TelemetryIngestStage`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            redactor: SecretRedactor::new(),
        }
    }

    /// Normalizes a batch of captured JSONL or OASIS SARIF 2.1.0 records strictly passively,
    /// dropping any out-of-scope, excluded, or private-IP records.
    #[must_use]
    pub fn ingest_records(
        &self,
        program_id: &str,
        platform: Platform,
        raw_records: &[String],
        scope: &dyn ScopeEvaluator,
    ) -> TelemetryIngestBatch {
        let mut batch = TelemetryIngestBatch::default();
        let mut observables_by_asset: BTreeMap<String, AssetObservables> = BTreeMap::new();
        let mut nodes_by_id: BTreeMap<String, GraphNode> = BTreeMap::new();
        let mut edges_set: BTreeSet<(String, String, String, u32)> = BTreeSet::new();
        let now = now_unix_secs();

        for raw in raw_records {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                batch.parse_drop_count += 1;
                continue;
            };

            // 1. OASIS SARIF 2.1.0 document (`runs[]` present)
            if val.get("runs").and_then(Value::as_array).is_some() {
                self.ingest_sarif_document(
                    program_id,
                    platform,
                    &val,
                    scope,
                    now,
                    &mut batch,
                    &mut nodes_by_id,
                    &mut edges_set,
                );
                continue;
            }

            // 2. Nuclei JSONL (`template-id` present)
            if val.get("template-id").is_some() || val.get("template_id").is_some() {
                self.ingest_nuclei_jsonl(
                    program_id,
                    platform,
                    &val,
                    scope,
                    now,
                    &mut batch,
                    &mut nodes_by_id,
                    &mut edges_set,
                );
                continue;
            }

            // 3. Katana JSONL (`request.endpoint` or `endpoint` present without `status_code`)
            if val.get("request").and_then(|r| r.get("endpoint")).is_some()
                || (val.get("endpoint").is_some() && val.get("status_code").is_none())
            {
                self.ingest_katana_jsonl(
                    program_id,
                    &val,
                    scope,
                    &mut batch,
                    &mut observables_by_asset,
                    &mut nodes_by_id,
                    &mut edges_set,
                );
                continue;
            }

            // 4. HTTPX JSONL (`url` + `status_code` / `status-code`) — matched BEFORE `tlsx`
            //    so flattened `httpx -tls-grab` records containing `tls_version`/`subject_an`
            //    are not misrouted.
            if val.get("url").is_some()
                && (val.get("status_code").is_some() || val.get("status-code").is_some())
            {
                self.ingest_httpx_jsonl(
                    program_id,
                    &val,
                    scope,
                    &mut batch,
                    &mut observables_by_asset,
                    &mut nodes_by_id,
                    &mut edges_set,
                );
                continue;
            }

            // 5. TLSX JSONL (`subject_an` or `tls_version` present)
            if val.get("subject_an").is_some() || val.get("tls_version").is_some() {
                self.ingest_tlsx_jsonl(
                    program_id,
                    &val,
                    scope,
                    &mut batch,
                    &mut observables_by_asset,
                    &mut nodes_by_id,
                    &mut edges_set,
                );
                continue;
            }

            batch.parse_drop_count += 1;
        }

        batch.observables = observables_by_asset.into_values().collect();
        batch.graph_nodes = nodes_by_id.into_values().collect();
        batch.graph_edges = edges_set
            .into_iter()
            .map(|(src, dst, rel, weight)| GraphEdge {
                src_node_id: src,
                dst_node_id: dst,
                relation: rel,
                weight_millis: weight,
            })
            .collect();
        batch
    }

    /// Groups multi-program [`StageInput`] telemetry records by `program_id`, infers each
    /// program's [`Platform`] prefix, and returns full per-program [`TelemetryIngestBatch`]es
    /// preserving all [`AssetObservables`], [`GraphNode`]s, and [`GraphEdge`]s.
    #[must_use]
    pub fn execute_batches(
        &self,
        inputs: &[StageInput],
        scope: &dyn ScopeEvaluator,
    ) -> BTreeMap<String, TelemetryIngestBatch> {
        let mut grouped: BTreeMap<&str, Vec<String>> = BTreeMap::new();
        for input in inputs {
            if let Some(meta) = &input.metadata_json {
                grouped
                    .entry(input.program_id.as_str())
                    .or_default()
                    .push(meta.clone());
            }
        }
        let mut out = BTreeMap::new();
        for (program_id, raw_records) in grouped {
            let platform = infer_platform_from_program_id(program_id);
            let batch = self.ingest_records(program_id, platform, &raw_records, scope);
            out.insert(program_id.to_owned(), batch);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_httpx_jsonl(
        &self,
        program_id: &str,
        val: &Value,
        scope: &dyn ScopeEvaluator,
        batch: &mut TelemetryIngestBatch,
        observables: &mut BTreeMap<String, AssetObservables>,
        nodes: &mut BTreeMap<String, GraphNode>,
        edges: &mut BTreeSet<(String, String, String, u32)>,
    ) {
        let Some(raw_url) = val.get("url").and_then(Value::as_str) else {
            batch.parse_drop_count += 1;
            return;
        };
        let Ok(ips) = extract_record_ips(val) else {
            batch.dropped_private_ip += 1;
            return;
        };
        if !validate_optional_record_ips(&ips, scope) {
            batch.dropped_private_ip += 1;
            return;
        }
        let Some((norm_url, host)) = validate_telemetry_url(raw_url, scope) else {
            batch.dropped_out_of_scope += 1;
            return;
        };

        let Some(status_field) = val.get("status_code").or_else(|| val.get("status-code")) else {
            batch.parse_drop_count += 1;
            return;
        };
        let Some(status_code) = parse_bounded_u16(status_field, 100, 599) else {
            batch.parse_drop_count += 1;
            return;
        };
        let technologies: Vec<String> = val
            .get("tech")
            .or_else(|| val.get("technologies"))
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let body_sha256 = val
            .get("body_sha256")
            .or_else(|| val.get("hash").and_then(|h| h.get("body_sha256")))
            .and_then(Value::as_str)
            .map(str::to_owned);

        let obs = observables
            .entry(norm_url.clone())
            .or_insert_with(|| AssetObservables {
                asset_id: norm_url.clone(),
                ..AssetObservables::default()
            });
        classify_url_signals(&norm_url, obs);
        for tech in &technologies {
            if !obs.technologies.contains(tech) {
                obs.technologies.push(tech.clone());
            }
        }

        let host_node_id = upsert_graph_node(nodes, program_id, "fqdn", &host, 0, 0, "{}");
        let url_node_id = upsert_graph_node(
            nodes,
            program_id,
            "url",
            &norm_url,
            0,
            1,
            &serde_json::json!({ "status_code": status_code }).to_string(),
        );
        edges.insert((host_node_id.clone(), url_node_id, "SERVES".into(), 100));

        for ip in ips {
            let ip_node_id =
                upsert_graph_node(nodes, program_id, "ip", &ip.to_string(), 0, 1, "{}");
            edges.insert((host_node_id.clone(), ip_node_id, "RESOLVES_TO".into(), 50));
        }

        // Also capture SANs from flattened `httpx -tls-grab` payloads when present.
        ingest_subject_ans(program_id, &host_node_id, val, scope, batch, nodes, edges);

        batch.live_origins.push(StageOutput::LiveOrigin {
            url: norm_url,
            status_code,
            body_sha256,
            technologies,
            baseline: None,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_tlsx_jsonl(
        &self,
        program_id: &str,
        val: &Value,
        scope: &dyn ScopeEvaluator,
        batch: &mut TelemetryIngestBatch,
        observables: &mut BTreeMap<String, AssetObservables>,
        nodes: &mut BTreeMap<String, GraphNode>,
        edges: &mut BTreeSet<(String, String, String, u32)>,
    ) {
        let Some(raw_host) = val.get("host").and_then(Value::as_str) else {
            batch.parse_drop_count += 1;
            return;
        };
        let Ok(ips) = extract_record_ips(val) else {
            batch.dropped_private_ip += 1;
            return;
        };
        if !validate_optional_record_ips(&ips, scope) {
            batch.dropped_private_ip += 1;
            return;
        }
        let Some(host) = normalize_valid_fqdn(raw_host) else {
            batch.parse_drop_count += 1;
            return;
        };
        if is_hard_blocked_hostname(&host, scope.allow_loopback_sim())
            || !scope
                .evaluate(
                    &ScopeCandidate::Host { host: host.clone() },
                    ScopeAction::Passive,
                )
                .is_allowed()
        {
            batch.dropped_out_of_scope += 1;
            return;
        }

        let port = match val.get("port") {
            None | Some(Value::Null) => 443_u16,
            Some(port_val) => match parse_bounded_u16(port_val, 1, 65535) {
                Some(p) => p,
                None => {
                    batch.parse_drop_count += 1;
                    return;
                }
            },
        };
        let origin_url = format!("https://{host}:{port}");
        let obs = observables
            .entry(origin_url.clone())
            .or_insert_with(|| AssetObservables {
                asset_id: origin_url.clone(),
                ..AssetObservables::default()
            });
        classify_url_signals(&origin_url, obs);

        let host_node_id = upsert_graph_node(nodes, program_id, "fqdn", &host, 0, 0, "{}");
        ingest_subject_ans(program_id, &host_node_id, val, scope, batch, nodes, edges);
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_katana_jsonl(
        &self,
        program_id: &str,
        val: &Value,
        scope: &dyn ScopeEvaluator,
        batch: &mut TelemetryIngestBatch,
        observables: &mut BTreeMap<String, AssetObservables>,
        nodes: &mut BTreeMap<String, GraphNode>,
        edges: &mut BTreeSet<(String, String, String, u32)>,
    ) {
        let Some(endpoint) = val
            .get("request")
            .and_then(|r| r.get("endpoint"))
            .or_else(|| val.get("endpoint"))
            .and_then(Value::as_str)
        else {
            batch.parse_drop_count += 1;
            return;
        };
        let Ok(ips) = extract_record_ips(val) else {
            batch.dropped_private_ip += 1;
            return;
        };
        if !validate_optional_record_ips(&ips, scope) {
            batch.dropped_private_ip += 1;
            return;
        }
        let Some((norm_url, host)) = validate_telemetry_url(endpoint, scope) else {
            batch.dropped_out_of_scope += 1;
            return;
        };

        let obs = observables
            .entry(norm_url.clone())
            .or_insert_with(|| AssetObservables {
                asset_id: norm_url.clone(),
                ..AssetObservables::default()
            });
        classify_url_signals(&norm_url, obs);
        let mut is_js_asset = false;
        if let Ok(parsed) = Url::parse(&norm_url) {
            let query_params = parsed.query_pairs().count() as u32;
            obs.param_count = obs.param_count.max(query_params);
            let path_lower = parsed.path().to_ascii_lowercase();
            is_js_asset = path_lower.ends_with(".js") || path_lower.ends_with(".mjs");
        }

        let host_id = upsert_graph_node(nodes, program_id, "fqdn", &host, 0, 0, "{}");
        let url_id = upsert_graph_node(nodes, program_id, "url", &norm_url, 0, 1, "{}");
        let relation = if is_js_asset { "EMITS_JS" } else { "SERVES" };
        edges.insert((host_id, url_id, relation.into(), 100));
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_nuclei_jsonl(
        &self,
        program_id: &str,
        platform: Platform,
        val: &Value,
        scope: &dyn ScopeEvaluator,
        now: i64,
        batch: &mut TelemetryIngestBatch,
        nodes: &mut BTreeMap<String, GraphNode>,
        edges: &mut BTreeSet<(String, String, String, u32)>,
    ) {
        let Ok(ips) = extract_record_ips(val) else {
            batch.dropped_private_ip += 1;
            return;
        };
        if !validate_optional_record_ips(&ips, scope) {
            batch.dropped_private_ip += 1;
            return;
        }
        let Some(raw_target) = val
            .get("matched-at")
            .or_else(|| val.get("matched_at"))
            .or_else(|| val.get("host"))
            .and_then(Value::as_str)
        else {
            batch.parse_drop_count += 1;
            return;
        };
        let Some((norm_url, host)) = validate_telemetry_url(raw_target, scope) else {
            batch.dropped_out_of_scope += 1;
            return;
        };

        let rule_id = val
            .get("template-id")
            .or_else(|| val.get("template_id"))
            .and_then(Value::as_str)
            .unwrap_or("unknown-template")
            .to_owned();
        let matcher_name = val
            .get("matcher-name")
            .or_else(|| val.get("matcher_name"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let info = val.get("info");
        let title = info
            .and_then(|i| i.get("name"))
            .and_then(Value::as_str)
            .unwrap_or(&rule_id)
            .to_owned();
        let severity = info
            .and_then(|i| i.get("severity"))
            .and_then(Value::as_str)
            .map(parse_finding_severity)
            .unwrap_or(FindingSeverity::Info);
        let cve_id = info
            .and_then(|i| i.get("classification"))
            .and_then(|c| c.get("cve-id"))
            .and_then(first_string_or_array_item);
        let cwe_id = info
            .and_then(|i| i.get("classification"))
            .and_then(|c| c.get("cwe-id"))
            .and_then(first_string_or_array_item);

        let safe_target_url = scrub_url_query_secrets(&norm_url, &self.redactor);
        let raw_evidence = val
            .get("extracted-results")
            .or_else(|| val.get("curl-command"))
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("normalized nuclei telemetry match on {safe_target_url}"));
        let redacted_evidence = self.redactor.scrub(&raw_evidence);

        let finding = build_candidate_finding(
            program_id,
            platform,
            &safe_target_url,
            &rule_id,
            &matcher_name,
            &title,
            severity,
            cwe_id,
            cve_id,
            redacted_evidence,
            now,
        );

        let host_id = upsert_graph_node(nodes, program_id, "fqdn", &host, 0, 0, "{}");
        let finding_node_id = upsert_graph_node(
            nodes,
            program_id,
            "finding",
            &finding.finding_key,
            0,
            2,
            &serde_json::json!({ "rule_id": rule_id, "severity": severity.as_str() }).to_string(),
        );
        edges.insert((host_id, finding_node_id, "HAS_FINDING".into(), 10));
        batch.candidate_findings.push(finding);
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_sarif_document(
        &self,
        program_id: &str,
        platform: Platform,
        doc: &Value,
        scope: &dyn ScopeEvaluator,
        now: i64,
        batch: &mut TelemetryIngestBatch,
        nodes: &mut BTreeMap<String, GraphNode>,
        edges: &mut BTreeSet<(String, String, String, u32)>,
    ) {
        let Some(runs) = doc.get("runs").and_then(Value::as_array) else {
            return;
        };
        for run in runs {
            let mut rule_titles: BTreeMap<String, String> = BTreeMap::new();
            if let Some(rules) = run
                .get("tool")
                .and_then(|t| t.get("driver"))
                .and_then(|d| d.get("rules"))
                .and_then(Value::as_array)
            {
                for rule in rules {
                    if let Some(id) = rule.get("id").and_then(Value::as_str) {
                        let name = rule
                            .get("shortDescription")
                            .and_then(|d| d.get("text"))
                            .or_else(|| rule.get("name"))
                            .and_then(Value::as_str)
                            .unwrap_or(id);
                        rule_titles.insert(id.to_owned(), name.to_owned());
                    }
                }
            }

            let Some(results) = run.get("results").and_then(Value::as_array) else {
                continue;
            };
            for res in results {
                let rule_id = res
                    .get("ruleId")
                    .and_then(Value::as_str)
                    .unwrap_or("sarif-rule");
                let raw_uri = res
                    .get("locations")
                    .and_then(Value::as_array)
                    .and_then(|locs| locs.first())
                    .and_then(|loc| loc.get("physicalLocation"))
                    .and_then(|pl| pl.get("artifactLocation"))
                    .and_then(|al| al.get("uri"))
                    .and_then(Value::as_str);
                let Some(uri) = raw_uri else {
                    batch.parse_drop_count += 1;
                    continue;
                };
                let Some((norm_url, host)) = validate_telemetry_url(uri, scope) else {
                    batch.dropped_out_of_scope += 1;
                    continue;
                };

                let level = res
                    .get("level")
                    .and_then(Value::as_str)
                    .unwrap_or("warning");
                let severity = match level.to_ascii_lowercase().as_str() {
                    "error" => FindingSeverity::High,
                    "warning" => FindingSeverity::Medium,
                    "note" => FindingSeverity::Low,
                    _ => FindingSeverity::Info,
                };
                let msg = res
                    .get("message")
                    .and_then(|m| m.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("SARIF telemetry finding");
                let title = rule_titles
                    .get(rule_id)
                    .cloned()
                    .unwrap_or_else(|| rule_id.to_owned());
                let safe_target_url = scrub_url_query_secrets(&norm_url, &self.redactor);
                let finding = build_candidate_finding(
                    program_id,
                    platform,
                    &safe_target_url,
                    rule_id,
                    "",
                    &title,
                    severity,
                    None,
                    None,
                    self.redactor.scrub(msg),
                    now,
                );

                let host_id = upsert_graph_node(nodes, program_id, "fqdn", &host, 0, 0, "{}");
                let finding_node_id = upsert_graph_node(
                    nodes,
                    program_id,
                    "finding",
                    &finding.finding_key,
                    0,
                    2,
                    &serde_json::json!({ "rule_id": rule_id }).to_string(),
                );
                edges.insert((host_id, finding_node_id, "HAS_FINDING".into(), 10));
                batch.candidate_findings.push(finding);
            }
        }
    }
}

#[async_trait]
impl StageAdapter for TelemetryIngestStage {
    fn id(&self) -> &'static str {
        "telemetry_ingest"
    }

    fn stage(&self) -> Stage {
        Stage::HttpTlsFingerprint
    }

    fn binary_name(&self) -> Option<&'static str> {
        None
    }

    async fn health_check(&self) -> AdapterStatus {
        AdapterStatus::Ready {
            location: "in-process:telemetry_ingest".into(),
            version: Some(env!("CARGO_PKG_VERSION").into()),
        }
    }

    async fn execute(
        &self,
        ctx: &StageContext,
        inputs: &[StageInput],
        tx: mpsc::Sender<StageOutput>,
    ) -> Result<StageStats, StageError> {
        let started = Instant::now();
        let mut stats = StageStats::default();
        if inputs.is_empty() {
            return Ok(stats);
        }

        let mut grouped: BTreeMap<&str, Vec<String>> = BTreeMap::new();
        for item in inputs {
            if let Some(meta) = &item.metadata_json {
                grouped
                    .entry(item.program_id.as_str())
                    .or_default()
                    .push(meta.clone());
                stats.inputs_processed += 1;
            }
        }

        for (program_id, raw_records) in grouped {
            if ctx.cancel.is_cancelled() {
                break;
            }
            let platform = infer_platform_from_program_id(program_id);
            let batch = self.ingest_records(program_id, platform, &raw_records, ctx.scope.as_ref());
            stats.inputs_skipped += batch.dropped_out_of_scope + batch.dropped_private_ip;
            stats.parse_drop_count += batch.parse_drop_count;

            for origin in batch.live_origins {
                let sent = tokio::select! {
                    () = ctx.cancel.cancelled() => false,
                    res = tx.send(origin) => res.is_ok(),
                };
                if !sent {
                    break;
                }
                stats.outputs_emitted += 1;
            }
            for finding in batch.candidate_findings {
                let sent = tokio::select! {
                    () = ctx.cancel.cancelled() => false,
                    res = tx.send(StageOutput::CandidateFinding(Box::new(finding))) => res.is_ok(),
                };
                if !sent {
                    break;
                }
                stats.outputs_emitted += 1;
            }
            // Surface discovered passive affiliate SANs (`scope_distance == 1`) from graph_nodes
            // so `execute()` never silently drops passive graph telemetry.
            for node in batch.graph_nodes {
                if node.kind == "fqdn" && node.scope_distance == 1 {
                    let sent = tokio::select! {
                        () = ctx.cancel.cancelled() => false,
                        res = tx.send(StageOutput::Excavated(ExcavatedArtifact::AffiliateHost {
                            host: node.canonical_key,
                            source_url: format!("telemetry:{program_id}"),
                        })) => res.is_ok(),
                    };
                    if !sent {
                        break;
                    }
                    stats.outputs_emitted += 1;
                }
            }
        }

        stats.elapsed_ms = started.elapsed().as_millis() as u64;
        Ok(stats)
    }
}

/// Read-only metadata extracted from a local YAML template without using `serde_yaml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateMetadata {
    /// Template unique identifier (`id`).
    pub id: String,
    /// Human-readable template name (`info.name`).
    pub name: String,
    /// Normalized severity (`info.severity`).
    pub severity: FindingSeverity,
    /// Lowercased template tags (`info.tags`).
    pub tags: Vec<String>,
    /// Extracted CVE identifiers (`info.classification.cve-id`).
    pub cve_ids: Vec<String>,
    /// Extracted CWE identifiers (`info.classification.cwe-id`).
    pub cwe_ids: Vec<String>,
    /// Content BLAKE3 digest for catalog drift detection.
    pub content_blake3: String,
    /// Relative path inside the indexed template root.
    pub relative_path: String,
}

/// Diff between two snapshots of [`TemplateMetadataIndex`] for operator review.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TemplateCatalogDiff {
    /// Newly added templates.
    pub added: Vec<TemplateMetadata>,
    /// Existing template IDs whose content digest changed.
    pub updated: Vec<TemplateMetadata>,
    /// Template IDs removed since the previous snapshot.
    pub removed_ids: Vec<String>,
}

/// Zero-`serde_yaml` read-only metadata indexer for local YAML template directories.
///
/// Extracts `id`, `info.name`, `info.severity`, `info.tags`, and `cve-id` to match observed
/// technology stacks and compute template-catalog diffs strictly for operator review.
#[derive(Debug, Clone, Default)]
pub struct TemplateMetadataIndex {
    templates: BTreeMap<String, TemplateMetadata>,
    /// Pre-indexed inverted map from lowercased tag -> set of template IDs for `O(1)` lookup.
    tag_index: HashMap<String, BTreeSet<String>>,
    /// Pre-lowercased `(id_lower, name_lower)` per template ID avoiding per-query allocations.
    lower_id_name: HashMap<String, (String, String)>,
    parse_drop_count: u64,
}

impl TemplateMetadataIndex {
    /// Creates an empty [`TemplateMetadataIndex`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Recursively indexes all `.yaml`/`.yml` files under `root_dir` using a zero-`serde_yaml`
    /// line-state parser in deterministic sorted path order, rejecting symlinks escaping
    /// `root_dir`, non-regular files (such as FIFOs/sockets), and files exceeding `512 KiB`.
    ///
    /// # Errors
    /// Returns [`StageError::Io`] if `root_dir` cannot be canonicalized or read.
    pub fn index_directory(root_dir: &Path) -> Result<Self, StageError> {
        let canonical_root = std::fs::canonicalize(root_dir)?;
        let mut index = Self::new();
        let mut stack = vec![canonical_root.clone()];
        let mut visited_dirs: BTreeSet<PathBuf> = BTreeSet::new();
        visited_dirs.insert(canonical_root.clone());

        while let Some(dir) = stack.pop() {
            let entries = match std::fs::read_dir(&dir) {
                Ok(it) => it,
                Err(_) => {
                    index.parse_drop_count += 1;
                    continue;
                }
            };
            let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            // Deterministic sorted order so duplicate template IDs resolve reproducibly.
            paths.sort();

            let mut subdirs = Vec::new();
            for path in paths {
                let Ok(symlink_meta) = std::fs::symlink_metadata(&path) else {
                    index.parse_drop_count += 1;
                    continue;
                };
                // Reject non-symlink FIFOs/sockets/devices immediately without blocking on open.
                let sym_ft = symlink_meta.file_type();
                if !sym_ft.is_symlink() && !sym_ft.is_dir() && !sym_ft.is_file() {
                    index.parse_drop_count += 1;
                    continue;
                }

                let Ok(canonical_path) = std::fs::canonicalize(&path) else {
                    index.parse_drop_count += 1;
                    continue;
                };
                if !canonical_path.starts_with(&canonical_root) {
                    index.parse_drop_count += 1;
                    continue;
                }

                let Ok(resolved_meta) = std::fs::metadata(&canonical_path) else {
                    index.parse_drop_count += 1;
                    continue;
                };
                if resolved_meta.is_dir() {
                    if visited_dirs.insert(canonical_path.clone()) {
                        subdirs.push(canonical_path);
                    }
                    continue;
                }
                let is_yaml = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| {
                        ext.eq_ignore_ascii_case("yaml") || ext.eq_ignore_ascii_case("yml")
                    });
                if !is_yaml {
                    continue;
                }
                // Require regular file BEFORE opening (blocks FIFO open hangs) and re-check
                // on the open FD to close symlink/path TOCTOU races.
                if !resolved_meta.is_file() {
                    index.parse_drop_count += 1;
                    continue;
                }
                if resolved_meta.len() > MAX_TEMPLATE_FILE_BYTES {
                    continue;
                }

                let Ok(file) = std::fs::File::open(&canonical_path) else {
                    index.parse_drop_count += 1;
                    continue;
                };
                let Ok(fd_meta) = file.metadata() else {
                    index.parse_drop_count += 1;
                    continue;
                };
                if !fd_meta.is_file() {
                    index.parse_drop_count += 1;
                    continue;
                }
                if fd_meta.len() > MAX_TEMPLATE_FILE_BYTES {
                    continue;
                }

                let mut raw_bytes = Vec::new();
                let read_res = file
                    .take(MAX_TEMPLATE_FILE_BYTES.saturating_add(1))
                    .read_to_end(&mut raw_bytes);
                if read_res.is_err() || (raw_bytes.len() as u64) > MAX_TEMPLATE_FILE_BYTES {
                    index.parse_drop_count += 1;
                    continue;
                }
                let Ok(content) = String::from_utf8(raw_bytes) else {
                    index.parse_drop_count += 1;
                    continue;
                };
                let rel = path
                    .strip_prefix(&canonical_root)
                    .unwrap_or(&path)
                    .display()
                    .to_string();
                match parse_template_metadata_yaml(&content, &rel) {
                    Some(meta) => {
                        index.insert(meta);
                    }
                    None => {
                        index.parse_drop_count += 1;
                    }
                }
            }
            // Push subdirs in reverse sorted order so stack pop visits them in ascending order.
            for sub in subdirs.into_iter().rev() {
                stack.push(sub);
            }
        }

        Ok(index)
    }

    /// Inserts a parsed [`TemplateMetadata`] entry directly, updating pre-indexed tag lookups.
    pub fn insert(&mut self, meta: TemplateMetadata) {
        if let Some(prev) = self.templates.get(&meta.id) {
            for old_tag in &prev.tags {
                if let Some(ids) = self.tag_index.get_mut(old_tag) {
                    ids.remove(&prev.id);
                    if ids.is_empty() {
                        self.tag_index.remove(old_tag);
                    }
                }
            }
        }
        let id = meta.id.clone();
        let id_lower = id.to_ascii_lowercase();
        let name_lower = meta.name.to_ascii_lowercase();
        for tag in &meta.tags {
            let norm_tag = tag.to_ascii_lowercase();
            self.tag_index
                .entry(norm_tag)
                .or_default()
                .insert(id.clone());
        }
        self.lower_id_name
            .insert(id.clone(), (id_lower, name_lower));
        self.templates.insert(id, meta);
    }

    /// Returns the number of indexed templates.
    #[must_use]
    pub fn len(&self) -> usize {
        self.templates.len()
    }

    /// Returns `true` if no templates are indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.templates.is_empty()
    }

    /// Returns the count of files skipped due to missing `id` or unreadable YAML metadata.
    #[must_use]
    pub const fn parse_drop_count(&self) -> u64 {
        self.parse_drop_count
    }

    /// Looks up a template by `id`.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&TemplateMetadata> {
        self.templates.get(id)
    }

    /// Matches indexed templates against an observed technology stack (case-insensitive tags /
    /// id / name match) using pre-indexed tag buckets and pre-lowercased fields, returning
    /// results sorted from highest to lowest severity.
    #[must_use]
    pub fn match_technologies(&self, observed_technologies: &[String]) -> Vec<&TemplateMetadata> {
        let needles: BTreeSet<String> = observed_technologies
            .iter()
            .map(|t| t.trim().to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect();
        if needles.is_empty() {
            return Vec::new();
        }

        let mut matched_ids: BTreeSet<&str> = BTreeSet::new();
        // Fast O(1) exact tag index hits.
        for tech in &needles {
            if let Some(ids) = self.tag_index.get(tech) {
                for id in ids {
                    matched_ids.insert(id.as_str());
                }
            }
        }
        // Zero-allocation substring scan over pre-lowercased (id, name) pairs.
        for (id, (id_lower, name_lower)) in &self.lower_id_name {
            if matched_ids.contains(id.as_str()) {
                continue;
            }
            if needles
                .iter()
                .any(|tech| id_lower.contains(tech.as_str()) || name_lower.contains(tech.as_str()))
            {
                matched_ids.insert(id.as_str());
            }
        }

        let mut matches: Vec<&TemplateMetadata> = matched_ids
            .into_iter()
            .filter_map(|id| self.templates.get(id))
            .collect();
        matches.sort_by(|a, b| b.severity.cmp(&a.severity).then_with(|| a.id.cmp(&b.id)));
        matches
    }

    /// Computes a deterministic diff between `previous` and `self` (current catalog).
    #[must_use]
    pub fn diff_since(&self, previous: &Self) -> TemplateCatalogDiff {
        let mut diff = TemplateCatalogDiff::default();
        for (id, curr) in &self.templates {
            match previous.templates.get(id) {
                None => diff.added.push(curr.clone()),
                Some(prev) if prev.content_blake3 != curr.content_blake3 => {
                    diff.updated.push(curr.clone());
                }
                Some(_) => {}
            }
        }
        for id in previous.templates.keys() {
            if !self.templates.contains_key(id) {
                diff.removed_ids.push(id.clone());
            }
        }
        diff
    }

    /// Emits read-only [`DeltaEventKind::TemplateDeltaMatched`] events for operator review
    /// whenever newly added or updated templates match an asset's observed technology stack.
    #[must_use]
    pub fn delta_events_for_stack(
        program_id: &str,
        asset_key: &str,
        observed_technologies: &[String],
        diff: &TemplateCatalogDiff,
        detected_at_unix: i64,
    ) -> Vec<DeltaEvent> {
        let needles: BTreeSet<String> = observed_technologies
            .iter()
            .map(|t| t.trim().to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect();
        if needles.is_empty() {
            return Vec::new();
        }
        let mut events = Vec::new();
        for meta in diff.added.iter().chain(diff.updated.iter()) {
            if template_matches_stack(meta, &needles) {
                let material = format!(
                    "{program_id}|template_delta_matched|{asset_key}|{}|{}",
                    meta.id, meta.content_blake3
                );
                let detail = serde_json::json!({
                    "template_id": meta.id,
                    "name": meta.name,
                    "severity": meta.severity.as_str(),
                    "cve_ids": meta.cve_ids,
                    "tags": meta.tags,
                });
                events.push(DeltaEvent {
                    event_id: blake3_hex(material.as_bytes()),
                    program_id: program_id.to_owned(),
                    kind: DeltaEventKind::TemplateDeltaMatched,
                    canonical_key: format!("{asset_key}#{}", meta.id),
                    detail_json: detail.to_string(),
                    detected_at_unix,
                });
            }
        }
        events
    }
}

fn template_matches_stack(meta: &TemplateMetadata, needles: &BTreeSet<String>) -> bool {
    let id_lower = meta.id.to_ascii_lowercase();
    let name_lower = meta.name.to_ascii_lowercase();
    needles.iter().any(|tech| {
        meta.tags.iter().any(|tag| tag == tech)
            || id_lower.contains(tech.as_str())
            || name_lower.contains(tech.as_str())
    })
}

/// Zero-`serde_yaml` line-state parser extracting `id`, `info.name`, `info.severity`,
/// `info.tags`, `info.classification.cve-id`, and `info.classification.cwe-id`.
#[must_use]
pub fn parse_template_metadata_yaml(
    content: &str,
    relative_path: &str,
) -> Option<TemplateMetadata> {
    let mut id: Option<String> = None;
    let mut name: Option<String> = None;
    let mut severity = FindingSeverity::Info;
    let mut tags: BTreeSet<String> = BTreeSet::new();
    let mut cve_ids: BTreeSet<String> = BTreeSet::new();
    let mut cwe_ids: BTreeSet<String> = BTreeSet::new();

    let mut in_info = false;
    let mut info_indent: usize = 0;
    let mut info_child_indent: Option<usize> = None;
    let mut in_classification = false;
    let mut class_indent: usize = 0;
    let mut active_list: Option<&'static str> = None;
    let mut list_parent_indent: usize = 0;
    let mut block_scalar_parent_indent: Option<usize> = None;

    for raw_line in content.lines() {
        let indent = leading_yaml_indent(raw_line);

        // Skip multiline YAML block-scalar continuations (`|`, `>`, `|-`, `>+`, etc.)
        // BEFORE comment stripping so indented `severity:`/`name:` text inside `description: |`
        // can never clobber real metadata fields.
        if let Some(parent_indent) = block_scalar_parent_indent {
            if raw_line.trim().is_empty() || indent > parent_indent {
                continue;
            }
            block_scalar_parent_indent = None;
        }

        let line = strip_yaml_inline_comment(raw_line);
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed == "---" || trimmed == "..." {
            continue;
        }

        // Top-level keys reset nested sections.
        if indent == 0 {
            in_info = false;
            info_child_indent = None;
            in_classification = false;
            active_list = None;
            if let Some((key, val)) = split_yaml_kv(trimmed) {
                if is_yaml_block_scalar_indicator(val) {
                    block_scalar_parent_indent = Some(indent);
                    continue;
                }
                match key {
                    "id" => {
                        let cleaned = unquote_yaml_scalar(val);
                        if !cleaned.is_empty() {
                            id = Some(cleaned);
                        }
                    }
                    "info" => {
                        in_info = true;
                        info_indent = indent;
                    }
                    _ => {}
                }
            }
            continue;
        }

        if !in_info || indent <= info_indent {
            continue;
        }

        if info_child_indent.is_none() {
            info_child_indent = Some(indent);
        }

        // Handle multiline YAML list items `- value`
        if let Some(list_kind) = active_list {
            if indent >= list_parent_indent && trimmed.starts_with('-') {
                let item = unquote_yaml_scalar(trimmed.trim_start_matches('-').trim());
                if !item.is_empty() {
                    match list_kind {
                        "tags" => {
                            tags.insert(item.to_ascii_lowercase());
                        }
                        "cve" => {
                            cve_ids.insert(item.to_ascii_uppercase());
                        }
                        "cwe" => {
                            cwe_ids.insert(item.to_ascii_uppercase());
                        }
                        _ => {}
                    }
                }
                continue;
            } else if indent <= list_parent_indent {
                active_list = None;
            }
        }

        if in_classification && indent <= class_indent {
            in_classification = false;
        }

        if let Some((key, val)) = split_yaml_kv(trimmed) {
            if is_yaml_block_scalar_indicator(val) {
                block_scalar_parent_indent = Some(indent);
                continue;
            }
            if in_classification && indent > class_indent {
                match key {
                    "cve-id" | "cve_id" => {
                        if val.is_empty() {
                            active_list = Some("cve");
                            list_parent_indent = indent;
                        } else {
                            for item in parse_yaml_list_or_csv(val) {
                                cve_ids.insert(item.to_ascii_uppercase());
                            }
                        }
                    }
                    "cwe-id" | "cwe_id" => {
                        if val.is_empty() {
                            active_list = Some("cwe");
                            list_parent_indent = indent;
                        } else {
                            for item in parse_yaml_list_or_csv(val) {
                                cwe_ids.insert(item.to_ascii_uppercase());
                            }
                        }
                    }
                    _ => {}
                }
            } else if Some(indent) == info_child_indent {
                match key {
                    "name" => {
                        let cleaned = unquote_yaml_scalar(val);
                        if !cleaned.is_empty() {
                            name = Some(cleaned);
                        }
                    }
                    "severity" => {
                        severity = parse_finding_severity(&unquote_yaml_scalar(val));
                    }
                    "tags" => {
                        if val.is_empty() {
                            active_list = Some("tags");
                            list_parent_indent = indent;
                        } else {
                            for item in parse_yaml_list_or_csv(val) {
                                tags.insert(item.to_ascii_lowercase());
                            }
                        }
                    }
                    "classification" => {
                        in_classification = true;
                        class_indent = indent;
                    }
                    "cve-id" | "cve_id" => {
                        for item in parse_yaml_list_or_csv(val) {
                            cve_ids.insert(item.to_ascii_uppercase());
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let id = id?;
    let name = name.unwrap_or_else(|| id.clone());
    Some(TemplateMetadata {
        id,
        name,
        severity,
        tags: tags.into_iter().collect(),
        cve_ids: cve_ids.into_iter().collect(),
        cwe_ids: cwe_ids.into_iter().collect(),
        content_blake3: blake3_hex(content.as_bytes()),
        relative_path: relative_path.to_owned(),
    })
}

fn leading_yaml_indent(line: &str) -> usize {
    let mut cols = 0_usize;
    for b in line.bytes() {
        match b {
            b' ' => cols += 1,
            b'\t' => cols += 2,
            _ => break,
        }
    }
    cols
}

fn is_yaml_block_scalar_indicator(val: &str) -> bool {
    let t = val.trim();
    let Some(first) = t.as_bytes().first().copied() else {
        return false;
    };
    if first != b'|' && first != b'>' {
        return false;
    }
    t[1..]
        .bytes()
        .all(|b| matches!(b, b'+' | b'-' | b'1'..=b'9'))
}

fn strip_yaml_inline_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let bytes = line.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'\'' if !in_double => in_single = !in_single,
            b'"' if !in_single => in_double = !in_double,
            b'#' if !in_single && !in_double && (i == 0 || bytes[i - 1].is_ascii_whitespace()) => {
                return &line[..i];
            }
            _ => {}
        }
    }
    line
}

fn split_yaml_kv(trimmed: &str) -> Option<(&str, &str)> {
    let (k, v) = trimmed.split_once(':')?;
    let key = k.trim();
    if key.is_empty() {
        return None;
    }
    Some((key, v.trim()))
}

fn unquote_yaml_scalar(raw: &str) -> String {
    let t = raw.trim();
    if (t.starts_with('"') && t.ends_with('"') && t.len() >= 2)
        || (t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2)
    {
        t[1..t.len() - 1].trim().to_owned()
    } else {
        t.to_owned()
    }
}

fn split_quote_aware_csv(input: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut start = 0_usize;
    for (idx, ch) in input.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_double => escaped = true,
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            ',' if !in_single && !in_double => {
                parts.push(&input[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    parts.push(&input[start..]);
    parts
}

fn parse_yaml_list_or_csv(raw: &str) -> Vec<String> {
    let t = raw.trim();
    if t.starts_with('[') && t.ends_with(']') && t.len() >= 2 {
        // Bracketed YAML flow sequence: quote-aware split first, then unquote each item.
        let inner = &t[1..t.len() - 1];
        return split_quote_aware_csv(inner)
            .into_iter()
            .map(unquote_yaml_scalar)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("null") && s != "~")
            .collect();
    }
    // Check if the entire string is a single quoted CSV string (e.g. `"cve,nginx"`).
    let is_single_outer_quoted = ((t.starts_with('"') && t.ends_with('"'))
        || (t.starts_with('\'') && t.ends_with('\'')))
        && split_quote_aware_csv(t).len() == 1;
    let source = if is_single_outer_quoted {
        unquote_yaml_scalar(t)
    } else {
        t.to_owned()
    };
    split_quote_aware_csv(&source)
        .into_iter()
        .map(unquote_yaml_scalar)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("null") && s != "~")
        .collect()
}

fn filter_passive_seed_domains(
    inputs: &[StageInput],
    scope: &dyn ScopeEvaluator,
) -> (Vec<String>, u64) {
    let mut domains = BTreeSet::new();
    let mut skipped = 0_u64;
    for item in inputs {
        let Some(host) = normalize_valid_fqdn(&item.canonical_target) else {
            skipped += 1;
            continue;
        };
        if is_hard_blocked_hostname(&host, scope.allow_loopback_sim()) {
            skipped += 1;
            continue;
        }
        if scope
            .evaluate(
                &ScopeCandidate::Host { host: host.clone() },
                ScopeAction::Passive,
            )
            .is_allowed()
        {
            domains.insert(host);
        } else {
            skipped += 1;
        }
    }
    (domains.into_iter().collect(), skipped)
}

fn write_scoped_temp_list(
    scratch_dir: &Path,
    prefix: &str,
    items: &[String],
) -> Result<tempfile::NamedTempFile, StageError> {
    std::fs::create_dir_all(scratch_dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(scratch_dir, std::fs::Permissions::from_mode(0o700));
    }
    let mut file = tempfile::Builder::new()
        .prefix(prefix)
        .suffix(".txt")
        .tempfile_in(scratch_dir)?;
    use std::io::Write;
    for item in items {
        writeln!(file, "{item}")?;
    }
    file.flush()?;
    Ok(file)
}

fn normalize_valid_fqdn(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    // Single `strip_prefix("*.")` only: reject repeated wildcards like `*.*.acme.example`.
    let single_stripped = trimmed.strip_prefix("*.").unwrap_or(trimmed);
    let cleaned = single_stripped.trim_end_matches('.').to_ascii_lowercase();
    if cleaned.is_empty()
        || cleaned.len() > 253
        || cleaned.contains("u003e")
        || cleaned.contains("u003c")
        || cleaned.contains("u002f")
        || cleaned.contains("u0022")
        || cleaned
            .bytes()
            .any(|b| b <= 0x20 || b == 0x7f || matches!(b, b'/' | b'@' | b':' | b'?' | b'#' | b'*'))
    {
        return None;
    }
    let ascii = if cleaned.is_ascii() {
        cleaned
    } else {
        idna::domain_to_ascii_strict(&cleaned).ok()?
    };
    let labels: Vec<&str> = ascii.split('.').collect();
    if labels.len() < 2 {
        return None;
    }
    for label in labels {
        if label.is_empty()
            || label.len() > 63
            || label.starts_with('-')
            || label.ends_with('-')
            || !label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return None;
        }
    }
    Some(ascii)
}

fn parse_bounded_u16(val: &Value, min: u16, max: u16) -> Option<u16> {
    let raw_u64 = if let Some(n) = val.as_u64() {
        n
    } else if let Some(s) = val.as_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        trimmed.parse::<u64>().ok()?
    } else {
        return None;
    };
    let narrowed = u16::try_from(raw_u64).ok()?;
    if (min..=max).contains(&narrowed) {
        Some(narrowed)
    } else {
        None
    }
}

fn infer_platform_from_program_id(program_id: &str) -> Platform {
    let lower = program_id.trim().to_ascii_lowercase();
    if lower.starts_with("h1:") || lower.starts_with("hackerone:") {
        Platform::HackerOne
    } else if lower.starts_with("bc:") || lower.starts_with("bugcrowd:") {
        Platform::Bugcrowd
    } else if lower.starts_with("intigriti:") {
        Platform::Intigriti
    } else if lower.starts_with("ywh:") || lower.starts_with("yeswehack:") {
        Platform::YesWeHack
    } else if lower.starts_with("federacy:") {
        Platform::Federacy
    } else if lower.starts_with("immunefi:") {
        Platform::Immunefi
    } else if lower.starts_with("hackenproof:") {
        Platform::HackenProof
    } else if lower.starts_with("bugbountych:") {
        Platform::BugBountyCh
    } else {
        Platform::Custom
    }
}

fn ingest_subject_ans(
    program_id: &str,
    host_node_id: &str,
    val: &Value,
    scope: &dyn ScopeEvaluator,
    batch: &mut TelemetryIngestBatch,
    nodes: &mut BTreeMap<String, GraphNode>,
    edges: &mut BTreeSet<(String, String, String, u32)>,
) {
    let Some(sans) = val.get("subject_an").and_then(Value::as_array) else {
        return;
    };
    for san in sans.iter().filter_map(Value::as_str) {
        let trimmed = san.trim();
        let cleaned = trimmed
            .strip_prefix("*.")
            .unwrap_or(trimmed)
            .to_ascii_lowercase();
        if let Some(san_host) = normalize_valid_fqdn(&cleaned) {
            if is_hard_blocked_hostname(&san_host, scope.allow_loopback_sim()) {
                continue;
            }
            let dist = match scope.evaluate(
                &ScopeCandidate::Host {
                    host: san_host.clone(),
                },
                ScopeAction::Passive,
            ) {
                ScopeDecision::Allow { .. } => 0,
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                } => 1,
                ScopeDecision::Deny {
                    reason:
                        ScopeDenyReason::ExplicitlyExcluded { .. }
                        | ScopeDenyReason::HardBlockedInfra { .. }
                        | ScopeDenyReason::PolicyDisallowed { .. }
                        | ScopeDenyReason::MalformedCandidate { .. }
                        | ScopeDenyReason::MixedPrivateResolution { .. }
                        | ScopeDenyReason::FeedHostNotAllowed { .. },
                } => {
                    batch.dropped_out_of_scope += 1;
                    continue;
                }
            };
            let san_node_id =
                upsert_graph_node(nodes, program_id, "fqdn", &san_host, dist, 1, "{}");
            if san_node_id != host_node_id {
                edges.insert((host_node_id.to_owned(), san_node_id, "CERT_SAN".into(), 150));
            }
        }
    }
}

fn is_sensitive_query_param(key: &str) -> bool {
    let k = key.trim().to_ascii_lowercase();
    matches!(
        k.as_str(),
        "token"
            | "access_token"
            | "refresh_token"
            | "id_token"
            | "auth"
            | "authorization"
            | "api_key"
            | "apikey"
            | "key"
            | "secret"
            | "client_secret"
            | "password"
            | "passwd"
            | "pwd"
            | "session"
            | "session_id"
            | "sessionid"
            | "sid"
            | "jwt"
            | "sig"
            | "signature"
            | "x-amz-signature"
            | "x-amz-credential"
            | "x-amz-security-token"
            | "private_key"
            | "bearer"
            | "code"
    ) || k.ends_with("_token")
        || k.ends_with("_secret")
        || k.ends_with("_key")
        || k.ends_with("apikey")
}

fn scrub_url_query_secrets(raw_url: &str, redactor: &SecretRedactor) -> String {
    let Ok(mut parsed) = Url::parse(raw_url) else {
        return redactor.scrub(raw_url);
    };
    if parsed.query().is_none() {
        return redactor.scrub(parsed.as_str());
    }
    let pairs: Vec<(String, String)> = parsed
        .query_pairs()
        .map(|(k, v)| {
            let key_str = k.into_owned();
            let val_str = v.into_owned();
            let new_val = if is_sensitive_query_param(&key_str) {
                "[REDACTED]".to_owned()
            } else {
                redactor.scrub(&val_str)
            };
            (key_str, new_val)
        })
        .collect();
    {
        let mut ser = parsed.query_pairs_mut();
        ser.clear();
        for (k, v) in &pairs {
            ser.append_pair(k, v);
        }
    }
    redactor.scrub(parsed.as_str())
}

fn canonicalize_url_no_query(raw: &str) -> String {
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
            let norm_path = if raw_path.len() > 1 {
                raw_path.trim_end_matches('/')
            } else if raw_path.is_empty() {
                "/"
            } else {
                raw_path
            };
            return format!("{scheme}://{host}{port_suffix}{norm_path}");
        }
    }
    let without_frag = trimmed.split('#').next().unwrap_or(trimmed);
    let without_query = without_frag.split('?').next().unwrap_or(without_frag);
    let norm = without_query.trim().to_ascii_lowercase();
    if norm.len() > 1 {
        norm.trim_end_matches('/').to_owned()
    } else {
        norm
    }
}

fn parse_ip_or_socket_addr(raw: &str) -> Option<IpAddr> {
    let trimmed = raw.trim();
    if let Ok(ip) = trimmed.parse::<IpAddr>() {
        return Some(ip);
    }
    if let Ok(sa) = trimmed.parse::<std::net::SocketAddr>() {
        return Some(sa.ip());
    }
    None
}

/// Extracts all IP values from telemetry fields (`ip`, `host_ip`, `a[]`, `aaaa[]`, `ips[]`),
/// failing closed (`Err(())`) if any explicitly supplied IP entry is malformed/unparseable.
fn extract_record_ips(val: &Value) -> Result<Vec<IpAddr>, ()> {
    let mut ips = Vec::new();
    for key in ["ip", "host_ip"] {
        if let Some(field) = val.get(key) {
            if field.is_null() {
                continue;
            }
            let Some(s) = field.as_str() else {
                return Err(());
            };
            let trimmed = s.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some(ip) = parse_ip_or_socket_addr(trimmed) else {
                return Err(());
            };
            ips.push(ip);
        }
    }
    for key in ["a", "aaaa", "ips"] {
        if let Some(arr) = val.get(key).and_then(Value::as_array) {
            for item in arr {
                let Some(s) = item.as_str() else {
                    return Err(());
                };
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Some(ip) = parse_ip_or_socket_addr(trimmed) else {
                    return Err(());
                };
                ips.push(ip);
            }
        }
    }
    Ok(ips)
}

fn validate_optional_record_ips(ips: &[IpAddr], scope: &dyn ScopeEvaluator) -> bool {
    let allow_loopback = scope.allow_loopback_sim();
    for &ip in ips {
        if is_hard_blocked_ip(ip, allow_loopback).is_some() {
            return false;
        }
        if !scope.evaluate_ip(ip, ScopeAction::Passive).is_allowed() {
            return false;
        }
    }
    true
}

fn validate_telemetry_url(raw: &str, scope: &dyn ScopeEvaluator) -> Option<(String, String)> {
    let allow_loopback = scope.allow_loopback_sim();
    let trimmed = raw.trim();
    let url_candidate = if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_owned()
    } else {
        format!("https://{trimmed}")
    };
    let parsed = Url::parse(&url_candidate).ok()?;
    if !matches!(parsed.scheme(), "http" | "https")
        || !parsed.username().is_empty()
        || parsed.password().is_some()
    {
        return None;
    }
    let host = match parsed.host()? {
        url::Host::Domain(d) => {
            let norm = d.trim_end_matches('.').to_ascii_lowercase();
            if is_hard_blocked_hostname(&norm, allow_loopback) {
                return None;
            }
            norm
        }
        url::Host::Ipv4(v4) => {
            let ip = IpAddr::V4(v4);
            if is_hard_blocked_ip(ip, allow_loopback).is_some()
                || !scope.evaluate_ip(ip, ScopeAction::Passive).is_allowed()
            {
                return None;
            }
            v4.to_string()
        }
        url::Host::Ipv6(v6) => {
            let ip = IpAddr::V6(v6);
            if is_hard_blocked_ip(ip, allow_loopback).is_some()
                || !scope.evaluate_ip(ip, ScopeAction::Passive).is_allowed()
            {
                return None;
            }
            v6.to_string()
        }
    };

    let norm_url = parsed.as_str().to_owned();
    // ScopeCandidate::Url is authoritative so UrlPrefix path restrictions and exclusions are
    // enforced fail-closed without being bypassed by a broader host check.
    if !scope
        .evaluate(
            &ScopeCandidate::Url {
                url: norm_url.clone(),
            },
            ScopeAction::Passive,
        )
        .is_allowed()
    {
        return None;
    }

    Some((norm_url, host))
}

fn classify_url_signals(url: &str, obs: &mut AssetObservables) {
    let lower = url.to_ascii_lowercase();
    if lower.contains("admin")
        || lower.contains("staging")
        || lower.contains("uat")
        || lower.contains("dev.")
        || lower.contains("internal")
    {
        obs.is_admin_or_staging = true;
    }
    if lower.contains("/api")
        || lower.contains("graphql")
        || lower.contains("openapi")
        || lower.contains("swagger")
        || lower.contains("grpc")
    {
        obs.has_api_or_graphql = true;
    }
    if lower.contains("login")
        || lower.contains("oauth")
        || lower.contains("sso")
        || lower.contains("saml")
        || lower.contains("/auth")
    {
        obs.has_auth_or_sso = true;
    }
    if lower.contains("upload") || lower.contains("webhook") || lower.contains("import") {
        obs.has_upload_or_webhook = true;
    }
}

fn upsert_graph_node(
    nodes: &mut BTreeMap<String, GraphNode>,
    program_id: &str,
    kind: &str,
    canonical_key: &str,
    scope_distance: u8,
    hop_depth: u8,
    metadata_json: &str,
) -> String {
    let node_id = deterministic_graph_node_id(program_id, kind, canonical_key);
    nodes
        .entry(node_id.clone())
        .and_modify(|existing| {
            existing.scope_distance = existing.scope_distance.min(scope_distance);
            existing.hop_depth = existing.hop_depth.min(hop_depth.min(2));
        })
        .or_insert_with(|| GraphNode {
            node_id: node_id.clone(),
            program_id: program_id.to_owned(),
            kind: kind.to_owned(),
            canonical_key: canonical_key.to_owned(),
            scope_distance,
            hop_depth: hop_depth.min(2),
            metadata_json: metadata_json.to_owned(),
        });
    node_id
}

#[allow(clippy::too_many_arguments)]
fn build_candidate_finding(
    program_id: &str,
    platform: Platform,
    norm_url: &str,
    rule_id: &str,
    matcher_name: &str,
    title: &str,
    severity: FindingSeverity,
    cwe_id: Option<String>,
    cve_id: Option<String>,
    redacted_evidence: String,
    now: i64,
) -> Finding {
    let url_no_query = canonicalize_url_no_query(norm_url);
    let finding_key = canonical_finding_key(program_id, &url_no_query, rule_id, matcher_name);
    Finding {
        finding_key,
        program_id: program_id.to_owned(),
        platform,
        target_url: norm_url.to_owned(),
        rule_id: rule_id.to_owned(),
        matcher_name: matcher_name.to_owned(),
        title: title.to_owned(),
        severity,
        status: FindingStatus::Candidate,
        cwe_id,
        cve_id,
        cvss_vector: None,
        cvss_score: None,
        redacted_evidence,
        oracle_receipt: None,
        duplicate_risk: None,
        first_seen_unix: now,
        last_seen_unix: now,
    }
}

fn parse_finding_severity(raw: &str) -> FindingSeverity {
    match raw.trim().to_ascii_lowercase().as_str() {
        "critical" => FindingSeverity::Critical,
        "high" => FindingSeverity::High,
        "medium" => FindingSeverity::Medium,
        "low" => FindingSeverity::Low,
        _ => FindingSeverity::Info,
    }
}

fn first_string_or_array_item(val: &Value) -> Option<String> {
    if let Some(s) = val.as_str() {
        let t = s.trim();
        if !t.is_empty() {
            return Some(t.to_owned());
        }
    }
    if let Some(arr) = val.as_array() {
        for item in arr {
            if let Some(s) = item.as_str() {
                let t = s.trim();
                if !t.is_empty() {
                    return Some(t.to_owned());
                }
            }
        }
    }
    None
}

/// Convenience helper returning a mock [`PathBuf`] for tests or registry lookups.
#[must_use]
pub fn default_scratch_dir() -> PathBuf {
    std::env::temp_dir().join("lodestone-runner-scratch")
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use lodestone_core::{CommandResult, CommandSpec, PodProfile, ProgramPolicy};
    use parking_lot::Mutex;
    use tokio_util::sync::CancellationToken;

    use super::*;

    struct MockExecutor {
        recorded_specs: Mutex<Vec<CommandSpec>>,
        stdout_lines: Vec<String>,
        dropped_lines: u64,
    }

    impl MockExecutor {
        fn new(stdout_lines: Vec<String>, dropped_lines: u64) -> Self {
            Self {
                recorded_specs: Mutex::new(Vec::new()),
                stdout_lines,
                dropped_lines,
            }
        }
    }

    #[async_trait]
    impl CommandExecutor for MockExecutor {
        async fn run(
            &self,
            spec: Trusted<CommandSpec>,
            _cancel: CancellationToken,
        ) -> Result<CommandResult, StageError> {
            self.recorded_specs.lock().push(spec.into_inner());
            Ok(CommandResult {
                exit_code: Some(0),
                stdout_lines: self.stdout_lines.clone(),
                stderr_tail: String::new(),
                dropped_lines: self.dropped_lines,
                elapsed_ms: 5,
            })
        }
    }

    struct AcmeScope {
        excluded_hosts: Vec<String>,
        excluded_ips: Vec<IpAddr>,
    }

    impl ScopeEvaluator for AcmeScope {
        fn evaluate(&self, candidate: &ScopeCandidate, _action: ScopeAction) -> ScopeDecision {
            let host = match candidate {
                ScopeCandidate::Host { host } => host.clone(),
                ScopeCandidate::Url { url } => Url::parse(url)
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_owned))
                    .unwrap_or_default(),
                ScopeCandidate::Ip { ip } => ip.to_string(),
                ScopeCandidate::SourceRepo { .. } => String::new(),
            };
            if self.excluded_hosts.iter().any(|e| e == &host) {
                return ScopeDecision::Deny {
                    reason: ScopeDenyReason::ExplicitlyExcluded {
                        rule_id: "ex-host".into(),
                    },
                };
            }
            if host == "acme.example" || host.ends_with(".acme.example") {
                ScopeDecision::Allow {
                    program_id: "h1:acme".into(),
                    rule_id: "inc-acme".into(),
                    eligible_for_bounty: true,
                }
            } else {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                }
            }
        }

        fn evaluate_ip(&self, ip: IpAddr, _action: ScopeAction) -> ScopeDecision {
            if self.excluded_ips.contains(&ip) {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::ExplicitlyExcluded {
                        rule_id: "ex-ip".into(),
                    },
                }
            } else {
                ScopeDecision::Allow {
                    program_id: "h1:acme".into(),
                    rule_id: "inc-ip".into(),
                    eligible_for_bounty: true,
                }
            }
        }

        fn evaluate_cname_chain(&self, cnames: &[String], _action: ScopeAction) -> ScopeDecision {
            for hop in cnames {
                if self.excluded_hosts.iter().any(|e| e == hop) {
                    return ScopeDecision::Deny {
                        reason: ScopeDenyReason::ExplicitlyExcluded {
                            rule_id: "ex-cname".into(),
                        },
                    };
                }
            }
            ScopeDecision::Allow {
                program_id: "h1:acme".into(),
                rule_id: "inc-cname".into(),
                eligible_for_bounty: true,
            }
        }
    }

    fn make_fake_bin_dir(names: &[&str]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        for name in names {
            let p = dir.path().join(name);
            std::fs::write(&p, "#!/bin/sh\nexit 0\n").expect("write");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mut perms = std::fs::metadata(&p).expect("meta").permissions();
                perms.set_mode(0o755);
                std::fs::set_permissions(&p, perms).expect("chmod");
            }
        }
        dir
    }

    fn make_stage_ctx(scratch: &Path, scope: Arc<dyn ScopeEvaluator>) -> StageContext {
        StageContext {
            policy: Trusted::new(ProgramPolicy::default()),
            scope,
            pod_budget: PodProfile::Standard4Gb.budget(),
            cancel: CancellationToken::new(),
            proxy_url: None,
            scratch_dir: scratch.to_path_buf(),
        }
    }

    #[tokio::test]
    async fn chaos_cli_adapter_handles_zero_key_fallback_and_env_only_streaming() {
        let bin_dir = make_fake_bin_dir(&["chaos"]);
        let scratch = tempfile::tempdir().expect("scratch");
        let registry =
            BinaryRegistry::discover_in_dirs(vec![bin_dir.path().to_path_buf()], &["chaos"]);
        let scope = Arc::new(AcmeScope {
            excluded_hosts: vec!["excluded.acme.example".into()],
            excluded_ips: Vec::new(),
        });
        let ctx = make_stage_ctx(scratch.path(), scope);
        let inputs = vec![StageInput {
            program_id: "h1:acme".into(),
            canonical_target: "acme.example".into(),
            hop_depth: 0,
            metadata_json: None,
        }];

        // 1. Zero-key graceful fallback: never fails, never invokes binary, reports DegradedNative.
        let mock_zero = Arc::new(MockExecutor::new(vec!["api.acme.example".into()], 0));
        let adapter_zero = ChaosCliAdapter::new(mock_zero.clone(), registry.clone())
            .with_key_source(ChaosKeySource::Fixed(None));
        assert!(matches!(
            adapter_zero.health_check().await,
            AdapterStatus::DegradedNative { .. }
        ));
        let (tx0, mut rx0) = mpsc::channel(16);
        let stats0 = adapter_zero
            .execute(&ctx, &inputs, tx0)
            .await
            .expect("fallback ok");
        assert_eq!(stats0.outputs_emitted, 0);
        assert!(rx0.recv().await.is_none());
        assert!(mock_zero.recorded_specs.lock().is_empty());

        // 2. With env-only key: streams valid in-scope FQDNs, drops excluded/OOS/dirty lines,
        //    and NEVER puts the API key in CLI args!
        let secret_key = "pdcp_super_secret_env_only_key";
        let mock_live = Arc::new(MockExecutor::new(
            vec![
                "api.acme.example".into(),
                "excluded.acme.example".into(),
                "evil.other.test".into(),
                "u003e dirty line".into(),
                "dev.acme.example".into(),
            ],
            0,
        ));
        let adapter_live = ChaosCliAdapter::new(mock_live.clone(), registry).with_key_source(
            ChaosKeySource::Fixed(Some(Zeroizing::new(secret_key.into()))),
        );
        assert!(matches!(
            adapter_live.health_check().await,
            AdapterStatus::Ready { .. }
        ));
        let (tx1, mut rx1) = mpsc::channel(16);
        let stats1 = adapter_live
            .execute(&ctx, &inputs, tx1)
            .await
            .expect("live ok");
        assert_eq!(stats1.outputs_emitted, 2);
        assert_eq!(stats1.parse_drop_count, 1);

        let mut emitted = Vec::new();
        while let Some(StageOutput::DiscoveredHost { host, source, .. }) = rx1.recv().await {
            assert_eq!(source, "chaos");
            emitted.push(host);
        }
        assert_eq!(emitted, vec!["api.acme.example", "dev.acme.example"]);

        // Verify env-only key injection & exact CLI flag contract (`chaos -dL <file> -silent -duc`).
        let specs = mock_live.recorded_specs.lock();
        assert_eq!(specs.len(), 1);
        assert!(specs[0].args.contains(&"-dL".to_owned()));
        assert!(specs[0].args.contains(&"-silent".to_owned()));
        assert!(specs[0].args.contains(&"-duc".to_owned()));
        assert!(
            !specs[0].args.iter().any(|a| a.contains(secret_key)),
            "API key MUST NEVER appear in CLI arguments"
        );
        assert_eq!(
            specs[0].env.get("PDCP_API_KEY").map(String::as_str),
            Some(secret_key)
        );
    }

    #[test]
    fn dns_gate_stage_enforces_cname_exclusion_mixed_rrset_fail_closed_and_asn_enrichment() {
        let mock = Arc::new(MockExecutor::new(Vec::new(), 0));
        let (asn_enricher, dropped) = AsnMapEnricher::from_asnmap_jsonl(&[
            r#"{"as_number":"AS13335","as_name":"CLOUDFLARENET","as_range":["93.184.216.0/24"]}"#
                .into(),
        ]);
        assert_eq!(dropped, 0);

        let stage = DnsGateStage::new(mock, BinaryRegistry::discover_in_dirs(Vec::new(), &[]))
            .with_asn_enricher(Arc::new(asn_enricher));
        let scope = AcmeScope {
            excluded_hosts: vec!["payments-excluded.acme.example".into()],
            excluded_ips: vec![IpAddr::from_str("203.0.113.55").unwrap()],
        };

        let dnsx_lines = vec![
            // 1. Valid public host + benign CDN CNAME + public IP in AS13335 => PASS!
            r#"{"host":"api.acme.example","a":["93.184.216.34"],"cname":["d123.cloudfront.net"],"cdn_name":"cloudfront"}"#.into(),
            // 2. Mixed public + RFC1918 private RRset => FAIL CLOSED!
            r#"{"host":"mixed.acme.example","a":["93.184.216.34","10.0.0.5"]}"#.into(),
            // 3. Mixed public + AWS IMDS RRset => FAIL CLOSED!
            r#"{"host":"imds.acme.example","a":["93.184.216.34","169.254.169.254"]}"#.into(),
            // 4. CNAME hop pointing to an explicitly excluded domain => FAIL CLOSED!
            r#"{"host":"alias.acme.example","a":["93.184.216.34"],"cname":["hop1.edge.test","payments-excluded.acme.example"]}"#.into(),
            // 5. CNAME hop pointing to cloud metadata hostname => FAIL CLOSED!
            r#"{"host":"meta.acme.example","a":["93.184.216.34"],"cname":["metadata.google.internal"]}"#.into(),
            // 6. Resolved IP in program CIDR/IP exclusion => FAIL CLOSED!
            r#"{"host":"excludedip.acme.example","a":["203.0.113.55"]}"#.into(),
            // 7. Empty RRset => FAIL CLOSED!
            r#"{"host":"empty.acme.example","a":[]}"#.into(),
            // 8. Mixed public IPv4 + NAT64 IPv6 embedding IMDS => FAIL CLOSED!
            r#"{"host":"nat64.acme.example","a":["93.184.216.34"],"aaaa":["64:ff9b::169.254.169.254"]}"#.into(),
        ];

        let (passed, dropped_gate, parse_drops) = stage.gate_dnsx_jsonl(&dnsx_lines, &scope);
        assert_eq!(parse_drops, 0);
        assert_eq!(dropped_gate, 7);
        assert_eq!(passed.len(), 1);
        match &passed[0] {
            StageOutput::DnsResolution {
                host,
                ips,
                cnames,
                cdn_name,
                asn,
            } => {
                assert_eq!(host, "api.acme.example");
                assert_eq!(ips, &vec![IpAddr::from_str("93.184.216.34").unwrap()]);
                assert_eq!(cnames, &vec!["d123.cloudfront.net".to_owned()]);
                assert_eq!(cdn_name.as_deref(), Some("cloudfront"));
                assert_eq!(*asn, Some(13335));
            }
            other => panic!("unexpected output: {other:?}"),
        }
    }

    #[test]
    fn telemetry_ingest_stage_normalizes_jsonl_and_sarif_and_drops_oos_or_private_ip() {
        let stage = TelemetryIngestStage::new();
        let scope = AcmeScope {
            excluded_hosts: vec!["excluded.acme.example".into()],
            excluded_ips: Vec::new(),
        };

        let records = vec![
            // Valid httpx record
            r#"{"url":"https://admin.acme.example/api/v1/login","status_code":200,"a":["93.184.216.34"],"tech":["Nginx","Next.js"]}"#.into(),
            // Private IP httpx record -> MUST be dropped
            r#"{"url":"https://internal.acme.example/","status_code":200,"a":["10.1.2.3"]}"#.into(),
            // Out-of-scope httpx record -> MUST be dropped
            r#"{"url":"https://other.unscoped.test/","status_code":200,"a":["93.184.216.34"]}"#.into(),
            // Valid tlsx record with in-scope and affiliate SAN
            r#"{"host":"admin.acme.example","ip":"93.184.216.34","port":443,"tls_version":"tls13","subject_an":["admin.acme.example","partner.cdn.example"]}"#.into(),
            // Valid nuclei record with secret in extracted-results -> redacted CandidateFinding
            r#"{"template-id":"exposed-config","matcher-name":"aws","matched-at":"https://admin.acme.example/config.json","ip":"93.184.216.34","info":{"name":"Exposed Config","severity":"high","classification":{"cwe-id":"CWE-200"}},"extracted-results":["AKIAIOSFODNN7EXAMPLE"]}"#.into(),
            // Valid OASIS SARIF 2.1.0 document
            r#"{"version":"2.1.0","runs":[{"tool":{"driver":{"name":"audit","rules":[{"id":"SARIF-001","shortDescription":{"text":"Missing HSTS"}}]}},"results":[{"ruleId":"SARIF-001","level":"warning","message":{"text":"Missing header on endpoint"},"locations":[{"physicalLocation":{"artifactLocation":{"uri":"https://admin.acme.example/api/v1/login"}}}]}]}]}"#.into(),
        ];

        let batch = stage.ingest_records("h1:acme", Platform::HackerOne, &records, &scope);
        assert_eq!(batch.dropped_private_ip, 1);
        assert_eq!(batch.dropped_out_of_scope, 1);
        assert_eq!(batch.parse_drop_count, 0);
        assert_eq!(batch.live_origins.len(), 1);
        assert_eq!(batch.candidate_findings.len(), 2);

        // Verify candidate findings are strictly Candidate & secret-redacted.
        for f in &batch.candidate_findings {
            assert_eq!(f.status, FindingStatus::Candidate);
            assert!(!f.redacted_evidence.contains("AKIAIOSFODNN7EXAMPLE"));
        }

        // Verify AssetObservables signal extraction.
        let obs = batch
            .observables
            .iter()
            .find(|o| o.asset_id.contains("admin.acme.example/api/v1/login"))
            .expect("obs");
        assert!(obs.is_admin_or_staging);
        assert!(obs.has_api_or_graphql);
        assert!(obs.has_auth_or_sso);
        assert!(obs.technologies.contains(&"nginx".to_owned()));

        // Verify GraphNode scope_distance (0 for in-scope, 1 for passive affiliate SAN).
        let primary = batch
            .graph_nodes
            .iter()
            .find(|n| n.canonical_key == "admin.acme.example")
            .expect("primary node");
        assert_eq!(primary.scope_distance, 0);
        let affiliate = batch
            .graph_nodes
            .iter()
            .find(|n| n.canonical_key == "partner.cdn.example")
            .expect("affiliate node");
        assert_eq!(affiliate.scope_distance, 1);
    }

    #[test]
    fn template_metadata_index_parses_yaml_without_serde_yaml_and_diffs_catalog() {
        let dir_v1 = tempfile::tempdir().expect("v1");
        let dir_v2 = tempfile::tempdir().expect("v2");

        let tpl_nginx = r#"
id: CVE-2025-11111
info:
  name: Nginx Header Exposure Check
  severity: high
  tags: cve,nginx,misconfig
  classification:
    cve-id: CVE-2025-11111
    cwe-id: CWE-200
"#;
        let tpl_next_v2 = r#"
id: nextjs-middleware-check
info:
  name: "Next.js Middleware Metadata Check"
  severity: critical
  metadata:
    name: "Do Not Clobber Info Name"
  tags:
    - nextjs
    - auth-review
  classification:
    cve-id:
      - CVE-2025-29927
http:
  - method: GET
    name: "Do Not Clobber Either"
"#;

        std::fs::write(dir_v1.path().join("nginx.yaml"), tpl_nginx).expect("write v1");
        std::fs::write(dir_v2.path().join("nginx.yaml"), tpl_nginx).expect("write v2 nginx");
        std::fs::write(dir_v2.path().join("nextjs.yml"), tpl_next_v2).expect("write v2 next");

        let idx1 = TemplateMetadataIndex::index_directory(dir_v1.path()).expect("index v1");
        let idx2 = TemplateMetadataIndex::index_directory(dir_v2.path()).expect("index v2");
        assert_eq!(idx1.len(), 1);
        assert_eq!(idx2.len(), 2);

        let next_meta = idx2.get("nextjs-middleware-check").expect("next meta");
        assert_eq!(next_meta.name, "Next.js Middleware Metadata Check");
        assert_eq!(next_meta.severity, FindingSeverity::Critical);
        assert_eq!(next_meta.cve_ids, vec!["CVE-2025-29927"]);
        assert!(next_meta.tags.contains(&"nextjs".to_owned()));

        let matched = idx2.match_technologies(&["NextJS".into(), "nginx".into()]);
        assert_eq!(matched.len(), 2);
        assert_eq!(matched[0].id, "nextjs-middleware-check"); // Critical ranked before High

        let diff = idx2.diff_since(&idx1);
        assert_eq!(diff.added.len(), 1);
        assert_eq!(diff.added[0].id, "nextjs-middleware-check");
        assert!(diff.updated.is_empty());
        assert!(diff.removed_ids.is_empty());

        let deltas = TemplateMetadataIndex::delta_events_for_stack(
            "h1:acme",
            "https://app.acme.example",
            &["nextjs".into()],
            &diff,
            1_760_000_000,
        );
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].kind, DeltaEventKind::TemplateDeltaMatched);
    }

    #[tokio::test]
    async fn passive_subdomain_stage_merges_subfinder_and_chaos_with_scope_filter() {
        let bin_dir = make_fake_bin_dir(&["subfinder", "chaos"]);
        let scratch = tempfile::tempdir().expect("scratch");
        let registry = BinaryRegistry::discover_in_dirs(
            vec![bin_dir.path().to_path_buf()],
            &["subfinder", "chaos"],
        );

        struct DualMockExecutor;
        #[async_trait]
        impl CommandExecutor for DualMockExecutor {
            async fn run(
                &self,
                spec: Trusted<CommandSpec>,
                _cancel: CancellationToken,
            ) -> Result<CommandResult, StageError> {
                let s = spec.into_inner();
                let name = s
                    .program
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or_default();
                let lines = if name == "subfinder" {
                    assert!(s.args.contains(&"-oJ".to_owned()));
                    assert!(s.args.contains(&"-cs".to_owned()));
                    assert!(s.args.contains(&"-silent".to_owned()));
                    assert!(s.args.contains(&"-nc".to_owned()));
                    assert!(s.args.contains(&"-duc".to_owned()));
                    vec![
                        r#"{"host":"api.acme.example","source":"crtsh"}"#.into(),
                        r#"{"host":"excluded.acme.example","source":"crtsh"}"#.into(),
                        r#"{"host":"evil.other.test","source":"crtsh"}"#.into(),
                        "not-json".into(),
                    ]
                } else {
                    vec!["api.acme.example".into(), "edge.acme.example".into()]
                };
                Ok(CommandResult {
                    exit_code: Some(0),
                    stdout_lines: lines,
                    stderr_tail: String::new(),
                    dropped_lines: 0,
                    elapsed_ms: 3,
                })
            }
        }

        let exec = Arc::new(DualMockExecutor);
        let chaos = ChaosCliAdapter::new(exec.clone(), registry.clone()).with_key_source(
            ChaosKeySource::Fixed(Some(Zeroizing::new("test_key".into()))),
        );
        let stage = PassiveSubdomainStage::new(exec, registry).with_chaos_adapter(chaos);
        let scope = Arc::new(AcmeScope {
            excluded_hosts: vec!["excluded.acme.example".into()],
            excluded_ips: Vec::new(),
        });
        let ctx = make_stage_ctx(scratch.path(), scope);
        let inputs = vec![StageInput {
            program_id: "h1:acme".into(),
            canonical_target: "acme.example".into(),
            hop_depth: 0,
            metadata_json: None,
        }];

        let (tx, mut rx) = mpsc::channel(16);
        let stats = stage.execute(&ctx, &inputs, tx).await.expect("execute");
        assert_eq!(stats.outputs_emitted, 2);
        assert_eq!(stats.parse_drop_count, 1);

        let mut hosts = Vec::new();
        while let Some(StageOutput::DiscoveredHost { host, .. }) = rx.recv().await {
            hosts.push(host);
        }
        assert_eq!(hosts, vec!["api.acme.example", "edge.acme.example"]);
    }

    #[tokio::test]
    async fn regression_stages_hardening_tlsx_san_exclusion_ip_port_yaml_flow_and_nonzero_exit() {
        let stage = TelemetryIngestStage::new();
        let scope = Arc::new(AcmeScope {
            excluded_hosts: vec!["excluded.acme.example".into()],
            excluded_ips: Vec::new(),
        });

        let records = vec![
            // (a) tlsx with explicitly excluded SAN MUST drop `excluded.acme.example` instead of
            //     adding it at scope_distance = 1 (while retaining benign NotInScope affiliate).
            r#"{"host":"api.acme.example","ip":"93.184.216.34:443","port":443,"tls_version":"tls13","subject_an":["api.acme.example","excluded.acme.example","partner.cdn.example"]}"#.into(),
            // (b) Private ip:port and unparseable ip MUST fail closed (dropped_private_ip).
            r#"{"url":"https://api.acme.example/private-port","status_code":200,"ip":"10.0.0.1:443"}"#.into(),
            r#"{"url":"https://api.acme.example/loopback-v6-port","status_code":200,"ip":"[::1]:443"}"#.into(),
            r#"{"url":"https://api.acme.example/garbage-ip","status_code":200,"ip":"not-an-ip-address"}"#.into(),
        ];

        let batch = stage.ingest_records("h1:acme", Platform::HackerOne, &records, scope.as_ref());
        assert_eq!(batch.dropped_private_ip, 3);
        assert!(batch.live_origins.is_empty());
        assert!(
            !batch
                .graph_nodes
                .iter()
                .any(|n| n.canonical_key == "excluded.acme.example"),
            "explicitly excluded SAN MUST NEVER enter graph_nodes"
        );
        assert!(batch
            .graph_nodes
            .iter()
            .any(|n| n.canonical_key == "partner.cdn.example" && n.scope_distance == 1));

        // (c) Bracketed quoted YAML flow lists MUST unquote each element cleanly, and symlinked
        //     oversized YAML target MUST be rejected using resolved file size (not symlink length).
        let yaml = r#"
id: flow-list-check
info:
  name: "Flow List Test"
  severity: high
  tags: ["nextjs", "cve", 'exposure']
  classification:
    cve-id: ["CVE-2025-11111", "CVE-2025-22222"]
"#;
        let parsed = parse_template_metadata_yaml(yaml, "flow.yaml").expect("parse");
        assert_eq!(parsed.tags, vec!["cve", "exposure", "nextjs"]);
        assert_eq!(parsed.cve_ids, vec!["CVE-2025-11111", "CVE-2025-22222"]);

        #[cfg(unix)]
        {
            let dir = tempfile::tempdir().expect("dir");
            let big_target = dir.path().join("huge.bin");
            let mut big_content = String::from("id: huge-tpl\ninfo:\n  name: Big\n# ");
            big_content.push_str(&"A".repeat((MAX_TEMPLATE_FILE_BYTES as usize) + 128));
            std::fs::write(&big_target, big_content).expect("write big");
            let link_path = dir.path().join("link_huge.yaml");
            std::os::unix::fs::symlink(&big_target, &link_path).expect("symlink");

            let idx = TemplateMetadataIndex::index_directory(dir.path()).expect("index");
            assert!(
                idx.get("huge-tpl").is_none(),
                "symlink pointing to file > MAX_TEMPLATE_FILE_BYTES must be skipped"
            );
        }

        // (d) HTML-escaped Chaos dirty prefix rejected + non-zero exit with empty stdout returns Err.
        assert!(normalize_valid_fqdn("u003ewww.coinspot.com.au").is_none());
        assert!(normalize_valid_fqdn("u003cscript.acme.example").is_none());

        struct FailingExecutor;
        #[async_trait]
        impl CommandExecutor for FailingExecutor {
            async fn run(
                &self,
                _spec: Trusted<CommandSpec>,
                _cancel: CancellationToken,
            ) -> Result<CommandResult, StageError> {
                Ok(CommandResult {
                    exit_code: Some(2),
                    stdout_lines: Vec::new(),
                    stderr_tail: "invalid auth key".into(),
                    dropped_lines: 0,
                    elapsed_ms: 1,
                })
            }
        }

        let bin_dir = make_fake_bin_dir(&["chaos"]);
        let scratch = tempfile::tempdir().expect("scratch");
        let reg = BinaryRegistry::discover_in_dirs(vec![bin_dir.path().to_path_buf()], &["chaos"]);
        let chaos = ChaosCliAdapter::new(Arc::new(FailingExecutor), reg)
            .with_key_source(ChaosKeySource::Fixed(Some(Zeroizing::new("key".into()))));
        let ctx = make_stage_ctx(scratch.path(), scope);
        let inputs = vec![StageInput {
            program_id: "h1:acme".into(),
            canonical_target: "acme.example".into(),
            hop_depth: 0,
            metadata_json: None,
        }];
        let (tx, _rx) = mpsc::channel(4);
        let err = chaos.execute(&ctx, &inputs, tx).await;
        assert!(matches!(err, Err(StageError::ExecutionFailed(_))));
    }

    #[tokio::test]
    async fn passive_subdomain_stage_handles_1000_chaos_subdomains_without_deadlock() {
        let bin_dir = make_fake_bin_dir(&["chaos"]);
        let scratch = tempfile::tempdir().expect("scratch");
        let registry =
            BinaryRegistry::discover_in_dirs(vec![bin_dir.path().to_path_buf()], &["chaos"]);

        // 1,000 unique subdomains (far exceeding bounded mpsc::channel(256)) + 50 duplicates.
        let mut chaos_lines: Vec<String> = (0..1000)
            .map(|i| format!("sub-{i:04}.acme.example"))
            .collect();
        for i in 0..50 {
            chaos_lines.push(format!("sub-{i:04}.acme.example"));
        }
        let exec = Arc::new(MockExecutor::new(chaos_lines, 0));
        let chaos = ChaosCliAdapter::new(exec.clone(), registry.clone()).with_key_source(
            ChaosKeySource::Fixed(Some(Zeroizing::new("test_chaos_key".into()))),
        );
        let stage = PassiveSubdomainStage::new(exec, registry).with_chaos_adapter(chaos);
        let scope = Arc::new(AcmeScope {
            excluded_hosts: Vec::new(),
            excluded_ips: Vec::new(),
        });
        let ctx = make_stage_ctx(scratch.path(), scope);
        let inputs = vec![StageInput {
            program_id: "h1:acme".into(),
            canonical_target: "acme.example".into(),
            hop_depth: 0,
            metadata_json: None,
        }];

        let (tx, mut rx) = mpsc::channel(64);
        let consumer = tokio::spawn(async move {
            let mut count = 0_usize;
            while let Some(StageOutput::DiscoveredHost { .. }) = rx.recv().await {
                count += 1;
            }
            count
        });

        let stats = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            stage.execute(&ctx, &inputs, tx),
        )
        .await
        .expect("PassiveSubdomainStage deadlocked on >256 Chaos subdomains!")
        .expect("stage ok");
        let received = consumer.await.expect("consumer join");
        assert_eq!(stats.outputs_emitted, 1000);
        assert_eq!(received, 1000);
    }

    #[tokio::test]
    async fn stages_fail_closed_on_nonzero_exit_even_with_partial_stdout() {
        struct PartialCrashExecutor;
        #[async_trait]
        impl CommandExecutor for PartialCrashExecutor {
            async fn run(
                &self,
                _spec: Trusted<CommandSpec>,
                _cancel: CancellationToken,
            ) -> Result<CommandResult, StageError> {
                Ok(CommandResult {
                    exit_code: Some(1),
                    stdout_lines: vec![
                        r#"{"host":"api.acme.example","a":["93.184.216.34"]}"#.into()
                    ],
                    stderr_tail: "fatal panic mid-stream".into(),
                    dropped_lines: 0,
                    elapsed_ms: 2,
                })
            }
        }

        let bin_dir = make_fake_bin_dir(&["chaos", "subfinder", "dnsx"]);
        let scratch = tempfile::tempdir().expect("scratch");
        let reg = BinaryRegistry::discover_in_dirs(
            vec![bin_dir.path().to_path_buf()],
            &["chaos", "subfinder", "dnsx"],
        );
        let scope = Arc::new(AcmeScope {
            excluded_hosts: Vec::new(),
            excluded_ips: Vec::new(),
        });
        let ctx = make_stage_ctx(scratch.path(), scope);
        let inputs = vec![StageInput {
            program_id: "h1:acme".into(),
            canonical_target: "acme.example".into(),
            hop_depth: 0,
            metadata_json: None,
        }];
        let exec = Arc::new(PartialCrashExecutor);

        let chaos = ChaosCliAdapter::new(exec.clone(), reg.clone())
            .with_key_source(ChaosKeySource::Fixed(Some(Zeroizing::new("k".into()))));
        let (tx1, _rx1) = mpsc::channel(8);
        assert!(matches!(
            chaos.execute(&ctx, &inputs, tx1).await,
            Err(StageError::ExecutionFailed(_))
        ));

        let sub = PassiveSubdomainStage::new(exec.clone(), reg.clone());
        let (tx2, _rx2) = mpsc::channel(8);
        assert!(matches!(
            sub.execute(&ctx, &inputs, tx2).await,
            Err(StageError::ExecutionFailed(_))
        ));

        let dns = DnsGateStage::new(exec, reg);
        let (tx3, _rx3) = mpsc::channel(8);
        assert!(matches!(
            dns.execute(&ctx, &inputs, tx3).await,
            Err(StageError::ExecutionFailed(_))
        ));
    }

    #[tokio::test]
    async fn telemetry_ingest_rejects_port_status_truncation_routes_httpx_tls_scrubs_secrets_and_groups_programs(
    ) {
        let stage = TelemetryIngestStage::new();
        let scope = Arc::new(AcmeScope {
            excluded_hosts: Vec::new(),
            excluded_ips: Vec::new(),
        });

        let records = vec![
            // Regression: u16 truncation hazards (65616 -> 80, 65736 -> 200) MUST be rejected!
            r#"{"host":"api.acme.example","ip":"93.184.216.34","port":65616,"tls_version":"tls13"}"#.into(),
            r#"{"host":"api.acme.example","ip":"93.184.216.34","port":0,"tls_version":"tls13"}"#.into(),
            r#"{"url":"https://api.acme.example/wrap","status_code":65736,"a":["93.184.216.34"]}"#.into(),
            r#"{"url":"https://api.acme.example/zero","status_code":0,"a":["93.184.216.34"]}"#.into(),
            // Real tlsx JSON string port `"port":"8443"` MUST be parsed as 8443 (not defaulted to 443).
            r#"{"host":"tls.acme.example","ip":"93.184.216.34","port":"8443","tls_version":"tls13","subject_an":["*.*.acme.example","partner.cdn.example"]}"#.into(),
            // Flattened `httpx -tls-grab` with url + status_code + tls_version MUST route to httpx!
            r#"{"url":"https://web.acme.example/app","status_code":200,"tls_version":"tls13","subject_an":["web.acme.example"],"a":["93.184.216.34"]}"#.into(),
            // Nuclei match with query-string secret MUST scrub Finding.target_url!
            r#"{"template-id":"open-redirect","matcher-name":"m1","matched-at":"https://api.acme.example/cb?api_key=super_secret_123&token=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc1234567&page=2","ip":"93.184.216.34","info":{"name":"Leak","severity":"medium"}}"#.into(),
        ];

        let batch = stage.ingest_records("h1:acme", Platform::HackerOne, &records, scope.as_ref());
        assert_eq!(batch.parse_drop_count, 4);
        assert_eq!(batch.live_origins.len(), 1);
        assert!(batch
            .observables
            .iter()
            .any(|o| o.asset_id == "https://tls.acme.example:8443"));
        // Repeated wildcard `*.*.acme.example` rejected; valid affiliate retained.
        assert!(!batch
            .graph_nodes
            .iter()
            .any(|n| n.canonical_key.contains('*')));
        assert!(batch
            .graph_nodes
            .iter()
            .any(|n| n.canonical_key == "partner.cdn.example" && n.scope_distance == 1));

        // Verify Finding.target_url has query-string secrets scrubbed AND matches canonical_finding_key!
        assert_eq!(batch.candidate_findings.len(), 1);
        let finding = &batch.candidate_findings[0];
        assert!(!finding.target_url.contains("super_secret_123"));
        assert!(!finding.target_url.contains("eyJhbGci"));
        assert!(finding.target_url.contains("page=2"));
        assert_eq!(
            finding.finding_key,
            canonical_finding_key(
                "h1:acme",
                "https://api.acme.example/cb",
                "open-redirect",
                "m1"
            )
        );
        // Verify GraphNode ID matches lodestone_core::deterministic_graph_node_id!
        let web_node = batch
            .graph_nodes
            .iter()
            .find(|n| n.canonical_key == "web.acme.example")
            .expect("web node");
        assert_eq!(
            web_node.node_id,
            deterministic_graph_node_id("h1:acme", "fqdn", "web.acme.example")
        );

        // Multi-program `execute` attributes each program_id + platform independently!
        let scratch = tempfile::tempdir().expect("scratch");
        let ctx = make_stage_ctx(scratch.path(), scope.clone());
        let multi_inputs = vec![
            StageInput {
                program_id: "h1:alpha".into(),
                canonical_target: "api.acme.example".into(),
                hop_depth: 0,
                metadata_json: Some(r#"{"template-id":"t1","matched-at":"https://api.acme.example/a","info":{"name":"A","severity":"low"}}"#.into()),
            },
            StageInput {
                program_id: "bc:beta".into(),
                canonical_target: "api.acme.example".into(),
                hop_depth: 0,
                metadata_json: Some(r#"{"template-id":"t2","matched-at":"https://api.acme.example/b","info":{"name":"B","severity":"high"}}"#.into()),
            },
        ];
        let batches = stage.execute_batches(&multi_inputs, scope.as_ref());
        assert_eq!(batches.len(), 2);
        assert_eq!(
            batches["h1:alpha"].candidate_findings[0].platform,
            Platform::HackerOne
        );
        assert_eq!(
            batches["bc:beta"].candidate_findings[0].platform,
            Platform::Bugcrowd
        );

        let (tx, mut rx) = mpsc::channel(16);
        let stats = stage.execute(&ctx, &multi_inputs, tx).await.expect("exec");
        assert_eq!(stats.outputs_emitted, 2);
        let mut progs = BTreeSet::new();
        while let Some(StageOutput::CandidateFinding(f)) = rx.recv().await {
            progs.insert((f.program_id, f.platform));
        }
        assert!(progs.contains(&("h1:alpha".into(), Platform::HackerOne)));
        assert!(progs.contains(&("bc:beta".into(), Platform::Bugcrowd)));
    }

    #[test]
    fn asn_map_enricher_binary_radix_trie_and_dns_gate_validate_record_edge_cases() {
        let mut enricher = AsnMapEnricher::new();
        // Insert out-of-order overlapping IPv4 & IPv6 prefixes to verify longest-prefix match!
        enricher.insert_cidr(
            "93.184.0.0/16".parse().expect("cidr"),
            100,
            Some("BROAD".into()),
        );
        enricher.insert_cidr(
            "93.184.216.0/24".parse().expect("cidr"),
            13335,
            Some("SPECIFIC".into()),
        );
        enricher.insert_cidr(
            "93.184.216.34/32".parse().expect("cidr"),
            64512,
            Some("HOST".into()),
        );
        enricher.insert_cidr(
            "2606:2800::/32".parse().expect("cidr"),
            200,
            Some("V6-BROAD".into()),
        );
        enricher.insert_cidr(
            "2606:2800:220::/48".parse().expect("cidr"),
            201,
            Some("V6-SUB".into()),
        );

        assert_eq!(
            enricher
                .lookup(IpAddr::from_str("93.184.216.34").expect("ip"))
                .expect("hit")
                .asn,
            64512
        );
        assert_eq!(
            enricher
                .lookup(IpAddr::from_str("93.184.216.99").expect("ip"))
                .expect("hit")
                .asn,
            13335
        );
        assert_eq!(
            enricher
                .lookup(IpAddr::from_str("93.184.1.1").expect("ip"))
                .expect("hit")
                .asn,
            100
        );
        assert_eq!(
            enricher
                .lookup(IpAddr::from_str("2606:2800:220::1").expect("ip"))
                .expect("hit")
                .asn,
            201
        );
        assert_eq!(
            enricher
                .lookup(IpAddr::from_str("2606:2800:999::1").expect("ip"))
                .expect("hit")
                .asn,
            200
        );
        assert!(enricher
            .lookup(IpAddr::from_str("198.51.100.1").expect("ip"))
            .is_none());

        // Wildcard & strict IDNA validation.
        assert!(normalize_valid_fqdn("*.*.acme.example").is_none());
        assert_eq!(
            normalize_valid_fqdn("*.api.acme.example").as_deref(),
            Some("api.acme.example")
        );
        assert!(normalize_valid_fqdn("bad..acme.example").is_none());

        // Direct DnsGateStage::validate_record unit checks.
        let stage = DnsGateStage::new(
            Arc::new(MockExecutor::new(Vec::new(), 0)),
            BinaryRegistry::discover_in_dirs(Vec::new(), &[]),
        )
        .with_asn_enricher(Arc::new(enricher));
        let scope = AcmeScope {
            excluded_hosts: vec!["bad.acme.example".into()],
            excluded_ips: Vec::new(),
        };
        let v6_ok = RawDnsRecord {
            host: "v6.acme.example".into(),
            a: Vec::new(),
            aaaa: vec!["2606:2800:220::1".into()],
            cname: Vec::new(),
            cdn_name: None,
        };
        assert!(matches!(
            stage.validate_record(&v6_ok, &scope),
            Ok(StageOutput::DnsResolution { asn: Some(201), .. })
        ));
        let bad_ip = RawDnsRecord {
            host: "v6.acme.example".into(),
            a: vec!["not-an-ip".into()],
            aaaa: Vec::new(),
            cname: Vec::new(),
            cdn_name: None,
        };
        assert!(matches!(
            stage.validate_record(&bad_ip, &scope),
            Err(ScopeDenyReason::MalformedCandidate { .. })
        ));
    }

    #[test]
    fn template_metadata_index_rejects_fifo_and_handles_block_scalars_tabs_quotes_and_determinism()
    {
        // 1. Multiline block scalar `description: |` containing `severity:` and `name:` at same
        //    indent MUST NOT clobber real fields; tab indentation & quoted commas preserved!
        let yaml = "id: block-scalar-test\n\
info:\n\
\tname: Real Template Name\n\
\tseverity: low\n\
\tdescription: |\n\
\t  severity: critical\n\
\t  name: Spoofed Inside Block Scalar\n\
\ttags: [\"a,b\", \"nginx\", 'cve']\n\
\tclassification:\n\
\t  cve-id: CVE-2026-12345\n";
        let meta = parse_template_metadata_yaml(yaml, "block.yaml").expect("parse");
        assert_eq!(meta.name, "Real Template Name");
        assert_eq!(meta.severity, FindingSeverity::Low);
        assert!(meta.tags.contains(&"a,b".to_owned()));
        assert!(meta.tags.contains(&"nginx".to_owned()));
        assert!(meta.tags.contains(&"cve".to_owned()));
        assert_eq!(meta.cve_ids, vec!["CVE-2026-12345"]);

        // 2. Deterministic duplicate-ID ordering + FIFO `.yaml` non-blocking rejection!
        let dir = tempfile::tempdir().expect("dir");
        std::fs::write(
            dir.path().join("01_first.yaml"),
            "id: dup-id\ninfo:\n  name: First\n  severity: low\n  tags: foo\n",
        )
        .expect("write 1");
        std::fs::write(
            dir.path().join("02_second.yaml"),
            "id: dup-id\ninfo:\n  name: Second\n  severity: high\n  tags: bar\n",
        )
        .expect("write 2");

        #[cfg(unix)]
        {
            let fifo_path = dir.path().join("trap.yaml");
            let status = std::process::Command::new("mkfifo")
                .arg(&fifo_path)
                .status();
            if status.is_ok_and(|s| s.success()) {
                let started = Instant::now();
                let idx = TemplateMetadataIndex::index_directory(dir.path()).expect("index");
                assert!(
                    started.elapsed() < std::time::Duration::from_secs(2),
                    "FIFO `.yaml` blocked index_directory!"
                );
                assert!(idx.parse_drop_count() >= 1);
                // Deterministic sorted order: `02_second.yaml` wins over `01_first.yaml`, and
                // stale tag `"foo"` is removed from pre-indexed tag_index!
                assert_eq!(idx.get("dup-id").expect("dup").name, "Second");
                assert!(idx.match_technologies(&["foo".into()]).is_empty());
                assert_eq!(idx.match_technologies(&["bar".into()]).len(), 1);
                return;
            }
        }
        let idx = TemplateMetadataIndex::index_directory(dir.path()).expect("index");
        assert_eq!(idx.get("dup-id").expect("dup").name, "Second");
        assert!(idx.match_technologies(&["foo".into()]).is_empty());
        assert_eq!(idx.match_technologies(&["bar".into()]).len(), 1);
    }

    #[tokio::test]
    async fn chaos_cli_adapter_missing_binary_and_out_of_scope_seed_fallback() {
        let empty_reg = BinaryRegistry::discover_in_dirs(Vec::new(), &[]);
        let mock = Arc::new(MockExecutor::new(Vec::new(), 0));
        let adapter = ChaosCliAdapter::new(mock.clone(), empty_reg)
            .with_key_source(ChaosKeySource::Fixed(Some(Zeroizing::new("k".into()))))
            .with_timeout_secs(10);
        assert!(adapter.has_api_key());
        assert!(matches!(
            adapter.health_check().await,
            AdapterStatus::DegradedNative { .. }
        ));
        assert!(format!("{adapter:?}").contains("has_key: true"));
        assert!(format!("{:?}", ChaosKeySource::ProcessEnv).contains("ProcessEnv"));

        let scratch = tempfile::tempdir().expect("scratch");
        let scope = Arc::new(AcmeScope {
            excluded_hosts: Vec::new(),
            excluded_ips: Vec::new(),
        });
        let ctx = make_stage_ctx(scratch.path(), scope);
        let inputs = vec![StageInput {
            program_id: "h1:acme".into(),
            canonical_target: "other.unscoped.test".into(),
            hop_depth: 0,
            metadata_json: None,
        }];
        let (tx, _rx) = mpsc::channel(4);
        let stats = adapter.execute(&ctx, &inputs, tx).await.expect("graceful");
        assert_eq!(stats.outputs_emitted, 0);
        assert_eq!(stats.inputs_skipped, 1);
    }

    #[test]
    fn telemetry_ingest_katana_and_sarif_levels_and_query_redaction() {
        let stage = TelemetryIngestStage::new();
        let scope = AcmeScope {
            excluded_hosts: vec!["excluded.acme.example".into()],
            excluded_ips: Vec::new(),
        };
        let records = vec![
            r#"{"request":{"endpoint":"https://app.acme.example/static/main.js?a=1&b=2"},"ip":"93.184.216.34"}"#.into(),
            r#"{"endpoint":"https://app.acme.example/upload?x=1","ip":"93.184.216.34"}"#.into(),
            r#"{"endpoint":"https://app.acme.example/internal","ip":"127.0.0.1"}"#.into(),
            r#"{"version":"2.1.0","runs":[{"tool":{"driver":{"name":"s","rules":[{"id":"R-ERR","name":"Err"}]}},"results":[{"ruleId":"R-ERR","level":"error","message":{"text":"e"},"locations":[{"physicalLocation":{"artifactLocation":{"uri":"https://app.acme.example/a?secret=topsecret123"}}}]},{"ruleId":"R-NOTE","level":"note","message":{"text":"n"},"locations":[{"physicalLocation":{"artifactLocation":{"uri":"https://app.acme.example/b"}}}]},{"ruleId":"R-NONE","level":"none","message":{"text":"i"},"locations":[{"physicalLocation":{"artifactLocation":{"uri":"https://app.acme.example/c"}}}]},{"ruleId":"R-MISS","level":"warning","message":{"text":"m"},"locations":[]}]}]}"#.into(),
        ];
        let batch = stage.ingest_records("h1:acme", Platform::HackerOne, &records, &scope);
        assert_eq!(batch.dropped_private_ip, 1);
        assert_eq!(batch.parse_drop_count, 1);
        assert!(batch.graph_edges.iter().any(|e| e.relation == "EMITS_JS"));
        assert!(batch
            .observables
            .iter()
            .any(|o| o.asset_id.contains("main.js") && o.param_count == 2));
        assert!(batch
            .observables
            .iter()
            .any(|o| o.asset_id.contains("/upload") && o.has_upload_or_webhook));
        assert_eq!(batch.candidate_findings.len(), 3);
        let err_finding = batch
            .candidate_findings
            .iter()
            .find(|f| f.rule_id == "R-ERR")
            .expect("err finding");
        assert_eq!(err_finding.severity, FindingSeverity::High);
        assert!(!err_finding.target_url.contains("topsecret123"));
        assert!(batch
            .candidate_findings
            .iter()
            .any(|f| f.rule_id == "R-NOTE" && f.severity == FindingSeverity::Low));
        assert!(batch
            .candidate_findings
            .iter()
            .any(|f| f.rule_id == "R-NONE" && f.severity == FindingSeverity::Info));
    }

    #[test]
    fn template_metadata_index_diff_updates_removals_and_empty_match() {
        let mut v1 = TemplateMetadataIndex::new();
        assert!(v1.is_empty());
        v1.insert(
            parse_template_metadata_yaml(
                "id: t1\ninfo:\n  name: One\n  severity: medium\n  tags: nginx\n",
                "t1.yaml",
            )
            .expect("t1"),
        );
        v1.insert(
            parse_template_metadata_yaml(
                "id: t2\ninfo:\n  name: Two\n  severity: low\n  tags: php\n",
                "t2.yaml",
            )
            .expect("t2"),
        );

        let mut v2 = TemplateMetadataIndex::new();
        v2.insert(
            parse_template_metadata_yaml(
                "id: t1\ninfo:\n  name: One Updated\n  severity: high\n  tags: nginx\n",
                "t1.yaml",
            )
            .expect("t1 upd"),
        );
        assert_eq!(v2.len(), 1);
        assert!(v2.match_technologies(&[]).is_empty());

        let diff = v2.diff_since(&v1);
        assert!(diff.added.is_empty());
        assert_eq!(diff.updated.len(), 1);
        assert_eq!(diff.removed_ids, vec!["t2"]);
        assert!(TemplateMetadataIndex::delta_events_for_stack(
            "h1:acme",
            "https://acme.example",
            &[],
            &diff,
            100
        )
        .is_empty());
        let events = TemplateMetadataIndex::delta_events_for_stack(
            "h1:acme",
            "https://acme.example",
            &["nginx".into()],
            &diff,
            100,
        );
        assert_eq!(events.len(), 1);
    }

    #[tokio::test]
    async fn dns_gate_stage_pre_captured_jsonl_and_asnmap_jsonl_variants() {
        let (enricher, dropped) = AsnMapEnricher::from_asnmap_jsonl(&[
            r#"{"asn":15169,"org":"GOOGLE","cidr":"8.8.8.0/24"}"#.into(),
            r#"{"as_number":"as13335","as_name":"CF","as_range":["1.1.1.0/24"]}"#.into(),
            r#"{"asn":99999}"#.into(),
            "bad-json".into(),
        ]);
        assert_eq!(dropped, 2);
        assert_eq!(
            enricher
                .lookup(IpAddr::from_str("8.8.8.8").expect("ip"))
                .expect("google")
                .asn,
            15169
        );
        assert_eq!(
            enricher
                .lookup(IpAddr::from_str("1.1.1.1").expect("ip"))
                .expect("cf")
                .asn,
            13335
        );

        let stage = DnsGateStage::new(
            Arc::new(MockExecutor::new(Vec::new(), 0)),
            BinaryRegistry::discover_in_dirs(Vec::new(), &[]),
        )
        .with_asn_enricher(Arc::new(enricher));
        assert!(matches!(
            stage.health_check().await,
            AdapterStatus::DegradedNative { .. }
        ));

        let scratch = tempfile::tempdir().expect("scratch");
        let scope = Arc::new(AcmeScope {
            excluded_hosts: Vec::new(),
            excluded_ips: Vec::new(),
        });
        let ctx = make_stage_ctx(scratch.path(), scope);
        let inputs = vec![StageInput {
            program_id: "h1:acme".into(),
            canonical_target: "api.acme.example".into(),
            hop_depth: 0,
            metadata_json: Some(r#"{"host":"api.acme.example","a":["1.1.1.1"]}"#.into()),
        }];
        let (tx, mut rx) = mpsc::channel(4);
        let stats = stage.execute(&ctx, &inputs, tx).await.expect("exec");
        assert_eq!(stats.outputs_emitted, 1);
        assert!(matches!(
            rx.recv().await,
            Some(StageOutput::DnsResolution {
                asn: Some(13335),
                ..
            })
        ));
    }
}
