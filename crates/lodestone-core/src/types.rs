//! Canonical cross-crate DTOs, enums, pod profiles, and async trait contracts shared across
//! all 9 crates of the LODESTONE workspace.

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::path::PathBuf;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::calibration_dto::{
    CalibrationMetrics, ChainFinding, DuplicateRiskScore, OriginBaseline,
};
use crate::error::{AiError, BridgeError, EvidenceError, StageError, StoreError};
use crate::hypothesis::{Hypothesis, OracleProofReceipt, ProbeAction};
use crate::ifc::Trusted;
use crate::net_guard::ScopeEvaluator;

/// Explicit tri-state provenance wrapper for optional intelligence priors (e.g. EPSS, KEV,
/// prior-art overlap, coverage) so missing measurements NEVER silently coerce to `0.0` or `false`
/// (`#400` §4 Rank 5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum TelemetryValue<T> {
    /// Measurement was explicitly observed from `source` at `fetched_at_unix`.
    Present {
        /// Originating corpus, feed, or tool identifier (e.g. `"first_epss_v3"`, `"cisa_kev"`).
        source: String,
        /// UNIX timestamp (seconds) when the measurement was fetched or observed.
        fetched_at_unix: i64,
        /// Observed telemetry value.
        value: T,
    },
    /// Measurement was unavailable, skipped, or omitted for an explicit reason.
    Absent {
        /// Machine- and operator-readable explanation for why this value is absent.
        reason: String,
    },
}

impl<T> TelemetryValue<T> {
    /// Constructs a [`Self::Present`] measurement with provenance.
    #[must_use]
    pub fn present(source: impl Into<String>, fetched_at_unix: i64, value: T) -> Self {
        Self::Present {
            source: source.into(),
            fetched_at_unix,
            value,
        }
    }

    /// Constructs an [`Self::Absent`] measurement with an explicit reason.
    #[must_use]
    pub fn absent(reason: impl Into<String>) -> Self {
        Self::Absent {
            reason: reason.into(),
        }
    }

    /// Returns `Some(&value)` if [`Self::Present`], or `None` if [`Self::Absent`].
    #[must_use]
    pub const fn value(&self) -> Option<&T> {
        match self {
            Self::Present { value, .. } => Some(value),
            Self::Absent { .. } => None,
        }
    }

    /// Consumes `self` and returns `Some(value)` if [`Self::Present`].
    #[must_use]
    pub fn into_value(self) -> Option<T> {
        match self {
            Self::Present { value, .. } => Some(value),
            Self::Absent { .. } => None,
        }
    }

    /// Returns `true` iff this telemetry field is [`Self::Present`].
    #[must_use]
    pub const fn is_present(&self) -> bool {
        matches!(self, Self::Present { .. })
    }

    /// Returns `true` iff this telemetry field is [`Self::Absent`].
    #[must_use]
    pub const fn is_absent(&self) -> bool {
        matches!(self, Self::Absent { .. })
    }

    /// Returns the explicit absence reason when [`Self::Absent`], or `None` when present.
    #[must_use]
    pub fn absent_reason(&self) -> Option<&str> {
        match self {
            Self::Present { .. } => None,
            Self::Absent { reason } => Some(reason.as_str()),
        }
    }

    /// Returns the originating provenance `source` when [`Self::Present`].
    #[must_use]
    pub fn source(&self) -> Option<&str> {
        match self {
            Self::Present { source, .. } => Some(source.as_str()),
            Self::Absent { .. } => None,
        }
    }

    /// Returns the fetch timestamp when [`Self::Present`].
    #[must_use]
    pub const fn fetched_at_unix(&self) -> Option<i64> {
        match self {
            Self::Present {
                fetched_at_unix, ..
            } => Some(*fetched_at_unix),
            Self::Absent { .. } => None,
        }
    }

    /// Maps the inner value of [`Self::Present`] while preserving provenance or absence reason.
    #[must_use]
    pub fn map<U, F>(self, f: F) -> TelemetryValue<U>
    where
        F: FnOnce(T) -> U,
    {
        match self {
            Self::Present {
                source,
                fetched_at_unix,
                value,
            } => TelemetryValue::Present {
                source,
                fetched_at_unix,
                value: f(value),
            },
            Self::Absent { reason } => TelemetryValue::Absent { reason },
        }
    }
}

/// Supported bug bounty & VDP platforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Platform {
    /// HackerOne.
    HackerOne,
    /// Bugcrowd.
    Bugcrowd,
    /// Intigriti.
    Intigriti,
    /// YesWeHack.
    YesWeHack,
    /// Federacy (mapped to a registered `bounty-report-studio` adapter on export).
    Federacy,
    /// Immunefi.
    Immunefi,
    /// HackenProof (mapped to a registered `bounty-report-studio` adapter on export).
    HackenProof,
    /// BugBounty Switzerland (`bugbountych`, observed in live Chaos index).
    BugBountyCh,
    /// Custom or private authorized engagement.
    Custom,
}

impl Platform {
    /// Canonical lowercase slug prefix used in `program_id` (`"{platform}:{slug}"`).
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::HackerOne => "hackerone",
            Self::Bugcrowd => "bugcrowd",
            Self::Intigriti => "intigriti",
            Self::YesWeHack => "yeswehack",
            Self::Federacy => "federacy",
            Self::Immunefi => "immunefi",
            Self::HackenProof => "hackenproof",
            Self::BugBountyCh => "bugbountych",
            Self::Custom => "custom",
        }
    }

    /// Maps this platform onto a guaranteed-registered `bounty-report-studio` adapter ID
    /// (`#14 §4`: avoids non-zero exits for platforms outside the 12 registered adapters).
    #[must_use]
    pub const fn bounty_studio_adapter(self) -> &'static str {
        match self {
            Self::HackerOne => "hackerone",
            Self::Bugcrowd => "bugcrowd",
            Self::Intigriti => "intigriti",
            Self::YesWeHack => "yeswehack",
            Self::Immunefi => "immunefi",
            Self::Federacy | Self::HackenProof | Self::BugBountyCh | Self::Custom => "zdi_ghsa",
        }
    }
}

/// Safe-harbor legal clarity tier (from `disclose.io` / GSSH policy metadata).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SafeHarborTier {
    /// Full Gold Standard Safe Harbor.
    Full,
    /// Partial safe harbor.
    Partial,
    /// Unknown / not yet classified.
    #[default]
    Unknown,
    /// Explicitly no safe harbor.
    None,
}

/// Automated scanning authorization posture extracted from program policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutomationPolicy {
    /// Active non-destructive scanning allowed within program rate limits.
    #[default]
    ActiveAllowed,
    /// Automated scanners prohibited; only passive discovery & offline analysis allowed.
    PassiveOnly,
    /// Strictly manual testing only; autonomous active probes disabled.
    ManualOnly,
}

/// Payout expectations by severity tier in USD (`(min_usd, max_usd)`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PayoutTable {
    /// Low severity `(min, max)` USD range.
    pub low: Option<(u32, u32)>,
    /// Medium severity `(min, max)` USD range.
    pub medium: Option<(u32, u32)>,
    /// High severity `(min, max)` USD range.
    pub high: Option<(u32, u32)>,
    /// Critical severity `(min, max)` USD range.
    pub critical: Option<(u32, u32)>,
}

/// Extracted compliance and rate-limit rules for an authorized program.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramPolicy {
    /// Safe harbor classification.
    pub safe_harbor: SafeHarborTier,
    /// Automated tool allowance.
    pub automation_mode: AutomationPolicy,
    /// Maximum allowed HTTP requests per second (conservative default `5.0`).
    pub max_rps: f64,
    /// Maximum concurrent requests (conservative default `4`).
    pub max_concurrency: u32,
    /// Required custom researcher identification headers (validated CRLF-free).
    pub required_headers: BTreeMap<String, String>,
    /// Explicitly prohibited testing classes (e.g. `"dos"`, `"fuzzing"`, `"bruteforce"`).
    pub prohibited_classes: Vec<String>,
    /// Optional test-account policy note (e.g. `"+wearehackerone.com"`).
    pub test_account_policy: Option<String>,
    /// Source policy URL.
    pub source_policy_url: Option<String>,
    /// Optional platform-reported average time to first program response in hours
    /// (e.g. HackerOne `average_time_to_first_program_response`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub average_time_to_first_response_hours: Option<f64>,
    /// Optional platform-reported average time to bounty awarded in hours
    /// (e.g. HackerOne `average_time_to_bounty_awarded`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub average_time_to_bounty_hours: Option<f64>,
    /// Optional platform-reported response efficiency percentage (`0.0..=100.0`,
    /// e.g. HackerOne `response_efficiency_percentage`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_efficiency_percentage: Option<f64>,
}

impl Default for ProgramPolicy {
    fn default() -> Self {
        Self {
            safe_harbor: SafeHarborTier::Unknown,
            automation_mode: AutomationPolicy::ActiveAllowed,
            max_rps: 5.0,
            max_concurrency: 4,
            required_headers: BTreeMap::new(),
            prohibited_classes: vec![
                "dos".into(),
                "social_engineering".into(),
                "credential_stuffing".into(),
            ],
            test_account_policy: None,
            source_policy_url: None,
            average_time_to_first_response_hours: None,
            average_time_to_bounty_hours: None,
            response_efficiency_percentage: None,
        }
    }
}

/// Canonical normalized asset kind inside a [`ScopeRule`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AssetKind {
    /// Exact apex or concrete FQDN (`example.com`, `api.example.com`).
    ApexDomain {
        /// Lowercase ASCII/punycode domain without trailing dot.
        domain: String,
    },
    /// Leading single-label wildcard domain (`*.example.com`).
    WildcardDomain {
        /// Base domain below the wildcard.
        base_domain: String,
        /// Whether the bare `base_domain` apex is included.
        include_apex: bool,
    },
    /// Scoped HTTP/HTTPS URL prefix with segment-boundary matching.
    UrlPrefix {
        /// Optional pinned scheme (`"http"` or `"https"`).
        scheme: Option<String>,
        /// Canonical host.
        host: String,
        /// Optional non-default port.
        port: Option<u16>,
        /// Normalized path prefix (e.g. `"/api/v2"`).
        path_prefix: String,
    },
    /// Literal public IPv4 or IPv6 address.
    IpAddr {
        /// IP address.
        ip: IpAddr,
    },
    /// Canonical CIDR range (validated via `ipnet::IpNet`).
    Cidr {
        /// Canonical CIDR string (e.g. `"203.0.113.0/24"`).
        network: String,
    },
    /// Autonomous System Number (e.g. `AS13335 -> 13335`).
    Asn {
        /// Numeric ASN.
        asn: u32,
    },
    /// Mobile application package/bundle identifier.
    MobileAppId {
        /// Store identifier (`"android"` or `"ios"`).
        store: String,
        /// Package or bundle ID.
        app_id: String,
    },
    /// Authorized source code repository (`repo:host/org/repo`).
    SourceRepo {
        /// Git forge host (e.g. `"github.com"`).
        host: String,
        /// Organization or user slug.
        org: String,
        /// Repository name.
        repo: String,
    },
    /// Fail-closed catch-all for malformed, PSL-rejected, or non-automatable entries.
    UnsupportedManual {
        /// Raw platform asset type label.
        raw_type: String,
    },
}

/// Canonical include or out-of-scope exclusion rule.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ScopeRule {
    /// Deterministic rule ID (`blake3(kind || canonical || is_exclusion)[..16]`).
    pub rule_id: String,
    /// Original unprocessed scope identifier string.
    pub raw_identifier: String,
    /// Normalized [`AssetKind`].
    pub kind: AssetKind,
    /// Deterministic canonical string representation.
    pub canonical: String,
    /// `true` if this rule is an out-of-scope exclusion (exclusions ALWAYS win).
    pub is_exclusion: bool,
    /// True if findings on this asset qualify for cash bounty.
    pub eligible_for_bounty: bool,
    /// True if submissions are accepted on this asset.
    pub eligible_for_submission: bool,
    /// Optional platform-declared severity ceiling (e.g. `"medium"`).
    pub max_severity: Option<String>,
    /// Optional program instruction text.
    pub instruction: Option<String>,
}

/// Canonical normalized bug bounty program snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramRecord {
    /// Canonical key `"{platform}:{slug}"` (e.g. `"hackerone:acme"`).
    pub program_id: String,
    /// Source platform.
    pub platform: Platform,
    /// Display name.
    pub name: String,
    /// Program directory URL.
    pub url: String,
    /// True if the program is currently open for submissions.
    pub active: bool,
    /// True if the program pays monetary bounties (`false` => VDP).
    pub offers_bounty: bool,
    /// True if platform-managed triage is active.
    pub managed: bool,
    /// Extracted compliance & rate-limit policy.
    pub policy: ProgramPolicy,
    /// Severity payout table.
    pub payout_table: PayoutTable,
    /// Authorized in-scope rules.
    pub includes: Vec<ScopeRule>,
    /// Out-of-scope exclusion rules (always evaluated first).
    pub excludes: Vec<ScopeRule>,
    /// BLAKE3 digest of RFC 8785 JCS sorted rules.
    pub scope_blake3: String,
    /// BLAKE3 digest of RFC 8785 JCS policy.
    pub policy_blake3: String,
    /// UNIX timestamp (seconds) when fetched.
    pub fetched_at_unix: i64,
}

/// Exact live schema of an entry in `https://chaos-data.projectdiscovery.io/index.json` (`#25`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChaosIndexEntry {
    /// Program display name in Chaos index.
    pub name: String,
    /// Program URL used to link to canonical `(platform, slug)`.
    pub program_url: String,
    /// Uppercase `"URL"` key pointing to `https://chaos-data.projectdiscovery.io/<slug>.zip`.
    #[serde(rename = "URL")]
    pub url: String,
    /// Total subdomain count reported by Chaos.
    pub count: u64,
    /// Subdomain delta count reported by Chaos.
    pub change: i64,
    /// True when Chaos flags the program as newly added.
    pub is_new: bool,
    /// Platform slug (`""`, `"hackerone"`, `"bugcrowd"`, `"intigriti"`, `"yeswehack"`, `"hackenproof"`, `"bugbountych"`).
    pub platform: String,
    /// True when monetary bounty is offered.
    pub bounty: bool,
    /// RFC 3339 nanosecond UTC timestamp string.
    pub last_updated: String,
    /// Optional swag flag (absent in most entries; defaults to `false`).
    #[serde(default)]
    pub swag: bool,
}

/// Summary statistics returned by a Chaos public dataset or Boresight-seeded sync pass.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChaosSyncStats {
    /// Total index entries inspected.
    pub index_entries_seen: u64,
    /// Programs skipped via `ETag` / `last_updated` zero-download check.
    pub programs_skipped_unchanged: u64,
    /// Programs whose `.zip` archive was streamed and diffed.
    pub archives_streamed: u64,
    /// Truly new scope-cleared subdomains emitted into Stage 2 Fast-Lane.
    pub new_subdomains_emitted: u64,
    /// Malformed or dirty Chaos lines safely dropped (e.g. `u003e...`).
    pub dirty_lines_dropped: u64,
    /// Lines dropped by `CompiledScopeAst` (out-of-scope or excluded).
    pub out_of_scope_dropped: u64,
    /// Archives rejected by zip-bomb/traversal/URL-pinning guards.
    pub archives_rejected_safety: u64,
}

/// Continuous change event categories driving freshness valuation (`M_delta`) and fast-lane dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeltaEventKind {
    /// New paid/VDP program appeared.
    ProgramLaunched,
    /// New include rule added to program scope.
    ScopeAssetAdded,
    /// Existing include rule removed (triggers immediate `CancelToken` revocation).
    ScopeAssetRemoved,
    /// New out-of-scope exclusion rule added (triggers immediate `CancelToken` revocation).
    ExclusionAdded,
    /// Program upgraded from VDP to paid or raised maximum bounty.
    BountyUpgraded,
    /// Policy changed (`max_rps`, headers, safe harbor, or `automation_mode`).
    PolicyChanged,
    /// Newly resolved subdomain passed Post-DNS IP gate.
    SubdomainNewlyResolved,
    /// Chaos public dataset reported `change > 0` for a tracked program.
    ChaosSubdomainsChanged,
    /// C2SP Static CT log emitted a newly minted certificate matching active scope.
    CertNewlyMinted,
    /// Previously blocked/403 endpoint flipped to 200 or new port opened.
    StatusFlipOrPortOpened,
    /// TLS certificate or HTTP fingerprint changed on a live origin.
    TlsOrHttpFpChanged,
    /// JS bundle hash changed on a live origin.
    JsBundleChanged,
    /// OpenAPI or GraphQL schema changed.
    OpenApiOrGraphQlChanged,
    /// Semantic diff discovered a newly added HTTP/API route.
    NewRouteAdded,
    /// Semantic diff discovered a newly added GraphQL mutation.
    NewGraphQlMutation,
    /// Semantic diff discovered a newly added Next.js Server Action.
    NewNextServerAction,
    /// Binary-search param calibrator or artifact diff discovered a new shadow parameter.
    NewShadowParam,
    /// OpenAPI diff detected a removed or weakened `security` requirement.
    AuthSchemeRemoved,
    /// Exposed `.map` sourcemap detected.
    SourcemapExposed,
    /// Read-only takeover auditor detected a dangling CNAME/NS/cloud-IP record.
    DanglingRecordDetected,
    /// New or updated Nuclei signed template matched an already-fingerprinted stack.
    TemplateDeltaMatched,
}

/// Idempotent cryptographic change event persisted in `delta_events`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaEvent {
    /// Deterministic ID `blake3(program_id || kind || canonical_key || snapshot_hash)`.
    pub event_id: String,
    /// Program identifier.
    pub program_id: String,
    /// Event category.
    pub kind: DeltaEventKind,
    /// Affected asset, route, or rule canonical key.
    pub canonical_key: String,
    /// Optional structured metadata JSON string.
    pub detail_json: String,
    /// UNIX timestamp (seconds) when detected.
    pub detected_at_unix: i64,
}

/// Execution stages of the LODESTONE autonomous ASM & verification DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// S1: Passive subdomain, Chaos, CT, ASN, and historical URL discovery.
    PassiveRecon,
    /// S2: Permutations, DNS resolution (`dnsx`), and mandatory Post-DNS IP/CNAME Gate.
    DnsAndPostGate,
    /// S3: CIDR algebra, CDN/WAF/cloud classification, and non-CDN origin tagging.
    CidrCdnClassify,
    /// S4: Safe unprivileged TCP CONNECT / passive port inventory (`naabu`).
    PortInventory,
    /// S5: HTTP & TLS fingerprinting (`httpx`, `tlsx`) + `OriginBaseline` calibration.
    HttpTlsFingerprint,
    /// S6: Scoped crawl (`katana`), artifact semantic diff, passive excavation, param discovery.
    CrawlAndArtifactDiff,
    /// S7: Signal-driven Nuclei micro-bundle, safe specialists, and multi-role auth diff.
    TargetedDetection,
    /// S8: Deterministic replay/OOB verification, Merkle sealing, ChainGraph, CVD packaging.
    VerificationAndCvd,
}

impl Stage {
    /// Zero-based stage index (`0..8`) for bandit feature one-hot encoding.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::PassiveRecon => 0,
            Self::DnsAndPostGate => 1,
            Self::CidrCdnClassify => 2,
            Self::PortInventory => 3,
            Self::HttpTlsFingerprint => 4,
            Self::CrawlAndArtifactDiff => 5,
            Self::TargetedDetection => 6,
            Self::VerificationAndCvd => 7,
        }
    }

    /// Returns `true` if this stage sends active packets to target infrastructure.
    #[must_use]
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::PassiveRecon | Self::CidrCdnClassify)
    }
}

/// Small-tier rented server / container pod hardware profile (`#8 §4.3`, `#12 §2.6`, `#14 §6`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PodProfile {
    /// 2 vCPU / 2 GB RAM: 1 external proc slot, `GOMEMLIMIT=700MiB`, Tier 0+1 only.
    Small2Gb,
    /// 2–4 vCPU / 4 GB RAM (recommended): 2 proc slots (heavy mutex), `GOMEMLIMIT=1100MiB`, Tier 0+1+2.
    #[default]
    Standard4Gb,
    /// 4 vCPU / 8 GB RAM: 3 proc slots, `GOMEMLIMIT=1800MiB`, Tier 0+1+1.5+2+burst Tier 3.
    Performance8Gb,
}

/// Explicit memory, CPU, SQLite, and concurrency ceilings derived from [`PodProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PodBudget {
    /// Profile identifier.
    pub profile: PodProfile,
    /// Pod RAM ceiling in MiB.
    pub ram_limit_mib: u64,
    /// Maximum Tokio worker threads.
    pub tokio_worker_threads: usize,
    /// Maximum concurrent external subprocess slots.
    pub max_external_procs: usize,
    /// True if heavy stages (`nuclei`, `katana`) must share a mutual-exclusion lock.
    pub serialize_heavy_stages: bool,
    /// `GOMEMLIMIT` injected into Go ProjectDiscovery child processes (MiB).
    pub go_mem_limit_mib: u64,
    /// `GOGC` injected into Go ProjectDiscovery child processes.
    pub go_gc_percent: u32,
    /// Global pod request-per-second cap across all programs.
    pub pod_max_rps: f64,
    /// Per-window AI inference budget (normalized token/compute units).
    pub ai_window_budget: f64,
    /// SQLite per-connection `cache_size` pragma (negative KiB).
    pub sqlite_cache_kib: i64,
    /// SQLite `mmap_size` pragma in bytes (`0` on 2 GB pods).
    pub sqlite_mmap_bytes: i64,
    /// Number of read-only SQLite connections.
    pub sqlite_read_conns: usize,
    /// Maximum tracked assets per program (`5k`/`20k`/`50k` per `#14 §6`).
    pub max_assets_per_program: u64,
    /// Maximum Nuclei templates per micro-bundle (`150`/`400`/`1000`).
    pub max_nuclei_templates_per_batch: usize,
    /// Maximum Chaos compressed `.zip` download size in bytes (`25 MiB` / `50 MiB`).
    pub max_chaos_zip_bytes: u64,
}

impl PodProfile {
    /// Computes the verified pod resource budget for this profile.
    #[must_use]
    pub const fn budget(self) -> PodBudget {
        match self {
            Self::Small2Gb => PodBudget {
                profile: self,
                ram_limit_mib: 2048,
                tokio_worker_threads: 2,
                max_external_procs: 1,
                serialize_heavy_stages: true,
                go_mem_limit_mib: 700,
                go_gc_percent: 50,
                pod_max_rps: 10.0,
                ai_window_budget: 20.0,
                sqlite_cache_kib: -4000,
                sqlite_mmap_bytes: 0,
                sqlite_read_conns: 2,
                max_assets_per_program: 5_000,
                max_nuclei_templates_per_batch: 150,
                max_chaos_zip_bytes: 25 * 1024 * 1024,
            },
            Self::Standard4Gb => PodBudget {
                profile: self,
                ram_limit_mib: 4096,
                tokio_worker_threads: 2,
                max_external_procs: 2,
                serialize_heavy_stages: true,
                go_mem_limit_mib: 1100,
                go_gc_percent: 60,
                pod_max_rps: 25.0,
                ai_window_budget: 100.0,
                sqlite_cache_kib: -8000,
                sqlite_mmap_bytes: 16 * 1024 * 1024,
                sqlite_read_conns: 2,
                max_assets_per_program: 20_000,
                max_nuclei_templates_per_batch: 400,
                max_chaos_zip_bytes: 50 * 1024 * 1024,
            },
            Self::Performance8Gb => PodBudget {
                profile: self,
                ram_limit_mib: 8192,
                tokio_worker_threads: 4,
                max_external_procs: 3,
                serialize_heavy_stages: false,
                go_mem_limit_mib: 1800,
                go_gc_percent: 75,
                pod_max_rps: 50.0,
                ai_window_budget: 300.0,
                sqlite_cache_kib: -8000,
                sqlite_mmap_bytes: 16 * 1024 * 1024,
                sqlite_read_conns: 4,
                max_assets_per_program: 50_000,
                max_nuclei_templates_per_batch: 1000,
                max_chaos_zip_bytes: 50 * 1024 * 1024,
            },
        }
    }
}

/// Program-level quantitative metrics fed into Tier-0 valuation (`#8 §1.1`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProgramMetrics {
    /// Canonical program ID.
    pub program_id: String,
    /// Offers monetary bounty (`false` => VDP).
    pub offers_bounty: bool,
    /// True if private invite-only program.
    pub is_private: bool,
    /// Safe harbor tier.
    pub safe_harbor: SafeHarborTier,
    /// Payout ranges by severity.
    pub payout_table: PayoutTable,
    /// Historical severity counts `[low, med, high, crit]` (from platform or `boresight`).
    pub historical_severity_counts: [u32; 4],
    /// Historical valid resolved report count.
    pub resolved_count: u32,
    /// Historical N/A + informative report count.
    pub na_informative_count: u32,
    /// Estimated active hunters on this program.
    pub active_hunters: u32,
    /// Program age in days.
    pub program_age_days: f64,
    /// Number of in-scope assets in this program.
    pub in_scope_asset_count: u32,
    /// Median first-triage time in hours (`None` => platform median `72.0`).
    pub median_triage_hours: Option<f64>,
    /// Median bounty payout time in hours (`None` => platform median `336.0`).
    pub median_bounty_hours: Option<f64>,
    /// Program maximum allowed RPS.
    pub max_rps: f64,
}

/// Observed attack-surface features for a single asset (`#8 §1.3`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AssetObservables {
    /// Canonical asset identifier (host or URL).
    pub asset_id: String,
    /// Has admin/staging/dev/uat/internal indicators.
    pub is_admin_or_staging: bool,
    /// Has upload/webhook/import/parser endpoints.
    pub has_upload_or_webhook: bool,
    /// Exposes API/GraphQL/OpenAPI/gRPC surface.
    pub has_api_or_graphql: bool,
    /// Direct non-CDN origin IP exposed.
    pub is_non_cdn_origin: bool,
    /// Has auth/SSO/OAuth/SAML/JWT flows.
    pub has_auth_or_sso: bool,
    /// Custom application rather than turnkey SaaS.
    pub is_custom_app: bool,
    /// Unexpanded wildcard seed.
    pub is_unexpanded_wildcard: bool,
    /// Count of discovered URL/JSON parameters.
    pub param_count: u32,
    /// Strict WAF/challenge observed.
    pub has_strict_waf: bool,
    /// Static parked page or turnkey SaaS CMS.
    pub is_static_or_parked: bool,
    /// Observed technology stack labels (lowercased).
    pub technologies: Vec<String>,
    /// Maximum EPSS score across detected tech CVEs (`0.0..=1.0`).
    pub max_tech_epss: f64,
    /// True if any detected tech matches a CISA KEV entry.
    pub has_kev_tech: bool,
    /// EWMA HTTP 429/WAF block rate (`0.0..=1.0`).
    pub ewma_block_rate: f64,
    /// Hours elapsed since last scan of this asset.
    pub hours_since_last_scan: f64,
}

/// Fully explainable Tier-0 valuation breakdown (`$/normalized pod-second`, `#8 §1`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ValuationBreakdown {
    /// Expected severity-weighted payout `B_bar_p` (USD).
    pub expected_payout_usd: f64,
    /// Bounty vs VDP multiplier `M_bounty`.
    pub bounty_multiplier: f64,
    /// Safe harbor multiplier `M_sh`.
    pub safe_harbor_multiplier: f64,
    /// Responsiveness & SLA quality `Q_resp in (0, 1]`.
    pub responsiveness_quality: f64,
    /// Crowding & freshness-adjusted duplicate survival `S_unique in (0, 1]`.
    pub unique_survival: f64,
    /// Combined program-asset value `V_prog(p, a)`.
    pub v_prog: f64,
    /// Sub-additive tanh-capped freshness multiplier `M_delta in [1.0, 7.0]`.
    pub m_delta: f64,
    /// Attack-surface richness multiplier `R_surf in [0.20, 4.95]`.
    pub r_surf: f64,
    /// Tech-stack CVE/EPSS/KEV prior `P_tech in [1.0, 4.0]`.
    pub p_tech: f64,
    /// Normalized pod-second scan cost `C_scan > 0`.
    pub c_scan: f64,
    /// Static prior Expected Net USD per Normalized Pod-Second (`EV_0`).
    pub ev_per_pod_sec: f64,
}

/// Fixed 160-dimensional normalized input state vector for Tier-1 LeJEPA (`#8 §3.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureVector160(pub [f32; 160]);

impl Default for FeatureVector160 {
    fn default() -> Self {
        Self([0.0; 160])
    }
}

/// Fixed 32-dimensional action embedding for Tier-1 LeJEPA predictor / MPC (`#8 §3.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct ActionVector32(pub [f32; 32]);

impl Default for ActionVector32 {
    fn default() -> Self {
        Self([0.0; 32])
    }
}

/// Finding severity tier aligned with OASIS SARIF 2.1.0 & CVSS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindingSeverity {
    /// Informational signal.
    Info,
    /// Low severity.
    Low,
    /// Medium severity.
    Medium,
    /// High severity.
    High,
    /// Critical severity.
    Critical,
}

impl FindingSeverity {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Critical => "critical",
        }
    }
}

/// Lifecycle status of a finding. Note: there is NO `"auto_submitted"` state; every
/// verified finding halts strictly at `PendingHumanReview`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindingStatus {
    /// Unverified raw scanner or specialist hit.
    Candidate,
    /// Verified by deterministic replay/OOB oracle; awaiting disclosure packaging.
    Corroborated,
    /// Blind critic disagreed with investigator evidence; flagged for manual triage.
    DisputedNeedsHumanReview,
    /// Redacted, linted, and Merkle-sealed; halted strictly for human researcher submission.
    PendingHumanReview,
    /// Failed replay or matched negative control.
    TransientOrFalsePositive,
    /// Suppressed as honeypot/storm noise.
    SuppressedNoise,
}

/// Normalized vulnerability finding persisted in SQLite (`UNIQUE(finding_key)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Finding {
    /// Deterministic deduplication key `blake3(program_id || canonical_url_no_query || rule_id || matcher_name)`.
    pub finding_key: String,
    /// Owning program ID.
    pub program_id: String,
    /// Source platform.
    pub platform: Platform,
    /// Canonical affected URL or asset.
    pub target_url: String,
    /// Rule / template / specialist identifier.
    pub rule_id: String,
    /// Specific matcher name (empty if none).
    pub matcher_name: String,
    /// Human-readable title.
    pub title: String,
    /// Severity tier.
    pub severity: FindingSeverity,
    /// Current lifecycle status (halts at [`FindingStatus::PendingHumanReview`]).
    pub status: FindingStatus,
    /// Optional CWE identifier (e.g. `"CWE-639"`).
    pub cwe_id: Option<String>,
    /// Optional CVE identifier (e.g. `"CVE-2025-12345"`).
    pub cve_id: Option<String>,
    /// Optional CVSS vector string (v3.1 or v4.0).
    pub cvss_vector: Option<String>,
    /// Optional numeric CVSS score.
    pub cvss_score: Option<f32>,
    /// Secret-redacted evidence summary.
    pub redacted_evidence: String,
    /// Optional sealed deterministic verification receipt.
    pub oracle_receipt: Option<OracleProofReceipt>,
    /// Optional calibrated duplicate risk assessment.
    pub duplicate_risk: Option<DuplicateRiskScore>,
    /// UNIX timestamp (seconds) first observed.
    pub first_seen_unix: i64,
    /// UNIX timestamp (seconds) last observed.
    pub last_seen_unix: i64,
}

/// Cryptographically sealed evidence bundle (`lodestone.evidence-bundle/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenceBundleV1 {
    /// Schema string (`"lodestone.evidence-bundle/v1"`).
    pub schema: String,
    /// Owning program ID.
    pub program_id: String,
    /// Finding deduplication key.
    pub finding_key: String,
    /// Redacted finding metadata.
    pub finding: Finding,
    /// Canonical redacted artifact items hashed as Merkle leaves.
    pub artifacts: Vec<EvidenceArtifactLeaf>,
    /// RFC 6962 Merkle v2 root (BLAKE3 64-hex).
    pub merkle_root_blake3: String,
    /// RFC 6962 Merkle v2 root (SHA-256 64-hex).
    pub merkle_root_sha256: String,
    /// Optional Ed25519 signature (128-hex) over RFC 8785 JCS sealing payload.
    pub signature_ed25519_hex: Option<String>,
    /// Optional Ed25519 verifying key (64-hex).
    pub signer_pubkey_hex: Option<String>,
    /// UNIX timestamp (seconds) when sealed.
    pub sealed_at_unix: i64,
}

/// Individual redacted artifact leaf bound inside [`EvidenceBundleV1`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceArtifactLeaf {
    /// Logical artifact name (e.g. `"replay_positive_1.txt"`, `"repro_recipe.sh"`).
    pub name: String,
    /// MIME or artifact type label.
    pub media_type: String,
    /// Secret-redacted UTF-8 content.
    pub content: String,
    /// BLAKE3-256 hex digest of `content`.
    pub blake3_hex: String,
    /// SHA-256 hex digest of `content`.
    pub sha256_hex: String,
}

/// Auditable receipt emitted for every Micro-AI routing or escalation decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionReceipt {
    /// Unique decision ID (used for two-speed delayed bandit credit assignment).
    pub decision_id: String,
    /// AI tier that finalized this decision (`0`, `1`, `15` for 1.5, `2`, `3`).
    pub tier_used: u8,
    /// Task label (e.g. `"next_stage"`, `"false_positive_filter"`).
    pub task: String,
    /// Selected closed action or enum label.
    pub selected_label: String,
    /// Calibrated confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Normalized Shannon entropy `H_norm in [0.0, 1.0]`.
    pub entropy_norm: f64,
    /// Elapsed inference latency in microseconds.
    pub latency_us: u64,
    /// UNIX timestamp (seconds).
    pub decided_at_unix: i64,
}

/// Resumable work-unit status inside SQLite `work_units` (`#12 §3.3`, `#14 §6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkUnitStatus {
    /// Ready to be leased by a worker.
    Queued,
    /// Leased with an active expiry deadline.
    Leased,
    /// Actively executing with periodic heartbeat & checkpoint updates.
    Running,
    /// Completed cleanly.
    Completed,
    /// Failed transiently; eligible for retry while `attempt_count < max_attempts`.
    FailedRetryable,
    /// Exhausted `max_attempts = 3`; moved to dead-letter state.
    FailedPermanent,
    /// Paused due to HTTP 429/503/WAF backoff until `resume_at_unix`.
    PausedBackoff,
    /// Cancelled immediately due to scope removal or new exclusion rule.
    CancelledScopeRevoked,
}

/// Resumable persisted unit of ASM/verification work.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkUnit {
    /// Unique work unit ID.
    pub work_id: String,
    /// Owning program ID.
    pub program_id: String,
    /// Canonical asset key.
    pub asset_id: String,
    /// Pipeline stage.
    pub stage: Stage,
    /// Scheduled priority score (`$/pod-second`).
    pub priority_score: f64,
    /// Current state.
    pub status: WorkUnitStatus,
    /// Number of execution attempts so far.
    pub attempt_count: u32,
    /// Hard dead-letter ceiling (default `3`).
    pub max_attempts: u32,
    /// Worker ID currently holding the lease.
    pub leased_by: Option<String>,
    /// Lease expiration UNIX timestamp (seconds).
    pub lease_expires_at: Option<i64>,
    /// Earliest retry/resume UNIX timestamp (seconds).
    pub resume_at_unix: Option<i64>,
    /// Resumable stage checkpoint JSON (e.g., Nuclei `-resume` path or cursor).
    pub checkpoint_json: Option<String>,
    /// Creation timestamp (UNIX seconds).
    pub created_at_unix: i64,
    /// Last update timestamp (UNIX seconds).
    pub updated_at_unix: i64,
}

/// OWASP Amass Open Asset Model (OAM)-aligned entity taxonomy for the attack-surface graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OamEntityKind {
    /// Fully Qualified Domain Name (`"fqdn"`).
    Fqdn,
    /// IPv4 or IPv6 address (`"ip"` / `"ip_address"`).
    IpAddress,
    /// IP network CIDR block (`"netblock"`).
    Netblock,
    /// Autonomous System Number (`"asn"`).
    Asn,
    /// X.509 TLS certificate (`"cert"` / `"tls_certificate"`).
    TlsCertificate,
    /// Network service port (`"port"` / `"service_port"`).
    ServicePort,
    /// HTTP/HTTPS URL endpoint (`"url"` / `"url_endpoint"`).
    UrlEndpoint,
    /// Source code repository (`"repo"` / `"source_repo"`).
    SourceRepo,
    /// Cloud object storage bucket (`"cloud_bucket"`).
    CloudBucket,
    /// Normalized vulnerability finding (`"finding"`).
    Finding,
    /// Static analysis vulnerability sink (`"sast_sink"`).
    SastSink,
    /// EPSS/KEV CVE exploitability prior (`"cve_prior"`).
    CvePrior,
    /// Infrastructure-as-Code node or cloud security control (`"iac_control"` / `"iac_node"`).
    IacControl,
}

impl OamEntityKind {
    /// Canonical storage label used in [`GraphNode::kind`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fqdn => "fqdn",
            Self::IpAddress => "ip",
            Self::Netblock => "netblock",
            Self::Asn => "asn",
            Self::TlsCertificate => "cert",
            Self::ServicePort => "port",
            Self::UrlEndpoint => "url",
            Self::SourceRepo => "repo",
            Self::CloudBucket => "cloud_bucket",
            Self::Finding => "finding",
            Self::SastSink => "sast_sink",
            Self::CvePrior => "cve_prior",
            Self::IacControl => "iac_control",
        }
    }

    /// All 13 canonical OWASP OAM entity kinds in deterministic order.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &[
            Self::Fqdn,
            Self::IpAddress,
            Self::Netblock,
            Self::Asn,
            Self::TlsCertificate,
            Self::ServicePort,
            Self::UrlEndpoint,
            Self::SourceRepo,
            Self::CloudBucket,
            Self::Finding,
            Self::SastSink,
            Self::CvePrior,
            Self::IacControl,
        ]
    }

    /// Parses either LODESTONE's short [`GraphNode::kind`] label or the full OAM entity name.
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fqdn" | "domain" => Some(Self::Fqdn),
            "ip" | "ip_address" | "ipaddress" => Some(Self::IpAddress),
            "netblock" | "cidr" => Some(Self::Netblock),
            "asn" | "autonomous_system" => Some(Self::Asn),
            "cert" | "tls_certificate" | "certificate" => Some(Self::TlsCertificate),
            "port" | "service_port" | "service" => Some(Self::ServicePort),
            "url" | "url_endpoint" | "endpoint" => Some(Self::UrlEndpoint),
            "repo" | "source_repo" | "repository" => Some(Self::SourceRepo),
            "cloud_bucket" | "bucket" => Some(Self::CloudBucket),
            "finding" => Some(Self::Finding),
            "sast_sink" => Some(Self::SastSink),
            "cve_prior" | "cve" => Some(Self::CvePrior),
            "iac_control" | "iac_node" | "iac" => Some(Self::IacControl),
            _ => None,
        }
    }
}

/// OWASP OAM-aligned directed edge relationship taxonomy for the attack-surface graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum OamRelation {
    /// DNS A/AAAA resolution (`Fqdn -> IpAddress`).
    ResolvesTo,
    /// DNS CNAME alias (`Fqdn -> Fqdn`).
    CnameTo,
    /// BGP/ASN announcement (`Netblock|IpAddress -> Asn`).
    AnnouncedBy,
    /// Exposed network service port (`Fqdn|IpAddress -> ServicePort`).
    ExposesService,
    /// Presented TLS certificate (`Fqdn|IpAddress|ServicePort|UrlEndpoint -> TlsCertificate`).
    PresentsCert,
    /// Serves an HTTP/HTTPS endpoint or port (`Fqdn|IpAddress|ServicePort|UrlEndpoint -> UrlEndpoint|ServicePort`).
    Serves,
    /// Emits a frontend JavaScript bundle or linked asset (`UrlEndpoint|Fqdn -> UrlEndpoint|SourceRepo|CloudBucket`).
    EmitsJs,
    /// References a cloud storage bucket (`Fqdn|UrlEndpoint|SourceRepo|Finding -> CloudBucket`).
    ReferencesBucket,
    /// Asset has a corroborated or candidate finding.
    HasFinding,
    /// Finding/sink/prior impacts a host, IP, port, or URL.
    AffectsHost,
    /// Maps an endpoint/finding/sink to a source repository or SAST sink.
    MapsToRepo,
    /// Maps an asset or finding to an IaC resource/control.
    MapsToIac,
    /// Exposes a known CVE/EPSS/KEV prior.
    ExposesCve,
    /// Shares an organizational trust boundary for cross-asset chain reasoning.
    SameOrgBoundary,
}

impl OamRelation {
    /// Canonical uppercase relation label stored in [`GraphEdge::relation`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ResolvesTo => "RESOLVES_TO",
            Self::CnameTo => "CNAME_TO",
            Self::AnnouncedBy => "ANNOUNCED_BY",
            Self::ExposesService => "EXPOSES_SERVICE",
            Self::PresentsCert => "PRESENTS_CERT",
            Self::Serves => "SERVES",
            Self::EmitsJs => "EMITS_JS",
            Self::ReferencesBucket => "REFERENCES_BUCKET",
            Self::HasFinding => "HAS_FINDING",
            Self::AffectsHost => "AFFECTS_HOST",
            Self::MapsToRepo => "MAPS_TO_REPO",
            Self::MapsToIac => "MAPS_TO_IAC",
            Self::ExposesCve => "EXPOSES_CVE",
            Self::SameOrgBoundary => "SAME_ORG_BOUNDARY",
        }
    }

    /// All 14 canonical OWASP OAM edge relations in deterministic order.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &[
            Self::ResolvesTo,
            Self::CnameTo,
            Self::AnnouncedBy,
            Self::ExposesService,
            Self::PresentsCert,
            Self::Serves,
            Self::EmitsJs,
            Self::ReferencesBucket,
            Self::HasFinding,
            Self::AffectsHost,
            Self::MapsToRepo,
            Self::MapsToIac,
            Self::ExposesCve,
            Self::SameOrgBoundary,
        ]
    }

    /// Parses a relation string (case-insensitive) into a typed [`OamRelation`].
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "RESOLVES_TO" => Some(Self::ResolvesTo),
            "CNAME_TO" => Some(Self::CnameTo),
            "ANNOUNCED_BY" => Some(Self::AnnouncedBy),
            "EXPOSES_SERVICE" => Some(Self::ExposesService),
            "PRESENTS_CERT" => Some(Self::PresentsCert),
            "SERVES" => Some(Self::Serves),
            "EMITS_JS" => Some(Self::EmitsJs),
            "REFERENCES_BUCKET" => Some(Self::ReferencesBucket),
            "HAS_FINDING" => Some(Self::HasFinding),
            "AFFECTS_HOST" => Some(Self::AffectsHost),
            "MAPS_TO_REPO" => Some(Self::MapsToRepo),
            "MAPS_TO_IAC" => Some(Self::MapsToIac),
            "EXPOSES_CVE" => Some(Self::ExposesCve),
            "SAME_ORG_BOUNDARY" => Some(Self::SameOrgBoundary),
            _ => None,
        }
    }
}

/// Validates whether a directed edge `(src, rel, dst)` conforms to the OWASP OAM-aligned
/// attack-surface graph schema.
#[must_use]
pub const fn is_valid_oam_relation(
    src: OamEntityKind,
    rel: OamRelation,
    dst: OamEntityKind,
) -> bool {
    use OamEntityKind as E;
    use OamRelation as R;

    match rel {
        R::ResolvesTo => matches!((src, dst), (E::Fqdn, E::IpAddress)),
        R::CnameTo => matches!((src, dst), (E::Fqdn, E::Fqdn)),
        R::AnnouncedBy => matches!((src, dst), (E::Netblock | E::IpAddress, E::Asn)),
        R::ExposesService => matches!((src, dst), (E::Fqdn | E::IpAddress, E::ServicePort)),
        R::PresentsCert => matches!(
            (src, dst),
            (
                E::Fqdn | E::IpAddress | E::ServicePort | E::UrlEndpoint,
                E::TlsCertificate
            )
        ),
        R::Serves => matches!(
            (src, dst),
            (
                E::Fqdn | E::IpAddress | E::ServicePort | E::UrlEndpoint,
                E::UrlEndpoint | E::ServicePort
            )
        ),
        R::EmitsJs => matches!(
            (src, dst),
            (
                E::UrlEndpoint | E::Fqdn,
                E::UrlEndpoint | E::SourceRepo | E::CloudBucket
            )
        ),
        R::ReferencesBucket => matches!(
            (src, dst),
            (
                E::Fqdn | E::UrlEndpoint | E::SourceRepo | E::Finding,
                E::CloudBucket
            )
        ),
        R::HasFinding => matches!(
            (src, dst),
            (
                E::Fqdn
                    | E::IpAddress
                    | E::ServicePort
                    | E::UrlEndpoint
                    | E::SourceRepo
                    | E::CloudBucket
                    | E::IacControl,
                E::Finding
            )
        ),
        R::AffectsHost => matches!(
            (src, dst),
            (
                E::Finding | E::SastSink | E::CvePrior | E::IacControl,
                E::Fqdn | E::IpAddress | E::ServicePort | E::UrlEndpoint
            )
        ),
        R::MapsToRepo => matches!(
            (src, dst),
            (
                E::Fqdn | E::UrlEndpoint | E::Finding | E::SastSink,
                E::SourceRepo | E::SastSink
            )
        ),
        R::MapsToIac => matches!(
            (src, dst),
            (
                E::Fqdn
                    | E::IpAddress
                    | E::ServicePort
                    | E::CloudBucket
                    | E::Finding
                    | E::IacControl,
                E::IacControl
            )
        ),
        R::ExposesCve => matches!(
            (src, dst),
            (
                E::Fqdn
                    | E::IpAddress
                    | E::ServicePort
                    | E::UrlEndpoint
                    | E::SourceRepo
                    | E::Finding,
                E::CvePrior
            )
        ),
        R::SameOrgBoundary => matches!(
            (src, dst),
            (
                E::Fqdn
                    | E::IpAddress
                    | E::Netblock
                    | E::Asn
                    | E::UrlEndpoint
                    | E::SourceRepo
                    | E::CloudBucket
                    | E::IacControl,
                E::Fqdn
                    | E::IpAddress
                    | E::Netblock
                    | E::Asn
                    | E::UrlEndpoint
                    | E::SourceRepo
                    | E::CloudBucket
                    | E::IacControl
            )
        ),
    }
}

/// OAM-Lite attack-surface graph node stored in SQLite (`#21 Inn-9`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphNode {
    /// Deterministic node ID (`blake3(program_id || kind || canonical_key)[..24]`).
    pub node_id: String,
    /// Owning program ID.
    pub program_id: String,
    /// Node kind (`"fqdn"`, `"ip"`, `"netblock"`, `"asn"`, `"port"`, `"url"`, `"cert"`, `"repo"`, `"cloud_bucket"`, `"finding"`, `"sast_sink"`, `"cve_prior"`, `"iac_control"`).
    pub kind: String,
    /// Canonical value.
    pub canonical_key: String,
    /// BBOT-style scope distance (`0` = in-scope active, `1` = passive affiliate/bucket/CNAME, `>=2` pruned).
    pub scope_distance: u8,
    /// Discovery hop depth (`<= 2` enforced per `#14 §6`).
    pub hop_depth: u8,
    /// Arbitrary small JSON metadata.
    pub metadata_json: String,
}

impl GraphNode {
    /// Resolves `self.kind` into a typed OWASP OAM [`OamEntityKind`] when recognized.
    #[must_use]
    pub fn entity_kind(&self) -> Option<OamEntityKind> {
        OamEntityKind::parse_str(&self.kind)
    }
}

/// Directed edge between two [`GraphNode`]s in the OAM-Lite attack-surface graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphEdge {
    /// Source node ID.
    pub src_node_id: String,
    /// Destination node ID.
    pub dst_node_id: String,
    /// Relationship type (`"RESOLVES_TO"`, `"CNAME_TO"`, `"SERVES"`, `"EMITS_JS"`, `"MAPS_TO_REPO"`, `"HAS_FINDING"`, etc.).
    pub relation: String,
    /// Edge traversal weight for bounded Dijkstra chain scoring.
    pub weight_millis: u32,
}

impl GraphEdge {
    /// Resolves `self.relation` into a typed OWASP OAM [`OamRelation`] when recognized.
    #[must_use]
    pub fn oam_relation(&self) -> Option<OamRelation> {
        OamRelation::parse_str(&self.relation)
    }
}

/// Semantic diff summary emitted by the modern web/API artifact differ (`#21 Inn-1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactDiffSummary {
    /// Origin URL.
    pub origin: String,
    /// Artifact class (`"nextjs_manifest"`, `"vite_manifest"`, `"sourcemap"`, `"openapi"`, `"graphql"`).
    pub artifact_kind: String,
    /// Previous JCS BLAKE3 hash (`None` on first sighting).
    pub previous_blake3: Option<String>,
    /// Current JCS BLAKE3 hash.
    pub current_blake3: String,
    /// Newly added routes/operations.
    pub added_routes: Vec<String>,
    /// Newly added parameters.
    pub added_params: Vec<String>,
    /// Routes whose auth/security requirement was removed.
    pub auth_schemes_removed: Vec<String>,
    /// Newly added GraphQL mutations or Next.js server actions.
    pub added_mutations_or_actions: Vec<String>,
}

/// Passive artifact excavated inline from S5/S6 HTTP responses with zero extra requests (`#21 Inn-2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExcavatedArtifact {
    /// Masked high-entropy credential candidate (never stores raw secret!).
    RedactedSecretCandidate {
        /// Rule name (e.g. `"aws_access_key"`, `"stripe_live"`).
        rule_name: String,
        /// Masked preview (`"AKIA...MPLE"`).
        masked_preview: String,
        /// BLAKE3 fingerprint of the matched token for dedup.
        token_blake3: String,
        /// Source URL where found.
        source_url: String,
    },
    /// Cloud storage bucket or object store reference (`scope_distance = 1`).
    CloudStorageRef {
        /// Cloud provider (`"aws_s3"`, `"gcp_gcs"`, `"azure_blob"`, `"cloudflare_r2"`, `"firebase"`).
        provider: String,
        /// Bucket/container host or URL.
        reference: String,
        /// Source URL where found.
        source_url: String,
    },
    /// Affiliate hostname discovered in body/JS/headers.
    AffiliateHost {
        /// Canonical hostname.
        host: String,
        /// Source URL where found.
        source_url: String,
    },
}

/// Read-only dangling DNS / takeover audit result (`#21 Inn-4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TakeoverAuditResult {
    /// Evaluated hostname.
    pub host: String,
    /// Vector (`"dangling_cname"`, `"dangling_ns"`, `"dangling_cloud_ip"`).
    pub vector: String,
    /// Matched provider fingerprint name (e.g. `"github_pages"`, `"aws_s3"`).
    pub provider: String,
    /// Terminal CNAME/NS target.
    pub target_record: String,
    /// True if TXT/CAA ownership verification locks protect this host (suppresses FP).
    pub protected_by_txt_or_caa: bool,
    /// True if differential `Host:` negative-control replay confirmed unclaimed tenant signature.
    pub differential_confirmed: bool,
    /// Explanatory audit note.
    pub note: String,
}

/// Trusted subprocess execution specification (enforces FIDES IFC: args must be constructed
/// from trusted scope/policy inputs).
///
/// Implements a custom redacting [`std::fmt::Debug`] (masking all `env` values as `"[REDACTED]"`)
/// and [`Drop`] zeroization of `env` values so credentials such as `PDCP_API_KEY` or proxy tokens
/// cannot leak into logs or persist in heap memory after drop.
#[derive(Clone)]
pub struct CommandSpec {
    /// Binary path or name.
    pub program: PathBuf,
    /// Explicit argument vector (never invoked via `/bin/sh -c`).
    pub args: Vec<String>,
    /// Explicit child environment variables (e.g. `GOMEMLIMIT`, `GOGC`, `PDCP_API_KEY`).
    pub env: BTreeMap<String, String>,
    /// Hard wall-clock timeout in seconds.
    pub timeout_secs: u64,
    /// Maximum allowed stdout line bytes (default `1 MiB` per `#14 §6`).
    pub max_stdout_line_bytes: usize,
    /// Maximum captured stderr ring bytes (default `64 KiB` per `#12 §2.2`).
    pub max_stderr_bytes: usize,
}

impl std::fmt::Debug for CommandSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        struct RedactedArgs<'a>(&'a [String]);
        impl std::fmt::Debug for RedactedArgs<'_> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                let redactor = crate::redact::SecretRedactor::new();
                let mut list = f.debug_list();
                for arg in self.0 {
                    list.entry(&redactor.scrub_cow(arg));
                }
                list.finish()
            }
        }
        struct RedactedEnv<'a>(&'a BTreeMap<String, String>);
        impl std::fmt::Debug for RedactedEnv<'_> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                let mut m = f.debug_map();
                for key in self.0.keys() {
                    m.entry(key, &"[REDACTED]");
                }
                m.finish()
            }
        }
        f.debug_struct("CommandSpec")
            .field("program", &self.program)
            .field("args", &RedactedArgs(&self.args))
            .field("env", &RedactedEnv(&self.env))
            .field("timeout_secs", &self.timeout_secs)
            .field("max_stdout_line_bytes", &self.max_stdout_line_bytes)
            .field("max_stderr_bytes", &self.max_stderr_bytes)
            .finish()
    }
}

impl Drop for CommandSpec {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        for arg in &mut self.args {
            arg.zeroize();
        }
        for val in self.env.values_mut() {
            val.zeroize();
        }
    }
}

/// Output captured by [`CommandExecutor`] with strict `stdout` / `stderr` separation.
#[derive(Debug, Clone, Default)]
pub struct CommandResult {
    /// Exit code (`None` if killed by signal/timeout).
    pub exit_code: Option<i32>,
    /// Strictly separated stdout lines (bounded by `max_stdout_line_bytes`).
    pub stdout_lines: Vec<String>,
    /// Bounded stderr tail (capped at `64 KiB`, isolating warnings like `nuclei` Go 1.27 stderr).
    pub stderr_tail: String,
    /// Count of oversized or malformed lines dropped safely.
    pub dropped_lines: u64,
    /// Elapsed runtime in milliseconds.
    pub elapsed_ms: u64,
}

/// Health status reported by a stage adapter or sibling ecosystem bridge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum AdapterStatus {
    /// Native external binary and prerequisites are healthy.
    Ready {
        /// Resolved binary path or endpoint.
        location: String,
        /// Detected version string.
        version: Option<String>,
    },
    /// Optional binary absent; running pure-Rust native fallback seamlessly.
    DegradedNative {
        /// Explanation of fallback behavior.
        reason: String,
    },
    /// Unavailable and disabled safely without crashing startup.
    Unavailable {
        /// Diagnostic message.
        reason: String,
    },
}

/// Input item passed into a [`StageAdapter`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageInput {
    /// Owning program ID.
    pub program_id: String,
    /// Canonical target (domain, IP, URL, or repo).
    pub canonical_target: String,
    /// Current discovery hop depth (`<= 2`).
    pub hop_depth: u8,
    /// Optional stage-specific metadata JSON.
    pub metadata_json: Option<String>,
}

/// Streamed item emitted by a [`StageAdapter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "output_kind", rename_all = "snake_case")]
pub enum StageOutput {
    /// Discovered host/subdomain.
    DiscoveredHost {
        /// Canonical FQDN.
        host: String,
        /// Discovery source label.
        source: String,
        /// Hop depth.
        hop_depth: u8,
    },
    /// Resolved DNS record set (must pass Post-DNS IP/CNAME gate).
    DnsResolution {
        /// Canonical FQDN.
        host: String,
        /// Resolved A/AAAA IPs.
        ips: Vec<IpAddr>,
        /// Resolved CNAME chain.
        cnames: Vec<String>,
        /// Optional CDN provider name.
        cdn_name: Option<String>,
        /// Optional ASN number.
        asn: Option<u32>,
    },
    /// Live HTTP/TLS origin observation.
    LiveOrigin {
        /// Canonical URL.
        url: String,
        /// Status code.
        status_code: u16,
        /// Body SHA-256 hex.
        body_sha256: Option<String>,
        /// Detected technologies.
        technologies: Vec<String>,
        /// Optional calibrated soft-404 baseline.
        baseline: Option<OriginBaseline>,
    },
    /// Semantic artifact diff.
    ArtifactDiff(ArtifactDiffSummary),
    /// Passively excavated secret/cloud/affiliate artifact.
    Excavated(ExcavatedArtifact),
    /// Dangling record takeover audit output.
    Takeover(TakeoverAuditResult),
    /// Candidate vulnerability finding (must undergo oracle verification before promotion).
    CandidateFinding(Box<Finding>),
    /// Emitted delta event.
    Delta(DeltaEvent),
}

/// Execution telemetry returned when a [`StageAdapter`] completes a batch.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageStats {
    /// Inputs processed.
    pub inputs_processed: u64,
    /// Outputs emitted.
    pub outputs_emitted: u64,
    /// Inputs skipped by scope/exclusion/watermark gates.
    pub inputs_skipped: u64,
    /// Malformed or oversized lines safely dropped.
    pub parse_drop_count: u64,
    /// Elapsed wall-clock duration in milliseconds.
    pub elapsed_ms: u64,
}

/// Runtime context supplied to [`StageAdapter::execute`].
///
/// Implements a custom redacting [`std::fmt::Debug`] (masking `proxy_url` credentials) and
/// [`Drop`] zeroization of `proxy_url` so authenticated egress-proxy tokens never leak into
/// debug output or linger in heap memory after drop.
pub struct StageContext {
    /// Program policy governing headers, rate limits, and automation allowance.
    pub policy: Trusted<ProgramPolicy>,
    /// Authoritative fail-closed scope evaluator.
    pub scope: std::sync::Arc<dyn ScopeEvaluator>,
    /// Pod resource budget.
    pub pod_budget: PodBudget,
    /// Cooperative cancellation token (triggered immediately on scope removal/exclusion or shutdown).
    pub cancel: CancellationToken,
    /// Optional local in-process HTTP+CONNECT scope proxy URL (`http://lodestone:<tok>@127.0.0.1:<port>`).
    pub proxy_url: Option<String>,
    /// Optional scratch directory (`0700`) for bounded temporary lists.
    pub scratch_dir: PathBuf,
}

impl std::fmt::Debug for StageContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StageContext")
            .field("policy", &self.policy)
            .field("pod_budget", &self.pod_budget)
            .field("cancelled", &self.cancel.is_cancelled())
            .field("proxy_url", &self.proxy_url.as_ref().map(|_| "[REDACTED]"))
            .field("scratch_dir", &self.scratch_dir)
            .finish()
    }
}

impl Drop for StageContext {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        if let Some(ref mut url) = self.proxy_url {
            url.zeroize();
        }
    }
}

/// Mockable isolated subprocess execution trait (`lodestone-runner`).
#[async_trait]
pub trait CommandExecutor: Send + Sync {
    /// Executes a trusted [`CommandSpec`] with strict `stdout`/`stderr` isolation, bounded line
    /// reads, `kill_on_drop`, and cooperative [`CancellationToken`] handling.
    async fn run(
        &self,
        spec: Trusted<CommandSpec>,
        cancel: CancellationToken,
    ) -> Result<CommandResult, StageError>;
}

/// Pluggable ASM pipeline stage adapter (`lodestone-runner`).
#[async_trait]
pub trait StageAdapter: Send + Sync {
    /// Stable stage adapter identifier (e.g. `"subfinder"`, `"dnsx"`, `"httpx"`, `"nuclei"`).
    fn id(&self) -> &'static str;

    /// Pipeline stage served by this adapter.
    fn stage(&self) -> Stage;

    /// External binary name if this adapter wraps an external CLI tool.
    fn binary_name(&self) -> Option<&'static str>;

    /// Non-destructive health/availability check for `lodestone doctor`.
    async fn health_check(&self) -> AdapterStatus;

    /// Executes the stage over scope-validated `inputs`, streaming results into `tx`.
    async fn execute(
        &self,
        ctx: &StageContext,
        inputs: &[StageInput],
        tx: mpsc::Sender<StageOutput>,
    ) -> Result<StageStats, StageError>;
}

/// Core persistence contract implemented by `lodestone-store`'s sync-thread SQLite WAL actor.
#[async_trait]
pub trait StateStore: Send + Sync {
    /// Atomically swaps a program snapshot and records its diff events (`BEGIN IMMEDIATE`).
    async fn upsert_program_snapshot(
        &self,
        program: ProgramRecord,
        deltas: Vec<DeltaEvent>,
    ) -> Result<(), StoreError>;

    /// Fetches a program record by ID.
    async fn get_program(&self, program_id: &str) -> Result<Option<ProgramRecord>, StoreError>;

    /// Lists all active program records.
    async fn list_programs(&self) -> Result<Vec<ProgramRecord>, StoreError>;

    /// Leases the highest-priority ready [`WorkUnit`] atomically (`BEGIN IMMEDIATE`).
    async fn lease_next_work_unit(
        &self,
        worker_id: &str,
        lease_ttl_secs: i64,
    ) -> Result<Option<WorkUnit>, StoreError>;

    /// Renews an active lease heartbeat (`BEGIN IMMEDIATE`).
    async fn renew_work_lease(
        &self,
        work_id: &str,
        worker_id: &str,
        lease_ttl_secs: i64,
        checkpoint_json: Option<String>,
    ) -> Result<(), StoreError>;

    /// Completes or transitions a [`WorkUnit`] (`BEGIN IMMEDIATE`).
    async fn finish_work_unit(
        &self,
        work_id: &str,
        status: WorkUnitStatus,
        resume_at_unix: Option<i64>,
        checkpoint_json: Option<String>,
    ) -> Result<(), StoreError>;

    /// Immediately cancels all queued/leased/running work units for a program/asset on scope revocation.
    async fn cancel_scope_work(
        &self,
        program_id: &str,
        canonical_key: Option<&str>,
    ) -> Result<u64, StoreError>;

    /// Inserts or deduplicates a finding atomically (`UNIQUE(finding_key)`), returning `true` if newly inserted.
    async fn insert_finding_dedupe(&self, finding: Finding) -> Result<bool, StoreError>;

    /// Persists a hypothesis state transition (`BEGIN IMMEDIATE`).
    async fn upsert_hypothesis(&self, hypothesis: Hypothesis) -> Result<(), StoreError>;
}

/// Tier-0 quantitative valuation scorer trait (`lodestone-valuation`).
pub trait ValuationScorer: Send + Sync {
    /// Scores a `(program, asset, deltas, stage)` candidate in Expected Net USD per Pod-Second.
    fn score(
        &self,
        program: &ProgramMetrics,
        asset: &AssetObservables,
        deltas: &[DeltaEvent],
        stage: Stage,
        now_unix: i64,
    ) -> ValuationBreakdown;
}

/// Tiered Micro-AI decision router trait (`lodestone-ai`).
#[async_trait]
pub trait DecisionRouter: Send + Sync {
    /// Ranks closed scope-cleared candidate [`ProbeAction`]s using Tier 0 -> Tier 1 LeJEPA/MPC -> optional Tier 2.
    async fn select_next_probe(
        &self,
        state: &FeatureVector160,
        candidates: &[ProbeAction],
        ev_percentile: f64,
    ) -> Result<(ProbeAction, DecisionReceipt), AiError>;

    /// Returns the live [`CalibrationMetrics`] scorecard.
    fn scorecard(&self) -> CalibrationMetrics;
}

/// Deterministic verification oracle trait (`lodestone-evidence`).
#[async_trait]
pub trait FindingOracle: Send + Sync {
    /// Verifies a candidate finding through positive + negative-control replay or OOB correlation
    /// and mints a sealed [`OracleProofReceipt`] only on deterministic confirmation.
    async fn verify_candidate(
        &self,
        finding: &Finding,
        scope: std::sync::Arc<dyn ScopeEvaluator>,
    ) -> Result<OracleProofReceipt, EvidenceError>;
}

/// Feature-detected sibling security suite bridge contract (`lodestone-bridges`).
#[async_trait]
pub trait EcosystemBridge: Send + Sync {
    /// Sibling tool identifier (e.g. `"caplock"`, `"boresight"`, `"asmie"`, `"bounty-report-studio"`).
    fn tool_id(&self) -> &'static str;

    /// Non-destructive availability and version check for `lodestone doctor`.
    async fn doctor(&self) -> AdapterStatus;

    /// Optional JSON health metadata payload for dashboard inspection.
    async fn metadata_json(&self) -> Result<serde_json::Value, BridgeError> {
        Ok(serde_json::json!({ "tool": self.tool_id() }))
    }
}

/// Summary status across all discovered sibling bridges and synthesized chains.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BridgeInventoryReport {
    /// Per-tool health status keyed by `tool_id`.
    pub tools: BTreeMap<String, AdapterStatus>,
    /// Optional synthesized cross-layer chains.
    pub chains: Vec<ChainFinding>,
}

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr};

    use super::*;

    #[test]
    fn all_nine_platforms_slugs_adapters_and_serde() {
        let all = [
            (Platform::HackerOne, "hackerone", "hackerone"),
            (Platform::Bugcrowd, "bugcrowd", "bugcrowd"),
            (Platform::Intigriti, "intigriti", "intigriti"),
            (Platform::YesWeHack, "yeswehack", "yeswehack"),
            (Platform::Federacy, "federacy", "zdi_ghsa"),
            (Platform::Immunefi, "immunefi", "immunefi"),
            (Platform::HackenProof, "hackenproof", "zdi_ghsa"),
            (Platform::BugBountyCh, "bugbountych", "zdi_ghsa"),
            (Platform::Custom, "custom", "zdi_ghsa"),
        ];
        assert_eq!(all.len(), 9);
        for (p, slug, adapter) in all {
            assert_eq!(p.slug(), slug);
            assert_eq!(p.bounty_studio_adapter(), adapter);
            let encoded = serde_json::to_string(&p).expect("serialize platform");
            let decoded: Platform = serde_json::from_str(&encoded).expect("deserialize platform");
            assert_eq!(decoded, p);
        }
    }

    #[test]
    fn all_twenty_one_delta_event_kinds_roundtrip() {
        let kinds = [
            DeltaEventKind::ProgramLaunched,
            DeltaEventKind::ScopeAssetAdded,
            DeltaEventKind::ScopeAssetRemoved,
            DeltaEventKind::ExclusionAdded,
            DeltaEventKind::BountyUpgraded,
            DeltaEventKind::PolicyChanged,
            DeltaEventKind::SubdomainNewlyResolved,
            DeltaEventKind::ChaosSubdomainsChanged,
            DeltaEventKind::CertNewlyMinted,
            DeltaEventKind::StatusFlipOrPortOpened,
            DeltaEventKind::TlsOrHttpFpChanged,
            DeltaEventKind::JsBundleChanged,
            DeltaEventKind::OpenApiOrGraphQlChanged,
            DeltaEventKind::NewRouteAdded,
            DeltaEventKind::NewGraphQlMutation,
            DeltaEventKind::NewNextServerAction,
            DeltaEventKind::NewShadowParam,
            DeltaEventKind::AuthSchemeRemoved,
            DeltaEventKind::SourcemapExposed,
            DeltaEventKind::DanglingRecordDetected,
            DeltaEventKind::TemplateDeltaMatched,
        ];
        assert_eq!(kinds.len(), 21);
        let mut seen = std::collections::BTreeSet::new();
        for k in kinds {
            let s = serde_json::to_string(&k).expect("ser");
            assert!(seen.insert(s.clone()), "duplicate serde name {s}");
            let back: DeltaEventKind = serde_json::from_str(&s).expect("de");
            assert_eq!(back, k);
        }
    }

    #[test]
    fn all_six_finding_statuses_and_zero_auto_submission_guarantee() {
        let statuses = [
            FindingStatus::Candidate,
            FindingStatus::Corroborated,
            FindingStatus::DisputedNeedsHumanReview,
            FindingStatus::PendingHumanReview,
            FindingStatus::TransientOrFalsePositive,
            FindingStatus::SuppressedNoise,
        ];
        assert_eq!(statuses.len(), 6);
        for st in statuses {
            let s = serde_json::to_string(&st).expect("ser");
            let back: FindingStatus = serde_json::from_str(&s).expect("de");
            assert_eq!(back, st);
        }
        // Explicitly verify no auto_submitted status can ever deserialize.
        assert!(serde_json::from_str::<FindingStatus>("\"auto_submitted\"").is_err());
        assert!(serde_json::from_str::<FindingStatus>("\"submitted\"").is_err());
    }

    #[test]
    fn finding_severity_ordering_and_labels() {
        let severities = [
            (FindingSeverity::Info, "info"),
            (FindingSeverity::Low, "low"),
            (FindingSeverity::Medium, "medium"),
            (FindingSeverity::High, "high"),
            (FindingSeverity::Critical, "critical"),
        ];
        for (idx, (sev, label)) in severities.iter().enumerate() {
            assert_eq!(sev.as_str(), *label);
            if idx > 0 {
                assert!(severities[idx - 1].0 < *sev);
            }
        }
    }

    #[test]
    fn all_three_pod_profile_budgets_and_resource_ceilings() {
        let b2 = PodProfile::Small2Gb.budget();
        let b4 = PodProfile::Standard4Gb.budget();
        let b8 = PodProfile::Performance8Gb.budget();

        assert_eq!(PodProfile::default(), PodProfile::Standard4Gb);
        assert_eq!(b2.ram_limit_mib, 2048);
        assert_eq!(b4.ram_limit_mib, 4096);
        assert_eq!(b8.ram_limit_mib, 8192);

        // 2 GB pod disables SQLite mmap and restricts Go heap & external procs.
        assert_eq!(b2.sqlite_mmap_bytes, 0);
        assert_eq!(b2.max_external_procs, 1);
        assert!(b2.serialize_heavy_stages);
        assert!(b4.serialize_heavy_stages);
        assert!(!b8.serialize_heavy_stages);

        // Strict monotonic scaling across tiers and Go heap < pod RAM.
        for b in [b2, b4, b8] {
            assert!(b.go_mem_limit_mib < b.ram_limit_mib);
            assert!(b.sqlite_cache_kib < 0);
            assert!(b.pod_max_rps > 0.0);
        }
        assert!(b2.max_assets_per_program < b4.max_assets_per_program);
        assert!(b4.max_assets_per_program < b8.max_assets_per_program);
        assert!(b2.max_nuclei_templates_per_batch < b4.max_nuclei_templates_per_batch);
        assert!(b4.max_nuclei_templates_per_batch < b8.max_nuclei_templates_per_batch);
    }

    #[test]
    fn all_eight_stages_indices_and_active_classification() {
        let stages = [
            (Stage::PassiveRecon, 0, false),
            (Stage::DnsAndPostGate, 1, true),
            (Stage::CidrCdnClassify, 2, false),
            (Stage::PortInventory, 3, true),
            (Stage::HttpTlsFingerprint, 4, true),
            (Stage::CrawlAndArtifactDiff, 5, true),
            (Stage::TargetedDetection, 6, true),
            (Stage::VerificationAndCvd, 7, true),
        ];
        assert_eq!(stages.len(), 8);
        for (stage, expected_idx, expected_active) in stages {
            assert_eq!(stage.index(), expected_idx);
            assert_eq!(stage.is_active(), expected_active);
            let s = serde_json::to_string(&stage).expect("ser");
            let back: Stage = serde_json::from_str(&s).expect("de");
            assert_eq!(back, stage);
        }
    }

    #[test]
    fn all_nine_asset_kinds_serde_roundtrip() {
        let assets = [
            AssetKind::ApexDomain {
                domain: "example.com".into(),
            },
            AssetKind::WildcardDomain {
                base_domain: "example.com".into(),
                include_apex: true,
            },
            AssetKind::UrlPrefix {
                scheme: Some("https".into()),
                host: "api.example.com".into(),
                port: Some(8443),
                path_prefix: "/v2".into(),
            },
            AssetKind::IpAddr {
                ip: IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
            },
            AssetKind::Cidr {
                network: "203.0.113.0/24".into(),
            },
            AssetKind::Asn { asn: 13335 },
            AssetKind::MobileAppId {
                store: "ios".into(),
                app_id: "com.example.app".into(),
            },
            AssetKind::SourceRepo {
                host: "github.com".into(),
                org: "acme".into(),
                repo: "api".into(),
            },
            AssetKind::UnsupportedManual {
                raw_type: "hardware".into(),
            },
        ];
        assert_eq!(assets.len(), 9);
        for a in assets {
            let s = serde_json::to_string(&a).expect("ser");
            let back: AssetKind = serde_json::from_str(&s).expect("de");
            assert_eq!(back, a);
        }
    }

    #[test]
    fn owasp_oam_taxonomy_parsing_and_relation_matrix() {
        assert_eq!(OamEntityKind::all().len(), 13);
        for &kind in OamEntityKind::all() {
            assert_eq!(OamEntityKind::parse_str(kind.as_str()), Some(kind));
            let s = serde_json::to_string(&kind).expect("ser");
            let back: OamEntityKind = serde_json::from_str(&s).expect("de");
            assert_eq!(back, kind);
        }
        // Check legacy & full OAM aliases.
        assert_eq!(
            OamEntityKind::parse_str("iac_node"),
            Some(OamEntityKind::IacControl)
        );
        assert_eq!(
            OamEntityKind::parse_str("ip_address"),
            Some(OamEntityKind::IpAddress)
        );
        assert_eq!(
            OamEntityKind::parse_str("tls_certificate"),
            Some(OamEntityKind::TlsCertificate)
        );
        assert_eq!(OamEntityKind::parse_str("unknown_thing"), None);

        assert_eq!(OamRelation::all().len(), 14);
        for &rel in OamRelation::all() {
            assert_eq!(OamRelation::parse_str(rel.as_str()), Some(rel));
            let s = serde_json::to_string(&rel).expect("ser");
            let back: OamRelation = serde_json::from_str(&s).expect("de");
            assert_eq!(back, rel);
        }

        // Valid OAM edges.
        assert!(is_valid_oam_relation(
            OamEntityKind::Fqdn,
            OamRelation::ResolvesTo,
            OamEntityKind::IpAddress
        ));
        assert!(is_valid_oam_relation(
            OamEntityKind::Fqdn,
            OamRelation::CnameTo,
            OamEntityKind::Fqdn
        ));
        assert!(is_valid_oam_relation(
            OamEntityKind::Netblock,
            OamRelation::AnnouncedBy,
            OamEntityKind::Asn
        ));
        assert!(is_valid_oam_relation(
            OamEntityKind::IpAddress,
            OamRelation::ExposesService,
            OamEntityKind::ServicePort
        ));
        assert!(is_valid_oam_relation(
            OamEntityKind::UrlEndpoint,
            OamRelation::HasFinding,
            OamEntityKind::Finding
        ));
        assert!(is_valid_oam_relation(
            OamEntityKind::ServicePort,
            OamRelation::ExposesCve,
            OamEntityKind::CvePrior
        ));

        // Invalid OAM edges fail closed.
        assert!(!is_valid_oam_relation(
            OamEntityKind::IpAddress,
            OamRelation::ResolvesTo,
            OamEntityKind::Fqdn
        ));
        assert!(!is_valid_oam_relation(
            OamEntityKind::Finding,
            OamRelation::CnameTo,
            OamEntityKind::CloudBucket
        ));
        assert!(!is_valid_oam_relation(
            OamEntityKind::Asn,
            OamRelation::AnnouncedBy,
            OamEntityKind::Netblock
        ));
        assert!(!is_valid_oam_relation(
            OamEntityKind::CvePrior,
            OamRelation::HasFinding,
            OamEntityKind::Fqdn
        ));

        // GraphNode & GraphEdge helper methods work seamlessly with stored strings.
        let node = GraphNode {
            node_id: "0123456789abcdef01234567".into(),
            program_id: "hackerone:acme".into(),
            kind: "fqdn".into(),
            canonical_key: "api.acme.example".into(),
            scope_distance: 0,
            hop_depth: 1,
            metadata_json: "{}".into(),
        };
        assert_eq!(node.entity_kind(), Some(OamEntityKind::Fqdn));

        let edge = GraphEdge {
            src_node_id: "a".into(),
            dst_node_id: "b".into(),
            relation: "RESOLVES_TO".into(),
            weight_millis: 100,
        };
        assert_eq!(edge.oam_relation(), Some(OamRelation::ResolvesTo));
    }

    #[test]
    fn program_policy_defaults_and_work_unit_statuses() {
        let pol = ProgramPolicy::default();
        assert_eq!(pol.safe_harbor, SafeHarborTier::Unknown);
        assert_eq!(pol.automation_mode, AutomationPolicy::ActiveAllowed);
        assert!(pol.max_rps > 0.0 && pol.max_rps <= 5.0);
        assert!(pol.prohibited_classes.iter().any(|c| c == "dos"));

        let statuses = [
            WorkUnitStatus::Queued,
            WorkUnitStatus::Leased,
            WorkUnitStatus::Running,
            WorkUnitStatus::Completed,
            WorkUnitStatus::FailedRetryable,
            WorkUnitStatus::FailedPermanent,
            WorkUnitStatus::PausedBackoff,
            WorkUnitStatus::CancelledScopeRevoked,
        ];
        assert_eq!(statuses.len(), 8);
        for st in statuses {
            let s = serde_json::to_string(&st).expect("ser");
            let back: WorkUnitStatus = serde_json::from_str(&s).expect("de");
            assert_eq!(back, st);
        }
    }

    #[test]
    fn command_spec_and_stage_context_debug_redact_secrets_and_drop_zeroizes_safely() {
        use crate::error::ScopeDenyReason;
        use crate::net_guard::{ScopeAction, ScopeCandidate, ScopeDecision};

        let mut env = BTreeMap::new();
        let synthetic_key = ["pdcp", "live", "secret", "99887766"].join("_");
        let proxy_tok = ["proxy", "256bit", "tok", "deadbeef99"].join("_");
        let proxy_arg = format!("http://lodestone:{proxy_tok}@127.0.0.1:45555/");
        let hdr_arg = format!(
            "Authorization: Bearer {}",
            ["tok", "argv", "secret99"].join("_")
        );
        env.insert("PDCP_API_KEY".to_owned(), synthetic_key.clone());
        env.insert("GOMEMLIMIT".to_owned(), "256MiB".to_owned());
        let spec = CommandSpec {
            program: PathBuf::from("httpx"),
            args: vec![
                "-silent".into(),
                "-proxy".into(),
                proxy_arg.clone(),
                "-H".into(),
                hdr_arg,
            ],
            env,
            timeout_secs: 60,
            max_stdout_line_bytes: 1024 * 1024,
            max_stderr_bytes: 64 * 1024,
        };
        let dbg = format!("{spec:?}");
        assert!(dbg.contains("PDCP_API_KEY"));
        assert!(dbg.contains("[REDACTED]"));
        assert!(dbg.contains("[REDACTED_CREDS]"));
        assert!(!dbg.contains(&synthetic_key));
        assert!(!dbg.contains(&proxy_tok));
        assert!(!dbg.contains("secret99"));
        assert!(!dbg.contains("256MiB"));
        drop(spec);

        struct DummyScope;
        impl ScopeEvaluator for DummyScope {
            fn evaluate(&self, _: &ScopeCandidate, _: ScopeAction) -> ScopeDecision {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                }
            }
            fn evaluate_ip(&self, _: IpAddr, _: ScopeAction) -> ScopeDecision {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                }
            }
            fn evaluate_cname_chain(&self, _: &[String], _: ScopeAction) -> ScopeDecision {
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::NotInScope,
                }
            }
        }
        let ctx = StageContext {
            policy: Trusted::new(ProgramPolicy::default()),
            scope: std::sync::Arc::new(DummyScope),
            pod_budget: PodProfile::Small2Gb.budget(),
            cancel: CancellationToken::new(),
            proxy_url: Some(proxy_arg),
            scratch_dir: PathBuf::from("/tmp/scratch"),
        };
        let ctx_dbg = format!("{ctx:?}");
        assert!(ctx_dbg.contains("StageContext"));
        assert!(ctx_dbg.contains("[REDACTED]"));
        assert!(!ctx_dbg.contains(&proxy_tok));
        drop(ctx);
    }

    #[test]
    fn telemetry_value_tri_state_preserves_provenance_and_never_coerces_absent() {
        let epss: TelemetryValue<f64> =
            TelemetryValue::present("first_epss_v3", 1_767_000_000, 0.87);
        assert!(epss.is_present());
        assert!(!epss.is_absent());
        assert_eq!(epss.value(), Some(&0.87));
        assert_eq!(epss.source(), Some("first_epss_v3"));
        assert_eq!(epss.fetched_at_unix(), Some(1_767_000_000));
        assert_eq!(epss.absent_reason(), None);

        let present_json = serde_json::to_string(&epss).expect("ser present");
        assert!(present_json.contains(r#""state":"present""#));
        assert!(present_json.contains(r#""source":"first_epss_v3""#));
        let rt_present: TelemetryValue<f64> =
            serde_json::from_str(&present_json).expect("deser present");
        assert_eq!(rt_present, epss);

        let mapped = epss.map(|v| (v * 100.0).round() as u32);
        assert_eq!(mapped.into_value(), Some(87));

        let missing_kev: TelemetryValue<bool> = TelemetryValue::absent("offline_no_kev_feed");
        assert!(!missing_kev.is_present());
        assert!(missing_kev.is_absent());
        assert_eq!(missing_kev.value(), None);
        assert_eq!(missing_kev.source(), None);
        assert_eq!(missing_kev.fetched_at_unix(), None);
        assert_eq!(missing_kev.absent_reason(), Some("offline_no_kev_feed"));

        let absent_json = serde_json::to_string(&missing_kev).expect("ser absent");
        assert_eq!(
            absent_json,
            r#"{"state":"absent","reason":"offline_no_kev_feed"}"#
        );
        let rt_absent: TelemetryValue<bool> =
            serde_json::from_str(&absent_json).expect("deser absent");
        assert_eq!(rt_absent, missing_kev);
        assert_eq!(
            missing_kev.map(|b| !b).absent_reason(),
            Some("offline_no_kev_feed")
        );
    }
}
