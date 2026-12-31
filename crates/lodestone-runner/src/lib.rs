//! `lodestone-runner` — Scope-Enforcing Egress Compliance Proxy, Isolated Subprocess
//! Supervisor, Active & Passive ProjectDiscovery Pipeline Stages, and Offline Security
//! Analyzers.
//!
//! Modules:
//! - [`proxy`]: Pure-safe-Rust in-process RFC 9110 HTTP + `CONNECT` scope-enforcing egress
//!   compliance proxy (`127.0.0.1:0`, constant-time `Proxy-Authorization` verification +
//!   unconditional upstream stripping/redaction, single-lookup DNS + 100%-RRset SSRF
//!   prevention, GCRA rate limiting, and pinned `SocketAddr` dialing).
//! - [`gcra`]: Dual-level Generic Cell Rate Algorithm (GCRA) fractional-RPS limiter
//!   (program + host + pod) and respectful adaptive `Retry-After` / `429` / `503` EWMA
//!   backoff controller.
//! - [`subprocess`]: [`BinaryRegistry`] and [`TokioCommandExecutor`] (`kill_on_drop`,
//!   `GOMEMLIMIT`/`GOGC`, strict `stdout`/`stderr` isolation, and bounded
//!   [`read_line_capped`] `MAX_JSONL_LINE_BYTES = 1 MiB`).
//! - [`stages`]: Passive & active authorized ProjectDiscovery pipeline stages
//!   ([`PassiveSubdomainStage`], [`ChaosCliAdapter`], [`DnsGateStage`], [`HttpProbeStage`],
//!   [`WebCrawlStage`], [`PortDiscoveryStage`], [`ActiveTemplateScanStage`],
//!   [`TelemetryIngestStage`], and zero-`serde_yaml` [`TemplateMetadataIndex`]).
//! - [`static_ct`]: Passive C2SP Static CT (`Sunlight`) gzipped tile parser dispatching
//!   `precert_entry` (`entry_type == 1`) to `TbsCertificate::from_der` and `x509_entry`
//!   (`entry_type == 0`) to `X509Certificate::from_der` with a suffix-trie scope matcher.
//! - [`artifact_diff`]: Offline structural diff engine (`ArtifactDiffEngine`) for captured
//!   OpenAPI JSON, GraphQL SDL, and frontend build manifests (Next.js / Webpack / Vite).
//! - [`excavator`]: Offline `aho-corasick` prefiltered secret-hygiene & cloud-bucket
//!   reference excavator (`PassiveExcavator`) strictly redacting tokens via `SecretRedactor`.
//! - [`baseline`]: Offline structural HTTP response fingerprinter & soft-404 baseline
//!   comparator (`BaselineCalibrator`, SimHash Hamming `<= 3` + JSON structural key hash).
//! - [`dangling_dns`]: Offline/passive read-only dangling DNS record auditor
//!   (`DanglingRecordAnalyzer`) with TXT/CAA verification-lock suppression.
//! - [`auth_diff`]: Offline structural multi-role HTTP response comparator
//!   (`AuthResponseDiffer`) with `Zeroizing` `AuthProfile` redaction for human review.
//! - [`posture_drift`]: Passive 6-axis monotone security-posture lattice, behavioral
//!   distribution divergence (`JSD`, 16-bin 1D Wasserstein-1, medoid SimHash), and
//!   Page-Hinkley slow-drift "boiling-frog" change-point engine ([`PostureDriftEngine`]).
//! - [`browser_surface`]: Read-only SPA & offline HAR 1.2 surface ingestion
//!   ([`BrowserSurfaceSnapshot`], [`parse_har_1_2_surface`],
//!   [`ingest_browser_surface_snapshots`], and optional proxy-pinned [`BrowserRenderStage`]
//!   for `blood-browser`).

#![forbid(unsafe_code)]

pub mod artifact_diff;
pub mod auth_diff;
pub mod baseline;
pub mod browser_surface;
pub mod dangling_dns;
pub mod excavator;
pub mod footprint;
pub mod gcra;
pub mod posture_drift;
pub mod proxy;
pub mod stages;
pub mod static_ct;
pub mod subprocess;

pub use artifact_diff::{ArtifactDiffEngine, ArtifactDiffOutput, MAX_ARTIFACT_SPEC_BYTES};
pub use auth_diff::{AuthDiffInput, AuthResponseDiffer, RoleResponseSnapshot};
pub use baseline::{
    json_structural_key_hash, BaselineCalibrator, CapturedResponseSnapshot, Soft404Verdict,
};
pub use browser_surface::{
    ingest_browser_surface_snapshots, parse_har_1_2_surface, parse_har_1_2_surface_with_stats,
    BrowserCookieFlags, BrowserFormSummary, BrowserRenderStage, BrowserSurfaceIngestBatch,
    BrowserSurfaceSnapshot, BrowserXhrEndpoint, HarParseResult, MAX_HAR_ENTRIES,
    MAX_HAR_INPUT_BYTES,
};
pub use dangling_dns::{DanglingRecordAnalyzer, DnsAuditInput};
pub use excavator::PassiveExcavator;
pub use footprint::*;
pub use gcra::{
    parse_retry_after, BackoffConfig, BackoffController, DualGcraLimiter, EgressRateController,
    GcraQuota, HostBackoffSnapshot, RateLimitDecision, RateLimitTier, MAX_BURST_TOLERANCE_NS,
};
pub use lodestone_core;
pub use posture_drift::{
    jensen_shannon_divergence, simhash_medoid, size_to_bin_index, wasserstein_1_bins,
    ApiExposurePosture, BoilingFrogAlert, CacheBoundaryPosture, CacheIsolationTier, CoepStrength,
    CookiePosture, CookieSecurityFlags, CoopStrength, CorpStrength, CorsOriginTier, CorsPosture,
    CspPosture, DistributionDriftMetrics, HstsStrength, LatticeOrder, MimeSafetyTier,
    PageHinkleyConfig, PageHinkleyDetector, PostureAxis, PostureDriftConfig, PostureDriftEngine,
    PostureDriftSummary, PostureRegression, PostureRegressionReport, PostureSnapshot,
    RawCaptureInput, ResponseDistribution, SameSiteLevel, TlsVersionTier, TransportFramingPosture,
    XfoStrength, JSD_UPPER_BOUND_LN2, MAX_LATTICE_AUTH_SCHEMES, MAX_LATTICE_HSTS_SECS,
    MAX_POSTURE_HISTORY_PER_ORIGIN, MAX_TRACKED_COOKIES, MAX_TRACKED_HISTOGRAM_BUCKETS,
    MAX_TRACKED_ORIGINS, RESPONSE_SIZE_BIN_COUNT,
};
pub use proxy::{
    constant_time_auth_eq, ProxyAuditDecision, ProxyAuditEvent, ProxyConfig, ProxyDnsResolver,
    ProxyRuntimeOptions, ScopeEgressProxy, SystemDnsResolver, DEFAULT_CONNECT_ALLOWED_PORTS,
};
pub use stages::{
    ActiveScanPolicy, ActiveTemplateScanStage, AsnEnrichment, AsnMapEnricher, ChaosCliAdapter,
    ChaosKeySource, DnsGateStage, HttpProbeStage, PassiveSubdomainStage, PortDiscoveryStage,
    RawDnsRecord, TelemetryIngestBatch, TelemetryIngestStage, TemplateCatalogDiff,
    TemplateMetadata, TemplateMetadataIndex, WebCrawlStage,
};
pub use static_ct::{
    decompress_gzip_capped, encode_c2sp_precert_tile_leaf, encode_c2sp_x509_tile_leaf,
    parse_c2sp_tile_entries, try_encode_c2sp_precert_tile_leaf, try_encode_c2sp_x509_tile_leaf,
    CtEntryType, CtScopeMatch, CtTileScanReport, DomainSuffixTrie, ParsedCtEntry, StaticCtMonitor,
    MAX_DECOMPRESSED_TILE_BYTES,
};
pub use subprocess::{
    build_budgeted_command_spec, probe_binary_version, read_line_capped, BinaryInfo,
    BinaryRegistry, CappedLine, TokioCommandExecutor, DEFAULT_MAX_STDERR_BYTES,
    DEFAULT_MAX_TOTAL_STDOUT_BYTES, KNOWN_PASSIVE_BINARIES, MAX_JSONL_LINE_BYTES,
    OPTIONAL_BROWSER_BINARIES,
};
