# Security Policy

## Supported Versions

LODESTONE is currently on release `0.2.x` (`main`). Security fixes are applied directly to `main` and cut in subsequent patch releases.

| Version | Supported | Notes |
| :--- | :---: | :--- |
| `0.2.x` (`main`) | Yes | Active development and security maintenance |
| `0.1.x` | No | Upgrade to `0.2.x` |

---

## Scope of the LODESTONE Trusted Computing Base (TCB)

LODESTONE is an authorized autonomous pentesting, bug bounty prioritization, telemetry, deterministic verification, and coordinated vulnerability disclosure (CVD) framework. Every crate in the 9-crate Rust workspace compiles with `#![forbid(unsafe_code)]`, zero-panic library clippy enforcement, pure-Rust TLS (`rustls`), pure-Rust compression (`flate2/rust_backend`, `zip/deflate-flate2`), and banned-crate enforcement via [`deny.toml`](deny.toml) (forbidding `openssl-sys`, `serde_yaml`, and `chrono`).

Security vulnerabilities in any of the following TCB boundaries are treated as **Critical / High** priority:

- **`lodestone-core`:** Unconditional IPv4/IPv6/IMDS/NAT64/6to4/Teredo/ambiguous-literal SSRF hard-block bypasses, DNS rebinding, URL path-evasion or `3xx` redirect bypasses in `FeedHttpClient`/`ScopedHttpClient`, `BehavioralGatekeeper` invariant/policy (`allow_llm_override`/`enforce_zero_auto_submit`) or BLAKE3 receipt-chain bypasses, FIDES/CaMeL `Untrusted<T>`/`FidesLabel::join`/`CapabilitySinkPolicy`/XERJ post-secret lockout latch/`TarpitGuard` bypasses, `SecretRedactor` / 5-encoding registered-secret masker leaks, `OracleProofReceipt` anti-forgery `TryFrom` bypasses, or RFC 8785 `JcsSerializer` / RFC 6962 Merkle v2 / `SYNC_DELTA_SIG_DOMAIN` ambiguities.
- **`lodestone-scope`:** Fail-open `CompiledScopeAst` (`WildcardTrie`/`BitRadixTrie`) evaluation or URL-prefix/`CONNECT` exclusion bypasses; PSL or bidirectional CIDR/IMDS overlap escapes; Chaos `.zip` SSRF URL-pin bypasses, zip-bomb escapes, pre-parse ETag commits, or archive path traversal; unsafe policy compilation in `export_caplock_toml` or `export_lazarus_allow_txt` (`!apex` / HMAC-SHA256 `allow.sig`).
- **`lodestone-valuation`:** Non-finite (`NaN`/`Inf`) propagation or panic in `EvScorer`, `ContextualBandit` Cholesky solver, `WhittleRescanIndex`, `LagrangianKnapsackScheduler`, `OptimalStoppingTracker`, `TransferPriorEngine`, `CompetitionEngine` (Hawkes sub-criticality `<= 0.95`), `ExpectedInformationGainPlanner`/`RolePolicyMatrixSolver` (cross-program isolation & `PolicyVerb` secret scrubbing), or `HypothesisEProcess`/`FleetEbhController`/`ComplianceStressMartingale` (Ville supermartingale & stopping-time e-BH validity); per-program RPS cap violations (including `0.0` caps); non-convergent CRDT merges.
- **`lodestone-ai`:** Non-finite weight corruption bypassing atomic AdamW rollback in `LeJepaWorldModel`/`JepaMpcPlanner`, `ConformalRiskController` finite-sample threshold or `AutoDemotionGuard` bypasses, CRC32 checkpoint tamper acceptance, `< 1 MiB` stub model acceptance in `AsmieCliBackend`, non-loopback `OpenAiCompatBackend`/`HttpLayaSystemOneDecider` or unopted-in/non-HTTPS `FrontierApiBackend` SSRF or egress secret leak (`strict_redact_egress`), `#[serde(deny_unknown_fields)]` schema bypass, or prompt-injection taint leaks.
- **`lodestone-store`:** SQLite WAL corruption, `LIMIT -1` OOM, fenced lease hijacking, resurrection of immutable terminal `work_units`, missed revocation on `ScopeSnapshotSwap`/`crdt_merge_program`/`eligible_for_submission` flip, non-ACI CRDT divergence, or Ed25519 `verify_strict` / RFC 6962 Merkle v2 tamper acceptance on `DeltaBundleImporter`.
- **`lodestone-runner`:** `ScopeEgressProxy` auth bypass (`subtle::ConstantTimeEq`), upstream `Proxy-Authorization` leak, HTTP smuggling, `CONNECT` path-exclusion or CNAME-chain exclusion bypass, missing `408` body deadline, mixed public+private DNS RRset acceptance, orphaned grandchild processes (`process_group(0)`), `1 MiB` line / `32 MiB` stdout OOM bypass, `Retry-After` date overflow, `StaticCtMonitor` gzip-bomb escape, raw cookie value storage in `PostureDriftEngine`, OOS/secret persistence in `browser_surface` / HAR 1.2 ingestion, or secret leakage in `PassiveExcavator`/`AuthResponseDiffer`.
- **`lodestone-evidence`:** Promotion of uncorroborated findings without a valid `OracleProofReceipt`, unauthorized `Host` override in `BlindOracleVerifier`, investigator verdict leak into `BlindCritic`, honeypot `FindingStormBreaker` OOM bypass, RFC 6962 inclusion proof or Ed25519 `verify_strict`/`pinned_pubkey_verified` bypass, SARIF secret disclosure or shell-quoting injection, `BayesianRiskPropagator`/`ChokePointMinCutAnalyzer`/`ShapleyChainAttributor`/`RootCauseClusterer` cross-program bleed or non-finite defects, `BlastRadiusCorrelator` FIDES `Public+Declassified` or pre-lowercasing secret-gate bypasses, or ANY code path attempting automated external platform submission (violating `ZERO_AUTO_SUBMISSION_ENFORCED` and `FindingStatus::PendingHumanReview`).
- **`lodestone-bridges`:** Path traversal or symlink escape in `BoresightChaosSeeder` (handle regex or `64 MiB` `MultiGzDecoder` cap), write access against `BORESIGHT_DB` (`SQLITE_OPEN_READ_ONLY` violation), CLI option-injection (`-`/NUL) or argv secret leakage, invocation of forbidden live `metamorph` subcommands, or embedding of proprietary/private third-party code or catalogs.
- **`lodestone-app`:** Non-loopback binding of the Axum dashboard or `tui --attach`, `Host`-port DNS-rebinding bypass, missing/non-constant-time `X-Lodestone-Csrf` or `Origin`/`Sec-Fetch-Site` checks or missing `64 KiB` body limits on mutating POST routes (`/api/steer`, `/api/pause`, `/api/resume`, `/api/sync/trigger`), `SteeringController` bypassing `BehavioralGatekeeper` or persisting secret tokens in `steering-state.json`, missing CSP nonce/security headers or `.textContent`/SVG XSS, `tui` CWE-150 escape injection, unredacted findings or cross-program bleed in MCP/CLI/API (incl. `state_search`/`chain_ego`/`GET /api/graph/ego`), MCP pre-`initialize` `-32600` / batch-array / `mcp_batch` mutation or nesting escape / bounded framing / `limit` clamp / pre-creation ancestor jail / `CapabilitySinkPolicy` bypass, non-`0o600` signing-key/CSRF/steering/`feed-cache.json`/YAML proxy config creation, `[ai.frontier]` dual-gate split-brain, accidental activation of `allow_loopback_sim = true` outside `demo`/tests, or cgroup watchdog preemption failure.

---

## Reporting a Vulnerability

**Do NOT open public GitHub issues, pull requests, or discussions for suspected security vulnerabilities.**

Please report vulnerabilities privately via:

1. **GitHub Private Vulnerability Reporting** *(preferred)*: [https://github.com/xonoxitron/lodestone/security/advisories/new](https://github.com/xonoxitron/lodestone/security/advisories/new)
2. **Direct Maintainer Contact:** Contact [`@xonoxitron`](https://github.com/xonoxitron) privately via GitHub.

Please include:

1. Affected crate(s), binary/subcommand, commit SHA or version, and minimal reproduction steps.
2. Minimal proof-of-concept input (e.g., crafted scope JSON, Chaos ZIP archive, HTTP proxy frame, C2SP CT tile, evidence bundle, sync delta bundle, or MCP JSON-RPC message).
3. Assessed security impact against [THREAT_MODEL.md](THREAT_MODEL.md).

---

## Response & EU CRA Disclosure SLAs

In alignment with **Regulation (EU) 2024/2847 (EU Cyber Resilience Act, Article 14)**:

- **Acknowledgment:** Within **24 hours** of receipt.
- **Initial Triage & Severity Classification:** Within **72 hours**.
- **Actively Exploited Vulnerability Early Warning:** Within **24 hours** to affected users where applicable.
- **Coordinated Patch & Advisory:** Target **7–14 days** for Critical/High TCB flaws, accompanied by a deterministic regression test in the affected workspace crate.

---

## Authorized Use & Zero-Auto-Submission Guarantee

LODESTONE is engineered exclusively for **authorized autonomous pentesting, bug bounty research, and human-reviewed coordinated vulnerability disclosure**:

1. **Fail-Closed Authorization:** Every host, URL, IP, CIDR, and CNAME hop must be explicitly covered by an active, submittable, non-excluded program scope rule and clear of unconditional SSRF/IMDS/private-network hard-blocks.
2. **Zero Automated Exploitation & Zero Automated Platform Submission:** LODESTONE contains no exploit-generation payloads and zero bug bounty platform submission HTTP clients or credentials. Every verified finding halts unconditionally at `FindingStatus::PendingHumanReview` for explicit human researcher inspection and manual disclosure.
