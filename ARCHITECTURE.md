# LODESTONE Architecture

<div align="center">
  <img src="assets/lodestone-logo.svg" alt="LODESTONE Brand Lockup" width="640" />
</div>

## 1. Design Philosophy & Core Invariants

**LODESTONE** is a single-binary, pure-safe-Rust (`#![forbid(unsafe_code)]`) autonomous pentesting, bug bounty prioritization, telemetry, deterministic verification, and coordinated vulnerability disclosure (CVD) framework engineered specifically to run 24/7 inside small rented Linux pods (`2 GB`, `4 GB`, or `8 GB` RAM) with zero external databases, zero message brokers, and zero required GPU or cloud LLM APIs.

Five non-negotiable invariants govern the entire 9-crate workspace (documented across [`docs/adr/ADR-0001..0010`](docs/adr/ADR-0001-pure-safe-rust-no-c-tls.md)):

1. **100% Safe Pure-Rust TCB, Zero-Panic Discipline & Strict Dependency Hygiene:** Every crate enforces `#![forbid(unsafe_code)]` and passes strict zero-panic `--lib --bins` clippy (`-D clippy::unwrap_used -D clippy::expect_used -D clippy::panic -D clippy::unreachable`). TLS (`reqwest` + `rustls-tls`), compression (`flate2/rust_backend` + `zip/deflate-flate2`), X.509 parsing (`x509-parser`), cryptography (`blake3`, `sha2`, `ed25519-dalek`, `hmac`, `subtle`, `zeroize`), terminal events (`crossterm 0.29`), direct RFC 8785 JCS (`JcsSerializer` + `ryu-js`), and SQLite (`rusqlite/bundled`) compile cleanly without OpenSSL, `libz-sys`, `serde_yaml`, or `chrono` (enforced by [`deny.toml`](deny.toml)).
2. **Fail-Closed Scope, `BehavioralGatekeeper`, SSRF, FIDES/CaMeL IFC & Rate-Limit Enforcement:** Zero raw `reqwest::Client` exists anywhere in the workspace. Every autonomous proposal and steering command passes through the 7-invariant `BehavioralGatekeeper` (`allow_llm_override = false`, BLAKE3 hash-chained receipts). Public feeds use `FeedHttpClient` and target-touching probes use `ScopedHttpClient` or `ScopeEgressProxy` (100%-RRset DNS pin, CNAME-chain exclusion, dual GCRA). All untrusted remote bytes enter as `Untrusted<T>` and are gated by monotone `FidesLabel::join` and `CapabilitySinkPolicy::evaluate_sink`.
3. **Adaptive Local-First Intelligence + Opt-In Frontier LLMs (Tier 0 -> 1 -> 1.5 -> 2 -> 3):** Deterministic `EV_0`/Bandit/Whittle/Rarity/ValuePerStep/Knapsack/STADS math (Tier 0) and pure-safe-Rust LeJEPA+SIGReg + 3-head MPC + Venn-Abers + Conformal Risk Control (Tier 1, `51.84 us` CPU, `10.06 MiB` steady RSS) resolve `90%+` of routing locally at `$0`. Optional local SLMs (Tier 1.5/2) and opt-in `FrontierApiBackend` (`OpenAi`, `Anthropic`, `Gemini`, `OpenAiCompatible`) are strictly Value-of-Escalation (`VoE`) gated by `AdaptiveTierSelector` with `SecretRedactor` egress scrubbing and per-tier Brier auto-demotion.
4. **Proof-Sealed Verification, Collision Pivots, Bayesian Min-Cut & Zero Automated Submission:** Neither scanners nor AI models can promote a finding to `Corroborated` without a verified `OracleProofReceipt` (`>= 2/3` strict-majority positive replays + rejected negative control). `CollisionAvoidanceEngine` prevents duplicate reports and proposes 4-strategy non-colliding pivots; `ChainGraph` synthesizes Noisy-OR marginal risk, Dinic Min-Cut choke-point remediation plans, temporal ego neighborhoods (`chain_ego` / `GET /api/graph/ego`), and OWASP OAM JSON exports. All verified findings are Merkle-sealed, packaged via offline `bounty-report-studio`, and halted strictly at `FindingStatus::PendingHumanReview`.
5. **Brokerless Small-Pod Scale-Out & Unified Dual Control Plane:** Single-pod durability uses SQLite WAL Schema v5 (`26` tables incl. FTS5 BM25 `lodestone_search_fts`, `62/62` `EXPLAIN QUERY PLAN`-verified indexes, `wal_autocheckpoint=4096`) + cgroup v2/v1 watchdog (`75%`/`85%`/`92%`) + unified `ControlPlaneSnapshot` (+ `FrontiersSnapshot`) driving Dual CLI `lodestone tui` (flicker-free DEC 2026 async PTY) + `59.3 KB (< 60 KB)` Web `lodestone ui` (`16` routes incl. `GET /api/frontiers` & `GET /api/graph/ego`) + `27`-tool MCP (`22 core / 5 full` with LEANE compact mode & 3-tier `max_tokens`) + `29` top-level / `49` leaf CLI. Multi-pod fleets scale horizontally with zero Redis/Postgres/Kafka via Jump Consistent Hashing (`ShardConfig`) and signed RFC 6962 Merkle v2 + Ed25519 ACI CRDT delta bundles (`lodestone.sync-delta/v1`).

---

## 2. System Topology & Flat Star Crate DAG

<div align="center">
  <img src="assets/diagrams/architecture-360.svg" alt="LODESTONE 360-Degree System Architecture, Actors, 9 Pure-Safe-Rust Crates, and Trust Boundaries" width="100%" />
</div>

```mermaid
flowchart TD
    APP["lodestone-app (bin: lodestone)"]
    SCP["lodestone-scope"]
    VAL["lodestone-valuation"]
    AI["lodestone-ai"]
    STR["lodestone-store"]
    RUN["lodestone-runner"]
    EVD["lodestone-evidence"]
    BRG["lodestone-bridges"]
    COR["lodestone-core"]

    APP --> SCP
    APP --> VAL
    APP --> AI
    APP --> STR
    APP --> RUN
    APP --> EVD
    APP --> BRG
    APP --> COR

    SCP --> COR
    VAL --> COR
    AI --> COR
    STR --> COR
    RUN --> COR
    EVD --> COR
    BRG --> COR
```

Every library crate depends strictly on `lodestone-core` and zero peer library crates, forming a flat star DAG with `lodestone-app` as the sole integration point. For the complete **5 bespoke SVG schematics + 20 interactive GFM Mermaid diagram atlas** (actors, trust boundaries, Gatekeeper/FIDES, quantitative/AI loops, auth lanes, collision pivots, 26-table SQLite WAL v5 ER schema, FSMs, dual control plane, 11-tool zero-overlap sibling delegation matrix, heartbeat, multi-pod topology, and all **6 non-overlapping SOTA Frontier engines**), see [`docs/VISUAL_ARCHITECTURE.md`](docs/VISUAL_ARCHITECTURE.md).

| Crate | Role | Key Public Types & Primitives |
| :--- | :--- | :--- |
| `lodestone-core` | Shared zero-unsafe kernel (`10` modules) | `ProgramRecord`, `ScopeRule`, `AssetKind`, `DeltaEventKind` (`21`), `Stage` (`8`), `PodProfile`/`PodBudget`, `ProbeAction` (`12`), `TelemetryValue<T>`, `OamEntityKind` (`13`), `OamRelation` (`14`), `is_valid_oam_relation`, `HypothesisLedger`, anti-forgery `OracleProofReceipt`, `BehavioralGatekeeper` (7 invariants, `GatekeeperPolicy`, `GatekeeperReceipt`), `FidesLabel`/`FidesLabel::join`/`CapabilitySinkPolicy` + XERJ post-secret lockout latch/`SinkKind`, `Trusted`/`Untrusted`/`Declassified`, `TarpitGuard`, `SecretRedactor` (incl. 5-encoding registered-secret masker), `sanitize_ansi_cwe150`, `FeedHttpClient`, `ScopedHttpClient`, `PinnedScopeResolver`, `parse_ambiguous_ipv4_literal`, `read_http_body_bounded`, direct `JcsSerializer`, `SYNC_DELTA_SIG_DOMAIN`, `tag_skeleton_simhash64`, `CalibrationMetrics` (with CRC fields), `ShardConfig`. |
| `lodestone-scope` | Scope governance, Chaos differ & policy export (`6` modules) | Indexed `CompiledScopeAst` (`HashMap` + `WildcardTrie` + `BitRadixTrie`, URL prefix exclusions, `evaluate_connect_target`, PSL/CIDR/IMDS/non-web-store checks), `9` `ScopeConnector`s (4 active BTD defaults + `0o600` `feed-cache.json` ETag `304`) + RFC 9116 `SecurityTxtFetcher`, zero-key `ChaosPublicDatasetConnector` (canonical LE `64 MiB` `seen_hashes_zblob`, `100x` zip-bomb/dirty-line guards, unfiltered-only ETag commit), `diff_program_catalogs`, atomic `O_CREAT\|O_EXCL` `export_caplock_toml` & `export_lazarus_allow_txt` + HMAC-SHA256 `allow.sig`. |
| `lodestone-valuation` | Tier-0 EV, bandit, Whittle, Rarity, VoS, knapsack, STADS & SOTA Frontiers 1/4/6 (`11` modules) | `EvScorer`, `ValuationConfig`, `ContextualBandit` (`24x24` direct Cholesky SPD + discounted Beta-Gamma + log-USD `y_resid` + ACI `BanditCrdtState`), `WhittleRescanIndex` (Mate et al. exact `O(1)` collapsing bandit + `BetaTransitionCounts`), `RarityExplorationEngine`, `ValuePerStepPlanner` (`VoS` + `erfcx`), `LagrangianKnapsackScheduler`, `OptimalStoppingTracker`, `TransferPriorEngine`, **F1 `CompetitionEngine`** (Hawkes/Weibull GL8 + Gamma-Exponential SLA liquidity & `ZombieProgramVerdict`), **F4 `ExpectedInformationGainPlanner`/`RolePolicyMatrixSolver`** (Shannon `EIG_ROI` + passive RBAC/ABAC/BOLA tensor), **F6 `HypothesisEProcess`/`FleetEbhController`/`ComplianceStressMartingale`** (ONS martingales, Wang-Ramdas e-BH & Page e-CUSUM). |
| `lodestone-ai` | Tier-1 LeJEPA/MPC/Venn-Abers/CRC & Tier 2/3 Adaptive/Frontier router (`9` modules) | `LeJepaWorldModel` (`R^160->R^64`, `109,711` params, `51.84 us` fwd / `6.71 ms` 64-batch, transposed 4-batch GEMM, `M=32`/`K=17` angle-addition SIGReg, 4 Native Laya heads, `PriorityFenwick`, `TrainScratch`, atomic AdamW, CRC32 checkpoints), batched-12 `JepaMpcPlanner`, `VennAbersCalibrator` (`W=256` PAVA), `ConformalRiskController` (Split CRC + Online Conformal PID), `CalibrationScorecard` + `AutoDemotionGuard`, `NativeJepaLayaDecider`, loopback `HttpLayaSystemOneDecider`, `AsmieCliBackend`, loopback `OpenAiCompatBackend`, opt-in `FrontierApiBackend` (`OpenAi`, `Anthropic`, `Gemini`, `OpenAiCompatible`) & `AdaptiveTierSelector`, `DeterministicFallbackBackend`, `TieredDecisionRouter`. |
| `lodestone-store` | Durable SQLite WAL v5 actor, FTS5 BM25 & signed CRDT sync (`4` modules) | `LodestoneStore` (dedicated OS-thread writer + `spawn_blocking` read pool, `wal_autocheckpoint=4096`, `MultiThread` `block_in_place` Drop, `WriterExitGuard` panic recovery), `26` tables (`CURRENT_SCHEMA_VERSION = 5`, `62/62` `EXPLAIN QUERY PLAN`-verified indexes + FTS5 BM25 `lodestone_search_fts`), fenced `(worker_id, attempt_count)` `work_units` lease engine + `tx_reclaim_expired_leases_fast`, `15`-table atomic MVCC RFC 6962 Merkle v2 + Ed25519 ACI CRDT sync (`serde_bytes_b64`, `SYNC_DELTA_SIG_DOMAIN`). |
| `lodestone-runner` | Compliance proxy, active/passive PD stages, SPA/HAR & F2 Posture Drift (`13` modules) | Hardened `ScopeEgressProxy` (RFC 9110 HTTP + `CONNECT` port/path-exclusion deny, smuggling rejection, CNAME-chain exclusion, `408` body deadline, `Zeroizing` auth, 100%-RRset pin), `DualGcraLimiter` + `BackoffController`, process-group-isolated `TokioCommandExecutor`, `0o600` YAML proxy configs for active `httpx`/`katana`/`nuclei` + `naabu`/`tlsx`/`subfinder` compatibility, `browser_surface` (optional read-only `blood-browser` SPA + offline HAR 1.2 ingestion), `TargetFootprintClassifier` (`8` auth surfaces, `12` mechanisms) & 4-lane `BatchLanePartitioner`, passive stages + `DnsGateStage` + binary radix `AsnMapEnricher`, arena-trie C2SP `StaticCtMonitor`, `ArtifactDiffEngine`, `PassiveExcavator`, `BaselineCalibrator`, `DanglingRecordAnalyzer`, `AuthResponseDiffer`, **F2 `PostureDriftEngine`** (6-axis monotone posture lattice, zero raw cookie values, JSD, 16-bin Wasserstein-1 & Page-Hinkley boiling-frog drift). |
| `lodestone-evidence` | Verification oracle, collision pivots, Bayesian/Min-Cut, F3 Blast-Radius, F5 Shapley & CVD (`9` modules) | `BlindOracleVerifier` (`3..=10` strict-majority pos + `1x` neg, `Host`/smuggling rejection), verdict-stripped `BlindCritic`, OOM-safe `FindingStormBreaker`, `CollisionAvoidanceEngine` (5-axis prior-art collision + 4 non-colliding pivot strategies), `seal_evidence_bundle`/`verify_evidence_bundle` (`pinned_pubkey_verified`, unified `SYNC_DELTA_SIG_DOMAIN`), `ChainGraph` (`17` `CapabilityTag`s, Pareto-hop capability-automaton Dijkstra, temporal ego-graph `as_of_unix` slicing, PSL+SaaS `org_boundary_key`, `O(F)` org hubs, `BayesianRiskPropagator` Noisy-OR, `ChokePointMinCutAnalyzer` Dinic Min-Cut, `export_oam_json`), **F3 `BlastRadiusCorrelator`** (FIDES public-only `O(k log P)` inverted index + portfolio `HHI`), **F5 `ShapleyChainAttributor`/`RootCauseClusterer`** (exact/MC Shapley + Grabisch-Roubens synergy + 5-signal CVD consolidation), OASIS SARIF 2.1.0, `CvdHandoffPipeline` (`PendingHumanReview` halt). |
| `lodestone-bridges` | 11 public optional sibling suite adapters (`7` modules) | Concurrent `tokio::join!` `EcosystemRegistry::doctor()`, `BoresightBridge` (`--no-llm`, `rc=1` JSON stdout) + `BoresightChaosSeeder` (canonical LE `seen_hashes_zblob`, `SQLITE_OPEN_READ_ONLY`, `MultiGzDecoder`, `64 MiB` cap), `CaplockBridge`, `AsmieBridge`, `LazarusBridge`, `LazarusGymModelDiscovery`, `IronforgeBridge`, `ShearwallBridge`, `CaissonBridge`, `BulkheadBridge` (compiled eBPF/`--ebpf-mode userspace`), offline-only `MetamorphBridge`, `BountyStudioBridge`. |
| `lodestone-app` | Single binary (`lodestone`, `9` modules) | `LodestoneConfig` (incl. `[ai.frontier]`), unified `ControlPlaneSnapshot` + `FrontiersSnapshot` + `SteeringController` + `AlertEngine` + `SessionRegistry`, cgroup v2/v1 + `/proc/meminfo` watchdog (`75%`/`85%`/`92%`), resilient daemon + `CausalDeltaRouter`, flicker-free DEC 2026 async 6-tab CLI `lodestone tui` (`crossterm 0.29`), `59.3 KB (< 60 KB)` 6-tab Live Pentest loopback Axum + SSE dashboard (`127.0.0.1:8420`, `16` routes incl. `GET /api/frontiers`, `GET /api/graph/ego`, SVG Ego Graph, `BroadcastChannel` SSE), async stdio MCP `2025-11-25` server (`22` core / `27` full tools + LEANE `format: "compact"` & exact `max_tokens`), `29` top-level / `49` leaf CLI (incl. `search`, `ingest-har`, `--trace-jsonl`), zero-network `demo`, and `bench`. |

---

## 3. Core Subsystem Visual Schematics

<div align="center">
  <img src="assets/diagrams/gatekeeper-cvd-security.svg" alt="LODESTONE 7-Invariant BehavioralGatekeeper, CaMeL/FIDES Taint Lattice, RFC 9110 Proxy and Zero-Auto-Submit CVD Halt" width="100%" />
  <br/><br/>
  <img src="assets/diagrams/math-ai-sota-pipeline.svg" alt="LODESTONE Quantitative Valuation, Adaptive 4-Tier AI Cascade and Six Non-Overlapping SOTA Frontier Engines" width="100%" />
  <br/><br/>
  <img src="assets/diagrams/control-plane-ecosystem.svg" alt="LODESTONE Unified Dual Control Plane and 16 ProjectDiscovery + 11 Sibling Suite Zero-Overlap Matrix" width="100%" />
  <br/><br/>
  <img src="assets/diagrams/small-pod-benchmarks.svg" alt="LODESTONE 2 GB Small-Pod Resource Envelope and Verified Sub-Millisecond Release Latencies" width="100%" />
</div>

---

## 4. Subsystem Reference Map

Detailed equations, operational runbooks, and ADRs have been factored into dedicated manuals to keep this overview concise:

- **360° Visual Architecture, Actors, Blocks & Interop Atlas (5 SVG Schematics + 20 GFM Mermaid Diagrams):** [`docs/VISUAL_ARCHITECTURE.md`](docs/VISUAL_ARCHITECTURE.md)
- **Brand Identity Book & GitHub SEO/SEM Playbook:** [`docs/BRAND_IDENTITY.md`](docs/BRAND_IDENTITY.md) · [`docs/BRAND_AND_SEO.md`](docs/BRAND_AND_SEO.md)
- **Scope Governance, Indexed AST, Zero-Key Chaos & C2SP CT:** [`docs/CHAOS_AND_SCOPE.md`](docs/CHAOS_AND_SCOPE.md)
- **Quantitative Valuation, Bandits, Whittle Index, Knapsack, STADS, Conformal Risk Control, Bayesian Min-Cut & All 6 SOTA Frontiers:** [`docs/MATHEMATICS.md`](docs/MATHEMATICS.md)
- **Pure-Safe-Rust LeJEPA+SIGReg, 3-Head MPC, Native/ONNX Laya & Tier 2/3 SLMs:** [`docs/MICRO_AI.md`](docs/MICRO_AI.md)
- **Small-Pod Hardware Profiles (`2 GB`/`4 GB`/`8 GB`), Cgroup Watchdog, SQLite WAL v5 & Brokerless CRDT Fleet Sync:** [`docs/SMALL_POD_OPERATIONS.md`](docs/SMALL_POD_OPERATIONS.md)
- **27-Tool MCP `2025-11-25`, FIDES/CaMeL Trust Boundary & Loopback Dashboard Hardening:** [`docs/MCP_AND_AGENTS.md`](docs/MCP_AND_AGENTS.md)
- **11-Tool Public Sibling Security Suite Zero-Overlap Delegation Matrix & Safety Contracts:** [`docs/ECOSYSTEM_INTEGRATION.md`](docs/ECOSYSTEM_INTEGRATION.md)
- **Verified `--release` Benchmarks & Ablation Protocols:** [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
- **Scientific Citations & Architecture Decision Records:** [`docs/REFERENCES.md`](docs/REFERENCES.md) · [`CITATIONS.bib`](CITATIONS.bib) · [`docs/adr/`](docs/adr/ADR-0001-pure-safe-rust-no-c-tls.md)
