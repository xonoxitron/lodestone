# LODESTONE 360° Visual Architecture, Actors, Blocks & Interop Atlas

<div align="center">
  <img src="../assets/lodestone-logo.svg" alt="LODESTONE Brand Lockup" width="640" />
</div>

> **Complete visual engineering reference for LODESTONE (`v0.2.0`) — Authorized Autonomous Pentest & Bug Bounty Framework**: every actor, trust boundary, pure-safe-Rust (`#![forbid(unsafe_code)]`) crate block, quantitative decision pipeline, adaptive 4-tier AI escalation loop, auth-footprint batch partitioner, prior-art collision pivoter, Bayesian/Dinic attack-graph engine, SQLite WAL v5 + FTS5 ER schema, state machines, dual CLI/Web/MCP control plane, 11-tool zero-overlap sibling delegation matrix, autonomous heartbeat, small-pod fleet topology, and all **6 non-overlapping SOTA Frontier engines**—combining **5 publication-grade bespoke vector SVG schematics (`assets/diagrams/*.svg`)** alongside **20 self-contained GitHub-Flavored Markdown (GFM) Mermaid diagrams** grounded 100% in live source code.

> **Verified Final Release Envelope:** `1,108 / 1,108` workspace tests PASS (`--release`, 30 suites, `0` failed, `0` warnings, `0` `unsafe`, `0` panics, `0` banned crates, `0` static GH013 literals) · **`0` open defects (Wave 3C 100% live QA PASS)** · Release binary `22.06 MiB` (`23,129,688` B) · Host Tier-0+1 RSS `10.06 MiB` · Hardened `2 GB` Docker kernel `memory.peak` `4.71 MiB` (`doctor`) / `7.71 MiB` (`daemon`) / `9.47 MiB` (`ui+tui`) / `11.42 MiB` (`bench`) / `12.74 MiB` (full `demo`) · SQLite WAL v5 (`26` tables + FTS5 BM25, `62/62` EQP, `wal_autocheckpoint=4096`) · `0.297 ms` `Arc` TTL snapshot (`6,700x`) · Live active 5-stage PD orchestration (`17/17` recon incl. `0o600` YAML proxy configs for `httpx`/`katana`/`nuclei -pt http -ni` via `--authorized-active`) + optional `blood-browser` SPA & offline HAR 1.2 · `29` top-level / `49` leaf CLI · `27` MCP tools (`22` core / `5` full, LEANE compact & exact `max_tokens`) · `16` Web UI routes (`59.3 KB`, SVG Attack-Chain Ego Graph) · `5` bespoke SVG schematics + `20` Mermaid diagrams here (`26` Mermaid across docs) · `53` verified BibTeX citations (full breakdown in [`docs/BENCHMARKS.md`](BENCHMARKS.md)).

## Bespoke Vector Infographic Gallery (`assets/diagrams/*.svg`)

| # | Vector Schematic | Resolution | Embedded Alongside |
| :-: | :--- | :---: | :--- |
| **G1** | [**`architecture-360.svg`**](../assets/diagrams/architecture-360.svg) — 360° Actors, 9 Pure-Safe-Rust Crates & Trust Boundaries | `1280 x 760` | [Diagram 1](#1-360-system-context-actors-and-trust-boundaries) & [Diagram 2](#2-9-crate-pure-safe-rust-modular-block-architecture) |
| **G2** | [**`gatekeeper-cvd-security.svg`**](../assets/diagrams/gatekeeper-cvd-security.svg) — 7-Invariant Gatekeeper, CaMeL/FIDES, RFC 9110 Proxy & CVD Halt | `1280 x 680` | [Diagram 3](#3-behavioral-gatekeeper-and-fides-camel-defense-boundary) & [Diagram 11](#11-evidence-integrity-bayesian-min-cut-risk-and-zero-auto-submit-cvd) |
| **G3** | [**`math-ai-sota-pipeline.svg`**](../assets/diagrams/math-ai-sota-pipeline.svg) — Quantitative Valuation, Adaptive 4-Tier AI & 6 SOTA Frontiers | `1280 x 720` | [Diagram 5](#5-quantitative-valuation-rarity-exploration-and-min-step-planning), [Diagram 6](#6-adaptive-4-tier-ai-decision-architecture) & [Diagrams 18–20](#18-frontier-1-and-6-hawkes-weibull-duplicate-race-sla-liquidity-and-anytime-valid-e-processes) |
| **G4** | [**`control-plane-ecosystem.svg`**](../assets/diagrams/control-plane-ecosystem.svg) — Unified Dual Control Plane + 16 PD + 11 Sibling Suite Matrix | `1280 x 680` | [Diagram 14](#14-unified-dual-control-plane-cli-tui-web-console-cli-and-27-tool-mcp) & [Diagram 15](#15-external-ecosystem-interop-matrix-17-recon-binaries-and-11-tool-sibling-suite) |
| **G5** | [**`small-pod-benchmarks.svg`**](../assets/diagrams/small-pod-benchmarks.svg) — `2 GB` Small-Pod Memory Envelope & Sub-ms `--release` Telemetry | `1280 x 560` | [Diagram 17](#17-small-pod-2-4-8-gb-and-multi-pod-aci-crdt-fleet-topology) & [`docs/BENCHMARKS.md`](BENCHMARKS.md) |

## Atlas Navigation

| # | Diagram | Mermaid Type | Subsystem & Primary Source Anchors |
| :-: | :--- | :--- | :--- |
| 1 | [360° System Context, Actors and Trust Boundaries](#1-360-system-context-actors-and-trust-boundaries) | `flowchart TB` | Human, AI Agent, Platform, Recon & Sibling Actors (`lodestone-app`) |
| 2 | [9-Crate Pure-Safe-Rust Modular Block Architecture](#2-9-crate-pure-safe-rust-modular-block-architecture) | `flowchart BT` | Flat Star Workspace DAG (`crates/lodestone-*`) |
| 3 | [Behavioral Gatekeeper and FIDES-CaMeL Defense Boundary](#3-behavioral-gatekeeper-and-fides-camel-defense-boundary) | `flowchart TD` | `gatekeeper.rs`, `ifc.rs`, `net_guard.rs`, `redact.rs`, `proxy.rs` |
| 4 | [Scope Ingestion, Chaos Streaming Diff and Signed Policy Exports](#4-scope-ingestion-chaos-streaming-diff-and-signed-policy-exports) | `sequenceDiagram` | `lodestone-scope/{ast,connectors,chaos,exporters}.rs`, `boresight.rs` |
| 5 | [Quantitative Valuation, Rarity Exploration and Min-Step Planning](#5-quantitative-valuation-rarity-exploration-and-min-step-planning) | `flowchart LR` | `lodestone-valuation/{ev,bandit,rarity,step_planner,whittle,stopping,knapsack}.rs` |
| 6 | [Adaptive 4-Tier AI Decision Architecture](#6-adaptive-4-tier-ai-decision-architecture) | `flowchart TD` | `lodestone-ai/{lejepa,mpc,calibration,system_one,backends,frontier,router}.rs` |
| 7 | [Adaptive Tier Escalation, Egress Redaction and Conformal PID Loop](#7-adaptive-tier-escalation-egress-redaction-and-conformal-pid-loop) | `sequenceDiagram` | `AdaptiveTierSelector`, `FrontierApiBackend`, `ConformalRiskController`, `AutoDemotionGuard` |
| 8 | [Smart Auth Footprinting and 4-Lane Parallel Batch Partitioner](#8-smart-auth-footprinting-and-4-lane-parallel-batch-partitioner) | `flowchart LR` | `lodestone-runner/src/footprint.rs`, `control_plane.rs` (`SessionRegistry`) |
| 9 | [Passive Discovery, Telemetry and Offline Analysis Pipeline](#9-passive-discovery-telemetry-and-offline-analysis-pipeline) | `flowchart LR` | `lodestone-runner/{stages,static_ct,artifact_diff,excavator,baseline,dangling_dns,auth_diff,gcra}.rs` |
| 10 | [Prior-Art Duplicate Collision Avoidance and 4 Non-Colliding Pivots](#10-prior-art-duplicate-collision-avoidance-and-4-non-colliding-pivots) | `flowchart TD` | `lodestone-evidence/src/collision.rs` (`CollisionAvoidanceEngine`) |
| 11 | [Evidence Integrity, Bayesian Min-Cut Risk and Zero-Auto-Submit CVD](#11-evidence-integrity-bayesian-min-cut-risk-and-zero-auto-submit-cvd) | `flowchart LR` | `lodestone-evidence/{oracle,dedup,merkle,chains,sarif,cvd}.rs` |
| 12 | [SQLite WAL v5 Schema and 15-Table ACI CRDT Sync Entities](#12-sqlite-wal-v5-schema-and-15-table-aci-crdt-sync-entities) | `erDiagram` | `lodestone-store/{migrations,actor,sync,models}.rs` |
| 13 | [Work-Unit Lease-Steering and Finding Verification Lifecycles](#13-work-unit-lease-steering-and-finding-verification-lifecycles) | `stateDiagram-v2` | `WorkUnitStatus`, `FindingStatus`, `SteeringController` |
| 14 | [Unified Dual Control Plane: CLI TUI, Web Console, CLI and 27-Tool MCP](#14-unified-dual-control-plane-cli-tui-web-console-cli-and-27-tool-mcp) | `flowchart TB` | `lodestone-app/{control_plane,tui,ui,cli,mcp,daemon}.rs` |
| 15 | [External Ecosystem Interop Matrix: 17 Recon Binaries and 11-Tool Sibling Suite](#15-external-ecosystem-interop-matrix-17-recon-binaries-and-11-tool-sibling-suite) | `flowchart LR` | `lodestone-bridges/*`, `BinaryRegistry`, `LODESTONE_SUITE_ROOT` |
| 16 | [End-to-End Autonomous Cycle Heartbeat](#16-end-to-end-autonomous-cycle-heartbeat) | `sequenceDiagram` | `DaemonState::run_single_cycle`, Watchdog, Gatekeeper, Oracle, CVD |
| 17 | [Small-Pod 2-4-8 GB and Multi-Pod ACI CRDT Fleet Topology](#17-small-pod-2-4-8-gb-and-multi-pod-aci-crdt-fleet-topology) | `flowchart LR` | `PodProfile`, `ShardConfig`, `SyncDeltaBundle`, Docker / `systemd` |
| 18 | [Frontier 1 and 6: Hawkes-Weibull Duplicate-Race, SLA Liquidity and Anytime-Valid e-Processes](#18-frontier-1-and-6-hawkes-weibull-duplicate-race-sla-liquidity-and-anytime-valid-e-processes) | `flowchart LR` | `lodestone-valuation/{competition,e_value}.rs` |
| 19 | [Frontier 2 and 4: 6-Axis Posture Lattice Drift, Joint EIG Planner and Role-Policy Solver](#19-frontier-2-and-4-6-axis-posture-lattice-drift-joint-eig-planner-and-role-policy-solver) | `flowchart TD` | `lodestone-runner/posture_drift.rs`, `lodestone-valuation/eig_policy.rs` |
| 20 | [Frontier 3 and 5: FIDES Blast-Radius Correlator, Shapley Attribution and CVD Clusterer](#20-frontier-3-and-5-fides-blast-radius-correlator-shapley-attribution-and-cvd-clusterer) | `flowchart LR` | `lodestone-evidence/{blast_radius,shapley_cluster}.rs` |

---

## 1. 360° System Context, Actors and Trust Boundaries

All external networks, target responses, public feeds, and LLM outputs sit strictly **outside** LODESTONE's pure-safe-Rust Trusted Computing Base (`#![forbid(unsafe_code)]`). Human researchers retain 100% custody of external disclosure decisions (`FindingStatus::PendingHumanReview`, zero automated submission).

<div align="center">
  <img src="../assets/diagrams/architecture-360.svg" alt="LODESTONE 360-Degree System Architecture, Actors, 9 Pure-Safe-Rust Crates and Trust Boundaries" width="100%" />
</div>

```mermaid
flowchart TB
    subgraph ACTORS["Local Operator & AI Agent Boundary"]
        HUM["Human Security Researcher\n(CLI / SSH TUI / Loopback Web UI)"]
        AGT["Autonomous AI Client\n(Antigravity / Claude Code / Cursor / Codex)"]
    end

    subgraph TCB["LODESTONE Pure-Safe-Rust TCB (Single Binary, forbid unsafe_code)"]
        CP["Unified Control Plane\nControlPlaneSnapshot + AlertEngine\nSteeringController + 27-Tool MCP"]
        GK["BehavioralGatekeeper (7 Invariants)\n+ FIDES/CaMeL CapabilitySinkPolicy\n+ CompiledScopeAst (Fail-Closed)"]
        CORE["Quantitative & Adaptive AI Core\nTier 0 Math + Tier 1 LeJEPA/CRC\nAuth Footprint + Collision Pivot\nBayesian Noisy-OR + Dinic Min-Cut"]
        PRX["ScopeEgressProxy (127.0.0.1:0)\n100%-RRset DNS Pin + Dual GCRA\n+ BlindOracleVerifier (3x+1)"]
        DB["Brokerless SQLite WAL v5\n26 Tables (incl. FTS5 BM25) + 15-Table ACI CRDT\n+ Cgroup v2/v1 Watchdog"]
    end

    subgraph LOCAL_EXT["Scoped Local Subprocess & Sidecar Boundary"]
        PD["Active 5-Stage PD CLIs + massdns\n(subfinder/chaos -> dnsx -> httpx/katana/naabu/nuclei -pt http -ni)\n(Direct argv, HTTP_PROXY env 0 argv token, --authorized-active)"]
        SLM["Optional Local Micro-SLMs\n(Laya ONNX / ASMIE / llama-server / caplock :8788)"]
        SIB["Optional Sibling Security Suite\n(boresight / ironforge / shearwall / bounty-report-studio)"]
    end

    subgraph UNTRUSTED["Untrusted Public Internet Boundary"]
        FEEDS["Public Read-Only Feeds\n(Chaos ZIPs, BTD, Disclose.io, C2SP CT, security.txt)"]
        TARGETS["Authorized In-Scope Targets\n(HTTP/TLS/DNS/OpenAPI/GraphQL)"]
        FRONT["Opt-In Tier-3 Frontier APIs\n(OpenAI / Anthropic / Gemini / OpenAiCompat)\nHTTPS-Only + SecretRedactor Egress"]
    end

    subgraph HALT["Mandatory Human Disclosure Gate"]
        CVD["Offline Sealed CVD Dossier\n(Merkle v2 + Ed25519 + SARIF 2.1.0)\nHALT: PendingHumanReview (0% Auto-Submit)"]
    end

    HUM -- "lodestone tui / ui (127.0.0.1:8420) / cli" --> CP
    AGT -- "Stdio JSON-RPC 2.0 MCP 2025-11-25" --> CP
    CP --> GK --> CORE
    CORE <--> DB
    CORE --> PRX
    PRX -- "ScopedHttpClient / CONNECT Proxy" --> TARGETS
    GK -- "FeedHttpClient (redirect none)" --> FEEDS
    PRX -- "Proxy-Authorized Subprocess Egress" --> PD
    CORE -- "FIDES Nonce-Fenced Declassified Summary" --> SLM
    CORE -- "Opt-In VoE Gate (allow_remote_tier3=true)" --> FRONT
    CORE <--> SIB
    CORE --> CVD
    CVD -. "Manual Human Review Only" .-> HUM

    classDef actor fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    classDef tcb fill:#064e3b,stroke:#34d399,color:#ecfdf5
    classDef local fill:#1e293b,stroke:#94a3b8,color:#f1f5f9
    classDef untrusted fill:#451a03,stroke:#f59e0b,color:#fef3c7
    classDef halt fill:#3b0764,stroke:#c084fc,color:#faf5ff
    class HUM,AGT actor
    class CP,GK,CORE,PRX,DB tcb
    class PD,SLM,SIB local
    class FEEDS,TARGETS,FRONT untrusted
    class CVD halt
```

| Actor / Boundary | Trust Level | Protocol / Wire Contract | Enforced Failure Mode |
| :--- | :--- | :--- | :--- |
| Human Researcher | Trusted local operator | CLI `argv`, `crossterm` TUI, loopback HTTP + `X-Lodestone-Csrf` | Non-loopback bind & bad `Host`/`Origin` rejected (`403`) |
| AI Agent (MCP Client) | Semi-trusted operator client | Stdio JSON-RPC 2.0 MCP `2025-11-25` (`22 core` / `5 full`) | `-32600` pre-init/batch, `-32602` NUL/depth>64, `mcp_batch` RO-only, ancestor jail |
| Remote Targets & Public Feeds | **100% Untrusted** | `ScopedHttpClient` / `FeedHttpClient` / `ScopeEgressProxy` | `Untrusted<T>` taint, SSRF/IMDS hard-block, `redirect::Policy::none()` |
| Local / Opt-In Frontier LLMs | Advisory-only | `Declassified<SafeHttpSummary>` + CSPRNG nonce fence + `SecretRedactor` | `#[serde(deny_unknown_fields)]`, `allow_llm_override = false` |
| External Bug Bounty Platforms | **Zero Automated Write Path** | Manual human upload from offline `bounty-report-studio` dossier | `ZERO_AUTO_SUBMISSION_ENFORCED = true` |

---

## 2. 9-Crate Pure-Safe-Rust Modular Block Architecture

LODESTONE enforces a **flat star dependency DAG**: all 7 domain crates depend strictly on `lodestone-core` and zero peer domain crates; `lodestone-app` is the sole binary integration layer. Every crate enforces `#![forbid(unsafe_code)]` and zero-panic production clippy (`-D clippy::unwrap_used -D clippy::expect_used -D clippy::panic -D clippy::unreachable`).

```mermaid
flowchart BT
    COR["lodestone-core (10 modules)\ntypes | error | jcs | redact | ifc\nhypothesis | gatekeeper | calibration_dto\nnet_guard | shard"]

    SCP["lodestone-scope (6 modules)\nast (WildcardTrie/BitRadixTrie)\nconnectors (9 + security.txt)\nchaos | diff | exporters | error"]
    VAL["lodestone-valuation (11 modules)\nev | bandit (24x24 Cholesky) | whittle\nrarity | step_planner | knapsack | stopping\ntransfer | competition | eig_policy | e_value"]
    AI["lodestone-ai (9 modules)\nlejepa (SIGReg) | mpc | calibration (VA+CRC)\nsystem_one | features | diff_fingerprint\nbackends | frontier | router"]
    STR["lodestone-store (4 modules)\nactor (WAL OS thread + read pool)\nmigrations (v5, 26 tables + FTS5)\nsync (15-table CRDT) | models"]
    RUN["lodestone-runner (13 modules)\nproxy | gcra | subprocess | stages\nstatic_ct | artifact_diff | excavator\nbaseline | dangling_dns | auth_diff\nfootprint | posture_drift | browser_surface"]
    EVD["lodestone-evidence (9 modules)\noracle (3x+1) | dedup | merkle\nchains (Noisy-OR + Dinic + OAM)\ncollision | blast_radius | shapley_cluster\nsarif | cvd"]
    BRG["lodestone-bridges (7 modules)\ndiscovery | runner | boresight\ncaplock | asmie | lazarus | suite"]

    APP["lodestone-app (Single Binary: lodestone)\nconfig | watchdog | control_plane\ndaemon | tui | ui | mcp | cli | demo"]

    COR --> SCP
    COR --> VAL
    COR --> AI
    COR --> STR
    COR --> RUN
    COR --> EVD
    COR --> BRG

    SCP --> APP
    VAL --> APP
    AI --> APP
    STR --> APP
    RUN --> APP
    EVD --> APP
    BRG --> APP
    COR --> APP

    classDef hub fill:#064e3b,stroke:#34d399,color:#ecfdf5
    classDef lib fill:#1e293b,stroke:#38bdf8,color:#f8fafc
    classDef bin fill:#312e81,stroke:#818cf8,color:#eef2ff
    class COR hub
    class SCP,VAL,AI,STR,RUN,EVD,BRG lib
    class APP bin
```

---

## 3. Behavioral Gatekeeper and FIDES-CaMeL Defense Boundary

Every autonomous proposal and operator steering command passes through the **7 non-overridable fail-closed invariants** of `BehavioralGatekeeper` (`crates/lodestone-core/src/gatekeeper.rs`), reinforced by compile-time FIDES/CaMeL `FidesLabel::join` + `CapabilitySinkPolicy` (`ifc.rs`), SSRF/IMDS hard-blocks (`net_guard.rs`), `ScopeEgressProxy` (`proxy.rs`), and `SecretRedactor` (`redact.rs`).

<div align="center">
  <img src="../assets/diagrams/gatekeeper-cvd-security.svg" alt="LODESTONE 7-Invariant BehavioralGatekeeper, CaMeL/FIDES Taint Lattice, RFC 9110 SSRF Proxy, Blind 3x+1 Oracle and Mandatory PendingHumanReview Halt" width="100%" />
</div>

```mermaid
flowchart TD
    PROP["GatekeeperProposal or SteeringCommand\n(target, action_kind, FidesLabel, SinkKind, cost, shard)"]
    I1{"1. Zero-Auto-Submit Tripwire\nExternalSubmissionAttempt?"}
    I2{"2. FIDES/CaMeL CapabilitySinkPolicy\nConfidentiality == Restricted OR\nIntegrity < Sink Min?"}
    I3{"3. Hard Scope & Policy Gate\nScopeEvaluator + HardBlockedInfra\nscope_distance <= 1 + ShardConfig\nAutomationPolicy + prohibited_classes"}
    I4{"4. TarpitGuard Tripwire\nReverse prompt injection,\nstealth Unicode or Markov tarpit?"}
    I5{"5. Loop & Oscillation Detector\nBounded 4096-key ring:\nA->A->A or A->B->A->B?"}
    I6{"6. Step, Window & Spend Governor\nNaN/Inf/Neg cost OR\nHypothesis/Window/USD cap hit?"}
    I7{"7. Goal-Alignment Guard\nActive target & non-terminal\nhypothesis bound?"}

    ALLOW["GatekeeperVerdict::Allow\n-> ScopedHttpClient / ScopeEgressProxy\n(100%-RRset Pin + SecretRedactor)"]
    DENY["GatekeeperVerdict::DenyFailClosed\n(ZeroAutoSubmissionTripwire / FidesTaintViolation /\nScopeDenied / HardBlockedInfra / ShardMismatch)"]
    REROUTE["GatekeeperVerdict::Reroute / Throttle / Halt\n(RepeatedActionLoop / OscillationLoopDetected /\nTarpitDetected / SpendCapExceeded)"]
    CHAIN["JCS + BLAKE3 Hash-Chained GatekeeperReceipt\n(seq, prev_receipt_blake3, proposal_blake3, verdict, receipt_blake3)\nverify_receipt_chain() constant-time verified"]

    PROP --> I1
    I1 -- "YES (always denied)" --> DENY
    I1 -- "NO" --> I2
    I2 -- "DENY" --> DENY
    I2 -- "ALLOW" --> I3
    I3 -- "DENY" --> DENY
    I3 -- "ALLOW" --> I4
    I4 -- "SUSPECTED" --> REROUTE
    I4 -- "CLEAN" --> I5
    I5 -- "LOOP / OSCILLATION" --> REROUTE
    I5 -- "CLEAR" --> I6
    I6 -- "EXCEEDED / NON-FINITE" --> REROUTE
    I6 -- "WITHIN BUDGET" --> I7
    I7 -- "DRIFT" --> DENY
    I7 -- "ALIGNED" --> ALLOW

    ALLOW --> CHAIN
    DENY --> CHAIN
    REROUTE --> CHAIN

    classDef check fill:#1e293b,stroke:#38bdf8,color:#f8fafc
    classDef allow fill:#064e3b,stroke:#34d399,color:#ecfdf5
    classDef deny fill:#7f1d1d,stroke:#f87171,color:#fef2f2
    classDef reroute fill:#78350f,stroke:#fbbf24,color:#fefce8
    classDef audit fill:#312e81,stroke:#a78bfa,color:#f5f3ff
    class I1,I2,I3,I4,I5,I6,I7 check
    class ALLOW allow
    class DENY deny
    class REROUTE reroute
    class CHAIN audit
```

| FIDES / CaMeL Sink (`SinkKind`) | Required `Integrity` | `Confidentiality::Restricted` | Enforced By |
| :--- | :---: | :---: | :--- |
| `HttpProbeTarget`, `SubprocessArg`, `PolicyExport`, `McpFileWrite` | `Integrity::High` | **DENY** | `CapabilitySinkPolicy::evaluate_sink` |
| `Tier2LlmPrompt`, `CvdDossierLeaf` | `>= Integrity::Declassified` | **DENY** | `CapabilitySinkPolicy` + `declassify_http_response` + CSPRNG nonce fence |
| `FidesLabel::join(a, b)` | `min(a.integrity, b.integrity)` | `max(a.conf, b.conf)` | Monotone lattice — silent taint laundering impossible |

---

## 4. Scope Ingestion, Chaos Streaming Diff and Signed Policy Exports

Zero-key public scope aggregation, conditional Chaos `.zip` streaming diffs, read-only Boresight 2M cold-start seeding (sharing the exact canonical little-endian `64 MiB` `seen_hashes_zblob` format), immediate pre-drain scope revocation, and atomic (`O_CREAT | O_EXCL`) sibling policy exports.

```mermaid
sequenceDiagram
    participant BS as Boresight Archive (Read-Only)
    participant FEED as 9 Scope Connectors + security.txt
    participant CH as Chaos Public Dataset (HTTPS)
    participant AST as CompiledScopeAst (WildcardTrie/BitRadixTrie)
    participant DB as SQLite WAL v5 (LodestoneStore)
    participant EXP as Policy Exporters (O_CREAT|O_EXCL)

    BS->>DB: chaos seed-boresight (SQLITE_OPEN_READ_ONLY, MultiGzDecoder <= 64 MiB)
    Note over BS,DB: Pre-warms canonical LE seen_hashes_zblob with 0 false deltas

    FEED->>AST: Sync programs (BTD, Disclose.io, LocalFixture, 6 read-only platforms, RFC 9116)
    AST->>AST: Exclusions-first compile + PSL reject + CIDR/IMDS overlap check
    AST->>DB: diff_program_catalogs -> insert_delta_events + ScopeSnapshotSwap
    Note over DB: Removed includes, new exclusions, or eligible_for_submission=false -> CancelledScopeRevoked

    CH->>AST: GET index.json (FeedHttpClient, If-None-Match / If-Modified-Since)
    alt 304 Not Modified
        AST-->>DB: Short-circuit (0 bytes downloaded)
    else Changed Program ZIP
        AST->>CH: Validate pinned chaos-data.projectdiscovery.io/*.zip URL
        CH-->>AST: Stream pure-Rust zip+flate2 (25/50 MiB, 512 files, 100x bomb cap)
        AST->>AST: Drop DIRTY_DOT_TOKENS + filter via CompiledScopeAst
        AST->>DB: Diff vs canonical LE seen_hashes_zblob -> emit ChaosSubdomainsChanged
        Note over DB: ETag watermark committed strictly AFTER parse + persist
    end

    DB->>EXP: scope export --program ID --out-dir DIR
    EXP->>EXP: export_caplock_toml (bare apex -> forward_allowlist, RPS >= 1)
    EXP->>EXP: export_lazarus_allow_txt (!apex negation + HMAC-SHA256 allow.sig)
```

---

## 5. Quantitative Valuation, Rarity Exploration and Min-Step Planning

Tier-0 decision math converts raw scope/asset telemetry into explainable, bounded **Expected Net USD per Normalized Pod-Second (`$/ps`)** and **Expected Net Bounty per Step (`VoS`, `$/step`)** with zero `NaN`/`Inf` leaks.

```mermaid
flowchart LR
    OBS["ProgramMetrics + AssetObservables\n+ 21 DeltaEventKinds + PriorArt"]

    EV["EvScorer (ev.rs)\nEV_0 = (V_prog * M_delta * R_surf * P_tech * p_hit) / C_scan\nEmpirical-Bayes payout + tanh M_delta in [1, 7]"]
    WH["WhittleRescanIndex (whittle.rs)\nMate et al. O(1) Collapsing Bandit\nBetaTransitionCounts -> urgency in [1.0, 3.0]"]
    RAR["RarityExplorationEngine (rarity.rs)\n6-Facet Good-Turing/Laplace Surprisal\n+ Dirichlet-Multinomial Novelty\n+ Crowding Neglect -> [1.0, 4.0]"]
    BND["ContextualBandit (bandit.rs)\nDiscounted Beta-Gamma (0.985)\n+ Direct 24x24 Cholesky SPD\n+ Log-USD y_resid + ACI CRDT"]
    VOS["ValuePerStepPlanner (step_planner.rs)\nE[steps] + erfcx Wald/SPRT P(reach)\nVoS = P(reach)*V_net*(1-p_coll) / (E[steps]*c_k)"]
    KNP["LagrangianKnapsackScheduler (knapsack.rs)\n4 Pod Dims (CPU/Net/RAM<=70%/AI) + Prog RPS\n20% Delta | 10% Explore | 70% EV + Spillover"]
    STP["OptimalStoppingTracker (stopping.rs)\nSTADS Good-Turing/Chao1 (128-slot + 256B sketch)\nVoI/dc < tau_stop * lambda_alt -> OptimalStop"]
    DEC["ScheduledBatch + StepPlanDecision\n(ExecuteBestAction | PivotToRarerCorner | OptimalStop)"]

    OBS --> EV
    OBS --> WH
    OBS --> RAR
    EV --> BND
    WH --> BND
    RAR --> BND
    BND --> VOS
    RAR --> VOS
    WH --> VOS
    BND --> KNP
    KNP -- "Complementary-slackness shadow price lambda_alt" --> STP
    STP -- "p_new novelty multiplier + pod_hours_saved" --> VOS
    KNP --> DEC
    VOS --> DEC

    classDef math fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    classDef opt fill:#064e3b,stroke:#34d399,color:#ecfdf5
    classDef out fill:#312e81,stroke:#a78bfa,color:#f5f3ff
    class EV,WH,RAR,BND,VOS math
    class KNP,STP opt
    class DEC out
```

---

## 6. Adaptive 4-Tier AI Decision Architecture

Routine decisions resolve on CPU in microseconds at `$0`; optional local micro-SLMs and opt-in Frontier API-Key LLMs activate strictly under Value-of-Escalation (`VoE`) gating with FIDES nonce fencing, pre-flight secret redaction, and per-tier Brier auto-demotion.

<div align="center">
  <img src="../assets/diagrams/math-ai-sota-pipeline.svg" alt="LODESTONE Quantitative Valuation, Adaptive 4-Tier AI Cascade and Six Non-Overlapping SOTA Frontier Engines" width="100%" />
</div>

```mermaid
flowchart TD
    IN["FeatureVector160 + ActionVector32\n+ Optional Declassified SafeHttpSummary"]

    T0["Tier 0: Deterministic Quantitative Core\nEV_0 + Cholesky Bandit + Whittle + Rarity + VoS + STADS\n(< 1 us, $0, 0 ML weights)"]

    subgraph T1BOX["Tier 1: Pure-Safe-Rust CPU World Model (~10.1 MiB Host RSS, $0)"]
        JEPA["LeJepaWorldModel (109,711 FP32 params)\nE_phi: R^160 -> R^64 | P_theta + P_mask\nM=32 / K=17 Angle-Addition SIGReg\n4-Batch Transposed GEMM + PriorityFenwick + Atomic AdamW"]
        MPC["JepaMpcPlanner (Batched-12)\n3-Head Bootstrapped Ensemble\nQ_mpc = (V_prag + beta * sqrt(IG_epist)) / cost"]
        S1["NativeJepaLayaDecider (4 Heads)\nBool Anomaly | Bool FP/WAF | Choice(8) | Score(0..4)\n+ Optional Loopback HttpLayaSystemOneDecider (/v1/systemone)"]
        CAL["VennAbersCalibrator (W=256 PAVA)\n+ ConformalRiskController (Split CRC + Online PID)\n+ CalibrationScorecard + AutoDemotionGuard"]
    end

    SEL{"AdaptiveTierSelector (VoE Gate)\n(H_norm >= 0.35 OR u_va >= 0.25)\nAND (EV * AccLift > CallCost)\nAND Budget Remaining?"}

    T2["Tier 2: Local Small LLM ($0, Loopback/Subprocess)\nAsmieCliBackend (>= 1 MiB guard, JSON mode)\nOR OpenAiCompatBackend (2B-4B GGUF llama-server)"]

    T3["Tier 3: Opt-In FrontierApiBackend (allow_remote_tier3=true)\nOpenAi | Anthropic | Gemini (skip thought parts) | OpenAiCompatible\nOR Local caplock :8788 Broker (allow_loopback_broker)\nHTTPS-Only + Zeroizing Key + SecretRedactor Egress + 2 MiB Cap"]

    OUT["Strictly Parsed Advisory Decision\n#[serde(deny_unknown_fields)] -> BehavioralGatekeeper\n(NEVER mints OracleProofReceipt or modifies Scope)"]

    IN --> T0 --> JEPA
    JEPA --> MPC --> S1 --> CAL --> SEL
    SEL -- "Local Confident (90%+ fast path)" --> OUT
    SEL -- "Local Uncertain + Tier 2 Available" --> T2 --> OUT
    SEL -- "High-EV Ambiguous + Frontier Opt-In + VoE Positive" --> T3 --> OUT
    CAL -. "BSS < -0.05 or ECE > 0.15: Auto-Demote 0.25" .-> T0

    classDef t0 fill:#1e293b,stroke:#94a3b8,color:#f8fafc
    classDef t1 fill:#064e3b,stroke:#34d399,color:#ecfdf5
    classDef gate fill:#312e81,stroke:#818cf8,color:#eef2ff
    classDef t2 fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    classDef t3 fill:#451a03,stroke:#f59e0b,color:#fef3c7
    class T0 t0
    class JEPA,MPC,S1,CAL t1
    class SEL gate
    class T2,OUT t2
    class T3 t3
```

---

## 7. Adaptive Tier Escalation, Egress Redaction and Conformal PID Loop

End-to-end runtime sequence showing how `AdaptiveTierSelector`, `FrontierApiBackend`, `ConformalRiskController` (Split CRC + Online PID), and `AutoDemotionGuard` cooperate without ever leaking secrets or losing finite-sample calibration under WAF drift.

```mermaid
sequenceDiagram
    participant D as DaemonState
    participant T1 as Tier 1 (LeJEPA + Venn-Abers + CRC)
    participant SEL as AdaptiveTierSelector
    participant RED as SecretRedactor + NonceFence
    participant FR as FrontierApiBackend (Tier 3 Opt-In)
    participant ORC as BlindOracleVerifier (Ground Truth)
    participant SC as CalibrationScorecard + AutoDemotionGuard

    D->>T1: Evaluate FeatureVector160 + Declassified summary
    T1-->>SEL: CalibratedDecision (p_cal, H_norm, u_va, crc_threshold)
    alt Confident OR Low EV OR Budget Exhausted
        SEL-->>D: Resolve locally at Tier 1 ($0, track frontier_usd_saved)
    else Ambiguous AND High-EV VoE > CallCost AND allow_remote_tier3=true
        SEL->>RED: prepare_egress_prompts (strict_redact_egress=true)
        RED->>RED: Scrub JWT/Cookie/AWS/PEM/API keys from system+schema+untrusted
        RED->>FR: HTTPS POST (FeedHttpClient SSRF pin, Zeroizing key, 2 MiB cap)
        FR-->>SEL: Strict #[serde(deny_unknown_fields)] JSON (skip Gemini thought parts)
        SEL->>SEL: Record window_usd_spent + lifetime total_cost_usd
        SEL-->>D: Advisory decision -> BehavioralGatekeeper
    end

    D->>ORC: Execute deterministic Blind 3x+1 replay
    ORC-->>SC: Realized labeled outcome (outcome_positive: bool)
    SC->>SC: Update Venn-Abers PAVA + Split CRC lambda_hat + Online Conformal PID
    SC->>SEL: Update rolling tier Brier (reference_tier1_brier capped at tier1_max_brier)
    alt Tier Brier degrades or ECE > 0.15 (n >= 64)
        SC-->>D: Trigger AutoDemotionGuard (clamp AI weight to 0.25 / demote degraded tier)
    end
```

---

## 8. Smart Auth Footprinting and 4-Lane Parallel Batch Partitioner

Passively classifies captured HTTP/TLS/OpenAPI/GraphQL/HTML/policy observations (`crates/lodestone-runner/src/footprint.rs`) so unauthenticated and hybrid public slices start earning immediately while credentialed, self-signup, and enterprise-provisioned targets partition cleanly across pod workers without wasting RPS on `401`/`302 /login` walls.

```mermaid
flowchart LR
    OBS["TargetFootprintInput (Offline Captured Telemetry)\nStatuses, Headers, Paths, HTML Snippets,\nOpenAPI/GraphQL, TLS mTLS, ProgramPolicy"]

    CLS["TargetFootprintClassifier\n8 AuthSurfaceKinds:\nUnauthenticatedPublic | OptionalAuthHybrid\nSelfServiceRegistration | OAuthSsoFederated\nApiKeyOrBearerToken | ProvisionedTestAccountRequired\nMtlsOrHardwareGated | KycOrPaidGated"]

    MECH["12 DetectedAuthMechanisms + TestAccountRequirement\n0 / 1 / 2 Roles (MultiTenantOrgId -> 2R BOLA/IDOR)\nEmail Rules (+wearehackerone.com, +bugcrowdninja.com)\nSplit unauth_actionable vs auth_gated endpoints"]

    SESS["Non-Secret SessionRegistry\n(steering-state.json 0o600)\navailable_auth_profiles count"]

    PART["BatchLanePartitioner\nEnforces PodProfile max_external_procs\n+ ShardConfig::owns_asset (Fail-Closed)"]

    L1["Lane 1: ImmediateUnauth\nPure-Unauth + OptionalAuthHybrid\npublic fast-slice"]
    L2["Lane 2: ImmediateCredentialed\navailable_auth_profiles >= 1\ndual_role_ready when >= 2 & needed >= 2"]
    L3["Lane 3: SelfServiceAccountQueue\nSorted EV Uplift DESC\nsignup_url_hints + email rule"]
    L4["Lane 4: ProvisionedAccountWaitQueue\nEnterprise SSO / Okta / CF Access / KYC / mTLS\nwasted_auth_wall_probes_avoided tracked"]

    OBS --> CLS --> MECH --> PART
    SESS --> PART
    PART --> L1
    PART --> L2
    PART --> L3
    PART --> L4

    classDef innode fill:#1e293b,stroke:#94a3b8,color:#f8fafc
    classDef cls fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    classDef fast fill:#064e3b,stroke:#34d399,color:#ecfdf5
    classDef queue fill:#78350f,stroke:#fbbf24,color:#fefce8
    class OBS,SESS innode
    class CLS,MECH,PART cls
    class L1,L2 fast
    class L3,L4 queue
```

---

## 9. Passive Discovery, Telemetry and Offline Analysis Pipeline

All child binaries execute with direct `argv` (zero `/bin/sh`), `process_group(0)` + `-pgid` cleanup, `GOMEMLIMIT`/`GOGC` caps, `1 MiB` JSONL line caps, `32 MiB` stdout caps, and mandatory routing through `ScopeEgressProxy` + `DualGcraLimiter`.

```mermaid
flowchart LR
    subgraph PASSIVE["Passive Discovery & Enrichment (Zero Target Noise)"]
        SUB["PassiveSubdomainStage\n(concurrent tokio::join!\nsubfinder + ChaosCliAdapter)"]
        CT["StaticCtMonitor\n(C2SP Static CT Tiles\nArena Trie + X.509/TBS)"]
        DNS["DnsGateStage + AsnMapEnricher\n(100%-RRset Hard-Block Check\n+ Binary Radix ASN Trie)"]
    end

    subgraph EGRESS["Compliance & Rate-Control Boundary"]
        GCRA["DualGcraLimiter + BackoffController\n(Per-Program & Per-Host Quotas\nRFC 9110 Retry-After 1970..=9999)"]
        PRX["ScopeEgressProxy (127.0.0.1:0)\nConstant-Time Zeroizing Auth\nCONNECT Port/Path Guard + 408 Deadline"]
    end

    subgraph ANALYZE["Offline & Telemetry Analyzers (lodestone-runner)"]
        TEL["TelemetryIngestStage\n(httpx-before-tlsx + u16 bounds\n+ FIFO/TOCTOU-safe TemplateIndex)"]
        ART["ArtifactDiffEngine\n(DNF OpenAPI v1->v2 Diff\n+ Balanced GraphQL Schema Diff)"]
        EXC["PassiveExcavator\n(Split Aho-Corasick + JS/Sourcemap\nRoutes, Buckets, Redacted Secrets)"]
        BAS["BaselineCalibrator\n(Zero-Alloc tag_skeleton_simhash64\n+ JSON Key-Tree Soft-404 Suppression)"]
        DNG["DanglingRecordAnalyzer\n(Multi-Hop CNAME, Provider TXT\n& Deny-All CAA Takeover Audit)"]
        AUT["AuthResponseDiffer\n(Authorized Multi-Role BOLA/IDOR\nOwner Canary + Schema Jaccard)"]
    end

    SUB --> DNS
    CT --> DNS
    DNS --> GCRA --> PRX --> TEL
    TEL --> ART
    TEL --> EXC
    TEL --> BAS
    DNS --> DNG
    BAS --> AUT

    classDef pass fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    classDef guard fill:#7f1d1d,stroke:#f87171,color:#fef2f2
    classDef anal fill:#064e3b,stroke:#34d399,color:#ecfdf5
    class SUB,CT,DNS pass
    class GCRA,PRX guard
    class TEL,ART,EXC,BAS,DNG,AUT anal
```

---

## 10. Prior-Art Duplicate Collision Avoidance and 4 Non-Colliding Pivots

Detects prior-art collisions before wasting oracle or human-triage cycles (`crates/lodestone-evidence/src/collision.rs`), rejects cosmetic duplicates explicitly, and synthesizes genuinely distinct, gatekeeper- and oracle-gated research pivots.

```mermaid
flowchart TD
    CAND["Candidate Finding or Hypothesis\n(Endpoint, CWE, Component, Root Cause, Optional R^64 Latent)"]
    CORP["Prior-Art Corpus (PriorArtRecord)\nBoresight H1 Reports | CVE/NVD/GHSA\nLocal SQLite Findings | Vendor Advisories"]

    SCORE["5-Axis Bounded Similarity Engine\n1. Parameterized Endpoint Jaccard (/users/{param}/orders)\n2. CWE Exact (1.0) / Family (0.60) Affinity\n3. Component / Stack Overlap\n4. Corpus-IDF Root-Cause Jaccard\n5. Bounded LeJEPA R^64 Cosine Similarity"]

    VERD{"CollisionVerdict\ncollision_prob in [0, 1]"}
    CLR["Clear (< 0.35)\nProceed to Blind 3x+1 Oracle"]
    PIV["PartialOverlap (0.35..0.70) OR\nHighCollisionDuplicate (>= 0.70)\nRun propose_non_colliding_pivots()"]

    S1["1. BoresightLateral\nCorrelated distinct CWE on same stack\n(Re-verified non-colliding vs corpus)"]
    S2["2. IronforgeAuthzDrift\nWhite-box SBM/v1 distinct\nunguarded sibling endpoints"]
    S3["3. ChainGraphComposition\nLive BayesianRiskPropagator +\nChokePointMinCutAnalyzer distinct choke point"]
    S4["4. MetamorphNoveltyGate\nFilter cosmetic rewrites ->\nRejectedCosmeticDuplicate"]

    OUT["Accepted NonCollidingPivot\nexpected_collision_prob_after_pivot < collision_prob\nDistinct root_cause_fingerprint\nrequires_gatekeeper_approval = true\nrequires_oracle_verification = true\nauto_submit_prohibited = true"]

    CAND --> SCORE
    CORP --> SCORE
    SCORE --> VERD
    VERD -- "Clear" --> CLR
    VERD -- "Overlap / Duplicate" --> PIV
    PIV --> S1
    PIV --> S2
    PIV --> S3
    PIV --> S4
    S1 --> OUT
    S2 --> OUT
    S3 --> OUT
    S4 --> OUT

    classDef innode fill:#1e293b,stroke:#94a3b8,color:#f8fafc
    classDef proc fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    classDef ok fill:#064e3b,stroke:#34d399,color:#ecfdf5
    classDef warn fill:#78350f,stroke:#fbbf24,color:#fefce8
    classDef out fill:#312e81,stroke:#a78bfa,color:#f5f3ff
    class CAND,CORP innode
    class SCORE,S1,S2,S3,S4 proc
    class CLR ok
    class VERD,PIV warn
    class OUT out
```

---

## 11. Evidence Integrity, Bayesian Min-Cut Risk and Zero-Auto-Submit CVD

Every corroborated finding must earn an anti-forgery `OracleProofReceipt`, pass through verdict-stripped `BlindCritic` and OOM-safe `FindingStormBreaker`, fuse into `ChainGraph` (`BayesianRiskPropagator` + `ChokePointMinCutAnalyzer` + OWASP OAM), seal under RFC 6962 Merkle v2 + Ed25519 `verify_strict`, and halt strictly at `FindingStatus::PendingHumanReview`.

```mermaid
flowchart LR
    HIT["Candidate Signal"]
    ORC["BlindOracleVerifier (oracle.rs)\n3..=10 Strict-Majority Positive Replays\n+ 1x Negative-Control Rejected\n+ Host/Smuggling Header Reject\n-> Anti-Forgery OracleProofReceipt"]
    CRT["BlindCritic + FindingStormBreaker\nVerdict-Stripped CWE Rubric\nCap 50/host & 25/program+rule\n(OOM-Safe, Zero Capped Insert)"]

    subgraph GRAPH["Cross-Layer ChainGraph (chains.rs)"]
        DIJ["Pareto-Hop Capability-Automaton Dijkstra\n17 CapabilityTags + PSL/SaaS Org Boundary\n+ O(F) Org Hubs (ASM + SAST + IaC + CVE)"]
        BAY["BayesianRiskPropagator\nNoisy-OR Exact DAG / Knaster-Tarski Cyclic\nKEV 0.85 Floor + EPSS + Oracle Ratio"]
        CUT["ChokePointMinCutAnalyzer\nVertex-Split Iterative Dinic Max-Flow/Min-Cut\nCounterfactual Delta R(v) + ROI -> RemediationCutPlan"]
        OAM["OWASP OAM Export\n13 OamEntityKinds / 14 OamRelations\nlodestone.oam-graph/v1"]
    end

    SEAL["Cryptographic Evidence Sealing (merkle.rs)\nDirect RFC 8785 JcsSerializer\nRFC 6962 Merkle v2 (BLAKE3 + SHA-256)\n+ Ed25519 verify_strict (pinned_pubkey_verified)"]
    SAR["OASIS SARIF 2.1.0 (sarif.rs)\nSecretRedactor + shell_single_quote\nReal 6-Variant FindingStatus"]
    BRS["CvdHandoffPipeline (cvd.rs)\nOffline bounty-report-studio (env_clear)\nimport-sarif -> redact -> lint --strict\n-> manifest -> verify -> render --strict-redact"]
    HALT["TERMINAL HALT\nFindingStatus::PendingHumanReview\nZERO_AUTO_SUBMISSION_ENFORCED = true"]

    HIT --> ORC --> CRT --> DIJ
    DIJ --> BAY --> CUT
    DIJ --> OAM
    CRT --> SEAL
    CUT --> SAR
    SEAL --> SAR --> BRS --> HALT

    classDef ver fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    classDef grf fill:#064e3b,stroke:#34d399,color:#ecfdf5
    classDef seal fill:#312e81,stroke:#a78bfa,color:#f5f3ff
    classDef halt fill:#3b0764,stroke:#c084fc,color:#faf5ff
    class HIT,ORC,CRT ver
    class DIJ,BAY,CUT,OAM grf
    class SEAL,SAR,BRS seal
    class HALT halt
```

---

## 12. SQLite WAL v5 Schema and 15-Table ACI CRDT Sync Entities

`lodestone-store` runs a dedicated OS-thread single-writer WAL connection (`CURRENT_SCHEMA_VERSION = 5`, `62/62` `EXPLAIN QUERY PLAN`-verified covering indexes, `wal_autocheckpoint = 4096`) + `spawn_blocking` read-only pool (`query_only = ON`). Entities tagged `CRDT` participate in `15`-table atomic MVCC RFC 6962 Merkle v2 + Ed25519 sync (`lodestone.sync-delta/v1`, compact base64 `serde_bytes_b64`).

```mermaid
erDiagram
    PROGRAMS ||--o{ ASSETS : "owns (CRDT)"
    PROGRAMS ||--o{ SCOPE_SNAPSHOTS : "versions"
    PROGRAMS ||--o{ DELTA_EVENTS : "emits"
    PROGRAMS ||--o{ WORK_UNITS : "schedules"
    PROGRAMS ||--o{ FINDINGS : "records (CRDT)"
    PROGRAMS ||--o{ HYPOTHESES : "tracks (CRDT)"
    PROGRAMS ||--o{ GRAPH_NODES : "indexes (CRDT)"
    PROGRAMS ||--o| CHAOS_PROGRAM_STATE : "watermarks (CRDT)"
    ASSETS ||--o{ ASSET_SNAPSHOTS : "observes (CRDT)"
    ASSETS ||--o{ STAGE_WATERMARKS : "checkpoints (CRDT)"
    HYPOTHESES ||--o{ HYPOTHESIS_EDGES : "chains (CRDT)"
    GRAPH_NODES ||--o{ GRAPH_EDGES : "links (CRDT)"

    PROGRAMS {
        TEXT program_id PK "CRDT LWW"
        TEXT platform "9 platforms"
        INTEGER active "0 or 1"
        TEXT scope_blake3 "JCS digest"
        INTEGER sync_seq "monotonic"
    }
    ASSETS {
        TEXT asset_id PK "CRDT MIN(asset_id)"
        TEXT program_id FK
        TEXT canonical_value UK
        TEXT asset_kind "9 AssetKinds"
        INTEGER scope_distance "0 or 1"
        INTEGER sync_seq
    }
    WORK_UNITS {
        TEXT work_id PK "Local Fenced Lease"
        TEXT program_id FK
        TEXT asset_id
        TEXT stage "8 Stages"
        REAL priority_score "EV $/ps"
        TEXT status "8 WorkUnitStatus"
        INTEGER attempt_count "fenced (worker,attempt)"
        TEXT leased_by
        INTEGER lease_expires_at
    }
    FINDINGS {
        TEXT finding_key PK "CRDT Product Lattice"
        TEXT program_id FK
        TEXT severity "5 levels"
        TEXT status "Halt PendingHumanReview"
        TEXT evidence_json "redacted + receipt"
        INTEGER sync_seq
    }
    HYPOTHESES {
        TEXT hypothesis_id PK "CRDT FSM"
        TEXT program_id FK
        TEXT state "7 HypothesisStates"
        REAL log_odds "clamped [-8,8]"
        INTEGER probe_budget_remaining
        INTEGER sync_seq
    }
    GRAPH_NODES {
        TEXT node_id PK "CRDT MIN(node_id)"
        TEXT program_id FK
        TEXT kind "13 OamEntityKinds"
        TEXT canonical_key
        INTEGER sync_seq
    }
    GRAPH_EDGES {
        TEXT src_node_id PK "CRDT Union"
        TEXT dst_node_id PK
        TEXT relation PK "14 OamRelations"
        INTEGER weight_millis
        INTEGER sync_seq
    }
    CHAOS_PROGRAM_STATE {
        TEXT program_id PK "CRDT G-Set Union"
        TEXT etag "post-parse commit"
        BLOB seen_hashes_zblob "LE gzip base64 <=64MiB"
        INTEGER sync_seq
    }
    BANDIT_SHARD_STATS {
        TEXT bandit_key PK "CRDT Additive"
        TEXT source_shard PK
        INTEGER pulls
        REAL reward_sum
        INTEGER sync_seq
    }
    JEPA_CHECKPOINTS {
        TEXT checkpoint_id PK "CRDT LWW"
        INTEGER step_count
        INTEGER crc32 "LDSTJEPA verified"
        BLOB weights_zblob "base64"
        INTEGER sync_seq
    }
```

*Additional tables in the 26-table Schema v5: `schema_migrations`, `sync_sequence`, `artifact_snapshots` (CRDT), `stack_cwe_priors` (CRDT), `latent_prototypes` (CRDT), `calibration_telemetry`, `bandit_state`, `audit_log`, `sync_cursors`, plus FTS5 BM25 search tables `lodestone_search_fts_map` and `lodestone_search_fts`.*

---

## 13. Work-Unit Lease-Steering and Finding Verification Lifecycles

Both state machines enforce **immutable terminal states** (`CancelledScopeRevoked`, `Completed`, `PendingHumanReview`) and fenced transitions (`(worker_id, attempt_count)` on `work_units`, `OracleProofReceipt` anti-forgery `TryFrom` on `FindingStatus`).

```mermaid
stateDiagram-v2
    state "Work-Unit Lease & Steering FSM (work_units)" as WU {
        [*] --> Queued
        Queued --> Leased : lease_next_work_unit
        Leased --> Running : heartbeat_start
        Leased --> FailedRetryable : lease_expired_attempt_lt_max
        Leased --> FailedPermanent : lease_expired_attempt_ge_max
        Running --> Completed : complete_work_unit_fenced
        Running --> PausedBackoff : backoff_429_503_or_preempt_refund
        Running --> FailedRetryable : fail_retryable_fenced
        Running --> FailedPermanent : fail_max_attempts_3
        PausedBackoff --> Queued : resume_at_due_or_UnstickProgram
        FailedRetryable --> Queued : retry_requeue
        FailedPermanent --> Queued : Steering_UnstickProgram_requeue
        Queued --> CancelledScopeRevoked : scope_revoked_immutable
        Leased --> CancelledScopeRevoked : scope_revoked_immutable
        Running --> CancelledScopeRevoked : scope_revoked_immutable
        Completed --> [*]
        CancelledScopeRevoked --> [*]
    }

    state "Finding Verification & CVD FSM (FindingStatus)" as FN {
        [*] --> Candidate
        Candidate --> Corroborated : BlindOracle_3x1_OracleProofReceipt
        Candidate --> TransientOrFalsePositive : replay_failed_or_neg_control_hit
        Candidate --> SuppressedNoise : FindingStormBreaker_or_soft404
        Corroborated --> DisputedNeedsHumanReview : BlindCritic_disagreement
        Corroborated --> PendingHumanReview : MerkleV2_Ed25519_BountyStudio_Offline
        DisputedNeedsHumanReview --> PendingHumanReview : Human_Triage_Confirmation
        PendingHumanReview --> [*] : HARD_HALT_ZERO_AUTO_SUBMIT
        TransientOrFalsePositive --> [*]
        SuppressedNoise --> [*]
    }
```

---

## 14. Unified Dual Control Plane: CLI TUI, Web Console, CLI and 27-Tool MCP

ONE shared `ControlPlaneSnapshot` (including additive `frontiers: FrontiersSnapshot` covering all 6 SOTA Frontier engines) + `AlertEngine` (`9` alert kinds) + `SteeringController` (`10` Gatekeeper-audited `SteeringAction`s persisted in `0o600` `steering-state.json`) + `SessionRegistry` powers all 4 operator/agent interfaces identically.

<div align="center">
  <img src="../assets/diagrams/control-plane-ecosystem.svg" alt="LODESTONE Unified Dual Control Plane and 16 ProjectDiscovery + 11 Sibling Suite Matrix" width="100%" />
</div>

```mermaid
flowchart TB
    subgraph INTERFACES["4 Synchronized Operator & Agent Surfaces"]
        TUI["Terminal TUI: lodestone tui\ncrossterm 0.29 | DEC 2026 Flicker-Free | <10 ms PTY\n--once / --plain | CWE-150 | Loopback --attach + Auto-CSRF"]
        WEB["Loopback Web Console: lodestone ui\n127.0.0.1:8420 | 59.3 KB (< 60 KB) Zero-CDN 6 Tabs\nZero innerHTML | 16 Routes (+ SVG Ego Graph) | 0o600 CSRF"]
        CLI["CLI Subcommands: lodestone (29 Top-Level / 49 Leaves)\nsearch | ingest-har | race | drift | blast-radius | policy-matrix\nfindings cluster | scorecard --fdr | steer (10) | --trace-jsonl"]
        MCP["Stdio MCP 2025-11-25: lodestone mcp\n22 Core Read-Only + 5 Full-Only = 27 Tools\nstate_search | chain_ego | mcp_batch | LEANE Compact & max_tokens"]
    end

    subgraph CP["Unified Control Plane (crates/lodestone-app/src/control_plane.rs)"]
        SNAP["ControlPlaneSnapshot + FrontiersSnapshot\nMeta | Watchdog | Alerts | Live Activity | Programs | Rankings\nAuthLanes | Hypotheses/Collisions | Findings | Gatekeeper\nRace | PostureDrift | BlastRadius | EigPolicy | Shapley | e-BH/CUSUM"]
        ALR["AlertEngine (9 AlertKinds)\nFindingPendingHumanReview | StuckProgram\nWafBackoffStorm | GatekeeperTripwire (incl. Loops/Budget)\nHighEvTestAccountNeeded | CollisionPivotAvailable\nPodMemoryPressure | AiAutoDemoted | DependencyDegraded"]
        STR["SteeringController (10 SteeringActions)\nPause | Resume | Boost | Unstick | SetRpsCap\nSetFocusMode | MuteAsset | MarkTestAccountsProvisioned\nForceNonCollidingPivot | EmergencyHalt"]
        SES["Non-Secret SessionRegistry\nRole Count (0/1/2) & Expiry Metadata\n0o600 steering-state.json (0 Tokens on Disk)"]
    end

    GK["BehavioralGatekeeper\n(7 Fail-Closed Invariants -> BLAKE3 GatekeeperReceipt)"]
    DMN["DaemonState + SQLite WAL v5 + SSE /api/events\n(BroadcastChannel + Semaphore 16 Cap, Unified Security Headers, 64 KiB Body Limit)"]

    TUI -- "Local Daemon OR Loopback HTTP + CSRF" --> SNAP
    TUI -- "Hotkeys p/u/f/b/a/v/s/x" --> STR
    WEB -- "GET /api/control-plane, /api/alerts, /api/frontiers, /api/graph/ego" --> SNAP
    WEB -- "POST /api/steer (CSRF + Host + Origin)" --> STR
    CLI --> SNAP
    CLI --> STR
    MCP -- "22 Core Read-Only Tools (incl. FTS5, Ego Graph & 5 Frontiers)" --> SNAP
    MCP -- "steer_program + 4 Local Write Tools (full profile)" --> STR

    ALR --> SNAP
    SES --> SNAP
    STR --> GK --> DMN
    DMN --> SNAP
    DMN --> ALR
    STR --> SES

    classDef ui fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    classDef cp fill:#312e81,stroke:#818cf8,color:#eef2ff
    classDef gk fill:#7f1d1d,stroke:#f87171,color:#fef2f2
    classDef core fill:#064e3b,stroke:#34d399,color:#ecfdf5
    class TUI,WEB,CLI,MCP ui
    class SNAP,ALR,STR,SES cp
    class GK gk
    class DMN core
```

---

## 15. External Ecosystem Interop Matrix: 17 Recon Binaries and 11-Tool Sibling Suite

LODESTONE runs 100% standalone and gracefully degrades when optional binaries or any of the **11 optional public sibling security suite tools** under `LODESTONE_SUITE_ROOT` (`default_suite_root()`) are absent—enforcing a strict **Zero-Overlap Delegation Contract** (LODESTONE never rebuilds functionality exclusively owned by a sibling tool) and reporting exact non-destructive remediation hints via `lodestone doctor` (`EcosystemRegistry::doctor()` concurrent `tokio::join!`).

```mermaid
flowchart LR
    CORE["LODESTONE\nEcosystemRegistry::doctor()\n+ BinaryRegistry\n(Zero-Overlap Delegation)"]

    subgraph RECON["16 ProjectDiscovery OSS CLIs + massdns (Scoped Subprocess)"]
        PD1["Passive & DNS (6)\nsubfinder | chaos | dnsx\nasnmap | shuffledns | massdns"]
        PD2["HTTP, TLS, Crawl & Ports (6)\nhttpx | tlsx | katana\nnaabu | cdncheck | urlfinder"]
        PD3["Templates, Permute & Intel (5)\nnuclei | interactsh-client\nalterx | cvemap | mapcidr"]
    end

    subgraph SUITE["11 Public Optional Sibling Suite Tools (LODESTONE_SUITE_ROOT)"]
        S_GOV["Governance & Containment (4)\ncaplock (:8788 proxy + caplock.toml)\nL.A.Z.A.R.U.S. (allow.txt + HMAC allow.sig)\ncaisson (C7 Wasm) | bulkhead (--ebpf-mode userspace)"]
        S_INT["Threat Intel & Correlation (3)\nboresight (SQLITE_OPEN_READ_ONLY + 2M LE seeder)\nironforge (SBM/v1 Datalog AuthZ-drift)\nshearwall (attack-sim kill-graph + suite export)"]
        S_AI["Local Micro-SLM Runtimes (2)\nasmie (asmie-cli JSON, >= 1 MiB guard)\nL.A.Z.A.R.U.S.-GYM (GGUF >= 50 MiB + llama-server)"]
        S_CVD["Offline Disclosure & Novelty (2)\nbounty-report-studio (6-step env_clear CVD)\nmetamorph (offline validate & export ONLY)"]
    end

    CORE -- "Direct argv + ScopeEgressProxy + GOMEMLIMIT + 1 MiB line cap" --> PD1
    CORE -- "Direct argv + ScopeEgressProxy + process_group(0)" --> PD2
    CORE -- "Bounded template micro-bundles + Dual GCRA" --> PD3

    CORE -- "Atomic O_CREAT|O_EXCL policies + loopback :8788" --> S_GOV
    CORE -- "Read-only SQLite + JSON stdout -> ChainGraph" --> S_INT
    CORE -- "FIDES Nonce-Fenced Declassified JSON" --> S_AI
    CORE -- "SARIF 2.1.0 + env_clear() -> PendingHumanReview" --> S_CVD

    classDef core fill:#064e3b,stroke:#34d399,color:#ecfdf5
    classDef pd fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    classDef sib fill:#1e293b,stroke:#a78bfa,color:#f8fafc
    class CORE core
    class PD1,PD2,PD3 pd
    class S_GOV,S_INT,S_AI,S_CVD sib
```

| # | Sibling Tool | Exclusive Domain Ownership | Strict Delegation Contract (Zero Rebuild in LODESTONE) |
| :-: | :--- | :--- | :--- |
| 1 | **`asmie`** (`v0.5.0`) | Quantized GGUF/SafeTensors/BitNet CPU/MCU LLM inference, TurboQuant KV, XGrammar bitset | Delegate local Tier-2 SLM decoding via `AsmieBridge` / `AsmieCliBackend`; never build GGUF runtimes |
| 2 | **`boresight`** (`v0.7.0`) | Offline CTI KB & 5-lens deck (15.3k H1 reports, 10k lateral refs, 6.3k CVEs/KEV/EPSS, 2M Chaos pack) | Read-only `BoresightBridge` + `BoresightChaosSeeder` (`SQLITE_OPEN_READ_ONLY`); never embed large static CTI corpora |
| 3 | **`bounty-report-studio`** (`v1.4.0`) | Disclosure authoring, 12 program adapters, FIRST CVSS v3.1/v4.0 MacroVector, burn-in redaction, MD/PDF | Emit SARIF 2.1.0 + Merkle bundle & delegate via `CvdHandoffPipeline` (`env_clear()`, halt `PendingHumanReview`) |
| 4 | **`bulkhead`** (`v0.5.0`) | Live Linux host eBPF intrusion containment (`bulkheadd`), kernel Airlock Dinic min-cut, `/proc` RAM-KEV | Delegate host containment via `BulkheadBridge` (`--ebpf-mode userspace` default); never build kernel eBPF agents |
| 5 | **`caisson`** (`v0.2.0`) | LangSec boundary-guard compiler forging signed zero-import Wasm MVP `.bee` shields & C7 declassifiers | Delegate Wasm declassifier forging/verification via `CaissonBridge`; never embed LangSec/`wasmi` compilers |
| 6 | **`caplock`** (`v0.5.0`) | Cross-OS L7 capability mesh & keyless LLM/MCP proxy (`:8788`), FROST `IntentSeal/v1`, Biscuit `CapToken` | Export `caplock.toml` via `lodestone-scope` & broker Tier-2/3 via `CaplockBridge`; never rebuild token/FROST meshes |
| 7 | **`ironforge`** (`v0.5.0`) | Pre-deploy white-box source control plane: polyglot Datalog `SBM/v1` AuthZ-drift, CycloneDX/SPDX SBOM | Delegate authorized `AssetKind::SourceRepo` scans via `IronforgeBridge` & ingest `IronforgeSinkSignal`s |
| 8 | **`L.A.Z.A.R.U.S.`** (`v5.17.0`) | Interactive fail-closed lab/CTF/embedded/IoT/CoAP/USB-serial assessment harness | Export `allow.txt` + HMAC `allow.sig` via `lodestone-scope` / `LazarusBridge`; never build interactive exploit harnesses |
| 9 | **`L.A.Z.A.R.U.S.-GYM`** (`v0.5.0`) | Offline SFT/DPO/GRPO/RLVR fine-tuning, imatrix GGUF quantization (2B–35B), NightBench evals | Read-only weight & `llama-server` discovery via `LazarusGymModelDiscovery`; never build fine-tuning pipelines |
| 10 | **`metamorph`** (`v3.4.0`) | 9-stage zero-day dossier methodology, 16-gate strict CVE 5.1 / CVSS 4.0 validator & exporter | Strictly offline `validate --strict` & `export` via `MetamorphBridge` (forbid `pow`/`trap-bypass`/`stealth`/`trap`/`exposure`) |
| 11 | **`shearwall`** (`v0.2.0`) | Silicon-to-Supercluster `T0..T5` hardening KB (312 controls/55 regulations), Conflict-DAG, IaC `attack-sim` | Export/ingest suite policies & IaC kill-edges via `ShearwallBridge`; never embed OS/K8s hardening KBs |

---

## 16. End-to-End Autonomous Cycle Heartbeat

Single deterministic tick of `DaemonState::run_single_cycle()` demonstrating cgroup watchdog gating, periodic scope/Chaos sync, quantitative + adaptive AI prioritization, 7-invariant Gatekeeper approval, Blind `3x+1` verification, and human-review halting.

```mermaid
sequenceDiagram
    participant WD as Cgroup v2/v1 Watchdog
    participant DMN as DaemonState Cycle
    participant VAL as Tier-0/1/2/3 Decision Core
    participant GK as BehavioralGatekeeper
    participant RUN as Runner + ScopeEgressProxy
    participant EVD as Oracle + Collision + ChainGraph
    participant DB as SQLite WAL v5 + SSE UI/TUI

    WD->>DMN: Poll RAM pressure (<75% Normal | 75% Throttle | 85% WAL Truncate | 92% Preempt)
    alt RAM >= 92% Critical
        WD->>RUN: Preempt lowest-EV child (SIGTERM -> 5s -> SIGKILL)
        WD->>DB: preempt_work_unit (refund attempt_count)
    else Normal / Throttled
        DMN->>DB: Periodic scope & Chaos sync (sync_interval_secs) + claim fenced lease
        DMN->>VAL: Rank via EV_0 + Whittle + Rarity + ValuePerStep + LeJEPA/CRC + Auth Lanes
        VAL-->>DMN: Top candidate proposal + StepPlanDecision
        DMN->>GK: evaluate_gatekeeper_proposal (7 invariants)
        GK-->>DB: Append BLAKE3 hash-chained GatekeeperReceipt
        alt GatekeeperVerdict::Allow
            DMN->>RUN: Execute bounded passive/scoped stage via ScopeEgressProxy
            RUN-->>EVD: Candidate signal (declassified + soft-404 filtered)
            EVD->>EVD: CollisionAvoidanceEngine (check prior art / propose pivots)
            EVD->>EVD: BlindOracleVerifier (3x+1) + BlindCritic + Bayesian/Dinic ChainGraph
            EVD->>DB: Persist Merkle v2 + Ed25519 bundle (HALT: PendingHumanReview)
            DMN->>DB: complete_work_unit_fenced + update Bandit/CRC/Whittle + emit SSE alert
        else Denied / Rerouted / Throttled
            DMN->>DB: Apply backoff / pivot / alert without touching target
        end
    end
```

---

## 17. Small-Pod 2-4-8 GB and Multi-Pod ACI CRDT Fleet Topology

Horizontal scale-out across inexpensive rented Linux pods requires **zero Redis, zero PostgreSQL, and zero Kafka**: Lamping & Veach Jump Consistent Hashing (`ShardConfig`) partitions ownership deterministically while signed `lodestone.sync-delta/v1` snapshots reconcile all 15 CRDT tables over simple SCP/rsync/object storage.

<div align="center">
  <img src="../assets/diagrams/small-pod-benchmarks.svg" alt="LODESTONE 2 GB Small-Pod Resource Envelope and Verified Sub-Millisecond Pure-Safe-Rust Latencies" width="100%" />
</div>

```mermaid
flowchart LR
    JCH["ShardConfig Jump Consistent Hash\nBLAKE3(program_id || 0x00 || asset) mod N\n(Zero Coordinator / Zero Broker)"]

    subgraph POD0["Pod 0: 2 GB / 4 GB / 8 GB Hardened Container"]
        C0["Non-Root UID 10001 + tini PID-1\nread_only: true | cap_drop: ALL\nno-new-privileges: true"]
        B0["Single Binary lodestone\nTier 0+1 CPU (~10.1 MiB RSS)\n1s Cgroup Watchdog (75/85/92%)"]
        D0["SQLite WAL v5 (26 Tables + FTS5)\nwal_autocheckpoint=4096 & >32 MiB TRUNCATE"]
        U0["127.0.0.1:8420 UI / tui --attach\n+ Stdio MCP 2025-11-25"]
        C0 --- B0 --- D0
        B0 --- U0
    end

    subgraph SYNC["Brokerless Asynchronous Fleet Transport (SCP / rsync / S3)"]
        BND["lodestone.sync-delta/v1\n15-Table Atomic MVCC Snapshot\nGzipped RFC 8785 JCS JSONL (base64 blobs <= 64 MiB)\nRFC 6962 Merkle v2 (BLAKE3+SHA256)\n+ Ed25519 verify_strict (SYNC_DELTA_SIG_DOMAIN)"]
    end

    subgraph POD1["Pod 1: Peer Shard (--shard-index 1 --shard-total N)"]
        V1["DeltaBundleImporter\nverify_strict + Merkle v2 Check"]
        M1["Atomic BEGIN IMMEDIATE ACI CRDT Merge\nMIN(asset_id/node_id) | Product Lattice\nChaos G-Set | Additive Bandit Stats"]
        D1["SQLite WAL v5 (Converged State)\nOrder-Independent Across All Permutations"]
        V1 --> M1 --> D1
    end

    JCH -- "Shard 0 Assets" --> B0
    JCH -- "Shard 1..N-1 Assets" --> V1
    D0 -- "sync export --since C0" --> BND
    BND -- "sync import --pubkey HEX" --> V1

    classDef jch fill:#312e81,stroke:#818cf8,color:#eef2ff
    classDef pod fill:#064e3b,stroke:#34d399,color:#ecfdf5
    classDef sync fill:#451a03,stroke:#f59e0b,color:#fef3c7
    class JCH jch
    class C0,B0,D0,U0,V1,M1,D1 pod
    class BND sync
```

| Pod Profile (`PodProfile::budget()`) | RAM Ceiling | External Procs | Go `GOMEMLIMIT` / `GOGC` | Global RPS | SQLite Cache / `mmap` / Readers | Chaos `.zip` Cap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Small2Gb` (`deploy/pod-2gb.toml`) | `2048 MiB` | `1` (heavy mutex) | `700 MiB` / `50` | `10.0` | `-4000 KiB` / `0` / `2` | `25 MiB` |
| `Standard4Gb` (`deploy/pod-4gb.toml`) | `4096 MiB` | `2` (heavy mutex) | `1100 MiB` / `60` | `25.0` | `-8000 KiB` / `16 MiB` / `2` | `50 MiB` |
| `Performance8Gb` (`deploy/pod-8gb.toml`) | `8192 MiB` | `3` (parallel) | `1800 MiB` / `75` | `50.0` | `-8000 KiB` / `16 MiB` / `4` | `50 MiB` |

---

## 18. Frontier 1 and 6: Hawkes-Weibull Duplicate-Race, SLA Liquidity and Anytime-Valid e-Processes

**Frontier 1 (`lodestone-valuation::competition`)** models hunter crowd bursts via a sub-critical Hawkes process (`alpha / beta <= 0.95`), integrates coupled Weibull-Hawkes survival with singularity-free adaptive 8-point Gauss-Legendre quadrature (`< 1e-10` accuracy), and detects slow/zombie programs via conjugate Gamma-Exponential right-censored SLA posteriors. **Frontier 6 (`lodestone-valuation::e_value`)** applies Ville's Inequality to Online-Newton-Step (ONS) betting-score test martingales, Wang-Ramdas fleet e-BH FDR control (valid under arbitrary unknown correlation), and Page's e-CUSUM change-point detector for passive target compliance stress.

```mermaid
flowchart LR
    subgraph F1["Frontier 1: First-Mover Race & SLA Liquidity (competition.rs)"]
        EVT["Crowd Burst Events (sync_scopes ONLY)\nProgramLaunch | ScopeExpansion\nChaosBroadcast | PublicDisclosure"]
        HWK["Sub-Critical Hawkes Kernel (O(1))\nalpha / beta <= 0.95 | Inverse Rarity Damp\nAdaptive GL8 Weibull-Hawkes Quadrature\nP_first_mover, Half-Life, Urgency [1.0, 3.5]"]
        SLA["Empirical-Bayes Gamma-Exponential SLA\nRight-Censored Stale Queue Age\nL_sla(p) = exp(-r * E[T_pay]) * p_resp\nActive | SlowSlaDegraded | ZombieUnresponsive"]
        EVT --> HWK
        SLA --> RACEOUT["Race + Liquidity Valuation\nlodestone race / MCP competition_race\n+ EvScorer / ValuePerStep Hook"]
        HWK --> RACEOUT
    end

    subgraph F6["Frontier 6: Safe Anytime-Valid e-Processes (e_value.rs)"]
        OBS["Bounded Probe Evidence X_t in [0, 1]\n(Adaptive Peeking & Preemption Immune)"]
        ONS["Dual ONS Betting Martingale (HypothesisEProcess)\nH_1 Wealth: E_t >= 1/alpha -> AwaitingOracle (3x+1)\nDual Futility Ville Bound -> FutilityPrune"]
        EBH["Wang-Ramdas FleetEbhController\nStopping-Time E_t (E_H0[E_t] <= 1)\nUnprobed = 1.0 | Refuted = 0.0\nFdrCertificate (FDR <= alpha under ANY corr)"]
        CUSUM["Page e-CUSUM ComplianceStressMartingale\nPassive 429 / 5xx / Latency Per Origin\ncusum_log_e >= 0 + Clean ONS Reset\n-> BehavioralGatekeeper Throttle Advisory"]
        OBS --> ONS --> EBH
        CUSUM --> GKTH["BehavioralGatekeeper & Scorecard --fdr\n(Tab 6 TUI / Web UI / MCP scorecard)"]
        EBH --> GKTH
    end

    classDef f1 fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    classDef f6 fill:#064e3b,stroke:#34d399,color:#ecfdf5
    classDef out fill:#312e81,stroke:#818cf8,color:#eef2ff
    class EVT,HWK,SLA f1
    class OBS,ONS,EBH,CUSUM f6
    class RACEOUT,GKTH out
```

---

## 19. Frontier 2 and 4: 6-Axis Posture Lattice Drift, Joint EIG Planner and Role-Policy Solver

**Frontier 2 (`lodestone-runner::posture_drift`)** builds a strictly monotone 6-axis security-posture partial-order lattice over passive HTTP/TLS/API metadata (NEVER storing raw cookie values), pairing exact lattice regressions with Jensen-Shannon Divergence, closed-form 16-bin 1D Wasserstein-1 EMD, `tag_skeleton_simhash64` Hamming shift, and Page-Hinkley sequential change-point detection for slow "boiling-frog" erosion. **Frontier 4 (`lodestone-valuation::eig_policy`)** computes exact multi-hypothesis Shannon Expected Information Gain (`EIG_ROI`, Lindley 1956) over closed non-destructive `ProbeAction`s and solves a per-program passive RBAC/ABAC/multi-tenant role-policy tensor for algebraic privilege/BOLA/verb-symmetry gaps and marginal test-account ROI.

```mermaid
flowchart TD
    subgraph F2["Frontier 2: 6-Axis Passive Posture Lattice & Drift (posture_drift.rs)"]
        CAP["Passive HTTP / TLS / OpenAPI Metadata\n(Cookie Names + Flags ONLY, Zero Secret Values)"]
        LAT["6-Axis Monotone Partial-Order Lattice (L, <=)\n1. CSP Directives | 2. CORS Origins & ACAC\n3. Cookie Flags | 4. HSTS/XFO/COOP/COEP/TLS\n5. API/Debug Exposure | 6. Cache-Control/Vary"]
        DIV["Behavioral Distribution & Slow-Drift Detectors\nJSD in [0, ln 2] | 16-bin 1D Wasserstein-1 EMD\nSimHash64 Hamming | Page-Hinkley Boiling-Frog"]
        OUT2["PostureRegressionReport + DeltaEvent\nlodestone drift / MCP posture_drift / Tab 5"]
        CAP --> LAT --> DIV --> OUT2
    end

    subgraph F4["Frontier 4: Multi-Hypothesis EIG & Role-Policy Matrix (eig_policy.rs)"]
        BEL["Joint Asset Belief Simplex b in Delta^(H-1)\n(<= 32 Hypotheses) + Dirichlet P(O | H_i, a)"]
        EIG["ExpectedInformationGainPlanner (Lindley 1956)\nEIG(a; b) = H_2(b) - E_o[H_2(P(H|o,a,b))] >= 0\nEIG_ROI = EIG * E[V_net] / (c_step * (1 + lambda * r_comp))"]
        MAT["Per-Program RolePolicyMatrixSolver\nRole x ResourceTemplate x PolicyVerb -> State\nPassive OpenAPI/GraphQL + AuthDiffVerdict"]
        INV["Algebraic Access-Control Invariants & Account ROI\nPrivilegeInversion | CrossTenantSymmetryGap (BOLA)\nVerbMethodSymmetryGap | TestAccountRoiPlan (0/1/2 Roles)"]
        OUT4["EigPolicySummary (Strictly Passive, Per-Program Isolated)\nlodestone policy-matrix / MCP policy_matrix_audit / Tabs 3 & 4"]
        BEL --> EIG --> OUT4
        MAT --> INV --> OUT4
    end

    classDef f2 fill:#451a03,stroke:#f59e0b,color:#fef3c7
    classDef f4 fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    classDef out fill:#312e81,stroke:#818cf8,color:#eef2ff
    class CAP,LAT,DIV f2
    class BEL,EIG,MAT,INV f4
    class OUT2,OUT4 out
```

---

## 20. Frontier 3 and 5: FIDES Blast-Radius Correlator, Shapley Attribution and CVD Clusterer

**Frontier 3 (`lodestone-evidence::blast_radius`)** correlates strictly public, declassified, secret-free passive structural fingerprints across authorized active programs in `O(k log P)` while tracking portfolio vendor concentration (`HHI`)—enforcing zero cross-program leakage and all 4 mandatory per-opportunity safety attestations. **Frontier 5 (`lodestone-evidence::shapley_cluster`)** attributes Bayesian Noisy-OR chain risk via exact Gray-code (`|N| <= 12`) or BLAKE3-seeded stratified antithetic Monte Carlo (`13 <= |N| <= 128`) Shapley values + Grabisch-Roubens pairwise synergy, then consolidates findings across 5 causal signals into minimal CVD bundle plans to prevent self-duplicate reports.

```mermaid
flowchart LR
    subgraph F3["Frontier 3: FIDES Blast-Radius Correlator (blast_radius.rs)"]
        FGT["FIDES Public-Only + Pre-Lowercase Secret Gate\nConfidentiality::Public + Integrity >= Declassified\nSecretRedactor + CWE-150 + Underscore Sub-Slices"]
        IDX["O(k log P) Inverted Index (<= 200k Assets)\n6 Passive Facets: TechCPE | JsChunk | OpenApiSkel\nGraphQlType | TlsOrCname | 4x16b BodySimHash LSH"]
        COR["IDF Cosine Affinity + Blast EV + Portfolio HHI\nProgram A NEVER leaks into Program B\n4 Mandatory Flags: ScopeRecheck + Gatekeeper\n+ Independent 3x+1 Oracle + Zero Auto-Submit"]
        OUT3["BlastRadiusReport + CrossProgramOpportunity\nlodestone blast-radius / MCP blast_radius_scan / Tab 5"]
        FGT --> IDX --> COR --> OUT3
    end

    subgraph F5["Frontier 5: Shapley Attribution & CVD Clusterer (shapley_cluster.rs)"]
        SHP["ShapleyChainAttributor over Bayesian Noisy-OR\nExact 2^n Gray-Code (|N|<=12, <1e-12 Axioms)\nStratified Antithetic MC (13<=|N|<=128, SplitMix64)\nGrabisch-Roubens Synergy I_ij > 0 Certifies Chains"]
        CLU["5-Signal Causal RootCauseClusterer (Per-Program Isolated)\n1. Gateway/Origin | 2. Dinic Min-Cut/Ironforge/CVE\n3. Same-Host/GW Route Template | 4. CWE + SimHash<=6\n5. Positive Shapley Chain Synergy I_ij > tau"]
        CVD5["Greedy Weighted Set-Cover -> ConsolidatedCvdBundlePlan\nPrevents Self-Duplicate Reports Before bounty-report-studio\nHALT: PendingHumanReview (auto_submit_prohibited=true)"]
        OUT5["ChainShapleyClusterSnapshot\nlodestone findings cluster / MCP chain_shapley_cluster / Tab 5"]
        SHP --> CLU --> CVD5 --> OUT5
    end

    classDef f3 fill:#064e3b,stroke:#34d399,color:#ecfdf5
    classDef f5 fill:#3b0764,stroke:#c084fc,color:#faf5ff
    classDef out fill:#312e81,stroke:#818cf8,color:#eef2ff
    class FGT,IDX,COR f3
    class SHP,CLU,CVD5 f5
    class OUT3,OUT5 out
```

---

## Cross-References

- Core overview, brand & onboarding: [`README.md`](../README.md) · [`ARCHITECTURE.md`](../ARCHITECTURE.md) · [`THREAT_MODEL.md`](../THREAT_MODEL.md) · [`docs/BRAND_IDENTITY.md`](BRAND_IDENTITY.md) · [`docs/BRAND_AND_SEO.md`](BRAND_AND_SEO.md)
- Machine-readable AI manuals & 3-Skill Suite: [`llms.txt`](../llms.txt) · [`llms-full.txt`](../llms-full.txt) · [`skills/lodestone/SKILL.md`](../skills/lodestone/SKILL.md) · [`skills/lodestone-triage-and-steering/SKILL.md`](../skills/lodestone-triage-and-steering/SKILL.md) · [`skills/lodestone-collision-and-chains/SKILL.md`](../skills/lodestone-collision-and-chains/SKILL.md)
- Mathematical derivations & citations: [`docs/MATHEMATICS.md`](MATHEMATICS.md) · [`docs/MICRO_AI.md`](MICRO_AI.md) · [`docs/REFERENCES.md`](REFERENCES.md) · [`CITATIONS.bib`](../CITATIONS.bib)
- Operations, Control Plane & Benchmarks: [`docs/CHAOS_AND_SCOPE.md`](CHAOS_AND_SCOPE.md) · [`docs/SMALL_POD_OPERATIONS.md`](SMALL_POD_OPERATIONS.md) · [`docs/MCP_AND_AGENTS.md`](MCP_AND_AGENTS.md) · [`docs/ECOSYSTEM_INTEGRATION.md`](ECOSYSTEM_INTEGRATION.md) · [`docs/BENCHMARKS.md`](BENCHMARKS.md)
