<div align="center">

# LODESTONE

<p>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Version-v0.1.0-2DD4BF?style=flat-square&labelColor=090E12" alt="Version v0.1.0" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square&labelColor=090E12" alt="Apache-2.0 License" /></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust-Edition%202021-475569?style=flat-square&logo=rust&logoColor=white&labelColor=090E12" alt="Rust Edition 2021" /></a>
  <a href="THREAT_MODEL.md"><img src="https://img.shields.io/badge/Safety-%23!%5Bforbid(unsafe__code)%5D-34D399?style=flat-square&labelColor=090E12" alt="forbid(unsafe_code)" /></a>
  <a href="#measured-release-benchmarks-and-verification"><img src="https://img.shields.io/badge/Tests-885%2F885%20Passed-34D399?style=flat-square&labelColor=090E12" alt="885/885 Workspace Tests Passed" /></a>
  <a href="#measured-release-benchmarks-and-verification"><img src="https://img.shields.io/badge/Release%20Binary-18.58%20MiB-2DD4BF?style=flat-square&labelColor=090E12" alt="18.58 MiB Release Binary" /></a>
  <a href="#mcp-2025-11-25-and-dual-cli-web-control-plane"><img src="https://img.shields.io/badge/MCP-2025--11--25%20(19%2F24%20Tools)-2DD4BF?style=flat-square&labelColor=090E12" alt="MCP 2025-11-25" /></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/Auto--Submit-0%25%20Enforced-34D399?style=flat-square&labelColor=090E12" alt="Zero Auto-Submission" /></a>
  <a href="#pod-profiles-and-deployment"><img src="https://img.shields.io/badge/Pod%20Footprint-2%20GB%20%7C%204%20GB%20%7C%208%20GB-2DD4BF?style=flat-square&labelColor=090E12" alt="2 GB / 4 GB / 8 GB Pod Profiles" /></a>
</p>

<p>
  <strong>Pure-Safe-Rust Autonomous Attack-Surface Monitoring, Quantitative Valuation, Adaptive Local-First Micro-AI + Opt-In Frontier LLMs, Dual CLI+Web TUI &amp; Zero-Auto-Submission CVD Workbench</strong><br/>
  <em>Single-binary, <code>#![forbid(unsafe_code)]</code>, zero-panic-linted, brokerless SQLite WAL Schema v2 engine engineered to run 24/7 inside <code>2 GB</code> / <code>4 GB</code> / <code>8 GB</code> Linux pods with fail-closed Scope AST (<code>WildcardTrie</code>/<code>BitRadixTrie</code>) &amp; 100%-RRset SSRF proxy, 7-invariant <code>BehavioralGatekeeper</code> (BLAKE3 receipt chain), zero-key Chaos streaming diff, Tier-0 EV/Cholesky Bandit/Whittle (<code>~30 ns/asset</code>)/Rarity/ValuePerStep/Knapsack/STADS math, pure-Rust CPU LeJEPA+SIGReg (<code>~50 us</code> fwd, <code>~9–10 MiB</code> RSS) + Venn-Abers + Conformal Risk Control + opt-in OpenAI/Anthropic/Gemini APIs (<code>AdaptiveTierSelector</code>), Smart Auth Footprinting &amp; 4-Lane Parallel Batching, Prior-Art Collision Avoidance &amp; Non-Colliding Pivots, Bayesian Noisy-OR + Dinic Min-Cut choke-point remediation, <strong>6 Non-Overlapping SOTA Frontier Engines</strong> (Hawkes/Weibull Duplicate-Race + SLA Liquidity, 6-Axis Posture Lattice + Boiling-Frog Drift, FIDES Cross-Program Blast-Radius + HHI, Joint Shannon EIG + Role-Policy Matrix Solver, Exact/MC Shapley Attribution + 5-Signal Root-Cause CVD Clusterer, and Safe Anytime-Valid ONS e-Processes / Wang-Ramdas Fleet e-BH / Page e-CUSUM), Dual CLI (<code>lodestone tui</code>) + Web (<code>lodestone ui</code>, <code>57.7 KB</code>) 6-tab steering console, 24-tool MCP <code>2025-11-25</code> server (<code>19</code> core / <code>5</code> full), 27 top-level / 47 leaf CLI commands, 3 portable Agent Skills, and offline <code>bounty-report-studio</code> packaging halting strictly at <code>PendingHumanReview</code>.</em>
</p>

<p>
  <a href="#60-second-human-and-30-second-ai-agent-onboarding"><strong>Onboarding</strong></a> ·
  <a href="docs/VISUAL_ARCHITECTURE.md"><strong>360° Visual Atlas (20 Diagrams)</strong></a> ·
  <a href="#ten-flagship-scientific-and-defensive-engines"><strong>10 Flagship Engines</strong></a> ·
  <a href="#architecture-and-9-crate-workspace"><strong>Architecture</strong></a> ·
  <a href="#mcp-2025-11-25-and-dual-cli-web-control-plane"><strong>Dual TUI &amp; MCP</strong></a> ·
  <a href="#pod-profiles-and-deployment"><strong>Pod Profiles</strong></a> ·
  <a href="#measured-release-benchmarks-and-verification"><strong>Benchmarks</strong></a> ·
  <a href="llms-full.txt"><strong><code>llms-full.txt</code></strong></a> ·
  <a href="skills/lodestone/SKILL.md"><strong>3 Agent Skills</strong></a> ·
  <a href="CITATIONS.bib"><strong><code>CITATIONS.bib</code></strong></a>
</p>

</div>

---

## Why LODESTONE Exists

Continuous authorized attack-surface monitoring on small rented Linux pods (`2 GB` to `8 GB` RAM) routinely fails in four predictable ways:

1. **Scope drift, auth-wall waste & SSRF accidents:** Wildcard rules, URL-prefix exclusion bypasses, mixed DNS RRsets, CNAME chains to cloud IMDS (`169.254.169.254`, `100.100.100.200`, `fd00:ec2::254`), IPv6 transition ranges (NAT64/6to4/Teredo), HTTP `3xx` redirects, or blind workers hammering `401`/`302 /login` walls waste compute and risk out-of-scope touches.
2. **Compute starvation, stuck bounties & OOMKills:** Blindly scanning crowded mainstream endpoints on fixed timers with Redis/Postgres/Kafka stacks and unbounded Go subprocesses crashes `2 GB` containers without giving operators live visibility or per-bounty steering.
3. **Prompt-injectable cloud-LLM wrappers & duplicate/FP storms:** Feeding raw untrusted HTTP bodies straight into expensive cloud LLMs invites reverse prompt injection, Markov tarpits, uncalibrated false alerts, and duplicate reports colliding with already-disclosed prior art.
4. **Unverified or leaky disclosures:** Uncorroborated scanner hits without deterministic replay proofs, secret redaction, choke-point remediation prioritization, or cryptographic integrity waste triage teams' time and risk credential leaks.

LODESTONE replaces brittle glue scripts with a single pure-safe-Rust binary governed by `BehavioralGatekeeper` (`allow_llm_override = false`) that halts every corroborated finding unconditionally at `FindingStatus::PendingHumanReview` (`ZERO_AUTO_SUBMISSION_ENFORCED = true`).

### Honest Capability Comparison vs Existing OSS ASM & Security Tools

LODESTONE **complements and orchestrates** premier open-source recon primitives (such as ProjectDiscovery's `subfinder`, `dnsx`, `httpx`, `katana`, `nuclei`, and OWASP Amass's Open Asset Model) rather than attempting to replace them:

| Capability | OWASP Amass | BBOT | ProjectDiscovery CLI Suite | reNgine / ReconFTW | Cloud-LLM Agents (PentestGPT / MAPTA-style) | **LODESTONE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Runtime & Pod Footprint (`2 GB` VPS)** | Go OSINT graph | Python event engine | Individual Go CLIs (unbounded RAM unless capped) | Django/Postgres/Redis/Celery or Bash glue | High API token spend + Python orchestrator | **Single `#![forbid(unsafe_code)]` Rust binary + SQLite WAL v2 + 1s cgroup watchdog (`~9 MiB` Tier-0+1 RSS)** |
| **Scope AST, Gatekeeper & SSRF Control** | Scope filters | `scope_distance` | Per-tool allowlists | Regex / manual | Prompt-level rules | **Indexed `WildcardTrie`/`BitRadixTrie` AST + 7-invariant `BehavioralGatekeeper` + 100%-RRset `ScopeEgressProxy` + dual GCRA** |
| **Chaos, Auth Footprinting & Batching** | Multi-source OSINT | Passive modules | Native `chaos-cli` / `subfinder` | Full re-runs | Manual / ad-hoc | **Zero-key Chaos streaming differ + Boresight 2M seeder + C2SP CT + 4-lane Auth `BatchLanePartitioner`** |
| **Quantitative Prioritization & Stopping** | Graph enumeration | Event priority | Static severity tags | Sequential queues | Uncalibrated LLM prose | **`EV_0` + Cholesky Bandit + `29 ns` Whittle + `Rarity (1–4x)` + `ValuePerStep (VoS)` + `0.65 ms` Knapsack + STADS + Hawkes/e-BH/EIG** |
| **Adaptive Local-First & Frontier AI** | None | None | None | None | Cloud LLM required | **`51.5 us` Pure-Rust LeJEPA+SIGReg + Venn-Abers + Conformal Risk Control + local SLMs + VoE-gated OpenAI/Anthropic/Gemini** |
| **Prompt-Injection Defense** | N/A | N/A | N/A | N/A | Prompt guardrails | **Compile-time FIDES/CaMeL `Untrusted<T>` + `FidesLabel::join` + `CapabilitySinkPolicy` + CSPRNG nonce fence + redacted egress** |
| **Duplicate Avoidance & Attack Graphs** | Native OAM `asset-db` | Event graph | Flat JSONL | Dashboard views | Free-form notes | **5-axis Prior-Art `CollisionAvoidanceEngine` + 4 non-colliding pivots + Bayesian Noisy-OR + Dinic Min-Cut + OWASP OAM** |
| **Live Steering, TUI & Verification** | CLI only | CLI only | CLI only | Heavy Web UI | Terminal logs | **Dual 6-tab CLI `lodestone tui` + `< 60 KB` Web `lodestone ui` + 19-tool MCP + Blind `3x+1` Merkle/Ed25519 + `0%` auto-submit** |

---

## System Pipeline & Adaptive AI Escalation

### 1. End-to-End 5-Stage Defensive Pipeline

```mermaid
flowchart LR
    subgraph INGEST["1. Fail-Closed Scope, Chaos, CT & Auth Footprint"]
        SC["lodestone-scope\n9 Connectors + security.txt\nWildcardTrie / BitRadixTrie AST"]
        CH["Zero-Key Chaos Streamer\n+ Boresight 2M LE Seeder\n+ C2SP Static CT"]
        FP["TargetFootprintClassifier\n+ 4-Lane BatchLanePartitioner\n(Unauth / Cred / SelfSignup / Prov)"]
    end

    subgraph DECIDE["2. Tier 0 + Tier 1/2/3 Adaptive Decision Core (~9 MiB RSS)"]
        VAL["lodestone-valuation\nEV_0 + Cholesky Bandit + Whittle\nRarity (1-4x) + ValuePerStep (VoS)\n20/10/70 Knapsack + STADS"]
        AI["lodestone-ai\nLeJEPA+SIGReg (51.5 us) + 3-Head MPC\nVenn-Abers + Conformal Risk Control\nAdaptiveTierSelector (Local + Opt-In Frontier)"]
        GK["BehavioralGatekeeper (7 Invariants)\n+ FIDES/CaMeL CapabilitySinkPolicy\n+ BLAKE3 Hash-Chained Receipts"]
    end

    subgraph EXEC["3. Compliance Proxy & Passive Telemetry"]
        PRX["ScopeEgressProxy (127.0.0.1:0)\nConstant-Time Auth + 100%-RRset Pin\nDual GCRA + 429/503 Backoff"]
        RUN["Passive Stages & Offline Analyzers\nDNS Gate + ArtifactDiff + Excavator\nBaselineCalibrator + DanglingDNS + AuthDiff"]
        WD["Cgroup v2/v1 Watchdog (1s)\n75% Throttle / 85% WAL Truncate\n92% Preempt Lowest-EV Child"]
    end

    subgraph VERIFY["4. Verification, Collision Pivots, Bayesian Min-Cut & CVD"]
        ORC["BlindOracleVerifier (3x+1)\nBlindCritic + FindingStormBreaker"]
        GRF["CollisionAvoidanceEngine (4 Pivots)\nChainGraph Noisy-OR + Dinic Min-Cut\n+ OWASP OAM JSON Export"]
        CVD["Merkle v2 + Ed25519 + SARIF 2.1.0\nbounty-report-studio\nHALT: PendingHumanReview"]
    end

    subgraph STATE["5. Brokerless SQLite WAL v2 & Dual Control Plane"]
        DB["lodestone-store\nSQLite WAL Actor (24 Tables, v2)\n15-Table Signed ACI CRDT Sync"]
        UX["Unified ControlPlaneSnapshot\nlodestone tui (6-Tab CLI) + lodestone ui (Web)\nSteeringController + AlertEngine + 24-Tool MCP"]
        BRG["lodestone-bridges\n11 Optional Public Sibling Adapters"]
    end

    SC --> GK
    CH --> GK
    FP --> GK
    GK --> VAL --> AI --> RUN
    RUN --> PRX
    WD -.-> RUN
    WD -.-> DB
    RUN --> ORC --> GRF --> CVD
    GK <--> DB
    VAL <--> DB
    AI <--> DB
    CVD --> DB
    UX <--> DB
    UX <--> BRG
```

### 2. Adaptive Local-First AI + Opt-In Frontier Escalation (`AdaptiveTierSelector`)

```mermaid
flowchart TD
    OBS["Observed Asset / Delta / Declassified Diff"]
    T0["Tier 0: Deterministic Quantitative Core (< 1 us, $0)\nEV_0 + Cholesky Bandit + Whittle + Rarity + ValuePerStep + STADS"]
    T1["Tier 1: Pure-Safe-Rust LeJEPA+SIGReg (51.5 us, $0)\n109,711 params + 3-Head MPC + 4 Native Laya Heads\nVenn-Abers PAVA + Conformal Risk Control (Split CRC + PID)"]
    GATE{"VoE Uncertainty & ROI Gate\n(H_norm >= 0.35 OR u_va >= 0.25)\nAND EV * Lift > Call Cost?"}
    T15["Tier 1.5 (Optional Local, $0): Loopback Laya ONNX /v1/systemone"]
    T2["Tier 2 (Optional Local, $0): ASMIE / 2B-4B GGUF llama-server\nFIDES Nonce-Fenced + deny_unknown_fields"]
    T3["Tier 3 (Opt-In Only: allow_remote_tier3=true)\nFrontierApiBackend: OpenAI / Anthropic / Gemini / OpenAiCompat\nHTTPS-only + SecretRedactor Egress + Zeroizing Key + Budget Cap"]
    GUARD["Per-Tier AutoDemotionGuard\nDegrades below Tier-1 Brier / ECE -> Demote to Local Tier 0/1"]
    ACT["BehavioralGatekeeper -> Deterministic Dispatch"]

    OBS --> T0 --> T1 --> GATE
    GATE -- "Confident (90%+ local fast path)" --> ACT
    GATE -- "Uncertain + Local SLM enabled" --> T15 --> ACT
    GATE -- "Uncertain + Local SLM enabled" --> T2 --> ACT
    GATE -- "High-EV Ambiguous + Opt-In Frontier + Within Budget" --> T3 --> ACT
    T1 -. "CalibrationScorecard" .-> GUARD -. "Fail-safe local fallback" .-> T0
    T3 -. "Rolling Brier telemetry" .-> GUARD
```

*(For the full **20-diagram visual engineering atlas** covering every actor, trust boundary, 9-crate block, `BehavioralGatekeeper` + FIDES/CaMeL lattice, Chaos/CT ingestion, Tier 0/1/2/3 AI escalation, 4-lane Auth Batching, Prior-Art Collision Pivoting, Bayesian/Dinic Min-Cut, 24-table SQLite WAL v2 ER schema, FSM lifecycles, Dual CLI/Web/MCP Control Plane, 17 recon binaries + 11-tool zero-overlap sibling delegation matrix, autonomous heartbeat, multi-pod ACI CRDT fleet topology, and all **6 Non-Overlapping SOTA Frontier Engines**, open [**`docs/VISUAL_ARCHITECTURE.md`**](docs/VISUAL_ARCHITECTURE.md). See also the **FIDES/CaMeL Trust Boundary Sequence Diagram** in [`docs/MCP_AND_AGENTS.md`](docs/MCP_AND_AGENTS.md#3-fides-camel-information-flow-control-and-trust-boundary-lodestone-coreifc) and the **Brokerless Multi-Pod Jump Hash + CRDT Fleet Diagram** in [`docs/SMALL_POD_OPERATIONS.md`](docs/SMALL_POD_OPERATIONS.md#4-brokerless-multi-pod-fleet-sharding-and-signed-crdt-sync).)*

---

## Ten Flagship Scientific and Defensive Engines

Every core decision engine in LODESTONE is grounded in verified peer-reviewed literature or deterministic systems theory (full BibTeX in [`CITATIONS.bib`](CITATIONS.bib), full derivations in [`docs/MATHEMATICS.md`](docs/MATHEMATICS.md) and [`docs/REFERENCES.md`](docs/REFERENCES.md)):

| # | Engine | Crate / Module | Core Guarantee / Grounding |
| :-: | :--- | :--- | :--- |
| 1 | **`ConformalRiskController`** | `lodestone-ai::calibration` | Split CRC (`arXiv:2208.02814`, ICLR 2024) + Online Conformal PID (`arXiv:2307.16895`, NeurIPS 2023) finite-sample false-alert control under WAF drift |
| 2 | **`WhittleRescanIndex`** | `lodestone-valuation::whittle` | Exact $O(1)$ closed-form Collapsing Restless Bandit (`arXiv:2007.04432`, NeurIPS 2020) verified against 2001-grid Bellman DP oracle at **`29.16 ns/asset`** |
| 3 | **`LeJepaWorldModel` & `JepaMpcPlanner`** | `lodestone-ai::{lejepa,mpc,system_one}` | Pure-safe-Rust LeJEPA+SIGReg (`arXiv:2511.08544`) + 3-head counterfactual MPC (`arXiv:2506.09985`) + Native/ONNX Laya (`arXiv:2609.28940`) + Venn-Abers (`arXiv:1211.0025`) in **`51.48 us`** CPU |
| 4 | **`BayesianRiskPropagator` & `ChokePointMinCutAnalyzer`** | `lodestone-evidence::chains` | Multi-path Noisy-OR BAG (IEEE TDSC 2012, `arXiv:1510.02427`) + iterative vertex-split Dinic Max-Flow/Min-Cut (`arXiv:2212.04326`) in **`243.48 us`** + OWASP OAM JSON export |
| 5 | **`CapabilitySinkPolicy` & `FidesLabel::join`** | `lodestone-core::ifc` | Compile-time CaMeL (`arXiv:2503.18813`) & FIDES (`arXiv:2505.23643`) monotone taint lattice + deterministic sink gate + CSPRNG nonce fencing |
| 6 | **`BehavioralGatekeeper`** | `lodestone-core::gatekeeper` | 7 non-overridable fail-closed anti-derailment invariants (`allow_llm_override = false`, loop `A->A->A` & oscillation `A->B->A->B` detection, spend caps) + BLAKE3 hash-chained `GatekeeperReceipt`s |
| 7 | **`RarityExplorationEngine` & `ValuePerStepPlanner`** | `lodestone-valuation::{rarity,step_planner}` | 6-facet Good-Turing/Laplace surprisal + Dirichlet-Multinomial novelty (`[1.0, 4.0]` multiplier) + Wald/SPRT `erfcx` Expected Net Bounty per Step (`VoS`) |
| 8 | **`CollisionAvoidanceEngine`** | `lodestone-evidence::collision` | 5-axis prior-art duplicate detection (parameterized path normalization, CWE, IDF, LeJEPA cosine) + 4 non-colliding pivot strategies (`BoresightLateral`, `IronforgeAuthzDrift`, `ChainGraphComposition`, `MetamorphNoveltyGate`) |
| 9 | **`TargetFootprintClassifier` & `BatchLanePartitioner`** | `lodestone-runner::footprint` | Offline classification across `8` auth surfaces & `12` auth mechanisms (`0`/`1`/`2` test accounts) + 4 starvation-free parallel batch lanes avoiding auth-wall waste |
| 10 | **`FrontierApiBackend` & `AdaptiveTierSelector`** | `lodestone-ai::frontier` | Opt-in `OpenAi`, `Anthropic`, `Gemini`, `OpenAiCompatible` (HTTPS-only, `SecretRedactor` egress, `Zeroizing` keys) + Value-of-Escalation (`VoE`) routing resolving `90%+` locally at `$0` |

### Six Non-Overlapping SOTA Frontier Engines (Zero New Dependencies)

Built cleanly inside LODESTONE with **zero functional overlap** against the 11 optional public sibling security tools (full delegation matrix in [`docs/ECOSYSTEM_INTEGRATION.md`](docs/ECOSYSTEM_INTEGRATION.md) & Diagrams 18–20 in [`docs/VISUAL_ARCHITECTURE.md`](docs/VISUAL_ARCHITECTURE.md)):

| Frontier | Engine | Crate / Module | Mathematical Guarantee & Operator Surface |
| :-: | :--- | :--- | :--- |
| **F1** | **First-Mover Duplicate-Race & SLA Liquidity** | `lodestone-valuation::competition` | Sub-critical Hawkes (`alpha/beta <= 0.95`) + singularity-free adaptive 8-point GL Weibull-Hawkes survival (`< 1e-10` accuracy) + Empirical-Bayes right-censored SLA liquidity & `ZombieProgramVerdict` (`lodestone race` / MCP `competition_race`) |
| **F2** | **6-Axis Passive Posture Lattice & Boiling-Frog Drift** | `lodestone-runner::posture_drift` | Monotone 6-axis partial-order lattice (`CSP`, `CORS`, `Cookie flags-only`, `Transport`, `API/Debug`, `Cache`, zero raw cookie values) + JSD + 16-bin 1D Wasserstein-1 EMD + Page-Hinkley slow erosion (`lodestone drift` / MCP `posture_drift`) |
| **F3** | **FIDES Public-Only Cross-Program Blast-Radius & HHI** | `lodestone-evidence::blast_radius` | `O(k log P)` 6-facet inverted index (`<= 200k` assets) gated by `Confidentiality::Public` + `Integrity >= Declassified` + pre-lowercasing `SecretRedactor` + portfolio `HHI` + 4 mandatory isolation/safety flags (`lodestone blast-radius` / MCP `blast_radius_scan`) |
| **F4** | **Multi-Hypothesis Shannon EIG & Role-Policy Solver** | `lodestone-valuation::eig_policy` | Lindley (1956) exact Shannon `EIG_ROI` over joint belief simplices + per-program isolated passive RBAC/ABAC/BOLA tensor (`PrivilegeInversion`, `CrossTenantSymmetryGap`, `VerbMethodSymmetryGap`) & `TestAccountRoiPlan` (`lodestone policy-matrix` / MCP `policy_matrix_audit`) |
| **F5** | **Shapley Chain Attribution & Root-Cause CVD Clusterer** | `lodestone-evidence::shapley_cluster` | Exact `2^n` Gray-code (`|N| <= 12`, `< 1e-12` axioms) & stratified antithetic MC (`13 <= |N| <= 128`) Shapley + Grabisch-Roubens synergy `I_ij` + 5-signal per-program CVD consolidation preventing self-duplicates (`lodestone findings cluster` / MCP `chain_shapley_cluster`) |
| **F6** | **Safe Anytime-Valid ONS e-Processes, e-BH & e-CUSUM** | `lodestone-valuation::e_value` | Dual ONS betting-score Ville test martingales (Grünwald et al. 2024; Waudby-Smith & Ramdas 2024), Wang-Ramdas fleet e-BH `FdrCertificate` (JRSS-B 2022, arbitrary dependence), and Page e-CUSUM compliance stress (`lodestone scorecard --fdr`) |

---

## 60-Second Human and 30-Second AI-Agent Onboarding

### Path A — Human Security Researcher (60 Seconds, Zero External Keys)

Requires Rust stable (`Edition 2021`, lockfile MSRV `>= 1.89`, zero OpenSSL or C zlib dependencies):

```bash
# 1. Build stripped LTO release binary
cargo build --release --locked -p lodestone-app --bin lodestone

# 2. Run the 100% zero-network E2E showcase across all flagship engines + loopback twin
./target/release/lodestone demo

# 3. Inspect host recon binaries, optional sibling suite tools, cgroup watchdog & CVD readiness
./target/release/lodestone --config deploy/pod-4gb.toml doctor --json

# 4. Measure live Tier-0+1 steady RSS (<= 50 MiB), 10k Knapsack, LeJEPA, Whittle & Min-Cut latencies
./target/release/lodestone bench --json

# 5. Launch the 6-tab Terminal TUI (or capture a deterministic headless snapshot with --once --plain)
./target/release/lodestone --config deploy/pod-4gb.toml tui --once --plain

# 6. Launch the loopback-only read-only Web Control Console (127.0.0.1:8420)
./target/release/lodestone --config deploy/pod-4gb.toml ui --read-only
```

### Path B — Autonomous AI Agent / MCP Client (30 Seconds)

1. Load any of the **3 portable Agent Skills** (`skills/lodestone/SKILL.md`, `skills/lodestone-triage-and-steering/SKILL.md`, `skills/lodestone-collision-and-chains/SKILL.md`) or [`llms-full.txt`](llms-full.txt).
2. Attach the zero-dep stdio MCP `2025-11-25` server in read-only `--profile core` (`19` read-only tools):

```json
{
  "mcpServers": {
    "lodestone": {
      "command": "/usr/local/bin/lodestone",
      "args": ["--config", "/etc/lodestone/pod-4gb.toml", "mcp", "--profile", "core", "--workspace-root", "."]
    }
  }
}
```

3. Execute `initialize` -> `doctor` -> `alerts_list` -> `scope_eval` -> `rank_targets` -> `competition_race` -> `posture_drift` -> `footprint_batch` -> `policy_matrix_audit` -> `collision_check` -> `blast_radius_scan` -> `chain_shapley_cluster` -> `gatekeeper_status` -> `scorecard` -> `verify_evidence`.

---

## Architecture and 9-Crate Workspace

LODESTONE uses a flat star dependency DAG with `lodestone-core` at the center and `lodestone-app` as the sole integration binary (see [ARCHITECTURE.md](ARCHITECTURE.md) and [`docs/adr/`](docs/adr/ADR-0002-flat-star-9-crate-dag.md)):

| Crate | Purpose | Core Capabilities |
| :--- | :--- | :--- |
| [`crates/lodestone-core`](crates/lodestone-core) | Foundation kernel (`10` modules) | `FeedHttpClient`/`ScopedHttpClient` (full IPv4/IPv6/IMDS/NAT64/6to4/Teredo/ambiguous-literal hard-blocks), FIDES/CaMeL `Untrusted<T>`/`FidesLabel::join`/`CapabilitySinkPolicy`/`TarpitGuard`, 7-invariant `BehavioralGatekeeper` (BLAKE3 receipt chain), `SecretRedactor` + CWE-150 sanitizer, `HypothesisLedger` + anti-forgery `OracleProofReceipt`, direct `JcsSerializer`, RFC 6962 Merkle v2, `OamEntityKind`/`OamRelation`, zero-alloc `tag_skeleton_simhash64`, `ShardConfig` Jump Hash. |
| [`crates/lodestone-scope`](crates/lodestone-scope) | Scope governance & Chaos differ | Indexed fail-closed `CompiledScopeAst` (`HashMap` + `WildcardTrie` + `BitRadixTrie`, URL prefix exclusions, `evaluate_connect_target`, PSL/CIDR/IMDS checks), `9` scope connectors + RFC 9116 `SecurityTxtFetcher`, zero-key `ChaosPublicDatasetConnector` (canonical LE `64 MiB` `seen_hashes_zblob`, `100x` zip-bomb & dirty-line guards), atomic `export_caplock_toml` & `export_lazarus_allow_txt` + HMAC-SHA256 `allow.sig`. |
| [`crates/lodestone-valuation`](crates/lodestone-valuation) | Tier-0 quantitative & SOTA decision math (`10` modules) | `EvScorer`, `ContextualBandit` (discounted Beta-Gamma + `24x24` direct Cholesky SPD + log-USD `y_resid` + ACI CRDT), `WhittleRescanIndex`, `RarityExplorationEngine`, `ValuePerStepPlanner` (`VoS` + `erfcx`), `LagrangianKnapsackScheduler`, `OptimalStoppingTracker` (STADS), `TransferPriorEngine`, **F1 `CompetitionEngine`**, **F4 `ExpectedInformationGainPlanner`/`RolePolicyMatrixSolver`**, **F6 `HypothesisEProcess`/`FleetEbhController`/`ComplianceStressMartingale`**. |
| [`crates/lodestone-ai`](crates/lodestone-ai) | Tier-1/2/3 adaptive micro-AI & frontier | Pure-safe-Rust `LeJepaWorldModel` (`109,711` params, `~50 us` fwd / `~6.7 ms` 64-batch, `M=32`/`K=17` SIGReg, 4 Native Laya heads, `PriorityFenwick`, atomic AdamW, CRC32 checkpoints), batched-12 `JepaMpcPlanner`, `VennAbersCalibrator`, `ConformalRiskController` (Split CRC + Online PID), `AutoDemotionGuard`, loopback Laya ONNX, local `ASMIE`/`llama-server`, opt-in `FrontierApiBackend` (`OpenAi`/`Anthropic`/`Gemini`/`OpenAiCompatible`) & `AdaptiveTierSelector`. |
| [`crates/lodestone-store`](crates/lodestone-store) | Durable SQLite WAL v2 & CRDT sync | Dedicated OS-thread SQLite WAL single-writer actor + `spawn_blocking` read-only pool (`query_only=ON`), `24` tables (`CURRENT_SCHEMA_VERSION = 2`, 52-query `EXPLAIN QUERY PLAN`-verified indexes), fenced resumable `work_units` lease engine, `PASSIVE`/`TRUNCATE` checkpoints, `15`-table atomic MVCC RFC 6962 Merkle v2 + Ed25519 ACI CRDT sync (`serde_bytes_b64`). |
| [`crates/lodestone-runner`](crates/lodestone-runner) | Compliance proxy, passive stages & posture drift (`12` modules) | Hardened RFC 9110 HTTP + `CONNECT` `ScopeEgressProxy` (constant-time auth, smuggling/CNAME-exclusion guards, `408` deadline, 100%-RRset pin), `DualGcraLimiter` + `BackoffController`, process-group-isolated `TokioCommandExecutor`, `TargetFootprintClassifier` & 4-lane `BatchLanePartitioner`, passive stages + `DnsGateStage` + radix `AsnMapEnricher`, C2SP `StaticCtMonitor`, `ArtifactDiffEngine`, `PassiveExcavator`, `BaselineCalibrator`, `DanglingRecordAnalyzer`, `AuthResponseDiffer`, **F2 `PostureDriftEngine`**. |
| [`crates/lodestone-evidence`](crates/lodestone-evidence) | Verification, pivots, Bayesian/Min-Cut, Blast-Radius, Shapley & CVD (`9` modules) | `BlindOracleVerifier` (`3..=10` strict-majority pos + `1x` neg, `Host` rejection), verdict-stripped `BlindCritic`, OOM-safe `FindingStormBreaker`, `CollisionAvoidanceEngine` (5-axis collision + 4 non-colliding pivots), `lodestone.evidence-bundle/v1` (Merkle v2 + Ed25519 `verify_strict` + `pinned_pubkey_verified`), `ChainGraph` (`BayesianRiskPropagator` Noisy-OR, `ChokePointMinCutAnalyzer` Dinic Min-Cut, `export_oam_json`), **F3 `BlastRadiusCorrelator`**, **F5 `ShapleyChainAttributor`/`RootCauseClusterer`**, OASIS SARIF 2.1.0, `CvdHandoffPipeline` (`PendingHumanReview` halt). |
| [`crates/lodestone-bridges`](crates/lodestone-bridges) | 11 public optional sibling suite adapters | Concurrent `EcosystemRegistry::doctor()`, `BoresightChaosSeeder` (`SQLITE_OPEN_READ_ONLY`, canonical LE `seen_hashes_zblob`), `CaplockBridge`, `AsmieBridge`, `LazarusBridge`, `LazarusGymModelDiscovery`, `IronforgeBridge`, `ShearwallBridge`, `CaissonBridge`, `BulkheadBridge`, offline-only `MetamorphBridge`, `BountyStudioBridge`. |
| [`crates/lodestone-app`](crates/lodestone-app) | Single CLI/Daemon/TUI/Web/MCP binary | `LodestoneConfig` (incl. `[ai.frontier]`), `ControlPlaneSnapshot` + `FrontiersSnapshot` + `SteeringController` + `AlertEngine` + `SessionRegistry`, `75%`/`85%`/`92%` cgroup watchdog, resilient daemon, 6-tab CLI `lodestone tui` (`crossterm 0.29`), `57.7 KB (< 60 KB)` 6-tab loopback Axum Web UI (`14` routes incl. `GET /api/frontiers`), `24`-tool stdio MCP `2025-11-25` server (`19` core / `5` full), `27` top-level / `47` leaf CLI, `demo`, and `bench`. |

---

## MCP `2025-11-25` and Dual CLI-Web Control Plane

Full wire schemas, keybindings, and security invariants live in [`docs/MCP_AND_AGENTS.md`](docs/MCP_AND_AGENTS.md):

- **Stdio MCP `2025-11-25` (`lodestone mcp`):** Exposes **`24` tools** (`--profile core` = **`19` strictly read-only tools** incl. `alerts_list`, `footprint_batch`, `collision_check`, `gatekeeper_status`, `competition_race`, `posture_drift`, `blast_radius_scan`, `policy_matrix_audit`, `chain_shapley_cluster`; `--profile full` adds `5` local-only tools incl. Gatekeeper-audited `steer_program`, with **0% auto-submit**). Enforces async non-blocking Tokio stdio, `-32600` pre-`initialize`/batch-array/primitive/`id: null` rejection, chunked `16 MiB`/`8 KiB` framing, depth cap `64`, `\u0000` ban (`-32602`), `1..=500` `limit` clamp, `SecretRedactor` scrubbing on `findings_list`, secret/DB blocking in `verify_evidence`, pre-creation ancestor `--workspace-root` jail, and `CapabilitySinkPolicy`.
- **Dual 6-Tab CLI Terminal TUI (`lodestone tui`) & Embedded Loopback Web Console (`lodestone ui`):** Powered by ONE shared `ControlPlaneSnapshot` (+ `FrontiersSnapshot`), `SteeringController` (all `10` Gatekeeper-audited per-bounty steering actions persisted atomically in `0o600` `steering-state.json`), `AlertEngine` (`9` alert kinds with 1-key/1-click remediation), and non-secret `SessionRegistry`. `lodestone tui` runs on `crossterm 0.29` with CWE-150 scrubbing, Unicode display-column alignment, `--once`/`--plain`, and loopback-only `--attach` (zero local SQLite open); `lodestone ui` binds strictly to loopback (`127.0.0.1:8420`), pins `Host` + port, enforces single-header CSPRNG `X-Lodestone-Csrf` + `Origin` + `Sec-Fetch-Site` + `64 KiB` body limit, unified security headers across all **`14` routes** incl. `GET /api/frontiers` & `Semaphore(16)` SSE, and **`57.7 KB (< 60 KB)`** zero-CDN `.textContent`-only rendering.

---

## Pod Profiles and Deployment

Complete small-pod memory ledgers, Docker Compose, systemd, and brokerless multi-pod sync runbooks live in [`docs/SMALL_POD_OPERATIONS.md`](docs/SMALL_POD_OPERATIONS.md):

| Tier | Config | Docker Compose | Key Ceilings (`PodProfile::budget()`) |
| :--- | :--- | :--- | :--- |
| **2 GB Pod** | [`deploy/pod-2gb.toml`](deploy/pod-2gb.toml) | [`deploy/docker-compose.2gb.yml`](deploy/docker-compose.2gb.yml) | `1` proc slot, `GOMEMLIMIT=700MiB`, SQLite `-4000 KiB` / `mmap=0`, `5k` assets/prog, `25 MiB` Chaos cap, Tier 0+1 CPU-only |
| **4 GB Pod** *(Recommended)* | [`deploy/pod-4gb.toml`](deploy/pod-4gb.toml) | [`deploy/docker-compose.4gb.yml`](deploy/docker-compose.4gb.yml) | `2` proc slots (heavy mutex), `GOMEMLIMIT=1100MiB`, SQLite `-8000 KiB` / `16 MiB mmap`, `20k` assets/prog, `50 MiB` Chaos cap |
| **8 GB Pod** | [`deploy/pod-8gb.toml`](deploy/pod-8gb.toml) | [`deploy/docker-compose.8gb.yml`](deploy/docker-compose.8gb.yml) | `3` proc slots, `GOMEMLIMIT=1800MiB`, SQLite `-8000 KiB` / `4` readers, `50k` assets/prog, headroom for local Tier 1.5/2 SLMs |

```bash
# Hardened multi-stage Debian-slim build & 2 GB cgroup-capped smoke test
make docker-smoke-2gb

# Deploy 4 GB production pod
docker compose -f deploy/docker-compose.4gb.yml up -d
```

---

## Measured Release Benchmarks and Verification

Measured directly on Linux (`x86_64`, `rustc 1.96.0`, stripped LTO `--release`, `#![forbid(unsafe_code)]`, 3-run back-to-back medians + hardened `2 GB` Docker cgroup v2 verification; full per-crate & container breakdown in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)):

| Metric | Verified `--release` Median | Target Budget / Hardened 2 GB Docker |
| :--- | :---: | :--- |
| **Workspace Tests (All 9 Crates, Debug & `--release`)** | **`885 / 885 PASS`** | `0` failed, `0` ignored, `0` warnings, `0` `unsafe`, `0` panics, `0` banned crates |
| **Stripped Release Binary (`target/release/lodestone`)** | **`18.58 MiB`** (`19,479,704` B) | Single pure-safe-Rust + bundled SQLite binary (`lodestone:local` image `118.01 MiB`) |
| **Hardened `2 GB` Docker Cgroup v2 `memory.peak`** | **`7.64 MiB`** (`daemon` 1-cycle) | `0.37%` of `2,048 MiB` ceiling (`bench`: `10.70 MiB`, full `demo`: `24.91 MiB`) |
| Tier-0 + Tier-1 Steady RSS (`VmRSS`) | **`10.02 MiB`** (`10.020 – 10.059`) | `<= 50 MiB` budget (`5.0x` headroom; Docker `9.82 MiB`) |
| `10,000`-Job Lagrangian Knapsack (`knapsack_10k_ms`) | **`0.65 ms`** (`0.646 – 0.649 ms`) | `< 1.0 ms` (`SchedulerScratch` + partial select) |
| Tier-1 LeJEPA Forward Pass (`109,711` params) | **`51.48 us`** (`49.17 – 52.23 us`) | `< 100 us` (pure safe Rust, zero SIMD `unsafe`) |
| Tier-1 LeJEPA 64-Sample Online Step | **`6.24 ms`** (`6.18 – 6.64 ms`) | `< 8.0 ms` (4-batch GEMM + angle-addition SIGReg) |
| Collapsing-Bandit Whittle Rescan Index | **`29.16 ns / asset`** (`28.81 – 29.74`) | `< 50 ns`; verified exact vs 2001-grid Bellman DP oracle |
| Dinic Min-Cut Choke-Point Remediation Plan | **`243.48 us`** (`241.81 – 249.45`) | `< 500 us` (iterative pure-Rust Dinic + Bayesian drops) |
| **F1** Hawkes/Weibull Race (`competition_us_per_asset`) | **`220.57 us`** (`219.67 – 221.93`) | Singularity-free adaptive GL8 quadrature + 40-step half-life bisection |
| **F2** 6-Axis Posture Drift (`posture_drift_us_per_snapshot`) | **`12.44 us`** (`11.96 – 12.86`) | `< 15 us` (lattice + JSD + 16-bin Wasserstein-1 + Page-Hinkley) |
| **F3** FIDES Blast-Radius (`blast_radius_us_per_query`) | **`78.53 us`** (`78.06 – 79.59`) | `O(k log P)` inverted index + IDF cosine + portfolio `HHI` |
| **F4** Joint EIG & Policy Matrix (`eig_policy_us_per_asset`) | **`17.39 us`** (`16.79 – 17.50`) | `< 50 us` (Shannon EIG-ROI + passive RBAC/ABAC/BOLA solver) |
| **F5** Shapley + Root-Cause (`shapley_cluster_us_per_graph`) | **`186.20 us`** (`185.49 – 208.80`) | Exact Gray-code Shapley + Grabisch-Roubens synergy + 5-signal clustering |
| **F6** ONS e-Process + e-CUSUM (`e_value_ns_per_probe`) | **`926.96 ns`** (`925.20 – 927.47`) | Dual Ville martingales + Page e-CUSUM origin stress detector |
| Live Read-Only Chaos Public Index (`chaos sync --dry-run`) | **`773` entries (`507` paid)** | Zero API keys; conditional `ETag`/`Last-Modified` polling |

---

## Optional 11-Tool Public Sibling Security Suite Bridges

LODESTONE runs 100% standalone and auto-discovers up to `11` optional public sibling tools under `LODESTONE_SUITE_ROOT` (`$SUITE_ROOT`) via `lodestone doctor`, enforcing a strict zero-overlap delegation contract (full matrix & safety contracts in [`docs/ECOSYSTEM_INTEGRATION.md`](docs/ECOSYSTEM_INTEGRATION.md)):
`asmie` (local Tier-2 JSON SLM), `boresight` (read-only CTI + canonical LE 2M Chaos seeder), `bounty-report-studio` (6-step offline CVD pipeline), `bulkhead` (`--ebpf-mode userspace` host containment), `caisson` (C7 Wasm declassifier), `caplock` (`:8788` L7 capability/LLM proxy), `ironforge` (Datalog `SBM/v1` AuthZ-drift), `L.A.Z.A.R.U.S.` (`allow.txt` + HMAC `allow.sig`), `L.A.Z.A.R.U.S.-GYM` (GGUF + `llama-server`), offline-only `metamorph` (`validate --strict` / `export`), and `shearwall` (`attack-sim` kill-graphs + suite export).

---

## Complete Documentation Library

- **Top-Level Engineering & Security:** [ARCHITECTURE.md](ARCHITECTURE.md) · [THREAT_MODEL.md](THREAT_MODEL.md) · [SECURITY.md](SECURITY.md) · [AGENTS.md](AGENTS.md) · [LICENSE](LICENSE)
- **AI-Agent & Machine-Readable References:** [llms.txt](llms.txt) · [llms-full.txt](llms-full.txt) · [CITATIONS.bib](CITATIONS.bib)
- **Portable 3-Skill Agent Suite (`skills/`):**
  - [`skills/lodestone/SKILL.md`](skills/lodestone/SKILL.md): Master Orchestrator Skill (24-tool MCP, Dual TUI/Web, Adaptive Local+Frontier AI, Gatekeeper, 6 SOTA Frontiers)
  - [`skills/lodestone-triage-and-steering/SKILL.md`](skills/lodestone-triage-and-steering/SKILL.md): Live Alert Triage, 10-Action Stuck-Bounty Steering, 4-Lane Auth Batching, Competition Race, Posture Drift & Role-Policy Audit
  - [`skills/lodestone-collision-and-chains/SKILL.md`](skills/lodestone-collision-and-chains/SKILL.md): Prior-Art Collision Avoidance, FIDES Blast-Radius, Bayesian Min-Cut, Shapley CVD Clustering & Cryptographic CVD
- **Deep Technical Manuals (`docs/`):**
  - [`docs/VISUAL_ARCHITECTURE.md`](docs/VISUAL_ARCHITECTURE.md): **360° Visual Architecture, Actors, Blocks & Interop Atlas** — **20** self-contained GFM Mermaid diagrams grounded 100% in source code
  - [`docs/MATHEMATICS.md`](docs/MATHEMATICS.md): Full derivations (`EV_0`, Cholesky Bandit, Whittle, Rarity, ValuePerStep, Knapsack, STADS, Venn-Abers, Conformal Risk Control, Noisy-OR BAG + Dinic Min-Cut, Collision Avoidance, all 6 SOTA Frontiers & Merkle v2)
  - [`docs/MICRO_AI.md`](docs/MICRO_AI.md): Pure-safe-Rust LeJEPA+SIGReg, 3-head MPC, Native/ONNX Laya, local SLMs, Opt-In Frontier API-Key LLMs (`OpenAI`/`Anthropic`/`Gemini`/`OpenAiCompatible`) & `AdaptiveTierSelector`
  - [`docs/CHAOS_AND_SCOPE.md`](docs/CHAOS_AND_SCOPE.md): Indexed `CompiledScopeAst`, 9 connectors + `security.txt`, zero-key Chaos streaming differ, Boresight 2M seeder, C2SP Static CT, Smart Auth Footprinting & sibling policy export
  - [`docs/SMALL_POD_OPERATIONS.md`](docs/SMALL_POD_OPERATIONS.md): `2 GB`/`4 GB`/`8 GB` profiles, cgroup watchdog, SQLite WAL v2, Docker/systemd, steering persistence & brokerless CRDT fleet sync
  - [`docs/ECOSYSTEM_INTEGRATION.md`](docs/ECOSYSTEM_INTEGRATION.md): Exact 11-tool public sibling suite zero-overlap delegation matrix, safety contracts & OWASP OAM correlation
  - [`docs/MCP_AND_AGENTS.md`](docs/MCP_AND_AGENTS.md): 24-tool MCP `2025-11-25` (`19` core / `5` full) wire spec, FIDES/CaMeL + `BehavioralGatekeeper` trust boundary & Dual CLI+Web TUI architecture
  - [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): Reproducible release benchmarks, memory ledger & scientific ablation protocols
  - [`docs/REFERENCES.md`](docs/REFERENCES.md): Annotated paper traceability & autonomous security benchmark lessons
  - [`docs/BRAND_AND_SEO.md`](docs/BRAND_AND_SEO.md): Public release metadata, 20 GitHub topics & SEO/SEM playbook
- **Architecture Decision Records (`docs/adr/`):** [`ADR-0001`](docs/adr/ADR-0001-pure-safe-rust-no-c-tls.md) · [`ADR-0002`](docs/adr/ADR-0002-flat-star-9-crate-dag.md) · [`ADR-0003`](docs/adr/ADR-0003-brokerless-sqlite-wal-and-crdt-sync.md) · [`ADR-0004`](docs/adr/ADR-0004-cpu-first-lejepa-mpc-over-cloud-llms.md) · [`ADR-0005`](docs/adr/ADR-0005-zero-auto-submission-and-blind-3x1-oracles.md) · [`ADR-0006`](docs/adr/ADR-0006-fides-camel-information-flow-control.md) · [`ADR-0007`](docs/adr/ADR-0007-conformal-risk-control-and-whittle-rescan.md) · [`ADR-0008`](docs/adr/ADR-0008-bayesian-noisy-or-and-min-cut-chokepoints.md) · [`ADR-0009`](docs/adr/ADR-0009-behavioral-gatekeeper-and-unified-dual-tui.md) · [`ADR-0010`](docs/adr/ADR-0010-adaptive-local-first-small-ai-and-opt-in-frontier-llm.md)
