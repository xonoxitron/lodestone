<div align="center">

<img alt="LODESTONE: Authorized Autonomous Pentest and Bug Bounty Framework in Pure Safe Rust" src="assets/lodestone-banner.svg" width="100%" />

<br/><br/>

<p>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Version-v0.2.0-38BDF8?style=flat-square&labelColor=080D14" alt="Version v0.2.0" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-334E73?style=flat-square&labelColor=080D14" alt="Apache-2.0 License" /></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust-Edition%202021-334E73?style=flat-square&logo=rust&logoColor=white&labelColor=080D14" alt="Rust Edition 2021" /></a>
  <a href="THREAT_MODEL.md"><img src="https://img.shields.io/badge/Safety-%23!%5Bforbid(unsafe__code)%5D-10B981?style=flat-square&labelColor=080D14" alt="forbid(unsafe_code)" /></a>
  <a href="#measured-release-benchmarks-and-verification"><img src="https://img.shields.io/badge/Tests-1%2C108%2F1%2C108%20Passed-10B981?style=flat-square&labelColor=080D14" alt="1,108/1,108 Workspace Tests Passed" /></a>
  <a href="#measured-release-benchmarks-and-verification"><img src="https://img.shields.io/badge/LLVM%20Coverage-95.08%25%20Prod-10B981?style=flat-square&labelColor=080D14" alt="95.08% LLVM Production Line Coverage" /></a>
  <a href="#measured-release-benchmarks-and-verification"><img src="https://img.shields.io/badge/2%20GB%20Pod%20Peak-7.71%20MiB-38BDF8?style=flat-square&labelColor=080D14" alt="7.71 MiB 2 GB Pod Daemon Peak" /></a>
  <a href="#ten-flagship-scientific-and-pentest-engines"><img src="https://img.shields.io/badge/LeJEPA%20CPU-51.8%20us-A78BFA?style=flat-square&labelColor=080D14" alt="51.8 us Pure-Rust CPU LeJEPA" /></a>
  <a href="#six-non-overlapping-sota-frontier-engines-zero-new-dependencies"><img src="https://img.shields.io/badge/SOTA%20Frontiers-6%20Engines-F59E0B?style=flat-square&labelColor=080D14" alt="6 SOTA Frontier Engines" /></a>
  <a href="#mcp-2025-11-25-and-dual-cli-web-control-plane"><img src="https://img.shields.io/badge/MCP-2025--11--25%20(27%20Tools)-A78BFA?style=flat-square&labelColor=080D14" alt="MCP 2025-11-25 (27 Tools)" /></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/Auto--Submit-0%25%20Enforced-10B981?style=flat-square&labelColor=080D14" alt="Zero Auto-Submission Enforced" /></a>
</p>

<p>
  <strong>Authorized autonomous pentesting, bug bounty valuation, CPU-first micro-AI &amp; coordinated vulnerability disclosure for small Linux pods.</strong><br/>
  <em>Single-binary <code>#![forbid(unsafe_code)]</code> Rust pentest &amp; bug bounty framework (<code>22.06 MiB</code> binary · <code>7.71 MiB</code> 2 GB Docker daemon peak · <code>95.08%</code> LLVM prod coverage · <code>1,108/1,108</code> tests · <code>0</code> open defects · brokerless SQLite WAL v5 + FTS5) uniting fail-closed Scope AST &amp; RFC 9110 SSRF proxy, 7-invariant <code>BehavioralGatekeeper</code>, live active ProjectDiscovery orchestration (<code>httpx</code>/<code>katana</code>/<code>naabu</code>/<code>nuclei -pt http -ni</code> via <code>--authorized-active</code> &amp; <code>0o600</code> YAML proxy configs + optional <code>blood-browser</code> SPA / offline HAR 1.2), zero-key Chaos streaming diff, Tier-0 quantitative valuation + <code>51.8 us</code> CPU LeJEPA+SIGReg / Conformal PID + opt-in Frontier APIs, <strong>6 Non-Overlapping SOTA Frontier Engines</strong>, Dual 6-tab CLI+Web TUI (<code>59.3 KB</code> + SVG Ego Graph), <code>27</code>-tool LEANE MCP <code>2025-11-25</code>, and proof-sealed Blind <code>3x+1</code> CVD halting unconditionally at <code>PendingHumanReview</code>.</em>
</p>

<p>
  <a href="#60-second-human-and-30-second-ai-agent-onboarding"><strong>Quickstart</strong></a> ·
  <a href="CHANGELOG.md"><strong>Changelog (v0.2.0)</strong></a> ·
  <a href="docs/VISUAL_ARCHITECTURE.md"><strong>360° Visual Atlas (5 SVGs + 20 Mermaid)</strong></a> ·
  <a href="#ten-flagship-scientific-and-pentest-engines"><strong>10 Flagship + 6 SOTA Engines</strong></a> ·
  <a href="#architecture-and-9-crate-workspace"><strong>Architecture</strong></a> ·
  <a href="#fail-closed-scope-gatekeeper-ssrf-proxy-and-zero-auto-submit-cvd"><strong>Scope Gatekeeper &amp; CVD</strong></a> ·
  <a href="#mcp-2025-11-25-and-dual-cli-web-control-plane"><strong>Dual TUI &amp; MCP</strong></a> ·
  <a href="#pod-profiles-and-deployment"><strong>Pod Profiles</strong></a> ·
  <a href="#measured-release-benchmarks-and-verification"><strong>Benchmarks</strong></a> ·
  <a href="docs/BRAND_IDENTITY.md"><strong>Brand Identity</strong></a> ·
  <a href="docs/BRAND_AND_SEO.md"><strong>SEO &amp; Metadata</strong></a> ·
  <a href="llms-full.txt"><strong><code>llms-full.txt</code></strong></a> ·
  <a href="skills/lodestone/SKILL.md"><strong>3 Agent Skills</strong></a> ·
  <a href="CITATIONS.bib"><strong><code>CITATIONS.bib</code></strong></a>
</p>

</div>

---

> **Authorized Use Notice.** LODESTONE is an autonomous pentesting and bug bounty framework built strictly for **authorized** in-scope security engagements, bug bounty programs, and coordinated vulnerability disclosure (CVD). Every target probe requires an explicit fail-closed scope rule, every finding halts unconditionally at `FindingStatus::PendingHumanReview` (`ZERO_AUTO_SUBMISSION_ENFORCED = true`), and zero submission credentials or automated upload endpoints exist anywhere in the codebase. See [`SECURITY.md`](SECURITY.md) and [`THREAT_MODEL.md`](THREAT_MODEL.md).

---

## Why LODESTONE Exists

Continuous authorized pentesting and bug bounty hunting on inexpensive rented Linux pods (`2 GB` to `8 GB` RAM) routinely breaks in four predictable ways:

1. **Scope drift, auth-wall waste & SSRF accidents:** Wildcard rules, URL-prefix exclusion bypasses, mixed DNS RRsets, CNAME chains to cloud IMDS (`169.254.169.254`, `100.100.100.200`, `fd00:ec2::254`), IPv6 transition ranges (NAT64/6to4/Teredo), HTTP `3xx` redirects, or blind workers hammering `401`/`302 /login` walls waste compute and risk out-of-scope touches.
2. **Compute starvation, stuck bounties & OOMKills:** Blindly scanning crowded mainstream endpoints on fixed timers with Redis/Postgres/Kafka stacks and unbounded Go subprocesses crashes `2 GB` containers without giving operators live visibility or per-bounty steering.
3. **Prompt-injectable cloud-LLM wrappers & duplicate/FP storms:** Feeding raw untrusted HTTP bodies straight into expensive cloud LLMs invites reverse prompt injection, Markov tarpits, uncalibrated false alerts, and duplicate reports colliding with already-disclosed prior art.
4. **Unverified or leaky disclosures:** Uncorroborated scanner hits without deterministic replay proofs, secret redaction, choke-point remediation prioritization, or cryptographic integrity waste triage teams' time and risk credential leaks.

LODESTONE replaces brittle glue scripts with a single pure-safe-Rust binary governed by `BehavioralGatekeeper` (`allow_llm_override = false`) that guides authorized researchers straight to high-value, non-colliding signal and halts every corroborated finding unconditionally at `FindingStatus::PendingHumanReview`.

### Honest Capability Comparison vs Existing OSS Pentest, Recon & Bug Bounty Tools

LODESTONE **complements and orchestrates** premier open-source recon primitives (such as ProjectDiscovery's `subfinder`, `dnsx`, `httpx`, `katana`, `nuclei`, and OWASP Amass's Open Asset Model) rather than attempting to replace them:

| Capability | OWASP Amass | BBOT | ProjectDiscovery CLI Suite | reNgine / ReconFTW | Cloud-LLM Agents (PentestGPT / MAPTA-style) | **LODESTONE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Runtime & Pod Footprint (`2 GB` VPS)** | Go OSINT graph | Python event engine | Individual Go CLIs (unbounded RAM unless capped) | Django/Postgres/Redis/Celery or Bash glue | High API token spend + Python orchestrator | **Single `#![forbid(unsafe_code)]` Rust binary + SQLite WAL v5 + FTS5 (`26` tables, `62/62` EQP) + 1s cgroup watchdog (`7.71 MiB` 2 GB pod peak)** |
| **Scope AST, Gatekeeper & SSRF Control** | Scope filters | `scope_distance` | Per-tool allowlists | Regex / manual | Prompt-level rules | **Indexed `WildcardTrie`/`BitRadixTrie` AST + 7-invariant `BehavioralGatekeeper` + 100%-RRset `ScopeEgressProxy` + `0o600` YAML proxy configs (`--authorized-active`)** |
| **Chaos, Auth Footprinting & Batching** | Multi-source OSINT | Passive modules | Native `chaos-cli` / `subfinder` | Full re-runs | Manual / ad-hoc | **Zero-key Chaos streaming differ + Boresight 2M seeder + C2SP CT + 4-lane Auth `BatchLanePartitioner` + active `httpx`/`katana`/`naabu`/`nuclei -pt http -ni` + optional `blood-browser` SPA & HAR 1.2** |
| **Quantitative Prioritization & Stopping** | Graph enumeration | Event priority | Static severity tags | Sequential queues | Uncalibrated LLM prose | **`EV_0` + Cholesky Bandit + `29.4 ns` Whittle + `Rarity (1–4x)` + `VoS` + `0.91 ms` 10k Knapsack + STADS + `3.45 us` Hawkes / `130 ns` e-BH / `11.1 us` EIG** |
| **Adaptive Local-First & Frontier AI** | None | None | None | None | Cloud LLM required | **`51.8 us` Pure-Rust LeJEPA+SIGReg + Venn-Abers + Conformal PID + local SLMs + VoE-gated OpenAI/Anthropic/Gemini** |
| **Prompt-Injection Defense** | N/A | N/A | N/A | N/A | Prompt guardrails | **Compile-time FIDES/CaMeL `Untrusted<T>` + `FidesLabel::join` + `CapabilitySinkPolicy` + CSPRNG nonce fence + redacted egress** |
| **Duplicate Avoidance & Attack Graphs** | Native OAM `asset-db` | Event graph | Flat JSONL | Dashboard views | Free-form notes | **5-axis Prior-Art `CollisionAvoidanceEngine` + 4 non-colliding pivots + Bayesian Noisy-OR + Dinic Min-Cut + Shapley + OAM** |
| **Live Steering, TUI & Verification** | CLI only | CLI only | CLI only | Heavy Web UI | Terminal logs | **Dual 6-tab CLI `lodestone tui` (DEC 2026) + `59.3 KB` Web `lodestone ui` (SVG Ego Graph) + `27`-tool LEANE MCP + Blind `3x+1` Merkle/Ed25519 + `0%` auto-submit** |

---

## 360° System Architecture & Pipeline Overview

<div align="center">
  <img alt="LODESTONE 360-Degree System Architecture, Actors, 9 Pure-Safe-Rust Crates, and Trust Boundaries" src="assets/diagrams/architecture-360.svg" width="100%" />
  <p><sub><strong>360° Full-System Blueprint</strong> · Flat-star 9-crate pure-safe-Rust TCB, untrusted feed/target boundaries, 16 ProjectDiscovery CLIs + 11 optional sibling suite adapters, and mandatory <code>PendingHumanReview</code> halt.</sub></p>
</div>

<details>
<summary><strong>View Interactive End-to-End 5-Stage Autonomous Pentest Pipeline (GFM Mermaid)</strong></summary>

```mermaid
flowchart LR
    subgraph INGEST["1. Fail-Closed Scope, Chaos, CT & Auth Footprint"]
        SC["lodestone-scope\n9 Connectors + security.txt\nWildcardTrie / BitRadixTrie AST"]
        CH["Zero-Key Chaos Streamer\n+ Boresight 2M LE Seeder\n+ C2SP Static CT"]
        FP["TargetFootprintClassifier\n+ 4-Lane BatchLanePartitioner\n(Unauth / Cred / SelfSignup / Prov)"]
    end

    subgraph DECIDE["2. Tier 0 + Tier 1/2/3 Adaptive Decision Core (~10 MiB RSS)"]
        VAL["lodestone-valuation\nEV_0 + Cholesky Bandit + Whittle\nRarity (1-4x) + ValuePerStep (VoS)\n20/10/70 Knapsack + STADS"]
        AI["lodestone-ai\nLeJEPA+SIGReg (51.8 us) + 3-Head MPC\nVenn-Abers + Conformal Risk Control\nAdaptiveTierSelector (Local + Opt-In Frontier)"]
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

    subgraph STATE["5. Brokerless SQLite WAL v5 + FTS5 & Dual Control Plane"]
        DB["lodestone-store\nSQLite WAL Actor (26 Tables, v5 + FTS5)\n15-Table Signed ACI CRDT Sync"]
        UX["Unified ControlPlaneSnapshot\nlodestone tui (6-Tab CLI) + lodestone ui (Web)\nSteeringController + AlertEngine + 27-Tool LEANE MCP"]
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

</details>

*(For the complete **5 bespoke vector SVG schematics + 20 interactive GFM Mermaid diagrams** covering every crate, actor, trust boundary, SQLite WAL v5 + FTS5 ER schema, state machine, heartbeat, and all 6 SOTA Frontier engines, open [**`docs/VISUAL_ARCHITECTURE.md`**](docs/VISUAL_ARCHITECTURE.md).)*

---

## Ten Flagship Scientific and Pentest Engines

<div align="center">
  <img alt="LODESTONE Quantitative Valuation, Adaptive 4-Tier AI Cascade and Six Non-Overlapping SOTA Frontier Engines" src="assets/diagrams/math-ai-sota-pipeline.svg" width="100%" />
  <p><sub><strong>Adaptive 4-Tier Decision Cascade &amp; 6 SOTA Frontier Engines</strong> · 90%+ decisions resolve locally at <code>$0</code> in microseconds via Tier-0 deterministic math and Tier-1 pure-Rust CPU LeJEPA+SIGReg before optional SLM or opt-in Frontier API escalation.</sub></p>
</div>

Every core decision engine in LODESTONE is grounded in verified peer-reviewed literature or deterministic systems theory (full BibTeX in [`CITATIONS.bib`](CITATIONS.bib), full derivations in [`docs/MATHEMATICS.md`](docs/MATHEMATICS.md) and [`docs/REFERENCES.md`](docs/REFERENCES.md)):

| # | Engine | Crate / Module | Core Guarantee / Grounding |
| :-: | :--- | :--- | :--- |
| 1 | **`ConformalRiskController`** | `lodestone-ai::calibration` | Split CRC (`arXiv:2208.02814`, ICLR 2024) + Online Conformal PID (`arXiv:2307.16895`, NeurIPS 2023) finite-sample false-alert control under WAF drift |
| 2 | **`WhittleRescanIndex`** | `lodestone-valuation::whittle` | Exact $O(1)$ closed-form Collapsing Restless Bandit (`arXiv:2007.04432`, NeurIPS 2020) verified against 2001-grid Bellman DP oracle at **`29.36 ns/asset`** |
| 3 | **`LeJepaWorldModel` & `JepaMpcPlanner`** | `lodestone-ai::{lejepa,mpc,system_one}` | Pure-safe-Rust LeJEPA+SIGReg (`arXiv:2511.08544`) + 3-head counterfactual MPC (`arXiv:2506.09985`) + Native/ONNX Laya (`arXiv:2609.28940`) + Venn-Abers (`arXiv:1211.0025`) in **`51.84 us`** CPU |
| 4 | **`BayesianRiskPropagator` & `ChokePointMinCutAnalyzer`** | `lodestone-evidence::chains` | Multi-path Noisy-OR BAG (IEEE TDSC 2012, `arXiv:1510.02427`) + iterative vertex-split Dinic Max-Flow/Min-Cut (`arXiv:2212.04326`) in **`84.52 us`** (`3.09x` faster) + OWASP OAM JSON export |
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

## Fail-Closed Scope Gatekeeper, SSRF Proxy and Zero-Auto-Submit CVD

<div align="center">
  <img alt="LODESTONE 7-Invariant BehavioralGatekeeper, CaMeL/FIDES Taint Lattice, RFC 9110 SSRF Proxy, Blind 3x+1 Oracle, and PendingHumanReview Halt" src="assets/diagrams/gatekeeper-cvd-security.svg" width="100%" />
  <p><sub><strong>Fail-Closed Security Boundary</strong> · Every proposal traverses 7 non-overridable invariants (<code>allow_llm_override = false</code>), compile-time FIDES/CaMeL taint tracking, 100%-RRset DNS pinning, Blind <code>3x+1</code> verification, and cryptographic sealing before halting unconditionally at <code>PendingHumanReview</code>.</sub></p>
</div>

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
2. Attach the zero-dep stdio MCP `2025-11-25` server in read-only `--profile core` (`22` read-only tools, `27` total with `--profile full`, universal LEANE `format: "compact"` & exact `max_tokens`):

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

3. Execute `initialize` -> `doctor` -> `state_search` -> `alerts_list` -> `scope_eval` -> `rank_targets` -> `competition_race` -> `posture_drift` -> `footprint_batch` -> `policy_matrix_audit` -> `collision_check` -> `blast_radius_scan` -> `chain_ego` -> `chain_shapley_cluster` -> `mcp_batch` -> `gatekeeper_status` -> `scorecard` -> `verify_evidence`.

---

## Architecture and 9-Crate Workspace

LODESTONE uses a flat star dependency DAG with `lodestone-core` at the center and `lodestone-app` as the sole integration binary (see [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`docs/adr/ADR-0002-flat-star-9-crate-dag.md`](docs/adr/ADR-0002-flat-star-9-crate-dag.md)):

| Crate | Purpose | Core Capabilities |
| :--- | :--- | :--- |
| [`crates/lodestone-core`](crates/lodestone-core) | Foundation kernel (`10` modules) | `FeedHttpClient`/`ScopedHttpClient` (full IPv4/IPv6/IMDS/NAT64/6to4/Teredo/ambiguous-literal hard-blocks), FIDES/CaMeL `Untrusted<T>`/`FidesLabel::join`/`CapabilitySinkPolicy`/`TarpitGuard`, 7-invariant `BehavioralGatekeeper` (BLAKE3 receipt chain), `SecretRedactor` + CWE-150 sanitizer, `HypothesisLedger` + anti-forgery `OracleProofReceipt`, direct `JcsSerializer`, RFC 6962 Merkle v2, `OamEntityKind`/`OamRelation`, zero-alloc `tag_skeleton_simhash64`, `ShardConfig` Jump Hash. |
| [`crates/lodestone-scope`](crates/lodestone-scope) | Scope governance & Chaos differ (`6` modules) | Indexed fail-closed `CompiledScopeAst` (`HashMap` + `WildcardTrie` + `BitRadixTrie`, URL prefix exclusions, `evaluate_connect_target`, PSL/CIDR/IMDS checks), `9` scope connectors + RFC 9116 `SecurityTxtFetcher`, zero-key `ChaosPublicDatasetConnector` (canonical LE `64 MiB` `seen_hashes_zblob`, `100x` zip-bomb & dirty-line guards), atomic `export_caplock_toml` & `export_lazarus_allow_txt` + HMAC-SHA256 `allow.sig`. |
| [`crates/lodestone-valuation`](crates/lodestone-valuation) | Tier-0 quantitative & SOTA decision math (`11` modules) | `EvScorer`, `ContextualBandit` (discounted Beta-Gamma + `24x24` direct Cholesky SPD + log-USD `y_resid` + ACI CRDT), `WhittleRescanIndex`, `RarityExplorationEngine`, `ValuePerStepPlanner` (`VoS` + `erfcx`), `LagrangianKnapsackScheduler`, `OptimalStoppingTracker` (STADS), `TransferPriorEngine`, **F1 `CompetitionEngine`**, **F4 `ExpectedInformationGainPlanner`/`RolePolicyMatrixSolver`**, **F6 `HypothesisEProcess`/`FleetEbhController`/`ComplianceStressMartingale`**. |
| [`crates/lodestone-ai`](crates/lodestone-ai) | Tier-1/2/3 adaptive micro-AI & frontier (`9` modules) | Pure-safe-Rust `LeJepaWorldModel` (`109,711` params, `51.8 us` fwd / `6.71 ms` 64-batch, `M=32`/`K=17` SIGReg, 4 Native Laya heads, `PriorityFenwick`, atomic AdamW, CRC32 checkpoints), batched-12 `JepaMpcPlanner`, `VennAbersCalibrator`, `ConformalRiskController` (Split CRC + Online PID), `AutoDemotionGuard`, loopback Laya ONNX, local `ASMIE`/`llama-server`, opt-in `FrontierApiBackend` (`OpenAi`/`Anthropic`/`Gemini`/`OpenAiCompatible`) & `AdaptiveTierSelector`. |
| [`crates/lodestone-store`](crates/lodestone-store) | Durable SQLite WAL v5 + FTS5 & CRDT sync (`4` modules) | Dedicated OS-thread SQLite WAL single-writer actor + `spawn_blocking` read-only pool (`query_only=ON`), `26` tables (`CURRENT_SCHEMA_VERSION = 5`, FTS5 `lodestone_search_fts` + `lodestone_search_fts_map`, 62-query `EXPLAIN QUERY PLAN`-verified indexes, `wal_autocheckpoint=4096`), fenced resumable `work_units` lease engine, `PASSIVE`/`TRUNCATE` checkpoints, `15`-table atomic MVCC RFC 6962 Merkle v2 + Ed25519 ACI CRDT sync (`serde_bytes_b64`). |
| [`crates/lodestone-runner`](crates/lodestone-runner) | Compliance proxy, active/passive PD stages, browser/HAR & posture drift (`13` modules) | Hardened RFC 9110 HTTP + `CONNECT` `ScopeEgressProxy` (constant-time auth, smuggling/CNAME-exclusion guards, `408` deadline, 100%-RRset pin), `DualGcraLimiter` + `BackoffController`, `.env_clear()` process-group-isolated `TokioCommandExecutor`, **live active 5-stage PD pipeline** (`subfinder`/`chaos` -> `dnsx` -> `HttpProbeStage` `httpx`, `WebCrawlStage` `katana`, `PortDiscoveryStage` `naabu` pre-DNS pinned + `-exclude-ip`, `ActiveTemplateScanStage` `nuclei -pt http -ni` via `--authorized-active` & `0o600` YAML proxy configs), optional `blood-browser` read-only SPA + offline HAR 1.2 (`browser_surface.rs`), `TargetFootprintClassifier` & 4-lane `BatchLanePartitioner`, C2SP `StaticCtMonitor`, linear `ArtifactDiffEngine` & `PassiveExcavator`, `BaselineCalibrator`, `DanglingRecordAnalyzer`, `AuthResponseDiffer`, **F2 `PostureDriftEngine`**. |
| [`crates/lodestone-evidence`](crates/lodestone-evidence) | Verification, pivots, Bayesian/Min-Cut, Blast-Radius, Shapley & CVD (`9` modules) | `BlindOracleVerifier` (`3..=10` strict-majority pos + `1x` neg, `Host` rejection), verdict-stripped `BlindCritic`, OOM-safe `FindingStormBreaker`, `CollisionAvoidanceEngine` (5-axis collision + 4 non-colliding pivots), `lodestone.evidence-bundle/v1` (Merkle v2 + Ed25519 `verify_strict` + `pinned_pubkey_verified`), `ChainGraph` (`BayesianRiskPropagator` Noisy-OR, `ChokePointMinCutAnalyzer` Dinic Min-Cut, `export_oam_json`), **F3 `BlastRadiusCorrelator`**, **F5 `ShapleyChainAttributor`/`RootCauseClusterer`**, OASIS SARIF 2.1.0, `CvdHandoffPipeline` (`PendingHumanReview` halt). |
| [`crates/lodestone-bridges`](crates/lodestone-bridges) | 11 public optional sibling suite adapters (`7` modules) | Concurrent `EcosystemRegistry::doctor()`, `BoresightChaosSeeder` (`SQLITE_OPEN_READ_ONLY`, canonical LE `seen_hashes_zblob`), `CaplockBridge`, `AsmieBridge`, `LazarusBridge`, `LazarusGymModelDiscovery`, `IronforgeBridge`, `ShearwallBridge`, `CaissonBridge`, `BulkheadBridge`, offline-only `MetamorphBridge`, `BountyStudioBridge`. |
| [`crates/lodestone-app`](crates/lodestone-app) | Single CLI/Daemon/TUI/Web/MCP binary (`9` modules) | `LodestoneConfig` (incl. `[ai.frontier]`), `ControlPlaneSnapshot` + `FrontiersSnapshot` + `SteeringController` + `AlertEngine` + `SessionRegistry`, `75%`/`85%`/`92%` cgroup watchdog, resilient daemon, 6-tab CLI `lodestone tui` (`crossterm 0.29`, DEC 2026), `59.3 KB (< 60 KB)` 6-tab loopback Axum Web UI (`16` routes incl. `GET /api/frontiers`, `GET /api/graph/ego`, `/favicon.ico`), `27`-tool LEANE stdio MCP `2025-11-25` server (`22` core / `5` full), `29` top-level / `49` leaf CLI (`search`, `ingest-har`, `--trace-jsonl`), `demo`, and `bench`. |

---

## MCP `2025-11-25` and Dual CLI-Web Control Plane

<div align="center">
  <img alt="LODESTONE Unified Dual Control Plane (CLI TUI, 59.3 KB Web Console, 29/49 CLI, 27-Tool LEANE MCP, 10 Steering Actions) and 16 PD + 11 Sibling Suite Matrix" src="assets/diagrams/control-plane-ecosystem.svg" width="100%" />
  <p><sub><strong>Unified Dual Control Plane &amp; Zero-Overlap Ecosystem Matrix</strong> · One synchronized <code>ControlPlaneSnapshot</code> powers CLI TUI, embedded Web Console, CLI, and 27-tool LEANE MCP while orchestrating 16 ProjectDiscovery CLIs + <code>massdns</code> and 11 optional sibling tools with zero functional overlap.</sub></p>
</div>

Full wire schemas, keybindings, and security invariants live in [`docs/MCP_AND_AGENTS.md`](docs/MCP_AND_AGENTS.md):

- **Stdio MCP `2025-11-25` (`lodestone mcp`):** Exposes **`27` tools** (`--profile core` = **`22` strictly read-only tools** incl. `state_search` FTS5 BM25, `chain_ego` N-hop ego-graph, `mcp_batch` read-only batcher, `alerts_list`, `footprint_batch`, `collision_check`, `gatekeeper_status`, `competition_race`, `posture_drift`, `blast_radius_scan`, `policy_matrix_audit`, `chain_shapley_cluster`; `--profile full` adds `5` local-only tools incl. Gatekeeper-audited `steer_program`, with **0% auto-submit**). Supports universal LEANE `format: "compact"` (`61%–93%` wire savings) and exact 3-tier `max_tokens` budgeting, async non-blocking Tokio stdio, `-32600` pre-`initialize`/batch-array/primitive/`id: null` rejection, chunked `16 MiB`/`8 KiB` framing, depth cap `64`, `\u0000` ban (`-32602`), `1..=500` `limit` clamp, `SecretRedactor` scrubbing on `findings_list`, secret/DB blocking in `verify_evidence`, pre-creation ancestor `--workspace-root` jail, and `CapabilitySinkPolicy`.
- **Dual 6-Tab CLI Terminal TUI (`lodestone tui`) & Embedded Loopback Web Console (`lodestone ui`):** Powered by ONE shared `ControlPlaneSnapshot` (+ `FrontiersSnapshot`), `SteeringController` (all `10` Gatekeeper-audited per-bounty steering actions persisted atomically in `0o600` `steering-state.json`), `AlertEngine` (`9` alert kinds with 1-key/1-click remediation), and non-secret `SessionRegistry`. `lodestone tui` runs on `crossterm 0.29` with DEC 2026 flicker-free frames, `< 10 ms` async PTY responsiveness, Live Activity feed, `?` overlay isolation, 2-key `x` confirm, `s` steer drawer, CWE-150 scrubbing, CJK display-column alignment, `--once`/`--plain`, and loopback-only `--attach` with auto-CSRF recovery + `127.0.0.2` support (zero local SQLite open); `lodestone ui` binds strictly to loopback (`127.0.0.1:8420`), pins `Host` + port, enforces single-header CSPRNG `X-Lodestone-Csrf` + `Origin` + `Sec-Fetch-Site` + `64 KiB` body limit, unified security headers across all **`16` routes** incl. `GET /api/frontiers`, `GET /api/graph/ego`, `/favicon.ico` `204`, `BroadcastChannel` SSE (`Semaphore(16)`), CSRF restart banner, `< 4 KB` zero-`innerHTML` SVG Ego Graph, and **`59.3 KB (< 60 KB)`** zero-CDN `.textContent`-only rendering.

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

<div align="center">
  <img alt="LODESTONE 2 GB Small-Pod Resource Envelope and Verified Sub-Millisecond Pure-Safe-Rust Latency Benchmarks" src="assets/diagrams/small-pod-benchmarks.svg" width="100%" />
  <p><sub><strong>Verified Release Performance &amp; 2 GB Small-Pod Envelope</strong> · All 10 mathematical and micro-AI engines execute in sub-millisecond pure safe Rust while hardened <code>2 GB</code> Docker cgroup v2 daemon peaks stay at <code>7.71 MiB</code> (<code>0.38%</code> of ceiling) and full 9-crate <code>demo</code> peaks at <code>12.74 MiB</code> (<code>0.62%</code>).</sub></p>
</div>

Measured directly on unloaded Linux (`x86_64`, `rustc 1.96.0`, stripped LTO `--release`, `#![forbid(unsafe_code)]`, 3-run back-to-back medians + hardened `2 GB` Docker cgroup v2 + LLVM source-based coverage; full per-crate & container breakdown in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)):

| Metric | Verified `--release` Median | Target Budget / Hardened `2 GB` Docker & Verification |
| :--- | :---: | :--- |
| **Workspace Tests (All 9 Crates, 30 Suites)** | **`1,108 / 1,108 PASS`** | `0` failed, `0` ignored, `0` warnings, `0` `unsafe`, `0` panics, `0` GH013 literals |
| **LLVM Production Line Coverage (`excl. #[cfg(test)]`)** | **`95.08%`** (`96.20%` Raw Line) | `95.54%` Region · ALL `76/76` library/module files `>= 90.26%` Prod Line |
| **Adversarial & Static Safety Audit** | **`0` Open Defects** | **`45/45` Wave C/E findings closed** (`0` Crit / `0` High / `0` Med / `0` Low) |
| **Stripped Release Binary (`target/release/lodestone`)** | **`22.06 MiB`** (`23,129,688` B) | Single pure-safe-Rust + bundled SQLite v5/FTS5 binary (`lodestone:local` image `124.97 MiB`) |
| **Hardened `2 GB` Docker Cgroup v2 `memory.peak`** | **`7.71 MiB`** (`daemon` 1-cycle) | `0.38%` of `2,048 MiB` (`doctor`: `4.71`, `ui+tui`: `9.47`, `bench`: `11.42`, `demo`: `12.74 MiB`) |
| **Control Plane Snapshot (`Arc` TTL / Cold) & SQLite EQP** | **`0.297 ms`** (`6,700x`) / `46.98 ms` | **`62/62` SQLite EQP (`0 SCAN`, `0 TEMP B-TREE`)** · WAL storm `16.09 MiB` (`55.2x` cut) |
| Tier-0 + Tier-1 Steady RSS (`VmRSS`) | **`10.06 MiB`** (`9.941 – 10.359`) | `<= 50 MiB` budget (`5.0x` headroom; Docker `10.34 MiB`) |
| Collapsing-Bandit Whittle Rescan Index | **`29.36 ns / asset`** (`28.83 – 29.51`) | `< 50 ns`; verified exact vs 2001-grid Bellman DP oracle |
| **F6** ONS e-Process + e-CUSUM (`e_value_ns_per_probe`) | **`129.89 ns`** (`127.71 – 133.40`) | **`7.15x` faster** · Dual Ville martingales + Page e-CUSUM stress detector |
| **F1** Hawkes/Weibull Race (`competition_us_per_asset`) | **`3.45 us`** (`3.420 – 3.578`) | **`63.9x` faster** · Closed-form Weibull + incomplete-gamma + Newton-Raphson |
| **F4** Joint EIG & Policy Matrix (`eig_policy_us_per_asset`) | **`11.13 us`** (`10.17 – 11.17`) | **`1.52x` faster** · Shannon EIG-ROI + passive RBAC/ABAC/BOLA solver |
| **F2** 6-Axis Posture Drift (`posture_drift_us_per_snapshot`) | **`13.34 us`** (`12.56 – 13.82`) | +6 strict RFC parsers & `-98.4%` RAM (lattice + JSD + Wasserstein-1 + Page-Hinkley) |
| **F5** Shapley + Root-Cause (`shapley_cluster_us_per_graph`) | **`45.19 us`** (`44.94 – 45.19`) | **`4.61x` faster** (`N=13` cyclic `18.82 ms` = `32.2x` via Tarjan SCC!) |
| Tier-1 LeJEPA Forward Pass (`109,711` params) | **`51.84 us`** (`50.25 – 53.25`) | `< 100 us` (pure safe Rust, zero SIMD `unsafe`, `6.71 ms` 64-batch step) |
| **F3** FIDES Blast-Radius (`blast_radius_us_per_query`) | **`68.82 us`** (`64.94 – 68.98`) | `38.4x` faster @ 25k · `O(k log P)` inverted index + incremental `HHI` |
| Dinic Min-Cut Choke-Point Remediation Plan | **`84.52 us`** (`82.86 – 93.73`) | **`3.09x` faster** (CSR reuse + iterative Dinic + counterfactual Bayesian drops) |
| `10,000`-Job Lagrangian Knapsack (`knapsack_10k_ms`) | **`0.913 ms`** (`0.905 – 0.920 ms`) | `< 1.0 ms` (`10.1x` faster on tight 50k budgets) |
| DoS Parser Hardening (PEM Excavator / GraphQL SDL) | **`4.88 ms`** / **`77.01 ms`** | **`2,882x`** / **`~3,870x` faster** linear-time adversarial input parsers |
| Live Read-Only Chaos Public Index (`chaos sync --dry-run`) | **`773` entries (`507` paid)** | Zero API keys; conditional `ETag`/`Last-Modified` polling |

---

## Optional 11-Tool Public Sibling Security Suite Bridges

LODESTONE runs 100% standalone and auto-discovers up to `11` optional public sibling tools under `LODESTONE_SUITE_ROOT` (`$SUITE_ROOT`) via `lodestone doctor`, enforcing a strict zero-overlap delegation contract (full matrix & safety contracts in [`docs/ECOSYSTEM_INTEGRATION.md`](docs/ECOSYSTEM_INTEGRATION.md)):
`asmie` (local Tier-2 JSON SLM), `boresight` (read-only CTI + canonical LE 2M Chaos seeder), `bounty-report-studio` (6-step offline CVD pipeline), `bulkhead` (`--ebpf-mode userspace` host containment), `caisson` (C7 Wasm declassifier), `caplock` (`:8788` L7 capability/LLM proxy), `ironforge` (Datalog `SBM/v1` AuthZ-drift), `L.A.Z.A.R.U.S.` (`allow.txt` + HMAC `allow.sig`), `L.A.Z.A.R.U.S.-GYM` (GGUF + `llama-server`), offline-only `metamorph` (`validate --strict` / `export`), and `shearwall` (`attack-sim` kill-graphs + suite export).

---

## Complete Documentation Library

- **Top-Level Engineering & Security:** [`CHANGELOG.md`](CHANGELOG.md) · [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`THREAT_MODEL.md`](THREAT_MODEL.md) · [`SECURITY.md`](SECURITY.md) · [`AGENTS.md`](AGENTS.md) · [`LICENSE`](LICENSE)
- **Brand Identity, Visual System & SEO:** [`docs/BRAND_IDENTITY.md`](docs/BRAND_IDENTITY.md) · [`docs/BRAND_AND_SEO.md`](docs/BRAND_AND_SEO.md) · [`assets/lodestone-banner.svg`](assets/lodestone-banner.svg) · [`assets/lodestone-logo.svg`](assets/lodestone-logo.svg) · [`assets/lodestone-icon.svg`](assets/lodestone-icon.svg)
- **AI-Agent & Machine-Readable References:** [`llms.txt`](llms.txt) · [`llms-full.txt`](llms-full.txt) · [`CITATIONS.bib`](CITATIONS.bib)
- **Portable 3-Skill Agent Suite (`skills/`):**
  - [`skills/lodestone/SKILL.md`](skills/lodestone/SKILL.md): Master Orchestrator Skill (27-tool LEANE MCP, Dual TUI/Web, Adaptive Local+Frontier AI, Gatekeeper, 6 SOTA Frontiers)
  - [`skills/lodestone-triage-and-steering/SKILL.md`](skills/lodestone-triage-and-steering/SKILL.md): Live Alert Triage, 10-Action Stuck-Bounty Steering, 4-Lane Auth Batching, Competition Race, Posture Drift & Role-Policy Audit
  - [`skills/lodestone-collision-and-chains/SKILL.md`](skills/lodestone-collision-and-chains/SKILL.md): Prior-Art Collision Avoidance, FIDES Blast-Radius, Bayesian Min-Cut, Shapley CVD Clustering & Cryptographic CVD
- **Deep Technical Manuals (`docs/`):**
  - [`docs/VISUAL_ARCHITECTURE.md`](docs/VISUAL_ARCHITECTURE.md): **360° Visual Architecture, Actors, Blocks & Interop Atlas** — **5 bespoke vector SVG schematics + 20 interactive GFM Mermaid diagrams** grounded 100% in source code
  - [`docs/MATHEMATICS.md`](docs/MATHEMATICS.md): Full derivations (`EV_0`, Cholesky Bandit, Whittle, Rarity, ValuePerStep, Knapsack, STADS, Venn-Abers, Conformal Risk Control, Noisy-OR BAG + Dinic Min-Cut, Collision Avoidance, all 6 SOTA Frontiers & Merkle v2)
  - [`docs/MICRO_AI.md`](docs/MICRO_AI.md): Pure-safe-Rust LeJEPA+SIGReg, 3-head MPC, Native/ONNX Laya, local SLMs, Opt-In Frontier API-Key LLMs (`OpenAI`/`Anthropic`/`Gemini`/`OpenAiCompatible`) & `AdaptiveTierSelector`
  - [`docs/CHAOS_AND_SCOPE.md`](docs/CHAOS_AND_SCOPE.md): Indexed `CompiledScopeAst`, 9 connectors + `security.txt`, zero-key Chaos streaming differ, Boresight 2M seeder, C2SP Static CT, Smart Auth Footprinting & sibling policy export
  - [`docs/SMALL_POD_OPERATIONS.md`](docs/SMALL_POD_OPERATIONS.md): `2 GB`/`4 GB`/`8 GB` profiles, cgroup watchdog, SQLite WAL v5 + FTS5, Docker/systemd, steering persistence & brokerless CRDT fleet sync
  - [`docs/ECOSYSTEM_INTEGRATION.md`](docs/ECOSYSTEM_INTEGRATION.md): Exact 11-tool public sibling suite zero-overlap delegation matrix, safety contracts & OWASP OAM correlation
  - [`docs/MCP_AND_AGENTS.md`](docs/MCP_AND_AGENTS.md): 27-tool LEANE MCP `2025-11-25` (`22` core / `5` full) wire spec, FIDES/CaMeL + `BehavioralGatekeeper` trust boundary & Dual CLI+Web TUI architecture
  - [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): Reproducible release benchmarks, memory ledger & scientific ablation protocols
  - [`docs/REFERENCES.md`](docs/REFERENCES.md): Annotated paper traceability & autonomous security benchmark lessons
- **Architecture Decision Records (`docs/adr/`):** [`ADR-0001`](docs/adr/ADR-0001-pure-safe-rust-no-c-tls.md) · [`ADR-0002`](docs/adr/ADR-0002-flat-star-9-crate-dag.md) · [`ADR-0003`](docs/adr/ADR-0003-brokerless-sqlite-wal-and-crdt-sync.md) · [`ADR-0004`](docs/adr/ADR-0004-cpu-first-lejepa-mpc-over-cloud-llms.md) · [`ADR-0005`](docs/adr/ADR-0005-zero-auto-submission-and-blind-3x1-oracles.md) · [`ADR-0006`](docs/adr/ADR-0006-fides-camel-information-flow-control.md) · [`ADR-0007`](docs/adr/ADR-0007-conformal-risk-control-and-whittle-rescan.md) · [`ADR-0008`](docs/adr/ADR-0008-bayesian-noisy-or-and-min-cut-chokepoints.md) · [`ADR-0009`](docs/adr/ADR-0009-behavioral-gatekeeper-and-unified-dual-tui.md) · [`ADR-0010`](docs/adr/ADR-0010-adaptive-local-first-small-ai-and-opt-in-frontier-llm.md)
