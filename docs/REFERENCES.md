# Scientific References & Standards Traceability

Every mathematical primitive, calibration guard, graph-theoretic solver, information-flow boundary, and wire format in **LODESTONE** is grounded in peer-reviewed research or published Internet/security standards. Machine-readable BibTeX entries for all references live in [`CITATIONS.bib`](../CITATIONS.bib).

---

## 1. Conformal Risk Control & Distribution-Free Calibration (`lodestone-ai`)

| Reference | Identifier | Implemented In | Role in LODESTONE |
| :--- | :--- | :--- | :--- |
| Angelopoulos, Bates, Fisch, Lei, Schuster (ICLR 2024 Spotlight), *Conformal Risk Control* | `arXiv:2208.02814` | `crates/lodestone-ai/src/calibration.rs` (`ConformalRiskController`) | Computes exact finite-sample alert threshold $\hat{\lambda}$ controlling expected false-alert loss $\mathbb{E}[L_{n+1}(\hat{\lambda})] \le \alpha$ over a bounded sliding window (`W = 256`). |
| Angelopoulos, Candès, Tibshirani (NeurIPS 2023), *Conformal PID Control for Time Series Prediction* | `arXiv:2307.16895` | `crates/lodestone-ai/src/calibration.rs` (`ConformalRiskController`) | Online proportional-integral threshold adaptation preserving long-run false-alert rate under non-stationary WAF deployments, CDN updates, and seasonal scope shifts. |
| Gibbs & Candès (NeurIPS 2021), *Adaptive Conformal Inference Under Distribution Shift* | `arXiv:2106.00170` | `crates/lodestone-ai/src/calibration.rs` | Theoretical basis for online step-size tracking of conformal quantiles under distribution shift. |
| Vovk & Petej (UAI 2014), *Venn-Abers Predictors*; Vovk, Petej & Fedorova (NeurIPS 2015), *Large-Scale Probabilistic Predictors* | `arXiv:1211.0025`, `arXiv:1511.00213` | `crates/lodestone-ai/src/calibration.rs` (`VennAbersCalibrator`, `pava_isotonic`) | Pure-safe-Rust `O(N log N)` PAVA isotonic regression emitting multi-probabilistic bounds $(p_0, p_1)$, minimax $p_{\text{cal}}$, and epistemic width $u_{\text{va}} = |p_1 - p_0|$ for Tier-2 escalation gating. |

---

## 2. Self-Supervised Latent World Models & System-1 Decision Models (`lodestone-ai`)

| Reference | Identifier | Implemented In | Role in LODESTONE |
| :--- | :--- | :--- | :--- |
| Balestriero & LeCun (Nov 2025), *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics* | `arXiv:2511.08544` | `crates/lodestone-ai/src/lejepa.rs` (`LeJepaWorldModel`) | Provably optimal isotropic Gaussian latent geometry via **SIGReg** (Sketched Isotropic Gaussian Regularization), eliminating EMA teachers, stop-gradients, and contrastive negative pairs in a `109,711`-parameter pure-safe-Rust CPU model. |
| Klindt, LeCun & Balestriero (May 2026), *When Does LeJEPA Learn a World Model?* | `arXiv:2605.26379` | `crates/lodestone-ai/src/lejepa.rs` | Theoretical conditions for action-conditioned world modeling and linear-probe fidelity in LeJEPA latent spaces. |
| Epps & Pulley (Biometrika 1983), *A Test for Normality Based on the Empirical Characteristic Function* | DOI `10.1093/biomet/70.3.723` | `crates/lodestone-ai/src/lejepa.rs` (`SIGREG_Q_NODES`, `SIGREG_TARGET_CF`, `SIGREG_W_NODES`) | `M = 32` random 1D unit projections integrated over `K = 17` quadrature nodes via trigonometric angle-addition recurrence. |
| Assran, Bardes, LeCun et al. (Jun 2025), *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning* | `arXiv:2506.09985` | `crates/lodestone-ai/src/mpc.rs` (`JepaMpcPlanner`) | Action-conditioned counterfactual rollout in latent space over `12` closed authorized `ProbeAction`s using a 3-head bootstrapped predictor ensemble (`Q_mpc`). |
| dos Santos Barbosa (Sep 2026), *Calibrated Decision Models for Autonomous Penetration-Testing Harnesses: JEV and Laya as System One Decision Layers* | `arXiv:2609.28940` | `crates/lodestone-ai/src/system_one.rs` (`SystemOneDecider`, `NativeJepaLayaDecider`, `HttpLayaSystemOneDecider`) | Non-autoregressive single-pass `Bool`/`Choice`/`Score` adjudication avoiding free-form LLM hallucination and inflated severity scores. |
| Nandakishore (Sep 2026), *Laya as a Typed Probabilistic Assessor: Calibration and Selective Escalation*; *Just Ask Jev* (Sep 2026) | `arXiv:2609.33843`, `arXiv:2609.29429` | `crates/lodestone-ai/src/system_one.rs`, `router.rs` | Strictly proper scoring calibration and uncertainty-gated selective escalation from Tier 1 (`~50 us`) to Tier 1.5/2/3 (`H_norm >= 0.35` or `u_va >= 0.25`). |

---

## 3. Restless Bandits, Optimal Stopping & Resource Allocation (`lodestone-valuation`)

| Reference | Identifier | Implemented In | Role in LODESTONE |
| :--- | :--- | :--- | :--- |
| Whittle (1988), *Restless Bandits: Activity Allocation in a Changing World* | DOI `10.2307/3214163` | `crates/lodestone-valuation/src/whittle.rs` | Foundational index-policy theory for scheduling restless assets whose hidden exposure state evolves passively between scans. |
| Mate, Killian, Xu, Perrault & Tambe (NeurIPS 2020), *Collapsing Bandits and Their Application to Public Health Interventions* | `arXiv:2007.04432` | `crates/lodestone-valuation/src/whittle.rs` (`WhittleRescanIndex`) | Exact `O(1)` (`~30 ns`/asset) closed-form Whittle index for 2-state belief-collapsing Markovian arms (`Stable` vs `Drifted`), verified against a 2001-grid Bellman DP oracle. |
| Avrachenkov & Borkar (Automatica 2022), *Whittle Index Based Q-Learning*; Wang, Xu, Taneja & Tambe (2022), *Optimistic Whittle Index Policy* | `arXiv:2004.14427`, `arXiv:2205.15372` | `crates/lodestone-valuation/src/whittle.rs` (`BetaTransitionCounts`) | Online learning of unknown per-`(program_id, AssetKind)` drift transition kernels $(p_{01}, p_{11})$ via conjugate Beta updates. |
| Böhme (ACM TOSEM 2018), *STADS: Software Testing as Species Discovery* | `arXiv:1803.02130` | `crates/lodestone-valuation/src/stopping.rs` (`OptimalStoppingTracker`) | Bounded `128`-slot + `256 B` overflow behavioral species sketch halting low-yield probing on static/saturated hosts. |
| Good (Biometrika 1953); Chao (Scand. J. Stat. 1984); Weitzman (Econometrica 1979) | DOI `10.1093/biomet/40.3-4.237`, DOI `10.2307/1910412` | `crates/lodestone-valuation/src/stopping.rs` | Smoothed Good-Turing novelty $p_{\text{new}}$, bias-corrected Chao1 residual richness $S_{\text{rem}}$, and Pandora's Box opportunity-cost stopping against Knapsack shadow price $\lambda_{\text{alt}}$. |

---

## 4. Capability-Based Information-Flow Control (`lodestone-core`)

| Reference | Identifier | Implemented In | Role in LODESTONE |
| :--- | :--- | :--- | :--- |
| Debenedetti, Shumailov, Carlini, Tramèr et al. (Google DeepMind / ETH Zurich, Mar 2025), *Defeating Prompt Injections by Design* (CaMeL) | `arXiv:2503.18813` | `crates/lodestone-core/src/ifc.rs` (`CapabilitySinkPolicy`, `Trusted<T>`, `Untrusted<T>`) | Architectural control-flow vs data-flow separation: untrusted remote target bytes cannot influence HTTP target selection, subprocess `argv`, policy export, or MCP file paths. |
| Costa, Köpf, Russinovich et al. (Microsoft Research, May 2025), *Securing AI Agents with Information-Flow Control* (FIDES) | `arXiv:2505.23643` | `crates/lodestone-core/src/ifc.rs` (`FidesLabel`, `FidesLabel::join`, `Declassified<T>`, `nonce_fence_untrusted`) | Monotone `(Confidentiality, Integrity)` security lattice enforced deterministically in Rust outside any LLM, plus deterministic HTTP declassification and per-call CSPRNG nonce fencing. |

---

## 5. Bayesian Attack Graphs, Min-Cut Remediation & Priors (`lodestone-evidence`)

| Reference | Identifier | Implemented In | Role in LODESTONE |
| :--- | :--- | :--- | :--- |
| Ou, Govindavajhala & Appel (USENIX Security 2005), *MulVAL: A Logic-Based Network Security Analyzer* | USENIX Security '05 | `crates/lodestone-evidence/src/chains.rs`, `lodestone-bridges` (`ironforge`) | Compositional multi-stage reasoning uniting configuration, exposure, and white-box logic facts. |
| Poolsappasit, Dewri & Ray (IEEE TDSC 2012), *Dynamic Security Risk Management Using Bayesian Attack Graphs* | DOI `10.1109/TDSC.2011.34` | `crates/lodestone-evidence/src/chains.rs` (`BayesianRiskPropagator`) | Noisy-OR marginal compromise propagation $P(v) = 1 - (1 - p_{\text{leak}})\prod_{u \in pa(v)}(1 - P(u)p_{uv})$ across multi-layer graphs. |
| Muñoz-González, Sgandurra, Barrère & Lupu (IEEE TDSC 2019), *Exact Inference Techniques for the Analysis of Bayesian Attack Graphs* | DOI `10.1109/TDSC.2016.2627033`, `arXiv:1510.02427` | `crates/lodestone-evidence/src/chains.rs` | Exact 1-pass topological propagation on DAGs and Knaster-Tarski monotone fixed-point convergence on cyclic subgraphs. |
| Guo, Ward, Neumann, Neumann & Nguyen (AAAI 2023), *Scalable Edge Blocking Algorithms for Defending Active Directory Style Attack Graphs* | `arXiv:2212.04326` (+ FPT `arXiv:2112.13175`) | `crates/lodestone-evidence/src/chains.rs` (`ChokePointMinCutAnalyzer`) | Vertex-split $S \to T$ Dinic's Max-Flow/Min-Cut (`FLOW_INF` on structural infrastructure, finite effort on remediable vertices) + single-node counterfactual $\Delta R(v)$ choke-point ranking. |
| Jacobs, Romanosky, Suciu, Edwards & Sarabi (2023), *Exploit Prediction Scoring System (EPSS v3)* | `arXiv:2302.14172` | `crates/lodestone-evidence/src/chains.rs` (`BoresightCvePrior`), `lodestone-bridges::boresight` | Calibrated empirical exploitation probabilities powering edge weights and Noisy-OR transition likelihoods. |
| OWASP Amass Open Asset Model (OAM); FIRST CVSS v4.0; CISA KEV | `owasp-amass/open-asset-model`, FIRST CVSS 4.0 | `crates/lodestone-core/src/types.rs` (`OamEntityKind`, `OamRelation`), `chains.rs` (`export_oam_json`) | Closed 13-entity / 14-relation OAM taxonomy (`lodestone.oam-graph/v1`) validated via `is_valid_oam_relation`. |

---

## 6. Empirical Lessons from Autonomous Security Benchmarks (2024–2026)

LODESTONE is an authorized, scope-governed autonomous pentesting and bug bounty framework (zero uncontrolled destructive payloads, zero automated submission), and its control-plane design directly addresses the failure modes documented across major autonomous security benchmarks:

1. **Context Loss & Infinite ReAct Loops — PentestGPT (`arXiv:2308.06782`, USENIX Security 2024) & AutoPT (`arXiv:2411.01236`, IEEE TIFS 2025):**
   Free-form ReAct agents lose strategic coherence over long horizons and spin in unproductive loops. AutoPT showed that constraining reasoning inside an explicit Finite State Machine (FSM) dramatically outperforms unconstrained prompting. LODESTONE codifies this in `lodestone-core::HypothesisLedger` (immutable terminal states, DFS cycle prevention, per-hypothesis probe budgets) and `lodestone-valuation::OptimalStoppingTracker` (STADS stopping).
2. **Economic Impact Over Raw Finding Count — BountyBench (`arXiv:2505.15216`, May 2025):**
   Evaluating security systems by real-world dollar impact rather than raw alert volume exposes how much compute naive scanners waste on low-value noise. LODESTONE's Tier-0 engine optimizes **Expected Net USD per Normalized Pod-Second (`$/ps`)**, blending Empirical-Bayes payout tables, safe-harbor/SLA multipliers, `24x24` contextual bandits with log-USD residual attribution, and `20/10/70` Lagrangian Knapsack scheduling.
3. **Deterministic Verification & False-Positive Control — Cybench (`arXiv:2408.08926`, ICLR 2025), CyberGym (`arXiv:2506.02548`, Jun 2025) & MAPTA (`arXiv:2508.20816`, Aug 2025):**
   Multi-agent harnesses only become operationally trustworthy when paired with deterministic validation oracles and strict false-positive rejection. LODESTONE enforces proof-sealed `OracleProofReceipt` (`>= 2/3` positive replays + rejected negative control via `ScopedHttpClient`), verdict-stripped `BlindCritic`, `FindingStormBreaker`, and finite-sample `ConformalRiskController` (`alpha = 0.05`)—halting every finding strictly at `FindingStatus::PendingHumanReview`.
4. **Calibrated System-1 Layers Over Uncalibrated LLM Judges — JEV/Laya (`arXiv:2609.28940`, `arXiv:2609.33843`, Sep 2026):**
   Single-pass calibrated decision primitives (`Bool`/`Choice`/`Score`) eliminate prose parsing fragility and overconfident severity inflation at sub-millisecond CPU latency (`~50 us` in LODESTONE's pure-safe-Rust `LeJepaWorldModel`), escalating to optional local SLMs only when `H_norm >= 0.35` or Venn-Abers width `u_va >= 0.25`.

---

## 7. SOTA Frontier Mathematical Foundations (`competition`, `posture_drift`, `eig_policy`, `shapley_cluster`, `e_value`)

| Reference | Identifier | Implemented In | Role in LODESTONE |
| :--- | :--- | :--- | :--- |
| Hawkes (Biometrika 1971), *Spectra of Some Self-Exciting and Mutually Exciting Point Processes* | DOI `10.1093/biomet/58.1.83` | `crates/lodestone-valuation/src/competition.rs` (`CompetitionEngine`) | Sub-critical self-exciting hunter crowd-arrival intensity (`alpha / beta <= 0.95`) coupled with adaptive 8-point GL Weibull-Hawkes survival (`P_first_mover`, `first_mover_half_life_hours`). |
| Lindley (Ann. Math. Stat. 1956), *On a Measure of the Information Provided by an Experiment* | DOI `10.1214/aoms/1177728069` | `crates/lodestone-valuation/src/eig_policy.rs` (`ExpectedInformationGainPlanner`) | Bayesian optimal experimental design computing exact Shannon Expected Information Gain (`EIG_ROI`) over joint multi-hypothesis belief simplices. |
| Page (Biometrika 1954), *Continuous Inspection Schemes* | DOI `10.1093/biomet/41.1-2.100` | `crates/lodestone-runner/src/posture_drift.rs` (`PageHinkleyDetector`), `lodestone-valuation/src/e_value.rs` | Sequential cumulative-sum change-point detection catching slow multi-deploy "boiling-frog" posture erosion and origin compliance stress. |
| Shapley (1953), *A Value for $n$-Person Games* | DOI `10.1515/9781400881970-018` | `crates/lodestone-evidence/src/shapley_cluster.rs` (`ShapleyChainAttributor`) | Exact Gray-code (`|N| <= 12`) & stratified antithetic MC (`13 <= |N| <= 128`) cooperative attribution over `BayesianRiskPropagator` multi-hop chains. |
| Grabisch & Roubens (Int. J. Game Theory 1999), *An Axiomatic Approach to the Concept of Interaction Among Players in Cooperative Games* | DOI `10.1007/s001820050125` | `crates/lodestone-evidence/src/shapley_cluster.rs` (`ShapleyChainAttributor`, `RootCauseClusterer`) | Dual pairwise Shapley Interaction Index $I_{ij}^{\text{chain}}$ certifying super-additive serial compound chains ($I_{ij} > 0$) and guiding causal CVD consolidation. |
| Wang & Ramdas (JRSS-B 2022), *False Discovery Rate Control with e-Values* | DOI `10.1111/rssb.12489`, `arXiv:2009.02824` | `crates/lodestone-valuation/src/e_value.rs` (`FleetEbhController`) | Finite-sample fleet-wide e-BH `FdrCertificate` guaranteeing $\text{FDR} \le \alpha_{\text{fdr}}$ under arbitrary unknown correlation across endpoints and programs. |
| Grünwald, de Heide & Koolen (JRSS-B 2024), *Safe Testing* | DOI `10.1093/jrsssb/qkae011`, `arXiv:1906.07801` | `crates/lodestone-valuation/src/e_value.rs` (`HypothesisEProcess`) | Anytime-valid e-variables and optional-stopping/continuation guarantees immune to adaptive peeking and pod preemption. |
| Waudby-Smith & Ramdas (JRSS-B 2024), *Estimating Means of Bounded Random Variables by Betting* | DOI `10.1093/jrsssb/qkad009`, `arXiv:2010.09686` | `crates/lodestone-valuation/src/e_value.rs` (`HypothesisEProcess`) | Online-Newton-Step (ONS) betting-score test martingales gating `AwaitingOracle` (`3x+1` verification) and dual Ville futility pruning. |
| Shin, Ramdas & Rinaldo (NEJSDS 2023), *E-Detectors: A Nonparametric Framework for Sequential Change Detection* | DOI `10.51387/23-NEJSDS51`, `arXiv:2203.03532` | `crates/lodestone-valuation/src/e_value.rs` (`ComplianceStressMartingale`) | Nonparametric Page e-CUSUM change-point e-detector monitoring passive per-origin `429`/`5xx`/latency streams with bounded false-pause probability. |

---

## 8. Systems Algorithms & Internet Standards

- **Jump Consistent Hash:** Lamping & Veach (`arXiv:1406.2294`) -> `crates/lodestone-core/src/shard.rs` (`ShardConfig`, zero-memory deterministic shard ownership).
- **$P^2$ Streaming Quantiles:** Jain & Chlamtac (CACM 1985) -> `crates/lodestone-ai/src/lejepa.rs` (`P2Quantile` online median/MAD energy normalization in `O(1)` memory).
- **Cryptographic & Wire Standards:**
  - **RFC 8785 (JCS):** Direct `JcsSerializer` (`crates/lodestone-core/src/jcs.rs`) using `ryu-js`, UTF-16 code-unit key ordering, and non-finite rejection.
  - **RFC 6962 (Merkle Hash Tree v2):** Domain-separated `0x00` leaf / `0x01` interior nodes (BLAKE3 + SHA-256) with odd-node promotion and inclusion proofs (`lodestone-core::jcs`, `lodestone-evidence::merkle`).
  - **RFC 9110 (HTTP Semantics):** `ScopeEgressProxy` (`CONNECT` + HTTP framing, `Retry-After` IMF-fixdate parsing in `lodestone-runner::gcra`).
  - **RFC 9116 (`security.txt`):** `SecurityTxtFetcher` (`lodestone-scope::connectors`).
  - **C2SP Static CT API (`c2sp.org/static-ct-api`):** Pure-Rust `StaticCtMonitor` (`lodestone-runner::static_ct`).
  - **OASIS SARIF 2.1.0:** `emit_sarif_json` (`lodestone-evidence::sarif`).
