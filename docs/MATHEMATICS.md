# LODESTONE Mathematical Foundations

This document specifies the exact equations, invariants, numerical-stability guarantees, and asymptotic complexities implemented in `lodestone-valuation`, `lodestone-ai`, `lodestone-evidence`, and `lodestone-core`. Every algorithm runs in 100% pure safe Rust (`#![forbid(unsafe_code)]`) on CPU with zero external BLAS, LAPACK, or GPU dependencies and zero runtime panics on `NaN`/`±Inf` inputs.

> **Visual Reference:** See end-to-end dataflow diagrams in [`docs/VISUAL_ARCHITECTURE.md`](VISUAL_ARCHITECTURE.md) — specifically [Diagram 5 (Quantitative Valuation, Rarity and Min-Step Planning)](VISUAL_ARCHITECTURE.md#5-quantitative-valuation-rarity-exploration-and-min-step-planning), [Diagram 7 (Conformal PID Calibration Loop)](VISUAL_ARCHITECTURE.md#7-adaptive-tier-escalation-egress-redaction-and-conformal-pid-loop), [Diagram 10 (Prior-Art Collision Pivoting)](VISUAL_ARCHITECTURE.md#10-prior-art-duplicate-collision-avoidance-and-4-non-colliding-pivots), [Diagram 11 (Bayesian Noisy-OR & Dinic Min-Cut)](VISUAL_ARCHITECTURE.md#11-evidence-integrity-bayesian-min-cut-risk-and-zero-auto-submit-cvd), and [Diagrams 18–20 (All 6 Non-Overlapping SOTA Frontier Engines)](VISUAL_ARCHITECTURE.md#18-frontier-1-and-6-hawkes-weibull-duplicate-race-sla-liquidity-and-anytime-valid-e-processes).

---

## 1. Tier-0 Quantitative Expected-Value Scoring (`lodestone-valuation::ev`)

For every candidate `(program p, asset a, recent deltas Δ, stage s)`, `EvScorer` computes **Expected Net USD per Normalized Pod-Second (`$/ps`)**:

$$\text{EV}_0(p, a, s) = \frac{V_{\text{prog}}(p, a) \cdot M_{\Delta}(a, t) \cdot R_{\text{surf}}(a) \cdot P_{\text{tech}}(a) \cdot \hat{p}_{\text{hit},0}(s)}{C_{\text{scan}}(p, a, s)}$$

### 1.1 Program Value $V_{\text{prog}}(p, a)$

- **Empirical-Bayes Severity Shrinkage:** Let $n = [n_{\text{low}}, n_{\text{med}}, n_{\text{high}}, n_{\text{crit}}]$ be historical severity counts with global prior $\pi_0 = [0.35, 0.42, 0.18, 0.05]$ and shrinkage pseudo-count $\tau_\pi = 10.0$:
  $$\hat{\pi}_k = \frac{n_k + \tau_\pi \pi_{0,k}}{\sum_j n_j + \tau_\pi}, \qquad \bar{B}_p = \sum_{k=0}^{3} \hat{\pi}_k B_{p,k}$$
  For non-bounty VDP programs, $\bar{B}_p = \gamma_{\text{VDP}} \cdot B_{\text{floor}}$ (`vdp_multiplier = 0.05`, or `0.0` under `ValuationConfig::strict_cash_roi()`).
- **Safe Harbor, SLA Decay & Duplicate Survival:** Incorporates safe-harbor multipliers (`Full = 1.08`, `Partial = 1.03`, `None = 0.92`), hyperbolic triage/bounty SLA decay $(\eta_1 = 0.25, \eta_2 = 0.10)$, and freshness-adjusted duplicate survival using $f_{\text{new,max}} \in [0, 1]$ (`kappa_fresh = 0.75`).

### 1.2 Bounded Causal Delta Multiplier $M_{\Delta}(a, t)$

Exhaustively parameterized over all `21` variants of `DeltaEventKind` (`A_e` amplitude, `h_e` half-life in hours; e.g., `AuthSchemeRemoved: (3.8, 18h)`, `ChaosSubdomainsChanged: (2.8, 36h)`, `ScopeAssetAdded: (3.5, 48h)`):

$$M_{\Delta}(a, t) = 1 + M_{\max} \cdot \tanh\!\left(\frac{1}{M_{\max}} \sum_{e \in \Delta(a)} A_e \cdot 2^{-\Delta t_e / h_e}\right) \in [1.0,\; 1 + M_{\max}]$$

Default $M_{\max} = 6.0$ bounds $M_{\Delta} \in [1.0, 7.0]$, preventing burst events from saturating scheduling queues. Exponents $< -100$ short-circuit to `0.0` to avoid subnormal FP slowdowns.

### 1.3 Surface Richness, Tech Prior & Scan Cost

- **Surface Richness:** $R_{\text{surf}}(a) = \exp(\text{clamp}(\sum w_i x_i, -1.6, 1.6)) \in [e^{-1.6}, e^{1.6}]$.
- **Technology Prior:** $P_{\text{tech}}(a) \in [1.0, 4.0]$, hydrated from `boresight` stack-to-CWE empirical rates or explicit TOML overrides.
- **Normalized Scan Cost:** $C_{\text{scan}}(p, a, s)$ combines stage baseline pod-seconds (`[0.20, 0.50, 0.25, 1.20, 0.80, 2.20, 3.50, 6.00]`), rate-limit drag $(1 + r_{\text{ref}} / r_{\max})$, and EWMA `429`/WAF block overhead ($\lambda_{\text{waf}} = 4.0$).

---

## 2. Hierarchical Discounted Beta-Gamma + `24x24` Direct-Cholesky Bandit (`lodestone-valuation::bandit`)

To adapt online without losing Tier-0 interpretability, `ContextualBandit` blends per-`(program, stage)` discounted posteriors with a `24`-dimensional linear contextual residual model:

1. **Discounted Beta-Gamma Arm Posterior ($\gamma = 0.985$):** Empirical shrinkage weight $\rho_{\text{arm}} = n / (n + 20)$ smoothly transitions new programs from global priors to program-specific hit rates.
2. **Direct `24x24` Cholesky SPD Solver:** Rather than maintaining a Sherman-Morrison inverse (which drifts numerically over thousands of updates), `ContextualBandit` maintains the exact Gram matrix $A = \lambda_r I_{24} + M$ and solves $L L^\top \theta = b$ and $L L^\top v = \phi$ directly in `O(d^3 / 3)` (`d = 24`, ~4,600 flops).
3. **Log-USD Residual Attribution:** Targets residual log-ratio $y_{\text{resid}} = \text{clamp}(\ln(\text{realized\_usd\_per\_ps} / \text{EV}_0), -3.0, +3.0)$ (skipping updates when $\text{EV}_0 \le 10^{-9}$) so high-value payouts strictly outrank corroborated low-severity findings and no-signal probes (`$50k > Corroborated > NoSignal`). Supports both `ExploreMode::ThompsonSampling` (async multi-worker diversity) and `ExploreMode::DeterministicLinUcb` (deterministic replay).
4. **ACI Join-Semilattice CRDT Merge (`BanditCrdtState`):** Per-shard additive sufficient statistics (`sum_pulls`, `sum_rewards`, `sum_M`, `sum_b`) merge commutatively, associatively, and idempotently across brokerless pods (with deterministic equal-epoch BLAKE3 tie-breaking).

---

## 3. Closed-Form Collapsing Restless Bandit Whittle Rescan Index (`lodestone-valuation::whittle`)

Based on Whittle (1988) and Mate, Killian, Xu, Perrault & Tambe (NeurIPS 2020, `arXiv:2007.04432`), `WhittleRescanIndex` schedules periodic re-monitoring of quiet assets when no external Chaos or CT delta has fired.

### 3.1 2-State Belief-Collapsing Markov Model

Each asset evolves passively between scans across `Stable (0)` and `Drifted (1)` states with per-`(program_id, AssetKind)` transition probabilities $(p_{01}, p_{11})$ learned online via conjugate Beta counts (`BetaTransitionCounts`, weakly informative forward-indexable prior $\mathbb{E}[p_{01}] = 0.05$, $\mathbb{E}[p_{11}] = 0.80$). After $\Delta t$ passive windows from collapsed observation $b_0 \in \{0, 1\}$, passive belief evolves in closed form:

$$b(\Delta t) = \pi_\infty + (b_0 - \pi_\infty)\delta^{\Delta t}, \qquad \delta = p_{11} - p_{01}, \qquad \pi_\infty = \frac{p_{01}}{1 - p_{11} + p_{01}}$$

### 3.2 Exact $O(1)$ Closed-Form Whittle Index

For forward-threshold indexable arms ($p_{11} \ge p_{01}$, discount factor $\beta \in (0, 1)$, default $\beta = 0.90$), the exact Whittle index $W(b; p_{01}, p_{11}, \beta)$ is:

- If $b \ge \pi_\infty$:
  $$W(b) = \frac{b}{1 - \beta \delta}$$
- If $b \le p_{01}$: $W(b) = b$ (first hitting time $L = 1$).
- If $p_{01} < b < \pi_\infty$:
  $$L(b) = \left\lceil \frac{\ln(1 - b/\pi_\infty)}{\ln \delta} \right\rceil, \qquad S_L = \pi_\infty\!\left(\frac{1 - \beta^{L-1}}{1 - \beta} - \delta\frac{1 - (\beta\delta)^{L-1}}{1 - \beta\delta}\right)$$
  $$W(b) = \frac{1 - \beta^L}{1 - \beta} b - \beta S_L$$

Anti-persistent arms ($p_{11} < p_{01}$) safely fall back to the monotone myopic index $W(b) = b$. The index maps smoothly via a Michaelis-Menten curve into a bounded proactive urgency multiplier:

$$M_{\text{whittle}} = 1 + 2 \cdot \frac{W(b)}{W(b) + W_{\text{scale}}} \in [1.0,\; 3.0]$$

- **Verification & Speed:** Verified numerically against a 2001-grid Bellman dynamic programming oracle across the parameter space; executes in **`29.16 ns/asset`** via branchless paired binary exponentiation (`powu_pair_fast`) with `32 B` per-asset state (`WhittleAssetState`).

---

## 4. Primal-Dual Multidimensional Knapsack Scheduler (`lodestone-valuation::knapsack`)

Allocates finite scheduling-window capacities across 4 pod dimensions `(CPU pod-secs, Net requests, Concurrent RAM <= 70% PodRAM, AI units)` plus hard per-program RPS ceilings in three deterministic slices:

1. **20% Delta Fast-Lane** (`m_delta >= 2.0`),
2. **10% Exploration Floor** (highest contextual epistemic uncertainty $\sigma = \sqrt{\phi^\top A^{-1}\phi}$),
3. **70% EV Exploitation** (plus any unused capacity from slices 1 and 2 so zero pod capacity sits idle while strictly obeying `100%` of every dimension and per-program RPS cap, including exact `0.0` budget/RPS ceilings).

Uses reusable `SchedulerScratch` buffers and partial selection (`select_nth_unstable_by`), scheduling **`10,000` candidate jobs in `0.65 ms`** (`< 1.0 ms` target) and emitting the exact complementary-slackness marginal shadow price $\lambda_{\text{alt}}$ (`$/pod-sec`) directly into STADS optimal stopping.

---

## 5. STADS Good-Turing / Chao1 + Pandora's Box Optimal Stopping (`lodestone-valuation::stopping`)

Based on Böhme (ACM TOSEM 2018, `arXiv:1803.02130`), Good (1953), Chao (1984), and Weitzman (1979), `OptimalStoppingTracker` tracks behavioral species keys:

$$k_{\text{species}} = \text{BLAKE3}\!\left(\lfloor \text{status}/100 \rfloor \,\|\, \text{content\_type} \,\|\, \text{simhash}_{16\text{b}} \,\|\, \text{route\_template}\right)[0..8]$$

inside a bounded `128`-slot frequency sketch plus a `256 B` 2-bit `overflow_sketch` (preventing false novelty inflation on high-diversity APIs):

- **Smoothed Good-Turing Novelty:** $\hat{p}_{\text{new}} = \frac{f_1 + 1}{n + 2} \in (0, 1]$
- **Bias-Corrected Chao1 Residual Richness:** $\hat{S}_{\text{rem}} = \frac{f_1 \max(f_1 - 1, 0)}{2(f_2 + 1)}$ (exact `f1 == 1` guard)
- **Estimated Behavioral Coverage:** $\hat{C} = \frac{S_{\text{obs}}}{S_{\text{obs}} + \hat{S}_{\text{rem}} + 10^{-9}}$
- **Value-of-Information Stopping Criterion:**
  $$\text{VoI}(a, s) = V_{\text{prog}}(p, a) \cdot \hat{p}_{\text{new}} \cdot p_{\text{vuln}|\text{new}}(s) \cdot \sqrt{1 - \hat{C}}$$
  Once $n_{\text{probes}} \ge n_{\min}(s)$, probing halts (`StoppingDecision::OptimalStop`) if either $\text{VoI} / \Delta c < \tau_{\text{stop}} \lambda_{\text{alt}}$ ($\tau_{\text{stop}} = 0.50$) or `consecutive_zero_novelty >= 6`, crediting cumulative `pod_hours_saved`.

---

## 6. Distribution-Free Venn-Abers & Conformal Risk Control (`lodestone-ai::calibration`)

### 6.1 Sliding-Window Inductive Venn-Abers (`VennAbersCalibrator`)

Implements pure-safe-Rust `O(N log N)` Pool-Adjacent-Violators Algorithm (`pava_isotonic`, zero `.expect()`, safe on `±Inf` and tied scores) over a `W = 256` sliding window (`arXiv:1211.0025`, `arXiv:1511.00213`). For query score $s$, fitting isotonic regression twice with hypothesized labels $y = 0$ and $y = 1$ yields guaranteed bounds $(p_0, p_1)$, minimax estimate $p_{\text{cal}} = \frac{p_1}{1 - p_0 + p_1}$, and epistemic width $u_{\text{va}} = |p_1 - p_0|$.

### 6.2 Split Conformal Risk Control + Online Conformal PID (`ConformalRiskController`)

Combines **Split CRC** (Angelopoulos et al., ICLR 2024, `arXiv:2208.02814`) and **Online Conformal PID** (Angelopoulos et al., NeurIPS 2023, `arXiv:2307.16895`) over bounded (`B = 1`) monotone false-alert loss $L_i(\lambda) = \mathbb{1}[s_i \ge \lambda \land y_i = 0]$ with target ceiling $\alpha$ (default `0.05`):

1. **Exact Finite-Sample Split CRC Threshold:**
   $$\hat{\lambda}_{\text{split}} = \inf\!\left\{\lambda \in [\lambda_{\min}, \lambda_{\max}] : \frac{n}{n+1}\hat{R}_n(\lambda) + \frac{1}{n+1} \le \alpha\right\}$$
   Guarantees $\mathbb{E}[L_{n+1}(\hat{\lambda}_{\text{split}})] \le \alpha$ for exchangeable windows of size $n$ (failing closed at $\lambda_{\max}$ when $(n+1)\alpha < 1$).
2. **Online Conformal PID Drift Tracker:**
   $$I_{t+1} = \rho I_t + (\ell_t - \alpha), \qquad \lambda_{t+1} = \text{clamp}\!\left(\lambda_t + \eta(\ell_t - \alpha) + k_I \tanh\!\left(\frac{I_{t+1}}{C_I}\right),\; \lambda_{\min},\; \lambda_{\max}\right)$$
   Defaults: $\eta = 0.05$, $k_I = 0.02$, $C_I = 1.0$, $\rho = 0.95$, $[\lambda_{\min}, \lambda_{\max}] = [0.05, 0.99]$.
3. **Conservative Active Gate:** $\lambda_{\text{active}} = \max(\hat{\lambda}_{\text{split}}, \lambda_t)$ once Split CRC is feasible, reported live in `CalibrationMetrics::{crc_threshold, crc_target_alpha, crc_empirical_risk}`.

### 6.3 Brier Skill Score, Adaptive ECE & `AutoDemotionGuard`

Over a sliding window (`capacity >= 64`), `CalibrationScorecard` computes Brier score $\text{BS}$, climatology-referenced Brier Skill Score $\text{BSS} = 1 - \text{BS}/\text{BS}_{\text{clim}}$ (`0.0` during all-negative zero-variance stretches so quiet intervals never trigger spurious demotions), and 10-bin equal-mass Adaptive ECE. Once $n \ge 64$, `AutoDemotionGuard` clamps AI blend weight to `0.25` whenever `BSS < -0.05`, `ECE > 0.15`, or either metric is non-finite (recovering only with hysteresis at `BSS >= 0.0 && ECE <= 0.10`).

---

## 7. Bayesian Noisy-OR Risk Propagation & Dinic Min-Cut Choke Points (`lodestone-evidence::chains`)

### 7.1 Multi-Path Noisy-OR Propagation (`BayesianRiskPropagator`)

Shortest-path Dijkstra identifies the easiest single attack chain, but underestimates risk when multiple independent paths converge on a high-impact sink. Following Poolsappasit et al. (*IEEE TDSC* 2012) and Muñoz-González et al. (`arXiv:1510.02427`), `BayesianRiskPropagator` computes marginal compromise probabilities:

$$P(v) = 1 - (1 - p_{\text{base}}(v)) \prod_{u \in \text{pa}(v)} \left(1 - P(u) \cdot p_{uv}\right)$$

where edge probabilities $p_{uv} \in (0, 1)$ derive from:
- `BoresightCvePrior::epss` (with CISA KEV floored to $\max(\text{epss}, 0.85)$),
- `IronforgeSinkSignal::confidence`,
- `OracleProofReceipt` replay pass ratio for corroborated `Finding`s,
- explicit `add_edge_with_probability` overrides or normalized edge cost priors.

**Exact + Monotone Convergence:** Kahn's topological sort executes in a single exact pass on DAGs; on cyclic subgraphs, Gauss-Seidel fixed-point updates converge monotonically upward to the least fixed point in $[0, 1]$ by Knaster-Tarski (`convergence_eps = 1e-9`, `max_iterations <= 256`).

### 7.2 Vertex-Split Dinic Max-Flow / Min-Cut Remediation (`ChokePointMinCutAnalyzer`)

Adapted from Guo et al. (AAAI / `arXiv:2212.04326`), `ChokePointMinCutAnalyzer` finds the minimum-effort remediation set disconnecting all entry capabilities ($S$) from all high-impact sinks ($T$):

1. Splits each program vertex $v$ into $(v_{\text{in}}, v_{\text{out}})$ with capacity $c(v)$: remediable vertices carry finite integer remediation effort (`finding = 10`, `cloud_bucket`/`iac_control = 15`, `cve_prior = 20`, `sast_sink = 25`, or operator overrides via `set_node_remediation_effort` / `MinCutConfig::effort_overrides`), while structural infrastructure (`fqdn`, `url`, synthetic hubs) and graph edges carry `FLOW_INF`.
2. Executes iterative, stack-safe pure-safe-Rust **Dinic's algorithm** (`O(E sqrt(V))`, `< 0.5 ms` on bounded program graphs) to extract the exact minimum-effort vertex cut $C^* = \{v : v_{\text{in}} \text{ reachable from } S \land v_{\text{out}} \text{ unreachable in residual graph}\}$.
3. Computes single-node counterfactual Bayesian risk drop and engineering ROI for every candidate on an $S \to T$ path:
   $$\Delta R(v) = \sum_{t \in T} \left[P_G(t) - P_{G \setminus \{v\}}(t)\right], \qquad \text{ROI}(v) = \frac{\Delta R(v)}{c(v)}$$
   emitting a ranked `RemediationCutPlan` (`min_cut_nodes`, `total_cut_effort`, `risk_eliminated_pct`, `choke_point_rankings`).

---

## 8. Statistical Rarity Exploration, Min-Step Value Planning & Prior-Art Collision Avoidance

### 8.1 "Less Common Corners First" Rarity Exploration (`lodestone-valuation::rarity`)

`RarityExplorationEngine` prioritizes uncrowded, non-mainstream corners of an authorized attack surface ahead of heavily saturated surfaces by maintaining bounded empirical frequency tables (`RarityCorpusSnapshot`, up to `512` tokens/facet and `2,048` multi-facet combinations) across six orthogonal facets (`AssetKind`, `PortBucket`, `TechStack`, `EndpointArchetype`, `SubdomainPattern`, and `CweFamily` hydratable from `boresight` HackerOne report frequencies):

- **Good-Turing + Laplace Inverse-Frequency Surprisal:**
  $$\alpha_{\text{gt}} = \frac{f_1 + 1}{N_f + 2}, \qquad \hat{p}_f(x) = \frac{c_x + \alpha_{\text{gt}}}{N_f + \alpha_{\text{gt}}(V_f + 1)}, \qquad u_f(x) = \frac{-\ln \hat{p}_f(x)}{\ln(1 + V_f)}$$
- **Dirichlet-Multinomial Epistemic Novelty:** Boosts unseen and singleton multi-facet combinations (`dirichlet_alpha = 1.0`).
- **Crowding-Adjusted Neglect Factor:** $\frac{1}{\sqrt{1 + \text{crowding\_density}}} \in (0, 1]$.

Outputs `RarityAssessment` with `rarity_multiplier` strictly bounded in `[1.0, 4.0]` while preserving exact `0.0` EV on paused or strict-cash VDP targets (`ev_with_rarity = ev_0 * rarity_multiplier`).

### 8.2 Min-Step / Max-Bounty Sequential Decision Planner (`lodestone-valuation::step_planner`)

`ValuePerStepPlanner` minimizes expected probe steps to deterministic corroboration while maximizing expected net bounty per step (`$/step`) across candidate `(target_id, hypothesis_id, candidate_action)` tuples:

- **Expected Remaining Steps:**
  $$E[\text{steps}] = \max\!\left(1.0,\; \left\lceil \frac{\max(0.0,\; L^* - L_t)}{\max(\Delta L_k,\; 0.05)} \right\rceil\right)$$
  where $L_t \in [-8, 8]$ is the current Bayesian log-odds belief, $L^* = \text{logit}(0.75) = \ln 3$ is the corroboration threshold, and $\Delta L_k$ is expected action information gain (`JepaMpcPlanner` or per-`ProbeAction` prior).
- **Wald / SPRT Reachability Probability:** Combines $\sigma(L_t)$ with the exact closed-form Inverse-Gaussian first-passage probability across barrier $g = L^* - L_t$ within remaining step budget $B_{\text{steps}}$ via overflow-free scaled complementary error function `erfcx`.
- **Expected Net Bounty per Step (`VoS`):**
  $$\text{VoS} = \frac{P(\text{reach}) \cdot V_{\text{net}} \cdot (1 - p_{\text{collision}})}{E[\text{steps}] \cdot c_k}$$
  where $V_{\text{net}} = V_{\text{prog}} \cdot S_{\text{unique}} \cdot M_{\text{rarity}} \cdot M_{\text{whittle}}$, emitting `StepPlanDecision::{ExecuteBestAction, PivotToRarerCorner, OptimalStop}` integrated with STADS opportunity-cost stopping.

### 8.3 Prior-Art Duplicate-Collision Detection & Non-Colliding Pivots (`lodestone-evidence::collision`)

`CollisionAvoidanceEngine` computes calibrated `collision_prob in [0.0, 1.0]` (`Clear` / `PartialOverlap` / `HighCollisionDuplicate`) across five bounded similarity axes—parameterized endpoint-template Jaccard (`/users/123/orders == /users/999/orders -> /users/{param}/orders`), CWE exact/family affinity (`1.0`/`0.60`), component overlap, corpus-IDF root-cause Jaccard, and optional LeJEPA $\mathbb{R}^{64}$ cosine similarity—and synthesizes ranked `NonCollidingPivot` hypotheses across four strictly analytical strategies (`BoresightLateral`, `IronforgeAuthzDrift`, `ChainGraphComposition` backed by live `BayesianRiskPropagator` + `ChokePointMinCutAnalyzer`, and `MetamorphNoveltyGate` rejecting cosmetic duplicates). Every accepted pivot proves `expected_collision_prob_after_pivot < collision_prob` and enforces `requires_gatekeeper_approval = true`, `requires_oracle_verification = true`, and `auto_submit_prohibited = true`.

---

## 9. Hashing, Structural Fingerprinting & Cryptographic Primitives (`lodestone-core`)

- **Zero-Alloc `tag_skeleton_simhash64` (`calibration_dto.rs`):** Stack-resident 3-token sliding ring (`ShingleRing`) over lowercase HTML tags (skipping HTML comments and `<script>`/`<style>` interiors), hashing 3-grams via `SplitMix64(FNV-1a)` into a branchless `[i16; 64]` accumulator. Suppresses dynamic CSRF tokens/nonces/request IDs so soft-404 baselines match at Hamming distance `<= 3`.

---

## 10. Six Non-Overlapping SOTA Frontier Mathematical Engines

### 10.1 Frontier 1: Sub-Critical Hawkes-Weibull Duplicate-Race & Gamma-Exponential SLA Liquidity (`lodestone-valuation::competition`)

Models external hunter-attention bursts and program payout responsiveness with zero new dependencies:

- **Sub-Critical Recursive Hawkes Crowd Intensity (Hawkes 1971):** Tracks per-program burst excitation $R(t)$ in $O(1)$ time with strict branching-ratio stability $\alpha / \beta \le 0.95$ (`MAX_HAWKES_BRANCHING_RATIO`), inversely damped on statistically rare surfaces via `RarityExplorationEngine`:
  $$\lambda_{\text{crowd}}(t) = \frac{\mu_{\text{eff}} + \alpha R(t)}{M_{\text{rarity}}^\gamma}, \qquad R(t^+) = R(t^-) e^{-\beta \Delta t} + w_{\text{event}}$$
- **Singularity-Free Adaptive GL8 Weibull-Hawkes Survival:** Integrates the coupled race hazard in cumulative-hazard coordinate $y = (u / \theta)^k$ via stack-allocated non-recursive adaptive 8-point Gauss-Legendre quadrature (`< 1e-10` relative accuracy against a 20,000-step Simpson reference across $k \in [0.25, 4.0]$) to yield exact $P_{\text{first-mover}} \in (0, 1]$, bisected `first_mover_half_life_hours`, and bounded `race_urgency_multiplier in [1.0, 3.5]`.
- **Empirical-Bayes Right-Censored SLA Liquidity:** Updates conjugate Gamma-Exponential posteriors over triage/payout latency (incorporating right-censored stale open findings) to compute NPV liquidity $L_{\text{sla}}(p) = e^{-r E[T_{\text{pay}}]} p_{\text{resp}}(p)$ and classify `ActiveResponsive`, `SlowSlaDegraded`, or `ZombieUnresponsive`.

### 10.2 Frontier 2: 6-Axis Monotone Security-Posture Lattice & Slow-Drift Change-Point Detection (`lodestone-runner::posture_drift`)

- **6-Axis Partial-Order Lattice $(L, \le)$:** Product partial order over `CSP`, `CORS`, `Cookie flags` (**strictly names & security attributes ONLY — NEVER raw cookie values**), `Transport/Framing` (HSTS/XFO/COOP/COEP/CORP/TLS), `API/Debug Exposure`, and `Cache-Boundary`, returning `LatticeOrder::{Stronger, Equal, Weaker, Incomparable}` with monotone `strength_score() in [0, 1]`.
- **Behavioral Distribution Divergence & Boiling-Frog Change Detection:**
  - Symmetric **Jensen-Shannon Divergence** $\text{JSD}(P \| Q) \in [0, \ln 2]$ over status/MIME histograms;
  - Closed-form 16-bin 1D **Wasserstein-1 Earth Mover's Distance** $W_1(F_P, F_Q) \in [0, 1]$ over log2-spaced response-size CDFs;
  - **Page-Hinkley** sequential detector (Page 1954) over posture weakness $x_t = 1 - s_t$, catching gradual multi-deploy "boiling-frog" erosion.

### 10.3 Frontier 3: FIDES Public-Only Cross-Program Blast-Radius Correlation & Portfolio HHI (`lodestone-evidence::blast_radius`)

Indexes up to `200,000` authorized assets across 6 passive public structural facets (`TechCpeVersion`, `JsChunkHash`, `OpenApiSkeletonHash`, `GraphQlTypeHash`, `TlsOrCnamePattern`, and 4×16-bit `BodySimHashBand` LSH slices) strictly gated by `Confidentiality::Public` + `Integrity >= Declassified` and original-case `SecretRedactor` / CWE-150 / underscore sub-slice rejection:
$$\text{Sim}_{\text{IDF}}(q, d) \in [0, 1], \qquad \text{HHI} = \sum_{v} s_v^2 \in [0, 1], \qquad N_{\text{eff}} = \frac{1}{\text{HHI}}$$
Every emitted `CrossProgramOpportunity` strictly isolates Program A from Program B and enforces `requires_target_scope_recheck`, `requires_gatekeeper_approval`, `independent_oracle_required`, and `auto_submit_prohibited == true`.

### 10.4 Frontier 4: Multi-Hypothesis Shannon EIG-ROI Planner & Role-Policy Matrix Solver (`lodestone-valuation::eig_policy`)

- **Bayesian Optimal Experimental Design (Lindley 1956):** Over a joint asset belief simplex $b \in \Delta^{H-1}$ ($H \le 32$) with Dirichlet-updated likelihoods $P(O \mid H_i, a)$ across `12` closed non-destructive `ProbeAction`s:
  $$\text{EIG}(a; b) = H_2(b) - \sum_{o} P(o \mid a, b) H_2\big(P(H \mid o, a, b)\big) \ge 0, \qquad \text{EIG\_ROI}(a) = \frac{\text{EIG}(a; b) \cdot \mathbb{E}_b[V_{\text{net}}]}{c_{\text{step}}(a) \cdot (1 + \lambda_{\text{risk}} r_{\text{comp}}(a))}$$
- **Per-Program Passive Role-Policy Tensor:** Infers role partial order $(R, \le)$ from passive OpenAPI/GraphQL specs and authorized `AuthDiffVerdict`s (`<= 64` foreign owners/cell), detecting *Privilege Inversion*, *Cross-Tenant Symmetry Gap (BOLA)*, and *Verb/Method Symmetry Gap*, and outputting marginal `TestAccountRoiPlan` for `0`/`1`/`2` roles.

### 10.5 Frontier 5: Exact/MC Shapley Chain Attribution & 5-Signal Root-Cause CVD Clusterer (`lodestone-evidence::shapley_cluster`)

- **Cooperative Chain Game (Shapley 1953; Grabisch & Roubens 1999):** Evaluates $v(S) = R_0 - R(G \setminus S)$ via `BayesianRiskPropagator` using exact $2^n$ Gray-code enumeration for $|N| \le 12$ (Efficiency, Symmetry, Dummy, Additivity `< 1e-12`) and deterministic BLAKE3-seeded `SplitMix64` stratified antithetic permutation Monte Carlo for $13 \le |N| \le 128$, plus the dual Grabisch-Roubens interaction index $I_{ij}^{\text{chain}}$ (`I_ij > 0` certifies super-additive serial chains; gap-free uniform strata weights).
- **5-Signal Per-Program Root-Cause Consolidation:** Merges findings sharing causal roots (gateway/origin, Dinic min-cut / `Ironforge` sink / CVE, same-host/gateway route template, CWE + SimHash $\le 6$, or positive Shapley synergy) via greedy weighted set-cover into `ConsolidatedCvdBundlePlan`s before offline `bounty-report-studio` handoff, preventing self-duplicate reports (`auto_submit_prohibited = true`).

### 10.6 Frontier 6: Safe Anytime-Valid ONS e-Processes, Wang-Ramdas Fleet e-BH & Page e-CUSUM (`lodestone-valuation::e_value`)

- **Dual ONS Betting-Score Test Martingales (Grünwald et al. 2024; Waudby-Smith & Ramdas 2024):** Maintains nonnegative wealth $E_t = \prod_{s=1}^t (1 + \lambda_s (X_s - \mu_0))$ with Online-Newton-Step predictable bets ($\mathbb{E}_{H_0}[E_t] \le 1$). By Ville's inequality, $P_{H_0}(\exists t : E_t \ge 1/\alpha) \le \alpha$ holds at **every** arbitrary stopping time; a dual futility martingale enforces exact Ville Type-II bounds on `FutilityPrune`.
- **Wang-Ramdas Fleet e-BH FDR Control (JRSS-B 2022, `arXiv:2009.02824`):** Evaluates stopping-time $E_t$ values across $M$ concurrent hypotheses ($E = 1.0$ for unprobed, $E = 0.0$ for refuted) to certify finite-sample $\text{FDR} \le \alpha_{\text{fdr}}$ under **arbitrary unknown correlation**.
- **Page e-CUSUM Compliance Stress Detector (Shin, Ramdas & Rinaldo 2023, `arXiv:2203.03532`):** Accumulates $\log E^{\text{CUSUM}}_t = \max(0, \log E^{\text{CUSUM}}_{t-1} + \log e_t)$ over passive per-origin `429`/`5xx`/latency streams with clean baseline ONS reset to emit calibrated `BehavioralGatekeeper` throttle advisories.
- **RFC 6962 Merkle v2 (`jcs.rs`, `evidence::merkle`):** Leaf hashes prefix `0x00`, interior hashes prefix `0x01`, odd trailing nodes promote cleanly, binding both BLAKE3 and SHA-256 roots alongside RFC 8785 JCS canonical serialization (`JcsSerializer`) and non-malleable Ed25519 `verify_strict`.
- **Jump Consistent Hash (`shard.rs`):** Lamping & Veach (`arXiv:1406.2294`) zero-memory shard assignment over `blake3_prefix_u64(program_id || "\0" || canonical_asset)`.
