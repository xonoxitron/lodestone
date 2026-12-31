---
name: lodestone-collision-and-chains
description: Operate LODESTONE's Prior-Art Duplicate-Collision Detection & Non-Colliding Root-Cause Pivoting (CollisionAvoidanceEngine), Frontier 3 FIDES Public-Only Cross-Program Authorized Blast-Radius Correlator (+ Portfolio HHI), Cross-Layer Bayesian Noisy-OR Risk Propagation & Dinic Min-Cut Choke-Point Remediation (ChainGraph + OWASP OAM export), Frontier 5 Exact/MC Shapley-Value Chain Attribution & 5-Signal Root-Cause CVD Clusterer (preventing self-duplicates), and Cryptographic RFC 6962 Merkle v2 + Ed25519 Offline CVD Packaging (bounty-report-studio halting strictly at PendingHumanReview).
---

# LODESTONE: Collision Avoidance, Bayesian Min-Cut Chains & CVD Skill

Use this skill when checking whether a candidate finding or hypothesis duplicates previously disclosed prior art (such as `boresight`'s HackerOne corpus, published CVEs, or local findings), synthesizing genuinely distinct non-colliding research pivots, quantifying multi-path compound risk with minimum-effort remediation choke points, exporting OWASP OAM graphs, or verifying and packaging cryptographic CVD dossiers for human review.

> **Anti-Duplicate & Human-Gate Contract:** Every `NonCollidingPivot` MUST reduce collision probability (`expected_collision_prob_after_pivot < collision_prob`), carry a distinct `root_cause_fingerprint`, reject cosmetic/rephrased duplicates (`RejectedCosmeticDuplicate`), and enforce `requires_gatekeeper_approval = true`, `requires_oracle_verification = true`, and `auto_submit_prohibited = true`. Every CVD package halts strictly at `FindingStatus::PendingHumanReview`.

---

## 1. Multi-Signal Prior-Art Collision Detection (`CollisionAvoidanceEngine`)

Invoke via MCP `collision_check` (accepting `finding_key`, `{ program_id, hypothesis_id }`, or a structured `CollisionCandidate`), query temporal attack-chain neighborhoods via MCP `chain_ego` / `GET /api/graph/ego`, or inspect Tab `[3] Findings & Proof` (interactive SVG Attack-Chain Ego Graph):

- **Five Bounded Similarity Axes:**
  1. **Parameterized Endpoint-Template Jaccard:** Normalizes numeric/UUID path segments (`/users/123/orders == /users/999/orders == /users/{uuid}/orders -> /users/{param}/orders`).
  2. **CWE Exact / Family Affinity:** `1.0` on exact CWE match, `0.60` on sibling CWE family match.
  3. **Component / Technology Stack Overlap** across normalized library/service identifiers.
  4. **Corpus-IDF Root-Cause Token Jaccard** (stop-word filtered to suppress generic prose inflation).
  5. **Optional LeJEPA $\mathbb{R}^{64}$ Latent Cosine Similarity** (bounded finite).
- **Verdict Thresholds (`CollisionAssessment`):**
  - `Clear` (`collision_prob < 0.35`): Safe to pursue toward deterministic Blind `3x+1` oracle verification.
  - `PartialOverlap` (`0.35 <= collision_prob < 0.70`): Inspect `overlapping_root_causes` and evaluate non-colliding pivots.
  - `HighCollisionDuplicate` (`collision_prob >= 0.70`): Likely duplicate; pivot immediately instead of spending verification or human triage budget.

---

## 2. Four Authorized Non-Colliding Hypothesis Pivot Strategies

When `CollisionAssessment` flags overlap, `propose_non_colliding_pivots` synthesizes ranked, strictly analytical pivots:

| Strategy (`PivotSource`) | Analytical Signal | Why It Avoids Duplicates |
| :--- | :--- | :--- |
| **`BoresightLateral`** | Stack-to-CWE empirical co-occurrence priors from `boresight` | Pivots from an already-disclosed CWE on a component to statistically correlated, **non-disclosed** CWE classes on the same stack (re-verified against prior art so the pivoted CWE is not also a duplicate!). |
| **`IronforgeAuthzDrift`** | White-box `SBM/v1` Datalog clone-drift signals on in-scope `SourceRepo`s | Pivots from a patched/reported endpoint to distinct unguarded sibling endpoints missing equivalent authorization checks. |
| **`ChainGraphComposition`** | Live `ChainGraph::synthesize_chains` + `BayesianRiskPropagator` + `ChokePointMinCutAnalyzer` | Checks whether a lower-severity overlapping exposure composes with an **independent, unpatched, non-colliding** capability into a genuinely novel compound architectural chain with a distinct remediation choke point. |
| **`MetamorphNoveltyGate`** | Deterministic root-cause novelty rubric | Explicitly filters out cosmetic/rephrased duplicates (`PivotRejectionReason::RejectedCosmeticDuplicate`) so zero superficial rewrites enter the research queue. |

---

## 3. Bayesian Noisy-OR Risk, Dinic Min-Cut Choke Points & OWASP OAM Export

`ChainGraph` (`crates/lodestone-evidence/src/chains.rs`) unifies `ExternalAsm`, `IronforgeSast`, `ShearwallIac`, and `BoresightCve` nodes across `17` `CapabilityTag`s:

1. **Multi-Source Pareto-Hop Capability-Automaton Dijkstra:** Ensures cheaper 2-step shortcuts (`A -> C`) never mask higher-impact 3-step compound chains (`A -> B -> C`), with PSL + multi-tenant SaaS `org_boundary_key` preventing cross-tenant collisions on `*.co.uk`, `*.github.io`, or `*.amazonaws.com`.
2. **Bayesian Noisy-OR Propagation (`BayesianRiskPropagator`):** Computes multi-path marginal compromise probabilities $P(v) = 1 - (1 - p_{\text{base}}(v)) \prod_{u \in pa(v)}(1 - P(u) p_{uv})$ using `BoresightCvePrior::epss` (`kev => max(epss, 0.85)`), `IronforgeSinkSignal::confidence`, and `OracleProofReceipt` pass ratios (exact 1-pass Kahn DAG + Knaster-Tarski cyclic fixed point).
3. **Dinic Max-Flow / Min-Cut Remediation (`ChokePointMinCutAnalyzer`):** Solves the minimum-effort vertex cut disconnecting entry capabilities from high-impact sinks (`FLOW_INF` on structural infrastructure, finite effort on remediable findings/buckets/CVEs/sinks) and ranks every candidate by counterfactual Bayesian risk drop $\Delta R(v)$ and engineering ROI $\Delta R(v) / c(v)$.
4. **OWASP OAM Export (`export_oam_json`):** Emits schema-validated `lodestone.oam-graph/v1` JSON (`13` `OamEntityKind`s, `14` `OamRelation`s, verified via `is_valid_oam_relation`).

```bash
# Synthesize compound chains, Bayesian Noisy-OR risk, Dinic Min-Cut plan & OWASP OAM JSON
lodestone --config deploy/pod-4gb.toml findings chains --oam --json
```

---

## 4. Frontier 3: FIDES Public-Only Cross-Program Blast-Radius Correlation (`blast_radius_scan`)

Once a structural pattern or non-colliding finding class is validated on Program A, query MCP `blast_radius_scan` (or `lodestone blast-radius --program <ID> --json`) to discover structurally similar authorized assets across **other** active programs in your portfolio without ever leaking Program A data:

- **Strict FIDES Isolation Gate:** Only `Confidentiality::Public` + `Integrity >= Declassified` passive structural facets (`TechCpeVersion`, `JsChunkHash`, `OpenApiSkeletonHash`, `GraphQlTypeHash`, `TlsOrCnamePattern`, 4×16-bit `BodySimHashBand` LSH slices) are indexed; original-case `SecretRedactor`, CWE-150, and underscore sub-slice checks reject secrets fail-closed.
- **Portfolio Concentration (`HHI`):** Reports vendor/stack Herfindahl-Hirschman Index `HHI in [0, 1]` and effective vendor count (`1 / HHI`).
- **4 Mandatory Safety Attestations on Every `CrossProgramOpportunity`:** `requires_target_scope_recheck == true`, `requires_gatekeeper_approval == true`, `independent_oracle_required == true`, and `auto_submit_prohibited == true`.

---

## 5. Frontier 5: Shapley Chain Attribution & Self-Duplicate-Free CVD Clustering (`chain_shapley_cluster`)

Before packaging multiple related findings in the same program, run MCP `chain_shapley_cluster` (or `lodestone findings cluster --program <ID> --json`) to avoid submitting self-duplicate reports:

- **Exact & Antithetic MC Shapley Attribution (`ShapleyChainAttributor`):** Evaluates $v(S) = R_0 - R(G \setminus S)$ over `BayesianRiskPropagator` via exact $2^n$ Gray-code enumeration (`|N| <= 12`, `< 1e-12` Efficiency/Symmetry/Dummy/Additivity) or BLAKE3-seeded `SplitMix64` stratified antithetic MC (`13 <= |N| <= 128`), plus the dual **Grabisch-Roubens Shapley Interaction Index** $I_{ij}^{\text{chain}}$ (`I_ij > 0` mathematically certifies super-additive serial compound chains).
- **5-Signal Per-Program Causal Consolidation (`RootCauseClusterer`):** Clusters findings within each program strictly across (1) shared gateway/origin, (2) shared Dinic min-cut / `Ironforge` sink / CVE prior, (3) same-host/gateway parameterized route template or explicit resolver/issuer, (4) CWE family + SimHash Hamming `<= 6`, and (5) positive Shapley chain synergy — emitting greedy weighted set-cover `ConsolidatedCvdBundlePlan`s and reporting `total_self_duplicates_prevented` (`auto_submit_prohibited == true`).

---

## 6. Cryptographic Evidence Verification & Offline CVD Handoff

1. **Blind `3x+1` Verification (`BlindOracleVerifier`):** Requires `>= 2/3` strict-majority positive replays (`3..=10`), rejected negative control, unauthorized `Host`-header rejection, and `SecretRedactor` scrubbing to mint a tamper-proof `OracleProofReceipt`.
2. **Merkle v2 + Ed25519 Offline Verification (`verify-evidence`):**
   ```bash
   lodestone verify-evidence ./lodestone-out/demo/evidence-bundle.json --pubkey <64_HEX_PUBKEY> --json
   ```
   Verifies RFC 8785 JCS canonical leaves, dual RFC 6962 Merkle v2 roots (BLAKE3 + SHA-256), Ed25519 `verify_strict`, and `pinned_pubkey_verified`.
3. **Offline `bounty-report-studio` Packaging (Zero Auto-Submit):**
   ```bash
   # Consolidate root-cause CVD bundles before export (prevents self-duplicates)
   lodestone --config deploy/pod-4gb.toml findings cluster --json

   # Check authorized cross-program blast radius (FIDES public-only)
   lodestone --config deploy/pod-4gb.toml blast-radius --json

   # Export OASIS SARIF 2.1.0 across findings
   lodestone --config deploy/pod-4gb.toml export --format sarif --out ./findings.sarif

   # Run 6-step offline CVD pipeline (import-sarif -> redact -> lint --strict -> manifest -> verify -> render)
   lodestone --config deploy/pod-4gb.toml export --format cvd --finding-key <KEY> --out ./cvd-out
   ```
   All outputs halt unconditionally at `FindingStatus::PendingHumanReview` for human security researcher review and manual submission.
