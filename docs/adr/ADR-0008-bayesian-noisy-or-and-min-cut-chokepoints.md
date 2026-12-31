# ADR-0008: Bayesian Noisy-OR Risk Propagation, Dinic Min-Cut Choke Points & OWASP OAM Export

- **Status:** Accepted
- **Date:** 2026-12-30
- **Scope:** `crates/lodestone-evidence/src/chains.rs`, `crates/lodestone-core/src/types.rs`

## Context

Shortest-path attack-chain synthesis (Dijkstra) identifies the single easiest path from an external entry exposure to a high-impact sink, but suffers from two analytical blind spots:
1. **Multi-Path Risk Blindness:** A critical sink reachable via four independent medium-likelihood paths carries far higher compromise probability than one reachable by a single path.
2. **Remediation Prioritization Blindness:** Listing 20 compound attack chains does not tell a defender *which minimal set of fixes* severs all chains at lowest engineering effort—nor does stringly-typed graph metadata interoperate cleanly with external attack-surface graph stores like OWASP Amass `asset-db`.

## Decision

Extend `lodestone-evidence::chains` and `lodestone-core::types` with three pure-safe-Rust capabilities:

1. **`BayesianRiskPropagator` (`chains.rs`):** Implements Noisy-OR Bayesian Attack Graph propagation (Poolsappasit et al., *IEEE TDSC* 2012; Muñoz-González et al., *IEEE TDSC* 2019 `arXiv:1510.02427`), mapping `BoresightCvePrior::epss`/`kev`, `IronforgeSinkSignal::confidence`, and `OracleProofReceipt` corroboration into edge probabilities $p_{uv} \in (0, 1)$. Executes exact 1-pass topological propagation on DAGs and Knaster-Tarski monotone Gauss-Seidel fixed-point iteration on cyclic subgraphs.
2. **`ChokePointMinCutAnalyzer` (`chains.rs`):** Adapts constrained attack-graph interdiction (Guo et al., AAAI / `arXiv:2212.04326`) into a vertex-split $S \to T$ flow network (`FLOW_INF` on structural hosts/URLs/hubs, finite integer remediation effort $c(v)$ on remediable findings/buckets/CVEs/sinks), solved by iterative stack-safe **Dinic's algorithm** (`O(E sqrt(V))`) plus single-node counterfactual risk drop $\Delta R(v) = \sum_{t \in T}[P_G(t) - P_{G \setminus \{v\}}(t)]$ to emit a ranked `RemediationCutPlan`.
3. **OWASP OAM-Aligned Taxonomy & Export (`OamEntityKind`, `OamRelation`, `export_oam_json`):** Standardizes graph nodes/edges onto 13 `OamEntityKind`s and 14 `OamRelation`s validated by `is_valid_oam_relation`, emitting schema-checked `lodestone.oam-graph/v1` JSON (`OamGraphExport`).

## Consequences

- **Positive:** Elevates LODESTONE from single-path chain listing to mathematically grounded multi-path compound-risk quantification and minimum-effort choke-point remediation guidance for CVD reports, while interoperating cleanly with OWASP Amass OAM and optional sibling security tools (`ironforge`, `shearwall`, `boresight`).
- **Trade-offs:** Noisy-OR assumes conditional independence among parent causes—a standard, well-understood approximation in scalable Bayesian attack graphs that runs in sub-millisecond CPU time without exponential CPT blowup.
