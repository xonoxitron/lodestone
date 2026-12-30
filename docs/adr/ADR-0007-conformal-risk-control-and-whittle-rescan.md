# ADR-0007: Conformal Risk Control & Collapsing-Bandit Whittle Rescan Scheduling

- **Status:** Accepted
- **Date:** 2026-12-30
- **Scope:** `crates/lodestone-ai/src/calibration.rs`, `crates/lodestone-valuation/src/whittle.rs`, `crates/lodestone-core/src/calibration_dto.rs`

## Context

Two core statistical challenges persist in long-running continuous attack-surface monitoring:
1. **Alert Precision Drift:** Point probability calibrators (like Venn-Abers or Platt scaling) improve Brier/ECE calibration, yet do not by themselves guarantee a finite-sample upper bound on false-alert rates—especially when a target suddenly deploys a new WAF rule or soft-404 template.
2. **Quiet-Asset Rescan Scheduling:** Causal delta feeds (`ChaosSubdomainsChanged`, `CertNewlyMinted`) excel at reactive prioritization, but assets without public external feeds still experience silent configuration drift (new staging routes, removed auth middleware, rotated buckets). Fixed round-robin timers waste pod RPS on dead marketing pages while under-monitoring high-churn staging APIs.

## Decision

Introduce two zero-dependency pure-safe-Rust statistical control primitives:

1. **`ConformalRiskController` (`crates/lodestone-ai/src/calibration.rs`):**
   - Pairs exact **Split Conformal Risk Control** (Angelopoulos et al., ICLR 2024, `arXiv:2208.02814`) computing $\hat{\lambda}_{\text{split}} = \inf\{\lambda : \frac{n}{n+1}\hat{R}_n(\lambda) + \frac{1}{n+1} \le \alpha\}$ over a `W = 256` sliding window with **Online Conformal PID Control** (Angelopoulos et al., NeurIPS 2023, `arXiv:2307.16895`) for non-stationary WAF/target drift.
   - Uses conservative active threshold $\max(\hat{\lambda}_{\text{split}}, \lambda_{\text{pid}})$ and surfaces `crc_threshold`, `crc_target_alpha`, and `crc_empirical_risk` directly in `CalibrationMetrics` and `lodestone scorecard`.
2. **`WhittleRescanIndex` (`crates/lodestone-valuation/src/whittle.rs`):**
   - Implements the exact $O(1)$ closed-form **Collapsing Restless Bandit Whittle Index** (Whittle 1988; Mate et al., NeurIPS 2020, `arXiv:2007.04432`) for 2-state Markov assets (`Stable` vs `Drifted`) whose uncertainty collapses upon rescanning.
   - Learns empirical `(p_01, p_11)` drift transition kernels online per `(program_id, AssetKind)` via conjugate Beta counts (`BetaTransitionCounts`), mapping $W(b)$ smoothly to a `[1.0, 3.0]` proactive re-monitoring urgency multiplier.

## Consequences

- **Positive:**
  - Provable finite-sample false-alert risk bound ($\alpha = 0.05$ default) with automatic online drift recovery (`< 5 us`/step, `~6 KiB` RAM).
  - Exact Bellman-DP-verified rescan urgency at **`29.16 ns/asset`** and `32 B`/asset persisted state (`WhittleAssetState`).
- **Trade-offs:** Finite-sample Split CRC requires $(n+1)\alpha \ge 1$ (e.g. `n >= 19` at $\alpha = 0.05$) before relaxing below $\lambda_{\max}$; during cold start the controller cleanly relies on the bounded PID threshold.
