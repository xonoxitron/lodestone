# ADR-0004: CPU-First Pure-Rust LeJEPA+SIGReg & Counterfactual MPC Over Cloud-LLM Wrappers

- **Status:** Accepted
- **Date:** 2026-12-30
- **Scope:** `crates/lodestone-ai`

## Context

Sending every raw HTTP diff, DNS delta, or candidate route to cloud LLMs creates four acute failure modes on small autonomous monitoring pods: (1) high recurring API spend scaling linearly with attack-surface size, (2) severe latency (`0.5–10 s`/decision), (3) indirect prompt-injection exposure on hostile targets, and (4) uncalibrated prose verdicts prone to hallucination (documented across Cybench `arXiv:2408.08926`, CyberGym `arXiv:2506.02548`, and JEV/Laya `arXiv:2609.28940`).

## Decision

Adopt a **CPU-first 5-tier intelligence architecture** (`Tier 0 -> 1 -> 1.5 -> 2 -> 3`):

1. **Tier 0 (`lodestone-valuation`):** Deterministic `EV_0`, `24x24` Cholesky contextual bandit, Whittle rescan index, `20/10/70` Knapsack, and STADS stopping handle baseline prioritization with zero neural weights.
2. **Tier 1 (`LeJepaWorldModel` + `JepaMpcPlanner`):** Implement a compact (`109,711`-parameter FP32, `~429 KiB` weights) pure-safe-Rust Joint-Embedding Predictive Architecture regularized by **SIGReg** (Balestriero & LeCun, `arXiv:2511.08544`; $M=32$ random 1D sketches, $K=17$ Epps-Pulley nodes) with 4 typed Native Laya heads (`Bool`/`Bool`/`Choice(8)`/`Score(0..4)`) and a 3-head bootstrapped counterfactual MPC planner (`arXiv:2506.09985`) over `12` closed authorized `ProbeAction`s.
3. **Uncertainty-Gated Escalation & Self-Demotion:** Optional local Tier 1.5 (loopback Laya ONNX) and Tier 2/3 (`ASMIE` / loopback `llama-server` / opt-in `caplock :8788`) activate strictly when `H_norm >= 0.35` or Venn-Abers interval width `u_va >= 0.25`. Whenever `CalibrationScorecard` detects `BSS < -0.05` or `ECE > 0.15` over `>= 64` outcomes, `AutoDemotionGuard` automatically clamps AI weight to `0.25` in favor of Tier-0 math.

## Consequences

- **Positive:** Verified `--release` CPU latency of **`51.84 us` forward** and **`6.71 ms` 64-batch online update** inside **`10.06 MiB` Tier-0+1 steady RSS**, zero GPU requirement, zero mandatory API keys, and provable self-demotion if calibration degrades.
- **Trade-offs:** Tier-1 latent embeddings capture structural/behavioral dynamics rather than deep semantic natural-language reasoning—handled intentionally by optional uncertainty-gated Tier 2/3 micro-SLMs and human researchers.
