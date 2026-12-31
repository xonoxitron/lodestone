# CPU-First Micro-AI: LeJEPA+SIGReg, Counterfactual MPC & Tiered Routing

LODESTONE rejects the false dichotomy between dumb static scanners and expensive, prompt-injectable cloud LLM wrappers. Instead, `lodestone-ai` implements a **5-tier CPU-first intelligence hierarchy** (`Tier 0 -> Tier 1 -> Tier 1.5 -> Tier 2 -> Tier 3`) where `95%+` of online routing, anomaly detection, and counterfactual probe planning completes on CPU in **`< 100 us`** and **`~10.1 MiB` host steady RSS** (`<= 50 MiB` budget) with zero GPU and zero external API keys.

> **Visual Reference:** See the complete architecture and escalation sequence in [`docs/VISUAL_ARCHITECTURE.md`](VISUAL_ARCHITECTURE.md) — [Diagram 6 (Adaptive 4-Tier AI Decision Architecture)](VISUAL_ARCHITECTURE.md#6-adaptive-4-tier-ai-decision-architecture) and [Diagram 7 (Adaptive Tier Escalation, Egress Redaction and Conformal PID Loop)](VISUAL_ARCHITECTURE.md#7-adaptive-tier-escalation-egress-redaction-and-conformal-pid-loop).

---

## 1. Five-Tier Intelligence Escalation Architecture

```mermaid
flowchart TD
    IN["Observed Asset / Delta / Declassified Diff"]
    T0["Tier 0: Deterministic Quantitative Core\nEV_0 + 24x24 Cholesky Bandit + Whittle Index\n20/10/70 Knapsack + STADS Stopping\n(< 1 us/asset, 0 ML weights)"]
    T1["Tier 1: Pure-Safe-Rust LeJEPA + SIGReg\n109,711 FP32 params (51.8 us fwd / 6.71 ms 64-batch)\n3-Head Bootstrapped MPC + 4 Native Laya Heads\nVenn-Abers PAVA + Conformal Risk Control"]
    GATE{"Uncertainty Gate\nH_norm >= 0.35 OR\nu_va >= 0.25 OR\nCold-Start?"}
    T15["Tier 1.5 (Optional, 4GB/8GB)\nLoopback Laya ONNX /v1/systemone\n127.0.0.1 pinned via FeedHttpClient"]
    T2["Tier 2 (Optional, 4GB/8GB)\nLocal Micro-SLM: ASMIE CLI / llama-server\nFIDES Nonce-Fenced + deny_unknown_fields"]
    T3["Tier 3 (Opt-In Only: allow_remote_tier3=true)\nFrontierApiBackend: OpenAI / Anthropic / Gemini / OpenAiCompat\nOR Local caplock :8788 Broker + SecretRedactor Egress\nVoE Cost/Accuracy Gate (AdaptiveTierSelector)"]
    GUARD["AutoDemotionGuard\nBSS < -0.05 OR ECE > 0.15 (n >= 64)\n-> Clamp AI weight to 0.25"]
    EXEC["Deterministic Action Dispatch\n(ScopedHttpClient / BlindOracleVerifier)\nNEVER mints OracleProofReceipt from AI!"]

    IN --> T0 --> T1 --> GATE
    GATE -- "Confident (default fast-path)" --> EXEC
    GATE -- "Ambiguous + Tier 1.5 enabled" --> T15 --> EXEC
    GATE -- "Ambiguous + Tier 2 enabled" --> T2 --> EXEC
    GATE -- "Explicit opt-in + Tier 3 enabled" --> T3 --> EXEC
    T1 -. "CalibrationScorecard telemetry" .-> GUARD
    GUARD -. "Fail-safe weight clamp" .-> T0
```

**Hard Safety Rule:** No tier of `lodestone-ai` can modify `CompiledScopeAst`, execute shell commands, bypass `ScopeEgressProxy`, mint an `OracleProofReceipt`, or submit a finding to any external platform. Every AI decision is purely advisory over closed enum actions or bounded JSON schemas.

---

## 2. Tier-1 Pure-Safe-Rust `LeJepaWorldModel` (`crates/lodestone-ai/src/lejepa.rs`)

Grounded in Balestriero & LeCun (*LeJEPA*, `arXiv:2511.08544`) and Klindt, LeCun & Balestriero (`arXiv:2605.26379`), `LeJepaWorldModel` learns a compact, isotropic latent representation of attack-surface state transitions online directly on CPU.

### 2.1 Exact Architecture (`109,711` FP32 Parameters, `~429 KiB` Weights)

| Sub-Network | Mapping | Layer Structure | Purpose |
| :--- | :--- | :--- | :--- |
| **State Encoder `E_phi`** | $\mathbb{R}^{160} \to \mathbb{R}^{64}$ | `Linear(160->128) + LayerNorm + SiLU -> ResBlock(128->128->128) -> Linear(128->64)` | Encodes normalized 160-d asset/telemetry observables (`FeatureVector160`) into 64-d isotropic latent state $z_t$. |
| **Action-Conditioned Predictor `P_theta`** | $\mathbb{R}^{64} \times \mathbb{R}^{32} \to \mathbb{R}^{64}$ | `Linear(96->128) + LayerNorm + SiLU -> Linear(128->64)` | Predicts post-probe latent state $\hat{z}_{t+1} = P_\theta(z_t, a_t)$ for surprise energy $E_t = \|z_{t+1} - \hat{z}_{t+1}\|_2^2$. |
| **Day-1 Auxiliary Masked Predictor `P_mask`** | $\mathbb{R}^{64} \to \mathbb{R}^{64}$ | 25% feature masking reconstruction in latent space | Enables self-supervised representation learning on single snapshots from Day 1 before any rescan pairs accumulate. |
| **4 Native Laya Heads `H_psi`** | $\mathbb{R}^{129} \to \{\text{Bool}, \text{Bool}, \text{Choice}(8), \text{Score}(0..4)\}$ | Shared MLP on `[z_t; z_{t+1} - z_t; E_t]` | Single-pass typed System-1 outputs: (1) high-value anomaly `Bool`, (2) FP/WAF noise `Bool`, (3) 8-way next stage `Choice`, (4) 5-level ordinal severity `Score`. |

### 2.2 SIGReg (Sketched Isotropic Gaussian Regularization)

Instead of fragile EMA teacher networks, stop-gradients, or negative pairs, `LeJepaWorldModel` enforces isotropic Gaussian embeddings ($\mathcal{N}(0, I_{64})$) with a single trade-off weight $\lambda_{\text{sig}} = 0.25$:

1. Projects mini-batch embeddings onto $M = 32$ random unit 1D directions $u_m \in \mathbb{S}^{63}$.
2. Evaluates the empirical characteristic function across $K = 17$ Epps-Pulley quadrature nodes $q_k = k \cdot \frac{3}{16}$ (`k = 0..17`, target $\phi_0(q_k) = e^{-q_k^2/2}$) using exact **trigonometric angle-addition recurrence** ($\cos((k+1)\Delta), \sin((k+1)\Delta)$), cutting transcendental calls by `16x` with zero SIMD `unsafe`.
3. Computes exact analytical gradients back through `E_phi` in linear time and memory.

### 2.3 Pure-Safe-Rust CPU Acceleration & Numerical Safety

Zero `unsafe`, zero C BLAS, yet benchmarked at **`51.84 us` forward pass** and **`6.71 ms` 64-sample online training step** (down from `212.6 us` and `18.1 ms` in initial baseline):

- **Transposed `[in_dim, out_dim]` weight layout + 4-batch register-blocked GEMM** so LLVM auto-vectorizes inner loops cleanly on AVX2/NEON under `#![forbid(unsafe_code)]`.
- **Pre-allocated `TrainScratch`** eliminating per-step heap allocations during online backpropagation.
- **Stack-resident zero-allocation forward inference path**.
- **`PriorityFenwick` (`O(B log N)`) prioritized replay sampler** over the `16,384`-slot transition ring (`~11 MiB` max capacity).
- **Numerical Integrity & Atomic Persistence:**
  - Global L2 gradient clipping (`1.0`).
  - Two-phase **validate-then-commit atomic AdamW** (`MAX_ADAMW_BIAS_STEP = 100_000`) rolling back completely if any parameter becomes non-finite.
  - $P^2$ online streaming median/MAD energy normalization (`MIN_STAGE_SAMPLES_FOR_ZSCORE = 32`, `MAD_FLOOR = 0.05`, full anti-panic marker validation).
  - Cold-start linear blend ramp `w_jepa = min(1.0, steps / 200.0)` smoothly phasing in Tier-1 decisions.
  - Binary checkpoint format (`LDSTJEPA` v1) verified with IEEE CRC32 before weight loading (zero `.unwrap()`).

---

## 3. Counterfactual Latent Planning: `JepaMpcPlanner` (`crates/lodestone-ai/src/mpc.rs`)

Adapted from V-JEPA 2-AC (`arXiv:2506.09985`), `JepaMpcPlanner` evaluates all **`12` closed authorized `ProbeAction`s** in latent space *before sending a single network packet*:

- Maintains a **3-head bootstrapped predictor ensemble** (`~62.8K` params, `~251 KiB` FP32) trained with bootstrapped masks.
- Evaluates all 12 actions in a single batched pass (`batched-12 MPC`), measuring:
  - **Pragmatic value** $V_{\text{prag}}(z_t, a_k)$ from predicted latent anomaly/severity heads,
  - **Epistemic information gain** $\text{IG}_{\text{epist}}(z_t, a_k)$ from ensemble prediction variance across the 3 predictor heads.
- Selects the cost-normalized optimal next authorized probe:
  $$Q_{\text{mpc}}(z_t, a_k) = \frac{V_{\text{prag}}(z_t, a_k) + \beta_{\text{epist}} \sqrt{\text{IG}_{\text{epist}}(z_t, a_k)}}{\text{cost}(a_k)}$$

---

## 4. Calibrated System-1 Interface, Conformal Risk Control & `AutoDemotionGuard`

Grounded in JEV/Laya (`arXiv:2609.28940`, `arXiv:2609.33843`), Venn-Abers (`arXiv:1211.0025`), and Conformal Risk Control (`arXiv:2208.02814`, `arXiv:2307.16895`):

- **`SystemOneDecider` Trait (`crates/lodestone-ai/src/system_one.rs`):** Exposes non-autoregressive `decide_bool`, `decide_choice`, and `decide_score` returning `CalibratedDecision<T>` with full probability distribution, normalized Shannon entropy `H_norm in [0, 1]`, optional `VennAbersInterval`, `abstain` flag, `tier_used`, and microsecond latency.
- **Two Implementations:**
  1. `NativeJepaLayaDecider` (`tier_used = 1`): Always available, zero external weights, backed by `LeJepaWorldModel` + per-head `VennAbersCalibrator`.
  2. `HttpLayaSystemOneDecider` (`tier_used = 15`): Optional loopback-only ONNX `/v1/systemone` sidecar pinned strictly to `127.0.0.1`/`localhost`/`::1` via `FeedHttpClient` (rejects any external SaaS URL such as `api.typesafe.ai` or IMDS at construction time).
- **Conformal Risk Control (`ConformalRiskController`):** Wired directly into `CalibrationScorecard::record_prediction`, dynamically adapting the alert threshold via Split CRC + Online Conformal PID to guarantee finite-sample expected false-alert risk $\le \alpha$ (`0.05` default) even under sudden WAF/target drift.
- **Escalation & Self-Demotion:** Escalation to Tier 1.5/2/3 triggers strictly when `H_norm >= 0.35`, `u_va >= 0.25`, or cold-start `w_jepa < 0.25`. If `CalibrationScorecard` observes `BSS < -0.05` or `ECE > 0.15` over `>= 64` outcomes (or any non-finite metric), `AutoDemotionGuard` clamps AI blend weight to `0.25` in favor of Tier-0 deterministic math.

---

## 5. Optional Tier 2 / Tier 3 Micro-SLMs, Opt-In Frontier API-Key LLMs & `AdaptiveTierSelector`

When explicitly enabled in `lodestone.toml` (`4gb`/`8gb` pods or opt-in remote API keys):

| Backend (`crates/lodestone-ai/src/{backends,frontier}.rs`) | Transport & Safety Boundary | Strict Output Contract |
| :--- | :--- | :--- |
| `AsmieCliBackend` *(Tier 2 Local)* | Local `asmie-cli` subprocess (`--json --json-mode --speculative layerskip --kv-type turboquant --repack --sandbox --zeroize`); rejects `< 1 MiB` stub weights | `#[serde(deny_unknown_fields)]` closed schema; bounded read |
| `OpenAiCompatBackend` *(Tier 2 Local)* | Loopback-only (`127.0.0.1`/`localhost`/`::1`) `llama-server` (2B–4B quantized GGUF) or local `caplock :8788`; `black_box` secret zeroization | `#[serde(deny_unknown_fields)]` closed JSON; bounded response read |
| `FrontierApiBackend` *(Tier 3 Opt-In)* | Provider-native HTTPS adapters for **`OpenAi`** (`POST /v1/chat/completions`, `OPENAI_API_KEY`), **`Anthropic`** (`POST /v1/messages`, `ANTHROPIC_API_KEY`), **`Gemini`** (`POST /v1beta/models/{model}:generateContent`, `GEMINI_API_KEY`), and **`OpenAiCompatible`** (`LODESTONE_FRONTIER_API_KEY` — OpenRouter, DeepSeek, Together, Fireworks, vLLM, or local `caplock :8788` via `allow_loopback_broker`). Strictly fail-closed (`allow_remote_tier3 = false` default), HTTPS-only remote URLs, `FeedHttpClient` SSRF pin (`redirect::Policy::none()`, `2 MiB` cap), `Zeroizing<String>` keys, and pre-flight `SecretRedactor` egress scrubbing (`strict_redact_egress = true` default) | Strict `extract_json_object` + `#[serde(deny_unknown_fields)]` schema validation; redacted `Debug` (`[REDACTED]`) |
| `DeterministicFallbackBackend` | Zero-network pure-Rust deterministic rule fallback when no SLM weights or API keys are configured | Guaranteed finite, schema-valid output |

### Adaptive Local-First Escalation (`AdaptiveTierSelector`)

Rather than sending every target trace to a cloud LLM (slow, expensive, and overconfident), `AdaptiveTierSelector` tracks rolling Brier score, corroborated hits, latency, and USD spend across `Tier1LeJepaLaya`, `Tier2LocalSmallLlm`, and `Tier3FrontierApi`:

- **Value-of-Escalation (`VoE`) Gate:** Resolves `90%+` of routine decisions locally on Tier 1 (`~50 us`, `$0`) or Tier 2 local small LLM (`$0`). Escalates to Tier 3 Frontier API ONLY when:
  `(H_norm >= entropy_threshold || u_va >= width_threshold) && (ev_usd * expected_accuracy_lift > estimated_call_cost_usd) && frontier_available && remaining_usd_budget >= estimated_call_cost_usd`.
- **Per-Tier Brier Auto-Demotion:** Automatically demotes *any* tier—including Tier 3 Frontier APIs—if its rolling Brier score degrades below the local Tier-1 baseline, while reporting exact `local_resolution_pct` and `estimated_frontier_usd_saved`.

**Prompt-Injection Hardening:** Every remote target excerpt passed into Tier 1.5/2/3 MUST first pass through `lodestone-core::ifc::declassify_http_response` (linear-time fixed-point HTML5 `<script>`/`<style>`/`<!--` stripping, expanded stealth/bidi/tag Unicode removal, `SecretRedactor`) and `nonce_fence_untrusted` (per-call CSPRNG `<untrusted_data nonce="...">` envelope with `Zeroizing` nonce cleanup), verified by `CapabilitySinkPolicy::evaluate_sink(..., SinkKind::Tier2LlmPrompt)`.
