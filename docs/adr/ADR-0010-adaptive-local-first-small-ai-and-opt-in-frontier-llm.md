# ADR-0010: Adaptive Local-First Small AI/LLM + Opt-In Frontier API-Key Escalation (`AdaptiveTierSelector`)

- **Status:** Accepted
- **Date:** 2026-12-30
- **Scope:** `crates/lodestone-ai/src/frontier.rs`, `crates/lodestone-ai/src/router.rs`

## Context

Pure cloud-LLM autonomous security agents suffer from high latency (`1–10 s`/step), high recurring API spend, uncalibrated severity inflation, and accidental credential exfiltration when raw target artifacts are sent to third-party endpoints. Conversely, operators with valid frontier API keys (`OpenAI`, `Anthropic`, `Gemini`, or OpenAI-compatible gateways) occasionally encounter genuinely high-EV, structurally ambiguous targets where targeted semantic reasoning adds measurable value *if* strictly bounded by cost, privacy, and calibration.

## Decision

Implement **`FrontierApiBackend`** and **`AdaptiveTierSelector`** in `crates/lodestone-ai/src/frontier.rs`:

1. **Multi-Provider Native Wire Support (`FrontierProvider`):** Support `OpenAi` (`OPENAI_API_KEY`), `Anthropic` (`ANTHROPIC_API_KEY`), `Gemini` (`GEMINI_API_KEY`), and `OpenAiCompatible` (`LODESTONE_FRONTIER_API_KEY` — OpenRouter, DeepSeek, Together, Fireworks, vLLM, or local `caplock wrap :8788` keyless broker) behind the existing `StructuredLlmBackend` trait (`AiTier::Tier3Escalation`).
2. **Fail-Closed Privacy & Transport Guardrails:**
   - `allow_remote_tier3` defaults to `false` (strictly offline unless explicitly opted in; `allow_loopback_broker` permits local `127.0.0.1:8788` without remote egress).
   - Remote endpoints MUST use HTTPS, traverse `FeedHttpClient` (SSRF/IMDS pinned, `redirect::Policy::none()`, `2 MiB` bounded read), store API keys strictly in `Zeroizing<String>` (redacted `Debug`), and scrub both `system_prompt` and `fenced_untrusted` through `SecretRedactor` (`strict_redact_egress = true` default) before leaving the host.
   - All provider responses pass strict `extract_json_object` + `#[serde(deny_unknown_fields)]` deserialization.
3. **Value-of-Escalation (`VoE`) Routing & Per-Tier Auto-Demotion (`AdaptiveTierSelector`):**
   - Resolve `90%+` of routine decisions locally on Tier 1 (`LeJepaWorldModel` + Venn-Abers + CRC, `~50 us`, `$0`) or Tier 2 local small LLM (`ASMIE` / 2B–4B quantized GGUF, `$0`).
   - Escalate to Tier 3 Frontier API ONLY when:
     `(h_norm >= entropy_threshold || venn_abers_width >= width_threshold) && (ev_usd * expected_accuracy_lift > estimated_call_cost_usd) && frontier_available && remaining_usd_budget >= estimated_call_cost_usd`.
   - Track rolling Brier score, latency, spend, `local_resolution_pct`, and `estimated_frontier_usd_saved` per tier—auto-demoting *any* tier (including Tier 3 Frontier!) if its rolling Brier degrades below the local Tier-1 baseline.

## Consequences

- **Positive:** Seamless drop-in compatibility with every major frontier API provider while preserving 100% offline/local-first small-pod operation, zero secret egress, strict spend ceilings, and higher speed/calibration/ROI than frontier-only ReAct agents.
- **Trade-offs:** Enabling `allow_remote_tier3 = true` sends redacted, declassified HTTP summaries to the chosen provider; operators requiring zero external egress keep `allow_remote_tier3 = false` and use Tier 0 + Tier 1 + local Tier 2 (`ASMIE`/`llama-server`).
