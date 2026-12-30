# ADR-0006: Compile-Time FIDES/CaMeL Information-Flow Control Against Indirect Prompt Injection

- **Status:** Accepted
- **Date:** 2026-12-30
- **Scope:** `crates/lodestone-core/src/ifc.rs`, `crates/lodestone-ai`, `crates/lodestone-app`

## Context

When monitoring external Internet targets, HTTP headers, HTML comments, error messages, JavaScript bundles, and DNS TXT records are controlled by potentially hostile parties. As demonstrated by CaMeL (Debenedetti et al., `arXiv:2503.18813`) and FIDES (Costa et al., `arXiv:2505.23643`), prompt-level instructions asking an LLM to "ignore untrusted commands" cannot defeat indirect prompt injection; security must be enforced deterministically outside the model via control/data-flow separation and security labels.

## Decision

Implement compile-time and runtime FIDES/CaMeL Information-Flow Control in `crates/lodestone-core/src/ifc.rs`:

1. **Non-Implicit Taint Wrappers:** `Untrusted<T>` intentionally omits `Deref`, `AsRef<str>`, and `Into<String>`, forcing every external byte stream through an explicit deterministic declassifier (`declassify_http_response`) before producing `Declassified<SafeHttpSummary>`.
2. **Monotone `(Confidentiality, Integrity)` Lattice & Join:** `FidesLabel` carries `Confidentiality` (`Public < Internal < Restricted`) and `Integrity` (`Low < Declassified < High`) plus audit provenance. `FidesLabel::join` computes `(Confidentiality::max, Integrity::min)`, preventing silent taint laundering.
3. **Deterministic `CapabilitySinkPolicy`:** Enforces `O(1)` non-interference outside any LLM:
   - `Confidentiality::Restricted` is denied on ALL sinks;
   - Control-flow and write sinks (`HttpProbeTarget`, `SubprocessArg`, `PolicyExport`, `McpFileWrite`) strictly require `Integrity::High`;
   - Analysis/reporting sinks (`Tier2LlmPrompt`, `CvdDossierLeaf`) require at least `Integrity::Declassified`.
4. **Hardened Declassification & Nonce Fencing:** Linear-time fixed-point HTML5 `<script>`/`<style>`/`<!--` block stripping, expanded stealth/bidi/variation/Unicode-Tag stripping, `TarpitGuard` scanning both raw and post-stripped prefixes against `>64 KiB` comment-padding and Markov crawl tarpits, and per-call CSPRNG `<untrusted_data nonce="...">` fencing (`Zeroizing` nonce bytes).

## Consequences

- **Positive:** Even if an adversary achieves total prompt-injection control over an optional Tier 2/3 micro-SLM, the model cannot alter HTTP targets, inject subprocess arguments, escape MCP workspace confinement, or exfiltrate restricted credentials.
- **Trade-offs:** Adds explicit declassification ceremonies at crate boundaries, which is enforced cleanly by the Rust type checker at zero runtime overhead for trusted paths.
