# ADR-0009: Fail-Closed `BehavioralGatekeeper`, Live Steering & Unified Dual CLI+Web TUI

- **Status:** Accepted
- **Date:** 2026-12-30
- **Scope:** `crates/lodestone-core/src/gatekeeper.rs`, `crates/lodestone-app/src/{control_plane,daemon,tui,ui,mcp}.rs`

## Context

Long-running autonomous monitoring daemons require two complementary operational guarantees:
1. **Unbreakable Anti-Derailment Guardrails:** Even with calibrated scoring and STADS stopping, an autonomous loop can still encounter stuck dead-letters, repeating actions (`A -> A -> A`), ping-pong oscillations (`A -> B -> A -> B`), runaway program spend, or prompt-injection attempts trying to relax safety boundaries.
2. **Immediate Human Observability & Live Steering:** Operators running pods over SSH or locally need a single coherent live control plane—without maintaining divergent CLI, web, and MCP schemas—to see critical alerts immediately, unstick stalled bounties, boost rare corners, mark test accounts provisioned (`1` or `2` roles), or halt a program on demand.

## Decision

1. **`BehavioralGatekeeper` (`crates/lodestone-core/src/gatekeeper.rs`):**
   - Enforce **7 non-overridable fail-closed invariants** in strict priority order on every autonomous proposal and steering command: (1) Zero-Auto-Submission Tripwire, (2) CaMeL/FIDES `CapabilitySinkPolicy`, (3) Hard Scope + `ScopeEvaluator` + `scope_distance <= 1` + `ShardConfig::owns_asset` + `AutomationPolicy` + `prohibited_classes`, (4) `TarpitGuard`, (5) bounded ring-buffer (`MAX_HISTORY_KEYS = 4096`) loop (`A->A->A`) & oscillation (`A->B->A->B`) detection, (6) step/window/spend budget governor (`NaN`/`±Inf`/negative fail-closed), (7) goal-alignment guard.
   - Enforce non-overridable `GatekeeperPolicy` (`allow_llm_override = false`, `enforce_zero_auto_submit = true`) at `serde` deserialization (`try_from`) and emit domain-separated JCS+BLAKE3 hash-chained `GatekeeperReceipt`s (`verify_receipt_chain`).
2. **Unified `ControlPlaneSnapshot`, `SteeringController`, `SessionRegistry` & `AlertEngine` (`control_plane.rs`):**
   - Power **three** interfaces from ONE shared contract:
     - **`lodestone tui`** (`crossterm 0.29` async non-blocking PTY loop + DEC 2026 flicker-free synchronized rendering, 6 interactive tabs, `--once`/`--plain` headless snapshots, CWE-150 ANSI scrubbing on every external string, loopback-only `--attach` client with auto-CSRF recovery).
     - **`lodestone ui`** (`< 60 KB` embedded zero-CDN zero-`innerHTML` 6-tab Live Pentest Web Console, `16` routes incl. `GET /api/control-plane`, `GET /api/alerts`, `GET /api/frontiers`, `GET /api/graph/ego` SVG Ego Graph, `GET /favicon.ico` `204`, CSRF+Origin+Gatekeeper-guarded `POST /api/steer`, `BroadcastChannel` SSE, atomic `0o600` `ui-session.csrf`).
     - **`lodestone mcp`** (expanded to `27` tools in `v0.2.0`: `22` read-only `core` incl. `alerts_list`, `footprint_batch`, `collision_check`, `gatekeeper_status`, 5 SOTA Frontier tools, `state_search`, `chain_ego`, and `mcp_batch`, plus `5` `full`-only incl. `steer_program`, with universal LEANE `format: "compact"` and exact 3-tier `max_tokens`).
   - Persist per-bounty steering overrides and strictly non-secret `SessionSlotMetadata` atomically in `0o600` `<data_dir>/steering-state.json` (zero session tokens or cookies on disk).

## Consequences

- **Positive:** Single-dependency (`crossterm 0.29`) minimal binary delta under `#![forbid(unsafe_code)]`, 100% parity between SSH TUI, Web Console, and MCP agents, and cryptographically auditable anti-derailment receipts for every automated or operator-steered decision.
- **Trade-offs:** Steering mutations require a running `DaemonState` (or local `ui-session.csrf` when using `tui --attach`), preserving strict local-operator isolation.
