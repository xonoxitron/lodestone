# MCP `2025-11-25`, Autonomous AI Agents & Unified Dual CLI+Web Control Plane

LODESTONE powers **three** local-only operator and AI-agent surfaces from ONE shared, secret-redacted `ControlPlaneSnapshot` + `SteeringController` + `AlertEngine` + `SessionRegistry` contract (`crates/lodestone-app/src/control_plane.rs`):

1. **Zero-dep Async Stdio JSON-RPC 2.0 MCP `2025-11-25` Server (`lodestone mcp`)** — **`27` tools** (`22` strictly read-only `core` incl. `state_search`, `chain_ego`, `mcp_batch` + `5` local-only `full`, zero auto-submit) with universal `format: "compact"` (LEANE `61%–93%` token savings) and exact 3-tier `max_tokens` budgeting.
2. **Interactive 6-Tab Terminal TUI (`lodestone tui`)** — `crossterm 0.29` async non-blocking PTY loop (`< 10 ms` input responsiveness) + DEC 2026 synchronized flicker-free rendering (zero `\x1b[2J`), CWE-150 sanitized, CJK/Unicode display-column aligned, Live Activity feed, headless `--once`/`--plain` snapshots, and loopback-only `--attach` with auto-CSRF recovery (zero local SQLite open).
3. **Embedded Loopback Axum + SSE Web Console (`lodestone ui`)** — **`59.3 KB (< 60 KB)`** zero-CDN zero-`innerHTML` 6-tab Live Pentest Web Console (`16` routes incl. `GET /api/frontiers`, `GET /api/graph/ego`, `GET /favicon.ico` `204`), live SSE `kind: "activity"` stream, `< 4 KB` interactive SVG Attack-Chain Ego Graph, `BroadcastChannel` multi-tab SSE sharing, live `POST /api/steer`, 1-click alert remediation, and `0o600` `ui-session.csrf` with restart recovery.

> **Visual Reference:** See complete actor, trust-boundary, FSM, and control-plane diagrams in [`docs/VISUAL_ARCHITECTURE.md`](VISUAL_ARCHITECTURE.md) — [Diagram 1 (360° System Context and Trust Boundaries)](VISUAL_ARCHITECTURE.md#1-360-system-context-actors-and-trust-boundaries), [Diagram 3 (Behavioral Gatekeeper and FIDES-CaMeL Defense Boundary)](VISUAL_ARCHITECTURE.md#3-behavioral-gatekeeper-and-fides-camel-defense-boundary), [Diagram 13 (Work-Unit Lease-Steering and Finding Lifecycles)](VISUAL_ARCHITECTURE.md#13-work-unit-lease-steering-and-finding-verification-lifecycles), and [Diagram 14 (Unified Dual Control Plane: CLI TUI, Web Console, CLI and 27-Tool MCP)](VISUAL_ARCHITECTURE.md#14-unified-dual-control-plane-cli-tui-web-console-cli-and-27-tool-mcp).

---

## 1. Drop-In MCP `2025-11-25` Client Configuration

Start read-only with `--profile core` (**`22` read-only tools**, default). Only enable `--profile full` (**`27` tools**, still **zero auto-submission**) when you want the agent to refresh scopes/Chaos, export local sibling policies, generate offline `bounty-report-studio` dossiers, or execute Gatekeeper-audited `steer_program` overrides.

### Antigravity / Claude Code / Cursor / Codex / OpenCode (`mcpServers`)

```json
{
  "mcpServers": {
    "lodestone": {
      "command": "/usr/local/bin/lodestone",
      "args": [
        "--config", "/etc/lodestone/pod-4gb.toml",
        "mcp",
        "--profile", "core",
        "--workspace-root", "."
      ]
    }
  }
}
```

### Protocol & Transport Security Invariants (`crates/lodestone-app/src/mcp.rs`)

- **Protocol Negotiation:** Supports `2025-11-25` (default), `2025-06-18`, `2025-03-26`, and `2024-11-05`.
- **Dual Auto-Detected Framing:** Accepts and mirrors both `NDJSON` (`<json>\n`) and LSP-style `Content-Length: <N>\r\n\r\n<json>` using incremental chunked LSP reads (blocking forged `Content-Length: 1677216` memory-exhaustion frames).
- **Strict Bounded Reads & JSON Guards:** `MAX_MCP_FRAME_BYTES = 16 MiB`, `MAX_MCP_HEADER_LINE_BYTES = 8 KiB`, `MAX_MCP_HEADER_LINES = 32`; rejects signed/non-digit or duplicate `Content-Length` headers, JSON-RPC batch arrays, `id: null`, composite IDs (`-32600`), iterative JSON depth `> 64`, and recursive `\u0000` NUL bytes (`-32602`).
- **Pre-Initialize Lifecycle Gate:** Calling `tools/list` or `tools/call` before `initialize` completes is rejected with JSON-RPC `-32600`.
- **Query Clamping, Secret-File Blocks & Workspace Jail:** List/rank `limit` arguments clamp strictly to `1..=500`; `verify_evidence` blocks reading `lodestone-signing.key`, `.db*`, directories, and files `> 16 MiB`; `resolve_confined_path` rejects `..`/prefixes and verifies the canonical ancestor inside `--workspace-root` before creating directories; write tools enforce `CapabilitySinkPolicy` (`SinkKind::McpFileWrite`).

- **Universal LEANE Compact Format & 3-Tier Token Budgeting:** Every tool accepts optional `format: "json" | "compact"` (LEANE achieves `61%–93%` byte/token savings with `in <prefix>/` factoring and honest `no "<q>" : <reason>` abstention) and `max_tokens` (`>= 32`, `bytes.div_ceil(4)` 3-tier cap: exact fit -> zero-drift `shrunk_lists` + `not_shown` -> hard `<= 32`-token `bounded_summary`; error payloads are **never** truncated).

---

## 2. Complete MCP Tool Surface (`22` Core + `5` Full = `27` Tools)

All **`22`** `--profile core` tools carry `annotations.readOnlyHint = true` and `destructiveHint = false` (and all `27` tools advertise optional `format` and `max_tokens` in `inputSchema`):

| # | Tool Name | Profile | Required / Optional Arguments | Deterministic Output |
| :-: | :--- | :---: | :--- | :--- |
| 1 | `doctor` | `core` | `{}` | Readiness of recon binaries, `11` optional public sibling suite tools, cgroup watchdog, non-destructive remediation hints, and `zero_auto_submission_enforced` |
| 2 | `scope_list` | `core` | `{}` | `{ count, programs[] }` active authorized `ProgramRecord`s in SQLite |
| 3 | `scope_eval` | `core` | `target` *(req)*, `action` (`passive` \| `active_safe` \| `authorized_auth_diff` \| `whitebox_repo`) | Fail-closed `ScopeDecision` (`Allow` / `Deny` + exact matching rule or exclusion reason) |
| 4 | `chaos_status` | `core` | `{}` | Tracked Chaos public dataset programs, ETag watermarks, and compressed hash counts |
| 5 | `rank_targets` | `core` | `limit` *(opt, default `20`, max `500`)* | Enriched targets (`rank_targets_enriched`) sorted by `EV_0`, `Rarity (1–4x)`, `Whittle`, `ValuePerStep (VoS)`, collision score, contextual bandit, and Knapsack slice |
| 6 | `scorecard` | `core` | `{}` | `CalibrationMetrics`: Brier, BSS, 10-bin ECE, Conformal Risk Control (`crc_threshold`, `crc_target_alpha`, `crc_empirical_risk`), STADS `pod_hours_saved`, `auto_demoted` |
| 7 | `hypotheses_list` | `core` | `program_id` *(opt)*, `limit` *(opt, default `50`, max `500`)* | `{ count, hypotheses[] }` FSM states, log-odds, probe budgets, and proof receipts |
| 8 | `findings_list` | `core` | `program_id` *(opt)*, `limit` *(opt, default `50`, max `500`)* | `{ count, findings[], chains[], chain_analysis, zero_auto_submission_enforced: true }` (`SecretRedactor`-scrubbed findings + Bayesian Noisy-OR & Dinic Min-Cut) |
| 9 | `verify_evidence` | `core` | `bundle_path` *(req, confined)*, `expected_pubkey_hex` *(opt, 64-hex pin)* | `BundleVerificationReport` (RFC 6962 Merkle v2 BLAKE3/SHA-256 + Ed25519 `verify_strict` + `pinned_pubkey_verified`) |
| 10 | `sync_status` | `core` | `{}` | `{ shard_index, shard_total, current_sync_seq, peer_cursors[] }` |
| 11 | `alerts_list` | `core` | `severity` (`critical`\|`warn`\|`info`), `program_id` *(opt)* | `{ alerts[], alert_counts }` actionable `AlertEngine` indicators with remediation hints |
| 12 | `footprint_batch` | `core` | `inputs` *(opt `Vec<TargetFootprintInput>`)* | 4-lane `BatchPartitionPlan` (`ImmediateUnauth`, `ImmediateCredentialed`, `SelfServiceAccountQueue`, `ProvisionedAccountWaitQueue`) + non-secret `SessionRegistry` |
| 13 | `collision_check` | `core` | `finding_key` OR `{ program_id, hypothesis_id }` OR `candidate` | `{ assessment, advisory, non_colliding_pivots }`: 5-axis `CollisionAssessment` + 4-strategy `NonCollidingPivot` advisory |
| 14 | `gatekeeper_status` | `core` | `{}` | `GatekeeperStatusSnapshot`: non-overridable `GatekeeperPolicy`, `BehavioralTelemetry`, BLAKE3 `receipt_chain_valid`, and recent `GatekeeperReceipt`s |
| 15 | `competition_race` | `core` | `program_id` *(opt)* | `CompetitionRaceSummary`: Hawkes/Weibull `P_first_mover`, `first_mover_half_life_hours`, urgency & Empirical-Bayes `ZombieProgramVerdict` alerts |
| 16 | `posture_drift` | `core` | `program_id` *(opt)* | `PostureDriftSummary`: 6-axis monotone posture lattice regressions (zero raw cookie values), JSD/Wasserstein-1 & Page-Hinkley boiling-frog alerts |
| 17 | `blast_radius_scan` | `core` | `program_id` *(opt)*, `finding_class` *(opt)*, `facets` *(opt `<= 500` `LabeledFacet[]`)* | `BlastRadiusSnapshot`: FIDES public-only cross-program opportunities (4 mandatory safety attestations) + portfolio vendor `HHI`, `auto_submit_prohibited: true` |
| 18 | `policy_matrix_audit` | `core` | `program_id` *(opt)* | `{ count, summaries[], passive_analysis_only: true, auto_submit_prohibited: true }`: per-program isolated Shannon `EIG_ROI`, role-policy anomalies & `TestAccountRoiPlan` |
| 19 | `chain_shapley_cluster` | `core` | `program_id` *(opt)* | `ChainShapleyClusterSnapshot`: exact/MC Shapley chain attribution, Grabisch-Roubens synergy & 5-signal consolidated root-cause CVD clusters (`auto_submit_prohibited: true`) |
| 20 | `state_search` | `core` | `query` *(req)*, `entity_kind` *(opt)*, `program_id` *(opt)*, `limit` *(opt)* | SQLite FTS5 BM25 ranked hits across `program`/`asset`/`finding`/`hypothesis` with hostile-query sanitization & honest empty abstention |
| 21 | `chain_ego` | `core` | `program_id` *(req)*, `seed_node_id` *(opt)*, `hops` (`1..=2`), `direction` (`both`\|`out`\|`in`), `as_of_unix` *(opt)*, `limit_nodes`/`limit_edges` *(opt)* | Bounded temporal attack-chain ego neighborhood with persisted `graph_edges.updated_at` slicing, cross-program isolation & `not_shown` counters |
| 22 | `mcp_batch` | `core` | `calls` *(req `1..=8` read-only tool calls)* | Executes up to 8 read-only tools in one round-trip; rejects all 5 mutating tools & nested `mcp_batch` fail-closed even under `--profile full` |
| 23 | `scope_sync` | `full` | `offline_only` *(opt, default `true`)* | Syncs local fixtures / public feeds (`0o600` `feed-cache.json` ETag `304`), persists scope diffs, cancels revoked `work_units` |
| 24 | `chaos_sync` | `full` | `dry_run` *(opt, default `true`)*, `fixture` *(opt)*, `program_id` *(opt)*, `limit` *(opt)* | Polls Chaos index/deltas under zip-bomb & scope guards with safe unfiltered-only ETag caching |
| 25 | `export_policy` | `full` | `program_id` *(req)*, `out_dir` *(req, confined)* | Writes lossless `caplock.toml` and `L.A.Z.A.R.U.S.` `allow.txt` (+ optional HMAC `allow.sig`) |
| 26 | `prepare_cvd_draft` | `full` | `finding_key` *(req)*, `out_dir` *(req, confined)* | Runs offline 6-step `bounty-report-studio` pipeline halting strictly at `FindingStatus::PendingHumanReview` |
| 27 | `steer_program` | `full` | `action` (`SteeringAction`), `reason` *(opt)* | Gatekeeper-audited live per-bounty steering (`10` actions; refused `-32601` in `core`; returns BLAKE3 `GatekeeperReceipt`) |

---

## 3. FIDES-CaMeL Information-Flow Control and Trust Boundary (`lodestone-core::ifc`)

External target responses are treated as **100% hostile adversarial input** (`Integrity::Low`). LODESTONE enforces deterministic control/data-flow separation in Rust (`arXiv:2503.18813` CaMeL, `arXiv:2505.23643` FIDES), backed by `BehavioralGatekeeper`'s 7 non-overridable invariants (`crates/lodestone-core/src/gatekeeper.rs`):

```mermaid
sequenceDiagram
    participant T as Remote Target (Untrusted)
    participant N as ScopedHttpClient / ScopeEgressProxy
    participant IFC as lodestone-core::ifc + BehavioralGatekeeper
    participant POL as CapabilitySinkPolicy
    participant SLM as Optional Tier 1.5/2/3 AI (Local / Frontier)

    T->>N: Raw HTTP body / headers (possible prompt injection / Markov tarpit)
    N->>IFC: Wrap in Untrusted<RawHttpSnippet> (Integrity::Low, no Deref/AsRef)
    IFC->>IFC: TarpitGuard::inspect_http + BehavioralGatekeeper 7-invariant check
    IFC->>IFC: declassify_http_response (strip scripts/styles/comments/Unicode/secrets)
    IFC->>POL: evaluate_sink(label, SinkKind::HttpProbeTarget | SubprocessArg)
    POL-->>IFC: DENY (Integrity::Declassified < Integrity::High)
    IFC->>POL: evaluate_sink(label, SinkKind::Tier2LlmPrompt)
    POL-->>IFC: ALLOW (Confidentiality != Restricted && Integrity >= Declassified)
    IFC->>SLM: nonce_fence_untrusted (+ SecretRedactor egress scrub for Frontier)
    SLM-->>IFC: Strictly parsed #[serde(deny_unknown_fields)] advisory JSON
```

- **Monotone Lattice Join (`FidesLabel::join`):** Combining two labeled values yields `Confidentiality::max` and `Integrity::min`, making silent taint laundering structurally impossible.
- **Deterministic Sink Policy (`CapabilitySinkPolicy::evaluate_sink`):**
  - `Confidentiality::Restricted` is rejected on **every** outbound, prompt, file-write, and control-flow sink.
  - `SinkKind::{HttpProbeTarget, SubprocessArg, PolicyExport, McpFileWrite}` strictly require `Integrity::High`.
  - `SinkKind::{Tier2LlmPrompt, CvdDossierLeaf}` require at least `Integrity::Declassified`.
- **Fail-Closed `BehavioralGatekeeper` (`gatekeeper.rs`):** Enforces 7 non-overridable invariants in priority order (Zero-Auto-Submit -> FIDES/CaMeL Taint -> Hard Scope/Shard/Policy -> Tarpit -> Loop `A->A->A` & Oscillation `A->B->A->B` -> Step/Window/Spend Caps -> Goal Alignment) with `allow_llm_override = false` and tamper-evident BLAKE3 hash-chained `GatekeeperReceipt`s.

---

## 4. Dual CLI Terminal TUI (`lodestone tui`) and Loopback Web Console (`lodestone ui`)

Both consoles render 6 streamlined, decluttered tabs from ONE shared `ControlPlaneSnapshot` (+ `FrontiersSnapshot`, `crates/lodestone-app/src/control_plane.rs`):
1. **`[1] Live Ops`** — Live `Critical`/`Warn`/`Info` alert stream with 1-key / 1-click remediations + real-time SSE `kind: "activity"` Live Activity Stream (pause-scroll, zero duplicate mirrors) + clickable KPI summary cards.
2. **`[2] Targets & Steer`** — Instant search + 25/page paginated per-bounty steering table (`Paused`/`Halted`, `Focus`, `Boost`, `RPS/Ceiling`, removable `muted_assets` chips, 2-click inline `Confirm Halt?`, in-place DOM patching preserving focused `<select>`/`<input>`) executing all `10` Gatekeeper-audited `SteeringAction`s.
3. **`[3] Findings & Proof`** — Corroborated findings (`PendingHumanReview`, zero auto-submit), Prior-Art Collision Avoidance & Non-Colliding Pivots, `< 4 KB` safe DOM/SVG Attack-Chain Ego Graph (`GET /api/graph/ego` — cyan Seed, amber dashed Choke Point, crimson Sink, click-to-recenter, zero `innerHTML`), Shapley Root-Cause Consolidated CVD Bundles (`total_self_duplicates_prevented`), and Dinic Min-Cut choke-point plan.
4. **`[4] Scope & Auth`** — 4-lane `BatchLanePartitioner`, email rules, `wasted_auth_wall_probes_avoided`, unlocked EV, single-role removable `SessionRegistry` slots with expiry badges, Marginal Test-Account ROI Planner & passive Role-Policy Anomalies (`PrivInv`/`BOLA`/`BFLA`).
5. **`[5] Intel & Scoring`** — Ranked EV / Rarity / VoS queue joined with Competition Race urgency & finite half-lives, top Shannon `EIG_ROI` passive next action, 6-axis Posture Lattice Regressions/Boiling-Frog, and FIDES Cross-Program Blast-Radius + Portfolio HHI.
6. **`[6] System & Tools`** — `BehavioralGatekeeper` telemetry + BLAKE3 receipt chain + LeJEPA/Venn-Abers/Conformal Risk Control + Wang-Ramdas Fleet e-BH FDR Certificate + Page e-CUSUM Compliance Stress Martingale + live `probing -> doctor_ready` SSE `DependencyDoctor` (`17/17` recon, `11/11` sibling, `Optional SPA Engine: blood-browser`).

### Terminal TUI Hardening (`crates/lodestone-app/src/tui.rs`)

- Built on `crossterm 0.29` with an async non-blocking PTY event loop (`< 10 ms` input responsiveness, `< 50 ms` `q`/`Ctrl+C` exit), DEC 2026 synchronized frames (zero `\x1b[2J` flicker), RAII `TerminalGuard` alternate-screen cleanup on `Drop`, and pure-safe-Rust box drawing (`80..=240` column responsive layout + `< 60x16` narrow-terminal notice + CJK display-width alignment).
- Sanitizes **every** external string with `sanitize_ansi_cwe150` so hostile targets can never inject terminal escape sequences.
- Supports headless deterministic snapshots (`--once`, `--plain`), Live Activity feed, `?` help overlay key isolation, 2-key `x` halt confirmation, universal `s` steer drawer from any tab, hotkeys (`1–6`, `j/k`, `s`, `p`, `u`, `f`, `b`, `a`, `v`, `x`, `r`, `?`, `q`), and loopback-only `--attach http://127.0.0.1:8420` (supports `127.0.0.1`/`127.0.0.2`, rejects non-loopback URLs fail-closed, auto-recovers CSRF from `<data_dir>/ui-session.csrf`).

### Embedded Loopback Web Console Hardening (`crates/lodestone-app/src/ui.rs`)

- **Fail-Closed Loopback Bind & Host-Port Pinning:** Rejects any bind IP where `!ip.is_loopback()` (default `127.0.0.1:8420`). `host_guard_middleware` pins host + port strictly to `127.0.0.1`, `[::1]`, or `localhost` (rejecting trailing dots `localhost.`, `:0`, `:99999`, or `@`/`/`/`\` injection with `403 Forbidden`).
- **CSRF, Origin, SSE Cap & Unified Security Headers:**
  - Mutating `POST` routes (`/api/pause`, `/api/resume`, `/api/sync/trigger`, `/api/steer`) require a single per-session 256-bit OS CSPRNG `X-Lodestone-Csrf` header (`subtle::ConstantTimeEq`), valid loopback `Origin`, and `Sec-Fetch-Site`, returning `403` in `--read-only` mode (with all mutating controls disabled in UI, a `Reload Session` banner on server restart CSRF `403`, and `422` with the BLAKE3 `GatekeeperReceipt` if `BehavioralGatekeeper` rejects a steering command).
  - Writes session CSRF atomically to `0o600` `<data_dir>/ui-session.csrf` (cleaned up on shutdown via RAII drop guard) for seamless `lodestone tui --attach`.
  - Unified middleware applies security headers across ALL **`16` routes** including `GET /api/frontiers`, `GET /api/graph/ego`, `GET /favicon.ico` (`204`), and `BroadcastChannel`-shared `Semaphore(16)` `/api/events` SSE (`503` on saturation): per-response 128-bit CSPRNG CSP nonce (`default-src 'none'; style-src 'nonce-...'; script-src 'nonce-...'; connect-src 'self'`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store`, plus route-level `64 KiB` `DefaultBodyLimit` on `POST /api/steer` & `/api/sync/trigger`.
  - **`59.3 KB (< 60 KB)`** self-contained dark web UI using strictly `.textContent` / `document.createElement` / `document.createElementNS` (zero `innerHTML`, zero external CDNs, embedded JS validated via `node --check`), with `SecretRedactor` scrubbing on `/api/findings`, `/api/frontiers`, and `/api/graph/ego`.
- **All `16` HTTP Routes:** `GET /`, `/favicon.ico`, `/api/status`, `/api/control-plane`, `/api/alerts`, `/api/scorecard`, `/api/rankings`, `/api/hypotheses`, `/api/findings`, `/api/frontiers`, `/api/graph/ego`, `/api/events` (SSE), `POST /api/pause`, `/api/resume`, `/api/sync/trigger`, `/api/steer`.

```bash
# Safe read-only local web dashboard
lodestone --config deploy/pod-4gb.toml ui --read-only

# Live interactive 6-tab terminal TUI
lodestone --config deploy/pod-4gb.toml tui --attach http://127.0.0.1:8420
```
