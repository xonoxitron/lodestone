---
name: lodestone
description: Master orchestrator skill for LODESTONE v0.1.0 — single-binary pure-safe-Rust (#![forbid(unsafe_code)]) authorized autonomous pentest and bug bounty framework featuring fail-closed Scope AST & SSRF proxy, zero-key Chaos diff, BehavioralGatekeeper (7 non-overridable invariants + BLAKE3 hash-chained receipts), EV/Whittle/Rarity/ValuePerStep/STADS quantitative planning, all 6 Non-Overlapping SOTA Frontier Engines (Hawkes/Weibull Race + SLA Liquidity, 6-Axis Posture Lattice Drift, FIDES Cross-Program Blast-Radius + HHI, Joint Shannon EIG + Role-Policy Matrix, Shapley Attribution + 5-Signal Root-Cause CVD Clusterer, Anytime-Valid ONS e-Processes / e-BH / e-CUSUM), CPU-first LeJEPA+SIGReg + Conformal Risk Control + opt-in Frontier API-Key LLMs, Dual CLI (lodestone tui) + Web (lodestone ui, 57.7 KB) 6-tab control plane, 24-tool stdio MCP 2025-11-25 server (19 read-only core / 5 full), 27 top-level / 47 leaf CLI commands, and offline bounty-report-studio CVD handoff halting strictly at PendingHumanReview.
---

# LODESTONE: Master Orchestrator Skill (`v0.1.0`)

Use this skill as the primary entry point for operating **LODESTONE** across CLI, stdio MCP `2025-11-25`, Terminal TUI (`lodestone tui`), and Loopback Web Console (`lodestone ui`). For specialized operational loops, load the two companion skills in this repository:
- **Live Triage, Stuck-Bounty Steering & 4-Lane Auth Batching:** [`skills/lodestone-triage-and-steering/SKILL.md`](../lodestone-triage-and-steering/SKILL.md)
- **Prior-Art Collision Pivoting, Bayesian Min-Cut Chains & Cryptographic CVD:** [`skills/lodestone-collision-and-chains/SKILL.md`](../lodestone-collision-and-chains/SKILL.md)

> **Non-Negotiable Authorization & Safety Contract (`ZERO_AUTO_SUBMISSION_ENFORCED = true`, `allow_llm_override = false`):** LODESTONE is an **authorized autonomous pentesting and bug bounty framework** governed by fail-closed scope enforcement with ZERO uncontrolled destructive payloads and ZERO automated bug bounty platform submission endpoints or credentials. Every autonomous action passes through `BehavioralGatekeeper` (7 non-overridable fail-closed invariants + BLAKE3 receipt chain). Every corroborated finding requires a verified `OracleProofReceipt` (`>= 2/3` strict-majority replays + rejected negative control) and halts unconditionally at `FindingStatus::PendingHumanReview`.

---

## 1. Choose the Right Operator / Agent Surface

| Surface | Entrypoint | Mutates State? | Best For |
| :--- | :--- | :---: | :--- |
| **Stdio MCP (`core`)** *(default for AI agents)* | `lodestone --config deploy/pod-4gb.toml mcp --profile core --workspace-root .` | **No** (`19` read-only tools) | Antigravity, Claude Code, Cursor, Codex, OpenCode: diagnostics, scope eval, alerts, EV/Rarity/VoS rankings, auth batch footprinting, collision checks, Gatekeeper audit, all 5 SOTA Frontier queries, scorecard, offline Merkle verification |
| **Stdio MCP (`full`)** | `lodestone --config deploy/pod-4gb.toml mcp --profile full --workspace-root .` | Local DB / confined files only (**0** auto-submit) | Adds `scope_sync`, `chaos_sync`, `export_policy`, `prepare_cvd_draft`, and Gatekeeper-gated `steer_program` |
| **Terminal TUI (`lodestone tui`)** | `lodestone tui [--once] [--plain] [--attach http://127.0.0.1:8420]` | Live steering via `SteeringController` | Interactive 6-tab SSH/terminal control plane (`crossterm 0.29`, CWE-150 sanitized, Unicode width-aligned, all 6 SOTA Frontiers, hotkeys `1–6`, `p/u/f/b/a/v/s/x/?/q`) |
| **Loopback Web Console (`lodestone ui`)** | `lodestone ui --bind 127.0.0.1:8420 [--read-only]` | `POST /api/steer` (403 in `--read-only`) | `57.7 KB (< 60 KB)` zero-CDN `.textContent`-only 6-tab dark web console (`14` routes incl. `GET /api/frontiers`), 1-click alert remediation & live SSE |
| **CLI (`lodestone`)** | `lodestone [--profile 2gb\|4gb\|8gb] <subcommand> --json` | Per subcommand (`27` top / `47` leaf) | Zero-network `demo`, `bench`, `init`, `chaos seed-boresight`, `run`, `daemon`, `replay`, `sync`, `race`, `drift`, `blast-radius`, `policy-matrix`, `findings cluster`, `scorecard --fdr`, `steer` (`10` leaves), `export` |

---

## 2. Drop-In Stdio MCP `2025-11-25` Configuration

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

### Complete `24`-Tool MCP Matrix (`19` Read-Only `core` + `5` `full`-Only)

Always send `initialize` (+ `notifications/initialized`) first (`-32600` pre-init, batch-array & primitive gate, `MAX_MCP_QUERY_LIMIT = 500`, `MAX_MCP_JSON_DEPTH = 64`, `\u0000` NUL ban `-32602`, pre-creation ancestor `--workspace-root` jail).

| # | Tool | Profile | Purpose |
| :-: | :--- | :---: | :--- |
| 1 | `doctor` | `core` | Host recon binaries, `11` public sibling suite tools, cgroup pressure, non-destructive remediation hints |
| 2 | `scope_list` | `core` | List active authorized programs in SQLite |
| 3 | `scope_eval` | `core` | Fail-closed `CompiledScopeAst` decision (`passive`, `active_safe`, `authorized_auth_diff`, `whitebox_repo`) |
| 4 | `chaos_status` | `core` | Chaos public dataset watermarks & compressed hash counts |
| 5 | `rank_targets` | `core` | Enriched targets (`rank_targets_enriched`) ranked by `EV_0`, `Rarity (1–4x)`, `Whittle`, `ValuePerStep (VoS)`, collision score, Bandit & Knapsack slice |
| 6 | `scorecard` | `core` | Brier, BSS, 10-bin ECE, Conformal Risk Control (`crc_threshold`/`alpha`/`risk`), STADS `pod_hours_saved`, `auto_demoted` (CLI `scorecard --fdr` adds Wang-Ramdas Fleet e-BH & Page e-CUSUM) |
| 7 | `hypotheses_list` | `core` | `HypothesisLedger` FSM nodes, log-odds, probe budgets & proof receipts |
| 8 | `findings_list` | `core` | Secret-redacted findings, `ChainGraph` chains, Bayesian Noisy-OR & Dinic Min-Cut (`zero_auto_submission_enforced: true`) |
| 9 | `verify_evidence` | `core` | Offline RFC 6962 Merkle v2 + Ed25519 `verify_strict` verification (blocks `.db*` & signing keys) |
| 10 | `sync_status` | `core` | Brokerless Jump-Hash shard identity (`index/total`), local sync seq & peer CRDT cursors |
| 11 | `alerts_list` | `core` | Actionable `AlertEngine` items (`Critical`/`Warn`/`Info`) filterable by `severity` & `program_id` |
| 12 | `footprint_batch` | `core` | Smart `TargetFootprintClassifier` + 4-lane `BatchLanePartitioner` plan & non-secret `SessionRegistry` |
| 13 | `collision_check` | `core` | 5-axis prior-art duplicate collision check + 4-strategy `NonCollidingPivot` advisory |
| 14 | `gatekeeper_status` | `core` | `BehavioralGatekeeper` policy, counters, BLAKE3 receipt-chain validity & recent receipts |
| 15 | `competition_race` | `core` | Frontier 1 Hawkes/Weibull First-Mover half-lives, urgency & Empirical-Bayes zombie SLA alerts |
| 16 | `posture_drift` | `core` | Frontier 2 passive 6-axis security-posture lattice regressions, JSD/Wasserstein-1 & Page-Hinkley boiling-frog drift |
| 17 | `blast_radius_scan` | `core` | Frontier 3 FIDES public-only cross-program blast-radius opportunities + portfolio vendor `HHI` (`auto_submit_prohibited: true`) |
| 18 | `policy_matrix_audit` | `core` | Frontier 4 per-program Shannon `EIG_ROI` plans, passive RBAC/ABAC/BOLA anomalies & marginal `TestAccountRoiPlan` |
| 19 | `chain_shapley_cluster` | `core` | Frontier 5 exact/MC Shapley chain attribution, Grabisch-Roubens synergy & 5-signal root-cause CVD clusters preventing self-duplicates |
| 20 | `scope_sync` | `full` | Refresh local/public scopes, persist diffs & cancel revoked `work_units` |
| 21 | `chaos_sync` | `full` | Zero-key conditional Chaos index/ZIP streaming diff |
| 22 | `export_policy` | `full` | Compile verified `caplock.toml` & `L.A.Z.A.R.U.S.` `allow.txt` (+ optional HMAC `allow.sig`) |
| 23 | `prepare_cvd_draft` | `full` | Run offline 6-step `bounty-report-studio` pipeline halting at `PendingHumanReview` |
| 24 | `steer_program` | `full` | Execute any of the `10` Gatekeeper-audited `SteeringAction`s (refused `-32601` in `core`) |

---

## 3. Adaptive Local-First AI + Opt-In Frontier API-Key LLMs

LODESTONE beats naive frontier-only ReAct loops on speed, calibration, and cost-per-bounty via **`AdaptiveTierSelector`** (`crates/lodestone-ai/src/frontier.rs`):

- **Tier 0 (`< 1 us`, `$0`):** `EV_0`, `24x24` Cholesky Bandit, `WhittleRescanIndex`, `RarityExplorationEngine`, `ValuePerStepPlanner`, `LagrangianKnapsackScheduler`, STADS.
- **Tier 1 (`~50 us`, `$0`):** Pure-safe-Rust `LeJepaWorldModel` (`109,711` params) + 3-head MPC + `VennAbersCalibrator` + `ConformalRiskController` (Split CRC + Online PID).
- **Tier 1.5 / Tier 2 (`$0` local):** Optional loopback Laya ONNX `/v1/systemone` and local `ASMIE` / 2B–4B GGUF `llama-server`.
- **Tier 3 Opt-In Frontier API (`FrontierApiBackend`):** Supports **`OpenAi`** (`OPENAI_API_KEY`), **`Anthropic`** (`ANTHROPIC_API_KEY`), **`Gemini`** (`GEMINI_API_KEY`), and **`OpenAiCompatible`** (`LODESTONE_FRONTIER_API_KEY`, OpenRouter/DeepSeek/vLLM or loopback `caplock :8788`). Strictly fail-closed offline (`allow_remote_tier3 = false` default), HTTPS-only for remote endpoints, `Zeroizing<String>` keys, pre-flight `SecretRedactor` egress scrubbing (`strict_redact_egress = true`), and **Value-of-Escalation (`VoE`)** gating—escalating ONLY when uncertainty (`H_norm`/`u_va`) AND expected EV lift exceed call cost, with per-tier Brier auto-demotion!

---

## 4. 30-Second Agent Bootstrap Workflow

```bash
# 1. Verify host binaries, sibling suite tools, and pod profile
lodestone --config deploy/pod-4gb.toml doctor --json

# 2. Run 100% zero-network E2E verification across all flagship engines
lodestone --no-color demo

# 3. Render one deterministic terminal snapshot of the unified 6-tab control plane
lodestone --config deploy/pod-4gb.toml tui --once --plain

# 4. Inspect live benchmark envelope (RSS <= 50 MiB, Knapsack, LeJEPA, Whittle, Min-Cut & all 6 SOTA Frontiers)
lodestone bench --json

# 5. Inspect Fleet e-BH FDR certificate & Page e-CUSUM compliance stress
lodestone --config deploy/pod-4gb.toml scorecard --fdr --json
```

- Complete single-file manual: [`llms-full.txt`](../../llms-full.txt) | Fast index: [`llms.txt`](../../llms.txt) | 20-Diagram Visual Atlas: [`docs/VISUAL_ARCHITECTURE.md`](../../docs/VISUAL_ARCHITECTURE.md)
- Deep docs: [`docs/MATHEMATICS.md`](../../docs/MATHEMATICS.md) · [`docs/MICRO_AI.md`](../../docs/MICRO_AI.md) · [`docs/MCP_AND_AGENTS.md`](../../docs/MCP_AND_AGENTS.md) · [`docs/ECOSYSTEM_INTEGRATION.md`](../../docs/ECOSYSTEM_INTEGRATION.md) · [`CITATIONS.bib`](../../CITATIONS.bib)
