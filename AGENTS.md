# AGENTS.md: LODESTONE Engineering & Autonomous Operations Contract

This document defines the non-negotiable engineering invariants, authorized pentesting & scope-governance boundaries, MCP protocol rules, and mandatory verification gates for coding and security-operations agents working with **LODESTONE** (`https://github.com/xonoxitron/lodestone`).

- Complete single-file machine manual: [`llms-full.txt`](llms-full.txt) | Fast index: [`llms.txt`](llms.txt)
- Portable 3-Skill Agent Suite: [`skills/lodestone/SKILL.md`](skills/lodestone/SKILL.md) · [`skills/lodestone-triage-and-steering/SKILL.md`](skills/lodestone-triage-and-steering/SKILL.md) · [`skills/lodestone-collision-and-chains/SKILL.md`](skills/lodestone-collision-and-chains/SKILL.md)

---

## 1. Non-Negotiable Engineering Invariants

1. **100% Pure Safe Rust, Zero-Panic Production Code & Strict Dependency Policy (`deny.toml`):**
   - `#![forbid(unsafe_code)]` is mandatory across all 9 workspace crates (`lodestone-core`, `lodestone-scope`, `lodestone-valuation`, `lodestone-ai`, `lodestone-store`, `lodestone-runner`, `lodestone-evidence`, `lodestone-bridges`, `lodestone-app`).
   - Production library & binary code MUST compile with zero `.unwrap()`, zero `.expect()`, zero `panic!()`, zero `unreachable!()`, zero `todo!()`, zero `unimplemented!()`, and zero `dbg!()` (enforced via `--lib --bins` strict Clippy gate).
   - NEVER add `chrono`, `serde_yaml`, `openssl-sys`, `libz-sys`, `zopfli`, or any private/proprietary third-party crate or catalog.
2. **Zero Raw `reqwest::Client` & Fail-Closed Network Egress:**
   - Every public feed request MUST use `lodestone_core::FeedHttpClient` (`HardBlockOnlyResolver` + `redirect::Policy::none()`).
   - Every target-touching HTTP request MUST use `lodestone_core::ScopedHttpClient` (`PinnedScopeResolver` + `redirect::Policy::none()`) or traverse `lodestone_runner::ScopeEgressProxy`.
   - `allow_loopback_sim` MUST default to `false` everywhere in production configs and code; it may be enabled strictly inside isolated `demo` / unit-test harnesses.
3. **Strict Authorized Pentest Scope, Fail-Closed Governance & Zero-Auto-Submission Boundaries:**
   - Never bypass `CompiledScopeAst` exclusions (including URL-prefix & `CONNECT` exclusions), `AutomationPolicy::PassiveOnly`/`ManualOnly`, `eligible_for_submission == false`, unconditional SSRF/IMDS/NAT64/Teredo/6to4 hard-blocks, or per-program GCRA RPS limits.
   - Never add active exploitation payloads, live `metamorph` counter-deception subcommands (`pow`, `trap-bypass`, `stealth`, `trap`, `exposure`), or bug bounty platform submission HTTP calls.
   - Every verified finding MUST carry a validated anti-forgery `OracleProofReceipt` (`>= 2/3` strict-majority positive replays + rejected negative control) and MUST halt strictly at `FindingStatus::PendingHumanReview`.
4. **FIDES/CaMeL Information-Flow Control & Secret Hygiene:**
   - Wrap all untrusted remote HTTP/DNS/artifact inputs in `Untrusted<T>`, maintain monotone `FidesLabel::join` + XERJ post-secret lockout latch, pass through deterministic `declassify_http_response`, enforce `CapabilitySinkPolicy::evaluate_sink`, and wrap Tier 1.5/2/3 prompt excerpts in per-call CSPRNG `nonce_fence_untrusted`.
   - Pass all secrets (`PDCP_API_KEY`, `CHAOS_KEY`, `CAPLOCK_LLM_API_KEY`, `LAZARUS_SCOPE_KEY`) strictly via environment variables (never CLI `argv`), use `0o600` ephemeral YAML proxy configs for `httpx`/`katana`/`nuclei`, use `Zeroizing` where appropriate, and redact all logs/receipts/SARIF/dossiers with `SecretRedactor` (including 5-encoding registered-secret masking) + `sanitize_ansi_cwe150`.
5. **Scientific Calibration, SOTA Frontier Isolation, Graph & Small-Pod Memory Discipline:**
   - Preserve finite-sample `ConformalRiskController` bounds, `WhittleRescanIndex` `[1.0, 3.0]` bounds, `AutoDemotionGuard` fail-closed `NaN` behavior, `BayesianRiskPropagator`/`ChokePointMinCutAnalyzer` convergence, OWASP OAM (`OamEntityKind`/`OamRelation`) schema validation, and all 6 SOTA Frontier mathematical/isolation invariants (Hawkes sub-criticality `<= 0.95`, zero raw cookie values in `PostureDriftEngine`, FIDES public-only + pre-lowercasing secret gate in `BlastRadiusCorrelator`, per-program isolation in `RolePolicyMatrixSolver` & `RootCauseClusterer`, stopping-time `e_value()` in `FleetEbhController`, and `auto_submit_prohibited = true` everywhere).
   - Keep the embedded Axum + SSE dashboard strictly loopback-only (`IpAddr::is_loopback()`, default `127.0.0.1:8420`), with hardened `Host`-header DNS-rebinding defense, constant-time `X-Lodestone-Csrf`, and per-response CSPRNG CSP nonces.
   - Preserve `PodProfile` (`Small2Gb`/`Standard4Gb`/`Performance8Gb`) ceilings, `read_line_capped` (`1 MiB`), Chaos/CT decompression bomb caps, SQLite WAL Schema v5 covering indexes + FTS5 (`lodestone_search_fts`), and the `75%`/`85%`/`92%` cgroup watchdog.
   - Keep `lodestone-core` independent of sibling crates and never introduce cycles between the 7 Wave-1 library crates (`scope`, `valuation`, `ai`, `store`, `runner`, `evidence`, `bridges`).

---

## 2. Autonomous Agent MCP Protocol Contract

When operating LODESTONE via stdio JSON-RPC 2.0 MCP (`2025-11-25`, detailed in [`docs/MCP_AND_AGENTS.md`](docs/MCP_AND_AGENTS.md)):

1. **Handshake First:** Always send `initialize` (and `notifications/initialized`) before `tools/list` or `tools/call`; pre-initialization tool requests, JSON-RPC batch arrays, JSON primitives, and `id: null`/composite IDs fail closed with `-32600`. Frames use async non-blocking incremental bounded reads (`16 MiB` NDJSON / `8 KiB` LSP headers, unsigned-digit `Content-Length`), iterative depth `> 64` and `\u0000` NUL bytes are rejected with `-32602`, query `limit`s are clamped to `1..=500`, `findings_list` scrubs via `SecretRedactor`, `verify_evidence` blocks `.db*`/`lodestone-signing.key`, and file paths are ancestor-verified inside `--workspace-root` before directory creation.
2. **Start Read-Only (`--profile core`, `22` tools):**
   - `doctor`, `scope_list`, `scope_eval`, `chaos_status`, `rank_targets`, `scorecard`, `hypotheses_list`, `findings_list`, `verify_evidence`, `sync_status`, `alerts_list`, `footprint_batch`, `collision_check`, `gatekeeper_status`, `competition_race`, `posture_drift`, `blast_radius_scan`, `policy_matrix_audit`, `chain_shapley_cluster`, `state_search`, `chain_ego`, `mcp_batch`.
   - All tools support universal `format: "compact"` (LEANE) and exact 3-tier `max_tokens` (`bytes/4` cap, error payloads never truncated); `mcp_batch` enforces a strict read-only allowlist (rejecting mutating tools and nested `mcp_batch` even under `--profile full`).
3. **Controlled State Updates (`--profile full`, `27` tools, ZERO auto-submit):**
   - Adds `scope_sync`, `chaos_sync`, `export_policy`, `prepare_cvd_draft` (strictly local offline `bounty-report-studio` dossier halted at `PendingHumanReview`), and Gatekeeper-audited `steer_program`.

---

## 3. Mandatory Verification Gates

Run all verification gates before opening a PR or cutting a release:

```bash
# 1. Formatting, strict Clippy, zero-panic production Clippy, and rustdoc
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --lib --bins --no-deps -- \
  -D warnings -D clippy::unwrap_used -D clippy::expect_used \
  -D clippy::panic -D clippy::unreachable -D clippy::todo -D clippy::unimplemented
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

# 2. Full workspace unit, property, and integration test suite (debug & release)
cargo test --workspace --all-targets
cargo test --workspace --release

# 3. Supply-chain & banned-crate policy check (requires cargo-deny)
cargo deny check advisories licenses bans sources

# 4. Stripped release build, live doctor, pod config validation, zero-network demo & bench
cargo build --release --locked -p lodestone-app --bin lodestone
./target/release/lodestone --config deploy/pod-2gb.toml doctor --json
./target/release/lodestone --config deploy/pod-4gb.toml doctor --json
./target/release/lodestone --config deploy/pod-8gb.toml doctor --json
./target/release/lodestone demo
./target/release/lodestone bench --json
```
