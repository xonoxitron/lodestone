# Changelog

All notable changes to **LODESTONE** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and LODESTONE adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.2.0] - 2026-12-31

### Added

- **SQLite WAL Schema v5 & FTS5 BM25 Search (`lodestone-store`, `lodestone search`, MCP `state_search`):**
  - Added migration v5 (`CURRENT_SCHEMA_VERSION = 5`, `26` tables total) introducing `lodestone_search_fts_map` and FTS5 virtual index `lodestone_search_fts` for BM25 full-text search across programs, assets, findings, and hypotheses with hostile-query sanitization and honest empty-result abstention.
- **Temporal Attack-Chain Ego Graph & MCP Batch Engine (`lodestone-evidence`, `lodestone-app`):**
  - Added `GET /api/graph/ego` and MCP `chain_ego` supporting 1-hop/2-hop neighborhood traversal, directional slicing (`both`/`out`/`in`), persisted `as_of_unix` temporal edge filtering (`updated_at`), cross-program isolation, and `not_shown` frontier counters.
  - Added MCP `mcp_batch` allowing up to `8` read-only tool calls per batch while failing closed on mutating tools and nested `mcp_batch` even under `--profile full`.
  - Expanded MCP `2025-11-25` server from `24` tools (`19` core / `5` full) to **`27` tools (`22` read-only `core` / `5` local-only `full`)**.
- **LEANE Compact Mode & Exact 3-Tier Token Budgeting (`lodestone-app::mcp`):**
  - Added universal `format: "compact"` (LEANE) across all MCP tools achieving **`61%–93%`** wire/token savings with `in <prefix>/` factoring and honest `no "<q>" : <reason>` abstention.
  - Added universal 3-tier `max_tokens` (`bytes.div_ceil(4)`) budgeting with zero-drift Tier-2 list shrinking, hard Tier-3 bounded summaries (`<= 32` tokens), and guaranteed non-truncation of error payloads.
- **Optional Read-Only SPA Engine & Offline HAR 1.2 Ingestion (`crates/lodestone-runner/src/browser_surface.rs`, `lodestone ingest-har`):**
  - Added `lodestone ingest-har --program <ID> --file <PATH>` (`<= 16 MiB` fail-closed parser) ingesting in-scope endpoints, forms, and posture signals into SQLite while dropping out-of-scope/IMDS entries (`dropped_out_of_scope`) and persisting zero raw secrets/cookies.
  - Added optional `blood-browser` read-only SPA engine detection in `lodestone doctor` (`Optional SPA Engine: blood-browser`).
- **Decluttered 6-Tab Live Pentest Web Console & Flicker-Free Async PTY TUI (`lodestone ui`, `lodestone tui`):**
  - Rebuilt embedded Web Console (`59.3 KB < 60 KB`, `16` routes incl. `GET /favicon.ico` `204` and `GET /api/graph/ego`) with 6 focused tabs (`Live Ops`, `Targets & Steer`, `Findings & Proof`, `Scope & Auth`, `Intel & Scoring`, `System & Tools`), real-time SSE `kind: "activity"` stream, `< 4 KB` zero-`innerHTML` SVG Attack-Chain Ego Graph with click-to-recenter, `BroadcastChannel` multi-tab SSE sharing, instant search + 25/page pagination, in-place DOM patching preserving focused inputs, 2-click inline `Confirm Halt?`, and server-restart CSRF `403` `Reload Session` banner.
  - Upgraded `lodestone tui` with DEC 2026 synchronized frames (eliminating `\x1b[2J` flicker), async non-blocking PTY loop (`< 10 ms` input responsiveness), Live Activity feed, `?` help overlay isolation, 2-key `x` halt confirmation, CJK display-width alignment, universal `s` steer drawer, and `--attach` automatic CSRF recovery (supporting `127.0.0.1`/`127.0.0.2`).
- **Information-Flow & Telemetry Hardening (`lodestone-core`, `lodestone-app`):**
  - Added XERJ FIDES post-secret lockout latch in `lodestone-core::ifc` and 5-encoding registered-secret masker in `lodestone-core::redact`.
  - Added `TelemetryValue<T>` provenance wrapper in `lodestone-core::types` and global `--trace-jsonl` (`LODESTONE_TRACE_JSONL`) stderr diagnostic trace flag keeping `stdout` 100% pure JSON.
  - Added compact human-readable operator tables for `rank`, `race`, `policy-matrix`, `footprint`, `blast-radius`, `alerts`, `gatekeeper`, `chaos status`, and `search`, plus `--limit` / `--program` filters on `chaos sync`, `race`, `blast-radius`, `policy-matrix`, and `footprint`.

### Changed

- **Active ProjectDiscovery (`17/17`) & Sibling Tool (`11/11`) Live Compatibility (`lodestone-runner`, `lodestone-bridges`):**
  - Switched `httpx`, `katana`, and `nuclei` proxy configuration to `0o600` ephemeral YAML proxy configs alongside `HTTP_PROXY`/`HTTPS_PROXY` env vars (zero credentials in CLI `argv`), and fixed real-binary flag/JSONL parsing for `naabu`, `tlsx`, and `subfinder`.
  - Updated `boresight` (`--no-llm` + `rc=1` JSON stdout parsing), `bulkhead` (compiled eBPF/userspace diagnostics), and `caplock policy validate` compatibility across live scope exports.
- **Live Scope & Chaos Feed Reliability (`lodestone-scope`, `lodestone-app`):**
  - Added persistent `0o600` `feed-cache.json` conditional `ETag`/`Last-Modified` (`304 Not Modified`) caching for `scope sync` and safe unfiltered-only Chaos ETag persistence (never caching on `--dry-run`, `--program`, or partial `--limit` batches).
  - Removed deprecated `federacy_data.json` from `BountyTargetsDataConnector` defaults (now 4 active defaults: `hackerone`, `bugcrowd`, `intigriti`, `yeswehack`, with opt-in custom-mirror support preserved) and added per-platform error isolation.
  - Reclassified mobile app stores, browser extension stores (`chromewebstore.google.com`, `addons.mozilla.org`), and blockchain explorers away from web URL targets, and reduced `chaos seed-boresight` peak RSS by `12.9x`.
- **Workspace Packaging & MSRV Hygiene:**
  - Bumped workspace version to `0.2.0` across all 9 crates, `Cargo.lock`, `Dockerfile`, brand SVGs, and social preview PNG; switched all production HTTP User-Agent strings to `env!("CARGO_PKG_VERSION")`.
  - Aligned declared `Cargo.toml` MSRV (`rust-version = "1.89"`) with `Cargo.lock` dependencies and fixed Rust 1.89 `clippy::manual_is_multiple_of` lints.
  - Hardened `.gitignore` against local `/lodestone.toml`, `/lodestone-data/`, and `/lodestone-out/` artifacts.

### Fixed

- Resolved all Wave 2–3C live browser, PTY TUI, MCP, feed, and CLI QA findings (`0` P0, `0` P1, `0` P2 remaining), including Tab 3 SVG Attack-Chain Ego Graph visibility/click-to-recenter, Tab 1 SSE activity deduplication, `FindingPendingHumanReview` `(Tab 3)` alert label, `chaos sync` premature `304` ETag lockouts, `yeswehack:outscale` `caplock` export, `chain_ego` SQLite `as_of_unix` filtering, and MCP `max_tokens: 32` wire-exactness.
- Fixed documentation drift across `README.md`, `ARCHITECTURE.md`, `SECURITY.md`, `AGENTS.md`, `THREAT_MODEL.md`, `docs/*.md`, `skills/*/SKILL.md`, `llms.txt`, `llms-full.txt`, and vector schematics (`Schema v5`, `wal_autocheckpoint = 4096`, `docker-compose` loopback UI notes, `29/49` CLI, `27`-tool MCP).

### Verification

- **Workspace Tests (`--release`):** `1,108 / 1,108 PASS` across `30` suites (`0` failed, `0` ignored).
- **Static & Safety Gates:** `cargo fmt --all -- --check`, zero-panic `--lib --bins` Clippy, `--all-targets` Clippy, and `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` all pass with `0` warnings; `#![forbid(unsafe_code)]`, `0` banned crates, `ZERO_AUTO_SUBMISSION_ENFORCED = true`.
- **Release Binary & Hardened 2 GB Docker Image:** Stripped LTO binary `22.06 MiB` (`23,129,688` B); non-root `uid=10001` Debian-slim `lodestone:local` image `124.97 MiB` (`131,038,204` B) passing `--read-only --cap-drop=ALL --security-opt=no-new-privileges:true` `--version`, `doctor --json`, and `daemon --max-cycles 1` smoke tests.

---

## [0.1.0] - 2026-12-30

### Added

- Initial public release of **LODESTONE** — single-binary, pure-safe-Rust (`#![forbid(unsafe_code)]`) 9-crate flat-star authorized autonomous pentesting, bug bounty valuation, micro-AI, and verified CVD framework for `2 GB` / `4 GB` / `8 GB` Linux pods.
- Fail-closed indexed `CompiledScopeAst` (`WildcardTrie` + `BitRadixTrie`), RFC 9110 `ScopeEgressProxy` with 100%-RRset DNS pinning & dual GCRA rate limiting, 7-invariant `BehavioralGatekeeper`, and compile-time FIDES/CaMeL `Untrusted<T>` taint tracking.
- Tier-0 quantitative decision stack (`EV_0`, `24x24` Cholesky contextual bandit, exact $O(1)$ Whittle rescan index, 6-facet Rarity exploration, Wald/SPRT `ValuePerStep`, 20/10/70 Lagrangian Knapsack, STADS optimal stopping) + Tier-1 pure-safe-Rust `LeJepaWorldModel` + SIGReg + 3-head counterfactual MPC + Venn-Abers PAVA + Split/PID Conformal Risk Control + opt-in Tier-3 Frontier API adapters.
- Six non-overlapping SOTA Frontier engines: Hawkes/Weibull duplicate race & SLA liquidity (F1), 6-axis posture lattice & Page-Hinkley boiling-frog drift (F2), FIDES public-only cross-program blast-radius & HHI (F3), multi-hypothesis Shannon EIG & role-policy matrix solver (F4), exact/MC Shapley chain attribution & 5-signal root-cause CVD clusterer (F5), and anytime-valid ONS e-processes / Wang-Ramdas fleet e-BH / Page e-CUSUM compliance stress (F6).
- Blind `3x+1` deterministic verification oracle, 5-axis prior-art collision avoidance with 4 non-colliding pivots, Bayesian Noisy-OR + Dinic Min-Cut choke-point remediation, OWASP OAM JSON export, RFC 6962 Merkle v2 + Ed25519 `verify_strict` evidence sealing, OASIS SARIF 2.1.0, and offline `bounty-report-studio` CVD handoff halting unconditionally at `FindingStatus::PendingHumanReview`.
- Brokerless SQLite WAL persistence, Jump Consistent Hash fleet sharding with 15-table signed ACI CRDT sync, progressive `75%`/`85%`/`92%` cgroup v2/v1 memory watchdog, 11 optional public sibling security suite adapters, Dual CLI TUI + embedded loopback Web Console, stdio MCP `2025-11-25` server, `2 GB`/`4 GB`/`8 GB` Docker Compose + `systemd` profiles, and 360° visual architecture & brand suite.
