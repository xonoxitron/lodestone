# ADR-0002: Flat Star 9-Crate Workspace DAG (`lodestone-core` Hub, Zero Peer Cycles)

- **Status:** Accepted
- **Date:** 2026-12-30
- **Scope:** `Cargo.toml`, `crates/*`

## Context

Monolithic security scanners frequently intertwine network I/O, scope checking, persistence, heuristics, and UI rendering into tightly coupled packages. That coupling makes formal security auditing difficult, slows incremental compilation, and creates risk of accidental privilege creep (e.g., an AI module directly invoking network or disclosure APIs).

## Decision

Organize LODESTONE into a **flat star dependency DAG** across 9 crates:

- **Center (`lodestone-core`):** Shared DTOs, fail-closed `FeedHttpClient`/`ScopedHttpClient`, FIDES/CaMeL `ifc`, `SecretRedactor`, `HypothesisLedger`, `OracleProofReceipt`, RFC 8785 JCS, RFC 6962 Merkle v2, OWASP OAM enums, and Jump Consistent Hashing (`ShardConfig`). Zero dependencies on any other workspace crate.
- **7 Independent Domain Crates:** `lodestone-scope`, `lodestone-valuation`, `lodestone-ai`, `lodestone-store`, `lodestone-runner`, `lodestone-evidence`, and `lodestone-bridges`. Each depends **strictly on `lodestone-core`** and ZERO peer domain crates.
- **Sole Integration Binary (`lodestone-app`):** Wires the 7 domain crates into the CLI (`17` subcommands), daemon, cgroup watchdog, loopback Axum + SSE dashboard, stdio MCP `2025-11-25` server, zero-network `demo`, and `bench`.

## Consequences

- **Positive:**
  - Structural isolation guarantees that `lodestone-valuation` and `lodestone-ai` cannot invoke subprocesses or write to SQLite directly; `lodestone-evidence` cannot perform unpinned raw HTTP calls outside `ScopedHttpClient`.
  - Independent parallel compilation, parallel unit/property testing, and crisp TCB boundary auditing per crate.
- **Trade-offs:** Cross-crate DTOs (e.g., `CalibrationMetrics`, `ChainFinding`, `OamEntityKind`, `SyncDeltaBundle`) live in `lodestone-core`, requiring discipline to keep `lodestone-core` minimal and domain-agnostic.
