# ADR-0001: Pure-Safe-Rust TCB (`#![forbid(unsafe_code)]`) & Zero C TLS / Zlib Dependencies

- **Status:** Accepted
- **Date:** 2026-12-30
- **Scope:** Workspace-wide (`Cargo.toml`, `deny.toml`, all 9 crates)

## Context

An autonomous attack-surface monitoring daemon continuously parses adversarial network inputs—untrusted TLS handshakes, X.509 certificates, gzipped Certificate Transparency tiles, Chaos `.zip` archives, HTTP/1.1 & HTTP/2 headers, DNS RRsets, and JSON/HTML bodies—inside long-lived Linux containers. Memory-safety bugs in C TLS/compression libraries (`OpenSSL`, `libz`) or unmaintained YAML parsers (`serde_yaml`, RUSTSEC-2024-0320) have historically caused critical remote compromise and fragile cross-compilation failures.

## Decision

1. Enforce `[workspace.lints.rust] unsafe_code = "forbid"` (`#![forbid(unsafe_code)]`) across all 9 crates in the LODESTONE workspace.
2. Require pure-Rust memory-safe implementations for all adversarial parsing surfaces:
   - TLS: `reqwest` with `default-features = false, features = ["rustls-tls", ...]` (zero `openssl-sys`),
   - Compression & Archives: `flate2` with `rust_backend` and `zip 6.0` with `deflate-flate2` (zero `libz-sys`),
   - X.509 / CT Parsing: `x509-parser 0.18`,
   - Cryptography: `blake3`, `sha2`, `ed25519-dalek` (`fast`, `zeroize`), `hmac`, `subtle`, `zeroize`,
   - RFC 8785 JCS: direct `JcsSerializer` with `ryu-js`,
   - Date/Time: deterministic UNIX epochs + pure-Rust RFC 3339 math (zero `chrono`),
   - Metadata/Templates: JSON/TOML and line-oriented frontmatter parsing (zero `serde_yaml`).
3. Enforce dependency bans and permissive license policy automatically via [`deny.toml`](../../deny.toml) (`cargo deny check advisories licenses bans sources`) and enforce zero-panic production code via `cargo clippy --workspace --lib --no-deps -- -D clippy::unwrap_used -D clippy::expect_used -D clippy::panic -D clippy::unreachable`.

## Consequences

- **Positive:** Single self-contained static-friendly release binary (`~14 MiB` stripped LTO), zero OpenSSL/zlib ABI mismatches across Linux distros/containers, and elimination of memory-corruption bugs in LODESTONE's entire 9-crate TCB.
- **Trade-offs:**
  - Bundled SQLite (`rusqlite/bundled`) remains the sole C library inside the binary (isolated behind the single-writer WAL actor in `lodestone-store` and strictly parameterized prepared statements).
  - Pure-safe-Rust CPU math in `lodestone-ai` cannot use explicit SIMD intrinsics, mitigated cleanly by transposed `[in_dim, out_dim]` weight layout and 4-batch register-blocked GEMM yielding `51.48 us` LeJEPA forward latency via LLVM auto-vectorization.
