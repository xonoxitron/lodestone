# ADR-0003: Brokerless SQLite WAL Single-Writer Actor & Signed Merkle/Ed25519 CRDT Fleet Sync

- **Status:** Accepted
- **Date:** 2026-12-30
- **Scope:** `crates/lodestone-store`, `crates/lodestone-core/src/shard.rs`, `crates/lodestone-evidence/src/merkle.rs`

## Context

Conventional attack-surface management platforms require PostgreSQL, Redis, and Celery/Kafka brokers. Running those daemons alone consumes `1.5–4 GB` of idle RAM, causing immediate OOMKills on rented `2 GB` Linux pods and adding operational overhead (TLS certificates, queue backlogs, split-brain cluster state).

## Decision

1. **Single-Pod Durability (`LodestoneStore`):** Embed SQLite WAL (`rusqlite/bundled`) behind a dedicated OS-thread single-writer actor owning the sole `SQLITE_OPEN_READ_WRITE` connection (`PRAGMA synchronous = NORMAL; busy_timeout = 15000; wal_autocheckpoint = 4096`), paired with a profile-sized `spawn_blocking` read-only pool (`PRAGMA query_only = ON`) and `62/62` `EXPLAIN QUERY PLAN`-verified Schema v5 + FTS5 covering indexes across `26` tables.
2. **Memory-Bounded WAL Discipline:** Separate immediate `BEGIN IMMEDIATE` lease/scope-swap RPCs from semaphore-bounded batched telemetry writes (`OwnedSemaphorePermit`), run periodic `PASSIVE` checkpoints, and force `TRUNCATE` checkpoints whenever WAL exceeds `32 MiB` or the cgroup watchdog reaches `>= 85%` RAM.
3. **Brokerless Horizontal Fleet Scaling:** Partition work deterministically across $N$ pods using Lamping & Veach Jump Consistent Hashing (`arXiv:1406.2294`) over `(program_id, canonical_asset)` (`ShardConfig`), and exchange state asynchronously via signed `lodestone.sync-delta/v1` snapshots covering `15` logical tables (atomic `BEGIN DEFERRED` MVCC export, gzipped RFC 8785 JCS JSONL, RFC 6962 Merkle v2 BLAKE3+SHA-256 roots, Ed25519 `verify_strict` over `SYNC_DELTA_SIG_DOMAIN`, and atomic ACI CRDT merge on import).

## Consequences

- **Positive:** Runs comfortably inside `2 GB` pods (`< 32 MiB` SQLite footprint), requires zero external infrastructure or open database ports, and converges deterministically across multi-pod fleets over simple object storage / SCP / rsync.
- **Trade-offs:** Inter-shard synchronization is eventually consistent (bounded by operator sync cadence) rather than strongly consistent sub-second replication—an ideal trade-off for continuous attack-surface monitoring.
