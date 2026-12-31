# Small-Pod Operations & Brokerless Fleet Scaling (`2 GB` / `4 GB` / `8 GB`)

**LODESTONE** is engineered from the ground up to run 24/7 inside inexpensive rented Linux pods (`2 GB`, `4 GB`, or `8 GB` RAM) with zero Redis, zero PostgreSQL, zero Kafka, and zero OOMKills.

> **Visual Reference:** See runtime and persistence topologies in [`docs/VISUAL_ARCHITECTURE.md`](VISUAL_ARCHITECTURE.md) — [Diagram 12 (SQLite WAL v5 Schema and 15-Table ACI CRDT Entities)](VISUAL_ARCHITECTURE.md#12-sqlite-wal-v5-schema-and-15-table-aci-crdt-sync-entities), [Diagram 16 (End-to-End Autonomous Cycle Heartbeat)](VISUAL_ARCHITECTURE.md#16-end-to-end-autonomous-cycle-heartbeat), and [Diagram 17 (Small-Pod 2-4-8 GB and Multi-Pod ACI CRDT Fleet Topology)](VISUAL_ARCHITECTURE.md#17-small-pod-2-4-8-gb-and-multi-pod-aci-crdt-fleet-topology).

---

## 1. Hardware Pod Profiles (`PodProfile::budget()`)

Pre-validated profiles live under [`deploy/`](../deploy/). Override at runtime with `--profile <2gb|4gb|8gb>` or `LODESTONE_PROFILE`.

| Parameter | `Small2Gb` ([`pod-2gb.toml`](../deploy/pod-2gb.toml)) | `Standard4Gb` ([`pod-4gb.toml`](../deploy/pod-4gb.toml)) *(Recommended)* | `Performance8Gb` ([`pod-8gb.toml`](../deploy/pod-8gb.toml)) |
| :--- | :---: | :---: | :---: |
| RAM Ceiling (`ram_limit_mib`) | `2048 MiB` | `4096 MiB` | `8192 MiB` |
| Tokio Worker Threads | `2` | `2` | `4` |
| Max Concurrent External Procs | `1` | `2` | `3` |
| Serialize Heavy Stages (`katana`/`nuclei`) | `true` | `true` | `false` |
| Child Go `GOMEMLIMIT` / `GOGC` | `700 MiB` / `50` | `1100 MiB` / `60` | `1800 MiB` / `75` |
| Global Pod Max RPS | `10.0` | `25.0` | `50.0` |
| Per-Window AI Compute Budget | `20.0` | `100.0` | `300.0` |
| SQLite `cache_size` / `mmap_size` / Readers | `-4000 KiB` / `0` / `2` | `-8000 KiB` / `16 MiB` / `2` | `-8000 KiB` / `16 MiB` / `4` |
| Max Tracked Assets / Program | `5,000` | `20,000` | `50,000` |
| Max Nuclei Templates / Micro-Bundle | `150` | `400` | `1,000` |
| Max Chaos Compressed `.zip` Cap | `25 MiB` | `50 MiB` | `50 MiB` |
| Recommended AI Tiers | Tier 0 + Tier 1 CPU-only | Tier 0 + 1 (+ optional Tier 1.5/2) | Tier 0 + 1 + local Tier 1.5/2/3 SLMs |

### 2 GB Pod Memory Budget Ledger

| Component | Budgeted Ceiling | Measured Release Footprint |
| :--- | :---: | :---: |
| LODESTONE Tier 0 + Tier 1 + 6 SOTA Frontiers (`LeJEPA` + `MPC` + `Bandit` + `Whittle` + `CRC`) | `<= 50 MiB` | **`10.06 MiB` host steady RSS** (`4.71 MiB` `doctor` / `7.71 MiB` `daemon` / `9.47 MiB` `ui+tui` / `11.42 MiB` `bench` / `12.74 MiB` full `demo` kernel `memory.peak` in hardened `124.97 MiB` `2 GB` Docker container) |
| SQLite WAL Writer + 2 Read-Only Connections (`cache_size=-4000`, `mmap=0`, `wal_autocheckpoint=4096`) | `<= 32 MiB` | `16.09 MiB` under 4-writer storm (`55.2x` smaller than `887.50 MiB`) · `62/62` EQP clean |
| Active Child Subprocess (`GOMEMLIMIT=700MiB`, `GOGC=50`, `1 MiB` line cap) | `<= 768 MiB` | Hard-capped by Go soft GC + watchdog |
| In-Memory Chaos Streaming Buffer (`max_chaos_zip_bytes = 25 MiB`) | `<= 96 MiB` | Zero `.zip` disk retention |
| Linux Page Cache + Safety Headroom (`75%`/`85%`/`92%` watchdog tiers) | `~1,100 MiB` | Preempts lowest-EV child before kernel OOM |

---

## 2. Progressive Cgroup v2 / v1 Memory Watchdog (`crates/lodestone-app/src/watchdog.rs`)

Polls container/host memory pressure every `watchdog_poll_ms` (`1000 ms` default) via cgroup v2 (`/sys/fs/cgroup/memory.current` + `memory.max`), falling back cleanly to cgroup v1 and `/proc/meminfo`:

| Pressure Level | Threshold | Automated Protective Action |
| :--- | :---: | :--- |
| **Normal** | `< 75%` | Full Knapsack scheduling across all slices |
| **Elevated** | `>= 75%` | Throttles new external child launches; favors passive & Tier-0/1 CPU work |
| **High** | `>= 85%` | Pauses new child spawns + invokes `store.force_wal_truncate()` to reclaim SQLite WAL pages immediately |
| **Critical** | `>= 92%` | Actively preempts the lowest-EV running child subprocess (`SIGTERM -> 5s grace -> SIGKILL`) and re-queues its `work_unit` from checkpoint |

---

## 3. Brokerless SQLite WAL Architecture & Schema v5 (`crates/lodestone-store`)

LODESTONE uses a **dedicated OS-thread single-writer WAL actor** paired with a profile-sized `spawn_blocking` read-only pool (`PRAGMA query_only = ON`) across **`26` tables** (`24` canonical core tables + `lodestone_search_fts_map` + FTS5 BM25 virtual index `lodestone_search_fts`, `CURRENT_SCHEMA_VERSION = 5`):

- **Zero `SQLITE_BUSY` Contention:** Sole `SQLITE_OPEN_READ_WRITE` connection sets `PRAGMA synchronous = NORMAL; busy_timeout = 15000; wal_autocheckpoint = 4096`, separating immediate `BEGIN IMMEDIATE` lease/swap RPCs from semaphore-bounded (`OwnedSemaphorePermit`) batched telemetry writes.
- **Deterministic WAL Truncation:** `wal_autocheckpoint = 4096` caps WAL growth automatically (`16.09 MiB` under a 4-writer 19.7k-txn storm), complemented by periodic `PASSIVE` checkpoints during idle ticks and explicit `TRUNCATE` checkpoints whenever WAL size exceeds `32 MiB` or watchdog pressure hits `>= 85%`.
- **`EXPLAIN QUERY PLAN`-Verified Schema v5 Indexes & FTS5 Search:** Migrations install `62/62` `EXPLAIN QUERY PLAN`-clean covering indexes (`0 SCAN`, `0 TEMP B-TREE`) across hot lease (`idx_work_units_ready_v2`, `idx_work_units_resume`, `idx_work_units_program_status_prio`), findings (`idx_findings_program_status_seen`), deltas (`idx_delta_events_program_kind_time`), hypotheses (`idx_hypotheses_program_state_odds`), calibration (`idx_calibration_telemetry_task_v2`), and all 15 CRDT queries, plus full-text BM25 search via `lodestone_search_fts` (`lodestone search` / MCP `state_search`).
- **Resumable Work-Unit Lease Engine:** Leased jobs use fenced `(worker_id, attempt_count)` transitions, refund `attempt_count` on watchdog preemption (`preempt_work_unit`), retry transient failures up to `max_attempts = 3`, and transition revoked or permanently failed work into immutable terminal states (`CancelledScopeRevoked`, `FailedPermanent`, `Completed`).
- **Live Per-Bounty Steering & Auth-Lane Conservation:** Per-program steering overrides and strictly non-secret `SessionSlotMetadata` persist atomically in `0o600` `<data_dir>/steering-state.json` (zero session tokens on disk), while `BatchLanePartitioner` strictly honors `PodProfile::budget().max_external_procs` and `ShardConfig::owns_asset` so workers never starve or waste pod RPS on uncredentialed login walls.

---

## 4. Brokerless Multi-Pod Fleet Sharding and Signed CRDT Sync

Scale horizontally across $N$ independent small pods without deploying Redis, Kafka, or shared Postgres:

```mermaid
flowchart LR
    subgraph SHARD["Jump Consistent Hash (arXiv:1406.2294)"]
        JCH["shard = jump_consistent_hash(\n  BLAKE3(program_id || 0x00 || asset), N\n)"]
    end

    subgraph P0["Pod 0 (--shard-index 0 --shard-total 2)"]
        DB0["SQLite WAL v5\n26 Tables (incl. FTS5)"]
        EXP0["sync export --since C0\n15-Table Atomic MVCC Snapshot\nRFC 8785 JCS + Gzip"]
        SIG0["RFC 6962 Merkle v2\n(BLAKE3 + SHA-256)\n+ Ed25519 Signature"]
    end

    subgraph P1["Pod 1 (--shard-index 1 --shard-total 2)"]
        VER1["sync import --pubkey HEX\nverify_strict + Merkle v2\n(<= 64 MiB uncompressed cap)"]
        CRDT1["Atomic BEGIN IMMEDIATE\nACI CRDT Merge\n(LWW + Union + Additive Bandit)"]
        DB1["SQLite WAL v5\n26 Tables (incl. FTS5)"]
    end

    JCH --> P0
    JCH --> P1
    DB0 --> EXP0 --> SIG0
    SIG0 -- "rsync / SCP / S3\nlodestone.sync-delta/v1" --> VER1 --> CRDT1 --> DB1
```

### 15 CRDT-Synced Tables

`programs`, `assets`, `asset_snapshots`, `artifact_snapshots`, `stage_watermarks`, `graph_nodes`, `graph_edges`, `findings`, `hypotheses`, `hypothesis_edges`, `chaos_program_state`, `stack_cwe_priors`, `latent_prototypes`, `bandit_shard_stats`, `jepa_checkpoints`.

- **Exact Wire Security:** Both `lodestone-store::sync` and `lodestone-evidence::merkle` share the identical domain separation prefix `SYNC_DELTA_SIG_DOMAIN` (`b"lodestone.sync-delta.sig/v1\0"`), binding `compressed_payload_blake3`, Merkle v2 roots, shard bounds, and cursor range under non-malleable `ed25519_dalek::VerifyingKey::verify_strict`.
- **Commutative, Associative, Idempotent (ACI) Merge:** Replaying bundles in any order (`A<-B` or `B<-A`) or repeatedly converges to byte-identical state across all shards (`MIN(node_id)`/`MIN(asset_id)` convergence, monotone status/union joins, and additive `BanditCrdtState` sufficient statistics).

```bash
# Pod 0: export signed CRDT delta bundle since cursor 0
lodestone --config deploy/pod-4gb.toml --shard-index 0 --shard-total 2 \
  sync export --since 0 --out ./shard0.delta.json

# Pod 1: verify signature + Merkle v2 roots and atomically merge
lodestone --config deploy/pod-4gb.toml --shard-index 1 --shard-total 2 \
  sync import ./shard0.delta.json --pubkey <SHARD0_64HEX_ED25519_PUBKEY>

# Inspect shard identity and peer cursors
lodestone --config deploy/pod-4gb.toml sync status --json
```

---

## 5. Docker Compose & Hardened `systemd` Deployment

### Hardened Multi-Stage Container ([`Dockerfile`](../Dockerfile))

- Builder: `rust:1.96-slim-bookworm`; Runtime: `debian:bookworm-slim` with `tini` PID-1, `ca-certificates`, and non-root user `lodestone` (`UID 10001`).
- Compose manifests ([`docker-compose.2gb.yml`](../deploy/docker-compose.2gb.yml), [`docker-compose.4gb.yml`](../deploy/docker-compose.4gb.yml), [`docker-compose.8gb.yml`](../deploy/docker-compose.8gb.yml)) enforce `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges: true`, and intentionally omit `ports:` because `lodestone ui` fail-closed binds strictly to container loopback (`127.0.0.1:8420`); access the UI via host `lodestone ui` against the shared volume or an SSH/exec loopback tunnel.

```bash
# Build image and run 2 GB cgroup-capped smoke test (doctor + demo)
make docker-smoke-2gb

# Deploy 4 GB production pod
docker compose -f deploy/docker-compose.4gb.yml up -d
```

### Hardened `systemd` Service ([`deploy/lodestone.service`](../deploy/lodestone.service))

Provides cgroup v2 `MemoryHigh`, `MemoryMax`, `CPUQuota`, `ProtectSystem=strict`, `PrivateTmp=yes`, `NoNewPrivileges=yes`, and clean `SIGINT` shutdown draining the SQLite WAL writer actor:

```bash
sudo useradd --system --home-dir /var/lib/lodestone --shell /usr/sbin/nologin lodestone || true
sudo install -m 0755 target/release/lodestone /usr/local/bin/lodestone
sudo install -D -m 0644 deploy/pod-4gb.toml /etc/lodestone/pod-4gb.toml
sudo install -m 0644 deploy/lodestone.service /etc/systemd/system/lodestone.service
sudo systemctl daemon-reload && sudo systemctl enable --now lodestone
```
