# syntax=docker/dockerfile:1.7
# Multi-stage hardened pure-Rust release build for LODESTONE
# Non-root `lodestone` user · PID-1 safe `tini` entrypoint · Minimal Debian-slim + ca-certificates

FROM rust:1.96-slim-bookworm AS builder

WORKDIR /src

# Copy workspace manifests first for deterministic dependency layer caching
COPY Cargo.toml Cargo.lock rustfmt.toml ./
COPY crates/lodestone-core/Cargo.toml crates/lodestone-core/Cargo.toml
COPY crates/lodestone-scope/Cargo.toml crates/lodestone-scope/Cargo.toml
COPY crates/lodestone-valuation/Cargo.toml crates/lodestone-valuation/Cargo.toml
COPY crates/lodestone-ai/Cargo.toml crates/lodestone-ai/Cargo.toml
COPY crates/lodestone-store/Cargo.toml crates/lodestone-store/Cargo.toml
COPY crates/lodestone-runner/Cargo.toml crates/lodestone-runner/Cargo.toml
COPY crates/lodestone-evidence/Cargo.toml crates/lodestone-evidence/Cargo.toml
COPY crates/lodestone-bridges/Cargo.toml crates/lodestone-bridges/Cargo.toml
COPY crates/lodestone-app/Cargo.toml crates/lodestone-app/Cargo.toml

# Copy workspace sources and build stripped LTO release binary
COPY crates ./crates

RUN cargo build --release --locked -p lodestone-app --bin lodestone

# Minimal hardened Debian-slim runtime stage (ca-certificates + tini, non-root `lodestone` user)
FROM debian:bookworm-slim AS runtime

LABEL org.opencontainers.image.title="LODESTONE" \
      org.opencontainers.image.version="0.1.0" \
      org.opencontainers.image.description="Autonomous Pure-Safe-Rust Attack-Surface Monitoring, Quantitative Prioritization, LeJEPA/MPC & Verified CVD Workbench" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.source="https://github.com/xonoxitron/lodestone"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates tini \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 --system lodestone \
    && useradd --uid 10001 --gid lodestone --system \
       --home-dir /var/lib/lodestone --create-home \
       --shell /usr/sbin/nologin lodestone \
    && mkdir -p /etc/lodestone /var/lib/lodestone/data /var/lib/lodestone/lodestone-data /var/lib/lodestone/out \
    && chown -R lodestone:lodestone /var/lib/lodestone \
    && chmod 0750 /var/lib/lodestone /var/lib/lodestone/data /var/lib/lodestone/lodestone-data /var/lib/lodestone/out

COPY --from=builder /src/target/release/lodestone /usr/local/bin/lodestone
COPY --chown=root:lodestone deploy/pod-2gb.toml /etc/lodestone/pod-2gb.toml
COPY --chown=root:lodestone deploy/pod-4gb.toml /etc/lodestone/pod-4gb.toml
COPY --chown=root:lodestone deploy/pod-8gb.toml /etc/lodestone/pod-8gb.toml

RUN chmod 0755 /usr/local/bin/lodestone \
    && chmod 0640 /etc/lodestone/pod-2gb.toml /etc/lodestone/pod-4gb.toml /etc/lodestone/pod-8gb.toml

# Local dashboard binds strictly to loopback (127.0.0.1:8420); never exposed externally by default.
EXPOSE 8420

ENV RUST_LOG=info,lodestone=info \
    HOME=/var/lib/lodestone \
    LODESTONE_DATA_DIR=/var/lib/lodestone/data

USER lodestone:lodestone
WORKDIR /var/lib/lodestone

STOPSIGNAL SIGINT
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/lodestone"]
CMD ["--help"]
