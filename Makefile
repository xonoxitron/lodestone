.PHONY: help build release test lint doc fmt fmt-fix audit doctor demo bench-rss docker-build docker-smoke-2gb clean

CARGO ?= cargo
IMAGE ?= lodestone:local
DOCKER_BUILD_FLAGS ?=
BIN_RELEASE := ./target/release/lodestone

help: ## Show available LODESTONE targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[38;5;43m%-18s\033[0m %s\n", $$1, $$2}'

build: ## Build debug workspace and lodestone CLI binary
	$(CARGO) build --workspace

release: ## Build stripped LTO release lodestone binary
	$(CARGO) build --release --locked -p lodestone-app --bin lodestone

test: ## Run full workspace unit, property, and integration test suite
	$(CARGO) test --workspace --all-targets

lint: ## Run strict Clippy lints (-D warnings) across all targets
	$(CARGO) clippy --workspace --all-targets -- -D warnings

doc: ## Build workspace rustdoc with warnings denied
	RUSTDOCFLAGS="-D warnings" $(CARGO) doc --workspace --no-deps

fmt: ## Check Rust formatting across workspace without modifying files
	$(CARGO) fmt --all -- --check

fmt-fix: ## Format all Rust source files across workspace
	$(CARGO) fmt --all

audit: ## Run cargo-deny policy check (advisories, licenses, bans, sources)
	$(CARGO) deny check advisories licenses bans sources

doctor: release ## Run live environment, passive-binary, and 11-sibling ecosystem diagnostics
	$(BIN_RELEASE) doctor --json

demo: release ## Run zero-network end-to-end LODESTONE showcase
	$(BIN_RELEASE) demo

bench-rss: release ## Measure Tier-0+1 RSS (<= 50 MiB), 10k-job knapsack, and LeJEPA forward/batch latencies
	$(BIN_RELEASE) bench --json

docker-build: ## Build hardened multi-stage Debian-slim LODESTONE container image
	DOCKER_BUILDKIT=1 docker build $(DOCKER_BUILD_FLAGS) -t $(IMAGE) .

docker-smoke-2gb: docker-build ## Run 2 GB cgroup-capped container smoke test (doctor + demo)
	docker run --rm --memory=2g --memory-swap=2g --cpus=2 --read-only \
		--cap-drop=ALL --security-opt=no-new-privileges:true \
		--tmpfs /tmp:size=64m,noexec,nosuid,nodev \
		--tmpfs /var/lib/lodestone:size=128m,uid=10001,gid=10001 \
		$(IMAGE) --config /etc/lodestone/pod-2gb.toml doctor --json
	docker run --rm --memory=2g --memory-swap=2g --cpus=2 --read-only \
		--cap-drop=ALL --security-opt=no-new-privileges:true \
		--tmpfs /tmp:size=64m,noexec,nosuid,nodev \
		--tmpfs /var/lib/lodestone:size=128m,uid=10001,gid=10001 \
		$(IMAGE) demo

clean: ## Remove Rust build artifacts
	$(CARGO) clean
