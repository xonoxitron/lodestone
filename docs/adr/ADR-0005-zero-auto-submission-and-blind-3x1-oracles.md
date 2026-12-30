# ADR-0005: Zero Automated Submission & Proof-Sealed Blind `3x+1` Verification Oracles

- **Status:** Accepted
- **Date:** 2026-12-30
- **Scope:** `crates/lodestone-core/src/hypothesis.rs`, `crates/lodestone-evidence`, `crates/lodestone-app`

## Context

Autonomous bug bounty tools that push unverified or AI-drafted reports directly to HackerOne, Bugcrowd, Intigriti, or YesWeHack have created widespread triage fatigue ("AI slop"), program bans, accidental credential disclosure, and legal/reputational harm.

## Decision

1. **Architectural Impossibility of Auto-Submission (`ZERO_AUTO_SUBMISSION_ENFORCED = true`):**
   - Zero bug bounty platform submission HTTP endpoints, submission SDKs, or write-scoped submission credentials exist anywhere in the 9-crate workspace.
   - `FindingStatus` intentionally contains no `AutoSubmitted` variant; `CvdHandoffPipeline` executes offline `bounty-report-studio` with `env_clear()` (`import-sarif -> redact -> lint --strict -> manifest -> manifest --verify -> render --strict-redact`) and halts unconditionally at `FindingStatus::PendingHumanReview`.
2. **Proof-Sealed `OracleProofReceipt` (`lodestone-core::hypothesis` + `lodestone-evidence::oracle`):**
   - No scanner or AI model can promote a hypothesis to `Corroborated` without a verified `OracleProofReceipt` (`#[serde(try_from = "RawOracleProofReceipt")]` + `verify_invariants()`) proving `positive_passes >= 2`, strict majority `2 * positive_passes > total_positive_attempts` (`3..=10`), `negative_control_rejected == true`, `scope_allowed == true`, exact deterministic `receipt_id`, and `SecretRedactor` recipe scrubbing—executed strictly through `ScopedHttpClient` with unauthorized `Host`-header override rejection.
3. **Verdict-Stripped `BlindCritic` & Cryptographic Evidence Sealing:**
   - `BlindCritic` inspects only declassified diffs and CWE rubrics without seeing the investigator's verdict; disagreement marks the finding `DisputedNeedsHumanReview`.
   - Every evidence bundle (`lodestone.evidence-bundle/v1`) is RFC 8785 JCS canonicalized, sealed with dual RFC 6962 Merkle v2 roots (BLAKE3 + SHA-256) and Ed25519 `verify_strict`, and independently verifiable offline via `lodestone verify-evidence`.

## Consequences

- **Positive:** Eliminates AI-slop report submissions, guarantees deterministic reproducibility before a human ever reads a finding, and provides tamper-evident cryptographic provenance for coordinated vulnerability disclosure.
- **Trade-offs:** Requires a human researcher to review and manually submit every `PendingHumanReview` package—by explicit ethical and operational design.
