//! RFC 8785 JCS + BLAKE3 structural and policy diff engine for continuous scope governance.

use std::collections::{BTreeMap, HashSet};

use lodestone_core::{
    blake3_hex, to_jcs_bytes, AutomationPolicy, DeltaEvent, DeltaEventKind, PayoutTable,
    ProgramPolicy, ProgramRecord, ScopeRule,
};

use crate::error::ScopeGovError;

/// Computes the deterministic BLAKE3 digest of a program's canonical sorted scope rules
/// serialized via RFC 8785 JCS.
///
/// # Errors
/// Returns [`ScopeGovError::Core`] if JCS serialization fails.
pub fn compute_scope_blake3(
    includes: &[ScopeRule],
    excludes: &[ScopeRule],
) -> Result<String, ScopeGovError> {
    let mut all: Vec<ScopeRule> = Vec::with_capacity(includes.len() + excludes.len());
    all.extend(includes.iter().cloned());
    all.extend(excludes.iter().cloned());
    all.sort();
    all.dedup();
    let jcs = to_jcs_bytes(&all)?;
    Ok(blake3_hex(&jcs))
}

/// Computes the deterministic BLAKE3 digest of a program's normalized [`ProgramPolicy`]
/// serialized via RFC 8785 JCS.
///
/// # Errors
/// Returns [`ScopeGovError::Core`] if JCS serialization fails (e.g. non-finite `max_rps`).
pub fn compute_policy_blake3(policy: &ProgramPolicy) -> Result<String, ScopeGovError> {
    let mut norm = policy.clone();
    norm.prohibited_classes.sort();
    norm.prohibited_classes.dedup();
    let jcs = to_jcs_bytes(&norm)?;
    Ok(blake3_hex(&jcs))
}

/// Deterministically sorts & deduplicates `includes` and `excludes` on `program` and
/// computes its `scope_blake3` and `policy_blake3` digests in place.
///
/// # Errors
/// Returns [`ScopeGovError::Core`] if JCS serialization fails.
pub fn finalize_program_record(program: &mut ProgramRecord) -> Result<(), ScopeGovError> {
    program.includes.sort();
    program.includes.dedup_by(|a, b| a.rule_id == b.rule_id);
    program.excludes.sort();
    program.excludes.dedup_by(|a, b| a.rule_id == b.rule_id);
    program.policy.prohibited_classes.sort();
    program.policy.prohibited_classes.dedup();
    program.scope_blake3 = compute_scope_blake3(&program.includes, &program.excludes)?;
    program.policy_blake3 = compute_policy_blake3(&program.policy)?;
    Ok(())
}

/// Computes an idempotent deterministic [`DeltaEvent::event_id`].
#[must_use]
pub fn deterministic_event_id(
    program_id: &str,
    kind: DeltaEventKind,
    canonical_key: &str,
    snapshot_hash: &str,
) -> String {
    let kind_str = serde_json::to_string(&kind).unwrap_or_else(|_| "unknown".into());
    let payload = format!("{program_id}|{kind_str}|{canonical_key}|{snapshot_hash}");
    blake3_hex(payload.as_bytes())
}

fn max_payout_usd(table: &PayoutTable) -> u32 {
    [table.low, table.medium, table.high, table.critical]
        .into_iter()
        .flatten()
        .map(|(lo, hi)| lo.max(hi))
        .max()
        .unwrap_or(0)
}

/// Performs deterministic structural & policy diffing between `previous` and `current`
/// [`ProgramRecord`] snapshots, emitting idempotent [`DeltaEvent`]s:
/// - [`DeltaEventKind::ProgramLaunched`]
/// - [`DeltaEventKind::ScopeAssetAdded`] (including `eligible_for_submission: false -> true`)
/// - [`DeltaEventKind::ScopeAssetRemoved`] (flagged with `revoke_active_jobs = true`, including
///   `eligible_for_submission: true -> false` revocations)
/// - [`DeltaEventKind::ExclusionAdded`] (flagged with `revoke_active_jobs = true`)
/// - [`DeltaEventKind::BountyUpgraded`]
/// - [`DeltaEventKind::PolicyChanged`] (flagged with `revoke_active_jobs = true` on active downgrade)
#[must_use]
pub fn diff_program_records(
    previous: Option<&ProgramRecord>,
    current: &ProgramRecord,
    now_unix: i64,
) -> Vec<DeltaEvent> {
    let mut events = Vec::new();
    let snap_hash = format!("{}:{}", current.scope_blake3, current.policy_blake3);

    let Some(prev) = previous else {
        events.push(DeltaEvent {
            event_id: deterministic_event_id(
                &current.program_id,
                DeltaEventKind::ProgramLaunched,
                &current.program_id,
                &snap_hash,
            ),
            program_id: current.program_id.clone(),
            kind: DeltaEventKind::ProgramLaunched,
            canonical_key: current.program_id.clone(),
            detail_json: serde_json::json!({
                "platform": current.platform.slug(),
                "offers_bounty": current.offers_bounty,
                "include_count": current.includes.len(),
                "exclude_count": current.excludes.len(),
            })
            .to_string(),
            detected_at_unix: now_unix,
        });

        for rule in &current.includes {
            if rule.eligible_for_submission {
                events.push(DeltaEvent {
                    event_id: deterministic_event_id(
                        &current.program_id,
                        DeltaEventKind::ScopeAssetAdded,
                        &rule.canonical,
                        &snap_hash,
                    ),
                    program_id: current.program_id.clone(),
                    kind: DeltaEventKind::ScopeAssetAdded,
                    canonical_key: rule.canonical.clone(),
                    detail_json: serde_json::json!({
                        "rule_id": rule.rule_id,
                        "eligible_for_bounty": rule.eligible_for_bounty,
                    })
                    .to_string(),
                    detected_at_unix: now_unix,
                });
            }
        }
        for rule in &current.excludes {
            events.push(DeltaEvent {
                event_id: deterministic_event_id(
                    &current.program_id,
                    DeltaEventKind::ExclusionAdded,
                    &rule.canonical,
                    &snap_hash,
                ),
                program_id: current.program_id.clone(),
                kind: DeltaEventKind::ExclusionAdded,
                canonical_key: rule.canonical.clone(),
                detail_json: serde_json::json!({
                    "rule_id": rule.rule_id,
                    "revoke_active_jobs": true,
                })
                .to_string(),
                detected_at_unix: now_unix,
            });
        }
        return events;
    };

    // Fast path: identical cryptographic digests & bounty/active flags => zero diff.
    if prev.scope_blake3 == current.scope_blake3
        && prev.policy_blake3 == current.policy_blake3
        && prev.offers_bounty == current.offers_bounty
        && prev.payout_table == current.payout_table
        && prev.active == current.active
    {
        return events;
    }

    // 1. Structural include diff (including `eligible_for_submission` flips!).
    let prev_inc: BTreeMap<&str, &ScopeRule> = prev
        .includes
        .iter()
        .map(|r| (r.rule_id.as_str(), r))
        .collect();
    let cur_inc: BTreeMap<&str, &ScopeRule> = current
        .includes
        .iter()
        .map(|r| (r.rule_id.as_str(), r))
        .collect();

    for (rule_id, rule) in &cur_inc {
        let prev_eligible = prev_inc
            .get(rule_id)
            .is_some_and(|pr| pr.eligible_for_submission);
        if !prev_eligible && rule.eligible_for_submission {
            events.push(DeltaEvent {
                event_id: deterministic_event_id(
                    &current.program_id,
                    DeltaEventKind::ScopeAssetAdded,
                    &rule.canonical,
                    &snap_hash,
                ),
                program_id: current.program_id.clone(),
                kind: DeltaEventKind::ScopeAssetAdded,
                canonical_key: rule.canonical.clone(),
                detail_json: serde_json::json!({
                    "rule_id": rule.rule_id,
                    "eligible_for_bounty": rule.eligible_for_bounty,
                })
                .to_string(),
                detected_at_unix: now_unix,
            });
        }
    }

    for (rule_id, prev_rule) in &prev_inc {
        match cur_inc.get(rule_id) {
            None => {
                events.push(DeltaEvent {
                    event_id: deterministic_event_id(
                        &current.program_id,
                        DeltaEventKind::ScopeAssetRemoved,
                        &prev_rule.canonical,
                        &snap_hash,
                    ),
                    program_id: current.program_id.clone(),
                    kind: DeltaEventKind::ScopeAssetRemoved,
                    canonical_key: prev_rule.canonical.clone(),
                    detail_json: serde_json::json!({
                        "rule_id": prev_rule.rule_id,
                        "revoke_active_jobs": true,
                    })
                    .to_string(),
                    detected_at_unix: now_unix,
                });
            }
            Some(cur_rule)
                if prev_rule.eligible_for_submission && !cur_rule.eligible_for_submission =>
            {
                events.push(DeltaEvent {
                    event_id: deterministic_event_id(
                        &current.program_id,
                        DeltaEventKind::ScopeAssetRemoved,
                        &cur_rule.canonical,
                        &snap_hash,
                    ),
                    program_id: current.program_id.clone(),
                    kind: DeltaEventKind::ScopeAssetRemoved,
                    canonical_key: cur_rule.canonical.clone(),
                    detail_json: serde_json::json!({
                        "rule_id": cur_rule.rule_id,
                        "reason": "eligible_for_submission_revoked",
                        "revoke_active_jobs": true,
                    })
                    .to_string(),
                    detected_at_unix: now_unix,
                });
            }
            Some(_) => {}
        }
    }

    // 2. Structural exclusion diff (new exclusions trigger immediate revocation!).
    let prev_exc: BTreeMap<&str, &ScopeRule> = prev
        .excludes
        .iter()
        .map(|r| (r.rule_id.as_str(), r))
        .collect();
    for rule in &current.excludes {
        if !prev_exc.contains_key(rule.rule_id.as_str()) {
            events.push(DeltaEvent {
                event_id: deterministic_event_id(
                    &current.program_id,
                    DeltaEventKind::ExclusionAdded,
                    &rule.canonical,
                    &snap_hash,
                ),
                program_id: current.program_id.clone(),
                kind: DeltaEventKind::ExclusionAdded,
                canonical_key: rule.canonical.clone(),
                detail_json: serde_json::json!({
                    "rule_id": rule.rule_id,
                    "revoke_active_jobs": true,
                })
                .to_string(),
                detected_at_unix: now_unix,
            });
        }
    }

    // 3. Bounty upgrade detection.
    let upgraded_vdp_to_paid = !prev.offers_bounty && current.offers_bounty;
    let prev_max = max_payout_usd(&prev.payout_table);
    let cur_max = max_payout_usd(&current.payout_table);
    if upgraded_vdp_to_paid || cur_max > prev_max {
        events.push(DeltaEvent {
            event_id: deterministic_event_id(
                &current.program_id,
                DeltaEventKind::BountyUpgraded,
                &current.program_id,
                &snap_hash,
            ),
            program_id: current.program_id.clone(),
            kind: DeltaEventKind::BountyUpgraded,
            canonical_key: current.program_id.clone(),
            detail_json: serde_json::json!({
                "prev_offers_bounty": prev.offers_bounty,
                "cur_offers_bounty": current.offers_bounty,
                "prev_max_usd": prev_max,
                "cur_max_usd": cur_max,
            })
            .to_string(),
            detected_at_unix: now_unix,
        });
    }

    // 4. Policy / active-state change detection.
    if prev.policy_blake3 != current.policy_blake3 || prev.active != current.active {
        let downgraded_automation = matches!(
            (prev.policy.automation_mode, current.policy.automation_mode),
            (
                AutomationPolicy::ActiveAllowed,
                AutomationPolicy::PassiveOnly | AutomationPolicy::ManualOnly
            ) | (AutomationPolicy::PassiveOnly, AutomationPolicy::ManualOnly)
        );
        let deactivated = prev.active && !current.active;
        events.push(DeltaEvent {
            event_id: deterministic_event_id(
                &current.program_id,
                DeltaEventKind::PolicyChanged,
                &current.program_id,
                &snap_hash,
            ),
            program_id: current.program_id.clone(),
            kind: DeltaEventKind::PolicyChanged,
            canonical_key: current.program_id.clone(),
            detail_json: serde_json::json!({
                "prev_policy_blake3": prev.policy_blake3,
                "cur_policy_blake3": current.policy_blake3,
                "active": current.active,
                "automation_mode": current.policy.automation_mode,
                "max_rps": current.policy.max_rps,
                "revoke_active_jobs": downgraded_automation || deactivated,
            })
            .to_string(),
            detected_at_unix: now_unix,
        });
    }

    events
}

/// Diffs two full program catalogs keyed by `program_id`, emitting fail-closed
/// `PolicyChanged` (`active: false, revoke_active_jobs: true`) events for programs removed
/// from `current`.
#[must_use]
pub fn diff_program_catalogs(
    previous: &[ProgramRecord],
    current: &[ProgramRecord],
    now_unix: i64,
) -> Vec<DeltaEvent> {
    let prev_map: BTreeMap<&str, &ProgramRecord> = previous
        .iter()
        .map(|p| (p.program_id.as_str(), p))
        .collect();
    let cur_ids: HashSet<&str> = current.iter().map(|p| p.program_id.as_str()).collect();
    let mut all = Vec::new();
    for cur in current {
        let prev = prev_map.get(cur.program_id.as_str()).copied();
        all.extend(diff_program_records(prev, cur, now_unix));
    }
    for prev in previous {
        if !cur_ids.contains(prev.program_id.as_str()) {
            let snap_hash = format!("removed:{}:{}", prev.scope_blake3, prev.policy_blake3);
            all.push(DeltaEvent {
                event_id: deterministic_event_id(
                    &prev.program_id,
                    DeltaEventKind::PolicyChanged,
                    &prev.program_id,
                    &snap_hash,
                ),
                program_id: prev.program_id.clone(),
                kind: DeltaEventKind::PolicyChanged,
                canonical_key: prev.program_id.clone(),
                detail_json: serde_json::json!({
                    "prev_policy_blake3": prev.policy_blake3,
                    "active": false,
                    "program_removed": true,
                    "revoke_active_jobs": true,
                })
                .to_string(),
                detected_at_unix: now_unix,
            });
        }
    }
    all
}
