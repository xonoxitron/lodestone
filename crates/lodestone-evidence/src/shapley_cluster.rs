//! Shapley-Value Multi-Hop Chain Attribution (`ShapleyChainAttributor`) & Causal Root-Cause
//! Minimality Clusterer (`RootCauseClusterer`).
//!
//! Solves two fundamental limitations of naive vulnerability graph attribution and deduplication:
//! 1. **Exact Game-Theoretic Attribution (`ShapleyChainAttributor`)**: Leave-one-out risk drops
//!    under-attribute redundant parallel attack paths (`~0` each) and double-count serial chains
//!    (`> 200%`). Evaluating the cooperative game $v(S) = R_0 - R(G \setminus S)$ via
//!    [`crate::chains::BayesianRiskPropagator`] (exact Gray-code enumeration for $|N| \le 12$,
//!    deterministic BLAKE3-seeded `SplitMix64` stratified antithetic permutation Monte Carlo for
//!    $13 \le |N| \le 128$) uniquely satisfies Efficiency, Symmetry, Dummy, and Additivity, while
//!    the dual Grabisch-Roubens Shapley Interaction Index $I_{ij}^{\text{chain}}$ mathematically
//!    certifies super-additive serial compound chains ($I_{ij}^{\text{chain}} > 0$).
//! 2. **Self-Duplicate Prevention (`RootCauseClusterer`)**: Builds a 5-signal causal equivalence
//!    graph (shared gateway/middleware/origin, shared Dinic min-cut ancestor / `Ironforge` sink /
//!    CVE prior, parameterized route/GraphQL resolver/OAuth issuer, same CWE family + SimHash
//!    Hamming $\le 6$, and positive Shapley chain synergy $I_{ij}^{\text{chain}} > \tau$), then
//!    executes deterministic constrained clustering + greedy weighted set-cover to emit
//!    [`ConsolidatedCvdBundlePlan`]s before offline `bounty-report-studio` handoff.
//!
//! Hard safety invariants:
//! - `#![forbid(unsafe_code)]`, zero new dependencies, deterministic & reproducible across runs.
//! - Zero auto-submission (`SHAPLEY_CLUSTER_AUTO_SUBMIT_PROHIBITED == true`).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use lodestone_core::{blake3_hex, hamming_distance, Finding, FindingSeverity, FindingStatus};
use serde::{Deserialize, Serialize};

use crate::chains::{
    BayesianRiskConfig, ChainGraph, ChokePointMinCutAnalyzer, CompactNoisyOrGraph, MinCutConfig,
    RemediationCutPlan,
};
use crate::collision::normalize_endpoint_template;
use crate::dedup::canonical_host_key;

/// Compile-time attestation that consolidated CVD bundle plans NEVER auto-submit.
pub const SHAPLEY_CLUSTER_AUTO_SUBMIT_PROHIBITED: bool = true;

/// Maximum player count evaluated via exact $2^n$ Gray-code enumeration (`<= 4,096` states).
pub const DEFAULT_EXACT_SHAPLEY_MAX_PLAYERS: usize = 12;

/// Hard upper bound on players attributed in a single program (small-pod CPU/RAM bound).
pub const MAX_SHAPLEY_PLAYERS: usize = 128;

/// Default number of antithetic permutation pairs (`256` pairs = `512` permutations) in MC mode.
pub const DEFAULT_MC_ANTITHETIC_PAIRS: usize = 256;

/// Default maximum players evaluated for pairwise Grabisch-Roubens interaction in MC mode.
pub const DEFAULT_MC_MAX_INTERACTION_PLAYERS: usize = 12;

/// Default stratified coalition samples per stratum bin for MC Grabisch-Roubens interaction.
pub const DEFAULT_MC_INTERACTION_SAMPLES_PER_STRATUM: usize = 8;

/// Configuration governing [`ShapleyChainAttributor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapleyConfig {
    /// Bayesian Noisy-OR configuration for coalition value evaluation.
    pub bayesian: BayesianRiskConfig,
    /// Exact Gray-code player ceiling (`<= 12` recommended; hard-clamped to `1..=14`).
    pub exact_max_players: usize,
    /// Maximum total players attributed per program (hard-clamped to `1..=128`).
    pub max_players: usize,
    /// Number of antithetic permutation pairs when `n > exact_max_players` (default `256`).
    pub mc_antithetic_pairs: usize,
    /// Minimum absolute interaction magnitude `|I_ij|` retained in `pair_interactions` (default `1e-9`).
    pub min_reported_interaction: f64,
    /// Optional deterministic salt mixed into the BLAKE3 `SplitMix64` PRNG seed.
    pub seed_salt: u64,
}

impl Default for ShapleyConfig {
    fn default() -> Self {
        Self {
            bayesian: BayesianRiskConfig::default(),
            exact_max_players: DEFAULT_EXACT_SHAPLEY_MAX_PLAYERS,
            max_players: MAX_SHAPLEY_PLAYERS,
            mc_antithetic_pairs: DEFAULT_MC_ANTITHETIC_PAIRS,
            min_reported_interaction: 1e-9,
            seed_salt: 0,
        }
    }
}

/// Evaluation algorithm used to compute [`ShapleyAttributionReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShapleyMethod {
    /// Exact $2^n$ Gray-code enumeration (satisfies Efficiency/Symmetry/Dummy/Additivity to `1e-12`).
    ExactGrayCode,
    /// Deterministic BLAKE3-seeded `SplitMix64` stratified antithetic permutation Monte Carlo.
    AntitheticMonteCarlo,
    /// Degenerate empty or zero-risk game (closed-form zero attribution).
    TrivialZero,
}

/// Per-node Shapley attribution entry emitted by [`ShapleyChainAttributor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeShapleyAttribution {
    /// Graph `node_id` (or player key).
    pub node_id: String,
    /// Canonical asset/finding key (falls back to `node_id` for abstract value games).
    pub canonical_key: String,
    /// Shapley value $\phi_i(v)$ measuring fair marginal sink-risk elimination attributable to `node_id`.
    pub shapley_value: f64,
    /// Normalized share of total risk eliminated $\phi_i / (v(N) - v(\emptyset)) \in [0, 1]$ (or `0.0`).
    pub normalized_share: f64,
    /// 95% confidence-interval half-width (`0.0` for exact Gray-code enumeration).
    pub ci95_half_width: f64,
    /// Single-node leave-one-out risk drop $v(\{i\}) - v(\emptyset)$ for comparison against $\phi_i$.
    pub leave_one_out_drop: f64,
}

/// Pairwise Grabisch-Roubens Shapley Interaction Index certifying compound chain synergy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapleyPairInteraction {
    /// First player `node_id` (`node_a < node_b`).
    pub node_a: String,
    /// Second player `node_id` (`node_a < node_b`).
    pub node_b: String,
    /// Dual attack-game Grabisch-Roubens synergy $I_{ij}^{\text{chain}} = I_{ij}(v_{\text{atk}}) = -I_{ij}(v_{\text{rem}})$.
    ///
    /// Strictly positive ($I_{ij}^{\text{chain}} > 0$) on super-additive serial compound chains
    /// ($A \to B$), negative ($I_{ij}^{\text{chain}} < 0$) on redundant parallel paths ($A \parallel B$),
    /// and `0.0` on independent components.
    pub chain_synergy_index: f64,
    /// Primal remediation-game Grabisch-Roubens interaction $I_{ij}(v_{\text{rem}}) = -I_{ij}^{\text{chain}}$.
    pub remediation_interaction_index: f64,
    /// `true` iff `chain_synergy_index > 1e-6`, certifying super-additive compound chain coupling.
    pub certifies_super_additive_chain: bool,
}

/// Complete Shapley attribution & Grabisch-Roubens interaction report for a program attack graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapleyAttributionReport {
    /// Program or game identifier.
    pub program_id: String,
    /// Computation method used (`exact_gray_code`, `antithetic_monte_carlo`, or `trivial_zero`).
    pub method: ShapleyMethod,
    /// Number of players attributed.
    pub player_count: usize,
    /// Number of coalition evaluations executed.
    pub coalition_evals: usize,
    /// Baseline aggregate sink risk $R_0 = v(\text{full}) + R_{\text{residual}}$.
    pub baseline_sink_risk: f64,
    /// Grand-coalition risk eliminated $v(N) - v(\emptyset)$.
    pub grand_coalition_value: f64,
    /// Sum of individual Shapley values $\sum_i \phi_i$ (equals `grand_coalition_value` by Efficiency).
    pub shapley_sum: f64,
    /// Absolute efficiency residual $|\sum_i \phi_i - (v(N) - v(\emptyset))|$.
    pub efficiency_error: f64,
    /// Per-node Shapley attributions sorted by descending `shapley_value`, then `node_id`.
    pub attributions: Vec<NodeShapleyAttribution>,
    /// Pairwise Grabisch-Roubens interactions sorted by descending `chain_synergy_index`.
    pub pair_interactions: Vec<ShapleyPairInteraction>,
}

impl ShapleyAttributionReport {
    /// Looks up the Shapley value $\phi_i$ for `node_id`.
    #[must_use]
    pub fn shapley_for(&self, node_id: &str) -> Option<f64> {
        self.attributions
            .iter()
            .find(|a| a.node_id == node_id)
            .map(|a| a.shapley_value)
    }

    /// Looks up the dual attack-chain Grabisch-Roubens synergy $I_{ij}^{\text{chain}}$ for `(a, b)`.
    #[must_use]
    pub fn chain_synergy_between(&self, a: &str, b: &str) -> f64 {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        self.pair_interactions
            .iter()
            .find(|p| p.node_a == lo && p.node_b == hi)
            .map_or(0.0, |p| p.chain_synergy_index)
    }
}

/// Self-contained deterministic BLAKE3-seeded `SplitMix64` PRNG (zero external RNG deps).
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn from_blake3_seed(domain: &[u8], program_id: &str, players: &[String], salt: u64) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(domain);
        hasher.update(&(program_id.len() as u32).to_be_bytes());
        hasher.update(program_id.as_bytes());
        hasher.update(&(players.len() as u32).to_be_bytes());
        for p in players {
            hasher.update(&(p.len() as u32).to_be_bytes());
            hasher.update(p.as_bytes());
        }
        hasher.update(&salt.to_be_bytes());
        let digest = hasher.finalize();
        let bytes = digest.as_bytes();
        let seed = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize_bound(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let b = bound as u64;
        let threshold = u64::MAX - (u64::MAX % b);
        loop {
            let x = self.next_u64();
            if x < threshold {
                return (x % b) as usize;
            }
        }
    }

    fn shuffle(&mut self, items: &mut [usize]) {
        for i in (1..items.len()).rev() {
            let j = self.next_usize_bound(i + 1);
            items.swap(i, j);
        }
    }
}

/// Game-theoretic Shapley-Value & Grabisch-Roubens interaction attributor over [`ChainGraph`].
#[derive(Debug, Clone)]
pub struct ShapleyChainAttributor {
    config: ShapleyConfig,
}

impl Default for ShapleyChainAttributor {
    fn default() -> Self {
        Self::new()
    }
}

impl ShapleyChainAttributor {
    /// Creates a [`ShapleyChainAttributor`] with default small-pod bounds (`exact <= 12`, `MC 256 pairs`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(ShapleyConfig::default())
    }

    /// Creates a [`ShapleyChainAttributor`] with explicit sanitized configuration.
    #[must_use]
    pub fn with_config(mut config: ShapleyConfig) -> Self {
        config.exact_max_players = config.exact_max_players.clamp(1, 14);
        config.max_players = config.max_players.clamp(1, MAX_SHAPLEY_PLAYERS);
        config.mc_antithetic_pairs = config.mc_antithetic_pairs.clamp(16, 4096);
        config.min_reported_interaction = if config.min_reported_interaction.is_finite()
            && config.min_reported_interaction >= 0.0
        {
            config.min_reported_interaction
        } else {
            1e-9
        };
        Self { config }
    }

    /// Returns the active [`ShapleyConfig`].
    #[must_use]
    pub const fn config(&self) -> &ShapleyConfig {
        &self.config
    }

    /// Computes exact (for $|N| \le 12$) or deterministic stratified antithetic Monte Carlo
    /// ($13 \le |N| \le 128$) Shapley values and Grabisch-Roubens chain synergy interactions
    /// across all remediable attack-graph nodes of `program_id`.
    #[must_use]
    pub fn attribute_graph(
        &self,
        graph: &ChainGraph,
        program_id: &str,
    ) -> ShapleyAttributionReport {
        let min_cut = ChokePointMinCutAnalyzer::with_config(MinCutConfig {
            bayesian: self.config.bayesian.clone(),
            max_counterfactual_candidates: self.config.max_players,
            ..MinCutConfig::default()
        });
        let selected = min_cut.select_remediable_players(graph, program_id);
        let mut player_ids: Vec<String> = Vec::with_capacity(selected.len());
        let mut canonical_keys: BTreeMap<String, String> = BTreeMap::new();
        for (nid, ckey) in selected {
            player_ids.push(nid.clone());
            canonical_keys.insert(nid, ckey);
        }

        // Fallback to non-synthetic program nodes if min-cut returned empty (e.g. leak-only graph).
        if player_ids.is_empty() {
            for (nid, ckey) in graph.non_synthetic_program_node_keys(program_id) {
                player_ids.push(nid.clone());
                canonical_keys.entry(nid).or_insert(ckey);
            }
        }
        player_ids.sort();
        player_ids.dedup();
        player_ids.truncate(self.config.max_players);

        self.attribute_graph_players_with_keys(graph, program_id, &player_ids, &canonical_keys)
    }

    /// Computes Shapley attributions & Grabisch-Roubens synergy over an explicit subset of
    /// `player_node_ids` inside `graph` for `program_id`.
    #[must_use]
    pub fn attribute_graph_players(
        &self,
        graph: &ChainGraph,
        program_id: &str,
        player_node_ids: &[String],
    ) -> ShapleyAttributionReport {
        let mut sorted: Vec<String> = player_node_ids.to_vec();
        sorted.sort();
        sorted.dedup();
        sorted.truncate(self.config.max_players);
        let mut canonical_keys: BTreeMap<String, String> = BTreeMap::new();
        for id in &sorted {
            let ck = graph
                .canonical_key_for_node(id)
                .map_or_else(|| id.clone(), str::to_owned);
            canonical_keys.insert(id.clone(), ck);
        }
        self.attribute_graph_players_with_keys(graph, program_id, &sorted, &canonical_keys)
    }

    fn attribute_graph_players_with_keys(
        &self,
        graph: &ChainGraph,
        program_id: &str,
        player_ids: &[String],
        canonical_keys: &BTreeMap<String, String>,
    ) -> ShapleyAttributionReport {
        let compact =
            CompactNoisyOrGraph::from_chain_graph(graph, program_id, &self.config.bayesian);
        let Some(fast) = compact else {
            return self.trivial_zero_report(program_id, player_ids, canonical_keys, 0.0);
        };

        let mut scratch = fast.new_scratch();
        let baseline_risk = sanitize_nonneg_f64(fast.aggregate_sink_risk(&mut scratch), 0.0);

        if player_ids.is_empty() || baseline_risk <= 1e-12 {
            return self.trivial_zero_report(program_id, player_ids, canonical_keys, baseline_risk);
        }

        let player_to_local: Vec<Option<usize>> =
            player_ids.iter().map(|pid| fast.local_index(pid)).collect();

        let mut report = self.attribute_value_function_mut(program_id, player_ids, |coalition| {
            let rem_risk =
                fast.aggregate_sink_risk_for_players(coalition, &player_to_local, &mut scratch);
            (baseline_risk - sanitize_nonneg_f64(rem_risk, 0.0)).max(0.0)
        });

        report.baseline_sink_risk = baseline_risk;
        for attr in &mut report.attributions {
            if let Some(ck) = canonical_keys.get(&attr.node_id) {
                attr.canonical_key = ck.clone();
            }
        }
        report
    }

    fn trivial_zero_report(
        &self,
        program_id: &str,
        player_ids: &[String],
        canonical_keys: &BTreeMap<String, String>,
        baseline_risk: f64,
    ) -> ShapleyAttributionReport {
        let attributions = player_ids
            .iter()
            .map(|nid| NodeShapleyAttribution {
                node_id: nid.clone(),
                canonical_key: canonical_keys
                    .get(nid)
                    .cloned()
                    .unwrap_or_else(|| nid.clone()),
                shapley_value: 0.0,
                normalized_share: 0.0,
                ci95_half_width: 0.0,
                leave_one_out_drop: 0.0,
            })
            .collect();
        ShapleyAttributionReport {
            program_id: program_id.to_owned(),
            method: ShapleyMethod::TrivialZero,
            player_count: player_ids.len(),
            coalition_evals: 1,
            baseline_sink_risk: baseline_risk,
            grand_coalition_value: 0.0,
            shapley_sum: 0.0,
            efficiency_error: 0.0,
            attributions,
            pair_interactions: Vec::new(),
        }
    }

    /// Evaluates exact Gray-code (for `|N| <= exact_max_players`) or deterministic stratified
    /// antithetic permutation Monte Carlo (`exact_max_players < |N| <= max_players`) Shapley
    /// values and Grabisch-Roubens interactions for any cooperative game value function `v(S)`.
    ///
    /// `value_fn` receives a boolean slice `coalition` of length `player_ids.len()` where
    /// `coalition[i] == true` indicates player `i` belongs to coalition `S`.
    #[must_use]
    pub fn attribute_value_function<F>(
        &self,
        game_id: &str,
        player_ids: &[String],
        value_fn: F,
    ) -> ShapleyAttributionReport
    where
        F: Fn(&[bool]) -> f64,
    {
        self.attribute_value_function_mut(game_id, player_ids, value_fn)
    }

    fn attribute_value_function_mut<F>(
        &self,
        game_id: &str,
        player_ids: &[String],
        value_fn: F,
    ) -> ShapleyAttributionReport
    where
        F: FnMut(&[bool]) -> f64,
    {
        let n = player_ids.len().min(self.config.max_players);
        if n == 0 {
            return ShapleyAttributionReport {
                program_id: game_id.to_owned(),
                method: ShapleyMethod::TrivialZero,
                player_count: 0,
                coalition_evals: 0,
                baseline_sink_risk: 0.0,
                grand_coalition_value: 0.0,
                shapley_sum: 0.0,
                efficiency_error: 0.0,
                attributions: Vec::new(),
                pair_interactions: Vec::new(),
            };
        }

        let players = &player_ids[..n];
        if n <= self.config.exact_max_players {
            self.compute_exact_gray_code(game_id, players, value_fn)
        } else {
            self.compute_antithetic_monte_carlo(game_id, players, value_fn)
        }
    }

    fn compute_exact_gray_code<F>(
        &self,
        game_id: &str,
        players: &[String],
        mut value_fn: F,
    ) -> ShapleyAttributionReport
    where
        F: FnMut(&[bool]) -> f64,
    {
        let n = players.len();
        let total_masks = 1_usize << n;
        let mut vals = vec![0.0_f64; total_masks];
        let mut membership = vec![false; n];
        let mut prev_gray = 0_usize;

        // Gray-code traversal flips exactly 1 player membership per step across all 2^n subsets.
        for step in 0..total_masks {
            let gray = step ^ (step >> 1);
            if step > 0 {
                let flipped = gray ^ prev_gray;
                let bit_idx = flipped.trailing_zeros() as usize;
                if bit_idx < n {
                    membership[bit_idx] = !membership[bit_idx];
                }
            }
            let raw = value_fn(&membership);
            vals[gray] = if raw.is_finite() { raw } else { 0.0 };
            prev_gray = gray;
        }

        let v_empty = vals[0];
        let v_grand = vals[total_masks - 1];
        let grand_delta = v_grand - v_empty;

        let fact = factorials_f64(n);
        let mut shapley_weights = vec![0.0_f64; n];
        for (s, slot) in shapley_weights.iter_mut().enumerate() {
            *slot = (fact[s] * fact[n - 1 - s]) / fact[n];
        }

        let mut phi = vec![0.0_f64; n];
        for (i, phi_i) in phi.iter_mut().enumerate() {
            let bit = 1_usize << i;
            let mut acc = 0.0_f64;
            for mask in 0..total_masks {
                if (mask & bit) == 0 {
                    let s = mask.count_ones() as usize;
                    acc += shapley_weights[s] * (vals[mask | bit] - vals[mask]);
                }
            }
            *phi_i = if acc.abs() < 1e-15 { 0.0 } else { acc };
        }

        // Exact Grabisch-Roubens Shapley Interaction Index I_ij(v_rem) & dual attack synergy
        // I_ij^chain = -I_ij(v_rem) for every pair i < j.
        let mut pair_interactions = Vec::new();
        if n >= 2 {
            let mut inter_weights = vec![0.0_f64; n - 1];
            for (s, slot) in inter_weights.iter_mut().enumerate() {
                *slot = (fact[s] * fact[n - 2 - s]) / fact[n - 1];
            }

            for i in 0..n {
                let bit_i = 1_usize << i;
                for j in (i + 1)..n {
                    let bit_j = 1_usize << j;
                    let both = bit_i | bit_j;
                    let mut rem_inter = 0.0_f64;
                    for mask in 0..total_masks {
                        if (mask & both) == 0 {
                            let s = mask.count_ones() as usize;
                            let diff2 = vals[mask | both] - vals[mask | bit_i] - vals[mask | bit_j]
                                + vals[mask];
                            rem_inter += inter_weights[s] * diff2;
                        }
                    }
                    let rem_clean = if rem_inter.abs() < 1e-15 {
                        0.0
                    } else {
                        rem_inter
                    };
                    let chain_synergy = -rem_clean;
                    if chain_synergy.abs() >= self.config.min_reported_interaction {
                        let (node_a, node_b) = if players[i] <= players[j] {
                            (players[i].clone(), players[j].clone())
                        } else {
                            (players[j].clone(), players[i].clone())
                        };
                        pair_interactions.push(ShapleyPairInteraction {
                            node_a,
                            node_b,
                            chain_synergy_index: chain_synergy,
                            remediation_interaction_index: rem_clean,
                            certifies_super_additive_chain: chain_synergy > 1e-6,
                        });
                    }
                }
            }
        }

        pair_interactions.sort_by(|a, b| {
            b.chain_synergy_index
                .total_cmp(&a.chain_synergy_index)
                .then_with(|| a.node_a.cmp(&b.node_a))
                .then_with(|| a.node_b.cmp(&b.node_b))
        });

        let shapley_sum: f64 = phi.iter().sum();
        let efficiency_error = (shapley_sum - grand_delta).abs();

        let mut attributions = Vec::with_capacity(n);
        for (i, pid) in players.iter().enumerate() {
            let loo = vals[1_usize << i] - v_empty;
            let share = if grand_delta.abs() > 1e-12 {
                (phi[i] / grand_delta).clamp(0.0, 1.0)
            } else {
                0.0
            };
            attributions.push(NodeShapleyAttribution {
                node_id: pid.clone(),
                canonical_key: pid.clone(),
                shapley_value: phi[i],
                normalized_share: share,
                ci95_half_width: 0.0,
                leave_one_out_drop: loo,
            });
        }
        attributions.sort_by(|a, b| {
            b.shapley_value
                .total_cmp(&a.shapley_value)
                .then_with(|| a.node_id.cmp(&b.node_id))
        });

        ShapleyAttributionReport {
            program_id: game_id.to_owned(),
            method: ShapleyMethod::ExactGrayCode,
            player_count: n,
            coalition_evals: total_masks,
            baseline_sink_risk: v_grand.max(0.0),
            grand_coalition_value: grand_delta,
            shapley_sum,
            efficiency_error,
            attributions,
            pair_interactions,
        }
    }

    fn compute_antithetic_monte_carlo<F>(
        &self,
        game_id: &str,
        players: &[String],
        mut value_fn: F,
    ) -> ShapleyAttributionReport
    where
        F: FnMut(&[bool]) -> f64,
    {
        let n = players.len();
        let pairs = self.config.mc_antithetic_pairs;
        let mut rng = SplitMix64::from_blake3_seed(
            b"lodestone.shapley.splitmix64/v1\0",
            game_id,
            players,
            self.config.seed_salt,
        );

        let mut coalition_evals = 0_usize;
        let mut eval_safe = |mask: &[bool], evals: &mut usize| -> f64 {
            *evals += 1;
            let v = value_fn(mask);
            if v.is_finite() {
                v
            } else {
                0.0
            }
        };

        let empty_mask = vec![false; n];
        let full_mask = vec![true; n];
        let v_empty = eval_safe(&empty_mask, &mut coalition_evals);
        let v_grand = eval_safe(&full_mask, &mut coalition_evals);
        let grand_delta = v_grand - v_empty;

        // Single-node leave-one-out drops.
        let mut loo_drops = vec![0.0_f64; n];
        let mut single_mask = vec![false; n];
        for (i, loo) in loo_drops.iter_mut().enumerate() {
            single_mask[i] = true;
            *loo = eval_safe(&single_mask, &mut coalition_evals) - v_empty;
            single_mask[i] = false;
        }

        // Welford accumulators over P antithetic permutation pairs (pi, rev(pi)).
        let mut mean = vec![0.0_f64; n];
        let mut m2 = vec![0.0_f64; n];
        let mut perm: Vec<usize> = (0..n).collect();
        let mut fwd_marg = vec![0.0_f64; n];
        let mut rev_marg = vec![0.0_f64; n];
        let mut mask_buf = vec![false; n];

        for pair_idx in 1..=pairs {
            rng.shuffle(&mut perm);

            // Forward pass along pi.
            mask_buf.fill(false);
            let mut prev_val = v_empty;
            for (pos, &p) in perm.iter().enumerate() {
                mask_buf[p] = true;
                let cur_val = if pos + 1 == n {
                    v_grand
                } else {
                    eval_safe(&mask_buf, &mut coalition_evals)
                };
                fwd_marg[p] = cur_val - prev_val;
                prev_val = cur_val;
            }

            // Antithetic reverse pass along rev(pi).
            mask_buf.fill(false);
            let mut rev_prev = v_empty;
            for (pos, &p) in perm.iter().rev().enumerate() {
                mask_buf[p] = true;
                let cur_val = if pos + 1 == n {
                    v_grand
                } else {
                    eval_safe(&mask_buf, &mut coalition_evals)
                };
                rev_marg[p] = cur_val - rev_prev;
                rev_prev = cur_val;
            }

            let k_f64 = pair_idx as f64;
            for i in 0..n {
                let sample = 0.5 * (fwd_marg[i] + rev_marg[i]);
                let delta = sample - mean[i];
                mean[i] += delta / k_f64;
                let delta2 = sample - mean[i];
                m2[i] += delta * delta2;
            }
        }

        // Efficiency-normalized Shapley estimates + 95% confidence-interval half-widths.
        let mut phi = mean;
        for v in &mut phi {
            if v.abs() < 1e-15 {
                *v = 0.0;
            }
        }
        let raw_sum: f64 = phi.iter().sum();
        let residual = grand_delta - raw_sum;
        if residual.abs() > 1e-12 {
            let abs_sum: f64 = phi.iter().map(|v| v.abs()).sum();
            if abs_sum > 1e-12 {
                for v in &mut phi {
                    *v += residual * (v.abs() / abs_sum);
                }
            }
        }

        let mut ci95 = vec![0.0_f64; n];
        if pairs >= 2 {
            let denom = (pairs - 1) as f64;
            let p_f64 = pairs as f64;
            for i in 0..n {
                let var = (m2[i] / denom).max(0.0);
                ci95[i] = 1.96 * (var / p_f64).sqrt();
            }
        }

        // Stratified Grabisch-Roubens interaction sampling over top-K attributed players.
        let mut ranked_indices: Vec<usize> = (0..n).collect();
        ranked_indices.sort_by(|&a, &b| {
            phi[b]
                .abs()
                .total_cmp(&phi[a].abs())
                .then_with(|| players[a].cmp(&players[b]))
        });
        ranked_indices.truncate(DEFAULT_MC_MAX_INTERACTION_PLAYERS.min(n));

        let mut pair_interactions = Vec::new();
        if ranked_indices.len() >= 2 {
            let mut others = Vec::with_capacity(n.saturating_sub(2));
            let strata_count = n - 1; // sizes 0..=n-2
            for a_pos in 0..ranked_indices.len() {
                let i = ranked_indices[a_pos];
                for &j in ranked_indices.iter().skip(a_pos + 1) {
                    others.clear();
                    for idx in 0..n {
                        if idx != i && idx != j {
                            others.push(idx);
                        }
                    }
                    // Partition all strata `0..strata_count` (`s in 0..=n-2`) into `B` contiguous
                    // gap-free bins `[lo, hi)` and weight each bin mean by `bin_width / strata_count`,
                    // guaranteeing exact uniform `1 / (n - 1)` inclusion probability for EVERY
                    // stratum (including `s = n - 2`).
                    let bins = strata_count.min(8);
                    let mut rem_inter = 0.0_f64;
                    for b in 0..bins {
                        let lo = (b * strata_count) / bins;
                        let hi = ((b + 1) * strata_count) / bins;
                        if hi <= lo {
                            continue;
                        }
                        let bin_width = hi - lo;
                        let mut bin_acc = 0.0_f64;
                        for _ in 0..DEFAULT_MC_INTERACTION_SAMPLES_PER_STRATUM {
                            let s = lo + rng.next_usize_bound(bin_width);
                            rng.shuffle(&mut others);
                            mask_buf.fill(false);
                            for &o in others.iter().take(s) {
                                mask_buf[o] = true;
                            }
                            let v_s = eval_safe(&mask_buf, &mut coalition_evals);
                            mask_buf[i] = true;
                            let v_si = eval_safe(&mask_buf, &mut coalition_evals);
                            mask_buf[j] = true;
                            let v_sij = eval_safe(&mask_buf, &mut coalition_evals);
                            mask_buf[i] = false;
                            let v_sj = eval_safe(&mask_buf, &mut coalition_evals);
                            bin_acc += v_sij - v_si - v_sj + v_s;
                        }
                        let bin_mean =
                            bin_acc / (DEFAULT_MC_INTERACTION_SAMPLES_PER_STRATUM as f64);
                        rem_inter += bin_mean * ((bin_width as f64) / (strata_count as f64));
                    }
                    let chain_synergy = -rem_inter;
                    if chain_synergy.abs() >= self.config.min_reported_interaction {
                        let (node_a, node_b) = if players[i] <= players[j] {
                            (players[i].clone(), players[j].clone())
                        } else {
                            (players[j].clone(), players[i].clone())
                        };
                        pair_interactions.push(ShapleyPairInteraction {
                            node_a,
                            node_b,
                            chain_synergy_index: chain_synergy,
                            remediation_interaction_index: rem_inter,
                            certifies_super_additive_chain: chain_synergy > 1e-6,
                        });
                    }
                }
            }
        }

        pair_interactions.sort_by(|a, b| {
            b.chain_synergy_index
                .total_cmp(&a.chain_synergy_index)
                .then_with(|| a.node_a.cmp(&b.node_a))
                .then_with(|| a.node_b.cmp(&b.node_b))
        });

        let shapley_sum: f64 = phi.iter().sum();
        let efficiency_error = (shapley_sum - grand_delta).abs();

        let mut attributions = Vec::with_capacity(n);
        for (i, pid) in players.iter().enumerate() {
            let share = if grand_delta.abs() > 1e-12 {
                (phi[i] / grand_delta).clamp(0.0, 1.0)
            } else {
                0.0
            };
            attributions.push(NodeShapleyAttribution {
                node_id: pid.clone(),
                canonical_key: pid.clone(),
                shapley_value: phi[i],
                normalized_share: share,
                ci95_half_width: ci95[i],
                leave_one_out_drop: loo_drops[i],
            });
        }
        attributions.sort_by(|a, b| {
            b.shapley_value
                .total_cmp(&a.shapley_value)
                .then_with(|| a.node_id.cmp(&b.node_id))
        });

        ShapleyAttributionReport {
            program_id: game_id.to_owned(),
            method: ShapleyMethod::AntitheticMonteCarlo,
            player_count: n,
            coalition_evals,
            baseline_sink_risk: v_grand.max(0.0),
            grand_coalition_value: grand_delta,
            shapley_sum,
            efficiency_error,
            attributions,
            pair_interactions,
        }
    }
}

fn factorials_f64(n: usize) -> Vec<f64> {
    let mut out = vec![1.0_f64; n + 1];
    for i in 1..=n {
        out[i] = out[i - 1] * (i as f64);
    }
    out
}

// =============================================================================
// Part 2: Causal Root-Cause Minimality Clusterer (`RootCauseClusterer`)
// =============================================================================

/// Five causal equivalence signals linking symptom findings to a shared root cause.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalSignalKind {
    /// Findings traverse the same API gateway, middleware key, or canonical origin+root prefix.
    SharedGatewayOrOrigin,
    /// Findings share a Dinic min-cut ancestor, `ironforge` SAST sink, or `boresight` CVE prior.
    SharedChokePointOrSink,
    /// Findings hit the same parameterized route template, GraphQL resolver, or OAuth issuer.
    SharedRouteResolverOrIssuer,
    /// Findings share the same CWE family AND structural tag-skeleton SimHash Hamming distance `<= 6`.
    SameCweAndSimilarBody,
    /// Findings exhibit strictly positive Grabisch-Roubens Shapley chain synergy ($I_{ij}^{\text{chain}} > \tau$).
    PositiveShapleySynergy,
}

/// Configuration for [`RootCauseClusterer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RootCauseClusterConfig {
    /// Minimum total causal edge weight required to link two findings in the same program (default `0.35`).
    pub min_edge_weight: f64,
    /// Maximum Hamming distance on 64-bit `tag_skeleton_simhash64` for Signal 4 (default `6`).
    pub max_simhash_hamming: u32,
    /// Minimum positive Grabisch-Roubens chain synergy $\tau$ for Signal 5 (default `0.01`).
    pub min_shapley_synergy: f64,
    /// Maximum findings grouped into a single consolidated CVD bundle (default `32`).
    pub max_cluster_size: usize,
}

impl Default for RootCauseClusterConfig {
    fn default() -> Self {
        Self {
            min_edge_weight: 0.35,
            max_simhash_hamming: 6,
            min_shapley_synergy: 0.01,
            max_cluster_size: 32,
        }
    }
}

/// Enriched finding input consumed by [`RootCauseClusterer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterableFinding {
    /// Canonical deduplication key (`Finding::finding_key`).
    pub finding_key: String,
    /// Owning program identifier (clustering NEVER crosses program boundaries).
    pub program_id: String,
    /// Target URL or canonical asset endpoint.
    pub target_url: String,
    /// Severity tier.
    pub severity: FindingSeverity,
    /// Verification lifecycle status.
    pub status: FindingStatus,
    /// Optional CWE identifier (e.g. `"CWE-639"`).
    pub cwe_id: Option<String>,
    /// Optional CVE identifier (e.g. `"CVE-2025-12345"`).
    pub cve_id: Option<String>,
    /// Optional CVSS score (`0.0..=10.0`).
    pub cvss_score: Option<f32>,
    /// Optional corresponding node ID inside [`ChainGraph`].
    pub graph_node_id: Option<String>,
    /// Optional shared gateway/middleware identifier (Signal 1).
    pub gateway_or_middleware: Option<String>,
    /// Optional shared Dinic min-cut ancestor node ID (Signal 2).
    pub min_cut_ancestor_id: Option<String>,
    /// Optional shared `ironforge` white-box sink identifier (Signal 2).
    pub ironforge_sink_id: Option<String>,
    /// Optional GraphQL resolver or backend route handler identifier (Signal 3).
    pub route_or_resolver_key: Option<String>,
    /// Optional OAuth/OIDC issuer URL or tenant identity provider key (Signal 3).
    pub oauth_issuer: Option<String>,
    /// Optional 64-bit structural body SimHash from `tag_skeleton_simhash64` (Signal 4).
    pub body_simhash64: Option<u64>,
}

impl ClusterableFinding {
    /// Constructs a [`ClusterableFinding`] directly from a core [`Finding`].
    #[must_use]
    pub fn from_finding(finding: &Finding) -> Self {
        Self {
            finding_key: finding.finding_key.clone(),
            program_id: finding.program_id.clone(),
            target_url: finding.target_url.clone(),
            severity: finding.severity,
            status: finding.status,
            cwe_id: finding.cwe_id.clone(),
            cve_id: finding.cve_id.clone(),
            cvss_score: finding.cvss_score,
            graph_node_id: None,
            gateway_or_middleware: None,
            min_cut_ancestor_id: None,
            ironforge_sink_id: None,
            route_or_resolver_key: None,
            oauth_issuer: None,
            body_simhash64: None,
        }
    }
}

/// Consolidated pre-CVD disclosure bundle plan grouping causally equivalent findings under one
/// minimal primary root-cause report to eliminate self-duplicate submissions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsolidatedCvdBundlePlan {
    /// Deterministic BLAKE3-derived cluster identifier.
    pub cluster_id: String,
    /// Owning program identifier.
    pub program_id: String,
    /// Highest-value minimal root-cause finding selected as the primary disclosure report.
    pub primary_root_cause_finding_key: String,
    /// Causally subsumed symptom findings merged as supporting evidence into the primary dossier.
    pub subsumed_symptom_keys: Vec<String>,
    /// Distinct causal signals justifying consolidation.
    pub causal_signals: Vec<CausalSignalKind>,
    /// Per-finding Shapley risk attributions (`finding_key -> phi`).
    pub shapley_attributions: BTreeMap<String, f64>,
    /// Total Shapley sink risk covered by this consolidated bundle.
    pub cluster_total_shapley_risk: f64,
    /// Maximum pairwise Grabisch-Roubens chain synergy within the bundle.
    pub max_pair_synergy: f64,
    /// Exact count of self-duplicate reports prevented (`== subsumed_symptom_keys.len()`).
    pub self_duplicate_reports_prevented: usize,
    /// Human-readable rationale for triage and `bounty-report-studio` handoff.
    pub rationale: String,
    /// Unconditional zero-auto-submission guard (`true`).
    pub auto_submit_prohibited: bool,
}

/// Program-wide root-cause consolidation report emitted by [`RootCauseClusterer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RootCauseClusterReport {
    /// Program identifier (or `"multi"` if multiple programs were clustered independently).
    pub program_id: String,
    /// Total deduplicated input findings processed.
    pub input_finding_count: usize,
    /// Total consolidated disclosure bundles emitted (`<= input_finding_count`).
    pub consolidated_bundle_count: usize,
    /// Total self-duplicate reports prevented (`input_finding_count - consolidated_bundle_count`).
    pub total_self_duplicate_reports_prevented: usize,
    /// Deterministic list of consolidated pre-CVD bundle plans.
    pub bundles: Vec<ConsolidatedCvdBundlePlan>,
    /// Unconditional zero-auto-submission guard (`true`).
    pub auto_submit_prohibited: bool,
}

/// Deterministic 5-signal causal equivalence graph + constrained clustering + greedy weighted
/// set-cover planner preventing self-duplicate bug bounty disclosures.
#[derive(Debug, Clone)]
pub struct RootCauseClusterer {
    config: RootCauseClusterConfig,
}

impl Default for RootCauseClusterer {
    fn default() -> Self {
        Self::new()
    }
}

impl RootCauseClusterer {
    /// Creates a [`RootCauseClusterer`] with default causal thresholds.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(RootCauseClusterConfig::default())
    }

    /// Creates a [`RootCauseClusterer`] with explicit sanitized configuration.
    #[must_use]
    pub fn with_config(mut config: RootCauseClusterConfig) -> Self {
        config.min_edge_weight = if config.min_edge_weight.is_finite() {
            config.min_edge_weight.clamp(0.05, 2.0)
        } else {
            0.35
        };
        config.max_simhash_hamming = config.max_simhash_hamming.min(64);
        config.min_shapley_synergy =
            if config.min_shapley_synergy.is_finite() && config.min_shapley_synergy >= 0.0 {
                config.min_shapley_synergy
            } else {
                0.01
            };
        config.max_cluster_size = config.max_cluster_size.clamp(1, 256);
        Self { config }
    }

    /// Clusters `findings` within each program using the 5-signal causal equivalence graph,
    /// deterministic constrained clustering, and greedy weighted set-cover to emit
    /// [`ConsolidatedCvdBundlePlan`]s prior to offline `bounty-report-studio` packaging.
    #[must_use]
    pub fn cluster(
        &self,
        findings: &[ClusterableFinding],
        shapley: Option<&ShapleyAttributionReport>,
        cut_plan: Option<&RemediationCutPlan>,
    ) -> RootCauseClusterReport {
        const { assert!(SHAPLEY_CLUSTER_AUTO_SUBMIT_PROHIBITED) };

        // Deduplicate by (program_id, finding_key) and sort deterministically so input ordering
        // never alters cluster membership or primary selection.
        let mut by_program: BTreeMap<String, BTreeMap<String, ClusterableFinding>> =
            BTreeMap::new();
        for f in findings {
            by_program
                .entry(f.program_id.clone())
                .or_default()
                .entry(f.finding_key.clone())
                .or_insert_with(|| f.clone());
        }

        let mut all_bundles = Vec::new();
        let mut total_input = 0_usize;

        for (prog_id, prog_map) in &by_program {
            let items: Vec<&ClusterableFinding> = prog_map.values().collect();
            total_input += items.len();
            // Strictly scope Shapley attributions and Dinic min-cut nodes to their owning program
            // so Program A's graph metrics can never leak into Program B's bundles.
            let prog_shapley = shapley.filter(|s| s.program_id == *prog_id);
            let prog_min_cut: BTreeSet<&str> = cut_plan
                .filter(|p| p.program_id == *prog_id)
                .map(|p| p.min_cut_nodes.iter().map(String::as_str).collect())
                .unwrap_or_default();
            let mut prog_bundles =
                self.cluster_single_program(prog_id, &items, prog_shapley, &prog_min_cut);
            all_bundles.append(&mut prog_bundles);
        }

        all_bundles.sort_by(|a, b| {
            b.cluster_total_shapley_risk
                .total_cmp(&a.cluster_total_shapley_risk)
                .then_with(|| {
                    b.self_duplicate_reports_prevented
                        .cmp(&a.self_duplicate_reports_prevented)
                })
                .then_with(|| a.program_id.cmp(&b.program_id))
                .then_with(|| {
                    a.primary_root_cause_finding_key
                        .cmp(&b.primary_root_cause_finding_key)
                })
        });

        let consolidated_bundle_count = all_bundles.len();
        let total_prevented = total_input.saturating_sub(consolidated_bundle_count);
        let program_label = if by_program.len() == 1 {
            by_program
                .keys()
                .next()
                .cloned()
                .unwrap_or_else(|| "empty".into())
        } else if by_program.is_empty() {
            "empty".into()
        } else {
            "multi".into()
        };

        RootCauseClusterReport {
            program_id: program_label,
            input_finding_count: total_input,
            consolidated_bundle_count,
            total_self_duplicate_reports_prevented: total_prevented,
            bundles: all_bundles,
            auto_submit_prohibited: SHAPLEY_CLUSTER_AUTO_SUBMIT_PROHIBITED,
        }
    }

    fn cluster_single_program(
        &self,
        program_id: &str,
        items: &[&ClusterableFinding],
        shapley: Option<&ShapleyAttributionReport>,
        min_cut_nodes: &BTreeSet<&str>,
    ) -> Vec<ConsolidatedCvdBundlePlan> {
        let n = items.len();
        if n == 0 {
            return Vec::new();
        }

        // Pre-index Shapley attributions and pairwise Grabisch-Roubens interactions for O(1) lookup.
        let mut shapley_map: HashMap<&str, f64> = HashMap::new();
        let mut synergy_map: HashMap<(&str, &str), f64> = HashMap::new();
        if let Some(sh) = shapley {
            shapley_map.reserve(sh.attributions.len());
            for a in &sh.attributions {
                shapley_map
                    .entry(a.node_id.as_str())
                    .or_insert(a.shapley_value);
            }
            synergy_map.reserve(sh.pair_interactions.len());
            for p in &sh.pair_interactions {
                let (lo, hi) = if p.node_a <= p.node_b {
                    (p.node_a.as_str(), p.node_b.as_str())
                } else {
                    (p.node_b.as_str(), p.node_a.as_str())
                };
                synergy_map.entry((lo, hi)).or_insert(p.chain_synergy_index);
            }
        }

        // Precompute per-finding normalized features once in O(N) to avoid redundant trimming,
        // case-folding, and string scans inside the pairwise loop.
        let hosts: Vec<String> = items
            .iter()
            .map(|f| canonical_host_key(&f.target_url))
            .collect();
        let templates: Vec<String> = items
            .iter()
            .map(|f| normalize_endpoint_template(&f.target_url))
            .collect();
        let root_segs: Vec<&str> = templates
            .iter()
            .map(|t| t.trim_start_matches('/').split('/').next().unwrap_or(""))
            .collect();
        let cwes: Vec<Option<String>> = items
            .iter()
            .map(|f| normalize_opt_upper(f.cwe_id.as_deref()))
            .collect();
        let gateways: Vec<Option<String>> = items
            .iter()
            .map(|f| normalize_opt_lower(f.gateway_or_middleware.as_deref()))
            .collect();
        let min_cut_ancestors: Vec<Option<String>> = items
            .iter()
            .map(|f| normalize_opt_lower(f.min_cut_ancestor_id.as_deref()))
            .collect();
        let ironforge_sinks: Vec<Option<String>> = items
            .iter()
            .map(|f| normalize_opt_lower(f.ironforge_sink_id.as_deref()))
            .collect();
        let cves: Vec<Option<String>> = items
            .iter()
            .map(|f| normalize_opt_lower(f.cve_id.as_deref()))
            .collect();
        let resolvers: Vec<Option<String>> = items
            .iter()
            .map(|f| normalize_opt_lower(f.route_or_resolver_key.as_deref()))
            .collect();
        let issuers: Vec<Option<String>> = items
            .iter()
            .map(|f| normalize_opt_lower(f.oauth_issuer.as_deref()))
            .collect();
        let graph_nids: Vec<&str> = items
            .iter()
            .map(|f| f.graph_node_id.as_deref().unwrap_or(&f.finding_key))
            .collect();
        let item_shapley: Vec<f64> = graph_nids
            .iter()
            .map(|&nid| {
                shapley_map
                    .get(nid)
                    .copied()
                    .map_or(0.0, |v| sanitize_nonneg_f64(v, 0.0))
            })
            .collect();
        let item_in_min_cut: Vec<bool> = graph_nids
            .iter()
            .map(|&nid| min_cut_nodes.contains(nid))
            .collect();

        // Build weighted 5-signal causal equivalence graph using compact bitmasks (zero Vec allocs/edge).
        let mut edges: Vec<CausalPairEdge> = Vec::new();
        let mut adj: Vec<Vec<CausalAdjEdge>> = vec![Vec::new(); n];
        let has_synergies = !synergy_map.is_empty();

        for i in 0..n {
            for j in (i + 1)..n {
                let mut weight = 0.0_f64;
                let mut sig_mask = 0_u8;
                let mut pair_synergy = 0.0_f64;

                // Signal 1: Shared gateway/middleware or same host + shared non-root API prefix.
                let shared_gw = opt_norm_eq(gateways[i].as_deref(), gateways[j].as_deref());
                let same_nonempty_host = !hosts[i].is_empty() && hosts[i] == hosts[j];
                let shared_origin_prefix =
                    same_nonempty_host && !root_segs[i].is_empty() && root_segs[i] == root_segs[j];
                if shared_gw || shared_origin_prefix {
                    weight += if shared_gw { 0.35 } else { 0.20 };
                    sig_mask |= SIG_BIT_SHARED_GATEWAY;
                }

                // Signal 2: Shared Dinic min-cut ancestor / Ironforge sink / CVE prior.
                let shared_cut = opt_norm_eq(
                    min_cut_ancestors[i].as_deref(),
                    min_cut_ancestors[j].as_deref(),
                );
                let shared_sink =
                    opt_norm_eq(ironforge_sinks[i].as_deref(), ironforge_sinks[j].as_deref());
                let shared_cve = opt_norm_eq(cves[i].as_deref(), cves[j].as_deref());
                if shared_cut || shared_sink || shared_cve {
                    weight += 0.45;
                    sig_mask |= SIG_BIT_SHARED_CHOKE;
                }

                // Signal 3: Shared parameterized route template (strictly same host, relative-only
                // pair, or shared gateway/middleware), GraphQL resolver, or OAuth issuer.
                let same_host_or_gateway =
                    shared_gw || same_nonempty_host || (hosts[i].is_empty() && hosts[j].is_empty());
                let shared_template = same_host_or_gateway
                    && !templates[i].is_empty()
                    && templates[i] != "/"
                    && templates[i] == templates[j];
                let shared_resolver = opt_norm_eq(resolvers[i].as_deref(), resolvers[j].as_deref());
                let shared_issuer = opt_norm_eq(issuers[i].as_deref(), issuers[j].as_deref());
                if shared_template || shared_resolver || shared_issuer {
                    weight += 0.40;
                    sig_mask |= SIG_BIT_SHARED_ROUTE;
                }

                // Signal 4: Same CWE family + body SimHash Hamming <= 6.
                if let (Some(c_i), Some(c_j), Some(s_i), Some(s_j)) = (
                    cwes[i].as_deref(),
                    cwes[j].as_deref(),
                    items[i].body_simhash64,
                    items[j].body_simhash64,
                ) {
                    if c_i == c_j && hamming_distance(s_i, s_j) <= self.config.max_simhash_hamming {
                        weight += 0.35;
                        sig_mask |= SIG_BIT_SAME_CWE_BODY;
                    }
                }

                // Signal 5: Positive Grabisch-Roubens Shapley chain synergy I_ij^chain > tau (`O(1)` lookup).
                if has_synergies {
                    let nid_i = graph_nids[i];
                    let nid_j = graph_nids[j];
                    let key = if nid_i <= nid_j {
                        (nid_i, nid_j)
                    } else {
                        (nid_j, nid_i)
                    };
                    let syn = synergy_map.get(&key).copied().unwrap_or(0.0);
                    if syn > self.config.min_shapley_synergy {
                        pair_synergy = syn;
                        weight += 0.45;
                        sig_mask |= SIG_BIT_POSITIVE_SYNERGY;
                    }
                }

                if weight >= self.config.min_edge_weight && sig_mask != 0 {
                    edges.push(CausalPairEdge { weight, u: i, v: j });
                    adj[i].push(CausalAdjEdge {
                        dst: j,
                        weight,
                        sig_mask,
                        synergy: pair_synergy,
                    });
                    adj[j].push(CausalAdjEdge {
                        dst: i,
                        weight,
                        sig_mask,
                        synergy: pair_synergy,
                    });
                }
            }
        }

        // Deterministic size-constrained agglomerative union-find (highest weight edges first).
        edges.sort_by(|a, b| {
            b.weight
                .total_cmp(&a.weight)
                .then_with(|| items[a.u].finding_key.cmp(&items[b.u].finding_key))
                .then_with(|| items[a.v].finding_key.cmp(&items[b.v].finding_key))
        });

        let mut dsu = ConstrainedDsu::new(n);
        for e in &edges {
            dsu.try_union(e.u, e.v, self.config.max_cluster_size);
        }

        let mut comp_root = vec![0_usize; n];
        let mut components: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (idx, root_slot) in comp_root.iter_mut().enumerate() {
            let root = dsu.find(idx);
            *root_slot = root;
            components.entry(root).or_default().push(idx);
        }

        // Single-pass BFS per connected component + direct O(C + E_c) argmax utility selection.
        // Because `adj` is undirected and unweighted for reachability within each DSU component,
        // every vertex in a connected sub-component covers the exact same member set `sub_comp`
        // and its `direct_weight` is the sum of incident edge weights inside `sub_comp`.
        let mut visited = vec![false; n];
        let mut sub_comp_stamp = vec![0_usize; n];
        let mut cur_stamp = 0_usize;
        let mut queue = VecDeque::new();
        let mut sub_comp = Vec::new();
        let mut bundles = Vec::with_capacity(components.len());

        for (root, members) in components {
            for &seed in &members {
                if visited[seed] {
                    continue;
                }
                cur_stamp += 1;
                sub_comp.clear();
                queue.clear();
                visited[seed] = true;
                sub_comp_stamp[seed] = cur_stamp;
                sub_comp.push(seed);
                queue.push_back(seed);

                while let Some(u) = queue.pop_front() {
                    for edge in &adj[u] {
                        let v = edge.dst;
                        if comp_root[v] == root && !visited[v] {
                            visited[v] = true;
                            sub_comp_stamp[v] = cur_stamp;
                            sub_comp.push(v);
                            queue.push_back(v);
                        }
                    }
                }

                // Sort ascending to guarantee exact deterministic tie-breaking order across runs.
                sub_comp.sort_unstable();

                let mut best_primary = sub_comp[0];
                let mut best_score = f64::NEG_INFINITY;
                let covered_len = sub_comp.len();

                for &cand in &sub_comp {
                    let mut direct_weight = 0.0_f64;
                    for edge in &adj[cand] {
                        if sub_comp_stamp[edge.dst] == cur_stamp {
                            direct_weight += edge.weight;
                        }
                    }
                    let utility = primary_root_cause_utility_fast(
                        items[cand],
                        item_shapley[cand],
                        item_in_min_cut[cand],
                        direct_weight,
                        covered_len,
                    );
                    let better = utility > best_score + 1e-12
                        || ((utility - best_score).abs() <= 1e-12
                            && items[cand].finding_key < items[best_primary].finding_key);
                    if better {
                        best_score = utility;
                        best_primary = cand;
                    }
                }

                let mut bundle_sig_mask = 0_u8;
                let mut max_pair_synergy = 0.0_f64;
                for &u in &sub_comp {
                    for edge in &adj[u] {
                        if sub_comp_stamp[edge.dst] == cur_stamp {
                            bundle_sig_mask |= edge.sig_mask;
                            if edge.synergy > max_pair_synergy {
                                max_pair_synergy = edge.synergy;
                            }
                        }
                    }
                }

                let mut shapley_attributions = BTreeMap::new();
                let mut cluster_total_shapley = 0.0_f64;
                for &u in &sub_comp {
                    let f = items[u];
                    let clean_val = item_shapley[u];
                    shapley_attributions.insert(f.finding_key.clone(), clean_val);
                    cluster_total_shapley += clean_val;
                }

                let primary_key = items[best_primary].finding_key.clone();
                let mut subsumed: Vec<String> = sub_comp
                    .iter()
                    .copied()
                    .filter(|&idx| idx != best_primary)
                    .map(|idx| items[idx].finding_key.clone())
                    .collect();
                subsumed.sort();

                let mut all_keys = Vec::with_capacity(subsumed.len() + 1);
                all_keys.push(primary_key.clone());
                all_keys.extend(subsumed.iter().cloned());
                all_keys.sort();
                let id_material = format!(
                    "lodestone.rc_cluster/v1|{}|{}",
                    program_id,
                    all_keys.join(",")
                );
                let cluster_id = format!("rc_{}", &blake3_hex(id_material.as_bytes())[..20]);

                let prevented = subsumed.len();
                let causal_signals = decode_causal_signal_mask(bundle_sig_mask);
                let rationale = if prevented == 0 {
                    format!(
                        "Standalone root-cause disclosure candidate `{primary_key}` (no self-duplicate symptoms detected)."
                    )
                } else {
                    format!(
                        "Consolidated `{primary_key}` with {prevented} causally linked symptom(s) across {} causal signal(s) (total Shapley risk={cluster_total_shapley:.3}, max synergy={max_pair_synergy:.3}) to prevent {prevented} self-duplicate report(s).",
                        causal_signals.len()
                    )
                };

                bundles.push(ConsolidatedCvdBundlePlan {
                    cluster_id,
                    program_id: program_id.to_owned(),
                    primary_root_cause_finding_key: primary_key,
                    subsumed_symptom_keys: subsumed,
                    causal_signals,
                    shapley_attributions,
                    cluster_total_shapley_risk: cluster_total_shapley,
                    max_pair_synergy,
                    self_duplicate_reports_prevented: prevented,
                    rationale,
                    auto_submit_prohibited: SHAPLEY_CLUSTER_AUTO_SUBMIT_PROHIBITED,
                });
            }
        }

        bundles
    }
}

const SIG_BIT_SHARED_GATEWAY: u8 = 1 << 0;
const SIG_BIT_SHARED_CHOKE: u8 = 1 << 1;
const SIG_BIT_SHARED_ROUTE: u8 = 1 << 2;
const SIG_BIT_SAME_CWE_BODY: u8 = 1 << 3;
const SIG_BIT_POSITIVE_SYNERGY: u8 = 1 << 4;

fn decode_causal_signal_mask(mask: u8) -> Vec<CausalSignalKind> {
    let mut out = Vec::with_capacity(5);
    if (mask & SIG_BIT_SHARED_GATEWAY) != 0 {
        out.push(CausalSignalKind::SharedGatewayOrOrigin);
    }
    if (mask & SIG_BIT_SHARED_CHOKE) != 0 {
        out.push(CausalSignalKind::SharedChokePointOrSink);
    }
    if (mask & SIG_BIT_SHARED_ROUTE) != 0 {
        out.push(CausalSignalKind::SharedRouteResolverOrIssuer);
    }
    if (mask & SIG_BIT_SAME_CWE_BODY) != 0 {
        out.push(CausalSignalKind::SameCweAndSimilarBody);
    }
    if (mask & SIG_BIT_POSITIVE_SYNERGY) != 0 {
        out.push(CausalSignalKind::PositiveShapleySynergy);
    }
    out
}

struct CausalPairEdge {
    weight: f64,
    u: usize,
    v: usize,
}

#[derive(Clone, Copy)]
struct CausalAdjEdge {
    dst: usize,
    weight: f64,
    sig_mask: u8,
    synergy: f64,
}

struct ConstrainedDsu {
    parent: Vec<usize>,
    size: Vec<usize>,
}

impl ConstrainedDsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn try_union(&mut self, a: usize, b: usize, max_size: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return true;
        }
        if self.size[ra].saturating_add(self.size[rb]) > max_size {
            return false;
        }
        // Deterministically attach larger root under smaller root.
        let (keep, merge) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[merge] = keep;
        self.size[keep] += self.size[merge];
        true
    }
}

fn primary_root_cause_utility_fast(
    finding: &ClusterableFinding,
    phi: f64,
    in_min_cut: bool,
    direct_causal_weight: f64,
    covered_count: usize,
) -> f64 {
    let min_cut_bonus = if in_min_cut { 0.5 } else { 0.0 };
    let cvss_norm = finding
        .cvss_score
        .filter(|c| c.is_finite())
        .map_or_else(
            || severity_base_score(finding.severity),
            |c| f64::from(c) / 10.0,
        )
        .clamp(0.0, 1.0);
    let status_bonus = match finding.status {
        FindingStatus::Corroborated | FindingStatus::PendingHumanReview => 0.4,
        FindingStatus::DisputedNeedsHumanReview => 0.15,
        _ => 0.0,
    };
    (covered_count as f64) * 2.0
        + phi * 4.0
        + direct_causal_weight * 1.5
        + cvss_norm * 2.0
        + min_cut_bonus
        + status_bonus
}

const fn severity_base_score(sev: FindingSeverity) -> f64 {
    match sev {
        FindingSeverity::Critical => 0.95,
        FindingSeverity::High => 0.75,
        FindingSeverity::Medium => 0.50,
        FindingSeverity::Low => 0.25,
        FindingSeverity::Info => 0.10,
    }
}

fn normalize_opt_lower(raw: Option<&str>) -> Option<String> {
    raw.map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
}

fn normalize_opt_upper(raw: Option<&str>) -> Option<String> {
    raw.map(|s| s.trim().to_ascii_uppercase())
        .filter(|s| !s.is_empty())
}

fn opt_norm_eq(a: Option<&str>, b: Option<&str>) -> bool {
    matches!((a, b), (Some(x), Some(y)) if x == y)
}

fn sanitize_nonneg_f64(v: f64, fallback: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        fallback.max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use lodestone_core::{GraphEdge, GraphNode, Platform};
    use proptest::prelude::*;

    use super::*;
    use crate::chains::{deterministic_node_id, CapabilityTag, GraphLayer};

    fn make_serial_chain_graph(prog: &str, p_ab: f64, p_bc: f64) -> (ChainGraph, Vec<String>) {
        let mut g = ChainGraph::new();
        let a = deterministic_node_id(prog, "finding", "node_a");
        let b = deterministic_node_id(prog, "url", "node_b");
        let c = deterministic_node_id(prog, "sast_sink", "node_c");
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: a.clone(),
                program_id: prog.into(),
                kind: "finding".into(),
                canonical_key: "node_a".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::ExposedSourcemap],
        ));
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: b.clone(),
                program_id: prog.into(),
                kind: "url".into(),
                canonical_key: "node_b".into(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: "{}".into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::DirectServicePort],
        ));
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: c.clone(),
                program_id: prog.into(),
                kind: "sast_sink".into(),
                canonical_key: "node_c".into(),
                scope_distance: 0,
                hop_depth: 2,
                metadata_json: "{}".into(),
            },
            GraphLayer::IronforgeSast,
            &[CapabilityTag::AuthzDriftSink],
        ));
        assert!(g.add_edge_with_probability(
            GraphEdge {
                src_node_id: a.clone(),
                dst_node_id: b.clone(),
                relation: "EMITS_JS".into(),
                weight_millis: 50,
            },
            p_ab,
        ));
        assert!(g.add_edge_with_probability(
            GraphEdge {
                src_node_id: b.clone(),
                dst_node_id: c.clone(),
                relation: "MAPS_TO_REPO".into(),
                weight_millis: 50,
            },
            p_bc,
        ));
        (g, vec![a, b, c])
    }

    #[test]
    fn exact_shapley_on_serial_chain_satisfies_efficiency_symmetry_and_positive_synergy() {
        let prog = "h1:serial";
        let (g, ids) = make_serial_chain_graph(prog, 0.80, 0.75);
        let attr = ShapleyChainAttributor::new();
        let report = attr.attribute_graph(&g, prog);

        assert_eq!(report.method, ShapleyMethod::ExactGrayCode);
        assert_eq!(report.player_count, 3);
        let expected_risk = 0.80 * 0.75; // 0.60
        assert!((report.baseline_sink_risk - expected_risk).abs() < 1e-12);
        assert!((report.grand_coalition_value - expected_risk).abs() < 1e-12);
        // Efficiency axiom to 1e-12.
        assert!(report.efficiency_error < 1e-12);
        // Symmetry axiom: all 3 serial links are symmetrically necessary -> each gets risk / 3!
        for id in &ids {
            let phi = report.shapley_for(id).expect("player attributed");
            assert!(
                (phi - expected_risk / 3.0).abs() < 1e-12,
                "serial chain node {id} should get equal Shapley {}, got {phi}",
                expected_risk / 3.0
            );
        }
        // Grabisch-Roubens attack-chain synergy MUST be strictly positive for every serial pair!
        assert_eq!(report.pair_interactions.len(), 3);
        for inter in &report.pair_interactions {
            assert!(
                inter.chain_synergy_index > 0.0 && inter.certifies_super_additive_chain,
                "serial chain pair ({}, {}) must have positive Grabisch-Roubens synergy, got {}",
                inter.node_a,
                inter.node_b,
                inter.chain_synergy_index
            );
            assert!(
                (inter.chain_synergy_index - expected_risk / 2.0).abs() < 1e-12,
                "exact 3-link serial pair synergy should be risk/2 = {}, got {}",
                expected_risk / 2.0,
                inter.chain_synergy_index
            );
        }
    }

    #[test]
    fn exact_shapley_on_parallel_paths_fixes_loo_under_attribution_and_detects_dummy_player() {
        let prog = "h1:parallel";
        let mut g = ChainGraph::new();
        let e1 = deterministic_node_id(prog, "finding", "e1");
        let e2 = deterministic_node_id(prog, "finding", "e2");
        let dummy = deterministic_node_id(prog, "finding", "dummy");
        let sink = deterministic_node_id(prog, "sast_sink", "sink");

        for (id, k) in [(&e1, "e1"), (&e2, "e2"), (&dummy, "dummy")] {
            assert!(g.add_node_with_capabilities(
                GraphNode {
                    node_id: id.clone(),
                    program_id: prog.into(),
                    kind: "finding".into(),
                    canonical_key: k.into(),
                    scope_distance: 0,
                    hop_depth: 0,
                    metadata_json: "{}".into(),
                },
                GraphLayer::ExternalAsm,
                &[CapabilityTag::ExposedSourcemap],
            ));
        }
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: sink.clone(),
                program_id: prog.into(),
                kind: "sast_sink".into(),
                canonical_key: "sink".into(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: "{}".into(),
            },
            GraphLayer::IronforgeSast,
            &[CapabilityTag::AuthzDriftSink],
        ));
        // Two symmetric parallel entry edges e1 -> sink and e2 -> sink (p = 0.8 each); dummy unconnected.
        for src in [&e1, &e2] {
            assert!(g.add_edge_with_probability(
                GraphEdge {
                    src_node_id: src.clone(),
                    dst_node_id: sink.clone(),
                    relation: "MAPS_TO_REPO".into(),
                    weight_millis: 50,
                },
                0.80,
            ));
        }

        let attr = ShapleyChainAttributor::new();
        let report = attr.attribute_graph_players(
            &g,
            prog,
            &[e1.clone(), e2.clone(), dummy.clone(), sink.clone()],
        );

        // Dummy player MUST receive exactly 0.0!
        assert_eq!(report.shapley_for(&dummy), Some(0.0));
        // Symmetric parallel entries e1 and e2 MUST receive identical positive Shapley values!
        let phi_e1 = report.shapley_for(&e1).expect("e1");
        let phi_e2 = report.shapley_for(&e2).expect("e2");
        assert!((phi_e1 - phi_e2).abs() < 1e-12);
        assert!(phi_e1 > 0.0);
        // Parallel redundancy exhibits negative attack-chain synergy (sub-additive attack,
        // super-additive remediation).
        let syn_e1_e2 = report.chain_synergy_between(&e1, &e2);
        assert!(
            syn_e1_e2 < 0.0,
            "parallel redundant entries must have negative attack synergy, got {syn_e1_e2}"
        );
        // Efficiency holds to 1e-12.
        assert!(report.efficiency_error < 1e-12);
    }

    #[test]
    fn antithetic_monte_carlo_for_large_graph_is_deterministic_efficient_and_fast() {
        let prog = "h1:large16";
        let mut g = ChainGraph::new();
        let sink = deterministic_node_id(prog, "sast_sink", "sink");
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: sink.clone(),
                program_id: prog.into(),
                kind: "sast_sink".into(),
                canonical_key: "sink".into(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: "{}".into(),
            },
            GraphLayer::IronforgeSast,
            &[CapabilityTag::AuthzDriftSink],
        ));
        for i in 0..15 {
            let e = deterministic_node_id(prog, "finding", &format!("entry_{i}"));
            assert!(g.add_node_with_capabilities(
                GraphNode {
                    node_id: e.clone(),
                    program_id: prog.into(),
                    kind: "finding".into(),
                    canonical_key: format!("entry_{i}"),
                    scope_distance: 0,
                    hop_depth: 0,
                    metadata_json: "{}".into(),
                },
                GraphLayer::ExternalAsm,
                &[CapabilityTag::ExposedSourcemap],
            ));
            assert!(g.add_edge_with_probability(
                GraphEdge {
                    src_node_id: e,
                    dst_node_id: sink.clone(),
                    relation: "MAPS_TO_REPO".into(),
                    weight_millis: 50,
                },
                0.35,
            ));
        }

        let attr = ShapleyChainAttributor::new();
        let t0 = Instant::now();
        let rep1 = attr.attribute_graph(&g, prog);
        let elapsed = t0.elapsed();
        let rep2 = attr.attribute_graph(&g, prog);

        assert_eq!(rep1.method, ShapleyMethod::AntitheticMonteCarlo);
        assert_eq!(rep1.player_count, 16);
        assert_eq!(
            rep1, rep2,
            "BLAKE3-seeded SplitMix64 MC must be deterministic"
        );
        assert!(
            rep1.efficiency_error < 1e-9,
            "MC Shapley must preserve efficiency, got err={}",
            rep1.efficiency_error
        );
        // Sink dominates all 15 parallel entries because removing the sink eliminates 100% risk.
        assert_eq!(rep1.attributions[0].node_id, sink);
        assert!(rep1.attributions[0].shapley_value > rep1.attributions[1].shapley_value);
        let budget_ms: u128 = if cfg!(not(debug_assertions)) {
            200
        } else {
            2_500
        };
        assert!(
            elapsed.as_millis() < budget_ms,
            "16-node antithetic MC should be fast (< {budget_ms} ms), took {elapsed:?}"
        );
    }

    #[test]
    fn root_cause_clusterer_consolidates_5_signals_prevents_self_duplicates_and_isolates_programs()
    {
        let prog_a = "h1:acme";
        let prog_b = "h1:other";
        let (g, ids) = make_serial_chain_graph(prog_a, 0.85, 0.80);
        let shapley = ShapleyChainAttributor::new().attribute_graph(&g, prog_a);
        let cut_plan = ChokePointMinCutAnalyzer::new().analyze(&g, prog_a);

        // 3 findings in prog_a sharing causal chain synergy + Ironforge sink + SimHash.
        let mut f1 = ClusterableFinding::from_finding(&Finding {
            finding_key: "fk_root_authz".into(),
            program_id: prog_a.into(),
            platform: Platform::HackerOne,
            target_url: "https://api.acme.test/v2/admin/export".into(),
            rule_id: "authz_drift".into(),
            matcher_name: "m1".into(),
            title: "Missing AuthZ guard in admin export sink".into(),
            severity: FindingSeverity::Critical,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-862".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(9.1),
            redacted_evidence: "verified".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 100,
            last_seen_unix: 110,
        });
        f1.graph_node_id = Some(ids[2].clone());
        f1.ironforge_sink_id = Some("ironforge:sink-42".into());
        f1.body_simhash64 = Some(0x1111_2222_3333_4444);

        let mut f2 = f1.clone();
        f2.finding_key = "fk_symptom_sourcemap".into();
        f2.target_url = "https://api.acme.test/static/app.js.map".into();
        f2.severity = FindingSeverity::Medium;
        f2.cvss_score = Some(5.3);
        f2.graph_node_id = Some(ids[0].clone());
        f2.ironforge_sink_id = None; // Linked via Signal 5 (positive Shapley synergy)!
        f2.body_simhash64 = Some(0xAAAA_BBBB_CCCC_DDDD);

        let mut f3 = f1.clone();
        f3.finding_key = "fk_symptom_sibling_route".into();
        f3.target_url = "https://api.acme.test/v2/admin/users/99".into();
        f3.severity = FindingSeverity::High;
        f3.cvss_score = Some(7.5);
        f3.graph_node_id = None;
        f3.ironforge_sink_id = Some("ironforge:sink-42".into()); // Linked via Signal 2 + Signal 4!
        f3.body_simhash64 = Some(0x1111_2222_3333_4445); // Hamming 1 <= 6

        // Unrelated finding on prog_a (different host, CWE, no shared sink/synergy).
        let mut f4 = f1.clone();
        f4.finding_key = "fk_distinct_xss".into();
        f4.target_url = "https://blog.acme.test/search".into();
        f4.severity = FindingSeverity::Medium;
        f4.cwe_id = Some("CWE-79".into());
        f4.cvss_score = Some(6.1);
        f4.graph_node_id = None;
        f4.ironforge_sink_id = None;
        f4.body_simhash64 = Some(0xFFFF_0000_FFFF_0000);

        // Identical sink/URL on a DIFFERENT program prog_b MUST NEVER cluster with prog_a!
        let mut f5_other_prog = f1.clone();
        f5_other_prog.finding_key = "fk_other_prog".into();
        f5_other_prog.program_id = prog_b.into();

        let clusterer = RootCauseClusterer::new();
        let report_a = clusterer.cluster(
            &[
                f3.clone(),
                f4.clone(),
                f1.clone(),
                f5_other_prog.clone(),
                f2.clone(),
            ],
            Some(&shapley),
            Some(&cut_plan),
        );
        // Deterministic regardless of input permutation!
        let report_b = clusterer.cluster(
            &[f1, f2, f3, f4, f5_other_prog],
            Some(&shapley),
            Some(&cut_plan),
        );
        assert_eq!(report_a, report_b);

        assert!(report_a.auto_submit_prohibited);
        assert_eq!(report_a.input_finding_count, 5);
        // Expected 3 bundles: {f1, f2, f3} in prog_a + {f4} in prog_a + {f5} in prog_b.
        assert_eq!(report_a.consolidated_bundle_count, 3);
        assert_eq!(report_a.total_self_duplicate_reports_prevented, 2);

        let consolidated = report_a
            .bundles
            .iter()
            .find(|b| b.self_duplicate_reports_prevented == 2)
            .expect("3-finding root-cause bundle");
        assert_eq!(consolidated.program_id, prog_a);
        assert_eq!(consolidated.primary_root_cause_finding_key, "fk_root_authz");
        assert_eq!(
            consolidated.subsumed_symptom_keys,
            vec![
                "fk_symptom_sibling_route".to_owned(),
                "fk_symptom_sourcemap".to_owned(),
            ]
        );
        assert!(consolidated
            .causal_signals
            .contains(&CausalSignalKind::SharedChokePointOrSink));
        assert!(consolidated
            .causal_signals
            .contains(&CausalSignalKind::PositiveShapleySynergy));
        assert!(consolidated.auto_submit_prohibited);

        // Strict cross-program isolation: `h1:other`'s bundle MUST receive 0.0 Shapley risk and
        // zero synergy from `h1:acme`'s Shapley report even though `f5_other_prog` carried the
        // same `graph_node_id`!
        let other_bundle = report_a
            .bundles
            .iter()
            .find(|b| b.program_id == prog_b)
            .expect("h1:other bundle present");
        assert_eq!(other_bundle.cluster_total_shapley_risk, 0.0);
        assert_eq!(
            other_bundle.shapley_attributions.get("fk_other_prog"),
            Some(&0.0)
        );
        assert_eq!(other_bundle.max_pair_synergy, 0.0);
    }

    #[test]
    fn bounce219_regressions_cross_program_isolation_cross_host_login_and_mc_n_minus_2_stratum() {
        // 1. Cross-program Shapley & min-cut isolation: two findings in `h1:other` referencing
        //    `h1:acme`'s synergistic graph_node_ids MUST NOT cluster via `h1:acme`'s synergy!
        let prog_a = "h1:acme";
        let prog_b = "h1:other";
        let (g_a, ids_a) = make_serial_chain_graph(prog_a, 0.85, 0.80);
        let shapley_a = ShapleyChainAttributor::new().attribute_graph(&g_a, prog_a);
        let cut_a = ChokePointMinCutAnalyzer::new().analyze(&g_a, prog_a);

        let mk_other = |key: &str, url: &str, node_id: &str| ClusterableFinding {
            finding_key: key.into(),
            program_id: prog_b.into(),
            target_url: url.into(),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-79".into()),
            cve_id: None,
            cvss_score: Some(7.0),
            graph_node_id: Some(node_id.into()),
            gateway_or_middleware: None,
            min_cut_ancestor_id: None,
            ironforge_sink_id: None,
            route_or_resolver_key: None,
            oauth_issuer: None,
            body_simhash64: None,
        };
        let other_1 = mk_other("fk_b1", "https://alpha.other.test/a", &ids_a[0]);
        let other_2 = mk_other("fk_b2", "https://beta.other.test/b", &ids_a[2]);
        let iso_rep =
            RootCauseClusterer::new().cluster(&[other_1, other_2], Some(&shapley_a), Some(&cut_a));
        assert_eq!(
            iso_rep.consolidated_bundle_count, 2,
            "Program A Shapley synergy must NEVER merge Program B findings"
        );
        for b in &iso_rep.bundles {
            assert_eq!(b.cluster_total_shapley_risk, 0.0);
            assert_eq!(b.max_pair_synergy, 0.0);
        }

        // 2. Unrelated cross-host `/login` findings (different hosts, different CWEs, no shared
        //    gateway/resolver/issuer) MUST stay separate bundles!
        let cross_host_xss = ClusterableFinding {
            finding_key: "fk_blog_login_xss".into(),
            program_id: prog_a.into(),
            target_url: "https://blog.acme.test/login".into(),
            severity: FindingSeverity::Medium,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-79".into()),
            cve_id: None,
            cvss_score: Some(6.1),
            graph_node_id: None,
            gateway_or_middleware: None,
            min_cut_ancestor_id: None,
            ironforge_sink_id: None,
            route_or_resolver_key: None,
            oauth_issuer: None,
            body_simhash64: None,
        };
        let cross_host_sqli = ClusterableFinding {
            finding_key: "fk_billing_login_sqli".into(),
            program_id: prog_a.into(),
            target_url: "https://billing.acme.test/login".into(),
            severity: FindingSeverity::Critical,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-89".into()),
            cve_id: None,
            cvss_score: Some(9.8),
            graph_node_id: None,
            gateway_or_middleware: None,
            min_cut_ancestor_id: None,
            ironforge_sink_id: None,
            route_or_resolver_key: None,
            oauth_issuer: None,
            body_simhash64: None,
        };
        let sep_rep =
            RootCauseClusterer::new().cluster(&[cross_host_xss, cross_host_sqli], None, None);
        assert_eq!(
            sep_rep.consolidated_bundle_count, 2,
            "unrelated cross-host /login findings must NOT collapse into one bundle"
        );
        assert_eq!(sep_rep.total_self_duplicate_reports_prevented, 0);

        // 3. 15-player parallel-OR game (`v_rem(S) == 1.0` iff all 15 players are remediated):
        //    discrete 2nd difference is non-zero ONLY at stratum `|S| = 13 = n - 2` (exact
        //    `I_ij^chain = -1/14`). Gap-free binned stratified MC MUST detect non-zero negative
        //    chain synergy instead of systematically skipping `s = n - 2`!
        let players15: Vec<String> = (0..15).map(|i| format!("n{i:02}")).collect();
        let rep15 = ShapleyChainAttributor::new().attribute_value_function(
            "parallel_or_15",
            &players15,
            |coalition| {
                if coalition.iter().all(|&in_s| in_s) {
                    1.0
                } else {
                    0.0
                }
            },
        );
        assert_eq!(rep15.method, ShapleyMethod::AntitheticMonteCarlo);
        assert!(rep15.efficiency_error < 1e-9);
        let neg_pairs = rep15
            .pair_interactions
            .iter()
            .filter(|p| p.chain_synergy_index < 0.0)
            .count();
        assert!(
            neg_pairs > 0,
            "15-player MC must sample s = n - 2 stratum and detect negative parallel interaction"
        );
    }

    #[test]
    fn shapley_handles_empty_cyclic_nan_and_synthetic_org_hub_graphs_safely() {
        let attr = ShapleyChainAttributor::new();

        // 1. Empty graph / empty players -> TrivialZero.
        let empty_graph = ChainGraph::new();
        let empty_rep = attr.attribute_graph(&empty_graph, "h1:none");
        assert_eq!(empty_rep.method, ShapleyMethod::TrivialZero);
        assert_eq!(empty_rep.player_count, 0);
        assert_eq!(empty_rep.efficiency_error, 0.0);

        // 2. NaN/Inf value function is sanitized to finite 0.0 cleanly (zero panics).
        let players = vec!["p0".to_owned(), "p1".to_owned()];
        let nan_rep = attr.attribute_value_function("nan_game", &players, |_| f64::NAN);
        assert!(nan_rep.shapley_sum.is_finite());
        assert_eq!(nan_rep.shapley_sum, 0.0);

        // 3. Synthetic org-hub graph (built via `ingest_finding` -> uses live
        //    BayesianRiskPropagator fallback) satisfies Efficiency and positive serial synergy!
        let prog = "h1:orghub";
        let mut hub_graph = ChainGraph::new();
        hub_graph.ingest_finding(&Finding {
            finding_key: "fk_redirect".into(),
            program_id: prog.into(),
            platform: Platform::HackerOne,
            target_url: "https://login.acme.test/next".into(),
            rule_id: "open_redirect".into(),
            matcher_name: "m".into(),
            title: "Open redirect".into(),
            severity: FindingSeverity::Medium,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-601".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(5.4),
            redacted_evidence: "ok".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 100,
            last_seen_unix: 100,
        });
        hub_graph.ingest_finding(&Finding {
            finding_key: "fk_oauth".into(),
            program_id: prog.into(),
            platform: Platform::HackerOne,
            target_url: "https://auth.acme.test/oauth/callback".into(),
            rule_id: "oauth_redirect_uri_bypass".into(),
            matcher_name: "m".into(),
            title: "Weak OAuth redirect_uri validation".into(),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-287".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(7.5),
            redacted_evidence: "ok".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 100,
            last_seen_unix: 100,
        });

        let hub_rep = attr.attribute_graph(&hub_graph, prog);
        assert_eq!(hub_rep.method, ShapleyMethod::ExactGrayCode);
        assert_eq!(hub_rep.player_count, 2);
        assert!(hub_rep.baseline_sink_risk > 0.0);
        assert!(hub_rep.efficiency_error < 1e-12);
        assert_eq!(hub_rep.pair_interactions.len(), 1);
        assert!(
            hub_rep.pair_interactions[0].chain_synergy_index > 0.0,
            "2-finding org-hub serial chain must certify positive Grabisch-Roubens synergy"
        );

        // 4. Empty clusterer input returns clean empty report with auto_submit_prohibited = true.
        let empty_cluster = RootCauseClusterer::new().cluster(&[], None, None);
        assert_eq!(empty_cluster.input_finding_count, 0);
        assert_eq!(empty_cluster.consolidated_bundle_count, 0);
        assert!(empty_cluster.auto_submit_prohibited);

        // 5. `max_cluster_size = 2` strictly enforces cluster size ceiling + survives multibyte UTF-8.
        let mk_utf8 = |k: &str| ClusterableFinding {
            finding_key: k.into(),
            program_id: "h1:utf8".into(),
            target_url: format!("https://straße.example/v1/€€€/{k}"),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-639".into()),
            cve_id: Some("CVE-2026-0001".into()),
            cvss_score: Some(f32::NAN),
            graph_node_id: None,
            gateway_or_middleware: Some("edge-gw".into()),
            min_cut_ancestor_id: None,
            ironforge_sink_id: None,
            route_or_resolver_key: None,
            oauth_issuer: None,
            body_simhash64: Some(0x1234),
        };
        let capped = RootCauseClusterer::with_config(RootCauseClusterConfig {
            max_cluster_size: 2,
            ..RootCauseClusterConfig::default()
        })
        .cluster(
            &[mk_utf8("k1"), mk_utf8("k2"), mk_utf8("k3"), mk_utf8("k4")],
            None,
            None,
        );
        assert_eq!(capped.input_finding_count, 4);
        assert!(capped
            .bundles
            .iter()
            .all(|b| b.subsumed_symptom_keys.len() < 2));
    }

    #[test]
    fn direct_compact_shapley_matches_bayesian_propagator_on_real_ingest_finding_graphs() {
        use crate::chains::BayesianRiskPropagator;

        let prog = "h1:real-ingest";
        let mut g = ChainGraph::new();
        // Build a realistic ingest_finding() graph (with org_boundary synthetic hubs and
        // host -> url -> finding -> host cycles where export_oam() is non-compliant!).
        let specs = [
            (
                "fk_leak_1",
                "https://app1.acme.test/api/users",
                "info_leak_rule",
                "Info leak exposing internal UUIDs",
                Some("CWE-200"),
            ),
            (
                "fk_bola_1",
                "https://api.acme.test/api/orders/123",
                "bola_rule",
                "BOLA cross-tenant order read",
                Some("CWE-639"),
            ),
            (
                "fk_redir_1",
                "https://auth.acme.test/login",
                "open_redirect_rule",
                "Open redirect on auth domain",
                Some("CWE-601"),
            ),
            (
                "fk_oauth_1",
                "https://sso.acme.test/oauth/callback",
                "oauth_redirect_rule",
                "OAuth redirect_uri bypass",
                Some("CWE-601"),
            ),
        ];
        for (idx, (key, url, rule, title, cwe)) in specs.iter().enumerate() {
            let f = Finding {
                finding_key: (*key).into(),
                program_id: prog.into(),
                platform: Platform::HackerOne,
                target_url: (*url).into(),
                rule_id: (*rule).into(),
                matcher_name: "m1".into(),
                title: (*title).into(),
                severity: FindingSeverity::High,
                status: FindingStatus::Corroborated,
                cwe_id: cwe.map(str::to_owned),
                cve_id: None,
                cvss_vector: None,
                cvss_score: Some(7.5),
                redacted_evidence: (*title).into(),
                oracle_receipt: None,
                duplicate_risk: None,
                first_seen_unix: 1_700_000_000 + idx as i64,
                last_seen_unix: 1_700_000_000 + idx as i64,
            };
            g.ingest_finding(&f);
        }

        // Verify this real ingest_finding() graph would have failed the legacy OAM-isomorphism
        // check (`try_from_oam`) due to synthetic org hubs / excluded hub relations.
        let oam = g.export_oam(prog);
        assert!(
            !oam.schema_compliant
                || oam.entities.len() != g.node_count()
                || oam.relations.len() != g.edge_count(),
            "expected ingest_finding() graph to diverge from OAM export"
        );

        let attr = ShapleyChainAttributor::new();
        let fast_report = attr.attribute_graph(&g, prog);
        assert_eq!(fast_report.method, ShapleyMethod::ExactGrayCode);
        assert!(fast_report.baseline_sink_risk > 0.0);
        assert!(fast_report.efficiency_error < 1e-12);

        // Compare against reference BayesianRiskPropagator::propagate_excluding_nodes on the
        // exact same players!
        let prop = BayesianRiskPropagator::new();
        let base_ref = prop.propagate(&g, prog);
        assert!(
            (fast_report.baseline_sink_risk - base_ref.aggregate_sink_risk).abs() < 1e-12,
            "baseline parity mismatch: {} vs {}",
            fast_report.baseline_sink_risk,
            base_ref.aggregate_sink_risk
        );

        let mut players: Vec<String> = fast_report
            .attributions
            .iter()
            .map(|a| a.node_id.clone())
            .collect();
        players.sort();
        let ref_report = attr.attribute_value_function(prog, &players, |coalition| {
            let mut excl = BTreeSet::new();
            for (idx, &in_s) in coalition.iter().enumerate() {
                if in_s {
                    excl.insert(players[idx].clone());
                }
            }
            let cf = prop.propagate_excluding_nodes(&g, prog, &excl);
            (base_ref.aggregate_sink_risk - cf.aggregate_sink_risk).max(0.0)
        });

        for pid in &players {
            let fast_phi = fast_report.shapley_for(pid).expect("fast phi");
            let ref_phi = ref_report.shapley_for(pid).expect("ref phi");
            assert!(
                (fast_phi - ref_phi).abs() < 1e-8,
                "player {pid} Shapley mismatch: fast={fast_phi}, ref={ref_phi}"
            );
        }
    }

    #[test]
    fn shapley_exact_parity_on_cyclic_n13_ingest_finding_graph_with_org_hubs() {
        use crate::chains::BayesianRiskPropagator;

        let prog = "h1:cyclic-n13-hubs";
        let mut g = ChainGraph::new();

        // Ingest 13 realistic findings on the same org boundary (`acme.test`) — deliberately
        // mixing sink-before-entry order, multiple complementary capability pairs
        // (`InfoLeakIdentifier -> BolaIdorRead`, `OpenRedirect -> OAuthRedirectBypass`), and
        // shared hosts so `SAME_ORG_BOUNDARY` hubs AND `host -> url -> finding -> host` 3-cycles
        // coexist across all 13 remediable players!
        let templates = [
            ("bola_rule", "BOLA cross-tenant read", "CWE-639"),
            ("info_leak_rule", "UUID info leak", "CWE-200"),
            (
                "oauth_redirect_rule",
                "OAuth redirect_uri bypass",
                "CWE-601",
            ),
            ("open_redirect_rule", "Open redirect", "CWE-601"),
        ];
        for i in 0..13 {
            let (rule, title, cwe) = templates[i % templates.len()];
            let f = Finding {
                finding_key: format!("fk_n13_{i:02}"),
                program_id: prog.into(),
                platform: Platform::HackerOne,
                target_url: format!("https://svc-{}.acme.test/api/v1/r{i}", i % 9),
                rule_id: format!("{rule}_{i}"),
                matcher_name: "m1".into(),
                title: format!("{title} #{i}"),
                severity: if i % 3 == 0 {
                    FindingSeverity::Critical
                } else {
                    FindingSeverity::High
                },
                status: FindingStatus::Corroborated,
                cwe_id: Some(cwe.into()),
                cve_id: None,
                cvss_vector: None,
                cvss_score: Some(8.1),
                redacted_evidence: title.into(),
                oracle_receipt: None,
                duplicate_risk: None,
                first_seen_unix: 1_700_000_000 + i as i64,
                last_seen_unix: 1_700_000_000 + i as i64,
            };
            g.ingest_finding(&f);
        }

        let attr = ShapleyChainAttributor::new();
        let t0 = Instant::now();
        let rep = attr.attribute_graph(&g, prog);
        let elapsed = t0.elapsed();
        let rep2 = attr.attribute_graph(&g, prog);

        assert_eq!(
            rep, rep2,
            "cyclic Shapley attribution must be deterministic"
        );
        assert_eq!(rep.player_count, 13);
        assert_eq!(rep.method, ShapleyMethod::AntitheticMonteCarlo);
        assert!(rep.baseline_sink_risk > 0.0);
        assert!(
            rep.efficiency_error < 1e-9,
            "efficiency error too high: {}",
            rep.efficiency_error
        );

        let prop = BayesianRiskPropagator::new();
        let ref_base = prop.propagate(&g, prog);
        assert!(!ref_base.is_acyclic, "graph must be genuinely cyclic");
        assert!(
            (rep.baseline_sink_risk - ref_base.aggregate_sink_risk).abs() < 1e-12,
            "baseline mismatch: fast={}, ref={}",
            rep.baseline_sink_risk,
            ref_base.aggregate_sink_risk
        );

        for a in &rep.attributions {
            let mut excl = BTreeSet::new();
            excl.insert(a.node_id.clone());
            let cf = prop.propagate_excluding_nodes(&g, prog, &excl);
            let expected_loo = (ref_base.aggregate_sink_risk - cf.aggregate_sink_risk).max(0.0);
            assert!(
                (a.leave_one_out_drop - expected_loo).abs() < 1e-10,
                "LOO mismatch for {}: fast={}, ref={expected_loo}",
                a.node_id,
                a.leave_one_out_drop
            );
        }

        let budget_ms: u128 = if cfg!(not(debug_assertions)) {
            25
        } else {
            2_500
        };
        assert!(
            elapsed.as_millis() < budget_ms,
            "N=13 cyclic ingest_finding Shapley took {elapsed:?} (budget < {budget_ms} ms)"
        );
    }

    #[test]
    fn root_cause_clusterer_scales_cleanly_at_large_component_sizes_with_indexed_shapley() {
        let prog = "h1:scale-cluster";
        let mut findings = Vec::with_capacity(200);
        let mut attrs = Vec::with_capacity(200);
        let mut pairs = Vec::with_capacity(199);

        for i in 0..200 {
            let key = format!("fk_{i:04}");
            let nid = format!("node_{i:04}");
            findings.push(ClusterableFinding {
                finding_key: key,
                program_id: prog.into(),
                target_url: format!("https://api.acme.test/v1/grp{}/items/{i}", i / 20),
                severity: FindingSeverity::High,
                status: FindingStatus::Corroborated,
                cwe_id: Some("CWE-639".into()),
                cve_id: None,
                cvss_score: Some(7.5),
                graph_node_id: Some(nid.clone()),
                gateway_or_middleware: Some(format!("gw_{}", i / 20)),
                min_cut_ancestor_id: None,
                ironforge_sink_id: None,
                route_or_resolver_key: None,
                oauth_issuer: None,
                body_simhash64: Some(0xABCD_0000_0000_0001_u64),
            });
            attrs.push(NodeShapleyAttribution {
                node_id: nid.clone(),
                canonical_key: nid.clone(),
                shapley_value: if i % 20 == 0 { 0.4 } else { 0.05 },
                normalized_share: 0.01,
                ci95_half_width: 0.0,
                leave_one_out_drop: 0.05,
            });
            if i > 0 && i / 20 == (i - 1) / 20 {
                pairs.push(ShapleyPairInteraction {
                    node_a: format!("node_{:04}", i - 1),
                    node_b: nid,
                    chain_synergy_index: 0.12,
                    remediation_interaction_index: -0.12,
                    certifies_super_additive_chain: true,
                });
            }
        }

        let shapley = ShapleyAttributionReport {
            program_id: prog.into(),
            method: ShapleyMethod::AntitheticMonteCarlo,
            player_count: 200,
            coalition_evals: 1000,
            baseline_sink_risk: 10.0,
            grand_coalition_value: 10.0,
            shapley_sum: 10.0,
            efficiency_error: 0.0,
            attributions: attrs,
            pair_interactions: pairs,
        };

        let start = Instant::now();
        let report = RootCauseClusterer::new().cluster(&findings, Some(&shapley), None);
        let elapsed = start.elapsed();

        assert_eq!(report.input_finding_count, 200);
        assert_eq!(report.consolidated_bundle_count, 10);
        assert_eq!(report.total_self_duplicate_reports_prevented, 190);
        for b in &report.bundles {
            assert!(b
                .causal_signals
                .contains(&CausalSignalKind::PositiveShapleySynergy));
            assert!(
                b.primary_root_cause_finding_key.ends_with("00")
                    || b.primary_root_cause_finding_key.ends_with("20")
                    || b.primary_root_cause_finding_key.ends_with("40")
                    || b.primary_root_cause_finding_key.ends_with("60")
                    || b.primary_root_cause_finding_key.ends_with("80")
            );
        }
        assert!(
            elapsed.as_secs_f64() < 5.0,
            "RootCauseClusterer took too long: {elapsed:?}"
        );
    }

    proptest! {
        #[test]
        fn proptest_exact_shapley_satisfies_efficiency_symmetry_dummy_and_additivity(
            // 4-player cooperative game defined by arbitrary bounded weights over subsets (16 values)
            raw_v in prop::collection::vec(-50.0_f64..50.0_f64, 16..=16),
            raw_u in prop::collection::vec(-50.0_f64..50.0_f64, 16..=16),
        ) {
            let players: Vec<String> = (0..4).map(|i| format!("p{i}")).collect();
            let mask_of = |c: &[bool]| -> usize {
                c.iter().enumerate().fold(0_usize, |acc, (i, &b)| if b { acc | (1 << i) } else { acc })
            };

            let attr = ShapleyChainAttributor::new();
            let rep_v = attr.attribute_value_function("prop_v", &players, |c| raw_v[mask_of(c)]);
            let rep_u = attr.attribute_value_function("prop_u", &players, |c| raw_u[mask_of(c)]);
            let rep_sum = attr.attribute_value_function("prop_sum", &players, |c| {
                let m = mask_of(c);
                raw_v[m] + raw_u[m]
            });

            // 1. Efficiency to 1e-11.
            prop_assert!(rep_v.efficiency_error < 1e-11);
            prop_assert!(rep_u.efficiency_error < 1e-11);
            prop_assert!(rep_sum.efficiency_error < 1e-11);

            // 2. Additivity: phi_i(v + u) == phi_i(v) + phi_i(u) to 1e-10.
            for p in &players {
                let pv = rep_v.shapley_for(p).expect("pv");
                let pu = rep_u.shapley_for(p).expect("pu");
                let pvu = rep_sum.shapley_for(p).expect("pvu");
                prop_assert!((pvu - (pv + pu)).abs() < 1e-10);
            }

            // 3. Dummy & Symmetry on constructed game where players 0 & 1 are symmetric and player 3 is dummy.
            let rep_sym = attr.attribute_value_function("prop_sym", &players, |c| {
                let sym_cnt = usize::from(c[0]) + usize::from(c[1]);
                let p2 = usize::from(c[2]);
                // Value depends ONLY on (c[0]+c[1], c[2]); completely independent of dummy c[3]!
                raw_v[sym_cnt * 2 + p2]
            });
            let phi0 = rep_sym.shapley_for("p0").expect("p0");
            let phi1 = rep_sym.shapley_for("p1").expect("p1");
            let phi3 = rep_sym.shapley_for("p3").expect("p3");
            prop_assert!((phi0 - phi1).abs() < 1e-11, "symmetry failed: {phi0} vs {phi1}");
            prop_assert!(phi3.abs() < 1e-11, "dummy axiom failed: {phi3}");
            prop_assert!(rep_sym.efficiency_error < 1e-11);
        }

        #[test]
        fn proptest_serial_chain_always_has_positive_grabisch_roubens_synergy(
            p_ab in 0.05_f64..0.98_f64,
            p_bc in 0.05_f64..0.98_f64,
        ) {
            let prog = "prop:serial";
            let (g, _) = make_serial_chain_graph(prog, p_ab, p_bc);
            let rep = ShapleyChainAttributor::new().attribute_graph(&g, prog);
            prop_assert!(rep.efficiency_error < 1e-12);
            prop_assert_eq!(rep.pair_interactions.len(), 3);
            for inter in &rep.pair_interactions {
                prop_assert!(inter.chain_synergy_index > 0.0);
                prop_assert!(inter.certifies_super_additive_chain);
            }
        }
    }
}
