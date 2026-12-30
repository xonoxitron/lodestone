//! Cross-Layer Attack-Surface & Capability Chain Synthesizer (`ChainGraph`, `#20` I8 & `#21` Innovation 9),
//! Noisy-OR Bayesian Attack Graph Risk Propagation (`BayesianRiskPropagator`),
//! Dinic's Max-Flow / Min-Cut Choke-Point Remediation (`ChokePointMinCutAnalyzer`),
//! and OWASP OAM Graph Export (`export_oam_json`).
//!
//! # Algorithms & Scientific Foundations
//! - **Hop-Layered & Capability-Automaton Dijkstra (`ChainGraph`)**: Exact hop-bounded shortest-path
//!   search with Pareto `(cost, hops)` dominance pruning plus capability-automaton shortest-path
//!   synthesis `(node, step_idx, hops)` over inverted `O(1)` indexes and `O(F)` per-capability-pair
//!   PSL org-boundary hubs so shorter non-matching paths never mask multi-step curated chains.
//! - **Noisy-OR Bayesian Attack Graph (`BayesianRiskPropagator`)**: Poolsappasit et al.
//!   (*IEEE TDSC* 2012) & Muñoz-González et al. (*IEEE TDSC* 2019, `arXiv:1510.02427`) — maps edge
//!   intrinsic exploit probabilities $p_{uv} \in (0, 1)$ from EPSS/KEV priors, SAST confidence,
//!   oracle corroboration, or normalized traversal costs and computes marginal compromise
//!   probabilities $P(v) = 1 - (1 - p_{\text{leak}}) \prod_{u \in pa(v)} (1 - P(u) p_{uv})$
//!   capturing multi-path risk accumulation.
//! - **Dinic's Max-Flow / Min-Cut Choke-Point Remediation (`ChokePointMinCutAnalyzer`)**: Guo et al.
//!   (AAAI / `arXiv:2212.04326`) — builds a vertex-split super-source $S \to$ super-sink $T$ flow
//!   network where remediable findings/misconfigurations carry finite effort capacity and structural
//!   edges carry $\infty$, executes iterative safe-Rust Dinic's algorithm (`O(E \sqrt{V})`), and
//!   computes single-node counterfactual risk drops $\Delta R(v) = \sum_{t \in T} [P_G(t) - P_{G \setminus \{v\}}(t)]$.
//! - **OWASP OAM Export (`export_oam_json`)**: Validates nodes and directed edges against
//!   [`lodestone_core::OamEntityKind`], [`lodestone_core::OamRelation`], and
//!   [`lodestone_core::is_valid_oam_relation`].

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};
use std::net::IpAddr;

use lodestone_core::{
    blake3_hex, deterministic_graph_node_id, is_valid_oam_relation, ChainFinding, ChainScore,
    EvidenceError, Finding, FindingSeverity, FindingStatus, GraphEdge, GraphNode, OamEntityKind,
    OamRelation,
};
use reqwest::Url;
use serde::{Deserialize, Serialize};

use crate::dedup::canonical_host_key;

/// Schema version tag emitted in OWASP OAM attack-surface graph JSON exports.
pub const OAM_EXPORT_SCHEMA: &str = "lodestone.oam-graph/v1";

/// Unbreakable structural capacity used inside the Dinic vertex-split flow network.
const FLOW_INF: u64 = u64::MAX / 4;

/// Maximum path segment prefixes indexed per URL node for `O(1)` SAST route matching.
const MAX_INDEXED_PATH_PREFIXES: usize = 16;

/// Originating intelligence layer for a node in [`ChainGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphLayer {
    /// External black-box attack surface & verified HTTP/DNS findings.
    ExternalAsm,
    /// White-box `ironforge` SAST / Datalog taint & AuthZ drift signals.
    IronforgeSast,
    /// `shearwall` IaC / IAM / network kill-graph signals.
    ShearwallIac,
    /// `boresight` CVE / CISA KEV / EPSS / H1 empirical priors.
    BoresightCve,
}

/// Typed security capability or precondition tag carried by nodes in [`ChainGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityTag {
    /// Exposed `.map` JS sourcemap revealing internal routes or source logic.
    ExposedSourcemap,
    /// Undocumented admin, API, GraphQL, or Next.js server-action route.
    UndocumentedRoute,
    /// Direct non-CDN origin IP bypassing edge WAF/CDN controls.
    NonCdnOriginIp,
    /// Directly reachable backend service port on an origin host.
    DirectServicePort,
    /// Verified read-only dangling CNAME/NS subdomain takeover candidate.
    DanglingCnameTakeover,
    /// Parent-domain wildcard session cookie (`Domain=.example.com`).
    WildcardSessionCookie,
    /// Verified open-redirect primitive.
    OpenRedirect,
    /// Weak or bypassable OAuth `redirect_uri` validation.
    OAuthRedirectBypass,
    /// Disclosure of predictable or cross-tenant object identifiers (UUID/user/tenant ID).
    InfoLeakIdentifier,
    /// Verified BOLA/IDOR cross-account object read primitive.
    BolaIdorRead,
    /// Arbitrary CORS `Origin` reflection with `Access-Control-Allow-Credentials: true`.
    CorsOriginReflection,
    /// Weak JWT/JWKS/OIDC verification configuration.
    WeakJwtOAuthConfig,
    /// Exposed cloud storage bucket/container reference (`scope_distance <= 1`).
    ExposedCloudBucket,
    /// Authorization drift or missing access-control check (`ironforge` SAST or AuthMatrix).
    AuthzDriftSink,
    /// High-severity white-box code execution, SQLi, or SSRF sink (`ironforge`).
    SastCodeExecSink,
    /// Known actively exploited (CISA KEV) or high-EPSS CVE prior (`boresight`).
    KevHighEpssCve,
    /// Cloud IAM / network privilege escalation path (`shearwall` kill-graph).
    ShearwallPrivilegePivot,
}

impl CapabilityTag {
    /// Stable PascalCase label emitted inside [`ChainFinding::capability_path`].
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ExposedSourcemap => "ExposedSourcemap",
            Self::UndocumentedRoute => "UndocumentedRoute",
            Self::NonCdnOriginIp => "NonCdnOriginIp",
            Self::DirectServicePort => "DirectServicePort",
            Self::DanglingCnameTakeover => "DanglingCnameTakeover",
            Self::WildcardSessionCookie => "WildcardSessionCookie",
            Self::OpenRedirect => "OpenRedirect",
            Self::OAuthRedirectBypass => "OAuthRedirectBypass",
            Self::InfoLeakIdentifier => "InfoLeakIdentifier",
            Self::BolaIdorRead => "BolaIdorRead",
            Self::CorsOriginReflection => "CorsOriginReflection",
            Self::WeakJwtOAuthConfig => "WeakJwtOAuthConfig",
            Self::ExposedCloudBucket => "ExposedCloudBucket",
            Self::AuthzDriftSink => "AuthzDriftSink",
            Self::SastCodeExecSink => "SastCodeExecSink",
            Self::KevHighEpssCve => "KevHighEpssCve",
            Self::ShearwallPrivilegePivot => "ShearwallPrivilegePivot",
        }
    }

    /// Returns a unique bitmask position (`1 << idx`) for `O(1)` capability-presence checks.
    #[must_use]
    const fn bit(self) -> u32 {
        match self {
            Self::ExposedSourcemap => 1 << 0,
            Self::UndocumentedRoute => 1 << 1,
            Self::NonCdnOriginIp => 1 << 2,
            Self::DirectServicePort => 1 << 3,
            Self::DanglingCnameTakeover => 1 << 4,
            Self::WildcardSessionCookie => 1 << 5,
            Self::OpenRedirect => 1 << 6,
            Self::OAuthRedirectBypass => 1 << 7,
            Self::InfoLeakIdentifier => 1 << 8,
            Self::BolaIdorRead => 1 << 9,
            Self::CorsOriginReflection => 1 << 10,
            Self::WeakJwtOAuthConfig => 1 << 11,
            Self::ExposedCloudBucket => 1 << 12,
            Self::AuthzDriftSink => 1 << 13,
            Self::SastCodeExecSink => 1 << 14,
            Self::KevHighEpssCve => 1 << 15,
            Self::ShearwallPrivilegePivot => 1 << 16,
        }
    }

    /// Returns `true` if this capability acts as an entry exposure or precondition.
    #[must_use]
    pub const fn is_entry_capability(self) -> bool {
        matches!(
            self,
            Self::ExposedSourcemap
                | Self::UndocumentedRoute
                | Self::NonCdnOriginIp
                | Self::DanglingCnameTakeover
                | Self::OpenRedirect
                | Self::InfoLeakIdentifier
                | Self::CorsOriginReflection
                | Self::WeakJwtOAuthConfig
                | Self::ExposedCloudBucket
        )
    }

    /// Returns `true` if this capability is a high-impact escalation sink.
    #[must_use]
    pub const fn is_high_impact_sink(self) -> bool {
        matches!(
            self,
            Self::AuthzDriftSink
                | Self::SastCodeExecSink
                | Self::KevHighEpssCve
                | Self::ShearwallPrivilegePivot
                | Self::BolaIdorRead
                | Self::OAuthRedirectBypass
        )
    }
}

/// White-box `ironforge` SAST/Datalog sink signal correlated against external ASM routes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IronforgeSinkSignal {
    /// Owning program identifier.
    pub program_id: String,
    /// Stable sink or finding identifier.
    pub signal_id: String,
    /// Canonical in-scope source repository identifier (`repo:host/org/repo`).
    pub repo_canonical: String,
    /// HTTP/API route path pattern handled by this sink (e.g. `"/api/v2/admin/export"`).
    pub route_pattern: String,
    /// Sink category (`"authz_drift"`, `"sql_injection"`, `"ssrf"`, `"rce"`, `"bola"`).
    pub sink_kind: String,
    /// Optional CWE identifier.
    pub cwe_id: Option<String>,
    /// Repository-relative file path.
    pub file_path: String,
    /// 1-based line number.
    pub line: u32,
    /// Static analyzer confidence (`0.0..=1.0`).
    pub confidence: f32,
}

/// `shearwall` IaC/cloud kill-graph directed edge correlated against ASM assets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShearwallKillEdge {
    /// Owning program identifier.
    pub program_id: String,
    /// Control or rule identifier from `shearwall`.
    pub control_id: String,
    /// Source resource key (e.g., host, IP, bucket, or workload ARN/ID).
    pub source_resource: String,
    /// Target privileged resource key (e.g., IAM role, metadata service, prod DB).
    pub target_resource: String,
    /// Edge relation kind (e.g., `"IAM_ASSUME_ROLE"`, `"SG_INGRESS"`, `"METADATA_PIVOT"`).
    pub edge_kind: String,
    /// Traversal weight in millis (lower means easier/higher-priority pivot).
    pub weight_millis: u32,
    /// Severity assessed by `shearwall`.
    pub severity: FindingSeverity,
}

/// `boresight` CVE / CISA KEV / EPSS empirical prior linked to an exposed asset or service.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoresightCvePrior {
    /// Owning program identifier.
    pub program_id: String,
    /// Exposed asset, host, or service canonical key (e.g. `"203.0.113.10:8443"` or `"api.acme.test"`).
    pub asset_key: String,
    /// CVE identifier (e.g. `"CVE-2025-12345"`).
    pub cve_id: String,
    /// CVSS base score (`0.0..=10.0`).
    pub cvss: f32,
    /// EPSS exploitation probability (`0.0..=1.0`).
    pub epss: f64,
    /// True if listed in CISA KEV (actively exploited).
    pub kev: bool,
    /// Optional empirical median bounty USD from HackerOne corpus.
    pub median_bounty_usd: Option<u32>,
}

/// Bounds controlling memory and `<2 ms` worst-case Dijkstra/BFS runtime in [`ChainGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChainSynthConfig {
    /// Maximum edge hops explored along any candidate attack path (default `6`).
    pub max_hops: u8,
    /// Maximum Dijkstra priority-queue expansions per source node (default `4096`).
    pub max_nodes_expanded: usize,
    /// Maximum allowed BBOT-style `scope_distance` (`1` prunes `>= 2` per `#14 §6` & `#21` Inn-9).
    pub max_scope_distance: u8,
    /// Maximum compound [`ChainFinding`]s returned per program (default `64`).
    pub max_chains_per_program: usize,
}

impl Default for ChainSynthConfig {
    fn default() -> Self {
        Self {
            max_hops: 6,
            max_nodes_expanded: 4_096,
            max_scope_distance: 1,
            max_chains_per_program: 64,
        }
    }
}

/// Configuration for [`BayesianRiskPropagator`] Noisy-OR belief propagation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BayesianRiskConfig {
    /// Background leak probability $p_{\text{leak}} \in [0.0, 0.5]$ for unmodeled compromise (default `0.0`).
    pub leak_prob: f64,
    /// Initial compromise probability $P_0(s) \in (0.0, 1.0]$ for entry-capability nodes (default `1.0`).
    pub entry_prior: f64,
    /// Maximum fixed-point iterations for cyclic subgraphs (default `32`).
    pub max_iterations: usize,
    /// Absolute $L_\infty$ convergence tolerance for iterative updates (default `1e-9`).
    pub convergence_eps: f64,
}

impl Default for BayesianRiskConfig {
    fn default() -> Self {
        Self {
            leak_prob: 0.0,
            entry_prior: 1.0,
            max_iterations: 32,
            convergence_eps: 1e-9,
        }
    }
}

/// Marginal compromise probability summary for a single node in a program attack graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeRiskMarginal {
    /// Deterministic graph `node_id`.
    pub node_id: String,
    /// Canonical asset/finding identifier.
    pub canonical_key: String,
    /// Originating intelligence layer.
    pub layer: GraphLayer,
    /// Marginal compromise probability $P(v) \in [0.0, 1.0]$.
    pub compromise_prob: f64,
    /// True if `v` carries at least one entry capability.
    pub is_entry: bool,
    /// True if `v` carries at least one high-impact sink capability.
    pub is_high_impact_sink: bool,
    /// Capability labels present on this node.
    pub capabilities: Vec<String>,
}

/// Program-wide Noisy-OR Bayesian Attack Graph propagation report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BayesianRiskReport {
    /// Owning program identifier.
    pub program_id: String,
    /// Marginal compromise probabilities keyed by `node_id` (excluding internal synthetic hubs).
    pub node_marginals: BTreeMap<String, f64>,
    /// High-impact sink nodes sorted by descending `compromise_prob`.
    pub high_impact_sinks: Vec<NodeRiskMarginal>,
    /// Aggregate expected compromise sum across all high-impact sinks: $\sum_{t \in T} P(t)$.
    pub aggregate_sink_risk: f64,
    /// Probability that at least one high-impact sink is compromised: $1 - \prod_{t \in T} (1 - P(t))$.
    pub any_sink_compromise_prob: f64,
    /// True if the program subgraph was acyclic (exact single-pass topological propagation).
    pub is_acyclic: bool,
    /// Number of propagation iterations executed (`1` for acyclic graphs).
    pub iterations: usize,
    /// True if fixed-point iteration converged within `convergence_eps`.
    pub converged: bool,
}

/// Noisy-OR Bayesian Attack Graph risk propagator (Poolsappasit et al., *IEEE TDSC* 2012;
/// Muñoz-González et al., *IEEE TDSC* 2019, `arXiv:1510.02427`).
#[derive(Debug, Clone)]
pub struct BayesianRiskPropagator {
    config: BayesianRiskConfig,
}

impl Default for BayesianRiskPropagator {
    fn default() -> Self {
        Self::new()
    }
}

impl BayesianRiskPropagator {
    /// Creates a [`BayesianRiskPropagator`] with default parameters.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(BayesianRiskConfig::default())
    }

    /// Creates a [`BayesianRiskPropagator`] with explicit configuration (sanitizing non-finite bounds).
    #[must_use]
    pub fn with_config(mut config: BayesianRiskConfig) -> Self {
        config.leak_prob = sanitize_prob_f64(config.leak_prob, 0.0, 0.0, 0.5);
        config.entry_prior = sanitize_prob_f64(config.entry_prior, 1.0, 1e-6, 1.0);
        config.max_iterations = config.max_iterations.clamp(1, 256);
        config.convergence_eps =
            if config.convergence_eps.is_finite() && config.convergence_eps > 0.0 {
                config.convergence_eps
            } else {
                1e-9
            };
        Self { config }
    }

    /// Returns the active [`BayesianRiskConfig`].
    #[must_use]
    pub const fn config(&self) -> &BayesianRiskConfig {
        &self.config
    }

    /// Computes exact (DAG) or monotonically convergent fixed-point (cyclic) Noisy-OR marginal
    /// compromise probabilities across all nodes in `program_id`.
    #[must_use]
    pub fn propagate(&self, graph: &ChainGraph, program_id: &str) -> BayesianRiskReport {
        self.propagate_excluding_nodes(graph, program_id, &BTreeSet::new())
    }

    /// Computes Noisy-OR marginal compromise probabilities for `program_id` in the counterfactual
    /// graph $G \setminus \text{excluded\_node\_ids}$ (every excluded node has $P(v) = 0$ and
    /// transmits zero compromise downstream).
    #[must_use]
    pub fn propagate_excluding_nodes(
        &self,
        graph: &ChainGraph,
        program_id: &str,
        excluded_node_ids: &BTreeSet<String>,
    ) -> BayesianRiskReport {
        let Some(prog_indices) = graph.program_nodes.get(program_id) else {
            return BayesianRiskReport {
                program_id: program_id.to_owned(),
                node_marginals: BTreeMap::new(),
                high_impact_sinks: Vec::new(),
                aggregate_sink_risk: 0.0,
                any_sink_compromise_prob: 0.0,
                is_acyclic: true,
                iterations: 0,
                converged: true,
            };
        };

        let n = prog_indices.len();
        let mut global_to_local: HashMap<usize, usize> = HashMap::with_capacity(n);
        let mut excluded_local = vec![false; n];
        for (local_i, &global_i) in prog_indices.iter().enumerate() {
            global_to_local.insert(global_i, local_i);
            if excluded_node_ids.contains(&graph.nodes[global_i].node.node_id) {
                excluded_local[local_i] = true;
            }
        }

        // Build local predecessor & successor lists with sanitized p_uv in (0, 1).
        let mut preds: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut indegree = vec![0_usize; n];

        for (local_u, &global_u) in prog_indices.iter().enumerate() {
            if excluded_local[local_u] {
                continue;
            }
            for edge in &graph.adj[global_u] {
                let Some(&local_v) = global_to_local.get(&edge.dst) else {
                    continue;
                };
                if excluded_local[local_v] {
                    continue;
                }
                let p_uv = edge.effective_prob();
                preds[local_v].push((local_u, p_uv));
                succs[local_u].push(local_v);
                indegree[local_v] += 1;
            }
        }

        let mut base_prior = vec![0.0_f64; n];
        for (local_i, &global_i) in prog_indices.iter().enumerate() {
            if excluded_local[local_i] {
                base_prior[local_i] = 0.0;
                continue;
            }
            let node = &graph.nodes[global_i];
            if node.is_synthetic_hub {
                base_prior[local_i] = 0.0;
            } else if node.capabilities.iter().any(|c| c.is_entry_capability()) {
                base_prior[local_i] = self.config.entry_prior;
            } else {
                base_prior[local_i] = self.config.leak_prob;
            }
        }

        // Kahn's topological sort to identify DAG vs cyclic subgraphs.
        let mut queue: VecDeque<usize> = VecDeque::new();
        for (i, &deg) in indegree.iter().enumerate() {
            if deg == 0 {
                queue.push_back(i);
            }
        }
        let mut topo_order = Vec::with_capacity(n);
        let mut rem_indeg = indegree;
        while let Some(u) = queue.pop_front() {
            topo_order.push(u);
            for &v in &succs[u] {
                rem_indeg[v] = rem_indeg[v].saturating_sub(1);
                if rem_indeg[v] == 0 {
                    queue.push_back(v);
                }
            }
        }

        let is_acyclic = topo_order.len() == n;
        let mut probs = vec![0.0_f64; n];
        let mut iterations = 0_usize;
        let mut converged = true;

        if is_acyclic {
            iterations = usize::from(n > 0);
            for &v in &topo_order {
                if excluded_local[v] {
                    probs[v] = 0.0;
                    continue;
                }
                let mut survival = (1.0 - base_prior[v]).clamp(0.0, 1.0);
                for &(u, p_uv) in &preds[v] {
                    survival *= (1.0 - probs[u] * p_uv).clamp(0.0, 1.0);
                }
                probs[v] = (1.0 - survival).clamp(0.0, 1.0);
            }
        } else {
            // Cyclic subgraph: monotone Gauss-Seidel fixed-point iteration starting from base priors
            // (converges monotonically upward to the least fixed point in [0, 1] by Knaster-Tarski).
            for i in 0..n {
                probs[i] = if excluded_local[i] {
                    0.0
                } else {
                    base_prior[i]
                };
            }
            converged = false;
            for iter_idx in 0..self.config.max_iterations {
                iterations = iter_idx + 1;
                let mut max_delta = 0.0_f64;
                for v in 0..n {
                    if excluded_local[v] {
                        probs[v] = 0.0;
                        continue;
                    }
                    let mut survival = (1.0 - base_prior[v]).clamp(0.0, 1.0);
                    for &(u, p_uv) in &preds[v] {
                        survival *= (1.0 - probs[u] * p_uv).clamp(0.0, 1.0);
                    }
                    let next_p = (1.0 - survival).clamp(0.0, 1.0);
                    let delta = (next_p - probs[v]).abs();
                    if delta > max_delta {
                        max_delta = delta;
                    }
                    probs[v] = next_p;
                }
                if max_delta <= self.config.convergence_eps {
                    converged = true;
                    break;
                }
            }
        }

        let mut node_marginals = BTreeMap::new();
        let mut high_impact_sinks = Vec::new();
        let mut aggregate_sink_risk = 0.0_f64;
        let mut all_sinks_safe = 1.0_f64;

        for (local_i, &global_i) in prog_indices.iter().enumerate() {
            let idx_node = &graph.nodes[global_i];
            if idx_node.is_synthetic_hub {
                continue;
            }
            let p = probs[local_i];
            node_marginals.insert(idx_node.node.node_id.clone(), p);
            let is_sink = idx_node
                .capabilities
                .iter()
                .any(|c| c.is_high_impact_sink());
            if is_sink {
                aggregate_sink_risk += p;
                all_sinks_safe *= (1.0 - p).clamp(0.0, 1.0);
                high_impact_sinks.push(NodeRiskMarginal {
                    node_id: idx_node.node.node_id.clone(),
                    canonical_key: idx_node.node.canonical_key.clone(),
                    layer: idx_node.layer,
                    compromise_prob: p,
                    is_entry: idx_node
                        .capabilities
                        .iter()
                        .any(|c| c.is_entry_capability()),
                    is_high_impact_sink: true,
                    capabilities: idx_node
                        .capabilities
                        .iter()
                        .map(|c| c.label().to_owned())
                        .collect(),
                });
            }
        }

        high_impact_sinks.sort_by(|a, b| {
            b.compromise_prob
                .total_cmp(&a.compromise_prob)
                .then_with(|| a.node_id.cmp(&b.node_id))
        });

        let any_sink_compromise_prob = if high_impact_sinks.is_empty() {
            0.0
        } else {
            (1.0 - all_sinks_safe).clamp(0.0, 1.0)
        };

        BayesianRiskReport {
            program_id: program_id.to_owned(),
            node_marginals,
            high_impact_sinks,
            aggregate_sink_risk,
            any_sink_compromise_prob,
            is_acyclic,
            iterations,
            converged,
        }
    }
}

/// Configuration for [`ChokePointMinCutAnalyzer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinCutConfig {
    /// Noisy-OR Bayesian propagation configuration used for baseline & counterfactual risk drops.
    pub bayesian: BayesianRiskConfig,
    /// Optional explicit remediation-effort overrides keyed by `node_id` or `canonical_key`
    /// (positive integer effort units; `0` is clamped to `1`).
    pub effort_overrides: BTreeMap<String, u64>,
    /// Maximum remediable candidate vertices evaluated for single-node counterfactual risk drop (default `128`).
    pub max_counterfactual_candidates: usize,
}

impl Default for MinCutConfig {
    fn default() -> Self {
        Self {
            bayesian: BayesianRiskConfig::default(),
            effort_overrides: BTreeMap::new(),
            max_counterfactual_candidates: 128,
        }
    }
}

/// Single remediable vertex ranked by Dinic min-cut membership and counterfactual Bayesian risk drop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChokePointRanking {
    /// Deterministic graph `node_id`.
    pub node_id: String,
    /// Canonical finding/asset key.
    pub canonical_key: String,
    /// Node kind (`"finding"`, `"sast_sink"`, `"cve_prior"`, `"iac_control"`, etc.).
    pub kind: String,
    /// Originating intelligence layer.
    pub layer: GraphLayer,
    /// Assigned integer remediation effort capacity $c(v)$.
    pub remediation_effort: u64,
    /// True if this node belongs to the minimum-effort S-T vertex cut computed by Dinic's algorithm.
    pub in_min_cut: bool,
    /// Single-node counterfactual aggregate sink risk reduction:
    /// $\Delta R(v) = \sum_{t \in T} [P_G(t) - P_{G \setminus \{v\}}(t)]$.
    pub counterfactual_risk_drop: f64,
    /// Percentage of baseline aggregate sink risk eliminated by remediating only `v` (`0.0..=100.0`).
    pub counterfactual_risk_drop_pct: f64,
    /// Remediation ROI ($\Delta R(v) / c(v)$).
    pub roi_score: f64,
}

/// Optimal choke-point remediation plan returned by [`ChokePointMinCutAnalyzer::analyze`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RemediationCutPlan {
    /// Owning program identifier.
    pub program_id: String,
    /// Minimum-effort vertex cut (`node_id`s) separating all entry capabilities from all high-impact sinks.
    pub min_cut_nodes: Vec<String>,
    /// Canonical finding/asset keys corresponding to `min_cut_nodes`.
    pub min_cut_canonical_keys: Vec<String>,
    /// Total remediation effort of the minimum cut ($\sum_{v \in C} c(v)$).
    pub total_cut_effort: u64,
    /// True if a finite-effort cut separates every entry capability from every high-impact sink.
    pub complete_cut_possible: bool,
    /// Baseline aggregate sink risk $\sum_{t \in T} P_G(t)$ before remediation.
    pub baseline_sink_risk: f64,
    /// Residual aggregate sink risk $\sum_{t \in T} P_{G \setminus C}(t)$ after remediating `min_cut_nodes`.
    pub residual_sink_risk: f64,
    /// Percentage of baseline sink risk eliminated by remediating `min_cut_nodes` (`0.0..=100.0`).
    pub risk_eliminated_pct: f64,
    /// Ranked choke points sorted by descending counterfactual risk drop and ROI.
    pub choke_point_rankings: Vec<ChokePointRanking>,
}

#[derive(Debug, Clone)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: u64,
}

struct DinicNetwork {
    adj: Vec<Vec<FlowEdge>>,
}

impl DinicNetwork {
    fn new(num_vertices: usize) -> Self {
        Self {
            adj: vec![Vec::new(); num_vertices],
        }
    }

    fn add_edge(&mut self, from: usize, to: usize, cap: u64) {
        let rev_from = self.adj[to].len();
        let rev_to = self.adj[from].len();
        self.adj[from].push(FlowEdge {
            to,
            rev: rev_from,
            cap,
        });
        self.adj[to].push(FlowEdge {
            to: from,
            rev: rev_to,
            cap: 0,
        });
    }

    fn max_flow(&mut self, source: usize, sink: usize) -> u64 {
        let n = self.adj.len();
        let mut level = vec![-1_i32; n];
        let mut iter = vec![0_usize; n];
        let mut queue = VecDeque::with_capacity(n);
        let mut path_nodes: Vec<usize> = Vec::new();
        let mut path_edges: Vec<usize> = Vec::new();
        let mut total_flow = 0_u64;

        loop {
            level.fill(-1);
            queue.clear();
            level[source] = 0;
            queue.push_back(source);

            while let Some(u) = queue.pop_front() {
                for edge in &self.adj[u] {
                    if edge.cap > 0 && level[edge.to] < 0 {
                        level[edge.to] = level[u] + 1;
                        queue.push_back(edge.to);
                    }
                }
            }

            if level[sink] < 0 {
                break;
            }

            iter.fill(0);

            // Iterative Dinic blocking-flow DFS (stack-safe on arbitrary graph depth).
            loop {
                path_nodes.clear();
                path_edges.clear();
                path_nodes.push(source);

                let mut reached_sink = false;
                while let Some(&u) = path_nodes.last() {
                    if u == sink {
                        reached_sink = true;
                        break;
                    }
                    let mut advanced = false;
                    while iter[u] < self.adj[u].len() {
                        let ei = iter[u];
                        let edge = &self.adj[u][ei];
                        if edge.cap > 0 && level[edge.to] == level[u] + 1 {
                            path_edges.push(ei);
                            path_nodes.push(edge.to);
                            advanced = true;
                            break;
                        }
                        iter[u] += 1;
                    }
                    if !advanced {
                        let _ = path_nodes.pop();
                        if path_edges.pop().is_some() {
                            if let Some(&parent) = path_nodes.last() {
                                iter[parent] += 1;
                            }
                        }
                    }
                }

                if !reached_sink {
                    break;
                }

                let mut bottleneck = u64::MAX;
                for (step, &ei) in path_edges.iter().enumerate() {
                    let u = path_nodes[step];
                    bottleneck = bottleneck.min(self.adj[u][ei].cap);
                }
                if bottleneck == 0 || bottleneck == u64::MAX {
                    break;
                }

                for (step, &ei) in path_edges.iter().enumerate() {
                    let u = path_nodes[step];
                    let v = self.adj[u][ei].to;
                    let rev = self.adj[u][ei].rev;
                    self.adj[u][ei].cap -= bottleneck;
                    self.adj[v][rev].cap = self.adj[v][rev].cap.saturating_add(bottleneck);
                }

                total_flow = total_flow.saturating_add(bottleneck);
                if total_flow >= FLOW_INF {
                    return total_flow;
                }
            }
        }

        total_flow
    }

    fn residual_reachable(&self, source: usize) -> Vec<bool> {
        let mut visited = vec![false; self.adj.len()];
        let mut queue = VecDeque::new();
        visited[source] = true;
        queue.push_back(source);
        while let Some(u) = queue.pop_front() {
            for edge in &self.adj[u] {
                if edge.cap > 0 && !visited[edge.to] {
                    visited[edge.to] = true;
                    queue.push_back(edge.to);
                }
            }
        }
        visited
    }
}

/// Dinic's Max-Flow / Min-Cut Choke-Point Remediation Analyzer (Guo et al., AAAI / `arXiv:2212.04326`).
#[derive(Debug, Clone)]
pub struct ChokePointMinCutAnalyzer {
    config: MinCutConfig,
}

impl Default for ChokePointMinCutAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl ChokePointMinCutAnalyzer {
    /// Creates a [`ChokePointMinCutAnalyzer`] with default configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(MinCutConfig::default())
    }

    /// Creates a [`ChokePointMinCutAnalyzer`] with custom effort overrides and Bayesian config.
    #[must_use]
    pub fn with_config(mut config: MinCutConfig) -> Self {
        config.max_counterfactual_candidates = config.max_counterfactual_candidates.max(1);
        Self { config }
    }

    /// Returns the active [`MinCutConfig`].
    #[must_use]
    pub const fn config(&self) -> &MinCutConfig {
        &self.config
    }

    /// Solves the minimum-effort S-T vertex cut via pure-safe-Rust Dinic's algorithm and computes
    /// single-node counterfactual Bayesian risk drops $\Delta R(v)$ to emit a ranked [`RemediationCutPlan`].
    #[must_use]
    pub fn analyze(&self, graph: &ChainGraph, program_id: &str) -> RemediationCutPlan {
        let propagator = BayesianRiskPropagator::with_config(self.config.bayesian.clone());
        let baseline = propagator.propagate(graph, program_id);

        let Some(prog_indices) = graph.program_nodes.get(program_id) else {
            return RemediationCutPlan {
                program_id: program_id.to_owned(),
                min_cut_nodes: Vec::new(),
                min_cut_canonical_keys: Vec::new(),
                total_cut_effort: 0,
                complete_cut_possible: true,
                baseline_sink_risk: 0.0,
                residual_sink_risk: 0.0,
                risk_eliminated_pct: 0.0,
                choke_point_rankings: Vec::new(),
            };
        };

        let n = prog_indices.len();
        let mut global_to_local: HashMap<usize, usize> = HashMap::with_capacity(n);
        let mut entries = Vec::new();
        let mut sinks = Vec::new();
        let mut vertex_caps = vec![FLOW_INF; n];

        for (local_i, &global_i) in prog_indices.iter().enumerate() {
            global_to_local.insert(global_i, local_i);
            let idx_node = &graph.nodes[global_i];
            if idx_node.is_synthetic_hub {
                vertex_caps[local_i] = FLOW_INF;
                continue;
            }
            if idx_node
                .capabilities
                .iter()
                .any(|c| c.is_entry_capability())
            {
                entries.push(local_i);
            }
            if idx_node
                .capabilities
                .iter()
                .any(|c| c.is_high_impact_sink())
            {
                sinks.push(local_i);
            }
            vertex_caps[local_i] = self.resolve_remediation_capacity(idx_node);
        }

        if entries.is_empty() || sinks.is_empty() {
            return RemediationCutPlan {
                program_id: program_id.to_owned(),
                min_cut_nodes: Vec::new(),
                min_cut_canonical_keys: Vec::new(),
                total_cut_effort: 0,
                complete_cut_possible: true,
                baseline_sink_risk: baseline.aggregate_sink_risk,
                residual_sink_risk: baseline.aggregate_sink_risk,
                risk_eliminated_pct: 0.0,
                choke_point_rankings: Vec::new(),
            };
        }

        // Build vertex-split flow network:
        // in(i) = 2*i, out(i) = 2*i + 1, super-source S = 2*n, super-sink T = 2*n + 1.
        let super_source = 2 * n;
        let super_sink = 2 * n + 1;
        let mut dinic = DinicNetwork::new(2 * n + 2);

        for (local_i, &cap) in vertex_caps.iter().enumerate() {
            dinic.add_edge(2 * local_i, 2 * local_i + 1, cap);
        }
        for &s in &entries {
            dinic.add_edge(super_source, 2 * s, FLOW_INF);
        }
        for &t in &sinks {
            dinic.add_edge(2 * t + 1, super_sink, FLOW_INF);
        }

        let mut fwd_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (local_u, &global_u) in prog_indices.iter().enumerate() {
            for edge in &graph.adj[global_u] {
                if let Some(&local_v) = global_to_local.get(&edge.dst) {
                    dinic.add_edge(2 * local_u + 1, 2 * local_v, FLOW_INF);
                    fwd_adj[local_u].push(local_v);
                    rev_adj[local_v].push(local_u);
                }
            }
        }

        let max_flow = dinic.max_flow(super_source, super_sink);
        let complete_cut_possible = max_flow < FLOW_INF;

        let mut min_cut_local = Vec::new();
        let mut min_cut_nodes = Vec::new();
        let mut min_cut_canonical_keys = Vec::new();
        let mut min_cut_set = BTreeSet::new();

        if complete_cut_possible && max_flow > 0 {
            let reachable = dinic.residual_reachable(super_source);
            for (local_i, &global_i) in prog_indices.iter().enumerate() {
                if vertex_caps[local_i] < FLOW_INF
                    && reachable[2 * local_i]
                    && !reachable[2 * local_i + 1]
                {
                    min_cut_local.push(local_i);
                    let node_id = graph.nodes[global_i].node.node_id.clone();
                    min_cut_canonical_keys.push(graph.nodes[global_i].node.canonical_key.clone());
                    min_cut_set.insert(node_id.clone());
                    min_cut_nodes.push(node_id);
                }
            }
        }

        let total_cut_effort = if complete_cut_possible {
            min_cut_local
                .iter()
                .fold(0_u64, |acc, &i| acc.saturating_add(vertex_caps[i]))
        } else {
            0
        };

        let post_cut = if min_cut_set.is_empty() {
            baseline.clone()
        } else {
            propagator.propagate_excluding_nodes(graph, program_id, &min_cut_set)
        };
        let risk_eliminated_pct = if baseline.aggregate_sink_risk > 1e-12 {
            ((baseline.aggregate_sink_risk - post_cut.aggregate_sink_risk).max(0.0)
                / baseline.aggregate_sink_risk
                * 100.0)
                .clamp(0.0, 100.0)
        } else {
            0.0
        };

        // Identify all remediable vertices lying on at least one S->T path via forward/reverse BFS.
        let reach_from_s = bfs_reach(&fwd_adj, &entries);
        let reach_to_t = bfs_reach(&rev_adj, &sinks);

        let mut candidates: Vec<usize> = (0..n)
            .filter(|&i| reach_from_s[i] && reach_to_t[i] && vertex_caps[i] < FLOW_INF)
            .collect();

        // Always prioritize min-cut members first, then highest baseline marginal probability.
        candidates.sort_by(|&a, &b| {
            let a_cut = min_cut_local.contains(&a);
            let b_cut = min_cut_local.contains(&b);
            let a_p = baseline
                .node_marginals
                .get(&graph.nodes[prog_indices[a]].node.node_id)
                .copied()
                .unwrap_or(0.0);
            let b_p = baseline
                .node_marginals
                .get(&graph.nodes[prog_indices[b]].node.node_id)
                .copied()
                .unwrap_or(0.0);
            b_cut
                .cmp(&a_cut)
                .then_with(|| b_p.total_cmp(&a_p))
                .then_with(|| {
                    graph.nodes[prog_indices[a]]
                        .node
                        .node_id
                        .cmp(&graph.nodes[prog_indices[b]].node.node_id)
                })
        });
        candidates.truncate(self.config.max_counterfactual_candidates);

        let mut choke_point_rankings = Vec::with_capacity(candidates.len());
        for local_i in candidates {
            let idx_node = &graph.nodes[prog_indices[local_i]];
            let node_id = idx_node.node.node_id.clone();
            let mut single_excl = BTreeSet::new();
            single_excl.insert(node_id.clone());
            let cf_report = propagator.propagate_excluding_nodes(graph, program_id, &single_excl);
            let risk_drop = (baseline.aggregate_sink_risk - cf_report.aggregate_sink_risk).max(0.0);
            let risk_drop_pct = if baseline.aggregate_sink_risk > 1e-12 {
                (risk_drop / baseline.aggregate_sink_risk * 100.0).clamp(0.0, 100.0)
            } else {
                0.0
            };
            let effort = vertex_caps[local_i].max(1);
            let roi_score = risk_drop / (effort as f64);

            choke_point_rankings.push(ChokePointRanking {
                node_id,
                canonical_key: idx_node.node.canonical_key.clone(),
                kind: idx_node.node.kind.clone(),
                layer: idx_node.layer,
                remediation_effort: effort,
                in_min_cut: min_cut_set.contains(&idx_node.node.node_id),
                counterfactual_risk_drop: risk_drop,
                counterfactual_risk_drop_pct: risk_drop_pct,
                roi_score,
            });
        }

        choke_point_rankings.sort_by(|a, b| {
            b.counterfactual_risk_drop
                .total_cmp(&a.counterfactual_risk_drop)
                .then_with(|| b.roi_score.total_cmp(&a.roi_score))
                .then_with(|| b.in_min_cut.cmp(&a.in_min_cut))
                .then_with(|| a.node_id.cmp(&b.node_id))
        });

        RemediationCutPlan {
            program_id: program_id.to_owned(),
            min_cut_nodes,
            min_cut_canonical_keys,
            total_cut_effort,
            complete_cut_possible,
            baseline_sink_risk: baseline.aggregate_sink_risk,
            residual_sink_risk: post_cut.aggregate_sink_risk,
            risk_eliminated_pct,
            choke_point_rankings,
        }
    }

    fn resolve_remediation_capacity(&self, idx_node: &IndexedNode) -> u64 {
        if idx_node.is_synthetic_hub {
            return FLOW_INF;
        }
        if let Some(&ov) = self
            .config
            .effort_overrides
            .get(&idx_node.node.node_id)
            .or_else(|| {
                self.config
                    .effort_overrides
                    .get(&idx_node.node.canonical_key)
            })
        {
            return ov.clamp(1, FLOW_INF - 1);
        }
        if let Some(explicit) = idx_node.remediation_effort {
            return explicit.clamp(1, FLOW_INF - 1);
        }
        let kind = idx_node.node.kind.as_str();
        match kind {
            "finding" => 10,
            "cloud_bucket" | "iac_control" => 15,
            "cve_prior" => 20,
            "sast_sink" => 25,
            _ if !idx_node.capabilities.is_empty() => 20,
            _ => FLOW_INF,
        }
    }
}

fn bfs_reach(adj: &[Vec<usize>], starts: &[usize]) -> Vec<bool> {
    let mut visited = vec![false; adj.len()];
    let mut queue = VecDeque::new();
    for &s in starts {
        if s < adj.len() && !visited[s] {
            visited[s] = true;
            queue.push_back(s);
        }
    }
    while let Some(u) = queue.pop_front() {
        for &v in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                queue.push_back(v);
            }
        }
    }
    visited
}

/// Typed OWASP OAM entity emitted inside [`OamGraphExport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OamExportNode {
    /// Deterministic graph `node_id`.
    pub node_id: String,
    /// Validated OWASP OAM entity kind.
    pub entity_kind: OamEntityKind,
    /// Canonical storage label (`entity_kind.as_str()`).
    pub kind: String,
    /// Canonical asset/finding key.
    pub canonical_key: String,
    /// Originating intelligence layer.
    pub layer: GraphLayer,
    /// BBOT-style scope distance (`0` or `1`).
    pub scope_distance: u8,
    /// Capability labels inferred or attached to this entity.
    pub capabilities: Vec<String>,
}

/// Typed OWASP OAM directed relation emitted inside [`OamGraphExport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OamExportEdge {
    /// Source `node_id`.
    pub src_node_id: String,
    /// Destination `node_id`.
    pub dst_node_id: String,
    /// Validated OWASP OAM relation kind.
    pub relation: OamRelation,
    /// Canonical uppercase relation label (`relation.as_str()`).
    pub relation_label: String,
    /// Traversal weight in millis.
    pub weight_millis: u32,
    /// Effective intrinsic compromise transition probability $p_{uv} \in (0, 1)$.
    pub success_prob: f64,
}

/// Validation diagnostic emitted when a node or edge violates the closed OWASP OAM schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OamValidationIssue {
    /// Issue category (`"unknown_entity_kind"`, `"unknown_relation"`, `"invalid_oam_triple"`).
    pub code: String,
    /// Source node ID (or offending node ID).
    pub src_node_id: String,
    /// Optional destination node ID (present for edge issues).
    pub dst_node_id: Option<String>,
    /// Human-readable diagnostic detail.
    pub detail: String,
}

/// Validated OWASP Amass Open Asset Model (OAM) graph export produced by [`ChainGraph::export_oam`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OamGraphExport {
    /// Schema identifier (`"lodestone.oam-graph/v1"`).
    pub schema: String,
    /// Owning program identifier.
    pub program_id: String,
    /// True iff every exported node and edge conformed to `is_valid_oam_relation`.
    pub schema_compliant: bool,
    /// Validated OAM entities.
    pub entities: Vec<OamExportNode>,
    /// Validated OAM directed edges.
    pub relations: Vec<OamExportEdge>,
    /// Count of edges validated as schema-compliant OAM triples.
    pub valid_relation_count: usize,
    /// Count of edges or nodes that failed OAM validation.
    pub invalid_item_count: usize,
    /// Detailed validation diagnostics for any non-OAM nodes or edges.
    pub validation_issues: Vec<OamValidationIssue>,
}

/// Exports `program_id`'s subgraph from `graph` as validated OWASP OAM JSON (`#93` Upgrade #5).
///
/// # Errors
/// Returns [`EvidenceError::Core`] if JSON serialization fails.
pub fn export_oam_json(graph: &ChainGraph, program_id: &str) -> Result<String, EvidenceError> {
    graph.export_oam_json(program_id)
}

#[derive(Debug, Clone)]
struct IndexedNode {
    node: GraphNode,
    layer: GraphLayer,
    capabilities: BTreeSet<CapabilityTag>,
    cap_mask: u32,
    finding_ref: Option<String>,
    host_domain: Option<String>,
    url_path_lower: Option<String>,
    remediation_effort: Option<u64>,
    is_synthetic_hub: bool,
}

#[derive(Debug, Clone)]
struct AdjEdge {
    dst: usize,
    relation: String,
    weight_millis: u32,
    explicit_prob: Option<f64>,
}

impl AdjEdge {
    fn effective_prob(&self) -> f64 {
        self.explicit_prob
            .unwrap_or_else(|| prob_from_weight_millis(self.weight_millis))
    }
}

struct CuratedChainSpec {
    rule_name: &'static str,
    required_sequence: &'static [CapabilityTag],
    outcome_capability: &'static str,
    base_cvss: f32,
    severity: &'static str,
    remediation: &'static str,
}

const CURATED_CHAIN_SPECS: &[CuratedChainSpec] = &[
    CuratedChainSpec {
        rule_name: "sourcemap_undocumented_route_authz_drift",
        required_sequence: &[
            CapabilityTag::ExposedSourcemap,
            CapabilityTag::UndocumentedRoute,
            CapabilityTag::AuthzDriftSink,
        ],
        outcome_capability: "ChainedAuthzBypass",
        base_cvss: 9.1,
        severity: "critical",
        remediation: "Remove public .map sourcemaps from production bundles and enforce centralized server-side authorization guards on the exposed route handler.",
    },
    CuratedChainSpec {
        rule_name: "origin_bypass_direct_port_kev_cve",
        required_sequence: &[
            CapabilityTag::NonCdnOriginIp,
            CapabilityTag::DirectServicePort,
            CapabilityTag::KevHighEpssCve,
        ],
        outcome_capability: "OriginBypassKevExploitation",
        base_cvss: 9.4,
        severity: "critical",
        remediation: "Restrict origin ingress exclusively to authenticated CDN edge CIDR ranges/mTLS and immediately patch the CISA KEV / high-EPSS vulnerable service.",
    },
    CuratedChainSpec {
        rule_name: "dangling_cname_wildcard_cookie_session_hijack",
        required_sequence: &[
            CapabilityTag::DanglingCnameTakeover,
            CapabilityTag::WildcardSessionCookie,
        ],
        outcome_capability: "CriticalSessionHijack",
        base_cvss: 9.0,
        severity: "critical",
        remediation: "Delete the dangling DNS CNAME/NS record immediately and scope authentication cookies using __Host- prefixes without wildcard parent Domain attributes.",
    },
    CuratedChainSpec {
        rule_name: "info_leak_id_to_bola_cross_tenant_exfil",
        required_sequence: &[
            CapabilityTag::InfoLeakIdentifier,
            CapabilityTag::BolaIdorRead,
        ],
        outcome_capability: "CrossTenantPiiExfil",
        base_cvss: 8.6,
        severity: "high",
        remediation: "Enforce per-object tenant ownership checks on every read handler and avoid exposing cross-tenant internal object identifiers in public responses.",
    },
    CuratedChainSpec {
        rule_name: "open_redirect_oauth_account_takeover",
        required_sequence: &[
            CapabilityTag::OpenRedirect,
            CapabilityTag::OAuthRedirectBypass,
        ],
        outcome_capability: "AccountTakeover",
        base_cvss: 9.1,
        severity: "critical",
        remediation: "Enforce exact-match OAuth redirect_uri allowlists (RFC 9700), require PKCE, and eliminate open redirect endpoints on trusted OAuth callback domains.",
    },
    CuratedChainSpec {
        rule_name: "dangling_cname_cors_credential_theft",
        required_sequence: &[
            CapabilityTag::DanglingCnameTakeover,
            CapabilityTag::CorsOriginReflection,
        ],
        outcome_capability: "AuthenticatedDataExfiltration",
        base_cvss: 8.5,
        severity: "high",
        remediation: "Remove the dangling DNS record and replace wildcard/reflected CORS Origin allowlists with an explicit static origin table.",
    },
    CuratedChainSpec {
        rule_name: "cors_reflection_wildcard_session_exfil",
        required_sequence: &[
            CapabilityTag::CorsOriginReflection,
            CapabilityTag::WildcardSessionCookie,
        ],
        outcome_capability: "CrossOriginSessionDataExfil",
        base_cvss: 8.2,
        severity: "high",
        remediation: "Disable Access-Control-Allow-Credentials with reflected Origin headers and enforce SameSite=Lax/Strict host-only session cookies.",
    },
    CuratedChainSpec {
        rule_name: "undocumented_route_to_ironforge_exec_sink",
        required_sequence: &[
            CapabilityTag::UndocumentedRoute,
            CapabilityTag::SastCodeExecSink,
        ],
        outcome_capability: "RemoteCodeOrQueryExecution",
        base_cvss: 9.6,
        severity: "critical",
        remediation: "Decommission or lock down the undocumented route behind strict authentication and remediate the white-box taint sink identified by ironforge.",
    },
    CuratedChainSpec {
        rule_name: "asm_exposure_to_shearwall_iac_privilege_pivot",
        required_sequence: &[
            CapabilityTag::NonCdnOriginIp,
            CapabilityTag::ShearwallPrivilegePivot,
        ],
        outcome_capability: "CloudPrivilegeEscalation",
        base_cvss: 9.3,
        severity: "critical",
        remediation: "Isolate the exposed origin workload from public ingress and apply least-privilege IAM/network segmentation to break the shearwall kill-graph path.",
    },
    CuratedChainSpec {
        rule_name: "cloud_bucket_to_shearwall_iac_pivot",
        required_sequence: &[
            CapabilityTag::ExposedCloudBucket,
            CapabilityTag::ShearwallPrivilegePivot,
        ],
        outcome_capability: "CloudControlPlanePivot",
        base_cvss: 9.0,
        severity: "critical",
        remediation: "Block public cloud bucket access and remove over-permissive cross-account IAM trust policies flagged by shearwall.",
    },
    CuratedChainSpec {
        rule_name: "weak_jwt_oauth_to_authz_drift",
        required_sequence: &[
            CapabilityTag::WeakJwtOAuthConfig,
            CapabilityTag::AuthzDriftSink,
        ],
        outcome_capability: "PrivilegeEscalation",
        base_cvss: 8.8,
        severity: "high",
        remediation: "Pin JWT verification algorithms and issuer/audience claims strictly and enforce role checks consistently across all API routes.",
    },
];

/// Every consecutive capability transition `(prev, next)` across all curated 2-step & 3-step specs.
/// Used to build `O(F)` per-pair org-boundary hub connectors with zero quadratic cliques and zero
/// spurious edges between non-complementary findings.
const COMPLEMENTARY_CAPABILITY_PAIRS: &[(CapabilityTag, CapabilityTag)] = &[
    (
        CapabilityTag::ExposedSourcemap,
        CapabilityTag::UndocumentedRoute,
    ),
    (
        CapabilityTag::UndocumentedRoute,
        CapabilityTag::AuthzDriftSink,
    ),
    (
        CapabilityTag::NonCdnOriginIp,
        CapabilityTag::DirectServicePort,
    ),
    (
        CapabilityTag::DirectServicePort,
        CapabilityTag::KevHighEpssCve,
    ),
    (
        CapabilityTag::DanglingCnameTakeover,
        CapabilityTag::WildcardSessionCookie,
    ),
    (
        CapabilityTag::InfoLeakIdentifier,
        CapabilityTag::BolaIdorRead,
    ),
    (
        CapabilityTag::OpenRedirect,
        CapabilityTag::OAuthRedirectBypass,
    ),
    (
        CapabilityTag::DanglingCnameTakeover,
        CapabilityTag::CorsOriginReflection,
    ),
    (
        CapabilityTag::CorsOriginReflection,
        CapabilityTag::WildcardSessionCookie,
    ),
    (
        CapabilityTag::UndocumentedRoute,
        CapabilityTag::SastCodeExecSink,
    ),
    (
        CapabilityTag::NonCdnOriginIp,
        CapabilityTag::ShearwallPrivilegePivot,
    ),
    (
        CapabilityTag::ExposedCloudBucket,
        CapabilityTag::ShearwallPrivilegePivot,
    ),
    (
        CapabilityTag::WeakJwtOAuthConfig,
        CapabilityTag::AuthzDriftSink,
    ),
];

/// Bounded pure-Rust cross-layer attack-surface and capability-chain graph (`<2 ms`/program).
#[derive(Debug, Clone)]
pub struct ChainGraph {
    config: ChainSynthConfig,
    nodes: Vec<IndexedNode>,
    id_to_idx: HashMap<String, usize>,
    adj: Vec<Vec<AdjEdge>>,
    edge_index: HashMap<(usize, usize, String), usize>,
    program_nodes: HashMap<String, Vec<usize>>,
    nodes_by_key: HashMap<(String, String), Vec<usize>>,
    nodes_by_host: HashMap<(String, String), Vec<usize>>,
    nodes_by_authority: HashMap<(String, String), Vec<usize>>,
    nodes_by_exact_path: HashMap<(String, String), Vec<usize>>,
    nodes_by_path_prefix: HashMap<(String, String), Vec<usize>>,
}

impl Default for ChainGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl ChainGraph {
    /// Creates an empty [`ChainGraph`] using [`ChainSynthConfig::default`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(ChainSynthConfig::default())
    }

    /// Creates an empty [`ChainGraph`] with custom bounds.
    #[must_use]
    pub fn with_config(config: ChainSynthConfig) -> Self {
        Self {
            config,
            nodes: Vec::new(),
            id_to_idx: HashMap::new(),
            adj: Vec::new(),
            edge_index: HashMap::new(),
            program_nodes: HashMap::new(),
            nodes_by_key: HashMap::new(),
            nodes_by_host: HashMap::new(),
            nodes_by_authority: HashMap::new(),
            nodes_by_exact_path: HashMap::new(),
            nodes_by_path_prefix: HashMap::new(),
        }
    }

    /// Returns total indexed non-synthetic nodes (excluding pruned `scope_distance > max_scope_distance` nodes).
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.iter().filter(|n| !n.is_synthetic_hub).count()
    }

    /// Returns total directed edges currently indexed.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.adj.iter().map(Vec::len).sum()
    }

    /// Adds or updates a [`GraphNode`] in the inferred layer, automatically pruning nodes
    /// whose `scope_distance > config.max_scope_distance` (`>= 2` by default).
    pub fn add_node(&mut self, node: GraphNode) -> bool {
        let inferred_caps = infer_capabilities_from_node(&node);
        let inferred_layer = infer_layer_from_node_kind(&node.kind);
        self.add_node_with_capabilities(node, inferred_layer, &inferred_caps)
    }

    /// Adds or updates a [`GraphNode`] with explicit [`GraphLayer`] and [`CapabilityTag`]s.
    ///
    /// Returns `false` if pruned by `scope_distance > config.max_scope_distance`.
    pub fn add_node_with_capabilities(
        &mut self,
        node: GraphNode,
        layer: GraphLayer,
        capabilities: &[CapabilityTag],
    ) -> bool {
        self.add_node_internal(node, layer, capabilities, false)
    }

    fn add_node_internal(
        &mut self,
        node: GraphNode,
        layer: GraphLayer,
        capabilities: &[CapabilityTag],
        is_synthetic_hub: bool,
    ) -> bool {
        if node.scope_distance > self.config.max_scope_distance {
            return false;
        }
        if let Some(&idx) = self.id_to_idx.get(&node.node_id) {
            let slot = &mut self.nodes[idx];
            for &cap in capabilities {
                slot.capabilities.insert(cap);
                slot.cap_mask |= cap.bit();
            }
            slot.node.scope_distance = slot.node.scope_distance.min(node.scope_distance);
            return true;
        }

        let idx = self.nodes.len();
        let mut cap_set = BTreeSet::new();
        let mut cap_mask = 0_u32;
        for &cap in capabilities {
            cap_set.insert(cap);
            cap_mask |= cap.bit();
        }
        let finding_ref = if node.kind == "finding"
            || node.kind == "sast_sink"
            || node.kind == "cve_prior"
            || node.kind == "iac_control"
        {
            Some(node.canonical_key.clone())
        } else {
            None
        };
        let host_domain = if is_synthetic_hub {
            None
        } else {
            extract_domain_hint(&node.canonical_key)
        };
        let key_lower = node.canonical_key.trim().to_ascii_lowercase();
        let url_path_lower = if is_synthetic_hub {
            None
        } else {
            extract_node_url_path(&node)
        };
        let authority_lower = if is_synthetic_hub {
            None
        } else {
            extract_authority_key(&node.canonical_key)
        };

        let prog = node.program_id.clone();
        let id = node.node_id.clone();

        self.nodes.push(IndexedNode {
            node,
            layer,
            capabilities: cap_set,
            cap_mask,
            finding_ref,
            host_domain: host_domain.clone(),
            url_path_lower: url_path_lower.clone(),
            remediation_effort: None,
            is_synthetic_hub,
        });
        self.adj.push(Vec::new());
        self.id_to_idx.insert(id, idx);
        self.program_nodes
            .entry(prog.clone())
            .or_default()
            .push(idx);

        if !is_synthetic_hub {
            if !key_lower.is_empty() {
                self.nodes_by_key
                    .entry((prog.clone(), key_lower))
                    .or_default()
                    .push(idx);
            }
            if let Some(host) = host_domain {
                self.nodes_by_host
                    .entry((prog.clone(), host))
                    .or_default()
                    .push(idx);
            }
            if let Some(auth) = authority_lower {
                self.nodes_by_authority
                    .entry((prog.clone(), auth))
                    .or_default()
                    .push(idx);
            }
            if let Some(path) = url_path_lower {
                self.index_url_path(&prog, &path, idx);
            }
        }
        true
    }

    fn index_url_path(&mut self, program_id: &str, norm_path: &str, idx: usize) {
        self.nodes_by_exact_path
            .entry((program_id.to_owned(), norm_path.to_owned()))
            .or_default()
            .push(idx);
        if norm_path == "/" || norm_path.is_empty() {
            return;
        }
        let mut prefix = String::new();
        for seg in norm_path
            .split('/')
            .filter(|s| !s.is_empty())
            .take(MAX_INDEXED_PATH_PREFIXES)
        {
            prefix.push('/');
            prefix.push_str(seg);
            self.nodes_by_path_prefix
                .entry((program_id.to_owned(), prefix.clone()))
                .or_default()
                .push(idx);
        }
    }

    /// Sets an explicit positive integer remediation effort $c(v)$ for `node_id` used by
    /// [`ChokePointMinCutAnalyzer`]. Returns `false` if `node_id` is not indexed.
    pub fn set_node_remediation_effort(&mut self, node_id: &str, effort: u64) -> bool {
        let Some(&idx) = self.id_to_idx.get(node_id) else {
            return false;
        };
        if self.nodes[idx].is_synthetic_hub {
            return false;
        }
        self.nodes[idx].remediation_effort = Some(effort.clamp(1, FLOW_INF - 1));
        true
    }

    /// Adds a directed [`GraphEdge`] between two indexed nodes in the same `program_id`.
    ///
    /// Returns `false` if either endpoint is absent, identical, or belongs to a different program.
    pub fn add_edge(&mut self, edge: GraphEdge) -> bool {
        self.add_edge_internal(edge, None)
    }

    /// Adds a directed [`GraphEdge`] with an explicit intrinsic success probability
    /// $p_{uv} \in (0, 1)$ used by [`BayesianRiskPropagator`].
    ///
    /// Non-finite probabilities (`NaN`, `±Inf`) fall back safely to the normalized cost prior.
    pub fn add_edge_with_probability(&mut self, edge: GraphEdge, success_prob: f64) -> bool {
        let sanitized = if success_prob.is_finite() {
            Some(success_prob.clamp(1e-6, 1.0 - 1e-6))
        } else {
            None
        };
        self.add_edge_internal(edge, sanitized)
    }

    fn add_edge_internal(&mut self, edge: GraphEdge, explicit_prob: Option<f64>) -> bool {
        let (Some(&src), Some(&dst)) = (
            self.id_to_idx.get(&edge.src_node_id),
            self.id_to_idx.get(&edge.dst_node_id),
        ) else {
            return false;
        };
        if src == dst || self.nodes[src].node.program_id != self.nodes[dst].node.program_id {
            return false;
        }
        let weight = edge.weight_millis.max(1);
        let dedup_key = (src, dst, edge.relation.clone());
        if let Some(&pos) = self.edge_index.get(&dedup_key) {
            let existing = &mut self.adj[src][pos];
            existing.weight_millis = existing.weight_millis.min(weight);
            if let Some(p) = explicit_prob {
                existing.explicit_prob = Some(existing.explicit_prob.map_or(p, |cur| cur.max(p)));
            }
        } else {
            let pos = self.adj[src].len();
            self.adj[src].push(AdjEdge {
                dst,
                relation: edge.relation,
                weight_millis: weight,
                explicit_prob,
            });
            self.edge_index.insert(dedup_key, pos);
        }
        true
    }

    /// Ingests a corroborated (or disputed) [`Finding`] into the graph, creating its host/asset
    /// node, finding node, inferred capability tags, oracle-derived transition probability, and
    /// `O(F)` PSL-bounded same-org-boundary hub links.
    pub fn ingest_finding(&mut self, finding: &Finding) {
        let host = canonical_host_key(&finding.target_url);
        let host_node_id = deterministic_node_id(&finding.program_id, "host", &host);
        let url_node_id = deterministic_node_id(&finding.program_id, "url", &finding.target_url);
        let finding_node_id =
            deterministic_node_id(&finding.program_id, "finding", &finding.finding_key);

        let caps = infer_capabilities_from_finding(finding);
        let finding_prob = intrinsic_finding_prob(finding);

        let _ = self.add_node_with_capabilities(
            GraphNode {
                node_id: host_node_id.clone(),
                program_id: finding.program_id.clone(),
                kind: "fqdn".into(),
                canonical_key: host.clone(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            },
            GraphLayer::ExternalAsm,
            &[],
        );

        let _ = self.add_node_with_capabilities(
            GraphNode {
                node_id: url_node_id.clone(),
                program_id: finding.program_id.clone(),
                kind: "url".into(),
                canonical_key: finding.target_url.clone(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            },
            GraphLayer::ExternalAsm,
            &[],
        );

        let _ = self.add_node_with_capabilities(
            GraphNode {
                node_id: finding_node_id.clone(),
                program_id: finding.program_id.clone(),
                kind: "finding".into(),
                canonical_key: finding.finding_key.clone(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: serde_json::json!({
                    "rule_id": finding.rule_id,
                    "title": finding.title,
                    "severity": finding.severity.as_str(),
                    "cwe_id": finding.cwe_id,
                    "target_url": finding.target_url,
                })
                .to_string(),
            },
            GraphLayer::ExternalAsm,
            &caps,
        );
        if let Some(&idx) = self.id_to_idx.get(&finding_node_id) {
            self.nodes[idx].host_domain = Some(host.clone());
            self.nodes_by_host
                .entry((finding.program_id.clone(), host.clone()))
                .or_default()
                .push(idx);
        }

        let _ = self.add_edge(GraphEdge {
            src_node_id: host_node_id.clone(),
            dst_node_id: url_node_id.clone(),
            relation: "SERVES".into(),
            weight_millis: 50,
        });
        let _ = self.add_edge_with_probability(
            GraphEdge {
                src_node_id: url_node_id,
                dst_node_id: finding_node_id.clone(),
                relation: "HAS_FINDING".into(),
                weight_millis: 50,
            },
            finding_prob,
        );
        let _ = self.add_edge(GraphEdge {
            src_node_id: finding_node_id.clone(),
            dst_node_id: host_node_id,
            relation: "AFFECTS_HOST".into(),
            weight_millis: 100,
        });

        self.link_same_org_boundary_findings(&finding.program_id, &finding_node_id, &host);
    }

    /// Correlates a white-box `ironforge` SAST sink signal with live ASM routes/URLs in the same
    /// program via `MAPS_TO_REPO` edges (`#21` Innovation 9).
    ///
    /// Non-finite (`NaN`/`±Inf`) confidence values are sanitized to a conservative low-priority floor.
    pub fn ingest_ironforge_sink(&mut self, sink: &IronforgeSinkSignal) {
        let sink_node_id = deterministic_node_id(&sink.program_id, "sast_sink", &sink.signal_id);
        let lower_kind = sink.sink_kind.to_ascii_lowercase();
        let mut caps = Vec::new();
        if lower_kind.contains("authz")
            || lower_kind.contains("idor")
            || lower_kind.contains("bola")
            || lower_kind.contains("bfla")
            || lower_kind.contains("access")
        {
            caps.push(CapabilityTag::AuthzDriftSink);
        } else {
            caps.push(CapabilityTag::SastCodeExecSink);
        }

        let clean_confidence = sanitize_prob_f32(sink.confidence, 0.05, 0.05, 0.99);

        let _ = self.add_node_with_capabilities(
            GraphNode {
                node_id: sink_node_id.clone(),
                program_id: sink.program_id.clone(),
                kind: "sast_sink".into(),
                canonical_key: sink.signal_id.clone(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: serde_json::json!({
                    "repo": sink.repo_canonical,
                    "route_pattern": sink.route_pattern,
                    "sink_kind": sink.sink_kind,
                    "cwe_id": sink.cwe_id,
                    "file": sink.file_path,
                    "line": sink.line,
                    "confidence": clean_confidence,
                })
                .to_string(),
            },
            GraphLayer::IronforgeSast,
            &caps,
        );

        let Some(route_norm) = normalize_route_pattern(&sink.route_pattern) else {
            return;
        };

        let mut matching_indices: HashSet<usize> = HashSet::new();
        if route_norm.contains(':') || route_norm.contains('{') {
            if let Some(prog_list) = self.program_nodes.get(&sink.program_id) {
                for &idx in prog_list {
                    let node = &self.nodes[idx];
                    if node.is_synthetic_hub || node.node.node_id == sink_node_id {
                        continue;
                    }
                    if let Some(ref p) = node.url_path_lower {
                        if route_pattern_matches_path(&route_norm, p) {
                            matching_indices.insert(idx);
                        }
                    }
                }
            }
        } else {
            if let Some(exact) = self
                .nodes_by_exact_path
                .get(&(sink.program_id.clone(), route_norm.clone()))
            {
                matching_indices.extend(exact.iter().copied());
            }
            if route_norm != "/" {
                if let Some(prefixed) = self
                    .nodes_by_path_prefix
                    .get(&(sink.program_id.clone(), route_norm))
                {
                    matching_indices.extend(prefixed.iter().copied());
                }
            }
        }

        let matching_srcs: Vec<String> = matching_indices
            .into_iter()
            .filter(|&idx| {
                !self.nodes[idx].is_synthetic_hub && self.nodes[idx].node.node_id != sink_node_id
            })
            .map(|idx| self.nodes[idx].node.node_id.clone())
            .collect();

        let weight = ((1.0 - clean_confidence) * 500.0).round() as u32;
        for src_id in matching_srcs {
            let _ = self.add_edge_with_probability(
                GraphEdge {
                    src_node_id: src_id,
                    dst_node_id: sink_node_id.clone(),
                    relation: "MAPS_TO_REPO".into(),
                    weight_millis: weight.max(25),
                },
                f64::from(clean_confidence),
            );
        }
    }

    /// Correlates a `shearwall` IaC / IAM kill-graph edge against external ASM hosts/buckets/IPs
    /// using exact/host-bounded `O(1)` index lookup (rejecting empty keys and prefix collisions
    /// such as `"1.2.3.4"` vs `"1.2.3.40"`).
    pub fn ingest_shearwall_edge(&mut self, edge: &ShearwallKillEdge) {
        let src_id = deterministic_node_id(&edge.program_id, "iac_node", &edge.source_resource);
        let dst_id = deterministic_node_id(&edge.program_id, "iac_control", &edge.control_id);

        let _ = self.add_node_with_capabilities(
            GraphNode {
                node_id: src_id.clone(),
                program_id: edge.program_id.clone(),
                kind: "iac_node".into(),
                canonical_key: edge.source_resource.clone(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: "{}".into(),
            },
            GraphLayer::ShearwallIac,
            &[],
        );

        let _ = self.add_node_with_capabilities(
            GraphNode {
                node_id: dst_id.clone(),
                program_id: edge.program_id.clone(),
                kind: "iac_control".into(),
                canonical_key: format!("shearwall:{}", edge.control_id),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: serde_json::json!({
                    "control_id": edge.control_id,
                    "target_resource": edge.target_resource,
                    "edge_kind": edge.edge_kind,
                    "severity": edge.severity.as_str(),
                })
                .to_string(),
            },
            GraphLayer::ShearwallIac,
            &[CapabilityTag::ShearwallPrivilegePivot],
        );

        let _ = self.add_edge(GraphEdge {
            src_node_id: src_id.clone(),
            dst_node_id: dst_id,
            relation: edge.edge_kind.clone(),
            weight_millis: edge.weight_millis.max(25),
        });

        let src_norm = edge.source_resource.trim().to_ascii_lowercase();
        if src_norm.is_empty() {
            return;
        }

        let matching_asm = self.find_asset_matching_nodes(
            &edge.program_id,
            &src_norm,
            Some(GraphLayer::ExternalAsm),
            &src_id,
        );
        for asm_id in matching_asm {
            let _ = self.add_edge(GraphEdge {
                src_node_id: asm_id,
                dst_node_id: src_id.clone(),
                relation: "MAPS_TO_IAC".into(),
                weight_millis: 75,
            });
        }
    }

    /// Correlates a `boresight` CVE/KEV/EPSS prior onto matching exposed services or hosts
    /// using exact/host-bounded `O(1)` index lookup and sanitized EPSS/CVSS scores (`NaN` safe).
    ///
    /// Edge success probability follows `kev => max(epss, 0.85)`, otherwise `epss.clamp(0.01, 0.99)`.
    pub fn ingest_boresight_cve(&mut self, prior: &BoresightCvePrior) {
        let cve_node_id = deterministic_node_id(
            &prior.program_id,
            "cve_prior",
            &format!("{}:{}", prior.asset_key, prior.cve_id),
        );

        let clean_cvss = if prior.cvss.is_finite() {
            prior.cvss.clamp(0.0, 10.0)
        } else {
            0.0
        };
        let clean_epss = sanitize_prob_f64(prior.epss, 0.0, 0.0, 1.0);

        let mut caps = Vec::new();
        if prior.kev || clean_epss >= 0.10 || clean_cvss >= 7.5 {
            caps.push(CapabilityTag::KevHighEpssCve);
        }

        let _ = self.add_node_with_capabilities(
            GraphNode {
                node_id: cve_node_id.clone(),
                program_id: prior.program_id.clone(),
                kind: "cve_prior".into(),
                canonical_key: prior.cve_id.clone(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: serde_json::json!({
                    "asset_key": prior.asset_key,
                    "cve_id": prior.cve_id,
                    "cvss": clean_cvss,
                    "epss": clean_epss,
                    "kev": prior.kev,
                    "median_bounty_usd": prior.median_bounty_usd,
                })
                .to_string(),
            },
            GraphLayer::BoresightCve,
            &caps,
        );

        let asset_norm = prior.asset_key.trim().to_ascii_lowercase();
        if asset_norm.is_empty() {
            return;
        }

        let matching_nodes =
            self.find_asset_matching_nodes(&prior.program_id, &asset_norm, None, &cve_node_id);

        // Lower edge weight for KEV / high-EPSS priors so Dijkstra prioritizes them first.
        // Non-finite EPSS was sanitized to 0.0 so NaN never receives top priority!
        let risk_factor = if prior.kev {
            0.05
        } else {
            (1.0 - clean_epss.min(0.95)).max(0.10)
        };
        let weight = (risk_factor * 400.0).round() as u32;

        // Noisy-OR edge probability: kev => max(epss, 0.85); otherwise epss clamped to (0.01, 0.99).
        let edge_prob = if prior.kev {
            clean_epss.max(0.85).clamp(0.01, 0.99)
        } else {
            clean_epss.clamp(0.01, 0.99)
        };

        for src_id in matching_nodes {
            let _ = self.add_edge_with_probability(
                GraphEdge {
                    src_node_id: src_id,
                    dst_node_id: cve_node_id.clone(),
                    relation: "EXPOSES_CVE".into(),
                    weight_millis: weight.max(10),
                },
                edge_prob,
            );
        }
    }

    fn find_asset_matching_nodes(
        &self,
        program_id: &str,
        asset_norm: &str,
        layer_filter: Option<GraphLayer>,
        exclude_node_id: &str,
    ) -> Vec<String> {
        let mut matched: HashSet<usize> = HashSet::new();

        // 1. Exact canonical_key match (e.g., "203.0.113.10:8443" or "203.0.113.10" or exact URL).
        if let Some(list) = self
            .nodes_by_key
            .get(&(program_id.to_owned(), asset_norm.to_owned()))
        {
            matched.extend(list.iter().copied());
        }

        // 2. Exact authority ("host:port") match (e.g., "203.0.113.10:8443" -> "https://203.0.113.10:8443/api").
        if let Some(list) = self
            .nodes_by_authority
            .get(&(program_id.to_owned(), asset_norm.to_owned()))
        {
            matched.extend(list.iter().copied());
        }

        // 3. Exact host match ONLY when `asset_norm` does NOT specify a distinct port or path
        //    (prevents "203.0.113.10:8443" from falsely matching port 443, and prevents
        //    "1.2.3.4" from matching "1.2.3.40").
        let is_bare_host_or_ip = !asset_norm.contains('/')
            && (asset_norm.parse::<IpAddr>().is_ok() || !asset_norm.contains(':'));
        if is_bare_host_or_ip {
            let norm_host = canonical_host_key(asset_norm);
            if let Some(list) = self.nodes_by_host.get(&(program_id.to_owned(), norm_host)) {
                matched.extend(list.iter().copied());
            }
        }

        let mut ids: Vec<String> = matched
            .into_iter()
            .filter(|&idx| {
                let n = &self.nodes[idx];
                !n.is_synthetic_hub
                    && n.node.node_id != exclude_node_id
                    && layer_filter.is_none_or(|lf| n.layer == lf)
            })
            .map(|idx| self.nodes[idx].node.node_id.clone())
            .collect();
        ids.sort();
        ids
    }

    /// Runs exact hop-layered bounded Dijkstra shortest-path search between two nodes in `program_id`.
    ///
    /// Uses `(node, hops)` Pareto dominance pruning so a cheaper path exhausting `max_hops`
    /// never blocks a reachable shorter-hop path (`#97`), and supports `max_hops` up to `255`.
    ///
    /// Returns `Some((total_weight_millis, ordered_node_ids))` if reachable within `max_hops`
    /// and `max_nodes_expanded`.
    #[must_use]
    pub fn shortest_path(
        &self,
        program_id: &str,
        src_node_id: &str,
        dst_node_id: &str,
    ) -> Option<(u64, Vec<String>)> {
        let &src = self.id_to_idx.get(src_node_id)?;
        let &dst = self.id_to_idx.get(dst_node_id)?;
        if self.nodes[src].node.program_id != program_id
            || self.nodes[dst].node.program_id != program_id
        {
            return None;
        }
        if src == dst {
            return Some((0, vec![self.nodes[src].node.node_id.clone()]));
        }

        let max_hops = self.config.max_hops;
        let num_nodes = self.nodes.len();

        // Pareto-optimal hop-bounded Dijkstra: states are popped in non-decreasing order of cost,
        // so any pop of `u` with `hops >= best_hops[u]` is strictly dominated and skipped in O(1).
        let mut best_hops: Vec<u16> = vec![u16::MAX; num_nodes];
        let mut states: Vec<(usize, Option<usize>)> = Vec::new();
        let mut heap: BinaryHeap<Reverse<(u64, u8, usize)>> = BinaryHeap::new();

        states.push((src, None));
        heap.push(Reverse((0, 0, 0)));

        let mut expanded = 0_usize;
        let mut goal_state: Option<(u64, usize)> = None;

        while let Some(Reverse((cost, hops, sid))) = heap.pop() {
            if expanded >= self.config.max_nodes_expanded {
                break;
            }
            let u = states[sid].0;
            if u16::from(hops) >= best_hops[u] {
                continue;
            }
            best_hops[u] = u16::from(hops);
            expanded += 1;

            if u == dst {
                goal_state = Some((cost, sid));
                break;
            }

            if hops >= max_hops {
                continue;
            }

            let next_hops = hops.saturating_add(1);
            for edge in &self.adj[u] {
                let v = edge.dst;
                let v_node = &self.nodes[v];
                if v_node.node.program_id != program_id
                    || v_node.node.scope_distance > self.config.max_scope_distance
                {
                    continue;
                }
                if u16::from(next_hops) >= best_hops[v] {
                    continue;
                }
                let next_cost = cost.saturating_add(u64::from(edge.weight_millis));
                let next_sid = states.len();
                states.push((v, Some(sid)));
                heap.push(Reverse((next_cost, next_hops, next_sid)));
            }
        }

        let (final_cost, mut cur_sid) = goal_state?;
        let mut rev = Vec::new();
        loop {
            let (node_idx, prev_sid) = states[cur_sid];
            rev.push(node_idx);
            match prev_sid {
                Some(ps) => cur_sid = ps,
                None => break,
            }
        }
        if rev.last().copied() != Some(src) {
            return None;
        }
        rev.reverse();
        let ids = rev
            .into_iter()
            .map(|i| self.nodes[i].node.node_id.clone())
            .collect();
        Some((final_cost, ids))
    }

    /// Synthesizes scored compound [`ChainFinding`]s for `program_id` using:
    /// 1. **Capability-Automaton Bounded Dijkstra** `(node, step_idx, hops)` per active curated rule
    ///    so shorter non-matching edges never mask valid 2- or 3-step attack chains (`#97`).
    /// 2. **Epoch-Stamped Flat-Buffer Bounded Dijkstra** for general cross-layer escalation into
    ///    high-impact sinks.
    #[must_use]
    pub fn synthesize_chains(&self, program_id: &str) -> Vec<ChainFinding> {
        let Some(prog_indices) = self.program_nodes.get(program_id) else {
            return Vec::new();
        };

        let mut prog_cap_mask = 0_u32;
        let mut prog_layer_mask = 0_u8;
        let mut prog_has_sink = false;
        let mut entry_sources = Vec::new();
        for &idx in prog_indices {
            let n = &self.nodes[idx];
            if n.is_synthetic_hub || n.node.scope_distance > self.config.max_scope_distance {
                continue;
            }
            prog_cap_mask |= n.cap_mask;
            prog_layer_mask |= match n.layer {
                GraphLayer::ExternalAsm => 1 << 0,
                GraphLayer::IronforgeSast => 1 << 1,
                GraphLayer::ShearwallIac => 1 << 2,
                GraphLayer::BoresightCve => 1 << 3,
            };
            if n.capabilities.iter().any(|c| c.is_high_impact_sink()) {
                prog_has_sink = true;
            }
            if n.capabilities.iter().any(|c| c.is_entry_capability()) {
                entry_sources.push(idx);
            }
        }
        if entry_sources.is_empty() {
            return Vec::new();
        }

        let mut dedup_chains: BTreeMap<String, ChainFinding> = BTreeMap::new();
        let mut matched_curated_pairs: HashSet<(usize, usize)> = HashSet::new();

        // 1. Multi-source Pareto-hop capability-automaton Dijkstra per active curated spec:
        //    finds globally minimum-cost valid 2- or 3-step paths to every reachable sink in ONE
        //    flat-array pass (zero HashMaps, zero O(S*V) blowup on dense org graphs).
        for spec in CURATED_CHAIN_SPECS {
            let req_mask = spec
                .required_sequence
                .iter()
                .fold(0_u32, |acc, c| acc | c.bit());
            if (prog_cap_mask & req_mask) != req_mask {
                continue;
            }
            let first_bit = spec.required_sequence[0].bit();
            let mut spec_sources: Vec<usize> = prog_indices
                .iter()
                .copied()
                .filter(|&idx| {
                    let n = &self.nodes[idx];
                    !n.is_synthetic_hub
                        && n.node.scope_distance <= self.config.max_scope_distance
                        && (n.cap_mask & first_bit) != 0
                })
                .collect();
            if spec_sources.is_empty() {
                continue;
            }
            spec_sources
                .sort_by(|&a, &b| self.nodes[a].node.node_id.cmp(&self.nodes[b].node.node_id));

            self.search_curated_spec_multi_source(
                program_id,
                &spec_sources,
                spec,
                &mut dedup_chains,
                &mut matched_curated_pairs,
            );
        }

        // 2. General cross-layer escalation synthesis using reusable epoch-stamped flat scratch buffers.
        //    Skipped in O(1) unless the program spans >= 2 distinct intelligence layers AND has a sink.
        if prog_layer_mask.count_ones() >= 2 && prog_has_sink {
            let mut scratch = FlatDijkstraScratch::new(self.nodes.len());
            let cross_layer_source_cap = self.config.max_chains_per_program.max(64);
            for &src in entry_sources.iter().take(cross_layer_source_cap) {
                scratch.run_bounded(self, src, program_id);
                for &dst in &scratch.visited {
                    if dst == src || matched_curated_pairs.contains(&(src, dst)) {
                        continue;
                    }
                    let dst_node = &self.nodes[dst];
                    if dst_node.is_synthetic_hub
                        || !dst_node
                            .capabilities
                            .iter()
                            .any(|c| c.is_high_impact_sink())
                    {
                        continue;
                    }
                    let Some(path) =
                        scratch.reconstruct(src, dst, usize::from(self.config.max_hops))
                    else {
                        continue;
                    };
                    let layers: BTreeSet<GraphLayer> = path
                        .iter()
                        .filter(|&&i| !self.nodes[i].is_synthetic_hub)
                        .map(|&i| self.nodes[i].layer)
                        .collect();
                    if layers.len() >= 2 {
                        let cap_seq = collect_ordered_caps(&self.nodes, &path);
                        if cap_seq.len() >= 2 {
                            let total_cost = scratch.dist[dst];
                            let (score, sev) = cross_layer_score(&layers, &cap_seq, total_cost);
                            let chain = self.build_chain_finding(
                                program_id,
                                &path,
                                "cross_layer_dijkstra_escalation",
                                &cap_seq,
                                "CrossLayerCompoundImpact",
                                score,
                                sev,
                                "Break the cross-layer attack path by remediating both the external ASM entry exposure and the downstream SAST/IaC/CVE sink.",
                                total_cost,
                            );
                            insert_best_chain(&mut dedup_chains, chain);
                        }
                    }
                }
            }
        }

        let mut results: Vec<ChainFinding> = dedup_chains.into_values().collect();
        results.sort_by(|a, b| {
            b.score
                .combined_cvss
                .total_cmp(&a.score.combined_cvss)
                .then_with(|| a.chain_id.cmp(&b.chain_id))
        });
        results.truncate(self.config.max_chains_per_program);
        results
    }

    fn search_curated_spec_multi_source(
        &self,
        program_id: &str,
        spec_sources: &[usize],
        spec: &CuratedChainSpec,
        dedup_chains: &mut BTreeMap<String, ChainFinding>,
        matched_curated_pairs: &mut HashSet<(usize, usize)>,
    ) {
        let seq = spec.required_sequence;
        let target_step = seq.len();
        let num_steps = target_step + 1;
        let max_hops = self.config.max_hops;
        let chain_cap = self.config.max_chains_per_program.max(1);

        // Flat 2-origin Pareto table `best_origins[node * num_steps + step]`:
        // since pops are monotone in cost, storing up to 2 distinct `(origin_src, best_hops)`
        // pairs per `(node, step)` keeps hub expansion strictly `O(1)` while ensuring a
        // self-bouncing multi-tagged source `A` can never starve a distinct source `B` from
        // traversing a shared synthetic org hub to reach `A`.
        let mut best_origins: Vec<[(usize, u16); 2]> =
            vec![[(usize::MAX, u16::MAX); 2]; self.nodes.len() * num_steps];
        let mut states: Vec<(usize, Option<usize>, usize)> =
            Vec::with_capacity(spec_sources.len() * 2);
        let mut heap: BinaryHeap<Reverse<(u64, u8, usize, usize)>> = BinaryHeap::new();

        for &src in spec_sources {
            // Advance at most 1 step on `src` so a single multi-tagged finding can never
            // self-complete a multi-step curated spec in 0 hops.
            if seq.is_empty() || (self.nodes[src].cap_mask & seq[0].bit()) == 0 {
                continue;
            }
            let init_step = 1;
            let sid = states.len();
            states.push((src, None, src));
            heap.push(Reverse((0, 0, init_step, sid)));
        }

        let expansion_budget = self
            .config
            .max_nodes_expanded
            .saturating_add(spec_sources.len());
        let mut expanded = 0_usize;
        let mut emitted_for_spec = 0_usize;

        while let Some(Reverse((cost, hops, step, sid))) = heap.pop() {
            if expanded >= expansion_budget || emitted_for_spec >= chain_cap {
                break;
            }
            let (u, _, origin_src) = states[sid];
            let slot = u * num_steps + step;
            if !record_origin_visit(&mut best_origins[slot], origin_src, u16::from(hops)) {
                continue;
            }
            expanded += 1;

            if step == target_step {
                if hops >= 1 {
                    let mut rev = Vec::new();
                    let mut cur = sid;
                    loop {
                        let (node_idx, prev_sid, _) = states[cur];
                        rev.push(node_idx);
                        match prev_sid {
                            Some(ps) => cur = ps,
                            None => break,
                        }
                    }
                    rev.reverse();
                    let chain = self.build_chain_finding(
                        program_id,
                        &rev,
                        spec.rule_name,
                        seq,
                        spec.outcome_capability,
                        spec.base_cvss,
                        spec.severity,
                        spec.remediation,
                        cost,
                    );
                    // Require at least 2 distinct non-synthetic finding/asset members before
                    // emitting any curated compound chain (blocks both 0-hop self-chains and
                    // 2-hop synthetic org-hub bounces back to the same node).
                    if chain.member_finding_ids.len() >= 2 {
                        if let Some(&src_node) = rev.first() {
                            matched_curated_pairs.insert((src_node, u));
                        }
                        insert_best_chain(dedup_chains, chain);
                        emitted_for_spec += 1;
                    }
                }
                continue;
            }

            if hops >= max_hops {
                continue;
            }

            let next_hops = hops.saturating_add(1);
            for edge in &self.adj[u] {
                let v = edge.dst;
                let v_node = &self.nodes[v];
                if v_node.node.program_id != program_id
                    || v_node.node.scope_distance > self.config.max_scope_distance
                {
                    continue;
                }
                let next_step = advance_capability_step(step, v_node.cap_mask, seq);
                let next_slot = v * num_steps + next_step;
                if origin_slot_dominated(&best_origins[next_slot], origin_src, u16::from(next_hops))
                {
                    continue;
                }
                let next_cost = cost.saturating_add(u64::from(edge.weight_millis));
                let next_sid = states.len();
                states.push((v, Some(sid), origin_src));
                heap.push(Reverse((next_cost, next_hops, next_step, next_sid)));
            }
        }
    }

    /// Validates and exports `program_id`'s subgraph as a structured OWASP OAM [`OamGraphExport`]
    /// using [`OamEntityKind`], [`OamRelation`], and [`is_valid_oam_relation`].
    #[must_use]
    pub fn export_oam(&self, program_id: &str) -> OamGraphExport {
        let mut entities = Vec::new();
        let mut relations = Vec::new();
        let mut validation_issues = Vec::new();
        let mut resolved_kinds: HashMap<usize, OamEntityKind> = HashMap::new();

        let Some(prog_indices) = self.program_nodes.get(program_id) else {
            return OamGraphExport {
                schema: OAM_EXPORT_SCHEMA.into(),
                program_id: program_id.to_owned(),
                schema_compliant: true,
                entities,
                relations,
                valid_relation_count: 0,
                invalid_item_count: 0,
                validation_issues,
            };
        };

        let mut sorted_indices = prog_indices.clone();
        sorted_indices
            .sort_by(|&a, &b| self.nodes[a].node.node_id.cmp(&self.nodes[b].node.node_id));

        for &idx in &sorted_indices {
            let idx_node = &self.nodes[idx];
            if idx_node.is_synthetic_hub {
                continue;
            }
            if let Some(entity_kind) = idx_node.node.entity_kind() {
                resolved_kinds.insert(idx, entity_kind);
                entities.push(OamExportNode {
                    node_id: idx_node.node.node_id.clone(),
                    entity_kind,
                    kind: entity_kind.as_str().to_owned(),
                    canonical_key: idx_node.node.canonical_key.clone(),
                    layer: idx_node.layer,
                    scope_distance: idx_node.node.scope_distance,
                    capabilities: idx_node
                        .capabilities
                        .iter()
                        .map(|c| c.label().to_owned())
                        .collect(),
                });
            } else {
                validation_issues.push(OamValidationIssue {
                    code: "unknown_entity_kind".into(),
                    src_node_id: idx_node.node.node_id.clone(),
                    dst_node_id: None,
                    detail: format!(
                        "node kind `{}` is not a recognized OWASP OAM entity kind",
                        idx_node.node.kind
                    ),
                });
            }
        }

        for &src_idx in &sorted_indices {
            let src_node = &self.nodes[src_idx];
            if src_node.is_synthetic_hub {
                continue;
            }
            for edge in &self.adj[src_idx] {
                let dst_node = &self.nodes[edge.dst];
                if dst_node.is_synthetic_hub {
                    continue;
                }
                let Some(rel) = OamRelation::parse_str(&edge.relation) else {
                    validation_issues.push(OamValidationIssue {
                        code: "unknown_relation".into(),
                        src_node_id: src_node.node.node_id.clone(),
                        dst_node_id: Some(dst_node.node.node_id.clone()),
                        detail: format!(
                            "edge relation `{}` is not a canonical OWASP OAM relation",
                            edge.relation
                        ),
                    });
                    continue;
                };
                let (Some(&src_kind), Some(&dst_kind)) =
                    (resolved_kinds.get(&src_idx), resolved_kinds.get(&edge.dst))
                else {
                    validation_issues.push(OamValidationIssue {
                        code: "invalid_oam_triple".into(),
                        src_node_id: src_node.node.node_id.clone(),
                        dst_node_id: Some(dst_node.node.node_id.clone()),
                        detail: format!(
                            "edge `{}` connects node(s) with unrecognized OAM entity kind",
                            edge.relation
                        ),
                    });
                    continue;
                };
                if is_valid_oam_relation(src_kind, rel, dst_kind) {
                    relations.push(OamExportEdge {
                        src_node_id: src_node.node.node_id.clone(),
                        dst_node_id: dst_node.node.node_id.clone(),
                        relation: rel,
                        relation_label: rel.as_str().to_owned(),
                        weight_millis: edge.weight_millis,
                        success_prob: edge.effective_prob(),
                    });
                } else {
                    validation_issues.push(OamValidationIssue {
                        code: "invalid_oam_triple".into(),
                        src_node_id: src_node.node.node_id.clone(),
                        dst_node_id: Some(dst_node.node.node_id.clone()),
                        detail: format!(
                            "OAM triple ({src_kind:?}, {rel:?}, {dst_kind:?}) violates OWASP OAM schema"
                        ),
                    });
                }
            }
        }

        let valid_relation_count = relations.len();
        let invalid_item_count = validation_issues.len();
        let schema_compliant = validation_issues.is_empty();

        OamGraphExport {
            schema: OAM_EXPORT_SCHEMA.into(),
            program_id: program_id.to_owned(),
            schema_compliant,
            entities,
            relations,
            valid_relation_count,
            invalid_item_count,
            validation_issues,
        }
    }

    /// Serializes [`ChainGraph::export_oam`] into pretty-printed OWASP OAM JSON.
    ///
    /// # Errors
    /// Returns [`EvidenceError::Core`] if JSON serialization fails.
    pub fn export_oam_json(&self, program_id: &str) -> Result<String, EvidenceError> {
        let export = self.export_oam(program_id);
        let mut rendered = serde_json::to_string_pretty(&export)
            .map_err(|e| EvidenceError::Core(lodestone_core::CoreError::Json(e)))?;
        rendered.push('\n');
        Ok(rendered)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_chain_finding(
        &self,
        program_id: &str,
        path: &[usize],
        rule_name: &str,
        cap_seq: &[CapabilityTag],
        outcome_label: &str,
        base_cvss: f32,
        severity: &str,
        remediation: &str,
        path_cost_millis: u64,
    ) -> ChainFinding {
        let mut member_ids = Vec::new();
        for &idx in path {
            let n = &self.nodes[idx];
            if n.is_synthetic_hub {
                continue;
            }
            let member = n
                .finding_ref
                .clone()
                .unwrap_or_else(|| n.node.canonical_key.clone());
            if !member_ids.contains(&member) {
                member_ids.push(member);
            }
        }

        let mut capability_path: Vec<String> =
            cap_seq.iter().map(|c| c.label().to_owned()).collect();
        capability_path.push(outcome_label.to_owned());

        // Slight priority bonus for shorter/lower-cost verified paths (bounded in [base, 10.0]).
        let hop_bonus = if path_cost_millis <= 300 {
            0.2_f32
        } else {
            0.0
        };
        let combined_cvss = ((base_cvss + hop_bonus) * 10.0).round() / 10.0;
        let combined_cvss = combined_cvss.clamp(0.0, 10.0);
        let combined_severity = reconcile_severity_with_cvss(severity, combined_cvss);

        let id_material = format!(
            "lodestone.chain/v1|{}|{}|{}",
            program_id,
            rule_name,
            member_ids.join(",")
        );
        let chain_id = format!("chain_{}", &blake3_hex(id_material.as_bytes())[..24]);

        ChainFinding {
            chain_id,
            program_id: program_id.to_owned(),
            member_finding_ids: member_ids,
            capability_path,
            score: ChainScore {
                combined_cvss,
                combined_severity: combined_severity.to_owned(),
                rule_name: rule_name.to_owned(),
            },
            remediation_summary: remediation.to_owned(),
        }
    }

    /// Connects a newly ingested finding to `O(1)` PSL-bounded per-capability-pair synthetic org
    /// hubs, eliminating `O(F^2)` complete-bipartite cliques while preserving exact complementary
    /// capability semantics across all 2-step and 3-step curated rules (`#97`).
    fn link_same_org_boundary_findings(
        &mut self,
        program_id: &str,
        new_node_id: &str,
        new_host: &str,
    ) {
        let Some(boundary_key) = org_boundary_key(new_host) else {
            return;
        };
        let Some(&new_idx) = self.id_to_idx.get(new_node_id) else {
            return;
        };
        let new_mask = self.nodes[new_idx].cap_mask;
        if new_mask == 0 {
            return;
        }

        for &(cap_a, cap_b) in COMPLEMENTARY_CAPABILITY_PAIRS {
            let has_a = (new_mask & cap_a.bit()) != 0;
            let has_b = (new_mask & cap_b.bit()) != 0;
            if !has_a && !has_b {
                continue;
            }
            let hub_key = format!(
                "org_hub:{boundary_key}:{}->{}",
                cap_a.label(),
                cap_b.label()
            );
            let hub_id = deterministic_node_id(program_id, "org_boundary", &hub_key);
            let _ = self.add_node_internal(
                GraphNode {
                    node_id: hub_id.clone(),
                    program_id: program_id.to_owned(),
                    kind: "org_boundary".into(),
                    canonical_key: hub_key,
                    scope_distance: 0,
                    hop_depth: 0,
                    metadata_json: "{}".into(),
                },
                GraphLayer::ExternalAsm,
                &[],
                true,
            );
            if has_a {
                let _ = self.add_edge(GraphEdge {
                    src_node_id: new_node_id.to_owned(),
                    dst_node_id: hub_id.clone(),
                    relation: "SAME_ORG_BOUNDARY".into(),
                    weight_millis: 50,
                });
            }
            if has_b {
                let _ = self.add_edge(GraphEdge {
                    src_node_id: hub_id,
                    dst_node_id: new_node_id.to_owned(),
                    relation: "SAME_ORG_BOUNDARY".into(),
                    weight_millis: 50,
                });
            }
        }
    }
}

/// Reusable epoch-stamped flat-`Vec` Dijkstra scratch buffer (`O(1)` lookup, zero per-source allocs).
struct FlatDijkstraScratch {
    epoch: u32,
    seen_epoch: Vec<u32>,
    dist: Vec<u64>,
    parent: Vec<usize>,
    visited: Vec<usize>,
    heap: BinaryHeap<Reverse<(u64, u8, usize)>>,
}

impl FlatDijkstraScratch {
    fn new(num_nodes: usize) -> Self {
        Self {
            epoch: 0,
            seen_epoch: vec![0; num_nodes],
            dist: vec![u64::MAX; num_nodes],
            parent: vec![usize::MAX; num_nodes],
            visited: Vec::new(),
            heap: BinaryHeap::new(),
        }
    }

    fn reset(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen_epoch.fill(0);
            self.epoch = 1;
        }
        self.visited.clear();
        self.heap.clear();
    }

    fn run_bounded(&mut self, graph: &ChainGraph, start: usize, program_id: &str) {
        self.reset();
        let ep = self.epoch;
        self.seen_epoch[start] = ep;
        self.dist[start] = 0;
        self.parent[start] = start;
        self.visited.push(start);
        self.heap.push(Reverse((0, 0, start)));

        let mut expanded = 0_usize;
        while let Some(Reverse((cost, hops, u))) = self.heap.pop() {
            if expanded >= graph.config.max_nodes_expanded {
                break;
            }
            if self.seen_epoch[u] == ep && cost > self.dist[u] {
                continue;
            }
            expanded += 1;

            if hops >= graph.config.max_hops {
                continue;
            }

            let next_hops = hops.saturating_add(1);
            for edge in &graph.adj[u] {
                let v = edge.dst;
                let v_node = &graph.nodes[v];
                if v_node.node.program_id != program_id
                    || v_node.node.scope_distance > graph.config.max_scope_distance
                {
                    continue;
                }
                let next_cost = cost.saturating_add(u64::from(edge.weight_millis));
                let first_visit = self.seen_epoch[v] != ep;
                if first_visit || next_cost < self.dist[v] {
                    if first_visit {
                        self.seen_epoch[v] = ep;
                        self.visited.push(v);
                    }
                    self.dist[v] = next_cost;
                    self.parent[v] = u;
                    self.heap.push(Reverse((next_cost, next_hops, v)));
                }
            }
        }
    }

    fn reconstruct(&self, start: usize, dst: usize, max_hops: usize) -> Option<Vec<usize>> {
        if self.seen_epoch[dst] != self.epoch {
            return None;
        }
        let mut rev = vec![dst];
        let mut cur = dst;
        let mut steps = 0_usize;
        while cur != start {
            cur = self.parent[cur];
            if cur == usize::MAX {
                return None;
            }
            rev.push(cur);
            steps += 1;
            if steps > max_hops {
                return None;
            }
        }
        rev.reverse();
        Some(rev)
    }
}

fn advance_capability_step(
    mut step: usize,
    node_cap_mask: u32,
    sequence: &[CapabilityTag],
) -> usize {
    while step < sequence.len() && (node_cap_mask & sequence[step].bit()) != 0 {
        step += 1;
    }
    step
}

fn origin_slot_dominated(entries: &[(usize, u16); 2], origin_src: usize, hops: u16) -> bool {
    if entries[0].0 == origin_src {
        return hops >= entries[0].1;
    }
    if entries[1].0 == origin_src {
        return hops >= entries[1].1;
    }
    if entries[0].0 == usize::MAX || entries[1].0 == usize::MAX {
        return false;
    }
    hops >= entries[0].1 && hops >= entries[1].1
}

fn record_origin_visit(entries: &mut [(usize, u16); 2], origin_src: usize, hops: u16) -> bool {
    if entries[0].0 == origin_src {
        if hops >= entries[0].1 {
            return false;
        }
        entries[0].1 = hops;
        return true;
    }
    if entries[1].0 == origin_src {
        if hops >= entries[1].1 {
            return false;
        }
        entries[1].1 = hops;
        return true;
    }
    if entries[0].0 == usize::MAX {
        entries[0] = (origin_src, hops);
        return true;
    }
    if entries[1].0 == usize::MAX {
        entries[1] = (origin_src, hops);
        return true;
    }
    let worst_idx = usize::from(entries[1].1 > entries[0].1);
    if hops >= entries[worst_idx].1 {
        return false;
    }
    entries[worst_idx] = (origin_src, hops);
    true
}

fn prob_from_weight_millis(weight_millis: u32) -> f64 {
    let w = f64::from(weight_millis.max(1));
    (-w / 500.0).exp().clamp(0.05, 0.98)
}

fn sanitize_prob_f32(v: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if v.is_finite() {
        v.clamp(min, max)
    } else {
        fallback.clamp(min, max)
    }
}

fn sanitize_prob_f64(v: f64, fallback: f64, min: f64, max: f64) -> f64 {
    if v.is_finite() {
        v.clamp(min, max)
    } else {
        fallback.clamp(min, max)
    }
}

fn intrinsic_finding_prob(finding: &Finding) -> f64 {
    if let Some(ref receipt) = finding.oracle_receipt {
        let denom = f64::from(receipt.total_positive_attempts().max(1));
        let ratio = f64::from(receipt.positive_passes()) / denom;
        return (0.75 + 0.20 * ratio).clamp(0.05, 0.98);
    }
    match finding.status {
        FindingStatus::Corroborated | FindingStatus::PendingHumanReview => 0.85,
        FindingStatus::DisputedNeedsHumanReview => 0.55,
        FindingStatus::Candidate => 0.45,
        FindingStatus::TransientOrFalsePositive | FindingStatus::SuppressedNoise => 0.05,
    }
}

fn reconcile_severity_with_cvss(base_severity: &str, combined_cvss: f32) -> &'static str {
    let cvss_sev = if combined_cvss >= 9.0 {
        "critical"
    } else if combined_cvss >= 7.0 {
        "high"
    } else if combined_cvss >= 4.0 {
        "medium"
    } else if combined_cvss > 0.0 {
        "low"
    } else {
        "info"
    };
    let rank = |s: &str| match s {
        "critical" => 4_u8,
        "high" => 3,
        "medium" => 2,
        "low" => 1,
        _ => 0,
    };
    if rank(cvss_sev) >= rank(base_severity) {
        cvss_sev
    } else {
        match base_severity {
            "critical" => "critical",
            "high" => "high",
            "medium" => "medium",
            "low" => "low",
            _ => "info",
        }
    }
}

fn collect_ordered_caps(nodes: &[IndexedNode], path: &[usize]) -> Vec<CapabilityTag> {
    let mut out = Vec::new();
    for &idx in path {
        for &cap in &nodes[idx].capabilities {
            if !out.contains(&cap) {
                out.push(cap);
            }
        }
    }
    out
}

fn cross_layer_score(
    layers: &BTreeSet<GraphLayer>,
    caps: &[CapabilityTag],
    path_cost_millis: u64,
) -> (f32, &'static str) {
    let mut score = 7.5_f32;
    if layers.len() >= 3 {
        score += 1.0;
    } else if layers.len() == 2 {
        score += 0.6;
    }
    if caps.contains(&CapabilityTag::KevHighEpssCve)
        || caps.contains(&CapabilityTag::SastCodeExecSink)
        || caps.contains(&CapabilityTag::ShearwallPrivilegePivot)
    {
        score += 0.9;
    }
    if path_cost_millis <= 250 {
        score += 0.2;
    }
    let score = (score.min(9.8) * 10.0).round() / 10.0;
    let sev = reconcile_severity_with_cvss("medium", score);
    (score, sev)
}

fn insert_best_chain(map: &mut BTreeMap<String, ChainFinding>, candidate: ChainFinding) {
    let mut members = candidate.member_finding_ids.clone();
    members.sort();
    let dedup_key = format!("{}|{}", candidate.score.rule_name, members.join(","));
    match map.get(&dedup_key) {
        Some(existing) if existing.score.combined_cvss >= candidate.score.combined_cvss => {}
        _ => {
            map.insert(dedup_key, candidate);
        }
    }
}

/// Computes a deterministic 24-hex node identifier matching `lodestone_core::deterministic_graph_node_id`.
#[must_use]
pub fn deterministic_node_id(program_id: &str, kind: &str, canonical_key: &str) -> String {
    deterministic_graph_node_id(program_id, kind, canonical_key)
}

fn infer_layer_from_node_kind(kind: &str) -> GraphLayer {
    match kind {
        "sast_sink" | "repo" => GraphLayer::IronforgeSast,
        "iac_node" | "iac_control" => GraphLayer::ShearwallIac,
        "cve_prior" => GraphLayer::BoresightCve,
        _ => GraphLayer::ExternalAsm,
    }
}

fn infer_capabilities_from_node(node: &GraphNode) -> Vec<CapabilityTag> {
    let mut caps = BTreeSet::new();
    let mut text_parts = vec![
        node.kind.to_ascii_lowercase(),
        node.canonical_key.to_ascii_lowercase(),
    ];

    if let Ok(serde_json::Value::Object(map)) =
        serde_json::from_str::<serde_json::Value>(&node.metadata_json)
    {
        if map.get("non_cdn").and_then(serde_json::Value::as_bool) == Some(true)
            || map
                .get("is_non_cdn_origin")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
        {
            caps.insert(CapabilityTag::NonCdnOriginIp);
        }
        let kev_true = map.get("kev").and_then(serde_json::Value::as_bool) == Some(true)
            || map.get("kev_active").and_then(serde_json::Value::as_bool) == Some(true);
        let high_epss = map
            .get("epss")
            .and_then(serde_json::Value::as_f64)
            .is_some_and(|e| e.is_finite() && e >= 0.10);
        let high_cvss = map
            .get("cvss")
            .and_then(serde_json::Value::as_f64)
            .is_some_and(|c| c.is_finite() && c >= 7.5);
        if kev_true || high_epss || (node.kind == "cve_prior" && high_cvss) {
            caps.insert(CapabilityTag::KevHighEpssCve);
        }

        // Only inspect string metadata values (never raw JSON keys like `"kev":false` or `"non_cdn":false`).
        for (k, v) in &map {
            if matches!(
                k.as_str(),
                "kev" | "kev_active" | "non_cdn" | "is_non_cdn_origin"
            ) {
                continue;
            }
            if let Some(s) = v.as_str() {
                text_parts.push(s.to_ascii_lowercase());
            }
        }
    } else if !node.metadata_json.trim().is_empty() && node.metadata_json.trim() != "{}" {
        text_parts.push(node.metadata_json.to_ascii_lowercase());
    }

    let blob = text_parts.join(" ");
    caps.extend(infer_capabilities_from_text(&blob, &node.kind));
    caps.into_iter().collect()
}

fn infer_capabilities_from_finding(finding: &Finding) -> Vec<CapabilityTag> {
    let blob = format!(
        "{} {} {} {} {}",
        finding.rule_id,
        finding.matcher_name,
        finding.cwe_id.as_deref().unwrap_or_default(),
        finding.title,
        finding.redacted_evidence
    )
    .to_ascii_lowercase();
    infer_capabilities_from_text(&blob, "finding")
}

fn infer_capabilities_from_text(blob: &str, kind: &str) -> Vec<CapabilityTag> {
    let mut caps = Vec::new();
    if blob.contains("sourcemap") || blob.contains(".js.map") || blob.contains("source_map") {
        caps.push(CapabilityTag::ExposedSourcemap);
    }
    if blob.contains("undocumented")
        || blob.contains("shadow_route")
        || blob.contains("shadow-route")
        || blob.contains("next_action")
        || blob.contains("admin_route")
        || blob.contains("/admin")
    {
        caps.push(CapabilityTag::UndocumentedRoute);
    }
    let has_false_non_cdn = blob.contains("non_cdn\":false")
        || blob.contains("non_cdn\": false")
        || blob.contains("non_cdn=false")
        || blob.contains("non-cdn=false");
    if !has_false_non_cdn
        && (blob.contains("non_cdn") || blob.contains("non-cdn") || blob.contains("origin_ip"))
    {
        caps.push(CapabilityTag::NonCdnOriginIp);
    }
    if kind == "port" || blob.contains("direct_port") || blob.contains("open_port") {
        caps.push(CapabilityTag::DirectServicePort);
    }
    if blob.contains("dangling_cname")
        || blob.contains("dangling-cname")
        || blob.contains("subdomain_takeover")
        || blob.contains("subdomain takeover")
        || blob.contains("takeover")
    {
        caps.push(CapabilityTag::DanglingCnameTakeover);
    }
    if blob.contains("wildcard_cookie")
        || blob.contains("wildcard-cookie")
        || blob.contains("wildcard cookie")
        || blob.contains("wildcard session")
        || blob.contains("parent cookie")
    {
        caps.push(CapabilityTag::WildcardSessionCookie);
    }
    if blob.contains("open_redirect")
        || blob.contains("open-redirect")
        || blob.contains("open redirect")
        || blob.contains("cwe-601")
    {
        caps.push(CapabilityTag::OpenRedirect);
    }
    if blob.contains("oauth_redirect")
        || blob.contains("oauth-redirect")
        || blob.contains("redirect_uri")
    {
        caps.push(CapabilityTag::OAuthRedirectBypass);
    }
    if blob.contains("info_leak")
        || blob.contains("uuid_leak")
        || blob.contains("identifier_leak")
        || blob.contains("cwe-200")
    {
        caps.push(CapabilityTag::InfoLeakIdentifier);
    }
    if blob.contains("bola") || blob.contains("idor") || blob.contains("cwe-639") {
        caps.push(CapabilityTag::BolaIdorRead);
    }
    if blob.contains("cors") || blob.contains("cwe-942") {
        caps.push(CapabilityTag::CorsOriginReflection);
    }
    if blob.contains("jwt") || blob.contains("jwks") || blob.contains("alg:none") {
        caps.push(CapabilityTag::WeakJwtOAuthConfig);
    }
    if kind == "cloud_bucket"
        || blob.contains("s3.amazonaws.com")
        || blob.contains("storage.googleapis.com")
        || blob.contains("cloud_bucket")
    {
        caps.push(CapabilityTag::ExposedCloudBucket);
    }
    if blob.contains("authz_drift")
        || blob.contains("authz-drift")
        || blob.contains("bfla")
        || blob.contains("cwe-862")
        || blob.contains("cwe-863")
    {
        caps.push(CapabilityTag::AuthzDriftSink);
    }
    let has_false_kev = blob.contains("kev\":false")
        || blob.contains("kev\": false")
        || blob.contains("kev=false")
        || blob.contains("kev: false");
    if !has_false_kev
        && (blob.contains("cisa-kev")
            || blob.contains("cisa_kev")
            || blob.contains("kev_active")
            || blob.contains("kev=true")
            || blob.contains("kev:true"))
    {
        caps.push(CapabilityTag::KevHighEpssCve);
    }
    if kind == "iac_control" || blob.contains("shearwall") || blob.contains("iam_assume_role") {
        caps.push(CapabilityTag::ShearwallPrivilegePivot);
    }
    caps
}

fn extract_domain_hint(canonical_key: &str) -> Option<String> {
    let host = canonical_host_key(canonical_key);
    if host.contains('.') || host.contains(':') {
        Some(host)
    } else {
        None
    }
}

fn extract_authority_key(canonical_key: &str) -> Option<String> {
    let trimmed = canonical_key.trim();
    if let Ok(parsed) = Url::parse(trimmed) {
        if let Some(host) = parsed.host_str() {
            let norm_host = canonical_host_key(host);
            if let Some(port) = parsed.port() {
                return Some(format!("{norm_host}:{port}"));
            }
            return Some(norm_host);
        }
    }
    None
}

fn extract_node_url_path(node: &GraphNode) -> Option<String> {
    if let Some(p) = normalize_url_or_path(&node.canonical_key) {
        return Some(p);
    }
    if let Ok(serde_json::Value::Object(map)) =
        serde_json::from_str::<serde_json::Value>(&node.metadata_json)
    {
        for field in ["target_url", "route_pattern", "url", "path"] {
            if let Some(raw) = map.get(field).and_then(serde_json::Value::as_str) {
                if let Some(p) = normalize_url_or_path(raw) {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn normalize_url_or_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(parsed) = Url::parse(trimmed) {
        if matches!(parsed.scheme(), "http" | "https") {
            return normalize_route_pattern(parsed.path());
        }
    }
    if trimmed.starts_with('/') {
        let no_frag = trimmed.split('#').next().unwrap_or(trimmed);
        let no_query = no_frag.split('?').next().unwrap_or(no_frag);
        return normalize_route_pattern(no_query);
    }
    None
}

fn normalize_route_pattern(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let no_frag = trimmed.split('#').next().unwrap_or(trimmed);
    let no_query = no_frag.split('?').next().unwrap_or(no_frag).trim();
    if no_query.is_empty() {
        return None;
    }
    let lower = no_query.to_ascii_lowercase();
    let with_slash = if lower.starts_with('/') {
        lower
    } else {
        format!("/{lower}")
    };
    let collapsed = if with_slash.len() > 1 {
        with_slash.trim_end_matches('/').to_owned()
    } else {
        with_slash
    };
    Some(collapsed)
}

fn route_pattern_matches_path(pattern: &str, path: &str) -> bool {
    let pat_segs: Vec<&str> = pattern.split('/').filter(|s| !s.is_empty()).collect();
    let path_segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    if pat_segs.is_empty() || path_segs.len() < pat_segs.len() {
        return false;
    }
    for (ps, actual) in pat_segs.iter().zip(path_segs.iter()) {
        let is_param =
            ps.starts_with(':') || (ps.starts_with('{') && ps.ends_with('}')) || *ps == "*";
        if !is_param && ps != actual {
            return false;
        }
    }
    true
}

/// Well-known multi-label ccTLD public suffixes and multi-tenant cloud/SaaS suffixes where
/// distinct subdomains belong to different organizations (`#97`).
const MULTI_LABEL_PUBLIC_OR_SHARED_SUFFIXES: &[&str] = &[
    // Multi-label ccTLDs
    "co.uk",
    "org.uk",
    "ac.uk",
    "gov.uk",
    "me.uk",
    "net.uk",
    "co.jp",
    "ne.jp",
    "or.jp",
    "go.jp",
    "ac.jp",
    "com.au",
    "net.au",
    "org.au",
    "edu.au",
    "gov.au",
    "com.br",
    "net.br",
    "org.br",
    "gov.br",
    "co.in",
    "net.in",
    "org.in",
    "gov.in",
    "co.nz",
    "net.nz",
    "org.nz",
    "co.za",
    "com.cn",
    "net.cn",
    "org.cn",
    "com.mx",
    "com.sg",
    "com.hk",
    "com.tw",
    "co.kr",
    "com.tr",
    "com.ar",
    "co.il",
    "com.ua",
    "com.pl",
    "com.my",
    "com.ph",
    "com.vn",
    "co.id",
    "co.th",
    // Multi-tenant cloud / hosting / PaaS suffixes (never share org boundary across tenants!)
    "github.io",
    "gitlab.io",
    "herokuapp.com",
    "appspot.com",
    "web.app",
    "firebaseapp.com",
    "netlify.app",
    "vercel.app",
    "pages.dev",
    "workers.dev",
    "azurewebsites.net",
    "cloudapp.net",
    "cloudfront.net",
    "amazonaws.com",
    "s3.amazonaws.com",
    "storage.googleapis.com",
    "blob.core.windows.net",
    "ondigitalocean.app",
    "fly.dev",
    "onrender.com",
    "railway.app",
    "fastly.net",
    "akamaized.net",
    "myshopify.com",
    "zendesk.com",
    "pantheonsite.io",
    "wpengine.com",
];

fn org_boundary_key(host: &str) -> Option<String> {
    let norm = host
        .trim()
        .trim_start_matches('.')
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if norm.is_empty() {
        return None;
    }
    if let Ok(ip) = norm.parse::<IpAddr>() {
        return Some(format!("ip:{ip}"));
    }
    let labels: Vec<&str> = norm.split('.').collect();
    if labels.iter().any(|l| l.is_empty()) {
        return None;
    }
    if labels.len() == 1 {
        return Some(format!("host:{norm}"));
    }

    // Check longest matching multi-label public/multi-tenant suffix first.
    let mut best_suffix_labels: Option<usize> = None;
    for &suffix in MULTI_LABEL_PUBLIC_OR_SHARED_SUFFIXES {
        let suffix_labels = suffix.split('.').count();
        if norm == suffix {
            // Bare public/shared suffix itself (e.g. "co.uk" or "github.io") is NOT an org!
            return None;
        }
        if let Some(prefix) = norm.strip_suffix(suffix) {
            if prefix.ends_with('.') && best_suffix_labels.is_none_or(|b| suffix_labels > b) {
                best_suffix_labels = Some(suffix_labels);
            }
        }
    }

    let keep_labels = match best_suffix_labels {
        Some(s) => s + 1,
        None => 2,
    };
    if labels.len() < keep_labels {
        return None;
    }
    let start = labels.len() - keep_labels;
    Some(format!("dom:{}", labels[start..].join(".")))
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use lodestone_core::{OracleKind, OracleProofReceipt, Platform, ReplayTripletProof};

    use super::*;

    fn finding(program: &str, key: &str, url: &str, rule: &str, title: &str, cwe: &str) -> Finding {
        Finding {
            finding_key: key.into(),
            program_id: program.into(),
            platform: Platform::HackerOne,
            target_url: url.into(),
            rule_id: rule.into(),
            matcher_name: "m".into(),
            title: title.into(),
            severity: FindingSeverity::Medium,
            status: FindingStatus::Corroborated,
            cwe_id: Some(cwe.into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(5.5),
            redacted_evidence: title.into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_000,
        }
    }

    #[test]
    fn synthesizes_sourcemap_to_undocumented_route_to_ironforge_authz_drift_critical_chain() {
        let mut g = ChainGraph::new();
        let prog = "hackerone:acme";

        let n_map = deterministic_node_id(prog, "finding", "f_sourcemap");
        let n_route =
            deterministic_node_id(prog, "url", "https://app.acme.test/api/v2/admin/export");

        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: n_map.clone(),
                program_id: prog.into(),
                kind: "finding".into(),
                canonical_key: "f_sourcemap".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: r#"{"kind":"sourcemap"}"#.into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::ExposedSourcemap],
        ));
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: n_route.clone(),
                program_id: prog.into(),
                kind: "url".into(),
                canonical_key: "https://app.acme.test/api/v2/admin/export".into(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: r#"{"source":"sourcemap"}"#.into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::UndocumentedRoute],
        ));
        assert!(g.add_edge(GraphEdge {
            src_node_id: n_map,
            dst_node_id: n_route,
            relation: "EMITS_JS".into(),
            weight_millis: 50,
        }));

        g.ingest_ironforge_sink(&IronforgeSinkSignal {
            program_id: prog.into(),
            signal_id: "ironforge:authz-export-42".into(),
            repo_canonical: "repo:github.com/acme/backend".into(),
            route_pattern: "/api/v2/admin/export".into(),
            sink_kind: "authz_drift".into(),
            cwe_id: Some("CWE-862".into()),
            file_path: "src/admin/export.rs".into(),
            line: 42,
            confidence: 0.95,
        });

        let chains = g.synthesize_chains(prog);
        assert!(
            chains.iter().any(|c| {
                c.score.rule_name == "sourcemap_undocumented_route_authz_drift"
                    && c.score.combined_severity == "critical"
                    && c.score.combined_cvss >= 9.0
                    && c.member_finding_ids
                        .contains(&"ironforge:authz-export-42".to_owned())
            }),
            "expected critical sourcemap->route->ironforge chain, got {chains:?}"
        );
    }

    #[test]
    fn synthesizes_dangling_cname_plus_wildcard_cookie_and_origin_kev_and_shearwall_chains() {
        let mut g = ChainGraph::new();
        let prog = "hackerone:acme";

        // 1. Subdomain takeover + wildcard parent cookie across same org boundary.
        let f_takeover = finding(
            prog,
            "finding_takeover_1",
            "https://docs.acme.test/",
            "dangling_cname_takeover",
            "Dangling CNAME Subdomain Takeover on docs.acme.test",
            "CWE-350",
        );
        let f_cookie = finding(
            prog,
            "finding_cookie_1",
            "https://app.acme.test/login",
            "wildcard_cookie_scope",
            "Wildcard Session Cookie Scoped to .acme.test",
            "CWE-1275",
        );
        g.ingest_finding(&f_takeover);
        g.ingest_finding(&f_cookie);

        // 2. Non-CDN origin IP -> direct service port -> boresight KEV CVE + shearwall pivot.
        let n_origin = deterministic_node_id(prog, "ip", "203.0.113.10");
        let n_port = deterministic_node_id(prog, "port", "203.0.113.10:8443");
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: n_origin.clone(),
                program_id: prog.into(),
                kind: "ip".into(),
                canonical_key: "203.0.113.10".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: r#"{"non_cdn":true}"#.into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::NonCdnOriginIp],
        ));
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: n_port.clone(),
                program_id: prog.into(),
                kind: "port".into(),
                canonical_key: "203.0.113.10:8443".into(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: "{}".into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::DirectServicePort],
        ));
        assert!(g.add_edge(GraphEdge {
            src_node_id: n_origin,
            dst_node_id: n_port,
            relation: "SERVES".into(),
            weight_millis: 40,
        }));

        g.ingest_boresight_cve(&BoresightCvePrior {
            program_id: prog.into(),
            asset_key: "203.0.113.10:8443".into(),
            cve_id: "CVE-2025-55555".into(),
            cvss: 9.8,
            epss: 0.94,
            kev: true,
            median_bounty_usd: Some(10_000),
        });
        g.ingest_shearwall_edge(&ShearwallKillEdge {
            program_id: prog.into(),
            control_id: "SW-IAM-001".into(),
            source_resource: "203.0.113.10".into(),
            target_resource: "arn:aws:iam::123456789012:role/prod-admin".into(),
            edge_kind: "IAM_ASSUME_ROLE".into(),
            weight_millis: 60,
            severity: FindingSeverity::Critical,
        });

        // 3. Scope distance >= 2 must be pruned cleanly.
        assert!(!g.add_node(GraphNode {
            node_id: "pruned_far_node".into(),
            program_id: prog.into(),
            kind: "fqdn".into(),
            canonical_key: "thirdparty.unrelated.test".into(),
            scope_distance: 2,
            hop_depth: 2,
            metadata_json: "{}".into(),
        }));

        let chains = g.synthesize_chains(prog);
        assert!(chains.iter().any(|c| c.score.rule_name
            == "dangling_cname_wildcard_cookie_session_hijack"
            && c.score.combined_severity == "critical"));
        assert!(chains
            .iter()
            .any(|c| c.score.rule_name == "origin_bypass_direct_port_kev_cve"
                && c.score.combined_severity == "critical"));
        assert!(chains.iter().any(|c| c.score.rule_name
            == "asm_exposure_to_shearwall_iac_privilege_pivot"
            && c.score.combined_severity == "critical"));
    }

    #[test]
    fn bounded_dijkstra_completes_under_2ms_on_medium_program_graph() {
        let mut g = ChainGraph::new();
        let prog = "hackerone:perf";
        let mut prev_id = None;
        for i in 0..200 {
            let id = deterministic_node_id(prog, "url", &format!("https://app.perf.test/p/{i}"));
            let caps = if i == 0 {
                vec![CapabilityTag::ExposedSourcemap]
            } else if i == 2 {
                vec![CapabilityTag::UndocumentedRoute]
            } else if i == 4 {
                vec![CapabilityTag::AuthzDriftSink]
            } else {
                vec![]
            };
            let _ = g.add_node_with_capabilities(
                GraphNode {
                    node_id: id.clone(),
                    program_id: prog.into(),
                    kind: "url".into(),
                    canonical_key: format!("https://app.perf.test/p/{i}"),
                    scope_distance: 0,
                    hop_depth: 0,
                    metadata_json: "{}".into(),
                },
                GraphLayer::ExternalAsm,
                &caps,
            );
            if let Some(prev) = prev_id {
                let _ = g.add_edge(GraphEdge {
                    src_node_id: prev,
                    dst_node_id: id.clone(),
                    relation: "LINKS".into(),
                    weight_millis: 50,
                });
            }
            prev_id = Some(id);
        }

        let start = Instant::now();
        let chains = g.synthesize_chains(prog);
        let elapsed = start.elapsed();
        assert!(!chains.is_empty());
        assert!(
            elapsed.as_millis() < 20,
            "expected fast bounded synthesis (<2ms release / <20ms debug), got {elapsed:?}"
        );
    }

    #[test]
    fn low_risk_non_kev_cve_and_false_boolean_metadata_do_not_false_positive_escalate() {
        let mut g = ChainGraph::new();
        let prog = "hackerone:lowrisk";

        let n_origin = deterministic_node_id(prog, "ip", "203.0.113.50");
        let n_port = deterministic_node_id(prog, "port", "203.0.113.50:8443");
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: n_origin.clone(),
                program_id: prog.into(),
                kind: "ip".into(),
                canonical_key: "203.0.113.50".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: r#"{"non_cdn":true}"#.into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::NonCdnOriginIp],
        ));
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: n_port.clone(),
                program_id: prog.into(),
                kind: "port".into(),
                canonical_key: "203.0.113.50:8443".into(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: "{}".into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::DirectServicePort],
        ));
        assert!(g.add_edge(GraphEdge {
            src_node_id: n_origin,
            dst_node_id: n_port,
            relation: "SERVES".into(),
            weight_millis: 40,
        }));

        g.ingest_boresight_cve(&BoresightCvePrior {
            program_id: prog.into(),
            asset_key: "203.0.113.50:8443".into(),
            cve_id: "CVE-2024-00001".into(),
            cvss: 3.1,
            epss: 0.002,
            kev: false,
            median_bounty_usd: None,
        });

        let chains = g.synthesize_chains(prog);
        assert!(
            chains.is_empty(),
            "low-risk non-KEV CVE must not synthesize critical chains, got {chains:?}"
        );

        let mut g2 = ChainGraph::new();
        let prog2 = "hackerone:cdn-edge";
        let edge_ip = deterministic_node_id(prog2, "ip", "198.51.100.77");
        let edge_port = deterministic_node_id(prog2, "port", "198.51.100.77:443");
        let edge_cve = deterministic_node_id(prog2, "cve_prior", "CVE-2024-00002");

        assert!(g2.add_node(GraphNode {
            node_id: edge_ip.clone(),
            program_id: prog2.into(),
            kind: "ip".into(),
            canonical_key: "198.51.100.77".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: r#"{"non_cdn":false,"cdn":"cloudflare"}"#.into(),
        }));
        assert!(g2.add_node(GraphNode {
            node_id: edge_port.clone(),
            program_id: prog2.into(),
            kind: "port".into(),
            canonical_key: "198.51.100.77:443".into(),
            scope_distance: 0,
            hop_depth: 1,
            metadata_json: "{}".into(),
        }));
        assert!(g2.add_node(GraphNode {
            node_id: edge_cve.clone(),
            program_id: prog2.into(),
            kind: "cve_prior".into(),
            canonical_key: "CVE-2024-00002".into(),
            scope_distance: 0,
            hop_depth: 1,
            metadata_json: r#"{"cvss":3.0,"epss":0.001,"kev":false}"#.into(),
        }));
        assert!(g2.add_edge(GraphEdge {
            src_node_id: edge_ip,
            dst_node_id: edge_port.clone(),
            relation: "SERVES".into(),
            weight_millis: 40,
        }));
        assert!(g2.add_edge(GraphEdge {
            src_node_id: edge_port,
            dst_node_id: edge_cve,
            relation: "EXPOSES_CVE".into(),
            weight_millis: 100,
        }));

        let chains2 = g2.synthesize_chains(prog2);
        assert!(
            chains2.is_empty(),
            "non_cdn:false + kev:false must not infer capabilities or emit chains, got {chains2:?}"
        );
    }

    #[test]
    fn capability_automaton_finds_3step_chain_despite_cheaper_direct_shortcut() {
        // #97 CRITICAL counterexample: A->C (w=50) must NOT mask A->B->C (w=100)!
        let mut g = ChainGraph::new();
        let prog = "hackerone:shortcut";
        let a = deterministic_node_id(prog, "finding", "f_a");
        let b = deterministic_node_id(prog, "url", "https://app.shortcut.test/admin");
        let c = deterministic_node_id(prog, "sast_sink", "sink_c");

        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: a.clone(),
                program_id: prog.into(),
                kind: "finding".into(),
                canonical_key: "f_a".into(),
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
                canonical_key: "https://app.shortcut.test/admin".into(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: "{}".into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::UndocumentedRoute],
        ));
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: c.clone(),
                program_id: prog.into(),
                kind: "sast_sink".into(),
                canonical_key: "sink_c".into(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: "{}".into(),
            },
            GraphLayer::IronforgeSast,
            &[CapabilityTag::AuthzDriftSink],
        ));

        // Direct cheap shortcut A -> C (weight 50)
        assert!(g.add_edge(GraphEdge {
            src_node_id: a.clone(),
            dst_node_id: c.clone(),
            relation: "MAPS_TO_REPO".into(),
            weight_millis: 50,
        }));
        // Valid 3-step chain A -> B -> C (total weight 100)
        assert!(g.add_edge(GraphEdge {
            src_node_id: a,
            dst_node_id: b.clone(),
            relation: "EMITS_JS".into(),
            weight_millis: 50,
        }));
        assert!(g.add_edge(GraphEdge {
            src_node_id: b,
            dst_node_id: c,
            relation: "MAPS_TO_REPO".into(),
            weight_millis: 50,
        }));

        let chains = g.synthesize_chains(prog);
        assert!(
            chains
                .iter()
                .any(|ch| ch.score.rule_name == "sourcemap_undocumented_route_authz_drift"),
            "3-step chain A->B->C must not be masked by cheaper A->C shortcut; got {chains:?}"
        );
    }

    #[test]
    fn hop_layered_shortest_path_handles_pareto_hops_cycles_disconnected_and_program_isolation() {
        // #97 HIGH counterexample (max_hops=6):
        // S -> X via 6 hops (cost 60) vs S -> X via 1 hop (cost 100), plus X -> T (cost 10).
        // shortest_path(S, T) MUST find S -> X -> T (cost 110, 2 hops)!
        let mut g = ChainGraph::new();
        let prog = "hackerone:pareto";
        let mk = |g: &mut ChainGraph, p: &str, name: &str| {
            let id = deterministic_node_id(p, "url", name);
            let _ = g.add_node_with_capabilities(
                GraphNode {
                    node_id: id.clone(),
                    program_id: p.into(),
                    kind: "url".into(),
                    canonical_key: name.into(),
                    scope_distance: 0,
                    hop_depth: 0,
                    metadata_json: "{}".into(),
                },
                GraphLayer::ExternalAsm,
                &[],
            );
            id
        };

        let s = mk(&mut g, prog, "https://p.test/s");
        let x = mk(&mut g, prog, "https://p.test/x");
        let t = mk(&mut g, prog, "https://p.test/t");
        let disc = mk(&mut g, prog, "https://p.test/disconnected");
        let other_prog_node = mk(&mut g, "hackerone:other", "https://other.test/x");

        // 6-hop cheap chain S -> m1 -> m2 -> m3 -> m4 -> m5 -> X (each edge weight 10 = total 60)
        let mut prev = s.clone();
        for i in 1..=5 {
            let mid = mk(&mut g, prog, &format!("https://p.test/m{i}"));
            assert!(g.add_edge(GraphEdge {
                src_node_id: prev,
                dst_node_id: mid.clone(),
                relation: "SERVES".into(),
                weight_millis: 10,
            }));
            prev = mid;
        }
        assert!(g.add_edge(GraphEdge {
            src_node_id: prev,
            dst_node_id: x.clone(),
            relation: "SERVES".into(),
            weight_millis: 10,
        }));
        // Direct 1-hop expensive edge S -> X (weight 100) + X -> T (weight 10) + cycle T -> S (weight 5)
        assert!(g.add_edge(GraphEdge {
            src_node_id: s.clone(),
            dst_node_id: x.clone(),
            relation: "SERVES".into(),
            weight_millis: 100,
        }));
        assert!(g.add_edge(GraphEdge {
            src_node_id: x.clone(),
            dst_node_id: t.clone(),
            relation: "SERVES".into(),
            weight_millis: 10,
        }));
        assert!(g.add_edge(GraphEdge {
            src_node_id: t.clone(),
            dst_node_id: s.clone(),
            relation: "SERVES".into(),
            weight_millis: 5,
        }));
        // Cross-program edge must be rejected!
        assert!(!g.add_edge(GraphEdge {
            src_node_id: s.clone(),
            dst_node_id: other_prog_node.clone(),
            relation: "SERVES".into(),
            weight_millis: 1,
        }));

        let (cost, path) = g
            .shortest_path(prog, &s, &t)
            .expect("S->X->T reachable in 2 hops");
        assert_eq!(cost, 110);
        assert_eq!(path, vec![s.clone(), x, t]);

        // Disconnected and cross-program queries return None cleanly.
        assert!(g.shortest_path(prog, &s, &disc).is_none());
        assert!(g.shortest_path(prog, &s, &other_prog_node).is_none());
        assert!(g
            .shortest_path("hackerone:other", &s, &other_prog_node)
            .is_none());
    }

    #[test]
    fn nan_weights_psl_org_boundaries_exact_asset_matching_and_cvss_severity_reconciliation() {
        let mut g = ChainGraph::new();
        let prog = "hackerone:hygiene";

        // 1. PSL org-boundary safety: victim.co.uk vs other.co.uk and a.github.io vs b.github.io MUST NOT link!
        let f_uk_1 = finding(
            prog,
            "f_uk_1",
            "https://victim.co.uk/",
            "dangling_cname_takeover",
            "Dangling CNAME Subdomain Takeover",
            "CWE-350",
        );
        let f_uk_2 = finding(
            prog,
            "f_uk_2",
            "https://other.co.uk/login",
            "wildcard_cookie_scope",
            "Wildcard Session Cookie",
            "CWE-1275",
        );
        let f_gh_1 = finding(
            prog,
            "f_gh_1",
            "https://org1.github.io/",
            "dangling_cname_takeover",
            "Dangling CNAME Subdomain Takeover",
            "CWE-350",
        );
        let f_gh_2 = finding(
            prog,
            "f_gh_2",
            "https://org2.github.io/login",
            "wildcard_cookie_scope",
            "Wildcard Session Cookie",
            "CWE-1275",
        );
        g.ingest_finding(&f_uk_1);
        g.ingest_finding(&f_uk_2);
        g.ingest_finding(&f_gh_1);
        g.ingest_finding(&f_gh_2);
        assert!(
            g.synthesize_chains(prog).is_empty(),
            "unrelated co.uk and github.io tenants must never cross-link"
        );

        // 2. Exact asset matching: "1.2.3.4" must NOT match "1.2.3.40", and empty keys match nothing!
        let ip_40 = deterministic_node_id(prog, "ip", "1.2.3.40");
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: ip_40.clone(),
                program_id: prog.into(),
                kind: "ip".into(),
                canonical_key: "1.2.3.40".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::NonCdnOriginIp],
        ));
        g.ingest_shearwall_edge(&ShearwallKillEdge {
            program_id: prog.into(),
            control_id: "SW-PREFIX-CHECK".into(),
            source_resource: "1.2.3.4".into(),
            target_resource: "role/admin".into(),
            edge_kind: "IAM_ASSUME_ROLE".into(),
            weight_millis: 50,
            severity: FindingSeverity::Critical,
        });
        g.ingest_shearwall_edge(&ShearwallKillEdge {
            program_id: prog.into(),
            control_id: "SW-EMPTY-CHECK".into(),
            source_resource: "".into(),
            target_resource: "role/admin".into(),
            edge_kind: "IAM_ASSUME_ROLE".into(),
            weight_millis: 50,
            severity: FindingSeverity::Critical,
        });
        g.ingest_boresight_cve(&BoresightCvePrior {
            program_id: prog.into(),
            asset_key: "".into(),
            cve_id: "CVE-2025-EMPTY".into(),
            cvss: 9.8,
            epss: 0.9,
            kev: true,
            median_bounty_usd: None,
        });
        assert!(g.synthesize_chains(prog).is_empty());

        // 3. NaN confidence & NaN EPSS/CVSS must NOT yield top-priority weights or KEV escalation!
        let route_id = deterministic_node_id(prog, "url", "https://nan.test/api/v1/item");
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: route_id.clone(),
                program_id: prog.into(),
                kind: "url".into(),
                canonical_key: "https://nan.test/api/v1/item".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::UndocumentedRoute],
        ));
        g.ingest_ironforge_sink(&IronforgeSinkSignal {
            program_id: prog.into(),
            signal_id: "ironforge:nan-sink".into(),
            repo_canonical: "repo:nan".into(),
            route_pattern: "/api/v1/item".into(),
            sink_kind: "sql_injection".into(),
            cwe_id: Some("CWE-89".into()),
            file_path: "src/db.rs".into(),
            line: 10,
            confidence: f32::NAN,
        });
        let nan_sink_id = deterministic_node_id(prog, "sast_sink", "ironforge:nan-sink");
        let (nan_weight, _) = g
            .shortest_path(prog, &route_id, &nan_sink_id)
            .expect("path exists");
        assert!(
            nan_weight >= 450,
            "NaN confidence must receive conservative high weight (>=450), got {nan_weight}"
        );

        g.ingest_boresight_cve(&BoresightCvePrior {
            program_id: prog.into(),
            asset_key: "1.2.3.40".into(),
            cve_id: "CVE-2025-NAN".into(),
            cvss: f32::NAN,
            epss: f64::NAN,
            kev: false,
            median_bounty_usd: None,
        });
        let nan_cve_id = deterministic_node_id(prog, "cve_prior", "1.2.3.40:CVE-2025-NAN");
        let (cve_w, _) = g
            .shortest_path(prog, &ip_40, &nan_cve_id)
            .expect("cve edge exists");
        assert_eq!(cve_w, 400, "NaN EPSS must yield conservative weight 400");

        // 4. CVSS 9.0 reconciliation: weak_jwt_oauth_to_authz_drift (base 8.8 + hop_bonus 0.2 = 9.0 => "critical").
        let mut g_jwt = ChainGraph::new();
        let p_jwt = "hackerone:jwt";
        let f_jwt = finding(
            p_jwt,
            "f_jwt",
            "https://auth.jwt.test/token",
            "weak_jwt_alg_none",
            "Weak JWT alg:none Verification",
            "CWE-347",
        );
        let f_authz = finding(
            p_jwt,
            "f_authz",
            "https://api.jwt.test/admin",
            "authz_drift_bfla",
            "Authorization Drift BFLA",
            "CWE-862",
        );
        g_jwt.ingest_finding(&f_jwt);
        g_jwt.ingest_finding(&f_authz);
        let jwt_chains = g_jwt.synthesize_chains(p_jwt);
        let jwt_chain = jwt_chains
            .iter()
            .find(|c| c.score.rule_name == "weak_jwt_oauth_to_authz_drift")
            .expect("jwt chain");
        assert!((jwt_chain.score.combined_cvss - 9.0).abs() < 1e-6);
        assert_eq!(jwt_chain.score.combined_severity, "critical");
    }

    #[test]
    fn bayesian_noisy_or_proves_exact_multipath_risk_accumulation_and_kev_floor() {
        let mut g = ChainGraph::new();
        let prog = "hackerone:bayes";

        let s1 = deterministic_node_id(prog, "finding", "entry_1");
        let s2 = deterministic_node_id(prog, "finding", "entry_2");
        let sink = deterministic_node_id(prog, "sast_sink", "critical_sink");

        for (id, key) in [(&s1, "entry_1"), (&s2, "entry_2")] {
            assert!(g.add_node_with_capabilities(
                GraphNode {
                    node_id: id.clone(),
                    program_id: prog.into(),
                    kind: "finding".into(),
                    canonical_key: key.into(),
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
                canonical_key: "critical_sink".into(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: "{}".into(),
            },
            GraphLayer::IronforgeSast,
            &[CapabilityTag::AuthzDriftSink],
        ));

        // Path 1 alone: p = 0.50 => P(sink) = 0.50.
        assert!(g.add_edge_with_probability(
            GraphEdge {
                src_node_id: s1,
                dst_node_id: sink.clone(),
                relation: "MAPS_TO_REPO".into(),
                weight_millis: 100,
            },
            0.50,
        ));
        let prop = BayesianRiskPropagator::new();
        let r1 = prop.propagate(&g, prog);
        assert!(r1.is_acyclic);
        assert_eq!(r1.iterations, 1);
        let p_single = r1.node_marginals[&sink];
        assert!((p_single - 0.50).abs() < 1e-9);

        // Add independent second path: p = 0.60 =>
        // Exact Noisy-OR: P(sink) = 1 - (1 - 0.50)*(1 - 0.60) = 1 - 0.20 = 0.80 > 0.50!
        assert!(g.add_edge_with_probability(
            GraphEdge {
                src_node_id: s2,
                dst_node_id: sink.clone(),
                relation: "MAPS_TO_REPO".into(),
                weight_millis: 100,
            },
            0.60,
        ));
        let r2 = prop.propagate(&g, prog);
        let p_multi = r2.node_marginals[&sink];
        assert!(
            (p_multi - 0.80).abs() < 1e-9,
            "multi-path Noisy-OR must accumulate to exact 0.80, got {p_multi}"
        );
        assert!(p_multi > p_single);
        assert!((r2.any_sink_compromise_prob - 0.80).abs() < 1e-9);

        // Verify KEV floor `max(epss, 0.85)` and OracleProofReceipt probability boost.
        let ip = deterministic_node_id(prog, "ip", "203.0.113.88");
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: ip.clone(),
                program_id: prog.into(),
                kind: "ip".into(),
                canonical_key: "203.0.113.88".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::NonCdnOriginIp],
        ));
        g.ingest_boresight_cve(&BoresightCvePrior {
            program_id: prog.into(),
            asset_key: "203.0.113.88".into(),
            cve_id: "CVE-2025-KEV".into(),
            cvss: 9.0,
            epss: 0.20,
            kev: true,
            median_bounty_usd: None,
        });
        let cve_id = deterministic_node_id(prog, "cve_prior", "203.0.113.88:CVE-2025-KEV");
        let r_kev = prop.propagate(&g, prog);
        assert!(
            (r_kev.node_marginals[&cve_id] - 0.85).abs() < 1e-9,
            "KEV with epss=0.20 must floor at 0.85, got {}",
            r_kev.node_marginals[&cve_id]
        );

        // Cyclic subgraph converges monotonically inside [0, 1] with zero NaN.
        let mut g_cyc = ChainGraph::new();
        let p_cyc = "hackerone:cyc";
        let mut f_with_receipt = finding(
            p_cyc,
            "f_rec",
            "https://cyc.test/admin",
            "bola_admin",
            "Corroborated BOLA",
            "CWE-639",
        );
        f_with_receipt.oracle_receipt = Some(
            OracleProofReceipt::from_verified_triplet(
                OracleKind::HttpDifferentialReplay,
                &ReplayTripletProof {
                    positive_passes: 3,
                    total_positive_attempts: 3,
                    negative_control_rejected: true,
                    scope_allowed: true,
                    evidence_sha256: "a".repeat(64),
                    transcript_blake3: "b".repeat(64),
                    repro_recipe: "curl -sS https://cyc.test/admin".into(),
                },
            )
            .expect("receipt"),
        );
        g_cyc.ingest_finding(&f_with_receipt);
        let r_cyc = prop.propagate(&g_cyc, p_cyc);
        assert!(r_cyc.converged);
        assert!(r_cyc
            .node_marginals
            .values()
            .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p)));
    }

    #[test]
    fn dinic_min_cut_identifies_exact_single_choke_point_over_multi_entry_multi_sink_bowtie() {
        // Bowtie attack graph:
        //   E1 (effort 20) ─┐               ┌─> T1 (effort 25)
        //                   ├─> CHOKE (10) ─┤
        //   E2 (effort 20) ─┘               └─> T2 (effort 25)
        // Cutting {E1, E2} costs 40; cutting {T1, T2} costs 50;
        // Dinic Min-Cut MUST pick the single choke point {CHOKE} with total_cut_effort = 10
        // and risk_eliminated_pct = 100.0%!
        let mut g = ChainGraph::new();
        let prog = "hackerone:bowtie";

        let mk = |g: &mut ChainGraph,
                  kind: &str,
                  key: &str,
                  layer: GraphLayer,
                  caps: &[CapabilityTag]| {
            let id = deterministic_node_id(prog, kind, key);
            assert!(g.add_node_with_capabilities(
                GraphNode {
                    node_id: id.clone(),
                    program_id: prog.into(),
                    kind: kind.into(),
                    canonical_key: key.into(),
                    scope_distance: 0,
                    hop_depth: 0,
                    metadata_json: "{}".into(),
                },
                layer,
                caps,
            ));
            id
        };

        let e1 = mk(
            &mut g,
            "finding",
            "e1_sourcemap",
            GraphLayer::ExternalAsm,
            &[CapabilityTag::ExposedSourcemap],
        );
        let e2 = mk(
            &mut g,
            "finding",
            "e2_weak_jwt",
            GraphLayer::ExternalAsm,
            &[CapabilityTag::WeakJwtOAuthConfig],
        );
        let choke = mk(
            &mut g,
            "finding",
            "mid_choke_gateway",
            GraphLayer::ExternalAsm,
            &[CapabilityTag::DirectServicePort],
        );
        let t1 = mk(
            &mut g,
            "sast_sink",
            "t1_authz_sink",
            GraphLayer::IronforgeSast,
            &[CapabilityTag::AuthzDriftSink],
        );
        let t2 = mk(
            &mut g,
            "sast_sink",
            "t2_exec_sink",
            GraphLayer::IronforgeSast,
            &[CapabilityTag::SastCodeExecSink],
        );

        assert!(g.set_node_remediation_effort(&e1, 20));
        assert!(g.set_node_remediation_effort(&e2, 20));
        assert!(g.set_node_remediation_effort(&choke, 10));
        assert!(g.set_node_remediation_effort(&t1, 25));
        assert!(g.set_node_remediation_effort(&t2, 25));

        for (u, v, p) in [
            (&e1, &choke, 0.70),
            (&e2, &choke, 0.60),
            (&choke, &t1, 0.80),
            (&choke, &t2, 0.90),
        ] {
            assert!(g.add_edge_with_probability(
                GraphEdge {
                    src_node_id: u.clone(),
                    dst_node_id: v.clone(),
                    relation: "MAPS_TO_REPO".into(),
                    weight_millis: 50,
                },
                p,
            ));
        }

        let analyzer = ChokePointMinCutAnalyzer::new();
        let start = Instant::now();
        let plan = analyzer.analyze(&g, prog);
        let elapsed = start.elapsed();

        assert!(elapsed.as_millis() < 10);
        assert!(plan.complete_cut_possible);
        assert_eq!(plan.min_cut_nodes, vec![choke.clone()]);
        assert_eq!(plan.min_cut_canonical_keys, vec!["mid_choke_gateway"]);
        assert_eq!(plan.total_cut_effort, 10);
        assert!(plan.baseline_sink_risk > 1.0);
        assert!(plan.residual_sink_risk.abs() < 1e-12);
        assert!((plan.risk_eliminated_pct - 100.0).abs() < 1e-9);

        // Choke point must rank #1 in counterfactual single-node risk drop!
        let top = plan.choke_point_rankings.first().expect("top ranking");
        assert_eq!(top.node_id, choke);
        assert!(top.in_min_cut);
        assert!((top.counterfactual_risk_drop_pct - 100.0).abs() < 1e-9);
        assert!(top.roi_score > 0.1);
    }

    #[test]
    fn oam_export_validates_compliant_triples_and_flags_schema_violations() {
        let mut g = ChainGraph::new();
        let prog = "hackerone:oam";

        let n_fqdn = deterministic_node_id(prog, "fqdn", "api.oam.test");
        let n_ip = deterministic_node_id(prog, "ip", "203.0.113.20");
        let n_port = deterministic_node_id(prog, "port", "203.0.113.20:443");
        let n_cve = deterministic_node_id(prog, "cve_prior", "CVE-2025-10001");

        assert!(g.add_node(GraphNode {
            node_id: n_fqdn.clone(),
            program_id: prog.into(),
            kind: "fqdn".into(),
            canonical_key: "api.oam.test".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: "{}".into(),
        }));
        assert!(g.add_node(GraphNode {
            node_id: n_ip.clone(),
            program_id: prog.into(),
            kind: "ip".into(),
            canonical_key: "203.0.113.20".into(),
            scope_distance: 0,
            hop_depth: 1,
            metadata_json: "{}".into(),
        }));
        assert!(g.add_node(GraphNode {
            node_id: n_port.clone(),
            program_id: prog.into(),
            kind: "port".into(),
            canonical_key: "203.0.113.20:443".into(),
            scope_distance: 0,
            hop_depth: 1,
            metadata_json: "{}".into(),
        }));
        assert!(g.add_node(GraphNode {
            node_id: n_cve.clone(),
            program_id: prog.into(),
            kind: "cve_prior".into(),
            canonical_key: "CVE-2025-10001".into(),
            scope_distance: 0,
            hop_depth: 1,
            metadata_json: "{}".into(),
        }));

        assert!(g.add_edge(GraphEdge {
            src_node_id: n_fqdn.clone(),
            dst_node_id: n_ip.clone(),
            relation: "RESOLVES_TO".into(),
            weight_millis: 20,
        }));
        assert!(g.add_edge(GraphEdge {
            src_node_id: n_ip.clone(),
            dst_node_id: n_port.clone(),
            relation: "EXPOSES_SERVICE".into(),
            weight_millis: 20,
        }));
        assert!(g.add_edge(GraphEdge {
            src_node_id: n_port.clone(),
            dst_node_id: n_cve,
            relation: "EXPOSES_CVE".into(),
            weight_millis: 30,
        }));

        let valid_json = export_oam_json(&g, prog).expect("oam json");
        let parsed: OamGraphExport = serde_json::from_str(&valid_json).expect("valid export dto");
        assert_eq!(parsed.schema, OAM_EXPORT_SCHEMA);
        assert!(parsed.schema_compliant);
        assert_eq!(parsed.entities.len(), 4);
        assert_eq!(parsed.valid_relation_count, 3);
        assert_eq!(parsed.invalid_item_count, 0);

        // Now add an invalid OAM triple (IpAddress --RESOLVES_TO--> Fqdn is reversed/illegal!).
        assert!(g.add_edge(GraphEdge {
            src_node_id: n_ip,
            dst_node_id: n_fqdn,
            relation: "RESOLVES_TO".into(),
            weight_millis: 50,
        }));
        let invalid_export = g.export_oam(prog);
        assert!(!invalid_export.schema_compliant);
        assert_eq!(invalid_export.valid_relation_count, 3);
        assert_eq!(invalid_export.invalid_item_count, 1);
        assert_eq!(
            invalid_export.validation_issues[0].code,
            "invalid_oam_triple"
        );
    }

    #[test]
    fn capability_tag_entry_and_sink_classifiers_and_dense_org_findings_stay_linear() {
        assert!(CapabilityTag::ExposedSourcemap.is_entry_capability());
        assert!(!CapabilityTag::AuthzDriftSink.is_entry_capability());
        assert!(CapabilityTag::AuthzDriftSink.is_high_impact_sink());
        assert!(!CapabilityTag::ExposedSourcemap.is_high_impact_sink());

        // Stress test #97 perf fix: 400 complementary findings on the same org boundary MUST stay
        // O(F) edges (not 200*200 = 40,000 clique edges!) and synthesize cleanly in milliseconds.
        let mut g = ChainGraph::new();
        let prog = "hackerone:dense-org";
        for i in 0..200 {
            g.ingest_finding(&finding(
                prog,
                &format!("takeover_{i}"),
                &format!("https://sub{i}.megacorp.test/"),
                "dangling_cname_takeover",
                "Dangling CNAME Subdomain Takeover",
                "CWE-350",
            ));
            g.ingest_finding(&finding(
                prog,
                &format!("cookie_{i}"),
                &format!("https://app{i}.megacorp.test/login"),
                "wildcard_cookie_scope",
                "Wildcard Session Cookie",
                "CWE-1275",
            ));
        }
        assert!(
            g.edge_count() < 5_000,
            "O(F) org hubs must prevent quadratic cliques, got {} edges",
            g.edge_count()
        );
        let t0 = Instant::now();
        let chains = g.synthesize_chains(prog);
        assert!(!chains.is_empty());
        assert!(
            t0.elapsed().as_millis() < 50,
            "expected multi-source automaton synthesis < 50ms even in debug, got {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn dinic_min_cut_parallel_paths_effort_overrides_and_empty_disconnected_cases() {
        // 1. Empty / unknown program returns clean zeroed plan.
        let g_empty = ChainGraph::new();
        let empty_plan = ChokePointMinCutAnalyzer::new().analyze(&g_empty, "missing:prog");
        assert!(empty_plan.complete_cut_possible);
        assert!(empty_plan.min_cut_nodes.is_empty());
        assert_eq!(empty_plan.total_cut_effort, 0);

        // 2. Two independent parallel paths: E1 -> M1 -> T1 and E2 -> M2 -> T2
        //    Requires a 2-node cut {M1, M2} (each cheaper than E or T).
        let mut g = ChainGraph::new();
        let prog = "hackerone:parallel";
        let mk = |g: &mut ChainGraph, kind: &str, key: &str, caps: &[CapabilityTag]| {
            let id = deterministic_node_id(prog, kind, key);
            assert!(g.add_node_with_capabilities(
                GraphNode {
                    node_id: id.clone(),
                    program_id: prog.into(),
                    kind: kind.into(),
                    canonical_key: key.into(),
                    scope_distance: 0,
                    hop_depth: 0,
                    metadata_json: "{}".into(),
                },
                GraphLayer::ExternalAsm,
                caps,
            ));
            id
        };

        let e1 = mk(&mut g, "finding", "e1", &[CapabilityTag::ExposedSourcemap]);
        let e2 = mk(
            &mut g,
            "finding",
            "e2",
            &[CapabilityTag::WeakJwtOAuthConfig],
        );
        let m1 = mk(&mut g, "finding", "m1", &[CapabilityTag::UndocumentedRoute]);
        let m2 = mk(&mut g, "finding", "m2", &[CapabilityTag::DirectServicePort]);
        let t1 = mk(&mut g, "sast_sink", "t1", &[CapabilityTag::AuthzDriftSink]);
        let t2 = mk(
            &mut g,
            "sast_sink",
            "t2",
            &[CapabilityTag::SastCodeExecSink],
        );

        for (u, v) in [(&e1, &m1), (&m1, &t1), (&e2, &m2), (&m2, &t2)] {
            assert!(g.add_edge_with_probability(
                GraphEdge {
                    src_node_id: u.clone(),
                    dst_node_id: v.clone(),
                    relation: "MAPS_TO_REPO".into(),
                    weight_millis: 50,
                },
                0.8,
            ));
        }

        let mut effort_overrides = BTreeMap::new();
        effort_overrides.insert("e1".into(), 50);
        effort_overrides.insert("e2".into(), 50);
        effort_overrides.insert("m1".into(), 7);
        effort_overrides.insert("m2".into(), 9);
        effort_overrides.insert("t1".into(), 40);
        effort_overrides.insert("t2".into(), 40);

        let analyzer = ChokePointMinCutAnalyzer::with_config(MinCutConfig {
            effort_overrides,
            ..MinCutConfig::default()
        });
        assert_eq!(analyzer.config().max_counterfactual_candidates, 128);
        let plan = analyzer.analyze(&g, prog);
        assert!(plan.complete_cut_possible);
        assert_eq!(plan.min_cut_nodes.len(), 2);
        assert!(plan.min_cut_nodes.contains(&m1));
        assert!(plan.min_cut_nodes.contains(&m2));
        assert_eq!(plan.total_cut_effort, 16);
        assert!((plan.risk_eliminated_pct - 100.0).abs() < 1e-9);

        // 3. Disconnected entry & sink produces zero cut effort.
        let mut g_disc = ChainGraph::new();
        let _ = g_disc.add_node_with_capabilities(
            GraphNode {
                node_id: "d_entry".into(),
                program_id: "p:disc".into(),
                kind: "finding".into(),
                canonical_key: "d_entry".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::OpenRedirect],
        );
        let _ = g_disc.add_node_with_capabilities(
            GraphNode {
                node_id: "d_sink".into(),
                program_id: "p:disc".into(),
                kind: "sast_sink".into(),
                canonical_key: "d_sink".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            },
            GraphLayer::IronforgeSast,
            &[CapabilityTag::SastCodeExecSink],
        );
        let disc_plan = ChokePointMinCutAnalyzer::new().analyze(&g_disc, "p:disc");
        assert!(disc_plan.complete_cut_possible);
        assert!(disc_plan.min_cut_nodes.is_empty());
        assert_eq!(disc_plan.total_cut_effort, 0);
    }

    #[test]
    fn bayesian_config_sanitization_leak_prob_and_counterfactual_exclusion() {
        let prop = BayesianRiskPropagator::with_config(BayesianRiskConfig {
            leak_prob: 0.10,
            entry_prior: 0.80,
            max_iterations: 0,
            convergence_eps: f64::NAN,
        });
        assert!((prop.config().leak_prob - 0.10).abs() < 1e-12);
        assert!((prop.config().entry_prior - 0.80).abs() < 1e-12);
        assert_eq!(prop.config().max_iterations, 1);

        let mut g = ChainGraph::new();
        let prog = "hackerone:leak";
        let s = deterministic_node_id(prog, "finding", "s");
        let t = deterministic_node_id(prog, "sast_sink", "t");
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: s.clone(),
                program_id: prog.into(),
                kind: "finding".into(),
                canonical_key: "s".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::OpenRedirect],
        ));
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: t.clone(),
                program_id: prog.into(),
                kind: "sast_sink".into(),
                canonical_key: "t".into(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: "{}".into(),
            },
            GraphLayer::IronforgeSast,
            &[CapabilityTag::SastCodeExecSink],
        ));
        assert!(g.add_edge_with_probability(
            GraphEdge {
                src_node_id: s.clone(),
                dst_node_id: t.clone(),
                relation: "MAPS_TO_REPO".into(),
                weight_millis: 100,
            },
            0.50,
        ));

        // P(t) = 1 - (1 - 0.10) * (1 - 0.80 * 0.50) = 1 - 0.90 * 0.60 = 0.46
        let rep = prop.propagate(&g, prog);
        assert!((rep.node_marginals[&t] - 0.46).abs() < 1e-9);

        // Counterfactual exclusion of entry `s` leaves only background leak 0.10.
        let mut excl = BTreeSet::new();
        excl.insert(s);
        let cf = prop.propagate_excluding_nodes(&g, prog, &excl);
        assert!((cf.node_marginals[&t] - 0.10).abs() < 1e-9);
    }

    #[test]
    fn ironforge_parameterized_routes_prefix_boundaries_and_general_cross_layer_escalation() {
        let mut g = ChainGraph::new();
        let prog = "hackerone:routes";

        let u_match = deterministic_node_id(prog, "url", "https://api.r.test/api/v2/users/42");
        let u_no_match =
            deterministic_node_id(prog, "url", "https://api.r.test/api/v2/users_admin/42");
        let u_entry = deterministic_node_id(prog, "finding", "f_cors_entry");

        for (id, key, caps) in [
            (
                &u_match,
                "https://api.r.test/api/v2/users/42",
                vec![CapabilityTag::InfoLeakIdentifier],
            ),
            (
                &u_no_match,
                "https://api.r.test/api/v2/users_admin/42",
                vec![],
            ),
            (
                &u_entry,
                "f_cors_entry",
                vec![CapabilityTag::CorsOriginReflection],
            ),
        ] {
            assert!(g.add_node_with_capabilities(
                GraphNode {
                    node_id: id.clone(),
                    program_id: prog.into(),
                    kind: if key == "f_cors_entry" {
                        "finding"
                    } else {
                        "url"
                    }
                    .into(),
                    canonical_key: key.into(),
                    scope_distance: 0,
                    hop_depth: 0,
                    metadata_json: "{}".into(),
                },
                GraphLayer::ExternalAsm,
                &caps,
            ));
        }
        assert!(g.add_edge(GraphEdge {
            src_node_id: u_entry.clone(),
            dst_node_id: u_match.clone(),
            relation: "SERVES".into(),
            weight_millis: 40,
        }));

        g.ingest_ironforge_sink(&IronforgeSinkSignal {
            program_id: prog.into(),
            signal_id: "ironforge:param-rce".into(),
            repo_canonical: "repo:r".into(),
            route_pattern: "/api/v2/users/:id".into(),
            sink_kind: "rce".into(),
            cwe_id: Some("CWE-78".into()),
            file_path: "src/users.rs".into(),
            line: 99,
            confidence: 0.90,
        });

        let sink_id = deterministic_node_id(prog, "sast_sink", "ironforge:param-rce");
        assert!(g.shortest_path(prog, &u_match, &sink_id).is_some());
        assert!(
            g.shortest_path(prog, &u_no_match, &sink_id).is_none(),
            "segment boundary must prevent /api/v2/users/:id matching /api/v2/users_admin/42"
        );

        // CorsOriginReflection (ExternalAsm) -> InfoLeakIdentifier -> SastCodeExecSink (IronforgeSast)
        // triggers Stage 2 general cross-layer escalation!
        let chains = g.synthesize_chains(prog);
        assert!(
            chains
                .iter()
                .any(|c| c.score.rule_name == "cross_layer_dijkstra_escalation"),
            "expected general cross-layer escalation chain, got {chains:?}"
        );
    }

    #[test]
    fn oam_export_flags_unknown_entity_kind_unknown_relation_and_handles_empty_program() {
        let mut g = ChainGraph::new();
        let empty = g.export_oam("empty:prog");
        assert!(empty.schema_compliant);
        assert!(empty.entities.is_empty());

        let prog = "hackerone:oam-issues";
        let n1 = deterministic_node_id(prog, "custom_widget", "w1");
        let n2 = deterministic_node_id(prog, "fqdn", "a.test");
        assert!(g.add_node(GraphNode {
            node_id: n1.clone(),
            program_id: prog.into(),
            kind: "custom_widget".into(),
            canonical_key: "w1".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: "{}".into(),
        }));
        assert!(g.add_node(GraphNode {
            node_id: n2.clone(),
            program_id: prog.into(),
            kind: "fqdn".into(),
            canonical_key: "a.test".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: "{}".into(),
        }));
        assert!(g.add_edge(GraphEdge {
            src_node_id: n1,
            dst_node_id: n2,
            relation: "NON_STANDARD_REL".into(),
            weight_millis: 50,
        }));

        let export = g.export_oam(prog);
        assert!(!export.schema_compliant);
        assert!(export
            .validation_issues
            .iter()
            .any(|i| i.code == "unknown_entity_kind"));
        assert!(export
            .validation_issues
            .iter()
            .any(|i| i.code == "unknown_relation"));
    }

    #[test]
    fn curated_chain_rejects_single_node_zero_hop_and_hub_bounce_self_chains() {
        let mut g = ChainGraph::new();
        let prog = "hackerone:selfchain";

        // A single Medium finding whose rule/title mentions BOTH `open_redirect` and
        // `redirect_uri` acquires both CapabilityTag::OpenRedirect and
        // CapabilityTag::OAuthRedirectBypass on the same node.
        let mut single_oauth = finding(
            prog,
            "fk_single_multi_tag_oauth",
            "https://app.acme.test/login",
            "open_redirect_with_redirect_uri_note",
            "Medium open_redirect mentioning oauth redirect_uri parameter",
            "CWE-601",
        );
        single_oauth.severity = FindingSeverity::Medium;
        single_oauth.cvss_score = Some(5.5);
        g.ingest_finding(&single_oauth);

        let chains_single = g.synthesize_chains(prog);
        assert!(
            chains_single.is_empty(),
            "single multi-tagged finding MUST NOT self-escalate into a compound chain: {chains_single:?}"
        );

        // Also test single finding carrying both CORS reflection and wildcard cookie tags.
        let mut g_cors = ChainGraph::new();
        let mut single_cors = finding(
            prog,
            "fk_single_multi_tag_cors",
            "https://api.acme.test/profile",
            "cors_wildcard_cookie_mention",
            "CORS Origin reflection discussing wildcard cookie behavior",
            "CWE-942",
        );
        single_cors.severity = FindingSeverity::Medium;
        single_cors.cvss_score = Some(5.5);
        g_cors.ingest_finding(&single_cors);
        assert!(
            g_cors.synthesize_chains(prog).is_empty(),
            "single CORS+cookie finding must not self-chain"
        );

        // Adding a genuinely distinct second OAuth finding on the same org boundary MUST still
        // synthesize a valid 2-member compound chain.
        let second_oauth = finding(
            prog,
            "fk_distinct_oauth_callback",
            "https://auth.acme.test/oauth/authorize",
            "oauth_redirect_uri_bypass",
            "Weak OAuth redirect_uri validation on auth.acme.test",
            "CWE-287",
        );
        g.ingest_finding(&second_oauth);

        let chains_pair = g.synthesize_chains(prog);
        let oauth_chain = chains_pair
            .iter()
            .find(|c| c.score.rule_name == "open_redirect_oauth_account_takeover")
            .expect("distinct 2-finding OAuth chain must synthesize");
        assert!(
            oauth_chain.member_finding_ids.len() >= 2,
            "curated chain must contain >= 2 distinct members: {:?}",
            oauth_chain.member_finding_ids
        );
        assert!(oauth_chain
            .member_finding_ids
            .contains(&"fk_single_multi_tag_oauth".to_owned()));
        assert!(oauth_chain
            .member_finding_ids
            .contains(&"fk_distinct_oauth_callback".to_owned()));
    }

    #[test]
    fn multi_source_hub_claim_by_multi_tagged_smaller_node_id_never_masks_valid_pair() {
        let mut g = ChainGraph::new();
        let prog = "hackerone:hubmask";

        // Pick two finding keys and ensure Finding A (multi-tagged: OpenRedirect +
        // OAuthRedirectBypass) strictly has the smaller deterministic node_id than Finding B
        // (OpenRedirect only), so `A -> org_hub` is popped before `B -> org_hub`.
        let k1 = "fk_hubmask_candidate_1";
        let k2 = "fk_hubmask_candidate_2";
        let n1 = deterministic_node_id(prog, "finding", k1);
        let n2 = deterministic_node_id(prog, "finding", k2);
        let (key_a, key_b) = if n1 < n2 { (k1, k2) } else { (k2, k1) };
        assert!(
            deterministic_node_id(prog, "finding", key_a)
                < deterministic_node_id(prog, "finding", key_b),
            "Finding A must have strictly smaller node_id than Finding B"
        );

        // Finding A: carries BOTH OpenRedirect and OAuthRedirectBypass on acme.test.
        let finding_a = finding(
            prog,
            key_a,
            "https://auth.acme.test/oauth/callback",
            "open_redirect_with_redirect_uri_note",
            "Open redirect mentioning oauth redirect_uri parameter",
            "CWE-601",
        );
        // Finding B: carries ONLY OpenRedirect on acme.test.
        let finding_b = finding(
            prog,
            key_b,
            "https://login.acme.test/next",
            "open_redirect_next",
            "Open redirect via unvalidated next query parameter",
            "CWE-601",
        );

        g.ingest_finding(&finding_a);
        g.ingest_finding(&finding_b);

        let chains = g.synthesize_chains(prog);
        let chain = chains
            .iter()
            .find(|c| c.score.rule_name == "open_redirect_oauth_account_takeover")
            .expect("valid 2-finding chain [B, A] must not be masked by A's hub self-bounce");
        assert_eq!(
            chain.member_finding_ids,
            vec![key_b.to_owned(), key_a.to_owned()]
        );
    }

    proptest::proptest! {
        #[test]
        fn proptest_noisy_or_monotonicity_and_unit_bounds(
            p1 in 0.01_f64..0.99_f64,
            p2 in 0.01_f64..0.99_f64,
            leak in 0.0_f64..0.25_f64,
        ) {
            let mut g = ChainGraph::new();
            let prog = "prop:bayes";
            let e1 = deterministic_node_id(prog, "finding", "e1");
            let e2 = deterministic_node_id(prog, "finding", "e2");
            let t = deterministic_node_id(prog, "sast_sink", "t");
            for (id, k) in [(&e1, "e1"), (&e2, "e2")] {
                let _ = g.add_node_with_capabilities(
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
                );
            }
            let _ = g.add_node_with_capabilities(
                GraphNode {
                    node_id: t.clone(),
                    program_id: prog.into(),
                    kind: "sast_sink".into(),
                    canonical_key: "t".into(),
                    scope_distance: 0,
                    hop_depth: 1,
                    metadata_json: "{}".into(),
                },
                GraphLayer::IronforgeSast,
                &[CapabilityTag::AuthzDriftSink],
            );

            let prop = BayesianRiskPropagator::with_config(BayesianRiskConfig {
                leak_prob: leak,
                ..BayesianRiskConfig::default()
            });
            let _ = g.add_edge_with_probability(
                GraphEdge {
                    src_node_id: e1,
                    dst_node_id: t.clone(),
                    relation: "MAPS_TO_REPO".into(),
                    weight_millis: 50,
                },
                p1,
            );
            let r1 = prop.propagate(&g, prog).node_marginals[&t];
            let _ = g.add_edge_with_probability(
                GraphEdge {
                    src_node_id: e2,
                    dst_node_id: t.clone(),
                    relation: "MAPS_TO_REPO".into(),
                    weight_millis: 50,
                },
                p2,
            );
            let r2 = prop.propagate(&g, prog).node_marginals[&t];
            let expected = 1.0 - (1.0 - leak) * (1.0 - p1) * (1.0 - p2);
            proptest::prop_assert!(r1.is_finite() && (0.0..=1.0).contains(&r1));
            proptest::prop_assert!(r2.is_finite() && (0.0..=1.0).contains(&r2));
            proptest::prop_assert!(r2 + 1e-12 >= r1);
            proptest::prop_assert!((r2 - expected).abs() < 1e-9);
        }

        #[test]
        fn proptest_dinic_min_cut_disconnects_all_paths_and_matches_exact_effort(
            c_e1 in 5_u64..40_u64,
            c_e2 in 5_u64..40_u64,
            c_mid in 5_u64..60_u64,
            c_t in 5_u64..40_u64,
        ) {
            let mut g = ChainGraph::new();
            let prog = "prop:mincut";
            let e1 = deterministic_node_id(prog, "finding", "e1");
            let e2 = deterministic_node_id(prog, "finding", "e2");
            let mid = deterministic_node_id(prog, "finding", "mid");
            let t = deterministic_node_id(prog, "sast_sink", "t");

            for (id, k, kind, caps, cap) in [
                (&e1, "e1", "finding", vec![CapabilityTag::ExposedSourcemap], c_e1),
                (&e2, "e2", "finding", vec![CapabilityTag::OpenRedirect], c_e2),
                (&mid, "mid", "finding", vec![CapabilityTag::DirectServicePort], c_mid),
                (&t, "t", "sast_sink", vec![CapabilityTag::AuthzDriftSink], c_t),
            ] {
                let _ = g.add_node_with_capabilities(
                    GraphNode {
                        node_id: id.clone(),
                        program_id: prog.into(),
                        kind: kind.into(),
                        canonical_key: k.into(),
                        scope_distance: 0,
                        hop_depth: 0,
                        metadata_json: "{}".into(),
                    },
                    GraphLayer::ExternalAsm,
                    &caps,
                );
                let _ = g.set_node_remediation_effort(id, cap);
            }
            for (u, v) in [(&e1, &mid), (&e2, &mid), (&mid, &t)] {
                let _ = g.add_edge_with_probability(
                    GraphEdge {
                        src_node_id: u.clone(),
                        dst_node_id: v.clone(),
                        relation: "MAPS_TO_REPO".into(),
                        weight_millis: 50,
                    },
                    0.75,
                );
            }
            let plan = ChokePointMinCutAnalyzer::new().analyze(&g, prog);
            let expected_min_cut = (c_e1 + c_e2).min(c_mid).min(c_t);
            proptest::prop_assert!(plan.complete_cut_possible);
            proptest::prop_assert_eq!(plan.total_cut_effort, expected_min_cut);
            proptest::prop_assert!(plan.residual_sink_risk.abs() < 1e-12);
            proptest::prop_assert!((plan.risk_eliminated_pct - 100.0).abs() < 1e-9);
        }
    }
}
