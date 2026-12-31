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
//! - **Bounded Temporal Ego-Graph Querying (`ChainGraph::ego_neighborhood`)**: Strict per-program
//!   1–2 hop BFS neighborhood extraction with `as_of_unix` temporal slicing, deterministic 24-hex
//!   BLAKE3 edge IDs (`lg1\0`), Bayesian + Dinic choke-point risk enrichment, `SecretRedactor`
//!   label/key scrubbing, and explicit [`EgoNotShown`] omission accounting.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};
use std::net::IpAddr;

use lodestone_core::{
    blake3_hex, deterministic_graph_node_id, is_valid_oam_relation, sanitize_ansi_cwe150,
    ChainFinding, ChainScore, EvidenceError, Finding, FindingSeverity, FindingStatus, GraphEdge,
    GraphNode, OamEntityKind, OamRelation, SecretRedactor,
};
use reqwest::Url;
use serde::{Deserialize, Serialize};

use crate::dedup::canonical_host_key;

/// Schema version tag emitted in OWASP OAM attack-surface graph JSON exports.
pub const OAM_EXPORT_SCHEMA: &str = "lodestone.oam-graph/v1";

/// Default BFS hop depth for [`EgoQuery`] (`1..=2`).
pub const DEFAULT_EGO_HOPS: u8 = 1;

/// Minimum allowed BFS hop depth for [`EgoQuery`].
pub const MIN_EGO_HOPS: u8 = 1;

/// Maximum allowed BFS hop depth for [`EgoQuery`].
pub const MAX_EGO_HOPS: u8 = 2;

/// Default maximum node count returned by [`ChainGraph::ego_neighborhood`].
pub const DEFAULT_EGO_LIMIT_NODES: usize = 48;

/// Maximum allowed `limit_nodes` cap for [`ChainGraph::ego_neighborhood`].
pub const MAX_EGO_LIMIT_NODES: usize = 128;

/// Default maximum edge count returned by [`ChainGraph::ego_neighborhood`].
pub const DEFAULT_EGO_LIMIT_EDGES: usize = 96;

/// Maximum allowed `limit_edges` cap for [`ChainGraph::ego_neighborhood`].
pub const MAX_EGO_LIMIT_EDGES: usize = 256;

/// Maximum number of auto-selected seed nodes when [`EgoQuery::seeds`] is empty.
pub const DEFAULT_EGO_AUTO_SEEDS: usize = 4;

/// Unbreakable structural capacity used inside the Dinic vertex-split flow network.
const FLOW_INF: u64 = u64::MAX / 4;

/// Maximum finite remediation effort unit allowed for any single remediable vertex (`1..=1_000_000_000`).
///
/// Kept orders of magnitude below [`FLOW_INF`] so parallel finite-capacity vertices can never
/// collide with the infinite-capacity sentinel.
const MAX_FINITE_REMEDIATION_EFFORT: u64 = 1_000_000_000;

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

        // Kahn's topological check on active edges to report exact `is_acyclic` status.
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
                succs[local_u].push(local_v);
                indegree[local_v] += 1;
            }
        }

        let mut queue: VecDeque<usize> = VecDeque::new();
        for (i, &deg) in indegree.iter().enumerate() {
            if deg == 0 {
                queue.push_back(i);
            }
        }
        let mut visited_count = 0_usize;
        let mut rem_indeg = indegree;
        while let Some(u) = queue.pop_front() {
            visited_count += 1;
            for &v in &succs[u] {
                rem_indeg[v] = rem_indeg[v].saturating_sub(1);
                if rem_indeg[v] == 0 {
                    queue.push_back(v);
                }
            }
        }
        let is_acyclic = visited_count == n;

        let (probs, iterations, converged) = if let Some(compact) =
            CompactNoisyOrGraph::from_chain_graph(graph, program_id, &self.config)
        {
            let mut scratch = compact.new_scratch();
            scratch.excluded.copy_from_slice(&excluded_local);
            let (max_scc_iters, all_converged) = compact.eval_all_probs_with_stats(&mut scratch);
            let iters = if n == 0 {
                0
            } else if is_acyclic {
                1
            } else {
                max_scc_iters.max(1)
            };
            (scratch.probs, iters, is_acyclic || all_converged)
        } else {
            (vec![0.0_f64; n], 0, true)
        };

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

/// Reusable scratch buffers for zero-allocation [`CompactNoisyOrGraph`] evaluations.
#[derive(Debug, Clone)]
pub(crate) struct CompactNoisyOrScratch {
    pub(crate) excluded: Vec<bool>,
    pub(crate) probs: Vec<f64>,
    scc_ext_surv: Vec<f64>,
    scc_indeg: Vec<usize>,
    scc_queue: Vec<usize>,
    scc_topo: Vec<usize>,
}

impl CompactNoisyOrScratch {
    pub(crate) fn new(node_count: usize, max_cyclic_scc_len: usize) -> Self {
        Self {
            excluded: vec![false; node_count],
            probs: vec![0.0_f64; node_count],
            scc_ext_surv: vec![1.0_f64; max_cyclic_scc_len],
            scc_indeg: vec![0_usize; max_cyclic_scc_len],
            scc_queue: Vec::with_capacity(max_cyclic_scc_len),
            scc_topo: Vec::with_capacity(max_cyclic_scc_len),
        }
    }
}

/// Strongly connected component stored in topological condensation order inside
/// [`CompactNoisyOrGraph`].
#[derive(Debug, Clone)]
enum CompactScc {
    /// Single vertex with no self-loop: every effective predecessor resides in an earlier SCC,
    /// so compromise probability is evaluated in one exact `O(indeg(v))` pass.
    AcyclicSingle(usize),
    /// Directed simple cycle `v_0 -> v_1 -> ... -> v_{m-1} -> v_0` (every member has exact
    /// internal in-degree and out-degree 1, covering 100% of single-finding `host -> url ->
    /// finding -> host` 3-cycles): solved in exact `O(m)` closed form (zero iterations!) when
    /// active, and in one linear `O(m)` pass when broken by exclusion.
    SimpleCycle(Box<SimpleCycleSccData>),
    /// General multi-cycle strongly connected component with vertices sorted in ascending local
    /// index order and predecessors split into finalized external vs. in-SCC internal CSRs.
    Cyclic(Box<CyclicSccData>),
}

#[derive(Debug, Clone)]
struct SimpleCycleSccData {
    /// Cycle vertices ordered in forward cycle direction `members[i-1] -> members[i]`.
    members: Vec<usize>,
    /// Transition probability of the cycle edge `members[(i + m - 1) % m] -> members[i]`.
    in_edge_probs: Vec<f64>,
    /// External predecessors CSR over `0..members.len()`.
    ext_pred_offsets: Vec<usize>,
    ext_pred_nodes: Vec<usize>,
    ext_pred_probs: Vec<f64>,
}

#[derive(Debug, Clone)]
struct CyclicSccData {
    members: Vec<usize>,
    ext_pred_offsets: Vec<usize>,
    ext_pred_nodes: Vec<usize>,
    ext_pred_probs: Vec<f64>,
    int_pred_offsets: Vec<usize>,
    int_pred_members: Vec<usize>,
    int_pred_probs: Vec<f64>,
    int_succ_offsets: Vec<usize>,
    int_succ_members: Vec<usize>,
}

/// Iterative Tarjan's Strongly Connected Components (`O(V + E)`, stack-safe on deep graphs).
///
/// Emits SCCs in topological condensation DAG order (every cross-SCC edge `u -> v` has
/// `scc(u)` strictly before `scc(v)`). Vertices within each SCC are sorted ascending.
fn tarjan_scc_topological(n: usize, succs: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut index_counter = 0_usize;
    let mut indices = vec![usize::MAX; n];
    let mut lowlink = vec![0_usize; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::with_capacity(n);
    let mut dfs_stack: Vec<(usize, usize)> = Vec::with_capacity(n);
    let mut sccs: Vec<Vec<usize>> = Vec::new();

    for start in 0..n {
        if indices[start] != usize::MAX {
            continue;
        }
        indices[start] = index_counter;
        lowlink[start] = index_counter;
        index_counter += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        dfs_stack.push((start, 0));

        while let Some((v, next_e)) = dfs_stack.last_mut() {
            let v = *v;
            if *next_e < succs[v].len() {
                let w = succs[v][*next_e];
                *next_e += 1;
                if indices[w] == usize::MAX {
                    indices[w] = index_counter;
                    lowlink[w] = index_counter;
                    index_counter += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    dfs_stack.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(indices[w]);
                }
            } else {
                if lowlink[v] == indices[v] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == v {
                            break;
                        }
                    }
                    comp.sort_unstable();
                    sccs.push(comp);
                }
                let _ = dfs_stack.pop();
                if let Some(&(parent, _)) = dfs_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v]);
                }
            }
        }
    }

    sccs.reverse();
    sccs
}

/// Compact flat-CSR Noisy-OR Bayesian attack-graph evaluator constructed directly from
/// [`ChainGraph`] internals without `export_oam()`.
///
/// Uses Tarjan SCC condensation over the effective dependency graph (`O(V + E)` once) and
/// backward-closed `can_reach_sink` pruning so acyclic singletons evaluate in 1 exact pass,
/// disconnected cycles outside `can_reach_sink` are skipped, exclusion-broken cycles inside
/// cyclic SCCs automatically collapse to exact 1-pass topological evaluation, and bounded
/// Gauss-Seidel fixed-point iteration runs strictly inside active cyclic SCCs with exact
/// mathematical parity to [`BayesianRiskPropagator::propagate_excluding_nodes`].
#[derive(Debug, Clone)]
pub(crate) struct CompactNoisyOrGraph {
    node_count: usize,
    pred_offsets: Vec<usize>,
    pred_nodes: Vec<usize>,
    pred_probs: Vec<f64>,
    base_prior: Vec<f64>,
    sink_indices: Vec<usize>,
    sccs: Vec<CompactScc>,
    sink_scc_indices: Vec<usize>,
    max_cyclic_scc_len: usize,
    id_to_local: HashMap<String, usize>,
    max_iterations: usize,
    convergence_eps: f64,
}

impl CompactNoisyOrGraph {
    /// Builds a flat-CSR Tarjan-SCC evaluator for `program_id` directly from `graph`'s internal
    /// adjacency lists and node metadata. Returns `None` if `program_id` has no nodes in `graph`.
    pub(crate) fn from_chain_graph(
        graph: &ChainGraph,
        program_id: &str,
        config: &BayesianRiskConfig,
    ) -> Option<Self> {
        let prog_indices = graph.program_nodes.get(program_id)?;
        let n = prog_indices.len();

        let leak_prob = sanitize_prob_f64(config.leak_prob, 0.0, 0.0, 0.5);
        let entry_prior = sanitize_prob_f64(config.entry_prior, 1.0, 1e-6, 1.0);
        let max_iterations = config.max_iterations.clamp(1, 256);
        let convergence_eps = if config.convergence_eps.is_finite() && config.convergence_eps > 0.0
        {
            config.convergence_eps
        } else {
            1e-9
        };

        let mut global_to_local: HashMap<usize, usize> = HashMap::with_capacity(n);
        let mut id_to_local: HashMap<String, usize> = HashMap::with_capacity(n);
        let mut base_prior = vec![0.0_f64; n];
        let mut sink_indices = Vec::new();

        for (local_i, &global_i) in prog_indices.iter().enumerate() {
            global_to_local.insert(global_i, local_i);
            let idx_node = &graph.nodes[global_i];
            id_to_local.insert(idx_node.node.node_id.clone(), local_i);
            if idx_node.is_synthetic_hub {
                base_prior[local_i] = 0.0;
            } else {
                if idx_node
                    .capabilities
                    .iter()
                    .any(|c| c.is_entry_capability())
                {
                    base_prior[local_i] = entry_prior;
                } else {
                    base_prior[local_i] = leak_prob;
                }
                if idx_node
                    .capabilities
                    .iter()
                    .any(|c| c.is_high_impact_sink())
                {
                    sink_indices.push(local_i);
                }
            }
        }

        // Build effective dependency CSR in exact `local_u = 0..n` order.
        // Vertices with `base_prior[v] >= 1.0` evaluate to `1.0` (active) or `0.0` (excluded)
        // independent of all predecessors, so incoming edges to them carry zero dependency and
        // can be omitted — immediately breaking entry-finding host/url cycles without changing
        // any marginal probability.
        let mut indegree = vec![0_usize; n];
        let mut total_edges = 0_usize;
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (local_u, &global_u) in prog_indices.iter().enumerate() {
            for edge in &graph.adj[global_u] {
                if let Some(&local_v) = global_to_local.get(&edge.dst) {
                    if base_prior[local_v] >= 1.0 {
                        continue;
                    }
                    indegree[local_v] += 1;
                    succs[local_u].push(local_v);
                    total_edges += 1;
                }
            }
        }

        let mut pred_offsets = vec![0_usize; n + 1];
        for i in 0..n {
            pred_offsets[i + 1] = pred_offsets[i] + indegree[i];
        }
        let mut pred_nodes = vec![0_usize; total_edges];
        let mut pred_probs = vec![0.0_f64; total_edges];
        let mut write_pos = pred_offsets[..n].to_vec();

        for (local_u, &global_u) in prog_indices.iter().enumerate() {
            for edge in &graph.adj[global_u] {
                if let Some(&local_v) = global_to_local.get(&edge.dst) {
                    if base_prior[local_v] >= 1.0 {
                        continue;
                    }
                    let pos = write_pos[local_v];
                    pred_nodes[pos] = local_u;
                    pred_probs[pos] = edge.effective_prob();
                    write_pos[local_v] = pos + 1;
                }
            }
        }

        // Reverse BFS from high-impact sinks over effective dependencies to isolate the
        // backward-closed subset of nodes that can influence `aggregate_sink_risk`.
        let mut can_reach_sink = vec![false; n];
        let mut rev_q = VecDeque::new();
        for &s in &sink_indices {
            if !can_reach_sink[s] {
                can_reach_sink[s] = true;
                rev_q.push_back(s);
            }
        }
        while let Some(v) = rev_q.pop_front() {
            let start = pred_offsets[v];
            let end = pred_offsets[v + 1];
            for &u in &pred_nodes[start..end] {
                if !can_reach_sink[u] {
                    can_reach_sink[u] = true;
                    rev_q.push_back(u);
                }
            }
        }

        // Condense strongly connected components once in O(V + E) topological DAG order.
        let raw_sccs = tarjan_scc_topological(n, &succs);
        let mut member_pos = vec![usize::MAX; n];
        let mut sccs = Vec::with_capacity(raw_sccs.len());
        let mut sink_scc_indices = Vec::new();
        let mut max_cyclic_scc_len = 0_usize;

        for members in raw_sccs {
            let Some(&first_v) = members.first() else {
                continue;
            };
            let reaches_sink = can_reach_sink[first_v];
            let scc_idx = sccs.len();

            let is_acyclic_single = if members.len() == 1 {
                let start = pred_offsets[first_v];
                let end = pred_offsets[first_v + 1];
                !pred_nodes[start..end].contains(&first_v)
            } else {
                false
            };

            if is_acyclic_single {
                sccs.push(CompactScc::AcyclicSingle(first_v));
            } else {
                let m = members.len();
                max_cyclic_scc_len = max_cyclic_scc_len.max(m);
                for (j, &v) in members.iter().enumerate() {
                    member_pos[v] = j;
                }

                let mut ext_pred_offsets = Vec::with_capacity(m + 1);
                let mut ext_pred_nodes = Vec::new();
                let mut ext_pred_probs = Vec::new();
                let mut int_pred_offsets = Vec::with_capacity(m + 1);
                let mut int_pred_members = Vec::new();
                let mut int_pred_probs = Vec::new();
                let mut int_succ_lists: Vec<Vec<usize>> = vec![Vec::new(); m];

                ext_pred_offsets.push(0);
                int_pred_offsets.push(0);

                for (j, &v) in members.iter().enumerate() {
                    let start = pred_offsets[v];
                    let end = pred_offsets[v + 1];
                    for k in start..end {
                        let u = pred_nodes[k];
                        let p = pred_probs[k];
                        let pos_u = member_pos[u];
                        if pos_u != usize::MAX {
                            int_pred_members.push(pos_u);
                            int_pred_probs.push(p);
                            int_succ_lists[pos_u].push(j);
                        } else {
                            ext_pred_nodes.push(u);
                            ext_pred_probs.push(p);
                        }
                    }
                    ext_pred_offsets.push(ext_pred_nodes.len());
                    int_pred_offsets.push(int_pred_members.len());
                }

                let mut int_succ_offsets = Vec::with_capacity(m + 1);
                let mut int_succ_members = Vec::with_capacity(int_pred_members.len());
                int_succ_offsets.push(0);
                for succ_list in int_succ_lists {
                    int_succ_members.extend(succ_list);
                    int_succ_offsets.push(int_succ_members.len());
                }

                for &v in &members {
                    member_pos[v] = usize::MAX;
                }

                // Detect a simple directed cycle (every member has exact internal in-degree 1
                // inside this SCC -> by strong connectivity it is a single directed cycle of
                // length `m` solvable in exact `O(m)` closed form with zero fixed-point sweeps!).
                let is_simple_cycle =
                    (0..m).all(|j| int_pred_offsets[j + 1] - int_pred_offsets[j] == 1);

                if is_simple_cycle {
                    // Walk forward `0 -> succ -> ...` to order cycle vertices in exact edge order.
                    let mut ordered_pos = Vec::with_capacity(m);
                    let mut cur = 0_usize;
                    let mut seen_cycle = vec![false; m];
                    let mut valid_cycle = true;
                    for _ in 0..m {
                        if seen_cycle[cur] {
                            valid_cycle = false;
                            break;
                        }
                        seen_cycle[cur] = true;
                        ordered_pos.push(cur);
                        let ss = int_succ_offsets[cur];
                        let se = int_succ_offsets[cur + 1];
                        if se - ss != 1 {
                            valid_cycle = false;
                            break;
                        }
                        cur = int_succ_members[ss];
                    }
                    if valid_cycle && cur == 0 && ordered_pos.len() == m {
                        let mut cyc_members = Vec::with_capacity(m);
                        let mut in_edge_probs = Vec::with_capacity(m);
                        let mut cyc_ext_offsets = Vec::with_capacity(m + 1);
                        let mut cyc_ext_nodes = Vec::with_capacity(ext_pred_nodes.len());
                        let mut cyc_ext_probs = Vec::with_capacity(ext_pred_probs.len());
                        cyc_ext_offsets.push(0);

                        for &j in &ordered_pos {
                            cyc_members.push(members[j]);
                            let ps = int_pred_offsets[j];
                            in_edge_probs.push(int_pred_probs[ps]);
                            let es = ext_pred_offsets[j];
                            let ee = ext_pred_offsets[j + 1];
                            cyc_ext_nodes.extend_from_slice(&ext_pred_nodes[es..ee]);
                            cyc_ext_probs.extend_from_slice(&ext_pred_probs[es..ee]);
                            cyc_ext_offsets.push(cyc_ext_nodes.len());
                        }

                        sccs.push(CompactScc::SimpleCycle(Box::new(SimpleCycleSccData {
                            members: cyc_members,
                            in_edge_probs,
                            ext_pred_offsets: cyc_ext_offsets,
                            ext_pred_nodes: cyc_ext_nodes,
                            ext_pred_probs: cyc_ext_probs,
                        })));
                    } else {
                        sccs.push(CompactScc::Cyclic(Box::new(CyclicSccData {
                            members,
                            ext_pred_offsets,
                            ext_pred_nodes,
                            ext_pred_probs,
                            int_pred_offsets,
                            int_pred_members,
                            int_pred_probs,
                            int_succ_offsets,
                            int_succ_members,
                        })));
                    }
                } else {
                    sccs.push(CompactScc::Cyclic(Box::new(CyclicSccData {
                        members,
                        ext_pred_offsets,
                        ext_pred_nodes,
                        ext_pred_probs,
                        int_pred_offsets,
                        int_pred_members,
                        int_pred_probs,
                        int_succ_offsets,
                        int_succ_members,
                    })));
                }
            }

            if reaches_sink {
                sink_scc_indices.push(scc_idx);
            }
        }

        Some(Self {
            node_count: n,
            pred_offsets,
            pred_nodes,
            pred_probs,
            base_prior,
            sink_indices,
            sccs,
            sink_scc_indices,
            max_cyclic_scc_len,
            id_to_local,
            max_iterations,
            convergence_eps,
        })
    }

    pub(crate) fn local_index(&self, node_id: &str) -> Option<usize> {
        self.id_to_local.get(node_id).copied()
    }

    pub(crate) fn new_scratch(&self) -> CompactNoisyOrScratch {
        CompactNoisyOrScratch::new(self.node_count, self.max_cyclic_scc_len)
    }

    #[inline]
    fn eval_scc(&self, scc: &CompactScc, scratch: &mut CompactNoisyOrScratch) -> (usize, bool) {
        match scc {
            CompactScc::AcyclicSingle(v) => {
                let v = *v;
                if scratch.excluded[v] {
                    scratch.probs[v] = 0.0;
                    return (1, true);
                }
                let bp = self.base_prior[v];
                if bp >= 1.0 {
                    scratch.probs[v] = 1.0;
                    return (1, true);
                }
                let mut survival = (1.0 - bp).clamp(0.0, 1.0);
                let start = self.pred_offsets[v];
                let end = self.pred_offsets[v + 1];
                for k in start..end {
                    let u = self.pred_nodes[k];
                    survival *= (1.0 - scratch.probs[u] * self.pred_probs[k]).clamp(0.0, 1.0);
                }
                scratch.probs[v] = (1.0 - survival).clamp(0.0, 1.0);
                (1, true)
            }
            CompactScc::SimpleCycle(cycle) => {
                let m = cycle.members.len();
                let mut first_excluded: Option<usize> = None;
                let mut any_external_drive = false;

                for (i, &v) in cycle.members.iter().enumerate() {
                    if scratch.excluded[v] {
                        scratch.probs[v] = 0.0;
                        scratch.scc_ext_surv[i] = 1.0;
                        if first_excluded.is_none() {
                            first_excluded = Some(i);
                        }
                    } else {
                        let bp = self.base_prior[v];
                        let mut surv = (1.0 - bp).clamp(0.0, 1.0);
                        let es = cycle.ext_pred_offsets[i];
                        let ee = cycle.ext_pred_offsets[i + 1];
                        for k in es..ee {
                            let u = cycle.ext_pred_nodes[k];
                            surv *=
                                (1.0 - scratch.probs[u] * cycle.ext_pred_probs[k]).clamp(0.0, 1.0);
                        }
                        scratch.scc_ext_surv[i] = surv;
                        if surv < 1.0 {
                            any_external_drive = true;
                        }
                    }
                }

                if !any_external_drive {
                    for &v in &cycle.members {
                        scratch.probs[v] = 0.0;
                    }
                    return (1, true);
                }

                if let Some(ex_i) = first_excluded {
                    // Exclusion broke the directed cycle into a directed path: 1 exact O(m) pass.
                    let mut prev_p = 0.0_f64;
                    for step in 1..m {
                        let i = (ex_i + step) % m;
                        let v = cycle.members[i];
                        if scratch.excluded[v] {
                            scratch.probs[v] = 0.0;
                            prev_p = 0.0;
                        } else {
                            let surv = scratch.scc_ext_surv[i]
                                * (1.0 - prev_p * cycle.in_edge_probs[i]).clamp(0.0, 1.0);
                            let p = (1.0 - surv).clamp(0.0, 1.0);
                            scratch.probs[v] = p;
                            prev_p = p;
                        }
                    }
                    return (1, true);
                }

                // Exact closed-form affine fixed point around the active cycle:
                // P(v_0) = a * P(v_0) + b  =>  P(v_0) = b / (1 - a).
                let mut a = 1.0_f64;
                let mut b = 0.0_f64;
                for step in 1..=m {
                    let i = if step == m { 0 } else { step };
                    let s = scratch.scc_ext_surv[i];
                    let sp = s * cycle.in_edge_probs[i];
                    a *= sp;
                    b = (1.0 - s) + sp * b;
                }
                let denom = 1.0 - a;
                let p0 = if denom > 1e-15 {
                    (b / denom).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                scratch.probs[cycle.members[0]] = p0;
                let mut prev_p = p0;
                for i in 1..m {
                    let s = scratch.scc_ext_surv[i];
                    let p = (1.0 - s * (1.0 - prev_p * cycle.in_edge_probs[i]).clamp(0.0, 1.0))
                        .clamp(0.0, 1.0);
                    scratch.probs[cycle.members[i]] = p;
                    prev_p = p;
                }
                (1, true)
            }
            CompactScc::Cyclic(cyc) => {
                let members = &cyc.members;
                let ext_pred_offsets = &cyc.ext_pred_offsets;
                let ext_pred_nodes = &cyc.ext_pred_nodes;
                let ext_pred_probs = &cyc.ext_pred_probs;
                let int_pred_offsets = &cyc.int_pred_offsets;
                let int_pred_members = &cyc.int_pred_members;
                let int_pred_probs = &cyc.int_pred_probs;
                let int_succ_offsets = &cyc.int_succ_offsets;
                let int_succ_members = &cyc.int_succ_members;
                let m = members.len();
                let mut any_excluded = false;
                let mut active_count = 0_usize;
                let mut any_external_drive = false;

                for (j, &v) in members.iter().enumerate() {
                    if scratch.excluded[v] {
                        scratch.probs[v] = 0.0;
                        scratch.scc_ext_surv[j] = 1.0;
                        any_excluded = true;
                    } else {
                        active_count += 1;
                        let bp = self.base_prior[v];
                        let mut surv = (1.0 - bp).clamp(0.0, 1.0);
                        let es = ext_pred_offsets[j];
                        let ee = ext_pred_offsets[j + 1];
                        for k in es..ee {
                            let u = ext_pred_nodes[k];
                            surv *= (1.0 - scratch.probs[u] * ext_pred_probs[k]).clamp(0.0, 1.0);
                        }
                        scratch.scc_ext_surv[j] = surv;
                        if surv < 1.0 {
                            any_external_drive = true;
                        }
                    }
                }

                // If every active member has zero base prior and zero incoming external risk,
                // the exact least fixed point is identically 0.0 in O(|SCC|).
                if active_count == 0 || !any_external_drive {
                    for &v in members {
                        scratch.probs[v] = 0.0;
                    }
                    return (1, true);
                }

                // If node exclusion removed one or more SCC vertices, check whether all cycles
                // inside this SCC were broken; if so, evaluate active vertices in 1 exact
                // topological pass (100% isomorphic to `BayesianRiskPropagator` DAG mode).
                if any_excluded {
                    scratch.scc_queue.clear();
                    scratch.scc_topo.clear();
                    for j in 0..m {
                        if scratch.excluded[members[j]] {
                            scratch.scc_indeg[j] = usize::MAX;
                            continue;
                        }
                        let mut deg = 0_usize;
                        let ps = int_pred_offsets[j];
                        let pe = int_pred_offsets[j + 1];
                        for &pred_j in &int_pred_members[ps..pe] {
                            if !scratch.excluded[members[pred_j]] {
                                deg += 1;
                            }
                        }
                        scratch.scc_indeg[j] = deg;
                        if deg == 0 {
                            scratch.scc_queue.push(j);
                        }
                    }
                    let mut head = 0_usize;
                    while head < scratch.scc_queue.len() {
                        let u_j = scratch.scc_queue[head];
                        head += 1;
                        scratch.scc_topo.push(u_j);
                        let ss = int_succ_offsets[u_j];
                        let se = int_succ_offsets[u_j + 1];
                        for &w_j in &int_succ_members[ss..se] {
                            if !scratch.excluded[members[w_j]] {
                                scratch.scc_indeg[w_j] = scratch.scc_indeg[w_j].saturating_sub(1);
                                if scratch.scc_indeg[w_j] == 0 {
                                    scratch.scc_queue.push(w_j);
                                }
                            }
                        }
                    }
                    if scratch.scc_topo.len() == active_count {
                        for idx in 0..scratch.scc_topo.len() {
                            let j = scratch.scc_topo[idx];
                            let v = members[j];
                            let mut surv = scratch.scc_ext_surv[j];
                            let ps = int_pred_offsets[j];
                            let pe = int_pred_offsets[j + 1];
                            for k in ps..pe {
                                let u = members[int_pred_members[k]];
                                surv *=
                                    (1.0 - scratch.probs[u] * int_pred_probs[k]).clamp(0.0, 1.0);
                            }
                            scratch.probs[v] = (1.0 - surv).clamp(0.0, 1.0);
                        }
                        return (1, true);
                    }
                }

                // Active subgraph of this SCC still contains a cycle: run monotone Gauss-Seidel
                // fixed-point iteration strictly over active members in ascending local order.
                for &v in members {
                    scratch.probs[v] = if scratch.excluded[v] {
                        0.0
                    } else {
                        self.base_prior[v]
                    };
                }
                let mut iters_used = 0_usize;
                let mut converged = false;
                for iter_idx in 0..self.max_iterations {
                    iters_used = iter_idx + 1;
                    let mut max_delta = 0.0_f64;
                    for (j, &v) in members.iter().enumerate() {
                        if scratch.excluded[v] {
                            continue;
                        }
                        let mut surv = scratch.scc_ext_surv[j];
                        let ps = int_pred_offsets[j];
                        let pe = int_pred_offsets[j + 1];
                        for k in ps..pe {
                            let u = members[int_pred_members[k]];
                            surv *= (1.0 - scratch.probs[u] * int_pred_probs[k]).clamp(0.0, 1.0);
                        }
                        let next_p = (1.0 - surv).clamp(0.0, 1.0);
                        let delta = (next_p - scratch.probs[v]).abs();
                        if delta > max_delta {
                            max_delta = delta;
                        }
                        scratch.probs[v] = next_p;
                    }
                    if max_delta <= self.convergence_eps {
                        converged = true;
                        break;
                    }
                }
                (iters_used, converged)
            }
        }
    }

    /// Evaluates marginal compromise probabilities for ALL `0..node_count` local vertices into
    /// `scratch.probs` using `scratch.excluded`, returning `(max_scc_iterations, all_converged)`.
    pub(crate) fn eval_all_probs_with_stats(
        &self,
        scratch: &mut CompactNoisyOrScratch,
    ) -> (usize, bool) {
        let mut max_iters = 0_usize;
        let mut all_converged = true;
        for scc in &self.sccs {
            let (iters, conv) = self.eval_scc(scc, scratch);
            if iters > max_iters {
                max_iters = iters;
            }
            all_converged &= conv;
        }
        (max_iters, all_converged)
    }

    /// Evaluates marginal compromise probabilities for ALL `0..node_count` local vertices into
    /// `scratch.probs` using `scratch.excluded`.
    pub(crate) fn eval_all_probs(&self, scratch: &mut CompactNoisyOrScratch) {
        let _ = self.eval_all_probs_with_stats(scratch);
    }

    /// Computes $\sum_{t \in T} P(t)$ directly from already-evaluated `probs`.
    pub(crate) fn sum_sinks(&self, probs: &[f64]) -> f64 {
        self.sink_indices.iter().map(|&s| probs[s]).sum()
    }

    /// Evaluates aggregate sink risk $\sum_{t \in T} P_{G \setminus \text{excluded}}(t)$ using
    /// only the backward-closed `sink_scc_indices` Tarjan condensation subset and zero allocations.
    pub(crate) fn aggregate_sink_risk(&self, scratch: &mut CompactNoisyOrScratch) -> f64 {
        if self.sink_indices.is_empty() {
            return 0.0;
        }
        for &scc_idx in &self.sink_scc_indices {
            let _ = self.eval_scc(&self.sccs[scc_idx], scratch);
        }
        self.sum_sinks(&scratch.probs)
    }

    /// Zero-allocation coalition evaluation helper for `ShapleyChainAttributor`.
    pub(crate) fn aggregate_sink_risk_for_players(
        &self,
        excluded_players: &[bool],
        player_to_local: &[Option<usize>],
        scratch: &mut CompactNoisyOrScratch,
    ) -> f64 {
        for (&is_ex, &opt_loc) in excluded_players.iter().zip(player_to_local.iter()) {
            if is_ex {
                if let Some(loc) = opt_loc {
                    scratch.excluded[loc] = true;
                }
            }
        }
        let risk = self.aggregate_sink_risk(scratch);
        for (&is_ex, &opt_loc) in excluded_players.iter().zip(player_to_local.iter()) {
            if is_ex {
                if let Some(loc) = opt_loc {
                    scratch.excluded[loc] = false;
                }
            }
        }
        risk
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

    fn has_infinite_path(&self, source: usize, sink: usize) -> bool {
        let n = self.adj.len();
        if source >= n || sink >= n {
            return false;
        }
        let mut visited = vec![false; n];
        let mut queue = VecDeque::new();
        visited[source] = true;
        queue.push_back(source);
        while let Some(u) = queue.pop_front() {
            if u == sink {
                return true;
            }
            for edge in &self.adj[u] {
                if edge.cap >= FLOW_INF && !visited[edge.to] {
                    visited[edge.to] = true;
                    queue.push_back(edge.to);
                }
            }
        }
        false
    }

    fn max_flow(&mut self, source: usize, sink: usize) -> Option<u128> {
        if self.has_infinite_path(source, sink) {
            return None;
        }

        let n = self.adj.len();
        let mut level = vec![-1_i32; n];
        let mut iter = vec![0_usize; n];
        let mut queue = VecDeque::with_capacity(n);
        let mut path_nodes: Vec<usize> = Vec::new();
        let mut path_edges: Vec<usize> = Vec::new();
        let mut total_flow = 0_u128;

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
                if bottleneck >= FLOW_INF {
                    return None;
                }

                for (step, &ei) in path_edges.iter().enumerate() {
                    let u = path_nodes[step];
                    let v = self.adj[u][ei].to;
                    let rev = self.adj[u][ei].rev;
                    self.adj[u][ei].cap -= bottleneck;
                    self.adj[v][rev].cap = self.adj[v][rev].cap.saturating_add(bottleneck);
                }

                total_flow = total_flow.saturating_add(u128::from(bottleneck));
            }
        }

        Some(total_flow)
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
        let Some(compact) =
            CompactNoisyOrGraph::from_chain_graph(graph, program_id, &self.config.bayesian)
        else {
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

        // Evaluate baseline probabilities ONCE into a flat Vec (no BTreeMap<String, f64> churn).
        let mut scratch = compact.new_scratch();
        compact.eval_all_probs(&mut scratch);
        let baseline_probs = scratch.probs.clone();
        let baseline_sink_risk = compact.sum_sinks(&baseline_probs);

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
                baseline_sink_risk,
                residual_sink_risk: baseline_sink_risk,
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
        let complete_cut_possible = max_flow.is_some();

        let mut min_cut_local = Vec::new();
        let mut in_min_cut = vec![false; n];
        let mut min_cut_nodes = Vec::new();
        let mut min_cut_canonical_keys = Vec::new();

        if let Some(flow) = max_flow {
            if flow > 0 {
                let reachable = dinic.residual_reachable(super_source);
                for (local_i, &global_i) in prog_indices.iter().enumerate() {
                    if vertex_caps[local_i] < FLOW_INF
                        && reachable[2 * local_i]
                        && !reachable[2 * local_i + 1]
                    {
                        min_cut_local.push(local_i);
                        in_min_cut[local_i] = true;
                        min_cut_nodes.push(graph.nodes[global_i].node.node_id.clone());
                        min_cut_canonical_keys
                            .push(graph.nodes[global_i].node.canonical_key.clone());
                    }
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

        let residual_sink_risk = if min_cut_local.is_empty() {
            baseline_sink_risk
        } else {
            for &i in &min_cut_local {
                scratch.excluded[i] = true;
            }
            let r = compact.aggregate_sink_risk(&mut scratch);
            for &i in &min_cut_local {
                scratch.excluded[i] = false;
            }
            r
        };
        let risk_eliminated_pct = if baseline_sink_risk > 1e-12 {
            ((baseline_sink_risk - residual_sink_risk).max(0.0) / baseline_sink_risk * 100.0)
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

        // Always prioritize min-cut members first (`O(1)` bool array lookup), then highest
        // baseline marginal probability (`O(1)` flat slice lookup).
        candidates.sort_by(|&a, &b| {
            let a_cut = in_min_cut[a];
            let b_cut = in_min_cut[b];
            let a_p = baseline_probs[a];
            let b_p = baseline_probs[b];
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

        // Reuse ONE flat `probs` + `excluded` buffer across all counterfactual evaluations.
        let mut choke_point_rankings = Vec::with_capacity(candidates.len());
        for local_i in candidates {
            let idx_node = &graph.nodes[prog_indices[local_i]];
            scratch.excluded[local_i] = true;
            let cf_sink_risk = compact.aggregate_sink_risk(&mut scratch);
            scratch.excluded[local_i] = false;

            let risk_drop = (baseline_sink_risk - cf_sink_risk).max(0.0);
            let risk_drop_pct = if baseline_sink_risk > 1e-12 {
                (risk_drop / baseline_sink_risk * 100.0).clamp(0.0, 100.0)
            } else {
                0.0
            };
            let effort = vertex_caps[local_i].max(1);
            let roi_score = risk_drop / (effort as f64);

            choke_point_rankings.push(ChokePointRanking {
                node_id: idx_node.node.node_id.clone(),
                canonical_key: idx_node.node.canonical_key.clone(),
                kind: idx_node.node.kind.clone(),
                layer: idx_node.layer,
                remediation_effort: effort,
                in_min_cut: in_min_cut[local_i],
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
            baseline_sink_risk,
            residual_sink_risk,
            risk_eliminated_pct,
            choke_point_rankings,
        }
    }

    /// Lightweight player selection returning the exact `(node_id, canonical_key)` set that
    /// [`ChokePointMinCutAnalyzer::analyze`] would emit in `choke_point_rankings`, skipping all
    /// per-candidate counterfactual propagations (and skipping Dinic max-flow whenever all
    /// `S->T` remediable candidates already fit within `max_counterfactual_candidates`).
    pub(crate) fn select_remediable_players(
        &self,
        graph: &ChainGraph,
        program_id: &str,
    ) -> Vec<(String, String)> {
        let Some(prog_indices) = graph.program_nodes.get(program_id) else {
            return Vec::new();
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
            return Vec::new();
        }

        let mut fwd_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (local_u, &global_u) in prog_indices.iter().enumerate() {
            for edge in &graph.adj[global_u] {
                if let Some(&local_v) = global_to_local.get(&edge.dst) {
                    fwd_adj[local_u].push(local_v);
                    rev_adj[local_v].push(local_u);
                }
            }
        }

        let reach_from_s = bfs_reach(&fwd_adj, &entries);
        let reach_to_t = bfs_reach(&rev_adj, &sinks);

        let mut candidates: Vec<usize> = (0..n)
            .filter(|&i| reach_from_s[i] && reach_to_t[i] && vertex_caps[i] < FLOW_INF)
            .collect();

        if candidates.len() > self.config.max_counterfactual_candidates {
            // Only invoke Dinic min-cut + baseline marginals when truncation is actually needed.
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
            for (local_u, neighbors) in fwd_adj.iter().enumerate() {
                for &local_v in neighbors {
                    dinic.add_edge(2 * local_u + 1, 2 * local_v, FLOW_INF);
                }
            }
            let max_flow = dinic.max_flow(super_source, super_sink);
            let mut in_min_cut = vec![false; n];
            if let Some(flow) = max_flow {
                if flow > 0 {
                    let reachable = dinic.residual_reachable(super_source);
                    for local_i in 0..n {
                        if vertex_caps[local_i] < FLOW_INF
                            && reachable[2 * local_i]
                            && !reachable[2 * local_i + 1]
                        {
                            in_min_cut[local_i] = true;
                        }
                    }
                }
            }

            let mut baseline_probs = vec![0.0_f64; n];
            if let Some(compact) =
                CompactNoisyOrGraph::from_chain_graph(graph, program_id, &self.config.bayesian)
            {
                let mut scratch = compact.new_scratch();
                compact.eval_all_probs(&mut scratch);
                baseline_probs = scratch.probs;
            }

            candidates.sort_by(|&a, &b| {
                in_min_cut[b]
                    .cmp(&in_min_cut[a])
                    .then_with(|| baseline_probs[b].total_cmp(&baseline_probs[a]))
                    .then_with(|| {
                        graph.nodes[prog_indices[a]]
                            .node
                            .node_id
                            .cmp(&graph.nodes[prog_indices[b]].node.node_id)
                    })
            });
            candidates.truncate(self.config.max_counterfactual_candidates);
        }

        candidates
            .into_iter()
            .map(|local_i| {
                let node = &graph.nodes[prog_indices[local_i]].node;
                (node.node_id.clone(), node.canonical_key.clone())
            })
            .collect()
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
            return ov.clamp(1, MAX_FINITE_REMEDIATION_EFFORT);
        }
        if let Some(explicit) = idx_node.remediation_effort {
            return explicit.clamp(1, MAX_FINITE_REMEDIATION_EFFORT);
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

/// Traversal direction for bounded temporal ego-graph queries via [`ChainGraph::ego_neighborhood`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EgoDirection {
    /// Follow only outgoing directed edges (`source -> target`).
    Out,
    /// Follow only incoming directed edges (`source <- target`).
    In,
    /// Follow both outgoing and incoming directed edges.
    #[default]
    Both,
}

const fn default_ego_hops() -> u8 {
    DEFAULT_EGO_HOPS
}

const fn default_ego_limit_nodes() -> usize {
    DEFAULT_EGO_LIMIT_NODES
}

const fn default_ego_limit_edges() -> usize {
    DEFAULT_EGO_LIMIT_EDGES
}

/// Bounded temporal ego-graph neighborhood query executed by [`ChainGraph::ego_neighborhood`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EgoQuery {
    /// Owning program identifier (strict program isolation enforced; never leaks across programs).
    #[serde(default)]
    pub program_id: String,
    /// Seed `node_id`s to expand from; when empty, auto-selects up to 4 top high-risk /
    /// choke-point / sink nodes of `program_id`.
    #[serde(default)]
    pub seeds: Vec<String>,
    /// Maximum BFS expansion depth, clamped to `1..=2` (default `1`).
    #[serde(default = "default_ego_hops")]
    pub hops: u8,
    /// Traversal direction (`out`, `in`, or `both`; default `both`).
    #[serde(default)]
    pub direction: EgoDirection,
    /// Optional edge relation kind allowlist (empty = all edge kinds; matched ASCII case-insensitively).
    #[serde(default)]
    pub edge_kinds: Vec<String>,
    /// Maximum nodes returned, clamped to `1..=128` (default `48`).
    #[serde(default = "default_ego_limit_nodes")]
    pub limit_nodes: usize,
    /// Maximum edges returned, clamped to `1..=256` (default `96`).
    #[serde(default = "default_ego_limit_edges")]
    pub limit_edges: usize,
    /// Optional UNIX timestamp (seconds) temporal slice; edges with `created_at_unix > as_of_unix`
    /// are excluded and counted in [`EgoNotShown::temporal_filtered_edges`].
    #[serde(default)]
    pub as_of_unix: Option<i64>,
}

impl Default for EgoQuery {
    fn default() -> Self {
        Self {
            program_id: String::new(),
            seeds: Vec::new(),
            hops: DEFAULT_EGO_HOPS,
            direction: EgoDirection::Both,
            edge_kinds: Vec::new(),
            limit_nodes: DEFAULT_EGO_LIMIT_NODES,
            limit_edges: DEFAULT_EGO_LIMIT_EDGES,
            as_of_unix: None,
        }
    }
}

/// Risk-enriched node emitted inside [`EgoGraphResponse`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EgoNode {
    /// Deterministic graph `node_id`.
    pub node_id: String,
    /// Secret-scrubbed canonical asset/finding key.
    pub canonical_key: String,
    /// Secret-scrubbed human-readable display label.
    pub label: String,
    /// Entity kind (`"fqdn"`, `"url"`, `"finding"`, `"sast_sink"`, `"cve_prior"`, etc.).
    pub kind: String,
    /// BFS hop distance from the nearest seed (`0` for seeds, `1..=hops` for neighbors).
    pub hop: u8,
    /// True if this node served as a query seed (explicit or auto-selected).
    pub is_seed: bool,
    /// True if this node carries at least one high-impact sink capability.
    pub is_sink: bool,
    /// True if this node belongs to the Dinic minimum-effort choke-point cut for `program_id`.
    pub is_choke_point: bool,
    /// Noisy-OR Bayesian marginal compromise probability $P(v) \in [0.0, 1.0]$.
    pub marginal_risk: f64,
    /// Normalized marginal risk / counterfactual contribution share in `[0.0, 1.0]`.
    pub shapley_share: f64,
}

/// Directed edge emitted inside [`EgoGraphResponse`] with a deterministic 24-hex BLAKE3 `edge_id`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EgoEdge {
    /// Deterministic 24-hex BLAKE3 edge identifier (`blake3("lg1\0" || program_id || "\0" || source_id || "\0" || target_id || "\0" || kind)[..24]`).
    pub edge_id: String,
    /// Source `node_id` (guaranteed present in [`EgoGraphResponse::nodes`]).
    pub source_id: String,
    /// Target `node_id` (guaranteed present in [`EgoGraphResponse::nodes`]).
    pub target_id: String,
    /// Secret-scrubbed edge relation kind (`"SERVES"`, `"HAS_FINDING"`, `"MAPS_TO_REPO"`, etc.).
    pub kind: String,
    /// Effective intrinsic exploit/transition probability $p_{uv} \in (0.0, 1.0)$.
    pub probability: f64,
    /// UNIX timestamp (seconds) when this edge was first recorded in the graph (`0` if unspecified).
    pub created_at_unix: i64,
}

/// Explicit omission accounting for bounded temporal ego-graph queries (`NEVER_MOCK` honesty).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EgoNotShown {
    /// Candidate edges among returned nodes omitted because `limit_edges` was reached.
    pub edges_clipped: usize,
    /// Reachable frontier neighbor nodes (or excess seeds) omitted because `limit_nodes` was reached.
    pub frontier_clipped: usize,
    /// Requested seeds that were unknown, synthetic, out-of-scope, or belonged to another program.
    pub dangling_nodes: usize,
    /// Unique reachable/induced edges excluded solely because `created_at_unix > as_of_unix`.
    pub temporal_filtered_edges: usize,
}

/// Bounded temporal ego-graph neighborhood response emitted by [`ChainGraph::ego_neighborhood`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EgoGraphResponse {
    /// Owning program identifier.
    pub program_id: String,
    /// Effective clamped BFS hop depth (`1..=2`).
    pub hops: u8,
    /// Temporal cutoff applied to edges (`None` = live latest graph).
    pub as_of_unix: Option<i64>,
    /// Bounded risk-enriched nodes with secret-scrubbed labels/keys.
    pub nodes: Vec<EgoNode>,
    /// Bounded directed edges among returned nodes with deterministic `edge_id`s.
    pub edges: Vec<EgoEdge>,
    /// Exact counts of clipped nodes/edges, dangling seeds, and temporally filtered edges.
    pub not_shown: EgoNotShown,
    /// Total non-synthetic, in-scope nodes belonging to `program_id`.
    pub total_program_nodes: usize,
    /// Total directed edges between non-synthetic, in-scope nodes belonging to `program_id`.
    pub total_program_edges: usize,
}

/// Computes a deterministic 24-hex BLAKE3 edge identifier for [`EgoEdge`].
///
/// Uses domain-separated null-delimited preimage:
/// `blake3("lg1\0" || program_id || "\0" || source_id || "\0" || target_id || "\0" || kind)[..24]`.
#[must_use]
pub fn deterministic_edge_id(
    program_id: &str,
    source_id: &str,
    target_id: &str,
    kind: &str,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"lg1\0");
    hasher.update(program_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(source_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(target_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(kind.as_bytes());
    let hex_full = hasher.finalize().to_hex();
    hex_full
        .as_str()
        .get(..24)
        .unwrap_or(hex_full.as_str())
        .to_owned()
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
    created_at_unix: Option<i64>,
}

impl AdjEdge {
    fn effective_prob(&self) -> f64 {
        self.explicit_prob
            .unwrap_or_else(|| prob_from_weight_millis(self.weight_millis))
    }

    fn effective_created_at_unix(&self) -> i64 {
        self.created_at_unix.unwrap_or(0)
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

    /// Returns `(node_id, canonical_key)` for every non-synthetic node belonging to `program_id`.
    pub(crate) fn non_synthetic_program_node_keys(
        &self,
        program_id: &str,
    ) -> Vec<(String, String)> {
        let Some(prog_indices) = self.program_nodes.get(program_id) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(prog_indices.len());
        for &idx in prog_indices {
            let idx_node = &self.nodes[idx];
            if !idx_node.is_synthetic_hub {
                out.push((
                    idx_node.node.node_id.clone(),
                    idx_node.node.canonical_key.clone(),
                ));
            }
        }
        out
    }

    /// Looks up the `canonical_key` for an indexed `node_id` in `O(1)`.
    pub(crate) fn canonical_key_for_node(&self, node_id: &str) -> Option<&str> {
        self.id_to_idx
            .get(node_id)
            .map(|&idx| self.nodes[idx].node.canonical_key.as_str())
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
        self.nodes[idx].remediation_effort = Some(effort.clamp(1, MAX_FINITE_REMEDIATION_EFFORT));
        true
    }

    /// Adds a directed [`GraphEdge`] between two indexed nodes in the same `program_id`.
    ///
    /// Returns `false` if either endpoint is absent, identical, or belongs to a different program.
    pub fn add_edge(&mut self, edge: GraphEdge) -> bool {
        self.add_edge_internal(edge, None, None)
    }

    /// Adds a directed [`GraphEdge`] with an explicit UNIX creation timestamp (seconds) used for
    /// `as_of_unix` temporal slicing in [`ChainGraph::ego_neighborhood`].
    ///
    /// Returns `false` if either endpoint is absent, identical, or belongs to a different program.
    pub fn add_edge_at(&mut self, edge: GraphEdge, created_at_unix: i64) -> bool {
        self.add_edge_internal(edge, None, Some(created_at_unix))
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
        self.add_edge_internal(edge, sanitized, None)
    }

    /// Adds a directed [`GraphEdge`] with both an explicit intrinsic success probability
    /// $p_{uv} \in (0, 1)$ and an explicit UNIX creation timestamp (seconds).
    ///
    /// Non-finite probabilities (`NaN`, `±Inf`) fall back safely to the normalized cost prior.
    pub fn add_edge_with_probability_at(
        &mut self,
        edge: GraphEdge,
        success_prob: f64,
        created_at_unix: i64,
    ) -> bool {
        let sanitized = if success_prob.is_finite() {
            Some(success_prob.clamp(1e-6, 1.0 - 1e-6))
        } else {
            None
        };
        self.add_edge_internal(edge, sanitized, Some(created_at_unix))
    }

    fn add_edge_internal(
        &mut self,
        edge: GraphEdge,
        explicit_prob: Option<f64>,
        created_at_unix: Option<i64>,
    ) -> bool {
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
            if let Some(ts) = created_at_unix {
                existing.created_at_unix =
                    Some(existing.created_at_unix.map_or(ts, |cur| cur.min(ts)));
            }
        } else {
            let pos = self.adj[src].len();
            self.adj[src].push(AdjEdge {
                dst,
                relation: edge.relation,
                weight_millis: weight,
                explicit_prob,
                created_at_unix,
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

        let created_ts = finding.first_seen_unix;
        let _ = self.add_edge_at(
            GraphEdge {
                src_node_id: host_node_id.clone(),
                dst_node_id: url_node_id.clone(),
                relation: "SERVES".into(),
                weight_millis: 50,
            },
            created_ts,
        );
        let _ = self.add_edge_with_probability_at(
            GraphEdge {
                src_node_id: url_node_id,
                dst_node_id: finding_node_id.clone(),
                relation: "HAS_FINDING".into(),
                weight_millis: 50,
            },
            finding_prob,
            created_ts,
        );
        let _ = self.add_edge_at(
            GraphEdge {
                src_node_id: finding_node_id.clone(),
                dst_node_id: host_node_id,
                relation: "AFFECTS_HOST".into(),
                weight_millis: 100,
            },
            created_ts,
        );

        self.link_same_org_boundary_findings(
            &finding.program_id,
            &finding_node_id,
            &host,
            Some(created_ts),
        );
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
        if route_norm.contains(':') || route_norm.contains('{') || route_norm.contains('*') {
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
        let prog_indices = self.program_nodes.get(program_id)?;
        let local_n = prog_indices.len();
        let mut global_to_local: HashMap<usize, usize> = HashMap::with_capacity(local_n);
        for (local_i, &global_i) in prog_indices.iter().enumerate() {
            global_to_local.insert(global_i, local_i);
        }
        let &src_local = global_to_local.get(&src)?;

        // Pareto-optimal hop-bounded Dijkstra sized strictly to `program_id`'s local subgraph:
        // states are popped in non-decreasing order of cost, so any pop of `u` with
        // `hops >= best_hops[local_u]` is strictly dominated and skipped in O(1).
        let mut best_hops: Vec<u16> = vec![u16::MAX; local_n];
        let mut states: Vec<(usize, usize, Option<usize>)> = Vec::new();
        let mut heap: BinaryHeap<Reverse<(u64, u8, usize)>> = BinaryHeap::new();

        states.push((src, src_local, None));
        heap.push(Reverse((0, 0, 0)));

        let mut expanded = 0_usize;
        let mut goal_state: Option<(u64, usize)> = None;

        while let Some(Reverse((cost, hops, sid))) = heap.pop() {
            if expanded >= self.config.max_nodes_expanded {
                break;
            }
            let (u, u_local, _) = states[sid];
            if u16::from(hops) >= best_hops[u_local] {
                continue;
            }
            best_hops[u_local] = u16::from(hops);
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
                let Some(&v_local) = global_to_local.get(&v) else {
                    continue;
                };
                let v_node = &self.nodes[v];
                if v_node.node.scope_distance > self.config.max_scope_distance {
                    continue;
                }
                if u16::from(next_hops) >= best_hops[v_local] {
                    continue;
                }
                let next_cost = cost.saturating_add(u64::from(edge.weight_millis));
                let next_sid = states.len();
                states.push((v, v_local, Some(sid)));
                heap.push(Reverse((next_cost, next_hops, next_sid)));
            }
        }

        let (final_cost, mut cur_sid) = goal_state?;
        let mut rev = Vec::new();
        loop {
            let (node_idx, _, prev_sid) = states[cur_sid];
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

        let local_n = prog_indices.len();
        let mut global_to_local: HashMap<usize, usize> = HashMap::with_capacity(local_n);
        for (local_i, &global_i) in prog_indices.iter().enumerate() {
            global_to_local.insert(global_i, local_i);
        }

        let mut dedup_chains: BTreeMap<String, ChainFinding> = BTreeMap::new();
        let mut matched_curated_pairs: HashSet<(usize, usize)> = HashSet::new();

        // 1. Multi-source Pareto-hop capability-automaton Dijkstra per active curated spec:
        //    finds globally minimum-cost valid 2- or 3-step paths to every reachable sink in ONE
        //    program-local flat-array pass (zero O(S*V) blowup on multi-program graphs).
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
                local_n,
                &global_to_local,
                &spec_sources,
                spec,
                &mut dedup_chains,
                &mut matched_curated_pairs,
            );
        }

        // 2. General cross-layer escalation synthesis using reusable epoch-stamped Pareto
        //    `(node, hops)` flat scratch buffers sized strictly to `local_n`.
        //    Skipped in O(1) unless the program spans >= 2 distinct intelligence layers AND has a sink.
        if prog_layer_mask.count_ones() >= 2 && prog_has_sink {
            let mut scratch = FlatDijkstraScratch::new(local_n);
            let cross_layer_source_cap = self.config.max_chains_per_program.max(64);
            for &src in entry_sources.iter().take(cross_layer_source_cap) {
                scratch.run_bounded(self, src, &global_to_local);
                for &(dst, dst_local) in &scratch.visited {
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
                        scratch.reconstruct(src, dst_local, usize::from(self.config.max_hops))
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
                            let total_cost = scratch.dist[dst_local];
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

    #[allow(clippy::too_many_arguments)]
    fn search_curated_spec_multi_source(
        &self,
        program_id: &str,
        local_n: usize,
        global_to_local: &HashMap<usize, usize>,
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

        // Flat 2-origin Pareto table `best_origins[local_node * num_steps + step]` sized strictly
        // to `local_n` (not all programs in `self.nodes`): since pops are monotone in cost,
        // storing up to 2 distinct `(origin_src, best_hops)` pairs per `(node, step)` keeps hub
        // expansion strictly `O(1)` while ensuring a self-bouncing multi-tagged source `A` can
        // never starve a distinct source `B` from traversing a shared synthetic org hub to reach `A`.
        let mut best_origins: Vec<[(usize, u16); 2]> =
            vec![[(usize::MAX, u16::MAX); 2]; local_n * num_steps];
        let mut states: Vec<(usize, usize, Option<usize>, usize)> =
            Vec::with_capacity(spec_sources.len() * 2);
        let mut heap: BinaryHeap<Reverse<(u64, u8, usize, usize)>> = BinaryHeap::new();

        for &src in spec_sources {
            // Advance at most 1 step on `src` so a single multi-tagged finding can never
            // self-complete a multi-step curated spec in 0 hops.
            if seq.is_empty() || (self.nodes[src].cap_mask & seq[0].bit()) == 0 {
                continue;
            }
            let Some(&src_local) = global_to_local.get(&src) else {
                continue;
            };
            let init_step = 1;
            let sid = states.len();
            states.push((src, src_local, None, src));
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
            let (u, u_local, _, origin_src) = states[sid];
            let slot = u_local * num_steps + step;
            if !record_origin_visit(&mut best_origins[slot], origin_src, u16::from(hops)) {
                continue;
            }
            expanded += 1;

            if step == target_step {
                if hops >= 1 {
                    let mut rev = Vec::new();
                    let mut cur = sid;
                    loop {
                        let (node_idx, _, prev_sid, _) = states[cur];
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
                let Some(&v_local) = global_to_local.get(&v) else {
                    continue;
                };
                let v_node = &self.nodes[v];
                if v_node.node.scope_distance > self.config.max_scope_distance {
                    continue;
                }
                let next_step = advance_capability_step(step, v_node.cap_mask, seq);
                let next_slot = v_local * num_steps + next_step;
                if origin_slot_dominated(&best_origins[next_slot], origin_src, u16::from(next_hops))
                {
                    continue;
                }
                let next_cost = cost.saturating_add(u64::from(edge.weight_millis));
                let next_sid = states.len();
                states.push((v, v_local, Some(sid), origin_src));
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

    /// Executes a strictly program-isolated, bounded 1–2 hop temporal ego-graph query.
    ///
    /// Guarantees:
    /// - Strict `program_id` isolation: unknown, out-of-scope, synthetic, or cross-program seeds
    ///   are counted in [`EgoNotShown::dangling_nodes`] and never leak data across programs.
    /// - Empty `query.seeds` auto-selects up to 4 top choke-point / high-impact sink / high-risk
    ///   nodes of `program_id` so UI & MCP callers open a meaningful attack-chain view immediately.
    /// - Enforces `hops.clamp(1, 2)`, `limit_nodes.clamp(1, 128)`, `limit_edges.clamp(1, 256)`,
    ///   optional `edge_kinds` filtering, and `as_of_unix` temporal slicing (`created_at_unix >
    ///   as_of_unix` excluded and recorded in [`EgoNotShown::temporal_filtered_edges`]).
    /// - Enriches returned nodes with [`BayesianRiskPropagator`] marginal compromise probability,
    ///   [`ChokePointMinCutAnalyzer`] min-cut choke-point status (when sinks exist), and normalized
    ///   counterfactual marginal contribution share (`shapley_share`).
    /// - Assigns deterministic 24-hex BLAKE3 edge IDs via [`deterministic_edge_id`] and scrubs
    ///   every returned `canonical_key`, `label`, and `kind` through [`SecretRedactor`].
    #[must_use]
    pub fn ego_neighborhood(&self, query: &EgoQuery) -> EgoGraphResponse {
        let hops = query.hops.clamp(MIN_EGO_HOPS, MAX_EGO_HOPS);
        let limit_nodes = query.limit_nodes.clamp(1, MAX_EGO_LIMIT_NODES);
        let limit_edges = query.limit_edges.clamp(1, MAX_EGO_LIMIT_EDGES);

        let Some(prog_indices) = self.program_nodes.get(&query.program_id) else {
            let mut seen_seeds: HashSet<&str> = HashSet::with_capacity(query.seeds.len());
            let mut dangling_nodes = 0_usize;
            for seed in &query.seeds {
                if seen_seeds.insert(seed.as_str()) {
                    dangling_nodes += 1;
                }
            }
            return EgoGraphResponse {
                program_id: query.program_id.clone(),
                hops,
                as_of_unix: query.as_of_unix,
                nodes: Vec::new(),
                edges: Vec::new(),
                not_shown: EgoNotShown {
                    dangling_nodes,
                    ..EgoNotShown::default()
                },
                total_program_nodes: 0,
                total_program_edges: 0,
            };
        };

        // 1. Collect real, non-synthetic, in-scope nodes belonging strictly to `query.program_id`.
        let mut real_nodes: Vec<usize> = Vec::with_capacity(prog_indices.len());
        let mut real_node_set: HashSet<usize> = HashSet::with_capacity(prog_indices.len());
        for &idx in prog_indices {
            let Some(idx_node) = self.nodes.get(idx) else {
                continue;
            };
            if idx_node.is_synthetic_hub
                || idx_node.node.program_id != query.program_id
                || idx_node.node.scope_distance > self.config.max_scope_distance
            {
                continue;
            }
            real_nodes.push(idx);
            real_node_set.insert(idx);
        }
        let total_program_nodes = real_nodes.len();

        // Build program-local reverse adjacency over real edges and count total program edges.
        let mut rev_adj: HashMap<usize, Vec<(usize, usize)>> =
            HashMap::with_capacity(total_program_nodes);
        let mut real_degree: HashMap<usize, usize> = HashMap::with_capacity(total_program_nodes);
        let mut total_program_edges = 0_usize;
        for &u in &real_nodes {
            if let Some(edges) = self.adj.get(u) {
                for (edge_pos, edge) in edges.iter().enumerate() {
                    if real_node_set.contains(&edge.dst) {
                        total_program_edges += 1;
                        rev_adj.entry(edge.dst).or_default().push((u, edge_pos));
                        *real_degree.entry(u).or_insert(0) += 1;
                        *real_degree.entry(edge.dst).or_insert(0) += 1;
                    }
                }
            }
        }

        // 2. Real Bayesian marginal risk + Dinic min-cut choke points (when sinks exist)
        //    + normalized counterfactual marginal contribution share.
        let bayesian = BayesianRiskPropagator::new().propagate(self, &query.program_id);
        let has_sinks = !bayesian.high_impact_sinks.is_empty();
        let mut min_cut_set: HashSet<String> = HashSet::new();
        let mut shapley_shares: HashMap<String, f64> = HashMap::new();

        if has_sinks {
            let cut_plan = ChokePointMinCutAnalyzer::new().analyze(self, &query.program_id);
            for nid in &cut_plan.min_cut_nodes {
                min_cut_set.insert(nid.clone());
            }
            let total_drop: f64 = cut_plan
                .choke_point_rankings
                .iter()
                .map(|r| sanitize_prob_f64(r.counterfactual_risk_drop, 0.0, 0.0, f64::MAX))
                .sum();
            if total_drop > 1e-12 {
                for r in &cut_plan.choke_point_rankings {
                    let drop_val =
                        sanitize_prob_f64(r.counterfactual_risk_drop, 0.0, 0.0, f64::MAX);
                    let share = (drop_val / total_drop).clamp(0.0, 1.0);
                    shapley_shares.insert(r.node_id.clone(), share);
                }
            } else if !cut_plan.min_cut_nodes.is_empty() && cut_plan.baseline_sink_risk > 1e-12 {
                let equal_share = (1.0 / (cut_plan.min_cut_nodes.len() as f64)).clamp(0.0, 1.0);
                for nid in &cut_plan.min_cut_nodes {
                    shapley_shares.insert(nid.clone(), equal_share);
                }
            }
        }

        let risk_of = |idx: usize| -> f64 {
            self.nodes
                .get(idx)
                .and_then(|n| bayesian.node_marginals.get(&n.node.node_id).copied())
                .map_or(0.0, |p| sanitize_prob_f64(p, 0.0, 0.0, 1.0))
        };
        let share_of = |idx: usize| -> f64 {
            self.nodes
                .get(idx)
                .and_then(|n| shapley_shares.get(&n.node.node_id).copied())
                .map_or(0.0, |s| sanitize_prob_f64(s, 0.0, 0.0, 1.0))
        };
        let is_choke_of = |idx: usize| -> bool {
            self.nodes
                .get(idx)
                .is_some_and(|n| min_cut_set.contains(&n.node.node_id))
        };
        let is_sink_of = |idx: usize| -> bool {
            self.nodes
                .get(idx)
                .is_some_and(|n| n.capabilities.iter().any(|c| c.is_high_impact_sink()))
        };
        let is_entry_of = |idx: usize| -> bool {
            self.nodes
                .get(idx)
                .is_some_and(|n| n.capabilities.iter().any(|c| c.is_entry_capability()))
        };

        // 3. Resolve explicit seeds (strictly isolated to `query.program_id`) or auto-select up to 4.
        let mut dangling_nodes = 0_usize;
        let mut seed_indices: Vec<usize> = Vec::new();
        if query.seeds.is_empty() {
            let mut ranked = real_nodes.clone();
            ranked.sort_by(|&a, &b| {
                is_choke_of(b)
                    .cmp(&is_choke_of(a))
                    .then_with(|| is_sink_of(b).cmp(&is_sink_of(a)))
                    .then_with(|| risk_of(b).total_cmp(&risk_of(a)))
                    .then_with(|| share_of(b).total_cmp(&share_of(a)))
                    .then_with(|| is_entry_of(b).cmp(&is_entry_of(a)))
                    .then_with(|| {
                        real_degree
                            .get(&b)
                            .copied()
                            .unwrap_or(0)
                            .cmp(&real_degree.get(&a).copied().unwrap_or(0))
                    })
                    .then_with(|| {
                        let ka = self
                            .nodes
                            .get(a)
                            .map_or("", |n| n.node.canonical_key.as_str());
                        let kb = self
                            .nodes
                            .get(b)
                            .map_or("", |n| n.node.canonical_key.as_str());
                        ka.cmp(kb)
                    })
                    .then_with(|| {
                        let ia = self.nodes.get(a).map_or("", |n| n.node.node_id.as_str());
                        let ib = self.nodes.get(b).map_or("", |n| n.node.node_id.as_str());
                        ia.cmp(ib)
                    })
            });
            seed_indices.extend(
                ranked
                    .into_iter()
                    .take(DEFAULT_EGO_AUTO_SEEDS.min(limit_nodes)),
            );
        } else {
            let mut seen_inputs: HashSet<&str> = HashSet::with_capacity(query.seeds.len());
            let mut seen_idx: HashSet<usize> = HashSet::with_capacity(query.seeds.len());
            for raw_seed in &query.seeds {
                if !seen_inputs.insert(raw_seed.as_str()) {
                    continue;
                }
                match self.id_to_idx.get(raw_seed).copied() {
                    Some(idx) if real_node_set.contains(&idx) => {
                        if seen_idx.insert(idx) {
                            seed_indices.push(idx);
                        }
                    }
                    _ => {
                        dangling_nodes += 1;
                    }
                }
            }
        }

        if seed_indices.is_empty() {
            return EgoGraphResponse {
                program_id: query.program_id.clone(),
                hops,
                as_of_unix: query.as_of_unix,
                nodes: Vec::new(),
                edges: Vec::new(),
                not_shown: EgoNotShown {
                    dangling_nodes,
                    ..EgoNotShown::default()
                },
                total_program_nodes,
                total_program_edges,
            };
        }

        // Prepare optional case-insensitive `edge_kinds` allowlist.
        let allowed_edge_kinds: Option<HashSet<String>> = if query.edge_kinds.is_empty() {
            None
        } else {
            Some(
                query
                    .edge_kinds
                    .iter()
                    .map(|k| k.trim().to_ascii_lowercase())
                    .collect(),
            )
        };
        let edge_kind_matches = |rel: &str| -> bool {
            allowed_edge_kinds
                .as_ref()
                .is_none_or(|allowed| allowed.contains(&rel.to_ascii_lowercase()))
        };

        // 4. Level-by-level bounded BFS up to `hops` with deterministic risk/probability ordering.
        let mut node_hop: HashMap<usize, u8> = HashMap::with_capacity(limit_nodes);
        let mut included_order: Vec<usize> = Vec::with_capacity(limit_nodes);
        let mut seed_set: HashSet<usize> = HashSet::with_capacity(seed_indices.len());
        let mut clipped_frontier: HashSet<usize> = HashSet::new();
        let mut temporal_filtered_set: HashSet<(usize, usize)> = HashSet::new();

        for &s in &seed_indices {
            if included_order.len() < limit_nodes {
                if let std::collections::hash_map::Entry::Vacant(slot) = node_hop.entry(s) {
                    slot.insert(0);
                    seed_set.insert(s);
                    included_order.push(s);
                }
            } else if !node_hop.contains_key(&s) {
                clipped_frontier.insert(s);
            }
        }

        let mut current_level: Vec<usize> = included_order.clone();
        for depth in 1..=hops {
            if current_level.is_empty() {
                break;
            }
            let mut candidate_best_prob: HashMap<usize, f64> = HashMap::new();

            for &u in &current_level {
                // Outgoing edges u -> v
                if matches!(query.direction, EgoDirection::Out | EgoDirection::Both) {
                    if let Some(edges) = self.adj.get(u) {
                        for (edge_pos, edge) in edges.iter().enumerate() {
                            if !real_node_set.contains(&edge.dst) {
                                continue;
                            }
                            if !edge_kind_matches(&edge.relation) {
                                continue;
                            }
                            if let Some(cutoff) = query.as_of_unix {
                                if edge.effective_created_at_unix() > cutoff {
                                    temporal_filtered_set.insert((u, edge_pos));
                                    continue;
                                }
                            }
                            let v = edge.dst;
                            if node_hop.contains_key(&v) {
                                continue;
                            }
                            let p = edge.effective_prob();
                            candidate_best_prob
                                .entry(v)
                                .and_modify(|cur| {
                                    if p > *cur {
                                        *cur = p;
                                    }
                                })
                                .or_insert(p);
                        }
                    }
                }

                // Incoming edges src -> u
                if matches!(query.direction, EgoDirection::In | EgoDirection::Both) {
                    if let Some(in_edges) = rev_adj.get(&u) {
                        for &(src, edge_pos) in in_edges {
                            let Some(edge) = self.adj.get(src).and_then(|v| v.get(edge_pos)) else {
                                continue;
                            };
                            if !edge_kind_matches(&edge.relation) {
                                continue;
                            }
                            if let Some(cutoff) = query.as_of_unix {
                                if edge.effective_created_at_unix() > cutoff {
                                    temporal_filtered_set.insert((src, edge_pos));
                                    continue;
                                }
                            }
                            if node_hop.contains_key(&src) {
                                continue;
                            }
                            let p = edge.effective_prob();
                            candidate_best_prob
                                .entry(src)
                                .and_modify(|cur| {
                                    if p > *cur {
                                        *cur = p;
                                    }
                                })
                                .or_insert(p);
                        }
                    }
                }
            }

            let mut candidates: Vec<(usize, f64)> = candidate_best_prob.into_iter().collect();
            candidates.sort_by(|&(va, pa), &(vb, pb)| {
                risk_of(vb)
                    .total_cmp(&risk_of(va))
                    .then_with(|| pb.total_cmp(&pa))
                    .then_with(|| is_choke_of(vb).cmp(&is_choke_of(va)))
                    .then_with(|| is_sink_of(vb).cmp(&is_sink_of(va)))
                    .then_with(|| {
                        let ka = self
                            .nodes
                            .get(va)
                            .map_or("", |n| n.node.canonical_key.as_str());
                        let kb = self
                            .nodes
                            .get(vb)
                            .map_or("", |n| n.node.canonical_key.as_str());
                        ka.cmp(kb)
                    })
                    .then_with(|| {
                        let ia = self.nodes.get(va).map_or("", |n| n.node.node_id.as_str());
                        let ib = self.nodes.get(vb).map_or("", |n| n.node.node_id.as_str());
                        ia.cmp(ib)
                    })
            });

            let mut next_level: Vec<usize> = Vec::new();
            for (v, _) in candidates {
                if included_order.len() < limit_nodes {
                    node_hop.insert(v, depth);
                    included_order.push(v);
                    next_level.push(v);
                } else {
                    clipped_frontier.insert(v);
                }
            }
            current_level = next_level;
        }

        // 5. Collect directed edges among included nodes respecting direction, edge_kinds, & as_of.
        let redactor = SecretRedactor::new();
        struct RankedEgoEdge {
            edge: EgoEdge,
            endpoint_risk_sum: f64,
            min_hop: u8,
            src_key: String,
            dst_key: String,
        }

        let mut candidate_edges: Vec<RankedEgoEdge> = Vec::new();
        for &u in &included_order {
            let Some(&hop_u) = node_hop.get(&u) else {
                continue;
            };
            let Some(u_node) = self.nodes.get(u) else {
                continue;
            };
            let Some(edges) = self.adj.get(u) else {
                continue;
            };
            for (edge_pos, edge) in edges.iter().enumerate() {
                let v = edge.dst;
                let Some(&hop_v) = node_hop.get(&v) else {
                    continue;
                };
                let direction_ok = match query.direction {
                    EgoDirection::Both => true,
                    EgoDirection::Out => hop_u < hops,
                    EgoDirection::In => hop_v < hops,
                };
                if !direction_ok {
                    continue;
                }
                if !edge_kind_matches(&edge.relation) {
                    continue;
                }
                let created_ts = edge.effective_created_at_unix();
                if let Some(cutoff) = query.as_of_unix {
                    if created_ts > cutoff {
                        temporal_filtered_set.insert((u, edge_pos));
                        continue;
                    }
                }
                let Some(v_node) = self.nodes.get(v) else {
                    continue;
                };
                let scrubbed_kind = sanitize_ansi_cwe150(&redactor.scrub(&edge.relation));
                let edge_id = deterministic_edge_id(
                    &query.program_id,
                    &u_node.node.node_id,
                    &v_node.node.node_id,
                    &scrubbed_kind,
                );
                let prob = sanitize_prob_f64(edge.effective_prob(), 0.5, 0.0, 1.0);
                candidate_edges.push(RankedEgoEdge {
                    edge: EgoEdge {
                        edge_id,
                        source_id: u_node.node.node_id.clone(),
                        target_id: v_node.node.node_id.clone(),
                        kind: scrubbed_kind,
                        probability: prob,
                        created_at_unix: created_ts,
                    },
                    endpoint_risk_sum: risk_of(u) + risk_of(v),
                    min_hop: hop_u.min(hop_v),
                    src_key: u_node.node.canonical_key.clone(),
                    dst_key: v_node.node.canonical_key.clone(),
                });
            }
        }

        candidate_edges.sort_by(|a, b| {
            b.edge
                .probability
                .total_cmp(&a.edge.probability)
                .then_with(|| b.endpoint_risk_sum.total_cmp(&a.endpoint_risk_sum))
                .then_with(|| a.min_hop.cmp(&b.min_hop))
                .then_with(|| a.src_key.cmp(&b.src_key))
                .then_with(|| a.dst_key.cmp(&b.dst_key))
                .then_with(|| a.edge.kind.cmp(&b.edge.kind))
                .then_with(|| a.edge.edge_id.cmp(&b.edge.edge_id))
        });

        let edges_clipped = candidate_edges.len().saturating_sub(limit_edges);
        let edges: Vec<EgoEdge> = candidate_edges
            .into_iter()
            .take(limit_edges)
            .map(|r| r.edge)
            .collect();

        // 6. Materialize secret-scrubbed, deterministically sorted `EgoNode`s.
        let mut nodes: Vec<EgoNode> = Vec::with_capacity(included_order.len());
        for &idx in &included_order {
            let Some(idx_node) = self.nodes.get(idx) else {
                continue;
            };
            let scrubbed_key = sanitize_ansi_cwe150(&redactor.scrub(&idx_node.node.canonical_key));
            let scrubbed_label = derive_ego_node_label(&idx_node.node, &redactor);
            let scrubbed_kind = sanitize_ansi_cwe150(&redactor.scrub(&idx_node.node.kind));
            nodes.push(EgoNode {
                node_id: idx_node.node.node_id.clone(),
                canonical_key: scrubbed_key,
                label: scrubbed_label,
                kind: scrubbed_kind,
                hop: node_hop.get(&idx).copied().unwrap_or(0),
                is_seed: seed_set.contains(&idx),
                is_sink: is_sink_of(idx),
                is_choke_point: is_choke_of(idx),
                marginal_risk: risk_of(idx),
                shapley_share: share_of(idx),
            });
        }

        nodes.sort_by(|a, b| {
            a.hop
                .cmp(&b.hop)
                .then_with(|| b.is_choke_point.cmp(&a.is_choke_point))
                .then_with(|| b.marginal_risk.total_cmp(&a.marginal_risk))
                .then_with(|| b.shapley_share.total_cmp(&a.shapley_share))
                .then_with(|| a.canonical_key.cmp(&b.canonical_key))
                .then_with(|| a.node_id.cmp(&b.node_id))
        });

        EgoGraphResponse {
            program_id: query.program_id.clone(),
            hops,
            as_of_unix: query.as_of_unix,
            nodes,
            edges,
            not_shown: EgoNotShown {
                edges_clipped,
                frontier_clipped: clipped_frontier.len(),
                dangling_nodes,
                temporal_filtered_edges: temporal_filtered_set.len(),
            },
            total_program_nodes,
            total_program_edges,
        }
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
        created_at_unix: Option<i64>,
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
                let _ = self.add_edge_internal(
                    GraphEdge {
                        src_node_id: new_node_id.to_owned(),
                        dst_node_id: hub_id.clone(),
                        relation: "SAME_ORG_BOUNDARY".into(),
                        weight_millis: 50,
                    },
                    None,
                    created_at_unix,
                );
            }
            if has_b {
                let _ = self.add_edge_internal(
                    GraphEdge {
                        src_node_id: hub_id,
                        dst_node_id: new_node_id.to_owned(),
                        relation: "SAME_ORG_BOUNDARY".into(),
                        weight_millis: 50,
                    },
                    None,
                    created_at_unix,
                );
            }
        }
    }
}

fn derive_ego_node_label(node: &GraphNode, redactor: &SecretRedactor) -> String {
    let raw = if let Ok(serde_json::Value::Object(map)) =
        serde_json::from_str::<serde_json::Value>(&node.metadata_json)
    {
        map.get("label")
            .or_else(|| map.get("title"))
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                let sink_kind = map
                    .get("sink_kind")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let route = map
                    .get("route_pattern")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                match (sink_kind, route) {
                    (Some(sk), Some(rt)) => Some(format!("{sk} ({rt})")),
                    (Some(sk), None) => Some(sk.to_owned()),
                    _ => None,
                }
            })
            .unwrap_or_else(|| node.canonical_key.clone())
    } else {
        node.canonical_key.clone()
    };
    sanitize_ansi_cwe150(&redactor.scrub(&raw))
}

/// Reusable epoch-stamped Pareto `(node, hops)` flat-`Vec` Dijkstra scratch buffer
/// (`O(1)` dominance pruning, zero per-source allocations, exact `max_hops` compliance).
struct FlatDijkstraScratch {
    epoch: u32,
    best_hops_epoch: Vec<u32>,
    best_hops: Vec<u16>,
    goal_epoch: Vec<u32>,
    dist: Vec<u64>,
    goal_state: Vec<usize>,
    visited: Vec<(usize, usize)>,
    states: Vec<(usize, usize, Option<usize>)>,
    heap: BinaryHeap<Reverse<(u64, u8, usize)>>,
}

impl FlatDijkstraScratch {
    fn new(local_nodes: usize) -> Self {
        Self {
            epoch: 0,
            best_hops_epoch: vec![0; local_nodes],
            best_hops: vec![u16::MAX; local_nodes],
            goal_epoch: vec![0; local_nodes],
            dist: vec![u64::MAX; local_nodes],
            goal_state: vec![usize::MAX; local_nodes],
            visited: Vec::new(),
            states: Vec::new(),
            heap: BinaryHeap::new(),
        }
    }

    fn reset(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.best_hops_epoch.fill(0);
            self.goal_epoch.fill(0);
            self.epoch = 1;
        }
        self.visited.clear();
        self.states.clear();
        self.heap.clear();
    }

    fn run_bounded(
        &mut self,
        graph: &ChainGraph,
        start: usize,
        global_to_local: &HashMap<usize, usize>,
    ) {
        self.reset();
        let Some(&start_local) = global_to_local.get(&start) else {
            return;
        };
        let ep = self.epoch;
        let max_hops = graph.config.max_hops;
        self.states.push((start, start_local, None));
        self.heap.push(Reverse((0, 0, 0)));

        let mut expanded = 0_usize;
        while let Some(Reverse((cost, hops, sid))) = self.heap.pop() {
            if expanded >= graph.config.max_nodes_expanded {
                break;
            }
            let (u, u_local, _) = self.states[sid];
            let prev_best_hops = if self.best_hops_epoch[u_local] == ep {
                self.best_hops[u_local]
            } else {
                u16::MAX
            };
            if u16::from(hops) >= prev_best_hops {
                continue;
            }
            self.best_hops_epoch[u_local] = ep;
            self.best_hops[u_local] = u16::from(hops);
            expanded += 1;

            // Because heap pops are non-decreasing in `cost` and every pushed state satisfies
            // `hops <= max_hops`, the first pop of `u` is guaranteed to be a globally minimum-cost
            // bounded path with an immutable parent chain in `self.states`.
            if self.goal_epoch[u_local] != ep {
                self.goal_epoch[u_local] = ep;
                self.dist[u_local] = cost;
                self.goal_state[u_local] = sid;
                self.visited.push((u, u_local));
            }

            if hops >= max_hops {
                continue;
            }

            let next_hops = hops.saturating_add(1);
            for edge in &graph.adj[u] {
                let v = edge.dst;
                let Some(&v_local) = global_to_local.get(&v) else {
                    continue;
                };
                let v_node = &graph.nodes[v];
                if v_node.node.scope_distance > graph.config.max_scope_distance {
                    continue;
                }
                if self.best_hops_epoch[v_local] == ep
                    && u16::from(next_hops) >= self.best_hops[v_local]
                {
                    continue;
                }
                let next_cost = cost.saturating_add(u64::from(edge.weight_millis));
                let next_sid = self.states.len();
                self.states.push((v, v_local, Some(sid)));
                self.heap.push(Reverse((next_cost, next_hops, next_sid)));
            }
        }
    }

    fn reconstruct(&self, start: usize, dst_local: usize, max_hops: usize) -> Option<Vec<usize>> {
        if self.goal_epoch[dst_local] != self.epoch {
            return None;
        }
        let mut cur_sid = self.goal_state[dst_local];
        let mut rev = Vec::new();
        let mut edges_taken = 0_usize;
        loop {
            let (node_idx, _, prev_sid) = self.states[cur_sid];
            rev.push(node_idx);
            match prev_sid {
                Some(ps) => {
                    edges_taken += 1;
                    if edges_taken > max_hops {
                        return None;
                    }
                    cur_sid = ps;
                }
                None => break,
            }
        }
        if rev.last().copied() != Some(start) {
            return None;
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
    let mut collapsed = String::with_capacity(lower.len() + 1);
    for seg in lower.split('/').filter(|s| !s.is_empty()) {
        collapsed.push('/');
        collapsed.push_str(seg);
    }
    if collapsed.is_empty() {
        collapsed.push('/');
    }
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

    #[test]
    fn normalize_route_pattern_and_ironforge_wildcard_star_matching() {
        assert_eq!(normalize_route_pattern("///"), Some("/".to_owned()));
        assert_eq!(normalize_route_pattern("//"), Some("/".to_owned()));
        assert_eq!(normalize_route_pattern("/"), Some("/".to_owned()));
        assert_eq!(
            normalize_route_pattern("/api/*/admin///?debug=1#top"),
            Some("/api/*/admin".to_owned())
        );

        let prog = "h1:wildcard-star";
        let mut g = ChainGraph::new();
        let url_id =
            deterministic_node_id(prog, "url", "https://api.acme.test/api/v2/admin/export");
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: url_id.clone(),
                program_id: prog.into(),
                kind: "url".into(),
                canonical_key: "https://api.acme.test/api/v2/admin/export".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::UndocumentedRoute],
        ));

        g.ingest_ironforge_sink(&IronforgeSinkSignal {
            program_id: prog.into(),
            signal_id: "sig_star_admin".into(),
            repo_canonical: "repo:github.com/acme/api".into(),
            route_pattern: "/api/*/admin".into(),
            sink_kind: "authz_drift".into(),
            cwe_id: Some("CWE-862".into()),
            file_path: "src/admin.rs".into(),
            line: 42,
            confidence: 0.90,
        });

        let sink_id = deterministic_node_id(prog, "sast_sink", "sig_star_admin");
        let path = g.shortest_path(prog, &url_id, &sink_id);
        assert!(
            path.is_some(),
            "wildcard `*` route pattern `/api/*/admin` must match `/api/v2/admin/export`"
        );
    }

    #[test]
    fn flat_dijkstra_scratch_pareto_hops_preserves_bounded_paths_and_enforces_max_hops() {
        let prog = "h1:pareto-hops";
        let mut g = ChainGraph::with_config(ChainSynthConfig {
            max_hops: 3,
            ..ChainSynthConfig::default()
        });
        // Cross-layer graph where `S -> X -> Y -> M` is cheaper (cost 30, 3 hops) than
        // `S -> M` (cost 100, 1 hop), and `M -> T` (cost 10, 1 hop) reaches sink `T` in IronforgeSast.
        // Without Pareto `(node, hops)` tracking, the 3-hop path to `M` blocks `S -> M -> T` (2 hops)!
        let s = deterministic_node_id(prog, "finding", "src_entry");
        let x = deterministic_node_id(prog, "url", "hop_x");
        let y = deterministic_node_id(prog, "url", "hop_y");
        let m = deterministic_node_id(prog, "url", "mid_m");
        let t = deterministic_node_id(prog, "sast_sink", "sink_t");
        let too_far = deterministic_node_id(prog, "sast_sink", "sink_far");

        for (id, key, kind, layer, caps) in [
            (
                &s,
                "src_entry",
                "finding",
                GraphLayer::ExternalAsm,
                vec![CapabilityTag::CorsOriginReflection],
            ),
            (&x, "hop_x", "url", GraphLayer::ExternalAsm, vec![]),
            (&y, "hop_y", "url", GraphLayer::ExternalAsm, vec![]),
            (&m, "mid_m", "url", GraphLayer::ExternalAsm, vec![]),
            (
                &t,
                "sink_t",
                "sast_sink",
                GraphLayer::IronforgeSast,
                vec![CapabilityTag::SastCodeExecSink],
            ),
            (
                &too_far,
                "sink_far",
                "sast_sink",
                GraphLayer::IronforgeSast,
                vec![CapabilityTag::SastCodeExecSink],
            ),
        ] {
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
                &caps,
            ));
        }

        for (u, v, w) in [
            (&s, &x, 10_u32),
            (&x, &y, 10),
            (&y, &m, 10),
            (&s, &m, 100),
            (&m, &t, 10),
            (&t, &too_far, 10),
        ] {
            assert!(g.add_edge(GraphEdge {
                src_node_id: u.clone(),
                dst_node_id: v.clone(),
                relation: "LINK".into(),
                weight_millis: w,
            }));
        }

        let chains = g.synthesize_chains(prog);
        assert!(
            chains
                .iter()
                .any(|c| c.member_finding_ids.contains(&"sink_t".to_owned())),
            "Pareto `(node, hops)` FlatDijkstraScratch must recover valid 2-hop cross-layer path S->M->T"
        );
        // `S -> M -> T -> too_far` is 3 hops (allowed), while adding one more hop exceeds max_hops=3.
        let prog_indices = g.program_nodes.get(prog).expect("prog");
        let mut g2l = HashMap::new();
        for (li, &gi) in prog_indices.iter().enumerate() {
            g2l.insert(gi, li);
        }
        let s_idx = g.id_to_idx[&s];
        let t_local = g2l[&g.id_to_idx[&t]];
        let mut scratch = FlatDijkstraScratch::new(prog_indices.len());
        scratch.run_bounded(&g, s_idx, &g2l);
        let path_t = scratch
            .reconstruct(s_idx, t_local, 3)
            .expect("S->M->T must reconstruct within max_hops=3");
        assert_eq!(path_t.len(), 3); // S, M, T (2 edges)
        assert_eq!(scratch.dist[t_local], 110);
    }

    #[test]
    fn compact_noisy_or_graph_and_min_cut_match_bayesian_propagator_on_cyclic_and_dag_graphs() {
        let prog = "h1:compact-parity";
        let mut g = ChainGraph::new();
        let f1 = Finding {
            finding_key: "fk_a".into(),
            program_id: prog.into(),
            platform: Platform::HackerOne,
            target_url: "https://app.acme.test/api/v1/profile".into(),
            rule_id: "info_leak_uuid".into(),
            matcher_name: "m1".into(),
            title: "UUID info leak".into(),
            severity: FindingSeverity::Medium,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-200".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(5.3),
            redacted_evidence: "info_leak".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_000,
        };
        let f2 = Finding {
            finding_key: "fk_b".into(),
            program_id: prog.into(),
            platform: Platform::HackerOne,
            target_url: "https://api.acme.test/api/v1/orders/42".into(),
            rule_id: "bola_idor".into(),
            matcher_name: "m2".into(),
            title: "BOLA cross-tenant read".into(),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(8.2),
            redacted_evidence: "bola".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_000_010,
            last_seen_unix: 1_700_000_010,
        };
        g.ingest_finding(&f1);
        g.ingest_finding(&f2);

        let cfg = BayesianRiskConfig::default();
        let prop = BayesianRiskPropagator::with_config(cfg.clone());
        let ref_base = prop.propagate(&g, prog);

        let compact = CompactNoisyOrGraph::from_chain_graph(&g, prog, &cfg).expect("compact");
        let mut scratch = compact.new_scratch();
        let fast_base = compact.aggregate_sink_risk(&mut scratch);
        assert!((fast_base - ref_base.aggregate_sink_risk).abs() < 1e-12);

        // Verify single-node counterfactual drops match `BayesianRiskPropagator` exactly.
        let plan = ChokePointMinCutAnalyzer::new().analyze(&g, prog);
        assert!((plan.baseline_sink_risk - ref_base.aggregate_sink_risk).abs() < 1e-12);
        for rank in &plan.choke_point_rankings {
            let mut excl = BTreeSet::new();
            excl.insert(rank.node_id.clone());
            let cf = prop.propagate_excluding_nodes(&g, prog, &excl);
            let expected_drop = (ref_base.aggregate_sink_risk - cf.aggregate_sink_risk).max(0.0);
            assert!(
                (rank.counterfactual_risk_drop - expected_drop).abs() < 1e-8,
                "counterfactual drop mismatch for {}: got {}, expected {}",
                rank.node_id,
                rank.counterfactual_risk_drop,
                expected_drop
            );
        }
    }

    #[test]
    fn dinic_parallel_large_effort_overrides_never_collide_with_flow_inf() {
        let prog = "h1:dinic-flow-inf";
        let mut g = ChainGraph::new();
        let e1 = deterministic_node_id(prog, "finding", "e1");
        let e2 = deterministic_node_id(prog, "finding", "e2");
        let t = deterministic_node_id(prog, "sast_sink", "sink");

        for (id, key, kind, caps) in [
            (&e1, "e1", "finding", vec![CapabilityTag::ExposedSourcemap]),
            (&e2, "e2", "finding", vec![CapabilityTag::OpenRedirect]),
            (&t, "sink", "sast_sink", vec![CapabilityTag::AuthzDriftSink]),
        ] {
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
                &caps,
            ));
        }
        assert!(g.add_edge_with_probability(
            GraphEdge {
                src_node_id: e1.clone(),
                dst_node_id: t.clone(),
                relation: "MAPS_TO_REPO".into(),
                weight_millis: 50,
            },
            0.80,
        ));
        assert!(g.add_edge_with_probability(
            GraphEdge {
                src_node_id: e2.clone(),
                dst_node_id: t.clone(),
                relation: "MAPS_TO_REPO".into(),
                weight_millis: 50,
            },
            0.80,
        ));

        // Previously `FLOW_INF / 2 + 1` on two parallel paths summed to `>= FLOW_INF` and
        // falsely reported `complete_cut_possible = false` with an empty cut.
        let huge = FLOW_INF / 2 + 1;
        assert!(g.set_node_remediation_effort(&e1, huge));
        assert!(g.set_node_remediation_effort(&e2, u64::MAX));
        assert!(!g.set_node_remediation_effort("missing-node", 10));

        let mut effort_overrides = BTreeMap::new();
        effort_overrides.insert(e1.clone(), huge);
        effort_overrides.insert(e2.clone(), huge);
        effort_overrides.insert("sink".into(), huge);

        let analyzer = ChokePointMinCutAnalyzer::with_config(MinCutConfig {
            effort_overrides,
            ..MinCutConfig::default()
        });
        let plan = analyzer.analyze(&g, prog);
        assert!(
            plan.complete_cut_possible,
            "finite parallel overrides must never collide with FLOW_INF"
        );
        assert_eq!(plan.min_cut_nodes.len(), 1);
        assert_eq!(plan.min_cut_nodes[0], t);
        assert_eq!(plan.total_cut_effort, MAX_FINITE_REMEDIATION_EFFORT);
        assert!(plan.residual_sink_risk.abs() < 1e-12);

        // Two parallel independent entry->sink pairs, each capped at MAX_FINITE_REMEDIATION_EFFORT,
        // must sum cleanly to `2 * MAX_FINITE_REMEDIATION_EFFORT`.
        let t2 = deterministic_node_id(prog, "sast_sink", "sink2");
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: t2.clone(),
                program_id: prog.into(),
                kind: "sast_sink".into(),
                canonical_key: "sink2".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            },
            GraphLayer::IronforgeSast,
            &[CapabilityTag::SastCodeExecSink],
        ));
        assert!(g.add_edge_with_probability(
            GraphEdge {
                src_node_id: e2.clone(),
                dst_node_id: t2.clone(),
                relation: "MAPS_TO_REPO".into(),
                weight_millis: 50,
            },
            0.80,
        ));
        let mut overrides2 = BTreeMap::new();
        overrides2.insert(e1.clone(), huge);
        overrides2.insert(e2.clone(), huge);
        overrides2.insert(t.clone(), huge);
        overrides2.insert(t2.clone(), huge);
        let plan2 = ChokePointMinCutAnalyzer::with_config(MinCutConfig {
            effort_overrides: overrides2,
            ..MinCutConfig::default()
        })
        .analyze(&g, prog);
        assert!(plan2.complete_cut_possible);
        assert_eq!(plan2.min_cut_nodes.len(), 2);
        assert_eq!(plan2.total_cut_effort, 2 * MAX_FINITE_REMEDIATION_EFFORT);

        // Direct Dinic u128 accumulation check even if two edges have raw `FLOW_INF / 2 + 1`.
        let mut net = DinicNetwork::new(4);
        net.add_edge(0, 1, FLOW_INF / 2 + 1);
        net.add_edge(1, 3, FLOW_INF);
        net.add_edge(0, 2, FLOW_INF / 2 + 1);
        net.add_edge(2, 3, FLOW_INF);
        let expected_u128 = u128::from(FLOW_INF / 2 + 1) * 2;
        assert_eq!(net.max_flow(0, 3), Some(expected_u128));

        // Explicit unbreakable FLOW_INF path returns `None` (`complete_cut_possible = false`).
        let mut inf_net = DinicNetwork::new(3);
        inf_net.add_edge(0, 1, FLOW_INF);
        inf_net.add_edge(1, 2, FLOW_INF);
        assert_eq!(inf_net.max_flow(0, 2), None);
        assert!(!inf_net.has_infinite_path(99, 2));
    }

    #[test]
    fn compact_noisy_or_tarjan_scc_isomorphic_on_dag_cyclic_disconnected_and_broken_cycles() {
        let cfg = BayesianRiskConfig {
            leak_prob: 0.02,
            entry_prior: 0.85,
            max_iterations: 128,
            convergence_eps: 1e-13,
        };
        let prop = BayesianRiskPropagator::with_config(cfg.clone());

        // 1. Disconnected cycle NOT reaching sink + DAG chain reaching sink (even under tiny max_iterations).
        let prog_disc = "h1:disc-cycle";
        let mut g_disc = ChainGraph::new();
        let c1 = deterministic_node_id(prog_disc, "finding", "cyc1");
        let c2 = deterministic_node_id(prog_disc, "finding", "cyc2");
        let e = deterministic_node_id(prog_disc, "finding", "entry");
        let m1 = deterministic_node_id(prog_disc, "url", "m1");
        let m2 = deterministic_node_id(prog_disc, "url", "m2");
        let s = deterministic_node_id(prog_disc, "sast_sink", "sink");
        for (id, key, kind, caps) in [
            (&c1, "cyc1", "finding", vec![]),
            (&c2, "cyc2", "finding", vec![]),
            (
                &e,
                "entry",
                "finding",
                vec![CapabilityTag::ExposedSourcemap],
            ),
            (&m1, "m1", "url", vec![]),
            (&m2, "m2", "url", vec![]),
            (&s, "sink", "sast_sink", vec![CapabilityTag::AuthzDriftSink]),
        ] {
            assert!(g_disc.add_node_with_capabilities(
                GraphNode {
                    node_id: id.clone(),
                    program_id: prog_disc.into(),
                    kind: kind.into(),
                    canonical_key: key.into(),
                    scope_distance: 0,
                    hop_depth: 0,
                    metadata_json: "{}".into(),
                },
                GraphLayer::ExternalAsm,
                &caps,
            ));
        }
        for (u, v, p) in [
            (&c1, &c2, 0.7),
            (&c2, &c1, 0.7),
            (&e, &m1, 0.8),
            (&m1, &m2, 0.6),
            (&m2, &s, 0.9),
        ] {
            assert!(g_disc.add_edge_with_probability(
                GraphEdge {
                    src_node_id: u.clone(),
                    dst_node_id: v.clone(),
                    relation: "LINK".into(),
                    weight_millis: 50,
                },
                p,
            ));
        }
        let compact_disc =
            CompactNoisyOrGraph::from_chain_graph(&g_disc, prog_disc, &cfg).expect("disc");
        assert!(CompactNoisyOrGraph::from_chain_graph(&g_disc, "h1:unknown", &cfg).is_none());
        let mut scratch_disc = compact_disc.new_scratch();
        let fast_disc = compact_disc.aggregate_sink_risk(&mut scratch_disc);
        let ref_disc = prop.propagate(&g_disc, prog_disc);
        assert!(
            (fast_disc - ref_disc.aggregate_sink_risk).abs() < 1e-12,
            "disconnected-cycle parity failed: {fast_disc} vs {}",
            ref_disc.aggregate_sink_risk
        );
        // Verify disconnected cycle SCC is NOT inside `sink_scc_indices`.
        assert!(compact_disc
            .sink_scc_indices
            .iter()
            .all(|&idx| matches!(compact_disc.sccs[idx], CompactScc::AcyclicSingle(_))));

        // 2. Interlocking cyclic SCC where excluding one node leaves a cycle and excluding
        //    another breaks ALL cycles (exact parity even under `max_iterations = 1` when broken!).
        let prog_cyc = "h1:broken-cycle";
        let mut g_cyc = ChainGraph::new();
        let n_entry = deterministic_node_id(prog_cyc, "finding", "entry");
        let n_a = deterministic_node_id(prog_cyc, "url", "a");
        let n_b = deterministic_node_id(prog_cyc, "url", "b");
        let n_c = deterministic_node_id(prog_cyc, "url", "c");
        let n_d = deterministic_node_id(prog_cyc, "url", "d");
        let n_sink = deterministic_node_id(prog_cyc, "sast_sink", "sink");
        for (id, key, kind, caps) in [
            (
                &n_entry,
                "entry",
                "finding",
                vec![CapabilityTag::ExposedSourcemap],
            ),
            (&n_a, "a", "url", vec![]),
            (&n_b, "b", "url", vec![]),
            (&n_c, "c", "url", vec![]),
            (&n_d, "d", "url", vec![]),
            (
                &n_sink,
                "sink",
                "sast_sink",
                vec![CapabilityTag::SastCodeExecSink],
            ),
        ] {
            assert!(g_cyc.add_node_with_capabilities(
                GraphNode {
                    node_id: id.clone(),
                    program_id: prog_cyc.into(),
                    kind: kind.into(),
                    canonical_key: key.into(),
                    scope_distance: 0,
                    hop_depth: 0,
                    metadata_json: "{}".into(),
                },
                GraphLayer::ExternalAsm,
                &caps,
            ));
        }
        // Interlocking cycles: a -> b -> c -> a AND c -> d -> c, with entry -> a and c -> sink.
        for (u, v, p) in [
            (&n_entry, &n_a, 0.75),
            (&n_a, &n_b, 0.65),
            (&n_b, &n_c, 0.55),
            (&n_c, &n_a, 0.45),
            (&n_c, &n_d, 0.50),
            (&n_d, &n_c, 0.40),
            (&n_c, &n_sink, 0.85),
        ] {
            assert!(g_cyc.add_edge_with_probability(
                GraphEdge {
                    src_node_id: u.clone(),
                    dst_node_id: v.clone(),
                    relation: "LINK".into(),
                    weight_millis: 50,
                },
                p,
            ));
        }
        let compact_cyc =
            CompactNoisyOrGraph::from_chain_graph(&g_cyc, prog_cyc, &cfg).expect("cyc");
        let mut scratch_cyc = compact_cyc.new_scratch();
        let all_ids = [&n_entry, &n_a, &n_b, &n_c, &n_d, &n_sink];
        // Exhaustively check all 2^6 = 64 exclusion masks!
        for mask in 0..(1_usize << all_ids.len()) {
            let mut excl_set = BTreeSet::new();
            scratch_cyc.excluded.fill(false);
            for (bit, nid) in all_ids.iter().enumerate() {
                if (mask & (1 << bit)) != 0 {
                    excl_set.insert((*nid).clone());
                    let loc = compact_cyc.local_index(nid).expect("loc");
                    scratch_cyc.excluded[loc] = true;
                }
            }
            let ref_rep = prop.propagate_excluding_nodes(&g_cyc, prog_cyc, &excl_set);
            let fast_risk = compact_cyc.aggregate_sink_risk(&mut scratch_cyc);
            assert!(
                (fast_risk - ref_rep.aggregate_sink_risk).abs() < 1e-12,
                "mask={mask:06b} sink risk mismatch: fast={fast_risk}, ref={}",
                ref_rep.aggregate_sink_risk
            );
            compact_cyc.eval_all_probs(&mut scratch_cyc);
            for nid in &all_ids {
                let loc = compact_cyc.local_index(nid).expect("loc");
                let ref_p = ref_rep.node_marginals[nid.as_str()];
                assert!(
                    (scratch_cyc.probs[loc] - ref_p).abs() < 1e-12,
                    "mask={mask:06b} node {nid} mismatch: fast={}, ref={ref_p}",
                    scratch_cyc.probs[loc]
                );
            }
            // Also independently verify every active vertex satisfies the defining Noisy-OR
            // fixed-point equation `P(v) == 1 - (1 - bp[v]) * prod_{u->v} (1 - P(u) * p_uv)`.
            for v in 0..compact_cyc.node_count {
                let expected = if scratch_cyc.excluded[v] {
                    0.0
                } else {
                    let mut surv = (1.0 - compact_cyc.base_prior[v]).clamp(0.0, 1.0);
                    let start = compact_cyc.pred_offsets[v];
                    let end = compact_cyc.pred_offsets[v + 1];
                    for k in start..end {
                        let u = compact_cyc.pred_nodes[k];
                        surv *= (1.0 - scratch_cyc.probs[u] * compact_cyc.pred_probs[k])
                            .clamp(0.0, 1.0);
                    }
                    (1.0 - surv).clamp(0.0, 1.0)
                };
                assert!(
                    (scratch_cyc.probs[v] - expected).abs() < 1e-12,
                    "mask={mask:06b} node {v} violates Noisy-OR fixed point: got {}, rhs={expected}",
                    scratch_cyc.probs[v]
                );
            }
        }

        // Verify SimpleCycle closed-form fixed-point residual directly on an `ingest_finding()`
        // graph (covering both active SimpleCycle and exclusion-broken SimpleCycle!).
        let prog_sc = "h1:simple-cycle-residual";
        let mut g_sc = ChainGraph::new();
        let f_entry = Finding {
            finding_key: "fk_sc_entry".into(),
            program_id: prog_sc.into(),
            platform: Platform::HackerOne,
            target_url: "https://e.acme.test/api/v1/uuids".into(),
            rule_id: "info_leak_rule".into(),
            matcher_name: "m1".into(),
            title: "UUID info leak".into(),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-200".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(7.5),
            redacted_evidence: "uuid leak".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_000,
        };
        let f_sink = Finding {
            finding_key: "fk_sc_sink".into(),
            program_id: prog_sc.into(),
            platform: Platform::HackerOne,
            target_url: "https://s.acme.test/api/v1/orders".into(),
            rule_id: "bola_rule".into(),
            matcher_name: "m1".into(),
            title: "BOLA cross-tenant read".into(),
            severity: FindingSeverity::Critical,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(8.6),
            redacted_evidence: "bola".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_000_010,
            last_seen_unix: 1_700_000_010,
        };
        g_sc.ingest_finding(&f_entry);
        g_sc.ingest_finding(&f_sink);
        let compact_sc = CompactNoisyOrGraph::from_chain_graph(&g_sc, prog_sc, &cfg).expect("sc");
        assert!(
            compact_sc
                .sccs
                .iter()
                .any(|s| matches!(s, CompactScc::SimpleCycle(_))),
            "ingest_finding() host->url->finding->host 3-cycle must be condensed as SimpleCycle"
        );
        let mut scratch_sc = compact_sc.new_scratch();
        // Test both active SimpleCycle and exclusion-broken SimpleCycle (excluding host of sink).
        let sink_host_id = deterministic_node_id(prog_sc, "host", "s.acme.test");
        let sink_host_loc = compact_sc.local_index(&sink_host_id).expect("sink host");
        for exclude_host in [false, true] {
            scratch_sc.excluded.fill(false);
            scratch_sc.excluded[sink_host_loc] = exclude_host;
            compact_sc.eval_all_probs(&mut scratch_sc);
            for v in 0..compact_sc.node_count {
                let expected = if scratch_sc.excluded[v] {
                    0.0
                } else {
                    let mut surv = (1.0 - compact_sc.base_prior[v]).clamp(0.0, 1.0);
                    let start = compact_sc.pred_offsets[v];
                    let end = compact_sc.pred_offsets[v + 1];
                    for k in start..end {
                        let u = compact_sc.pred_nodes[k];
                        surv *=
                            (1.0 - scratch_sc.probs[u] * compact_sc.pred_probs[k]).clamp(0.0, 1.0);
                    }
                    (1.0 - surv).clamp(0.0, 1.0)
                };
                assert!(
                    (scratch_sc.probs[v] - expected).abs() < 1e-13,
                    "SimpleCycle (exclude_host={exclude_host}) node {v} fixed-point residual: got {}, rhs={expected}",
                    scratch_sc.probs[v]
                );
            }
        }

        // Verify broken-cycle exact 1-pass isomorphism even when `max_iterations = 1`!
        let strict_one_iter_cfg = BayesianRiskConfig {
            leak_prob: 0.0,
            entry_prior: 1.0,
            max_iterations: 1,
            convergence_eps: 0.25,
        };
        let prop_one = BayesianRiskPropagator::with_config(strict_one_iter_cfg.clone());
        let compact_one =
            CompactNoisyOrGraph::from_chain_graph(&g_cyc, prog_cyc, &strict_one_iter_cfg)
                .expect("one");
        let mut scratch_one = compact_one.new_scratch();
        // Excluding `c` breaks BOTH cycles `a->b->c->a` and `c->d->c`.
        let mut excl_c = BTreeSet::new();
        excl_c.insert(n_c.clone());
        scratch_one.excluded[compact_one.local_index(&n_c).expect("c")] = true;
        compact_one.eval_all_probs(&mut scratch_one);
        let ref_one = prop_one.propagate_excluding_nodes(&g_cyc, prog_cyc, &excl_c);
        assert!(ref_one.is_acyclic);
        for nid in &all_ids {
            let loc = compact_one.local_index(nid).expect("loc");
            assert!((scratch_one.probs[loc] - ref_one.node_marginals[nid.as_str()]).abs() < 1e-12);
        }

        // 3. Zero-sink graph returns 0.0 immediately and deep chain is stack-safe for Tarjan SCC.
        let mut g_nosink = ChainGraph::new();
        let p_ns = "h1:no-sink";
        let mut prev = None;
        for i in 0..400 {
            let id = deterministic_node_id(p_ns, "url", &format!("u_{i}"));
            assert!(g_nosink.add_node(GraphNode {
                node_id: id.clone(),
                program_id: p_ns.into(),
                kind: "url".into(),
                canonical_key: format!("u_{i}"),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            }));
            if let Some(p_id) = prev {
                assert!(g_nosink.add_edge(GraphEdge {
                    src_node_id: p_id,
                    dst_node_id: id.clone(),
                    relation: "LINK".into(),
                    weight_millis: 10,
                }));
            }
            prev = Some(id);
        }
        let compact_ns =
            CompactNoisyOrGraph::from_chain_graph(&g_nosink, p_ns, &cfg).expect("nosink");
        let mut scratch_ns = compact_ns.new_scratch();
        assert_eq!(compact_ns.aggregate_sink_risk(&mut scratch_ns), 0.0);
    }

    #[test]
    fn normalize_route_pattern_collapses_consecutive_slashes_everywhere() {
        assert_eq!(
            normalize_route_pattern("///api///v1//"),
            Some("/api/v1".to_owned())
        );
        assert_eq!(
            normalize_route_pattern("///API///v1///users//:id//?x=1#top"),
            Some("/api/v1/users/:id".to_owned())
        );
        assert_eq!(
            normalize_route_pattern("api///v2///"),
            Some("/api/v2".to_owned())
        );
        assert_eq!(normalize_route_pattern("///"), Some("/".to_owned()));
        assert_eq!(normalize_route_pattern(""), None);
        assert_eq!(normalize_route_pattern("   "), None);
        assert_eq!(normalize_route_pattern("?only=query#frag"), None);
    }

    #[test]
    fn select_remediable_players_covers_truncation_dinic_hubs_and_empty_branches() {
        let prog = "h1:select-players";
        let mut g = ChainGraph::new();
        let analyzer_full = ChokePointMinCutAnalyzer::new();

        // Unknown program -> empty.
        assert!(analyzer_full
            .select_remediable_players(&g, "h1:missing")
            .is_empty());

        // Entries with no sinks -> empty.
        let f_only_entry = Finding {
            finding_key: "fk_entry_only".into(),
            program_id: prog.into(),
            platform: Platform::HackerOne,
            target_url: "https://e0.acme.test/app.js.map".into(),
            rule_id: "exposed_sourcemap".into(),
            matcher_name: "m1".into(),
            title: "Exposed sourcemap".into(),
            severity: FindingSeverity::Medium,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-200".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(5.3),
            redacted_evidence: "sourcemap".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_000,
        };
        g.ingest_finding(&f_only_entry);
        assert!(analyzer_full.select_remediable_players(&g, prog).is_empty());

        // Build a multi-layer graph with 7 remediable nodes (entries -> choke -> sinks) plus
        // synthetic org_boundary hubs so truncation (`max_counterfactual_candidates = 3`) must
        // invoke Dinic min-cut + CompactNoisyOrGraph::eval_all_probs + priority sort!
        let choke = deterministic_node_id(prog, "finding", "choke_mid");
        let s1 = deterministic_node_id(prog, "sast_sink", "sink_1");
        let s2 = deterministic_node_id(prog, "sast_sink", "sink_2");
        assert!(g.add_node_with_capabilities(
            GraphNode {
                node_id: choke.clone(),
                program_id: prog.into(),
                kind: "finding".into(),
                canonical_key: "choke_mid".into(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: "{}".into(),
            },
            GraphLayer::ExternalAsm,
            &[CapabilityTag::UndocumentedRoute],
        ));
        assert!(g.set_node_remediation_effort(&choke, 5));

        for (sid, key) in [(&s1, "sink_1"), (&s2, "sink_2")] {
            assert!(g.add_node_with_capabilities(
                GraphNode {
                    node_id: sid.clone(),
                    program_id: prog.into(),
                    kind: "sast_sink".into(),
                    canonical_key: key.into(),
                    scope_distance: 0,
                    hop_depth: 2,
                    metadata_json: "{}".into(),
                },
                GraphLayer::IronforgeSast,
                &[CapabilityTag::AuthzDriftSink],
            ));
            assert!(g.set_node_remediation_effort(sid, 40));
            assert!(g.add_edge_with_probability(
                GraphEdge {
                    src_node_id: choke.clone(),
                    dst_node_id: sid.clone(),
                    relation: "MAPS_TO_REPO".into(),
                    weight_millis: 50,
                },
                0.85,
            ));
        }

        for i in 0..4 {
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
            assert!(g.set_node_remediation_effort(&e, 25));
            assert!(g.add_edge_with_probability(
                GraphEdge {
                    src_node_id: e,
                    dst_node_id: choke.clone(),
                    relation: "LINK".into(),
                    weight_millis: 50,
                },
                0.70,
            ));
        }

        let capped = ChokePointMinCutAnalyzer::with_config(MinCutConfig {
            max_counterfactual_candidates: 3,
            ..MinCutConfig::default()
        });
        let selected = capped.select_remediable_players(&g, prog);
        assert_eq!(selected.len(), 3);
        assert_eq!(
            selected[0].0, choke,
            "truncation must prioritize Dinic min-cut choke point first"
        );

        let full_plan = capped.analyze(&g, prog);
        let plan_ids: BTreeSet<String> = full_plan
            .choke_point_rankings
            .iter()
            .map(|r| r.node_id.clone())
            .collect();
        let selected_ids: BTreeSet<String> = selected.into_iter().map(|(id, _)| id).collect();
        assert_eq!(
            selected_ids, plan_ids,
            "select_remediable_players must match analyze() candidate set exactly"
        );
    }

    fn ego_node_spec(
        program: &str,
        kind: &str,
        key: &str,
        metadata_json: &str,
    ) -> (String, GraphNode) {
        let id = deterministic_node_id(program, kind, key);
        let node = GraphNode {
            node_id: id.clone(),
            program_id: program.into(),
            kind: kind.into(),
            canonical_key: key.into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: metadata_json.into(),
        };
        (id, node)
    }

    #[test]
    fn ego_neighborhood_empty_seeds_auto_selects_top_choke_sink_and_high_risk_nodes() {
        let prog = "h1:ego-autoseed";
        let mut g = ChainGraph::new();

        // Unknown program returns empty cleanly.
        let missing = g.ego_neighborhood(&EgoQuery {
            program_id: "h1:nonexistent".into(),
            ..EgoQuery::default()
        });
        assert!(missing.nodes.is_empty());
        assert!(missing.edges.is_empty());
        assert_eq!(missing.total_program_nodes, 0);
        assert_eq!(missing.total_program_edges, 0);
        assert_eq!(missing.not_shown, EgoNotShown::default());

        // Build funnel: 3 entries -> single choke point -> 2 sinks + 4 neutral low-risk nodes.
        let (choke_id, choke_node) = ego_node_spec(prog, "finding", "choke_gateway", "{}");
        assert!(g.add_node_with_capabilities(
            choke_node,
            GraphLayer::ExternalAsm,
            &[CapabilityTag::UndocumentedRoute],
        ));
        assert!(g.set_node_remediation_effort(&choke_id, 5));

        let mut sink_ids = Vec::new();
        for i in 0..2 {
            let (sid, snode) = ego_node_spec(prog, "sast_sink", &format!("sink_{i}"), "{}");
            assert!(g.add_node_with_capabilities(
                snode,
                GraphLayer::IronforgeSast,
                &[CapabilityTag::AuthzDriftSink],
            ));
            assert!(g.set_node_remediation_effort(&sid, 40));
            assert!(g.add_edge_with_probability(
                GraphEdge {
                    src_node_id: choke_id.clone(),
                    dst_node_id: sid.clone(),
                    relation: "MAPS_TO_REPO".into(),
                    weight_millis: 40,
                },
                0.85,
            ));
            sink_ids.push(sid);
        }

        for i in 0..3 {
            let (eid, enode) = ego_node_spec(prog, "finding", &format!("entry_{i}"), "{}");
            assert!(g.add_node_with_capabilities(
                enode,
                GraphLayer::ExternalAsm,
                &[CapabilityTag::ExposedSourcemap],
            ));
            assert!(g.set_node_remediation_effort(&eid, 30));
            assert!(g.add_edge_with_probability(
                GraphEdge {
                    src_node_id: eid,
                    dst_node_id: choke_id.clone(),
                    relation: "EMITS_JS".into(),
                    weight_millis: 40,
                },
                0.75,
            ));
        }

        for i in 0..4 {
            let (_nid, nnode) = ego_node_spec(prog, "fqdn", &format!("idle{i}.acme.test"), "{}");
            assert!(g.add_node_with_capabilities(nnode, GraphLayer::ExternalAsm, &[]));
        }

        let resp = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            ..EgoQuery::default()
        });
        assert_eq!(resp.total_program_nodes, 10);
        assert_eq!(resp.total_program_edges, 5);
        assert_eq!(resp.hops, 1);

        let seeds: Vec<&EgoNode> = resp.nodes.iter().filter(|n| n.is_seed).collect();
        assert_eq!(
            seeds.len(),
            DEFAULT_EGO_AUTO_SEEDS,
            "empty seeds must auto-select up to 4 top nodes"
        );
        assert!(seeds.iter().all(|n| n.hop == 0));
        assert!(
            seeds
                .iter()
                .any(|n| n.node_id == choke_id && n.is_choke_point),
            "choke point must be auto-selected as seed"
        );
        for sid in &sink_ids {
            assert!(
                seeds.iter().any(|n| &n.node_id == sid && n.is_sink),
                "high-impact sink {sid} must be auto-selected as seed"
            );
        }
        // Unconnected idle nodes must not displace connected high-risk neighborhood.
        assert!(
            !resp
                .nodes
                .iter()
                .any(|n| n.canonical_key.starts_with("idle")),
            "disconnected zero-risk idle nodes should not be pulled into auto-selected ego graph"
        );

        // Zero-risk plain graph (no entries/sinks) still auto-selects deterministically by degree.
        let mut plain = ChainGraph::new();
        let p2 = "h1:ego-plain";
        let (hub, hub_n) = ego_node_spec(p2, "fqdn", "hub.acme.test", "{}");
        assert!(plain.add_node(hub_n));
        for i in 0..5 {
            let (leaf, leaf_n) =
                ego_node_spec(p2, "url", &format!("https://hub.acme.test/{i}"), "{}");
            assert!(plain.add_node(leaf_n));
            assert!(plain.add_edge(GraphEdge {
                src_node_id: hub.clone(),
                dst_node_id: leaf,
                relation: "SERVES".into(),
                weight_millis: 50,
            }));
        }
        let plain_resp = plain.ego_neighborhood(&EgoQuery {
            program_id: p2.into(),
            ..EgoQuery::default()
        });
        assert_eq!(plain_resp.nodes.len(), 6);
        assert!(plain_resp
            .nodes
            .iter()
            .any(|n| n.node_id == hub && n.is_seed && n.hop == 0));
        assert!(plain_resp
            .nodes
            .iter()
            .all(|n| !n.is_choke_point && n.shapley_share == 0.0));
    }

    #[test]
    fn ego_neighborhood_hops_one_vs_two_and_clamping() {
        let prog = "h1:ego-hops";
        let mut g = ChainGraph::new();
        let mut ids = Vec::new();
        for i in 0..4 {
            let (id, node) =
                ego_node_spec(prog, "url", &format!("https://app.acme.test/n{i}"), "{}");
            assert!(g.add_node(node));
            ids.push(id);
        }
        for i in 0..3 {
            assert!(g.add_edge(GraphEdge {
                src_node_id: ids[i].clone(),
                dst_node_id: ids[i + 1].clone(),
                relation: "LINKS_TO".into(),
                weight_millis: 50,
            }));
        }

        // hops=0 clamps to 1 -> includes n0 (hop 0) and n1 (hop 1) only.
        let r_clamp_lo = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            seeds: vec![ids[0].clone()],
            hops: 0,
            direction: EgoDirection::Out,
            ..EgoQuery::default()
        });
        assert_eq!(r_clamp_lo.hops, 1);
        let lo_ids: BTreeSet<&str> = r_clamp_lo
            .nodes
            .iter()
            .map(|n| n.node_id.as_str())
            .collect();
        assert_eq!(lo_ids, BTreeSet::from([ids[0].as_str(), ids[1].as_str()]));
        assert_eq!(r_clamp_lo.edges.len(), 1);
        assert_eq!(r_clamp_lo.not_shown.frontier_clipped, 0);

        // hops=9 clamps to 2 -> includes n0 (0), n1 (1), n2 (2), and excludes n3 (hop 3).
        let r_clamp_hi = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            seeds: vec![ids[0].clone()],
            hops: 9,
            direction: EgoDirection::Out,
            ..EgoQuery::default()
        });
        assert_eq!(r_clamp_hi.hops, 2);
        let hi_map: BTreeMap<&str, u8> = r_clamp_hi
            .nodes
            .iter()
            .map(|n| (n.node_id.as_str(), n.hop))
            .collect();
        assert_eq!(hi_map.len(), 3);
        assert_eq!(hi_map.get(ids[0].as_str()), Some(&0));
        assert_eq!(hi_map.get(ids[1].as_str()), Some(&1));
        assert_eq!(hi_map.get(ids[2].as_str()), Some(&2));
        assert!(!hi_map.contains_key(ids[3].as_str()));
        assert_eq!(r_clamp_hi.edges.len(), 2);
    }

    #[test]
    fn ego_neighborhood_directions_out_in_both_and_cycle_edges() {
        let prog = "h1:ego-dir";
        let mut g = ChainGraph::new();
        let (in2, in2_n) = ego_node_spec(prog, "fqdn", "in2.acme.test", "{}");
        let (in1, in1_n) = ego_node_spec(prog, "fqdn", "in1.acme.test", "{}");
        let (center, center_n) = ego_node_spec(prog, "url", "https://center.acme.test/", "{}");
        let (out1, out1_n) = ego_node_spec(prog, "url", "https://out1.acme.test/", "{}");
        let (out2, out2_n) = ego_node_spec(prog, "url", "https://out2.acme.test/", "{}");
        for n in [in2_n, in1_n, center_n, out1_n, out2_n] {
            assert!(g.add_node(n));
        }

        // Directional chain: in2 -> in1 -> center -> out1 -> out2
        // plus reverse cycle edge out1 -> center to verify 1-hop Out excludes reverse edge!
        for (src, dst, rel) in [
            (&in2, &in1, "CNAME_TO"),
            (&in1, &center, "SERVES"),
            (&center, &out1, "EMITS_JS"),
            (&out1, &out2, "LINKS_TO"),
            (&out1, &center, "AFFECTS_HOST"),
        ] {
            assert!(g.add_edge(GraphEdge {
                src_node_id: src.clone(),
                dst_node_id: dst.clone(),
                relation: rel.into(),
                weight_millis: 50,
            }));
        }

        // Out (1 hop): center -> out1 ONLY (excludes in1 and excludes back-edge out1 -> center).
        let r_out1 = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            seeds: vec![center.clone()],
            hops: 1,
            direction: EgoDirection::Out,
            ..EgoQuery::default()
        });
        let out1_nodes: BTreeSet<&str> = r_out1.nodes.iter().map(|n| n.node_id.as_str()).collect();
        assert_eq!(out1_nodes, BTreeSet::from([center.as_str(), out1.as_str()]));
        assert_eq!(r_out1.edges.len(), 1);
        assert_eq!(r_out1.edges[0].source_id, center);
        assert_eq!(r_out1.edges[0].target_id, out1);

        // In (2 hops): in2 -> in1 -> center AND out1 -> center (since out1 has an edge into center),
        // excluding center -> out1 (hop(out1)=1 < 2? wait: out1 is hop 1 so in1->center, out1->center, in2->in1).
        let r_in1 = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            seeds: vec![center.clone()],
            hops: 1,
            direction: EgoDirection::In,
            ..EgoQuery::default()
        });
        let in1_nodes: BTreeSet<&str> = r_in1.nodes.iter().map(|n| n.node_id.as_str()).collect();
        assert_eq!(
            in1_nodes,
            BTreeSet::from([center.as_str(), in1.as_str(), out1.as_str()])
        );
        assert!(
            r_in1.edges.iter().all(|e| e.target_id == center),
            "1-hop In must only return edges entering center, got {:?}",
            r_in1.edges
        );
        assert_eq!(r_in1.edges.len(), 2);

        // Both (2 hops): reaches all 5 nodes and all 5 edges.
        let r_both2 = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            seeds: vec![center],
            hops: 2,
            direction: EgoDirection::Both,
            ..EgoQuery::default()
        });
        assert_eq!(r_both2.nodes.len(), 5);
        assert_eq!(r_both2.edges.len(), 5);
    }

    #[test]
    fn ego_neighborhood_edge_kinds_filtering_and_case_insensitivity() {
        let prog = "h1:ego-kinds";
        let mut g = ChainGraph::new();
        let (seed, seed_n) = ego_node_spec(prog, "fqdn", "api.acme.test", "{}");
        let (n_serves, n_serves_node) =
            ego_node_spec(prog, "url", "https://api.acme.test/v1", "{}");
        let (n_cname, n_cname_node) = ego_node_spec(prog, "fqdn", "edge.acme.test", "{}");
        let (n_cve, n_cve_node) = ego_node_spec(prog, "cve_prior", "CVE-2025-11111", "{}");
        for n in [seed_n, n_serves_node, n_cname_node, n_cve_node] {
            assert!(g.add_node(n));
        }
        assert!(g.add_edge(GraphEdge {
            src_node_id: seed.clone(),
            dst_node_id: n_serves.clone(),
            relation: "SERVES".into(),
            weight_millis: 50,
        }));
        assert!(g.add_edge(GraphEdge {
            src_node_id: seed.clone(),
            dst_node_id: n_cname.clone(),
            relation: "CNAME_TO".into(),
            weight_millis: 50,
        }));
        assert!(g.add_edge(GraphEdge {
            src_node_id: seed.clone(),
            dst_node_id: n_cve.clone(),
            relation: "EXPOSES_CVE".into(),
            weight_millis: 50,
        }));

        // Empty edge_kinds -> all 3 edges.
        let r_all = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            seeds: vec![seed.clone()],
            hops: 1,
            direction: EgoDirection::Out,
            edge_kinds: Vec::new(),
            ..EgoQuery::default()
        });
        assert_eq!(r_all.nodes.len(), 4);
        assert_eq!(r_all.edges.len(), 3);

        // Case-insensitive subset filter ("serves", "EXPOSES_CVE").
        let r_filtered = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            seeds: vec![seed.clone()],
            hops: 1,
            direction: EgoDirection::Out,
            edge_kinds: vec!["serves".into(), "EXPOSES_CVE".into()],
            ..EgoQuery::default()
        });
        let filtered_nodes: BTreeSet<&str> = r_filtered
            .nodes
            .iter()
            .map(|n| n.node_id.as_str())
            .collect();
        assert_eq!(
            filtered_nodes,
            BTreeSet::from([seed.as_str(), n_serves.as_str(), n_cve.as_str()])
        );
        assert!(!filtered_nodes.contains(n_cname.as_str()));
        assert_eq!(r_filtered.edges.len(), 2);

        // Non-matching edge kind returns only the seed with 0 edges.
        let r_none = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            seeds: vec![seed.clone()],
            hops: 2,
            direction: EgoDirection::Both,
            edge_kinds: vec!["MAPS_TO_IAC".into()],
            ..EgoQuery::default()
        });
        assert_eq!(r_none.nodes.len(), 1);
        assert_eq!(r_none.nodes[0].node_id, seed);
        assert!(r_none.edges.is_empty());
    }

    #[test]
    fn ego_neighborhood_as_of_unix_temporal_slicing_and_finding_timestamps() {
        let prog = "h1:ego-temporal";
        let mut g = ChainGraph::new();
        let (a, a_n) = ego_node_spec(prog, "fqdn", "t0.acme.test", "{}");
        let (b, b_n) = ego_node_spec(prog, "url", "https://t0.acme.test/old", "{}");
        let (c, c_n) = ego_node_spec(prog, "url", "https://t0.acme.test/mid", "{}");
        let (d, d_n) = ego_node_spec(prog, "url", "https://t0.acme.test/new", "{}");
        for n in [a_n, b_n, c_n, d_n] {
            assert!(g.add_node(n));
        }

        assert!(g.add_edge_with_probability_at(
            GraphEdge {
                src_node_id: a.clone(),
                dst_node_id: b.clone(),
                relation: "SERVES".into(),
                weight_millis: 50,
            },
            0.8,
            1_700_000_100,
        ));
        assert!(g.add_edge_at(
            GraphEdge {
                src_node_id: b.clone(),
                dst_node_id: c.clone(),
                relation: "LINKS_TO".into(),
                weight_millis: 50,
            },
            1_700_000_200,
        ));
        assert!(g.add_edge_at(
            GraphEdge {
                src_node_id: a.clone(),
                dst_node_id: d.clone(),
                relation: "SERVES".into(),
                weight_millis: 50,
            },
            1_700_000_500,
        ));
        // Future edge between included nodes (b -> a) at t=600.
        assert!(g.add_edge_at(
            GraphEdge {
                src_node_id: b.clone(),
                dst_node_id: a.clone(),
                relation: "AFFECTS_HOST".into(),
                weight_millis: 50,
            },
            1_700_000_600,
        ));

        // Slice at t=150 (Both, hops=2): only a->b (100) survives; b->c (200), a->d (500), b->a (600) filtered = 3!
        let r_150 = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            seeds: vec![a.clone()],
            hops: 2,
            direction: EgoDirection::Both,
            as_of_unix: Some(1_700_000_150),
            ..EgoQuery::default()
        });
        assert_eq!(r_150.as_of_unix, Some(1_700_000_150));
        assert_eq!(r_150.nodes.len(), 2);
        assert_eq!(r_150.edges.len(), 1);
        assert_eq!(r_150.edges[0].created_at_unix, 1_700_000_100);
        assert_eq!(r_150.not_shown.temporal_filtered_edges, 3);
        assert_eq!(r_150.not_shown.frontier_clipped, 0);

        // With edge_kinds=["SERVES"] at t=150: only a->d (500) matches SERVES and fails as_of -> 1!
        let r_150_serves = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            seeds: vec![a.clone()],
            hops: 2,
            direction: EgoDirection::Both,
            edge_kinds: vec!["SERVES".into()],
            as_of_unix: Some(1_700_000_150),
            ..EgoQuery::default()
        });
        assert_eq!(r_150_serves.edges.len(), 1);
        assert_eq!(r_150_serves.not_shown.temporal_filtered_edges, 1);

        // Slice at t=250: a->b (100) and b->c (200) survive; a->d (500) and b->a (600) filtered = 2!
        let r_250 = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            seeds: vec![a.clone()],
            hops: 2,
            direction: EgoDirection::Both,
            as_of_unix: Some(1_700_000_250),
            ..EgoQuery::default()
        });
        assert_eq!(r_250.nodes.len(), 3);
        assert_eq!(r_250.edges.len(), 2);
        assert_eq!(r_250.not_shown.temporal_filtered_edges, 2);

        // Verify `ingest_finding` automatically records `first_seen_unix` on created edges.
        let p_find = "h1:ego-finding-ts";
        let mut gf = ChainGraph::new();
        let mut f_old = finding(
            p_find,
            "fk_old",
            "https://shop.acme.test/early",
            "info_leak_rule",
            "Early leak",
            "CWE-200",
        );
        f_old.first_seen_unix = 1_700_001_000;
        let mut f_new = finding(
            p_find,
            "fk_new",
            "https://shop.acme.test/late",
            "bola_rule",
            "Late BOLA",
            "CWE-639",
        );
        f_new.first_seen_unix = 1_700_002_000;
        gf.ingest_finding(&f_old);
        gf.ingest_finding(&f_new);

        let host_id = deterministic_node_id(p_find, "host", "shop.acme.test");
        let r_early = gf.ego_neighborhood(&EgoQuery {
            program_id: p_find.into(),
            seeds: vec![host_id],
            hops: 2,
            direction: EgoDirection::Out,
            as_of_unix: Some(1_700_001_500),
            ..EgoQuery::default()
        });
        assert!(r_early.nodes.iter().any(|n| n.canonical_key == "fk_old"));
        assert!(!r_early.nodes.iter().any(|n| n.canonical_key == "fk_new"));
        assert!(r_early.not_shown.temporal_filtered_edges >= 1);
    }

    #[test]
    fn ego_neighborhood_limits_clamping_and_exact_not_shown_accounting() {
        let prog = "h1:ego-limits";
        let mut g = ChainGraph::new();
        let (center, center_n) = ego_node_spec(prog, "finding", "seed_center", "{}");
        assert!(g.add_node_with_capabilities(
            center_n,
            GraphLayer::ExternalAsm,
            &[CapabilityTag::ExposedSourcemap],
        ));

        // Attach 8 outgoing neighbors with varying probabilities + tie cases on canonical_key.
        let specs = [
            ("n_alpha", 0.90),
            ("n_beta", 0.90),
            ("n_gamma", 0.80),
            ("n_delta", 0.70),
            ("n_epsilon", 0.60),
            ("n_zeta", 0.50),
            ("n_eta", 0.40),
            ("n_theta", 0.30),
        ];
        let mut neighbor_ids = Vec::new();
        for (name, prob) in specs {
            let (nid, node) = ego_node_spec(prog, "url", name, "{}");
            assert!(g.add_node(node));
            assert!(g.add_edge_with_probability(
                GraphEdge {
                    src_node_id: center.clone(),
                    dst_node_id: nid.clone(),
                    relation: "LINKS_TO".into(),
                    weight_millis: 50,
                },
                prob,
            ));
            // Second distinct edge kind between center and each neighbor -> 16 total outgoing edges!
            assert!(g.add_edge_with_probability(
                GraphEdge {
                    src_node_id: center.clone(),
                    dst_node_id: nid.clone(),
                    relation: "SERVES".into(),
                    weight_millis: 80,
                },
                prob * 0.5,
            ));
            neighbor_ids.push(nid);
        }

        // Case 1: limit_nodes=4 (seed + top 3 neighbors: n_alpha, n_beta, n_gamma), limit_edges=4 (6 induced -> 2 clipped).
        let r1 = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            seeds: vec![center.clone()],
            hops: 1,
            direction: EgoDirection::Out,
            limit_nodes: 4,
            limit_edges: 4,
            ..EgoQuery::default()
        });
        assert_eq!(r1.nodes.len(), 4);
        assert_eq!(r1.not_shown.frontier_clipped, 5);
        assert_eq!(r1.edges.len(), 4);
        assert_eq!(r1.not_shown.edges_clipped, 2);
        let returned_keys: Vec<&str> = r1.nodes.iter().map(|n| n.canonical_key.as_str()).collect();
        assert_eq!(
            returned_keys,
            vec!["seed_center", "n_alpha", "n_beta", "n_gamma"]
        );

        // Every returned edge must point exclusively to returned nodes (zero dangling edges).
        let returned_node_ids: HashSet<&str> =
            r1.nodes.iter().map(|n| n.node_id.as_str()).collect();
        for e in &r1.edges {
            assert!(returned_node_ids.contains(e.source_id.as_str()));
            assert!(returned_node_ids.contains(e.target_id.as_str()));
        }

        // Case 2: limit_nodes=0 clamps to 1 (only seed fits, all 8 neighbors clipped).
        let r_min = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            seeds: vec![center.clone()],
            hops: 1,
            direction: EgoDirection::Out,
            limit_nodes: 0,
            limit_edges: 0,
            ..EgoQuery::default()
        });
        assert_eq!(r_min.nodes.len(), 1);
        assert_eq!(r_min.nodes[0].node_id, center);
        assert_eq!(r_min.not_shown.frontier_clipped, 8);
        assert!(r_min.edges.is_empty());

        // Case 3: upper clamp (128 nodes, 256 edges) verified on large star graph.
        let p_big = "h1:ego-upper-clamp";
        let mut g_big = ChainGraph::new();
        let (big_seed, big_seed_n) = ego_node_spec(p_big, "fqdn", "big.acme.test", "{}");
        assert!(g_big.add_node(big_seed_n));
        for i in 0..140 {
            let (nid, node) =
                ego_node_spec(p_big, "url", &format!("https://big.acme.test/{i:03}"), "{}");
            assert!(g_big.add_node(node));
            for rel in ["SERVES", "LINKS_TO", "EMITS_JS"] {
                assert!(g_big.add_edge(GraphEdge {
                    src_node_id: big_seed.clone(),
                    dst_node_id: nid.clone(),
                    relation: rel.into(),
                    weight_millis: 50,
                }));
            }
        }
        let r_big = g_big.ego_neighborhood(&EgoQuery {
            program_id: p_big.into(),
            seeds: vec![big_seed],
            hops: 1,
            direction: EgoDirection::Out,
            limit_nodes: 999,
            limit_edges: 999,
            ..EgoQuery::default()
        });
        assert_eq!(r_big.nodes.len(), MAX_EGO_LIMIT_NODES);
        assert_eq!(r_big.not_shown.frontier_clipped, 141 - MAX_EGO_LIMIT_NODES);
        assert_eq!(r_big.edges.len(), MAX_EGO_LIMIT_EDGES);
        // 127 included neighbors * 3 edges each = 381 induced edges; 381 - 256 = 125 clipped.
        assert_eq!(
            r_big.not_shown.edges_clipped,
            (MAX_EGO_LIMIT_NODES - 1) * 3 - MAX_EGO_LIMIT_EDGES
        );
    }

    #[test]
    fn ego_neighborhood_strict_cross_program_isolation_and_dangling_nodes() {
        let prog_a = "h1:program-alpha";
        let prog_b = "h1:program-beta";
        let mut g = ChainGraph::new();

        let (a1, a1_n) = ego_node_spec(prog_a, "fqdn", "alpha.test", "{}");
        let (a2, a2_n) = ego_node_spec(prog_a, "url", "https://alpha.test/api", "{}");
        let (b1, b1_n) = ego_node_spec(prog_b, "fqdn", "secret-beta.test", "{}");
        let (b2, b2_n) = ego_node_spec(prog_b, "url", "https://secret-beta.test/internal", "{}");
        for n in [a1_n, a2_n, b1_n, b2_n] {
            assert!(g.add_node(n));
        }
        assert!(g.add_edge(GraphEdge {
            src_node_id: a1.clone(),
            dst_node_id: a2.clone(),
            relation: "SERVES".into(),
            weight_millis: 50,
        }));
        assert!(g.add_edge(GraphEdge {
            src_node_id: b1.clone(),
            dst_node_id: b2,
            relation: "SERVES".into(),
            weight_millis: 50,
        }));

        // Querying program A with ONLY program B's seed + an unknown seed must NOT leak B
        // and must NOT fall back to auto-selecting A's nodes!
        let r_cross = g.ego_neighborhood(&EgoQuery {
            program_id: prog_a.into(),
            seeds: vec![b1.clone(), "unknown_seed_id".into()],
            hops: 2,
            direction: EgoDirection::Both,
            ..EgoQuery::default()
        });
        assert!(r_cross.nodes.is_empty());
        assert!(r_cross.edges.is_empty());
        assert_eq!(r_cross.not_shown.dangling_nodes, 2);
        assert_eq!(r_cross.total_program_nodes, 2);
        assert_eq!(r_cross.total_program_edges, 1);

        // Mixed valid A seed + cross-program B seed: returns A's ego graph only + dangling=1.
        let r_mixed = g.ego_neighborhood(&EgoQuery {
            program_id: prog_a.into(),
            seeds: vec![a1.clone(), b1.clone()],
            hops: 1,
            direction: EgoDirection::Out,
            ..EgoQuery::default()
        });
        assert_eq!(r_mixed.nodes.len(), 2);
        assert!(r_mixed
            .nodes
            .iter()
            .all(|n| n.node_id == a1 || n.node_id == a2));
        assert!(r_mixed
            .nodes
            .iter()
            .all(|n| !n.canonical_key.contains("beta")));
        assert_eq!(r_mixed.edges.len(), 1);
        assert_eq!(r_mixed.not_shown.dangling_nodes, 1);
    }

    #[test]
    fn ego_neighborhood_choke_point_highlighting_bayesian_risk_and_shapley_share() {
        let prog = "h1:ego-choke";
        let mut g = ChainGraph::new();

        let (e1, e1_n) = ego_node_spec(prog, "finding", "entry_sourcemap_1", "{}");
        let (e2, e2_n) = ego_node_spec(prog, "finding", "entry_sourcemap_2", "{}");
        let (choke, choke_n) = ego_node_spec(prog, "finding", "choke_admin_route", "{}");
        let (sink, sink_n) = ego_node_spec(prog, "sast_sink", "sink_authz_drift", "{}");

        assert!(g.add_node_with_capabilities(
            e1_n,
            GraphLayer::ExternalAsm,
            &[CapabilityTag::ExposedSourcemap],
        ));
        assert!(g.add_node_with_capabilities(
            e2_n,
            GraphLayer::ExternalAsm,
            &[CapabilityTag::ExposedSourcemap],
        ));
        assert!(g.add_node_with_capabilities(
            choke_n,
            GraphLayer::ExternalAsm,
            &[CapabilityTag::UndocumentedRoute],
        ));
        assert!(g.add_node_with_capabilities(
            sink_n,
            GraphLayer::IronforgeSast,
            &[CapabilityTag::AuthzDriftSink],
        ));
        assert!(g.set_node_remediation_effort(&e1, 20));
        assert!(g.set_node_remediation_effort(&e2, 20));
        assert!(g.set_node_remediation_effort(&choke, 5));
        assert!(g.set_node_remediation_effort(&sink, 30));

        assert!(g.add_edge_with_probability(
            GraphEdge {
                src_node_id: e1.clone(),
                dst_node_id: choke.clone(),
                relation: "EMITS_JS".into(),
                weight_millis: 50,
            },
            0.70,
        ));
        assert!(g.add_edge_with_probability(
            GraphEdge {
                src_node_id: e2.clone(),
                dst_node_id: choke.clone(),
                relation: "EMITS_JS".into(),
                weight_millis: 50,
            },
            0.70,
        ));
        assert!(g.add_edge_with_probability(
            GraphEdge {
                src_node_id: choke.clone(),
                dst_node_id: sink.clone(),
                relation: "MAPS_TO_REPO".into(),
                weight_millis: 50,
            },
            0.90,
        ));

        let ref_bayes = BayesianRiskPropagator::new().propagate(&g, prog);
        let resp = g.ego_neighborhood(&EgoQuery {
            program_id: prog.into(),
            seeds: vec![choke.clone()],
            hops: 1,
            direction: EgoDirection::Both,
            ..EgoQuery::default()
        });
        assert_eq!(resp.nodes.len(), 4);

        let choke_ego = resp
            .nodes
            .iter()
            .find(|n| n.node_id == choke)
            .expect("choke node present");
        let sink_ego = resp
            .nodes
            .iter()
            .find(|n| n.node_id == sink)
            .expect("sink node present");
        let e1_ego = resp
            .nodes
            .iter()
            .find(|n| n.node_id == e1)
            .expect("e1 node present");

        assert!(choke_ego.is_choke_point);
        assert!(!sink_ego.is_choke_point);
        assert!(sink_ego.is_sink);
        assert!(!e1_ego.is_choke_point);

        // Exact Bayesian marginal risk parity with BayesianRiskPropagator.
        for node in &resp.nodes {
            let expected = ref_bayes.node_marginals[node.node_id.as_str()];
            assert!(
                (node.marginal_risk - expected).abs() < 1e-12,
                "node {} marginal_risk {} != {}",
                node.node_id,
                node.marginal_risk,
                expected
            );
        }

        // Choke point & sink cut 100% of risk while each parallel entry cuts less -> choke > entry share!
        assert!(choke_ego.shapley_share > e1_ego.shapley_share);
        let share_sum: f64 = resp.nodes.iter().map(|n| n.shapley_share).sum();
        assert!(
            (share_sum - 1.0).abs() < 1e-9,
            "normalized marginal shares across full S->T graph must sum to 1.0, got {share_sum}"
        );
    }

    #[test]
    fn ego_neighborhood_deterministic_edge_id_secret_redaction_and_serde_roundtrip() {
        let prog = "h1:ego-determinism";
        let (n1, _) = ego_node_spec(
            prog,
            "url",
            "https://api.acme.test/cb?access_token=synthetic_secret_val_12345",
            "{}",
        );
        let (n2, _) = ego_node_spec(prog, "finding", "fk_auth_header_leak", "{}");

        // Verify deterministic_edge_id matches exact blake3("lg1\0" || prog || "\0" || src || "\0" || dst || "\0" || kind)[..24].
        let expected_id = {
            let mut h = blake3::Hasher::new();
            h.update(b"lg1\0");
            h.update(prog.as_bytes());
            h.update(b"\0");
            h.update(n1.as_bytes());
            h.update(b"\0");
            h.update(n2.as_bytes());
            h.update(b"\0");
            h.update(b"HAS_FINDING");
            h.finalize().to_hex().as_str()[..24].to_owned()
        };
        let actual_id = deterministic_edge_id(prog, &n1, &n2, "HAS_FINDING");
        assert_eq!(actual_id, expected_id);
        assert_eq!(actual_id.len(), 24);
        assert!(actual_id.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(
            actual_id,
            deterministic_edge_id(prog, &n2, &n1, "HAS_FINDING")
        );
        assert_ne!(actual_id, deterministic_edge_id(prog, &n1, &n2, "SERVES"));
        assert_ne!(
            actual_id,
            deterministic_edge_id("h1:other-prog", &n1, &n2, "HAS_FINDING")
        );

        // Build two graphs inserting nodes in opposite order and verify identical ego output + secret scrubbing.
        let build_graph = |reverse_order: bool| {
            let mut g = ChainGraph::new();
            let node_a = GraphNode {
                node_id: n1.clone(),
                program_id: prog.into(),
                kind: "url".into(),
                canonical_key: "https://api.acme.test/cb?access_token=synthetic_secret_val_12345"
                    .into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            };
            let node_b = GraphNode {
                node_id: n2.clone(),
                program_id: prog.into(),
                kind: "finding".into(),
                canonical_key: "fk_auth_header_leak".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: serde_json::json!({
                    "title": "\x1b[31mLeaked Authorization: Bearer synthetic_bearer_val_98765\x1b[0m"
                })
                .to_string(),
            };
            if reverse_order {
                assert!(g.add_node(node_b));
                assert!(g.add_node(node_a));
            } else {
                assert!(g.add_node(node_a));
                assert!(g.add_node(node_b));
            }
            assert!(g.add_edge_with_probability_at(
                GraphEdge {
                    src_node_id: n1.clone(),
                    dst_node_id: n2.clone(),
                    relation: "HAS_FINDING".into(),
                    weight_millis: 50,
                },
                0.88,
                1_700_005_000,
            ));
            g
        };

        let q = EgoQuery {
            program_id: prog.into(),
            seeds: vec![n1.clone()],
            hops: 1,
            direction: EgoDirection::Out,
            ..EgoQuery::default()
        };
        let r_fwd = build_graph(false).ego_neighborhood(&q);
        let r_rev = build_graph(true).ego_neighborhood(&q);
        assert_eq!(
            r_fwd, r_rev,
            "ego output must be 100% insertion-order independent"
        );
        assert_eq!(r_fwd.edges.len(), 1);
        assert_eq!(r_fwd.edges[0].edge_id, expected_id);

        // Verify SecretRedactor + ANSI sanitization scrubbed both canonical_key and label.
        let url_node = r_fwd
            .nodes
            .iter()
            .find(|n| n.node_id == n1)
            .expect("url node");
        assert!(!url_node
            .canonical_key
            .contains("synthetic_secret_val_12345"));
        assert!(url_node.canonical_key.contains("<REDACTED_SECRET>"));
        assert!(!url_node.label.contains("synthetic_secret_val_12345"));

        let finding_node = r_fwd
            .nodes
            .iter()
            .find(|n| n.node_id == n2)
            .expect("finding node");
        assert!(!finding_node.label.contains("synthetic_bearer_val_98765"));
        assert!(!finding_node.label.contains('\x1b'));
        assert!(finding_node.label.contains("[REDACTED]"));

        // Serde checks: snake_case EgoDirection, partial JSON EgoQuery defaults, full response round-trip.
        assert_eq!(
            serde_json::to_string(&EgoDirection::Out).expect("ser"),
            "\"out\""
        );
        assert_eq!(
            serde_json::to_string(&EgoDirection::In).expect("ser"),
            "\"in\""
        );
        assert_eq!(
            serde_json::to_string(&EgoDirection::Both).expect("ser"),
            "\"both\""
        );

        let partial_q: EgoQuery =
            serde_json::from_str(r#"{"program_id":"h1:demo"}"#).expect("partial query");
        assert_eq!(partial_q.program_id, "h1:demo");
        assert_eq!(partial_q.hops, DEFAULT_EGO_HOPS);
        assert_eq!(partial_q.direction, EgoDirection::Both);
        assert_eq!(partial_q.limit_nodes, DEFAULT_EGO_LIMIT_NODES);
        assert_eq!(partial_q.limit_edges, DEFAULT_EGO_LIMIT_EDGES);
        assert!(partial_q.seeds.is_empty());
        assert!(partial_q.edge_kinds.is_empty());
        assert_eq!(partial_q.as_of_unix, None);

        let encoded = serde_json::to_string(&r_fwd).expect("encode response");
        let decoded: EgoGraphResponse = serde_json::from_str(&encoded).expect("decode response");
        assert_eq!(decoded, r_fwd);
    }
}
