//! Graph construction and cluster extraction using petgraph.

use anyhow::{Context, Result};
use petgraph::graph::{NodeIndex, UnGraph};
use petgraph::visit::EdgeRef;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

use crate::boundary::generate_tuples;
use crate::distances::DistanceMatrix;

pub type GenomeGraph = UnGraph<String, f32>;

/// Map from genome name to 1-indexed cluster ID.
pub struct ClusterAssignments(pub HashMap<String, usize>);

/// Build an undirected graph from assignment results.
///
/// * `ref_names` — ordered list of reference genome names
/// * `query_names` — ordered list of query genome names (empty for self)
/// * `assignments` — per-pair within/between labels (as returned by `assign_threshold`)
/// * `within_label` — the label that means "within-strain" (edge should be added)
/// * `dist_mat_opt` — optional distance matrix for edge weights (Euclidean dist)
pub fn construct_network_from_assignments(
    ref_names: &[String],
    query_names: &[String],
    assignments: &[i8],
    within_label: i8,
    dist_mat_opt: Option<&DistanceMatrix>,
) -> GenomeGraph {
    let is_self = query_names.is_empty();
    let num_ref = ref_names.len();

    // Build node list
    let all_names: Vec<&str> = if is_self {
        ref_names.iter().map(|s| s.as_str()).collect()
    } else {
        ref_names
            .iter()
            .chain(query_names.iter())
            .map(|s| s.as_str())
            .collect()
    };

    let mut graph = GenomeGraph::new_undirected();
    let nodes: Vec<_> = all_names
        .iter()
        .map(|name| graph.add_node(name.to_string()))
        .collect();

    // Generate edges
    let edges = generate_tuples(assignments, within_label, is_self, num_ref, 0);

    for (i, j) in edges {
        let weight = if let Some(dm) = dist_mat_opt {
            let k = if is_self {
                crate::distances::square_to_condensed(i, j, num_ref)
            } else {
                // Cross-distance rows are reference-outer, query-inner.
                let q = if i >= num_ref {
                    i - num_ref
                } else {
                    j - num_ref
                };
                let r = if i < num_ref { i } else { j };
                r * query_names.len() + q
            };
            if k < dm.data.nrows() {
                let row = dm.data.row(k);
                (row[0] * row[0] + row[1] * row[1]).sqrt()
            } else {
                0.0
            }
        } else {
            0.0
        };
        graph.add_edge(nodes[i], nodes[j], weight);
    }

    graph
}

/// Build an undirected graph from an explicit edge list (for lineage models).
///
/// All `names` become nodes (preserving order); only edges in `edges` are added.
pub fn construct_network_from_edge_list(names: &[String], edges: &[(u32, u32)]) -> GenomeGraph {
    let mut graph = GenomeGraph::new_undirected();
    let nodes: Vec<_> = names
        .iter()
        .map(|name| graph.add_node(name.clone()))
        .collect();
    for &(r, c) in edges {
        if (r as usize) < nodes.len() && (c as usize) < nodes.len() {
            graph.add_edge(nodes[r as usize], nodes[c as usize], 0.0);
        }
    }
    graph
}

/// Add query nodes and edges to an existing reference graph.
pub fn add_query_to_network(
    graph: &mut GenomeGraph,
    ref_names: &[String],
    query_names: &[String],
    edges: Vec<(usize, usize)>,
) {
    let existing_count = graph.node_count();
    // Add query nodes
    for name in query_names {
        graph.add_node(name.clone());
    }
    let num_ref = ref_names.len();
    for (i, j) in edges {
        let ni = if i < num_ref {
            petgraph::graph::NodeIndex::new(i)
        } else {
            petgraph::graph::NodeIndex::new(existing_count + (i - num_ref))
        };
        let nj = if j < num_ref {
            petgraph::graph::NodeIndex::new(j)
        } else {
            petgraph::graph::NodeIndex::new(existing_count + (j - num_ref))
        };
        graph.add_edge(ni, nj, 0.0);
    }
}

/// Compute connected components and print a `Taxon,Cluster` CSV.
/// Returns a map from genome name to 1-indexed cluster ID.
/// Components are sorted by descending size for stable IDs.
pub fn print_clusters(graph: &GenomeGraph, out_path: &Path) -> Result<HashMap<String, usize>> {
    use petgraph::visit::Bfs;

    let n = graph.node_count();
    let mut component = vec![usize::MAX; n];
    let mut comp_id = 0;
    for start in graph.node_indices() {
        if component[start.index()] == usize::MAX {
            let mut bfs = Bfs::new(graph, start);
            while let Some(nx) = bfs.next(graph) {
                component[nx.index()] = comp_id;
            }
            comp_id += 1;
        }
    }

    // Count sizes and sort by descending size
    let mut comp_sizes: Vec<usize> = vec![0; comp_id];
    for &c in &component {
        if c < comp_id {
            comp_sizes[c] += 1;
        }
    }
    // Map old comp_id -> new rank (1-indexed, largest first)
    let mut order: Vec<usize> = (0..comp_id).collect();
    order.sort_by(|&a, &b| comp_sizes[b].cmp(&comp_sizes[a]));
    let mut rank_map = vec![0usize; comp_id];
    for (rank, &old) in order.iter().enumerate() {
        rank_map[old] = rank + 1;
    }

    let mut assignments = HashMap::new();
    for nx in graph.node_indices() {
        let name = &graph[nx];
        let c = rank_map[component[nx.index()]];
        assignments.insert(name.clone(), c);
    }

    // Write CSV
    let mut wtr = csv::Writer::from_path(out_path)?;
    wtr.write_record(["Taxon", "Cluster"])?;
    // Sort by name for deterministic output
    let mut sorted: Vec<(&String, &usize)> = assignments.iter().collect();
    sorted.sort_by_key(|(name, _)| name.as_str());
    for (name, cluster) in &sorted {
        wtr.write_record([name.as_str(), &cluster.to_string()])?;
    }
    wtr.flush()?;

    Ok(assignments)
}

/// Assign cluster names to all components in the graph, with stable naming from a previous
/// clustering and optional external nomenclature output.
///
/// * `graph` — the combined ref+query graph (after `add_query_to_network`)
/// * `old_cluster_csv` — optional path to a previous `_clusters.csv` for stable naming
/// * `external_nomenclature_csv` — optional path to a `Taxon,SchemeName` CSV
/// * `out_prefix` — path prefix; writes `<prefix>_clusters.csv` and optionally
///   `<prefix>_external_clusters.csv`
///
/// Stable naming rules:
/// - Component whose members all come from one old cluster → keep that cluster name.
/// - Component whose members come from multiple old clusters → merge: collect all integers
///   from all old cluster names, sort, dedup, join with "_" (e.g. "2_16"). Log INFO.
/// - Component with no old cluster members → assign next sequential integer (max_old+1, …).
/// - If an old cluster's members appear in 2+ new components → log WARN (indicates a split,
///   which should not happen but may point to a network logic bug).
///
/// Returns a map from genome name to cluster name string.
pub fn assign_query_clusters(
    graph: &GenomeGraph,
    old_cluster_csv: Option<&Path>,
    external_nomenclature_csv: Option<&Path>,
    out_prefix: &Path,
    query_only: bool,
    query_names: &[String],
) -> Result<HashMap<String, String>> {
    use log::{info, warn};
    use petgraph::visit::Bfs;
    use std::collections::HashSet;

    let n = graph.node_count();

    // --- BFS to find connected components ---
    let mut component = vec![usize::MAX; n];
    let mut num_comps = 0usize;
    for start in graph.node_indices() {
        if component[start.index()] == usize::MAX {
            let mut bfs = Bfs::new(graph, start);
            while let Some(nx) = bfs.next(graph) {
                component[nx.index()] = num_comps;
            }
            num_comps += 1;
        }
    }

    // Build name→component map and comp_members list
    let mut name_to_comp: HashMap<String, usize> = HashMap::with_capacity(n);
    let mut comp_members: Vec<Vec<String>> = vec![Vec::new(); num_comps];
    for nx in graph.node_indices() {
        let c = component[nx.index()];
        let name = graph[nx].clone();
        comp_members[c].push(name.clone());
        name_to_comp.insert(name, c);
    }

    // --- Parse old cluster CSV (Taxon,Cluster) ---
    let name_to_old: HashMap<String, String> = match old_cluster_csv {
        Some(p) => {
            let mut rdr = csv::Reader::from_path(p)
                .with_context(|| format!("Cannot open old cluster CSV: {:?}", p))?;
            let mut map = HashMap::new();
            for rec in rdr.records() {
                let rec = rec?;
                if let (Some(t), Some(c)) = (rec.get(0), rec.get(1)) {
                    map.insert(t.to_string(), c.to_string());
                }
            }
            map
        }
        None => HashMap::new(),
    };

    // Max integer across all old cluster names → new IDs start from max+1
    let max_old_int: u64 = name_to_old
        .values()
        .flat_map(|s| s.split('_').filter_map(|p| p.parse::<u64>().ok()))
        .max()
        .unwrap_or(0);
    let mut next_id = max_old_int + 1;

    // Split detection: old cluster name → set of component IDs that contain its members
    let mut old_to_comps: HashMap<String, HashSet<usize>> = HashMap::new();
    for (name, old_cluster) in &name_to_old {
        if let Some(&c) = name_to_comp.get(name.as_str()) {
            old_to_comps
                .entry(old_cluster.clone())
                .or_default()
                .insert(c);
        }
    }
    for (old_name, comps) in &old_to_comps {
        if comps.len() > 1 {
            warn!(
                "Previous cluster '{}' appears split across {} components — \
                 cluster naming may be unstable",
                old_name,
                comps.len()
            );
        }
    }

    // --- Assign a name string to each component ---
    let mut comp_name: Vec<String> = vec![String::new(); num_comps];
    for c in 0..num_comps {
        let old_in_comp: HashSet<String> = comp_members[c]
            .iter()
            .filter_map(|m| name_to_old.get(m.as_str()).cloned())
            .collect();

        comp_name[c] = if old_in_comp.is_empty() {
            // All-new component: assign next sequential integer
            let name = next_id.to_string();
            next_id += 1;
            name
        } else if old_in_comp.len() == 1 {
            // Single old cluster: keep its name
            old_in_comp.into_iter().next().unwrap()
        } else {
            // Merge: gather all integer parts from all old cluster names, sort, dedup, join
            let mut ints: Vec<u64> = old_in_comp
                .iter()
                .flat_map(|s| s.split('_').filter_map(|p| p.parse::<u64>().ok()))
                .collect();
            ints.sort_unstable();
            ints.dedup();
            let merged = ints
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join("_");
            let mut old_names_sorted: Vec<&String> = old_in_comp.iter().collect();
            old_names_sorted.sort();
            info!(
                "Merged previous clusters [{}] → '{}'",
                old_names_sorted
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                merged
            );
            merged
        };
    }

    // Build genome name → cluster name map
    let mut assignments: HashMap<String, String> = HashMap::with_capacity(n);
    for nx in graph.node_indices() {
        let c = component[nx.index()];
        assignments.insert(graph[nx].clone(), comp_name[c].clone());
    }

    // --- Write _clusters.csv ---
    let clusters_path = PathBuf::from(format!("{}_clusters.csv", out_prefix.to_string_lossy()));
    {
        let query_set: std::collections::HashSet<&str> =
            query_names.iter().map(|s| s.as_str()).collect();
        let mut wtr = csv::Writer::from_path(&clusters_path)?;
        wtr.write_record(["Taxon", "Cluster"])?;
        let mut sorted: Vec<(&String, &String)> = assignments.iter().collect();
        sorted.sort_by_key(|(name, _)| name.as_str());
        for (name, cluster) in sorted {
            if !query_only || query_set.contains(name.as_str()) {
                wtr.write_record([name.as_str(), cluster.as_str()])?;
            }
        }
        wtr.flush()?;
    }
    info!("Cluster assignments written to {:?}", clusters_path);

    // --- External nomenclature ---
    if let Some(ext_csv) = external_nomenclature_csv {
        let mut rdr = csv::Reader::from_path(ext_csv)
            .with_context(|| format!("Cannot open external nomenclature CSV: {:?}", ext_csv))?;
        let mut name_to_ext: HashMap<String, String> = HashMap::new();
        for rec in rdr.records() {
            let rec = rec?;
            if let (Some(t), Some(e)) = (rec.get(0), rec.get(1)) {
                name_to_ext.insert(t.to_string(), e.to_string());
            }
        }

        // Per-component: collect unique external labels, sort, join with ";"
        let comp_ext: Vec<String> = (0..num_comps)
            .map(|c| {
                let mut labels: Vec<String> = comp_members[c]
                    .iter()
                    .filter_map(|m| name_to_ext.get(m.as_str()).cloned())
                    .collect::<HashSet<_>>()
                    .into_iter()
                    .collect();
                labels.sort();
                labels.join(";")
            })
            .collect();

        // Write _external_clusters.csv (rows with non-empty external labels only)
        let ext_out = PathBuf::from(format!(
            "{}_external_clusters.csv",
            out_prefix.to_string_lossy()
        ));
        let mut wtr = csv::Writer::from_path(&ext_out)?;
        wtr.write_record(["Taxon", "Cluster"])?;
        let mut sorted_names: Vec<&String> = assignments.keys().collect();
        sorted_names.sort();
        for name in sorted_names {
            if let Some(&c) = name_to_comp.get(name.as_str()) {
                let ext = &comp_ext[c];
                if !ext.is_empty() {
                    wtr.write_record([name.as_str(), ext.as_str()])?;
                }
            }
        }
        wtr.flush()?;
        info!("External cluster assignments written to {:?}", ext_out);
    }

    Ok(assignments)
}

/// Select representative genomes via clique pruning (full mode).
///
/// Performs greedy clique pruning per connected component, then ensures each
/// cluster's representatives are connected in the representative subgraph by
/// adding shortest-path intermediate nodes where needed.
///
/// Returns the names of selected representatives.
pub fn select_representatives_full(
    graph: &GenomeGraph,
    cluster_assignments: &HashMap<String, String>,
) -> Result<Vec<String>> {
    use log::info;
    use petgraph::visit::Bfs;

    let n = graph.node_count();

    // --- Clique pruning ---
    let mut component = vec![usize::MAX; n];
    let mut comp_id = 0;
    for start in graph.node_indices() {
        if component[start.index()] == usize::MAX {
            let mut bfs = Bfs::new(graph, start);
            while let Some(nx) = bfs.next(graph) {
                component[nx.index()] = comp_id;
            }
            comp_id += 1;
        }
    }

    let mut selected: HashSet<usize> = HashSet::new();
    for c in 0..comp_id {
        let comp_nodes: Vec<usize> = (0..n).filter(|&idx| component[idx] == c).collect();
        for idx in greedy_ref_selection(graph, &comp_nodes) {
            selected.insert(idx);
        }
    }

    // --- Shortest-path connectivity fix ---
    let mut cluster_to_refs: HashMap<String, Vec<usize>> = HashMap::new();
    for &idx in &selected {
        let name = &graph[petgraph::graph::NodeIndex::new(idx)];
        if let Some(cluster) = cluster_assignments.get(name) {
            cluster_to_refs
                .entry(cluster.clone())
                .or_default()
                .push(idx);
        }
    }

    let mut added: HashSet<usize> = HashSet::new();
    for refs in cluster_to_refs.values() {
        if refs.len() <= 1 {
            continue;
        }
        let anchor = refs[0];
        let anchor_nx = petgraph::graph::NodeIndex::new(anchor);
        let mut reachable: HashSet<usize> = HashSet::new();
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(anchor_nx);
        reachable.insert(anchor);
        while let Some(nx) = queue.pop_front() {
            for nb in graph.neighbors(nx) {
                let nbi = nb.index();
                if (selected.contains(&nbi) || added.contains(&nbi)) && reachable.insert(nbi) {
                    queue.push_back(nb);
                }
            }
        }
        for &r in &refs[1..] {
            if !reachable.contains(&r) {
                if let Some(intermediates) = shortest_path_nodes(graph, anchor, r) {
                    info!(
                        "Adding {} shortest-path nodes to bridge disconnected reps in cluster",
                        intermediates.len()
                    );
                    for node in &intermediates {
                        added.insert(*node);
                        reachable.insert(*node);
                    }
                }
            }
        }
    }
    selected.extend(added);

    let mut selected: Vec<usize> = selected.into_iter().collect();
    selected.sort();

    let names: Vec<String> = selected
        .iter()
        .map(|&idx| graph[petgraph::graph::NodeIndex::new(idx)].clone())
        .collect();

    info!("Selected {} representatives (full mode)", names.len());
    Ok(names)
}

/// Select representative genomes (fast mode).
///
/// Starts from `existing_rep_names`, then for any cluster component with no
/// existing representative, adds the highest-degree node.
///
/// Returns the names of selected representatives.
pub fn select_representatives_fast(
    graph: &GenomeGraph,
    existing_rep_names: &std::collections::HashSet<String>,
    cluster_assignments: &HashMap<String, String>,
) -> Result<Vec<String>> {
    use log::info;

    // Which clusters already have a rep?
    let mut cluster_has_rep: std::collections::HashSet<String> = std::collections::HashSet::new();
    for nx in graph.node_indices() {
        let name = &graph[nx];
        if existing_rep_names.contains(name) {
            if let Some(cluster) = cluster_assignments.get(name) {
                cluster_has_rep.insert(cluster.clone());
            }
        }
    }

    // Start with all existing reps that are still in the graph
    let mut selected: Vec<String> = graph
        .node_indices()
        .filter(|&nx| existing_rep_names.contains(&graph[nx]))
        .map(|nx| graph[nx].clone())
        .collect();

    // For clusters with no rep, pick the highest-degree node
    let mut cluster_to_best: HashMap<String, (usize, String)> = HashMap::new();
    for nx in graph.node_indices() {
        let name = &graph[nx];
        if let Some(cluster) = cluster_assignments.get(name) {
            if !cluster_has_rep.contains(cluster) {
                let deg = graph.neighbors(nx).count();
                let entry = cluster_to_best
                    .entry(cluster.clone())
                    .or_insert((0, name.clone()));
                if deg > entry.0 {
                    *entry = (deg, name.clone());
                }
            }
        }
    }
    for (_, (_, name)) in cluster_to_best {
        selected.push(name);
    }

    selected.sort();
    selected.dedup();

    info!("Selected {} representatives (fast mode)", selected.len());
    Ok(selected)
}

/// Build a subgraph containing only the named nodes and edges between them.
pub fn subgraph_induced_by(graph: &GenomeGraph, names: &[String]) -> GenomeGraph {
    let mut subgraph = GenomeGraph::new_undirected();

    // Map original NodeIndex → subgraph NodeIndex for named nodes
    let name_to_orig: HashMap<&str, petgraph::graph::NodeIndex> = graph
        .node_indices()
        .map(|nx| (graph[nx].as_str(), nx))
        .collect();

    let mut orig_to_sub: HashMap<petgraph::graph::NodeIndex, petgraph::graph::NodeIndex> =
        HashMap::new();
    for name in names {
        if let Some(&orig_nx) = name_to_orig.get(name.as_str()) {
            let sub_nx = subgraph.add_node(name.clone());
            orig_to_sub.insert(orig_nx, sub_nx);
        }
    }

    // Add edges between named nodes
    for edge in graph.edge_references() {
        if let (Some(&sub_src), Some(&sub_dst)) = (
            orig_to_sub.get(&edge.source()),
            orig_to_sub.get(&edge.target()),
        ) {
            subgraph.add_edge(sub_src, sub_dst, *edge.weight());
        }
    }

    subgraph
}

/// Greedy selection of one representative per clique.
fn greedy_ref_selection(graph: &GenomeGraph, nodes: &[usize]) -> Vec<usize> {
    use std::collections::HashSet;
    if nodes.is_empty() {
        return vec![];
    }
    if nodes.len() == 1 {
        return nodes.to_vec();
    }
    let mut remaining: HashSet<usize> = nodes.iter().cloned().collect();
    let mut refs = Vec::new();

    while !remaining.is_empty() {
        let best = *remaining
            .iter()
            .max_by_key(|&&idx| {
                let nx = petgraph::graph::NodeIndex::new(idx);
                graph
                    .neighbors(nx)
                    .filter(|nb| remaining.contains(&nb.index()))
                    .count()
            })
            .unwrap();
        refs.push(best);
        let best_nx = petgraph::graph::NodeIndex::new(best);
        let neighbours: Vec<usize> = graph
            .neighbors(best_nx)
            .filter(|nb| remaining.contains(&nb.index()))
            .map(|nb| nb.index())
            .collect();
        remaining.remove(&best);
        for nb in neighbours {
            remaining.remove(&nb);
        }
    }
    refs
}

/// BFS shortest path between two nodes in the graph (unweighted).
/// Returns intermediate node indices (excluding start and end), or None if unreachable.
fn shortest_path_nodes(graph: &GenomeGraph, start: usize, end: usize) -> Option<Vec<usize>> {
    use petgraph::graph::NodeIndex;
    use std::collections::{HashMap, VecDeque};

    if start == end {
        return Some(vec![]);
    }
    let start_nx = NodeIndex::new(start);
    let end_nx = NodeIndex::new(end);

    // BFS; pred maps each node to its predecessor
    let mut pred: HashMap<NodeIndex, NodeIndex> = HashMap::new();
    let mut queue = VecDeque::new();
    queue.push_back(start_nx);
    pred.insert(start_nx, start_nx);

    'bfs: while let Some(nx) = queue.pop_front() {
        for nb in graph.neighbors(nx) {
            if let std::collections::hash_map::Entry::Vacant(entry) = pred.entry(nb) {
                entry.insert(nx);
                if nb == end_nx {
                    break 'bfs;
                }
                queue.push_back(nb);
            }
        }
    }

    if !pred.contains_key(&end_nx) {
        return None; // no path
    }

    // Reconstruct: walk backwards from end to start, collecting intermediates
    let mut intermediates = vec![];
    let mut curr = end_nx;
    loop {
        let p = pred[&curr];
        if p == start_nx {
            break;
        }
        intermediates.push(p.index());
        curr = p;
    }
    Some(intermediates)
}

/// Save graph to JSON file.
pub fn save_network(graph: &GenomeGraph, path: &Path) -> Result<()> {
    use serde_json::json;
    let nodes: Vec<serde_json::Value> = graph
        .node_indices()
        .map(|nx| json!({"id": nx.index(), "name": graph[nx]}))
        .collect();
    let edges: Vec<serde_json::Value> = graph
        .edge_indices()
        .map(|ex| {
            let (a, b) = graph.edge_endpoints(ex).unwrap();
            json!({"src": a.index(), "dst": b.index(), "weight": graph[ex]})
        })
        .collect();
    let obj = json!({"nodes": nodes, "edges": edges});
    let f = std::fs::File::create(path)?;
    serde_json::to_writer(f, &obj)?;
    Ok(())
}

/// Load graph from JSON file.
pub fn load_network(path: &Path) -> Result<GenomeGraph> {
    let f = std::fs::File::open(path)?;
    let val: serde_json::Value = serde_json::from_reader(f)?;
    let mut graph = GenomeGraph::new_undirected();
    let nodes_arr = val["nodes"].as_array().unwrap();
    let mut node_indices: Vec<petgraph::graph::NodeIndex> = Vec::with_capacity(nodes_arr.len());
    for node in nodes_arr {
        let name = node["name"].as_str().unwrap_or("").to_string();
        node_indices.push(graph.add_node(name));
    }
    if let Some(edges_arr) = val["edges"].as_array() {
        for edge in edges_arr {
            let src = edge["src"].as_u64().unwrap() as usize;
            let dst = edge["dst"].as_u64().unwrap() as usize;
            let weight = edge["weight"].as_f64().unwrap_or(0.0) as f32;
            graph.add_edge(node_indices[src], node_indices[dst], weight);
        }
    }
    Ok(graph)
}

// ── Network scoring ───────────────────────────────────────────────────────────

/// Global clustering coefficient (transitivity):
/// sum(triangles per node) / sum(possible triads per node).
///
/// Build an edge HashSet for O(1) lookup when checking triangle closure.
pub fn global_transitivity(graph: &GenomeGraph) -> f64 {
    // Build an edge set for O(1) triangle-closure checks
    let edge_set: HashSet<(usize, usize)> = graph
        .edge_references()
        .map(|e| {
            let a = e.source().index();
            let b = e.target().index();
            if a < b {
                (a, b)
            } else {
                (b, a)
            }
        })
        .collect();

    let mut triads: usize = 0;
    let mut triangles: usize = 0;

    for node in graph.node_indices() {
        let neighbors: Vec<NodeIndex> = graph.neighbors(node).collect();
        let deg = neighbors.len();
        triads += deg.saturating_sub(1) * deg;
        for i in 0..neighbors.len() {
            for j in (i + 1)..neighbors.len() {
                let a = neighbors[i].index();
                let b = neighbors[j].index();
                let key = if a < b { (a, b) } else { (b, a) };
                if edge_set.contains(&key) {
                    triangles += 2;
                }
            }
        }
    }

    if triads == 0 {
        0.0
    } else {
        triangles as f64 / triads as f64
    }
}

/// Edge density: 2*E / (V*(V-1)).
pub fn graph_density(graph: &GenomeGraph) -> f64 {
    let v = graph.node_count();
    let e = graph.edge_count();
    if v <= 1 {
        return 0.0;
    }
    2.0 * e as f64 / (v as f64 * (v as f64 - 1.0))
}

/// Per-component maximum normalised betweenness centrality (Brandes algorithm,
/// unweighted, components > 3 nodes only).
///
/// Returns `(mean_over_components, size_weighted_mean_over_components)`.
pub fn component_betweenness(graph: &GenomeGraph) -> (f64, f64) {
    let n = graph.node_count();

    // BFS to label connected components
    let mut comp = vec![usize::MAX; n];
    let mut num_comps = 0usize;
    for start in graph.node_indices() {
        if comp[start.index()] == usize::MAX {
            let mut queue = VecDeque::new();
            queue.push_back(start);
            comp[start.index()] = num_comps;
            while let Some(nx) = queue.pop_front() {
                for nb in graph.neighbors(nx) {
                    if comp[nb.index()] == usize::MAX {
                        comp[nb.index()] = num_comps;
                        queue.push_back(nb);
                    }
                }
            }
            num_comps += 1;
        }
    }

    // Group node indices by component
    let mut comp_nodes: Vec<Vec<NodeIndex>> = vec![Vec::new(); num_comps];
    for nx in graph.node_indices() {
        comp_nodes[comp[nx.index()]].push(nx);
    }

    let mut component_max_bt: Vec<f64> = Vec::new();
    let mut component_sizes: Vec<usize> = Vec::new();

    for nodes in &comp_nodes {
        let nc = nodes.len();
        if nc <= 3 {
            continue;
        }

        // Map NodeIndex → local index within this component
        let node_to_local: HashMap<NodeIndex, usize> =
            nodes.iter().enumerate().map(|(i, &nx)| (nx, i)).collect();

        let mut cb = vec![0.0f64; nc];

        // Brandes algorithm: iterate over each source node
        for &s in nodes {
            let s_local = node_to_local[&s];
            let mut sigma = vec![0.0f64; nc];
            let mut d = vec![-1i64; nc];
            let mut pred: Vec<Vec<usize>> = vec![Vec::new(); nc];
            let mut stack: Vec<usize> = Vec::new();
            let mut queue = VecDeque::new();

            sigma[s_local] = 1.0;
            d[s_local] = 0;
            queue.push_back(s);

            while let Some(v) = queue.pop_front() {
                let v_local = node_to_local[&v];
                stack.push(v_local);
                for nb in graph.neighbors(v) {
                    let Some(&w_local) = node_to_local.get(&nb) else {
                        continue;
                    };
                    if d[w_local] < 0 {
                        queue.push_back(nb);
                        d[w_local] = d[v_local] + 1;
                    }
                    if d[w_local] == d[v_local] + 1 {
                        sigma[w_local] += sigma[v_local];
                        pred[w_local].push(v_local);
                    }
                }
            }

            let mut delta = vec![0.0f64; nc];
            while let Some(w_local) = stack.pop() {
                for &v_local in &pred[w_local] {
                    delta[v_local] += (sigma[v_local] / sigma[w_local]) * (1.0 + delta[w_local]);
                }
                if w_local != s_local {
                    cb[w_local] += delta[w_local];
                }
            }
        }

        // Normalize (undirected: accumulator counts each path twice)
        let norm = (nc as f64 - 1.0) * (nc as f64 - 2.0);
        let max_bt = cb
            .iter()
            .map(|&x| if norm > 0.0 { 2.0 * x / norm } else { 0.0 })
            .fold(f64::NEG_INFINITY, f64::max);
        let max_bt = max_bt.max(0.0);
        component_max_bt.push(max_bt);
        component_sizes.push(nc);
    }

    if component_max_bt.is_empty() {
        return (0.0, 0.0);
    }

    let mean_bt = component_max_bt.iter().sum::<f64>() / component_max_bt.len() as f64;
    let total_size: usize = component_sizes.iter().sum();
    let weighted_mean_bt = component_max_bt
        .iter()
        .zip(component_sizes.iter())
        .map(|(&bt, &sz)| bt * sz as f64)
        .sum::<f64>()
        / total_size as f64;

    (mean_bt, weighted_mean_bt)
}

/// Combined network score used by the refine-model optimiser.
///
/// * `score_idx=0`: `transitivity * (1 − density)`  (default)
/// * `score_idx=1`: score0 * `(1 − mean_betweenness)`
/// * `score_idx=2`: score0 * `(1 − weighted_mean_betweenness)`
pub fn network_score(graph: &GenomeGraph, score_idx: usize) -> f64 {
    let t = global_transitivity(graph);
    let d = graph_density(graph);
    let score0 = t * (1.0 - d);
    if score_idx == 0 {
        score0
    } else {
        let (mean_bt, weighted_bt) = component_betweenness(graph);
        if score_idx == 1 {
            score0 * (1.0 - mean_bt)
        } else {
            score0 * (1.0 - weighted_bt)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    /// Build a small graph with named nodes and given edges (by index).
    fn make_graph(names: &[&str], edges: &[(usize, usize)]) -> GenomeGraph {
        let mut g = GenomeGraph::new_undirected();
        let nodes: Vec<_> = names.iter().map(|n| g.add_node(n.to_string())).collect();
        for &(i, j) in edges {
            g.add_edge(nodes[i], nodes[j], 0.0);
        }
        g
    }

    // ── print_clusters ───────────────────────────────────────────────────────

    /// Largest component gets cluster 1; singleton gets cluster 2.
    #[test]
    fn test_print_clusters_two_components() {
        // A-B-C connected (size 3), D isolated (size 1)
        let g = make_graph(&["A", "B", "C", "D"], &[(0, 1), (1, 2)]);
        let tmp = TempDir::new().unwrap();
        let result = print_clusters(&g, &tmp.path().join("clusters.csv")).unwrap();
        assert_eq!(result["A"], 1, "A should be in cluster 1 (largest)");
        assert_eq!(result["B"], 1);
        assert_eq!(result["C"], 1);
        assert_eq!(result["D"], 2, "D should be in cluster 2 (singleton)");
    }

    /// A fully-connected graph is one cluster.
    #[test]
    fn test_print_clusters_single_component() {
        let g = make_graph(&["X", "Y", "Z"], &[(0, 1), (1, 2), (0, 2)]);
        let tmp = TempDir::new().unwrap();
        let result = print_clusters(&g, &tmp.path().join("clusters.csv")).unwrap();
        assert_eq!(result["X"], 1);
        assert_eq!(result["Y"], 1);
        assert_eq!(result["Z"], 1);
    }

    // ── assign_query_clusters ────────────────────────────────────────────────

    /// Old cluster names are preserved when a component maps to exactly one old cluster.
    #[test]
    fn test_assign_stable_naming() {
        // A-B connected (old cluster "1"), C isolated (old cluster "2")
        let g = make_graph(&["A", "B", "C"], &[(0, 1)]);
        let tmp = TempDir::new().unwrap();
        let old_csv = tmp.path().join("old.csv");
        std::fs::write(&old_csv, "Taxon,Cluster\nA,1\nB,1\nC,2\n").unwrap();
        let result = assign_query_clusters(
            &g,
            Some(&old_csv),
            None,
            &tmp.path().join("out"),
            false,
            &[],
        )
        .unwrap();
        assert_eq!(result["A"], "1");
        assert_eq!(result["B"], "1");
        assert_eq!(result["C"], "2");
    }

    /// When two previously separate clusters are now in the same component, they merge.
    /// The merged name is the sorted, deduplicated integer parts joined by "_".
    #[test]
    fn test_assign_merge_naming() {
        // A (old cluster "1") and B (old cluster "2") are now connected → merge to "1_2"
        let g = make_graph(&["A", "B"], &[(0, 1)]);
        let tmp = TempDir::new().unwrap();
        let old_csv = tmp.path().join("old.csv");
        std::fs::write(&old_csv, "Taxon,Cluster\nA,1\nB,2\n").unwrap();
        let result = assign_query_clusters(
            &g,
            Some(&old_csv),
            None,
            &tmp.path().join("out"),
            false,
            &[],
        )
        .unwrap();
        assert_eq!(result["A"], "1_2", "merged name should be '1_2'");
        assert_eq!(result["B"], "1_2");
    }

    /// A new sample with no old cluster gets the next available integer ID.
    #[test]
    fn test_assign_new_cluster_id() {
        // A has old cluster "5"; B is brand-new (no old entry)
        // Both are isolated → A keeps "5", B gets "6" (max_old + 1)
        let g = make_graph(&["A", "B"], &[]);
        let tmp = TempDir::new().unwrap();
        let old_csv = tmp.path().join("old.csv");
        std::fs::write(&old_csv, "Taxon,Cluster\nA,5\n").unwrap();
        let result = assign_query_clusters(
            &g,
            Some(&old_csv),
            None,
            &tmp.path().join("out"),
            false,
            &[],
        )
        .unwrap();
        assert_eq!(result["A"], "5");
        assert_eq!(result["B"], "6");
    }

    /// A query that joins an existing cluster inherits that cluster's name.
    #[test]
    fn test_assign_query_joins_existing_cluster() {
        // A has old cluster "3"; Q is a query with no old entry, connected to A
        let g = make_graph(&["A", "Q"], &[(0, 1)]);
        let tmp = TempDir::new().unwrap();
        let old_csv = tmp.path().join("old.csv");
        std::fs::write(&old_csv, "Taxon,Cluster\nA,3\n").unwrap();
        let result = assign_query_clusters(
            &g,
            Some(&old_csv),
            None,
            &tmp.path().join("out"),
            false,
            &["Q".to_string()],
        )
        .unwrap();
        assert_eq!(result["A"], "3");
        assert_eq!(result["Q"], "3", "query should inherit cluster '3'");
    }

    /// query_only=true writes only the query rows to the CSV.
    #[test]
    fn test_assign_query_only_output() {
        let g = make_graph(&["ref1", "ref2", "query1"], &[(0, 2)]);
        let tmp = TempDir::new().unwrap();
        let old_csv = tmp.path().join("old.csv");
        std::fs::write(&old_csv, "Taxon,Cluster\nref1,1\nref2,2\n").unwrap();
        let out_prefix = tmp.path().join("out");
        assign_query_clusters(
            &g,
            Some(&old_csv),
            None,
            &out_prefix,
            true, // query_only
            &["query1".to_string()],
        )
        .unwrap();
        let csv =
            std::fs::read_to_string(out_prefix.parent().unwrap().join("out_clusters.csv")).unwrap();
        // Only header + query1 row; ref1 and ref2 should be absent
        assert!(csv.contains("query1"), "query1 missing from output");
        assert!(
            !csv.contains("ref1"),
            "ref1 should not appear with query_only=true"
        );
        assert!(
            !csv.contains("ref2"),
            "ref2 should not appear with query_only=true"
        );
    }
}
