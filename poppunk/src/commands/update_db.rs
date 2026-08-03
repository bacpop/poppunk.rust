use anyhow::{Context, Result};
use log::info;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::cli::UpdateDbArgs;
use crate::distances::DistanceMatrix;
use crate::io::model_file::{load_representatives, save_representatives};
use crate::models::load_model;
use crate::network::{
    assign_query_clusters, load_network, save_network,
    select_representatives_fast, select_representatives_full, subgraph_induced_by,
};

pub fn run(args: UpdateDbArgs) -> Result<()> {
    let ref_db = &args.ref_db;
    let query_db = &args.query_db;
    let model_dir = args.model_dir.as_ref().unwrap_or(ref_db);
    let output = &args.output;

    // Check overwrite
    if output.exists() && !args.overwrite {
        anyhow::bail!(
            "Output {:?} already exists. Use --overwrite to replace it.",
            output
        );
    }
    std::fs::create_dir_all(output)?;

    let out_name = output
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("Output path has no file name: {:?}", output))?
        .to_string_lossy()
        .into_owned();
    let out_prefix = output.join(&out_name);

    // Set rayon thread count (+1 for writer thread)
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads + 1)
        .build_global()
        .ok();

    // Derive prefixes
    let ref_name = ref_db.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let ref_prefix = ref_db.join(&ref_name);

    let query_name = query_db.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let query_prefix = query_db.join(&query_name);

    // Step 1 — Validate sketch compatibility
    let (ref_k_vals, ref_sketch_size) =
        crate::sketch::load_sketch_params(&ref_prefix.to_string_lossy())
            .with_context(|| "Failed to load ref sketch params")?;
    let (query_k_vals, query_sketch_size) =
        crate::sketch::load_sketch_params(&query_prefix.to_string_lossy())
            .with_context(|| "Failed to load query sketch params")?;

    if ref_k_vals != query_k_vals || ref_sketch_size != query_sketch_size {
        anyhow::bail!(
            "Sketch parameters do not match: ref k={:?} size={}, query k={:?} size={}",
            ref_k_vals, ref_sketch_size, query_k_vals, query_sketch_size
        );
    }

    // Step 2 — Join sketch databases
    join_sketches(&ref_prefix, &query_prefix, &out_prefix)
        .with_context(|| "Failed to join sketch databases")?;
    info!("Joined sketch databases → {:?}", out_prefix);

    // Step 3 — Load model + graph
    let model_path = find_unique_file(model_dir, "_fit.json")?;
    let model = load_model(&model_path)
        .with_context(|| format!("Failed to load model from {:?}", model_path))?;
    info!("Model loaded: {}", model.model_type());

    let rep_names = load_representatives(&model_path)
        .with_context(|| format!("Failed to load representatives from {:?}", model_path))?;
    info!("Model has {} representatives", rep_names.len());

    // Load the full graph from ref_db
    let graph_path = ref_db.join(format!("{ref_name}_graph.json"));
    let mut extended_graph = load_network(&graph_path)
        .with_context(|| format!("Failed to load full graph from {:?}", graph_path))?;
    let n_original = extended_graph.node_count();
    info!("Loaded full graph: {} nodes", n_original);

    // Step 4 — Load qr distances (queries vs reps, written by assign)
    let qr_dist = DistanceMatrix::read(&query_prefix)
        .with_context(|| "Failed to read query-rep distance matrix from query_db")?;
    let query_names = qr_dist.query_names.clone();
    let n_query = query_names.len();
    let n_rep = qr_dist.ref_names.len();
    info!("Loaded qr distances: {} queries × {} reps", n_query, n_rep);

    // Step 5 — Apply model to qr
    let within_label = model.within_label();
    let qr_labels = model.assign(&qr_dist.data);

    // Build name→NodeIndex map for reps in the full graph
    let name_to_node: HashMap<String, petgraph::graph::NodeIndex> = extended_graph
        .node_indices()
        .map(|nx| (extended_graph[nx].clone(), nx))
        .collect();

    let rep_node_map: HashMap<String, petgraph::graph::NodeIndex> = rep_names
        .iter()
        .filter_map(|name| name_to_node.get(name).map(|&nx| (name.clone(), nx)))
        .collect();

    // Step 6 — Add query nodes + qr edges to full graph
    let mut query_node_indices: Vec<petgraph::graph::NodeIndex> =
        Vec::with_capacity(n_query);
    for q_name in &query_names {
        query_node_indices.push(extended_graph.add_node(q_name.clone()));
    }

    for k in 0..qr_labels.len() {
        if qr_labels[k] == within_label {
            let q = k / n_rep;
            let r = k % n_rep;
            let rep_name = &qr_dist.ref_names[r];
            if let Some(&rep_nx) = rep_node_map.get(rep_name) {
                extended_graph.add_edge(query_node_indices[q], rep_nx, 0.0);
            }
        }
    }

    // Step 7 — Detect novel queries (in components with no original sample nodes)
    let (novel_query_set, comp_assignments) = {
        use petgraph::visit::Bfs;
        let n = extended_graph.node_count();
        let mut component = vec![usize::MAX; n];
        let mut num_comps = 0usize;
        for start in extended_graph.node_indices() {
            if component[start.index()] == usize::MAX {
                let mut bfs = Bfs::new(&extended_graph, start);
                while let Some(nx) = bfs.next(&extended_graph) {
                    component[nx.index()] = num_comps;
                }
                num_comps += 1;
            }
        }
        let original_comp_ids: HashSet<usize> =
            (0..n_original).map(|i| component[i]).collect();

        let novel_set: HashSet<String> = query_names
            .iter()
            .enumerate()
            .filter(|(i, _)| {
                !original_comp_ids
                    .contains(&component[query_node_indices[*i].index()])
            })
            .map(|(_, n)| n.clone())
            .collect();
        (novel_set, component)
    };

    info!(
        "{} novel query components (need qq distances)",
        novel_query_set.len()
    );

    // Step 8 — If novel queries exist, compute qq distances and add qq edges
    if !novel_query_set.is_empty() {
        let qq_dist = compute_query_self_dists(
            &query_prefix.to_string_lossy(),
            &ref_k_vals,
            ref_sketch_size as usize,
        )
        .with_context(|| "Failed to compute query-query distances")?;
        info!("Computed query-query distances: {} pairs", qq_dist.n_pairs());

        let qq_labels = model.assign(&qq_dist.data);
        for k in 0..qq_labels.len() {
            if qq_labels[k] == within_label {
                let (qi, qj) = crate::distances::condensed_to_square(k, n_query);
                if novel_query_set.contains(&query_names[qi])
                    && novel_query_set.contains(&query_names[qj])
                {
                    extended_graph.add_edge(
                        query_node_indices[qi],
                        query_node_indices[qj],
                        0.0,
                    );
                }
            }
        }
    }
    let _ = comp_assignments; // consumed above

    // Step 9 — Assign cluster names
    let old_cluster_path = ref_db.join(format!("{ref_name}_clusters.csv"));
    let old_cluster_opt = if old_cluster_path.exists() {
        Some(old_cluster_path.as_path())
    } else {
        None
    };
    let cluster_assignments =
        assign_query_clusters(&extended_graph, old_cluster_opt, None, &out_prefix, false, &[])?;
    info!("Cluster assignments written");

    // Step 10 — Select new representatives, copy and update model JSON
    let model_dst = output.join(format!("{out_name}_fit.json"));
    std::fs::copy(&model_path, &model_dst)
        .with_context(|| format!("Failed to copy model JSON {:?}", model_path))?;

    let rep_names_new = match args.update_db_mode.as_str() {
        "fast" => {
            let existing_reps: HashSet<String> = rep_names.into_iter().collect();
            select_representatives_fast(&extended_graph, &existing_reps, &cluster_assignments)?
        }
        _ => select_representatives_full(&extended_graph, &cluster_assignments)?,
    };
    save_representatives(&model_dst, &rep_names_new)?;
    info!(
        "Saved {} representatives to {:?}",
        rep_names_new.len(),
        model_dst
    );

    // Step 11 — Save full graph and rep graph
    let out_graph_path = output.join(format!("{out_name}_graph.json"));
    save_network(&extended_graph, &out_graph_path)?;
    info!("Full graph saved to {:?}", out_graph_path);

    let rep_graph = subgraph_induced_by(&extended_graph, &rep_names_new);
    let rep_graph_path = output.join(format!("{out_name}_rep_graph.json"));
    save_network(&rep_graph, &rep_graph_path)?;
    info!("Representative graph saved to {:?}", rep_graph_path);

    info!("Done. Output written to {:?}", output);
    Ok(())
}

/// Join two sketch databases by concatenating .skd files and merging .skm metadata.
pub fn join_sketches(ref_prefix: &Path, query_prefix: &Path, output_prefix: &Path) -> Result<()> {
    use sketchlib::sketch::multisketch::MultiSketch;
    let mut ref_ms = MultiSketch::load_metadata(&ref_prefix.to_string_lossy())
        .with_context(|| format!("Failed to load ref sketch metadata from {:?}", ref_prefix))?;
    let query_ms = MultiSketch::load_metadata(&query_prefix.to_string_lossy())
        .with_context(|| {
            format!("Failed to load query sketch metadata from {:?}", query_prefix)
        })?;

    ref_ms.merge_sketches(&query_ms);
    ref_ms
        .save_metadata(&output_prefix.to_string_lossy())
        .with_context(|| "Failed to save merged sketch metadata")?;

    let ref_skd = PathBuf::from(format!("{}.skd", ref_prefix.to_string_lossy()));
    let query_skd = PathBuf::from(format!("{}.skd", query_prefix.to_string_lossy()));
    let out_skd = PathBuf::from(format!("{}.skd", output_prefix.to_string_lossy()));

    let mut out_file =
        std::fs::File::create(&out_skd).with_context(|| format!("Cannot create {:?}", out_skd))?;
    let mut ref_file =
        std::fs::File::open(&ref_skd).with_context(|| format!("Cannot open {:?}", ref_skd))?;
    let mut query_file =
        std::fs::File::open(&query_skd).with_context(|| format!("Cannot open {:?}", query_skd))?;
    std::io::copy(&mut ref_file, &mut out_file)?;
    std::io::copy(&mut query_file, &mut out_file)?;

    Ok(())
}

/// Compute all-vs-all distances for query sketches only (self-distances).
fn compute_query_self_dists(
    query_prefix: &str,
    _k_vals: &[usize],
    _sketch_size: usize,
) -> Result<DistanceMatrix> {
    use ndarray::Array2;
    use sketchlib::distances::distance_matrix::DistType;
    use sketchlib::distances::self_dists_all;
    use sketchlib::sketch::multisketch::MultiSketch;

    let mut ms = MultiSketch::load_metadata(query_prefix)
        .with_context(|| format!("Failed to load query sketch metadata from {query_prefix}"))?;
    ms.read_sketch_data(query_prefix);
    let n = ms.number_samples_loaded();
    let query_names: Vec<String> = (0..n).map(|i| ms.get_sample_name(i).to_string()).collect();

    if n < 2 {
        return Ok(DistanceMatrix::new(
            Array2::<f32>::zeros((0, 2)),
            query_names,
            vec![],
            true,
        ));
    }

    let n_pairs = n * (n - 1) / 2;
    let mut sk_dists = self_dists_all(&ms, n, DistType::CoreAcc, true, None, 0.0);
    let raw = sk_dists.dists_mut();
    let mut data = Array2::<f32>::zeros((n_pairs, 2));
    for k in 0..n_pairs {
        data[[k, 0]] = raw[2 * k];
        data[[k, 1]] = raw[2 * k + 1];
    }
    Ok(DistanceMatrix::new(data, query_names, vec![], true))
}

/// Find exactly one file in `dir` whose name ends with `suffix`.
fn find_unique_file(dir: &Path, suffix: &str) -> Result<PathBuf> {
    let matches: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("Cannot read directory {:?}", dir))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.to_string_lossy().ends_with(suffix))
        .collect();
    match matches.len() {
        0 => anyhow::bail!("No file ending with {:?} found in {:?}", suffix, dir),
        1 => Ok(matches.into_iter().next().unwrap()),
        _ => anyhow::bail!(
            "Multiple files ending with {:?} found in {:?}",
            suffix,
            dir
        ),
    }
}
