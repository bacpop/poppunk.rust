use anyhow::{anyhow, bail, ensure, Context, Result};
use log::info;
use ndarray::Array2;
use std::collections::HashMap;
use std::path::Path;

use crate::distances::DistanceMatrix;
use crate::io::model_file::load_representatives;
use crate::io::rfile::parse_rfile;
use crate::models::load_model;
use crate::network::{add_query_to_network, assign_query_clusters, load_network, GenomeGraph};
use crate::sketch::query_dists;

use crate::cli::AssignArgs;

/// Filter a qr distance matrix to keep only rep columns.
/// The returned matrix has ref_names = rep_names.
fn filter_qr_to_reps(qr: &DistanceMatrix, rep_names: &[String]) -> DistanceMatrix {
    let n_query = qr.query_names.len();
    let n_rep = rep_names.len();

    // Build original ref name → index map
    let ref_idx: HashMap<&str, usize> = qr
        .ref_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();

    let mut data = Array2::<f32>::zeros((n_query * n_rep, 2));
    for q in 0..n_query {
        for (r_new, rep_name) in rep_names.iter().enumerate() {
            if let Some(&r_old) = ref_idx.get(rep_name.as_str()) {
                let old_k = r_old * n_query + q;
                let new_k = r_new * n_query + q;
                data[[new_k, 0]] = qr.data[[old_k, 0]];
                data[[new_k, 1]] = qr.data[[old_k, 1]];
            }
        }
    }

    DistanceMatrix::new(data, rep_names.to_vec(), qr.query_names.clone(), false)
}

pub fn run(args: AssignArgs) -> Result<()> {
    let output = &args.output;

    // Resolve effective DB path and model-side file paths from --db or --bundle.
    // graph_path now points to the representative graph (_rep_graph.json).
    let (db, sketch_prefix, model_path, graph_path, default_cluster_path) =
        match (&args.db, &args.bundle) {
            (Some(db), None) => {
                let model_dir = args.model_dir.as_ref().unwrap_or(db);
                let mname = model_dir
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                let sketch_prefix = db
                    .join(db.file_name().unwrap_or_default())
                    .to_string_lossy()
                    .into_owned();
                (
                    db.clone(),
                    sketch_prefix,
                    model_dir.join(format!("{mname}_fit.json")),
                    model_dir.join(format!("{mname}_rep_graph.json")),
                    model_dir.join(format!("{mname}_clusters.csv")),
                )
            }
            (None, Some(bundle)) => {
                let manifest = bundle.join("manifest.json");
                ensure!(
                    manifest.exists(),
                    "Not a valid bundle (missing manifest.json): {:?}",
                    bundle
                );
                let sketch_prefix = bundle.join("db").to_string_lossy().into_owned();
                (
                    bundle.clone(),
                    sketch_prefix,
                    bundle.join("model.json"),
                    bundle.join("rep_network.json"),
                    bundle.join("clusters.csv"),
                )
            }
            _ => bail!("Exactly one of --db or --bundle must be provided"),
        };

    if args.serial && args.stable {
        bail!("--serial and --stable cannot be used together");
    }

    info!(
        "Assigning queries from {:?} against database {:?}",
        args.query, db
    );

    // Parse query s-file
    let query_entries = parse_rfile(&args.query)?;
    info!("Found {} query samples", query_entries.len());

    // Check overwrite
    if output.exists() && !args.overwrite {
        bail!(
            "Output {:?} already exists. Use --overwrite to replace it.",
            output
        );
    }
    std::fs::create_dir_all(output)?;

    // Load sketch params from the reference database
    let (k_vals, sketch_size) = crate::sketch::load_sketch_params(&sketch_prefix)
        .with_context(|| "Failed to read sketch params from reference database")?;

    // Load representatives from model JSON
    let rep_names = load_representatives(&model_path)
        .with_context(|| format!("Failed to load representatives from {:?}", model_path))?;
    info!("Model has {} representatives", rep_names.len());

    let out_name = output
        .file_name()
        .ok_or_else(|| anyhow!("Output path has no file name: {:?}", output))?
        .to_string_lossy();
    let query_sketch_prefix = output
        .join(out_name.as_ref())
        .to_string_lossy()
        .into_owned();

    // Set rayon thread count (+1 for the writer thread used by sketch_files)
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads + 1)
        .build_global()
        .ok();

    // Sketch queries and compute full query×ref distances
    let full_qr_dist = query_dists(
        &query_entries,
        &sketch_prefix,
        &query_sketch_prefix,
        &k_vals,
        sketch_size as usize,
    )?;
    let query_names = full_qr_dist.query_names.clone();
    info!(
        "Computed {} query×ref distances (all refs)",
        full_qr_dist.n_pairs()
    );

    // Filter to rep columns only
    let qr_dist_mat = filter_qr_to_reps(&full_qr_dist, &rep_names);
    info!("Filtered to {} query×rep distances", qr_dist_mat.n_pairs());

    // Save query×rep distance matrix so update-db can read it
    let qr_prefix = std::path::PathBuf::from(&query_sketch_prefix);
    qr_dist_mat
        .write(&qr_prefix)
        .with_context(|| "Failed to save query-rep distance matrix")?;
    info!("Query-rep distances saved to {:?}.dists", qr_prefix);

    // Load model
    let model = load_model(&model_path)
        .with_context(|| format!("Failed to load model from {:?}", model_path))?;
    info!("Model loaded: {}", model.model_type());

    // Assign distances against representatives
    let assignments: Vec<i8> = model.assign(&qr_dist_mat.data);
    let within_label = model.within_label();

    let out_prefix = output.join(out_name.as_ref());

    // --- Serial mode ---
    if args.serial {
        let rep_graph = load_network(&graph_path)
            .with_context(|| format!("Failed to load rep graph from {:?}", graph_path))?;

        let old_cluster_path = if let Some(prev_dir) = args.previous_clustering.as_ref() {
            prev_dir.join(format!(
                "{}_clusters.csv",
                prev_dir.file_name().unwrap_or_default().to_string_lossy()
            ))
        } else {
            default_cluster_path
        };
        let old_cluster_opt = if old_cluster_path.exists() {
            Some(old_cluster_path.as_path())
        } else {
            None
        };

        run_serial(
            &rep_graph,
            &rep_names,
            &query_names,
            &assignments,
            within_label,
            old_cluster_opt,
            &out_prefix,
        )?;

        info!("Done (serial). Output written to {:?}", output);
        return Ok(());
    }

    // --- Standard (batch) mode ---

    // Load representative graph
    let mut graph = load_network(&graph_path)
        .with_context(|| format!("Failed to load rep graph from {:?}", graph_path))?;

    // Generate edges: queries vs reps (n_rep is the reference count now)
    let n_rep = rep_names.len();
    let edges = crate::boundary::generate_tuples(&assignments, within_label, false, n_rep, 0);
    info!("Generated {} within-strain edges", edges.len());

    add_query_to_network(&mut graph, &rep_names, &query_names, edges);

    // Old cluster CSV for stable naming
    let old_cluster_path = if let Some(prev_dir) = args.previous_clustering.as_ref() {
        prev_dir.join(format!(
            "{}_clusters.csv",
            prev_dir.file_name().unwrap_or_default().to_string_lossy()
        ))
    } else {
        default_cluster_path
    };
    let old_cluster_opt = if old_cluster_path.exists() {
        Some(old_cluster_path.as_path())
    } else {
        None
    };

    let cluster_assignments = assign_query_clusters(
        &graph,
        old_cluster_opt,
        args.external_nomenclature.as_deref(),
        &out_prefix,
        args.query_only_clusters,
        &query_names,
    )?;

    // --- Stable IDs ---
    if args.stable {
        apply_stable_ids(&cluster_assignments, &model_path, &out_prefix)?;
    }

    info!("Done. Output written to {:?}", output);

    Ok(())
}

/// Serial assignment: assign each query one at a time against the rep graph.
fn run_serial(
    rep_graph: &GenomeGraph,
    rep_names: &[String],
    query_names: &[String],
    assignments: &[i8],
    within_label: i8,
    old_cluster_csv: Option<&Path>,
    out_prefix: &Path,
) -> Result<()> {
    use petgraph::visit::Bfs;

    let n_rep = rep_names.len();

    // Build a map from rep node name → cluster (BFS on rep graph)
    let mut ref_clusters: HashMap<String, String> = HashMap::new();
    {
        let n = rep_graph.node_count();
        let mut comp = vec![usize::MAX; n];
        let mut num_comps = 0usize;
        for start in rep_graph.node_indices() {
            if comp[start.index()] == usize::MAX {
                let mut bfs = Bfs::new(rep_graph, start);
                while let Some(nx) = bfs.next(rep_graph) {
                    comp[nx.index()] = num_comps;
                }
                num_comps += 1;
            }
        }
        let mut comp_sizes = vec![0usize; num_comps];
        for &c in &comp {
            if c < num_comps {
                comp_sizes[c] += 1;
            }
        }
        let mut order: Vec<usize> = (0..num_comps).collect();
        order.sort_by(|&a, &b| comp_sizes[b].cmp(&comp_sizes[a]));
        let mut rank_map = vec![0usize; num_comps];
        for (rank, &old) in order.iter().enumerate() {
            rank_map[old] = rank + 1;
        }
        for nx in rep_graph.node_indices() {
            let c = rank_map[comp[nx.index()]];
            ref_clusters.insert(rep_graph[nx].clone(), c.to_string());
        }
    }

    // Load old cluster names for stable naming
    let old_clusters: HashMap<String, String> = if let Some(p) = old_cluster_csv {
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
    } else {
        HashMap::new()
    };

    let mut serial_assignments: Vec<(String, String)> = Vec::with_capacity(query_names.len());

    for (q_idx, q_name) in query_names.iter().enumerate() {
        let q_assignments: Vec<i8> = (0..n_rep)
            .map(|r_idx| assignments[r_idx * query_names.len() + q_idx])
            .collect();
        let q_edges =
            crate::boundary::generate_tuples(&q_assignments, within_label, false, n_rep, 0);

        let mut g = rep_graph.clone();
        add_query_to_network(&mut g, rep_names, std::slice::from_ref(q_name), q_edges);

        let query_node = petgraph::graph::NodeIndex::new(g.node_count() - 1);
        let mut comp = vec![usize::MAX; g.node_count()];
        let mut num_comps = 0usize;
        for start_nx in g.node_indices() {
            if comp[start_nx.index()] == usize::MAX {
                let mut bfs = Bfs::new(&g, start_nx);
                while let Some(nx) = bfs.next(&g) {
                    comp[nx.index()] = num_comps;
                }
                num_comps += 1;
            }
        }
        let q_comp = comp[query_node.index()];

        let old_in_comp: std::collections::HashSet<String> = g
            .node_indices()
            .filter(|&nx| comp[nx.index()] == q_comp && nx != query_node)
            .filter_map(|nx| old_clusters.get(&g[nx]).cloned())
            .collect();

        let cluster_name = if old_in_comp.is_empty() {
            let ref_in_comp: std::collections::HashSet<String> = g
                .node_indices()
                .filter(|&nx| comp[nx.index()] == q_comp && nx != query_node)
                .filter_map(|nx| ref_clusters.get(&g[nx]).cloned())
                .collect();
            if ref_in_comp.is_empty() {
                "novel".to_string()
            } else if ref_in_comp.len() == 1 {
                ref_in_comp.into_iter().next().unwrap()
            } else {
                let mut ids: Vec<u64> = ref_in_comp
                    .iter()
                    .flat_map(|s| s.split('_').filter_map(|p| p.parse::<u64>().ok()))
                    .collect();
                ids.sort_unstable();
                ids.dedup();
                ids.iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join("_")
            }
        } else if old_in_comp.len() == 1 {
            old_in_comp.into_iter().next().unwrap()
        } else {
            let mut ints: Vec<u64> = old_in_comp
                .iter()
                .flat_map(|s| s.split('_').filter_map(|p| p.parse::<u64>().ok()))
                .collect();
            ints.sort_unstable();
            ints.dedup();
            ints.iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join("_")
        };

        serial_assignments.push((q_name.clone(), cluster_name));
    }

    // Write _clusters.csv
    let clusters_path =
        std::path::PathBuf::from(format!("{}_clusters.csv", out_prefix.to_string_lossy()));
    let mut wtr = csv::Writer::from_path(&clusters_path)?;
    wtr.write_record(["Taxon", "Cluster"])?;
    serial_assignments.sort_by(|(a, _), (b, _)| a.cmp(b));
    for (name, cluster) in &serial_assignments {
        wtr.write_record([name.as_str(), cluster.as_str()])?;
    }
    wtr.flush()?;
    info!("Serial cluster assignments written to {:?}", clusters_path);

    Ok(())
}

/// Load stable ID map from model JSON (optional `stable` top-level key).
fn load_stable_ids(model_path: &Path) -> Result<(HashMap<String, u32>, u32)> {
    let f = std::fs::File::open(model_path)
        .with_context(|| format!("Cannot open model JSON: {:?}", model_path))?;
    let val: serde_json::Value = serde_json::from_reader(f)?;
    let stable = &val["stable"];
    if stable.is_null() {
        return Ok((HashMap::new(), 0));
    }
    let max_id = stable["max_id"].as_u64().unwrap_or(0) as u32;
    let ids: HashMap<String, u32> = if let Some(obj) = stable["ids"].as_object() {
        obj.iter()
            .map(|(k, v)| (k.clone(), v.as_u64().unwrap_or(0) as u32))
            .collect()
    } else {
        HashMap::new()
    };
    Ok((ids, max_id))
}

/// Save updated stable IDs back to the model JSON file.
fn save_stable_ids(model_path: &Path, ids: &HashMap<String, u32>, max_id: u32) -> Result<()> {
    let f = std::fs::File::open(model_path)?;
    let mut val: serde_json::Value = serde_json::from_reader(f)?;
    let ids_json: serde_json::Map<String, serde_json::Value> = ids
        .iter()
        .map(|(k, &v)| (k.clone(), serde_json::Value::from(v)))
        .collect();
    val["stable"] = serde_json::json!({ "max_id": max_id, "ids": ids_json });
    let f = std::fs::File::create(model_path)?;
    serde_json::to_writer_pretty(f, &val)?;
    Ok(())
}

/// Apply stable IDs to cluster assignments, write `_stable.csv`, update model JSON.
fn apply_stable_ids(
    cluster_assignments: &HashMap<String, String>,
    model_path: &Path,
    out_prefix: &Path,
) -> Result<()> {
    let (mut stable_ids, mut max_id) = load_stable_ids(model_path)?;

    let mut sorted_names: Vec<&String> = cluster_assignments.keys().collect();
    sorted_names.sort();
    for name in &sorted_names {
        if !stable_ids.contains_key(*name) {
            max_id += 1;
            stable_ids.insert(name.to_string(), max_id);
        }
    }

    let stable_path =
        std::path::PathBuf::from(format!("{}_stable.csv", out_prefix.to_string_lossy()));
    let mut wtr = csv::Writer::from_path(&stable_path)?;
    wtr.write_record(["Taxon", "StableCluster"])?;
    for name in &sorted_names {
        let sid = stable_ids[*name];
        wtr.write_record([name.as_str(), &sid.to_string()])?;
    }
    wtr.flush()?;
    info!("Stable cluster IDs written to {:?}", stable_path);

    save_stable_ids(model_path, &stable_ids, max_id)?;
    info!("Stable IDs saved back to {:?}", model_path);

    Ok(())
}
