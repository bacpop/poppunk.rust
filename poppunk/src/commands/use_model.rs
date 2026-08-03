use anyhow::{Context, Result};
use log::info;
use std::path::Path;

use crate::distances::DistanceMatrix;
use crate::io::model_file::{save_representatives};
use crate::models::load_model;
use crate::network::{
    assign_query_clusters, construct_network_from_assignments,
    save_network, select_representatives_full, subgraph_induced_by,
};

use crate::cli::UseModelArgs;

/// Find exactly one file in `dir` whose name ends with `suffix`.
fn find_unique_file(dir: &Path, suffix: &str) -> Result<std::path::PathBuf> {
    let matches: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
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

pub fn run(args: UseModelArgs) -> Result<()> {
    let sketch_db = &args.sketch_db;
    let model_dir = &args.model_dir;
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

    // 1. Load distances from sketch-db
    let db_name = sketch_db
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let db_prefix = sketch_db.join(&db_name);
    let dist_mat = DistanceMatrix::read(&db_prefix)
        .with_context(|| format!("Failed to read distance matrix from {:?}", sketch_db))?;
    info!(
        "Loaded distance matrix: {} samples, {} pairs",
        dist_mat.n_refs(),
        dist_mat.n_pairs()
    );

    // 2. Load model from model-dir
    let model_path = find_unique_file(model_dir, "_fit.json")?;
    let model = load_model(&model_path)
        .with_context(|| format!("Failed to load model from {:?}", model_path))?;
    info!("Model loaded: {}", model.model_type());

    // 3. Apply model → assignments
    let assignments = model.assign(&dist_mat.data);
    let within_label = model.within_label();
    let n_within = assignments.iter().filter(|&&a| a == within_label).count();
    info!(
        "{} within-strain pairs out of {} total",
        n_within,
        assignments.len()
    );

    // 4. Build network
    let graph = construct_network_from_assignments(
        &dist_mat.ref_names,
        &[],
        &assignments,
        within_label,
        None,
    );
    info!("Network has {} nodes", graph.node_count());

    // 5. Save full network
    let graph_path = output.join(format!("{out_name}_graph.json"));
    save_network(&graph, &graph_path)?;
    info!("Network saved to {:?}", graph_path);

    // 6. Assign clusters
    let cluster_assignments = assign_query_clusters(&graph, None, None, &out_prefix, false, &[])?;
    let n_clusters = cluster_assignments
        .values()
        .collect::<std::collections::HashSet<_>>()
        .len();
    info!("Found {n_clusters} clusters, written to {:?}_clusters.csv", out_prefix);

    // 7. Select representatives and save rep graph
    let rep_names = select_representatives_full(&graph, &cluster_assignments)?;
    let model_dst = output.join(format!("{out_name}_fit.json"));
    std::fs::copy(&model_path, &model_dst)
        .with_context(|| format!("Failed to copy model JSON {:?}", model_path))?;
    save_representatives(&model_dst, &rep_names)?;
    info!("Saved {} representatives to model JSON", rep_names.len());

    let rep_graph = subgraph_induced_by(&graph, &rep_names);
    let rep_graph_path = output.join(format!("{out_name}_rep_graph.json"));
    save_network(&rep_graph, &rep_graph_path)?;
    info!("Representative graph saved to {:?}", rep_graph_path);

    // 8. Copy sketch files from sketch-db to output
    let skm_src = std::path::PathBuf::from(format!("{}.skm", db_prefix.to_string_lossy()));
    let skd_src = std::path::PathBuf::from(format!("{}.skd", db_prefix.to_string_lossy()));

    let skm_dst = output.join(format!("{out_name}.skm"));
    let skd_dst = output.join(format!("{out_name}.skd"));

    std::fs::copy(&skm_src, &skm_dst)
        .with_context(|| format!("Failed to copy sketch metadata {:?}", skm_src))?;
    std::fs::copy(&skd_src, &skd_dst)
        .with_context(|| format!("Failed to copy sketch data {:?}", skd_src))?;
    info!("Sketch files copied to {:?}", output);

    info!("Done. Output written to {:?}", output);
    Ok(())
}
