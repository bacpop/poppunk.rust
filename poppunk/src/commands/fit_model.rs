use anyhow::{anyhow, bail, Context, Result};
use log::info;
use std::collections::HashMap;

use crate::distances::DistanceMatrix;
use crate::io::model_file::{save_model, save_representatives};
use crate::models::threshold::ThresholdModel;
use crate::models::ModelFit;
use crate::network::{
    construct_network_from_assignments, construct_network_from_edge_list, print_clusters,
    save_network, select_representatives_full, subgraph_induced_by,
};

use crate::cli::FitModelArgs;

pub fn run(args: FitModelArgs) -> Result<()> {
    let ref_db = &args.ref_db;
    let output = args.output.as_ref().unwrap_or(ref_db);
    let model_type = &args.fit_model;

    info!("Fitting model: {} on database {:?}", model_type, ref_db);

    // Check overwrite
    if output.exists() && !args.overwrite {
        bail!(
            "Output {:?} already exists. Use --overwrite to replace it.",
            output
        );
    }

    // Load distance matrix
    let db_name = ref_db.join(ref_db.file_name().unwrap_or_default());
    let dist_mat =
        DistanceMatrix::read(&db_name).with_context(|| "Failed to read distance matrix")?;

    // Create output directory
    std::fs::create_dir_all(output)?;
    let out_name = output
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();

    // Fit model
    let (model, assignments): (Box<dyn ModelFit>, Vec<i8>) = match model_type.as_str() {
        "threshold" => {
            let threshold = args
                .threshold
                .ok_or_else(|| anyhow!("--threshold is required for threshold model"))?;
            info!("Applying core distance threshold: {threshold}");
            let m = ThresholdModel::new(threshold);
            let assignments = m.assign(&dist_mat.data);
            (Box::new(m), assignments)
        }
        "dbscan" => {
            use crate::models::dbscan::fit_dbscan;
            info!(
                "Fitting HDBSCAN model (max_clusters={}, min_cluster_prop={})",
                args.max_num_clusters, args.min_cluster_prop
            );
            let max_samples = 100_000;
            let (m, train_labels) = fit_dbscan(
                &dist_mat.data,
                args.max_num_clusters,
                args.min_cluster_prop,
                max_samples,
            )?;
            info!(
                "HDBSCAN found {} clusters; within label = {}, between label = {}",
                m.n_clusters, m.within_label_val, m.between_label_val
            );
            (Box::new(m), train_labels)
        }
        "lineage" => {
            use crate::models::lineage::fit_lineage;
            let ranks: Vec<usize> = args
                .ranks
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect();
            if ranks.is_empty() {
                bail!("--ranks must be a non-empty comma-separated list of integers");
            }
            info!(
                "Fitting lineage model (ranks={:?}, max_search_depth={})",
                ranks, args.max_search_depth
            );
            let m = fit_lineage(
                &dist_mat,
                &ranks,
                args.max_search_depth,
                args.reciprocal_only,
                args.count_unique_distances,
                args.use_accessory,
            )?;
            info!(
                "Lineage model fitted: {} samples, {} ranks",
                m.n_samples,
                m.ranks.len()
            );
            (Box::new(m), vec![])
        }
        other => bail!("Unknown model type: {other}. Supported: threshold, dbscan, lineage"),
    };

    // Save model JSON
    let model_filename = format!("{out_name}_fit.json");
    let model_path = output.join(&model_filename);
    save_model(model.as_ref(), &model_path)?;
    info!("Model saved to {:?}", model_path);

    // Construct network
    let graph = if let Some(edges) = model.edge_list() {
        info!("Constructing network from {} lineage edges", edges.len());
        construct_network_from_edge_list(&dist_mat.ref_names, &edges)
    } else {
        let within_label = model.within_label();
        let n_within = assignments.iter().filter(|&&a| a == within_label).count();
        info!(
            "{} within-strain pairs out of {} total",
            n_within,
            assignments.len()
        );
        let dist_mat_opt = if args.graph_weights {
            Some(&dist_mat)
        } else {
            None
        };
        construct_network_from_assignments(
            &dist_mat.ref_names,
            &[],
            &assignments,
            within_label,
            dist_mat_opt,
        )
    };
    info!("Network has {} nodes", graph.node_count());

    // Save primary network
    let graph_path = output.join(format!("{out_name}_graph.json"));
    save_network(&graph, &graph_path)?;
    info!("Network saved to {:?}", graph_path);

    // For lineage: optionally write per-rank networks
    if model_type == "lineage" && args.write_lineage_networks {
        use crate::models::lineage::LineageModel;
        let model_json: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(&model_path)?)?;
        if let Ok(lm) = LineageModel::from_json(&model_json) {
            for &rank in &lm.ranks {
                let edges = lm.assign_at_rank(rank);
                let rank_graph = construct_network_from_edge_list(&dist_mat.ref_names, &edges);
                let rank_graph_path = output.join(format!("{out_name}_rank{rank}_graph.json"));
                save_network(&rank_graph, &rank_graph_path)?;
                info!("Rank-{rank} network saved to {:?}", rank_graph_path);
            }
        }
    }

    // Print clusters
    let clusters_path = output.join(format!("{out_name}_clusters.csv"));
    let cluster_assignments_num = print_clusters(&graph, &clusters_path)?;
    let n_clusters = cluster_assignments_num
        .values()
        .collect::<std::collections::HashSet<_>>()
        .len();
    info!(
        "Found {n_clusters} clusters, written to {:?}",
        clusters_path
    );

    // Select representatives and save rep graph
    let cluster_assignments_str: HashMap<String, String> = cluster_assignments_num
        .iter()
        .map(|(k, v)| (k.clone(), v.to_string()))
        .collect();
    let rep_names = select_representatives_full(&graph, &cluster_assignments_str)?;
    save_representatives(&model_path, &rep_names)?;
    info!("Saved {} representatives to model JSON", rep_names.len());

    let rep_graph = subgraph_induced_by(&graph, &rep_names);
    let rep_graph_path = output.join(format!("{out_name}_rep_graph.json"));
    save_network(&rep_graph, &rep_graph_path)?;
    info!("Representative graph saved to {:?}", rep_graph_path);

    if !args.no_plot {
        let out_prefix = output.join(&out_name);
        match model_type.as_str() {
            "threshold" => {
                let threshold = args.threshold.unwrap();
                crate::plot::plot_threshold(
                    &dist_mat,
                    &assignments,
                    threshold,
                    model.within_label(),
                    &out_prefix,
                    &format!("Threshold model ({})", out_name),
                    &args.python_path,
                );
            }
            "dbscan" => {
                crate::plot::plot_dbscan(
                    &dist_mat,
                    &assignments,
                    model.n_clusters(),
                    &out_prefix,
                    &args.python_path,
                );
            }
            "lineage" => {
                use crate::models::lineage::LineageModel;
                let model_json: serde_json::Value =
                    serde_json::from_reader(std::fs::File::open(&model_path)?)?;
                if let Ok(lm) = LineageModel::from_json(&model_json) {
                    for &rank in &lm.ranks {
                        if let Some(sparse) = lm.rank_sparse.get(&rank) {
                            crate::plot::plot_lineage(
                                rank,
                                &sparse.data,
                                &out_prefix,
                                &args.python_path,
                            );
                        }
                    }
                }
            }
            _ => {}
        }
    }

    Ok(())
}
