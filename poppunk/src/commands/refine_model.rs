use anyhow::{anyhow, bail, Context, Result};
use log::{info, warn};

use crate::cli::RefineModelArgs;
use crate::distances::DistanceMatrix;
use crate::io::model_file::save_model;
use crate::io::model_file::save_representatives;
use crate::models::refine::{compute_boundary_means, threshold_iterate_1d, threshold_iterate_2d};
use crate::models::threshold::ThresholdModel;
use crate::models::{load_model, ModelFit};
use crate::network::{
    construct_network_from_assignments, network_score, print_clusters, save_network,
    select_representatives_full, subgraph_induced_by,
};

pub fn run(args: RefineModelArgs) -> Result<()> {
    let ref_db = &args.ref_db;
    let model_dir = args.model_dir.as_ref().unwrap_or(ref_db);
    let output = args.output.as_deref().unwrap_or(model_dir);

    // Check overwrite
    if output.exists() && !args.overwrite {
        bail!(
            "Output {:?} already exists. Use --overwrite to replace it.",
            output
        );
    }

    // Set thread pool (best-effort; ignored if already initialised)
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()
        .ok();

    // Load distance matrix
    let db_prefix = ref_db.join(ref_db.file_name().unwrap_or_default());
    let dist_mat = DistanceMatrix::read(&db_prefix)
        .with_context(|| format!("Failed to read distance matrix from {:?}", ref_db))?;
    info!(
        "Loaded distance matrix: {} samples, {} pairs",
        dist_mat.ref_names.len(),
        dist_mat.n_pairs()
    );

    // Load existing model
    let model_name = model_dir
        .file_name()
        .ok_or_else(|| anyhow!("Cannot determine model directory name"))?
        .to_string_lossy()
        .into_owned();
    let model_path = model_dir.join(format!("{}_fit.json", model_name));
    info!("Loading model from {:?}", model_path);
    let model = load_model(&model_path)
        .with_context(|| format!("Failed to load model from {:?}", model_path))?;

    // Compute initial assignments to determine boundary centroids
    let assignments = model.assign(&dist_mat.data);
    let within_label = model.within_label();
    let n_within = assignments.iter().filter(|&&a| a == within_label).count();
    info!(
        "Initial model: {} within-strain pairs out of {}",
        n_within,
        assignments.len()
    );

    // Determine whether the search should be performed in normalised (0-1) space.
    // DBSCAN models expose `data_scale()` and `boundary_means()` in scaled space so
    // that the search matches Python's behaviour exactly.  ThresholdModel and others
    // fall back to unscaled pair-averages.
    let opt_scale: Option<[f64; 2]> = model.data_scale();

    // Build search distance matrix (normalised when scale is known, otherwise raw).
    let search_dist_mat = if let Some(sc) = opt_scale {
        let sc0 = sc[0] as f32;
        let sc1 = sc[1] as f32;
        let mut norm_data = dist_mat.data.clone();
        norm_data.column_mut(0).mapv_inplace(|x| x / sc0);
        norm_data.column_mut(1).mapv_inplace(|x| x / sc1);
        DistanceMatrix::new(norm_data, dist_mat.ref_names.clone(), vec![], true)
    } else {
        dist_mat.clone()
    };

    // Compute boundary means in search space.
    // DBSCAN: `boundary_means()` returns scaled centroids; manual overrides are given in
    //         actual distances and must be normalised to match.
    // Others: pair-average in unscaled space, manual overrides used as-is.
    let (mean0, mean1) = {
        let (m0_default, m1_default) = model
            .boundary_means()
            .unwrap_or_else(|| compute_boundary_means(&dist_mat, &assignments, within_label));

        let m0 = if let Some(ref v) = args.manual_start {
            if let Some(sc) = opt_scale {
                [v[0] as f64 / sc[0], v[1] as f64 / sc[1]]
            } else {
                [v[0] as f64, v[1] as f64]
            }
        } else {
            m0_default
        };
        let m1 = if let Some(ref v) = args.manual_end {
            if let Some(sc) = opt_scale {
                [v[0] as f64 / sc[0], v[1] as f64 / sc[1]]
            } else {
                [v[0] as f64, v[1] as f64]
            }
        } else {
            m1_default
        };
        (m0, m1)
    };
    info!(
        "Within-strain centroid (search space): core={:.6}, acc={:.6}",
        mean0[0], mean0[1]
    );
    info!(
        "Between-strain centroid (search space): core={:.6}, acc={:.6}",
        mean1[0], mean1[1]
    );

    // Log initial network score for reference
    {
        let init_graph = construct_network_from_assignments(
            &dist_mat.ref_names,
            &[],
            &assignments,
            within_label,
            None,
        );
        let init_score = network_score(&init_graph, args.score_idx);
        info!(
            "Initial network score (score_idx={}): {:.6}",
            args.score_idx, init_score
        );
    }

    // Run the refinement in search space (normalised for DBSCAN, raw otherwise).
    let (x_max_search, y_max_search, best_score) = match args.indiv_refine.as_str() {
        "both" => {
            info!("Refining with slope=2 (both core and accessory)");
            threshold_iterate_1d(&search_dist_mat, &mean0, &mean1, 2, args.score_idx)?
        }
        "core" => {
            info!("Refining with slope=0 (core threshold only)");
            threshold_iterate_1d(&search_dist_mat, &mean0, &mean1, 0, args.score_idx)?
        }
        "accessory" => {
            info!("Refining with slope=1 (accessory threshold only)");
            threshold_iterate_1d(&search_dist_mat, &mean0, &mean1, 1, args.score_idx)?
        }
        "unconstrained" => {
            warn!("unconstrained mode is O(400 × N²); consider 1D modes for large datasets");
            info!("Refining with 2D unconstrained grid search");
            threshold_iterate_2d(&search_dist_mat, args.score_idx)?
        }
        other => bail!(
            "Unknown --indiv-refine mode: '{other}'. \
             Supported: both, core, accessory, unconstrained"
        ),
    };

    // Convert results from search space back to actual (unscaled) distances.
    let (x_max, y_max) = if let Some(sc) = opt_scale {
        (x_max_search * sc[0] as f32, y_max_search * sc[1] as f32)
    } else {
        (x_max_search, y_max_search)
    };

    let slope = match args.indiv_refine.as_str() {
        "core" => 0i32,
        "accessory" => 1,
        _ => 2,
    };
    info!(
        "Refined boundary: core={:.6}, acc={:.6}, slope={}, score={:.6}",
        x_max, y_max, slope, best_score
    );

    // Build the refined model
    let refined_model = ThresholdModel::with_boundary(x_max, y_max, slope);

    // Create output directory
    std::fs::create_dir_all(output)?;
    let out_name = output
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    // Save model JSON
    let model_out_path = output.join(format!("{}_fit.json", out_name));
    save_model(&refined_model, &model_out_path)?;
    info!("Refined model saved to {:?}", model_out_path);

    // Compute final assignments with the refined model
    let final_assignments = refined_model.assign(&dist_mat.data);
    let final_within_label = refined_model.within_label();
    let n_final_within = final_assignments
        .iter()
        .filter(|&&a| a == final_within_label)
        .count();
    info!("Refined model: {} within-strain pairs", n_final_within);

    // Construct and save the network
    let graph = construct_network_from_assignments(
        &dist_mat.ref_names,
        &[],
        &final_assignments,
        final_within_label,
        None,
    );
    info!(
        "Network: {} nodes, {} edges",
        graph.node_count(),
        graph.edge_count()
    );

    let graph_path = output.join(format!("{}_graph.json", out_name));
    save_network(&graph, &graph_path)?;
    info!("Network saved to {:?}", graph_path);

    // Write cluster CSV
    let clusters_path = output.join(format!("{}_clusters.csv", out_name));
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
    let cluster_assignments_str: std::collections::HashMap<String, String> =
        cluster_assignments_num
            .iter()
            .map(|(k, v)| (k.clone(), v.to_string()))
            .collect();
    let rep_names = select_representatives_full(&graph, &cluster_assignments_str)?;
    save_representatives(&model_out_path, &rep_names)?;
    info!("Saved {} representatives to model JSON", rep_names.len());

    let rep_graph = subgraph_induced_by(&graph, &rep_names);
    let rep_graph_path = output.join(format!("{}_rep_graph.json", out_name));
    save_network(&rep_graph, &rep_graph_path)?;
    info!("Representative graph saved to {:?}", rep_graph_path);

    if !args.no_plot {
        let plot_options = crate::plot::RefinePlotOptions {
            x_max,
            y_max,
            slope,
            within_label: final_within_label,
            out_prefix: &output.join(&out_name),
            title: &format!("Refined model ({})", out_name),
            python_path: &args.python_path,
        };
        crate::plot::plot_refine(&dist_mat, &final_assignments, &plot_options);
    }

    Ok(())
}
