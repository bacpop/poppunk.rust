use anyhow::{anyhow, bail, Context, Result};
use log::info;
use petgraph::algo::min_spanning_tree;
use petgraph::data::FromElements;
use petgraph::visit::EdgeRef;
use std::io::Write;
use std::path::PathBuf;

use crate::cli::VisualiseArgs;
use crate::distances::DistanceMatrix;

pub fn run(args: VisualiseArgs) -> Result<()> {
    let ref_db = &args.ref_db;
    let model_dir = args.model_dir.as_ref().unwrap_or(ref_db);
    let output = &args.output;

    if output.exists() && !args.overwrite {
        bail!(
            "Output {:?} already exists. Use --overwrite to replace it.",
            output
        );
    }
    std::fs::create_dir_all(output)?;

    let out_name = output
        .file_name()
        .ok_or_else(|| anyhow!("Output path has no file name: {:?}", output))?
        .to_string_lossy()
        .into_owned();
    let out_prefix = output.join(&out_name);

    // Load distance matrix from ref_db (fallback: recompute from sketches)
    let db_name = ref_db
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let db_prefix = ref_db.join(&db_name);
    let dist_mat = match DistanceMatrix::read(&db_prefix) {
        Ok(dm) => dm,
        Err(_) => {
            log::warn!(
                "Distance matrix not found in {:?}, recomputing from sketches \
                 (this may take a while for large databases)",
                ref_db
            );
            compute_self_dists_from_sketches(&db_prefix.to_string_lossy(), args.threads)?
        }
    };
    info!(
        "Loaded distance matrix: {} samples, {} pairs",
        dist_mat.n_refs(),
        dist_mat.n_pairs()
    );

    // Load cluster assignments from model_dir
    let clusters_path = find_clusters_csv(model_dir)?;
    let cluster_map = load_cluster_csv(&clusters_path)?;
    info!("Loaded {} cluster assignments", cluster_map.len());

    // 1. Write distance scatter data
    let distances_tsv = PathBuf::from(format!("{}_distances.tsv", out_prefix.to_string_lossy()));
    write_distances_tsv(&dist_mat, &cluster_map, &distances_tsv)?;
    info!("Distance scatter data written to {:?}", distances_tsv);

    // 2. Write cluster table
    let clusters_tsv = PathBuf::from(format!("{}_clusters.tsv", out_prefix.to_string_lossy()));
    write_clusters_tsv(&cluster_map, &clusters_tsv)?;
    info!("Cluster table written to {:?}", clusters_tsv);

    // 3. MST (if requested)
    if args.tree == "mst" || args.tree == "both" {
        let mst_tsv = PathBuf::from(format!("{}_mst_edges.tsv", out_prefix.to_string_lossy()));
        write_mst_edges(&dist_mat, &args.mst_distances, &mst_tsv)?;
        info!("MST edges written to {:?}", mst_tsv);
    }

    // 4. PHYLIP distance matrix (if NJ requested)
    if args.tree == "nj" || args.tree == "both" {
        let phylip_path = PathBuf::from(format!(
            "{}_core_dists.phylip",
            out_prefix.to_string_lossy()
        ));
        write_phylip(&dist_mat, &phylip_path)?;
        info!("PHYLIP distance matrix written to {:?}", phylip_path);
    }

    // 5. Call Python for plotting (unless --no-plot)
    if !args.no_plot {
        call_python_plot(&args, &out_prefix)?;
    }

    info!("Done. Output written to {:?}", output);
    Ok(())
}

fn find_clusters_csv(model_dir: &std::path::Path) -> Result<PathBuf> {
    let matches: Vec<PathBuf> = std::fs::read_dir(model_dir)
        .with_context(|| format!("Cannot read directory {:?}", model_dir))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.to_string_lossy().ends_with("_clusters.csv"))
        .collect();
    match matches.len() {
        0 => bail!("No *_clusters.csv found in {:?}", model_dir),
        1 => Ok(matches.into_iter().next().unwrap()),
        _ => Ok(matches.into_iter().next().unwrap()), // take first if multiple
    }
}

fn load_cluster_csv(path: &std::path::Path) -> Result<std::collections::HashMap<String, String>> {
    let mut rdr = csv::Reader::from_path(path)
        .with_context(|| format!("Cannot open clusters CSV: {:?}", path))?;
    let mut map = std::collections::HashMap::new();
    for rec in rdr.records() {
        let rec = rec?;
        if let (Some(t), Some(c)) = (rec.get(0), rec.get(1)) {
            map.insert(t.to_string(), c.to_string());
        }
    }
    Ok(map)
}

fn write_distances_tsv(
    dist_mat: &DistanceMatrix,
    cluster_map: &std::collections::HashMap<String, String>,
    path: &std::path::Path,
) -> Result<()> {
    let mut f = std::fs::File::create(path)?;
    writeln!(f, "Taxon1\tTaxon2\tCore\tAccessory\tCluster")?;
    let names = &dist_mat.ref_names;
    let n = names.len();
    for k in 0..dist_mat.n_pairs() {
        let (i, j) = crate::distances::condensed_to_square(k, n);
        let core = dist_mat.data[[k, 0]];
        let acc = dist_mat.data[[k, 1]];
        let cluster_i = cluster_map
            .get(&names[i])
            .map(|s| s.as_str())
            .unwrap_or("NA");
        let cluster_j = cluster_map
            .get(&names[j])
            .map(|s| s.as_str())
            .unwrap_or("NA");
        // Use the cluster of sample i (both should match for within-cluster pairs)
        let cluster = if cluster_i == cluster_j {
            cluster_i
        } else {
            "between"
        };
        writeln!(
            f,
            "{}\t{}\t{}\t{}\t{}",
            names[i], names[j], core, acc, cluster
        )?;
    }
    Ok(())
}

fn write_clusters_tsv(
    cluster_map: &std::collections::HashMap<String, String>,
    path: &std::path::Path,
) -> Result<()> {
    let mut f = std::fs::File::create(path)?;
    writeln!(f, "Taxon\tCluster")?;
    let mut sorted: Vec<(&String, &String)> = cluster_map.iter().collect();
    sorted.sort_by_key(|(k, _)| k.as_str());
    for (taxon, cluster) in sorted {
        writeln!(f, "{taxon}\t{cluster}")?;
    }
    Ok(())
}

fn write_mst_edges(
    dist_mat: &DistanceMatrix,
    mst_distances: &str,
    path: &std::path::Path,
) -> Result<()> {
    let names = &dist_mat.ref_names;
    let n = names.len();

    // Build a weighted graph for MST
    let mut graph = petgraph::graph::UnGraph::<String, f32>::new_undirected();
    let nodes: Vec<_> = names
        .iter()
        .map(|name| graph.add_node(name.clone()))
        .collect();

    for k in 0..dist_mat.n_pairs() {
        let (i, j) = crate::distances::condensed_to_square(k, n);
        let weight = match mst_distances {
            "accessory" => dist_mat.data[[k, 1]],
            "euclidean" => {
                let c = dist_mat.data[[k, 0]] as f64;
                let a = dist_mat.data[[k, 1]] as f64;
                (c * c + a * a).sqrt() as f32
            }
            _ => dist_mat.data[[k, 0]], // default: core
        };
        graph.add_edge(nodes[i], nodes[j], weight);
    }

    // Compute MST
    let mst: petgraph::graph::UnGraph<String, f32> =
        petgraph::graph::Graph::from_elements(min_spanning_tree(&graph));

    // Write edges
    let mut f = std::fs::File::create(path)?;
    writeln!(f, "Node1\tNode2\tWeight")?;
    for edge in mst.edge_references() {
        let src = &mst[edge.source()];
        let dst = &mst[edge.target()];
        let w = edge.weight();
        writeln!(f, "{src}\t{dst}\t{w}")?;
    }
    Ok(())
}

fn write_phylip(dist_mat: &DistanceMatrix, path: &std::path::Path) -> Result<()> {
    let names = &dist_mat.ref_names;
    let n = names.len();
    let mut f = std::fs::File::create(path)?;
    writeln!(f, " {n}")?;

    // Build full square matrix
    let mut square = vec![vec![0.0f32; n]; n];
    for k in 0..dist_mat.n_pairs() {
        let (i, j) = crate::distances::condensed_to_square(k, n);
        let d = dist_mat.data[[k, 0]]; // core distance
        square[i][j] = d;
        square[j][i] = d;
    }

    // Relaxed PHYLIP: full, untruncated names. Standard PHYLIP pads/truncates
    // names to 10 characters, which silently collides on the 11-12 character
    // accessions used by common sample naming schemes (e.g. ENA/NCBI BioSample
    // accessions such as SAMEA1020170, SAMN02840749). rapidnj and most modern
    // NJ tools accept the relaxed (whitespace-delimited, unpadded name) form.
    for (i, name) in names.iter().enumerate() {
        let row: Vec<String> = square[i].iter().map(|v| format!("{:.6}", v)).collect();
        writeln!(f, "{} {}", name, row.join("  "))?;
    }
    Ok(())
}

/// Compute all-vs-all self distances from sketches (used as fallback when .dists/ is absent).
fn compute_self_dists_from_sketches(prefix: &str, threads: usize) -> Result<DistanceMatrix> {
    use ndarray::Array2;
    use sketchlib::distances::distance_matrix::DistType;
    use sketchlib::distances::self_dists_all;
    use sketchlib::sketch::multisketch::MultiSketch;

    rayon::ThreadPoolBuilder::new()
        .num_threads(threads + 1)
        .build_global()
        .ok();

    let ms = crate::sketch::reject_legacy_database(
        MultiSketch::load(prefix)
            .with_context(|| format!("Failed to load sketch database from {prefix}"))?,
        prefix,
    )?;
    let n = ms.number_samples_loaded();
    let ref_names: Vec<String> = (0..n).map(|i| ms.get_sample_name(i).to_string()).collect();

    if n < 2 {
        return Ok(DistanceMatrix::new(
            Array2::<f32>::zeros((0, 2)),
            ref_names,
            vec![],
            true,
        ));
    }

    let n_pairs = n * (n - 1) / 2;
    let mut sk_dists = self_dists_all(&ms, n, DistType::CoreAcc, true, None, 0.0);
    let data = crate::sketch::take_core_acc_data(&mut sk_dists, n_pairs)?;
    Ok(DistanceMatrix::new(data, ref_names, vec![], true))
}

fn call_python_plot(args: &VisualiseArgs, out_prefix: &std::path::Path) -> Result<()> {
    let mut cmd = std::process::Command::new(&args.python_path);
    cmd.arg("-m").arg("poppunk.visualise_data");
    cmd.arg("--output").arg(out_prefix);
    if args.microreact {
        cmd.arg("--microreact");
    }
    if args.phandango {
        cmd.arg("--phandango");
    }
    if args.grapetree {
        cmd.arg("--grapetree");
    }
    if args.cytoscape {
        cmd.arg("--cytoscape");
    }

    let status = cmd
        .status()
        .with_context(|| format!("Failed to run Python: {}", args.python_path))?;
    if !status.success() {
        bail!(
            "Python visualise script failed with exit code: {:?}",
            status.code()
        );
    }
    Ok(())
}
