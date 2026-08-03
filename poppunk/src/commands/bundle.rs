use anyhow::{Context, Result};
use log::info;
use serde_json::json;
use std::path::{Path, PathBuf};

use crate::cli::BundleArgs;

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
            "Multiple files ending with {:?} found in {:?}: {:?}. \
             Use --model-dir to point to a directory with a single model.",
            suffix,
            dir,
            matches
        ),
    }
}

pub fn run(args: BundleArgs) -> Result<()> {
    let output = &args.output;

    if output.exists() && !args.overwrite {
        anyhow::bail!(
            "Output {:?} already exists. Use --overwrite to replace it.",
            output
        );
    }
    std::fs::create_dir_all(output)?;

    // Derive sketch prefix
    let db = &args.db;
    let db_name = db.file_name().unwrap_or_default().to_string_lossy();
    let sketch_prefix = db.join(db_name.as_ref());

    // Copy sketch files
    let skm_src = PathBuf::from(format!("{}.skm", sketch_prefix.to_string_lossy()));
    let skd_src = PathBuf::from(format!("{}.skd", sketch_prefix.to_string_lossy()));
    std::fs::copy(&skm_src, output.join("db.skm"))
        .with_context(|| format!("Failed to copy sketch metadata {:?}", skm_src))?;
    std::fs::copy(&skd_src, output.join("db.skd"))
        .with_context(|| format!("Failed to copy sketch data {:?}", skd_src))?;

    // Find model files — derive model base name from the _fit.json filename
    let model_dir = &args.model_dir;
    let model_src = find_unique_file(model_dir, "_fit.json")?;

    // Derive the model base name (e.g. "model" from "model_fit.json")
    let model_stem = model_src
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let model_base = model_stem.trim_end_matches("_fit").to_string();

    let graph_src = model_dir.join(format!("{model_base}_graph.json"));
    let rep_graph_src = model_dir.join(format!("{model_base}_rep_graph.json"));
    let clusters_src = find_unique_file(model_dir, "_clusters.csv")?;

    anyhow::ensure!(
        graph_src.exists(),
        "Missing full graph: {:?}",
        graph_src
    );
    anyhow::ensure!(
        rep_graph_src.exists(),
        "Missing representative graph: {:?}. Re-run fit-model to generate it.",
        rep_graph_src
    );

    std::fs::copy(&model_src, output.join("model.json"))
        .with_context(|| format!("Failed to copy model {:?}", model_src))?;
    std::fs::copy(&graph_src, output.join("network.json"))
        .with_context(|| format!("Failed to copy network {:?}", graph_src))?;
    std::fs::copy(&rep_graph_src, output.join("rep_network.json"))
        .with_context(|| format!("Failed to copy rep network {:?}", rep_graph_src))?;
    std::fs::copy(&clusters_src, output.join("clusters.csv"))
        .with_context(|| format!("Failed to copy clusters {:?}", clusters_src))?;

    // Count representatives from model JSON
    let model_json: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(&model_src)?)
            .with_context(|| format!("Failed to parse model JSON {:?}", model_src))?;
    let model_type = model_json["type"].as_str().unwrap_or("unknown");
    let n_reps = model_json["representatives"]
        .as_array()
        .map(|a| a.len())
        .unwrap_or(0);

    // Write manifest
    let manifest = json!({
        "poppunk_version": env!("CARGO_PKG_VERSION"),
        "bundle_version": 1,
        "created_from_db": args.db.to_string_lossy(),
        "created_from_model": args.model_dir.to_string_lossy(),
    });
    let f = std::fs::File::create(output.join("manifest.json"))
        .with_context(|| "Failed to create manifest.json")?;
    serde_json::to_writer_pretty(f, &manifest)?;

    info!(
        "Bundle created: {} representatives, model type {}",
        n_reps, model_type
    );

    Ok(())
}
