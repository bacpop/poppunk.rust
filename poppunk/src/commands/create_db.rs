use anyhow::{anyhow, bail, Context, Result};
use log::info;

use crate::io::rfile::parse_rfile;
use crate::sketch::sketch_and_dist;

use crate::cli::CreateDbArgs;

pub fn run(args: CreateDbArgs) -> Result<()> {
    info!("Creating database: {:?}", args.output);

    // Check overwrite
    if args.output.exists() && !args.overwrite {
        bail!(
            "Output {:?} already exists. Use --overwrite to replace it.",
            args.output
        );
    }

    // Parse s-file
    let entries = parse_rfile(&args.s_files)
        .with_context(|| format!("Failed to parse s-file: {:?}", args.s_files))?;
    info!("Found {} samples in r-file", entries.len());

    if entries.is_empty() {
        bail!("No samples found in s-file {:?}", args.s_files);
    }

    // Build k-mer range
    let k_vals: Vec<usize> = (args.min_k..=args.max_k).step_by(args.k_step).collect();
    if k_vals.len() < 2 {
        bail!(
            "Need at least 2 k-mer lengths for core/accessory distances. \
             Got {} with --min-k {} --max-k {} --k-step {}",
            k_vals.len(),
            args.min_k,
            args.max_k,
            args.k_step
        );
    }
    info!("k-mer lengths: {:?}", k_vals);

    // Ensure output directory exists
    std::fs::create_dir_all(&args.output)
        .with_context(|| format!("Cannot create output directory: {:?}", args.output))?;

    // output_prefix = <output_dir>/<output_dir_name>
    let out_name = args
        .output
        .file_name()
        .ok_or_else(|| anyhow!("Output path has no file name: {:?}", args.output))?
        .to_string_lossy();
    let sketch_prefix = args
        .output
        .join(out_name.as_ref())
        .to_string_lossy()
        .into_owned();

    // Set rayon thread count (+1 for the writer thread used by sketch_files)
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads + 1)
        .build_global()
        .ok(); // ignore error if already set

    // Sketch and compute distances
    let dist_mat = sketch_and_dist(&entries, &sketch_prefix, &k_vals, args.sketch_size)
        .with_context(|| "Sketching or distance computation failed")?;

    info!(
        "Computed {} distances for {} samples",
        dist_mat.n_pairs(),
        dist_mat.n_refs()
    );

    // Write distance matrix
    dist_mat
        .write(&std::path::PathBuf::from(&sketch_prefix))
        .with_context(|| "Failed to write distance matrix")?;

    info!("Database created: {sketch_prefix}.skm / .skd  and  {sketch_prefix}.dists/");

    if !args.no_plot {
        let title = format!("Distance distribution ({})", out_name);
        crate::plot::plot_scatter(
            &dist_mat,
            &std::path::PathBuf::from(&sketch_prefix),
            &title,
            &args.python_path,
        );
    }

    Ok(())
}
