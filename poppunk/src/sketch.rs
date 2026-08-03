//! Sketching and distance computation via sketchlib.rust.

use anyhow::{bail, Context, Result};
use ndarray::Array2;
use std::path::PathBuf;

use sketchlib::distances::distance_matrix::DistType;
use sketchlib::distances::{cross_dists_all, self_dists_all};
use sketchlib::hashing::HashType;
use sketchlib::io::InputFastx;
use sketchlib::sketch::multisketch::MultiSketch;
use sketchlib::sketch::sketch_files;

use crate::distances::DistanceMatrix;

/// Take ownership of a CoreAcc distance buffer and expose it as a two-column
/// ndarray without copying the distance values.
pub(crate) fn take_core_acc_data(
    sk_dists: &mut sketchlib::distances::distance_matrix::DistanceMatrix<'_>,
    n_pairs: usize,
) -> Result<Array2<f32>> {
    let raw = std::mem::take(sk_dists.dists_mut());
    if raw.len() != n_pairs * 2 {
        bail!("Expected {} CoreAcc values, got {}", n_pairs * 2, raw.len());
    }
    Ok(Array2::from_shape_vec((n_pairs, 2), raw)?)
}

/// Reject sketch databases written before sketchlib 0.4, whose on-disk format
/// is incompatible with newly-created databases.
pub(crate) fn reject_legacy_database(ms: MultiSketch, prefix: &str) -> Result<MultiSketch> {
    if ms.is_legacy_format() {
        bail!(
            "Sketch database {prefix} uses a pre-v0.4 format; re-sketch it with the current PopPUNK version"
        );
    }
    Ok(ms)
}

/// Sketch genomes and compute all-vs-all pairwise (core, accessory) distances.
///
/// Writes `<output_prefix>.skm` and `<output_prefix>.skd` sketch files.
/// Returns a [`DistanceMatrix`] in condensed upper-triangle form.
///
/// `k_vals` must have at least two values for core/accessory regression.
/// `sketch_size` is rounded up to the nearest multiple of 64.
pub fn sketch_and_dist(
    entries: &[(String, Vec<PathBuf>)],
    output_prefix: &str,
    k_vals: &[usize],
    sketch_size: usize,
) -> Result<DistanceMatrix> {
    if k_vals.len() < 2 {
        bail!("At least two k-mer lengths required for core/accessory distances");
    }

    let input_files: Vec<InputFastx> = entries
        .iter()
        .map(|(name, paths)| {
            (
                name.clone(),
                paths
                    .iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect(),
            )
        })
        .collect();

    // sketch_size must be a multiple of 64
    let sketch_size64 = sketch_size as u64;
    let sketch_size64 = sketch_size64.div_ceil(64) * 64;

    log::info!(
        "Sketching {} samples with k={:?}, sketch_size={}",
        entries.len(),
        k_vals,
        sketch_size64
    );

    let mut sketches = sketch_files(
        output_prefix,
        &input_files,
        false, // concat_fasta
        k_vals,
        sketch_size64,
        &HashType::DNA,
        true, // rc (reverse complement)
        0u16, // min_count (0 for assemblies)
        0u8,  // min_qual
        true, // quiet — suppress progress bars
    );

    let n = sketches.len();
    log::info!("Sketched {n} samples");
    if n < 2 {
        bail!("Need at least 2 samples to compute distances, got {n}");
    }

    // Build MultiSketch and save .skm (sketch_files already wrote .skd)
    log::info!("Saving sketch metadata");
    let mut ms = MultiSketch::new(&mut sketches, sketch_size64, k_vals, HashType::DNA);
    ms.save_metadata(output_prefix)
        .with_context(|| format!("Failed to save sketch metadata to {output_prefix}.skm"))?;

    // Load hash data from .skd back into memory — MultiSketch::new() leaves sketch_bins empty
    log::info!("Loading sketch data for distance computation");
    ms.read_sketch_data(output_prefix);

    // Collect sample names in database order
    let ref_names: Vec<String> = (0..n).map(|i| ms.get_sample_name(i).to_string()).collect();

    let n_pairs = n * (n - 1) / 2;
    log::info!("Computing {n_pairs} pairwise distances");

    let mut sk_dists = self_dists_all(&ms, n, DistType::CoreAcc, true, None, 0.0);
    let data = take_core_acc_data(&mut sk_dists, n_pairs)?;

    log::info!("Distance computation complete");
    Ok(DistanceMatrix::new(data, ref_names, vec![], true))
}

/// Sketch query genomes and compute query×reference distances.
///
/// Loads the reference sketch database from `ref_prefix.skm`/`.skd`.
/// Writes query sketches to `query_output_prefix.skm`/`.skd`.
///
/// Returns a [`DistanceMatrix`] in ref-outer, query-inner flat order
/// (row k corresponds to ref `k / n_query`, query `k % n_query`),
/// matching sketchlib's native ordering.
pub fn query_dists(
    query_entries: &[(String, Vec<PathBuf>)],
    ref_prefix: &str,
    query_output_prefix: &str,
    k_vals: &[usize],
    sketch_size: usize,
) -> Result<DistanceMatrix> {
    // Load reference sketches
    let ref_ms = reject_legacy_database(
        MultiSketch::load(ref_prefix)
            .with_context(|| format!("Failed to load ref sketch database from {ref_prefix}"))?,
        ref_prefix,
    )?;
    let n_ref = ref_ms.number_samples_loaded();
    let ref_names: Vec<String> = (0..n_ref)
        .map(|i| ref_ms.get_sample_name(i).to_string())
        .collect();

    // Sketch queries
    let sketch_size64 = (sketch_size as u64).div_ceil(64) * 64;
    let input_files: Vec<InputFastx> = query_entries
        .iter()
        .map(|(name, paths)| {
            (
                name.clone(),
                paths
                    .iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect(),
            )
        })
        .collect();

    log::info!("Sketching {} query samples", query_entries.len());
    let mut q_sketches = sketch_files(
        query_output_prefix,
        &input_files,
        false,
        k_vals,
        sketch_size64,
        &HashType::DNA,
        true,
        0u16,
        0u8,
        false,
    );

    let n_query = q_sketches.len();
    let query_ms = MultiSketch::new(&mut q_sketches, sketch_size64, k_vals, HashType::DNA);
    query_ms
        .save_metadata(query_output_prefix)
        .with_context(|| {
            format!("Failed to save query sketch metadata to {query_output_prefix}.skm")
        })?;
    // Reload the saved pair so the constructor path is identical to reference databases.
    let query_ms = reject_legacy_database(
        MultiSketch::load(query_output_prefix).with_context(|| {
            format!("Failed to load query sketch database from {query_output_prefix}")
        })?,
        query_output_prefix,
    )?;

    let query_names: Vec<String> = (0..n_query)
        .map(|i| query_ms.get_sample_name(i).to_string())
        .collect();

    let n_pairs = n_ref * n_query;
    log::info!("Computing {n_pairs} query×ref distances");

    let mut sk_dists = cross_dists_all(
        &ref_ms,
        &query_ms,
        n_ref,
        n_query,
        DistType::CoreAcc,
        false,
        None,
        None,
        0.0,
    );

    // Keep sketchlib's ref-outer, query-inner ordering so the distance buffer
    // can be transferred into ndarray without a full-matrix reorder.
    let data = take_core_acc_data(&mut sk_dists, n_pairs)?;

    Ok(DistanceMatrix::new(data, ref_names, query_names, false))
}

/// Load an existing sketch database and return the genome names in order.
pub fn load_sketch_names(prefix: &str) -> Result<Vec<String>> {
    let ms = reject_legacy_database(
        MultiSketch::load_metadata(prefix)
            .with_context(|| format!("Failed to load sketch metadata from {prefix}.skm"))?,
        prefix,
    )?;
    let n = ms.number_samples_loaded();
    Ok((0..n).map(|i| ms.get_sample_name(i).to_string()).collect())
}

/// Load per-sample assembly metadata (name, seq_length, non_acgt) from a sketch database.
pub fn load_sketch_assembly_info(prefix: &str) -> Result<Vec<(String, usize, usize)>> {
    let ms = reject_legacy_database(
        MultiSketch::load_metadata(prefix)
            .with_context(|| format!("Failed to load sketch metadata from {prefix}.skm"))?,
        prefix,
    )?;
    Ok(ms
        .sketch_metadata()
        .iter()
        .map(|sketch| {
            (
                sketch.name().to_string(),
                sketch.seq_length,
                sketch.non_acgt,
            )
        })
        .collect())
}

/// Load sketch database params (k-mer lengths, sketch size) for compatibility checks.
pub fn load_sketch_params(prefix: &str) -> Result<(Vec<usize>, u64)> {
    let ms = reject_legacy_database(
        MultiSketch::load_metadata(prefix)
            .with_context(|| format!("Failed to load sketch metadata from {prefix}.skm"))?,
        prefix,
    )?;
    Ok((ms.kmer_lengths().to_vec(), ms.sketch_size))
}
