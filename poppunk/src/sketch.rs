//! Sketching and distance computation via sketchlib.rust.

use anyhow::{Context, Result};
use ndarray::Array2;
use std::path::PathBuf;

use sketchlib::distances::distance_matrix::DistType;
use sketchlib::distances::{self_dists_all, self_query_dists_all};
use sketchlib::hashing::HashType;
use sketchlib::io::InputFastx;
use sketchlib::sketch::multisketch::MultiSketch;
use sketchlib::sketch::sketch_files;

use crate::distances::DistanceMatrix;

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
        anyhow::bail!("At least two k-mer lengths required for core/accessory distances");
    }

    let input_files: Vec<InputFastx> = entries
        .iter()
        .map(|(name, paths)| {
            (
                name.clone(),
                paths.iter().map(|p| p.to_string_lossy().into_owned()).collect(),
            )
        })
        .collect();

    // sketch_size must be a multiple of 64
    let sketch_size64 = sketch_size as u64;
    let sketch_size64 = sketch_size64.div_ceil(64) * 64;

    eprintln!(
        "[poppunk] Sketching {} samples with k={:?}, sketch_size={}",
        entries.len(),
        k_vals,
        sketch_size64
    );

    let mut sketches = sketch_files(
        output_prefix,
        &input_files,
        false,       // concat_fasta
        k_vals,
        sketch_size64,
        &HashType::DNA,
        true,        // rc (reverse complement)
        0u16,        // min_count (0 for assemblies)
        0u8,         // min_qual
        true,        // quiet — suppress progress bars
    );

    let n = sketches.len();
    eprintln!("[poppunk] Sketched {n} samples");
    if n < 2 {
        anyhow::bail!("Need at least 2 samples to compute distances, got {n}");
    }

    // Build MultiSketch and save .skm (sketch_files already wrote .skd)
    eprintln!("[poppunk] Saving sketch metadata");
    let mut ms = MultiSketch::new(&mut sketches, sketch_size64, k_vals, HashType::DNA);
    ms.save_metadata(output_prefix)
        .with_context(|| format!("Failed to save sketch metadata to {output_prefix}.skm"))?;

    // Load hash data from .skd back into memory — MultiSketch::new() leaves sketch_bins empty
    eprintln!("[poppunk] Loading sketch data for distance computation");
    ms.read_sketch_data(output_prefix);

    // Collect sample names in database order
    let ref_names: Vec<String> = (0..n)
        .map(|i| ms.get_sample_name(i).to_string())
        .collect();

    let n_pairs = n * (n - 1) / 2;
    eprintln!("[poppunk] Computing {n_pairs} pairwise distances");

    let mut sk_dists = self_dists_all(&ms, n, DistType::CoreAcc, true, None, 0.0);

    // Extract interleaved CoreAcc distances into Array2<f32> (n_pairs, 2).
    // sketchlib stores [core_0, acc_0, core_1, acc_1, ...] interleaved.
    let raw = sk_dists.dists_mut();
    eprintln!("[poppunk] Extracting {} distance pairs (vec len={})", n_pairs, raw.len());
    debug_assert_eq!(
        raw.len(),
        2 * n_pairs,
        "Expected 2*n_pairs={} floats, got {}",
        2 * n_pairs,
        raw.len()
    );
    let mut data = Array2::<f32>::zeros((n_pairs, 2));
    for k in 0..n_pairs {
        data[[k, 0]] = raw[2 * k];     // core
        data[[k, 1]] = raw[2 * k + 1]; // accessory
    }

    eprintln!("[poppunk] Distance computation complete");
    Ok(DistanceMatrix::new(data, ref_names, vec![], true))
}

/// Sketch query genomes and compute query×reference distances.
///
/// Loads the reference sketch database from `ref_prefix.skm`/`.skd`.
/// Writes query sketches to `query_output_prefix.skm`/`.skd`.
///
/// Returns a [`DistanceMatrix`] in query-outer, ref-inner flat order
/// (row k corresponds to query `k / n_ref`, ref `k % n_ref`),
/// which is the order expected by [`crate::boundary::generate_tuples`].
pub fn query_dists(
    query_entries: &[(String, Vec<PathBuf>)],
    ref_prefix: &str,
    query_output_prefix: &str,
    k_vals: &[usize],
    sketch_size: usize,
) -> Result<DistanceMatrix> {
    // Load reference sketches
    let mut ref_ms = MultiSketch::load_metadata(ref_prefix)
        .with_context(|| format!("Failed to load ref sketch metadata from {ref_prefix}.skm"))?;
    ref_ms.read_sketch_data(ref_prefix);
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
                paths.iter().map(|p| p.to_string_lossy().into_owned()).collect(),
            )
        })
        .collect();

    eprintln!("Sketching {} query samples", query_entries.len());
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
    let mut query_ms = MultiSketch::new(&mut q_sketches, sketch_size64, k_vals, HashType::DNA);
    query_ms
        .save_metadata(query_output_prefix)
        .with_context(|| format!("Failed to save query sketch metadata to {query_output_prefix}.skm"))?;
    // MultiSketch::new() leaves sketch_bins empty — load hash data from the .skd file
    query_ms.read_sketch_data(query_output_prefix);

    let query_names: Vec<String> = (0..n_query)
        .map(|i| query_ms.get_sample_name(i).to_string())
        .collect();

    let n_pairs = n_ref * n_query;
    eprintln!("Computing {n_pairs} query×ref distances");

    let mut sk_dists =
        self_query_dists_all(&ref_ms, &query_ms, n_ref, n_query, DistType::CoreAcc, false, None, 0.0);

    // sketchlib stores query×ref distances in ref-outer order:
    //   src_k = ref_idx * n_query + query_idx
    // Our convention (matching boundary.rs generate_tuples) is query-outer:
    //   dst_k = query_idx * n_ref + ref_idx
    // Transpose accordingly.
    let raw = sk_dists.dists_mut();
    debug_assert_eq!(raw.len(), 2 * n_pairs);
    let mut data = Array2::<f32>::zeros((n_pairs, 2));
    for ref_idx in 0..n_ref {
        for query_idx in 0..n_query {
            let src_k = ref_idx * n_query + query_idx; // sketchlib order
            let dst_k = query_idx * n_ref + ref_idx;   // our query-outer order
            data[[dst_k, 0]] = raw[2 * src_k];
            data[[dst_k, 1]] = raw[2 * src_k + 1];
        }
    }

    Ok(DistanceMatrix::new(data, ref_names, query_names, false))
}

/// Load an existing sketch database and return the genome names in order.
pub fn load_sketch_names(prefix: &str) -> Result<Vec<String>> {
    let ms = MultiSketch::load_metadata(prefix)
        .with_context(|| format!("Failed to load sketch metadata from {prefix}.skm"))?;
    let n = ms.number_samples_loaded();
    Ok((0..n).map(|i| ms.get_sample_name(i).to_string()).collect())
}

/// Load per-sample assembly metadata (name, seq_length, non_acgt) from a sketch database.
///
/// Accesses private fields via `MultiSketch::Display`, which outputs TSV with columns:
/// `Name  Seq_length  [A,C,G,T]  non_acgt  reads  single_strand  densified`
pub fn load_sketch_assembly_info(prefix: &str) -> Result<Vec<(String, usize, usize)>> {
    let ms = MultiSketch::load_metadata(prefix)
        .with_context(|| format!("Failed to load sketch metadata from {prefix}.skm"))?;
    let display = format!("{ms}");
    let mut result = Vec::new();
    for line in display.lines().skip(1) {
        // format: name \t seq_length \t [A, C, G, T] \t non_acgt \t ...
        let parts: Vec<&str> = line.splitn(5, '\t').collect();
        if parts.len() < 4 {
            continue;
        }
        let name = parts[0].to_string();
        let seq_length: usize = parts[1].parse().with_context(|| {
            format!("Cannot parse seq_length '{}' for sample '{name}'", parts[1])
        })?;
        let non_acgt: usize = parts[3].parse().with_context(|| {
            format!("Cannot parse non_acgt '{}' for sample '{name}'", parts[3])
        })?;
        result.push((name, seq_length, non_acgt));
    }
    Ok(result)
}

/// Load sketch database params (k-mer lengths, sketch size) for compatibility checks.
pub fn load_sketch_params(prefix: &str) -> Result<(Vec<usize>, u64)> {
    let ms = MultiSketch::load_metadata(prefix)
        .with_context(|| format!("Failed to load sketch metadata from {prefix}.skm"))?;
    Ok((ms.kmer_lengths().to_vec(), ms.sketch_size))
}
