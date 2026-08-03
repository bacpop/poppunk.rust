use anyhow::{Context, Result};
use log::info;
use std::collections::HashSet;

use crate::distances::DistanceMatrix;
use crate::qc::{assembly_qc, auto_dist_find, dist_mat_qc, QcParams};
use crate::sketch::load_sketch_assembly_info;

use crate::cli::QcDbArgs;

pub fn run(args: QcDbArgs) -> Result<()> {
    let ref_db = &args.ref_db;
    let output = args.output.as_ref().unwrap_or(ref_db);
    info!("Running QC on database: {:?}", ref_db);

    // Build DB prefix
    let db_name = ref_db.join(ref_db.file_name().unwrap_or_default());
    let db_prefix = db_name.to_string_lossy().into_owned();

    // Build QC params
    let length_range = args.length_range.as_ref().map(|v| (v[0], v[1]));
    let mut params = QcParams {
        prop_n: args.prop_n,
        upper_n: args.upper_n,
        length_range,
        length_sigma: args.length_sigma,
        max_pi_dist: args.max_pi_dist,
        max_a_dist: args.max_a_dist,
        prop_zero: args.max_zero_dist,
        ..Default::default()
    };

    // ── Assembly QC (length + N-proportion) ───────────────────────────────────
    let asm_info = load_sketch_assembly_info(&db_prefix)
        .with_context(|| format!("Failed to read sketch metadata from {db_prefix}.skm"))?;
    info!("Running assembly QC on {} samples", asm_info.len());
    info!(
        "Using proportion cutoff for ambiguous bases: {}",
        params.prop_n
    );
    if let Some((lo, hi)) = params.length_range {
        info!("Using explicit length range: [{lo}, {hi}]");
    } else {
        info!(
            "Using standard deviation for length cutoff: {}",
            params.length_sigma
        );
    }
    let mut failed = assembly_qc(&asm_info, &params);
    if !failed.is_empty() {
        info!("{} samples failed assembly QC", failed.len());
    }

    // ── Handle --remove-samples ───────────────────────────────────────────────
    if let Some(remove_file) = &args.remove_samples {
        let content = std::fs::read_to_string(remove_file)
            .with_context(|| format!("Cannot read remove-samples file: {:?}", remove_file))?;
        let mut n_added = 0usize;
        for line in content.lines() {
            let s = line.trim();
            if !s.is_empty() {
                failed
                    .entry(s.to_string())
                    .or_default()
                    .push("User-specified removal".to_string());
                n_added += 1;
            }
        }
        info!("Adding {n_added} user-specified samples to removal list");
    }

    // ── Load distance matrix ──────────────────────────────────────────────────
    let dist_mat = DistanceMatrix::read(&db_name)
        .with_context(|| format!("Failed to read distance matrix from {:?}", db_name))?;

    // Prune assembly failures out of the distance matrix before distance QC
    // so that bad assemblies don't pollute the distance thresholds.
    let pre_pruned = if !failed.is_empty() {
        let asm_remove: HashSet<String> = failed.keys().cloned().collect();
        dist_mat.prune(&asm_remove)
    } else {
        dist_mat.prune(&HashSet::new())
    };

    // ── Auto-detect distance thresholds if requested ──────────────────────────
    if let Some(ref auto_mode) = args.auto_max_dists {
        let (max_pi, max_a) = auto_dist_find(&pre_pruned, &params);
        match auto_mode.as_str() {
            "core" => params.max_pi_dist = max_pi,
            "accessory" => params.max_a_dist = max_a,
            "both" => {
                params.max_pi_dist = max_pi;
                params.max_a_dist = max_a;
            }
            _ => {}
        }
        info!(
            "Auto-detected thresholds: core={:.4}, accessory={:.4}",
            params.max_pi_dist, params.max_a_dist
        );
    }
    info!(
        "Using cutoff for core distances: {}",
        params.max_pi_dist
    );
    info!(
        "Using cutoff for accessory distances: {}",
        params.max_a_dist
    );

    // ── Distance QC ───────────────────────────────────────────────────────────
    let (_retained_after_dist, dist_failed) = dist_mat_qc(&pre_pruned, &params);
    for (name, reasons) in dist_failed {
        failed.entry(name).or_default().extend(reasons);
    }

    let n_total = asm_info.len();
    let n_fail = failed.len();
    info!(
        "{} samples failed QC, {} retained",
        n_fail,
        n_total - n_fail
    );

    // ── Prune full distance matrix and write output ───────────────────────────
    let remove_names: HashSet<String> = failed.keys().cloned().collect();
    let pruned = dist_mat.prune(&remove_names);

    let out_prefix = output.join(output.file_name().unwrap_or_default());
    std::fs::create_dir_all(output)?;
    pruned.write(&out_prefix)?;
    info!("Pruned distance matrix written to {:?}", out_prefix);

    // ── Write fail report ─────────────────────────────────────────────────────
    if !failed.is_empty() {
        let fail_path = out_prefix.parent().unwrap().join("qc_fail.csv");
        let mut wtr = csv::Writer::from_path(&fail_path)?;
        wtr.write_record(["Sample", "Reason"])?;
        let mut sorted: Vec<(&String, &Vec<String>)> = failed.iter().collect();
        sorted.sort_by_key(|(n, _)| n.as_str());
        for (name, reasons) in sorted {
            wtr.write_record([name.as_str(), &reasons.join("; ")])?;
        }
        wtr.flush()?;
        info!("QC failure report written to {:?}", fail_path);
    }

    Ok(())
}
