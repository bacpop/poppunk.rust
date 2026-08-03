//! Quality control for sketches and distance matrices.

use std::collections::{HashMap, HashSet};

use crate::distances::DistanceMatrix;

/// Parameters for QC operations.
#[derive(Debug, Clone)]
pub struct QcParams {
    /// Maximum proportion of ambiguous bases (N proportion)
    pub prop_n: f64,
    /// Absolute maximum count of ambiguous bases (overrides prop_n if set)
    pub upper_n: Option<usize>,
    /// Length range [min, max]; if None, sigma-based filtering is used
    pub length_range: Option<(usize, usize)>,
    /// Number of standard deviations for sigma-based length filtering
    pub length_sigma: f64,
    /// Maximum core distance
    pub max_pi_dist: f32,
    /// Maximum accessory distance
    pub max_a_dist: f32,
    /// Maximum proportion of zero-distance pairs
    pub prop_zero: f64,
    /// Sensitivity for autoDistFind
    pub x: f64,
    /// Resolution for autoDistFind
    pub r: f64,
}

impl Default for QcParams {
    fn default() -> Self {
        QcParams {
            prop_n: 0.1,
            upper_n: None,
            length_range: None,
            length_sigma: 5.0,
            max_pi_dist: 0.1,
            max_a_dist: 0.5,
            prop_zero: 0.05,
            x: 0.2,
            r: 50.0,
        }
    }
}

/// Filter samples by genome length and ambiguous base proportion.
///
/// * `info` — per-sample `(name, seq_length, non_acgt)` from [`crate::sketch::load_sketch_assembly_info`]
/// * `params` — QC parameters
///
/// Returns a map of failing sample names to failure reasons.
pub fn assembly_qc(
    info: &[(String, usize, usize)],
    params: &QcParams,
) -> HashMap<String, Vec<String>> {
    let mut failed: HashMap<String, Vec<String>> = HashMap::new();

    // ── Length filter ─────────────────────────────────────────────────────────
    if let Some((min_len, max_len)) = params.length_range {
        for (name, seq_len, _) in info {
            if *seq_len < min_len || *seq_len > max_len {
                failed.entry(name.clone()).or_default().push(format!(
                    "Sequence length {seq_len} outside [{min_len}, {max_len}]"
                ));
            }
        }
    } else {
        // Sigma-based: flag samples whose length deviates > length_sigma * std
        let lengths: Vec<f64> = info.iter().map(|(_, l, _)| *l as f64).collect();
        let n = lengths.len() as f64;
        if n > 1.0 {
            let mean = lengths.iter().sum::<f64>() / n;
            let variance = lengths.iter().map(|l| (l - mean).powi(2)).sum::<f64>() / (n - 1.0);
            let std_dev = variance.sqrt();
            let cutoff = params.length_sigma * std_dev;
            for (name, seq_len, _) in info {
                let dev = (*seq_len as f64 - mean).abs();
                if dev > cutoff {
                    failed.entry(name.clone()).or_default().push(format!(
                        "Sequence length {seq_len} deviates {:.1} > {:.1} * sigma ({:.1})",
                        dev, params.length_sigma, std_dev,
                    ));
                }
            }
        }
    }

    // ── Ambiguous base filter ─────────────────────────────────────────────────
    for (name, seq_len, non_acgt) in info {
        let fail = if let Some(upper) = params.upper_n {
            *non_acgt > upper
        } else if *seq_len > 0 {
            (*non_acgt as f64 / *seq_len as f64) > params.prop_n
        } else {
            false
        };
        if fail {
            failed.entry(name.clone()).or_default().push(format!(
                "Ambiguous bases {non_acgt} exceeds threshold (prop_n={:.3})",
                params.prop_n
            ));
        }
    }

    failed
}

/// Detect a distance threshold above which distances are outliers.
/// Port of autoDistFind from PopPUNK/qc.py.
///
/// Python algorithm:
///   n = L / r  (number of bins, default r=50)
///   step = n // 100  (1% of bins; when n<100, step=0 → no jump detection)
///   s = step - 1
///   y = 100 * step * x / n + 1
///   percentiles = np.linspace(100/n, 100, n)
///   Scan from 75th percentile: jump if pcs[i-s]*y < pcs[i+1]
///   Return min jump, or max value if no jump found.
pub fn auto_dist_find(dist_mat: &DistanceMatrix, params: &QcParams) -> (f32, f32) {
    let n_pairs = dist_mat.n_pairs();

    let max_pi = dist_mat
        .data
        .column(0)
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max);
    let max_a = dist_mat
        .data
        .column(1)
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max);

    let n_bins = (n_pairs as f64 / params.r) as usize;
    if n_bins < 2 {
        return (max_pi, max_a);
    }

    // When step=0 (n_bins < 100), y=1.0 → condition pcs[i]*1.0 < pcs[i+1] would
    // only fire on a strict increase, and with s=-1 the index wraps. Python behaviour
    // is effectively "return max" in this case, so we replicate that.
    let step = n_bins / 100; // integer division; 0 when n_bins < 100
    if step == 0 {
        return (max_pi, max_a);
    }
    let s = step - 1; // guaranteed >= 0
    let y = 100.0 * step as f64 * params.x / n_bins as f64 + 1.0;

    // np.linspace(100/n_bins, 100, n_bins): evenly-spaced percentile points
    let percentiles: Vec<f64> = (1..=n_bins)
        .map(|i| 100.0 * i as f64 / n_bins as f64)
        .collect();

    let mut pi_vals: Vec<f32> = dist_mat.data.column(0).iter().cloned().collect();
    let mut a_vals: Vec<f32> = dist_mat.data.column(1).iter().cloned().collect();
    pi_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    a_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // Approximate np.percentile via linear interpolation on sorted values
    let percentile_vals = |sorted: &[f32], pcts: &[f64]| -> Vec<f32> {
        let len = sorted.len();
        pcts.iter()
            .map(|&p| {
                let pos = (p / 100.0) * (len - 1) as f64;
                let lo = pos.floor() as usize;
                let hi = (lo + 1).min(len - 1);
                let frac = pos - lo as f64;
                sorted[lo] * (1.0 - frac as f32) + sorted[hi] * frac as f32
            })
            .collect()
    };

    let pi_pcs = percentile_vals(&pi_vals, &percentiles);
    let a_pcs = percentile_vals(&a_vals, &percentiles);

    let start_idx = (pi_pcs.len() as f64 * 0.75) as usize;

    // Return the first (minimum) jump found scanning upward from 75th percentile.
    // Matches Python's min(jumps) since pcs is sorted ascending.
    let find_jump = |pcs: &[f32]| -> f32 {
        for i in start_idx..(pcs.len().saturating_sub(1)) {
            let prev_idx = i.saturating_sub(s);
            if (pcs[prev_idx] as f64 * y) < pcs[i + 1] as f64 {
                return pcs[i];
            }
        }
        *pcs.last().unwrap()
    };

    (find_jump(&pi_pcs), find_jump(&a_pcs))
}

/// Filter distance matrix by maximum distance thresholds.
/// Returns (passing_names, failing_names_with_reasons).
pub fn dist_mat_qc(
    dist_mat: &DistanceMatrix,
    params: &QcParams,
) -> (Vec<String>, HashMap<String, Vec<String>>) {
    assert!(dist_mat.is_self, "dist_mat_qc only supports self matrices");
    let names = &dist_mat.ref_names;
    let n = names.len();

    // ── Zero-distance proportion filter ───────────────────────────────────────
    // Flag samples whose fraction of zero core-distance pairs exceeds prop_zero.
    let mut zero_count: Vec<usize> = vec![0usize; n];
    for (k, row) in dist_mat.data.outer_iter().enumerate() {
        if row[0] == 0.0 {
            let (i, j) = crate::distances::condensed_to_square(k, n);
            zero_count[i] += 1;
            zero_count[j] += 1;
        }
    }
    let mut pre_failed: HashSet<usize> = HashSet::new();
    if n > 1 && params.prop_zero < 1.0 {
        for (i, &zc) in zero_count.iter().enumerate() {
            if zc as f64 / (n - 1) as f64 >= params.prop_zero {
                pre_failed.insert(i);
            }
        }
    }

    // ── Core/accessory distance threshold filter ───────────────────────────────
    // Find edges that exceed thresholds (ignoring already-failed samples)
    let mut fail_count: HashMap<usize, usize> = HashMap::new();
    for (k, row) in dist_mat.data.outer_iter().enumerate() {
        if row[0] > params.max_pi_dist || row[1] > params.max_a_dist {
            let (i, j) = crate::distances::condensed_to_square(k, n);
            if !pre_failed.contains(&i) && !pre_failed.contains(&j) {
                *fail_count.entry(i).or_insert(0) += 1;
                *fail_count.entry(j).or_insert(0) += 1;
            }
        }
    }

    // Greedy removal: remove the sample with most bad edges
    let mut to_remove: HashSet<usize> = HashSet::new();
    let mut remaining_fail_count = fail_count.clone();

    loop {
        let worst = remaining_fail_count
            .iter()
            .filter(|(idx, &cnt)| !to_remove.contains(idx) && cnt > 0)
            .max_by_key(|(_, &cnt)| cnt);
        match worst {
            None => break,
            Some((&idx, _)) => {
                to_remove.insert(idx);
                for (k, row) in dist_mat.data.outer_iter().enumerate() {
                    if row[0] > params.max_pi_dist || row[1] > params.max_a_dist {
                        let (i, j) = crate::distances::condensed_to_square(k, n);
                        if i == idx || j == idx {
                            let other = if i == idx { j } else { i };
                            if let Some(cnt) = remaining_fail_count.get_mut(&other) {
                                *cnt = cnt.saturating_sub(1);
                            }
                        }
                    }
                }
                remaining_fail_count.insert(idx, 0);
            }
        }
    }

    let mut failed: HashMap<String, Vec<String>> = HashMap::new();
    for idx in &pre_failed {
        failed
            .entry(names[*idx].clone())
            .or_default()
            .push("Too many zero-distance pairs".to_string());
    }
    for idx in &to_remove {
        failed
            .entry(names[*idx].clone())
            .or_default()
            .push("Failed distance QC (too high)".to_string());
    }

    let all_removed: HashSet<usize> = pre_failed.union(&to_remove).copied().collect();
    let retained: Vec<String> = names
        .iter()
        .enumerate()
        .filter(|(i, _)| !all_removed.contains(i))
        .map(|(_, n)| n.clone())
        .collect();

    (retained, failed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distances::DistanceMatrix;
    use ndarray::{arr1, Array2};

    fn default_params() -> QcParams {
        QcParams::default()
    }

    // ── assembly_qc ──────────────────────────────────────────────────────────

    /// Sigma-based filtering requires enough normal samples so the outlier does not
    /// unduly inflate the variance (the "masking" effect).  We use 28 normal-length
    /// samples (~2.8 Mbp each, as in the real test dataset) plus one very short
    /// partial assembly (60 kbp), which is the same scenario as the integration test.
    #[test]
    fn test_assembly_qc_sigma_outlier() {
        let mut info: Vec<(String, usize, usize)> = (0..28)
            .map(|i| (format!("normal_{i}"), 2_800_000, 0))
            .collect();
        info.push(("partial".into(), 60_000, 0));

        let failed = assembly_qc(&info, &default_params());
        assert!(
            failed.contains_key("partial"),
            "partial not flagged by length QC"
        );
        for i in 0..28 {
            let name = format!("normal_{i}");
            assert!(!failed.contains_key(&name), "{name} incorrectly flagged");
        }
    }

    /// Explicit length-range filtering flags samples outside [min, max].
    #[test]
    fn test_assembly_qc_length_range() {
        let info = vec![
            ("ok".into(), 1_000_000, 0),
            ("short".into(), 500_000, 0),
            ("long".into(), 3_000_000, 0),
        ];
        let mut params = default_params();
        params.length_range = Some((700_000, 2_500_000));
        let failed = assembly_qc(&info, &params);
        assert!(!failed.contains_key("ok"), "ok incorrectly flagged");
        assert!(failed.contains_key("short"), "short not flagged");
        assert!(failed.contains_key("long"), "long not flagged");
    }

    /// Samples exceeding the ambiguous-base proportion threshold are flagged.
    #[test]
    fn test_assembly_qc_prop_n() {
        let info = vec![
            ("clean".into(), 1_000_000, 1_000),   // 0.001 — OK
            ("dirty".into(), 1_000_000, 200_000), // 0.200 — FAIL (threshold 0.1)
        ];
        let failed = assembly_qc(&info, &default_params());
        assert!(!failed.contains_key("clean"), "clean incorrectly flagged");
        assert!(failed.contains_key("dirty"), "dirty not flagged");
        let reasons = &failed["dirty"];
        assert!(
            reasons[0].contains("Ambiguous"),
            "unexpected reason: {}",
            reasons[0]
        );
    }

    /// A sample with both a length failure and a high-N failure accumulates both reasons.
    /// Use an explicit length range so the check is independent of sigma masking.
    #[test]
    fn test_assembly_qc_multiple_failures() {
        let info = vec![
            ("bad".into(), 100, 50),       // length=100 (too short) AND prop_n=0.5
            ("ok".into(), 1_000_000, 100), // fine on both counts
        ];
        let mut params = default_params();
        params.length_range = Some((500_000, 5_000_000));
        let failed = assembly_qc(&info, &params);
        assert!(failed.contains_key("bad"));
        let reasons = &failed["bad"];
        assert_eq!(
            reasons.len(),
            2,
            "expected 2 failure reasons, got {}: {:?}",
            reasons.len(),
            reasons
        );
        assert!(!failed.contains_key("ok"), "ok incorrectly flagged");
    }

    // ── dist_mat_qc ──────────────────────────────────────────────────────────

    /// A sample whose every pair exceeds max_pi_dist should be flagged and removed.
    #[test]
    fn test_dist_mat_qc_outlier_core_dist() {
        // 3 samples: A, B, C.
        // A has very high core distances to B and C; B-C pair is fine.
        // Pairs: AB(k=0)=[0.4,0.1], AC(k=1)=[0.4,0.1], BC(k=2)=[0.01,0.01]
        // Default max_pi_dist = 0.1 → A fails
        let mut data = Array2::<f32>::zeros((3, 2));
        data.row_mut(0).assign(&arr1(&[0.4_f32, 0.1])); // A-B
        data.row_mut(1).assign(&arr1(&[0.4_f32, 0.1])); // A-C
        data.row_mut(2).assign(&arr1(&[0.01_f32, 0.01])); // B-C
        let dm = DistanceMatrix::new(data, vec!["A".into(), "B".into(), "C".into()], vec![], true);
        let (retained, failed) = dist_mat_qc(&dm, &default_params());
        assert!(failed.contains_key("A"), "A not flagged");
        assert!(!failed.contains_key("B"), "B incorrectly flagged");
        assert!(!failed.contains_key("C"), "C incorrectly flagged");
        assert_eq!(retained.len(), 2);
    }
}
