//! Boundary refinement algorithms for `poppunk refine-model`.
//!
//! The key idea: given a fitted model (threshold or DBSCAN) and the full distance
//! matrix, optimise the cluster-boundary position by maximising a network score
//! (transitivity × density) via:
//!
//! * **1D search** (`--indiv-refine both|core|accessory`): 40-point grid along the
//!   line from the within-strain centroid to the between-strain centroid, then
//!   golden-section local refinement around the best grid point.
//! * **2D grid** (`--indiv-refine unconstrained`): 20×20 exhaustive search over
//!   the (core, accessory) threshold plane.
//!
//! The 1D search uses an incremental-sort approach for efficiency: crossing offsets
//! are computed once (parallel), sorted once, then the grid walk only adds newly-
//! entering edges at each step.

use anyhow::Result;
use petgraph::graph::NodeIndex;
use rayon::prelude::*;

use crate::boundary::assign_threshold;
use crate::distances::{condensed_to_square, DistanceMatrix};
use crate::network::{network_score, GenomeGraph};

// ── Geometry helpers ─────────────────────────────────────────────────────────

/// Arc-length parameterisation: point at distance `s` from `mean0` toward `mean1`.
pub fn transform_line(s: f64, mean0: [f64; 2], mean1: [f64; 2]) -> [f64; 2] {
    let dx = mean1[0] - mean0[0];
    let dy = mean1[1] - mean0[1];
    let total = (dx * dx + dy * dy).sqrt();
    if total == 0.0 {
        return mean0;
    }
    let ux = dx / total;
    let uy = dy / total;
    [mean0[0] + s * ux, mean0[1] + s * uy]
}

/// Convert an intercept point on the search line + boundary gradient to the
/// (x_max, y_max) axis intercepts of the triangle boundary.
///
/// The boundary line passes through `intercept` perpendicular to the search
/// direction.  `gradient = dy/dx` of the search line (mean0 → mean1).
///
/// ```text
/// x_max = intercept[0] + intercept[1] * gradient
/// y_max = intercept[1] + intercept[0] / gradient
/// ```
pub fn decision_boundary(intercept: [f64; 2], gradient: f64) -> (f64, f64) {
    let x_max = intercept[0] + intercept[1] * gradient;
    let y_max = intercept[1] + intercept[0] / gradient;
    (x_max, y_max)
}

/// Compute empirical within-strain and between-strain centroids from pair labels.
///
/// Returns `(mean0, mean1)` where:
/// * `mean0 = [core, acc]` of within-strain pairs (label == within_label)
/// * `mean1 = [core, acc]` of between-strain pairs
///
/// Defaults: `mean0 = [0,0]`, `mean1 = [1,1]` if the respective group is empty.
pub fn compute_boundary_means(
    dist_mat: &DistanceMatrix,
    assignments: &[i8],
    within_label: i8,
) -> ([f64; 2], [f64; 2]) {
    let mut within_sum = [0.0f64; 2];
    let mut between_sum = [0.0f64; 2];
    let mut within_count = 0usize;
    let mut between_count = 0usize;

    for (k, &label) in assignments.iter().enumerate() {
        let row = dist_mat.data.row(k);
        let core = row[0] as f64;
        let acc = row[1] as f64;
        if label == within_label {
            within_sum[0] += core;
            within_sum[1] += acc;
            within_count += 1;
        } else {
            between_sum[0] += core;
            between_sum[1] += acc;
            between_count += 1;
        }
    }

    let mean0 = if within_count > 0 {
        [
            within_sum[0] / within_count as f64,
            within_sum[1] / within_count as f64,
        ]
    } else {
        [0.0, 0.0]
    };
    let mean1 = if between_count > 0 {
        [
            between_sum[0] / between_count as f64,
            between_sum[1] / between_count as f64,
        ]
    } else {
        [1.0, 1.0]
    };

    (mean0, mean1)
}

// ── Internal graph-building helpers ─────────────────────────────────────────

/// Build an empty graph with `n` anonymous nodes (names not needed for scoring).
fn build_empty_graph_n(n: usize) -> GenomeGraph {
    let mut g = GenomeGraph::new_undirected();
    for _ in 0..n {
        g.add_node(String::new());
    }
    g
}

/// Compute (x_max, y_max) for boundary parameter `s` along the search line.
fn s_to_boundary(
    s: f64,
    mean0: [f64; 2],
    ux: f64,
    uy: f64,
    gradient: f64,
    slope: i32,
) -> (f64, f64) {
    let intercept = [mean0[0] + s * ux, mean0[1] + s * uy];
    match slope {
        0 => (intercept[0], 0.0),
        1 => (0.0, intercept[1]),
        2 => decision_boundary(intercept, gradient),
        _ => panic!("Unknown slope: {slope}"),
    }
}

/// Rebuild the full graph for a specific boundary (for golden-section search).
fn build_graph_for_boundary(
    dist_mat: &DistanceMatrix,
    n: usize,
    x_max: f32,
    y_max: f32,
    slope: i32,
) -> GenomeGraph {
    let assignments = assign_threshold(&dist_mat.data, slope, x_max, y_max, 1);
    let mut graph = build_empty_graph_n(n);
    let nodes: Vec<NodeIndex> = graph.node_indices().collect();
    for (k, &label) in assignments.iter().enumerate() {
        if label < 0.0 {
            // within-strain
            let (i, j) = condensed_to_square(k, n);
            graph.add_edge(nodes[i], nodes[j], 0.0);
        }
    }
    graph
}

// ── Crossing-offset computation ──────────────────────────────────────────────

/// For `slope=2`: solve the quadratic f(s) = 0 for the s at which pair (core, acc)
/// enters the within-strain region (transitions from between → within).
///
/// Returns:
/// * `f64::NEG_INFINITY`  — pair is within at s=0 (always within)
/// * `f64::INFINITY`      — pair never enters the within region
/// * finite value          — s at which the pair enters
#[inline]
fn s_cross_slope2(
    core: f64,
    acc: f64,
    mean0: [f64; 2],
    ux: f64,
    uy: f64,
    gradient: f64,
) -> f64 {
    // x_max(s) = Cx + s*Dx,  y_max(s) = Cy + s*Dy
    let g = gradient;
    let cx = mean0[0] + mean0[1] * g;
    let cy = mean0[1] + mean0[0] / g;
    let dx = ux + uy * g;
    let dy = uy + ux / g;

    // f(s) = acc*x_max(s) + core*y_max(s) - x_max(s)*y_max(s)
    //      = -Dx*Dy * s²  +  (acc*Dx + core*Dy - Cx*Dy - Dx*Cy) * s
    //        + (acc*Cx + core*Cy - Cx*Cy)
    let c_val = acc * cx + core * cy - cx * cy;

    if c_val <= 0.0 {
        // f(0) ≤ 0  → within at s=0 (always within for downward parabola)
        return f64::NEG_INFINITY;
    }

    let dx_dy = dx * dy;
    if dx_dy <= 0.0 {
        // Degenerate geometry — skip this pair
        return f64::INFINITY;
    }

    let b_val = acc * dx + core * dy - cx * dy - dx * cy;
    // disc = B² - 4*A*C  where A = -Dx*Dy
    //      = B² + 4*Dx*Dy*C
    let disc = b_val * b_val + 4.0 * dx_dy * c_val;
    if disc < 0.0 {
        return f64::INFINITY;
    }

    // Larger root (pair transitions from + to -):
    // s_cross = (B + sqrt(disc)) / (2*Dx*Dy)
    (b_val + disc.sqrt()) / (2.0 * dx_dy)
}

/// Compute the parameter value at which each pair crosses the boundary.
///
/// Pairs that are already within at `s=0` get `NEG_INFINITY`;
/// pairs that never enter get `INFINITY`.
fn compute_crossing_offsets(
    dist_mat: &DistanceMatrix,
    mean0: [f64; 2],
    ux: f64,
    uy: f64,
    gradient: f64,
    slope: i32,
) -> Vec<(f64, usize)> {
    let n_pairs = dist_mat.n_pairs();
    (0..n_pairs)
        .into_par_iter()
        .map(|k| {
            let row = dist_mat.data.row(k);
            let core = row[0] as f64;
            let acc = row[1] as f64;
            let s = match slope {
                0 => {
                    // x_max(s) = mean0[0] + s*ux; within when core ≤ x_max(s)
                    if ux <= 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        (core - mean0[0]) / ux
                    }
                }
                1 => {
                    // y_max(s) = mean0[1] + s*uy; within when acc ≤ y_max(s)
                    if uy <= 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        (acc - mean0[1]) / uy
                    }
                }
                2 => s_cross_slope2(core, acc, mean0, ux, uy, gradient),
                _ => panic!("Unknown slope: {slope}"),
            };
            (s, k)
        })
        .collect()
}

// ── Golden-section search ────────────────────────────────────────────────────

/// Minimise `f` on `[a, b]` to tolerance `tol` using golden-section search.
fn golden_section_search<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, tol: f64) -> f64 {
    let phi = (5.0_f64.sqrt() - 1.0) / 2.0; // ≈ 0.618
    let mut a = a;
    let mut b = b;
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = f(c);
    let mut fd = f(d);
    while (b - a).abs() > tol {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = f(d);
        }
    }
    (a + b) / 2.0
}

// ── 1-D refinement ───────────────────────────────────────────────────────────

/// 1D incremental search (40-point grid) then golden-section local refinement.
///
/// Searches along the line from `mean0` (within-strain centroid) to `mean1`
/// (between-strain centroid).
///
/// Returns `(x_max, y_max, best_score)`.
pub fn threshold_iterate_1d(
    dist_mat: &DistanceMatrix,
    mean0: &[f64; 2],
    mean1: &[f64; 2],
    slope: i32,
    score_idx: usize,
) -> Result<(f32, f32, f64)> {
    let n = dist_mat.ref_names.len();
    let n_pairs = dist_mat.n_pairs();

    let dx = mean1[0] - mean0[0];
    let dy = mean1[1] - mean0[1];
    let s_max = (dx * dx + dy * dy).sqrt();
    if s_max < 1e-12 {
        anyhow::bail!("Within-strain and between-strain means are too close to define a search line");
    }
    let ux = dx / s_max;
    let uy = dy / s_max;

    // For slope=2 we need dy/dx; guard against zero denominator.
    let gradient = if dx.abs() < 1e-12 {
        if slope == 2 {
            anyhow::bail!(
                "Search line has no core-distance component (dx≈0); cannot compute slope-2 boundary. Try --indiv-refine accessory."
            );
        }
        0.0
    } else {
        dy / dx
    };
    if slope == 2 && gradient.abs() < 1e-12 {
        anyhow::bail!(
            "Search line has no accessory-distance component (dy≈0); cannot compute slope-2 boundary. Try --indiv-refine core."
        );
    }

    // Step 1: Pre-compute crossing offsets (parallel)
    let mut offsets =
        compute_crossing_offsets(dist_mat, *mean0, ux, uy, gradient, slope);

    // Step 2: Sort by crossing offset (parallel)
    offsets.par_sort_unstable_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Step 3: 40-point grid walk (sequential, incremental)
    const N_GRID: usize = 40;
    let s_range: Vec<f64> = (0..N_GRID)
        .map(|i| i as f64 * s_max / (N_GRID - 1) as f64)
        .collect();

    // Build graph with all pairs that are always within (s_cross ≤ 0)
    let mut graph = build_empty_graph_n(n);
    let nodes: Vec<NodeIndex> = graph.node_indices().collect();
    let mut ptr = 0usize;

    // Add pairs up to and including s_k
    let mut add_up_to = |graph: &mut GenomeGraph, s_k: f64| {
        while ptr < n_pairs && offsets[ptr].0 <= s_k {
            let k = offsets[ptr].1;
            let (i, j) = condensed_to_square(k, n);
            graph.add_edge(nodes[i], nodes[j], 0.0);
            ptr += 1;
        }
    };

    let mut scores = vec![0.0f64; N_GRID];
    for (gidx, &s_k) in s_range.iter().enumerate() {
        add_up_to(&mut graph, s_k);
        scores[gidx] = network_score(&graph, score_idx);
    }

    // Step 4: Find best grid index
    let best_k = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);

    // Step 5: Golden-section search in a small interval around best grid point
    let s_lo = if best_k == 0 { 0.0 } else { s_range[best_k - 1] };
    let s_hi = if best_k == N_GRID - 1 {
        s_max
    } else {
        s_range[best_k + 1]
    };

    let score_at_s = |s: f64| -> f64 {
        let (xm, ym) = s_to_boundary(s, *mean0, ux, uy, gradient, slope);
        let g = build_graph_for_boundary(dist_mat, n, xm as f32, ym as f32, slope);
        network_score(&g, score_idx)
    };

    let best_s = golden_section_search(|s| -score_at_s(s), s_lo, s_hi, 1e-8);
    let (x_max, y_max) = s_to_boundary(best_s, *mean0, ux, uy, gradient, slope);
    let best_score = score_at_s(best_s);

    Ok((x_max as f32, y_max as f32, best_score))
}

// ── 2-D grid refinement ──────────────────────────────────────────────────────

/// 2D grid search: 20×20 over (x_max ∈ [ε, max_core], y_max ∈ [ε, max_acc]).
///
/// **Warning**: at N=30k samples (450M pairs) this is O(400 × N²) ≈ minutes.
/// Consider 1D modes for large datasets.
///
/// Returns `(x_max, y_max, best_score)`.
pub fn threshold_iterate_2d(
    dist_mat: &DistanceMatrix,
    score_idx: usize,
) -> Result<(f32, f32, f64)> {
    let n = dist_mat.ref_names.len();
    const N_GRID: usize = 20;

    let max_core = dist_mat
        .data
        .column(0)
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max);
    let max_acc = dist_mat
        .data
        .column(1)
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max);
    let eps = 1e-6f32;

    let core_range: Vec<f32> = (0..N_GRID)
        .map(|i| eps + (max_core - eps) * i as f32 / (N_GRID - 1) as f32)
        .collect();
    let acc_range: Vec<f32> = (0..N_GRID)
        .map(|i| eps + (max_acc - eps) * i as f32 / (N_GRID - 1) as f32)
        .collect();

    let mut best_score = f64::NEG_INFINITY;
    let mut best_x_max = core_range[0];
    let mut best_y_max = acc_range[0];

    // Sequential evaluation (400 × O(N²) rebuilds)
    for &x_max in &core_range {
        for &y_max in &acc_range {
            let g = build_graph_for_boundary(dist_mat, n, x_max, y_max, 2);
            let score = network_score(&g, score_idx);
            if score > best_score {
                best_score = score;
                best_x_max = x_max;
                best_y_max = y_max;
            }
        }
    }

    Ok((best_x_max, best_y_max, best_score))
}
