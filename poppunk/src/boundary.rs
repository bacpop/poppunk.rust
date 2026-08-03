//! Port of src/boundary.cpp
//! Functions to assign distances relative to a boundary line.

use ndarray::Array2;
use rayon::prelude::*;

/// Calculate row index i in the upper-triangle condensed form.
/// Direct port of calc_row_idx from boundary.cpp lines 22-27.
pub fn calc_row_idx(k: usize, n: usize) -> usize {
    let val = (-8.0 * k as f64 + 4.0 * n as f64 * (n as f64 - 1.0) - 7.0).sqrt();
    n - 2 - (val / 2.0 - 0.5).floor() as usize
}

/// Calculate column index j given row i.
/// Direct port of calc_col_idx from boundary.cpp lines 29-31.
/// Reordered vs C++ to avoid intermediate usize underflow:
/// C++: k + i + 1 - n*(n-1)/2 + (n-i)*(n-i-1)/2
/// Both terms together are always non-negative, but the subtraction alone is not.
pub fn calc_col_idx(k: usize, i: usize, n: usize) -> usize {
    k + i + 1 + (n - i) * (n - i - 1) / 2 - n * (n - 1) / 2
}

/// Convert (i, j) square indices to condensed index.
/// Direct port of square_to_condensed from boundary.cpp lines 33-37.
pub fn square_to_condensed(i: usize, j: usize, n: usize) -> usize {
    assert!(j > i);
    n * i - ((i * (i + 1)) >> 1) + j - 1 - i
}

/// Signed distance from point (x0, y0) to line defined by slope type.
/// slope=2: line through (x_max, 0) and (0, y_max), i.e. x/x_max + y/y_max = 1
/// slope=0: vertical line at x = x_max (core threshold)
/// slope=1: horizontal line at y = y_max (accessory threshold)
/// Direct port of line_dist from boundary.cpp lines 42-58.
pub fn line_dist(x0: f32, y0: f32, x_max: f32, y_max: f32, slope: i32) -> f32 {
    match slope {
        2 => {
            if x_max == 0.0 || y_max == 0.0 {
                (x0 * x0 + y0 * y0).sqrt()
            } else {
                y0 * x_max + x0 * y_max - x_max * y_max
            }
        }
        0 => x0 - x_max,
        1 => y0 - y_max,
        _ => panic!("Unknown slope: {slope}"),
    }
}

/// Assign each distance pair to within (-1) or between (1) cluster,
/// or exactly on boundary (0).
/// Direct port of assign_threshold from boundary.cpp lines 60-80.
pub fn assign_threshold(
    dist_mat: &Array2<f32>,
    slope: i32,
    x_max: f32,
    y_max: f32,
    _threads: usize,
) -> Vec<f32> {
    dist_mat
        .outer_iter()
        .into_par_iter()
        .map(|row| {
            let in_tri = line_dist(row[0], row[1], x_max, y_max, slope);
            if in_tri == 0.0 {
                0.0
            } else if in_tri > 0.0 {
                1.0
            } else {
                -1.0
            }
        })
        .collect()
}

/// Generate (i, j) edge tuples for all distance pairs labelled `within_label`.
/// Direct port of generate_tuples from boundary.cpp lines 97-123.
///
/// * `assignments` — per-row label (must match `within_label` to emit an edge)
/// * `within_label` — the "within-strain" label value
/// * `self_` — true for self-distances (condensed upper triangle), false for query×ref
/// * `num_ref` — number of reference genomes (used when self_=false)
/// * `int_offset` — added to both i and j (for shifting into a larger graph)
pub fn generate_tuples(
    assignments: &[i8],
    within_label: i8,
    self_: bool,
    num_ref: usize,
    int_offset: usize,
) -> Vec<(usize, usize)> {
    let n_rows = assignments.len();
    let n_samples = (0.5 * (1.0 + (1.0 + 8.0 * n_rows as f64).sqrt())) as usize;
    let mut edges = Vec::new();
    for (row_idx, &label) in assignments.iter().enumerate() {
        if label == within_label {
            let (mut i, mut j) = if self_ {
                let i = calc_row_idx(row_idx, n_samples);
                let j = calc_col_idx(row_idx, i, n_samples) + int_offset;
                (i + int_offset, j)
            } else {
                // Cross-distance rows are reference-outer, query-inner.
                let n_query = n_rows / num_ref;
                let ref_idx = row_idx / n_query;
                let query_idx = row_idx % n_query;
                (ref_idx + int_offset, query_idx + num_ref + int_offset)
            };
            if i > j {
                std::mem::swap(&mut i, &mut j);
            }
            edges.push((i, j));
        }
    }
    edges
}

/// Generate all possible (i, j) edge tuples (no filtering by label).
/// Direct port of generate_all_tuples from boundary.cpp lines 125-150.
pub fn generate_all_tuples(
    num_ref: usize,
    num_queries: usize,
    self_: bool,
    int_offset: usize,
) -> Vec<(usize, usize)> {
    let mut edges = Vec::new();
    if self_ {
        let n_rows = ((2 * num_ref - 1).pow(2) - 1) / 8;
        for row_idx in 0..n_rows {
            let i = calc_row_idx(row_idx, num_ref);
            let j = calc_col_idx(row_idx, i, num_ref) + int_offset;
            let i = i + int_offset;
            let (i, j) = if i > j { (j, i) } else { (i, j) };
            edges.push((i, j));
        }
    } else {
        for j in 0..num_ref {
            for i in 0..num_queries {
                edges.push((i, j + num_ref));
            }
        }
    }
    edges
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Condensed index math ─────────────────────────────────────────────────

    /// For n=5 (10 pairs), every condensed index k must round-trip through
    /// calc_row_idx + calc_col_idx → square_to_condensed → k.
    #[test]
    fn test_condensed_index_roundtrip_n5() {
        let n = 5;
        let n_pairs = n * (n - 1) / 2; // 10
        for k in 0..n_pairs {
            let i = calc_row_idx(k, n);
            let j = calc_col_idx(k, i, n);
            assert!(i < j, "k={k}: expected i < j, got i={i} j={j}");
            assert_eq!(
                square_to_condensed(i, j, n),
                k,
                "k={k}: square_to_condensed({i},{j},{n}) != {k}"
            );
        }
    }

    // ── line_dist ────────────────────────────────────────────────────────────

    /// slope=0 (vertical line at x=x_max): distance = x0 - x_max
    #[test]
    fn test_line_dist_slope0() {
        assert_eq!(line_dist(0.5, 0.1, 0.5, 1.0, 0), 0.0); // on line
        assert!(line_dist(0.6, 0.1, 0.5, 1.0, 0) > 0.0); // right → between-strain
        assert!(line_dist(0.4, 0.1, 0.5, 1.0, 0) < 0.0); // left  → within-strain
    }

    /// slope=1 (horizontal line at y=y_max): distance = y0 - y_max
    #[test]
    fn test_line_dist_slope1() {
        assert_eq!(line_dist(0.1, 0.3, 1.0, 0.3, 1), 0.0); // on line
        assert!(line_dist(0.1, 0.4, 1.0, 0.3, 1) > 0.0); // above → between-strain
        assert!(line_dist(0.1, 0.2, 1.0, 0.3, 1) < 0.0); // below → within-strain
    }

    // ── generate_tuples ──────────────────────────────────────────────────────

    /// Self-distance mode: 3 genomes → 3 pairs.
    /// k=0→(0,1), k=1→(0,2), k=2→(1,2).
    /// Only k=1 labelled within → one edge (0,2).
    #[test]
    fn test_generate_tuples_self() {
        // within_label = -1 (threshold model convention)
        let assignments: Vec<i8> = vec![1, -1, 1];
        let edges = generate_tuples(&assignments, -1, true, 3, 0);
        assert_eq!(edges, vec![(0, 2)]);
    }

    /// Query×ref mode: 2 queries × 3 refs = 6 rows.
    /// Row layout: rows are reference-outer, query-inner.
    ///   row 0 → (0,3) ref0↔query0
    ///   row 3 → (1,4) ref1↔query1
    #[test]
    fn test_generate_tuples_query_ref() {
        let mut assignments = vec![1i8; 6];
        assignments[0] = -1; // ref0 ↔ query0
        assignments[3] = -1; // ref1 ↔ query1
        let edges = generate_tuples(&assignments, -1, false, 3, 0);
        assert_eq!(edges.len(), 2);
        assert!(edges.contains(&(0, 3)), "edge ref0-query0 missing");
        assert!(edges.contains(&(1, 4)), "edge ref1-query1 missing");
    }

    /// int_offset shifts all node indices.
    #[test]
    fn test_generate_tuples_int_offset() {
        let assignments: Vec<i8> = vec![1, -1, 1];
        let edges = generate_tuples(&assignments, -1, true, 3, 10);
        assert_eq!(edges, vec![(10, 12)]); // (0,2) shifted by 10
    }
}
