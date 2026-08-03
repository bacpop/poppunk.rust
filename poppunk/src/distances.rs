use ndarray::Array2;
use rand::Rng;
use std::collections::HashSet;

/// Condensed distance matrix (upper triangle) with genome names.
/// `data` has shape `(n_pairs, 2)` where col 0 = core, col 1 = accessory.
/// For a self-distance matrix with N genomes, n_pairs = N*(N-1)/2.
/// For query×ref, n_pairs = N_query * N_ref (row-major: row = ref, col = query).
#[derive(Debug, Clone)]
pub struct DistanceMatrix {
    pub data: Array2<f32>,
    pub ref_names: Vec<String>,
    pub query_names: Vec<String>,
    pub is_self: bool,
}

impl DistanceMatrix {
    /// Create a new DistanceMatrix from raw f32 data.
    pub fn new(
        data: Array2<f32>,
        ref_names: Vec<String>,
        query_names: Vec<String>,
        is_self: bool,
    ) -> Self {
        Self {
            data,
            ref_names,
            query_names,
            is_self,
        }
    }

    /// Number of reference genomes.
    pub fn n_refs(&self) -> usize {
        self.ref_names.len()
    }

    /// Number of query genomes (== n_refs for self matrices).
    pub fn n_queries(&self) -> usize {
        if self.is_self {
            self.ref_names.len()
        } else {
            self.query_names.len()
        }
    }

    /// Number of distance pairs stored.
    pub fn n_pairs(&self) -> usize {
        self.data.nrows()
    }

    /// Iterate over (i, j, core, accessory) index pairs.
    /// For self matrices, i < j (condensed upper triangle).
    /// For query×ref, i = ref index, j = query index.
    pub fn iter_rows(&self) -> impl Iterator<Item = (usize, usize, f32, f32)> + '_ {
        let n_ref = self.n_refs();
        let is_self = self.is_self;
        self.data.outer_iter().enumerate().map(move |(k, row)| {
            let (i, j) = if is_self {
                condensed_to_square(k, n_ref)
            } else {
                (k / self.query_names.len(), k % self.query_names.len())
            };
            (i, j, row[0], row[1])
        })
    }

    /// Remove genomes from the distance matrix.
    /// Rebuilds the condensed matrix excluding all pairs involving removed genomes.
    pub fn prune(&self, remove: &HashSet<String>) -> Self {
        assert!(
            self.is_self,
            "prune() only implemented for self-distance matrices"
        );
        let new_ref_names: Vec<String> = self
            .ref_names
            .iter()
            .filter(|n| !remove.contains(*n))
            .cloned()
            .collect();
        let keep_set: HashSet<usize> = self
            .ref_names
            .iter()
            .enumerate()
            .filter(|(_, n)| !remove.contains(*n))
            .map(|(i, _)| i)
            .collect();

        let n_new = new_ref_names.len();
        let n_new_pairs = if n_new > 1 {
            n_new * (n_new - 1) / 2
        } else {
            0
        };
        let mut new_data = Array2::<f32>::zeros((n_new_pairs, 2));
        let mut out_idx = 0;
        for (k, row) in self.data.outer_iter().enumerate() {
            let (i, j) = condensed_to_square(k, self.n_refs());
            if keep_set.contains(&i) && keep_set.contains(&j) {
                new_data.row_mut(out_idx).assign(&row);
                out_idx += 1;
            }
        }
        debug_assert_eq!(out_idx, n_new_pairs);
        DistanceMatrix::new(new_data, new_ref_names, vec![], true)
    }

    /// Combine ref-ref, query-ref, and query-query matrices into a single all-vs-all matrix.
    ///
    /// Layout:
    ///   - indices 0..N_ref are ref samples (from `ref_self`)
    ///   - indices N_ref..N_ref+N_query are query samples (from `qq`)
    ///
    /// Distance lookup:
    ///   - ref-ref pair (i<N, j<N): from `ref_self`
    ///   - query-ref pair (i<N, j≥N OR i≥N, j<N): from `qr` (ref-outer: row=ref, col=query)
    ///   - query-query pair (i≥N, j≥N): from `qq`
    #[allow(dead_code)]
    pub fn combine_self(
        ref_self: &DistanceMatrix,
        qr: &DistanceMatrix,
        qq: &DistanceMatrix,
    ) -> Self {
        let n_ref = ref_self.n_refs();
        let n_query = qq.n_refs();
        let total = n_ref + n_query;
        let n_pairs = if total > 1 {
            total * (total - 1) / 2
        } else {
            0
        };

        let mut data = Array2::<f32>::zeros((n_pairs, 2));

        for i in 0..total {
            for j in (i + 1)..total {
                let k = square_to_condensed(i, j, total);
                let row = match (i < n_ref, j < n_ref) {
                    (true, true) => {
                        // ref-ref
                        let rk = square_to_condensed(i, j, n_ref);
                        ref_self.data.row(rk)
                    }
                    (false, false) => {
                        // query-query (i and j are query indices relative to n_ref)
                        let qi = i - n_ref;
                        let qj = j - n_ref;
                        let qk = square_to_condensed(qi, qj, n_query);
                        qq.data.row(qk)
                    }
                    _ => {
                        // query-ref: one of i,j is ref, other is query
                        let (ref_idx, query_idx) = if i < n_ref {
                            (i, j - n_ref)
                        } else {
                            (j, i - n_ref)
                        };
                        // qr layout: row = ref_idx * n_query + query_idx
                        let qrk = ref_idx * n_query + query_idx;
                        qr.data.row(qrk)
                    }
                };
                data.row_mut(k).assign(&row);
            }
        }

        let mut combined_names = ref_self.ref_names.clone();
        combined_names.extend_from_slice(&qq.ref_names);

        DistanceMatrix::new(data, combined_names, vec![], true)
    }

    /// Subsample up to `n` rows uniformly at random. Returns a copy of subsampled data.
    pub fn subsample(&self, n: usize, rng: &mut impl Rng) -> Array2<f32> {
        use rand::seq::SliceRandom;
        let n_rows = self.data.nrows();
        if n_rows <= n {
            return self.data.clone();
        }
        let mut indices: Vec<usize> = (0..n_rows).collect();
        indices.shuffle(rng);
        indices.truncate(n);
        let mut out = Array2::<f32>::zeros((n, 2));
        for (out_row, &idx) in indices.iter().enumerate() {
            out.row_mut(out_row).assign(&self.data.row(idx));
        }
        out
    }
}

/// Convert condensed index k to (i, j) with i < j, for n total samples.
pub fn condensed_to_square(k: usize, n: usize) -> (usize, usize) {
    // i = n - 2 - floor(sqrt(-8k + 4n(n-1) - 7) / 2 - 0.5)
    let val = (-8.0 * k as f64 + 4.0 * n as f64 * (n as f64 - 1.0) - 7.0).sqrt();
    let i = n - 2 - ((val / 2.0 - 0.5).floor() as usize);
    let j = k + i + 1 + (n - i) * (n - i - 1) / 2 - n * (n - 1) / 2;
    (i, j)
}

/// Convert (i, j) with i < j to condensed index for n total samples.
pub fn square_to_condensed(i: usize, j: usize, n: usize) -> usize {
    assert!(j > i, "j ({j}) must be > i ({i})");
    n * i - (i * (i + 1)) / 2 + j - 1 - i
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{arr1, Array2};
    use std::collections::HashSet;

    // ── Condensed ↔ square index roundtrip ───────────────────────────────────

    /// For n=4 (6 pairs) every pair must roundtrip: condensed_to_square →
    /// square_to_condensed → original index.
    #[test]
    fn test_condensed_square_roundtrip_n4() {
        let n = 4;
        // Known mapping: k=0→(0,1), k=1→(0,2), k=2→(0,3),
        //                k=3→(1,2), k=4→(1,3), k=5→(2,3)
        let expected = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        for (k, &(ei, ej)) in expected.iter().enumerate() {
            let (i, j) = condensed_to_square(k, n);
            assert_eq!((i, j), (ei, ej), "condensed_to_square({k},{n}) wrong");
            assert_eq!(
                square_to_condensed(i, j, n),
                k,
                "square_to_condensed roundtrip failed for k={k}"
            );
        }
    }

    // ── DistanceMatrix::prune ────────────────────────────────────────────────

    /// Remove sample B from a 3-sample matrix; only the A-C pair should remain.
    #[test]
    fn test_prune_middle_sample() {
        // 3 samples: A(0), B(1), C(2)
        // Pair k=0: A-B → [0.1, 0.2]
        // Pair k=1: A-C → [0.3, 0.4]
        // Pair k=2: B-C → [0.5, 0.6]
        let mut data = Array2::<f32>::zeros((3, 2));
        data.row_mut(0).assign(&arr1(&[0.1_f32, 0.2]));
        data.row_mut(1).assign(&arr1(&[0.3_f32, 0.4]));
        data.row_mut(2).assign(&arr1(&[0.5_f32, 0.6]));
        let dm = DistanceMatrix::new(data, vec!["A".into(), "B".into(), "C".into()], vec![], true);

        let pruned = dm.prune(&HashSet::from(["B".to_string()]));

        assert_eq!(pruned.ref_names, vec!["A", "C"]);
        assert_eq!(pruned.n_refs(), 2);
        assert_eq!(pruned.n_pairs(), 1);
        // The surviving pair is A-C with distances [0.3, 0.4]
        assert!(
            (pruned.data.row(0)[0] - 0.3).abs() < 1e-6,
            "core dist wrong"
        );
        assert!((pruned.data.row(0)[1] - 0.4).abs() < 1e-6, "acc dist wrong");
    }

    /// Pruning a 2-sample matrix to 1 sample leaves zero pairs.
    #[test]
    fn test_prune_to_singleton() {
        let mut data = Array2::<f32>::zeros((1, 2));
        data.row_mut(0).assign(&arr1(&[0.05_f32, 0.1]));
        let dm = DistanceMatrix::new(data, vec!["X".into(), "Y".into()], vec![], true);
        let pruned = dm.prune(&HashSet::from(["Y".to_string()]));
        assert_eq!(pruned.n_refs(), 1);
        assert_eq!(pruned.n_pairs(), 0);
    }

    /// Cross-distance rows use sketchlib's reference-outer, query-inner order.
    #[test]
    fn test_cross_iter_rows_ref_outer() {
        let data =
            Array2::from_shape_vec((6, 2), (0..12).map(|value| value as f32).collect()).unwrap();
        let dm = DistanceMatrix::new(
            data,
            vec!["R0".into(), "R1".into(), "R2".into()],
            vec!["Q0".into(), "Q1".into()],
            false,
        );

        let indices: Vec<(usize, usize)> = dm.iter_rows().map(|(i, j, _, _)| (i, j)).collect();
        assert_eq!(
            indices,
            vec![(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
        );
    }
}
