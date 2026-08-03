use anyhow::{bail, Result};
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

use super::ModelFit;

/// Sparse matrix in COO (coordinate) format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseCOO {
    pub row: Vec<u32>,
    pub col: Vec<u32>,
    pub data: Vec<f32>,
    /// Dimension (n×n matrix).
    pub n: usize,
}

impl SparseCOO {
    pub fn new(n: usize) -> Self {
        SparseCOO {
            row: vec![],
            col: vec![],
            data: vec![],
            n,
        }
    }

    /// Build sorted per-row neighbour lists: row_idx → sorted Vec<(dist, col)>.
    pub fn neighbour_lists(&self) -> Vec<Vec<(f32, u32)>> {
        let mut lists = vec![Vec::new(); self.n];
        for idx in 0..self.row.len() {
            let r = self.row[idx] as usize;
            lists[r].push((self.data[idx], self.col[idx]));
        }
        for list in &mut lists {
            list.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        }
        lists
    }
}

/// Sparse kNN lineage model at multiple ranks.
#[derive(Debug, Clone)]
pub struct LineageModel {
    pub ranks: Vec<usize>,
    pub max_search_depth: usize,
    pub reciprocal_only: bool,
    pub count_unique_distances: bool,
    pub resolution: f64,
    pub use_accessory: bool,
    pub n_samples: usize,
    /// Sparse kNN at max_search_depth (COO format).
    pub nn_dists: SparseCOO,
    /// Per-rank reduced sparse matrices.
    pub rank_sparse: HashMap<usize, SparseCOO>,
}

impl LineageModel {
    /// Return edges for the given rank as (row, col) pairs.
    pub fn assign_at_rank(&self, rank: usize) -> Vec<(u32, u32)> {
        let sparse = match self.rank_sparse.get(&rank) {
            Some(s) => s,
            None => return vec![],
        };
        sparse
            .row
            .iter()
            .zip(sparse.col.iter())
            .map(|(&r, &c)| (r, c))
            .collect()
    }

    pub fn from_json(val: &Value) -> Result<Self> {
        let params = &val["params"];
        let ranks: Vec<usize> = params["ranks"]
            .as_array()
            .unwrap_or(&vec![])
            .iter()
            .map(|v| v.as_u64().unwrap_or(1) as usize)
            .collect();
        let max_search_depth = params["max_search_depth"].as_u64().unwrap_or(10000) as usize;
        let reciprocal_only = params["reciprocal_only"].as_bool().unwrap_or(false);
        let count_unique_distances = params["count_unique_distances"].as_bool().unwrap_or(false);
        let resolution = params["resolution"].as_f64().unwrap_or(1e-10);
        let use_accessory = params["use_accessory"].as_bool().unwrap_or(false);
        let n_samples = params["n_samples"].as_u64().unwrap_or(0) as usize;

        let parse_coo = |v: &Value| -> SparseCOO {
            let row = v["row"]
                .as_array()
                .unwrap_or(&vec![])
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as u32)
                .collect();
            let col = v["col"]
                .as_array()
                .unwrap_or(&vec![])
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as u32)
                .collect();
            let data = v["data"]
                .as_array()
                .unwrap_or(&vec![])
                .iter()
                .map(|x| x.as_f64().unwrap_or(0.0) as f32)
                .collect();
            SparseCOO {
                row,
                col,
                data,
                n: n_samples,
            }
        };

        let nn_dists = parse_coo(&val["nn_dists"]);

        let mut rank_sparse: HashMap<usize, SparseCOO> = HashMap::new();
        if let Some(obj) = val["rank_sparse"].as_object() {
            for (k, v) in obj {
                if let Ok(rank) = k.parse::<usize>() {
                    rank_sparse.insert(rank, parse_coo(v));
                }
            }
        }

        Ok(LineageModel {
            ranks,
            max_search_depth,
            reciprocal_only,
            count_unique_distances,
            resolution,
            use_accessory,
            n_samples,
            nn_dists,
            rank_sparse,
        })
    }
}

impl ModelFit for LineageModel {
    fn model_type(&self) -> &'static str {
        "lineage"
    }

    fn within_label(&self) -> i8 {
        -1
    }

    /// For lineage models, `assign` is not the primary interface.
    /// Returns empty — network construction uses `edge_list()` / `assign_at_rank()` instead.
    fn assign(&self, _dist_mat: &Array2<f32>) -> Vec<i8> {
        vec![]
    }

    fn edge_list(&self) -> Option<Vec<(u32, u32)>> {
        let min_rank = self.ranks.iter().copied().min().unwrap_or(1);
        Some(self.assign_at_rank(min_rank))
    }

    fn to_json(&self) -> serde_json::Value {
        let coo_to_json = |coo: &SparseCOO| {
            serde_json::json!({
                "row": coo.row,
                "col": coo.col,
                "data": coo.data,
            })
        };

        let rank_sparse_json: serde_json::Map<String, serde_json::Value> = self
            .rank_sparse
            .iter()
            .map(|(k, v)| (k.to_string(), coo_to_json(v)))
            .collect();

        serde_json::json!({
            "type": "lineage",
            "version": "1",
            "params": {
                "ranks": self.ranks,
                "max_search_depth": self.max_search_depth,
                "reciprocal_only": self.reciprocal_only,
                "count_unique_distances": self.count_unique_distances,
                "resolution": self.resolution,
                "use_accessory": self.use_accessory,
                "n_samples": self.n_samples,
            },
            "rank_sparse": rank_sparse_json,
            "nn_dists": coo_to_json(&self.nn_dists),
        })
    }
}

/// Fit a lineage model from a distance matrix.
pub fn fit_lineage(
    dist_mat: &crate::distances::DistanceMatrix,
    ranks: &[usize],
    max_search_depth: usize,
    reciprocal_only: bool,
    count_unique_distances: bool,
    use_accessory: bool,
) -> Result<LineageModel> {
    let n = dist_mat.n_refs();
    if n < 2 {
        bail!("Need at least 2 samples for lineage model");
    }
    let col_idx = if use_accessory { 1 } else { 0 };
    let resolution = 1e-10f64;

    // Build per-sample sorted neighbour lists from condensed distance matrix.
    // For each pair (i, j), we add both directions.
    let mut neighbours: Vec<Vec<(f32, u32)>> = vec![Vec::new(); n];
    for k in 0..dist_mat.n_pairs() {
        let (i, j) = crate::distances::condensed_to_square(k, n);
        let d = dist_mat.data[[k, col_idx]];
        neighbours[i].push((d, j as u32));
        neighbours[j].push((d, i as u32));
    }

    // Sort and truncate to max_search_depth
    for nb in &mut neighbours {
        nb.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        nb.truncate(max_search_depth);
    }

    // Build nn_dists SparseCOO
    let mut nn_dists = SparseCOO::new(n);
    for (i, nbs) in neighbours.iter().enumerate() {
        for &(d, j) in nbs {
            nn_dists.row.push(i as u32);
            nn_dists.col.push(j);
            nn_dists.data.push(d);
        }
    }

    // Compute rank_sparse for each rank
    let mut rank_sparse: HashMap<usize, SparseCOO> = HashMap::new();
    for &rank in ranks {
        let sparse = lower_rank(
            &neighbours,
            rank,
            reciprocal_only,
            count_unique_distances,
            resolution,
            n,
        );
        rank_sparse.insert(rank, sparse);
    }

    let model = LineageModel {
        ranks: ranks.to_vec(),
        max_search_depth,
        reciprocal_only,
        count_unique_distances,
        resolution,
        use_accessory,
        n_samples: n,
        nn_dists,
        rank_sparse,
    };

    Ok(model)
}

/// For each sample i, find the distance threshold at `rank`-th nearest neighbour
/// (considering unique distances if `count_unique`), then keep only edges (i,j)
/// within that threshold. If `reciprocal_only`, also require j's threshold covers i.
pub fn lower_rank(
    neighbours: &[Vec<(f32, u32)>],
    rank: usize,
    reciprocal_only: bool,
    count_unique: bool,
    resolution: f64,
    n: usize,
) -> SparseCOO {
    if rank == 0 {
        return SparseCOO::new(n);
    }

    // Compute per-sample distance threshold at `rank`-th neighbour
    let thresholds: Vec<f32> = neighbours
        .iter()
        .map(|nbs| {
            if count_unique {
                // Find threshold such that there are `rank` unique distances ≤ threshold
                let mut seen: Vec<f32> = Vec::new();
                for &(d, _) in nbs {
                    if seen
                        .last()
                        .map(|&last| (d - last).abs() as f64 > resolution)
                        .unwrap_or(true)
                    {
                        seen.push(d);
                    }
                    if seen.len() >= rank {
                        return d;
                    }
                }
                f32::INFINITY
            } else {
                nbs.get(rank - 1).map(|&(d, _)| d).unwrap_or(f32::INFINITY)
            }
        })
        .collect();

    // Build COO: keep edge (i,j) where dist(i,j) ≤ thresholds[i]
    // (and dist(j,i) ≤ thresholds[j] if reciprocal_only)
    let mut coo = SparseCOO::new(n);
    for (i, nbs) in neighbours.iter().enumerate() {
        let thresh_i = thresholds[i];
        for &(d, j) in nbs {
            if d <= thresh_i {
                if reciprocal_only {
                    let thresh_j = thresholds[j as usize];
                    if d <= thresh_j {
                        coo.row.push(i as u32);
                        coo.col.push(j);
                        coo.data.push(d);
                    }
                } else {
                    coo.row.push(i as u32);
                    coo.col.push(j);
                    coo.data.push(d);
                }
            }
        }
    }
    coo
}

/// Extend the lineage model with new query samples.
/// Updates nn_dists and recomputes rank_sparse for all ranks.
pub fn extend(
    model: &mut LineageModel,
    qq_dists: &crate::distances::DistanceMatrix,
    qr_dists: &crate::distances::DistanceMatrix,
) {
    let n_ref = model.n_samples;
    let n_query = qq_dists.n_refs();
    let total = n_ref + n_query;
    let col_idx = if model.use_accessory { 1 } else { 0 };

    // Build combined neighbour lists for all total samples
    let mut neighbours: Vec<Vec<(f32, u32)>> = vec![Vec::new(); total];

    // Copy existing ref-ref neighbours
    let ref_lists = model.nn_dists.neighbour_lists();
    for (i, nbs) in ref_lists.into_iter().enumerate() {
        neighbours[i] = nbs;
    }

    // Add query-ref edges (qr layout: row = ref_idx * n_query + query_idx)
    for q_idx in 0..n_query {
        for r_idx in 0..n_ref {
            let k = r_idx * n_query + q_idx;
            let d = qr_dists.data[[k, col_idx]];
            let global_q = (n_ref + q_idx) as u32;
            let global_r = r_idx as u32;
            neighbours[n_ref + q_idx].push((d, global_r));
            neighbours[r_idx].push((d, global_q));
        }
    }

    // Add query-query edges (condensed)
    for k in 0..qq_dists.n_pairs() {
        let (qi, qj) = crate::distances::condensed_to_square(k, n_query);
        let d = qq_dists.data[[k, col_idx]];
        let global_qi = (n_ref + qi) as u32;
        let global_qj = (n_ref + qj) as u32;
        neighbours[n_ref + qi].push((d, global_qj));
        neighbours[n_ref + qj].push((d, global_qi));
    }

    // Sort and truncate all lists
    for nb in &mut neighbours {
        nb.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        nb.truncate(model.max_search_depth);
    }

    // Rebuild nn_dists
    let mut nn_dists = SparseCOO::new(total);
    for (i, nbs) in neighbours.iter().enumerate() {
        for &(d, j) in nbs {
            nn_dists.row.push(i as u32);
            nn_dists.col.push(j);
            nn_dists.data.push(d);
        }
    }
    model.nn_dists = nn_dists;
    model.n_samples = total;

    // Recompute rank_sparse for all ranks
    let ranks = model.ranks.clone();
    for &rank in &ranks {
        let sparse = lower_rank(
            &neighbours,
            rank,
            model.reciprocal_only,
            model.count_unique_distances,
            model.resolution,
            total,
        );
        model.rank_sparse.insert(rank, sparse);
    }
}
