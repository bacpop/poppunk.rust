use anyhow::Result;
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::ModelFit;

/// HDBSCAN-based distance clustering model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbscanModel {
    pub n_clusters: usize,
    pub within_label_val: i32,
    pub between_label_val: i32,
    /// Per-cluster means, shape (n_clusters, 2)
    pub cluster_means: Vec<[f64; 2]>,
    /// Per-cluster mins, shape (n_clusters, 2)
    pub cluster_mins: Vec<[f64; 2]>,
    /// Per-cluster maxs, shape (n_clusters, 2)
    pub cluster_maxs: Vec<[f64; 2]>,
    /// Scale factors [core_scale, accessory_scale]
    pub scale: [f32; 2],
    /// Cluster exemplars (medoids) for approximate_predict, indexed by cluster label
    /// Stored in unscaled space.
    pub exemplars: Vec<[f32; 2]>,
}

impl DbscanModel {
    pub fn from_json(val: &Value) -> Result<Self> {
        let params = &val["params"];
        let n_clusters = params["n_clusters"].as_u64().unwrap() as usize;
        let within_label_val = params["within_label"].as_i64().unwrap() as i32;
        let between_label_val = params["between_label"].as_i64().unwrap() as i32;

        let parse_f64_arr2 = |v: &Value| -> Vec<[f64; 2]> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    let r = row.as_array().unwrap();
                    [r[0].as_f64().unwrap(), r[1].as_f64().unwrap()]
                })
                .collect()
        };

        let cluster_means = parse_f64_arr2(&params["cluster_means"]);
        let cluster_mins = parse_f64_arr2(&params["cluster_mins"]);
        let cluster_maxs = parse_f64_arr2(&params["cluster_maxs"]);

        let scale_arr = params["scale"].as_array().unwrap();
        let scale = [
            scale_arr[0].as_f64().unwrap() as f32,
            scale_arr[1].as_f64().unwrap() as f32,
        ];

        let exemplars = if let Some(ex) = params["exemplars"].as_array() {
            ex.iter()
                .map(|row| {
                    let r = row.as_array().unwrap();
                    [r[0].as_f64().unwrap() as f32, r[1].as_f64().unwrap() as f32]
                })
                .collect()
        } else {
            // Reconstruct exemplars from cluster means (approximate, unscaled)
            cluster_means
                .iter()
                .map(|m| [m[0] as f32, m[1] as f32])
                .collect()
        };

        Ok(DbscanModel {
            n_clusters,
            within_label_val,
            between_label_val,
            cluster_means,
            cluster_mins,
            cluster_maxs,
            scale,
            exemplars,
        })
    }
}

impl ModelFit for DbscanModel {
    fn model_type(&self) -> &'static str {
        "dbscan"
    }

    fn within_label(&self) -> i8 {
        -1 // within-strain maps to -1
    }

    fn assign(&self, dist_mat: &Array2<f32>) -> Vec<i8> {
        // Find nearest exemplar for each row by Euclidean distance in unscaled space.
        // Exemplars are stored in unscaled space.
        dist_mat
            .outer_iter()
            .map(|row| {
                let x = row[0];
                let y = row[1];
                let nearest = self
                    .exemplars
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        let da = (x - a[0]).powi(2) + (y - a[1]).powi(2);
                        let db = (x - b[0]).powi(2) + (y - b[1]).powi(2);
                        da.partial_cmp(&db).unwrap()
                    })
                    .map(|(idx, _)| idx as i32)
                    .unwrap_or(-1);
                if nearest == self.within_label_val {
                    -1i8
                } else {
                    1i8
                }
            })
            .collect()
    }

    /// Returns within-strain and between-strain centroids in **scaled** (0-1) space.
    /// The caller must also call `data_scale()` and normalize distances accordingly
    /// so that the refinement search is performed in the same space as Python PopPUNK.
    fn boundary_means(&self) -> Option<([f64; 2], [f64; 2])> {
        let wi = self.within_label_val as usize;
        let bi = self.between_label_val as usize;
        if wi >= self.cluster_means.len() || bi >= self.cluster_means.len() {
            return None;
        }
        Some((self.cluster_means[wi], self.cluster_means[bi]))
    }

    /// Scale factors used to normalize distances to [0,1] before clustering.
    fn data_scale(&self) -> Option<[f64; 2]> {
        Some([self.scale[0] as f64, self.scale[1] as f64])
    }

    fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "dbscan",
            "version": "1",
            "params": {
                "n_clusters": self.n_clusters,
                "within_label": self.within_label_val,
                "between_label": self.between_label_val,
                "cluster_means": self.cluster_means,
                "cluster_mins": self.cluster_mins,
                "cluster_maxs": self.cluster_maxs,
                "scale": self.scale,
                "exemplars": self.exemplars,
            }
        })
    }
}

/// Fit an HDBSCAN model to distance data.
///
/// Returns `(model, training_labels)` where:
/// - `model` stores cluster exemplars for future query assignment
/// - `training_labels` are the raw per-pair labels for the training data:
///   `-1` = within-strain (HDBSCAN within-cluster), `1` = between-strain.
///   Noise points (HDBSCAN label -1) are treated as between-strain (`1`).
///
/// Port of DBSCANFit.fit() from PopPUNK/models.py.
pub fn fit_dbscan(
    data: &Array2<f32>,
    max_num_clusters: usize,
    min_cluster_prop: f64,
    max_samples: usize,
) -> Result<(DbscanModel, Vec<i8>)> {
    use hdbscan::{Hdbscan, HdbscanHyperParams};
    use rand::SeedableRng;

    // Subsample if needed
    let mut rng = rand::rngs::SmallRng::seed_from_u64(42);
    let subsampled = if data.nrows() > max_samples {
        let dm_tmp = crate::distances::DistanceMatrix::new(
            data.clone(),
            (0..data.nrows()).map(|i| i.to_string()).collect(),
            vec![],
            true,
        );
        dm_tmp.subsample(max_samples, &mut rng)
    } else {
        data.clone()
    };

    // Compute scale (max value in each column)
    let scale_core = subsampled
        .column(0)
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max)
        .max(1e-10);
    let scale_acc = subsampled
        .column(1)
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max)
        .max(1e-10);
    let scale = [scale_core, scale_acc];

    // Scale data to [0,1] range and convert to Vec<Vec<f64>> for hdbscan
    let n = subsampled.nrows();
    let scaled: Vec<Vec<f64>> = subsampled
        .outer_iter()
        .map(|row| {
            vec![
                row[0] as f64 / scale_core as f64,
                row[1] as f64 / scale_acc as f64,
            ]
        })
        .collect();

    let min_samples_val = std::cmp::max((min_cluster_prop * n as f64) as usize, 10);
    let mut min_cluster_size = std::cmp::max((0.01 * n as f64) as usize, 10);

    let mut result: Option<(DbscanModel, Vec<i8>)> = None;

    while min_cluster_size >= 2 && result.is_none() {
        let hyper_params = HdbscanHyperParams::builder()
            .min_cluster_size(min_cluster_size)
            .min_samples(min_samples_val)
            .build();

        let clusterer = Hdbscan::new(&scaled, hyper_params);
        match clusterer.cluster() {
            Ok(labels) => {
                let unique_labels: std::collections::HashSet<i32> =
                    labels.iter().filter(|&&l| l >= 0).cloned().collect();
                let n_clusters = unique_labels.len();
                if n_clusters > 1 && n_clusters <= max_num_clusters {
                    let max_label = labels.iter().cloned().max().unwrap_or(-1);
                    if max_label < 0 {
                        min_cluster_size /= 2;
                        continue;
                    }
                    let nc = (max_label + 1) as usize;
                    let mut means = vec![[0f64; 2]; nc];
                    let mut mins = vec![[f64::INFINITY; 2]; nc];
                    let mut maxs = vec![[f64::NEG_INFINITY; 2]; nc];
                    let mut counts = vec![0usize; nc];

                    for (i, &label) in labels.iter().enumerate() {
                        if label >= 0 {
                            let l = label as usize;
                            let x = scaled[i][0];
                            let y = scaled[i][1];
                            means[l][0] += x;
                            means[l][1] += y;
                            mins[l][0] = mins[l][0].min(x);
                            mins[l][1] = mins[l][1].min(y);
                            maxs[l][0] = maxs[l][0].max(x);
                            maxs[l][1] = maxs[l][1].max(y);
                            counts[l] += 1;
                        }
                    }
                    for l in 0..nc {
                        if counts[l] > 0 {
                            means[l][0] /= counts[l] as f64;
                            means[l][1] /= counts[l] as f64;
                        }
                    }

                    // Find within label: cluster with mean closest to origin (in scaled space)
                    let within_label = means
                        .iter()
                        .enumerate()
                        .filter(|(l, _)| counts[*l] > 0)
                        .min_by(|(_, a), (_, b)| {
                            let da = a[0] * a[0] + a[1] * a[1];
                            let db = b[0] * b[0] + b[1] * b[1];
                            da.partial_cmp(&db).unwrap()
                        })
                        .map(|(l, _)| l as i32)
                        .unwrap_or(0);

                    // Find between label: most populous non-within, non-noise cluster
                    let between_label = counts
                        .iter()
                        .enumerate()
                        .filter(|(l, &cnt)| *l as i32 != within_label && cnt > 0)
                        .max_by_key(|(_, &cnt)| cnt)
                        .map(|(l, _)| l as i32)
                        .unwrap_or(within_label + 1);

                    let wi = within_label as usize;
                    let bi = between_label as usize;
                    if bi < nc {
                        // Check distinctiveness in scaled space
                        let distinct = mins[bi][0] > maxs[wi][0] || mins[bi][1] > maxs[wi][1];
                        if distinct {
                            // Store exemplars as cluster means scaled back to unscaled space
                            let exemplars: Vec<[f32; 2]> = means
                                .iter()
                                .map(|m| {
                                    [
                                        (m[0] * scale_core as f64) as f32,
                                        (m[1] * scale_acc as f64) as f32,
                                    ]
                                })
                                .collect();

                            let model = DbscanModel {
                                n_clusters,
                                within_label_val: within_label,
                                between_label_val: between_label,
                                cluster_means: means,
                                cluster_mins: mins,
                                cluster_maxs: maxs,
                                scale,
                                exemplars,
                            };

                            // Build raw training labels for the FULL data.
                            // When we did NOT subsample (the common case), labels[i]
                            // maps directly to data.row(i), so we use them as-is:
                            //   within_label → -1i8 (within-strain edge)
                            //   anything else (other cluster OR noise -1) → 1i8
                            // This matches Python's behaviour where noise pairs are
                            // treated as between-strain.
                            //
                            // When we DID subsample, we don't have labels for all rows,
                            // so fall back to nearest-exemplar (scaled space) for the
                            // full data — acceptable for large databases.
                            let train_labels: Vec<i8> = if data.nrows() <= max_samples {
                                // No subsampling: labels[i] ↔ data.row(i)
                                labels
                                    .iter()
                                    .map(|&l| if l == within_label { -1i8 } else { 1i8 })
                                    .collect()
                            } else {
                                // Subsampled: use nearest-exemplar in scaled space
                                data.outer_iter()
                                    .map(|row| {
                                        let x_s = row[0] as f64 / scale_core as f64;
                                        let y_s = row[1] as f64 / scale_acc as f64;
                                        let nearest = model
                                            .cluster_means
                                            .iter()
                                            .enumerate()
                                            .min_by(|(_, a), (_, b)| {
                                                let da = (x_s - a[0]).powi(2)
                                                    + (y_s - a[1]).powi(2);
                                                let db = (x_s - b[0]).powi(2)
                                                    + (y_s - b[1]).powi(2);
                                                da.partial_cmp(&db).unwrap()
                                            })
                                            .map(|(i, _)| i as i32)
                                            .unwrap_or(-1);
                                        if nearest == within_label {
                                            -1i8
                                        } else {
                                            1i8
                                        }
                                    })
                                    .collect()
                            };

                            result = Some((model, train_labels));
                        }
                    }
                }
            }
            Err(_) => {}
        }
        min_cluster_size /= 2;
    }

    result.ok_or_else(|| anyhow::anyhow!("Failed to find distinct clusters in this dataset"))
}
