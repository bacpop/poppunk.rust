use anyhow::Result;
use ndarray::Array2;
use std::path::Path;

pub mod dbscan;
pub mod lineage;
pub mod refine;
pub mod threshold;

/// Trait for all cluster models.
pub trait ModelFit: Send + Sync {
    fn model_type(&self) -> &'static str;
    fn within_label(&self) -> i8;
    /// Assign each distance row to within (-1) or between (1) class.
    fn assign(&self, dist_mat: &Array2<f32>) -> Vec<i8>;
    fn to_json(&self) -> serde_json::Value;

    /// Return the (within-strain, between-strain) centroids for the refine-model search line,
    /// in **scaled** (0-1) space (when `data_scale()` is Some) or in actual distance space
    /// (when `data_scale()` is None).
    ///
    /// Models that store explicit cluster centroids (e.g. DBSCAN) should override both
    /// this method and `data_scale()`.  The default returns `None`, causing `refine-model`
    /// to fall back to computing centroids as the pair-average of within/between-labelled
    /// distances (in unscaled space).
    fn boundary_means(&self) -> Option<([f64; 2], [f64; 2])> {
        None
    }

    /// Return the scale factors [core_scale, acc_scale] used to normalise distances to [0, 1].
    /// When Some, `refine-model` will normalise the distance data and centroids before the
    /// grid search and un-normalise the resulting intercepts afterwards — matching Python's
    /// behaviour where the entire search is performed in normalised space.
    fn data_scale(&self) -> Option<[f64; 2]> {
        None
    }

    /// Return an explicit edge list for models (like lineage) that store edges directly.
    /// When Some, network construction uses this edge list instead of `assign()`.
    fn edge_list(&self) -> Option<Vec<(u32, u32)>> {
        None
    }

    /// Number of spatial clusters (for DBSCAN plots). Default 0.
    fn n_clusters(&self) -> usize {
        0
    }
}

/// Load a model from a JSON file by dispatching on "type" field.
pub fn load_model(path: &Path) -> Result<Box<dyn ModelFit>> {
    let f = std::fs::File::open(path)?;
    let val: serde_json::Value = serde_json::from_reader(f)?;
    let model_type = val["type"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("Model JSON missing 'type' field"))?;
    match model_type {
        "threshold" => {
            let m = threshold::ThresholdModel::from_json(&val)?;
            Ok(Box::new(m))
        }
        "dbscan" => {
            let m = dbscan::DbscanModel::from_json(&val)?;
            Ok(Box::new(m))
        }
        "lineage" => {
            let m = lineage::LineageModel::from_json(&val)?;
            Ok(Box::new(m))
        }
        other => anyhow::bail!("Unknown model type: {other}"),
    }
}
