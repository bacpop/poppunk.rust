use anyhow::anyhow;
use anyhow::Result;
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::ModelFit;
use crate::boundary::assign_threshold;

/// Simple core/accessory threshold model.
///
/// For the initial fit (threshold model), `slope=0` and `acc_threshold=0.0`.
/// After refinement, `slope=2` and both thresholds are set.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThresholdModel {
    pub core_threshold: f32, // x_max
    pub acc_threshold: f32,  // y_max (0.0 for slope=0 fits)
    pub slope: i32,
}

impl ThresholdModel {
    /// Create a simple core-distance threshold model (slope=0).
    pub fn new(core_threshold: f32) -> Self {
        ThresholdModel {
            core_threshold,
            acc_threshold: 0.0,
            slope: 0,
        }
    }

    /// Create a refined boundary model with explicit x_max, y_max and slope.
    pub fn with_boundary(x_max: f32, y_max: f32, slope: i32) -> Self {
        ThresholdModel {
            core_threshold: x_max,
            acc_threshold: y_max,
            slope,
        }
    }

    pub fn from_json(val: &Value) -> Result<Self> {
        let params = &val["params"];
        let core_threshold = params["core_threshold"]
            .as_f64()
            .ok_or_else(|| anyhow!("Missing core_threshold"))? as f32;
        let acc_threshold = params["acc_threshold"].as_f64().unwrap_or(0.0) as f32;
        let slope = params["slope"].as_i64().unwrap_or(0) as i32;
        Ok(ThresholdModel {
            core_threshold,
            acc_threshold,
            slope,
        })
    }
}

impl ModelFit for ThresholdModel {
    fn model_type(&self) -> &'static str {
        "threshold"
    }

    fn within_label(&self) -> i8 {
        -1
    }

    fn assign(&self, dist_mat: &Array2<f32>) -> Vec<i8> {
        let raw = assign_threshold(
            dist_mat,
            self.slope,
            self.core_threshold,
            self.acc_threshold,
            1,
        );
        raw.iter().map(|&v| v as i8).collect()
    }

    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "threshold",
            "version": "1",
            "params": {
                "core_threshold": self.core_threshold,
                "acc_threshold": self.acc_threshold,
                "slope": self.slope,
            }
        })
    }
}
