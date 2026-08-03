//! Save and load model JSON files.

use anyhow::{Context, Result};
use std::path::Path;

use crate::models::ModelFit;

/// Save a model to `<path>`.
pub fn save_model(model: &dyn ModelFit, path: &Path) -> Result<()> {
    let val = model.to_json();
    let f = std::fs::File::create(path)?;
    serde_json::to_writer_pretty(f, &val)?;
    Ok(())
}

/// Add or overwrite the `"representatives"` key in an existing model JSON file.
pub fn save_representatives(model_path: &Path, reps: &[String]) -> Result<()> {
    let f = std::fs::File::open(model_path)
        .with_context(|| format!("Cannot open model JSON: {:?}", model_path))?;
    let mut val: serde_json::Value = serde_json::from_reader(f)?;
    val["representatives"] = serde_json::Value::Array(
        reps.iter()
            .map(|s| serde_json::Value::String(s.clone()))
            .collect(),
    );
    let f = std::fs::File::create(model_path)
        .with_context(|| format!("Cannot write model JSON: {:?}", model_path))?;
    serde_json::to_writer_pretty(f, &val)?;
    Ok(())
}

/// Read the `"representatives"` list from a model JSON file.
/// Returns an error if the key is missing or empty.
pub fn load_representatives(model_path: &Path) -> Result<Vec<String>> {
    let f = std::fs::File::open(model_path)
        .with_context(|| format!("Cannot open model JSON: {:?}", model_path))?;
    let val: serde_json::Value = serde_json::from_reader(f)?;
    let arr = val["representatives"]
        .as_array()
        .with_context(|| {
            format!(
                "\"representatives\" key missing from {:?}. Re-run fit-model or use-model to \
                 generate a model with representatives.",
                model_path
            )
        })?;
    Ok(arr
        .iter()
        .filter_map(|v| v.as_str().map(|s| s.to_string()))
        .collect())
}
