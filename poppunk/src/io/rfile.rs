//! Parse tab-delimited r-files (reference file lists).
//!
//! Format: one entry per line, tab-separated.
//! Column 1: sample name
//! Column 2+: file paths (FASTA files)

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// Parse an r-file and return (name, file_paths) pairs.
pub fn parse_rfile(path: &Path) -> Result<Vec<(String, Vec<PathBuf>)>> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read r-file: {}", path.display()))?;
    let mut entries = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.is_empty() {
            continue;
        }
        let name = parts[0].to_string();
        let files: Vec<PathBuf> = parts[1..].iter().map(|s| PathBuf::from(s)).collect();
        entries.push((name, files));
    }
    Ok(entries)
}
