//! Read/write Rust-native distance matrix format.
//!
//! Format: `<prefix>.dists/` directory
//!   - `metadata.json`: {"ref_names": [...], "query_names": [...], "is_self": true, "n_pairs": N}
//!   - `distances.bin`: raw little-endian f32, row-major, shape (n_pairs, 2)
//!
//! Cross-distance matrices are reference-outer and query-inner, matching
//! sketchlib. This new repository has no legacy query-outer `.dists` files;
//! supporting or detecting that retired layout is intentionally out of scope.

use anyhow::{Context, Result};
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::Path;

use crate::distances::DistanceMatrix;

#[derive(Serialize, Deserialize)]
struct DistMetadata {
    ref_names: Vec<String>,
    query_names: Vec<String>,
    is_self: bool,
    n_pairs: usize,
}

impl DistanceMatrix {
    /// Write distance matrix to `<prefix>.dists/` directory.
    pub fn write(&self, prefix: &Path) -> Result<()> {
        let dir = prefix.with_extension("dists");
        std::fs::create_dir_all(&dir)?;

        // Write metadata
        let meta = DistMetadata {
            ref_names: self.ref_names.clone(),
            query_names: self.query_names.clone(),
            is_self: self.is_self,
            n_pairs: self.n_pairs(),
        };
        let meta_path = dir.join("metadata.json");
        let f = std::fs::File::create(&meta_path)?;
        serde_json::to_writer_pretty(f, &meta)?;

        // Write binary distances
        let bin_path = dir.join("distances.bin");
        let mut f = std::fs::File::create(&bin_path)?;
        for row in self.data.outer_iter() {
            for &val in row.iter() {
                f.write_all(&val.to_le_bytes())?;
            }
        }
        Ok(())
    }

    /// Read distance matrix from `<prefix>.dists/` directory.
    pub fn read(prefix: &Path) -> Result<Self> {
        let dir = prefix.with_extension("dists");
        let meta_path = dir.join("metadata.json");
        let f = std::fs::File::open(&meta_path)
            .with_context(|| format!("Cannot open {}", meta_path.display()))?;
        let meta: DistMetadata = serde_json::from_reader(f)?;

        let bin_path = dir.join("distances.bin");
        let mut f = std::fs::File::open(&bin_path)
            .with_context(|| format!("Cannot open {}", bin_path.display()))?;

        let n_pairs = meta.n_pairs;
        let mut data = Array2::<f32>::zeros((n_pairs, 2));
        let mut buf = [0u8; 4];
        for mut row in data.outer_iter_mut() {
            for val in row.iter_mut() {
                f.read_exact(&mut buf)?;
                *val = f32::from_le_bytes(buf);
            }
        }

        Ok(DistanceMatrix::new(
            data,
            meta.ref_names,
            meta.query_names,
            meta.is_self,
        ))
    }
}
