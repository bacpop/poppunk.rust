#![allow(dead_code)]

use assert_fs::TempDir;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// 29 reference samples backed by compressed FASTA fixtures (name, filename).
pub const SAMPLES: &[(&str, &str)] = &[
    ("12754_4#89_partial", "12754_4#89.partial.contigs_velvet.fa.bz2"),
    ("12673_8#43", "12673_8#43.contigs_velvet.fa.bz2"),
    ("19183_4#69", "19183_4#69.contigs_velvet.fa.bz2"),
    ("12754_5#76", "12754_5#76.contigs_velvet.fa.bz2"),
    ("12754_5#57", "12754_5#57.contigs_velvet.fa.bz2"),
    ("19183_4#59", "19183_4#59.contigs_velvet.fa.bz2"),
    ("19183_4#63", "19183_4#63.contigs_velvet.fa.bz2"),
    ("12754_4#77", "12754_4#77.contigs_velvet.fa.bz2"),
    ("19183_4#55", "19183_4#55.contigs_velvet.fa.bz2"),
    ("12754_4#85", "12754_4#85.contigs_velvet.fa.bz2"),
    ("12754_4#71", "12754_4#71.contigs_velvet.fa.bz2"),
    ("19183_4#57", "19183_4#57.contigs_velvet.fa.bz2"),
    ("19183_4#48", "19183_4#48.contigs_velvet.fa.bz2"),
    ("12754_5#88", "12754_5#88.contigs_velvet.fa.bz2"),
    ("19183_4#67", "19183_4#67.contigs_velvet.fa.bz2"),
    ("12754_5#16", "12754_5#16.contigs_velvet.fa.bz2"),
    ("12754_5#37", "12754_5#37.contigs_velvet.fa.bz2"),
    ("12673_8#24", "12673_8#24.contigs_velvet.fa.bz2"),
    ("12754_4#79", "12754_4#79.contigs_velvet.fa.bz2"),
    ("19183_4#66", "19183_4#66.contigs_velvet.fa.bz2"),
    ("12754_5#73", "12754_5#73.contigs_velvet.fa.bz2"),
    ("12754_5#78", "12754_5#78.contigs_velvet.fa.bz2"),
    ("19183_4#54", "19183_4#54.contigs_velvet.fa.bz2"),
    ("12754_5#71", "12754_5#71.contigs_velvet.fa.bz2"),
    ("12754_5#55", "12754_5#55.contigs_velvet.fa.bz2"),
    ("19183_4#61", "19183_4#61.contigs_velvet.fa.bz2"),
    ("12673_8#34", "12673_8#34.contigs_velvet.fa.bz2"),
    ("19183_4#70", "19183_4#70.contigs_velvet.fa.bz2"),
    ("12754_4#89", "12754_4#89.contigs_velvet.fa.bz2"),
];

/// 5 query samples (underscore names, reusing the reference FASTA fixtures).
pub const QUERIES: &[(&str, &str)] = &[
    ("12673_8_43", "12673_8#43.contigs_velvet.fa.bz2"),
    ("19183_4_69", "19183_4#69.contigs_velvet.fa.bz2"),
    ("12754_5_76", "12754_5#76.contigs_velvet.fa.bz2"),
    ("12754_5_57", "12754_5#57.contigs_velvet.fa.bz2"),
    ("19183_4_59", "19183_4#59.contigs_velvet.fa.bz2"),
];

pub struct TestSetup {
    pub tmp: TempDir,
}

impl TestSetup {
    pub fn new() -> Self {
        Self {
            tmp: TempDir::new().expect("failed to create temp dir"),
        }
    }

    /// Absolute path to this crate's checked-in compressed FASTA fixtures.
    pub fn test_data_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("test")
    }

    /// Absolute path to the reference snapshot directory.
    pub fn results_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("test_results_correct")
    }

    /// Path within the temp directory.
    pub fn tmp_path(&self, relative: impl AsRef<Path>) -> PathBuf {
        self.tmp.path().join(relative)
    }

    /// Check whether a path exists within the temp directory.
    pub fn file_exists(&self, relative: impl AsRef<Path>) -> bool {
        self.tmp.path().join(relative).exists()
    }

    /// Read a file from the temp directory as a string.
    pub fn read_file(&self, relative: impl AsRef<Path>) -> String {
        fs::read_to_string(self.tmp.path().join(relative)).expect("failed to read file")
    }

    /// Read a file from the reference results directory as a string.
    pub fn read_result(name: &str) -> String {
        fs::read_to_string(Self::results_dir().join(name))
            .unwrap_or_else(|e| panic!("failed to read result {name}: {e}"))
    }

    /// Write an s-file (sample file) to the temp directory with absolute paths to test FASTAs.
    pub fn create_sfile(&self, name: &str, samples: &[(&str, &str)]) -> PathBuf {
        let test_data = Self::test_data_dir();
        let sfile_path = self.tmp.path().join(name);
        let content = samples
            .iter()
            .map(|(sample, fa)| format!("{}\t{}", sample, test_data.join(fa).display()))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(&sfile_path, content + "\n").expect("failed to write sfile");
        sfile_path
    }
}

// ── Partition equivalence ────────────────────────────────────────────────────

/// Parse a clusters CSV (Taxon,Cluster) into a map from cluster → sorted list of taxa.
fn parse_partition(csv: &str) -> HashMap<String, Vec<String>> {
    let mut map: HashMap<String, Vec<String>> = HashMap::new();
    let mut lines = csv.lines();
    lines.next(); // skip header
    for line in lines {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some((taxon, cluster)) = line.split_once(',') {
            map.entry(cluster.trim().to_string())
                .or_default()
                .push(taxon.trim().to_string());
        }
    }
    map
}

/// Canonical representation of a partition: sorted list of sorted member lists.
/// Two CSVs represent the same partition iff their canonical forms are equal.
pub fn canonical_partition(csv: &str) -> Vec<Vec<String>> {
    let mut groups: Vec<Vec<String>> = parse_partition(csv)
        .into_values()
        .map(|mut v| {
            v.sort();
            v
        })
        .collect();
    groups.sort();
    groups
}
