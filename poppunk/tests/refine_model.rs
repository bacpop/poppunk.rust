mod common;
use common::{canonical_partition, TestSetup, SAMPLES};
use pretty_assertions::assert_eq;
use snapbox::cmd::{self, Command};

// ── Shared helpers ────────────────────────────────────────────────────────────

/// Build a sketch database in the temp dir (same pattern as fit_model tests).
fn build_db(setup: &TestSetup) {
    let sfile = setup.create_sfile("samples.txt", SAMPLES);
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("create-db")
        .arg("--s-files")
        .arg(&sfile)
        .arg("--output")
        .arg(setup.tmp_path("db"))
        .arg("--threads")
        .arg("4")
        .arg("--no-plot")
        .assert()
        .success();
}

/// Fit a threshold model on the database.
fn fit_threshold(setup: &TestSetup) {
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("fit-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--output")
        .arg(setup.tmp_path("model"))
        .arg("--fit-model")
        .arg("threshold")
        .arg("--threshold")
        .arg("0.003")
        .arg("--no-plot")
        .assert()
        .success();
}

/// Fit a DBSCAN model on the database.
fn fit_dbscan(setup: &TestSetup) {
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("fit-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--output")
        .arg(setup.tmp_path("model"))
        .arg("--fit-model")
        .arg("dbscan")
        .arg("--no-plot")
        .assert()
        .success();
}

// ── Smoke tests ───────────────────────────────────────────────────────────────

/// Smoke: refine starting from a threshold model exits 0 and writes all four files.
#[test]
fn test_refine_from_threshold_smoke() {
    let setup = TestSetup::new();
    build_db(&setup);
    fit_threshold(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("refine-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("refined"))
        .arg("--no-plot")
        .assert()
        .success();

    assert!(
        setup.file_exists("refined/refined_fit.json"),
        "_fit.json not created"
    );
    assert!(
        setup.file_exists("refined/refined_graph.json"),
        "_graph.json not created"
    );
    assert!(
        setup.file_exists("refined/refined_clusters.csv"),
        "_clusters.csv not created"
    );
    assert!(
        setup.file_exists("refined/refined_rep_graph.json"),
        "_rep_graph.json not created"
    );
}

/// Smoke: refine starting from a DBSCAN model exits 0 and writes all four files.
#[test]
fn test_refine_from_dbscan_smoke() {
    let setup = TestSetup::new();
    build_db(&setup);
    fit_dbscan(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("refine-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("refined"))
        .arg("--no-plot")
        .assert()
        .success();

    assert!(setup.file_exists("refined/refined_fit.json"));
    assert!(setup.file_exists("refined/refined_graph.json"));
    assert!(setup.file_exists("refined/refined_clusters.csv"));
    assert!(setup.file_exists("refined/refined_rep_graph.json"));
}

// ── Refinement modes ──────────────────────────────────────────────────────────

/// All four --indiv-refine modes complete successfully.
#[test]
fn test_refine_modes() {
    let setup = TestSetup::new();
    build_db(&setup);
    fit_threshold(&setup);

    for mode in ["both", "core", "accessory", "unconstrained"] {
        let out_name = format!("refined_{mode}");
        Command::new(cmd::cargo_bin!("poppunk"))
            .arg("refine-model")
            .arg("--ref-db")
            .arg(setup.tmp_path("db"))
            .arg("--model-dir")
            .arg(setup.tmp_path("model"))
            .arg("--output")
            .arg(setup.tmp_path(&out_name))
            .arg("--indiv-refine")
            .arg(mode)
            .arg("--no-plot")
            .assert()
            .success();

        assert!(
            setup.file_exists(format!("{out_name}/{out_name}_fit.json")),
            "mode={mode}: _fit.json missing"
        );
        assert!(
            setup.file_exists(format!("{out_name}/{out_name}_clusters.csv")),
            "mode={mode}: _clusters.csv missing"
        );
    }
}

// ── Manual start / end ────────────────────────────────────────────────────────

/// --manual-start and --manual-end are accepted without error.
#[test]
fn test_refine_manual_start() {
    let setup = TestSetup::new();
    build_db(&setup);
    fit_threshold(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("refine-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("refined_manual"))
        .arg("--manual-start")
        .arg("0.001")
        .arg("0.001")
        .arg("--manual-end")
        .arg("0.5")
        .arg("0.5")
        .arg("--no-plot")
        .assert()
        .success();

    assert!(setup.file_exists("refined_manual/refined_manual_clusters.csv"));
}

// ── Overwrite behaviour ───────────────────────────────────────────────────────

/// A second run without --overwrite fails.
#[test]
fn test_refine_no_overwrite() {
    let setup = TestSetup::new();
    build_db(&setup);
    fit_threshold(&setup);

    // First run succeeds
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("refine-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("refined"))
        .arg("--no-plot")
        .assert()
        .success();

    // Second run without --overwrite should fail
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("refine-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("refined"))
        .arg("--no-plot")
        .assert()
        .failure();
}

/// A second run with --overwrite succeeds.
#[test]
fn test_refine_overwrite() {
    let setup = TestSetup::new();
    build_db(&setup);
    fit_threshold(&setup);

    for _ in 0..2 {
        Command::new(cmd::cargo_bin!("poppunk"))
            .arg("refine-model")
            .arg("--ref-db")
            .arg(setup.tmp_path("db"))
            .arg("--model-dir")
            .arg(setup.tmp_path("model"))
            .arg("--output")
            .arg(setup.tmp_path("refined"))
            .arg("--overwrite")
            .arg("--no-plot")
            .assert()
            .success();
    }
}

// ── Partition quality ─────────────────────────────────────────────────────────

/// The refined clusters form a valid partition of all 29 reference samples.
#[test]
fn test_refine_cluster_partition() {
    let setup = TestSetup::new();
    build_db(&setup);
    fit_threshold(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("refine-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("refined"))
        .arg("--no-plot")
        .assert()
        .success();

    let csv = setup.read_file("refined/refined_clusters.csv");
    let partition = canonical_partition(&csv);

    // All 29 samples should appear exactly once across all clusters
    let all_samples: Vec<String> = partition.iter().flatten().cloned().collect();
    assert_eq!(
        all_samples.len(),
        29,
        "Expected 29 samples in refined clusters, got {}",
        all_samples.len()
    );

    // No sample should appear in more than one cluster
    let unique: std::collections::HashSet<_> = all_samples.iter().collect();
    assert_eq!(
        unique.len(),
        all_samples.len(),
        "Some samples appear in multiple clusters"
    );
}

/// The refined fit.json contains the expected fields for a threshold model.
#[test]
fn test_refine_fit_json_structure() {
    let setup = TestSetup::new();
    build_db(&setup);
    fit_threshold(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("refine-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("refined"))
        .arg("--no-plot")
        .assert()
        .success();

    let json_str = setup.read_file("refined/refined_fit.json");
    let val: serde_json::Value =
        serde_json::from_str(&json_str).expect("refined_fit.json is not valid JSON");

    assert_eq!(val["type"], "threshold", "model type should be 'threshold'");
    assert!(
        val["params"]["core_threshold"].is_number(),
        "core_threshold should be a number"
    );
    assert!(
        val["params"]["acc_threshold"].is_number(),
        "acc_threshold should be a number"
    );
    // slope=2 for 'both' (default) mode
    assert_eq!(
        val["params"]["slope"], 2,
        "slope should be 2 for 'both' mode"
    );
}

// ── Partition regression (DBSCAN start) ───────────────────────────────────────
//
// These tests fit a DBSCAN model first (so that `boundary_means()` returns the
// stored cluster centroids in normalised space, matching Python's refine search
// line) and then verify the refined partition against a stored reference snapshot.
//
// The snapshots represent Rust's own deterministic output and serve as regression
// guards.  They differ slightly from Python PopPUNK because the two HDBSCAN
// libraries (scikit-learn-contrib vs the Rust hdbscan crate) produce marginally
// different cluster centroids; Python-parity comparisons will be added separately
// once a cluster-level equivalence criterion is agreed.

/// Refine from DBSCAN (both / slope=2): partition matches the reference snapshot.
#[test]
fn test_refine_dbscan_both_partition() {
    let setup = TestSetup::new();
    build_db(&setup);
    fit_dbscan(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("refine-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("refined"))
        .arg("--no-plot")
        .assert()
        .success();

    let actual = setup.read_file("refined/refined_clusters.csv");
    let expected = TestSetup::read_result("refine_both_clusters.csv");
    assert_eq!(
        canonical_partition(&expected),
        canonical_partition(&actual),
        "refine (both) partition differs from stored snapshot"
    );
}

/// Refine from DBSCAN (core / slope=0): partition matches the reference snapshot.
#[test]
fn test_refine_dbscan_core_partition() {
    let setup = TestSetup::new();
    build_db(&setup);
    fit_dbscan(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("refine-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("refined"))
        .arg("--indiv-refine")
        .arg("core")
        .arg("--no-plot")
        .assert()
        .success();

    let actual = setup.read_file("refined/refined_clusters.csv");
    let expected = TestSetup::read_result("refine_core_clusters.csv");
    assert_eq!(
        canonical_partition(&expected),
        canonical_partition(&actual),
        "refine (core) partition differs from stored snapshot"
    );
}

/// Refine from DBSCAN (accessory / slope=1): partition matches the reference snapshot.
#[test]
fn test_refine_dbscan_accessory_partition() {
    let setup = TestSetup::new();
    build_db(&setup);
    fit_dbscan(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("refine-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("refined"))
        .arg("--indiv-refine")
        .arg("accessory")
        .arg("--no-plot")
        .assert()
        .success();

    let actual = setup.read_file("refined/refined_clusters.csv");
    let expected = TestSetup::read_result("refine_accessory_clusters.csv");
    assert_eq!(
        canonical_partition(&expected),
        canonical_partition(&actual),
        "refine (accessory) partition differs from stored snapshot"
    );
}
