mod common;
use common::{canonical_partition, TestSetup, SAMPLES};
use pretty_assertions::assert_eq;
use snapbox::cmd::{self, Command};

/// Build a 24-sample ref DB, fit a model, apply use-model, assign 5 queries,
/// then update-db to produce a combined 29-sample DB.
fn build_incremental(setup: &TestSetup) {
    // create-db on first 24 samples
    let sfile24 = setup.create_sfile("samples24.txt", &SAMPLES[..24]);
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("create-db")
        .arg("--s-files")
        .arg(&sfile24)
        .arg("--output")
        .arg(setup.tmp_path("db24"))
        .arg("--threads")
        .arg("4")
        .arg("--no-plot")
        .assert()
        .success();

    // fit-model on db24
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("fit-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db24"))
        .arg("--output")
        .arg(setup.tmp_path("model24"))
        .arg("--fit-model")
        .arg("threshold")
        .arg("--threshold")
        .arg("0.003")
        .arg("--no-plot")
        .assert()
        .success();

    // use-model to produce a complete ref24 directory
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("use-model")
        .arg("--sketch-db")
        .arg(setup.tmp_path("db24"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model24"))
        .arg("--output")
        .arg(setup.tmp_path("ref24"))
        .arg("--threads")
        .arg("4")
        .assert()
        .success();

    // assign last 5 samples as queries
    let qfile = setup.create_sfile("queries5.txt", &SAMPLES[24..]);
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("assign")
        .arg("--db")
        .arg(setup.tmp_path("ref24"))
        .arg("--query")
        .arg(&qfile)
        .arg("--output")
        .arg(setup.tmp_path("assign24"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model24"))
        .arg("--threads")
        .arg("4")
        .assert()
        .success();
}

/// Smoke test: update-db exits 0 and writes expected files.
#[test]
fn test_update_db_smoke() {
    let setup = TestSetup::new();
    build_incremental(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("update-db")
        .arg("--ref-db")
        .arg(setup.tmp_path("ref24"))
        .arg("--query-db")
        .arg(setup.tmp_path("assign24"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model24"))
        .arg("--output")
        .arg(setup.tmp_path("updated"))
        .arg("--threads")
        .arg("4")
        .assert()
        .success();

    assert!(
        setup.file_exists("updated/updated.skm"),
        "updated.skm not created"
    );
    assert!(
        setup.file_exists("updated/updated.skd"),
        "updated.skd not created"
    );
    assert!(
        setup.file_exists("updated/updated_clusters.csv"),
        "updated_clusters.csv not created"
    );
    assert!(
        setup.file_exists("updated/updated_rep_graph.json"),
        "updated_rep_graph.json not created"
    );
    assert!(
        setup.file_exists("updated/updated_fit.json"),
        "updated_fit.json not created"
    );
}

/// All 29 samples must be present in the final partition.
#[test]
fn test_update_db_all_samples_present() {
    let setup = TestSetup::new();
    build_incremental(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("update-db")
        .arg("--ref-db")
        .arg(setup.tmp_path("ref24"))
        .arg("--query-db")
        .arg(setup.tmp_path("assign24"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model24"))
        .arg("--output")
        .arg(setup.tmp_path("updated"))
        .arg("--threads")
        .arg("4")
        .assert()
        .success();

    let csv = setup.read_file("updated/updated_clusters.csv");
    let n_rows = csv.lines().count() - 1; // subtract header
    assert_eq!(
        n_rows, 29,
        "Expected 29 samples in clusters.csv, got {n_rows}"
    );
    // Check each of the last 5 samples appear
    for (name, _) in &SAMPLES[24..] {
        assert!(
            csv.contains(name),
            "Sample {name} missing from updated_clusters.csv"
        );
    }
}

/// No-overwrite fails on second run.
#[test]
fn test_update_db_no_overwrite_fails() {
    let setup = TestSetup::new();
    build_incremental(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("update-db")
        .arg("--ref-db")
        .arg(setup.tmp_path("ref24"))
        .arg("--query-db")
        .arg(setup.tmp_path("assign24"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model24"))
        .arg("--output")
        .arg(setup.tmp_path("updated"))
        .arg("--threads")
        .arg("4")
        .assert()
        .success();

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("update-db")
        .arg("--ref-db")
        .arg(setup.tmp_path("ref24"))
        .arg("--query-db")
        .arg(setup.tmp_path("assign24"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model24"))
        .arg("--output")
        .arg(setup.tmp_path("updated"))
        .arg("--threads")
        .arg("4")
        .assert()
        .failure();
}

/// Fast mode: smoke test passes.
#[test]
fn test_update_db_fast_mode() {
    let setup = TestSetup::new();
    build_incremental(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("update-db")
        .arg("--ref-db")
        .arg(setup.tmp_path("ref24"))
        .arg("--query-db")
        .arg(setup.tmp_path("assign24"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model24"))
        .arg("--output")
        .arg(setup.tmp_path("updated-fast"))
        .arg("--update-db-mode")
        .arg("fast")
        .arg("--threads")
        .arg("4")
        .assert()
        .success();

    assert!(setup.file_exists("updated-fast/updated-fast_clusters.csv"));
}

/// Regression test: incremental workflow produces same partition as all-at-once fit.
#[test]
fn test_update_db_matches_full_fit() {
    let setup = TestSetup::new();

    // All-at-once: fit model on all 29 samples
    let sfile_all = setup.create_sfile("samples_all.txt", SAMPLES);
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("create-db")
        .arg("--s-files")
        .arg(&sfile_all)
        .arg("--output")
        .arg(setup.tmp_path("db_all"))
        .arg("--threads")
        .arg("4")
        .arg("--no-plot")
        .assert()
        .success();
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("fit-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db_all"))
        .arg("--output")
        .arg(setup.tmp_path("full"))
        .arg("--fit-model")
        .arg("threshold")
        .arg("--threshold")
        .arg("0.003")
        .arg("--no-plot")
        .assert()
        .success();

    // Incremental: 24 + 5
    build_incremental(&setup);
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("update-db")
        .arg("--ref-db")
        .arg(setup.tmp_path("ref24"))
        .arg("--query-db")
        .arg(setup.tmp_path("assign24"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model24"))
        .arg("--output")
        .arg(setup.tmp_path("updated"))
        .arg("--threads")
        .arg("4")
        .assert()
        .success();

    let full_csv = setup.read_file("full/full_clusters.csv");
    let updated_csv = setup.read_file("updated/updated_clusters.csv");

    assert_eq!(
        canonical_partition(&full_csv),
        canonical_partition(&updated_csv),
        "Incremental update-db partition differs from all-at-once fit"
    );
}
