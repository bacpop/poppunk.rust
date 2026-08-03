mod common;
use common::{canonical_partition, TestSetup, QUERIES, SAMPLES};
use pretty_assertions::assert_eq;
use snapbox::cmd::{self, Command};

/// Build a sketch DB, fit a threshold model, then create a bundle.
/// Returns the setup so callers can run further commands against it.
fn build_db_model_and_bundle(setup: &TestSetup) {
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

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("bundle")
        .arg("--db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("bundle"))
        .assert()
        .success();
}

/// Smoke test: bundle exits 0 and all seven expected files are present.
#[test]
fn test_bundle_smoke() {
    let setup = TestSetup::new();
    build_db_model_and_bundle(&setup);

    for file in &[
        "bundle/db.skm",
        "bundle/db.skd",
        "bundle/model.json",
        "bundle/network.json",
        "bundle/rep_network.json",
        "bundle/clusters.csv",
        "bundle/manifest.json",
    ] {
        assert!(setup.file_exists(file), "missing bundle file: {file}");
    }
}

/// manifest.json must be valid JSON containing `"bundle_version": 1`.
#[test]
fn test_bundle_has_manifest() {
    let setup = TestSetup::new();
    build_db_model_and_bundle(&setup);

    let manifest_str = setup.read_file("bundle/manifest.json");
    let manifest: serde_json::Value =
        serde_json::from_str(&manifest_str).expect("manifest.json is not valid JSON");
    assert_eq!(
        manifest["bundle_version"].as_u64(),
        Some(1),
        "bundle_version should be 1"
    );
    assert!(
        manifest.get("poppunk_version").is_some(),
        "manifest missing poppunk_version"
    );
    assert!(
        manifest.get("created_from_db").is_some(),
        "manifest missing created_from_db"
    );
    assert!(
        manifest.get("created_from_model").is_some(),
        "manifest missing created_from_model"
    );
}

/// Second bundle run without --overwrite should fail.
#[test]
fn test_bundle_no_overwrite() {
    let setup = TestSetup::new();
    build_db_model_and_bundle(&setup); // first run succeeds

    // Second run without --overwrite
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("bundle")
        .arg("--db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("bundle"))
        .assert()
        .failure();
}

/// Second bundle run with --overwrite should succeed.
#[test]
fn test_bundle_overwrite() {
    let setup = TestSetup::new();
    build_db_model_and_bundle(&setup); // first run

    // Second run with --overwrite
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("bundle")
        .arg("--db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("bundle"))
        .arg("--overwrite")
        .assert()
        .success();

    // All files still present after overwrite
    assert!(setup.file_exists("bundle/manifest.json"));
    assert!(setup.file_exists("bundle/model.json"));
}

/// Smoke test: `poppunk assign --bundle` exits 0 and writes the expected files.
#[test]
fn test_assign_from_bundle_smoke() {
    let setup = TestSetup::new();
    build_db_model_and_bundle(&setup);

    let qfile = setup.create_sfile("queries.txt", QUERIES);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("assign")
        .arg("--bundle")
        .arg(setup.tmp_path("bundle"))
        .arg("--query")
        .arg(&qfile)
        .arg("--output")
        .arg(setup.tmp_path("assign_b"))
        .arg("--threads")
        .arg("4")
        .assert()
        .success();

    assert!(
        setup.file_exists("assign_b/assign_b_clusters.csv"),
        "assign_b_clusters.csv not created"
    );
    assert!(
        setup.file_exists("assign_b/assign_b.skm"),
        "assign_b.skm not created"
    );
    assert!(
        setup.file_exists("assign_b/assign_b.skd"),
        "assign_b.skd not created"
    );
}

/// Integration test: partition from `--bundle` assign equals partition from `--db` assign.
#[test]
fn test_assign_from_bundle_clusters() {
    let setup = TestSetup::new();
    build_db_model_and_bundle(&setup);

    let qfile = setup.create_sfile("queries.txt", QUERIES);

    // Assign via --db (reference)
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("assign")
        .arg("--db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--query")
        .arg(&qfile)
        .arg("--output")
        .arg(setup.tmp_path("assign_db"))
        .arg("--threads")
        .arg("4")
        .assert()
        .success();

    // Assign via --bundle
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("assign")
        .arg("--bundle")
        .arg(setup.tmp_path("bundle"))
        .arg("--query")
        .arg(&qfile)
        .arg("--output")
        .arg(setup.tmp_path("assign_b"))
        .arg("--threads")
        .arg("4")
        .assert()
        .success();

    let via_db = setup.read_file("assign_db/assign_db_clusters.csv");
    let via_bundle = setup.read_file("assign_b/assign_b_clusters.csv");
    assert_eq!(
        canonical_partition(&via_db),
        canonical_partition(&via_bundle),
        "partition from --bundle differs from --db"
    );
}

/// Passing both --bundle and --db must produce a non-zero exit.
#[test]
fn test_assign_bundle_and_db_conflict() {
    let setup = TestSetup::new();
    build_db_model_and_bundle(&setup);

    let qfile = setup.create_sfile("queries.txt", QUERIES);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("assign")
        .arg("--db")
        .arg(setup.tmp_path("db"))
        .arg("--bundle")
        .arg(setup.tmp_path("bundle"))
        .arg("--query")
        .arg(&qfile)
        .arg("--output")
        .arg(setup.tmp_path("assign_conflict"))
        .assert()
        .failure();
}
