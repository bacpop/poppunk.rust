mod common;
use common::{canonical_partition, TestSetup, SAMPLES};
use pretty_assertions::assert_eq;
use snapbox::cmd::{self, Command};

/// Build a sketch DB in a temp dir.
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

// ── Threshold model ──────────────────────────────────────────────────────────

/// Smoke test: fit-model (threshold) exits successfully and writes the expected files.
#[test]
fn test_fit_model_threshold_smoke() {
    let setup = TestSetup::new();
    build_db(&setup);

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

    assert!(
        setup.file_exists("model/model_fit.json"),
        "model_fit.json not created"
    );
    assert!(
        setup.file_exists("model/model_graph.json"),
        "model_graph.json not created"
    );
    assert!(
        setup.file_exists("model/model_rep_graph.json"),
        "model_rep_graph.json not created"
    );
    assert!(
        setup.file_exists("model/model_clusters.csv"),
        "model_clusters.csv not created"
    );
}

/// Integration test: threshold cluster partition matches the reference snapshot.
#[test]
fn test_fit_model_threshold_clusters() {
    let setup = TestSetup::new();
    build_db(&setup);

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

    let actual = setup.read_file("model/model_clusters.csv");
    let expected = TestSetup::read_result("threshold_clusters.csv");
    assert_eq!(canonical_partition(&expected), canonical_partition(&actual));
}

// ── DBSCAN model ─────────────────────────────────────────────────────────────

/// Smoke test: fit-model (dbscan) exits successfully and writes the expected files.
#[test]
fn test_fit_model_dbscan_smoke() {
    let setup = TestSetup::new();
    build_db(&setup);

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

    assert!(
        setup.file_exists("model/model_fit.json"),
        "model_fit.json not created"
    );
    assert!(
        setup.file_exists("model/model_graph.json"),
        "model_graph.json not created"
    );
    assert!(
        setup.file_exists("model/model_rep_graph.json"),
        "model_rep_graph.json not created"
    );
    assert!(
        setup.file_exists("model/model_clusters.csv"),
        "model_clusters.csv not created"
    );
}

/// Integration test: dbscan cluster partition matches the reference snapshot.
#[test]
fn test_fit_model_dbscan_clusters() {
    let setup = TestSetup::new();
    build_db(&setup);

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

    let actual = setup.read_file("model/model_clusters.csv");
    let expected = TestSetup::read_result("dbscan_clusters.csv");
    assert_eq!(canonical_partition(&expected), canonical_partition(&actual));
}

// ── Lineage model ─────────────────────────────────────────────────────────────

/// Smoke test: fit-model (lineage) exits successfully and writes the expected files.
#[test]
fn test_fit_model_lineage_smoke() {
    let setup = TestSetup::new();
    build_db(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("fit-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--output")
        .arg(setup.tmp_path("model"))
        .arg("--fit-model")
        .arg("lineage")
        .arg("--ranks")
        .arg("1,2,3")
        .arg("--no-plot")
        .assert()
        .success();

    assert!(
        setup.file_exists("model/model_fit.json"),
        "model_fit.json not created"
    );
    assert!(
        setup.file_exists("model/model_graph.json"),
        "model_graph.json not created"
    );
    assert!(
        setup.file_exists("model/model_clusters.csv"),
        "model_clusters.csv not created"
    );
    assert!(
        setup.file_exists("model/model_rep_graph.json"),
        "model_rep_graph.json not created"
    );
}

/// The lineage fit JSON must have type=lineage.
#[test]
fn test_fit_model_lineage_json_type() {
    let setup = TestSetup::new();
    build_db(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("fit-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--output")
        .arg(setup.tmp_path("model"))
        .arg("--fit-model")
        .arg("lineage")
        .arg("--ranks")
        .arg("1")
        .arg("--no-plot")
        .assert()
        .success();

    let json_str = setup.read_file("model/model_fit.json");
    let val: serde_json::Value = serde_json::from_str(&json_str).expect("JSON parse failed");
    assert_eq!(val["type"].as_str().unwrap_or(""), "lineage");
    assert!(
        val["rank_sparse"].is_object(),
        "rank_sparse missing from JSON"
    );
}

/// Partition validity: all 29 samples present in lineage clusters.
#[test]
fn test_fit_model_lineage_partition_valid() {
    let setup = TestSetup::new();
    build_db(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("fit-model")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--output")
        .arg(setup.tmp_path("model"))
        .arg("--fit-model")
        .arg("lineage")
        .arg("--ranks")
        .arg("1")
        .arg("--no-plot")
        .assert()
        .success();

    let csv = setup.read_file("model/model_clusters.csv");
    let n_rows = csv.lines().count() - 1; // subtract header
    assert_eq!(
        n_rows,
        SAMPLES.len(),
        "Expected {} samples in clusters, got {}",
        SAMPLES.len(),
        n_rows
    );
    for (name, _) in SAMPLES {
        assert!(
            csv.contains(name),
            "Sample {name} missing from lineage clusters"
        );
    }
}
