mod common;
use common::{canonical_partition, TestSetup, SAMPLES};
use pretty_assertions::assert_eq;
use snapbox::cmd::{self, Command};

/// Build a sketch DB and fit a threshold model in a temp dir.
fn build_db_and_model(setup: &TestSetup) {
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
}

/// Smoke test: use-model exits successfully and writes the 5 expected files.
#[test]
fn test_use_model_smoke() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("use-model")
        .arg("--sketch-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("out"))
        .assert()
        .success();

    assert!(
        setup.file_exists("out/out_fit.json"),
        "out_fit.json not created"
    );
    assert!(
        setup.file_exists("out/out_graph.json"),
        "out_graph.json not created"
    );
    assert!(
        setup.file_exists("out/out_clusters.csv"),
        "out_clusters.csv not created"
    );
    assert!(
        setup.file_exists("out/out_rep_graph.json"),
        "out_rep_graph.json not created"
    );
    assert!(setup.file_exists("out/out.skm"), "out.skm not created");
    assert!(setup.file_exists("out/out.skd"), "out.skd not created");
}

/// The cluster partition from use-model must match the original fit-model partition.
#[test]
fn test_use_model_clusters_match_fit_model() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("use-model")
        .arg("--sketch-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("out"))
        .assert()
        .success();

    let actual = setup.read_file("out/out_clusters.csv");
    let expected = TestSetup::read_result("threshold_clusters.csv");
    assert_eq!(
        canonical_partition(&expected),
        canonical_partition(&actual),
        "use-model partition differs from fit-model partition"
    );
}

/// Second run without --overwrite must fail.
#[test]
fn test_use_model_no_overwrite_fails() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("use-model")
        .arg("--sketch-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("out"))
        .assert()
        .success();

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("use-model")
        .arg("--sketch-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("out"))
        .assert()
        .failure();
}

/// Second run with --overwrite must succeed.
#[test]
fn test_use_model_overwrite_succeeds() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("use-model")
        .arg("--sketch-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("out"))
        .assert()
        .success();

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("use-model")
        .arg("--sketch-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("out"))
        .arg("--overwrite")
        .assert()
        .success();
}
