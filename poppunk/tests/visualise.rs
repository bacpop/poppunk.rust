mod common;
use common::{TestSetup, SAMPLES};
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

/// Smoke test: visualise --no-plot exits 0 and writes TSV files.
#[test]
fn test_visualise_no_plot_smoke() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("visualise")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("viz"))
        .arg("--no-plot")
        .assert()
        .success();

    assert!(
        setup.file_exists("viz/viz_distances.tsv"),
        "viz_distances.tsv not created"
    );
    assert!(
        setup.file_exists("viz/viz_clusters.tsv"),
        "viz_clusters.tsv not created"
    );
}

/// MST edges file has N-1 edges for N samples (MST property).
#[test]
fn test_visualise_mst_edges() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("visualise")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("viz"))
        .arg("--tree")
        .arg("mst")
        .arg("--no-plot")
        .assert()
        .success();

    assert!(
        setup.file_exists("viz/viz_mst_edges.tsv"),
        "viz_mst_edges.tsv not created"
    );

    let content = setup.read_file("viz/viz_mst_edges.tsv");
    // Header + N-1 edges for N=29 samples → 29 lines total
    let n_data_rows = content.lines().count() - 1; // subtract header
    assert_eq!(
        n_data_rows,
        SAMPLES.len() - 1,
        "MST should have N-1 = {} edges for {} samples, got {}",
        SAMPLES.len() - 1,
        SAMPLES.len(),
        n_data_rows
    );
}

/// PHYLIP file has correct header (N samples).
#[test]
fn test_visualise_phylip_header() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("visualise")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("viz"))
        .arg("--tree")
        .arg("nj")
        .arg("--no-plot")
        .assert()
        .success();

    assert!(
        setup.file_exists("viz/viz_core_dists.phylip"),
        "viz_core_dists.phylip not created"
    );

    let content = setup.read_file("viz/viz_core_dists.phylip");
    let first_line = content.lines().next().unwrap_or("").trim();
    let n: usize = first_line.parse().expect("First PHYLIP line should be N");
    assert_eq!(
        n,
        SAMPLES.len(),
        "PHYLIP header N should be {}",
        SAMPLES.len()
    );
}

/// Overwrite: second run without --overwrite fails.
#[test]
fn test_visualise_no_overwrite_fails() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("visualise")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("viz"))
        .arg("--no-plot")
        .assert()
        .success();

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("visualise")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("viz"))
        .arg("--no-plot")
        .assert()
        .failure();
}

/// Fallback: visualise still succeeds when the .dists/ directory has been removed.
#[test]
fn test_visualise_recomputes_when_no_dists() {
    use std::fs;
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    // Remove the .dists/ directory to force fallback recompute
    let dists_dir = setup.tmp_path("db").join("db.dists");
    if dists_dir.exists() {
        fs::remove_dir_all(&dists_dir).expect("failed to remove dists dir");
    }

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("visualise")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--output")
        .arg(setup.tmp_path("viz"))
        .arg("--no-plot")
        .assert()
        .success();

    assert!(
        setup.file_exists("viz/viz_distances.tsv"),
        "viz_distances.tsv not created after fallback recompute"
    );
    assert!(
        setup.file_exists("viz/viz_clusters.tsv"),
        "viz_clusters.tsv not created after fallback recompute"
    );
}
