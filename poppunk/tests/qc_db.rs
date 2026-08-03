mod common;
use common::{TestSetup, SAMPLES};
use pretty_assertions::assert_eq;
use sketchlib::sketch::multisketch::MultiSketch;
use snapbox::cmd::{self, Command};

/// Build a sketch DB in a temp dir, returning its path.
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

fn sample_names(prefix: &std::path::Path) -> Vec<String> {
    MultiSketch::load(&prefix.to_string_lossy())
        .expect("failed to load sketch database")
        .sketch_metadata()
        .iter()
        .map(|sketch| sketch.name().to_string())
        .collect()
}

/// Smoke test: qc-db exits successfully.
#[test]
fn test_qc_db_smoke() {
    let setup = TestSetup::new();
    build_db(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("qc-db")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--output")
        .arg(setup.tmp_path("qc"))
        .assert()
        .success();

    assert!(
        setup.file_exists("qc/qc_fail.csv"),
        "qc_fail.csv not created"
    );
}

/// Integration test: the partial assembly is flagged and qc_fail.csv matches the reference.
#[test]
fn test_qc_db_removes_partial() {
    let setup = TestSetup::new();
    build_db(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("qc-db")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--output")
        .arg(setup.tmp_path("qc"))
        .assert()
        .success();

    let actual = setup.read_file("qc/qc_fail.csv");
    assert!(
        actual.contains("12754_4#89_partial"),
        "partial sample missing from qc_fail.csv"
    );

    let expected = std::fs::read_to_string(TestSetup::results_dir().join("qc_fail.csv")).unwrap();
    assert_eq!(expected, actual);

    assert!(setup.file_exists("qc/qc.skm"), "qc.skm not created");
    assert!(setup.file_exists("qc/qc.skd"), "qc.skd not created");
    assert!(
        setup.file_exists("qc/qc.dists/metadata.json"),
        "QC distances not created"
    );
    let names = sample_names(&setup.tmp_path("qc/qc"));
    assert_eq!(names.len(), SAMPLES.len() - 1);
    assert!(!names.iter().any(|name| name == "12754_4#89_partial"));
}

/// An explicit output with no QC failures is still a complete sketch database copy.
#[test]
fn test_qc_db_copies_sketches_without_failures() {
    let setup = TestSetup::new();
    build_db(&setup);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("qc-db")
        .arg("--ref-db")
        .arg(setup.tmp_path("db"))
        .arg("--output")
        .arg(setup.tmp_path("copy"))
        .arg("--prop-n")
        .arg("1.0")
        .arg("--length-range")
        .arg("0")
        .arg("100000000")
        .arg("--max-pi-dist")
        .arg("1.0")
        .arg("--max-a-dist")
        .arg("1.0")
        .arg("--max-zero-dist")
        .arg("1.0")
        .assert()
        .success();

    assert!(setup.file_exists("copy/copy.skm"), "copy.skm not created");
    assert!(setup.file_exists("copy/copy.skd"), "copy.skd not created");
    assert!(
        setup.file_exists("copy/copy.dists/metadata.json"),
        "copy distances not created"
    );
    assert!(
        !setup.file_exists("copy/qc_fail.csv"),
        "unexpected QC failures"
    );
    assert_eq!(
        sample_names(&setup.tmp_path("db/db")),
        sample_names(&setup.tmp_path("copy/copy"))
    );
}
