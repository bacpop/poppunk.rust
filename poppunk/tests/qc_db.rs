mod common;
use common::{TestSetup, SAMPLES};
use pretty_assertions::assert_eq;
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

    assert!(setup.file_exists("qc/qc_fail.csv"), "qc_fail.csv not created");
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

    let expected =
        std::fs::read_to_string(TestSetup::results_dir().join("qc_fail.csv")).unwrap();
    assert_eq!(expected, actual);
}
