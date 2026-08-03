mod common;
use common::{TestSetup, SAMPLES};
use snapbox::cmd::{self, Command};

/// Basic smoke test: create-db exits successfully and writes the expected files.
#[test]
fn test_create_db_smoke() {
    let setup = TestSetup::new();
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

    assert!(setup.file_exists("db/db.skm"), "db.skm not created");
    assert!(setup.file_exists("db/db.skd"), "db.skd not created");
    assert!(setup.file_exists("db/db.dists"), "db.dists/ not created");
}

/// Verify create-db fails gracefully when the output already exists without --overwrite.
#[test]
fn test_create_db_no_overwrite() {
    let setup = TestSetup::new();
    let sfile = setup.create_sfile("samples.txt", SAMPLES);

    // First run succeeds.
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

    // Second run without --overwrite should fail.
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("create-db")
        .arg("--s-files")
        .arg(&sfile)
        .arg("--output")
        .arg(setup.tmp_path("db"))
        .arg("--no-plot")
        .assert()
        .failure();
}
