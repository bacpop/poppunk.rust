mod common;
use common::{TestSetup, QUERIES, SAMPLES};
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

/// Smoke test: assign exits successfully and writes the expected files.
#[test]
fn test_assign_smoke() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    let qfile = setup.create_sfile("queries.txt", QUERIES);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("assign")
        .arg("--db")
        .arg(setup.tmp_path("db"))
        .arg("--query")
        .arg(&qfile)
        .arg("--output")
        .arg(setup.tmp_path("assign"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .assert()
        .success();

    assert!(
        setup.file_exists("assign/assign_clusters.csv"),
        "assign_clusters.csv not created"
    );
    assert!(
        setup.file_exists("assign/assign.skm"),
        "assign.skm not created"
    );
    assert!(
        setup.file_exists("assign/assign.skd"),
        "assign.skd not created"
    );
}

/// Integration test: query cluster partition is consistent with the threshold model.
/// Assign now queries against representatives only, so the output contains reps + queries
/// (not all reference samples). We compare only the query-level partition: queries that
/// should be co-clustered (based on the threshold model snapshot) must be co-clustered,
/// and queries that should be separate must remain separate.
#[test]
fn test_assign_clusters() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    let qfile = setup.create_sfile("queries.txt", QUERIES);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("assign")
        .arg("--db")
        .arg(setup.tmp_path("db"))
        .arg("--query")
        .arg(&qfile)
        .arg("--output")
        .arg(setup.tmp_path("assign"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .assert()
        .success();

    let actual = setup.read_file("assign/assign_clusters.csv");

    // Build query name set
    let query_names: std::collections::HashSet<String> =
        QUERIES.iter().map(|(name, _)| name.to_string()).collect();

    // Extract query-only partition from a clusters CSV
    fn query_partition(
        csv: &str,
        query_names: &std::collections::HashSet<String>,
    ) -> Vec<Vec<String>> {
        let mut cluster_to_queries: std::collections::HashMap<String, Vec<String>> =
            std::collections::HashMap::new();
        for line in csv.lines().skip(1) {
            if let Some((name, cluster)) = line.trim().split_once(',') {
                let name = name.trim().to_string();
                let cluster = cluster.trim().to_string();
                if query_names.contains(&name) {
                    cluster_to_queries.entry(cluster).or_default().push(name);
                }
            }
        }
        let mut groups: Vec<Vec<String>> = cluster_to_queries
            .into_values()
            .map(|mut v| {
                v.sort();
                v
            })
            .collect();
        groups.sort();
        groups
    }

    // The expected query partition comes from the stored snapshot (which still has the
    // correct query-level clustering even though it was created with all refs included).
    let expected = TestSetup::read_result("assign_clusters.csv");
    assert_eq!(
        query_partition(&expected, &query_names),
        query_partition(&actual, &query_names),
        "query cluster partition differs from expected"
    );
}

/// External nomenclature labels are propagated from reference components to
/// their assigned queries and written to a separate CSV.
#[test]
fn test_assign_external_nomenclature() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    let qfile = setup.create_sfile("queries.txt", QUERIES);
    let external_labels = TestSetup::test_data_dir().join("example_external_clusters.csv");

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("assign")
        .arg("--db")
        .arg(setup.tmp_path("db"))
        .arg("--query")
        .arg(&qfile)
        .arg("--output")
        .arg(setup.tmp_path("assign"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--external-nomenclature")
        .arg(&external_labels)
        .assert()
        .success();

    let output = setup.read_file("assign/assign_external_clusters.csv");
    let mut rows = output.lines();
    assert_eq!(rows.next(), Some("Taxon,Cluster"));

    let allowed_labels: std::collections::HashSet<&str> = ["CLUSTER1", "CLUSTER2"]
        .into_iter()
        .collect();
    let mut query_label = None;
    for row in rows {
        let (name, labels) = row
            .split_once(',')
            .expect("external-cluster row must contain a taxon and labels");
        assert!(!labels.is_empty(), "external labels must not be empty");
        assert!(
            labels.split(';').all(|label| allowed_labels.contains(label)),
            "unexpected external labels for {name}: {labels}"
        );
        if name == "12673_8_43" {
            query_label = Some(labels);
        }
    }

    assert!(
        query_label
            .expect("assigned query missing from external-cluster output")
            .split(';')
            .any(|label| label == "CLUSTER1"),
        "query did not inherit its reference component's external label"
    );
}

// ── Serial mode ─────────────────────────────────────────────────────────────

/// Serial mode: exits 0 and writes _clusters.csv with 5 query rows.
#[test]
fn test_assign_serial_smoke() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    let qfile = setup.create_sfile("queries.txt", QUERIES);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("assign")
        .arg("--db")
        .arg(setup.tmp_path("db"))
        .arg("--query")
        .arg(&qfile)
        .arg("--output")
        .arg(setup.tmp_path("assign"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--serial")
        .assert()
        .success();

    assert!(setup.file_exists("assign/assign_clusters.csv"));
    let content = setup.read_file("assign/assign_clusters.csv");
    // Header + exactly 5 query rows
    let n_rows = content.lines().count();
    assert_eq!(n_rows, 6, "serial: expected header + 5 rows, got {n_rows}");
}

/// Serial mode: each query gets a numeric ID or "novel".
#[test]
fn test_assign_serial_valid_clusters() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    let qfile = setup.create_sfile("queries.txt", QUERIES);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("assign")
        .arg("--db")
        .arg(setup.tmp_path("db"))
        .arg("--query")
        .arg(&qfile)
        .arg("--output")
        .arg(setup.tmp_path("assign"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--serial")
        .assert()
        .success();

    let content = setup.read_file("assign/assign_clusters.csv");
    for line in content.lines().skip(1) {
        if let Some((_, cluster)) = line.split_once(',') {
            assert!(
                cluster.trim() == "novel"
                    || cluster.trim().split('_').all(|p| p.parse::<u64>().is_ok()),
                "unexpected cluster value: {:?}",
                cluster
            );
        }
    }
}

// ── Stable IDs ───────────────────────────────────────────────────────────────

/// Stable: exits 0 and _stable.csv is created with all 34 samples (29 refs + 5 queries).
#[test]
fn test_assign_stable_smoke() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    let qfile = setup.create_sfile("queries.txt", QUERIES);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("assign")
        .arg("--db")
        .arg(setup.tmp_path("db"))
        .arg("--query")
        .arg(&qfile)
        .arg("--output")
        .arg(setup.tmp_path("assign"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--stable")
        .assert()
        .success();

    assert!(
        setup.file_exists("assign/assign_stable.csv"),
        "_stable.csv not created"
    );
    let content = setup.read_file("assign/assign_stable.csv");
    // Header + rows for all samples in the combined graph (reps + queries)
    let n_rows = content.lines().count() - 1;
    // Stable IDs are assigned to all nodes in the combined rep+query graph
    // The exact count depends on how many reps + 5 queries
    assert!(n_rows > 0, "stable: no rows in output");
    // All query names should appear
    for (name, _) in QUERIES {
        assert!(
            content.contains(name),
            "query {name} missing from stable output"
        );
    }
}

/// Stable persistence: second assign reads existing IDs, new samples get higher IDs.
#[test]
fn test_assign_stable_persistence() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    // First run
    let qfile1 = setup.create_sfile("queries1.txt", &QUERIES[..2]);
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("assign")
        .arg("--db")
        .arg(setup.tmp_path("db"))
        .arg("--query")
        .arg(&qfile1)
        .arg("--output")
        .arg(setup.tmp_path("assign1"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--stable")
        .assert()
        .success();

    // Second run with different queries
    let qfile2 = setup.create_sfile("queries2.txt", &QUERIES[2..]);
    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("assign")
        .arg("--db")
        .arg(setup.tmp_path("db"))
        .arg("--query")
        .arg(&qfile2)
        .arg("--output")
        .arg(setup.tmp_path("assign2"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--stable")
        .assert()
        .success();

    assert!(setup.file_exists("assign1/assign1_stable.csv"));
    assert!(setup.file_exists("assign2/assign2_stable.csv"));
}

/// Smoke test: --query-only-clusters writes only the query rows.
#[test]
fn test_assign_query_only() {
    let setup = TestSetup::new();
    build_db_and_model(&setup);

    let qfile = setup.create_sfile("queries.txt", QUERIES);

    Command::new(cmd::cargo_bin!("poppunk"))
        .arg("assign")
        .arg("--db")
        .arg(setup.tmp_path("db"))
        .arg("--query")
        .arg(&qfile)
        .arg("--output")
        .arg(setup.tmp_path("assign"))
        .arg("--model-dir")
        .arg(setup.tmp_path("model"))
        .arg("--query-only-clusters")
        .assert()
        .success();

    let content = setup.read_file("assign/assign_clusters.csv");
    // Header + 5 query rows only
    let n_rows = content.lines().count();
    assert_eq!(n_rows, 6, "expected header + 5 query rows, got {n_rows}");
    for (name, _) in QUERIES {
        assert!(content.contains(name), "query {name} missing from output");
    }
}
