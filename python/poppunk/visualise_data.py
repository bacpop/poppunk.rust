"""
poppunk.visualise_data
-----------------------
Companion renderer for `poppunk visualise`.

The Rust `visualise` command prepares plain intermediate files
(`<prefix>_distances.tsv`, `<prefix>_clusters.tsv`, and optionally
`<prefix>_core_dists.phylip` / `<prefix>_mst_edges.tsv`), then calls
`python -m poppunk.visualise_data --output <prefix> [--microreact] [...]`
to turn those files into the final artefacts (a Microreact bundle, a
Newick tree, etc). Install this package and put it on `PYTHONPATH`
(e.g. `PYTHONPATH=<repo>/python poppunk visualise ...`) to enable
`--microreact`/`--tree`.

Design notes:
  * The pairwise matrix is rebuilt from `<prefix>_distances.tsv` rather
    than the `<prefix>_core_dists.phylip` file `visualise` also writes,
    so that sample names stay full-length end to end.
  * The .microreact bundle schema was reverse-engineered from a real
    bundle produced by upstream Python PopPUNK, so the output is a
    genuine drag-and-drop-onto-microreact.org file, not a lookalike.
"""

import argparse
import csv
import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path


def find_rapidnj():
    # Prefer a binary living next to the interpreter running this script
    # (covers the common case of rapidnj installed in the same conda env
    # as python, even when that env isn't on PATH).
    sibling = Path(sys.executable).parent / "rapidnj"
    if sibling.exists():
        return str(sibling)
    exe = shutil.which("rapidnj")
    if exe:
        return exe
    return None


def read_distances_tsv(path):
    """Return (names, dist[i][j]) built from the long-format distances TSV."""
    names = []
    index = {}
    pairs = []
    with open(path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            a, b, core = row["Taxon1"], row["Taxon2"], float(row["Core"])
            for name in (a, b):
                if name not in index:
                    index[name] = len(names)
                    names.append(name)
            pairs.append((a, b, core))
    n = len(names)
    dist = [[0.0] * n for _ in range(n)]
    for a, b, core in pairs:
        i, j = index[a], index[b]
        dist[i][j] = core
        dist[j][i] = core
    return names, dist


def read_clusters_tsv(path):
    clusters = {}
    with open(path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            clusters[row["Taxon"]] = row["Cluster"]
    return clusters


def write_relaxed_phylip(names, dist, path):
    n = len(names)
    with open(path, "w") as f:
        f.write(f" {n}\n")
        for i, name in enumerate(names):
            row = "  ".join(f"{dist[i][j]:.6f}" for j in range(n))
            f.write(f"{name} {row}\n")


def build_nj_tree(names, dist, out_prefix, tmp_dir):
    rapidnj = find_rapidnj()
    if rapidnj is None:
        print(
            "poppunk.visualise_data: rapidnj not found on PATH; skipping NJ tree. "
            "Install rapidnj or add it to PATH to enable --tree nj.",
            file=sys.stderr,
        )
        return None

    phylip_path = tmp_dir / "full_names.phylip"
    write_relaxed_phylip(names, dist, phylip_path)

    nwk_path = Path(f"{out_prefix}_core_NJ.nwk")
    result = subprocess.run(
        [rapidnj, str(phylip_path), "-i", "pd", "-o", "t", "-x", str(nwk_path), "-c", "1"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"poppunk.visualise_data: rapidnj failed: {result.stderr}", file=sys.stderr)
        return None
    return nwk_path


def write_microreact_clusters_csv(names, clusters, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "Cluster__autocolour"])
        for name in names:
            w.writerow([name, clusters.get(name, "NA")])


def write_microreact_bundle(out_prefix, clusters_csv_path, nwk_path, bundle_path):
    with open(clusters_csv_path) as f:
        csv_blob = f.read()

    files = {
        "data-file-1": {
            "id": "data-file-1",
            "format": "text/csv",
            "name": "data.csv",
            "blob": csv_blob,
        }
    }
    trees = {}
    if nwk_path is not None and nwk_path.exists():
        with open(nwk_path) as f:
            nwk_blob = f.read()
        files["tree-file-1"] = {
            "id": "tree-file-1",
            "format": "text/x-nh",
            "name": "tree.nwk",
            "blob": nwk_blob,
        }
        trees["tree-1"] = {"title": "Tree", "file": "tree-file-1", "labelField": "id"}

    bundle = {
        "version": 1,
        "schema": "https://microreact.org/schema/v1.json",
        "meta": {
            "name": f"poppunk.rust run on {datetime.date.today().isoformat()}"
        },
        "files": files,
        "datasets": {"dataset-1": {"file": "data-file-1", "idFieldName": "id"}},
        "tables": {
            "table-1": {
                "dataset": "dataset-1",
                "file": "data-file-1",
                "title": "Metadata",
                "columns": [{"field": "id"}, {"field": "Cluster__autocolour"}],
            }
        },
        "trees": trees,
        "charts": {},
        "maps": {},
        "networks": {},
        "filters": {},
        "notes": {},
        "panes": {},
        "styles": {},
        "timelines": {},
    }
    with open(bundle_path, "w") as f:
        json.dump(bundle, f)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="poppunk.visualise_data")
    parser.add_argument("--output", required=True, help="Output prefix (matches poppunk.rust's --output)")
    parser.add_argument("--microreact", action="store_true")
    parser.add_argument("--phandango", action="store_true")
    parser.add_argument("--grapetree", action="store_true")
    parser.add_argument("--cytoscape", action="store_true")
    args = parser.parse_args(argv)

    out_prefix = args.output
    distances_tsv = Path(f"{out_prefix}_distances.tsv")
    clusters_tsv = Path(f"{out_prefix}_clusters.tsv")

    if not distances_tsv.exists() or not clusters_tsv.exists():
        print(
            f"poppunk.visualise_data: expected {distances_tsv} and {clusters_tsv} "
            "from poppunk.rust visualise, but they were not found.",
            file=sys.stderr,
        )
        return 1

    names, dist = read_distances_tsv(distances_tsv)
    clusters = read_clusters_tsv(clusters_tsv)

    tmp_dir = Path(f"{out_prefix}_tmp")
    tmp_dir.mkdir(exist_ok=True)

    if args.microreact:
        mr_clusters_csv = Path(f"{out_prefix}_microreact_clusters.csv")
        write_microreact_clusters_csv(names, clusters, mr_clusters_csv)

        nwk_path = build_nj_tree(names, dist, out_prefix, tmp_dir)

        bundle_path = Path(f"{out_prefix}.microreact")
        write_microreact_bundle(out_prefix, mr_clusters_csv, nwk_path, bundle_path)
        print(f"poppunk.visualise_data: wrote {bundle_path}")

    for flag, label in (
        (args.phandango, "Phandango"),
        (args.grapetree, "GrapeTree"),
        (args.cytoscape, "Cytoscape"),
    ):
        if flag:
            print(
                f"poppunk.visualise_data: {label} export is not implemented in this "
                "compatibility shim yet (Microreact is fully supported).",
                file=sys.stderr,
            )

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
