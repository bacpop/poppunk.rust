use clap::{ArgGroup, Args, Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "poppunk",
    about = "PopPUNK bacterial population genomics tool (Rust)"
)]
#[command(group(ArgGroup::new("logging").args(["verbose", "quiet"]).multiple(false)))]
pub struct Cli {
    /// Show progress messages
    #[arg(short, long, global = true)]
    pub verbose: bool,

    /// Only show errors
    #[arg(long, global = true)]
    pub quiet: bool,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Create a new database by sketching and computing distances
    CreateDb(CreateDbArgs),
    /// Quality control on an existing database
    QcDb(QcDbArgs),
    /// Fit a model to an existing database
    FitModel(FitModelArgs),
    /// Refine a fitted model by optimising the cluster network score
    RefineModel(RefineModelArgs),
    /// Apply a pre-fitted model to a sketch DB to produce a complete output directory
    UseModel(UseModelArgs),
    /// Integrate newly-assigned queries into the reference database
    UpdateDb(UpdateDbArgs),
    /// Assign query sequences to clusters in an existing database
    Assign(AssignArgs),
    /// Package a database and model into a self-contained distributable bundle
    Bundle(BundleArgs),
    /// Prepare visualisation data files (MST, distances, clusters)
    Visualise(VisualiseArgs),
}

#[derive(Args, Debug)]
pub struct CreateDbArgs {
    /// Tab-delimited file of sample names and FASTA paths
    #[arg(long)]
    pub s_files: PathBuf,
    /// Output prefix
    #[arg(long)]
    pub output: PathBuf,
    /// Minimum k-mer length
    #[arg(long, default_value = "13")]
    pub min_k: usize,
    /// Maximum k-mer length
    #[arg(long, default_value = "29")]
    pub max_k: usize,
    /// Step in k-mer lengths
    #[arg(long, default_value = "4")]
    pub k_step: usize,
    /// Sketch size
    #[arg(long, default_value = "10000")]
    pub sketch_size: usize,
    /// Number of threads
    #[arg(long, default_value = "1")]
    pub threads: usize,
    /// Path to python3 executable
    #[arg(long, default_value = "python3")]
    pub python_path: String,
    /// Skip Python plotting
    #[arg(long)]
    pub no_plot: bool,
    /// Overwrite existing output
    #[arg(long)]
    pub overwrite: bool,
}

#[derive(Args, Debug)]
pub struct QcDbArgs {
    /// Reference database prefix
    #[arg(long)]
    pub ref_db: PathBuf,
    /// Output prefix (defaults to ref_db)
    #[arg(long)]
    pub output: Option<PathBuf>,
    /// Maximum proportion of ambiguous bases
    #[arg(long, default_value = "0.1")]
    pub prop_n: f64,
    /// Maximum count of ambiguous bases
    #[arg(long)]
    pub upper_n: Option<usize>,
    /// Length range [min, max]
    #[arg(long, num_args = 2)]
    pub length_range: Option<Vec<usize>>,
    /// Sigma multiplier for length filtering
    #[arg(long, default_value = "5.0")]
    pub length_sigma: f64,
    /// Maximum core distance
    #[arg(long, default_value = "0.1")]
    pub max_pi_dist: f32,
    /// Maximum accessory distance
    #[arg(long, default_value = "0.5")]
    pub max_a_dist: f32,
    /// Maximum proportion of zero-distance pairs before a sample is flagged
    #[arg(long, default_value = "0.05")]
    pub max_zero_dist: f64,
    /// Auto-detect max distances (core, accessory, or both)
    #[arg(long)]
    pub auto_max_dists: Option<String>,
    /// File listing samples to remove
    #[arg(long)]
    pub remove_samples: Option<PathBuf>,
    /// Overwrite existing output
    #[arg(long)]
    pub overwrite: bool,
}

#[derive(Args, Debug)]
pub struct FitModelArgs {
    /// Reference database prefix
    #[arg(long)]
    pub ref_db: PathBuf,
    /// Output prefix
    #[arg(long)]
    pub output: Option<PathBuf>,
    /// Model type: threshold, dbscan, or lineage
    #[arg(long)]
    pub fit_model: String,
    /// Core distance threshold (for threshold model)
    #[arg(long)]
    pub threshold: Option<f32>,
    /// Maximum number of clusters (for dbscan)
    #[arg(long, default_value = "2000")]
    pub max_num_clusters: usize,
    /// Minimum cluster proportion (for dbscan)
    #[arg(long, default_value = "0.0001")]
    pub min_cluster_prop: f64,
    /// Include graph edge weights
    #[arg(long)]
    pub graph_weights: bool,
    /// Save for later refinement
    #[arg(long)]
    pub for_refine: bool,
    // --- Lineage model options ---
    /// Ranks for lineage model (comma-separated, e.g. "1,2,3")
    #[arg(long, default_value = "1,2,3")]
    pub ranks: String,
    /// Maximum k-NN search depth for lineage model
    #[arg(long, default_value = "10000")]
    pub max_search_depth: usize,
    /// Require reciprocal kNN for lineage model
    #[arg(long)]
    pub reciprocal_only: bool,
    /// Count unique distances for lineage rank threshold
    #[arg(long)]
    pub count_unique_distances: bool,
    /// Use accessory distance column for lineage model (default: core)
    #[arg(long)]
    pub use_accessory: bool,
    /// Write per-rank network files for lineage model
    #[arg(long)]
    pub write_lineage_networks: bool,
    /// Number of threads
    #[arg(long, default_value = "1")]
    pub threads: usize,
    /// Path to python3 executable
    #[arg(long, default_value = "python3")]
    pub python_path: String,
    /// Skip Python plotting
    #[arg(long)]
    pub no_plot: bool,
    /// Overwrite existing output
    #[arg(long)]
    pub overwrite: bool,
}

#[derive(Args, Debug)]
pub struct RefineModelArgs {
    /// Reference database prefix (source of the distance matrix)
    #[arg(long)]
    pub ref_db: PathBuf,
    /// Directory containing *_fit.json (default: --ref-db)
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    /// Output directory (default: --model-dir)
    #[arg(long)]
    pub output: Option<PathBuf>,
    /// Network score index: 0=transitivity×(1-density) (default), 1=adds mean betweenness,
    /// 2=adds weighted betweenness
    #[arg(long, default_value = "0")]
    pub score_idx: usize,
    /// Refinement mode: both (slope=2), core (slope=0), accessory (slope=1), unconstrained (2D)
    #[arg(long, default_value = "both")]
    pub indiv_refine: String,
    /// Override within-strain start point (core acc), raw unscaled distances
    #[arg(long, num_args = 2)]
    pub manual_start: Option<Vec<f32>>,
    /// Override between-strain end point (core acc), raw unscaled distances
    #[arg(long, num_args = 2)]
    pub manual_end: Option<Vec<f32>>,
    /// Number of threads
    #[arg(long, default_value = "1")]
    pub threads: usize,
    /// Path to python3 executable
    #[arg(long, default_value = "python3")]
    pub python_path: String,
    /// Skip Python plotting
    #[arg(long)]
    pub no_plot: bool,
    /// Overwrite existing output
    #[arg(long)]
    pub overwrite: bool,
}

#[derive(Args, Debug)]
pub struct BundleArgs {
    /// Source database directory (contains .skm/.skd files)
    #[arg(long)]
    pub db: PathBuf,
    /// Directory containing model fit outputs (_fit.json, _graph.json, _clusters.csv, .refs)
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Output bundle directory path
    #[arg(long)]
    pub output: PathBuf,
    /// Overwrite existing output
    #[arg(long)]
    pub overwrite: bool,
}

#[derive(Args, Debug)]
pub struct UseModelArgs {
    /// Existing sketch DB directory (contains .skm/.skd/.dists/)
    #[arg(long)]
    pub sketch_db: PathBuf,
    /// Directory containing *_fit.json
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Output directory
    #[arg(long)]
    pub output: PathBuf,
    /// Number of threads
    #[arg(long, default_value = "1")]
    pub threads: usize,
    /// Overwrite existing output
    #[arg(long)]
    pub overwrite: bool,
}

#[derive(Args, Debug)]
pub struct UpdateDbArgs {
    /// Existing reference database directory (pre-assign)
    #[arg(long)]
    pub ref_db: PathBuf,
    /// Output directory from a previous `poppunk assign` run
    #[arg(long)]
    pub query_db: PathBuf,
    /// Model directory (default: --ref-db)
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    /// Output directory
    #[arg(long)]
    pub output: PathBuf,
    /// Update mode: full (clique pruning) or fast (keep existing refs + add new)
    #[arg(long, default_value = "full")]
    pub update_db_mode: String,
    /// Number of threads
    #[arg(long, default_value = "1")]
    pub threads: usize,
    /// Overwrite existing output
    #[arg(long)]
    pub overwrite: bool,
}

#[derive(Args, Debug)]
pub struct VisualiseArgs {
    /// Reference database directory
    #[arg(long)]
    pub ref_db: PathBuf,
    /// Model directory (default: --ref-db)
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    /// Output directory
    #[arg(long)]
    pub output: PathBuf,
    /// Generate Microreact output
    #[arg(long)]
    pub microreact: bool,
    /// Generate Phandango output
    #[arg(long)]
    pub phandango: bool,
    /// Generate GrapeTree output
    #[arg(long)]
    pub grapetree: bool,
    /// Generate Cytoscape output
    #[arg(long)]
    pub cytoscape: bool,
    /// Tree type: nj, mst, both, or none
    #[arg(long, default_value = "none")]
    pub tree: String,
    /// Distance column for MST: core, accessory, or euclidean
    #[arg(long, default_value = "core")]
    pub mst_distances: String,
    /// Path to python3 executable
    #[arg(long, default_value = "python3")]
    pub python_path: String,
    /// Number of threads (used if distance recompute is needed)
    #[arg(long, default_value = "1")]
    pub threads: usize,
    /// Prepare data files only, skip Python subprocess call
    #[arg(long)]
    pub no_plot: bool,
    /// Overwrite existing output
    #[arg(long)]
    pub overwrite: bool,
}

#[derive(Args, Debug)]
pub struct AssignArgs {
    /// Reference database directory (contains sketch .skm/.skd files)
    #[arg(long, conflicts_with = "bundle")]
    pub db: Option<PathBuf>,
    /// Self-contained bundle directory (from `poppunk bundle`)
    #[arg(long, conflicts_with = "db")]
    pub bundle: Option<PathBuf>,
    /// Tab-delimited file of query names and FASTA paths
    #[arg(long)]
    pub query: PathBuf,
    /// Output directory
    #[arg(long)]
    pub output: PathBuf,
    /// Model directory (default: same as --db)
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    /// Directory containing previous _clusters.csv for stable naming
    #[arg(long)]
    pub previous_clustering: Option<PathBuf>,
    /// CSV file mapping sample names to external nomenclature labels (Taxon,SchemeName)
    #[arg(long)]
    pub external_nomenclature: Option<PathBuf>,
    /// Write updated reference list after assignment (full clique-pruning mode)
    #[arg(long)]
    pub write_references: bool,
    /// Use fast reference picking (keep existing refs + add one per new cluster).
    /// Only applies when --write-references is set.
    #[arg(long)]
    pub fast_refs: bool,
    /// Only write query samples to the output clusters CSV (omit references)
    #[arg(long)]
    pub query_only_clusters: bool,
    /// Run QC on queries
    #[arg(long)]
    pub run_qc: bool,
    /// Number of threads
    #[arg(long, default_value = "1")]
    pub threads: usize,
    /// Overwrite existing output
    #[arg(long)]
    pub overwrite: bool,
    /// Include graph edge weights
    #[arg(long)]
    pub graph_weights: bool,
    /// Assign each query one at a time against the reference graph
    #[arg(long)]
    pub serial: bool,
    /// Assign stable integer IDs to each sample, persisted across runs
    #[arg(long)]
    pub stable: bool,
}
