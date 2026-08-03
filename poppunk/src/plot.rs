use anyhow::{anyhow, Result};
use log::warn;
use std::path::{Path, PathBuf};

use crate::distances::DistanceMatrix;

// ── Python inline scripts ────────────────────────────────────────────────────

const SCATTER_SCRIPT: &str = r#"
import sys, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
data_f, out_path, title = sys.argv[1], sys.argv[2], sys.argv[3]
X = np.fromfile(data_f, dtype='<f4').reshape(-1, 2)
if X.shape[0] > 1_000_000:
    X = X[:1_000_000]
scale = X.max(axis=0); scale[scale == 0] = 1.0
try:
    from sklearn.neighbors import KernelDensity
    Xs = X / scale
    kde = KernelDensity(bandwidth=0.03, kernel='epanechnikov', algorithm='ball_tree')
    kde.fit(Xs)
    xx, yy = np.meshgrid(np.linspace(0,1,100), np.linspace(0,1,100))
    z = np.exp(kde.score_samples(np.c_[yy.ravel(), xx.ravel()])).reshape(xx.shape).T
    plt.contour(xx*scale[0], yy*scale[1], z,
                levels=np.linspace(z.min(),z.max(),10)[1:], cmap='plasma')
except Exception:
    pass
plt.scatter(X[:,0], X[:,1], s=1, alpha=1)
plt.title(title)
plt.xlabel('Core distance'); plt.ylabel('Accessory distance')
plt.savefig(out_path); plt.close()
"#;

const THRESHOLD_SCRIPT: &str = r#"
import sys, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
data_f, label_f, thr_s, within_s, out_path, title = sys.argv[1:]
X = np.fromfile(data_f, dtype='<f4').reshape(-1, 2)
y = np.fromfile(label_f, dtype='int8')
w = int(within_s)
plt.figure(figsize=(11,8), dpi=160)
plt.scatter(X[y==w,0], X[y==w,1], s=0.4, color='cornflowerblue', label='Within-strain')
plt.scatter(X[y!=w,0], X[y!=w,1], s=0.4, color='c', label='Between-strain')
plt.axvline(float(thr_s), color='red', lw=2, ls='--', label='Threshold')
plt.legend(loc='lower right')
plt.title(title); plt.xlabel('Core distance'); plt.ylabel('Accessory distance')
plt.savefig(out_path); plt.close()
"#;

const DBSCAN_SCRIPT: &str = r#"
import sys, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
data_f, label_f, nc_s, out_path = sys.argv[1:]
X = np.fromfile(data_f, dtype='<f4').reshape(-1, 2)
y = np.fromfile(label_f, dtype='int8')
unique = sorted(set(y))
colours = [plt.cm.Spectral(v) for v in np.linspace(0,1,max(len(unique),1))]
plt.figure(figsize=(11,8), dpi=160)
col_iter = iter(colours)
for k in unique:
    mask = y == k
    if k == -1:
        plt.plot(X[mask,0], X[mask,1], '.', color='k', markersize=1)
    else:
        plt.plot(X[mask,0], X[mask,1], '.', color=next(col_iter), markersize=2)
plt.title(f'HDBSCAN - estimated number of spatial clusters: {int(nc_s)}')
plt.xlabel('Core distance'); plt.ylabel('Accessory distance')
plt.savefig(out_path); plt.close()
"#;

const LINEAGE_SCRIPT: &str = r#"
import sys, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
data_f, rank_s, out_path = sys.argv[1:]
dists = np.fromfile(data_f, dtype='<f4')
rank = int(rank_s)
plt.figure(figsize=(11,8), dpi=160)
plt.hist(dists, 50, facecolor='b', alpha=0.75)
plt.title(f'Included nearest neighbour distances for rank {rank}')
plt.xlabel('Distance'); plt.ylabel('Density'); plt.grid(True)
plt.savefig(out_path); plt.close()
"#;

const REFINE_SCRIPT: &str = r#"
import sys, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
data_f, label_f, xm_s, ym_s, slope_s, within_s, out_path, title = sys.argv[1:]
X = np.fromfile(data_f, dtype='<f4').reshape(-1, 2)
y = np.fromfile(label_f, dtype='int8')
xm, ym, slope, w = float(xm_s), float(ym_s), int(slope_s), int(within_s)
plt.figure(figsize=(11,8), dpi=160)
plt.scatter(X[y!=w,0], X[y!=w,1], s=0.4, color='cornflowerblue', label='Between-strain')
plt.scatter(X[y==w,0], X[y==w,1], s=0.4, color='c', label='Within-strain')
if slope == 0:
    plt.axvline(xm, color='red', lw=2, ls='--', label='Core threshold')
elif slope == 1:
    plt.axhline(ym, color='red', lw=2, ls='--', label='Accessory threshold')
else:
    plt.plot([xm, 0], [0, ym], color='red', lw=2, ls='--', label='Boundary')
plt.legend(loc='lower right')
plt.title(title); plt.xlabel('Core distance'); plt.ylabel('Accessory distance')
plt.savefig(out_path); plt.close()
"#;

// ── Low-level helpers ────────────────────────────────────────────────────────

fn write_f32_data(data: &ndarray::ArrayView2<f32>, path: &Path) -> Result<()> {
    let slice = data
        .as_slice()
        .ok_or_else(|| anyhow!("distance array not contiguous"))?;
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4) };
    std::fs::write(path, bytes)?;
    Ok(())
}

fn write_f32_slice(data: &[f32], path: &Path) -> Result<()> {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    std::fs::write(path, bytes)?;
    Ok(())
}

fn write_i8_data(labels: &[i8], path: &Path) -> Result<()> {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(labels.as_ptr() as *const u8, labels.len()) };
    std::fs::write(path, bytes)?;
    Ok(())
}

fn try_python(python_path: &str, script: &str, args: &[&str]) -> bool {
    let status = std::process::Command::new(python_path)
        .arg("-c")
        .arg(script)
        .args(args)
        .status();
    match status {
        Ok(s) if s.success() => true,
        Ok(s) => {
            warn!("Python plotting exited with {:?}", s.code());
            false
        }
        Err(e) => {
            warn!("Could not run Python ({}): {e}", python_path);
            false
        }
    }
}

fn tmp_path(stem: &str) -> PathBuf {
    std::env::temp_dir().join(format!("poppunk_plot_{stem}_{}.bin", std::process::id()))
}

// ── Public plot functions ────────────────────────────────────────────────────

/// Plot distance distribution scatter (+ KDE contours). Output: `<prefix>_distanceDistribution.png`
pub fn plot_scatter(dist_mat: &DistanceMatrix, out_prefix: &Path, title: &str, python_path: &str) {
    if dist_mat.n_pairs() < 2 {
        return;
    }
    let data_path = tmp_path("scatter_data");
    let out_path = format!("{}_distanceDistribution.png", out_prefix.to_string_lossy());
    if write_f32_data(&dist_mat.data.view(), &data_path).is_err() {
        warn!("Plotting: failed to write temp data file");
        return;
    }
    try_python(
        python_path,
        SCATTER_SCRIPT,
        &[data_path.to_str().unwrap_or(""), &out_path, title],
    );
    let _ = std::fs::remove_file(&data_path);
}

/// Plot threshold model scatter coloured by assignment. Output: `<prefix>.png`
pub fn plot_threshold(
    dist_mat: &DistanceMatrix,
    assignments: &[i8],
    threshold: f32,
    within_label: i8,
    out_prefix: &Path,
    title: &str,
    python_path: &str,
) {
    if dist_mat.n_pairs() < 2 {
        return;
    }
    let data_path = tmp_path("thr_data");
    let label_path = tmp_path("thr_labels");
    let out_path = format!("{}.png", out_prefix.to_string_lossy());
    if write_f32_data(&dist_mat.data.view(), &data_path).is_err()
        || write_i8_data(assignments, &label_path).is_err()
    {
        warn!("Plotting: failed to write temp files");
        let _ = std::fs::remove_file(&data_path);
        let _ = std::fs::remove_file(&label_path);
        return;
    }
    try_python(
        python_path,
        THRESHOLD_SCRIPT,
        &[
            data_path.to_str().unwrap_or(""),
            label_path.to_str().unwrap_or(""),
            &threshold.to_string(),
            &within_label.to_string(),
            &out_path,
            title,
        ],
    );
    let _ = std::fs::remove_file(&data_path);
    let _ = std::fs::remove_file(&label_path);
}

/// Plot HDBSCAN model scatter coloured by cluster label. Output: `<prefix>.png`
pub fn plot_dbscan(
    dist_mat: &DistanceMatrix,
    assignments: &[i8],
    n_clusters: usize,
    out_prefix: &Path,
    python_path: &str,
) {
    if dist_mat.n_pairs() < 2 {
        return;
    }
    let data_path = tmp_path("dbs_data");
    let label_path = tmp_path("dbs_labels");
    let out_path = format!("{}.png", out_prefix.to_string_lossy());
    if write_f32_data(&dist_mat.data.view(), &data_path).is_err()
        || write_i8_data(assignments, &label_path).is_err()
    {
        warn!("Plotting: failed to write temp files");
        let _ = std::fs::remove_file(&data_path);
        let _ = std::fs::remove_file(&label_path);
        return;
    }
    try_python(
        python_path,
        DBSCAN_SCRIPT,
        &[
            data_path.to_str().unwrap_or(""),
            label_path.to_str().unwrap_or(""),
            &n_clusters.to_string(),
            &out_path,
        ],
    );
    let _ = std::fs::remove_file(&data_path);
    let _ = std::fs::remove_file(&label_path);
}

/// Plot lineage rank histogram. Output: `<prefix>_rank_<rank>_histogram.png`
pub fn plot_lineage(rank: usize, dists: &[f32], out_prefix: &Path, python_path: &str) {
    if dists.len() < 2 {
        return;
    }
    let data_path = tmp_path(&format!("lin_rank{rank}"));
    let out_path = format!("{}_rank_{rank}_histogram.png", out_prefix.to_string_lossy());
    if write_f32_slice(dists, &data_path).is_err() {
        warn!("Plotting: failed to write temp data file");
        return;
    }
    try_python(
        python_path,
        LINEAGE_SCRIPT,
        &[
            data_path.to_str().unwrap_or(""),
            &rank.to_string(),
            &out_path,
        ],
    );
    let _ = std::fs::remove_file(&data_path);
}

/// Plot refined model scatter + boundary line. Output: `<prefix>.png`
pub struct RefinePlotOptions<'a> {
    pub x_max: f32,
    pub y_max: f32,
    pub slope: i32,
    pub within_label: i8,
    pub out_prefix: &'a Path,
    pub title: &'a str,
    pub python_path: &'a str,
}

pub fn plot_refine(dist_mat: &DistanceMatrix, assignments: &[i8], options: &RefinePlotOptions<'_>) {
    if dist_mat.n_pairs() < 2 {
        return;
    }
    let data_path = tmp_path("ref_data");
    let label_path = tmp_path("ref_labels");
    let out_path = format!("{}.png", options.out_prefix.to_string_lossy());
    if write_f32_data(&dist_mat.data.view(), &data_path).is_err()
        || write_i8_data(assignments, &label_path).is_err()
    {
        warn!("Plotting: failed to write temp files");
        let _ = std::fs::remove_file(&data_path);
        let _ = std::fs::remove_file(&label_path);
        return;
    }
    try_python(
        options.python_path,
        REFINE_SCRIPT,
        &[
            data_path.to_str().unwrap_or(""),
            label_path.to_str().unwrap_or(""),
            &options.x_max.to_string(),
            &options.y_max.to_string(),
            &options.slope.to_string(),
            &options.within_label.to_string(),
            &out_path,
            options.title,
        ],
    );
    let _ = std::fs::remove_file(&data_path);
    let _ = std::fs::remove_file(&label_path);
}
