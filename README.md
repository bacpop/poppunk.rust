# poppunk.rust
Rust reimplementation of PopPUNK. Uses a 16-bit sketch bin width (vs Python
PopPUNK/pp-sketchlib's 14-bit), so distances are close to but not
bit-identical with the Python tool.

## Usage

```
poppunk create-db --s-files rfile.txt --output db --threads 4

poppunk qc-db --ref-db db --auto-max-dists both --output db_qc

poppunk fit-model --ref-db db_qc --fit-model threshold --threshold 0.0055 --output db_qc_fit

PYTHONPATH=/path/to/poppunk.rust/python poppunk visualise \
  --ref-db db_qc --model-dir db_qc_fit --output viz \
  --microreact --tree nj --python-path python3
```

## Visualise (Microreact / NJ tree)

`poppunk visualise --microreact --tree nj` renders its final output via a
small companion Python package, `poppunk.visualise_data`, bundled in this
repo under `python/`. Put it on `PYTHONPATH` before running `visualise`:

```
PYTHONPATH=/path/to/poppunk.rust/python poppunk visualise \
  --ref-db <qc'd db> --model-dir <fit-model output> \
  --output viz --microreact --tree nj --python-path python3
```

It requires [`rapidnj`](https://github.com/somme89/rapidNJ) on `PATH` (or
installed alongside the interpreter passed via `--python-path`) to build
the NJ tree.
