# TopI: Topology-Preserving Tabular-to-Image Transformations

TopI is a tabular-to-image (T2I) transformation: it places the features of a tabular dataset onto a 2-D grid so that neighbourhoods on the image preserve the correlation structure of the original features. Two variants are provided: TopI (PCA-initialised, staged t-SNE embedding) and TOI (legacy t-SNE and SMACOF refinement).

The embedding-to-grid step is treated as a linear assignment problem. The default pipeline guarantees a bijection between features and grid cells: every feature lands in exactly one cell, and no cell holds more than one feature, at any number of features `p`.

## Method overview

Given `X` with `p` features (`X` is `n_samples × p`, or a precomputed dissimilarity matrix via `metric='precomputed'`), the default TopI pipeline runs five stages:

1. **Dissimilarity.** `D = 1 − cor(X)`, using Pearson or Spearman correlation, optionally signed and with shrinkage (`compute_dissimilarity`).
2. **Initialisation.** Classical-MDS/PCA initialisation: the top-2 coordinates of the double-centered `−D²/2` matrix coincide with the top-2 principal components of the row-standardised data (Kobak & Linderman, 2021).
3. **Embedding.** Staged [openTSNE](https://github.com/pavlin-py/openTSNE) optimisation at fixed perplexity 50. The schedule runs four stages of iteration count paired with an exaggeration factor: (100, 12), (150, 12), (250, 1), then (500, 1). With `backend='auto'` the code falls back to scikit-learn if openTSNE is not installed.
4. **Assignment.** Features and populated grid cells are cut into runs of `b = 81` points along Hilbert traversals of their coordinates; cells are visited ring by ring from the grid centre outward (`onion_order`). One exact LAP on run centroids makes the global allocation decision, and each run pair is placed by an exact `b × b` Hungarian solve (`lap_seed_assign`).
5. **Refinement.** Sliding `27 × 27` windows (stride 18, at most 12 rounds) re-solve exact LAPs among the cells they currently occupy and commit only on strict improvement. The windows alternate corner anchors and stop at a zero-improvement round (`overlap_refine`). Because the seed already fixes the global allocation, refinement memory is `O(w²)`, constant in `p`.

The `regime` parameter selects the assignment machinery. `'auto'` uses the single global LAP (`'exact'`) for `p ≤ 9999` and the Hilbert-block pipeline (`'overlap'`) above that. `'ladder'` and `'greedy'` reproduce the legacy greedy plus coarse-to-fine ladder for ablation studies.

## Installation

```bash
git clone https://github.com/<your-account>/TopI.git
cd TopI
python -m pip install -r requirements.txt
```

Python 3.8 or newer is required. openTSNE is optional but recommended, since it is the default t-SNE backend. Everything else degrades gracefully to scikit-learn implementations.

## Quickstart

```python
import numpy as np
from TopI.core import TopI, run_pipeline, TOPI_VERSION

print(TOPI_VERSION) # 1.2.2

X = np.random.default_rng(0).normal(size=(300, 64)) # 64 features

# sklearn-style estimator
model = TopI(seed=0, verbose=True).fit(X)
print(model.regime_, model.final_cost_) # regime and final cost

# or the functional entry point ('TopI'/'TOI'/'TopoImage')
coords, assignment = run_pipeline('TopI', X)
```

The fitted estimator records `regime_`, `final_cost_`, `refine_regime_` and the feature-to-cell map `assign_` with its grid coordinates `rows_` and `cols_`. In the overlap regime it also records the stage diagnostics `seed_cost_`, `lap_seed_info_` and `overlap_info_`. `map_dir` and `figure_name` control where the grid image is written (`save_map` / `plot_map`).

## Reproducing the manuscript results

The notebooks are numbered in the order the manuscript artifacts are produced. Each notebook locates `TopI/core.py` automatically by walking up from its own directory to the repository root, or by using `TOPI_CORE_PATH`.

- `notebooks/01_figure1_pipeline_overview.ipynb` produces Figure 1 (pipeline overview).
- `scripts/run_benchmark_10seeds.py --exp bench`, followed by `notebooks/02_figures_2_3_method_benchmark.ipynb`, produces Figures 2 and 3 (method benchmark across `p`).
- `scripts/run_benchmark_10seeds.py` produces the benchmark CSVs for 10 seeds across 7 sizes and 2 ρ values, covering the TopI, TOI, DeepInsight, REFINED and IGTD arms. It executes `notebooks/03_benchmark_external_baselines.ipynb`.
- `notebooks/05_topi_vs_hungarian_regime_validation.ipynb` validates the Hilbert, exact-LAP (Hungarian) and REFINED regimes. It executes `notebooks/04_benchmark_external_baselines_v4.ipynb`.
- `notebooks/06_table2_topi_tsne.ipynb` produces Table 2 (TopI t-SNE).
- `notebooks/07_table3_blocksize_ablation_sensitivity.ipynb` produces Table 3, Figure 4 and the §4.6 block-size sensitivity results.
- `notebooks/08_process_video.ipynb` produces the process video (mp4).

### The 10-seed driver

`scripts/run_benchmark_10seeds.py` parallelises the benchmark and regime experiments over many cores (default `--workers = min(64, cpu_count)`). It is resumable: per-task result shards are kept, and interrupted tasks continue on the next run. The regime-table aggregation deduplicates by keeping the last occurrence of each `(p, rho, seed, branch)` row. Typical calls:

```bash
# Figures 2 and 3: benchmark arms over the default 10 seeds, p in 200..20000
python scripts/run_benchmark_10seeds.py --exp bench

# Table 2: regime branches at p in {2000, 5000, 10000}, rho = 0.7
python scripts/run_benchmark_10seeds.py --exp regime

# both experiments
python scripts/run_benchmark_10seeds.py --exp both
```

Useful flags: `--seeds 42 43 ...`, `--ps 200 500 ...`, `--rhos 0.3 0.7`, and `--refined-cand knn32|verbatim`. The refined-pipeline swap-candidate rule defaults to `knn32`, the corrected size-independent rule; `verbatim` reproduces the legacy behaviour. `--mds-max-iter-bigp` sets the SMACOF iteration cap injected for `p ≥ 10000` (default 300, i.e. one uniform schedule at every `p`).

For the `p ≥ 10000` REFINED and TopI-SMACOF arms, place an optional `fast_smacof.py` accelerator next to the script. Upstream scikit-learn SMACOF at 300 iterations on `p = 20000` is extremely slow without it.

### Table builder

`scripts/run_tables_in_parallel.py` re-runs the benchmark notebook's arms across seeds in parallel to assemble the formatted tables:

```bash
python scripts/run_tables_in_parallel.py \
    --nb notebooks/03_benchmark_external_baselines.ipynb
```

It validates the notebook it patches (MDS cap `= 350`, candidate rules) and aborts loudly on any mismatch. `--only-arms` restricts the run to the named arms.

## Output files

All artifacts are written under `manuscript/figures/`:

- `figure1/`: Figure 1 (pipeline overview), from notebook 01
- `figure2_3/`: Figures 2 and 3 (method benchmark), from notebook 02
- `bench_perp/`: benchmark and regime-validation CSVs, from notebooks 03–05
- `table2_topi_tsne/`: Table 2 outputs (.docx), from notebook 06
- `bench_blocksize/`: Table 3, Figure 4 and §4.6 sensitivity, from notebook 07
- `download/`: final manuscript-ready copies, from notebook 07
- `videos/`: process video (mp4), from notebook 08

The 10-seed driver writes its result CSVs and per-task shards to the working directory (`--bench-csv`, `--regime-csv`). The `.gitkeep` files keep the empty tree in git; generated content (`*.csv`, `*.mp4`, `*.docx`, figures) is git-ignored, as specified in `.gitignore`.

## Notes on the code

- **Core loader.** The notebooks resolve `TopI.core` by walking up from the current directory to the directory containing `TopI/core.py`. The `TOPI_CORE_PATH` environment variable overrides this, and notebook 08 additionally accepts a pinned wheel via `TOPI_WHEEL`. A core that is too old or incomplete (missing the v1.2 symbols) is a hard error, not a silent fallback.
- **Stripped notebooks.** The committed notebooks have their outputs and execution counts removed so diffs stay small. Execute them to regenerate every figure and table in place.
- **Fork safety.** The notebooks and drivers pin BLAS/OpenMP to one thread before importing NumPy, so the multiprocessing workers do not oversubscribe.
- **Versioning.** `TopI.core.TOPI_VERSION` (currently `1.2.2`) gates the assignment machinery; notebooks assert the version they require at import.

## License

Released under the [MIT License](LICENSE).
