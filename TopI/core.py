"""TopI: tabular-to-image transformation via correlation-preserving
feature layouts on grids.

Pipeline: D = 1 - corr(X), then a PCA-init staged t-SNE embedding, then
the grid assignment. TopI(smacof=False) uses the staged t-SNE embedding;
TopI(smacof=True) is the legacy TOI variant, random-init t-SNE at p/3
plus SMACOF refinement.

Assignment regimes:
  exact    one global Hungarian solve, default when p <= EXACT_MAX_P
  overlap  Hilbert-block LAP seed plus overlapping patch refinement,
           the default for large p
  ladder, greedy  legacy greedy plus coarse-to-fine ladder, kept for
           ablation
"""

import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.manifold import MDS, TSNE
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

__all__ = [
    'TopI', 'run_pipeline', 'PIPELINES', 'make_grid', 'fast_greedy_assign',
    'compute_dissimilarity', 'initial_coords', 'adaptive_k_nn',
    'estimate_n_clusters', 'resolve_n_cluster', 'print_adaptive_params',
    'hilbert_order', 'onion_order', 'lap_seed_assign', 'overlap_refine',
    'adaptive_seed_run_size', 'adaptive_overlap_window',
    'N_CLUSTER', 'MIN_CLUSTER', 'KNN_FLOOR', 'EXACT_MAX_P', 'TOPI_VERSION',
    'HILBERT_LATTICE_SIDE', 'SEED_RUN_SIZE', 'OVERLAP_W', 'OVERLAP_STRIDE',
    'OVERLAP_ROUNDS', 'LAP_EPS', 'TOPI_TSNE_PERP', 'TOPI_TSNE_SCHEDULE',
    'TOPI_TSNE_INIT_SCALE',
]

TOPI_VERSION = '1.2.2'

# constants
N_CLUSTER = 20  # default K when estimation is not used
MIN_CLUSTER = 2
KNN_FLOOR = 30
EXACT_MAX_P = 9999  # auto regime: exact LAP up to this p
MAX_COARSE_SIDE = 128  # feasibility cap on any Hungarian window side

# Hilbert seed and overlapping refinement (manuscript sections 2.3-2.4):
# run size 81 (9x9 blocks), window 27 (three times the run side), stride 18
HILBERT_LATTICE_SIDE = 1 << 14
SEED_RUN_SIZE = 81
OVERLAP_W = 27
OVERLAP_STRIDE = 18
OVERLAP_ROUNDS = 12
LAP_EPS = 1e-12  # strict-improvement commit threshold

# TopI embedding: fixed perplexity plus a staged openTSNE schedule,
# PCA init following Kobak and Linderman 2021
TOPI_TSNE_PERP = 50.0
TOPI_TSNE_SCHEDULE = ((100, 12.0), (150, 12.0), (250, 1.0), (500, 1.0))
TOPI_TSNE_INIT_SCALE = 1e-4

PIPELINES = {
    'TOI': 'tsne_then_smacof',
    'TopoImage': 'smacof',
    'TopI': 'tsne_only',
}

# adaptive rules


def adaptive_k_nn(n_features, k_est=None):
    """k_nn = min(p - 1, max(KNN_FLOOR, floor(1.2p/K)))."""
    k = int(np.floor(1.2 * n_features / max(int(k_est), 1))) if k_est else KNN_FLOOR
    return int(min(n_features - 1, max(KNN_FLOOR, k)))


def _topi_regime(n_features, regime):
    """Resolve regime auto to exact or overlap."""
    if regime not in ('auto', 'exact', 'overlap', 'ladder', 'greedy'):
        raise ValueError(f"regime must be one of auto, exact, overlap, "
                         f"ladder or greedy, got {regime!r}")
    if regime != 'auto':
        return regime
    return 'exact' if n_features <= EXACT_MAX_P else 'overlap'


# grid and normalization


def make_grid(n):
    """Exactly n lattice points (row-major) on the unit square.
    Returns (G, nrow, ncol) with nrow * ncol >= n; both are near sqrt(n)."""
    if n < 1:
        raise ValueError("n must be a positive integer.")
    nrow = max(int(np.floor(np.sqrt(n))), 1)
    ncol = int(np.ceil(n / nrow))
    while nrow * ncol < n:
        nrow += 1
        ncol = int(np.ceil(n / nrow))
    gx = np.linspace(0.0, 1.0, ncol)
    gy = np.linspace(0.0, 1.0, nrow)
    G = np.array([[x, y] for y in gy for x in gx])[:n]
    return G, nrow, ncol


def _grid_matrix(G, nrow, ncol):
    """Raster map from cell to feature index; -1 is padding."""
    lookup = np.full((nrow, ncol), -1, dtype=np.int64)
    rows = np.clip(np.round(G[:, 1] * (nrow - 1)).astype(int), 0, nrow - 1)
    cols = np.clip(np.round(G[:, 0] * (ncol - 1)).astype(int), 0, ncol - 1)
    lookup[rows, cols] = np.arange(G.shape[0])
    return lookup


def _normalize(coords):
    """Affine map to the unit square, per axis."""
    coords = np.asarray(coords, dtype=np.float64)
    mins, maxs = coords.min(axis=0), coords.max(axis=0)
    spans = np.where(maxs == mins, 1.0, maxs - mins)
    return (coords - mins) / spans


def _scale_to_dissimilarity(coords, D):
    """Rescale coords to the scale of D (std of its positive entries)."""
    D_scale = np.std(D[D > 0]) if np.any(D > 0) else 1.0
    coord_scale = np.std(coords)
    return coords * (D_scale / coord_scale) if coord_scale > 1e-12 else coords


# dissimilarity and cluster count estimation


def compute_dissimilarity(X, corr="pearson", signed=True, shrinkage=0.0):
    """D = clip(1 - cor, 0, None) for X of shape (n_samples, n_features).
    corr is pearson or spearman; signed=False uses 1 - abs(cor)."""
    X = np.asarray(X, dtype=np.float64)
    if corr == "spearman":
        from scipy.stats import rankdata
        R = rankdata(X, axis=0)
        cor = np.corrcoef(R, rowvar=False)
    elif corr == "pearson":
        cor = np.corrcoef(X, rowvar=False)
    else:
        raise ValueError(f"Unsupported correlation method: {corr}")
    cor = np.nan_to_num(cor, nan=0.0)
    if shrinkage > 0:
        n = cor.shape[0]
        cor = (1 - shrinkage) * cor + shrinkage * np.eye(n)
    D = (np.clip(1.0 - cor, 0.0, None) if signed
         else np.clip(1.0 - np.abs(cor), 0.0, None))
    np.fill_diagonal(D, 0.0)
    return D


def _cmds_embed(D, n_components=10):
    """Classical-MDS embedding from a precomputed dissimilarity matrix."""
    B = D ** 2
    B *= -0.5
    B -= B.mean(axis=1, keepdims=True)
    B -= B.mean(axis=0, keepdims=True)
    B += B.mean()
    eigvals, eigvecs = np.linalg.eigh(B)
    order = np.argsort(eigvals)[::-1][:n_components]
    top = np.clip(eigvals[order], 0.0, None)
    return eigvecs[:, order] * np.sqrt(top)


def _zscore_rows(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)


def estimate_n_clusters(D=None, X=None, k_min=None, k_max=50,
                        sample_size=1500, seed=42, signed=True,
                        n_init=3, verbose=False):
    """Estimate K by KMeans silhouette over k in [k_min, k_max], floored
    at MIN_CLUSTER. X may be sample-major (n_samples, p) or feature-major."""
    if D is None and X is None:
        warnings.warn("estimate_n_clusters: no data; falling back to "
                      f"N_CLUSTER={N_CLUSTER}.")
        return N_CLUSTER

    # X may arrive feature-major; align it with D
    if X is not None and D is not None \
            and X.shape[0] != D.shape[0] and X.shape[1] == D.shape[0]:
        X = X.T
    n_features = X.shape[0] if X is not None else D.shape[0]

    k_min = max(2, int(k_min if k_min is not None else MIN_CLUSTER))
    k_max = int(k_max)

    rng = np.random.default_rng(seed)
    idx = (np.sort(rng.choice(n_features, sample_size, replace=False))
           if n_features > sample_size else np.arange(n_features))
    n_sampled = len(idx)

    if D is not None:
        D_sub = D[np.ix_(idx, idx)].astype(np.float64, copy=True)
    else:
        Xf = X[idx] if X.shape[0] == n_features else X.T[idx]
        D_sub = compute_dissimilarity(Xf.T, signed=signed)
    np.fill_diagonal(D_sub, 0.0)
    D_sub = np.clip((D_sub + D_sub.T) / 2.0, 0.0, None)

    Z = (_zscore_rows(X[idx]) if X is not None
         else _cmds_embed(D_sub, n_components=max(2, min(10, n_sampled - 1))))
    ks = list(range(k_min, min(k_max, n_sampled - 2) + 1))
    if not ks:
        return MIN_CLUSTER

    best_k, best_sil, sil_curve = None, -np.inf, []
    for k in ks:
        try:
            km = KMeans(n_clusters=k, n_init=n_init, max_iter=100,
                        random_state=seed).fit(Z)
            if len(np.unique(km.labels_)) < 2:
                continue
            sil = silhouette_score(D_sub, km.labels_, metric='precomputed')
        except Exception:
            continue
        sil_curve.append((k, sil))
        if sil > best_sil:
            best_sil, best_k = sil, k

    if best_k is None:
        return MIN_CLUSTER
    n_est = max(int(best_k), MIN_CLUSTER)

    if verbose:
        print("[TopI] k sweep: "
              + ", ".join(f"{k}:{s:.3f}" for k, s in sil_curve), flush=True)
        print(f"[TopI] estimated k = {n_est} "
              f"(best silhouette {best_sil:.3f})", flush=True)
        if best_sil < 0.05:
            warnings.warn("Weak cluster structure (silhouette < 0.05).")
    return n_est


def resolve_n_cluster(n_cluster=None, D=None, X=None, seed=42, verbose=False):
    """Return the given K floored at MIN_CLUSTER, or estimate it when None."""
    if n_cluster is not None:
        n = int(n_cluster)
        if n < MIN_CLUSTER:
            warnings.warn(f"n_cluster={n} < MIN_CLUSTER={MIN_CLUSTER}, "
                          f"using {MIN_CLUSTER}.")
            n = MIN_CLUSTER
        return n
    return estimate_n_clusters(D=D, X=X, seed=seed, verbose=verbose)


# embedding (stages 1-2)


def _mds_initialization_from_D(D):
    """Top-2 classical-MDS coordinates of D."""
    return _cmds_embed(D, 2)


def _tsne_initialization_from_D(D, perplexity=30, seed=42, anchor='random'):
    n = D.shape[0]
    perplexity = float(min(perplexity, max(1.0, (n - 1) / 3.0)))
    init = (_normalize(_mds_initialization_from_D(D))
            if anchor == 'mds' else 'random')
    tsne = TSNE(n_components=2, metric='precomputed', perplexity=perplexity,
                random_state=seed, init=init)
    return tsne.fit_transform(D)


def _smacof_initialization_from_D(D, init_coords=None, max_iter=300, seed=42):
    mds = MDS(n_components=2, dissimilarity='precomputed', random_state=seed,
              normalized_stress=False, n_init=1, max_iter=max_iter)
    if init_coords is not None:
        return mds.fit_transform(D, init=init_coords)
    return mds.fit_transform(D)


def _pca_init_from_D(D, scale=TOPI_TSNE_INIT_SCALE):
    """Top-2 classical-MDS coordinates of D, rescaled to the given std.

    These are also the top-2 PCs of row-standardized X when D = 1 - cor
    (Kobak and Linderman 2021). Uses a chunked LinearOperator and scipy
    eigsh for the top-2 eigenpairs of B = -H D^2 H / 2, with a pinned
    start vector for determinism, and falls back to the dense solve on
    any failure."""
    D = np.asarray(D, dtype=np.float64)
    n_features = D.shape[0]

    def _matvec(v):
        v = np.asarray(v, dtype=np.float64).ravel()
        u = v - v.mean()
        out = np.empty(n_features, dtype=np.float64)
        for r0 in range(0, n_features, 1024):
            r1 = min(r0 + 1024, n_features)
            out[r0:r1] = (D[r0:r1] ** 2) @ u
        out -= out.mean()
        return -0.5 * out

    Y = None
    try:
        from scipy.sparse.linalg import LinearOperator, eigsh
        A = LinearOperator((n_features, n_features), matvec=_matvec,
                           dtype=np.float64)
        # pin the start vector: an unpinned v0 is drawn at random, and
        # the solver noise would move the t-SNE to another local minimum
        v0 = np.random.default_rng(1234567890).standard_normal(n_features)
        n0 = np.linalg.norm(v0)
        if n0 > 0:
            v0 = v0 / n0
        vals, vecs = eigsh(A, k=2, which='LA', v0=v0)
        order = np.argsort(vals)[::-1]
        top = np.clip(vals[order], 0.0, None)
        Y = vecs[:, order] * np.sqrt(top)
    except Exception:
        Y = None
    if Y is None or not np.all(np.isfinite(Y)):
        Y = _cmds_embed(D, 2)

    sd = Y[:, 0].std()
    if sd > 1e-12:
        Y = Y / sd
    return np.ascontiguousarray(Y) * scale


def _topi_tsne_staged(D, n_features, perplexity, seed, backend, n_jobs,
                      schedule=TOPI_TSNE_SCHEDULE,
                      init_scale=TOPI_TSNE_INIT_SCALE):
    """TopI t-SNE: PCA init plus staged openTSNE optimization at fixed
    perplexity. Falls back to sklearn TSNE with the array init, then to
    a random-init fit. Returns (embedding, backend string)."""
    init = _pca_init_from_D(D, scale=init_scale)

    if backend in ('auto', 'opentsne'):
        try:
            from openTSNE import TSNEEmbedding
            from openTSNE.affinity import PerplexityBasedNN
        except ImportError:
            if backend == 'opentsne':
                raise
        else:
            aff = PerplexityBasedNN(D, perplexity=float(perplexity),
                                    metric='precomputed', n_jobs=n_jobs)
            emb = TSNEEmbedding(init, aff,
                                 negative_gradient_method=('fft' if n_features >= 1000
                                                           else 'bh'),
                                 random_state=seed)
            lr = max(n_features / 12.0 / 4.0, 50.0)
            for step, exag in schedule:
                emb = emb.optimize(n_iter=int(step), exaggeration=float(exag),
                                   learning_rate=lr)
            E = np.array(emb)
            del emb, aff
            return E, 'opentsne-staged(pca)'

    try:
        E = TSNE(n_components=2, metric='precomputed', perplexity=float(perplexity),
                 random_state=seed, init=np.asarray(init, dtype=np.float64),
                 learning_rate='auto', n_iter=1000).fit_transform(D)
        return np.asarray(E, dtype=np.float64), 'sklearn(pca)'
    except Exception:
        pass
    E, backend = _topi_tsne(D, n_features, perplexity, seed,
                            backend='sklearn', n_jobs=n_jobs)
    return E, backend + '(random; array init rejected)'


def initial_coords(X=None, D=None, init_hybrid='tsne_then_smacof',
                   signed=True, perplexity=None, seed=42,
                   tsne_anchor='random', max_iter=300):
    """Stages 1-2 for TOI and its ablations; the tsne_only path is TopI.
    tsne_anchor is ignored on the tsne_only path, where the init is the
    classical-MDS skeleton of D."""
    if D is None and X is None:
        raise ValueError("Either X or D must be provided")
    if D is None:
        D = compute_dissimilarity(X, signed=signed)

    if init_hybrid == 'mds_only':
        coords = _mds_initialization_from_D(D)
    elif init_hybrid == 'tsne_only':
        if perplexity is None:
            perp = float(min(TOPI_TSNE_PERP, max(1.0, (D.shape[0] - 1) / 3.0)))
        else:
            perp = float(min(float(perplexity),
                             max(1.0, (D.shape[0] - 1) / 3.0)))
        coords, _ = _topi_tsne_staged(D, D.shape[0], perp, seed, 'auto', -1)
    elif init_hybrid == 'smacof':
        coords = _smacof_initialization_from_D(D, max_iter=max_iter, seed=seed)
    elif init_hybrid == 'tsne_then_smacof':
        if perplexity is None:
            perplexity = max(1.0, (D.shape[0] - 1) / 3.0)
        tsne_coords = _tsne_initialization_from_D(D, perplexity, seed,
                                                  anchor=tsne_anchor)
        coords = _smacof_initialization_from_D(
            D, init_coords=_scale_to_dissimilarity(tsne_coords, D),
            max_iter=max_iter, seed=seed)
    else:
        raise ValueError(f"Unknown init_hybrid: {init_hybrid}")
    return _normalize(coords)


# legacy greedy assignment


def fast_greedy_assign(coords, G, k_nn=None, n_cluster=N_CLUSTER):
    """Legacy kNN-seeded greedy bijection onto the raster: each feature
    in fit-priority order takes the first free cell among its k_nn
    nearest raster cells, with a global-nearest fallback. The fallback
    leaves displacement unbounded, which is why the legacy path needed
    the coarse-to-fine ladder."""
    n_features, n_cells = coords.shape[0], G.shape[0]
    if k_nn is None:
        k_nn = adaptive_k_nn(n_features, n_cluster)
    k = int(min(k_nn, n_cells))
    nbrs = NearestNeighbors(n_neighbors=k, metric="sqeuclidean").fit(G)
    distances, indices = nbrs.kneighbors(coords)
    order = np.argsort(distances[:, 0])
    assign = np.zeros(n_features, dtype=np.int64)
    used = np.zeros(n_cells, dtype=bool)
    for i in order:
        free = indices[i][~used[indices[i]]]
        if free.size:
            assign[i] = free[0]
            used[free[0]] = True
        else:
            remaining = np.flatnonzero(~used)
            if remaining.size == 0:
                break
            d = ((G[remaining, 0] - coords[i, 0]) ** 2
                 + (G[remaining, 1] - coords[i, 1]) ** 2)
            assign[i] = remaining[np.argmin(d)]
            used[assign[i]] = True
    return assign


# Hilbert and onion order


def _hilbert_d(x, y, side):
    """Hilbert-curve index of integer cell (x, y) on a square lattice
    with the given side, which must be a power of two."""
    d, s = 0, side // 2
    while s > 0:
        rx, ry = 1 if (x & s) else 0, 1 if (y & s) else 0
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                x, y = s - 1 - x, s - 1 - y
            x, y = y, x
        s //= 2
    return d


def hilbert_order(XY, side=HILBERT_LATTICE_SIDE):
    """Indices of the 2-D points XY in Hilbert-curve order.

    Points are quantised onto a fine lattice of the given side and
    sorted by their Hilbert index, so equal-size cuts of the traversal
    are compact 4-connected territories. Vectorised, O(p log p)."""
    XY = np.asarray(XY, dtype=np.float64)
    xi = np.clip((XY[:, 0] * (side - 1)).astype(np.int64), 0, side - 1)
    yi = np.clip((XY[:, 1] * (side - 1)).astype(np.int64), 0, side - 1)
    x, y = xi, yi
    d = np.zeros(len(XY), dtype=np.int64)
    s = side // 2
    while s > 0:
        rx = ((x & s) > 0).astype(np.int64)
        ry = ((y & s) > 0).astype(np.int64)
        d += s * s * ((3 * rx) ^ ry)
        mask = ry == 0  # reflect where rx is 1, then transpose
        flip = mask & (rx == 1)
        x[flip] = s - 1 - x[flip]
        y[flip] = s - 1 - y[flip]
        xm, ym = x[mask], y[mask]
        x[mask], y[mask] = ym, xm
        s //= 2
    return np.argsort(d, kind='stable')


def onion_order(G, nrow, ncol, run_side=9):
    """Indices of the populated grid cells G in center-out (onion) order.

    The grid is partitioned into run_side by run_side blocks anchored at
    the center; blocks are visited ring by ring around the center,
    clockwise, and cells inside a block follow row-major order, so
    equal-size cuts of the sequence are solid square territories.
    Unpopulated cells are skipped, so the result is a permutation of
    range(len(G)). O(p)."""
    G = np.asarray(G, dtype=np.float64)
    rows = np.rint(G[:, 1] * (nrow - 1)).astype(np.int64)
    cols = np.rint(G[:, 0] * (ncol - 1)).astype(np.int64)
    np.clip(rows, 0, nrow - 1, out=rows)
    np.clip(cols, 0, ncol - 1, out=cols)
    lookup = np.full(nrow * ncol, -1, dtype=np.int64)  # cell (row, col) to its index in G
    lookup[rows * ncol + cols] = np.arange(len(G), dtype=np.int64)

    side = max(1, int(run_side))
    center_r, center_c = (nrow - 1) // 2, (ncol - 1) // 2
    block_r0 = center_r - (side - 1) // 2  # top-left corner of the center block
    block_c0 = center_c - (side - 1) // 2
    # block index range covering the grid
    brow_lo = int(np.floor((0 - block_r0) / side))
    brow_hi = int(np.floor((nrow - 1 - block_r0) / side))
    bcol_lo = int(np.floor((0 - block_c0) / side))
    bcol_hi = int(np.floor((ncol - 1 - block_c0) / side))
    max_ring = max(abs(brow_lo), abs(brow_hi), abs(bcol_lo), abs(bcol_hi))
    out = []
    for radius in range(max_ring + 1):
        if radius == 0:
            ring = [(0, 0)]
        else:
            ring = [(-radius, j) for j in range(-radius, radius + 1)]  # top row, left to right
            ring += [(i, radius) for i in range(-radius + 1, radius + 1)]  # right column, top to bottom
            ring += [(radius, j) for j in range(radius - 1, -radius - 1, -1)]  # bottom row, right to left
            ring += [(i, -radius) for i in range(radius - 1, -radius, -1)]  # left column, bottom to top
        for bi, bj in ring:
            if not (brow_lo <= bi <= brow_hi and bcol_lo <= bj <= bcol_hi):
                continue
            row_start = max(block_r0 + side * bi, 0)
            row_end = min(block_r0 + side * bi + side, nrow)
            col_start = max(block_c0 + side * bj, 0)
            col_end = min(block_c0 + side * bj + side, ncol)
            if row_start >= row_end or col_start >= col_end:
                continue
            row_range = np.arange(row_start, row_end)[:, None]
            col_range = np.arange(col_start, col_end)[None, :]
            flat = (row_range * ncol + col_range).ravel()
            cells = lookup[flat]
            cells = cells[cells >= 0]  # skip unpopulated cells
            if len(cells):
                out.append(cells)
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


# assignment: seed and refinement (stages 3-4)


def adaptive_seed_run_size(n_features, max_runs=4096):
    """Hilbert run size: SEED_RUN_SIZE while the centroid LAP stays at
    most max_runs by max_runs; beyond that the smallest perfect square
    that restores the cap, keeping allocator memory quadratic in
    max_runs for any p."""
    n_features = int(n_features)
    if n_features <= max_runs * SEED_RUN_SIZE:
        return int(SEED_RUN_SIZE)
    size = int(np.ceil(np.sqrt(n_features / float(max_runs))))
    return max(int(SEED_RUN_SIZE), size * size)


def lap_seed_assign(emb, G, nrow=None, ncol=None, run_size=None, verbose=False):
    """Stage 3: two-level bijective Hilbert-block seed.

    Features are cut into equal-size runs along a Hilbert traversal of
    the embedding, populated cells along the onion traversal. One exact
    LAP on run centroids decides the global allocation, and each run
    pair is placed by an exact square Hungarian solve, so every feature
    lands inside one compact run of cells near its embedding
    neighbourhood and no k_nn or cluster-count estimate enters the
    assignment.

    Returns (assign, info); info records run_size, n_runs, lap_size,
    seconds and displacement diagnostics in grid-pitch units."""
    emb = np.asarray(emb, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    n_features = len(emb)
    if nrow is None or ncol is None:
        _, nrow, ncol = make_grid(n_features)
    run_size = int(run_size) if run_size is not None \
        else adaptive_seed_run_size(n_features)
    block = max(16, run_size)
    cuts = np.arange(block, n_features, block)

    start = time.time()
    feat_order = hilbert_order(emb)
    cell_order = onion_order(G, nrow, ncol, run_side=int(round(np.sqrt(block))))
    feat_blocks = np.split(feat_order, cuts)
    cell_blocks = np.split(cell_order, cuts)
    assert len(feat_blocks) == len(cell_blocks)
    n_runs = len(feat_blocks)
    has_tail = (n_features % block) != 0  # ragged tail pairs with itself
    n_pairs = n_runs - 1 if has_tail else n_runs

    assign = np.empty(n_features, dtype=np.int64)

    def _place(feats, cells):
        row_ind, col_ind = linear_sum_assignment(
            cdist(emb[feats], G[cells], metric='sqeuclidean'))
        assign[feats[row_ind]] = cells[col_ind]

    if n_pairs > 0:
        feat_means = np.vstack([emb[c].mean(axis=0) for c in feat_blocks[:n_pairs]])
        cell_means = np.vstack([G[c].mean(axis=0) for c in cell_blocks[:n_pairs]])
        row_ind, col_ind = linear_sum_assignment(
            cdist(feat_means, cell_means, metric='sqeuclidean'))
        for i, j in zip(row_ind, col_ind):
            _place(feat_blocks[i], cell_blocks[j])
    if has_tail:
        _place(feat_blocks[-1], cell_blocks[-1])
    assert len(np.unique(assign)) == n_features, 'lap seed is not a bijection'

    scale = np.array([ncol - 1.0, nrow - 1.0])
    disp = np.linalg.norm((G[assign] - emb) * scale, axis=1)
    info = dict(run_size=run_size, n_runs=n_runs, lap_size=n_pairs,
                seconds=time.time() - start,
                max_disp_cells=float(disp.max()),
                rms_disp_cells=float(np.sqrt((disp ** 2).mean())))
    if verbose:
        print(f"[TopI] lap seed: {n_runs} runs of {run_size}, "
              f"{info['seconds']:.1f}s", flush=True)
    return assign, info


def _ctf_ladder_scales(n_features, n_stages=4):
    """Geometric coarse-to-fine ladder: s_1 = floor(sqrt(p)/2) + 2 and
    s_i = floor(s_1 * (2/3)**(i-1)), capped at MAX_COARSE_SIDE.
    _ctf_ladder_scales(10000) returns [52, 34, 23, 15]."""
    base = int(np.sqrt(int(n_features)) / 2.0) + 2
    scales = []
    for i in range(int(n_stages)):
        scale = int(base * (2.0 / 3.0) ** i)
        if scale >= 4 and scale * scale <= MAX_COARSE_SIDE ** 2:
            scales.append(scale)
    if not scales:
        scale = min(base, MAX_COARSE_SIDE)
        if scale >= 4:
            scales.append(scale)
    return list(dict.fromkeys(scales))


def _patch_lap(emb, G, cells, feats):
    """Square LAP between features and their current cells.
    Returns the new cell ids, same length as feats."""
    cost = cdist(emb[feats], G[cells], metric='sqeuclidean')
    row_ind, col_ind = linear_sum_assignment(cost)
    new_cells = np.empty(len(feats), dtype=np.int64)
    new_cells[row_ind] = cells[col_ind]
    return new_cells


def _ctf_pass(assign, emb, G, nrow, ncol, side, anchor):
    """One disjoint-patch Hungarian pass at the given side. A tl anchor
    starts windows at (0, 0); a br anchor places the last window flush
    with the grid edge (seam shifting). Commits only on strict cost
    improvement."""
    improved = 0
    if anchor == 'tl':
        row_starts = list(range(0, nrow, side))
        col_starts = list(range(0, ncol, side))
    else:
        row_starts = sorted({max(0, nrow - k * side)
                             for k in range(1, nrow // side + 2)})
        col_starts = sorted({max(0, ncol - k * side)
                             for k in range(1, ncol // side + 2)})
    cell_to_feat = {int(c): f for f, c in enumerate(assign)}
    for r0 in row_starts:
        r1 = min(r0 + side, nrow)
        for c0 in col_starts:
            c1 = min(c0 + side, ncol)
            feats = [cell_to_feat[r * ncol + c] for r in range(r0, r1)
                     for c in range(c0, c1) if (r * ncol + c) in cell_to_feat]
            if len(feats) < 2:
                continue
            feats = np.asarray(feats, dtype=np.int64)
            cells = assign[feats]
            old = ((emb[feats] - G[cells]) ** 2).sum()
            new_cells = _patch_lap(emb, G, cells, feats)
            new = ((emb[feats] - G[new_cells]) ** 2).sum()
            if new < old - LAP_EPS:
                for f, cell in zip(feats, new_cells):
                    assign[f] = cell
                    cell_to_feat[int(cell)] = int(f)
                improved += 1
    return improved


def _ctf_exact(coords, G):
    """Globally optimal assignment by one full LAP."""
    cost = cdist(coords, G, metric="sqeuclidean")
    row_ind, col_ind = linear_sum_assignment(cost)
    out = np.empty(coords.shape[0], dtype=np.int64)
    out[row_ind] = col_ind
    return out


def _coarse_to_fine_refinement(assign, emb, G, nrow=None, ncol=None,
                               n_stages=4, return_regime=False, **_):
    """Legacy refinement: an exact LAP when p <= EXACT_MAX_P, otherwise a
    disjoint-patch ladder at n_stages scales with tl and br anchoring
    and strict-improvement commits. Non-overlapping patches preserve the
    bijection. Returns (assign, regime string) when return_regime is
    True."""
    assign = np.asarray(assign, dtype=np.int64).copy()
    n_features = len(emb)
    if n_features <= EXACT_MAX_P:
        exact = _ctf_exact(emb, G)
        return (exact, 'exact') if return_regime else exact
    if nrow is None or ncol is None:
        _, nrow, ncol = make_grid(n_features)
    scales = _ctf_ladder_scales(n_features, n_stages)
    for side in scales:
        for anchor in ('tl', 'br'):
            if anchor == 'br' and nrow % side == 0 and ncol % side == 0:
                continue
            _ctf_pass(assign, emb, G, nrow, ncol, side, anchor)
    regime = f'ladder {scales}'
    return (assign, regime) if return_regime else assign


def adaptive_overlap_window(run_size=None):
    """Refinement window side: about three times the run side (27 for
    the default run size 81)."""
    size = int(SEED_RUN_SIZE if run_size is None else run_size)
    return int(max(OVERLAP_W, 3 * int(np.ceil(np.sqrt(size)))))


def _win_starts(n, window, stride):
    """Window start positions covering [0, n) at the given side and
    stride; a flush start at n - window guarantees full edge coverage."""
    if n <= window:
        return [0]
    starts = list(range(0, n - window + 1, stride))
    if starts[-1] != n - window:
        starts.append(n - window)
    return starts


def _overlap_pass(assign, emb, G, nrow, ncol, window, stride, anchor='tl'):
    """One sweep of overlapping window LAPs, stride apart. Each window
    re-solves the exact LAP between the features currently in it and
    those cells, committing only on strict improvement (LAP_EPS), so
    the bijection is preserved and the cost strictly decreases. A br
    anchor sweeps from the bottom-right corner instead."""
    cell_to_feat = {int(c): f for f, c in enumerate(assign)}
    row_starts = _win_starts(nrow, window, stride)
    col_starts = _win_starts(ncol, window, stride)
    if anchor == 'br':
        row_starts, col_starts = row_starts[::-1], col_starts[::-1]
    improved = 0
    for r0 in row_starts:
        r1 = min(r0 + window, nrow)
        for c0 in col_starts:
            c1 = min(c0 + window, ncol)
            feats = np.asarray(
                [cell_to_feat[r * ncol + c] for r in range(r0, r1)
                 for c in range(c0, c1) if (r * ncol + c) in cell_to_feat],
                dtype=np.int64)
            if len(feats) < 2:
                continue
            cells = assign[feats]
            old = ((emb[feats] - G[cells]) ** 2).sum()
            new_cells = _patch_lap(emb, G, cells, feats)
            new = ((emb[feats] - G[new_cells]) ** 2).sum()
            if new < old - LAP_EPS:
                for f, cell in zip(feats, new_cells):
                    assign[f] = cell
                    cell_to_feat[int(cell)] = int(f)
                improved += 1
    return improved


def overlap_refine(assign, emb, G, nrow=None, ncol=None, window=None,
                   stride=None, max_rounds=OVERLAP_ROUNDS, run_size=None,
                   verbose=False):
    """Stage 4: monotone overlapping patch refinement.

    The seed already settles the global allocation, so refinement runs
    at a single fixed window scale and its memory is the window area,
    constant in p. Sweeps alternate tl and br origins, and rounds repeat
    until a zero-improvement round, capped at max_rounds. The bijection
    is preserved and the cost is non-increasing.

    Returns (assign, info); info records window, stride, per-round
    improving counts and costs, and the converged flag."""
    assign = np.asarray(assign, dtype=np.int64).copy()
    n_features = len(emb)
    if nrow is None or ncol is None:
        _, nrow, ncol = make_grid(n_features)
    if window is None:
        window = adaptive_overlap_window(run_size)
    if stride is None:
        stride = max(OVERLAP_STRIDE, (2 * int(window)) // 3)
    window, stride = int(window), max(1, min(int(stride), int(window)))
    info = dict(window=window, stride=stride, rounds=0, improved=[],
                costs=[], converged=False)
    for round_num in range(1, int(max_rounds) + 1):
        improved = _overlap_pass(assign, emb, G, nrow, ncol, window, stride,
                                 anchor='br' if round_num % 2 == 0 else 'tl')
        cost = float(((emb - G[assign]) ** 2).sum())
        info['rounds'] = round_num
        info['improved'].append(improved)
        info['costs'].append(cost)
        if verbose:
            print(f"[TopI] overlap round {round_num}: {improved} improved, "
                  f"cost {cost:.0f}", flush=True)
        if improved == 0:
            info['converged'] = True
            break
    assert len(np.unique(assign)) == n_features, \
        'overlap refinement broke the bijection'
    return assign, info


# reporting


def print_adaptive_params(n_features, nrow=None, ncol=None,
                          n_cluster=N_CLUSTER):
    """Print the grid, k_nn, perplexity and regime choices for a given p."""
    if nrow is None or ncol is None:
        _, nrow, ncol = make_grid(n_features)
    perp_topi = float(min(TOPI_TSNE_PERP, max(1.0, (n_features - 1) / 3.0)))
    print(f"TopI adaptive parameters for p={n_features}")
    print(f"  grid {nrow}x{ncol} = {nrow * ncol} cells, "
          f"padding {nrow * ncol - n_features}")
    print(f"  n_cluster {n_cluster}")
    print(f"  k_nn {adaptive_k_nn(n_features, n_cluster)}")
    print(f"  perplexity: TopI {perp_topi:.1f}, TOI legacy "
          f"{n_features / 3:.1f}")
    regime = _topi_regime(n_features, 'auto')
    print(f"  regime {regime}")
    if regime == 'overlap':
        run_size = adaptive_seed_run_size(n_features)
        window = adaptive_overlap_window(run_size)
        n_runs = int(np.ceil(n_features / max(run_size, 1)))
        stride = max(OVERLAP_STRIDE, (2 * window) // 3)
        print(f"  stage 3: run size {run_size}, {n_runs} runs")
        print(f"  stage 4: window {window}, stride {stride}, "
              f"max {OVERLAP_ROUNDS} rounds")
    else:
        print(f"  ladder scales {_ctf_ladder_scales(n_features)}")


# TopI estimator


def _topi_dissimilarity(X, metric):
    """Feature-feature dissimilarity D from X of shape (n_samples,
    n_features). metric is spearman, pearson or precomputed."""
    X = np.asarray(X, dtype=np.float64)
    if metric == 'precomputed':
        if X.ndim != 2 or X.shape[0] != X.shape[1]:
            raise ValueError("metric='precomputed' requires a square "
                             f"(p, p) matrix, got {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError('precomputed D contains NaN/inf')
        D = X.copy()
    else:
        if not np.isfinite(X).all():
            bad = np.where(~np.isfinite(X).any(axis=0))[0]
            raise ValueError(f'X contains NaN/inf in feature column(s) '
                             f'{bad.tolist()}')
        if metric == 'spearman':
            from scipy.stats import rankdata
            R = rankdata(X, axis=0)
            cor = np.corrcoef(R, rowvar=False)
        elif metric == 'pearson':
            cor = np.corrcoef(X, rowvar=False)
        else:
            raise ValueError(f"metric must be spearman, pearson or "
                             f"precomputed, got {metric!r}")
        cor = np.nan_to_num(cor, nan=0.0)
        np.fill_diagonal(cor, 1.0)
        D = np.clip(1.0 - cor, 0.0, None)
    np.fill_diagonal(D, 0.0)
    return D


def _topi_tsne(D, n_features, perplexity, seed, backend, n_jobs):
    """Legacy t-SNE for the TOI path: precomputed dissimilarity, random
    init, single fit. backend is auto, opentsne or sklearn."""
    if backend in ('auto', 'opentsne'):
        try:
            from openTSNE import TSNE as openTSNE
            emb = np.array(openTSNE(
                n_components=2, perplexity=float(perplexity),
                metric='precomputed', random_state=seed,
                initialization='random',
                negative_gradient_method='fft' if n_features >= 1000 else 'bh',
                n_jobs=n_jobs, verbose=False).fit(D))
            return emb, 'opentsne'
        except ImportError:
            if backend == 'opentsne':
                raise
    perplexity = min(perplexity, max(1.0, (n_features - 1) / 3.0))
    emb = TSNE(n_components=2, metric='precomputed', perplexity=perplexity,
               random_state=seed, init='random',
               learning_rate='auto', n_iter=1000).fit_transform(D)
    return emb, 'sklearn'


class TopI(BaseEstimator, TransformerMixin):
    """TopI: tabular data to images via a correlation-preserving feature
    layout on a grid.

    smacof=False gives TopI: PCA-init staged t-SNE at fixed perplexity.
    smacof=True gives TOI: the legacy random-init t-SNE at p/3 plus a
    SMACOF refinement.

    Assignment regime: auto resolves to exact, a single global LAP, when
    p <= EXACT_MAX_P, and otherwise to overlap, a Hilbert-block LAP seed
    plus overlapping patch refinement. ladder and greedy reproduce the
    legacy greedy plus coarse-to-fine ladder for ablation.

    Parameters: n_clusters, perplexity, metric (spearman, pearson or
    precomputed), smacof, smacof_max_iter, regime, value_scaling (none,
    minmax or zscore), backend (auto, opentsne or sklearn), seed, n_jobs,
    verbose, map_dir, figure_name.

    Fitted attributes: embedding_, grid_, assign_, rows_, cols_, dims_,
    regime_, refine_regime_, final_cost_, backend_, tsne_time_,
    smacof_time_, assign_time_, k_est_, feature_names_in_; in the overlap
    regime also seed_cost_, lap_seed_info_, overlap_info_.
    """

    def __init__(self, n_clusters=None, perplexity=None, metric='spearman',
                 smacof=False, smacof_max_iter=300, regime='auto',
                 value_scaling='none', backend='auto', seed=0, n_jobs=-1,
                 verbose=False, map_dir=None, figure_name='topi_map'):
        self.n_clusters = n_clusters
        self.perplexity = perplexity
        self.metric = metric
        self.smacof = smacof
        self.smacof_max_iter = smacof_max_iter
        self.regime = regime
        self.value_scaling = value_scaling
        self.backend = backend
        self.seed = seed
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.map_dir = map_dir
        self.figure_name = figure_name

    def get_params(self, deep=True):
        return {k: getattr(self, k) for k in
                ('n_clusters', 'perplexity', 'metric', 'smacof',
                 'smacof_max_iter', 'regime', 'value_scaling', 'backend',
                 'seed', 'n_jobs', 'verbose', 'map_dir', 'figure_name')}

    def set_params(self, **params):
        for k, v in params.items():
            if not hasattr(self, k):
                raise ValueError(f'unknown parameter {k!r}')
            setattr(self, k, v)
        return self

    def fit(self, X, y=None):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f'X must be 2-D, got shape {X.shape}')
        if self.metric == 'precomputed':
            n_features = X.shape[0]
        else:
            n_features = X.shape[1]
        if n_features < 4:
            raise ValueError(f'TopI needs at least 4 features, '
                             f'got {n_features}')
        if n_features < 25:
            warnings.warn(f'p={n_features} is small: neighborhood metrics '
                          f'are weak.')
        if self.metric != 'precomputed':
            std = X.std(axis=0)
            const = np.where(std == 0)[0]
            if len(const):
                warnings.warn(f'constant feature column(s) {const.tolist()}: '
                              f'rank correlation is degenerate there.')
        self.n_features_in_ = n_features
        self.seed_ = int(self.seed)

        D = _topi_dissimilarity(X, self.metric)

        # an explicit perplexity wins; otherwise TopI uses the fixed
        # default and TOI the legacy p/3
        if self.perplexity is not None:
            perp = float(min(float(self.perplexity),
                             max(1.0, (n_features - 1) / 3.0)))
        elif self.smacof:
            perp = float(min(max(n_features / 3.0, 10.0),
                             max(10.0, (n_features - 1) / 3.0)))
        else:
            perp = float(min(TOPI_TSNE_PERP, max(1.0, (n_features - 1) / 3.0)))
        if self.verbose:
            print(f'[TopI] p={n_features} perplexity={perp:.2f}')

        start = time.time()
        if self.smacof:
            E_raw, backend = _topi_tsne(D, n_features, perp, self.seed_,
                                         self.backend, self.n_jobs)
        else:
            E_raw, backend = _topi_tsne_staged(D, n_features, perp,
                                               self.seed_, self.backend,
                                               self.n_jobs)
        self.backend_ = backend
        self.tsne_time_ = time.time() - start

        start = time.time()
        if self.smacof:
            emb = _normalize(_smacof_initialization_from_D(
                D, init_coords=_scale_to_dissimilarity(
                    _normalize(E_raw), D),
                max_iter=int(self.smacof_max_iter), seed=self.seed_))
        else:
            emb = _normalize(E_raw)
        self.smacof_time_ = time.time() - start
        self.embedding_ = emb

        if self.n_clusters is not None:
            k_est = int(self.n_clusters)
        else:
            try:
                k_est = int(estimate_n_clusters(
                    D=D, X=(None if self.metric == 'precomputed' else X),
                    seed=self.seed_))
            except Exception:
                warnings.warn('estimate_n_clusters failed, falling back '
                              'to sqrt(p).')
                k_est = max(2, int(round(np.sqrt(n_features))))
        self.k_est_ = k_est

        regime = _topi_regime(n_features, self.regime)
        self.regime_ = regime

        G, nrow, ncol = make_grid(n_features)

        start = time.time()
        if regime == 'exact':
            assign = _ctf_exact(emb, G)
            self.refine_regime_ = 'exact'
        elif regime == 'overlap':
            assign, sinfo = lap_seed_assign(emb, G, nrow, ncol,
                                           verbose=self.verbose)
            self.seed_cost_ = float(((emb - G[assign]) ** 2).sum())
            assign, oinfo = overlap_refine(assign, emb, G, nrow, ncol,
                                           run_size=sinfo['run_size'],
                                           verbose=self.verbose)
            self.lap_seed_info_ = sinfo
            self.overlap_info_ = oinfo
            self.refine_regime_ = (f"overlap w={oinfo['window']} "
                                   f"stride={oinfo['stride']} "
                                   f"({oinfo['rounds']} rounds, "
                                   f"converged={oinfo['converged']})")
        else:  # ladder or greedy, legacy ablation
            k_nn = adaptive_k_nn(n_features, k_est)
            assign = fast_greedy_assign(emb, G, k_nn=k_nn)
            assign, rreg = _coarse_to_fine_refinement(assign, emb, G,
                                                       nrow, ncol,
                                                       return_regime=True)
            self.refine_regime_ = rreg
        self.assign_time_ = time.time() - start
        self.k_nn_ = (adaptive_k_nn(n_features, k_est)
                      if regime in ('ladder', 'greedy') else np.nan)

        assign = np.asarray(assign, dtype=np.int64)
        if len(np.unique(assign)) != n_features:
            raise RuntimeError('TopI assignment is not injective, '
                               'this is a bug, please report it.')
        self.final_cost_ = float(((emb - G[assign]) ** 2).sum())
        rows = np.clip(np.round(G[assign, 1] * (nrow - 1)).astype(int), 0, nrow - 1)
        cols = np.clip(np.round(G[assign, 0] * (ncol - 1)).astype(int), 0, ncol - 1)
        self.grid_ = G
        self.assign_ = rows * ncol + cols
        self.rows_, self.cols_ = rows, cols
        self.dims_ = (int(nrow), int(ncol))
        self.collisions_ = 0

        if self.metric == 'precomputed':
            self.value_scaling_ = 'none'
        elif self.value_scaling == 'minmax':
            self.data_min_ = X.min(axis=0).astype(np.float64)
            span = X.max(axis=0) - X.min(axis=0)
            self.data_max_ = np.where(span > 0, span, 1.0).astype(np.float64)
            self.value_scaling_ = 'minmax'
        elif self.value_scaling == 'zscore':
            self.mean_ = X.mean(axis=0).astype(np.float64)
            std = X.std(axis=0)
            self.scale_ = np.where(std > 0, std, 1.0).astype(np.float64)
            self.value_scaling_ = 'zscore'
        elif self.value_scaling == 'none':
            self.value_scaling_ = 'none'
        else:
            raise ValueError(f"value_scaling must be none, minmax or "
                             f"zscore, got {self.value_scaling!r}")

        if hasattr(X, 'columns'):
            self.feature_names_in_ = [str(c) for c in X.columns]
        else:
            self.feature_names_in_ = [f'f{i}' for i in range(n_features)]
        self.topi_version_ = TOPI_VERSION

        if self.verbose:
            print(f'[TopI] regime={regime} backend={backend} k={k_est} '
                  f'grid={nrow}x{ncol} cost={self.final_cost_:.0f} '
                  f'(tsne {self.tsne_time_:.1f}s, '
                  f'smacof {self.smacof_time_:.1f}s, '
                  f'assign {self.assign_time_:.1f}s)')
        if self.map_dir is not None:
            self.save_map(os.path.join(self.map_dir, 'topi_map'))
            self.plot_map(path=os.path.join(
                self.map_dir, f'{self.figure_name}.png'))
        return self

    def _check_fitted(self):
        if not hasattr(self, 'assign_'):
            raise RuntimeError('TopI instance is not fitted yet, call '
                               'fit() first.')

    def _scale_values(self, X):
        if self.value_scaling_ == 'minmax':
            return (X - self.data_min_) / self.data_max_
        if self.value_scaling_ == 'zscore':
            return (X - self.mean_) / self.scale_
        return X

    def transform(self, X):
        self._check_fitted()
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f'X must be (n_samples, {self.n_features_in_}), '
                             f'got {X.shape}')
        if not np.isfinite(X).all():
            raise ValueError('X contains NaN/inf; impute or drop first.')
        Xs = self._scale_values(X).astype(np.float32)
        nrow, ncol = self.dims_
        n = X.shape[0]
        imgs = np.zeros((n, 1, nrow, ncol), dtype=np.float32)
        imgs[:, 0, self.rows_, self.cols_] = Xs
        return imgs

    def get_feature_map(self):
        self._check_fitted()
        return pd.DataFrame({
            'feature': self.feature_names_in_,
            'row': self.rows_, 'col': self.cols_, 'cell': self.assign_})

    def save_map(self, path_base):
        self._check_fitted()
        os.makedirs(os.path.dirname(os.path.abspath(path_base)),
                    exist_ok=True)
        csv_p, npz_p = f'{path_base}.csv', f'{path_base}.npz'
        self.get_feature_map().to_csv(csv_p, index=False)
        np.savez_compressed(npz_p, assign=self.assign_, dims=self.dims_,
                            embedding=self.embedding_, grid=self.grid_,
                            rows=self.rows_, cols=self.cols_,
                            topi_version=TOPI_VERSION,
                            seed=self.seed_)
        if self.verbose:
            print(f'[TopI] map written: {csv_p}, {npz_p}')
        return csv_p, npz_p

    @staticmethod
    def load(path_base):
        z = np.load(f'{path_base}.npz', allow_pickle=False)
        obj = TopI(seed=int(z['seed']))
        obj.assign_ = z['assign']
        obj.dims_ = tuple(int(v) for v in z['dims'])
        obj.rows_ = z['rows']
        obj.cols_ = z['cols']
        obj.embedding_ = z['embedding']
        obj.grid_ = z['grid']
        obj.n_features_in_ = len(obj.assign_)
        obj.feature_names_in_ = [f'f{i}' for i in range(obj.n_features_in_)]
        obj.value_scaling_ = 'none'
        obj.collisions_ = 0
        obj.topi_version_ = str(z['topi_version'])
        obj.seed_ = int(z['seed'])
        return obj

    def plot_map(self, labels=None, path=None):
        self._check_fitted()
        import matplotlib.pyplot as plt
        nrow, ncol = self.dims_
        if labels is None:
            labels = np.arange(self.n_features_in_)
        labels = np.asarray(labels)
        fig, ax = plt.subplots(figsize=(4, 4))
        cg = np.full((nrow, ncol), np.nan)
        cg[self.rows_, self.cols_] = labels
        im = ax.imshow(cg, interpolation='nearest', aspect='auto')
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f'TopI layout ({nrow}x{ncol}, '
                     f'v{getattr(self, "topi_version_", "?")})')
        ax.set_xlabel('Grid Column')
        ax.set_ylabel('Grid Row')
        fig.tight_layout()
        if path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(path)),
                        exist_ok=True)
            fig.savefig(path, dpi=200, bbox_inches='tight')
            plt.close(fig)
            if self.verbose:
                print(f'[TopI] figure written: {path}')
            return path
        return fig


# pipeline facade


def run_pipeline(name, X, D=None, seed=42, n_cluster=None, **kw):
    """Run a named pipeline (TOI, TopoImage or TopI) end-to-end. Pass
    regime=ladder, greedy or exact in kw to override the assignment
    machinery. Returns (coords, assign)."""
    if name not in PIPELINES:
        raise ValueError(f"unknown pipeline {name!r}; choose from "
                         f"{sorted(PIPELINES)}")
    init_hybrid = PIPELINES[name]
    k_est = resolve_n_cluster(n_cluster, D=D, X=X, seed=seed)
    coords = initial_coords(X=X, D=D, init_hybrid=init_hybrid,
                            seed=seed, **{k: v for k, v in kw.items()
                                          if k in ('signed', 'perplexity',
                                                   'tsne_anchor',
                                                   'max_iter')})
    coords = _normalize(coords)
    n_features = coords.shape[0]
    G, nrow, ncol = make_grid(n_features)
    regime = _topi_regime(n_features, kw.get('regime', 'auto'))
    if regime == 'exact':
        assign = _ctf_exact(coords, G)
    elif regime == 'overlap':
        assign, sinfo = lap_seed_assign(coords, G, nrow, ncol)
        assign, _ = overlap_refine(assign, coords, G, nrow, ncol,
                                   run_size=sinfo['run_size'])
    else:  # ladder or greedy, legacy ablation
        k_nn = adaptive_k_nn(n_features, k_est)
        assign = fast_greedy_assign(coords, G, k_nn=k_nn)
        assign, _ = _coarse_to_fine_refinement(assign, coords, G,
                                               nrow, ncol,
                                               return_regime=True)
    return coords, assign
