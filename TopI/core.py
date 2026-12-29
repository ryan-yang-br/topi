"""TopI: tabular-to-image (T2I) transformation via correlation-preserving
feature layouts on grids.

Pipeline: D = 1 - corr(X) -> (PCA-init) staged t-SNE -> assignment -> image.
TopI(smacof=False) uses the staged t-SNE embedding; TopI(smacof=True) is the
legacy TOI variant (random-init t-SNE(p/3) + SMACOF refinement).

Assignment (regime):
  exact   one global Hungarian solve (default for p <= EXACT_MAX_P)
  overlap Hilbert-block LAP seed (lap_seed_assign) + overlapping patch
          refinement (overlap_refine); default for large p
  ladder / greedy  legacy greedy + coarse-to-fine ladder, kept for ablation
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

__all__ = ['TopI', 'run_pipeline', 'PIPELINES',
           'make_grid', 'fast_greedy_assign',
           'compute_dissimilarity', 'initial_coords',
           'adaptive_k_nn', 'estimate_n_clusters',
           'resolve_n_cluster', 'print_adaptive_params',
           'hilbert_order', 'onion_order',
           'lap_seed_assign', 'overlap_refine',
           'adaptive_seed_run_size', 'adaptive_overlap_window',
           'N_CLUSTER', 'MIN_CLUSTER', 'KNN_FLOOR',
           'EXACT_MAX_P', 'TOPI_VERSION',
           'HILBERT_LATTICE_SIDE', 'SEED_RUN_SIZE',
           'OVERLAP_W', 'OVERLAP_STRIDE', 'OVERLAP_ROUNDS', 'LAP_EPS',
           'TOPI_TSNE_PERP', 'TOPI_TSNE_SCHEDULE', 'TOPI_TSNE_INIT_SCALE']

TOPI_VERSION = '1.2.2'

# ----------------------------------------------------------------------------
# constants
# ----------------------------------------------------------------------------
N_CLUSTER = 20                # default K when estimation is not used
MIN_CLUSTER = 2
KNN_FLOOR = 30
EXACT_MAX_P = 9999            # 'auto' regime: exact LAP up to this p
MAX_COARSE_SIDE = 128         # feasibility cap on any Hungarian window side

# Hilbert-block seed + overlapping refinement (manuscript sec. 2.3-2.4):
# b = 81 (9 x 9 runs), w = 27 ~ 3x run side, stride 18 (9-cell overlap).
HILBERT_LATTICE_SIDE = 1 << 14
SEED_RUN_SIZE = 81
OVERLAP_W = 27
OVERLAP_STRIDE = 18
OVERLAP_ROUNDS = 12
LAP_EPS = 1e-12               # strict-improvement commit threshold

# TopI embedding: fixed perplexity + staged openTSNE schedule (Kobak &
# Linderman 2021 PCA init).
TOPI_TSNE_PERP = 50.0
TOPI_TSNE_SCHEDULE = ((100, 12.0), (150, 12.0), (250, 1.0), (500, 1.0))
TOPI_TSNE_INIT_SCALE = 1e-4

PIPELINES = {
    'TOI':       'tsne_then_smacof',
    'TopoImage': 'smacof',
    'TopI':      'tsne_only',
}

# ----------------------------------------------------------------------------
# adaptive rules
# ----------------------------------------------------------------------------

def adaptive_k_nn(p, k_est=None):
    """k_nn = min(p - 1, max(KNN_FLOOR, floor(1.2 p / K)))."""
    k = int(np.floor(1.2 * p / max(int(k_est), 1))) if k_est else KNN_FLOOR
    return int(min(p - 1, max(KNN_FLOOR, k)))


def _topi_regime(p, regime):
    """Resolve regime='auto' to 'exact' or 'overlap'."""
    if regime not in ('auto', 'exact', 'overlap', 'ladder', 'greedy'):
        raise ValueError(f"regime must be 'auto'|'exact'|'overlap'|"
                         f"'ladder'|'greedy', got {regime!r}")
    if regime != 'auto':
        return regime
    return 'exact' if int(p) <= EXACT_MAX_P else 'overlap'


# ----------------------------------------------------------------------------
# grid + normalization
# ----------------------------------------------------------------------------

def make_grid(n):
    """Exactly n lattice points (row-major) on the unit square.
    Returns (G, nr, nc) with nr * nc >= n and nr ~ nc ~ sqrt(n)."""
    if n < 1:
        raise ValueError("n must be a positive integer.")
    nr = max(int(np.floor(np.sqrt(n))), 1)
    nc = int(np.ceil(n / nr))
    while nr * nc < n:
        nr += 1
        nc = int(np.ceil(n / nr))
    gx = np.linspace(0.0, 1.0, nc)
    gy = np.linspace(0.0, 1.0, nr)
    G = np.array([[x, y] for y in gy for x in gx])[:n]
    return G, nr, nc


def _grid_matrix(G, nr, nc):
    """Raster map cell -> feature index (-1 = padding)."""
    gm = np.full((nr, nc), -1, dtype=np.int64)
    r = np.clip(np.round(G[:, 1] * (nr - 1)).astype(int), 0, nr - 1)
    c = np.clip(np.round(G[:, 0] * (nc - 1)).astype(int), 0, nc - 1)
    gm[r, c] = np.arange(G.shape[0])
    return gm


def _normalize(coords):
    """Affine map to the unit square (per axis)."""
    coords = np.asarray(coords, dtype=np.float64)
    mins, maxs = coords.min(axis=0), coords.max(axis=0)
    spans = np.where(maxs == mins, 1.0, maxs - mins)
    return (coords - mins) / spans


def _scale_to_dissimilarity(coords, D):
    """Rescale coords to the scale of D (std of its positive entries)."""
    D_scale = np.std(D[D > 0]) if np.any(D > 0) else 1.0
    coord_scale = np.std(coords)
    return coords * (D_scale / coord_scale) if coord_scale > 1e-12 else coords


# ----------------------------------------------------------------------------
# dissimilarity + K estimation
# ----------------------------------------------------------------------------

def compute_dissimilarity(X, corr="pearson", signed=True, shrinkage=0.0):
    """D = clip(1 - cor, 0, None) from X = (n_samples, n_features).
    corr: 'pearson' or 'spearman'; signed=False uses 1 - |cor|."""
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
    """Estimate K by KMeans silhouette over k in [k_min, k_max], floored at
    MIN_CLUSTER.  X may be sample-major (n_samples, p) or feature-major."""
    if D is None and X is None:
        warnings.warn("estimate_n_clusters: no data; falling back to "
                      f"N_CLUSTER={N_CLUSTER}.")
        return N_CLUSTER

    if X is not None and D is not None \
            and X.shape[0] != D.shape[0] and X.shape[1] == D.shape[0]:
        X = X.T
    p = X.shape[0] if X is not None else D.shape[0]

    k_min = max(2, int(k_min if k_min is not None else MIN_CLUSTER))
    k_max = int(k_max)

    rng = np.random.default_rng(seed)
    idx = (np.sort(rng.choice(p, sample_size, replace=False))
           if p > sample_size else np.arange(p))
    m = len(idx)

    if D is not None:
        D_sub = D[np.ix_(idx, idx)].astype(np.float64, copy=True)
    else:
        Xf = X[idx] if X.shape[0] == p else X.T[idx]
        D_sub = compute_dissimilarity(Xf.T, signed=signed)
    np.fill_diagonal(D_sub, 0.0)
    D_sub = np.clip((D_sub + D_sub.T) / 2.0, 0.0, None)

    Z = (_zscore_rows(X[idx]) if X is not None
         else _cmds_embed(D_sub, n_components=max(2, min(10, m - 1))))
    ks = list(range(k_min, min(k_max, m - 2) + 1))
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
        print("[TOPOI] silhouette sweep: "
              + ", ".join(f"{k}:{s:.3f}" for k, s in sil_curve), flush=True)
        print(f"[TOPOI] estimated N_CLUSTER = {n_est} "
              f"(best silhouette = {best_sil:.3f})", flush=True)
        if best_sil < 0.05:
            warnings.warn("Weak cluster structure (silhouette < 0.05).")
    return n_est


def resolve_n_cluster(n_cluster=None, D=None, X=None, seed=42, verbose=False):
    """Known K is used (floored at MIN_CLUSTER); None triggers estimation."""
    if n_cluster is not None:
        n = int(n_cluster)
        if n < MIN_CLUSTER:
            warnings.warn(f"n_cluster={n} < MIN_CLUSTER={MIN_CLUSTER}; "
                          f"using {MIN_CLUSTER}.")
            n = MIN_CLUSTER
        return n
    return estimate_n_clusters(D=D, X=X, seed=seed, verbose=verbose)


# ----------------------------------------------------------------------------
# stages 1-2: embedding
# ----------------------------------------------------------------------------

def _mds_initialization_from_D(D):
    B = D ** 2
    B *= -0.5
    B -= B.mean(axis=1, keepdims=True)
    B -= B.mean(axis=0, keepdims=True)
    B += B.mean()
    eigvals, eigvecs = np.linalg.eigh(B)
    order = np.argsort(eigvals)[::-1]
    top = np.clip(eigvals[order[:2]], 0.0, None)
    return eigvecs[:, order[:2]] * np.sqrt(top)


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
    """Top-2 classical-MDS coordinates of D (= top-2 PCs of row-standardized
    X when D = 1 - cor; Kobak & Linderman 2021), rescaled to std `scale`.

    Uses a chunked LinearOperator + scipy eigsh for the top-2 eigenpairs of
    B = -H D^2 H / 2, with a pinned ARPACK start vector for determinism;
    falls back to the dense solve on any failure."""
    D = np.asarray(D, dtype=np.float64)
    p = D.shape[0]

    def _mv(v):
        v = np.asarray(v, dtype=np.float64).ravel()
        u = v - v.mean()
        out = np.empty(p, dtype=np.float64)
        for r0 in range(0, p, 1024):
            r1 = min(r0 + 1024, p)
            out[r0:r1] = (D[r0:r1] ** 2) @ u
        out -= out.mean()
        return -0.5 * out

    Y = None
    try:
        from scipy.sparse.linalg import LinearOperator, eigsh
        A = LinearOperator((p, p), matvec=_mv, dtype=np.float64)
        # pin the ARPACK start vector: an unpinned v0 is drawn at random, and
        # the ~1e-3 solver noise snowballs through the t-SNE schedule into a
        # different local minimum on every run
        _v0 = np.random.default_rng(1234567890).standard_normal(p)
        _n0 = np.linalg.norm(_v0)
        if _n0 > 0:
            _v0 = _v0 / _n0
        vals, vecs = eigsh(A, k=2, which='LA', v0=_v0)
        order = np.argsort(vals)[::-1]
        top = np.clip(vals[order], 0.0, None)
        Y = vecs[:, order] * np.sqrt(top)
    except Exception:
        Y = None
    if Y is None or not np.all(np.isfinite(Y)):
        B = D ** 2
        B *= -0.5
        B -= B.mean(axis=1, keepdims=True)
        B -= B.mean(axis=0, keepdims=True)
        B += B.mean()
        eigvals, eigvecs = np.linalg.eigh(B)
        order = np.argsort(eigvals)[::-1][:2]
        Y = eigvecs[:, order] * np.sqrt(np.clip(eigvals[order], 0.0, None))

    sd = Y[:, 0].std()
    if sd > 1e-12:
        Y = Y / sd
    return np.ascontiguousarray(Y) * scale


def _topi_tsne_staged(D, p, perp, seed, backend, n_jobs,
                      schedule=TOPI_TSNE_SCHEDULE,
                      init_scale=TOPI_TSNE_INIT_SCALE):
    """TopI t-SNE: PCA(-MDS) init + staged openTSNE optimization at fixed
    perplexity.  Falls back to sklearn TSNE with the array init, then to a
    random-init fit.  Returns (embedding, backend_str)."""
    init = _pca_init_from_D(D, scale=init_scale)

    if backend in ('auto', 'opentsne'):
        try:
            from openTSNE import TSNEEmbedding
            from openTSNE.affinity import PerplexityBasedNN
        except ImportError:
            if backend == 'opentsne':
                raise
        else:
            aff = PerplexityBasedNN(D, perplexity=float(perp),
                                    metric='precomputed', n_jobs=n_jobs)
            emb = TSNEEmbedding(init, aff,
                                negative_gradient_method=('fft' if p >= 1000
                                                          else 'bh'),
                                random_state=seed)
            lr = max(p / 12.0 / 4.0, 50.0)
            for step, exag in schedule:
                emb = emb.optimize(n_iter=int(step), exaggeration=float(exag),
                                   learning_rate=lr)
            E = np.array(emb)
            del emb, aff
            return E, 'opentsne-staged(pca)'

    try:
        E = TSNE(n_components=2, metric='precomputed', perplexity=float(perp),
                 random_state=seed, init=np.asarray(init, dtype=np.float64),
                 learning_rate='auto', n_iter=1000).fit_transform(D)
        return np.asarray(E, dtype=np.float64), 'sklearn(pca)'
    except Exception:
        pass
    E, be = _topi_tsne(D, p, perp, seed, backend='sklearn', n_jobs=n_jobs)
    return E, be + '(random; array init rejected)'


def initial_coords(X=None, D=None, init_hybrid='tsne_then_smacof',
                   signed=True, perplexity=None, seed=42,
                   tsne_anchor='random', max_iter=300):
    """Stages 1-2 for TOI and its ablations ('tsne_only' = TopI).
    tsne_anchor is accepted for API compatibility but ignored on the
    tsne_only path (the init is the classical-MDS skeleton of D)."""
    if D is None and X is None:
        raise ValueError("Either X or D must be provided")
    if D is None:
        D = compute_dissimilarity(X, signed=signed)

    if init_hybrid == 'mds_only':
        coords = _mds_initialization_from_D(D)
    elif init_hybrid == 'tsne_only':
        pp = (float(min(TOPI_TSNE_PERP, max(1.0, (D.shape[0] - 1) / 3.0)))
              if perplexity is None else
              float(min(float(perplexity), max(1.0, (D.shape[0] - 1) / 3.0))))
        coords, _ = _topi_tsne_staged(D, D.shape[0], pp, seed, 'auto', -1)
    elif init_hybrid == 'smacof':
        coords = _smacof_initialization_from_D(D, max_iter=max_iter, seed=seed)
    elif init_hybrid == 'tsne_then_smacof':
        if perplexity is None:
            perplexity = max(1.0, (D.shape[0] - 1) / 3.0)
        ct = _tsne_initialization_from_D(D, perplexity, seed,
                                         anchor=tsne_anchor)
        coords = _smacof_initialization_from_D(
            D, init_coords=_scale_to_dissimilarity(ct, D),
            max_iter=max_iter, seed=seed)
    else:
        raise ValueError(f"Unknown init_hybrid: {init_hybrid}")
    return _normalize(coords)


# ----------------------------------------------------------------------------
# stage 3 (legacy): greedy rasterisation
# ----------------------------------------------------------------------------

def fast_greedy_assign(coords, G, k_nn=None, n_cluster=N_CLUSTER):
    """[legacy] kNN-seeded greedy bijection onto the raster: each feature
    (in fit-priority order) takes the first free cell among its k_nn
    nearest raster cells, with a global-nearest fallback.  The fallback
    leaves displacement unbounded, which is why the legacy path needed the
    coarse-to-fine ladder."""
    n, n_grid = coords.shape[0], G.shape[0]
    if k_nn is None:
        k_nn = adaptive_k_nn(n, n_cluster)
    k = int(min(k_nn, n_grid))
    nbrs = NearestNeighbors(n_neighbors=k, metric="sqeuclidean").fit(G)
    distances, indices = nbrs.kneighbors(coords)
    order = np.argsort(distances[:, 0])
    assign = np.zeros(n, dtype=np.int64)
    used = np.zeros(n_grid, dtype=bool)
    for gi in order:
        free = indices[gi][~used[indices[gi]]]
        if free.size:
            assign[gi] = free[0]
            used[free[0]] = True
        else:
            remaining = np.flatnonzero(~used)
            if remaining.size == 0:
                break
            d = ((G[remaining, 0] - coords[gi, 0]) ** 2
                 + (G[remaining, 1] - coords[gi, 1]) ** 2)
            assign[gi] = remaining[np.argmin(d)]
            used[assign[gi]] = True
    return assign


# ----------------------------------------------------------------------------
# stage 3: Hilbert-feature / onion-grid bijective seed
# ----------------------------------------------------------------------------

def _hilbert_d(x, y, side):
    """Hilbert-curve index of integer cell (x, y) on a side x side lattice
    (side must be a power of two)."""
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
    """Indices of the 2-D points XY in Hilbert-curve order: points are
    quantised onto a fine side x side lattice and sorted by their Hilbert
    index, so equal-size cuts of the traversal are compact, 4-connected
    territories.  Vectorised; O(p log p)."""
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
        m = ry == 0                       # reflect (rx == 1), then transpose
        r1 = m & (rx == 1)
        x[r1] = s - 1 - x[r1]
        y[r1] = s - 1 - y[r1]
        xm, ym = x[m], y[m]
        x[m], y[m] = ym, xm
        s //= 2
    return np.argsort(d, kind='stable')


def onion_order(G, nr, nc, run_side=9):
    """Indices of the populated grid cells G in centre-out ("onion") order:
    the grid is partitioned into run_side x run_side sub-blocks anchored at
    the centre, sub-blocks are visited ring by ring around the centre
    (clockwise), and cells inside a sub-block follow row-major order.
    Equal-size cuts of the sequence are solid square territories.
    Unpopulated cells are skipped, so the result is a permutation of
    range(len(G)).  O(p)."""
    G = np.asarray(G, dtype=np.float64)
    rows = np.rint(G[:, 1] * (nr - 1)).astype(np.int64)
    cols = np.rint(G[:, 0] * (nc - 1)).astype(np.int64)
    np.clip(rows, 0, nr - 1, out=rows)
    np.clip(cols, 0, nc - 1, out=cols)
    lut = np.full(nr * nc, -1, dtype=np.int64)   # (row, col) -> index in G
    lut[rows * nc + cols] = np.arange(len(G), dtype=np.int64)
    s = max(1, int(run_side))
    r0, c0 = (nr - 1) // 2, (nc - 1) // 2
    lo_r, lo_c = int(r0 - (s - 1) // 2), int(c0 - (s - 1) // 2)
    # block index range covering the grid: k with lo + s*k in [0, n)
    ki_r, ka_r = int(np.floor((0 - lo_r) / s)), int(np.floor((nr - 1 - lo_r) / s))
    ki_c, ka_c = int(np.floor((0 - lo_c) / s)), int(np.floor((nc - 1 - lo_c) / s))
    max_ring = max(abs(ki_r), abs(ka_r), abs(ki_c), abs(ka_c))
    out = []
    for R in range(max_ring + 1):
        if R == 0:
            ring = [(0, 0)]
        else:
            ring = [(-R, J) for J in range(-R, R + 1)]   # top, L -> R
            ring += [(I, R) for I in range(-R + 1, R + 1)]   # right, T -> B
            ring += [(R, J) for J in range(R - 1, -R - 1, -1)]  # bottom, R->L
            ring += [(I, -R) for I in range(R - 1, -R, -1)]     # left, B -> T
        for I, J in ring:
            if not (ki_r <= I <= ka_r and ki_c <= J <= ka_c):
                continue
            rb = max(lo_r + s * I, 0)
            re = min(lo_r + s * I + s, nr)
            cb = max(lo_c + s * J, 0)
            ce = min(lo_c + s * J + s, nc)
            if rb >= re or cb >= ce:
                continue
            rr = np.arange(rb, re)[:, None]
            cc = np.arange(cb, ce)[None, :]
            flat = (rr * nc + cc).ravel()
            cells = lut[flat]
            cells = cells[cells >= 0]            # skip unpopulated cells
            if len(cells):
                out.append(cells)
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def adaptive_seed_run_size(p, max_runs=4096):
    """Hilbert run size b: SEED_RUN_SIZE while the centroid LAP is at most
    max_runs x max_runs; beyond that the smallest perfect square that
    restores the cap.  Keeps allocator memory O(max_runs^2) for any p."""
    p = int(p)
    if p <= max_runs * SEED_RUN_SIZE:
        return int(SEED_RUN_SIZE)
    s = int(np.ceil(np.sqrt(p / float(max_runs))))
    return max(int(SEED_RUN_SIZE), s * s)


def lap_seed_assign(emb, G, nr=None, nc=None, run_size=None, verbose=False):
    """Stage 3: two-level bijective Hilbert-block seed.

    Features are cut into equal-size runs along a Hilbert traversal of the
    embedding; populated cells are cut along the onion traversal.  One
    exact LAP on run centroids decides the global allocation (contention
    resolved by cost), and each run pair is placed by an exact b x b
    Hungarian solve.  Every feature lands inside one compact run of cells
    near its embedding neighbourhood, so the output is a bijection and no
    k_nn / cluster-count estimate enters the assignment.

    Returns (assign, info); info records run_size, n_runs, lap_size,
    seconds and displacement diagnostics in grid-pitch units."""
    emb = np.asarray(emb, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    p = len(emb)
    if nr is None or nc is None:
        _, nr, nc = make_grid(p)
    b = int(run_size) if run_size is not None else adaptive_seed_run_size(p)
    base = max(16, b)
    cuts = np.arange(base, p, base)

    t0 = time.time()
    f_seq = hilbert_order(emb)
    g_seq = onion_order(G, nr, nc, run_side=int(round(np.sqrt(base))))
    f_parts = np.split(f_seq, cuts)
    g_parts = np.split(g_seq, cuts)
    assert len(f_parts) == len(g_parts)
    m = len(f_parts)
    has_tail = (p % base) != 0     # ragged tail pairs with itself
    n_eq = m - 1 if has_tail else m

    assign = np.empty(p, dtype=np.int64)

    def _place(feats, cells_k):
        ri, ci = linear_sum_assignment(
            cdist(emb[feats], G[cells_k], metric='sqeuclidean'))
        assign[feats[ri]] = cells_k[ci]

    if n_eq > 0:
        fc = np.vstack([emb[c].mean(axis=0) for c in f_parts[:n_eq]])
        gc = np.vstack([G[c].mean(axis=0) for c in g_parts[:n_eq]])
        r, cidx = linear_sum_assignment(
            cdist(fc, gc, metric='sqeuclidean'))
        for i, j in zip(r, cidx):
            _place(f_parts[i], g_parts[j])
    if has_tail:
        _place(f_parts[-1], g_parts[-1])
    assert len(np.unique(assign)) == p, 'Hilbert-block seed is not a bijection!'

    scale = np.array([nc - 1.0, nr - 1.0])
    disp = np.linalg.norm((G[assign] - emb) * scale, axis=1)
    info = dict(run_size=b, n_runs=m, lap_size=n_eq,
                seconds=time.time() - t0,
                max_disp_cells=float(disp.max()),
                rms_disp_cells=float(np.sqrt((disp ** 2).mean())))
    if verbose:
        print(f'[TopI] LAP seed: {m} runs of {b} pts -> one exact {n_eq}x{n_eq} '
              f'centroid LAP + {m} pair solves in {info["seconds"]:.1f}s | '
              f'max displacement {info["max_disp_cells"]:.1f} cells', flush=True)
    return assign, info


# ----------------------------------------------------------------------------
# stage 4: refinement -- exact / legacy ladder / overlapping patches
# ----------------------------------------------------------------------------

def _ctf_ladder_scales(p, n_stages=4):
    """Geometric CTF ladder: s_i = floor(s_1 * (2/3)^(i-1)) with
    s_1 = floor(sqrt(p)/2) + 2, capped at MAX_COARSE_SIDE.  Coarse -> fine.

    _ctf_ladder_scales(10000) -> [52, 34, 23, 15]"""
    base = int(np.sqrt(int(p)) / 2.0) + 2
    scales = []
    for i in range(int(n_stages)):
        s = int(base * (2.0 / 3.0) ** i)
        if s >= 4 and s * s <= MAX_COARSE_SIDE ** 2:
            scales.append(s)
    if not scales:
        s = min(base, MAX_COARSE_SIDE)
        if s >= 4:
            scales.append(s)
    seen, out = set(), []
    for s in scales:
        if s not in seen:
            seen.add(s); out.append(s)
    return out


def _patch_lap(emb, G, cells_occ, feats):
    """Square LAP between features (rows) and their current cells (cols).
    Returns the new cell ids (same length as feats)."""
    Y = emb[feats]
    Gc = G[cells_occ]
    r, c = linear_sum_assignment(cdist(Y, Gc, metric='sqeuclidean'))
    out = np.empty(len(feats), dtype=np.int64)
    out[r] = cells_occ[c]
    return out


def _ctf_pass(assign, emb, G, nr, nc, s, anchor):
    """One disjoint-patch Hungarian pass at scale s.  'tl' anchors at
    (0, 0); 'br' anchors so the last window ends flush with the grid edge
    (seam shifting).  Commits only on strict cost improvement."""
    improved = 0
    if anchor == 'tl':
        rstarts = list(range(0, nr, s))
        cstarts = list(range(0, nc, s))
    else:
        rstarts = sorted({max(0, nr - k * s)
                          for k in range(1, nr // s + 2)})
        cstarts = sorted({max(0, nc - k * s)
                          for k in range(1, nc // s + 2)})
    cell2feat = {int(c): f for f, c in enumerate(assign)}
    for r0 in rstarts:
        r1 = min(r0 + s, nr)
        for c0 in cstarts:
            c1 = min(c0 + s, nc)
            feats = [cell2feat[r * nc + c] for r in range(r0, r1)
                     for c in range(c0, c1) if (r * nc + c) in cell2feat]
            if len(feats) < 2:
                continue
            feats = np.asarray(feats, dtype=np.int64)
            cells_occ = assign[feats]
            old = ((emb[feats] - G[cells_occ]) ** 2).sum()
            new_assign = _patch_lap(emb, G, cells_occ, feats)
            new = ((emb[feats] - G[new_assign]) ** 2).sum()
            if new < old - 1e-12:
                for f, cell in zip(feats, new_assign):
                    assign[f] = cell
                    cell2feat[int(cell)] = int(f)
                improved += 1
    return improved


def _ctf_exact(coords, G):
    """Globally optimal assignment by a single full LAP."""
    cost = cdist(coords, G, metric="sqeuclidean")
    row, col = linear_sum_assignment(cost)
    out = np.empty(coords.shape[0], dtype=np.int64)
    out[row] = col
    return out


def _coarse_to_fine_refinement(assign, emb, G, gm=None, nr=None, nc=None,
                               n_stages=4, return_regime=False, **_):
    """[legacy] exact LAP for p <= EXACT_MAX_P; otherwise disjoint-patch
    ladder refinement at n_stages scales with tl/br anchoring and
    strict-improvement commits.  Non-overlap preserves the bijection.

    Returns (assign, regime_str) when return_regime=True."""
    assign = np.asarray(assign, dtype=np.int64).copy()
    p = len(emb)
    if int(p) <= EXACT_MAX_P:
        a = _ctf_exact(emb, G)
        return (a, 'exact') if return_regime else a
    if nr is None or nc is None:
        _, nr, nc = make_grid(p)
    scales = _ctf_ladder_scales(p, n_stages)
    for s in scales:
        for anchor in ('tl', 'br'):
            if anchor == 'br' and nr % s == 0 and nc % s == 0:
                continue
            _ctf_pass(assign, emb, G, nr, nc, s, anchor)
    regime = f'Stage-{len(scales)} ladder {scales}'
    return (assign, regime) if return_regime else assign


def adaptive_overlap_window(run_size=None):
    """Refinement window side w ~ 3x the run side (27 for b = 81)."""
    b = int(SEED_RUN_SIZE if run_size is None else run_size)
    return int(max(OVERLAP_W, 3 * int(np.ceil(np.sqrt(b)))))


def _win_starts(n, w, stride):
    """Window start positions covering [0, n) with side w and given stride;
    a flush start at n - w guarantees full edge coverage."""
    if n <= w:
        return [0]
    starts = list(range(0, n - w + 1, stride))
    if starts[-1] != n - w:
        starts.append(n - w)
    return starts


def _overlap_pass(assign, emb, G, nr, nc, w, stride, anchor='tl'):
    """One sweep of overlapping w x w window LAPs, `stride` apart.  Each
    window re-solves the exact LAP between the features currently in it
    and those cells, committing only on strict improvement (LAP_EPS), so
    the bijection is preserved and the cost strictly decreases.
    anchor='br' sweeps from the bottom-right corner."""
    cell2feat = {int(c): f for f, c in enumerate(assign)}
    rs = _win_starts(nr, w, stride)
    cs = _win_starts(nc, w, stride)
    if anchor == 'br':
        rs, cs = rs[::-1], cs[::-1]
    improved = 0
    for r0 in rs:
        r1 = min(r0 + w, nr)
        for c0 in cs:
            c1 = min(c0 + w, nc)
            feats = np.asarray(
                [cell2feat[r * nc + c] for r in range(r0, r1)
                 for c in range(c0, c1) if (r * nc + c) in cell2feat],
                dtype=np.int64)
            if len(feats) < 2:
                continue
            cells_occ = assign[feats]
            old = ((emb[feats] - G[cells_occ]) ** 2).sum()
            new_assign = _patch_lap(emb, G, cells_occ, feats)
            new = ((emb[feats] - G[new_assign]) ** 2).sum()
            if new < old - LAP_EPS:
                for f, cell in zip(feats, new_assign):
                    assign[f] = cell
                    cell2feat[int(cell)] = int(f)
                improved += 1
    return improved


def overlap_refine(assign, emb, G, nr=None, nc=None, w=None, stride=None,
                   max_rounds=OVERLAP_ROUNDS, run_size=None, verbose=False):
    """Stage 4: monotone overlapping patch refinement.  Because the seed
    already settles global allocation, refinement operates at a single
    fixed window scale (memory O(w^2), constant in p).  Sweeps alternate
    tl/br origins; rounds repeat until a zero-improvement round (cap
    max_rounds).  Bijection preserved; cost non-increasing.

    Returns (assign, info); info records w, stride, per-round improving
    counts and costs, and the converged flag."""
    assign = np.asarray(assign, dtype=np.int64).copy()
    p = len(emb)
    if nr is None or nc is None:
        _, nr, nc = make_grid(p)
    if w is None:
        w = adaptive_overlap_window(run_size)
    if stride is None:
        stride = max(OVERLAP_STRIDE, (2 * int(w)) // 3)
    w, stride = int(w), max(1, min(int(stride), int(w)))
    info = dict(w=w, stride=stride, rounds=0, improved=[], costs=[],
                converged=False)
    for rnd in range(1, int(max_rounds) + 1):
        t0 = time.time()
        imp = _overlap_pass(assign, emb, G, nr, nc, w, stride,
                            anchor='br' if rnd % 2 == 0 else 'tl')
        cst = float(((emb - G[assign]) ** 2).sum())
        info['rounds'] = rnd
        info['improved'].append(imp)
        info['costs'].append(cst)
        if verbose:
            print(f'[TopI] overlap round {rnd}: {imp} improving windows, '
                  f'cost {cst:.0f} ({time.time() - t0:.1f}s)', flush=True)
        if imp == 0:
            info['converged'] = True
            break
    assert len(np.unique(assign)) == p, \
        'overlap refinement broke the bijection!'
    return assign, info


# ----------------------------------------------------------------------------
# optional swap polisher (kept for API compatibility)
# ----------------------------------------------------------------------------

def _swap_refinement(assign, coords, G, n_iter, rng, k_nn=50,
                     n_candidates=20):
    p = coords.shape[0]
    k_nn = int(min(k_nn, p))
    if k_nn < 2 or n_iter <= 0:
        return assign
    nbrs = NearestNeighbors(n_neighbors=k_nn,
                            metric="sqeuclidean").fit(coords)
    _, nn_idx = nbrs.kneighbors(coords)
    del nbrs
    hi = min(n_candidates + 1, k_nn)
    for _ in range(n_iter):
        improvements = 0
        for i in rng.permutation(p):
            for j in nn_idx[i, 1:hi]:
                pos_i, pos_j = assign[i], assign[j]
                if pos_i == pos_j:
                    continue
                d_curr = (np.sum((coords[i] - G[pos_i]) ** 2)
                          + np.sum((coords[j] - G[pos_j]) ** 2))
                d_swap = (np.sum((coords[i] - G[pos_j]) ** 2)
                          + np.sum((coords[j] - G[pos_i]) ** 2))
                if d_swap < d_curr - 1e-6:
                    assign[i], assign[j] = pos_j, pos_i
                    improvements += 1
        if improvements == 0:
            break
    return assign


# ----------------------------------------------------------------------------
# reporting
# ----------------------------------------------------------------------------

def print_adaptive_params(p, nr=None, nc=None, n_cluster=N_CLUSTER):
    if nr is None or nc is None:
        _, nr, nc = make_grid(p)
    perp_topi = float(min(TOPI_TSNE_PERP, max(1.0, (p - 1) / 3.0)))
    print(f"\n{'=' * 70}")
    print(f"TOPOI ADAPTIVE PARAMETERS for p={p}")
    print(f"{'=' * 70}")
    print(f"  Grid: {nr} x {nc} = {nr * nc} cells (padding {nr * nc - p})")
    print(f"  N_CLUSTER (K): {n_cluster}")
    print(f"  k_nn (Stage 3): {adaptive_k_nn(p, n_cluster)}")
    print(f"  perplexity (Stage 1): TopI default {perp_topi:.1f} "
          f"(PCA-init, staged); TOI legacy p/3 = {p / 3:.1f}")
    reg = _topi_regime(p, 'auto')
    print(f"  regime: {reg}  (EXACT_MAX_P={EXACT_MAX_P})")
    if reg == 'overlap':
        b = adaptive_seed_run_size(p)
        w = adaptive_overlap_window(b)
        m = int(np.ceil(p / max(b, 1)))
        print(f"  Stage-3 seed: Hilbert runs b={b} -> one exact "
              f"{m}x{m} centroid LAP + {m} pair solves")
        print(f"  Stage-4 refinement: overlap w={w}, stride="
              f"{max(OVERLAP_STRIDE, (2 * w) // 3)}, cap {OVERLAP_ROUNDS} "
              f"rounds")
    else:
        print(f"  Stage-4 ladder scales (legacy regimes): "
              f"{_ctf_ladder_scales(p)}")
    print(f"{'=' * 70}\n")


# ----------------------------------------------------------------------------
# sklearn-style TopI class
# ----------------------------------------------------------------------------

def _topi_dissimilarity(X, metric):
    """Feature-feature dissimilarity D from (n_samples, n_features) X.
    metric: 'spearman', 'pearson', or 'precomputed'."""
    X = np.asarray(X, dtype=np.float64)
    if metric == 'precomputed':
        if X.ndim != 2 or X.shape[0] != X.shape[1]:
            raise ValueError("metric='precomputed' requires a square (p, p) "
                             f"matrix, got {X.shape}")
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
            raise ValueError(f"metric must be 'spearman'|'pearson'|"
                             f"'precomputed', got {metric!r}")
        cor = np.nan_to_num(cor, nan=0.0)
        np.fill_diagonal(cor, 1.0)
        D = np.clip(1.0 - cor, 0.0, None)
    np.fill_diagonal(D, 0.0)
    return D


def _topi_tsne(D, p, perp, seed, backend, n_jobs):
    """[legacy] t-SNE for the TOI path: precomputed dissimilarity, random
    init, single fit.  backend: 'auto', 'opentsne' or 'sklearn'."""
    if backend in ('auto', 'opentsne'):
        try:
            from openTSNE import TSNE as openTSNE
            emb = np.array(openTSNE(
                n_components=2, perplexity=float(perp),
                metric='precomputed', random_state=seed,
                initialization='random',
                negative_gradient_method='fft' if p >= 1000 else 'bh',
                n_jobs=n_jobs, verbose=False).fit(D))
            return emb, 'opentsne'
        except ImportError:
            if backend == 'opentsne':
                raise
    perp = min(perp, max(1.0, (p - 1) / 3.0))
    emb = TSNE(n_components=2, metric='precomputed', perplexity=perp,
               random_state=seed, init='random',
               learning_rate='auto', n_iter=1000).fit_transform(D)
    return emb, 'sklearn'


class TopI(BaseEstimator, TransformerMixin):
    """TopI: tabular data -> images via a correlation-preserving feature
    layout on a grid.  smacof=False gives TopI (PCA-init staged t-SNE at
    fixed perplexity); smacof=True gives TOI (legacy random-init t-SNE(p/3)
    + SMACOF refinement).

    Assignment stages (regime): 'auto' -> 'exact' (single global LAP) for
    p <= EXACT_MAX_P, else 'overlap' = Hilbert-block LAP seed + monotone
    overlapping patch refinement.  'ladder'/'greedy' reproduce the legacy
    greedy + coarse-to-fine CTF for ablation.

    Parameters: n_clusters, perplexity, metric ('spearman'|'pearson'|
    'precomputed'), smacof, smacof_max_iter, regime, value_scaling
    ('none'|'minmax'|'zscore'), backend ('auto'|'opentsne'|'sklearn'),
    seed, n_jobs, verbose, map_dir, figure_name.

    Fitted attributes: embedding_, grid_, assign_, rows_, cols_, dims_,
    regime_, refine_regime_, final_cost_, backend_, tsne_time_,
    smacof_time_, assign_time_, k_est_, feature_names_in_; in the overlap
    regime also seed_cost_, lap_seed_info_, overlap_info_."""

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
            p = X.shape[0]
        else:
            p = X.shape[1]
        if p < 4:
            raise ValueError(f'TopI needs at least 4 features, got {p}')
        if p < 25:
            warnings.warn(f'p={p} is small: neighborhood metrics are weak.')
        if self.metric != 'precomputed':
            std = X.std(axis=0)
            const = np.where(std == 0)[0]
            if len(const):
                warnings.warn(f'constant feature column(s) {const.tolist()}: '
                              f'rank correlation is degenerate there.')
        self.n_features_in_ = p
        self.seed_ = int(self.seed)

        D = _topi_dissimilarity(X, self.metric)

        # perplexity dispatch: TopI defaults to the fixed TOPI_TSNE_PERP;
        # TOI keeps the legacy p/3 default; an explicit value is honored on
        # either path (guarded by perp < (p-1)/3)
        if self.perplexity is not None:
            perp = float(min(float(self.perplexity),
                             max(1.0, (p - 1) / 3.0)))
        elif self.smacof:
            perp = float(min(max(p / 3.0, 10.0),
                             max(10.0, (p - 1) / 3.0)))
        else:
            perp = float(min(TOPI_TSNE_PERP, max(1.0, (p - 1) / 3.0)))
        if self.verbose:
            print(f'[TopI] p={p}  perplexity={perp:.2f}  '
                  f"mode={'staged(pca)' if not self.smacof else 'legacy'}")

        t1 = time.time()
        if self.smacof:
            E_raw, be = _topi_tsne(D, p, perp, self.seed_, self.backend,
                                   self.n_jobs)
        else:
            E_raw, be = _topi_tsne_staged(D, p, perp, self.seed_,
                                          self.backend, self.n_jobs)
        self.backend_ = be
        self.tsne_time_ = time.time() - t1

        t1 = time.time()
        if self.smacof:
            emb = _normalize(_smacof_initialization_from_D(
                D, init_coords=_scale_to_dissimilarity(
                    _normalize(E_raw), D),
                max_iter=int(self.smacof_max_iter), seed=self.seed_))
        else:
            emb = _normalize(E_raw)
        self.smacof_time_ = time.time() - t1
        self.embedding_ = emb

        if self.n_clusters is not None:
            k_est = int(self.n_clusters)
        else:
            try:
                k_est = int(estimate_n_clusters(
                    D=D, X=(None if self.metric == 'precomputed' else X),
                    seed=self.seed_))
            except Exception:
                warnings.warn('estimate_n_clusters failed; falling back to '
                              'sqrt(p).')
                k_est = max(2, int(round(np.sqrt(p))))
        self.k_est_ = k_est

        regime = _topi_regime(p, self.regime)
        self.regime_ = regime

        G, nr, nc = make_grid(p)
        gm = _grid_matrix(G, nr, nc)

        t1 = time.time()
        if regime == 'exact':
            a = _ctf_exact(emb, G)
            self.refine_regime_ = 'exact (single global LAP)'
        elif regime == 'overlap':
            a, sinfo = lap_seed_assign(emb, G, nr, nc, verbose=self.verbose)
            self.seed_cost_ = float(((emb - G[a]) ** 2).sum())
            a, oinfo = overlap_refine(a, emb, G, nr, nc,
                                      run_size=sinfo['run_size'],
                                      verbose=self.verbose)
            self.lap_seed_info_ = sinfo
            self.overlap_info_ = oinfo
            self.refine_regime_ = (
                f"overlap w={oinfo['w']} stride={oinfo['stride']} "
                f"({oinfo['rounds']} rounds, "
                f"converged={oinfo['converged']})")
        else:                      # 'ladder' | 'greedy' (legacy ablation)
            k_nn = adaptive_k_nn(p, k_est)
            a = fast_greedy_assign(emb, G, k_nn=k_nn)
            a, rreg = _coarse_to_fine_refinement(a, emb, G, gm, nr, nc,
                                                 return_regime=True)
            self.refine_regime_ = rreg
        self.assign_time_ = time.time() - t1
        self.k_nn_ = (adaptive_k_nn(p, k_est)
                      if regime in ('ladder', 'greedy') else np.nan)

        a = np.asarray(a, dtype=np.int64)
        if len(np.unique(a)) != p:
            raise RuntimeError('TopI assignment is not injective -- '
                               'this is a bug, please report it.')
        self.final_cost_ = float(((emb - G[a]) ** 2).sum())
        rows = np.clip(np.round(G[a, 1] * (nr - 1)).astype(int), 0, nr - 1)
        cols = np.clip(np.round(G[a, 0] * (nc - 1)).astype(int), 0, nc - 1)
        self.grid_ = G
        self.assign_ = rows * nc + cols
        self.rows_, self.cols_ = rows, cols
        self.dims_ = (int(nr), int(nc))
        self.collisions_ = 0

        if self.metric == 'precomputed':
            self.value_scaling_ = 'none'
        elif self.value_scaling == 'minmax':
            self.data_min_ = X.min(axis=0).astype(np.float64)
            rng = X.max(axis=0) - X.min(axis=0)
            self.data_max_ = np.where(rng > 0, rng, 1.0).astype(np.float64)
            self.value_scaling_ = 'minmax'
        elif self.value_scaling == 'zscore':
            self.mean_ = X.mean(axis=0).astype(np.float64)
            s = X.std(axis=0)
            self.scale_ = np.where(s > 0, s, 1.0).astype(np.float64)
            self.value_scaling_ = 'zscore'
        elif self.value_scaling == 'none':
            self.value_scaling_ = 'none'
        else:
            raise ValueError(f"value_scaling must be 'none'|'minmax'|"
                             f"'zscore', got {self.value_scaling!r}")

        if hasattr(X, 'columns'):
            self.feature_names_in_ = [str(c) for c in X.columns]
        else:
            self.feature_names_in_ = [f'f{i}' for i in range(p)]
        self.topi_version_ = TOPI_VERSION

        if self.verbose:
            cost_txt = ''
            if regime == 'overlap':
                cost_txt = (f'  seed cost {self.seed_cost_:.0f} -> final '
                            f'cost {self.final_cost_:.0f} '
                            f'[{self.refine_regime_}]')
            elif regime == 'exact':
                cost_txt = f'  exact cost {self.final_cost_:.0f}'
            print(f'[TopI] regime={regime} backend={be} k_est={k_est}  '
                  f'grid={nr}x{nc}  '
                  f'(tsne {self.tsne_time_:.1f}s, '
                  f'smacof {self.smacof_time_:.1f}s, '
                  f'assign {self.assign_time_:.1f}s){cost_txt}')
        if self.map_dir is not None:
            self.save_map(os.path.join(self.map_dir, 'topi_map'))
            self.plot_map(path=os.path.join(
                self.map_dir, f'{self.figure_name}.png'))
        return self

    def _check_fitted(self):
        if not hasattr(self, 'assign_'):
            raise RuntimeError('TopI instance is not fitted yet; call '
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
        nr, nc = self.dims_
        n = X.shape[0]
        imgs = np.zeros((n, 1, nr, nc), dtype=np.float32)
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
        nr, nc = self.dims_
        if labels is None:
            labels = np.arange(self.n_features_in_)
        labels = np.asarray(labels)
        fig, ax = plt.subplots(figsize=(4, 4))
        cg = np.full((nr, nc), np.nan)
        cg[self.rows_, self.cols_] = labels
        im = ax.imshow(cg, interpolation='nearest', aspect='auto')
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f'TopI layout ({nr}x{nc}, '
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


# ----------------------------------------------------------------------------
# pipeline facade
# ----------------------------------------------------------------------------

def run_pipeline(name, X, D=None, seed=42, n_cluster=None, **kw):
    """Run a named pipeline ('TOI' | 'TopoImage' | 'TopI') end-to-end.
    Pass regime='ladder'|'greedy'|'exact' in kw to override the assignment
    machinery.  Returns (coords, assign)."""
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
    p = coords.shape[0]
    G, nr, nc = make_grid(p)
    gm = _grid_matrix(G, nr, nc)
    regime = _topi_regime(p, kw.get('regime', 'auto'))
    if regime == 'exact':
        assign = _ctf_exact(coords, G)
    elif regime == 'overlap':
        assign, sinfo = lap_seed_assign(coords, G, nr, nc)
        assign, _ = overlap_refine(assign, coords, G, nr, nc,
                                   run_size=sinfo['run_size'])
    else:                          # 'ladder' | 'greedy' (legacy ablation)
        k_nn = adaptive_k_nn(p, k_est)
        assign = fast_greedy_assign(coords, G, k_nn=k_nn)
        assign, _ = _coarse_to_fine_refinement(assign, coords, G, gm, nr, nc,
                                               return_regime=True)
    return coords, assign
