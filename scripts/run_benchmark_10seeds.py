#!/usr/bin/env python3
"""10-seed parallel driver for the TopI paper benchmarks.

Experiments:
  bench  (Figures 2/3)  the notebook's benchmark arms, one (rho, p, seed)
          cell at a time: TopI PCA-init, TopI rand-init, TopI-SMACOF,
          DeepInsight, REFINED, IGTD (p <= IGTD_MAX_P).
  regime (Table 2)      run_regime_p5000.py branches (embed / exact /
          seed / hilbert / refined), one subprocess per (p, seed) with a
          per-task shard CSV.

Protocol notes:
  * seeds 42..51 by default (--seeds).  The seed drives data generation AND
    every method's random_state, so all arms of one (rho, p, seed) cell see
    the same dataset; across seeds the dataset is resampled -> mean +/- std.
  * SMACOF cap: the notebook's REF_MDS_MAX_ITER = 350 is validated at
    startup; the driver refuses to run against a notebook with another
    value.  --mds-max-iter-bigp (default 300) is injected as the cap for
    p > 8000 REFINED / TopI-SMACOF cells, which the notebook references
    but does not define.
  * REFINED candidate rule: --refined-cand knn32 (default) patches the
    notebook's `use_knn = p > 1000` branch so the 32-NN candidate rule
    applies at every p; 'verbatim' keeps the legacy p-dependent branch.
    Every bench row records the rule used in 'refined_cand'.
  * resume-safe: re-running skips every (p, rho, seed, arm) row already in
    the csvs; REFINED rows written under a different candidate rule are
    retired (backed up, not mixed).

Memory: one worker process per --workers slot (default min(64, cpu_count)).
Concurrency of the heavy cells is capped by counting semaphores:
  p >= 15000 -> --slots-p20000 (default  8)  ~13-15 GB peak per cell
  p >=  7000 -> --slots-p10000 (default 16)  ~4 GB peak per cell
Workers pin BLAS/openTSNE to one thread each (TSNE_NJOBS = 1).  Copy
fast_smacof.py next to this script before running p >= 10000 REFINED /
TopI-SMACOF cells: upstream sklearn SMACOF at 300 iterations on p = 20000
is extremely slow without it.

Usage:
  python run_benchmark_10seeds.py                     # everything (knn32)
  python run_benchmark_10seeds.py --exp regime        # Table 2 only
  python run_benchmark_10seeds.py --exp bench         # Figures 2/3 only
  python run_benchmark_10seeds.py --refined-cand verbatim   # legacy REFINED
  python run_benchmark_10seeds.py --ps 200 500 1000 2000 5000
  python run_benchmark_10seeds.py --plot-only         # merge + redraw only
"""
import argparse
import builtins
import csv
import fcntl
import gc
import json
import os
import re
import subprocess
import sys
import time
import multiprocessing as mp

REQUIRED_MAX_ITER = 350          # v5 protocol: "350 iterations if no conv."

# REFINED candidate-rule fix: the notebook's refined_pipeline switches its
# swap-candidate set at p > 1000 (full partners below, 32 nearest-original
# neighbours above), which is the sole cause of the Figure-2 REFINED
# discontinuity between p=1000 and p=2000.  This driver execs the notebook
# with that ONE line patched to a constant.
REFIX_OLD = 'use_knn = p > 1000'
REFIX_MARKER = 'use_knn = True  # [refined-fix]'
REFIX_RULES = ('knn32', 'verbatim')

# Referenced-but-undefined notebook globals are injected at exec time; any
# OTHER missing global found in the arm pipelines aborts the driver at
# setup (better than a NameError minutes into a 64-worker run).
ARM_FUNCS = ('topi_arm', 'topi_smacof_arm', 'deepinsight_pipeline',
             'refined_pipeline', 'igtd_pipeline')
INJECTABLE_GLOBALS = {'REF_MDS_MAX_ITER_BIGP'}

BENCH_FIXED_COLS = ['p', 'rho', 'seed', 'method', 'refined_cand',
                    'metrics_version', 'mds_max_iter', 'k_est', 'k_nn',
                    'rank_corr', 'rank_corr_exact', 'frag_prop', 'mean_frag',
                    'runtime', 'ctf_regime', 'perp_used', 't_kest', 't_tsne',
                    't_seed', 't_refine', 'seed_max_disp', 'topi_pipeline',
                    't_mds', 't_swap']
REGIME_COLS = ['p', 'rho', 'seed', 'K', 'N', 'branch', 'precision', 'k_nn',
               'np9', 'np25', 'np50', 'mp9', 'mp25', 'rc', 'frag', 'obj',
               'obj_ratio', 'disp_mean', 'disp_max', 't_s', 'extra']
REGIME_BRANCHES = ['embed', 'exact', 'seed', 'hilbert', 'refined']

# worker-side state (set once per process by _init)
_G = None          # notebook globals dict (exec'd once per worker)
_W = {}            # worker config (paths, csv columns, done-set, ...)
_SEM20 = None      # counting semaphore: concurrent p >= 15000 cells
_SEM10 = None      # counting semaphore: concurrent p >= 7000 cells


# ==== small helpers =========================================================
def _nb_source(path):
    return ''.join(json.load(open(path, encoding='utf-8'))
                   ['cells'][0]['source'])


def _parse_ks(src):
    m = re.search(r'^KS = \(([^)]*)\)', src, re.M)
    return tuple(int(v) for v in m.group(1).split(',')) if m else (9, 25, 50)


def _patch_refined_source(src, mode):
    """Return (source_to_exec, rule_str) for the REFINED candidate rule.

    mode 'knn32' (default): replace the `use_knn = p > 1000` line inside
    refined_pipeline with `use_knn = True` so the 32-NN rule applies at
    every p.  The patch is surgical (refined_pipeline only; igtd_pipeline
    carries a syntactically identical line that stays untouched) and
    asserted: the driver aborts rather than guess.  A notebook that already
    carries the fix marker is accepted as-is.

    mode 'verbatim': exec the notebook exactly as uploaded.  Refuses a
    notebook that already carries the fix, so 'verbatim' always means the
    true legacy path."""
    if mode == 'verbatim':
        if REFIX_MARKER in src:
            raise SystemExit(
                "[refined-fix] --refined-cand verbatim requested but the "
                "notebook already carries the fix marker.  Point --nb at "
                "the original (pre-fix) notebook to reproduce legacy "
                "REFINED rows.")
        return src, 'legacy'
    if mode != 'knn32':
        raise SystemExit(f'[refined-fix] unknown mode {mode!r}')
    if REFIX_MARKER in src:
        return src, 'knn32'
    span = _function_span(src, 'refined_pipeline')
    if span is None:
        raise SystemExit('[refined-fix] refined_pipeline not found in the '
                         'notebook source; refusing to patch blindly.')
    lo, hi = span
    hits = [m for m in re.finditer(r'(?m)^([ ]*)use_knn = p > 1000[ \t]*$',
                                   src) if lo <= m.start() < hi]
    if len(hits) != 1:
        raise SystemExit(
            f'[refined-fix] expected exactly one `use_knn = p > 1000` line '
            f'inside refined_pipeline, found {len(hits)}; refusing to '
            'guess.  Check the notebook version against the protocol this '
            'driver documents.')
    m = hits[0]
    patched = (src[:m.start()]
               + f'{m.group(1)}{REFIX_MARKER} 32-NN candidates at ALL p '
               + src[m.end():])
    return patched, 'knn32'


def _function_span(src, name):
    """(start, end) of the top-level `def name(...)` block in src (end =
    start of the next top-level def, or len(src)); None if absent."""
    i = src.find(f'def {name}(')
    if i < 0:
        return None
    j = src.find('\ndef ', i + 1)
    return (i, j + 1 if j > 0 else len(src))


def _iter_code(co):
    """Yield a code object and every code object nested inside it."""
    yield co
    for c in co.co_consts:
        if hasattr(c, 'co_code'):
            yield from _iter_code(c)


def _missing_arm_globals(g):
    """ALL-CAPS module globals referenced by the arm pipelines but neither
    defined in the exec'd notebook globals nor provided by builtins.  Any
    such name is a guaranteed NameError the first time an arm runs the
    corresponding branch -- better to catch it before the pool starts."""
    missing = set()
    for name in ARM_FUNCS:
        fn = g.get(name)
        if fn is None or not hasattr(fn, '__code__'):
            continue
        for co in _iter_code(fn.__code__):
            for n in co.co_names:
                if (re.fullmatch(r'[A-Z][A-Z0-9_]{2,}', n)
                        and n not in g and not hasattr(builtins, n)):
                    missing.add(n)
    return sorted(missing)


def _append_row(path, cols, row):
    """Append ONE csv row under an exclusive file lock (multi-process
    safe; POSIX fcntl, silent no-lock fallback elsewhere)."""
    with open(path, 'a', newline='') as fh:
        locked = True
        try:
            fcntl.flock(fh, fcntl.LOCK_EX)
        except (AttributeError, OSError):
            locked = False
        try:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writerow({k: row.get(k, '') for k in cols})
            fh.flush()
        finally:
            if locked:
                try:
                    fcntl.flock(fh, fcntl.LOCK_UN)
                except (AttributeError, OSError):
                    pass


def _acquire(sem, label, tag):
    """Acquire a counting-semaphore slot, printing while waiting."""
    t0 = time.time()
    while not sem.acquire(timeout=60.0):
        print(f'{tag} waiting for a {label} slot '
              f'({(time.time() - t0) / 60:.0f} min so far)', flush=True)


# ==== notebook loading (per worker process) =================================
def _load_notebook():
    """Exec notebook cell 0 ONCE per process and return its globals dict.
    Validates the protocol knob (REF_MDS_MAX_ITER = 350) and applies the
    REFINED candidate-rule patch to the exec'd source."""
    global _G
    if _G is not None:
        return _G
    t0 = time.time()
    src = _nb_source(_W['nb'])
    src, rule = _patch_refined_source(src, _W.get('refined_cand', 'knn32'))
    _W['refined_cand_rule'] = rule
    g = {'__name__': 'z03mod', '__file__': None}
    exec(compile(src, 'z03_v5_cell', 'exec'), g)
    if int(g.get('REF_MDS_MAX_ITER', -1)) != REQUIRED_MAX_ITER:
        raise RuntimeError(
            f"notebook REF_MDS_MAX_ITER = "
            f"{g.get('REF_MDS_MAX_ITER')!r}, driver protocol = "
            f"{REQUIRED_MAX_ITER}.  Update the notebook's config line "
            "'REFINED_ITER_CAP, REFINED_K_CAND, REF_MDS_MAX_ITER = ...' "
            '(v5) or align REQUIRED_MAX_ITER in this script.')
    missing = _missing_arm_globals(g)
    unknown = [n for n in missing if n not in INJECTABLE_GLOBALS]
    if unknown:
        raise SystemExit(
            f'[setup] notebook arms reference undefined global(s) '
            f'{unknown}; they would NameError mid-run.  Define them in '
            'the notebook config cell, or extend INJECTABLE_GLOBALS in '
            'this driver if the value is a protocol decision.')
    if 'REF_MDS_MAX_ITER_BIGP' in missing:
        g['REF_MDS_MAX_ITER_BIGP'] = int(_W['mds_max_iter_bigp'])
        print(f"[mds] REF_MDS_MAX_ITER_BIGP undefined in the notebook -> "
              f"injected {_W['mds_max_iter_bigp']} (MDS cap for p > 8000 "
              'in REFINED / TopI-SMACOF).  Override with '
              '--mds-max-iter-bigp.', flush=True)
    g['TSNE_NJOBS'] = 1      # one core per worker; notebook default is -1
    try:
        sys.path.insert(0, _W['self_dir'])
        from fast_smacof import apply as _apply_fast_smacof
        _apply_fast_smacof()
        print('[mds] fast_smacof patch applied (f64 bit-identical to '
              'sklearn; memory-safe)', flush=True)
    except ImportError as e:
        print(f'[mds] fast_smacof.py not found ({e}); upstream sklearn MDS '
              'in use (slow at p > 8000)', flush=True)
    _G = g
    if rule == 'knn32':
        print(f'[refined-fix] REFINED candidate rule = knn32 (32-NN swap '
              f'candidates at ALL p); the p>1000 branch is patched out at '
              f'exec time.', flush=True)
    else:
        print('[refined-fix] REFINED candidate rule = legacy (p>1000 '
              'branch, verbatim notebook).', flush=True)
    print(f'[worker {os.getpid()}] notebook exec OK in '
          f'{time.time() - t0:.1f}s (core v{g["_TC"].TOPI_VERSION})',
          flush=True)
    return g


def _init(cfg, sem20, sem10):
    """Pool initializer: store config + semaphores; pin BLAS to one thread
    BEFORE numpy is imported (the notebook import below pulls numpy in)."""
    global _W, _SEM20, _SEM10
    _W, _SEM20, _SEM10 = cfg, sem20, sem10
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ.setdefault(var, '1')
    if cfg.get('core'):
        os.environ['TOPI_CORE_PATH'] = cfg['core']
    if cfg.get('load_nb'):
        _load_notebook()


def _preflight_task():
    """One tiny cell on one worker: validates the whole chain (notebook
    exec, protocol knob, REFINED fix, data generator, grid) and returns
    the planning info the parent needs."""
    g = _load_notebook()
    np = g['np']
    X, D, labels = g['generate_data_bench'](200, g['N_SAMPLES'],
                                            g['TRUE_K'], 0.7,
                                            g['BETWEEN_RHO'], 42)
    G, nr, nc = g['make_grid'](200)
    assert D.shape == (200, 200) and G.shape == (200, 2)
    assert len(labels) == 200 and G.shape[0] == D.shape[0]
    topi_arms = (['TopI PCA-init (Hilbert)', 'TopI rand-init (Hilbert)']
                 if g['RUN_TOPI_ARMS'] else [])
    if g['RUN_TOPI_SMACOF']:
        topi_arms.append('TopI-SMACOF (Hilbert)')
    return {'fresh': topi_arms + ['DeepInsight', 'REFINED', 'IGTD'],
            'ks': list(g['KS']), 'max_iter': int(g['REF_MDS_MAX_ITER']),
            'igtd_max_p': int(g['IGTD_MAX_P']),
            'true_k': int(g['TRUE_K']),
            'n_samples': int(g['N_SAMPLES']),
            'refined_cand': _W.get('refined_cand_rule', '?'),
            'core_version': str(g['_TC'].TOPI_VERSION),
            'mds_bigp': int(g.get('REF_MDS_MAX_ITER_BIGP', -1))}


# ==== bench phase: one task = one (rho, p, seed) cell =======================
def _bench_task(task):
    """Run every pending arm of one (rho, p, seed) cell, mirroring the
    notebook's main loop (same calls, same row schema), appending one row
    per arm to the bench csv."""
    rho, p, seed = task
    tag = f'[rho={rho} p={p} seed={seed}]'
    g = _load_notebook()
    np = g['np']
    sems = []
    if p >= 15000:
        _acquire(_SEM20, 'p>=15000', tag)
        sems.append(_SEM20)
    elif p >= 7000:
        _acquire(_SEM10, 'p>=7000', tag)
        sems.append(_SEM10)
    t_task = time.time()
    added, errors = [], []
    try:
        X, D, labels = g['generate_data_bench'](
            p, g['N_SAMPLES'], g['TRUE_K'], rho, g['BETWEEN_RHO'], seed)
        G, nr, nc = g['make_grid'](p)
        gm = g['_grid_matrix'](G, nr, nc)
        t0 = time.time()
        try:
            k_est = int(g['estimate_n_clusters'](D=D, X=X, seed=seed))
        except Exception:
            k_est = int(g['TRUE_K'])
        t_kest = time.time() - t0
        k_nn = int(g['adaptive_k_nn'](p, k_est))
        print(f'{tag} grid {nr}x{nc} | K_est={k_est} | k_nn={k_nn} '
              f'| mds max_iter={g["REF_MDS_MAX_ITER"]}', flush=True)

        topi_arms = (['TopI PCA-init (Hilbert)', 'TopI rand-init (Hilbert)']
                     if g['RUN_TOPI_ARMS'] else [])
        if g['RUN_TOPI_SMACOF']:
            topi_arms.append('TopI-SMACOF (Hilbert)')
        fresh = topi_arms + ['DeepInsight', 'REFINED', 'IGTD']
        igtd_max_p = int(g['IGTD_MAX_P'])
        KS = g['KS']
        done = _W['done']
        for arm in fresh:
            if (p, rho, seed, arm) in done:
                continue
            if arm == 'IGTD' and p > igtd_max_p:
                continue
            try:
                t0 = time.time()
                extra = {}
                if arm in topi_arms:
                    if 'SMACOF' in arm:
                        E, a, info = g['topi_smacof_arm'](
                            X, D, G, gm, nr, nc, k_nn, seed)
                    else:
                        mode = ('pca' if 'PCA' in arm else 'random')
                        E, a, info = g['topi_arm'](
                            X, D, G, gm, nr, nc, k_nn, seed, mode)
                    info['runtime'] += t_kest
                    extra['t_kest'] = t_kest
                elif arm == 'DeepInsight':
                    a, info = g['deepinsight_pipeline'](X, D, G, nr, nc,
                                                        seed)
                elif arm == 'REFINED':
                    a, info = g['refined_pipeline'](X, D, G, nr, nc, k_nn,
                                                    seed)
                elif arm == 'IGTD':
                    a, info = g['igtd_pipeline'](X, G, nr, nc, seed,
                                                 g['IGTD_ITER_CAP'])
                else:
                    raise ValueError(arm)
                t_run = time.time() - t0
                if np.unique(a).size != p:
                    print(f'{tag} [warn] {arm}: assignment not injective!',
                          flush=True)
                cell_xy = G[a]
                met = g['manuscript_np_mp'](D, labels, cell_xy, KS)
                rex = g['rank_excess_metrics'](D, cell_xy, KS)
                rc, rc_exact = g['rank_corr_metric'](D, cell_xy, seed=seed)
                fprop, mfrag = g['fragmentation'](a, labels, nr, nc,
                                                   g['TRUE_K'])
                row = {'p': p, 'rho': rho, 'seed': seed, 'method': arm,
                       'refined_cand': (_W.get('refined_cand_rule', 'n/a')
                                        if arm == 'REFINED' else 'n/a'),
                       'metrics_version': g['METRICS_VERSION'],
                       'mds_max_iter': int(g['REF_MDS_MAX_ITER']),
                       'k_est': k_est, 'k_nn': k_nn, 'rank_corr': rc,
                       'rank_corr_exact': int(rc_exact),
                       'frag_prop': fprop, 'mean_frag': mfrag,
                       'runtime': info['runtime'],
                       'ctf_regime': info.get('ctf_regime'),
                       'perp_used': info.get('perp_used', np.nan),
                       't_kest': extra.get('t_kest', np.nan),
                       't_tsne': info.get('t_tsne', np.nan),
                       't_seed': info.get('t_seed', np.nan),
                       't_refine': info.get('t_refine', np.nan),
                       'seed_max_disp': info.get('seed_max_disp', np.nan),
                       'topi_pipeline': (
                           ('smacof-' if 'SMACOF' in arm else '')
                           + f'hilbert-v{g["_TC"].TOPI_VERSION}'
                           if arm in topi_arms else 'n/a'),
                       't_mds': info.get('t_mds', np.nan),
                       't_swap': info.get('t_swap', np.nan),
                       **met, **rex}
                _append_row(_W['bench_csv'], _W['bench_cols'], row)
                added.append(arm)
                print(f'{tag} {arm:26s} | '
                      f"NP@{KS[0]} {row[f'NP@{KS[0]}']:.3f} "
                      f"NP@{KS[1]} {row[f'NP@{KS[1]}']:.3f} "
                      f"NP@{KS[2]} {row[f'NP@{KS[2]}']:.3f} | "
                      f"MP@{KS[0]} {row[f'MP@{KS[0]}']:.3f} "
                      f"MP@{KS[1]} {row[f'MP@{KS[1]}']:.3f} | "
                      f'rc {rc:.3f} | frag {fprop:.2f} | t {t_run:.1f}s',
                      flush=True)
                a = cell_xy = None
                if arm in topi_arms:
                    E = None
                gc.collect()
            except Exception as e:
                import traceback
                errors.append(f'{arm}: {e}')
                print(f'{tag} [error] {arm}: {e}', flush=True)
                traceback.print_exc()
        del X, D
        gc.collect()
    finally:
        for s in reversed(sems):
            s.release()
    return {'task': task, 'added': added, 'errors': errors,
            't_s': round(time.time() - t_task, 1)}


# ==== regime phase: one task = one (p, seed) subprocess =====================
def _regime_task(task):
    """Launch run_regime_p5000.py for one (p, seed) with its own shard csv
    (resume-safe).  --refined-cached-mds reuses this invocation's own
    cached embedding and adds the embed time to REFINED's t_s."""
    p, seed = task
    shard = _W['regime_shard_fmt'].format(p=p, seed=seed)
    cmd = [sys.executable, _W['regime_script'],
           '--nb', _W['nb'], '--p', str(p), '--seed', str(seed),
           '--rho', str(_W['regime_rho']), '--out', shard,
           '--precision', _W['regime_precision']]
    if _W['refined_cached_mds']:
        cmd.append('--refined-cached-mds')
    if _W.get('core'):
        cmd += ['--core', _W['core']]
    env = dict(os.environ)
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env.setdefault(var, '1')     # deterministic GEMM, no oversubscription
    print(f'[regime p={p} seed={seed}] subprocess start', flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, env=env)
    return {'task': task, 'rc': r.returncode,
            't_s': round(time.time() - t0, 1), 'shard': shard}


# ==== parent-side helpers (stdlib only until the pools are closed) ==========
def _scan_bench_csv(path, bench_cols, want_rule):
    """Read the bench csv: returns (done_set, n_rows).  Handles the
    REFINED candidate-rule protocol change:
      * pre-fix csv (no 'refined_cand' column): its REFINED rows were
        produced with the p>1000 branch and are NOT resumable under the
        fixed rule.  The file is backed up and rewritten WITHOUT those
        REFINED rows; every other arm stays resumable.
      * post-fix csv whose REFINED rows carry a DIFFERENT rule than the
        current --refined-cand: same treatment, so one csv always holds
        one candidate rule.
      * a foreign header or non-v5 protocol rows still aborts -- never
        mix protocols in one csv.
    """
    done = set()
    if not os.path.exists(path):
        return done, 0
    with open(path, newline='') as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames is None:
            return done, 0                     # empty file
        cols = set(rd.fieldnames)
        if cols == set(bench_cols) - {'refined_cand'}:
            pass               # exact v5a (pre-fix) schema -> migrate below
        elif cols != set(bench_cols):
            raise SystemExit(
                f'[bench] {path} has unexpected columns '
                f'({sorted(rd.fieldnames)}).  Refusing to mix protocols: '
                'move it away or pass a fresh --bench-csv.')
        rows = list(rd)
    n = len(rows)
    for i, r in enumerate(rows, 1):
        if (str(r.get('metrics_version')) != 'ms26'
                or str(r.get('mds_max_iter')) != str(REQUIRED_MAX_ITER)):
            raise SystemExit(
                f'[bench] {path} row {i}: metrics_version='
                f'{r.get("metrics_version")!r}, mds_max_iter='
                f'{r.get("mds_max_iter")!r} -- only v5 rows '
                f'(ms26 / max_iter={REQUIRED_MAX_ITER}) may be resumed.')
    stale = [r for r in rows
             if str(r.get('method')) == 'REFINED'
             and str(r.get('refined_cand')) != want_rule]
    if stale:
        stamp = time.strftime('%Y%m%d_%H%M%S')
        bak = f'{path}.prefix_{stamp}.bak'
        k = 1
        while os.path.exists(bak):   # same-second re-runs: never overwrite
            k += 1
            bak = f'{path}.prefix_{stamp}_{k}.bak'
        os.replace(path, bak)
        keep = [r for r in rows
                if not (str(r.get('method')) == 'REFINED'
                        and str(r.get('refined_cand')) != want_rule)]
        with open(path, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=bench_cols)
            w.writeheader()
            for r in keep:
                if str(r.get('method')) != 'REFINED':
                    r['refined_cand'] = 'n/a'   # uniform with new rows
                w.writerow(r)
        print(f'[refined-fix] retired {len(stale)} REFINED row(s) not '
              f'written under refined_cand={want_rule!r} ({len(keep)} rows '
              f'kept); full original saved to {bak}.  Only the REFINED '
              'cells will re-run.', flush=True)
        rows = keep
        n = len(rows)
    for r in rows:
        done.add((int(r['p']), float(r['rho']), int(r['seed']),
                  str(r['method'])))
    return done, n


def _write_header(path, cols):
    """Create the csv with a header if it does not exist yet (or is
    empty)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        with open(path, 'w', newline='') as fh:
            csv.DictWriter(fh, fieldnames=cols).writeheader()


def _csv_has_rows(path):
    """True if the csv exists AND carries at least one data row."""
    if not os.path.exists(path):
        return False
    with open(path, newline='') as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames is None:
            return False
        for _ in rd:
            return True
        return False


def _shard_complete(shard):
    if not os.path.exists(shard):
        return False
    have = set()
    with open(shard, newline='') as fh:
        for r in csv.DictReader(fh):
            have.add(r.get('branch'))
    return all(b in have for b in REGIME_BRANCHES)


def _merge_regime(shards, out_csv):
    """Rebuild the final regime csv from the per-task shards (idempotent;
    dedup keeps the LAST occurrence of each (p, rho, seed, branch))."""
    seen = {}
    for sh in shards:
        if not os.path.exists(sh):
            continue
        with open(sh, newline='') as fh:
            for r in csv.DictReader(fh):
                try:
                    key = (int(r['p']), float(r['rho']), int(r['seed']),
                           str(r['branch']))
                except (KeyError, ValueError, TypeError):
                    continue
                seen[key] = r
    order = {b: i for i, b in enumerate(REGIME_BRANCHES)}
    rows = sorted(seen.values(),
                  key=lambda r: (int(r['p']), int(r['seed']),
                                 order.get(r.get('branch'), 99)))
    with open(out_csv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=REGIME_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in REGIME_COLS})
    return len(rows)


def _plot(bench_csv, nb, seeds):
    """Redraw Figures 2 and 3 from the 10-seed csv with the notebook's own
    draw() (mean line +/- 1 std band across seeds), plus mean pivot tables.
    Runs AFTER the pools are closed, so heavy imports are fine here."""
    import pandas as pd
    g = {'__name__': 'z03mod', '__file__': None}
    exec(compile(_nb_source(nb), 'z03_v5_cell', 'exec'), g)
    df = pd.read_csv(bench_csv)
    if df.empty:
        print('[plot] bench csv has no rows; nothing to draw', flush=True)
        return []
    stem = os.path.splitext(bench_csv)[0]
    n_seeds = df['seed'].nunique()
    rule = ''
    if 'refined_cand' in df.columns:
        vals = set(str(v) for v in df.loc[df['method'] == 'REFINED',
                                          'refined_cand'].dropna().unique())
        if vals:
            rule = f'  REFINED candidate rule: {", ".join(sorted(vals))}.'
    note = (f'Every curve: same datasets (K={g["TRUE_K"]}, '
            f'N={g["N_SAMPLES"]}); {n_seeds} seeds '
            f'({",".join(str(s) for s in seeds[:3])}'
            f'{".." if len(seeds) > 3 else ""}), mean line +/- 1 std band; '
            f'SMACOF max_iter={g["REF_MDS_MAX_ITER"]}.{rule}')
    out = []
    methods_fig2 = [m for m in g['SPECS'] if m in set(df['method'])
                    and m not in g['FIG_HIDE']]
    if methods_fig2:
        g['draw'](df, methods_fig2, f'{stem}_fig2',
                  f'Feature-to-image methods comparison ({n_seeds} seeds).',
                  note)
        out += [f'{stem}_fig2.pdf', f'{stem}_fig2.png']
        print(f'[plot] Figure 2  -> {stem}_fig2.pdf/.png', flush=True)
    fig3 = [m for m in ('TopI PCA-init (Hilbert)', 'TopI-SMACOF (Hilbert)',
                        'REFINED') if m in set(df['method'])]
    if len(fig3) == 3:
        g['draw'](df, fig3, f'{stem}_fig3',
                  f'Ablation: embedding vs assignment ({n_seeds} seeds).',
                  note + '  Red = TopI on REFINED\'s own MDS embedding '
                  '(isolates the assignment stage).')
        out += [f'{stem}_fig3.pdf', f'{stem}_fig3.png']
        print(f'[plot] Figure 3  -> {stem}_fig3.pdf/.png', flush=True)
    print('\nSummary (mean over seeds):\n')
    df_cur = df[df['method'].isin(g['SPECS'])]
    with pd.option_context('display.max_rows', 300):
        for m in g['FIG_METRICS']:
            if m not in df_cur.columns:
                continue
            print(f'--- {m} {g["BETTER"].get(m, "")} ---')
            print(df_cur.pivot_table(index=['rho', 'p'], columns='method',
                                     values=m, aggfunc='mean').round(3),
                  '\n')
    return out


# ==== main ===================================================================
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(
        description='10-seed parallel runs for Table 2 and Figures 2/3 '
                    '(z03 v5 notebook + run_regime_p5000.py); NEW csv '
                    'names; SMACOF max_iter=350; REFINED candidate rule '
                    'fixed to 32-NN at all p by default (v5b).')
    ap.add_argument('--nb', default='notebooks/03_benchmark_external_baselines.ipynb',
                    help='z03 v5 notebook (benchmark helpers + arms)')
    ap.add_argument('--core', default=None,
                    help='optional TopI core.py path (TOPI_CORE_PATH)')
    ap.add_argument('--seeds', type=int, nargs='+',
                    default=list(range(42, 52)),
                    help='benchmark seeds (default 42..51 = 10 seeds)')
    ap.add_argument('--ps', type=int, nargs='+',
                    default=[200, 500, 1000, 2000, 5000, 10000, 20000],
                    help='bench feature counts (Figures 2/3)')
    ap.add_argument('--rhos', type=float, nargs='+', default=[0.3, 0.7])
    ap.add_argument('--exp', choices=('both', 'bench', 'regime'),
                    default='both')
    ap.add_argument('--refined-cand', choices=REFIX_RULES, default='knn32',
                    help="REFINED swap-candidate rule.  'knn32' (default, "
                         'the fix): 32 nearest-original-neighbour candidates '
                         'at EVERY p -- removes the p=1000->2000 '
                         "discontinuity.  'verbatim': legacy notebook "
                         'behaviour (p>1000 branch; reproduces pre-fix rows '
                         'exactly).')
    ap.add_argument('--mds-max-iter-bigp', type=int, default=300,
                    help='MDS/SMACOF max_iter injected as '
                         'REF_MDS_MAX_ITER_BIGP for p > 8000 REFINED and '
                         'TopI-SMACOF cells (the notebook references this '
                         'constant but never defines it).  Default 300 = '
                         'the same cap used at p <= 8000, i.e. one uniform '
                         'schedule at every p.')
    ap.add_argument('--workers', type=int,
                    default=min(64, os.cpu_count() or 8))
    ap.add_argument('--slots-p20000', type=int, default=8,
                    help='concurrent cells with p >= 15000 (default 8; '
                         '~13-15 GB each)')
    ap.add_argument('--slots-p10000', type=int, default=16,
                    help='concurrent cells with 7000 <= p < 15000 '
                         '(default 16; ~4 GB each)')
    ap.add_argument('--bench-csv',
                    default='bench_methods_ms26_results_10seeds.csv')
    ap.add_argument('--regime-csv', default='regime_table_10seeds.csv')
    ap.add_argument('--regime-ps', type=int, nargs='+',
                    default=[2000, 5000, 10000], help='Table-2 p values')
    ap.add_argument('--regime-rho', type=float, default=0.7)
    ap.add_argument('--regime-precision', choices=('auto', 'f32', 'f64'),
                    default='f64',
                    help='embedding dtype for the regime subprocesses '
                         '(f64 recommended on the cluster)')
    ap.add_argument('--no-refined-cached-mds', dest='refined_cached_mds',
                    action='store_false', default=True,
                    help='disable the (bit-identical) cached-embedding '
                         'reuse inside the REFINED regime branch')
    ap.add_argument('--no-plot', dest='plot', action='store_false',
                    default=True)
    ap.add_argument('--plot-only', action='store_true',
                    help='skip runs; merge shards + redraw figures only')
    args = ap.parse_args()

    nb = (args.nb if os.path.isabs(args.nb)
          else os.path.abspath(args.nb))
    if not os.path.exists(nb):
        raise SystemExit(f'[setup] notebook not found: {nb}')
    regime_script = os.path.join(here, 'run_regime_p5000.py')
    if args.exp in ('both', 'regime') and not os.path.exists(regime_script):
        raise SystemExit(f'[setup] run_regime_p5000.py not found next to '
                         f'this script: {regime_script}')
    if not os.path.exists(os.path.join(here, 'fast_smacof.py')):
        print('[setup] WARNING: fast_smacof.py not found next to this '
              'script; sklearn MDS will be slow at p > 8000', flush=True)

    ks = _parse_ks(_nb_source(nb))
    if args.core:      # parent-side execs (_plot) + inherited subprocess env
        os.environ['TOPI_CORE_PATH'] = os.path.abspath(args.core)
    bench_cols = (BENCH_FIXED_COLS + [f'NP@{k}' for k in ks]
                  + [f'MP@{k}' for k in ks]
                  + [f'rank_excess@{k}' for k in ks])
    bench_csv = (args.bench_csv if os.path.isabs(args.bench_csv)
                 else os.path.abspath(args.bench_csv))
    regime_csv = (args.regime_csv if os.path.isabs(args.regime_csv)
                  else os.path.abspath(args.regime_csv))
    regime_base = os.path.splitext(regime_csv)[0]
    shard_fmt = regime_base + '_p{p}_s{seed}.csv'
    seeds = list(dict.fromkeys(int(s) for s in args.seeds))
    print(f'[setup] seeds={seeds} ({len(seeds)} seeds) | rhos={args.rhos} '
          f'| ps={args.ps} | mds max_iter={REQUIRED_MAX_ITER} '
          f'| refined cand rule={args.refined_cand}', flush=True)
    print(f'[setup] bench csv : {bench_csv}', flush=True)
    print(f'[setup] regime csv: {regime_csv} (shards '
          f'{regime_base}_p*_s*.csv)', flush=True)

    # ---- resume scans (stdlib only: the parent must stay fork-light) -----
    bench_done, bench_rows = _scan_bench_csv(bench_csv, bench_cols,
                                             args.refined_cand)
    _write_header(bench_csv, bench_cols)
    shards = [shard_fmt.format(p=int(p), seed=s)
              for p in args.regime_ps for s in seeds]
    regime_pending = [(int(p), s) for p in args.regime_ps for s in seeds
                      if not _shard_complete(shard_fmt.format(p=int(p),
                                                              seed=s))]
    print(f'[setup] bench: {bench_rows} rows already done '
          f'({len(bench_done)} combos will be skipped)', flush=True)
    print(f'[setup] regime: {len(shards) - len(regime_pending)} of '
          f'{len(shards)} (p, seed) tasks already complete', flush=True)

    if args.plot_only:
        n = _merge_regime(shards, regime_csv) if shards else 0
        print(f'[merge] {regime_csv}: {n} rows', flush=True)
        if _csv_has_rows(bench_csv):
            _plot(bench_csv, nb, seeds)
        else:
            print('[plot] bench csv has no rows; nothing to draw', flush=True)
        return

    # ---- shared worker config --------------------------------------------
    cfg = dict(nb=nb, core=args.core, bench_csv=bench_csv,
               bench_cols=bench_cols, done=bench_done, self_dir=here,
               load_nb=True, refined_cand=args.refined_cand,
               mds_max_iter_bigp=int(args.mds_max_iter_bigp),
               regime_script=regime_script,
               regime_rho=float(args.regime_rho),
               regime_precision=args.regime_precision,
               refined_cached_mds=bool(args.refined_cached_mds),
               regime_shard_fmt=shard_fmt)
    try:
        ctx = mp.get_context('fork')
    except ValueError:
        ctx = mp.get_context()
    sem20 = ctx.Semaphore(max(1, args.slots_p20000))
    sem10 = ctx.Semaphore(max(1, args.slots_p10000))

    # ---- preflight: one worker validates the chain + returns the plan ----
    with ctx.Pool(1, initializer=_init, initargs=(cfg, sem20, sem10)) as pf:
        plan = pf.apply(_preflight_task)
    assert plan['max_iter'] == REQUIRED_MAX_ITER
    assert tuple(plan['ks']) == tuple(ks), \
        f'KS mismatch: csv header {ks} vs notebook {plan["ks"]}'
    print(f"[plan] arms: {', '.join(plan['fresh'])} | IGTD capped at "
          f"p<={plan['igtd_max_p']} | core v{plan['core_version']} | "
          f"REFINED cand rule={plan['refined_cand']} | big-p MDS cap "
          f"(p>8000)={plan['mds_bigp']}", flush=True)

    # ---- BENCH phase (Figures 2 and 3) ------------------------------------
    bench_results = []
    if args.exp in ('both', 'bench'):
        fresh, igtd_max_p = plan['fresh'], plan['igtd_max_p']
        tasks = []
        for rho in args.rhos:
            for p in args.ps:
                for seed in seeds:
                    pending = [a for a in fresh
                               if (int(p), float(rho), seed, a)
                               not in bench_done
                               and not (a == 'IGTD' and p > igtd_max_p)]
                    if pending:
                        tasks.append((float(rho), int(p), int(seed)))
        tasks.sort(key=lambda t: (-t[1], t[0], t[2]))    # big p first
        if tasks:
            n20 = sum(1 for t in tasks if t[1] >= 15000)
            n10 = sum(1 for t in tasks if 7000 <= t[1] < 15000)
            est_gb = (min(args.slots_p20000, n20) * 14
                      + min(args.slots_p10000, n10) * 4
                      + max(0, args.workers - args.slots_p20000
                            - args.slots_p10000))
            print(f'\n[bench] {len(tasks)} cells to run '
                  f'({n20} with p>=15000, {n10} with p>=7000); '
                  f'{args.workers} workers, slots {args.slots_p20000}/'
                  f'{args.slots_p10000}; rough peak RAM ~{est_gb} GB',
                  flush=True)
            t0 = time.time()
            with ctx.Pool(args.workers, initializer=_init,
                          initargs=(cfg, sem20, sem10)) as pool:
                it = pool.imap_unordered(_bench_task, tasks)
                i = 0
                while True:
                    try:
                        r = next(it)
                    except StopIteration:
                        break
                    except (KeyboardInterrupt, Exception) as e:
                        print(f'\n[bench] ABORTED mid-run ({e!r}). Rows '
                              'already written are kept; re-run resumes.',
                              flush=True)
                        break
                    i += 1
                    rho, p, seed = r['task']
                    print(f'[bench {i}/{len(tasks)}] rho={rho} p={p} '
                          f'seed={seed}: +{len(r["added"])} rows, '
                          f'{len(r["errors"])} error(s), {r["t_s"]}s '
                          f'(elapsed {(time.time() - t0) / 60:.0f} min)',
                          flush=True)
                    bench_results.append(r)
        else:
            print('\n[bench] all cells already done', flush=True)

    # ---- REGIME phase (Table 2) -------------------------------------------
    if args.exp in ('both', 'regime'):
        if regime_pending:
            regime_pending.sort(key=lambda t: (-t[0], t[1]))
            print(f'\n[regime] {len(regime_pending)} (p, seed) tasks '
                  f'(rho={args.regime_rho}, precision='
                  f'{args.regime_precision}, refined-cached-mds='
                  f'{args.refined_cached_mds})', flush=True)
            cfg_r = dict(cfg, load_nb=False)
            with ctx.Pool(min(args.workers, len(regime_pending)),
                          initializer=_init,
                          initargs=(cfg_r, sem20, sem10)) as pool:
                it = pool.imap_unordered(_regime_task, regime_pending)
                i = 0
                while True:
                    try:
                        r = next(it)
                    except StopIteration:
                        break
                    except (KeyboardInterrupt, Exception) as e:
                        print(f'\n[regime] ABORTED mid-run ({e!r}). '
                              'Completed shards are kept; re-run resumes.',
                              flush=True)
                        break
                    i += 1
                    p, seed = r['task']
                    print(f'[regime {i}/{len(regime_pending)}] p={p} '
                          f'seed={seed}: rc={r["rc"]}, {r["t_s"]}s',
                          flush=True)
        else:
            print('\n[regime] all tasks already complete', flush=True)
        n = _merge_regime(shards, regime_csv)
        print(f'[merge] {regime_csv}: {n} rows '
              f'({len(args.regime_ps)} p x {len(seeds)} seeds x '
              f'{len(REGIME_BRANCHES)} branches when complete)', flush=True)

    # ---- figures + summary (heavy imports fine: pools are closed) --------
    if args.plot and _csv_has_rows(bench_csv):
        _plot(bench_csv, nb, seeds)
    n_err = sum(len(r['errors']) for r in bench_results)
    if n_err:
        print(f'\n[done] NOTE: {n_err} arm error(s) occurred -- see the '
              'log above; affected rows are simply missing (re-run to '
              'retry them).', flush=True)
    print('\n[done] outputs:\n'
          f'  {bench_csv}\n  {regime_csv}\n  {shard_fmt.format(p=0, seed=0)}'
          '  (per-task shards)\n  figures: '
          f'{os.path.splitext(bench_csv)[0]}_fig2/_fig3 .pdf/.png',
          flush=True)


if __name__ == '__main__':
    main()
