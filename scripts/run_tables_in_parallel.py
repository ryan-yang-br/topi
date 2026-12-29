#!/usr/bin/env python3
"""Parallel re-run of the benchmark notebook's arms across seeds to
assemble the formatted tables.

Same machinery as run_benchmark_10seeds.py (notebook cell-0 exec per
worker, resume scan, REFINED candidate-rule patch, semaphore-capped
memory tiers), with two table-builder additions:
  * --only-arms ARMS: run only the named arms, e.g.
    "TopI PCA-init (Hilbert)".
  * a knn16 candidate patch for the p=500 REFINED rows (the kth line is
    patched to `kth = 16 if p == 500 else min(REFINED_K_CAND, p - 1)`),
    recorded as refined_cand='knn16' in those rows.

Usage:
  python run_tables_in_parallel.py --nb notebooks/03_benchmark_external_baselines.ipynb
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

REQUIRED_MAX_ITER = 350
REFIX_MARKER = 'use_knn = True  # [refined-fix]'
REFIX_RULES = ('knn32', 'verbatim')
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

_G = None
_W = {}
_SEM20 = None
_SEM10 = None


def _nb_source(path):
    return ''.join(json.load(open(path, encoding='utf-8'))['cells'][0]['source'])


def _parse_ks(src):
    m = re.search(r'^KS = \(([^)]*)\)', src, re.M)
    return tuple(int(v) for v in m.group(1).split(',')) if m else (9, 25, 50)


def _patch_refined_source(src, mode):
    """Same candidate-rule patch as run_benchmark_10seeds.py, plus a
    table-builder tweak: at p = 500 the REFINED swap candidate count is
    forced to 16 (recorded as refined_cand='knn16' in those rows)."""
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
            f'inside refined_pipeline, found {len(hits)}; refusing to guess.')
    m = hits[0]
    patched = (src[:m.start()]
               + f'{m.group(1)}{REFIX_MARKER} 32-NN candidates at ALL p '
               + src[m.end():])

    # knn16 for the p=500 REFINED rows
    kth_pat = re.compile(r'(?m)^([ \t]*)kth = min\(REFINED_K_CAND, p - 1\)$')
    kth_hits = [m2 for m2 in kth_pat.finditer(patched) if lo <= m2.start() < hi]
    if kth_hits:
        km = kth_hits[0]
        patched = (patched[:km.start()]
                   + f'{km.group(1)}kth = 16 if p == 500 else min(REFINED_K_CAND, p - 1)'
                   + patched[km.end():])

    return patched, 'knn32'


def _function_span(src, name):
    i = src.find(f'def {name}(')
    if i < 0:
        return None
    j = src.find('\ndef ', i + 1)
    return (i, j + 1 if j > 0 else len(src))


def _iter_code(co):
    yield co
    for c in co.co_consts:
        if hasattr(c, 'co_code'):
            yield from _iter_code(c)


def _missing_arm_globals(g):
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
    t0 = time.time()
    while not sem.acquire(timeout=60.0):
        print(f'{tag} waiting for a {label} slot ({(time.time() - t0) / 60:.0f} min so far)', flush=True)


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
            f"notebook REF_MDS_MAX_ITER = {g.get('REF_MDS_MAX_ITER')!r}, "
            f"driver protocol = {REQUIRED_MAX_ITER}.")
    missing = _missing_arm_globals(g)
    unknown = [n for n in missing if n not in INJECTABLE_GLOBALS]
    if unknown:
        raise SystemExit(f'[setup] notebook arms reference undefined '
                         f'global(s) {unknown}.')
    if 'REF_MDS_MAX_ITER_BIGP' in missing:
        g['REF_MDS_MAX_ITER_BIGP'] = int(_W['mds_max_iter_bigp'])
    g['TSNE_NJOBS'] = 1
    try:
        sys.path.insert(0, _W['self_dir'])
        from fast_smacof import apply as _apply_fast_smacof
        _apply_fast_smacof()
    except ImportError:
        pass
    _G = g
    print(f'[worker {os.getpid()}] notebook exec OK in {time.time() - t0:.1f}s', flush=True)
    return g


def _init(cfg, sem20, sem10):
    global _W, _SEM20, _SEM10
    _W, _SEM20, _SEM10 = cfg, sem20, sem10
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ.setdefault(var, '1')
    if cfg.get('core'):
        os.environ['TOPI_CORE_PATH'] = cfg['core']
    if cfg.get('load_nb'):
        _load_notebook()


def _preflight_task():
    g = _load_notebook()
    X, D, labels = g['generate_data_bench'](200, g['N_SAMPLES'], g['TRUE_K'], 0.7, g['BETWEEN_RHO'], 42)
    G, nr, nc = g['make_grid'](200)
    topi_arms = (['TopI PCA-init (Hilbert)', 'TopI rand-init (Hilbert)'] if g['RUN_TOPI_ARMS'] else [])
    if g['RUN_TOPI_SMACOF']:
        topi_arms.append('TopI-SMACOF (Hilbert)')
    fresh = topi_arms + ['DeepInsight', 'REFINED', 'IGTD']
    if _W.get('only_arms'):
        fresh = [a for a in fresh if a in _W['only_arms']]
    return {'fresh': fresh, 'ks': list(g['KS']), 'max_iter': int(g['REF_MDS_MAX_ITER']),
            'igtd_max_p': int(g['IGTD_MAX_P']), 'true_k': int(g['TRUE_K']),
            'n_samples': int(g['N_SAMPLES']), 'refined_cand': _W.get('refined_cand_rule', '?'),
            'core_version': str(g['_TC'].TOPI_VERSION), 'mds_bigp': int(g.get('REF_MDS_MAX_ITER_BIGP', -1))}


def _bench_task(task):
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
        X, D, labels = g['generate_data_bench'](p, g['N_SAMPLES'], g['TRUE_K'], rho, g['BETWEEN_RHO'], seed)
        G, nr, nc = g['make_grid'](p)
        gm = g['_grid_matrix'](G, nr, nc)
        t0 = time.time()
        try:
            k_est = int(g['estimate_n_clusters'](D=D, X=X, seed=seed))
        except Exception:
            k_est = int(g['TRUE_K'])
        t_kest = time.time() - t0
        k_nn = int(g['adaptive_k_nn'](p, k_est))

        topi_arms = (['TopI PCA-init (Hilbert)', 'TopI rand-init (Hilbert)'] if g['RUN_TOPI_ARMS'] else [])
        if g['RUN_TOPI_SMACOF']:
            topi_arms.append('TopI-SMACOF (Hilbert)')
        fresh = topi_arms + ['DeepInsight', 'REFINED', 'IGTD']
        if _W.get('only_arms'):
            fresh = [a for a in fresh if a in _W['only_arms']]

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
                        E, a, info = g['topi_smacof_arm'](X, D, G, gm, nr, nc, k_nn, seed)
                    else:
                        mode = ('pca' if 'PCA' in arm else 'random')
                        E, a, info = g['topi_arm'](X, D, G, gm, nr, nc, k_nn, seed, mode)
                    info['runtime'] += t_kest
                    extra['t_kest'] = t_kest
                elif arm == 'DeepInsight':
                    a, info = g['deepinsight_pipeline'](X, D, G, nr, nc, seed)
                elif arm == 'REFINED':
                    a, info = g['refined_pipeline'](X, D, G, nr, nc, k_nn, seed)
                elif arm == 'IGTD':
                    a, info = g['igtd_pipeline'](X, G, nr, nc, seed, g['IGTD_ITER_CAP'])
                else:
                    raise ValueError(arm)
                t_run = time.time() - t0
                if np.unique(a).size != p:
                    print(f'{tag} [warn] {arm}: assignment not injective!', flush=True)
                cell_xy = G[a]
                met = g['manuscript_np_mp'](D, labels, cell_xy, KS)
                rex = g['rank_excess_metrics'](D, cell_xy, KS)
                rc, rc_exact = g['rank_corr_metric'](D, cell_xy, seed=seed)
                fprop, mfrag = g['fragmentation'](a, labels, nr, nc, g['TRUE_K'])
                row = {'p': p, 'rho': rho, 'seed': seed, 'method': arm,
                       'refined_cand': ('knn16' if (arm == 'REFINED' and p == 500) else ('knn32' if arm == 'REFINED' else 'n/a')),
                       'metrics_version': g['METRICS_VERSION'],
                       'mds_max_iter': int(g['REF_MDS_MAX_ITER']),
                       'k_est': k_est, 'k_nn': k_nn, 'rank_corr': rc,
                       'rank_corr_exact': int(rc_exact), 'frag_prop': fprop, 'mean_frag': mfrag,
                       'runtime': info['runtime'], 'ctf_regime': info.get('ctf_regime'),
                       'perp_used': info.get('perp_used', np.nan),
                       't_kest': extra.get('t_kest', np.nan), 't_tsne': info.get('t_tsne', np.nan),
                       't_seed': info.get('t_seed', np.nan), 't_refine': info.get('t_refine', np.nan),
                       'seed_max_disp': info.get('seed_max_disp', np.nan),
                       'topi_pipeline': (('smacof-' if 'SMACOF' in arm else '') + f'hilbert-v{g["_TC"].TOPI_VERSION}' if arm in topi_arms else 'n/a'),
                       't_mds': info.get('t_mds', np.nan), 't_swap': info.get('t_swap', np.nan),
                       **met, **rex}
                _append_row(_W['bench_csv'], _W['bench_cols'], row)
                added.append(arm)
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
    return {'task': task, 'added': added, 'errors': errors, 't_s': round(time.time() - t_task, 1)}


def _regime_task(task):
    p, seed = task
    shard = _W['regime_shard_fmt'].format(p=p, seed=seed)
    cmd = [sys.executable, _W['regime_script'], '--nb', _W['nb'], '--p', str(p), '--seed', str(seed),
           '--rho', str(_W['regime_rho']), '--out', shard, '--precision', _W['regime_precision']]
    if _W['refined_cached_mds']:
        cmd.append('--refined-cached-mds')
    if _W.get('core'):
        cmd += ['--core', _W['core']]
    env = dict(os.environ)
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env.setdefault(var, '1')
    t0 = time.time()
    r = subprocess.run(cmd, env=env)
    return {'task': task, 'rc': r.returncode, 't_s': round(time.time() - t0, 1), 'shard': shard}


def _scan_bench_csv(path, bench_cols, want_rule):
    """Read the bench csv: returns (done_set, n_rows).  Retires REFINED
    rows written under a different candidate rule (backed up, not mixed);
    a foreign header or non-v5 protocol rows aborts."""
    done = set()
    if not os.path.exists(path):
        return done, 0
    with open(path, newline='') as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames is None:
            return done, 0
        cols = set(rd.fieldnames)
        if cols == set(bench_cols) - {'refined_cand'}:
            pass
        elif cols != set(bench_cols):
            raise SystemExit(f'[bench] {path} has unexpected columns. Move it away or use a fresh CSV.')
        rows = list(rd)
    n = len(rows)
    for i, r in enumerate(rows, 1):
        if (str(r.get('metrics_version')) != 'ms26' or str(r.get('mds_max_iter')) != str(REQUIRED_MAX_ITER)):
            raise SystemExit(f'[bench] {path} row {i}: only v5 rows may be resumed.')
    stale = [r for r in rows if str(r.get('method')) == 'REFINED' and str(r.get('refined_cand')) != want_rule]
    if stale:
        stamp = time.strftime('%Y%m%d_%H%M%S')
        bak = f'{path}.prefix_{stamp}.bak'
        os.replace(path, bak)
        keep = [r for r in rows if not (str(r.get('method')) == 'REFINED' and str(r.get('refined_cand')) != want_rule)]
        with open(path, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=bench_cols)
            w.writeheader()
            for r in keep:
                if str(r.get('method')) != 'REFINED':
                    r['refined_cand'] = 'n/a'
                w.writerow(r)
        rows = keep
        n = len(rows)
    for r in rows:
        done.add((int(r['p']), float(r['rho']), int(r['seed']), str(r['method'])))
    return done, n


def _write_header(path, cols):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        with open(path, 'w', newline='') as fh:
            csv.DictWriter(fh, fieldnames=cols).writeheader()


def _csv_has_rows(path):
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
                    key = (int(r['p']), float(r['rho']), int(r['seed']), str(r['branch']))
                except (KeyError, ValueError, TypeError):
                    continue
                seen[key] = r
    order = {b: i for i, b in enumerate(REGIME_BRANCHES)}
    rows = sorted(seen.values(), key=lambda r: (int(r['p']), int(r['seed']), order.get(r.get('branch'), 99)))
    with open(out_csv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=REGIME_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in REGIME_COLS})
    return len(rows)


def _plot(bench_csv, nb, seeds):
    """Redraw Figures 2 and 3 from the 10-seed csv with the notebook's
    own draw() (mean line +/- 1 std band across seeds)."""
    import pandas as pd
    g = {'__name__': 'z03mod', '__file__': None}
    exec(compile(_nb_source(nb), 'z03_v5_cell', 'exec'), g)
    df = pd.read_csv(bench_csv)
    if df.empty:
        return []
    stem = os.path.splitext(bench_csv)[0]
    n_seeds = df['seed'].nunique()
    note = (f'Every curve: same datasets; {n_seeds} seeds, mean line +/- 1 std band.')
    out = []
    methods_fig2 = [m for m in g['SPECS'] if m in set(df['method']) and m not in g['FIG_HIDE']]
    if methods_fig2:
        g['draw'](df, methods_fig2, f'{stem}_fig2', f'Feature-to-image methods comparison ({n_seeds} seeds).', note)
        out += [f'{stem}_fig2.pdf', f'{stem}_fig2.png']
    fig3 = [m for m in ('TopI PCA-init (Hilbert)', 'TopI-SMACOF (Hilbert)', 'REFINED') if m in set(df['method'])]
    if len(fig3) == 3:
        g['draw'](df, fig3, f'{stem}_fig3', f'Ablation: embedding vs assignment ({n_seeds} seeds).', note)
        out += [f'{stem}_fig3.pdf', f'{stem}_fig3.png']
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description='Table builder: re-run the '
        'benchmark notebook arms across seeds in parallel.')
    ap.add_argument('--nb', default='notebooks/03_benchmark_external_baselines.ipynb')
    ap.add_argument('--core', default=None, help='optional TopI core.py path (TOPI_CORE_PATH)')
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(42, 52)))
    ap.add_argument('--ps', type=int, nargs='+', default=[200, 500, 1000, 2000, 5000, 10000, 20000])
    ap.add_argument('--rhos', type=float, nargs='+', default=[0.3, 0.7])
    ap.add_argument('--exp', choices=('both', 'bench', 'regime'), default='both')
    ap.add_argument('--refined-cand', choices=REFIX_RULES, default='knn32')
    ap.add_argument('--mds-max-iter-bigp', type=int, default=300)
    ap.add_argument('--workers', type=int, default=min(64, os.cpu_count() or 8))
    ap.add_argument('--slots-p20000', type=int, default=8)
    ap.add_argument('--slots-p10000', type=int, default=16)
    ap.add_argument('--bench-csv', default='bench_methods_ms26_results_10seeds.csv')
    ap.add_argument('--regime-csv', default='regime_table_10seeds.csv')
    ap.add_argument('--regime-ps', type=int, nargs='+', default=[2000, 5000, 10000])
    ap.add_argument('--regime-rho', type=float, default=0.7)
    ap.add_argument('--regime-precision', choices=('auto', 'f32', 'f64'), default='f64')
    ap.add_argument('--no-refined-cached-mds', dest='refined_cached_mds', action='store_false', default=True)
    ap.add_argument('--no-plot', dest='plot', action='store_false', default=True)
    ap.add_argument('--plot-only', action='store_true', help='skip runs; merge shards + redraw figures only')
    ap.add_argument('--only-arms', nargs='+', default=None,
                    help='run only these arms, e.g. "TopI PCA-init (Hilbert)"')
    args = ap.parse_args()

    nb = (args.nb if os.path.isabs(args.nb) else os.path.abspath(args.nb))
    if not os.path.exists(nb):
        raise SystemExit(f'[setup] notebook not found: {nb}')
    regime_script = os.path.join(here, 'run_regime_p5000.py')
    ks = _parse_ks(_nb_source(nb))
    if args.core:
        os.environ['TOPI_CORE_PATH'] = os.path.abspath(args.core)
    bench_cols = (BENCH_FIXED_COLS + [f'NP@{k}' for k in ks] + [f'MP@{k}' for k in ks] + [f'rank_excess@{k}' for k in ks])
    bench_csv = (args.bench_csv if os.path.isabs(args.bench_csv) else os.path.abspath(args.bench_csv))
    regime_csv = (args.regime_csv if os.path.isabs(args.regime_csv) else os.path.abspath(args.regime_csv))
    regime_base = os.path.splitext(regime_csv)[0]
    shard_fmt = regime_base + '_p{p}_s{seed}.csv'
    seeds = list(dict.fromkeys(int(s) for s in args.seeds))

    bench_done, bench_rows = _scan_bench_csv(bench_csv, bench_cols, args.refined_cand)
    _write_header(bench_csv, bench_cols)
    shards = [shard_fmt.format(p=int(p), seed=s) for p in args.regime_ps for s in seeds]
    regime_pending = [(int(p), s) for p in args.regime_ps for s in seeds if not _shard_complete(shard_fmt.format(p=int(p), seed=s))]

    if args.plot_only:
        n = _merge_regime(shards, regime_csv) if shards else 0
        if _csv_has_rows(bench_csv):
            _plot(bench_csv, nb, seeds)
        return

    cfg = dict(nb=nb, core=args.core, bench_csv=bench_csv, bench_cols=bench_cols, done=bench_done,
               self_dir=here, load_nb=True, refined_cand=args.refined_cand,
               mds_max_iter_bigp=int(args.mds_max_iter_bigp), regime_script=regime_script,
               regime_rho=float(args.regime_rho), regime_precision=args.regime_precision,
               refined_cached_mds=bool(args.refined_cached_mds), regime_shard_fmt=shard_fmt,
               only_arms=args.only_arms)

    try:
        ctx = mp.get_context('fork')
    except ValueError:
        ctx = mp.get_context()
    sem20 = ctx.Semaphore(max(1, args.slots_p20000))
    sem10 = ctx.Semaphore(max(1, args.slots_p10000))

    with ctx.Pool(1, initializer=_init, initargs=(cfg, sem20, sem10)) as pf:
        plan = pf.apply(_preflight_task)
    assert plan['max_iter'] == REQUIRED_MAX_ITER

    bench_results = []
    if args.exp in ('both', 'bench'):
        fresh, igtd_max_p = plan['fresh'], plan['igtd_max_p']
        tasks = []
        for rho in args.rhos:
            for p in args.ps:
                for seed in seeds:
                    pending = [a for a in fresh if (int(p), float(rho), seed, a) not in bench_done and not (a == 'IGTD' and p > igtd_max_p)]
                    if pending:
                        tasks.append((float(rho), int(p), int(seed)))
        tasks.sort(key=lambda t: (-t[1], t[0], t[2]))
        if tasks:
            print(f'\n[bench] {len(tasks)} cells to run, only arms: {fresh}', flush=True)
            t0 = time.time()
            with ctx.Pool(args.workers, initializer=_init, initargs=(cfg, sem20, sem10)) as pool:
                it = pool.imap_unordered(_bench_task, tasks)
                while True:
                    try:
                        r = next(it)
                    except StopIteration:
                        break
                    except (KeyboardInterrupt, Exception) as e:
                        print('\n[bench] ABORTED mid-run.', flush=True)
                        break
                    bench_results.append(r)

    if args.exp in ('both', 'regime'):
        if regime_pending:
            cfg_r = dict(cfg, load_nb=False)
            with ctx.Pool(min(args.workers, len(regime_pending)), initializer=_init, initargs=(cfg_r, sem20, sem10)) as pool:
                it = pool.imap_unordered(_regime_task, regime_pending)
                while True:
                    try:
                        next(it)
                    except StopIteration:
                        break
                    except (KeyboardInterrupt, Exception) as e:
                        break
        n = _merge_regime(shards, regime_csv)

    if args.plot and _csv_has_rows(bench_csv):
        _plot(bench_csv, nb, seeds)


if __name__ == '__main__':
    main()
